mod implementation {
    #[cfg(feature = "integer-gmp")]
    use gmp_mpfr_sys::gmp;
    #[cfg(all(feature = "integer-gmp", target_pointer_width = "64", not(windows)))]
    use rug::integer::IntegerExt64;
    #[cfg(feature = "integer-gmp")]
    use std::cell::RefCell;
    use std::{
        fmt::{Debug, Display, Formatter, UpperHex},
        mem::ManuallyDrop,
        ops::{
            Add, AddAssign, BitAnd, BitAndAssign, Div, DivAssign, Mul, MulAssign, Neg, Rem,
            RemAssign, Shl, Shr, Sub, SubAssign,
        },
        str::FromStr,
    };

    #[cfg(feature = "integer-malachite")]
    use malachite_base::num::{
        arithmetic::traits::{
            Abs, ExtendedGcd, FloorRoot, Gcd, Mod, Pow as MalachitePow, UnsignedAbs,
        },
        logic::traits::SignificantBits,
    };
    /// Native integer type used by the selected arbitrary-precision backend.
    #[cfg(feature = "integer-malachite")]
    pub type RawMultiPrecisionInteger = malachite_nz::integer::Integer;
    /// Native integer type used by the selected arbitrary-precision backend.
    #[cfg(feature = "integer-gmp")]
    pub type RawMultiPrecisionInteger = rug::Integer;

    #[cfg(feature = "integer-gmp")]
    const LARGE_INTEGER_CACHE_SIZE: usize = 32;
    #[cfg(feature = "integer-gmp")]
    const LARGE_INTEGER_CACHE_MAX_BITS: usize = 1 << 20;

    #[cfg(feature = "integer-gmp")]
    thread_local! {
        /// A bounded cache of cleared arbitrary-precision integers. Keeping the backing limb
        /// allocation alive avoids repeatedly entering the allocator for short-lived results.
        static LARGE_INTEGER_CACHE: RefCell<Vec<RawMultiPrecisionInteger>> =
            const { RefCell::new(Vec::new()) };
    }

    /// A backend-independent arbitrary-precision integer.
    ///
    /// Use [`Self::as_raw`], [`Self::to_raw`], or [`Self::into_raw`] when a
    /// backend-specific operation is required.
    ///
    /// The backend value is held in a [`ManuallyDrop`] so that [`Drop`] can hand it to an
    /// out-of-line function that moves it out. The drop glue of types that contain this
    /// one, such as `Integer`, then stays small enough to be inlined into every caller.
    #[derive(PartialEq, Eq, PartialOrd, Ord, Hash)]
    #[repr(transparent)]
    pub struct MultiPrecisionInteger(ManuallyDrop<RawMultiPrecisionInteger>);

    #[cfg(feature = "serde")]
    impl serde::Serialize for MultiPrecisionInteger {
        #[inline]
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            serde::Serialize::serialize(&*self.0, serializer)
        }
    }

    #[cfg(feature = "serde")]
    impl<'de> serde::Deserialize<'de> for MultiPrecisionInteger {
        #[inline]
        fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            <RawMultiPrecisionInteger as serde::Deserialize>::deserialize(deserializer)
                .map(Self::from_raw)
        }
    }

    impl Clone for MultiPrecisionInteger {
        #[inline]
        fn clone(&self) -> Self {
            #[cfg(feature = "integer-gmp")]
            {
                use rug::Assign;

                let mut result = Self::default();
                result.0.assign(&*self.0);
                result
            }
            #[cfg(feature = "integer-malachite")]
            {
                Self::from_raw((*self.0).clone())
            }
        }
    }

    impl Default for MultiPrecisionInteger {
        #[inline]
        fn default() -> Self {
            #[cfg(feature = "integer-gmp")]
            {
                let value = LARGE_INTEGER_CACHE
                    .try_with(|cache| {
                        let mut cache = cache.try_borrow_mut().ok()?;
                        let raw = cache.last()?.as_raw();
                        // SAFETY: `raw` points to the initialized last element.
                        let (alloc, limbs) = unsafe { ((*raw).alloc, (*raw).d) };
                        let len = cache.len();
                        // SAFETY: ownership of the last element moves to the value below.
                        unsafe { cache.set_len(len - 1) };
                        // SAFETY: the limbs are owned by this value only; cached values are 0.
                        Some(unsafe {
                            RawMultiPrecisionInteger::from_raw(gmp::mpz_t {
                                alloc,
                                size: 0,
                                d: limbs,
                            })
                        })
                    })
                    .ok()
                    .flatten()
                    .unwrap_or_default();
                Self::from_raw(value)
            }
            #[cfg(feature = "integer-malachite")]
            {
                Self::from_raw(RawMultiPrecisionInteger::default())
            }
        }
    }

    impl Drop for MultiPrecisionInteger {
        #[inline]
        fn drop(&mut self) {
            // SAFETY: the field is not accessed again after this call, and as it is a
            // `ManuallyDrop`, the drop glue that runs after this function does not drop it.
            #[cfg(feature = "integer-gmp")]
            unsafe {
                recycle(&mut self.0)
            };
            #[cfg(feature = "integer-malachite")]
            unsafe {
                ManuallyDrop::drop(&mut self.0)
            };
        }
    }

    /// Return the limb allocation of a dropped [`MultiPrecisionInteger`] to the thread-local
    /// cache, or release it.
    ///
    /// This is kept out of line so that dropping an `Integer` inlines to a variant check
    /// followed by a call for the `Large` case only. The value is passed by pointer rather than
    /// moved out at the call site, which keeps the setup of the call small and leaves the
    /// caller's register allocation alone. It is deliberately not `#[cold]`: in loops over
    /// large integers this call runs on every iteration, and marking it cold made those loops
    /// slower. The `extern "C"` ABI marks the function as not unwinding, so that callers need
    /// no cleanup path for it. Nothing in it panics in practice (only the `reserve` of the
    /// bounded cache has a panic path, on allocation failure), and such a panic would abort
    /// rather than unwind.
    ///
    /// The fields of the value are read one at a time instead of copying it as a whole: GMP
    /// usually wrote them with separate narrow stores just before the drop, and a wide load of
    /// the whole value cannot be served from those stores, which stalls for many cycles.
    ///
    /// # Safety
    ///
    /// `value` must be initialized and must not be used again after this call.
    #[cfg(feature = "integer-gmp")]
    #[inline(never)]
    unsafe extern "C" fn recycle(value: &mut ManuallyDrop<RawMultiPrecisionInteger>) {
        const MAX_LIMBS: usize = LARGE_INTEGER_CACHE_MAX_BITS / gmp::LIMB_BITS as usize;

        let raw = value.as_raw();
        // SAFETY: `raw` points to the initialized value.
        let (alloc, limbs) = unsafe { ((*raw).alloc, (*raw).d) };
        if alloc <= 0 || alloc as usize > MAX_LIMBS {
            // SAFETY: guaranteed by the caller.
            unsafe { ManuallyDrop::drop(value) };
            return;
        }

        let pushed = LARGE_INTEGER_CACHE
            .try_with(|cache| {
                let Ok(mut cache) = cache.try_borrow_mut() else {
                    return false;
                };
                let len = cache.len();
                if len >= LARGE_INTEGER_CACHE_SIZE {
                    return false;
                }
                cache.reserve(1);
                // SAFETY: the caller does not use `value` again, so the limbs are owned by the
                // cached value only. A size of zero makes it equal to 0, as `Default` requires.
                cache.spare_capacity_mut()[0].write(unsafe {
                    RawMultiPrecisionInteger::from_raw(gmp::mpz_t {
                        alloc,
                        size: 0,
                        d: limbs,
                    })
                });
                // SAFETY: the element at `len` was initialized above.
                unsafe { cache.set_len(len + 1) };
                true
            })
            .unwrap_or(false);

        if !pushed {
            // SAFETY: guaranteed by the caller.
            unsafe { ManuallyDrop::drop(value) };
        }
    }

    /// Error returned when parsing a [`MultiPrecisionInteger`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct ParseMultiPrecisionIntegerError;

    impl Display for ParseMultiPrecisionIntegerError {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            f.write_str("invalid arbitrary-precision integer")
        }
    }

    impl std::error::Error for ParseMultiPrecisionIntegerError {}

    #[allow(dead_code)]
    pub(crate) trait RemRounding {}

    impl RemRounding for MultiPrecisionInteger {}

    pub(crate) trait Complete {
        fn complete(self) -> Self;
    }

    impl<T> Complete for T {
        #[inline]
        fn complete(self) -> Self {
            self
        }
    }

    impl MultiPrecisionInteger {
        /// Multiply two i128 operands, using stack-backed operand views with GMP.
        #[inline]
        pub(crate) fn from_i128_product(left: i128, right: i128) -> Self {
            #[cfg(feature = "integer-gmp")]
            {
                use rug::{Assign, integer::MiniInteger};

                let left = MiniInteger::from(left);
                let right = MiniInteger::from(right);
                let mut result = Self::default();
                result.0.assign(&*left.borrow() * &*right.borrow());
                result
            }
            #[cfg(feature = "integer-malachite")]
            {
                Self::from(left) * Self::from(right)
            }
        }

        /// Wrap a value from the selected arbitrary-precision backend.
        #[inline]
        pub fn from_raw(value: RawMultiPrecisionInteger) -> Self {
            Self(ManuallyDrop::new(value))
        }

        /// Construct an integer by copying a little-endian native magnitude into GMP storage.
        ///
        /// The writable-limb interface reuses a cached allocation when available and avoids an
        /// intermediate GMP import. Trailing zero limbs and negative zero are normalized.
        #[cfg(feature = "integer-gmp")]
        #[inline]
        pub(crate) fn try_from_lsf_limbs(limbs: &[u64], negative: bool) -> Option<Self> {
            if gmp::NUMB_BITS != 64 || gmp::NAIL_BITS != 0 {
                return None;
            }
            let significant_len = limbs
                .iter()
                .rposition(|&limb| limb != 0)
                .map_or(0, |position| position + 1);
            if significant_len == 0 {
                return Some(Self::default());
            }

            let limb_count = gmp::size_t::try_from(significant_len).ok()?;
            let mut value = Self::default();
            // GMP makes exactly `limb_count` writable native limbs available. The platform gate
            // establishes the `u64` representation, and `mpz_limbs_finish` restores a normalized
            // signed integer before the value can be observed.
            unsafe {
                let raw = value.0.as_raw_mut();
                let destination = gmp::mpz_limbs_write(raw, limb_count).cast::<u64>();
                std::ptr::copy_nonoverlapping(limbs.as_ptr(), destination, significant_len);
                gmp::mpz_limbs_finish(raw, if negative { -limb_count } else { limb_count });
            }
            Some(value)
        }

        /// Borrow the value from the selected arbitrary-precision backend.
        #[inline]
        pub fn as_raw(&self) -> &RawMultiPrecisionInteger {
            &self.0
        }

        /// Clone the value from the selected arbitrary-precision backend.
        #[inline]
        pub fn to_raw(&self) -> RawMultiPrecisionInteger {
            (*self.0).clone()
        }

        /// Consume this wrapper and return the selected backend's value.
        #[inline]
        pub fn into_raw(self) -> RawMultiPrecisionInteger {
            let mut this = ManuallyDrop::new(self);
            // SAFETY: `this` is never dropped, so the moved-out field is not accessed again.
            unsafe { ManuallyDrop::take(&mut this.0) }
        }

        #[inline]
        pub fn factorial(n: u32) -> Self {
            let mut f = Self::from(1);
            for x in 2..=n {
                f *= Self::from(x);
            }
            f
        }

        /// Truncate a finite `f64` toward zero, exactly. `None` for NaN and
        /// infinities.
        #[inline]
        pub fn from_f64(f: f64) -> Option<Self> {
            if !f.is_finite() {
                return None;
            }
            // `as` truncates exactly below 2^63. Larger doubles are integers
            // `significand * 2^exponent` with `exponent >= 11`.
            if f.abs() < 2f64.powi(63) {
                return Some(Self::from(f as i64));
            }
            let bits = f.to_bits();
            let exponent = ((bits >> 52) & 0x7ff) - 1075;
            let magnitude = Self::from((bits & ((1 << 52) - 1)) | (1 << 52)) << exponent;
            Some(if f < 0. { -magnitude } else { magnitude })
        }

        #[inline]
        pub fn to_i64(&self) -> Option<i64> {
            #[cfg(feature = "integer-gmp")]
            return self.0.to_i64();
            #[cfg(feature = "integer-malachite")]
            return i64::try_from(&*self.0).ok();
        }

        #[inline]
        pub fn to_i128(&self) -> Option<i128> {
            #[cfg(feature = "integer-gmp")]
            return self.0.to_i128();
            #[cfg(feature = "integer-malachite")]
            return i128::try_from(&*self.0).ok();
        }

        #[inline]
        pub fn to_u64(&self) -> Option<u64> {
            #[cfg(feature = "integer-gmp")]
            return self.0.to_u64();
            #[cfg(feature = "integer-malachite")]
            return u64::try_from(&*self.0).ok();
        }

        pub fn to_usize(&self) -> Option<usize> {
            self.to_u64().and_then(|x| usize::try_from(x).ok())
        }

        #[inline]
        pub fn to_u128(&self) -> Option<u128> {
            #[cfg(feature = "integer-gmp")]
            return self.0.to_u128();
            #[cfg(feature = "integer-malachite")]
            return u128::try_from(&*self.0).ok();
        }

        #[inline]
        pub fn mod_u(&self, modulus: u32) -> u32 {
            #[cfg(feature = "integer-gmp")]
            return self.0.mod_u(modulus);
            #[cfg(feature = "integer-malachite")]
            return self.rem_euc(Self::from(modulus)).to_u64().unwrap() as u32;
        }

        #[inline]
        pub fn mod_u64(&self, modulus: u64) -> u64 {
            #[cfg(all(feature = "integer-gmp", target_pointer_width = "64", not(windows)))]
            return self.0.mod_u64(modulus);
            #[cfg(any(
                feature = "integer-malachite",
                all(
                    feature = "integer-gmp",
                    any(not(target_pointer_width = "64"), windows)
                )
            ))]
            return self.rem_euc(Self::from(modulus)).to_u64().unwrap();
        }

        #[inline]
        pub fn rem_euc<T: Into<Self>>(&self, rhs: T) -> Self {
            let rhs = rhs.into();
            let negative = rhs.is_negative();
            let modulus = rhs.into_raw();
            let modulus = if negative { -modulus } else { modulus };
            let mut remainder = (*self.0).clone() % modulus.clone();
            if remainder < 0 {
                remainder += modulus;
            }
            Self::from_raw(remainder)
        }

        /// Compute the Euclidean remainder of an owned value by a borrowed divisor.
        ///
        /// The numerator's existing allocation is reused for the remainder. This is the
        /// ownership pattern used when reducing temporary large integer coefficients modulo a
        /// shared modulus.
        #[inline]
        pub(crate) fn rem_euc_owned_ref(self, rhs: &Self) -> Self {
            debug_assert!(!rhs.is_zero());
            #[cfg(feature = "integer-gmp")]
            {
                let mut remainder = self;
                let negative_divisor = rhs.is_negative();
                remainder %= rhs;
                if remainder.is_negative() {
                    if negative_divisor {
                        remainder -= rhs;
                    } else {
                        remainder += rhs;
                    }
                }
                return remainder;
            }
            #[cfg(feature = "integer-malachite")]
            {
                self.rem_euc(rhs.clone())
            }
        }

        #[inline]
        pub fn div_rem_euc<T: Into<Self>>(self, rhs: T) -> (Self, Self) {
            #[cfg(feature = "integer-gmp")]
            {
                let mut quotient = self.into_raw();
                let mut remainder = rhs.into().into_raw();
                quotient.div_rem_euc_mut(&mut remainder);
                return (Self::from_raw(quotient), Self::from_raw(remainder));
            }
            #[cfg(feature = "integer-malachite")]
            {
                let rhs = rhs.into();
                let r = self.rem_euc(rhs.clone());
                let q = (self.into_raw() - (*r.0).clone()) / rhs.into_raw();
                return (Self::from_raw(q), r);
            }
        }

        #[inline]
        pub fn div_rem_ref(&self, rhs: &Self) -> (Self, Self) {
            #[cfg(feature = "integer-gmp")]
            {
                use rug::Assign;

                let mut quotient = Self::default();
                let mut remainder = Self::default();
                (&mut *quotient.0, &mut *remainder.0).assign(self.0.div_rem_ref(&rhs.0));
                return (quotient, remainder);
            }
            #[cfg(feature = "integer-malachite")]
            {
                use malachite_base::num::arithmetic::traits::DivRem;

                let (q, r) = self.as_raw().div_rem(rhs.as_raw());
                (Self::from_raw(q), Self::from_raw(r))
            }
        }

        /// Divide an owned numerator by a borrowed divisor and write the truncating remainder
        /// into `remainder`.
        #[inline]
        pub fn div_rem_owned_ref_assign(mut self, rhs: &Self, remainder: &mut Self) -> Self {
            assert!(!rhs.is_zero(), "attempt to divide by zero");
            #[cfg(feature = "integer-gmp")]
            {
                let quotient = self.0.as_raw_mut();
                unsafe {
                    gmp::mpz_tdiv_qr(
                        quotient,
                        remainder.0.as_raw_mut(),
                        quotient.cast_const(),
                        rhs.0.as_raw(),
                    );
                }
            }
            #[cfg(feature = "integer-malachite")]
            {
                use malachite_base::num::arithmetic::traits::DivAssignRem;

                *remainder.0 = self.0.div_assign_rem(rhs.as_raw());
            }
            self
        }

        /// Divide in place when divisibility is guaranteed by the caller.
        #[inline]
        pub fn div_exact_owned(mut self, rhs: &Self) -> Self {
            #[cfg(feature = "integer-gmp")]
            self.0.div_exact_mut(&rhs.0);
            #[cfg(feature = "integer-malachite")]
            {
                self /= rhs;
            }
            self
        }

        #[inline]
        pub fn root_ref(&self, e: u32) -> Self {
            #[cfg(feature = "integer-gmp")]
            {
                return Self::from_raw((*self.0).clone().root(e));
            }
            #[cfg(feature = "integer-malachite")]
            {
                return Self::from_raw((*self.0).clone().floor_root(u64::from(e)));
            }
        }

        #[inline]
        pub fn signum_ref(&self) -> i8 {
            if *self.0 > 0 {
                1
            } else if *self.0 < 0 {
                -1
            } else {
                0
            }
        }

        #[inline]
        pub fn gcd(&self, rhs: &Self) -> Self {
            #[cfg(feature = "integer-gmp")]
            {
                return Self::from_raw((*self.0).clone().gcd(&rhs.0));
            }
            #[cfg(feature = "integer-malachite")]
            {
                return Self::from_raw(RawMultiPrecisionInteger::from(Gcd::gcd(
                    (*self.0).clone().unsigned_abs(),
                    (*rhs.0).clone().unsigned_abs(),
                )));
            }
        }

        #[inline]
        pub fn extended_gcd(self, rhs: Self, _scratch: Self) -> (Self, Self, Self) {
            #[cfg(feature = "integer-gmp")]
            {
                let (g, s, t) = self
                    .into_raw()
                    .extended_gcd(rhs.into_raw(), _scratch.into_raw());
                return (Self::from_raw(g), Self::from_raw(s), Self::from_raw(t));
            }
            #[cfg(feature = "integer-malachite")]
            {
                let (g, s, t) = ExtendedGcd::extended_gcd(self.into_raw(), rhs.into_raw());
                return (
                    Self::from_raw(RawMultiPrecisionInteger::from(g)),
                    Self::from_raw(s),
                    Self::from_raw(t),
                );
            }
        }

        #[inline]
        pub fn invert(&self, modulus: &Self) -> Result<Self, ()> {
            #[cfg(feature = "integer-gmp")]
            {
                return (*self.0)
                    .clone()
                    .invert(&modulus.0)
                    .map(Self::from_raw)
                    .map_err(|_| ());
            }
            #[cfg(feature = "integer-malachite")]
            {
                let (g, s, _) = ExtendedGcd::extended_gcd((*self.0).clone(), (*modulus.0).clone());
                if g != 1u32 {
                    return Err(());
                }
                return Ok(Self::from_raw(s.mod_op((*modulus.0).clone())));
            }
        }

        #[inline]
        pub fn significant_bits(&self) -> u64 {
            #[cfg(feature = "integer-gmp")]
            return u64::from(self.0.significant_bits());
            #[cfg(feature = "integer-malachite")]
            return SignificantBits::significant_bits(&*self.0);
        }

        /// Add `b * c` in place. With GMP this maps to its fused add-multiply operation and does
        /// not materialize the product.
        #[inline(always)]
        pub fn add_mul_assign(&mut self, b: &Self, c: &Self) {
            *self.0 += &*b.0 * &*c.0;
        }

        /// Subtract `b * c` in place without materializing the product.
        #[inline(always)]
        pub fn sub_mul_assign(&mut self, b: &Self, c: &Self) {
            *self.0 -= &*b.0 * &*c.0;
        }

        /// Accumulate a signed fixed-size product without allocating operand storage with GMP.
        #[inline(always)]
        pub(crate) fn fused_i128_product_assign(&mut self, b: i128, c: i128, subtract: bool) {
            #[cfg(feature = "integer-gmp")]
            {
                use rug::integer::MiniInteger;

                let b = MiniInteger::from(b);
                let c = MiniInteger::from(c);
                if subtract {
                    *self.0 -= &*b.borrow() * &*c.borrow();
                } else {
                    *self.0 += &*b.borrow() * &*c.borrow();
                }
            }
            #[cfg(feature = "integer-malachite")]
            {
                let c = Self::from(c);
                if subtract {
                    self.sub_i128_mul_assign(b, &c);
                } else {
                    self.add_i128_mul_assign(b, &c);
                }
            }
        }

        #[inline(always)]
        pub fn add_i64_mul_assign(&mut self, b: i64, c: &Self) {
            #[cfg(feature = "integer-gmp")]
            {
                *self.0 += &*c.0 * b;
            }
            #[cfg(feature = "integer-malachite")]
            {
                *self.0 += &*c.0 * RawMultiPrecisionInteger::from(b);
            }
        }

        #[inline(always)]
        pub fn sub_i64_mul_assign(&mut self, b: i64, c: &Self) {
            #[cfg(feature = "integer-gmp")]
            {
                *self.0 -= &*c.0 * b;
            }
            #[cfg(feature = "integer-malachite")]
            {
                *self.0 -= &*c.0 * RawMultiPrecisionInteger::from(b);
            }
        }

        #[inline(always)]
        pub fn add_i128_mul_assign(&mut self, b: i128, c: &Self) {
            #[cfg(feature = "integer-gmp")]
            {
                *self.0 += &*c.0 * b;
            }
            #[cfg(feature = "integer-malachite")]
            {
                *self.0 += &*c.0 * RawMultiPrecisionInteger::from(b);
            }
        }

        #[inline(always)]
        pub fn sub_i128_mul_assign(&mut self, b: i128, c: &Self) {
            #[cfg(feature = "integer-gmp")]
            {
                *self.0 -= &*c.0 * b;
            }
            #[cfg(feature = "integer-malachite")]
            {
                *self.0 -= &*c.0 * RawMultiPrecisionInteger::from(b);
            }
        }

        #[inline]
        pub fn pow(self, e: u32) -> Self {
            #[cfg(feature = "integer-gmp")]
            {
                use rug::ops::Pow;
                return Self::from_raw(self.into_raw().pow(e));
            }
            #[cfg(feature = "integer-malachite")]
            {
                return Self::from_raw(MalachitePow::pow(self.into_raw(), u64::from(e)));
            }
        }

        #[inline]
        pub fn abs(self) -> Self {
            Self::from_raw(self.into_raw().abs())
        }

        #[inline]
        pub fn is_negative(&self) -> bool {
            *self.0 < 0
        }

        #[inline]
        pub fn as_abs(&self) -> Self {
            Self::from_raw((*self.0).clone().abs())
        }

        #[inline]
        pub fn is_zero(&self) -> bool {
            *self.0 == 0
        }

        fn rem_trunc(lhs: RawMultiPrecisionInteger, rhs: RawMultiPrecisionInteger) -> Self {
            #[cfg(feature = "integer-gmp")]
            {
                let mut lhs = lhs;
                lhs %= rhs;
                return Self::from_raw(lhs);
            }
            #[cfg(feature = "integer-malachite")]
            {
                let q = lhs.clone() / rhs.clone();
                return Self::from_raw(lhs - q * rhs);
            }
        }

        #[inline]
        fn shl_raw(value: RawMultiPrecisionInteger, rhs: u64) -> RawMultiPrecisionInteger {
            #[cfg(feature = "integer-gmp")]
            return value << usize::try_from(rhs).expect("shift amount does not fit in usize");
            #[cfg(feature = "integer-malachite")]
            return value << rhs;
        }

        #[inline]
        fn shr_raw(value: RawMultiPrecisionInteger, rhs: u64) -> RawMultiPrecisionInteger {
            #[cfg(feature = "integer-gmp")]
            return value >> usize::try_from(rhs).expect("shift amount does not fit in usize");
            #[cfg(feature = "integer-malachite")]
            return value >> rhs;
        }
    }

    impl Display for MultiPrecisionInteger {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            Display::fmt(&*self.0, f)
        }
    }

    impl Debug for MultiPrecisionInteger {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            Debug::fmt(&*self.0, f)
        }
    }

    impl UpperHex for MultiPrecisionInteger {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            UpperHex::fmt(&*self.0, f)
        }
    }

    impl FromStr for MultiPrecisionInteger {
        type Err = ParseMultiPrecisionIntegerError;

        fn from_str(s: &str) -> Result<Self, Self::Err> {
            RawMultiPrecisionInteger::from_str(s)
                .map(Self::from_raw)
                .map_err(|_| ParseMultiPrecisionIntegerError)
        }
    }

    macro_rules! impl_from_primitive {
        ($($t:ty),* $(,)?) => {
            $(
                impl From<$t> for MultiPrecisionInteger {
                    #[inline]
                    fn from(value: $t) -> Self {
                        #[cfg(feature = "integer-gmp")]
                        {
                            use rug::Assign;

                            let mut result = Self::default();
                            result.0.assign(value);
                            result
                        }
                        #[cfg(feature = "integer-malachite")]
                        {
                            Self::from_raw(RawMultiPrecisionInteger::from(value))
                        }
                    }
                }
            )*
        };
    }

    impl_from_primitive!(
        i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
    );

    impl From<RawMultiPrecisionInteger> for MultiPrecisionInteger {
        #[inline]
        fn from(value: RawMultiPrecisionInteger) -> Self {
            Self::from_raw(value)
        }
    }

    impl From<MultiPrecisionInteger> for RawMultiPrecisionInteger {
        #[inline]
        fn from(value: MultiPrecisionInteger) -> Self {
            value.into_raw()
        }
    }

    macro_rules! impl_cmp_primitive {
        ($($t:ty),* $(,)?) => {
            $(
                impl PartialEq<$t> for MultiPrecisionInteger {
                    #[inline]
                    fn eq(&self, other: &$t) -> bool {
                        *self.0 == RawMultiPrecisionInteger::from(*other)
                    }
                }

                impl PartialEq<MultiPrecisionInteger> for $t {
                    #[inline]
                    fn eq(&self, other: &MultiPrecisionInteger) -> bool {
                        RawMultiPrecisionInteger::from(*self) == *other.0
                    }
                }

                impl PartialOrd<$t> for MultiPrecisionInteger {
                    #[inline]
                    fn partial_cmp(&self, other: &$t) -> Option<std::cmp::Ordering> {
                        (*self.0).partial_cmp(&RawMultiPrecisionInteger::from(*other))
                    }
                }

                impl PartialOrd<MultiPrecisionInteger> for $t {
                    #[inline]
                    fn partial_cmp(&self, other: &MultiPrecisionInteger) -> Option<std::cmp::Ordering> {
                        RawMultiPrecisionInteger::from(*self).partial_cmp(&*other.0)
                    }
                }
            )*
        };
    }

    impl_cmp_primitive!(i32, i64, i128, u32, u64, u128);

    macro_rules! impl_bin_op {
        ($trait:ident, $method:ident, $assign_trait:ident, $assign_method:ident) => {
            impl $trait for MultiPrecisionInteger {
                type Output = Self;

                #[inline]
                fn $method(self, rhs: Self) -> Self::Output {
                    Self::from_raw(self.into_raw().$method(rhs.into_raw()))
                }
            }

            impl<'a> $trait<&'a MultiPrecisionInteger> for MultiPrecisionInteger {
                type Output = Self;

                #[inline]
                fn $method(self, rhs: &'a MultiPrecisionInteger) -> Self::Output {
                    Self::from_raw(self.into_raw().$method(&*rhs.0))
                }
            }

            impl $trait<MultiPrecisionInteger> for &MultiPrecisionInteger {
                type Output = MultiPrecisionInteger;

                #[inline]
                fn $method(self, rhs: MultiPrecisionInteger) -> Self::Output {
                    MultiPrecisionInteger::from_raw((&*self.0).$method(rhs.into_raw()))
                }
            }

            impl<'a> $trait<&'a MultiPrecisionInteger> for &MultiPrecisionInteger {
                type Output = MultiPrecisionInteger;

                #[inline]
                fn $method(self, rhs: &'a MultiPrecisionInteger) -> Self::Output {
                    #[cfg(feature = "integer-gmp")]
                    {
                        use rug::Assign;

                        let mut result = MultiPrecisionInteger::default();
                        result.0.assign((&*self.0).$method(&*rhs.0));
                        result
                    }
                    #[cfg(feature = "integer-malachite")]
                    {
                        MultiPrecisionInteger::from_raw(RawMultiPrecisionInteger::from(
                            (&*self.0).$method(&*rhs.0),
                        ))
                    }
                }
            }

            impl $assign_trait<MultiPrecisionInteger> for MultiPrecisionInteger {
                #[inline]
                fn $assign_method(&mut self, rhs: MultiPrecisionInteger) {
                    (*self.0).$assign_method(rhs.into_raw());
                }
            }

            impl<'a> $assign_trait<&'a MultiPrecisionInteger> for MultiPrecisionInteger {
                #[inline]
                fn $assign_method(&mut self, rhs: &'a MultiPrecisionInteger) {
                    (*self.0).$assign_method(&*rhs.0);
                }
            }
        };
    }

    impl_bin_op!(Add, add, AddAssign, add_assign);
    impl_bin_op!(Sub, sub, SubAssign, sub_assign);
    impl_bin_op!(Mul, mul, MulAssign, mul_assign);
    impl_bin_op!(Div, div, DivAssign, div_assign);

    macro_rules! impl_owned_primitive_ops {
        ($($t:ty),* $(,)?) => {
            $(
                impl Add<$t> for MultiPrecisionInteger {
                    type Output = Self;

                    #[inline]
                    fn add(self, rhs: $t) -> Self::Output {
                        #[cfg(feature = "integer-gmp")]
                        {
                            Self::from_raw(self.into_raw() + rhs)
                        }
                        #[cfg(feature = "integer-malachite")]
                        {
                            self + Self::from(rhs)
                        }
                    }
                }

                impl Add<MultiPrecisionInteger> for $t {
                    type Output = MultiPrecisionInteger;

                    #[inline]
                    fn add(self, rhs: MultiPrecisionInteger) -> Self::Output {
                        rhs + self
                    }
                }

                impl Sub<$t> for MultiPrecisionInteger {
                    type Output = Self;

                    #[inline]
                    fn sub(self, rhs: $t) -> Self::Output {
                        #[cfg(feature = "integer-gmp")]
                        {
                            Self::from_raw(self.into_raw() - rhs)
                        }
                        #[cfg(feature = "integer-malachite")]
                        {
                            self - Self::from(rhs)
                        }
                    }
                }

                impl Sub<MultiPrecisionInteger> for $t {
                    type Output = MultiPrecisionInteger;

                    #[inline]
                    fn sub(self, rhs: MultiPrecisionInteger) -> Self::Output {
                        MultiPrecisionInteger::from(self) - rhs
                    }
                }

                impl Mul<$t> for MultiPrecisionInteger {
                    type Output = Self;

                    #[inline]
                    fn mul(self, rhs: $t) -> Self::Output {
                        #[cfg(feature = "integer-gmp")]
                        {
                            Self::from_raw(self.into_raw() * rhs)
                        }
                        #[cfg(feature = "integer-malachite")]
                        {
                            self * Self::from(rhs)
                        }
                    }
                }

                impl Mul<MultiPrecisionInteger> for $t {
                    type Output = MultiPrecisionInteger;

                    #[inline]
                    fn mul(self, rhs: MultiPrecisionInteger) -> Self::Output {
                        rhs * self
                    }
                }

                impl Div<$t> for MultiPrecisionInteger {
                    type Output = Self;

                    #[inline]
                    fn div(self, rhs: $t) -> Self::Output {
                        #[cfg(feature = "integer-gmp")]
                        {
                            Self::from_raw(self.into_raw() / rhs)
                        }
                        #[cfg(feature = "integer-malachite")]
                        {
                            self / Self::from(rhs)
                        }
                    }
                }

                impl Div<MultiPrecisionInteger> for $t {
                    type Output = MultiPrecisionInteger;

                    #[inline]
                    fn div(self, rhs: MultiPrecisionInteger) -> Self::Output {
                        MultiPrecisionInteger::from(self) / rhs
                    }
                }

                impl BitAnd<$t> for MultiPrecisionInteger {
                    type Output = Self;

                    #[inline]
                    fn bitand(self, rhs: $t) -> Self::Output {
                        self & Self::from(rhs)
                    }
                }

                impl BitAnd<MultiPrecisionInteger> for $t {
                    type Output = MultiPrecisionInteger;

                    #[inline]
                    fn bitand(self, rhs: MultiPrecisionInteger) -> Self::Output {
                        MultiPrecisionInteger::from(self) & rhs
                    }
                }

                impl AddAssign<$t> for MultiPrecisionInteger {
                    #[inline]
                    fn add_assign(&mut self, rhs: $t) {
                        #[cfg(feature = "integer-gmp")]
                        self.0.add_assign(rhs);
                        #[cfg(feature = "integer-malachite")]
                        self.0.add_assign(RawMultiPrecisionInteger::from(rhs));
                    }
                }

                impl SubAssign<$t> for MultiPrecisionInteger {
                    #[inline]
                    fn sub_assign(&mut self, rhs: $t) {
                        #[cfg(feature = "integer-gmp")]
                        self.0.sub_assign(rhs);
                        #[cfg(feature = "integer-malachite")]
                        self.0.sub_assign(RawMultiPrecisionInteger::from(rhs));
                    }
                }

                impl MulAssign<$t> for MultiPrecisionInteger {
                    #[inline]
                    fn mul_assign(&mut self, rhs: $t) {
                        #[cfg(feature = "integer-gmp")]
                        self.0.mul_assign(rhs);
                        #[cfg(feature = "integer-malachite")]
                        self.0.mul_assign(RawMultiPrecisionInteger::from(rhs));
                    }
                }

                impl DivAssign<$t> for MultiPrecisionInteger {
                    #[inline]
                    fn div_assign(&mut self, rhs: $t) {
                        #[cfg(feature = "integer-gmp")]
                        self.0.div_assign(rhs);
                        #[cfg(feature = "integer-malachite")]
                        self.0.div_assign(RawMultiPrecisionInteger::from(rhs));
                    }
                }

                impl BitAndAssign<$t> for MultiPrecisionInteger {
                    #[inline]
                    fn bitand_assign(&mut self, rhs: $t) {
                        #[cfg(feature = "integer-gmp")]
                        self.0.bitand_assign(rhs);
                        #[cfg(feature = "integer-malachite")]
                        (*self.0)
                            .bitand_assign(RawMultiPrecisionInteger::from(rhs));
                    }
                }
            )*
        };
    }

    impl_owned_primitive_ops!(i64, i128, u32, u64, u128);

    macro_rules! impl_owned_ref_primitive_ops {
        ($($t:ty),* $(,)?) => {
            $(
                impl<'a> Add<&'a $t> for MultiPrecisionInteger {
                    type Output = Self;

                    #[inline]
                    fn add(self, rhs: &'a $t) -> Self::Output {
                        self + *rhs
                    }
                }

                impl<'a> Sub<&'a $t> for MultiPrecisionInteger {
                    type Output = Self;

                    #[inline]
                    fn sub(self, rhs: &'a $t) -> Self::Output {
                        self - *rhs
                    }
                }

                impl<'a> Mul<&'a $t> for MultiPrecisionInteger {
                    type Output = Self;

                    #[inline]
                    fn mul(self, rhs: &'a $t) -> Self::Output {
                        self * *rhs
                    }
                }

                impl<'a> Div<&'a $t> for MultiPrecisionInteger {
                    type Output = Self;

                    #[inline]
                    fn div(self, rhs: &'a $t) -> Self::Output {
                        self / *rhs
                    }
                }
            )*
        };
    }

    impl_owned_ref_primitive_ops!(i64, i128);

    macro_rules! impl_ref_primitive_ops {
        ($($t:ty),* $(,)?) => {
            $(
                impl<'a> Add<&'a MultiPrecisionInteger> for $t {
                    type Output = MultiPrecisionInteger;

                    #[inline]
                    fn add(self, rhs: &'a MultiPrecisionInteger) -> Self::Output {
                        MultiPrecisionInteger::from(self) + rhs
                    }
                }

                impl Add<$t> for &MultiPrecisionInteger {
                    type Output = MultiPrecisionInteger;

                    #[inline]
                    fn add(self, rhs: $t) -> Self::Output {
                        self + &MultiPrecisionInteger::from(rhs)
                    }
                }

                impl<'a> Sub<&'a MultiPrecisionInteger> for $t {
                    type Output = MultiPrecisionInteger;

                    #[inline]
                    fn sub(self, rhs: &'a MultiPrecisionInteger) -> Self::Output {
                        MultiPrecisionInteger::from(self) - rhs
                    }
                }

                impl Sub<$t> for &MultiPrecisionInteger {
                    type Output = MultiPrecisionInteger;

                    #[inline]
                    fn sub(self, rhs: $t) -> Self::Output {
                        self - &MultiPrecisionInteger::from(rhs)
                    }
                }

                impl<'a> Mul<&'a MultiPrecisionInteger> for $t {
                    type Output = MultiPrecisionInteger;

                    #[inline]
                    fn mul(self, rhs: &'a MultiPrecisionInteger) -> Self::Output {
                        #[cfg(feature = "integer-gmp")]
                        { rhs * self }
                        #[cfg(feature = "integer-malachite")]
                        { MultiPrecisionInteger::from(self) * rhs }
                    }
                }

                impl Mul<$t> for &MultiPrecisionInteger {
                    type Output = MultiPrecisionInteger;

                    #[inline]
                    fn mul(self, rhs: $t) -> Self::Output {
                        #[cfg(feature = "integer-gmp")]
                        {
                            use rug::Assign;

                            let mut result = MultiPrecisionInteger::default();
                            result.0.assign(&*self.0 * rhs);
                            result
                        }
                        #[cfg(feature = "integer-malachite")]
                        {
                            self * &MultiPrecisionInteger::from(rhs)
                        }
                    }
                }

                impl<'a> Div<&'a MultiPrecisionInteger> for $t {
                    type Output = MultiPrecisionInteger;

                    #[inline]
                    fn div(self, rhs: &'a MultiPrecisionInteger) -> Self::Output {
                        MultiPrecisionInteger::from(self) / rhs
                    }
                }

                impl Div<$t> for &MultiPrecisionInteger {
                    type Output = MultiPrecisionInteger;

                    #[inline]
                    fn div(self, rhs: $t) -> Self::Output {
                        self / &MultiPrecisionInteger::from(rhs)
                    }
                }

                impl<'a> BitAnd<&'a MultiPrecisionInteger> for $t {
                    type Output = MultiPrecisionInteger;

                    #[inline]
                    fn bitand(self, rhs: &'a MultiPrecisionInteger) -> Self::Output {
                        MultiPrecisionInteger::from(self) & rhs
                    }
                }

                impl BitAnd<$t> for &MultiPrecisionInteger {
                    type Output = MultiPrecisionInteger;

                    #[inline]
                    fn bitand(self, rhs: $t) -> Self::Output {
                        self & &MultiPrecisionInteger::from(rhs)
                    }
                }
            )*
        };
    }

    impl_ref_primitive_ops!(i64, i128);

    macro_rules! impl_ref_ref_primitive_ops {
        ($($t:ty),* $(,)?) => {
            $(
                impl<'a, 'b> Add<&'a MultiPrecisionInteger> for &'b $t {
                    type Output = MultiPrecisionInteger;

                    #[inline]
                    fn add(self, rhs: &'a MultiPrecisionInteger) -> Self::Output {
                        MultiPrecisionInteger::from(*self) + rhs
                    }
                }

                impl<'a, 'b> Sub<&'a MultiPrecisionInteger> for &'b $t {
                    type Output = MultiPrecisionInteger;

                    #[inline]
                    fn sub(self, rhs: &'a MultiPrecisionInteger) -> Self::Output {
                        MultiPrecisionInteger::from(*self) - rhs
                    }
                }

                impl<'a, 'b> Mul<&'a MultiPrecisionInteger> for &'b $t {
                    type Output = MultiPrecisionInteger;

                    #[inline]
                    fn mul(self, rhs: &'a MultiPrecisionInteger) -> Self::Output {
                        *self * rhs
                    }
                }

                impl<'a, 'b> Div<&'a MultiPrecisionInteger> for &'b $t {
                    type Output = MultiPrecisionInteger;

                    #[inline]
                    fn div(self, rhs: &'a MultiPrecisionInteger) -> Self::Output {
                        MultiPrecisionInteger::from(*self) / rhs
                    }
                }

                impl<'a, 'b> Mul<&'a $t> for &'b MultiPrecisionInteger {
                    type Output = MultiPrecisionInteger;

                    #[inline]
                    fn mul(self, rhs: &'a $t) -> Self::Output {
                        self * *rhs
                    }
                }
            )*
        };
    }

    impl_ref_ref_primitive_ops!(i64, i128);

    impl BitAnd for MultiPrecisionInteger {
        type Output = Self;

        #[inline]
        fn bitand(self, rhs: Self) -> Self::Output {
            Self::from_raw(self.into_raw() & rhs.into_raw())
        }
    }

    impl<'a> BitAnd<&'a MultiPrecisionInteger> for MultiPrecisionInteger {
        type Output = Self;

        #[inline]
        fn bitand(self, rhs: &'a MultiPrecisionInteger) -> Self::Output {
            Self::from_raw(self.into_raw() & &*rhs.0)
        }
    }

    impl BitAnd<MultiPrecisionInteger> for &MultiPrecisionInteger {
        type Output = MultiPrecisionInteger;

        #[inline]
        fn bitand(self, rhs: MultiPrecisionInteger) -> Self::Output {
            MultiPrecisionInteger::from_raw((&*self.0) & rhs.into_raw())
        }
    }

    impl<'a> BitAnd<&'a MultiPrecisionInteger> for &MultiPrecisionInteger {
        type Output = MultiPrecisionInteger;

        #[inline]
        fn bitand(self, rhs: &'a MultiPrecisionInteger) -> Self::Output {
            MultiPrecisionInteger::from_raw(RawMultiPrecisionInteger::from((&*self.0) & &*rhs.0))
        }
    }

    impl BitAndAssign<MultiPrecisionInteger> for MultiPrecisionInteger {
        #[inline]
        fn bitand_assign(&mut self, rhs: MultiPrecisionInteger) {
            self.0.bitand_assign(rhs.into_raw());
        }
    }

    impl<'a> BitAndAssign<&'a MultiPrecisionInteger> for MultiPrecisionInteger {
        #[inline]
        fn bitand_assign(&mut self, rhs: &'a MultiPrecisionInteger) {
            self.0.bitand_assign(&*rhs.0);
        }
    }

    impl Neg for MultiPrecisionInteger {
        type Output = Self;

        #[inline]
        fn neg(self) -> Self::Output {
            Self::from_raw(-self.into_raw())
        }
    }

    impl Neg for &MultiPrecisionInteger {
        type Output = MultiPrecisionInteger;

        #[inline]
        fn neg(self) -> Self::Output {
            MultiPrecisionInteger::from_raw(RawMultiPrecisionInteger::from(-&*self.0))
        }
    }

    impl Rem for MultiPrecisionInteger {
        type Output = Self;

        #[inline]
        fn rem(self, rhs: Self) -> Self::Output {
            Self::rem_trunc(self.into_raw(), rhs.into_raw())
        }
    }

    impl<'a> Rem<&'a MultiPrecisionInteger> for MultiPrecisionInteger {
        type Output = Self;

        #[inline]
        fn rem(self, rhs: &'a MultiPrecisionInteger) -> Self::Output {
            #[cfg(feature = "integer-gmp")]
            {
                let mut remainder = self;
                remainder %= rhs;
                return remainder;
            }
            #[cfg(feature = "integer-malachite")]
            {
                Self::rem_trunc(self.into_raw(), (*rhs.0).clone())
            }
        }
    }

    impl RemAssign for MultiPrecisionInteger {
        #[inline]
        fn rem_assign(&mut self, rhs: Self) {
            #[cfg(feature = "integer-gmp")]
            {
                *self.0 %= rhs.into_raw();
            }
            #[cfg(feature = "integer-malachite")]
            {
                *self = self.clone() % rhs;
            }
        }
    }

    impl<'a> RemAssign<&'a MultiPrecisionInteger> for MultiPrecisionInteger {
        #[inline]
        fn rem_assign(&mut self, rhs: &'a MultiPrecisionInteger) {
            #[cfg(feature = "integer-gmp")]
            {
                *self.0 %= &*rhs.0;
            }
            #[cfg(feature = "integer-malachite")]
            {
                *self = self.clone() % rhs;
            }
        }
    }

    impl Shl<u32> for MultiPrecisionInteger {
        type Output = Self;

        #[inline]
        fn shl(self, rhs: u32) -> Self::Output {
            Self::from_raw(MultiPrecisionInteger::shl_raw(
                self.into_raw(),
                u64::from(rhs),
            ))
        }
    }

    impl Shl<usize> for MultiPrecisionInteger {
        type Output = Self;

        #[inline]
        fn shl(self, rhs: usize) -> Self::Output {
            Self::from_raw(MultiPrecisionInteger::shl_raw(
                self.into_raw(),
                u64::try_from(rhs).expect("shift amount does not fit in u64"),
            ))
        }
    }

    impl Shl<usize> for &MultiPrecisionInteger {
        type Output = MultiPrecisionInteger;

        #[inline]
        fn shl(self, rhs: usize) -> Self::Output {
            MultiPrecisionInteger::from_raw(MultiPrecisionInteger::shl_raw(
                (*self.0).clone(),
                u64::try_from(rhs).expect("shift amount does not fit in u64"),
            ))
        }
    }

    impl Shr<u32> for MultiPrecisionInteger {
        type Output = Self;

        #[inline]
        fn shr(self, rhs: u32) -> Self::Output {
            Self::from_raw(MultiPrecisionInteger::shr_raw(
                self.into_raw(),
                u64::from(rhs),
            ))
        }
    }

    impl Shr<u32> for &MultiPrecisionInteger {
        type Output = MultiPrecisionInteger;

        #[inline]
        fn shr(self, rhs: u32) -> Self::Output {
            MultiPrecisionInteger::from_raw(MultiPrecisionInteger::shr_raw(
                (*self.0).clone(),
                u64::from(rhs),
            ))
        }
    }

    impl Shl<u64> for MultiPrecisionInteger {
        type Output = Self;

        #[inline]
        fn shl(self, rhs: u64) -> Self::Output {
            Self::from_raw(MultiPrecisionInteger::shl_raw(self.into_raw(), rhs))
        }
    }

    impl Shr<usize> for MultiPrecisionInteger {
        type Output = Self;

        #[inline]
        fn shr(self, rhs: usize) -> Self::Output {
            Self::from_raw(MultiPrecisionInteger::shr_raw(
                self.into_raw(),
                u64::try_from(rhs).expect("shift amount does not fit in u64"),
            ))
        }
    }

    impl Shr<usize> for &MultiPrecisionInteger {
        type Output = MultiPrecisionInteger;

        #[inline]
        fn shr(self, rhs: usize) -> Self::Output {
            MultiPrecisionInteger::from_raw(MultiPrecisionInteger::shr_raw(
                (*self.0).clone(),
                u64::try_from(rhs).expect("shift amount does not fit in u64"),
            ))
        }
    }

    #[cfg(all(feature = "integer-malachite", feature = "bincode"))]
    pub(crate) fn to_be_bytes(value: &MultiPrecisionInteger) -> Vec<u8> {
        value.to_string().into_bytes()
    }

    #[cfg(all(feature = "integer-malachite", feature = "bincode"))]
    pub(crate) fn from_be_bytes(bytes: &[u8]) -> Result<MultiPrecisionInteger, &'static str> {
        std::str::from_utf8(bytes)
            .ok()
            .and_then(|s| s.parse::<MultiPrecisionInteger>().ok())
            .ok_or("Failed to parse large integer")
    }

    #[cfg(feature = "integer-malachite")]
    pub(crate) struct BackendRandState {
        rng: rand::rngs::ThreadRng,
    }

    #[cfg(feature = "integer-malachite")]
    impl BackendRandState {
        pub(crate) fn new(_seed: u128) -> Self {
            Self { rng: rand::rng() }
        }

        pub(crate) fn below(&mut self, modulus: &MultiPrecisionInteger) -> MultiPrecisionInteger {
            use rand::Rng;

            if let Some(m) = modulus.to_u128() {
                MultiPrecisionInteger::from(self.rng.random_range(0..m))
            } else {
                MultiPrecisionInteger::from(self.rng.random::<u128>()).rem_euc(modulus.clone())
            }
        }
    }

    #[cfg(all(feature = "integer-gmp", feature = "bincode"))]
    pub(crate) fn to_be_bytes(value: &MultiPrecisionInteger) -> Vec<u8> {
        (*value.0).to_digits::<u8>(rug::integer::Order::MsfBe)
    }

    #[cfg(all(feature = "integer-gmp", feature = "bincode"))]
    pub(crate) fn from_be_bytes(bytes: &[u8]) -> Result<MultiPrecisionInteger, &'static str> {
        Ok(MultiPrecisionInteger::from_raw(rug::Integer::from_digits(
            bytes,
            rug::integer::Order::MsfBe,
        )))
    }

    #[cfg(feature = "integer-gmp")]
    pub(crate) struct BackendRandState(rug::rand::RandState<'static>);

    #[cfg(feature = "integer-gmp")]
    impl BackendRandState {
        pub(crate) fn new(seed: u128) -> Self {
            let mut state = rug::rand::RandState::new();
            state.seed(&rug::Integer::from(seed));
            Self(state)
        }

        pub(crate) fn below(&mut self, modulus: &MultiPrecisionInteger) -> MultiPrecisionInteger {
            MultiPrecisionInteger::from_raw((*modulus.0).clone().random_below(&mut self.0))
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn primitive_products_match_raw_backend() {
            let values = [
                i128::MIN,
                i128::MIN + 1,
                -(1i128 << 95),
                i64::MIN as i128,
                -1,
                0,
                1,
                i64::MAX as i128,
                1i128 << 95,
                i128::MAX,
            ];
            for left in values {
                for right in values {
                    let expected = RawMultiPrecisionInteger::from(left)
                        * RawMultiPrecisionInteger::from(right);
                    assert_eq!(
                        MultiPrecisionInteger::from_i128_product(left, right).as_raw(),
                        &expected
                    );
                }
            }
            let large = (MultiPrecisionInteger::from(1) << 300usize) - 17i64;
            for value in values {
                let expected = large.as_raw() * RawMultiPrecisionInteger::from(value);
                assert_eq!((&large * value).as_raw(), &expected);
                assert_eq!((value * &large).as_raw(), &expected);
                assert_eq!((&large * &value).as_raw(), &expected);
                assert_eq!((&value * &large).as_raw(), &expected);
            }
            for value in [i64::MIN, -1, 0, 1, i64::MAX] {
                let expected = large.as_raw() * RawMultiPrecisionInteger::from(value);
                assert_eq!((&large * value).as_raw(), &expected);
                assert_eq!((value * &large).as_raw(), &expected);
                assert_eq!((&large * &value).as_raw(), &expected);
                assert_eq!((&value * &large).as_raw(), &expected);
            }
        }

        #[test]
        fn mod_u_matches_euclidean_remainder() {
            let large = (MultiPrecisionInteger::from(1) << 1024usize)
                + MultiPrecisionInteger::from(0xdead_beefu32);
            let values = [
                MultiPrecisionInteger::from(0),
                MultiPrecisionInteger::from(23),
                MultiPrecisionInteger::from(-23),
                large.clone(),
                -large,
            ];
            let moduli = [1, 2, 3, 17, 2_147_483_647, u32::MAX];

            for value in values {
                for modulus in moduli {
                    let expected = value
                        .rem_euc(MultiPrecisionInteger::from(modulus))
                        .to_u64()
                        .unwrap() as u32;
                    assert_eq!(value.mod_u(modulus), expected, "{value} mod {modulus}");
                }
            }
        }

        #[test]
        fn mod_u_returns_positive_representative_for_negative_input() {
            assert_eq!(MultiPrecisionInteger::from(-23).mod_u(10), 7);
        }

        #[test]
        fn mod_u64_matches_euclidean_remainder() {
            let large = (MultiPrecisionInteger::from(1) << 1024usize)
                + MultiPrecisionInteger::from(0xdead_beefu32);
            let values = [
                MultiPrecisionInteger::from(0),
                MultiPrecisionInteger::from(23),
                MultiPrecisionInteger::from(-23),
                large.clone(),
                -large,
            ];
            let moduli = [
                1,
                2,
                3,
                17,
                2_147_483_647,
                18_346_744_073_709_552_031,
                u64::MAX,
            ];

            for value in values {
                for modulus in moduli {
                    let expected = value
                        .rem_euc(MultiPrecisionInteger::from(modulus))
                        .to_u64()
                        .unwrap();
                    assert_eq!(value.mod_u64(modulus), expected, "{value} mod {modulus}");
                }
            }
        }

        #[test]
        fn mod_u64_returns_positive_representative_for_negative_input() {
            assert_eq!(MultiPrecisionInteger::from(-23).mod_u64(10), 7);
        }

        #[test]
        fn truncating_remainder_owned_and_in_place_agree() {
            let large = (MultiPrecisionInteger::from(1) << 521usize)
                + MultiPrecisionInteger::from(0xdead_beefu32);
            let values = [large.clone(), -large, MultiPrecisionInteger::from(-23)];
            let divisors = [
                (MultiPrecisionInteger::from(1) << 193usize) + MultiPrecisionInteger::from(17),
                MultiPrecisionInteger::from(-10),
            ];

            for value in values {
                for divisor in &divisors {
                    let quotient = value.clone() / divisor.clone();
                    let expected = value.clone() - quotient * divisor;
                    let owned = value.clone() % divisor.clone();
                    let borrowed = value.clone() % divisor;
                    let mut assigned_owned = value.clone();
                    assigned_owned %= divisor.clone();
                    let mut assigned_borrowed = value.clone();
                    assigned_borrowed %= divisor;

                    assert_eq!(owned, expected);
                    assert_eq!(borrowed, expected);
                    assert_eq!(assigned_owned, expected);
                    assert_eq!(assigned_borrowed, expected);
                }
            }
        }

        #[test]
        fn owned_numerator_borrowed_divisor_assigns_truncating_remainder() {
            let large = (MultiPrecisionInteger::from(1) << 521usize)
                + MultiPrecisionInteger::from(0xdead_beefu32);
            let divisors = [
                (MultiPrecisionInteger::from(1) << 193usize) + MultiPrecisionInteger::from(17),
                MultiPrecisionInteger::from(-10),
            ];
            let mut remainder =
                (MultiPrecisionInteger::from(1) << 1024usize) + MultiPrecisionInteger::from(1);

            for numerator in [
                MultiPrecisionInteger::default(),
                large.clone(),
                -large,
                MultiPrecisionInteger::from(-230),
            ] {
                for divisor in &divisors {
                    let expected = numerator.div_rem_ref(divisor);
                    let quotient = numerator
                        .clone()
                        .div_rem_owned_ref_assign(divisor, &mut remainder);
                    assert_eq!(quotient, expected.0);
                    assert_eq!(remainder, expected.1);
                    assert_eq!(&quotient * divisor + &remainder, numerator);
                    assert!(remainder.as_abs() < divisor.as_abs());
                    assert!(
                        remainder.is_zero() || remainder.is_negative() == numerator.is_negative()
                    );
                }
            }
        }

        #[test]
        #[should_panic]
        fn mod_u_rejects_zero_modulus() {
            MultiPrecisionInteger::from(1).mod_u(0);
        }

        #[test]
        #[should_panic]
        fn mod_u64_rejects_zero_modulus() {
            MultiPrecisionInteger::from(1).mod_u64(0);
        }

        #[cfg(feature = "integer-gmp")]
        #[test]
        fn writable_limb_constructor_normalizes_sign_and_zero() {
            if gmp::NUMB_BITS != 64 || gmp::NAIL_BITS != 0 {
                return;
            }
            for (limbs, negative) in [
                (&[][..], false),
                (&[0][..], true),
                (&[1][..], false),
                (&[1][..], true),
                (&[u64::MAX, 0, 7][..], false),
                (&[u64::MAX, 0, 7, 0][..], true),
            ] {
                let actual = MultiPrecisionInteger::try_from_lsf_limbs(limbs, negative).unwrap();
                let mut expected =
                    RawMultiPrecisionInteger::from_digits(limbs, rug::integer::Order::Lsf);
                if negative {
                    expected = -expected;
                }
                assert_eq!(actual.as_raw(), &expected);
            }
        }

        #[cfg(feature = "integer-gmp")]
        #[test]
        fn large_integer_cache_is_bounded_and_reused() {
            LARGE_INTEGER_CACHE.with(|cache| cache.borrow_mut().clear());

            let values = (0..(LARGE_INTEGER_CACHE_SIZE + 8))
                .map(|shift| MultiPrecisionInteger::from(1) << (256 + shift))
                .collect::<Vec<_>>();
            drop(values);

            LARGE_INTEGER_CACHE
                .with(|cache| assert_eq!(cache.borrow().len(), LARGE_INTEGER_CACHE_SIZE));

            let recycled = MultiPrecisionInteger::default();
            assert!(recycled.as_raw().capacity() >= 256);
            LARGE_INTEGER_CACHE
                .with(|cache| assert_eq!(cache.borrow().len(), LARGE_INTEGER_CACHE_SIZE - 1));
        }

        #[cfg(feature = "integer-gmp")]
        #[test]
        fn recycled_values_are_zero_and_oversized_values_are_released() {
            LARGE_INTEGER_CACHE.with(|cache| cache.borrow_mut().clear());

            // Larger than the cacheable capacity: released rather than cached.
            drop(MultiPrecisionInteger::from(-1) << (LARGE_INTEGER_CACHE_MAX_BITS + 64));
            LARGE_INTEGER_CACHE.with(|cache| assert!(cache.borrow().is_empty()));

            // A value without an allocation is not cached either.
            drop(MultiPrecisionInteger::from_raw(
                RawMultiPrecisionInteger::new(),
            ));
            LARGE_INTEGER_CACHE.with(|cache| assert!(cache.borrow().is_empty()));

            drop(MultiPrecisionInteger::from(-3) << 1000usize);
            LARGE_INTEGER_CACHE.with(|cache| assert_eq!(cache.borrow().len(), 1));

            let recycled = MultiPrecisionInteger::default();
            assert_eq!(recycled.as_raw(), &RawMultiPrecisionInteger::ZERO);
            assert!(recycled.as_raw().capacity() >= 1000);
            LARGE_INTEGER_CACHE.with(|cache| assert!(cache.borrow().is_empty()));
            assert_eq!(
                recycled + MultiPrecisionInteger::from(5),
                MultiPrecisionInteger::from(5)
            );
        }

        #[test]
        fn integer_drop_releases_every_variant() {
            use crate::domains::integer::Integer;

            #[cfg(feature = "integer-gmp")]
            LARGE_INTEGER_CACHE.with(|cache| cache.borrow_mut().clear());

            let values = vec![
                Integer::Single(-7),
                Integer::from(i128::MAX),
                Integer::from(MultiPrecisionInteger::from(1) << 200usize),
                Integer::Single(3),
            ];
            assert!(matches!(values[2], Integer::Large(_)));
            drop(values);

            #[cfg(feature = "integer-gmp")]
            LARGE_INTEGER_CACHE.with(|cache| assert_eq!(cache.borrow().len(), 1));
        }

        #[cfg(feature = "integer-gmp")]
        #[test]
        fn into_raw_moves_the_value_out_without_recycling() {
            LARGE_INTEGER_CACHE.with(|cache| cache.borrow_mut().clear());

            let raw = (MultiPrecisionInteger::from(1) << 300usize).into_raw();
            assert_eq!(raw, RawMultiPrecisionInteger::from(1) << 300u32);
            LARGE_INTEGER_CACHE.with(|cache| assert!(cache.borrow().is_empty()));

            drop(MultiPrecisionInteger::from_raw(raw));
            LARGE_INTEGER_CACHE.with(|cache| assert_eq!(cache.borrow().len(), 1));
        }
    }
}

pub(crate) use implementation::{BackendRandState, Complete, RemRounding};
pub use implementation::{
    MultiPrecisionInteger, ParseMultiPrecisionIntegerError, RawMultiPrecisionInteger,
};

pub(crate) fn pow_ref_u32(base: &MultiPrecisionInteger, e: u32) -> MultiPrecisionInteger {
    base.clone().pow(e)
}

pub(crate) fn probably_prime(value: &MultiPrecisionInteger, reps: u32) -> Option<bool> {
    #[cfg(feature = "integer-gmp")]
    return Some(value.as_raw().is_probably_prime(reps) != rug::integer::IsPrime::No);
    #[cfg(feature = "integer-malachite")]
    {
        let _ = (value, reps);
        return None;
    }
}
#[cfg(feature = "integer-gmp")]
pub fn from_lsf_bytes(bytes: &[u8]) -> MultiPrecisionInteger {
    MultiPrecisionInteger::from_raw(rug::Integer::from_digits(bytes, rug::integer::Order::Lsf))
}

#[cfg(feature = "integer-malachite")]
pub fn from_lsf_bytes(bytes: &[u8]) -> MultiPrecisionInteger {
    let mut value = MultiPrecisionInteger::from(0u32);
    for &byte in bytes.iter().rev() {
        value = (value << 8usize) + u32::from(byte);
    }
    value
}
#[cfg(feature = "integer-gmp")]
pub fn write_lsf_bytes(value: &MultiPrecisionInteger, dest: &mut Vec<u8>) {
    let value = value.as_raw().as_abs();
    let num_digits = value.significant_digits::<u8>();
    let old_len = dest.len();
    dest.resize(old_len + num_digits, 0);
    value.write_digits(&mut dest[old_len..], rug::integer::Order::Lsf);
}

#[cfg(feature = "integer-malachite")]
pub fn write_lsf_bytes(value: &MultiPrecisionInteger, dest: &mut Vec<u8>) {
    let mut value = if value.is_negative() {
        -value.clone()
    } else {
        value.clone()
    };

    while !value.is_zero() {
        dest.push((value.clone() & 0xffu32).to_u64().unwrap() as u8);
        value = value >> 8usize;
    }
}
#[cfg(feature = "integer-gmp")]
pub fn lsf_byte_size(value: &MultiPrecisionInteger) -> usize {
    value.as_raw().significant_digits::<u8>()
}

#[cfg(feature = "integer-malachite")]
pub fn lsf_byte_size(value: &MultiPrecisionInteger) -> usize {
    value
        .significant_bits()
        .div_ceil(u64::from(u8::BITS))
        .try_into()
        .expect("large integer byte length does not fit in usize")
}
pub fn to_lsf_bytes(value: &MultiPrecisionInteger) -> Vec<u8> {
    let mut bytes = Vec::new();
    write_lsf_bytes(value, &mut bytes);
    bytes
}
#[cfg(feature = "integer-gmp")]
pub fn from_digits_radix(digits: &[u8], radix: u32, is_negative: bool) -> MultiPrecisionInteger {
    let mut value = rug::Integer::new();
    unsafe {
        value.assign_bytes_radix_unchecked(
            digits,
            i32::try_from(radix).expect("radix does not fit in i32"),
            is_negative,
        );
    }
    MultiPrecisionInteger::from_raw(value)
}

#[cfg(feature = "integer-malachite")]
pub fn from_digits_radix(digits: &[u8], radix: u32, is_negative: bool) -> MultiPrecisionInteger {
    let mut value = MultiPrecisionInteger::from(0u32);
    for &digit in digits {
        value *= radix;
        value += u32::from(digit);
    }

    if is_negative { -value } else { value }
}
#[cfg(feature = "bincode")]
pub(crate) use implementation::{from_be_bytes, to_be_bytes};
