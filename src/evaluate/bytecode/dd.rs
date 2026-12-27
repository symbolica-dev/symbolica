//! Double-double arithmetic on vectors of lanes.
//!
//! All kernels perform exactly the floating-point operations of
//! [`DoubleFloat`] (the error-free transformations of the `xprec` crate:
//! Joldes et al. Algorithm 6 for sums, Algorithm 12 with FMA for products,
//! the reciprocal of Algorithm 18 and Karp's square root), so that every
//! kernel, the scalar per-lane path and [`DoubleFloat`] itself produce
//! bitwise identical results. Rust never contracts or reassociates
//! floating-point operations, which keeps the transformations exact.

use crate::domains::float::{Complex, DoubleFloat, Numeric};

/// The smallest positive subnormal number, used by the square root.
const TINY: f64 = f64::from_bits(1);

/// The double-double with the parts produced by a kernel, which are
/// normalized or non-finite, as in [`DoubleFloat`].
#[inline]
pub(super) fn dd_from(parts: [f64; 2]) -> DoubleFloat {
    let [hi, lo] = parts;
    DoubleFloat::from(xprec::Df64::new_full(hi, lo))
}

/// The parts of a double-double.
#[inline]
pub(super) fn dd_parts(x: DoubleFloat) -> [f64; 2] {
    let x = x.into_inner();
    [x.hi(), x.lo()]
}

#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let ap = s - b;
    let bp = s - ap;
    let da = a - ap;
    let db = b - bp;
    (s, da + db)
}

#[inline(always)]
fn fast_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let z = s - a;
    (s, b - z)
}

#[inline(always)]
fn add_s(xh: f64, xl: f64, yh: f64, yl: f64) -> (f64, f64) {
    let (sh, sl) = two_sum(xh, yh);
    let (th, tl) = two_sum(xl, yl);
    let c = sl + th;
    let (vh, vl) = fast_two_sum(sh, c);
    let w = tl + vl;
    fast_two_sum(vh, w)
}

#[inline(always)]
fn mul_s(xh: f64, xl: f64, yh: f64, yl: f64) -> (f64, f64) {
    let ch = xh * yh;
    let cl = xh.mul_add(yh, -ch);
    let tl0 = xl * yl;
    let tl1 = xh.mul_add(yl, tl0);
    let cl2 = xl.mul_add(yh, tl1);
    let cl3 = cl + cl2;
    fast_two_sum(ch, cl3)
}

#[inline(always)]
fn recip_s(yh: f64, yl: f64) -> (f64, f64) {
    let th = 1.0 / yh;
    let rh = (-yh).mul_add(th, 1.0);
    let rl = -yl * th;
    let (eh, el) = fast_two_sum(rh, rl);
    let ch = eh * th;
    let cl = eh.mul_add(th, -ch);
    let cl3 = el.mul_add(th, cl);
    let (dh, dl) = fast_two_sum(ch, cl3);
    let (sh, sl) = fast_two_sum(th, dh);
    let v = dl + sl;
    fast_two_sum(sh, v)
}

/// The square root with the special cases of [`DoubleFloat`].
#[inline(always)]
fn sqrt_s(hi: f64, lo: f64) -> (f64, f64) {
    if !(hi > 0. && hi < f64::INFINITY) {
        return (hi.sqrt(), 0.);
    }
    let y0 = hi.sqrt();
    let enumer = (-y0).mul_add(y0, hi) + lo;
    let denom = y0 + y0 + TINY;
    let delta = enumer / denom;
    fast_two_sum(y0, delta)
}

/// Whether [`DoubleFloat::pow`] does not use binary exponentiation.
#[inline(always)]
fn pow_special_s(hi: f64, lo: f64) -> bool {
    hi.is_nan() || lo.is_nan() || hi.is_infinite() || (hi == 0. && lo == 0.)
}

/// `x^e` for `e >= 1` as [`DoubleFloat::pow`].
#[cold]
#[inline(never)]
pub(super) fn pow_fallback(x: [f64; 2], e: u64) -> [f64; 2] {
    dd_parts(dd_from(x).pow(e))
}

/// `1 / (re + i im)` as [`Complex::inv`].
#[cold]
#[inline(never)]
pub(super) fn cinv_fallback(re: [f64; 2], im: [f64; 2]) -> [[f64; 2]; 2] {
    let r = Complex::new(dd_from(re), dd_from(im)).inv();
    [dd_parts(r.re), dd_parts(r.im)]
}

/// A vector of [`DdLanes::LANES`] double-double values. In memory, a vector
/// at `p` has its high parts at `p[0..LANES]` and its low parts at
/// `p[w..w + LANES]`.
pub(super) trait DdLanes: Copy {
    const LANES: usize;
    type Mask: Copy;

    /// # Safety
    /// `p[0..LANES]` and `p[w..w + LANES]` must be readable.
    unsafe fn load(p: *const f64, w: usize) -> Self;
    /// # Safety
    /// `p[0..LANES]` and `p[w..w + LANES]` must be writable.
    unsafe fn store(self, p: *mut f64, w: usize);
    fn splat(hi: f64, lo: f64) -> Self;
    fn neg_if(self, negative: bool) -> Self;
    fn add(self, other: Self) -> Self;
    fn mul(self, other: Self) -> Self;
    fn recip(self) -> Self;
    fn sqrt(self) -> Self;
    fn abs(self) -> Self;
    /// Replace negative zero words by positive zeros, as a double-double
    /// multiplication by one does for a finite value.
    fn pos_zero(self) -> Self;
    /// The lanes that are zero, as [`DoubleFloat::is_fully_zero`].
    fn zero_mask(self) -> Self::Mask;
    fn and(a: Self::Mask, b: Self::Mask) -> Self::Mask;
    /// Select `t` where `m` is set and `f` elsewhere.
    fn select(m: Self::Mask, t: Self, f: Self) -> Self;
    fn bits(m: Self::Mask) -> u32;
    /// The lanes in which [`DoubleFloat::pow`] does not use binary exponentiation.
    fn pow_special(self) -> u32;
    /// The lanes in which the high part is not a normal number.
    fn not_normal(self) -> u32;
    fn lane(self, l: usize) -> [f64; 2];
    fn set_lane(&mut self, l: usize, v: [f64; 2]);
}

/// A portable vector of `W` lanes. With `W = 1`, it is the scalar path used
/// for lanes that diverge at a branch.
#[derive(Clone, Copy)]
pub(super) struct Portable<const W: usize> {
    hi: [f64; W],
    lo: [f64; W],
}

impl<const W: usize> Portable<W> {
    #[inline(always)]
    fn map2(self, other: Self, f: impl Fn(f64, f64, f64, f64) -> (f64, f64)) -> Self {
        let mut r = self;
        for l in 0..W {
            (r.hi[l], r.lo[l]) = f(self.hi[l], self.lo[l], other.hi[l], other.lo[l]);
        }
        r
    }

    #[inline(always)]
    fn map1(self, f: impl Fn(f64, f64) -> (f64, f64)) -> Self {
        let mut r = self;
        for l in 0..W {
            (r.hi[l], r.lo[l]) = f(self.hi[l], self.lo[l]);
        }
        r
    }

    #[inline(always)]
    fn lanes_where(self, f: impl Fn(f64, f64) -> bool) -> u32 {
        let mut m = 0;
        for l in 0..W {
            m |= (f(self.hi[l], self.lo[l]) as u32) << l;
        }
        m
    }
}

impl<const W: usize> DdLanes for Portable<W> {
    const LANES: usize = W;
    type Mask = u32;

    #[inline(always)]
    unsafe fn load(p: *const f64, w: usize) -> Self {
        let mut r = Portable {
            hi: [0.; W],
            lo: [0.; W],
        };
        for l in 0..W {
            unsafe {
                r.hi[l] = *p.add(l);
                r.lo[l] = *p.add(w + l);
            }
        }
        r
    }

    #[inline(always)]
    unsafe fn store(self, p: *mut f64, w: usize) {
        for l in 0..W {
            unsafe {
                *p.add(l) = self.hi[l];
                *p.add(w + l) = self.lo[l];
            }
        }
    }

    #[inline(always)]
    fn splat(hi: f64, lo: f64) -> Self {
        Portable {
            hi: [hi; W],
            lo: [lo; W],
        }
    }

    #[inline(always)]
    fn neg_if(self, negative: bool) -> Self {
        if negative {
            self.map1(|h, l| (-h, -l))
        } else {
            self
        }
    }

    #[inline(always)]
    fn add(self, other: Self) -> Self {
        self.map2(other, add_s)
    }

    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        self.map2(other, mul_s)
    }

    #[inline(always)]
    fn recip(self) -> Self {
        self.map1(recip_s)
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        self.map1(sqrt_s)
    }

    #[inline(always)]
    fn abs(self) -> Self {
        self.map1(|h, l| {
            if h.is_sign_negative() {
                (-h, -l)
            } else {
                (h, l)
            }
        })
    }

    #[inline(always)]
    fn pos_zero(self) -> Self {
        self.map1(|h, l| (h + 0., l + 0.))
    }

    #[inline(always)]
    fn zero_mask(self) -> u32 {
        self.lanes_where(|h, l| h == 0. && l == 0.)
    }

    #[inline(always)]
    fn and(a: u32, b: u32) -> u32 {
        a & b
    }

    #[inline(always)]
    fn select(m: u32, t: Self, f: Self) -> Self {
        let mut r = f;
        for l in 0..W {
            if m & (1 << l) != 0 {
                r.hi[l] = t.hi[l];
                r.lo[l] = t.lo[l];
            }
        }
        r
    }

    #[inline(always)]
    fn bits(m: u32) -> u32 {
        m
    }

    #[inline(always)]
    fn pow_special(self) -> u32 {
        self.lanes_where(pow_special_s)
    }

    #[inline(always)]
    fn not_normal(self) -> u32 {
        self.lanes_where(|h, _| !h.is_normal())
    }

    #[inline(always)]
    fn lane(self, l: usize) -> [f64; 2] {
        [self.hi[l], self.lo[l]]
    }

    #[inline(always)]
    fn set_lane(&mut self, l: usize, v: [f64; 2]) {
        self.hi[l] = v[0];
        self.lo[l] = v[1];
    }
}

/// Two vectors processed together, which hides the latency of the dependent
/// operations of one vector behind those of the other.
#[derive(Clone, Copy)]
pub(super) struct Pair<L>(L, L);

impl<L: DdLanes> DdLanes for Pair<L> {
    const LANES: usize = 2 * L::LANES;
    type Mask = (L::Mask, L::Mask);

    #[inline(always)]
    unsafe fn load(p: *const f64, w: usize) -> Self {
        unsafe { Pair(L::load(p, w), L::load(p.add(L::LANES), w)) }
    }

    #[inline(always)]
    unsafe fn store(self, p: *mut f64, w: usize) {
        unsafe {
            self.0.store(p, w);
            self.1.store(p.add(L::LANES), w);
        }
    }

    #[inline(always)]
    fn splat(hi: f64, lo: f64) -> Self {
        Pair(L::splat(hi, lo), L::splat(hi, lo))
    }

    #[inline(always)]
    fn neg_if(self, negative: bool) -> Self {
        Pair(self.0.neg_if(negative), self.1.neg_if(negative))
    }

    #[inline(always)]
    fn add(self, other: Self) -> Self {
        Pair(self.0.add(other.0), self.1.add(other.1))
    }

    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        Pair(self.0.mul(other.0), self.1.mul(other.1))
    }

    #[inline(always)]
    fn recip(self) -> Self {
        Pair(self.0.recip(), self.1.recip())
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        Pair(self.0.sqrt(), self.1.sqrt())
    }

    #[inline(always)]
    fn abs(self) -> Self {
        Pair(self.0.abs(), self.1.abs())
    }

    #[inline(always)]
    fn pos_zero(self) -> Self {
        Pair(self.0.pos_zero(), self.1.pos_zero())
    }

    #[inline(always)]
    fn zero_mask(self) -> Self::Mask {
        (self.0.zero_mask(), self.1.zero_mask())
    }

    #[inline(always)]
    fn and(a: Self::Mask, b: Self::Mask) -> Self::Mask {
        (L::and(a.0, b.0), L::and(a.1, b.1))
    }

    #[inline(always)]
    fn select(m: Self::Mask, t: Self, f: Self) -> Self {
        Pair(L::select(m.0, t.0, f.0), L::select(m.1, t.1, f.1))
    }

    #[inline(always)]
    fn bits(m: Self::Mask) -> u32 {
        L::bits(m.0) | (L::bits(m.1) << L::LANES)
    }

    #[inline(always)]
    fn pow_special(self) -> u32 {
        self.0.pow_special() | (self.1.pow_special() << L::LANES)
    }

    #[inline(always)]
    fn not_normal(self) -> u32 {
        self.0.not_normal() | (self.1.not_normal() << L::LANES)
    }

    #[inline(always)]
    fn lane(self, l: usize) -> [f64; 2] {
        if l < L::LANES {
            self.0.lane(l)
        } else {
            self.1.lane(l - L::LANES)
        }
    }

    #[inline(always)]
    fn set_lane(&mut self, l: usize, v: [f64; 2]) {
        if l < L::LANES {
            self.0.set_lane(l, v)
        } else {
            self.1.set_lane(l - L::LANES, v)
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) use avx2::Avx4;

/// Four lanes in AVX2 registers. The methods may only be called from
/// functions compiled with the `avx2` and `fma` target features, into which
/// they are inlined.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    use super::{DdLanes, TINY};

    #[derive(Clone, Copy)]
    pub struct Avx4 {
        hi: __m256d,
        lo: __m256d,
    }

    #[inline(always)]
    unsafe fn two_sum(a: __m256d, b: __m256d) -> (__m256d, __m256d) {
        unsafe {
            let s = _mm256_add_pd(a, b);
            let ap = _mm256_sub_pd(s, b);
            let bp = _mm256_sub_pd(s, ap);
            let da = _mm256_sub_pd(a, ap);
            let db = _mm256_sub_pd(b, bp);
            (s, _mm256_add_pd(da, db))
        }
    }

    #[inline(always)]
    unsafe fn fast_two_sum(a: __m256d, b: __m256d) -> (__m256d, __m256d) {
        unsafe {
            let s = _mm256_add_pd(a, b);
            let z = _mm256_sub_pd(s, a);
            (s, _mm256_sub_pd(b, z))
        }
    }

    #[inline(always)]
    unsafe fn abs_pd(x: __m256d) -> __m256d {
        unsafe { _mm256_andnot_pd(_mm256_set1_pd(-0.0), x) }
    }

    impl DdLanes for Avx4 {
        const LANES: usize = 4;
        type Mask = __m256d;

        #[inline(always)]
        unsafe fn load(p: *const f64, w: usize) -> Self {
            unsafe {
                Avx4 {
                    hi: _mm256_loadu_pd(p),
                    lo: _mm256_loadu_pd(p.add(w)),
                }
            }
        }

        #[inline(always)]
        unsafe fn store(self, p: *mut f64, w: usize) {
            unsafe {
                _mm256_storeu_pd(p, self.hi);
                _mm256_storeu_pd(p.add(w), self.lo);
            }
        }

        #[inline(always)]
        fn splat(hi: f64, lo: f64) -> Self {
            unsafe {
                Avx4 {
                    hi: _mm256_set1_pd(hi),
                    lo: _mm256_set1_pd(lo),
                }
            }
        }

        #[inline(always)]
        fn neg_if(self, negative: bool) -> Self {
            unsafe {
                let m = _mm256_castsi256_pd(_mm256_set1_epi64x(((negative as u64) << 63) as i64));
                Avx4 {
                    hi: _mm256_xor_pd(self.hi, m),
                    lo: _mm256_xor_pd(self.lo, m),
                }
            }
        }

        #[inline(always)]
        fn add(self, y: Self) -> Self {
            unsafe {
                let (sh, sl) = two_sum(self.hi, y.hi);
                let (th, tl) = two_sum(self.lo, y.lo);
                let c = _mm256_add_pd(sl, th);
                let (vh, vl) = fast_two_sum(sh, c);
                let w = _mm256_add_pd(tl, vl);
                let (hi, lo) = fast_two_sum(vh, w);
                Avx4 { hi, lo }
            }
        }

        #[inline(always)]
        fn mul(self, y: Self) -> Self {
            unsafe {
                let ch = _mm256_mul_pd(self.hi, y.hi);
                let cl = _mm256_fmsub_pd(self.hi, y.hi, ch);
                let tl0 = _mm256_mul_pd(self.lo, y.lo);
                let tl1 = _mm256_fmadd_pd(self.hi, y.lo, tl0);
                let cl2 = _mm256_fmadd_pd(self.lo, y.hi, tl1);
                let cl3 = _mm256_add_pd(cl, cl2);
                let (hi, lo) = fast_two_sum(ch, cl3);
                Avx4 { hi, lo }
            }
        }

        #[inline(always)]
        fn recip(self) -> Self {
            unsafe {
                let one = _mm256_set1_pd(1.0);
                let th = _mm256_div_pd(one, self.hi);
                let rh = _mm256_fnmadd_pd(self.hi, th, one);
                let rl = _mm256_mul_pd(_mm256_xor_pd(self.lo, _mm256_set1_pd(-0.0)), th);
                let (eh, el) = fast_two_sum(rh, rl);
                let ch = _mm256_mul_pd(eh, th);
                let cl = _mm256_fmsub_pd(eh, th, ch);
                let cl3 = _mm256_fmadd_pd(el, th, cl);
                let (dh, dl) = fast_two_sum(ch, cl3);
                let (sh, sl) = fast_two_sum(th, dh);
                let v = _mm256_add_pd(dl, sl);
                let (hi, lo) = fast_two_sum(sh, v);
                Avx4 { hi, lo }
            }
        }

        #[inline(always)]
        fn sqrt(self) -> Self {
            unsafe {
                let y0 = _mm256_sqrt_pd(self.hi);
                let enumer = _mm256_add_pd(_mm256_fnmadd_pd(y0, y0, self.hi), self.lo);
                let denom = _mm256_add_pd(_mm256_add_pd(y0, y0), _mm256_set1_pd(TINY));
                let delta = _mm256_div_pd(enumer, denom);
                let (hi, lo) = fast_two_sum(y0, delta);
                // Zero, negative and non-finite inputs return the square root of
                // the high part.
                let regular = _mm256_and_pd(
                    _mm256_cmp_pd::<_CMP_GT_OQ>(self.hi, _mm256_setzero_pd()),
                    _mm256_cmp_pd::<_CMP_LT_OQ>(self.hi, _mm256_set1_pd(f64::INFINITY)),
                );
                Avx4 {
                    hi: _mm256_blendv_pd(y0, hi, regular),
                    lo: _mm256_and_pd(lo, regular),
                }
            }
        }

        #[inline(always)]
        fn abs(self) -> Self {
            unsafe {
                let sign = _mm256_and_pd(self.hi, _mm256_set1_pd(-0.0));
                Avx4 {
                    hi: _mm256_xor_pd(self.hi, sign),
                    lo: _mm256_xor_pd(self.lo, sign),
                }
            }
        }

        #[inline(always)]
        fn pos_zero(self) -> Self {
            unsafe {
                let zero = _mm256_setzero_pd();
                Avx4 {
                    hi: _mm256_add_pd(self.hi, zero),
                    lo: _mm256_add_pd(self.lo, zero),
                }
            }
        }

        #[inline(always)]
        fn zero_mask(self) -> __m256d {
            unsafe {
                let z = _mm256_setzero_pd();
                _mm256_and_pd(
                    _mm256_cmp_pd::<_CMP_EQ_OQ>(self.hi, z),
                    _mm256_cmp_pd::<_CMP_EQ_OQ>(self.lo, z),
                )
            }
        }

        #[inline(always)]
        fn and(a: __m256d, b: __m256d) -> __m256d {
            unsafe { _mm256_and_pd(a, b) }
        }

        #[inline(always)]
        fn select(m: __m256d, t: Self, f: Self) -> Self {
            unsafe {
                Avx4 {
                    hi: _mm256_blendv_pd(f.hi, t.hi, m),
                    lo: _mm256_blendv_pd(f.lo, t.lo, m),
                }
            }
        }

        #[inline(always)]
        fn bits(m: __m256d) -> u32 {
            unsafe { _mm256_movemask_pd(m) as u32 }
        }

        #[inline(always)]
        fn pow_special(self) -> u32 {
            unsafe {
                let nan = _mm256_or_pd(
                    _mm256_cmp_pd::<_CMP_UNORD_Q>(self.hi, self.hi),
                    _mm256_cmp_pd::<_CMP_UNORD_Q>(self.lo, self.lo),
                );
                let inf =
                    _mm256_cmp_pd::<_CMP_EQ_OQ>(abs_pd(self.hi), _mm256_set1_pd(f64::INFINITY));
                let special = _mm256_or_pd(_mm256_or_pd(nan, inf), self.zero_mask());
                _mm256_movemask_pd(special) as u32
            }
        }

        #[inline(always)]
        fn not_normal(self) -> u32 {
            unsafe {
                let a = abs_pd(self.hi);
                let normal = _mm256_and_pd(
                    _mm256_cmp_pd::<_CMP_GE_OQ>(a, _mm256_set1_pd(f64::MIN_POSITIVE)),
                    _mm256_cmp_pd::<_CMP_LT_OQ>(a, _mm256_set1_pd(f64::INFINITY)),
                );
                !(_mm256_movemask_pd(normal) as u32) & 0xF
            }
        }

        #[inline(always)]
        fn lane(self, l: usize) -> [f64; 2] {
            let mut hi = [0.; 4];
            let mut lo = [0.; 4];
            unsafe {
                _mm256_storeu_pd(hi.as_mut_ptr(), self.hi);
                _mm256_storeu_pd(lo.as_mut_ptr(), self.lo);
            }
            [hi[l], lo[l]]
        }

        #[inline(always)]
        fn set_lane(&mut self, l: usize, v: [f64; 2]) {
            let mut hi = [0.; 4];
            let mut lo = [0.; 4];
            unsafe {
                _mm256_storeu_pd(hi.as_mut_ptr(), self.hi);
                _mm256_storeu_pd(lo.as_mut_ptr(), self.lo);
                hi[l] = v[0];
                lo[l] = v[1];
                self.hi = _mm256_loadu_pd(hi.as_ptr());
                self.lo = _mm256_loadu_pd(lo.as_ptr());
            }
        }
    }
}
