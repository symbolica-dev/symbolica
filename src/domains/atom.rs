//! The field of general expressions.

use crate::{
    atom::{Atom, AtomCore, AtomView},
    domains::{RingOps, Set},
    poly::PolyVariable,
};

use super::{
    Derivable, EuclideanDomain, Field, InternalOrdering, PowerError, Ring, RootRing,
    SampleableRing, SelfRing, integer::Integer, rational::Rational,
};

use dyn_clone::DynClone;

/// A cloneable, thread-safe normalization callback. Write a replacement into
/// the output and return true to use it; return false to retain the input.
pub trait Map: Fn(AtomView, &mut Atom) -> bool + DynClone + Send + Sync {}
dyn_clone::clone_trait_object!(Map);
impl<T: Clone + Send + Sync + Fn(AtomView<'_>, &mut Atom) -> bool> Map for T {}

/// The field of general expressions.
///
/// # Examples
///
/// ```
/// use symbolica::prelude::*;
///
/// let field = AtomField {
///     statistical_zero_test: false,
///     cancel_check_on_division: true,
///     custom_normalization: None,
/// };
///
/// let r = field.div(
///     &parse!("x^2+2x+1"),
///     &parse!("x+1"),
/// );
/// assert_eq!(r, parse!("x+1"));
/// ```
#[derive(Clone)]
pub struct AtomField {
    /// Treat expressions that may be identically zero as zero.
    ///
    /// When enabled, both `True` and `Inconclusive` from [`AtomCore::check_zero`]
    /// count as zero. When disabled, only literal numerical zeros count as zero.
    /// Use `check_zero().is_true()` directly when a proof of zero is required.
    pub statistical_zero_test: bool,
    /// Perform a cancellation check of numerators and denominators after a division.
    pub cancel_check_on_division: bool,
    /// A custom normalization function applied after every operation.
    pub custom_normalization: Option<Box<dyn Map>>,
}

impl PartialEq for AtomField {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for AtomField {}

impl std::hash::Hash for AtomField {
    fn hash<H: std::hash::Hasher>(&self, _state: &mut H) {}
}

impl Default for AtomField {
    fn default() -> Self {
        AtomField::new()
    }
}

impl AtomField {
    /// Create an expression field with statistical zero testing enabled,
    /// division cancellation disabled, and no custom normalization.
    pub fn new() -> AtomField {
        AtomField {
            statistical_zero_test: true,
            custom_normalization: None,
            cancel_check_on_division: false,
        }
    }

    #[inline(always)]
    pub(crate) fn normalize(&self, r: Atom) -> Atom {
        if let Some(f) = &self.custom_normalization {
            let mut res = Atom::new();
            if f(r.as_view(), &mut res) { res } else { r }
        } else {
            r
        }
    }

    #[inline(always)]
    fn normalize_mut(&self, r: &mut Atom) {
        if let Some(f) = &self.custom_normalization {
            let mut res = Atom::new();
            if f(r.as_view(), &mut res) {
                std::mem::swap(r, &mut res);
            }
        }
    }
}

impl std::fmt::Display for AtomField {
    fn fmt(&self, _f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        Ok(())
    }
}

impl std::fmt::Debug for AtomField {
    fn fmt(&self, _f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        Ok(())
    }
}

impl InternalOrdering for Atom {
    fn internal_cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.cmp(other)
    }
}

impl Set for AtomField {
    type Element = Atom;

    fn size(&self) -> Option<Integer> {
        None
    }
}

impl RingOps<Atom> for AtomField {
    fn add(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        self.normalize(a + b)
    }

    fn sub(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        self.normalize(a - b)
    }

    fn mul(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        self.normalize(a * b)
    }

    fn add_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = &*a + b;
        self.normalize_mut(a);
    }

    fn sub_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = &*a - b;
        self.normalize_mut(a);
    }

    fn mul_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = self.mul(&*a, &b);
        self.normalize_mut(a);
    }

    fn add_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        *a = &*a + self.mul(b, c);
        self.normalize_mut(a);
    }

    fn sub_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        *a = &*a - self.mul(b, c);
        self.normalize_mut(a);
    }

    fn neg(&self, a: Self::Element) -> Self::Element {
        self.normalize(-a)
    }
}

impl RingOps<&Atom> for AtomField {
    fn add(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        self.normalize(a + b)
    }

    fn sub(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        self.normalize(a - b)
    }

    fn mul(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        self.normalize(a * b)
    }

    fn add_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = &*a + b;
        self.normalize_mut(a);
    }

    fn sub_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = &*a - b;
        self.normalize_mut(a);
    }

    fn mul_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.mul(&*a, b);
        self.normalize_mut(a);
    }

    fn add_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        *a = &*a + self.mul(b, c);
        self.normalize_mut(a);
    }

    fn sub_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        *a = &*a - self.mul(b, c);
        self.normalize_mut(a);
    }

    fn neg(&self, a: &Self::Element) -> Self::Element {
        self.normalize(-a)
    }
}

impl RootRing for AtomField {
    fn try_root(&self, a: &Atom, n: u64) -> Result<Atom, PowerError> {
        match n {
            0 => Err(PowerError::ZeroDegree),
            1 => Ok(a.clone()),
            _ => Ok(self.normalize(a.pow(Rational::from((1, n))))),
        }
    }
}

impl Ring for AtomField {
    /// The sum is n-ary and custom normalization is applied once to the result.
    const BATCHED_SUM: bool = true;

    fn zero(&self) -> Self::Element {
        Atom::num(0)
    }

    fn sum<I>(&self, elements: I) -> Self::Element
    where
        I: IntoIterator<Item = Self::Element>,
    {
        let mut elements = elements.into_iter();
        let Some(first) = elements.next() else {
            return self.zero();
        };
        let Some(second) = elements.next() else {
            return first;
        };
        // Apply custom normalization once to the complete n-ary sum.
        self.normalize(Atom::sum([first, second].into_iter().chain(elements)))
    }

    fn one(&self) -> Self::Element {
        Atom::num(1)
    }

    fn product<I>(&self, elements: I) -> Self::Element
    where
        I: IntoIterator<Item = Self::Element>,
    {
        let mut elements = elements.into_iter();
        let Some(first) = elements.next() else {
            return self.one();
        };
        let Some(second) = elements.next() else {
            return first;
        };
        self.normalize(Atom::product([first, second].into_iter().chain(elements)))
    }

    fn pow(&self, b: &Self::Element, e: u64) -> Self::Element {
        self.normalize(b.pow(e))
    }

    /// Check if the result could be 0 using a statistical method.
    fn is_zero(&self, a: &Self::Element) -> bool {
        if self.statistical_zero_test {
            !a.check_zero().is_false()
        } else {
            a.is_zero()
        }
    }

    fn is_one(&self, a: &Self::Element) -> bool {
        if let AtomView::Num(n) = a.as_view() {
            n.is_one()
        } else {
            false
        }
    }

    fn one_is_gcd_unit() -> bool {
        true
    }

    fn try_inv(&self, a: &Self::Element) -> Option<Self::Element> {
        // Before taking a reciprocal, detect hidden exact cancellations even
        // when ordinary arithmetic only tests for literal zeros. Preserve
        // inconclusive coefficients in that mode.
        let zero = a.check_zero();
        if zero.is_true() || (self.statistical_zero_test && !zero.is_false()) {
            None
        } else {
            Some(self.inv(a))
        }
    }

    fn try_div(&self, a: &Self::Element, b: &Self::Element) -> Option<Self::Element> {
        if <Self as Ring>::is_zero(self, b) {
            None
        } else {
            Some(self.div(a, b))
        }
    }

    fn nth(&self, n: impl Into<Integer>) -> Self::Element {
        Atom::num(n.into())
    }

    fn characteristic(&self) -> Integer {
        0.into()
    }

    fn format_mathml<W: std::fmt::Write>(
        &self,
        element: &Self::Element,
        opts: &crate::printer::legacy::PrintOptions,
        state: crate::printer::legacy::PrintState,
        f: &mut W,
    ) -> Result<bool, std::fmt::Error> {
        element.as_view().write_mathml_coefficient(opts, state, f)
    }

    fn format<W: std::fmt::Write>(
        &self,
        element: &Self::Element,
        opts: &crate::printer::legacy::PrintOptions,
        state: crate::printer::legacy::PrintState,
        f: &mut W,
    ) -> Result<bool, std::fmt::Error> {
        element.as_view().format(f, opts, state)
    }
}

impl SampleableRing for AtomField {
    type SamplingPolicy = std::ops::RangeInclusive<i64>;

    fn sample<R: rand::RngCore + ?Sized>(
        &self,
        rng: &mut R,
        policy: &Self::SamplingPolicy,
    ) -> Self::Element {
        self.sample_small_integer(rng, policy.clone())
    }
}

impl SelfRing for Atom {
    /// Return whether the expression could be identically zero.
    /// Both proven zero and inconclusive results count as zero.
    fn is_zero(&self) -> bool {
        !self.check_zero().is_false()
    }

    fn is_one(&self) -> bool {
        self.is_one()
    }

    fn format<W: std::fmt::Write>(
        &self,
        opts: &crate::printer::legacy::PrintOptions,
        state: crate::printer::legacy::PrintState,
        f: &mut W,
    ) -> Result<bool, std::fmt::Error> {
        self.as_view().format(f, opts, state)
    }
}

impl EuclideanDomain for AtomField {
    fn rem(&self, _a: &Self::Element, _b: &Self::Element) -> Self::Element {
        self.zero()
    }

    fn quot_rem(&self, a: &Self::Element, b: &Self::Element) -> (Self::Element, Self::Element) {
        (self.div(a, b), self.zero())
    }

    fn gcd(&self, _a: &Self::Element, _b: &Self::Element) -> Self::Element {
        // FIXME: return something else?
        self.one()
    }
}

impl Field for AtomField {
    fn div(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        let r = a / b;

        self.normalize(if self.cancel_check_on_division {
            r.cancel()
        } else {
            r
        })
    }

    fn div_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.div(a, b);

        if self.cancel_check_on_division {
            *a = a.cancel();
        }

        self.normalize_mut(a);
    }

    fn inv(&self, a: &Self::Element) -> Self::Element {
        let one = Atom::num(1);
        self.normalize(self.div(&one, a))
    }
}

impl Derivable for AtomField {
    type Variable = PolyVariable;

    fn derivative(&self, e: &Atom, x: &PolyVariable) -> Atom {
        match x {
            PolyVariable::Symbol(s) => e.derivative(*s),
            _ => panic!("Cannot take derivative of non-symbol"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    #[test]
    fn symbolic_rational_powers() {
        let field = AtomField::new();
        let a = parse!("root_a");
        assert_eq!(field.try_root(&a, 0), Err(PowerError::ZeroDegree));
        assert_eq!(field.try_root(&a, 3), Ok(parse!("root_a^(1/3)")));
        assert_eq!(field.try_pow(&a, (-3, 2)), Ok(parse!("root_a^(-3/2)")));
        assert_eq!(
            field.try_pow(&Atom::Zero, (-1, 2)),
            Err(PowerError::NonInvertible)
        );
    }

    #[test]
    fn ring_sum_and_product_batch_symbolic_arithmetic() {
        let field = AtomField::new();
        assert_eq!(field.sum([]), Atom::Zero);
        assert_eq!(field.product([]), Atom::num(1));
        let value = parse!("(ring_reduce_a+1)^2");
        assert_eq!(field.sum([value.clone()]), value);
        assert_eq!(field.product([value.clone()]), value);
        assert_eq!(
            field
                .sum([value, parse!("-ring_reduce_a^2-2*ring_reduce_a")])
                .expand(),
            Atom::num(1)
        );
        assert_eq!(
            field
                .product([
                    parse!("ring_reduce_a+1"),
                    parse!("ring_reduce_a-1"),
                    parse!("ring_reduce_a+1"),
                ])
                .expand(),
            parse!("ring_reduce_a^3+ring_reduce_a^2-ring_reduce_a-1")
        );
    }

    #[test]
    fn ring_product_applies_custom_normalization_once() {
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = calls.clone();
        let field = AtomField {
            custom_normalization: Some(Box::new(move |a, out| {
                counter.fetch_add(1, Ordering::Relaxed);
                *out = a.expand();
                true
            })),
            ..AtomField::new()
        };
        assert_eq!(field.product([]), Atom::num(1));
        let singleton = parse!("(ring_product_a+1)^2");
        assert_eq!(field.product([singleton.clone()]), singleton);
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert_eq!(
            field.product([parse!("ring_product_a+1"), parse!("ring_product_a-1")]),
            parse!("ring_product_a^2-1")
        );
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    /// An accumulator that the statistical zero test cannot decide must be kept.
    #[test]
    fn products_keep_undecided_accumulator() {
        let field = AtomField::new();
        let (x, y) = (parse!("ring_acc_x"), parse!("ring_acc_y"));
        let acc0 = parse!("log(2)+log(3)-log(6)+10^-1000");
        let mut acc = acc0.clone();
        field.add_mul_assign_many(&mut acc, [(&x, &y), (&y, &y)]);
        let mut expected = acc0;
        field.add_mul_assign(&mut expected, &x, &y);
        field.add_mul_assign(&mut expected, &y, &y);
        assert_eq!(acc, expected);
    }
}
