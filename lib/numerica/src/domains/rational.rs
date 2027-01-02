//! Fraction fields and rational numbers.

use std::{
    borrow::{Borrow, Cow},
    fmt::{Display, Error, Formatter},
    ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign},
};

use crate::{
    domains::{RingOps, Set, finite_field::Zp64},
    printer::{
        Printed,
        composite::Operand,
        legacy::{PrintOptions, PrintState},
    },
};

use super::{
    EuclideanDomain, Field, InternalOrdering, OrderedRing, PowerError, Ring, RootRing,
    SampleableRing, SelfRing, UniformlySampleableRing, UpgradeToField,
    finite_field::{
        FiniteField, FiniteFieldCore, FiniteFieldWorkspace, PrimeIteratorU64, ToFiniteField, Two,
        Z2, Zp,
    },
    integer::{Integer, IntegerRing, Z},
};

#[cfg(feature = "integer-gmp")]
use super::integer::MultiPrecisionInteger;

/// The field of rational numbers.
pub type Q = FractionField<IntegerRing>;
pub type RationalField = FractionField<IntegerRing>;
/// The field of rational numbers.
pub const Q: FractionField<IntegerRing> = FractionField::new(Z);

/// The fraction field of `R`.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct FractionField<R: Ring> {
    ring: R,
}

impl<R: Ring> FractionField<R> {
    pub const fn new(ring: R) -> FractionField<R> {
        FractionField { ring }
    }

    pub fn ring(&self) -> &R {
        &self.ring
    }
}

impl<R: EuclideanDomain + FractionNormalization> FractionField<R> {
    pub fn to_element_numerator(&self, numerator: R::Element) -> <Self as Set>::Element {
        Fraction {
            numerator,
            denominator: self.ring.one(),
        }
    }
}

impl<R: EuclideanDomain + FractionNormalization> FractionField<R> {
    pub fn to_element(
        &self,
        mut numerator: R::Element,
        mut denominator: R::Element,
        do_gcd: bool,
    ) -> <Self as Set>::Element {
        if self.ring.is_zero(&denominator) {
            panic!("Cannot create a fraction with zero denominator");
        }

        if do_gcd {
            let g = self.ring.gcd(&numerator, &denominator);
            if !self.ring.is_one(&g) {
                numerator = self.ring.quot_rem(&numerator, &g).0;
                denominator = self.ring.quot_rem(&denominator, &g).0;
            }
        }

        let f = self.ring.get_normalization_factor(&denominator);

        if self.ring.is_one(&f) {
            Fraction {
                numerator,
                denominator,
            }
        } else {
            Fraction {
                numerator: self.ring.mul(&numerator, &f),
                denominator: self.ring.mul(&denominator, &f),
            }
        }
    }
}

impl<R: EuclideanDomain + FractionNormalization> FractionField<R> {
    /// Add fractions with few gcds and balanced operand sizes.
    ///
    /// The numerators of terms with equal denominators are added with the
    /// ring's bulk [`Ring::sum`] and reduced with one gcd per distinct
    /// denominator. The sums for distinct denominators are then added pairwise
    /// in a balanced tree, so the gcds involve operands of similar size instead
    /// of a growing accumulator.
    fn sum_grouped(&self, terms: impl IntoIterator<Item = Fraction<R>>) -> Fraction<R> {
        let r = &self.ring;

        // Denominators are normalized, so equal denominators compare and hash equal.
        let mut index: std::collections::HashMap<R::Element, usize> = Default::default();
        let mut groups: Vec<(R::Element, Vec<R::Element>)> = vec![];
        for t in terms {
            if r.is_zero(&t.numerator) {
                continue;
            }
            if let Some(&i) = index.get(&t.denominator) {
                groups[i].1.push(t.numerator);
            } else {
                index.insert(t.denominator.clone(), groups.len());
                groups.push((t.denominator, vec![t.numerator]));
            }
        }
        drop(index);

        let mut sums = groups
            .into_iter()
            .filter_map(|(denominator, numerators)| {
                if numerators.len() == 1 {
                    let numerator = numerators.into_iter().next().unwrap();
                    return Some(Fraction {
                        numerator,
                        denominator,
                    });
                }
                let numerator = r.sum(numerators);
                if r.is_zero(&numerator) {
                    None
                } else if r.is_one(&denominator) {
                    Some(self.to_element_numerator(numerator))
                } else {
                    Some(self.to_element(numerator, denominator, true))
                }
            })
            .collect::<Vec<_>>();

        while sums.len() > 1 {
            let mut next = Vec::with_capacity(sums.len().div_ceil(2));
            let mut it = sums.into_iter();
            while let Some(a) = it.next() {
                next.push(match it.next() {
                    Some(b) => self.add(a, b),
                    None => a,
                });
            }
            sums = next;
        }
        sums.pop().unwrap_or_else(|| self.zero())
    }
}

impl<R: Ring> Display for FractionField<R> {
    fn fmt(&self, _f: &mut Formatter<'_>) -> std::fmt::Result {
        Ok(())
    }
}

pub trait FractionNormalization: Ring {
    /// Return optional algorithms and coefficient conversions for fractions over this ring.
    fn fraction_kernels(&self) -> crate::kernels::RingKernels<'_, Fraction<Self>> {
        crate::kernels::RingKernels::empty()
    }

    /// Get the factor that normalizes the element `a`.
    /// - For a field, this is the inverse of `a`.
    /// - For the integers, this is the sign of `a`.
    /// - For a polynomial ring, this is the normalization factor of the leading coefficient.
    fn get_normalization_factor(&self, a: &Self::Element) -> Self::Element;
}

impl FractionNormalization for Z {
    fn fraction_kernels(&self) -> crate::kernels::RingKernels<'_, Fraction<Self>> {
        crate::kernels::RingKernels::empty().with_rational_conversion(
            crate::kernels::RationalCoefficientConversion {
                to_rational: Clone::clone,
                from_rational: |coefficient| coefficient,
            },
        )
    }

    fn get_normalization_factor(&self, a: &Integer) -> Integer {
        if *a < 0 { (-1).into() } else { 1.into() }
    }
}

impl<T: Field> FractionNormalization for T {
    fn get_normalization_factor(&self, a: &Self::Element) -> Self::Element {
        self.inv(a)
    }
}

/// A fraction of two elements of a ring. Create a new one through [FractionField::to_element].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Fraction<R: Ring> {
    numerator: R::Element,
    denominator: R::Element,
}

#[cfg(feature = "bincode")]
impl<R: Ring> bincode::enc::Encode for Fraction<R>
where
    R::Element: bincode::enc::Encode,
{
    fn encode<E: bincode::enc::Encoder>(
        &self,
        encoder: &mut E,
    ) -> Result<(), bincode::error::EncodeError> {
        self.numerator.encode(encoder)?;
        self.denominator.encode(encoder)
    }
}

#[cfg(feature = "bincode")]
impl<C, R: Ring> bincode::de::Decode<C> for Fraction<R>
where
    R::Element: bincode::de::Decode<C>,
{
    fn decode<D: bincode::de::Decoder<Context = C>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        Ok(Fraction {
            numerator: R::Element::decode(decoder)?,
            denominator: R::Element::decode(decoder)?,
        })
    }
}

#[cfg(feature = "bincode")]
impl<'de, C, R: Ring> bincode::de::BorrowDecode<'de, C> for Fraction<R>
where
    R::Element: bincode::de::BorrowDecode<'de, C>,
{
    fn borrow_decode<D: bincode::de::BorrowDecoder<'de, Context = C>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        Ok(Fraction {
            numerator: R::Element::borrow_decode(decoder)?,
            denominator: R::Element::borrow_decode(decoder)?,
        })
    }
}

impl<R: Ring> Fraction<R> {
    fn write_fraction<W: std::fmt::Write>(
        &self,
        opts: &PrintOptions,
        state: PrintState,
        out: &mut W,
        is_one: impl FnOnce(&R::Element) -> bool,
        negative_magnitude: impl FnOnce(&R::Element) -> Option<R::Element>,
        emit: impl Fn(&R::Element, PrintState, &mut W) -> Result<bool, Error>,
    ) -> Result<bool, Error> {
        if is_one(&self.denominator) {
            return emit(&self.numerator, state, out);
        }
        let magnitude = opts
            .mode
            .fraction_magnitude(state.in_sum, || negative_magnitude(&self.numerator));
        let part = |value: &R::Element, position: Operand, out: &mut W| {
            let child = match position {
                Operand::Free => state.step(false, false, false, false),
                Operand::Product { signed } => state.step(signed, true, false, false),
                Operand::Power => state.step(false, false, false, true),
            };
            emit(
                value,
                PrintState {
                    suppress_one: false,
                    ..child
                },
                out,
            )?;
            Ok::<_, Error>(Printed::shown(()))
        };
        opts.mode
            .write_quotient(
                out,
                state.in_sum,
                magnitude.is_some(),
                state.in_exp || state.in_exp_base,
                |out, pos| part(magnitude.as_ref().unwrap_or(&self.numerator), pos, out),
                |out, pos| part(&self.denominator, pos, out),
            )
            .map(|r| r.suppressed_unit)
    }

    pub fn numerator(&self) -> R::Element {
        self.numerator.clone()
    }

    pub fn denominator(&self) -> R::Element {
        self.denominator.clone()
    }

    pub fn numerator_ref(&self) -> &R::Element {
        &self.numerator
    }

    pub fn denominator_ref(&self) -> &R::Element {
        &self.denominator
    }

    pub fn from_unchecked(numerator: R::Element, denominator: R::Element) -> Self {
        Fraction {
            numerator,
            denominator,
        }
    }
}

impl<R: Ring> InternalOrdering for Fraction<R> {
    fn internal_cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.numerator
            .internal_cmp(&other.numerator)
            .then_with(|| self.denominator.internal_cmp(&other.denominator))
    }
}

impl<R: EuclideanDomain + FractionNormalization> Set for FractionField<R> {
    type Element = Fraction<R>;

    fn size(&self) -> Option<Integer> {
        self.ring.size().map(|s| &s * (&s - 1))
    }
}

impl<R: EuclideanDomain + FractionNormalization> RingOps<<FractionField<R> as Set>::Element>
    for FractionField<R>
{
    fn add(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        let r = &self.ring;

        if r.is_one(&a.denominator) && r.is_one(&b.denominator) {
            return self.to_element_numerator(r.add(a.numerator, b.numerator));
        }
        if r.is_zero(&a.numerator) {
            return b;
        }
        if r.is_zero(&b.numerator) {
            return a;
        }

        if a.denominator == b.denominator {
            let num = r.add(&a.numerator, &b.numerator);
            let g = r.gcd(&num, &a.denominator);
            if !r.is_one(&g) {
                return Fraction {
                    numerator: r.quot_rem(&num, &g).0,
                    denominator: r.quot_rem(&a.denominator, &g).0,
                };
            } else {
                return Fraction {
                    numerator: num,
                    denominator: a.denominator.clone(),
                };
            }
        }

        let denom_gcd = r.gcd(&a.denominator, &b.denominator);

        let mut a_den_red = Cow::Borrowed(&a.denominator);
        let mut b_den_red = Cow::Borrowed(&b.denominator);

        if !r.is_one(&denom_gcd) {
            a_den_red = Cow::Owned(r.quot_rem(&a.denominator, &denom_gcd).0);
            b_den_red = Cow::Owned(r.quot_rem(&b.denominator, &denom_gcd).0);
        }

        let num1 = r.mul(&a.numerator, &b_den_red);
        let num2 = r.mul(&b.numerator, &a_den_red);
        let mut num = r.add(&num1, &num2);

        // TODO: prefer small * large over medium * medium sized operations
        // a_denom_red.as_ref() * &other.denominator may be faster
        // TODO: add size hint trait with default implementation?
        let mut den = r.mul(b_den_red.as_ref(), &a.denominator);

        let g = r.gcd(&num, &denom_gcd);

        if !r.is_one(&g) {
            num = r.quot_rem(&num, &g).0;
            den = r.quot_rem(&den, &g).0;
        }

        Fraction {
            numerator: num,
            denominator: den,
        }
    }

    fn sub(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        self.add(a, self.neg(b))
    }

    fn mul(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        let r = &self.ring;
        if r.is_one(&a.denominator) && r.is_one(&b.denominator) {
            return self.to_element_numerator(r.mul(a.numerator, b.numerator));
        }
        let gcd1 = r.gcd(&a.numerator, &b.denominator);
        let gcd2 = r.gcd(&a.denominator, &b.numerator);

        if r.is_one(&gcd1) {
            if r.is_one(&gcd2) {
                Fraction {
                    numerator: r.mul(&a.numerator, &b.numerator),
                    denominator: r.mul(&a.denominator, &b.denominator),
                }
            } else {
                Fraction {
                    numerator: r.mul(&a.numerator, &r.quot_rem(&b.numerator, &gcd2).0),
                    denominator: r.mul(&r.quot_rem(&a.denominator, &gcd2).0, &b.denominator),
                }
            }
        } else if r.is_one(&gcd2) {
            Fraction {
                numerator: r.mul(&r.quot_rem(&a.numerator, &gcd1).0, &b.numerator),
                denominator: r.mul(&a.denominator, &r.quot_rem(&b.denominator, &gcd1).0),
            }
        } else {
            Fraction {
                numerator: r.mul(
                    &r.quot_rem(&a.numerator, &gcd1).0,
                    &r.quot_rem(&b.numerator, &gcd2).0,
                ),
                denominator: r.mul(
                    &r.quot_rem(&a.denominator, &gcd2).0,
                    &r.quot_rem(&b.denominator, &gcd1).0,
                ),
            }
        }
    }

    fn add_assign(&self, a: &mut Self::Element, b: Self::Element) {
        // TODO: optimize
        *a = self.add(&*a, &b);
    }

    fn sub_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = self.sub(&*a, &b);
    }

    fn mul_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = self.mul(&*a, &b);
    }

    fn add_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        self.add_mul_assign(a, &b, &c);
    }

    fn sub_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        self.sub_mul_assign(a, &b, &c);
    }

    fn neg(&self, a: Self::Element) -> Self::Element {
        Fraction {
            numerator: self.ring.neg(a.numerator),
            denominator: a.denominator,
        }
    }
}

impl<R: EuclideanDomain + FractionNormalization> RingOps<&<FractionField<R> as Set>::Element>
    for FractionField<R>
{
    fn add(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        let r = &self.ring;

        if r.is_one(&a.denominator) && r.is_one(&b.denominator) {
            return self.to_element_numerator(r.add(&a.numerator, &b.numerator));
        }
        if r.is_zero(&a.numerator) {
            return b.clone();
        }
        if r.is_zero(&b.numerator) {
            return a.clone();
        }

        if a.denominator == b.denominator {
            let num = r.add(&a.numerator, &b.numerator);
            let g = r.gcd(&num, &a.denominator);
            if !r.is_one(&g) {
                return Fraction {
                    numerator: r.quot_rem(&num, &g).0,
                    denominator: r.quot_rem(&a.denominator, &g).0,
                };
            } else {
                return Fraction {
                    numerator: num,
                    denominator: a.denominator.clone(),
                };
            }
        }

        let denom_gcd = r.gcd(&a.denominator, &b.denominator);

        let mut a_den_red = Cow::Borrowed(&a.denominator);
        let mut b_den_red = Cow::Borrowed(&b.denominator);

        if !r.is_one(&denom_gcd) {
            a_den_red = Cow::Owned(r.quot_rem(&a.denominator, &denom_gcd).0);
            b_den_red = Cow::Owned(r.quot_rem(&b.denominator, &denom_gcd).0);
        }

        let num1 = r.mul(&a.numerator, &b_den_red);
        let num2 = r.mul(&b.numerator, &a_den_red);
        let mut num = r.add(&num1, &num2);

        // TODO: prefer small * large over medium * medium sized operations
        // a_denom_red.as_ref() * &other.denominator may be faster
        // TODO: add size hint trait with default implementation?
        let mut den = r.mul(b_den_red.as_ref(), &a.denominator);

        let g = r.gcd(&num, &denom_gcd);

        if !r.is_one(&g) {
            num = r.quot_rem(&num, &g).0;
            den = r.quot_rem(&den, &g).0;
        }

        Fraction {
            numerator: num,
            denominator: den,
        }
    }

    fn sub(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        // TODO: optimize
        self.add(a, &self.neg(b))
    }

    fn mul(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        let r = &self.ring;
        if r.is_one(&a.denominator) && r.is_one(&b.denominator) {
            return self.to_element_numerator(r.mul(&a.numerator, &b.numerator));
        }
        let gcd1 = r.gcd(&a.numerator, &b.denominator);
        let gcd2 = r.gcd(&a.denominator, &b.numerator);

        if r.is_one(&gcd1) {
            if r.is_one(&gcd2) {
                Fraction {
                    numerator: r.mul(&a.numerator, &b.numerator),
                    denominator: r.mul(&a.denominator, &b.denominator),
                }
            } else {
                Fraction {
                    numerator: r.mul(&a.numerator, &r.quot_rem(&b.numerator, &gcd2).0),
                    denominator: r.mul(&r.quot_rem(&a.denominator, &gcd2).0, &b.denominator),
                }
            }
        } else if r.is_one(&gcd2) {
            Fraction {
                numerator: r.mul(&r.quot_rem(&a.numerator, &gcd1).0, &b.numerator),
                denominator: r.mul(&a.denominator, &r.quot_rem(&b.denominator, &gcd1).0),
            }
        } else {
            Fraction {
                numerator: r.mul(
                    &r.quot_rem(&a.numerator, &gcd1).0,
                    &r.quot_rem(&b.numerator, &gcd2).0,
                ),
                denominator: r.mul(
                    &r.quot_rem(&a.denominator, &gcd2).0,
                    &r.quot_rem(&b.denominator, &gcd1).0,
                ),
            }
        }
    }

    fn add_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        if self.ring.is_one(&a.denominator) && self.ring.is_one(&b.denominator) {
            self.ring.add_assign(&mut a.numerator, &b.numerator);
            return;
        }
        if self.ring.is_zero(&b.numerator) {
            return;
        }
        // TODO: optimize
        *a = self.add(&*a, b);
    }

    fn sub_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        if self.ring.is_one(&a.denominator) && self.ring.is_one(&b.denominator) {
            self.ring.sub_assign(&mut a.numerator, &b.numerator);
            return;
        }
        if self.ring.is_zero(&b.numerator) {
            return;
        }
        *a = self.sub(&*a, b);
    }

    fn mul_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.mul(&*a, b);
    }

    fn add_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        if self.ring.is_one(&a.denominator)
            && self.ring.is_one(&b.denominator)
            && self.ring.is_one(&c.denominator)
        {
            self.ring
                .add_mul_assign(&mut a.numerator, &b.numerator, &c.numerator);
            return;
        }
        if self.ring.is_zero(&b.numerator) || self.ring.is_zero(&c.numerator) {
            return;
        }
        self.add_assign(a, &self.mul(b, c));
    }

    fn sub_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        if self.ring.is_one(&a.denominator)
            && self.ring.is_one(&b.denominator)
            && self.ring.is_one(&c.denominator)
        {
            self.ring
                .sub_mul_assign(&mut a.numerator, &b.numerator, &c.numerator);
            return;
        }
        if self.ring.is_zero(&b.numerator) || self.ring.is_zero(&c.numerator) {
            return;
        }
        self.sub_assign(a, &self.mul(b, c));
    }

    fn neg(&self, a: &Self::Element) -> Self::Element {
        Fraction {
            numerator: self.ring.neg(&a.numerator),
            denominator: a.denominator.clone(),
        }
    }
}

impl<R: EuclideanDomain + FractionNormalization + RootRing> RootRing for FractionField<R> {
    fn try_root(&self, a: &Self::Element, n: u64) -> Result<Self::Element, PowerError> {
        if n == 1 {
            return Ok(a.clone());
        }
        let numerator = self.ring.try_root(&a.numerator, n)?;
        let denominator = self.ring.try_root(&a.denominator, n)?;
        Ok(self.to_element(numerator, denominator, false))
    }
}

impl<R: EuclideanDomain + FractionNormalization> Ring for FractionField<R> {
    #[inline]
    fn kernels(&self) -> crate::kernels::RingKernels<'_, Self::Element> {
        self.ring.fraction_kernels()
    }

    /// Add the fractions, grouping equal denominators and merging the groups in a balanced tree.
    fn sum<I>(&self, elements: I) -> Self::Element
    where
        I: IntoIterator<Item = Self::Element>,
    {
        self.sum_grouped(elements)
    }

    fn zero(&self) -> Self::Element {
        Fraction {
            numerator: self.ring.zero(),
            denominator: self.ring.one(),
        }
    }

    fn one(&self) -> Self::Element {
        Fraction {
            numerator: self.ring.one(),
            denominator: self.ring.one(),
        }
    }

    #[inline]
    fn nth(&self, n: Integer) -> Self::Element {
        Fraction {
            numerator: self.ring.nth(n),
            denominator: self.ring.one(),
        }
    }

    fn pow(&self, b: &Self::Element, e: u64) -> Self::Element {
        Fraction {
            numerator: self.ring.pow(&b.numerator, e),
            denominator: self.ring.pow(&b.denominator, e),
        }
    }

    fn is_zero(&self, a: &Self::Element) -> bool {
        self.ring.is_zero(&a.numerator)
    }

    fn is_one(&self, a: &Self::Element) -> bool {
        self.ring.is_one(&a.numerator) && self.ring.is_one(&a.denominator)
    }

    fn negative_magnitude(&self, value: &Fraction<R>) -> Option<Fraction<R>> {
        Some(Fraction {
            numerator: self.ring.negative_magnitude(&value.numerator)?,
            denominator: value.denominator.clone(),
        })
    }

    fn one_is_gcd_unit() -> bool {
        false
    }

    fn characteristic(&self) -> Integer {
        self.ring.characteristic()
    }

    fn try_inv(&self, a: &Self::Element) -> Option<Self::Element> {
        if self.ring.is_zero(&a.numerator) {
            None
        } else {
            Some(self.inv(a))
        }
    }

    fn try_div(&self, a: &Self::Element, b: &Self::Element) -> Option<Self::Element> {
        if self.is_zero(b) {
            None
        } else {
            Some(self.div(a, b))
        }
    }

    fn format_mathml<W: std::fmt::Write>(
        &self,
        element: &Self::Element,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<bool, Error> {
        opts.write_in_mathml(self, element, state, f)
    }

    fn format<W: std::fmt::Write>(
        &self,
        element: &Self::Element,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<bool, Error> {
        element.write_fraction(
            opts,
            state,
            f,
            |x| self.ring.is_one(x),
            |x| self.ring.negative_magnitude(x),
            |x, child, out| opts.write_element(&self.ring, x, child, out),
        )
    }

    fn has_independent_elements(&self) -> bool {
        self.ring.has_independent_elements()
    }
}

impl<R> UniformlySampleableRing for FractionField<R>
where
    R: Field + FractionNormalization + UniformlySampleableRing,
{
    fn uniform_sampling_policy(&self) -> Self::SamplingPolicy {
        self.ring.uniform_sampling_policy()
    }
}

impl<R> SampleableRing for FractionField<R>
where
    R: EuclideanDomain + FractionNormalization + SampleableRing,
{
    type SamplingPolicy = R::SamplingPolicy;

    fn sample<G: rand::RngCore + ?Sized>(
        &self,
        rng: &mut G,
        policy: &Self::SamplingPolicy,
    ) -> Self::Element {
        Fraction {
            numerator: self.ring.sample(rng, policy),
            denominator: self.ring.one(),
        }
    }
}

impl<R: EuclideanDomain + FractionNormalization + OrderedRing> OrderedRing for FractionField<R> {
    fn cmp(&self, a: &Self::Element, b: &Self::Element) -> std::cmp::Ordering {
        let left = self.ring.mul(a.numerator_ref(), b.denominator_ref());
        let right = self.ring.mul(b.numerator_ref(), a.denominator_ref());
        let ordering = self.ring.cmp(&left, &right);
        let denominator = self.ring.mul(a.denominator_ref(), b.denominator_ref());

        if self.ring.sign(&denominator).is_lt() {
            ordering.reverse()
        } else {
            ordering
        }
    }
}

impl<R: Ring> SelfRing for Fraction<R>
where
    R::Element: SelfRing,
{
    fn is_zero(&self) -> bool {
        self.numerator.is_zero()
    }

    fn is_one(&self) -> bool {
        self.numerator.is_one() && self.denominator.is_one()
    }

    fn negative_magnitude(&self) -> Option<Self> {
        Some(Self {
            numerator: self.numerator.negative_magnitude()?,
            denominator: self.denominator.clone(),
        })
    }

    fn format<W: std::fmt::Write>(
        &self,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<bool, Error> {
        self.write_fraction(
            opts,
            state,
            f,
            SelfRing::is_one,
            SelfRing::negative_magnitude,
            |x, child, out| opts.write_value(x, child, out),
        )
    }
}

impl<R: Ring> Display for Fraction<R>
where
    R::Element: SelfRing,
{
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        PrintOptions::from_fmt(f)
            .write_value(self, PrintState::from_fmt(f), f)
            .map(|_| ())
    }
}

impl<R: EuclideanDomain + FractionNormalization> EuclideanDomain for FractionField<R> {
    fn rem(&self, _: &Self::Element, _: &Self::Element) -> Self::Element {
        self.zero()
    }

    fn quot_rem(&self, a: &Self::Element, b: &Self::Element) -> (Self::Element, Self::Element) {
        (self.div(a, b), self.zero())
    }

    fn gcd(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        let gcd_num = self.ring.gcd(&a.numerator, &b.numerator);
        let gcd_den = self.ring.gcd(&a.denominator, &b.denominator);

        let d1 = self.ring.quot_rem(&a.denominator, &gcd_den).0;
        let lcm = self.ring.mul(&d1, &b.denominator);

        Fraction {
            numerator: gcd_num,
            denominator: lcm,
        }
    }
}

impl<R: EuclideanDomain + FractionNormalization> Field for FractionField<R> {
    fn div(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        // TODO: optimize
        self.mul(a, &self.inv(b))
    }

    fn div_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.div(a, b);
    }

    fn inv(&self, a: &Self::Element) -> Self::Element {
        if self.ring.is_zero(&a.numerator) {
            panic!("Division by 0");
        }

        let f = self.ring.get_normalization_factor(&a.numerator);

        Fraction {
            numerator: self.ring.mul(&a.denominator, &f),
            denominator: self.ring.mul(&a.numerator, &f),
        }
    }
}

/// A rational number.
pub type Rational = Fraction<IntegerRing>;

impl UpgradeToField for IntegerRing {
    type Upgraded = Q;

    fn upgrade(self) -> Self::Upgraded {
        Q
    }

    fn upgrade_element(&self, element: <Self as Set>::Element) -> <Self::Upgraded as Set>::Element {
        Rational::from(element)
    }
}

impl Default for Rational {
    fn default() -> Self {
        Rational::zero()
    }
}

impl PartialEq<Integer> for Rational {
    fn eq(&self, other: &Integer) -> bool {
        self.denominator.is_one() && &self.numerator == other
    }
}

impl<T: Into<Integer> + Copy> PartialEq<T> for Rational {
    fn eq(&self, other: &T) -> bool {
        self.denominator.is_one() && self.numerator == (*other).into()
    }
}

impl<T: Into<Integer> + Copy> PartialEq<(T, T)> for Rational {
    fn eq(&self, other: &(T, T)) -> bool {
        self == &Rational::from((other.0.into(), other.1.into()))
    }
}

impl PartialOrd<Integer> for Rational {
    fn partial_cmp(&self, other: &Integer) -> Option<std::cmp::Ordering> {
        Some(self.numerator.cmp(&(other * self.denominator_ref())))
    }
}

impl<T: Into<Integer> + Copy> PartialOrd<T> for Rational {
    fn partial_cmp(&self, other: &T) -> Option<std::cmp::Ordering> {
        Some(
            self.numerator
                .cmp(&((*other).into() * self.denominator_ref())),
        )
    }
}

impl<T: Into<Integer> + Copy> PartialOrd<(T, T)> for Rational {
    fn partial_cmp(&self, other: &(T, T)) -> Option<std::cmp::Ordering> {
        Some(self.cmp(&Rational::from((other.0.into(), other.1.into()))))
    }
}

impl TryFrom<f64> for Rational {
    type Error = &'static str;

    /// Convert a floating point number to its exact rational number equivalent.
    /// Use [`Rational::truncate_denominator`] to get an approximation with a smaller denominator.
    #[inline]
    fn try_from(f: f64) -> Result<Self, Self::Error> {
        if !f.is_finite() {
            return Err("Cannot convert non-finite float to rational");
        }

        // taken from num-traits
        let bits: u64 = f.to_bits();
        let sign: i8 = if bits >> 63 == 0 { 1 } else { -1 };
        let mut exponent: i16 = ((bits >> 52) & 0x7ff) as i16;
        let mantissa = if exponent == 0 {
            (bits & 0xfffffffffffff) << 1
        } else {
            (bits & 0xfffffffffffff) | 0x10000000000000
        };
        // Exponent bias + mantissa shift
        exponent -= 1023 + 52;

        // superfluous factors of 2 will be divided out in the conversion to rational
        if exponent < 0 {
            Ok((
                (sign as i64 * mantissa as i64).into(),
                Integer::from(2).pow(-exponent as u64),
            )
                .into())
        } else {
            Ok((
                &Integer::from(sign as i64 * mantissa as i64)
                    * &Integer::from(2).pow(exponent as u64),
                1.into(),
            )
                .into())
        }
    }
}

impl<T: Into<Integer>> From<T> for Rational {
    #[inline]
    fn from(value: T) -> Self {
        Rational {
            numerator: value.into(),
            denominator: 1.into(),
        }
    }
}

impl From<&Rational> for Rational {
    fn from(value: &Rational) -> Self {
        value.clone()
    }
}

impl From<&Integer> for Rational {
    fn from(value: &Integer) -> Self {
        Rational {
            numerator: value.clone(),
            denominator: 1.into(),
        }
    }
}

impl<T: Into<Integer>> From<(T, T)> for Rational {
    #[inline]
    fn from((num, den): (T, T)) -> Self {
        Q.to_element(num.into(), den.into(), true)
    }
}

#[cfg(any(feature = "integer-gmp", feature = "float-mpfr"))]
impl From<rug::Rational> for Rational {
    fn from(value: rug::Rational) -> Self {
        #[cfg(feature = "integer-gmp")]
        {
            let (num, den) = value.into_numer_denom();
            return Q.to_element(
                MultiPrecisionInteger::from_raw(num).into(),
                MultiPrecisionInteger::from_raw(den).into(),
                false,
            );
        }
        #[cfg(feature = "integer-malachite")]
        {
            let value = value.to_string();
            let (num, den) = value.split_once('/').unwrap_or((&value, "1"));
            Q.to_element(num.parse().unwrap(), den.parse().unwrap(), false)
        }
    }
}

#[cfg(feature = "float-astro")]
impl From<malachite_q::Rational> for Rational {
    fn from(value: malachite_q::Rational) -> Self {
        let value = value.to_string();
        if let Some((num, den)) = value.split_once('/') {
            Q.to_element(num.parse().unwrap(), den.parse().unwrap(), false)
        } else {
            Q.to_element(value.parse().unwrap(), Integer::one(), false)
        }
    }
}

impl ToFiniteField<u32> for Rational {
    fn to_finite_field(&self, field: &Zp) -> <Zp as Set>::Element {
        field.div(
            &self.numerator.to_finite_field(field),
            &self.denominator.to_finite_field(field),
        )
    }
}

impl ToFiniteField<u64> for Rational {
    fn to_finite_field(&self, field: &Zp64) -> <Zp64 as Set>::Element {
        field.div(
            &self.numerator.to_finite_field(field),
            &self.denominator.to_finite_field(field),
        )
    }
}

impl ToFiniteField<Two> for Rational {
    fn to_finite_field(&self, field: &Z2) -> <Z2 as Set>::Element {
        field.div(
            &self.numerator.to_finite_field(field),
            &self.denominator.to_finite_field(field),
        )
    }
}

impl Rational {
    pub fn new<T: Into<Integer>>(num: T, den: T) -> Rational {
        let d = den.into();
        if d.is_zero() {
            panic!("Cannot create a rational number with zero denominator");
        }

        Q.to_element(num.into(), d, true)
    }

    pub fn from_int_unchecked<T: Into<Integer>>(num: T, den: T) -> Rational {
        Q.to_element(num.into(), den.into(), false)
    }

    pub fn is_negative(&self) -> bool {
        self.numerator < 0
    }

    pub fn is_integer(&self) -> bool {
        self.denominator.is_one()
    }

    pub fn zero() -> Rational {
        Rational {
            numerator: 0.into(),
            denominator: 1.into(),
        }
    }

    pub fn one() -> Rational {
        Rational {
            numerator: 1.into(),
            denominator: 1.into(),
        }
    }

    pub fn abs(&self) -> Rational {
        if self.is_negative() {
            self.clone().neg()
        } else {
            self.clone()
        }
    }

    pub fn is_zero(&self) -> bool {
        self.numerator.is_zero()
    }

    pub fn is_one(&self) -> bool {
        self.numerator.is_one() && self.denominator.is_one()
    }

    pub fn pow(&self, e: u64) -> Rational {
        Q.pow(self, e)
    }

    pub fn inv(&self) -> Rational {
        Q.inv(self)
    }

    pub fn neg(&self) -> Rational {
        Q.neg(self)
    }

    pub fn gcd(&self, other: &Rational) -> Rational {
        Q.gcd(self, other)
    }

    /// Add the rationals in `terms`, returning zero if there are none.
    ///
    /// Terms with equal denominators are added first and the partial sums are
    /// combined in a balanced tree. This is faster than adding the terms one by one.
    pub fn sum<T: Borrow<Rational>>(terms: impl IntoIterator<Item = T>) -> Rational {
        Q.sum(terms.into_iter().map(|t| t.borrow().clone()))
    }

    /// Multiply the rationals in `factors`, returning one if there are none.
    pub fn product<T: Borrow<Rational>>(factors: impl IntoIterator<Item = T>) -> Rational {
        let mut factors = factors.into_iter();
        let Some(first) = factors.next() else {
            return Rational::one();
        };
        let mut product = first.borrow().clone();
        for f in factors {
            Q.mul_assign(&mut product, f.borrow());
        }
        product
    }

    /// Convert to the nearest `f64`, with ties to even.
    ///
    /// The result is rounded once, from the exact quotient, including for
    /// subnormal results. Values that round beyond `f64::MAX` become infinite
    /// and values of at most half the smallest subnormal become a signed zero
    /// (the tie `2^-1075` rounds to even, i.e. to zero).
    pub fn to_f64(&self) -> f64 {
        /// Round `(q + δ) * 2^e` to the nearest `f64`, ties to even, where
        /// `0 <= δ < 1` and `sticky` says whether `δ > 0`. `q` must have at
        /// least one bit below the `f64` grid, so that `δ` only acts as a sticky bit.
        fn round_to_f64(negative: bool, q: u128, sticky: bool, e: i64) -> f64 {
            const INFINITY: u64 = 0x7ff0_0000_0000_0000;
            let sign = u64::from(negative) << 63;
            // The value lies in [2^(t - 1), 2^t).
            let t = e + i64::from(128 - q.leading_zeros());
            if t > 1024 {
                return f64::from_bits(sign | INFINITY);
            }
            // A normal f64 keeps 53 bits; a subnormal one the bits down to 2^-1074.
            let normal = t > -1022;
            let dropped = if normal {
                t - e - i64::from(f64::MANTISSA_DIGITS)
            } else {
                -1074 - e
            };
            debug_assert!(dropped >= 1);

            let mut m = u32::try_from(dropped)
                .ok()
                .and_then(|d| q.checked_shr(d))
                .unwrap_or(0) as u64;
            // A value below 2^-1075 has no bit at the half position.
            if let Some(half) = u32::try_from(dropped - 1)
                .ok()
                .and_then(|d| 1u128.checked_shl(d))
                && q & half != 0
                && (sticky || q & (half - 1) != 0 || m & 1 == 1)
            {
                m += 1;
            }
            // A normal `m` includes the leading bit, so adding it to the
            // exponent field less one carries a round-up into the next binade
            // (and into infinity from the largest one). A subnormal `m` is the
            // bit pattern itself, including the carry to the smallest normal.
            let bits = if normal {
                (((t + 1021) as u64) << 52) + m
            } else {
                m
            };
            f64::from_bits(sign | bits)
        }

        fn fixed_abs(value: &Integer) -> Option<u128> {
            match value {
                Integer::Single(value) => Some(u128::from(value.unsigned_abs())),
                Integer::Double(value) => Some(value.get().unsigned_abs()),
                Integer::Large(_) => None,
            }
        }

        let negative = self.numerator.is_negative();
        if self.numerator.is_zero() {
            return 0.0;
        }

        match (fixed_abs(&self.numerator), fixed_abs(&self.denominator)) {
            // Both casts are exact, so the division rounds once.
            (Some(n), Some(d)) if n <= 1 << 53 && d <= 1 << 53 => {
                let q = n as f64 / d as f64;
                if negative { -q } else { q }
            }
            // With the numerator scaled to 128 bits, the quotient has at least
            // 64 bits. The result is normal since it lies in [2^-128, 2^128).
            (Some(n), Some(d)) if d >> 64 == 0 => {
                let shift = n.leading_zeros();
                let n = n << shift;
                round_to_f64(negative, n / d, n % d != 0, -i64::from(shift))
            }
            _ => {
                // Scale so that the quotient has 54 or 55 bits. A subnormal
                // result then has at least 2 bits below its grid.
                let n = self.numerator.abs();
                let d = &self.denominator;
                let shift = 54 + d.significant_bits() as i64 - n.significant_bits() as i64;
                let (q, r) = if shift >= 0 {
                    (n << shift as u64).quot_rem(d)
                } else {
                    n.quot_rem(&(d << shift.unsigned_abs()))
                };
                let q = u128::try_from(q).expect("the quotient has at most 55 bits");
                round_to_f64(negative, q, !r.is_zero(), -shift)
            }
        }
    }

    /// Return a best approximation of the rational number where the denominator
    /// is less than or equal to `max_denominator`.
    pub fn truncate_denominator(&self, max_denominator: &Integer) -> Rational {
        assert!(!max_denominator.is_zero() && !max_denominator.is_negative());

        if self.denominator_ref() < max_denominator {
            return self.clone();
        }

        let (mut p0, mut q0, mut p1, mut q1) = (
            Integer::zero(),
            Integer::one(),
            Integer::one(),
            Integer::zero(),
        );

        let (mut n, mut d) = (self.numerator_ref().abs(), self.denominator());
        loop {
            let a = &n / &d;
            let q2 = &q0 + &(&a * &q1);
            if &q2 > max_denominator {
                break;
            }
            (p1, p0, q0, q1) = (p0 + &(&a * &p1), p1, q1, q2);
            (d, n) = (&n - &a * &d, d);
        }

        let k = &(max_denominator - &q0) / &q1;
        let bound1: Rational = (p0 + &(&k * &p1), &q0 + &(&k * &q1)).into();
        let bound2: Rational = (p1, q1).into();

        let res = if (&bound2 - self).abs() <= (&bound1 - self).abs() {
            bound2
        } else {
            bound1
        };

        if self.is_negative() { res.neg() } else { res }
    }

    /// Round the rational to the one with the smallest numerator or denominator in the interval
    /// `[self * (1-relative_error), self * (1+relative_error)]`, where
    /// `0 < relative_error < 1`.
    pub fn round(&self, relative_error: &Rational) -> Rational {
        if self.is_zero() {
            return Rational::zero();
        }

        if self.is_negative() {
            self.round_in_interval(
                self.clone() * (Rational::one() + relative_error),
                self.clone() * (Rational::one() - relative_error),
            )
        } else {
            self.round_in_interval(
                self.clone() * (Rational::one() - relative_error),
                self.clone() * (Rational::one() + relative_error),
            )
        }
    }

    /// Round the rational to the one with the smallest numerator or denominator in the interval
    /// `[l, u]`, where `l < u`.
    pub fn round_in_interval(&self, mut l: Rational, mut u: Rational) -> Rational {
        assert!(l < u);

        let mut flip = false;
        if l.is_negative() && u.is_negative() {
            flip = true;
            (l, u) = (-u, -l);
        } else if l.is_negative() {
            return Rational::zero();
        }

        // use continued fractions to find the best approximation in an interval
        let (mut ln, mut ld) = (l.numerator(), l.denominator());
        let (mut un, mut ud) = (u.numerator(), u.denominator());

        // h1/k1 accumulates the shared continued fraction terms of l and u
        let (mut h1, mut h0, mut k1, mut k0): (Integer, Integer, Integer, Integer) =
            (1.into(), 0.into(), 0.into(), 1.into());

        loop {
            let a = &(&ln - &1.into()) / &ld; // get next term in continued fraction
            (ld, ud, ln, un) = (&un - &a * &ud, &ln - &a * &ld, ud, ld); // subtract and invert
            (h1, h0) = (&a * &h1 + &h0, h1);
            (k1, k0) = (&a * &k1 + &k0, k1);
            if ln <= ld {
                let res: Rational = (h1 + &h0, k1 + &k0).into();

                if flip {
                    return -res;
                } else {
                    return res;
                }
            }
        }
    }

    /// Round to the nearest integer towards zero.
    pub fn floor(&self) -> Integer {
        self.numerator_ref() / self.denominator_ref()
    }

    /// Round to the nearest integer away from zero.
    pub fn ceil(&self) -> Integer {
        if self.is_negative() {
            (self.numerator().clone() + 1) / self.denominator_ref() - 1
        } else {
            ((self.numerator().clone() - 1) / self.denominator_ref()) + 1
        }
    }

    pub fn round_to_nearest_integer(&self) -> Integer {
        if self.is_negative() {
            (self - &(1, 2).into()).floor()
        } else {
            (self + &(1, 2).into()).floor()
        }
    }

    /// Reconstruct a rational number `q` from a value `v` in a prime field `p`,
    /// such that `q ≡ v mod p`.
    ///
    /// From "Maximal Quotient Rational Reconstruction: An Almost
    /// Optimal Algorithm for Rational Reconstruction" by Monagan.
    pub fn maximal_quotient_reconstruction(
        v: &Integer,
        p: &Integer,
        acceptance_scale: Option<Integer>,
    ) -> Result<Rational, &'static str> {
        Self::maximal_quotient_candidate(v, p, acceptance_scale, false)
    }

    /// Propose a rational number from a CRT residue `v` modulo `m` even if
    /// some of its component residues are wrong. The caller must check the
    /// agreement modulus `gcd(m, v * denominator - numerator)` and verify the
    /// candidate independently before accepting it.
    ///
    /// If `a/b` agrees modulo `m/e`, the pair `(e*a, e*b)` satisfies the full
    /// congruence. A large quotient can therefore reveal this pair when
    /// enough good images outweigh the size of the errors. Reduce the pair
    /// instead of rejecting the common factor as in the strict algorithm.
    pub fn maximal_quotient_reconstruction_with_errors(
        v: &Integer,
        m: &Integer,
    ) -> Result<Rational, &'static str> {
        // A zero numerator never appears as a nonzero Euclidean remainder.
        // It is plausible when the zero residues outweigh the others.
        let zeros = v.gcd(m);
        if &zeros * &zeros > *m {
            return Ok(Rational::zero());
        }
        Self::maximal_quotient_candidate(v, m, None, true)
    }

    fn maximal_quotient_candidate(
        v: &Integer,
        p: &Integer,
        acceptance_scale: Option<Integer>,
        allow_errors: bool,
    ) -> Result<Rational, &'static str> {
        let mut acceptance_scale = match acceptance_scale {
            Some(t) => t.clone(),
            None => {
                // set t to 2^20*ceil(log2(m))
                let ceil_log2 = match &p {
                    Integer::Single(n) => u64::BITS as u64 - (*n as u64).leading_zeros() as u64,
                    Integer::Double(n) => {
                        u128::BITS as u64 - (n.get() as u128).leading_zeros() as u64
                    }
                    Integer::Large(n) => n.significant_bits().into(),
                };

                &Integer::new(2i64 << 10) * &Integer::new(ceil_log2 as i64)
            }
        };

        if v.is_zero() {
            return if p > &acceptance_scale {
                Ok(Rational::zero())
            } else {
                Err("Could not reconstruct: u=0 and t <= m")
            };
        }

        let mut n = Integer::zero();
        let mut d = Integer::zero();
        let (mut t, mut old_t) = (Integer::one(), Integer::zero());
        let (mut r, mut old_r) = (if v.is_negative() { v + p } else { v.clone() }, p.clone());

        while !r.is_zero() && old_r > acceptance_scale {
            let (q, next_r) = old_r.quot_rem(&r);
            if q > acceptance_scale {
                n = r.clone();
                d = t.clone();
                acceptance_scale = q.clone();
            }
            (r, old_r) = (next_r, r);

            let mut next_t = old_t;
            Z.sub_mul_assign(&mut next_t, &q, &t);
            (t, old_t) = (next_t, t);
        }

        if d.is_zero() || (!allow_errors && !Z.gcd(&n, &d).is_one()) {
            return Err("Reconstruction failed");
        }
        if d < Integer::zero() {
            n = n.neg();
            d = d.neg();
        }

        Ok((n, d).into())
    }

    /// Return the rational number that corresponds to `f` evaluated at sample point `sample`,
    /// i.e. `f(sample)`, if such a number exists and if the evaluations were not unlucky.
    ///
    /// The procedure can be repeated with a different starting prime, by setting `prime_start`
    /// to a non-zero value.
    pub fn rational_reconstruction<
        F: Fn(&Zp, &[<Zp as Set>::Element]) -> <Zp as Set>::Element,
        R: Ring,
    >(
        f: F,
        sample: &[R::Element],
        prime_start: Option<usize>,
    ) -> Result<Rational, &'static str>
    where
        Zp: FiniteFieldCore<u32>,
        R::Element: ToFiniteField<u32>,
    {
        let mut cur_result = Integer::one();
        let mut prime_accum = Integer::one();
        let mut prime_sample_point = vec![];
        let mut primes =
            PrimeIteratorU64::new(u32::get_large_prime() as u64 + prime_start.unwrap_or(0) as u64);

        let mut last_guess = Rational::zero();
        for i in 0..sample.len() {
            let Some(p) = primes.next() else {
                return Err("Ran out of primes for rational reconstruction");
            };
            if p > u32::MAX as u64 {
                return Err("Ran out of primes for rational reconstruction");
            }

            let field = FiniteField::<u32>::new(p as u32);
            prime_sample_point.clear();
            for x in sample {
                prime_sample_point.push(x.to_finite_field(&field));
            }

            let eval = f(&field, &prime_sample_point);

            let eval_conv = field.from_element(&eval).to_integer();

            if i == 0 {
                cur_result = eval_conv;
            } else {
                let new_result = Integer::chinese_remainder(
                    eval_conv,
                    cur_result.clone(),
                    Integer::Single(p as i64),
                    prime_accum.clone(),
                );

                if cur_result == new_result {
                    return Ok(last_guess);
                }
                cur_result = new_result;
            }

            prime_accum *= &Integer::Single(p as i64);

            if cur_result < Integer::zero() {
                cur_result += &prime_accum;
            }

            if let Ok(q) =
                Rational::maximal_quotient_reconstruction(&cur_result, &prime_accum, None)
            {
                if q == last_guess {
                    return Ok(q);
                } else {
                    last_guess = q;
                }
            }
        }

        Err("Reconstruction failed")
    }
}

impl PartialOrd for Rational {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Rational {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        if self.denominator == other.denominator {
            return self.numerator.cmp(&other.numerator);
        }

        let a = self.numerator_ref() * other.denominator_ref();
        let b = self.denominator_ref() * other.numerator_ref();

        a.cmp(&b)
    }
}

impl Add<Rational> for Rational {
    type Output = Rational;

    fn add(self, other: Rational) -> Self::Output {
        Q.add(&self, &other)
    }
}

impl Sub<Rational> for Rational {
    type Output = Rational;

    fn sub(self, other: Rational) -> Self::Output {
        self.add(&other.neg())
    }
}

impl Mul<Rational> for Rational {
    type Output = Rational;

    fn mul(self, other: Rational) -> Self::Output {
        Q.mul(&self, &other)
    }
}

impl Div<Rational> for Rational {
    type Output = Rational;

    fn div(self, other: Rational) -> Self::Output {
        Q.div(&self, &other)
    }
}

impl<'a> Add<&'a Rational> for Rational {
    type Output = Rational;

    fn add(self, other: &'a Rational) -> Self::Output {
        Q.add(&self, other)
    }
}

impl<'a> Sub<&'a Rational> for Rational {
    type Output = Rational;

    fn sub(self, other: &'a Rational) -> Self::Output {
        self.add(&other.neg())
    }
}

impl<'a> Mul<&'a Rational> for Rational {
    type Output = Rational;

    fn mul(self, other: &'a Rational) -> Self::Output {
        Q.mul(&self, other)
    }
}

impl<'a> Div<&'a Rational> for Rational {
    type Output = Rational;

    fn div(self, other: &'a Rational) -> Self::Output {
        Q.div(&self, other)
    }
}

impl<'a> Add<&'a Rational> for &Rational {
    type Output = Rational;

    fn add(self, other: &'a Rational) -> Self::Output {
        Q.add(self, other)
    }
}

impl<'a> Sub<&'a Rational> for &Rational {
    type Output = Rational;

    fn sub(self, other: &'a Rational) -> Self::Output {
        Q.sub(self, other)
    }
}

impl Neg for Rational {
    type Output = Self;
    fn neg(self) -> Self::Output {
        Q.neg(&self)
    }
}

impl<'a> Mul<&'a Rational> for &Rational {
    type Output = Rational;

    fn mul(self, other: &'a Rational) -> Self::Output {
        Q.mul(self, other)
    }
}

impl<'a> Div<&'a Rational> for &Rational {
    type Output = Rational;

    fn div(self, other: &'a Rational) -> Self::Output {
        Q.div(self, other)
    }
}

impl<'a> AddAssign<&'a Rational> for Rational {
    fn add_assign(&mut self, other: &'a Rational) {
        Q.add_assign(self, other)
    }
}

impl<'a> SubAssign<&'a Rational> for Rational {
    fn sub_assign(&mut self, other: &'a Rational) {
        Q.sub_assign(self, other)
    }
}

impl<'a> MulAssign<&'a Rational> for Rational {
    fn mul_assign(&mut self, other: &'a Rational) {
        Q.mul_assign(self, other)
    }
}

impl<'a> DivAssign<&'a Rational> for Rational {
    fn div_assign(&mut self, other: &'a Rational) {
        Q.div_assign(self, other)
    }
}

impl AddAssign<Rational> for Rational {
    fn add_assign(&mut self, other: Rational) {
        Q.add_assign(self, &other)
    }
}

impl SubAssign<Rational> for Rational {
    fn sub_assign(&mut self, other: Rational) {
        Q.sub_assign(self, &other)
    }
}

impl MulAssign<Rational> for Rational {
    fn mul_assign(&mut self, other: Rational) {
        Q.mul_assign(self, &other)
    }
}

impl DivAssign<Rational> for Rational {
    fn div_assign(&mut self, other: Rational) {
        Q.div_assign(self, &other)
    }
}

impl<'a> std::iter::Sum<&'a Self> for Rational {
    fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        Rational::sum(iter)
    }
}

impl std::iter::Sum<Self> for Rational {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        Q.sum(iter)
    }
}

#[cfg(test)]
mod test {
    use crate::domains::{
        OrderedRing, RealEmbedding, Ring, RingOps,
        float::{ElementaryFunctions, Float},
        integer::{Integer, Z},
        rational::{FractionField, Q, Rational},
    };

    #[test]
    fn maximal_quotient_with_inconsistent_residues() {
        // One inconsistent residue modulo 101, with a much larger good modulus.
        let good = Integer::from(1_000_000_000_039i64);
        let bad = Integer::from(101);
        let modulus = &good * &bad;
        for numerator in [0, -7, 17] {
            let value = &good + Integer::from(numerator);
            assert!(Rational::maximal_quotient_reconstruction(&value, &modulus, None).is_err());
            let guess = Rational::maximal_quotient_reconstruction_with_errors(&value, &modulus);
            assert_eq!(guess, Ok(Rational::from(numerator)));
        }
    }

    #[test]
    fn rounding() {
        let r: Rational = (11, 10).into();
        let res = r.round_in_interval((1, 1).into(), (12, 10).into());
        assert_eq!(res, (1, 1));

        let r: Rational = (11, 10).into();
        let res = r.round_in_interval((2, 1).into(), (3, 1).into());
        assert_eq!(res, (2, 1));

        let r: Rational = (503, 1500).into();
        let res = r.round(&(1, 10).into());
        assert_eq!(res, (1, 3));

        let r: Rational = (-503, 1500).into();
        let res = r.round(&(1, 10).into());
        assert_eq!(res, (-1, 3));

        let r = Float::new(1000).pi().to_rational();
        let res = r.round(&(1, 100000000).into());
        assert_eq!(res, (93343, 29712));
    }

    #[test]
    fn fraction_int() {
        let f = FractionField::new(Z);
        let b = f.nth((-3).into());
        let d = crate::arith!(f, &(&100 + &b) / &b);
        assert_eq!(d, f.to_element((-97).into(), 3.into(), false));
    }

    #[test]
    fn fused_products_with_zero() {
        let third = Rational::from((1, 3));
        for (b, c) in [(0.into(), (2, 5).into()), ((2, 5).into(), 0.into())] {
            let (b, c): (Rational, Rational) = (b, c);
            for start in [Rational::zero(), third.clone()] {
                let mut a = start.clone();
                Q.add_mul_assign(&mut a, &b, &c);
                assert_eq!(a, start);
                Q.sub_mul_assign(&mut a, &b, &c);
                assert_eq!(a, start);
            }
        }
    }

    #[test]
    fn ordered_fraction_comparison() {
        let f = FractionField::new(Z);
        let negative: Rational = (-1, 2).into();
        let half: Rational = (1, 2).into();
        let two_thirds: Rational = (2, 3).into();

        assert_eq!(f.sign(&negative), std::cmp::Ordering::Less);
        assert_eq!(f.sign(&Rational::zero()), std::cmp::Ordering::Equal);
        assert_eq!(f.cmp(&half, &two_thirds), std::cmp::Ordering::Less);
        assert_eq!(f.try_cmp(&half, &two_thirds), Ok(std::cmp::Ordering::Less));
    }

    #[test]
    fn sum_and_product() {
        let mut terms: Vec<Rational> = vec![];
        let mut state = 12345u64;
        for i in 0..300i64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let num = (state >> 40) as i64 % 1000 - 500;
            let den = match i % 6 {
                0 => 1,
                1 => 6,
                2 => 1 + (state >> 20) as i64 % 30,
                3 => -(1 + (state >> 20) as i64 % 30),
                4 => 1 << (i % 20),
                _ => 1 + (state >> 10) as i64 % 1000,
            };
            terms.push(Rational::new(num, den));
        }
        terms.push(Rational::zero());

        let pairwise = terms.iter().fold(Rational::zero(), |a, b| a + b);
        assert_eq!(Rational::sum(&terms), pairwise);
        assert_eq!(terms.iter().sum::<Rational>(), pairwise);
        assert_eq!(terms.clone().into_iter().sum::<Rational>(), pairwise);
        assert_eq!(Q.sum(terms.clone()), pairwise);

        // terms that cancel, sums that reduce, integers only, and the empty sum
        assert_eq!(Rational::sum([(1, 6), (1, 3), (-1, 2)].map(Rational::from)), 0);
        assert_eq!(Rational::sum([(1, 6), (1, 6), (1, 6)].map(Rational::from)), (1, 2));
        assert_eq!(Rational::sum([(1, 4), (3, 4), (5, 2)].map(Rational::from)), (7, 2));
        assert_eq!(Rational::sum([3, -5, 7].map(Rational::from)), 5);
        assert_eq!(Rational::sum(Vec::<Rational>::new()), 0);
        let big = Integer::one() << 200u32;
        let big_terms = [
            Rational::from_int_unchecked(1.into(), big.clone()),
            Rational::from_int_unchecked(1.into(), &big * 3),
        ];
        assert_eq!(Rational::sum(&big_terms), &big_terms[0] + &big_terms[1]);

        let pairwise = terms[..40]
            .iter()
            .filter(|t| !t.is_zero())
            .fold(Rational::one(), |a, b| a * b);
        let factors = terms[..40].iter().filter(|t| !t.is_zero());
        assert_eq!(Rational::product(factors), pairwise);
        assert_eq!(Rational::product(Vec::<Rational>::new()), 1);
        assert_eq!(Rational::product([(2, 3), (3, 4), (0, 1)].map(Rational::from)), 0);
    }

    #[test]
    fn rational_to_f64_with_large_components() {
        let scale = Integer::one() << 4096u32;
        let rational = Rational::from_int_unchecked(&scale * 3, scale * 2);

        assert_eq!(rational.to_f64(), 1.5);
    }

    mod to_f64 {
        use std::cmp::Ordering;

        use crate::domains::{integer::Integer, rational::Rational};

        fn pow2(k: u64) -> Integer {
            Integer::one() << k
        }

        /// The exact value `m * 2^k` of the finite non-negative `f64` with these
        /// bits; the bits of infinity give `2^1024`, which places the overflow
        /// threshold halfway between `f64::MAX` and `2^1024`.
        fn value(bits: u64) -> (Integer, i64) {
            let (exponent, fraction) = ((bits >> 52) as i64, bits & ((1 << 52) - 1));
            if exponent == 0 {
                (fraction.into(), -1074)
            } else {
                ((fraction | 1 << 52).into(), exponent - 1075)
            }
        }

        /// Compare `n / d` with `(m1 * 2^k1 + m2 * 2^k2) / 2`.
        fn cmp_midpoint(
            n: &Integer,
            d: &Integer,
            (m1, k1): (Integer, i64),
            (m2, k2): (Integer, i64),
        ) -> Ordering {
            let k = k1.min(k2);
            let mid = &(m1 << (k1 - k) as u64) + &(m2 << (k2 - k) as u64);
            // Compare 2n * 2^-k with mid * d.
            let (lhs, rhs) = (n << 1u64, &mid * d);
            if k <= 0 {
                (lhs << k.unsigned_abs()).cmp(&rhs)
            } else {
                lhs.cmp(&(rhs << k as u64))
            }
        }

        /// Assert that `r.to_f64()` is the nearest `f64` to `r`, ties to even,
        /// by comparing `r` with the midpoints to the neighbouring doubles.
        fn check(r: &Rational) {
            let x = r.to_f64();
            let bits = x.abs().to_bits();
            assert!(bits <= f64::INFINITY.to_bits(), "{r} -> {x}");
            assert_eq!(x.is_sign_negative(), r.is_negative(), "{r} -> {x}");
            let (n, d) = (r.numerator_ref().abs(), r.denominator_ref().clone());
            let even = bits & 1 == 0;
            if bits > 0 {
                let c = cmp_midpoint(&n, &d, value(bits - 1), value(bits));
                assert!(c.is_gt() || c.is_eq() && even, "{r} -> {x:e} ({bits:#x})");
            }
            if bits < f64::INFINITY.to_bits() {
                let c = cmp_midpoint(&n, &d, value(bits), value(bits + 1));
                assert!(c.is_lt() || c.is_eq() && even, "{r} -> {x:e} ({bits:#x})");
            }
        }

        fn splitmix(state: &mut u64) -> u64 {
            *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = *state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        /// A random positive integer with exactly `bits` bits and random low bits,
        /// often with long runs of ones or zeros, which give near-ties.
        fn random_integer(state: &mut u64, bits: u64) -> Integer {
            let mut x = Integer::one();
            let mut left = bits - 1;
            while left > 0 {
                let take = left.min(64);
                let word = match splitmix(state) % 4 {
                    0 => 0,
                    1 => u64::MAX,
                    _ => splitmix(state),
                };
                x = &(x << take) + &Integer::from(word >> (64 - take));
                left -= take;
            }
            x
        }

        #[test]
        fn fixed_width_parts() {
            let mut state = 181;
            for _ in 0..100000 {
                let nb = 1 + splitmix(&mut state) % 127;
                let db = 1 + splitmix(&mut state) % 127;
                let n = random_integer(&mut state, nb);
                let d = random_integer(&mut state, db);
                let r = Rational::from((n, d));
                check(&r);
                check(&-r);
            }
            for (n, d, bits) in [
                (4611686018431091606i128, 9, 0x439c71c71c71e03a),
                (4611686018432326173, 11, 0x439745d1745d32ac),
                (4611686018436029874, 17, 0x438e1e1e1e1e5c2c),
                (2255803548589272226, 2251909, 0x426d277748a97617),
                ((1 << 62) + (1 << 9) + 1, 3, 0x43b5555555555556),
                (
                    810572757193643899615521238073,
                    834163312809,
                    0x43aaf87b793edb96,
                ),
            ] {
                let r = Rational::from((n, d));
                assert_eq!(r.to_f64().to_bits(), bits, "{r}");
                assert_eq!((-r).to_f64().to_bits(), bits | 1 << 63);
            }
        }

        #[test]
        fn large_parts() {
            let mut state = 1181;
            for _ in 0..20000 {
                let nb = 1 + splitmix(&mut state) % 1200;
                let db = match splitmix(&mut state) % 3 {
                    // a quotient near the subnormal range or the overflow threshold
                    0 => nb + 1050 + splitmix(&mut state) % 40,
                    1 => nb.saturating_sub(1005 + splitmix(&mut state) % 30).max(1),
                    _ => 1 + splitmix(&mut state) % 1200,
                };
                let n = random_integer(&mut state, nb);
                let d = random_integer(&mut state, db);
                let r = Rational::from((n, d));
                check(&r);
                check(&-r);
            }
        }

        #[test]
        fn ties_subnormals_and_overflow() {
            let mut state = 2181;
            // Exact ties, at every scale, including the subnormal range.
            for _ in 0..5000 {
                let bits = 1 + splitmix(&mut state) % 60;
                let n = &(random_integer(&mut state, bits) << 1u64) + &Integer::one();
                let k = splitmix(&mut state) % 1200;
                let r = Rational::from((n.clone(), pow2(k)));
                check(&r);
                check(&-r);
                if k < 128 {
                    check(&Rational::from((n << k, Integer::one())));
                }
            }

            let cases = [
                // just below and above 53-bit midpoints of large integers
                (
                    &(&(&pow2(200) + &pow2(148)) + &pow2(147)) - &pow2(130),
                    Integer::one(),
                    0x4c70000000000001,
                ),
                (&pow2(200) + &pow2(147), Integer::one(), 0x4c70000000000000),
                (
                    &(&pow2(200) + &pow2(147)) + &Integer::one(),
                    Integer::one(),
                    0x4c70000000000001,
                ),
                // the overflow threshold 2^1024 - 2^970 is a tie that rounds to infinity
                (
                    &(&pow2(1024) - &pow2(970)) - &Integer::one(),
                    Integer::one(),
                    f64::MAX.to_bits(),
                ),
                (
                    &pow2(1024) - &pow2(970),
                    Integer::one(),
                    f64::INFINITY.to_bits(),
                ),
                (
                    &pow2(1100) * &Integer::from(3),
                    Integer::from(7),
                    f64::INFINITY.to_bits(),
                ),
                // subnormals that a first rounding to 53 or 64 bits sends to a false tie
                (
                    &(&Integer::from(5) * &pow2(59)) + &Integer::one(),
                    pow2(1134),
                    0x3,
                ),
                (
                    &(&Integer::from(5) * &pow2(79)) + &Integer::one(),
                    pow2(1154),
                    0x3,
                ),
                (
                    &(&Integer::from(7) * &pow2(79)) - &Integer::one(),
                    pow2(1154),
                    0x3,
                ),
                (&pow2(59) + &Integer::one(), pow2(1134), 0x1),
                (
                    &(&Integer::from(3) * &pow2(80)) - &Integer::one(),
                    pow2(1155),
                    0x1,
                ),
                (
                    &(&pow2(121) + &pow2(69)) + &Integer::one(),
                    pow2(1144),
                    (1 << 51) + 1,
                ),
                // the band [2^-1075, 2^-1074): zero only at the tie 2^-1075
                (Integer::one(), pow2(1075), 0),
                (Integer::from(5), pow2(1077), 0x1),
                (Integer::one(), &pow2(1075) - &Integer::one(), 0x1),
                (Integer::from(3), &pow2(1076) + &Integer::one(), 0x1),
                (Integer::one(), &pow2(1075) + &Integer::one(), 0),
                // rounding up from the largest subnormal to the smallest normal
                (
                    &pow2(53) - &Integer::one(),
                    pow2(1075),
                    f64::MIN_POSITIVE.to_bits(),
                ),
            ];
            for (n, d, bits) in cases {
                let r = Rational::from((n, d));
                assert_eq!(r.to_f64().to_bits(), bits, "{r}");
                assert_eq!((-r).to_f64().to_bits(), bits | 1 << 63);
            }
        }
    }
}
