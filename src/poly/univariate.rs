//! Univariate polynomials and their ring.

#![warn(missing_docs)]

use std::{
    cmp::Ordering,
    collections::HashMap,
    ops::{Add, Div, Mul, Neg, RangeInclusive, Sub},
    sync::{Arc, LazyLock, OnceLock, RwLock},
};

use numerica::domains::float::{ComplexBall, Float, RealBall};
use rand::Rng;

use crate::{
    arith,
    atom::Atom,
    domains::{
        EuclideanDomain, Field, InternalOrdering, Ring, RingOps, SampleableRing, SelfRing, Set,
        algebraic::{AlgebraicExtension, AlgebraicNumber},
        finite_field::{FiniteFieldCore, Zp, Zp64},
        float::{Complex, ElementaryFunctions, F64, FloatField, Numeric, Scalar},
        integer::{Integer, IntegerRing, Z},
        rational::{Q, Rational, RationalField},
        rational_polynomial::{
            FromNumeratorAndDenominator, RationalPolynomial, RationalPolynomialField,
        },
    },
    printer::{PrintOptions, PrintState},
    transcendental::{root, root_var},
};

use super::{
    NonZeroMask, PolyVariable, PositiveExponent,
    factor::Factorize,
    gcd::PolynomialGCD,
    polynomial::{MultivariatePolynomial, PolynomialRing},
};

/// A univariate polynomial ring.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct UnivariatePolynomialRing<R: Ring> {
    ring: R,
    variable: Arc<PolyVariable>,
}

/// Sampling policy for a univariate polynomial ring.
///
/// A degree is sampled from `degree`, then every coefficient through that
/// degree is sampled using `coefficient`. A zero leading coefficient can make
/// the resulting polynomial's actual degree smaller.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnivariatePolynomialSamplingPolicy<P> {
    /// Inclusive range from which the degree bound is sampled.
    pub degree: RangeInclusive<usize>,
    /// Policy used to sample every coefficient.
    pub coefficient: P,
}

/// Fixed-width prime fields supported by dense Hu-Monagan root recovery.
pub(crate) trait DenseRootPrimeField: Field {
    /// Return the field modulus as a `u64`.
    fn prime_u64(&self) -> u64;

    /// Convert a canonical `u64` representative into a field element.
    fn to_element_u64(&self, value: u64) -> Self::Element;
}

impl DenseRootPrimeField for Zp {
    fn prime_u64(&self) -> u64 {
        self.get_prime() as u64
    }

    fn to_element_u64(&self, value: u64) -> Self::Element {
        self.to_element(value as u32)
    }
}

impl DenseRootPrimeField for Zp64 {
    fn prime_u64(&self) -> u64 {
        self.get_prime()
    }

    fn to_element_u64(&self, value: u64) -> Self::Element {
        self.to_element(value)
    }
}

/// Dense polynomial operations used to recover the distinct nonzero roots of
/// Hu-Monagan recurrence polynomials over a fixed-width prime field.
pub(crate) struct DenseFiniteFieldRootContext<'a, F = Zp64>
where
    F: DenseRootPrimeField,
    F::Element: Copy + PartialEq,
{
    field: &'a F,
    rng: rand::rngs::ThreadRng,
}

impl<'a, F> DenseFiniteFieldRootContext<'a, F>
where
    F: DenseRootPrimeField,
    F::Element: Copy + PartialEq,
{
    /// Creates a root-recovery context for `field`.
    pub(crate) fn new(field: &'a F) -> Self {
        let prime = field.prime_u64();
        assert!(
            prime > 2 && !prime.is_multiple_of(2),
            "dense root recovery requires an odd prime field"
        );
        Self {
            field,
            rng: rand::rng(),
        }
    }

    #[inline]
    fn truncate(&self, polynomial: &mut Vec<F::Element>) {
        while polynomial
            .last()
            .is_some_and(|coefficient| self.field.is_zero(coefficient))
        {
            polynomial.pop();
        }
    }

    fn make_monic(&self, polynomial: &mut Vec<F::Element>) {
        let Some(leading_coefficient) = polynomial.last().copied() else {
            return;
        };
        if self.field.is_one(&leading_coefficient) {
            return;
        }

        let inverse = self.field.inv(&leading_coefficient);
        for coefficient in polynomial {
            self.field.mul_assign(coefficient, &inverse);
        }
    }

    /// Replaces `polynomial` by its remainder modulo the monic `modulus`.
    fn rem_monic(&self, polynomial: &mut Vec<F::Element>, modulus: &[F::Element]) {
        debug_assert!(modulus.len() >= 2);
        debug_assert!(self.field.is_one(modulus.last().unwrap()));

        while polynomial.len() >= modulus.len() {
            let leading_coefficient = *polynomial.last().unwrap();
            let shift = polynomial.len() - modulus.len();
            if !self.field.is_zero(&leading_coefficient) {
                for (coefficient, modulus_coefficient) in polynomial[shift..]
                    .iter_mut()
                    .zip(modulus)
                    .take(modulus.len() - 1)
                {
                    self.field.sub_mul_assign(
                        coefficient,
                        modulus_coefficient,
                        &leading_coefficient,
                    );
                }
            }

            // The leading term cancels because the modulus is monic.
            polynomial.pop();
            self.truncate(polynomial);
        }
    }

    fn mul_mod(
        &self,
        left: &[F::Element],
        right: &[F::Element],
        modulus: &[F::Element],
    ) -> Vec<F::Element> {
        if left.is_empty() || right.is_empty() {
            return Vec::new();
        }

        let mut product = vec![self.field.zero(); left.len() + right.len() - 1];
        for (left_degree, left_coefficient) in left.iter().enumerate() {
            if self.field.is_zero(left_coefficient) {
                continue;
            }
            for (right_degree, right_coefficient) in right.iter().enumerate() {
                if !self.field.is_zero(right_coefficient) {
                    self.field.add_mul_assign(
                        &mut product[left_degree + right_degree],
                        left_coefficient,
                        right_coefficient,
                    );
                }
            }
        }
        self.rem_monic(&mut product, modulus);
        product
    }

    fn square_mod(&self, polynomial: &[F::Element], modulus: &[F::Element]) -> Vec<F::Element> {
        if polynomial.is_empty() {
            return Vec::new();
        }

        let mut square = vec![self.field.zero(); 2 * polynomial.len() - 1];
        for (degree, coefficient) in polynomial.iter().enumerate() {
            if self.field.is_zero(coefficient) {
                continue;
            }
            self.field
                .add_mul_assign(&mut square[2 * degree], coefficient, coefficient);
            for (other_degree, other_coefficient) in polynomial.iter().enumerate().skip(degree + 1)
            {
                if !self.field.is_zero(other_coefficient) {
                    let product = self.field.mul(coefficient, other_coefficient);
                    self.field
                        .add_assign(&mut square[degree + other_degree], &product);
                    self.field
                        .add_assign(&mut square[degree + other_degree], &product);
                }
            }
        }
        self.rem_monic(&mut square, modulus);
        square
    }

    fn pow_mod(
        &self,
        base: &[F::Element],
        mut exponent: u64,
        modulus: &[F::Element],
    ) -> Vec<F::Element> {
        let mut power = base.to_vec();
        self.rem_monic(&mut power, modulus);
        let mut result = vec![self.field.one()];

        while exponent != 0 {
            if exponent & 1 == 1 {
                result = self.mul_mod(&result, &power, modulus);
            }
            exponent >>= 1;
            if exponent != 0 {
                power = self.square_mod(&power, modulus);
            }
        }
        result
    }

    fn gcd_monic(&self, mut left: Vec<F::Element>, mut right: Vec<F::Element>) -> Vec<F::Element> {
        self.truncate(&mut left);
        self.truncate(&mut right);
        self.make_monic(&mut left);
        self.make_monic(&mut right);

        while !right.is_empty() {
            if right.len() == 1 {
                return vec![self.field.one()];
            }
            self.rem_monic(&mut left, &right);
            std::mem::swap(&mut left, &mut right);
            self.make_monic(&mut right);
        }
        left
    }

    fn div_exact_monic(
        &self,
        dividend: &[F::Element],
        divisor: &[F::Element],
    ) -> Option<Vec<F::Element>> {
        debug_assert!(divisor.len() >= 2);
        debug_assert!(self.field.is_one(divisor.last().unwrap()));
        if dividend.len() < divisor.len() {
            return None;
        }

        let mut remainder = dividend.to_vec();
        let mut quotient =
            vec![self.field.zero(); dividend.len().saturating_sub(divisor.len()) + 1];
        while remainder.len() >= divisor.len() {
            let leading_coefficient = *remainder.last().unwrap();
            let shift = remainder.len() - divisor.len();
            quotient[shift] = leading_coefficient;
            if !self.field.is_zero(&leading_coefficient) {
                for (coefficient, divisor_coefficient) in remainder[shift..]
                    .iter_mut()
                    .zip(divisor)
                    .take(divisor.len() - 1)
                {
                    self.field.sub_mul_assign(
                        coefficient,
                        divisor_coefficient,
                        &leading_coefficient,
                    );
                }
            }
            remainder.pop();
            self.truncate(&mut remainder);
        }

        if remainder.is_empty() {
            self.truncate(&mut quotient);
            Some(quotient)
        } else {
            None
        }
    }

    /// Adds one to the constant coefficient when `add` is true and subtracts
    /// one otherwise.
    fn offset_by_one(&self, polynomial: &mut Vec<F::Element>, add: bool) {
        if polynomial.is_empty() {
            polynomial.push(if add {
                self.field.one()
            } else {
                self.field.neg(&self.field.one())
            });
        } else if add {
            self.field.add_assign(&mut polynomial[0], &self.field.one());
        } else {
            self.field.sub_assign(&mut polynomial[0], &self.field.one());
            self.truncate(polynomial);
        }
    }

    fn evaluate(&self, polynomial: &[F::Element], value: &F::Element) -> F::Element {
        let Some(mut result) = polynomial.last().copied() else {
            return self.field.zero();
        };
        for coefficient in polynomial.iter().rev().skip(1) {
            arith!(self.field, result *= value, result += coefficient);
        }
        result
    }

    /// Finds every root when `coefficients` defines a square-free polynomial
    /// that splits into distinct nonzero linear factors over the context field.
    /// Returns `None` when any of these conditions is not satisfied.
    pub(crate) fn find_distinct_nonzero_roots(
        &mut self,
        coefficients: &[F::Element],
    ) -> Option<Vec<F::Element>> {
        let mut polynomial = coefficients.to_vec();
        self.truncate(&mut polynomial);
        if polynomial.is_empty() {
            return None;
        }

        let degree = polynomial.len() - 1;
        if degree == 0 {
            return Some(Vec::new());
        }
        if self.field.is_zero(&polynomial[0]) {
            return None;
        }
        self.make_monic(&mut polynomial);

        if degree == 1 {
            let root = self.field.neg(&polynomial[0]);
            return self
                .field
                .is_zero(&self.evaluate(&polynomial, &root))
                .then_some(vec![root]);
        }

        let split_exponent = (self.field.prime_u64() - 1) / 2;
        let mut character = self.pow_mod(
            &[self.field.zero(), self.field.one()],
            split_exponent,
            &polynomial,
        );
        let mut nonresidue_factor = character.clone();
        self.offset_by_one(&mut character, false);
        self.offset_by_one(&mut nonresidue_factor, true);
        let residue_factor = self.gcd_monic(polynomial.clone(), character);
        let nonresidue_factor = self.gcd_monic(polynomial.clone(), nonresidue_factor);

        // x^(p-1)-1 has every nonzero field element as a simple root. The two
        // gcd degrees cover the input degree exactly only when all input roots
        // are distinct, nonzero, and contained in the prime field.
        if residue_factor.len().saturating_sub(1) + nonresidue_factor.len().saturating_sub(1)
            != degree
        {
            return None;
        }

        let mut stack = Vec::with_capacity(degree);
        if residue_factor.len() > 1 {
            stack.push(residue_factor);
        }
        if nonresidue_factor.len() > 1 {
            stack.push(nonresidue_factor);
        }

        let mut roots = Vec::with_capacity(degree);
        while let Some(factor) = stack.pop() {
            if factor.len() == 2 {
                let root = self.field.neg(&factor[0]);
                if self.field.is_zero(&root) || roots.contains(&root) {
                    return None;
                }
                roots.push(root);
                continue;
            }

            let mut split = None;
            for _ in 0..64 {
                let shift = self
                    .field
                    .to_element_u64(self.rng.random_range(0..self.field.prime_u64()));
                let mut character =
                    self.pow_mod(&[shift, self.field.one()], split_exponent, &factor);
                self.offset_by_one(&mut character, false);
                let left = self.gcd_monic(factor.clone(), character);
                if left.len() <= 1 || left.len() == factor.len() {
                    continue;
                }
                let right = self.div_exact_monic(&factor, &left)?;
                split = Some((left, right));
                break;
            }

            let (left, right) = split?;
            stack.push(left);
            stack.push(right);
        }

        if roots.len() != degree
            || roots
                .iter()
                .any(|root| !self.field.is_zero(&self.evaluate(&polynomial, root)))
        {
            return None;
        }

        Some(roots)
    }
}

impl<R: Ring> UnivariatePolynomialRing<R> {
    /// Construct a polynomial ring over `coeff_ring` in the supplied variable.
    pub fn new(coeff_ring: R, var_map: Arc<PolyVariable>) -> UnivariatePolynomialRing<R> {
        UnivariatePolynomialRing {
            ring: coeff_ring,
            variable: var_map,
        }
    }

    /// Construct the ring containing `poly`.
    pub fn from_polynomial(poly: &UnivariatePolynomial<R>) -> UnivariatePolynomialRing<R> {
        UnivariatePolynomialRing {
            ring: poly.ring.clone(),
            variable: poly.variable.clone(),
        }
    }
}

impl<R: Ring> std::fmt::Display for UnivariatePolynomialRing<R> {
    fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        Ok(())
    }
}

impl<R: Ring> Set for UnivariatePolynomialRing<R> {
    type Element = UnivariatePolynomial<R>;

    fn size(&self) -> Option<Integer> {
        None
    }
}

impl<R: Ring> RingOps<UnivariatePolynomial<R>> for UnivariatePolynomialRing<R> {
    fn add(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        a + b
    }

    fn sub(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        a - b
    }

    fn mul(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        a * &b
    }

    fn add_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = std::mem::replace(a, b.zero()) + b;
    }

    fn sub_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = std::mem::replace(a, b.zero()) - b;
    }

    fn mul_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = std::mem::replace(a, b.zero()) * &b;
    }

    fn add_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        *a = std::mem::replace(a, b.zero()) + b * &c
    }

    fn sub_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        *a = std::mem::replace(a, b.zero()) - b * &c
    }

    fn neg(&self, a: Self::Element) -> Self::Element {
        a.neg()
    }
}

impl<R: Ring> RingOps<&UnivariatePolynomial<R>> for UnivariatePolynomialRing<R> {
    fn add(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        a + b
    }

    fn sub(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        a - b
    }

    fn mul(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        a * b
    }

    fn add_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = std::mem::replace(a, b.zero()) + b.clone();
    }

    fn sub_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = std::mem::replace(a, b.zero()) - b.clone();
    }

    fn mul_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = std::mem::replace(a, b.zero()) * b;
    }

    fn add_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        *a = std::mem::replace(a, b.zero()) + b * c
    }

    fn sub_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        *a = std::mem::replace(a, b.zero()) - b * c
    }

    fn neg(&self, a: &Self::Element) -> Self::Element {
        a.clone().neg()
    }
}

impl<R: Ring> Ring for UnivariatePolynomialRing<R> {
    fn zero(&self) -> Self::Element {
        UnivariatePolynomial::new(&self.ring, None, self.variable.clone())
    }

    fn one(&self) -> Self::Element {
        self.zero().one()
    }

    fn nth(&self, n: Integer) -> Self::Element {
        self.zero().constant(self.ring.nth(n))
    }

    fn pow(&self, b: &Self::Element, e: u64) -> Self::Element {
        b.pow(e as usize)
    }

    fn is_zero(&self, a: &Self::Element) -> bool {
        a.is_zero()
    }

    fn is_one(&self, a: &Self::Element) -> bool {
        a.is_one()
    }

    fn one_is_gcd_unit() -> bool {
        false
    }

    fn characteristic(&self) -> Integer {
        self.ring.characteristic()
    }

    fn try_inv(&self, a: &Self::Element) -> Option<Self::Element> {
        if a.is_constant() {
            let inv = self.ring.try_inv(&a.get_constant())?;
            Some(a.constant(inv))
        } else {
            None
        }
    }

    fn try_div(&self, a: &Self::Element, b: &Self::Element) -> Option<Self::Element> {
        a.try_div(b)
    }

    fn format<W: std::fmt::Write>(
        &self,
        element: &Self::Element,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<bool, std::fmt::Error> {
        element.format(opts, state, f)
    }

    fn has_independent_elements(&self) -> bool {
        self.ring.has_independent_elements()
    }
}

impl<R: SampleableRing> SampleableRing for UnivariatePolynomialRing<R> {
    type SamplingPolicy = UnivariatePolynomialSamplingPolicy<R::SamplingPolicy>;

    fn sample<G: rand::RngCore + ?Sized>(
        &self,
        rng: &mut G,
        policy: &Self::SamplingPolicy,
    ) -> Self::Element {
        let degree = rng.random_range(policy.degree.clone());
        let coefficients = (0..=degree)
            .map(|_| self.ring.sample(rng, &policy.coefficient))
            .collect();

        UnivariatePolynomial::from_coefficients(&self.ring, coefficients, self.variable.clone())
    }
}

impl<R: EuclideanDomain> EuclideanDomain for UnivariatePolynomialRing<R> {
    fn rem(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        a.rem(b)
    }

    fn quot_rem(&self, a: &Self::Element, b: &Self::Element) -> (Self::Element, Self::Element) {
        a.quot_rem(b)
    }

    fn gcd(&self, _a: &Self::Element, _b: &Self::Element) -> Self::Element {
        todo!("Implement univariate GCD for non-fields")
    }
}

/// A dense univariate polynomial.
#[derive(Clone)]
pub struct UnivariatePolynomial<F: Ring> {
    /// Coefficients in ascending degree order. The empty vector represents zero.
    pub(crate) coefficients: Vec<F::Element>,
    /// Variable used by this polynomial.
    pub(crate) variable: Arc<PolyVariable>,
    /// Ring containing the coefficients.
    pub(crate) ring: F,
}

/// Result of Cauchy rational reconstruction modulo an arbitrary univariate polynomial.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CauchyApproximant<F: Ring> {
    /// Reconstructed numerator polynomial `n(x)` with `deg(n) <= deg_n`.
    pub numerator: UnivariatePolynomial<F>,
    /// Monic reconstructed denominator polynomial `d(x)` with `deg(d) <= deg_d`
    /// and `gcd(n, d) = 1`.
    pub denominator: UnivariatePolynomial<F>,
    /// Degree surplus beyond the minimal uniqueness bound:
    /// `modulus.degree() - (deg(n) + deg(d) + 1)`.
    pub surplus: usize,
    /// Dimension of the degree-bounded linear solution space
    /// `{(u, v) : deg(u) <= deg_n, deg(v) <= deg_d, u == f * v (mod modulus)}`.
    /// Equals `1` if and only if the box `(deg_n, deg_d)` has a one-dimensional kernel.
    pub kernel_dim: usize,
}

/// Surplus and ambiguity diagnostics for a Padé approximant reconstructed modulo `x^order`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PadeInfo {
    /// Known orders beyond the sum of the two degrees plus one.
    pub surplus: usize,
    /// Surplus of the best competing admissible (`denominator(0) != 0`) Euclidean
    /// convergent, if any. Equals `Some(surplus)` when another admissible convergent
    /// ties the winning surplus.
    pub runner_up_surplus: Option<usize>,
    /// Records `Some((pole_surplus, valuation))` when an inadmissible Euclidean
    /// convergent with `denominator(0) == 0` (vanishing to order `valuation >= 1`
    /// at the expansion point) achieved a surplus at least as large as `surplus`.
    pub pole_at_origin: Option<(usize, usize)>,
}

impl PadeInfo {
    /// Return `true` if another admissible convergent (`denominator(0) != 0`) tied the
    /// winning surplus.
    #[inline]
    pub fn has_tie(&self) -> bool {
        self.runner_up_surplus == Some(self.surplus)
    }

    /// Return `true` if an inadmissible convergent with `denominator(0) == 0` achieved
    /// at least the winning surplus.
    #[inline]
    pub fn has_pole_at_origin(&self) -> bool {
        self.pole_at_origin.is_some()
    }
}

/// A reduced Padé approximant and the number of unused reconstruction orders.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PadeApproximant<F: Ring> {
    /// Numerator in the input variable.
    pub numerator: UnivariatePolynomial<F>,
    /// Denominator in the input variable, normalized at the expansion point.
    pub denominator: UnivariatePolynomial<F>,
    /// Known orders beyond the sum of the two degrees plus one. For series,
    /// this is measured before restoring the Laurent shift. Zero is tight.
    /// Even a large surplus can arise by chance in a finite prefix.
    pub surplus: usize,
    /// Surplus of the best competing admissible (`denominator(0) != 0`) Euclidean
    /// convergent, if any. Equals `Some(surplus)` when another admissible convergent
    /// ties the winning surplus.
    pub runner_up_surplus: Option<usize>,
    /// Records `Some((pole_surplus, valuation))` when an inadmissible Euclidean
    /// convergent with `denominator(0) == 0` (vanishing to order `valuation >= 1`
    /// at the expansion point) achieved a surplus at least as large as `surplus`.
    pub pole_at_origin: Option<(usize, usize)>,
}

impl<F: Ring> PadeApproximant<F> {
    /// Return the surplus and ambiguity metadata as a [`PadeInfo`].
    #[inline]
    pub fn info(&self) -> PadeInfo {
        PadeInfo {
            surplus: self.surplus,
            runner_up_surplus: self.runner_up_surplus,
            pole_at_origin: self.pole_at_origin,
        }
    }

    /// Return `true` if another admissible convergent (`denominator(0) != 0`) tied the
    /// winning surplus.
    #[inline]
    pub fn has_tie(&self) -> bool {
        self.runner_up_surplus == Some(self.surplus)
    }

    /// Return `true` if an inadmissible convergent with `denominator(0) == 0` achieved
    /// at least the winning surplus.
    #[inline]
    pub fn has_pole_at_origin(&self) -> bool {
        self.pole_at_origin.is_some()
    }
}

impl<R: Ring> InternalOrdering for UnivariatePolynomial<R> {
    /// An ordering of polynomials that has no intuitive meaning.
    fn internal_cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.coefficients.internal_cmp(&other.coefficients)
    }
}

impl<F: Ring + std::fmt::Debug> std::fmt::Debug for UnivariatePolynomial<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        if self.is_zero() {
            return write!(f, "[]");
        }
        let mut first = true;
        write!(f, "[ ")?;
        for c in self.coefficients.iter() {
            if first {
                first = false;
            } else {
                write!(f, ", ")?;
            }
            write!(f, "{{ {c:?} }}")?;
        }
        write!(f, " ]")
    }
}

impl<F: Ring + std::fmt::Display> std::fmt::Display for UnivariatePolynomial<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        self.format(&PrintOptions::from_fmt(f), PrintState::from_fmt(f), f)
            .map(|_| ())
    }
}

impl<F: Ring> UnivariatePolynomial<F> {
    /// Construct a polynomial from coefficients in ascending degree order.
    ///
    /// Trailing zero coefficients are removed to preserve the canonical dense
    /// representation.
    pub fn from_coefficients(
        field: &F,
        coefficients: Vec<F::Element>,
        variable: Arc<PolyVariable>,
    ) -> Self {
        let mut polynomial = Self {
            coefficients,
            ring: field.clone(),
            variable,
        };
        polynomial.truncate();
        polynomial
    }

    /// Constructs a zero polynomial. Instead of using this constructor,
    /// prefer to create new polynomials from existing ones, so that the
    /// variable map and field are inherited.
    #[inline]
    pub fn new(field: &F, cap: Option<usize>, variable: Arc<PolyVariable>) -> Self {
        Self {
            coefficients: Vec::with_capacity(cap.unwrap_or(0)),
            ring: field.clone(),
            variable,
        }
    }

    /// Constructs a zero polynomial, inheriting the field and variable map from `self`.
    #[inline]
    pub fn zero(&self) -> Self {
        Self {
            coefficients: vec![],
            ring: self.ring.clone(),
            variable: self.variable.clone(),
        }
    }

    /// Constructs a zero polynomial with the given number of variables and capacity,
    /// inheriting the field and variable map from `self`.
    #[inline]
    pub fn zero_with_capacity(&self, cap: usize) -> Self {
        Self {
            coefficients: Vec::with_capacity(cap),
            ring: self.ring.clone(),
            variable: self.variable.clone(),
        }
    }

    /// Constructs a constant polynomial,
    /// inheriting the field and variable map from `self`.
    #[inline]
    pub fn constant(&self, coeff: F::Element) -> Self {
        if self.ring.is_zero(&coeff) {
            return self.zero();
        }

        Self {
            coefficients: vec![coeff],
            ring: self.ring.clone(),
            variable: self.variable.clone(),
        }
    }

    /// Constructs a polynomial that is one, inheriting the field and variable map from `self`.
    #[inline]
    pub fn one(&self) -> Self {
        Self {
            coefficients: vec![self.ring.one()],
            ring: self.ring.clone(),
            variable: self.variable.clone(),
        }
    }

    /// Constructs a polynomial with a single term.
    #[inline]
    pub fn monomial(&self, coeff: F::Element, exponent: usize) -> Self {
        if self.ring.is_zero(&coeff) {
            return self.zero();
        }

        let mut coefficients = vec![self.ring.zero(); exponent + 1];
        coefficients[exponent] = coeff;

        Self {
            coefficients,
            ring: self.ring.clone(),
            variable: self.variable.clone(),
        }
    }

    /// Return the coefficients in ascending degree order.
    pub fn coefficients(&self) -> &[F::Element] {
        &self.coefficients
    }

    /// Return the coefficient ring.
    pub fn coefficient_ring(&self) -> &F {
        &self.ring
    }

    /// Return whether this is the zero polynomial.
    #[inline]
    pub fn is_zero(&self) -> bool {
        self.coefficients.is_empty()
    }

    /// Return whether this is the constant polynomial one.
    #[inline]
    pub fn is_one(&self) -> bool {
        self.coefficients.len() == 1 && self.ring.is_one(&self.coefficients[0])
    }

    /// Returns true if the polynomial is constant.
    #[inline]
    pub fn is_constant(&self) -> bool {
        self.coefficients.len() <= 1
    }

    /// Get the constant term of the polynomial.
    #[inline]
    pub fn get_constant(&self) -> F::Element {
        if self.is_zero() {
            return self.ring.zero();
        }

        self.coefficients[0].clone()
    }

    /// Get a shared pointer to the variable.
    pub fn get_vars(&self) -> Arc<PolyVariable> {
        self.variable.clone()
    }

    /// Get a reference to the variable.
    pub fn get_vars_ref(&self) -> &PolyVariable {
        self.variable.as_ref()
    }

    /// Get the leading coefficient.
    pub fn lcoeff(&self) -> F::Element {
        self.coefficients
            .last()
            .unwrap_or(&self.ring.zero())
            .clone()
    }

    /// Get the degree of the polynomial.
    /// A zero polynomial has degree 0.
    pub fn degree(&self) -> usize {
        if self.is_zero() {
            return 0; // TODO: return None?
        }

        self.coefficients.len() - 1
    }

    /// Compute `self^pow`.
    pub fn pow(&self, mut pow: usize) -> Self {
        if pow == 0 {
            return self.one();
        }

        let mut x = self.clone();
        let mut y = self.one();
        while pow != 1 {
            if pow % 2 == 1 {
                y = &y * &x;
                pow -= 1;
            }

            x = &x * &x;
            pow /= 2;
        }

        x * &y
    }

    /// Multiply by a variable to the power of `exp`.
    pub fn mul_exp(&self, exp: usize) -> Self {
        if exp == 0 || self.is_zero() {
            return self.clone();
        }

        let mut a = self.zero();
        a.coefficients = vec![self.ring.zero(); self.degree() + exp + 1];

        for (cn, c) in a.coefficients.iter_mut().skip(exp).zip(&self.coefficients) {
            *cn = c.clone();
        }

        a
    }

    /// Remove the lowest `exp` coefficient slots, corresponding to exact
    /// division by the variable to that power when those coefficients are zero.
    fn remove_variable_power(&self, exp: usize) -> Self {
        if exp == 0 {
            return self.clone();
        }

        let mut a = self.zero();

        if self.degree() < exp {
            return a;
        }

        a.coefficients = vec![self.ring.zero(); self.degree() - exp + 1];

        for (cn, c) in a
            .coefficients
            .iter_mut()
            .zip(self.coefficients.iter().skip(exp))
        {
            *cn = c.clone();
        }

        a
    }

    /// Multiply by a coefficient `coeff`.
    pub fn mul_coeff(mut self, coeff: &F::Element) -> Self {
        for c in &mut self.coefficients {
            if !self.ring.is_zero(c) {
                self.ring.mul_assign(c, coeff);
            }
        }

        self
    }

    /// Compute a pseudo-remainder without dividing coefficients.
    ///
    /// The result is a scalar multiple of the remainder over the fraction
    /// field of the coefficient ring. In particular, over an integral domain
    /// it is zero exactly when `divisor` divides `self` over that fraction
    /// field.
    pub fn pseudo_remainder(&self, divisor: &Self) -> Self {
        assert_eq!(self.ring, divisor.ring);
        assert_eq!(self.variable, divisor.variable);
        assert!(!divisor.is_zero(), "pseudo-division by zero");

        if self.is_zero() || self.degree() < divisor.degree() {
            return self.clone();
        }

        let divisor_degree = divisor.degree();
        let divisor_leading_coefficient = divisor.lcoeff();
        let divisor_is_monic = self.ring.is_one(&divisor_leading_coefficient);
        let mut remainder = self.clone();

        while !remainder.is_zero() && remainder.degree() >= divisor_degree {
            let shift = remainder.degree() - divisor_degree;
            let remainder_leading_coefficient = remainder.lcoeff();

            if !divisor_is_monic {
                for coefficient in &mut remainder.coefficients {
                    self.ring
                        .mul_assign(coefficient, &divisor_leading_coefficient);
                }
            }

            for (coefficient, divisor_coefficient) in remainder
                .coefficients
                .iter_mut()
                .skip(shift)
                .zip(&divisor.coefficients)
            {
                self.ring.sub_mul_assign(
                    coefficient,
                    divisor_coefficient,
                    &remainder_leading_coefficient,
                );
            }
            remainder.truncate();
        }

        remainder
    }

    /// Map a coefficient using the function `f`.
    pub fn map_coeff<U: Ring, T: Fn(&F::Element) -> U::Element>(
        &self,
        f: T,
        field: U,
    ) -> UnivariatePolynomial<U> {
        let mut r = UnivariatePolynomial::new(&field, None, self.variable.clone());
        r.coefficients = self.coefficients.iter().map(f).collect::<Vec<_>>();
        r.truncate();
        r
    }

    pub(crate) fn truncate(&mut self) {
        let d = self
            .coefficients
            .iter_mut()
            .rev()
            .position(|c| !self.ring.is_zero(c))
            .unwrap_or(self.coefficients.len());

        self.coefficients.truncate(self.coefficients.len() - d);
    }

    /// Evaluate the polynomial, using Horner's method.
    pub fn evaluate(&self, x: &F::Element) -> F::Element {
        if self.is_constant() {
            return self.get_constant();
        }

        let mut res = self.coefficients.last().unwrap().clone();
        for c in self.coefficients.iter().rev().skip(1) {
            if !self.ring.is_zero(c) {
                res = self.ring.add(&self.ring.mul(&res, x), c);
            } else {
                self.ring.mul_assign(&mut res, x);
            }
        }

        res
    }

    /// Take the derivative of the polynomial.
    pub fn derivative(&self) -> Self {
        if self.is_constant() {
            return self.zero();
        }

        let mut res = self.zero();
        res.coefficients
            .resize(self.coefficients.len() - 1, self.ring.zero());

        for (p, (nc, oc)) in res
            .coefficients
            .iter_mut()
            .zip(self.coefficients.iter().skip(1))
            .enumerate()
        {
            if !self.ring.is_zero(oc) {
                *nc = self.ring.mul(oc, &self.ring.nth(Integer::from(p) + 1));
            }
        }

        res
    }

    /// Convert from a univariate polynomial to a multivariate polynomial.
    pub fn to_multivariate<E: PositiveExponent>(self) -> MultivariatePolynomial<F, E> {
        let mut res = MultivariatePolynomial::new(
            &self.ring,
            self.degree().into(),
            Arc::new(vec![self.variable.as_ref().clone()]),
        );

        for (p, c) in self.coefficients.into_iter().enumerate() {
            res.append_monomial(c, &[E::from_u32(p as u32)]);
        }

        res
    }

    /// Shift the variable `var` to `var+shift`.
    pub fn shift_var(&self, shift: &F::Element) -> Self {
        let d = self.degree();
        let mut poly = self.clone();

        // TODO: improve with caching
        for k in 0..d {
            for j in (k..d).rev() {
                let (s, c) = poly.coefficients.split_at_mut(j + 1);
                self.ring.add_mul_assign(&mut s[j], &c[0], shift);
            }
        }

        poly
    }

    /// Divide exactly by `div`, returning `None` when the division is not exact
    /// or the polynomials use different variables.
    pub fn try_div(&self, div: &UnivariatePolynomial<F>) -> Option<UnivariatePolynomial<F>> {
        if div.is_zero() {
            return None;
        }

        if self.is_zero() {
            return Some(self.clone());
        }

        if self.variable != div.variable {
            return None;
        }

        // check if the leading coefficients divide
        self.ring.try_div(&self.lcoeff(), &div.lcoeff())?;

        if self.degree() < div.degree() {
            return None;
        }

        if self.ring.characteristic().is_zero() {
            // test division of constant term (evaluation at x_i = 0)
            let c = div.get_constant();
            if !self.ring.is_zero(&c)
                && !self.ring.is_one(&c)
                && self.ring.try_div(&self.get_constant(), &c).is_none()
            {
                return None;
            }

            // test division at x_i = 1
            let mut num = self.ring.zero();
            for c in &self.coefficients {
                if !self.ring.is_zero(c) {
                    self.ring.add_assign(&mut num, c);
                }
            }
            let mut den = self.ring.zero();
            for c in &div.coefficients {
                if !self.ring.is_zero(c) {
                    self.ring.add_assign(&mut den, c);
                }
            }

            if !self.ring.is_zero(&den)
                && !self.ring.is_one(&den)
                && self.ring.try_div(&num, &den).is_none()
            {
                return None;
            }
        }

        let (a, b) = self.quot_rem_impl(div, true);
        if b.is_zero() { Some(a) } else { None }
    }

    fn quot_rem_impl(&self, div: &Self, early_return: bool) -> (Self, Self) {
        if div.is_zero() {
            panic!("Cannot divide by 0");
        }

        if self.is_zero() {
            return (self.clone(), self.clone());
        }

        if self.variable != div.variable {
            panic!("Cannot divide with different variables");
        }

        let mut n = self.degree();
        let m = div.degree();

        if n < m {
            return (self.zero(), self.clone());
        }

        let mut q = self.zero();
        q.coefficients = vec![self.ring.zero(); n + 1 - m];

        let mut r = self.clone();

        while n >= m {
            if let Some(qq) = self.ring.try_div(&r.coefficients[n], &div.coefficients[m]) {
                r = r - div.mul_exp(n - m).mul_coeff(&qq);
                q.coefficients[n - m] = qq;
            } else if early_return {
                return (self.zero(), r);
            } else {
                break;
            }

            if r.is_zero() {
                break;
            }

            n = r.degree();
        }

        q.truncate();

        (q, r)
    }
}

impl<F: Ring> SelfRing for UnivariatePolynomial<F> {
    fn is_zero(&self) -> bool {
        self.is_zero()
    }

    fn is_one(&self) -> bool {
        self.is_one()
    }

    fn format<W: std::fmt::Write>(
        &self,
        opts: &PrintOptions,
        mut state: PrintState,
        f: &mut W,
    ) -> Result<bool, std::fmt::Error> {
        if self.is_constant() {
            if self.is_zero() {
                if state.in_sum {
                    f.write_str("+")?;
                }
                f.write_char('0')?;
                return Ok(false);
            } else {
                return self.ring.format(&self.coefficients[0], opts, state, f);
            }
        }

        let non_zero = self
            .coefficients
            .iter()
            .filter(|c| !self.ring.is_zero(c))
            .count();

        let add_paren = non_zero > 1 && state.in_product
            || ((state.in_exp || state.in_exp_base)
                && (non_zero > 1
                    || self
                        .coefficients
                        .iter()
                        .filter(|c| !self.ring.is_one(c))
                        .count()
                        > 0));

        if add_paren {
            if state.in_sum {
                f.write_str("+")?;
                state.in_sum = false;
            }

            state.in_product = false;
            state.in_exp = false;
            state.in_exp_base = false;
            f.write_str("(")?;
        }

        let v = self.variable.format_string(
            opts,
            PrintState {
                in_exp: true,
                ..state
            },
        );

        for (e, c) in self.coefficients.iter().enumerate() {
            state.suppress_one = e > 0;

            if self.ring.is_zero(c) {
                continue;
            }

            let suppressed_one = self.ring.format(
                c,
                opts,
                state.step(state.in_sum, state.in_product, false, false),
                f,
            )?;

            if !suppressed_one && e > 0 {
                f.write_char(opts.multiplication_operator)?;
            }

            if e == 1 {
                write!(f, "{v}")?;
            } else if e > 1 {
                write!(f, "{v}^{e}")?;
            }

            state.in_sum = true;
            state.in_product = true;
        }

        if self.is_zero() {
            f.write_char('0')?;
        }

        if add_paren {
            f.write_str(")")?;
        }

        Ok(false)
    }
}

mod roots;
#[cfg(test)]
mod tests;

pub use roots::{ComplexDisk, ExactComplexPolynomial, IsolatedRoot, RootLocation};

impl UnivariatePolynomial<IntegerRing> {
    /// Approximate all complex roots of the polynomial.
    /// Returns `Ok(roots)` when all roots were found up to the tolerance, and `Err(roots)` when the number of iterations ran out.
    /// In that case, the current-best estimate for each root is returned.
    pub fn approximate_roots<
        F: ElementaryFunctions + Scalar + std::hash::Hash + Eq + PartialOrd + InternalOrdering,
    >(
        &self,
        max_iterations: usize,
        tolerance: &F,
    ) -> Result<Vec<(Complex<F>, usize)>, Vec<(Complex<F>, usize)>> {
        self.map_coeff(|c| c.into(), Q)
            .approximate_roots(max_iterations, tolerance)
    }

    /// Approximate the single root of the polynomial in the interval (lower, higher) with a given tolerance
    /// using bisection.
    pub fn refine_root_interval(
        &self,
        interval: (Rational, Rational),
        tolerance: &Rational,
    ) -> (Rational, Rational) {
        self.map_coeff(|c| c.into(), Q)
            .refine_root_interval(interval, tolerance)
    }

    /// Get the number of sign changes in the polynomial.
    pub fn sign_changes(&self) -> usize {
        let mut sign_changes = 0;
        let mut last_sign = 0;
        for c in &self.coefficients {
            let sign = if c < &0 {
                -1
            } else if c > &0 {
                1
            } else {
                0
            };

            if sign != 0 && sign != last_sign {
                if last_sign != 0 {
                    sign_changes += 1;
                }
                last_sign = sign;
            }
        }
        sign_changes
    }

    /// Isolate the distinct real roots as rational intervals, together with
    /// their multiplicities.
    pub fn isolate_real_root_intervals(&self) -> Vec<(Rational, Rational, usize)> {
        self.isolate_real_root_intervals_with_factors()
            .into_iter()
            .map(|(lower, upper, pow, _)| (lower, upper, pow))
            .collect()
    }

    /// Isolate the distinct real roots as rational intervals, together with
    /// their multiplicities and the square-free factor they are a root of.
    pub(crate) fn isolate_real_root_intervals_with_factors(
        &self,
    ) -> Vec<(
        Rational,
        Rational,
        usize,
        std::sync::Arc<UnivariatePolynomial<RationalField>>,
    )> {
        let fs = self.clone().to_multivariate::<u16>();
        let mut intervals = vec![];

        for (f, pow) in fs.square_free_factorization() {
            if f.is_constant() {
                continue;
            }

            let f = f.to_univariate_from_univariate(0);
            let mut neg_f = f.clone();
            for c in neg_f.coefficients.iter_mut().skip(1).step_by(2) {
                *c = -c.clone();
            }

            let f_rat = std::sync::Arc::new(f.map_coeff(|c| c.to_rational(), Q));

            for (i, p) in [neg_f, f].into_iter().enumerate() {
                for mut x in p.isolate_real_roots_square_free() {
                    if i == 0 {
                        std::mem::swap(&mut x.0, &mut x.1);
                        x.0 = -x.0;
                        x.1 = -x.1;
                    }

                    if i == 1 || !x.0.is_zero() || !x.1.is_zero() {
                        intervals.push(((x.0, x.1), f_rat.clone(), pow));
                    }
                }
            }
        }

        for i in 0..intervals.len() {
            for j in i + 1..intervals.len() {
                let (a1, p1, _) = &intervals[i];
                let (a2, p2, _) = &intervals[j];

                if p1 == p2 {
                    continue;
                }

                let (a1, a2) = p1.refine_root_interval_until_disjoint(a1.clone(), p2, a2.clone());
                intervals[i].0 = a1;
                intervals[j].0 = a2;
            }
        }

        intervals.sort_by(|a, b| a.0.cmp(&b.0));

        intervals
            .into_iter()
            .map(|(x, f, pow)| (x.0, x.1, pow, f))
            .collect()
    }

    /// Compute an upper bound for the maximal positive real root of the polynomial.
    pub fn max_real_root_bound(&self) -> Rational {
        // use the local-max root bound
        // TODO: also implement first-lambda bound
        if self.degree() == 0 {
            return Rational::zero();
        }

        let sign_flip = self.coefficients.last().unwrap() < &0;

        let mut j = self.coefficients.len() - 1;
        let mut t = 1;

        let mut bound = Rational::zero();
        for i in (0..self.coefficients.len()).rev() {
            if !sign_flip && self.coefficients[i] < 0 || sign_flip && self.coefficients[i] > 0 {
                // Round the local-max bound (2^t |a_i/a_j|)^(1/(j-i))
                // upward to a dyadic rational. If an integer has b significant
                // bits, its magnitude lies in [2^(b-1), 2^b).
                let log_bound = self.coefficients[i].significant_bits() as i128
                    - self.coefficients[j].significant_bits() as i128
                    + t as i128
                    + 1;
                let degree = (j - i) as i128;
                let exponent = (log_bound + degree - 1).div_euclid(degree);
                let tmp: Rational = if exponent >= 0 {
                    Integer::from(2).pow(exponent as u64).into()
                } else {
                    (Integer::one(), Integer::from(2).pow((-exponent) as u64)).into()
                };
                if tmp > bound {
                    bound = tmp;
                }

                t += 1;
            } else if !sign_flip && self.coefficients[i] > self.coefficients[j]
                || sign_flip && self.coefficients[i] < self.coefficients[j]
            {
                j = i;
                t = 1;
            }
        }

        bound
    }

    /// Isolate the roots of the polynomial using VAS-CF.
    fn isolate_real_roots_square_free(&self) -> Vec<(Rational, Rational)> {
        let mut roots = vec![];

        let mut p = self.clone();
        if p.coefficients[0] == 0 {
            roots.push((Rational::zero(), Rational::zero()));

            p = p.remove_variable_power(1);
        }

        let max_root = p.max_real_root_bound().ceil();

        // map the polynomial to the interval (0, max_root)
        for c in p.coefficients.iter_mut().enumerate() {
            *c.1 *= max_root.pow(c.0 as u64);
        }
        p.coefficients.reverse();
        p = p.shift_var(&Integer::from(1));

        if p.coefficients[0] == 0 {
            roots.push((
                (max_root.clone(), Integer::one()).into(),
                (max_root.clone(), Integer::one()).into(),
            ));
            p = p.remove_variable_power(1);
        }

        let s = p.sign_changes();
        if s == 0 {
            return roots;
        }

        if s == 1 {
            roots.push((0.into(), max_root.into()));
            return roots;
        }

        struct Interval {
            a: Integer,
            b: Integer,
            c: Integer,
            d: Integer,
            p: UnivariatePolynomial<IntegerRing>,
            s: usize,
        }

        let mut intervals = vec![Interval {
            a: Integer::zero(),
            b: max_root,
            c: Integer::one(),
            d: Integer::one(),
            p,
            s,
        }];

        while let Some(Interval {
            mut a,
            mut b,
            mut c,
            mut d,
            mut p,
            mut s,
        }) = intervals.pop()
        {
            // compute lower bound on root
            p.coefficients.reverse();
            let upper_bound = p.max_real_root_bound();
            p.coefficients.reverse();
            let mut lower_bound = upper_bound.inv().floor();

            // rescale x if the lower bound is large
            if lower_bound > 16 {
                for (i, c) in p.coefficients.iter_mut().enumerate() {
                    if c != &0 {
                        *c *= lower_bound.pow(i as u64);
                    }
                }

                a *= &lower_bound;
                c *= &lower_bound;
                lower_bound = Integer::one();
            }

            // move the lower bound of the interval
            if lower_bound >= 1 {
                p = p.shift_var(&lower_bound);
                b += &a * &lower_bound;
                d += &c * &lower_bound;

                if p.coefficients[0] == 0 {
                    roots.push(((b.clone(), d.clone()).into(), (b.clone(), d.clone()).into()));
                    p = p.remove_variable_power(1);
                }

                s = p.sign_changes();
                if s == 0 {
                    continue;
                } else if s == 1 {
                    let b1 = (b.clone(), d.clone()).into();
                    let b2 = (a.clone(), c.clone()).into();
                    roots.push(if b1 < b2 { (b1, b2) } else { (b2, b1) });
                    continue;
                }
            }

            let mut n1 = Interval {
                a: a.clone(),
                b: &a + &b,
                c: c.clone(),
                d: &c + &d,
                p: p.shift_var(&1.into()),
                s: 0,
            };
            let mut r = 0;
            if n1.p.coefficients[0] == 0 {
                roots.push((
                    (n1.b.clone(), n1.d.clone()).into(),
                    (n1.b.clone(), n1.d.clone()).into(),
                ));

                n1.p = n1.p.remove_variable_power(1);
                r = 1;
            }
            n1.s = n1.p.sign_changes();

            let mut n2 = Interval {
                a: b.clone(),
                b: a + b,
                c: d.clone(),
                d: c + d,
                p: p.zero(),
                s: s - n1.s - r,
            };
            if n2.s > 1 {
                //construct (x+1)^m p(1/(x+1))
                n2.p = p.clone();
                n2.p.coefficients.reverse();
                n2.p = n2.p.shift_var(&Integer::from(1));

                if n2.p.coefficients[0] == 0 {
                    n2.p = n2.p.remove_variable_power(1);
                }

                n2.s = n2.p.sign_changes();
            }

            if n1.s < n2.s {
                std::mem::swap(&mut n1, &mut n2);
            }

            for int in [n1, n2] {
                if int.s == 0 {
                    continue;
                } else if int.s == 1 {
                    let b1 = (int.b.clone(), int.d.clone()).into();
                    let b2 = (int.a.clone(), int.c.clone()).into();
                    roots.push(if b1 < b2 { (b1, b2) } else { (b2, b1) });
                } else {
                    intervals.push(int);
                }
            }
        }

        roots
    }
}

impl<R: ElementaryFunctions + Scalar + std::hash::Hash + Eq + PartialOrd + InternalOrdering>
    UnivariatePolynomial<FloatField<Complex<R>>>
{
    /// Get an upper bound on the norm of all (complex) roots.
    pub fn get_root_upper_bound(&self) -> R {
        if self.is_zero() {
            return self.ring.zero().re;
        }

        let last = self.coefficients.last().unwrap();
        let mut max = last.zero().re;
        for c in self.coefficients.iter().rev().skip(1) {
            let r = (c / last).norm().re;
            if r > max {
                max = r;
            }
        }

        max + self.ring.one().re
    }

    /// Get a lower bound on the norm of all (complex) roots.
    pub fn get_root_lower_bound(&self) -> R {
        if self.is_zero() {
            return self.ring.zero().re;
        }

        let last = &self.coefficients[0];
        let mut max = last.zero().re;
        for c in self.coefficients.iter().skip(1) {
            let r = (c / last).norm().re;
            if r > max {
                max = r;
            }
        }

        self.ring.one().re / (max + self.ring.one().re)
    }

    /// Compute all complex roots of the polynomial using Aberth's method.
    /// Returns `Ok(roots)` when all roots were found up to the tolerance, and `Err(roots)` when the number of iterations ran out.
    /// In that case, the current-best estimate for each root is returned.
    ///
    /// The tolerance bounds the Newton step of every root `z`, relative to `max(1, |z|)`
    /// and independent of the scale of the coefficients. Every returned root is also an exact
    /// root of a polynomial whose coefficients are relatively perturbed by at most the tolerance,
    /// or by the roundoff level if that is larger. Neither condition certifies the error of a
    /// root, and the tracked precision of a multi-precision root is not an error bound either.
    ///
    /// For better performance, square-free factor the polynomial first.
    pub fn roots(
        &self,
        max_iterations: usize,
        tolerance: &R,
    ) -> Result<Vec<Complex<R>>, Vec<Complex<R>>> {
        if self.get_constant().is_zero() {
            match self
                .remove_variable_power(1)
                .roots(max_iterations, tolerance)
            {
                Ok(mut roots) => {
                    roots.push(self.ring.zero());
                    return Ok(roots);
                }
                Err(mut roots) => {
                    roots.push(self.ring.zero());
                    return Err(roots);
                }
            }
        }

        self.roots_hot_start(max_iterations, tolerance, self.aberth_initial_guesses())
    }

    /// Initial approximations for Aberth's method from the Newton polygon of the coefficient
    /// magnitudes (Bini, 1996, section 5, https://doi.org/10.1007/BF02207694).
    ///
    /// Every edge of the upper convex hull of the points `(k, log|a_k|)`, going from exponent
    /// `k1` to `k2`, accounts for `k2 - k1` roots of modulus close to `|a_k1 / a_k2|^(1/(k2 - k1))`.
    /// That many approximations are spread over the corresponding circle, with a rotation per
    /// circle that keeps them off the real axis and away from the points on other circles.
    /// The constant coefficient must be nonzero.
    fn aberth_initial_guesses(&self) -> Vec<Complex<R>> {
        let representative = self.ring.one().re;
        let points = self
            .coefficients
            .iter()
            .enumerate()
            .filter(|(_, c)| !c.is_zero())
            .map(|(k, c)| (k, c.norm().re.log()))
            .collect::<Vec<_>>();

        // Monotone chain over increasing exponents: drop the middle point whenever the
        // three last points do not make a clockwise turn.
        let mut hull: Vec<&(usize, R)> = Vec::with_capacity(points.len());
        for point in &points {
            while let [.., a, b] = hull[..] {
                let cross = representative.from_usize(b.0 - a.0) * (point.1.clone() - &a.1)
                    - (b.1.clone() - &a.1) * representative.from_usize(point.0 - a.0);
                if cross >= representative.zero() {
                    hull.pop();
                } else {
                    break;
                }
            }
            hull.push(point);
        }

        let golden_angle = representative.pi()
            * (representative.from_usize(3) - representative.from_usize(5).sqrt());
        let two_pi = representative.pi() * representative.from_usize(2);

        let mut guesses = Vec::with_capacity(self.degree());
        for (circle, edge) in hull.windows(2).enumerate() {
            let (k1, log1) = (edge[0].0, &edge[0].1);
            let (k2, log2) = (edge[1].0, &edge[1].1);
            let count = k2 - k1;
            let radius = ((log1.clone() - log2) / representative.from_usize(count)).exp();
            let rotation = golden_angle.clone() * representative.from_usize(circle + 1);
            for j in 0..count {
                let phi = two_pi.clone() * representative.from_usize(j)
                    / representative.from_usize(count)
                    + &rotation;
                guesses.push(Complex::from_polar_coordinates(radius.clone(), phi));
            }
        }
        guesses
    }

    /// Compute all complex roots of the polynomial using Aberth's method with an initial guess for each root.
    /// See [`Self::roots`] for the meaning of the tolerance.
    pub fn roots_hot_start(
        &self,
        max_iterations: usize,
        tolerance: &R,
        initial_guesses: Vec<Complex<R>>,
    ) -> Result<Vec<Complex<R>>, Vec<Complex<R>>> {
        if self.get_constant().is_zero() {
            match self
                .remove_variable_power(1)
                .roots(max_iterations, tolerance)
            {
                Ok(mut roots) => {
                    roots.push(self.ring.zero());
                    return Ok(roots);
                }
                Err(mut roots) => {
                    roots.push(self.ring.zero());
                    return Err(roots);
                }
            }
        }

        let df = self.derivative();

        let mut n = initial_guesses;
        let finite_error = |roots: &[Complex<R>]| {
            let mut roots = roots.to_vec();
            roots.sort_unstable_by(|a, b| {
                a.re.partial_cmp(&b.re)
                    .unwrap_or(Ordering::Equal)
                    .then(a.im.partial_cmp(&b.im).unwrap_or(Ordering::Equal))
            });
            Err(roots)
        };

        // Allowance for roundoff in the complex Horner evaluation of p(z)
        // (Bini, 1996, section 4, https://doi.org/10.1007/BF02207694).
        // It only relaxes the backward error test, not the correction tolerance.
        let representative = self.ring.one().re;
        let working_precision = representative.get_precision();
        let roundoff = representative
            .from_usize(2)
            .inv()
            .pow(working_precision as u64)
            * representative.from_usize(8 * self.coefficients.len());
        let backward_tolerance = if *tolerance > roundoff {
            tolerance.clone()
        } else {
            roundoff
        };
        let coefficient_magnitudes = self
            .coefficients
            .iter()
            .map(|c| c.norm().re)
            .collect::<Vec<_>>();

        for _ in 0..max_iterations {
            let mut converged = true;
            for i in 0..n.len() {
                let p_at_i = self.evaluate(&n[i]);
                let df_at_i = df.evaluate(&n[i]);
                if !p_at_i.is_finite() || !df_at_i.is_finite() || df_at_i.is_zero() {
                    return finite_error(&n);
                }

                let e = p_at_i / df_at_i;
                if !e.is_finite() {
                    return finite_error(&n);
                }
                // The Newton correction is independent of the coefficient scale.
                // Check it as well as the Aberth step, which the repulsion between
                // approximations can make artificially small. Both are measured
                // relative to max(1, |z|), as an absolute bound is not attainable
                // for roots much larger than one.
                let magnitude = n[i].norm().re;
                let step_tolerance = if magnitude > representative.one() {
                    tolerance.clone() * &magnitude
                } else {
                    tolerance.clone()
                };
                converged &= e.norm().re < step_tolerance;

                let mut rep = e.zero();
                for j in 0..n.len() {
                    if i != j && n[i] != n[j] {
                        let diff = n[i].clone() - &n[j];
                        if !diff.is_finite() || diff.is_zero() {
                            return finite_error(&n);
                        }

                        let diff_inv = diff.inv();
                        if !diff_inv.is_finite() {
                            return finite_error(&n);
                        }

                        rep += diff_inv;
                    }
                }
                if !rep.is_finite() {
                    return finite_error(&n);
                }

                let denom = rep.one() - &e * rep;
                if !denom.is_finite() || denom.is_zero() {
                    return finite_error(&n);
                }

                let correction = e / denom;
                if !correction.is_finite() {
                    return finite_error(&n);
                }
                converged &= correction.norm().re < step_tolerance;

                let updated = n[i].clone() - correction;
                if !updated.is_finite() {
                    return finite_error(&n);
                }
                n[i] = updated;
                // Only the value of an iterate matters, as the iteration corrects
                // earlier roundoff. Discard the precision loss tracked by the update,
                // which would otherwise accumulate over the iterations.
                n[i].set_precision(working_precision);
            }

            if converged
                && n.iter().all(|z| {
                    self.relative_backward_error(z, &coefficient_magnitudes)
                        .is_some_and(|error| error <= backward_tolerance)
                })
            {
                n.sort_unstable_by(|a, b| {
                    a.re.partial_cmp(&b.re)
                        .unwrap_or(Ordering::Equal)
                        .then(a.im.partial_cmp(&b.im).unwrap_or(Ordering::Equal))
                });
                return Ok(n);
            }
        }

        n.sort_unstable_by(|a, b| {
            a.re.partial_cmp(&b.re)
                .unwrap_or(Ordering::Equal)
                .then(a.im.partial_cmp(&b.im).unwrap_or(Ordering::Equal))
        });
        Err(n)
    }

    /// The relative coefficient backward error `|p(z)| / sum_k |a_k| |z|^k` of an approximate
    /// root `z`, which is the smallest relative perturbation of the coefficients that makes `z`
    /// an exact root. Returns `None` when it cannot be evaluated in finite arithmetic.
    fn relative_backward_error(&self, z: &Complex<R>, coefficient_magnitudes: &[R]) -> Option<R> {
        let representative = self.ring.one().re;

        // Prefer the original coefficients: normalizing them can underflow tiny
        // coefficients in polynomials with a large dynamic range.
        let residual = self.evaluate(z).norm().re;
        let radius = z.norm().re;
        let scale = coefficient_magnitudes
            .iter()
            .rev()
            .fold(representative.zero(), |sum, c| sum * &radius + c);
        if residual.is_finite() && scale.is_finite() && !scale.is_zero() {
            return Some(residual / scale);
        }

        // On overflow, normalize the coefficients by their largest component and, for
        // |z| > 1, evaluate the reversed polynomial `z^-degree p(z)` at `1/z` instead.
        // Both Horner recurrences then only multiply by numbers of norm at most one.
        let coefficient_scale = self
            .coefficients
            .iter()
            .flat_map(|c| [c.re.norm(), c.im.norm()])
            .fold(representative.zero(), |a, b| if a > b { a } else { b });
        if !coefficient_scale.is_finite() || coefficient_scale.is_zero() {
            return None;
        }

        let reverse = radius > representative.one();
        let argument = if reverse { z.inv() } else { z.clone() };
        let radius = argument.norm().re;
        let mut value = argument.zero();
        let mut scale = representative.zero();
        for i in 0..self.coefficients.len() {
            let index = if reverse {
                i
            } else {
                self.coefficients.len() - 1 - i
            };
            let c = &self.coefficients[index];
            let c = Complex::new(
                c.re.clone() / &coefficient_scale,
                c.im.clone() / &coefficient_scale,
            );
            scale = scale * &radius + c.norm().re;
            value = value * &argument + c;
        }

        let residual = value.norm().re;
        (residual.is_finite() && scale.is_finite() && !scale.is_zero()).then(|| residual / scale)
    }
}

impl<F: Ring> PartialEq for UnivariatePolynomial<F> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        if self.variable != other.variable {
            if self.is_constant() != other.is_constant() {
                return false;
            }

            if self.is_zero() != other.is_zero() {
                return false;
            }

            if self.is_zero() {
                return true;
            }

            if self.is_constant() {
                return self.coefficients[0] == other.coefficients[0];
            }

            // TODO: what is expected here?
            unimplemented!(
                "Cannot compare non-constant polynomials with different variable maps yet"
            );
        }

        if self.degree() != other.degree() {
            return false;
        }
        self.coefficients.eq(&other.coefficients)
    }
}

impl<F: Ring> std::hash::Hash for UnivariatePolynomial<F> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.coefficients.hash(state);
        self.variable.hash(state);
    }
}

impl<F: Ring> Eq for UnivariatePolynomial<F> {}

impl<R: Ring> PartialOrd for UnivariatePolynomial<R> {
    /// An ordering of polynomials that has no intuitive meaning.
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.coefficients.internal_cmp(&other.coefficients))
    }
}

impl<F: Ring> Add for UnivariatePolynomial<F> {
    type Output = Self;

    fn add(mut self, mut other: Self) -> Self::Output {
        assert_eq!(self.ring, other.ring);

        if self.variable != other.variable {
            panic!("Cannot multiply polynomials with different variables");
        }

        if self.is_zero() {
            return other;
        }
        if other.is_zero() {
            return self;
        }

        if self.degree() < other.degree() {
            std::mem::swap(&mut self, &mut other);
        }

        for (i, c) in other.coefficients.iter().enumerate() {
            self.ring.add_assign(&mut self.coefficients[i], c);
        }

        // Only equal degrees can cancel the leading coefficient
        if self.coefficients.len() == other.coefficients.len() {
            self.truncate();
        }

        self
    }
}

impl<'a, F: Ring> Add<&'a UnivariatePolynomial<F>> for &UnivariatePolynomial<F> {
    type Output = UnivariatePolynomial<F>;

    fn add(self, other: &'a UnivariatePolynomial<F>) -> Self::Output {
        (self.clone()).add(other.clone())
    }
}

impl<F: Ring> Sub for UnivariatePolynomial<F> {
    type Output = Self;

    fn sub(self, other: Self) -> Self::Output {
        self.add(other.neg())
    }
}

impl<'a, F: Ring> Sub<&'a UnivariatePolynomial<F>> for &UnivariatePolynomial<F> {
    type Output = UnivariatePolynomial<F>;

    fn sub(self, other: &'a UnivariatePolynomial<F>) -> Self::Output {
        (self.clone()).add(other.clone().neg())
    }
}

impl<F: Ring> Neg for UnivariatePolynomial<F> {
    type Output = Self;
    fn neg(mut self) -> Self::Output {
        // Negate coefficients of all terms.
        for c in &mut self.coefficients {
            *c = self.ring.neg(&*c);
        }
        self
    }
}

impl<'a, F: Ring> Mul<&'a UnivariatePolynomial<F>> for &UnivariatePolynomial<F> {
    type Output = UnivariatePolynomial<F>;

    #[inline]
    fn mul(self, rhs: &'a UnivariatePolynomial<F>) -> Self::Output {
        assert_eq!(self.ring, rhs.ring);

        if self.is_zero() || rhs.is_zero() {
            return self.zero();
        }

        if self.variable != rhs.variable {
            panic!("Cannot multiply polynomials with different variables");
        }

        let n = self.degree();
        let m = rhs.degree();

        if n == 0 {
            let mut r = rhs.clone();
            for c in &mut r.coefficients {
                self.ring.mul_assign(c, &self.coefficients[0]);
            }
            return r;
        }

        if m == 0 {
            let mut r = self.clone();
            for c in &mut r.coefficients {
                self.ring.mul_assign(c, &rhs.coefficients[0]);
            }
            return r;
        }

        let mut res = self.zero();
        res.coefficients = vec![self.ring.zero(); n + m + 1];

        let rhs_nonzero = NonZeroMask::new(&self.ring, &rhs.coefficients);

        for (e1, c1) in self.coefficients.iter().enumerate() {
            if self.ring.is_zero(c1) {
                continue;
            }

            for (e2, c2) in rhs.coefficients.iter().enumerate() {
                if !rhs_nonzero.is_zero(e2) {
                    self.ring
                        .add_mul_assign(&mut res.coefficients[e1 + e2], c1, c2);
                }
            }
        }

        res.truncate();
        res
    }
}

impl<'a, F: Ring> Mul<&'a UnivariatePolynomial<F>> for UnivariatePolynomial<F> {
    type Output = UnivariatePolynomial<F>;

    #[inline]
    fn mul(self, rhs: &'a UnivariatePolynomial<F>) -> Self::Output {
        (&self) * rhs
    }
}

impl<'a, F: EuclideanDomain> Div<&'a UnivariatePolynomial<F>> for &UnivariatePolynomial<F> {
    type Output = UnivariatePolynomial<F>;

    fn div(self, other: &'a UnivariatePolynomial<F>) -> Self::Output {
        self.try_div(other)
            .unwrap_or_else(|| panic!("No exact division of {self} by {other}"))
    }
}

impl<'a, F: EuclideanDomain> Div<&'a UnivariatePolynomial<F>> for UnivariatePolynomial<F> {
    type Output = UnivariatePolynomial<F>;

    fn div(self: UnivariatePolynomial<F>, other: &'a UnivariatePolynomial<F>) -> Self::Output {
        (&self).div(other)
    }
}

impl<F: EuclideanDomain> UnivariatePolynomial<F> {
    /// Get the content from the coefficients.
    pub fn content(&self) -> F::Element {
        if self.coefficients.is_empty() {
            return self.ring.zero();
        }
        let mut c = self.coefficients.first().unwrap().clone();
        for cc in self.coefficients.iter().skip(1) {
            // early return if possible (not possible for rationals)
            if F::one_is_gcd_unit() && self.ring.is_one(&c) {
                break;
            }

            c = self.ring.gcd(&c, cc);
        }
        c
    }

    /// Divide every coefficient with `other`.
    pub fn div_coeff(mut self, other: &F::Element) -> Self {
        for c in &mut self.coefficients {
            let (quot, rem) = self.ring.quot_rem(c, other);
            debug_assert!(self.ring.is_zero(&rem));
            *c = quot;
        }
        self
    }

    /// Make the polynomial primitive by removing the content.
    pub fn make_primitive(self) -> Self {
        let c = self.content();
        self.div_coeff(&c)
    }

    /// Compute the remainder `self % div`.
    pub fn rem(&self, div: &UnivariatePolynomial<F>) -> Self {
        self.quot_rem(div).1
    }

    /// Return the quotient and remainder of division by `div`.
    pub fn quot_rem(&self, div: &Self) -> (Self, Self) {
        self.quot_rem_impl(div, false)
    }

    /// Compute the p-adic expansion of the polynomial.
    /// It returns `[a0, a1, a2, ...]` such that `a0 + a1 * p^1 + a2 * p^2 + ... = self`.
    pub fn p_adic_expansion(&self, p: &Self) -> Vec<Self> {
        if self.variable != p.variable {
            panic!("Cannot apply p-adic expansion with different variables");
        }

        let mut res = vec![];
        let mut r = self.clone();
        while !r.is_zero() {
            let (q, rem) = r.quot_rem(p);
            res.push(rem);
            r = q;
        }
        res
    }

    /// Integrate the polynomial w.r.t the variable `var`,
    /// producing the antiderivative with zero constant.
    pub fn integrate(&self) -> Self {
        if self.is_zero() {
            return self.zero();
        }

        let mut res = self.zero();
        res.coefficients
            .resize(self.coefficients.len() + 1, self.ring.zero());

        for (p, (nc, oc)) in res
            .coefficients
            .iter_mut()
            .skip(1)
            .zip(&self.coefficients)
            .enumerate()
        {
            if !self.ring.is_zero(oc) {
                let (q, r) = self.ring.quot_rem(oc, &self.ring.nth(Integer::from(p) + 1));
                if !self.ring.is_zero(&r) {
                    panic!(
                        "Could not compute integral since there is a remainder in the division of the exponent number."
                    );
                }
                *nc = q;
            }
        }

        res
    }
}

impl<F: Field> UnivariatePolynomial<F> {
    /// Reconstruct a rational function from the coefficients below `t^order`
    /// by maximal-quotient rational reconstruction. Missing coefficients are zero.
    ///
    /// Among admissible Euclidean convergents, choose the one with greatest
    /// surplus, breaking ties by smallest denominator degree. The denominator
    /// has constant term one. Returns `None` for order zero. A zero prefix
    /// yields `0/1` with surplus `order - 1`.
    ///
    /// Use the surplus to decide when to check the result at a fresh point
    /// or against additional coefficients.
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// let s = UnivariatePolynomial::from_coefficients(
    ///     &Q, vec![1.into(), 2.into(), 2.into(), 2.into(), 2.into()], PolyVariable::from(symbol!("t")).into(),
    /// );
    /// let p = s.rational_reconstruct_mod_pow(5).filter(|p| p.surplus >= 2).unwrap();
    /// assert_eq!(p.numerator.coefficients(), &[Rational::from(1), Rational::from(1)]);
    /// assert_eq!(p.denominator.coefficients(), &[Rational::from(1), Rational::from(-1)]);
    /// ```
    pub fn rational_reconstruct_mod_pow(&self, order: usize) -> Option<PadeApproximant<F>> {
        self.pade_approximant(order, None)
    }

    /// Compute the Padé approximant with numerator degree at most `deg_n`
    /// and denominator degree at most `deg_d`, using the first
    /// `deg_n + deg_d + 1` coefficients. The denominator has constant term one.
    /// Returns `None` if no such pair exists or the order overflows.
    pub fn rational_approximant(&self, deg_n: usize, deg_d: usize) -> Option<PadeApproximant<F>> {
        let order = deg_n.checked_add(deg_d)?.checked_add(1)?;
        self.pade_approximant(order, Some(deg_n))
    }

    /// Reconstruct a rational function `n(x) / d(x)` modulo an arbitrary nonzero
    /// polynomial `modulus` via the Cauchy extended Euclidean algorithm.
    ///
    /// Finds `(n, d)` with `d` monic, `deg(n) <= deg_n`, `deg(d) <= deg_d`,
    /// `gcd(n, d) = 1`, `gcd(d, modulus) = 1`, and `n(x) ≡ self(x) * d(x) (mod modulus)`.
    ///
    /// Returns `None` if `modulus` is zero or constant, if `modulus.degree() <= deg_n + deg_d`
    /// (insufficient modulus degree to uniquely determine `(n, d)`), if no EEA step satisfies
    /// the degree bounds, or if `gcd(n, d) != 1` (equivalently `gcd(d, modulus) != 1`).
    ///
    /// # Panics
    ///
    /// Panics if `self` and `modulus` use different coefficient rings or variables.
    pub fn rational_reconstruct_mod(
        &self,
        modulus: &Self,
        deg_n: usize,
        deg_d: usize,
    ) -> Option<CauchyApproximant<F>> {
        assert_eq!(self.ring, modulus.ring);
        assert_eq!(
            self.variable, modulus.variable,
            "Cannot reconstruct rational function with different variables"
        );

        if modulus.is_zero() || modulus.degree() == 0 {
            return None;
        }

        let m = modulus.degree();
        if m <= deg_n.saturating_add(deg_d) {
            return None;
        }

        let field = &self.ring;
        let mut r0 = modulus.coefficients.clone();
        truncate_slice(field, &mut r0);
        make_monic_slice(field, &mut r0);

        let mut r1 = self.coefficients.clone();
        truncate_slice(field, &mut r1);
        rem_monic_in_place(field, &mut r1, &r0);

        if r1.is_empty() {
            return Some(CauchyApproximant {
                numerator: self.zero(),
                denominator: self.one(),
                surplus: m - 1,
                kernel_dim: deg_d + 1,
            });
        }

        let mut b0: Vec<F::Element> = Vec::new();
        let mut b1: Vec<F::Element> = vec![field.one()];
        scale_monic_pair(field, &mut r1, &mut b1);

        while !r1.is_empty() && r1.len() - 1 > deg_n {
            let gap = r0.len() - r1.len();
            if b0.len() < b1.len() + gap {
                b0.resize(b1.len() + gap, field.zero());
            }
            while r0.len() >= r1.len() {
                let shift = r0.len() - r1.len();
                let q = r0.pop().unwrap(); // r1 is monic
                for (a, b) in r0[shift..].iter_mut().zip(&r1) {
                    field.sub_mul_assign(a, b, &q);
                }
                for (a, b) in b0[shift..].iter_mut().zip(&b1) {
                    field.sub_mul_assign(a, b, &q);
                }
                truncate_slice(field, &mut r0);
            }
            truncate_slice(field, &mut b0);
            std::mem::swap(&mut r0, &mut r1);
            std::mem::swap(&mut b0, &mut b1);
            if !r1.is_empty() {
                scale_monic_pair(field, &mut r1, &mut b1);
            }
        }

        if b1.is_empty() || b1.len() - 1 > deg_d {
            return None;
        }

        // In the EEA sequence on (modulus, self mod modulus), gcd(r_j, b_j) = 1
        // holds if and only if gcd(b_j, modulus) = 1.
        if r1.is_empty() {
            if b1.len() != 1 {
                return None;
            }
        } else if gcd_slice_degree(field, &r1, &b1) > 0 {
            return None;
        }

        scale_monic_pair(field, &mut b1, &mut r1);

        let (surplus, kernel_dim) = if r1.is_empty() {
            (m - 1, deg_d + 1)
        } else {
            let rn = r1.len() - 1;
            let rd = b1.len() - 1;
            (m - (rn + rd + 1), 1 + (deg_n - rn).min(deg_d - rd))
        };

        Some(CauchyApproximant {
            numerator: UnivariatePolynomial::from_coefficients(field, r1, self.variable.clone()),
            denominator: UnivariatePolynomial::from_coefficients(field, b1, self.variable.clone()),
            surplus,
            kernel_dim,
        })
    }

    /// Reconstruct a univariate Padé approximant modulo `t^order` directly from a slice of
    /// ascending-degree coefficients without constructing a [`PolyVariable`].
    ///
    /// Uses the same maximal-quotient selection and diagnostics as
    /// [`Self::rational_reconstruct_mod_pow`]. Returns `None` for `order == 0`.
    pub fn rational_reconstruct_coefficients(
        field: &F,
        coefficients: &[F::Element],
        order: usize,
    ) -> Option<(Vec<F::Element>, Vec<F::Element>, PadeInfo)> {
        pade_coefficients(field, coefficients, order, None)
    }

    fn pade_approximant(
        &self,
        order: usize,
        numerator_bound: Option<usize>,
    ) -> Option<PadeApproximant<F>> {
        let (num, den, info) =
            pade_coefficients(&self.ring, &self.coefficients, order, numerator_bound)?;
        Some(PadeApproximant {
            numerator: UnivariatePolynomial::from_coefficients(
                &self.ring,
                num,
                self.variable.clone(),
            ),
            denominator: UnivariatePolynomial::from_coefficients(
                &self.ring,
                den,
                self.variable.clone(),
            ),
            surplus: info.surplus,
            runner_up_surplus: info.runner_up_surplus,
            pole_at_origin: info.pole_at_origin,
        })
    }

    /// Make the polynomial monic, i.e., make the leading coefficient `1` by
    /// multiplying all monomials with `1/lcoeff`.
    pub fn make_monic(self) -> Self {
        if self.lcoeff() != self.ring.one() {
            let ci = self.ring.inv(&self.lcoeff());
            self.mul_coeff(&ci)
        } else {
            self
        }
    }

    /// Compute self^n % m where m is a polynomial
    pub fn exp_mod(&self, mut n: Integer, m: &mut Self) -> Self {
        if n.is_zero() {
            return self.one();
        }

        // use binary exponentiation and mod at every stage
        let mut x = self.rem(m);
        let mut y = self.one();
        while !n.is_one() {
            if (&n % &Integer::Single(2)).is_one() {
                y = (&y * &x).quot_rem(m).1;
                n -= &Integer::one();
            }

            x = (&x * &x).rem(m);
            n /= 2;
        }

        (x * &y).rem(m)
    }

    /// Compute `(g, s, t)` where `self * s + other * t = g`
    /// by means of the extended Euclidean algorithm.
    pub fn extended_gcd(&self, other: &Self) -> (Self, Self, Self) {
        if self.variable != other.variable {
            panic!("Cannot apply EEA with different variables");
        }

        let mut r0 = self.clone().make_monic();
        let mut r1 = other.clone().make_monic();
        let mut s0 = self.constant(self.ring.inv(&self.lcoeff()));
        let mut s1 = self.zero();
        let mut t0 = self.zero();
        let mut t1 = self.constant(self.ring.inv(&other.lcoeff()));

        while !r1.is_zero() {
            let (q, r) = r0.quot_rem(&r1);
            if self.ring.is_zero(&r.lcoeff()) {
                return (r1, s1, t1);
            }

            let a = self.ring.inv(&r.lcoeff());
            (r1, r0) = (r.mul_coeff(&a), r1);
            (s1, s0) = ((s0 - &q * &s1).mul_coeff(&a), s1);
            (t1, t0) = ((t0 - q * &t1).mul_coeff(&a), t1);
        }

        (r0, s0, t0)
    }

    /// Compute `(s1,...,n2)` where `A0 * s0 + ... + An * sn = g`
    /// where `Ai = prod(polys[j], j != i)`
    /// by means of the extended Euclidean algorithm.
    ///
    /// The `polys` must be pairwise co-prime.
    pub fn diophantine(polys: &mut [Self], b: &Self) -> Vec<Self> {
        if polys.len() < 2 {
            panic!("Need at least two polynomials for the diophantine equation");
        }

        let mut cur = polys.last().unwrap().clone();
        let mut a = vec![cur.clone()];
        for x in polys[1..].iter().rev().skip(1) {
            cur = cur * x;
            a.push(cur.clone());
        }
        a.reverse();

        let mut ss = vec![];
        let mut cur_s = b.clone();
        for (p, aa) in polys.iter_mut().zip(&mut a) {
            let (g, s, t) = p.extended_gcd(aa);
            debug_assert!(g.is_one());
            let new_s = (t * &cur_s).rem(p);
            ss.push(new_s);
            cur_s = (s * &cur_s).rem(aa);
        }

        ss.push(cur_s);
        ss
    }

    /// Compute the univariate GCD using Euclid's algorithm. The result is made monic.
    ///
    /// Prefer [`Self::gcd`] when the coefficient ring implements [`PolynomialGCD`]. Exact
    /// Euclidean division can cause severe coefficient swell over fields such as the rationals.
    pub fn gcd_euclidean(&self, b: &Self) -> Self {
        if self.is_zero() {
            return b.clone();
        }
        if b.is_zero() {
            return self.clone();
        }

        if self.variable != b.variable {
            panic!("Cannot compute GCD of polynomials with different variables");
        }

        let mut c = self.clone();
        let mut d = b.clone();
        if self.degree() < b.degree() {
            std::mem::swap(&mut c, &mut d);
        }

        // TODO: there exists an efficient algorithm for univariate poly
        // division in a finite field using FFT
        let mut r = c.quot_rem(&d).1;
        while !r.is_zero() {
            c = d;
            d = r;
            r = c.quot_rem(&d).1;
        }

        // normalize the gcd
        let l = d.coefficients.last().unwrap().clone();
        for x in &mut d.coefficients {
            self.ring.div_assign(x, &l);
        }

        d
    }

    /// Optimized division routine for univariate polynomials over a field, which
    /// makes the divisor monic first.
    pub fn quot_rem_field(
        &self,
        div: &mut UnivariatePolynomial<F>,
    ) -> (UnivariatePolynomial<F>, UnivariatePolynomial<F>) {
        if self.is_zero() {
            return (self.clone(), self.clone());
        }

        if self.variable != div.variable {
            panic!("Cannot divide polynomials with different variables");
        }

        let mut n = self.degree();
        let m = div.degree();

        let u = self.ring.inv(&div.coefficients[m]);

        let mut q = self.zero();
        q.coefficients = vec![self.ring.zero(); n - m + 1];

        let mut r = self.clone();

        while n >= m {
            let qq = self.ring.mul(&r.coefficients[n], &u);
            r = r - div.mul_exp(n - m).mul_coeff(&qq);
            q.coefficients[n - m] = qq;
            n = r.degree();
        }

        q.truncate();

        (q, r)
    }
}

#[inline]
fn truncate_slice<F: Ring>(field: &F, poly: &mut Vec<F::Element>) {
    while poly.last().is_some_and(|c| field.is_zero(c)) {
        poly.pop();
    }
}

#[inline]
fn make_monic_slice<F: Field>(field: &F, poly: &mut [F::Element]) {
    let Some(lc) = poly.last() else {
        return;
    };
    if field.is_one(lc) {
        return;
    }
    let inv = field.inv(lc);
    for c in poly {
        field.mul_assign(c, &inv);
    }
}

#[inline]
fn scale_monic_pair<F: Field>(field: &F, primary: &mut [F::Element], companion: &mut [F::Element]) {
    let Some(lc) = primary.last() else {
        return;
    };
    if field.is_one(lc) {
        return;
    }
    let inv = field.inv(lc);
    for c in primary {
        field.mul_assign(c, &inv);
    }
    for c in companion {
        field.mul_assign(c, &inv);
    }
}

/// Replace `dividend` with its remainder modulo a monic `divisor`.
fn rem_monic_in_place<F: Field>(field: &F, dividend: &mut Vec<F::Element>, divisor: &[F::Element]) {
    debug_assert!(!divisor.is_empty());
    debug_assert!(field.is_one(divisor.last().unwrap()));

    let d_len = divisor.len();
    while dividend.len() >= d_len {
        let shift = dividend.len() - d_len;
        let lc = dividend.pop().unwrap();
        if !field.is_zero(&lc) {
            for (r_c, d_c) in dividend[shift..].iter_mut().zip(&divisor[..d_len - 1]) {
                field.sub_mul_assign(r_c, d_c, &lc);
            }
        }
        truncate_slice(field, dividend);
    }
}

/// Return the degree of `gcd(a, b)` for two nonzero dense polynomials over a field.
fn gcd_slice_degree<F: Field>(field: &F, a: &[F::Element], b: &[F::Element]) -> usize {
    let mut left = a.to_vec();
    let mut right = b.to_vec();
    truncate_slice(field, &mut left);
    truncate_slice(field, &mut right);
    make_monic_slice(field, &mut left);
    make_monic_slice(field, &mut right);

    while !right.is_empty() {
        if right.len() == 1 {
            return 0;
        }
        rem_monic_in_place(field, &mut left, &right);
        std::mem::swap(&mut left, &mut right);
        make_monic_slice(field, &mut right);
    }
    left.len().saturating_sub(1)
}

/// Dense-slice Padé reconstruction modulo `t^order` with exact runner-up and pole diagnostics.
fn pade_coefficients<F: Field>(
    field: &F,
    coefficients: &[F::Element],
    order: usize,
    numerator_bound: Option<usize>,
) -> Option<(Vec<F::Element>, Vec<F::Element>, PadeInfo)> {
    let last = order.checked_sub(1)?;
    let prefix = &coefficients[..order.min(coefficients.len())];
    let mut r1 = prefix.to_vec();
    truncate_slice(field, &mut r1);
    let mut b1 = vec![field.one()];
    let degree = r1.len().saturating_sub(1);

    // Zero or constant prefixes have no subsequent nonzero remainders; fixed-bound
    // calls whose input already fits within `bound` need no EEA steps.
    if r1.is_empty() || degree == 0 || numerator_bound.is_some_and(|bound| degree <= bound) {
        return Some((
            r1,
            b1,
            PadeInfo {
                surplus: last - degree,
                runner_up_surplus: None,
                pole_at_origin: None,
            },
        ));
    }

    let mut r0 = vec![field.zero(); order + 1];
    r0[order] = field.one();
    let mut b0: Vec<F::Element> = Vec::new();
    let mut best: Option<(Vec<F::Element>, Vec<F::Element>)> = None;
    let mut best_gap = 0usize;
    let mut runner_up_gap = 0usize;
    let mut best_pole: Option<(usize, usize)> = None;

    while !r1.is_empty() {
        let r0_deg = r0.len() - 1;
        let r1_deg = r1.len() - 1;
        // r_i = b_i * input mod t^order and deg(b1) = order - deg(r0).
        let gap = r0_deg - r1_deg;
        let within_bound = numerator_bound.is_none_or(|bound| r1_deg <= bound);
        if within_bound {
            if !field.is_zero(&b1[0]) {
                if gap > best_gap {
                    if best_gap > 0 {
                        runner_up_gap = runner_up_gap.max(best_gap);
                    }
                    best = Some((r1.clone(), b1.clone()));
                    best_gap = gap;
                } else {
                    runner_up_gap = runner_up_gap.max(gap);
                }
            } else {
                let t_order = b1
                    .iter()
                    .position(|c| !field.is_zero(c))
                    .expect("EEA Bezout polynomial must be nonzero");
                match best_pole {
                    None => best_pole = Some((gap, t_order)),
                    Some((pole_gap, _)) if gap > pole_gap => best_pole = Some((gap, t_order)),
                    _ => {}
                }
            }
        }

        // At the first remainder within the fixed bound, the denominator is still
        // within its bound and every subsequent denominator exceeds it.
        // In adaptive mode, every subsequent gap is at most `r1_deg`, so once
        // `best_gap > r1_deg` and `runner_up_gap >= r1_deg`, no future convergent can
        // beat or tie `best_gap`, improve `runner_up_gap`, or create a winning pole.
        if numerator_bound.is_some() && within_bound
            || numerator_bound.is_none() && best_gap > r1_deg && runner_up_gap >= r1_deg
        {
            break;
        }

        // Scale the row to keep intermediate rational coefficients small.
        scale_monic_pair(field, &mut r1, &mut b1);
        // Apply each quotient term to both columns in place.
        if b0.len() < b1.len() + gap {
            b0.resize(b1.len() + gap, field.zero());
        }
        while r0.len() >= r1.len() {
            let shift = r0.len() - r1.len();
            let q = r0.pop().unwrap(); // r1 is monic
            for (a, b) in r0[shift..].iter_mut().zip(&r1) {
                field.sub_mul_assign(a, b, &q);
            }
            for (a, b) in b0[shift..].iter_mut().zip(&b1) {
                field.sub_mul_assign(a, b, &q);
            }
            truncate_slice(field, &mut r0);
        }
        truncate_slice(field, &mut b0);
        std::mem::swap(&mut r0, &mut r1);
        std::mem::swap(&mut b0, &mut b1);
    }

    // Consecutive rows have determinant ±t^order up to a unit. Any
    // common factor divides t^order, and b(0) != 0 excludes t.
    let (mut num, mut den) = best?;
    if !field.is_one(&den[0]) {
        let inv = field.inv(&den[0]);
        for c in &mut num {
            field.mul_assign(c, &inv);
        }
        for c in &mut den {
            field.mul_assign(c, &inv);
        }
    }
    let runner_up_surplus = (runner_up_gap > 0).then(|| runner_up_gap - 1);
    let pole_at_origin = best_pole
        .filter(|&(pole_gap, _)| pole_gap >= best_gap)
        .map(|(pole_gap, t_order)| (pole_gap - 1, t_order));
    Some((
        num,
        den,
        PadeInfo {
            surplus: best_gap - 1,
            runner_up_surplus,
            pole_at_origin,
        },
    ))
}

impl<F: Field + PolynomialGCD<u16>> UnivariatePolynomial<F> {
    /// Compute the GCD using the coefficient ring's preferred polynomial GCD algorithm.
    pub fn gcd(&self, b: &Self) -> Self {
        if self.variable != b.variable {
            panic!("Cannot compute GCD of polynomials with different variables");
        }

        self.clone()
            .to_multivariate::<u16>()
            .gcd(&b.clone().to_multivariate::<u16>())
            .to_univariate_from_univariate(0)
    }
}

impl<R: Ring, E: PositiveExponent> UnivariatePolynomial<PolynomialRing<R, E>> {
    /// Convert a univariate polynomial of multivariate polynomials to a multivariate polynomial.
    pub fn flatten(self) -> MultivariatePolynomial<R, E> {
        if self.is_zero() {
            return self.ring.zero();
        }

        let Some(pos) = self.coefficients[0]
            .variables()
            .iter()
            .position(|x| x == self.variable.as_ref())
        else {
            panic!("Variable not found in the field");
        };

        // the terms are out of order when the variable is not the first one, so sort them once
        let res = self.coefficients[0].zero();
        let n_vars = res.nvars();
        let capacity = self.coefficients.iter().map(|c| c.nterms()).sum();
        let mut coefficients = Vec::with_capacity(capacity);
        let mut exponents = Vec::with_capacity(capacity * n_vars);
        for (p, mut c) in self.coefficients.into_iter().enumerate() {
            // zero coefficients may have an empty variable map
            if c.is_zero() {
                continue;
            }

            for e in c.exponents.chunks_mut(n_vars) {
                e[pos] = E::from_u32(p as u32);
            }
            coefficients.append(&mut c.coefficients);
            exponents.append(&mut c.exponents);
        }

        MultivariatePolynomial::fill_coefficient_list(res, coefficients, exponents)
    }
}
