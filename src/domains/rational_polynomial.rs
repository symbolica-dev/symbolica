//! Rational polynomial field.

use std::{
    cmp::Ordering,
    fmt::{Display, Error},
    marker::PhantomData,
    ops::{Add, Div, Mul, Neg, Sub},
    sync::Arc,
};

use ahash::HashMap;

use crate::{
    domains::{
        RingOps, Set,
        algebraic::AlgebraicExtension,
        float::{FloatField, Scalar},
        multiquadratic::MultiquadraticField,
    },
    poly::{
        GrevLexOrder, LexOrder, PolyVariable, PositiveExponent,
        factor::Factorize,
        gcd::PolynomialGCD,
        groebner::{Echelonize, GroebnerBasisOptions},
        polynomial::{MultivariatePolynomial, PolynomialRing},
        univariate::UnivariatePolynomial,
    },
    printer::legacy::{PrintOptions, PrintState},
    utils::{group_by_hash, thread_local_hash_state},
};

use super::{
    Derivable, EuclideanDomain, Field, InternalOrdering, PowerError, Ring, RootRing, SelfRing,
    UpgradeToField,
    finite_field::{FiniteField, FiniteFieldCore, FiniteFieldWorkspace, ToFiniteField},
    integer::{Integer, IntegerRing, Z},
    rational::RationalField,
};

/// A rational polynomial field.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct RationalPolynomialField<R: Ring, E: PositiveExponent = u16> {
    ring: R,
    _phantom_exp: PhantomData<E>,
}

impl<R: Ring, E: PositiveExponent> RationalPolynomialField<R, E> {
    /// Create a rational-function field over `coeff_ring` with exponent type `E`.
    pub fn new(coeff_ring: R) -> RationalPolynomialField<R, E> {
        RationalPolynomialField {
            ring: coeff_ring,
            _phantom_exp: PhantomData,
        }
    }

    /// Create a rational-function field with the coefficient ring of `poly`.
    pub fn from_poly(poly: &MultivariatePolynomial<R, E>) -> RationalPolynomialField<R, E> {
        RationalPolynomialField {
            ring: poly.ring().clone(),
            _phantom_exp: PhantomData,
        }
    }
}

/// Construct a rational polynomial from numerator and denominator polynomials,
/// converting coefficients from `R` to `OR` as supported by the implementation.
pub trait FromNumeratorAndDenominator<R: Ring, OR: Ring, E: PositiveExponent> {
    /// Construct `num / den` over `field`. The denominator must be nonzero.
    /// Set `do_gcd` to cancel common polynomial factors; when false, the caller
    /// must ensure the numerator and denominator are already coprime.
    fn from_num_den(
        num: MultivariatePolynomial<R, E>,
        den: MultivariatePolynomial<R, E>,
        field: &OR,
        do_gcd: bool,
    ) -> RationalPolynomial<OR, E>;
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> UpgradeToField
    for PolynomialRing<R, E>
where
    RationalPolynomial<R, E>: FromNumeratorAndDenominator<R, R, E>,
{
    type Upgraded = RationalPolynomialField<R, E>;

    fn upgrade(self) -> RationalPolynomialField<R, E> {
        RationalPolynomialField {
            ring: self.ring,
            _phantom_exp: PhantomData,
        }
    }

    fn upgrade_element(&self, element: <Self as Set>::Element) -> <Self::Upgraded as Set>::Element {
        let one = element.one();
        RationalPolynomial::from_num_den(element, one, &self.ring, false)
    }
}

/// A polynomial quotient of two multivariate polynomials over a ring.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct RationalPolynomial<R: Ring, E: PositiveExponent = u16> {
    /// The numerator polynomial. It must share a variable order with the denominator.
    pub numerator: MultivariatePolynomial<R, E>,
    /// The nonzero denominator polynomial, normalized and coprime to the numerator.
    pub denominator: MultivariatePolynomial<R, E>,
}

/// The result of rational-function integration.
///
/// The integral is represented as the sum of all [`rational_parts`](Self::rational_parts) and all
/// [`logarithmic_parts`](Self::logarithmic_parts). Logarithmic parts may represent ordinary logs or
/// algebraic root sums; see [`LogarithmicIntegralTerm`] for the exact interpretation.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct RationalIntegral<R: Ring, E: PositiveExponent = u16> {
    /// Rational terms in the antiderivative.
    pub rational_parts: Vec<RationalPolynomial<R, E>>,
    /// Logarithmic terms in the antiderivative.
    pub logarithmic_parts: Vec<LogarithmicIntegralTerm<R, E>>,
}

/// A logarithmic term produced by rational-function integration.
///
/// If `coefficient` depends on the temporary root-sum variable `z`, this represents
/// `sum_(coefficient(z) = 0) z*log(argument(var, z))`. If it does not depend on `z`, it represents
/// the ordinary term `coefficient*log(argument)`.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct LogarithmicIntegralTerm<R: Ring, E: PositiveExponent = u16> {
    /// The logarithmic coefficient, or the defining polynomial for an algebraic root-sum
    /// coefficient.
    pub coefficient: RationalPolynomial<R, E>,
    /// The argument of the logarithm.
    pub argument: RationalPolynomial<R, E>,
}

impl<R: Ring, E: PositiveExponent> InternalOrdering for RationalPolynomial<R, E> {
    /// An ordering of rational polynomials that has no intuitive meaning.
    fn internal_cmp(&self, other: &Self) -> Ordering {
        self.numerator
            .exponents
            .cmp(&other.numerator.exponents)
            .then_with(|| self.denominator.exponents.cmp(&other.denominator.exponents))
            .then_with(|| {
                self.numerator
                    .coefficients
                    .internal_cmp(&other.numerator.coefficients)
            })
            .then_with(|| {
                self.denominator
                    .coefficients
                    .internal_cmp(&other.denominator.coefficients)
            })
    }
}

impl<R: Ring, E: PositiveExponent> From<MultivariatePolynomial<R, E>> for RationalPolynomial<R, E>
where
    Self: FromNumeratorAndDenominator<R, R, E>,
{
    fn from(poly: MultivariatePolynomial<R, E>) -> Self {
        let d = poly.one();
        let field = poly.ring().clone();
        Self::from_num_den(poly, d, &field, false)
    }
}

impl<R: Ring, E: PositiveExponent> RationalPolynomial<R, E>
where
    Self: FromNumeratorAndDenominator<R, R, E>,
{
    /// Sort the variable map by [`PolyVariable`]'s ordering.
    pub(crate) fn sort_variables(&mut self) {
        assert_eq!(self.numerator.variables(), self.denominator.variables());
        if let Some(vars) =
            MultivariatePolynomial::<R, E>::sorted_variable_map(self.numerator.variables())
        {
            self.numerator.embed_in_variable_map(&vars);
            self.denominator.embed_in_variable_map(&vars);

            // this may require a new normalization of the denominator
            *self = Self::from_num_den(
                self.numerator.clone(),
                self.denominator.clone(),
                &self.numerator.ring(),
                false,
            );
        }
    }

    /// Unify the variable maps of all rational functions in the slice, such that they
    /// all share the same variable map. See [`MultivariatePolynomial::unify_variables_list`]
    /// for which variable map is chosen.
    pub fn unify_variables_list(polys: &mut [Self]) {
        let Some(vars) = MultivariatePolynomial::<R, E>::unified_variable_map(
            polys.iter().map(|p| p.numerator.variables()),
        ) else {
            return;
        };

        for p in polys {
            assert_eq!(p.numerator.variables(), p.denominator.variables());
            if p.numerator.variables() == &vars {
                continue;
            }

            p.numerator.embed_in_variable_map(&vars);
            p.denominator.embed_in_variable_map(&vars);

            // this may require a new normalization of the denominator
            *p = Self::from_num_den(
                p.numerator.clone(),
                p.denominator.clone(),
                &p.numerator.ring(),
                false,
            );
        }
    }

    /// Unify the variable order of both rational functions in place, remapping
    /// the numerator and denominator exponents without changing their values.
    ///
    /// See [`MultivariatePolynomial::unify_variables`] for which variable map is chosen.
    pub fn unify_variables(&mut self, other: &mut Self) {
        assert_eq!(self.numerator.variables(), self.denominator.variables());
        assert_eq!(other.numerator.variables(), other.denominator.variables());

        if self.numerator.variables() == other.numerator.variables() {
            return;
        }

        // this may require a new normalization of the denominator
        self.numerator.unify_variables(&mut other.numerator);
        self.denominator.unify_variables(&mut other.denominator);

        *self = Self::from_num_den(
            self.numerator.clone(),
            self.denominator.clone(),
            &self.numerator.ring(),
            false,
        );

        *other = Self::from_num_den(
            other.numerator.clone(),
            other.denominator.clone(),
            &other.numerator.ring(),
            false,
        );
    }
}

impl<R: Ring, E: PositiveExponent> RationalPolynomial<R, E> {
    /// Create the zero rational function over `field` with the supplied variable order.
    pub fn new(field: &R, var_map: Arc<Vec<PolyVariable>>) -> RationalPolynomial<R, E> {
        let num = MultivariatePolynomial::new(field, None, var_map);
        let den = num.one();

        RationalPolynomial {
            numerator: num,
            denominator: den,
        }
    }

    /// Borrow the shared ordered variable list of the numerator and denominator.
    pub fn get_variables(&self) -> &Arc<Vec<PolyVariable>> {
        &self.numerator.variables()
    }

    /// Return whether the numerator is zero.
    pub fn is_zero(&self) -> bool {
        self.numerator.is_zero()
    }

    /// Return whether both numerator and denominator are constant polynomials.
    pub fn is_constant(&self) -> bool {
        self.numerator.is_constant() && self.denominator.is_constant()
    }

    /// Convert the coefficient from the current field to a finite field.
    pub fn to_finite_field<UField: FiniteFieldWorkspace>(
        &self,
        field: &FiniteField<UField>,
    ) -> RationalPolynomial<FiniteField<UField>, E>
    where
        R::Element: ToFiniteField<UField>,
        FiniteField<UField>: FiniteFieldCore<UField>,
        <FiniteField<UField> as Set>::Element: Copy,
    {
        // check the gcd, since the rational polynomial may simplify
        RationalPolynomial::from_num_den(
            self.numerator
                .map_coeff(|c| c.to_finite_field(field), field.clone()),
            self.denominator
                .map_coeff(|c| c.to_finite_field(field), field.clone()),
            field,
            true,
        )
    }
}

impl<R: Ring, E: PositiveExponent> SelfRing for RationalPolynomial<R, E> {
    fn is_zero(&self) -> bool {
        self.is_zero()
    }

    fn is_one(&self) -> bool {
        self.numerator.is_one() && self.denominator.is_one()
    }

    fn format<W: std::fmt::Write>(
        &self,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<bool, Error> {
        crate::printer::AlgebraicSource::legacy_format(self, opts, state, f)
    }
}

impl<F: Field, E: PositiveExponent>
    FromNumeratorAndDenominator<AlgebraicExtension<F>, AlgebraicExtension<F>, E>
    for RationalPolynomial<AlgebraicExtension<F>, E>
where
    AlgebraicExtension<F>: Field + PolynomialGCD<E>,
{
    fn from_num_den(
        num: MultivariatePolynomial<AlgebraicExtension<F>, E>,
        den: MultivariatePolynomial<AlgebraicExtension<F>, E>,
        field: &AlgebraicExtension<F>,
        do_gcd: bool,
    ) -> RationalPolynomial<AlgebraicExtension<F>, E> {
        Self::from_field_num_den(num, den, field, do_gcd)
    }
}

impl<E: PositiveExponent> FromNumeratorAndDenominator<MultiquadraticField, MultiquadraticField, E>
    for RationalPolynomial<MultiquadraticField, E>
{
    fn from_num_den(
        num: MultivariatePolynomial<MultiquadraticField, E>,
        den: MultivariatePolynomial<MultiquadraticField, E>,
        field: &MultiquadraticField,
        do_gcd: bool,
    ) -> Self {
        Self::from_field_num_den(num, den, field, do_gcd)
    }
}

impl<F: Field + PolynomialGCD<E>, E: PositiveExponent> RationalPolynomial<F, E> {
    fn from_field_num_den(
        mut num: MultivariatePolynomial<F, E>,
        mut den: MultivariatePolynomial<F, E>,
        field: &F,
        do_gcd: bool,
    ) -> Self {
        num.unify_variables(&mut den);
        if !den.is_one() {
            if do_gcd {
                (_, num, den) = num.into_gcd_with_cofactors(den);
            }

            let d = den.lcoeff();
            if !field.is_one(&d) {
                let c = field.inv(&d);
                num = num.mul_coeff(c.clone());
                den = den.mul_coeff(c);
            }
        }
        Self {
            numerator: num,
            denominator: den,
        }
    }
}

impl<E: PositiveExponent> FromNumeratorAndDenominator<RationalField, IntegerRing, E>
    for RationalPolynomial<IntegerRing, E>
{
    fn from_num_den(
        num: MultivariatePolynomial<RationalField, E>,
        den: MultivariatePolynomial<RationalField, E>,
        field: &IntegerRing,
        do_gcd: bool,
    ) -> RationalPolynomial<IntegerRing, E> {
        let ring = num.ring().clone();
        let content = ring.gcd(&num.content(), &den.content());

        let mut num_int = MultivariatePolynomial::new(&Z, None, num.variables().clone());
        num_int.exponents = num.exponents;

        let mut den_int =
            MultivariatePolynomial::new(&Z, Some(den.nterms()), den.variables().clone());
        den_int.exponents = den.exponents;

        if ring.is_one(&content) {
            num_int.coefficients = num
                .coefficients
                .into_iter()
                .map(|c| c.numerator())
                .collect();
            den_int.coefficients = den
                .coefficients
                .into_iter()
                .map(|c| c.numerator())
                .collect();
        } else {
            num_int.coefficients = num
                .coefficients
                .into_iter()
                .map(|c| ring.div(&c, &content).numerator())
                .collect();
            den_int.coefficients = den
                .coefficients
                .into_iter()
                .map(|c| ring.div(&c, &content).numerator())
                .collect();
        }

        <RationalPolynomial<IntegerRing, E> as FromNumeratorAndDenominator<
            IntegerRing,
            IntegerRing,
            E,
        >>::from_num_den(num_int, den_int, field, do_gcd)
    }
}

impl<E: PositiveExponent> FromNumeratorAndDenominator<IntegerRing, IntegerRing, E>
    for RationalPolynomial<IntegerRing, E>
{
    fn from_num_den(
        mut num: MultivariatePolynomial<IntegerRing, E>,
        mut den: MultivariatePolynomial<IntegerRing, E>,
        _field: &IntegerRing,
        do_gcd: bool,
    ) -> Self {
        num.unify_variables(&mut den);

        if den.is_one() {
            RationalPolynomial {
                numerator: num,
                denominator: den,
            }
        } else {
            if do_gcd {
                (_, num, den) = num.into_gcd_with_cofactors(den);
            }

            // normalize denominator to have positive leading coefficient
            if den.lcoeff().is_negative() {
                num = -num;
                den = -den;
            }

            RationalPolynomial {
                numerator: num,
                denominator: den,
            }
        }
    }
}

impl<UField: FiniteFieldWorkspace, E: PositiveExponent>
    FromNumeratorAndDenominator<FiniteField<UField>, FiniteField<UField>, E>
    for RationalPolynomial<FiniteField<UField>, E>
where
    FiniteField<UField>: FiniteFieldCore<UField>,
    <FiniteField<UField> as Set>::Element: Copy,
{
    fn from_num_den(
        mut num: MultivariatePolynomial<FiniteField<UField>, E>,
        mut den: MultivariatePolynomial<FiniteField<UField>, E>,
        field: &FiniteField<UField>,
        do_gcd: bool,
    ) -> Self {
        num.unify_variables(&mut den);

        if den.is_one() {
            RationalPolynomial {
                numerator: num,
                denominator: den,
            }
        } else {
            if do_gcd {
                (_, num, den) = num.into_gcd_with_cofactors(den);
            }

            // normalize denominator to have leading coefficient of one
            if !field.is_one(&den.lcoeff()) {
                let c = den.lcoeff();
                num = num.div_coeff(&c);
                den = den.div_coeff(&c);
            }

            RationalPolynomial {
                numerator: num,
                denominator: den,
            }
        }
    }
}

impl<T: Scalar + std::hash::Hash + Eq + InternalOrdering, E: PositiveExponent>
    FromNumeratorAndDenominator<FloatField<T>, FloatField<T>, E>
    for RationalPolynomial<FloatField<T>, E>
{
    fn from_num_den(
        mut num: MultivariatePolynomial<FloatField<T>, E>,
        mut den: MultivariatePolynomial<FloatField<T>, E>,
        field: &FloatField<T>,
        _do_gcd: bool,
    ) -> Self {
        num.unify_variables(&mut den);

        if den.is_one() {
            RationalPolynomial {
                numerator: num,
                denominator: den,
            }
        } else {
            // normalize denominator to have leading coefficient of one
            if !field.is_one(&den.lcoeff()) {
                let c = den.lcoeff();
                num = num.div_coeff(&c);
                den = den.div_coeff(&c);
            }

            RationalPolynomial {
                numerator: num,
                denominator: den,
            }
        }
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> RationalPolynomial<R, E>
where
    Self: FromNumeratorAndDenominator<R, R, E>,
{
    #[inline]
    /// Return the reciprocal, exchanging numerator and denominator and normalizing.
    ///
    /// # Panics
    ///
    /// Panics if the rational function is zero.
    pub fn inv(self) -> Self {
        if self.numerator.is_zero() {
            panic!("Cannot invert 0");
        }

        let field = self.numerator.ring().clone();
        Self::from_num_den(self.denominator, self.numerator, &field, false)
    }

    /// Raise this rational function to a nonnegative integer power. Exponent zero
    /// returns one.
    ///
    /// # Panics
    ///
    /// Panics if `e` exceeds `u32::MAX`.
    pub fn pow(&self, e: u64) -> Self {
        if e > u32::MAX as u64 {
            panic!("Power of exponentiation is larger than 2^32: {e}");
        }

        let mut exponent = e as u32;
        let mut result = RationalPolynomial {
            numerator: self.numerator.one(),
            denominator: self.denominator.one(),
        };
        if exponent == 0 {
            return result;
        }

        let mut base = self.clone();
        while exponent > 0 {
            if exponent & 1 == 1 {
                result = &result * &base;
            }
            exponent >>= 1;
            if exponent > 0 {
                base = &base * &base;
            }
        }
        result
    }

    /// Return the GCD of the numerators divided by the LCM of the denominators.
    /// Both operands must use compatible coefficient rings and variable lists.
    pub fn gcd(&self, other: &Self) -> Self {
        let gcd_num = self.numerator.gcd(&other.numerator);
        let gcd_den = self.denominator.gcd(&other.denominator);
        let denominator = (&other.denominator / &gcd_den) * &self.denominator;
        let field = gcd_num.ring().clone();
        Self::from_num_den(gcd_num, denominator, &field, false)
    }

    /// Convert the rational polynomial to a polynomial in the specified
    /// variables, with rational polynomial coefficients.
    /// If the specified variables appear in the denominator, an `Err` is returned.
    ///
    /// If `ignore_denominator` is `True`, the denominator is considered to be 1,
    /// after the variable check.
    pub fn to_polynomial(
        &self,
        variables: &[PolyVariable],
        ignore_denominator: bool,
    ) -> Result<MultivariatePolynomial<RationalPolynomialField<R, E>, E>, &'static str> {
        let index_mask: Vec<_> = self
            .numerator
            .variables()
            .iter()
            .map(|v| variables.iter().position(|vv| vv == v))
            .collect();

        let coefficient_vars = Arc::new(
            self.numerator
                .variables()
                .iter()
                .zip(&index_mask)
                .filter_map(|(var, mask)| {
                    if mask.is_none() {
                        Some(var.clone())
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>(),
        );

        if self.denominator.nvars() > 0 {
            for e in self.denominator.exponents_iter() {
                for (c, p) in index_mask.iter().zip(e) {
                    if c.is_some() && *p > E::zero() {
                        return Err("Not a polynomial");
                    }
                }
            }
        }

        let mut hm: HashMap<Vec<E>, RationalPolynomial<R, E>> = HashMap::default();

        let mut e_list = vec![E::zero(); variables.len()];

        let mut e_list_coeff = vec![E::zero(); coefficient_vars.len()];
        for e in self.numerator.into_iter() {
            for ee in &mut e_list {
                *ee = E::zero();
            }

            let mut elc_index = 0;
            for (ee, m) in e.exponents.iter().zip(&index_mask) {
                if let Some(p) = m {
                    e_list[*p] = *ee;
                } else {
                    e_list_coeff[elc_index] = *ee;
                    elc_index += 1;
                }
            }

            if let Some(r) = hm.get_mut(e_list.as_slice()) {
                r.numerator
                    .append_monomial(e.coefficient.clone(), &e_list_coeff);
            } else {
                let mut r = RationalPolynomial::new(
                    &self.numerator.ring().clone(),
                    coefficient_vars.clone(),
                );
                r.numerator
                    .append_monomial(e.coefficient.clone(), &e_list_coeff);
                hm.insert(e_list.clone(), r);
            }
        }

        let v = Arc::new(variables.to_vec());
        let field = RationalPolynomialField::new(self.numerator.ring().clone());

        if !ignore_denominator {
            let denom = RationalPolynomial::from_num_den(
                self.denominator.one(),
                self.denominator.clone(),
                &self.denominator.ring(),
                false,
            );

            for coeff in hm.values_mut() {
                // divide by the denominator
                *coeff = coeff.mul(&denom);
            }
        }

        // the terms come from a hash map, so sort them once
        let mut coefficients = Vec::with_capacity(hm.len());
        let mut exponents = Vec::with_capacity(hm.len() * variables.len());
        for (exp, coeff) in hm {
            coefficients.push(coeff);
            exponents.extend(exp);
        }

        Ok(MultivariatePolynomial::from_coefficient_list(
            coefficients,
            exponents,
            v,
            &field,
        ))
    }

    // Convert from a univariate polynomial with rational polynomial coefficients to a rational polynomial.
    /// Flatten a univariate polynomial with rational-function coefficients into
    /// a single rational function. Its variable is merged with the coefficient
    /// variables as needed.
    pub fn from_univariate(
        mut f: UnivariatePolynomial<RationalPolynomialField<R, E>>,
    ) -> RationalPolynomial<R, E> {
        if f.is_zero() {
            return RationalPolynomial {
                numerator: MultivariatePolynomial::new_zero(&f.ring.ring),
                denominator: MultivariatePolynomial::new_one(&f.ring.ring),
            };
        }

        let pos = f.coefficients[0]
            .get_variables()
            .iter()
            .position(|x| x == f.variable.as_ref())
            .unwrap_or_else(|| {
                // append the variable to the map, such that the coefficients keep their order
                let mut vars = f.coefficients[0].get_variables().as_ref().clone();
                vars.push(f.variable.as_ref().clone());
                let mut r =
                    RationalPolynomial::new(f.coefficients[0].numerator.ring(), Arc::new(vars));
                for c in &mut f.coefficients {
                    c.unify_variables(&mut r);
                }

                f.coefficients[0]
                    .get_variables()
                    .iter()
                    .position(|x| x == f.variable.as_ref())
                    .unwrap()
            });

        let mut res =
            RationalPolynomial::new(&f.ring.ring, f.coefficients[0].get_variables().clone());

        let mut exp = vec![E::zero(); f.coefficients[0].get_variables().len()];
        exp[pos] = E::one();
        let v: RationalPolynomial<R, E> = res
            .numerator
            .monomial(res.numerator.ring().one(), exp)
            .into();

        for (p, c) in f.coefficients.into_iter().enumerate() {
            res = &res + &(&v.pow(p as u64) * &c);
        }

        res
    }
}

impl<R: Field, E: PositiveExponent> RationalPolynomial<R, E> {
    /// Evaluate the rational polynomial.
    pub fn evaluate(&self, x: &[R::Element]) -> R::Element {
        let num = self.numerator.replace_all(x);
        let den = self.denominator.replace_all(x);
        self.numerator.ring().div(&num, &den)
    }
}

impl<R: Ring, E: PositiveExponent> RationalPolynomial<R, E> {
    /// Evaluate the rational polynomial at the given point, mapping coefficients to the ring `U`.
    pub fn evaluate_with_coeff_map<U: Field, T: Fn(&R::Element) -> U::Element + Clone>(
        &self,
        map_coeff: T,
        point: &[U::Element],
        ring: &U,
    ) -> U::Element {
        let num_eval = self
            .numerator
            .evaluate_with_coeff_map(map_coeff.clone(), point, ring);
        let den_eval = self
            .denominator
            .evaluate_with_coeff_map(map_coeff, point, ring);
        ring.div(&num_eval, &den_eval)
    }
}

impl<R: Ring, E: PositiveExponent> Display for RationalPolynomial<R, E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        crate::printer::AlgebraicSource::fmt_display(self, f)
    }
}

impl<R: Ring, E: PositiveExponent> Display for RationalPolynomialField<R, E> {
    fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        Ok(())
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> Set
    for RationalPolynomialField<R, E>
{
    type Element = RationalPolynomial<R, E>;

    fn size(&self) -> Option<Integer> {
        None
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> RingOps<RationalPolynomial<R, E>>
    for RationalPolynomialField<R, E>
where
    RationalPolynomial<R, E>: FromNumeratorAndDenominator<R, R, E>,
{
    fn add(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        &a + &b
    }

    fn sub(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        // TODO: optimize
        self.add(a, self.neg(b))
    }

    fn mul(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        &a * &b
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
        self.add_assign(a, &(&b * &c));
    }

    fn sub_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        self.sub_assign(a, &(&b * &c));
    }

    fn neg(&self, a: Self::Element) -> Self::Element {
        a.neg()
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> RingOps<&RationalPolynomial<R, E>>
    for RationalPolynomialField<R, E>
where
    RationalPolynomial<R, E>: FromNumeratorAndDenominator<R, R, E>,
{
    fn add(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        a + b
    }

    fn sub(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        // TODO: optimize
        self.add(a, &self.neg(b))
    }

    fn mul(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        a * b
    }

    fn add_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        // TODO: optimize
        *a = self.add(&*a, b);
    }

    fn sub_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.sub(&*a, b);
    }

    fn mul_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.mul(&*a, b);
    }

    fn add_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        self.add_assign(a, &(b * c));
    }

    fn sub_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        self.sub_assign(a, &(b * c));
    }

    fn neg(&self, a: &Self::Element) -> Self::Element {
        a.clone().neg()
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E> + RootRing, E: PositiveExponent> RootRing
    for RationalPolynomialField<R, E>
where
    RationalPolynomial<R, E>: FromNumeratorAndDenominator<R, R, E>,
    MultivariatePolynomial<R, E>: Factorize,
{
    fn try_root(&self, a: &Self::Element, n: u64) -> Result<Self::Element, PowerError> {
        // In reduced form, the numerator and normalized denominator must
        // each be an nth power.
        Ok(RationalPolynomial::from_num_den(
            a.numerator.try_root(n)?,
            a.denominator.try_root(n)?,
            &self.ring,
            false,
        ))
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> Ring
    for RationalPolynomialField<R, E>
where
    RationalPolynomial<R, E>: FromNumeratorAndDenominator<R, R, E>,
{
    fn zero(&self) -> Self::Element {
        let num = MultivariatePolynomial::new_zero(&self.ring);
        RationalPolynomial {
            denominator: num.one(),
            numerator: num,
        }
    }

    const BATCHED_SUM: bool = true;

    /// Add the rational functions at once using [`RationalPolynomial::sum`].
    fn sum<I>(&self, elements: I) -> Self::Element
    where
        I: IntoIterator<Item = Self::Element>,
    {
        RationalPolynomial::sum(elements).unwrap_or_else(|| self.zero())
    }

    fn one(&self) -> Self::Element {
        let num = MultivariatePolynomial::new_zero(&self.ring).one();
        RationalPolynomial {
            numerator: num.clone(),
            denominator: num,
        }
    }

    fn nth(&self, n: Integer) -> Self::Element {
        let mut r = self.one();
        r.numerator = r.numerator.mul_coeff(self.ring.nth(n));
        r
    }

    fn pow(&self, b: &Self::Element, e: u64) -> Self::Element {
        b.pow(e)
    }

    fn is_zero(&self, a: &Self::Element) -> bool {
        a.numerator.is_zero()
    }

    fn is_one(&self, a: &Self::Element) -> bool {
        a.numerator.is_one() && a.denominator.is_one()
    }

    fn one_is_gcd_unit() -> bool {
        false
    }

    fn characteristic(&self) -> Integer {
        self.ring.characteristic()
    }

    fn try_inv(&self, a: &Self::Element) -> Option<Self::Element> {
        if a.is_zero() { None } else { Some(self.inv(a)) }
    }

    fn try_div(&self, a: &Self::Element, b: &Self::Element) -> Option<Self::Element> {
        if b.is_zero() {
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
    ) -> Result<bool, std::fmt::Error> {
        opts.write_in_mathml(self, element, state, f)
    }

    fn format<W: std::fmt::Write>(
        &self,
        element: &Self::Element,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<bool, Error> {
        crate::printer::AlgebraicSource::legacy_format(element, opts, state, f)
    }

    fn has_independent_elements(&self) -> bool {
        true
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> EuclideanDomain
    for RationalPolynomialField<R, E>
where
    RationalPolynomial<R, E>: FromNumeratorAndDenominator<R, R, E>,
{
    fn rem(&self, a: &Self::Element, _: &Self::Element) -> Self::Element {
        RationalPolynomial {
            numerator: a.numerator.zero(),
            denominator: a.numerator.one(),
        }
    }

    fn quot_rem(&self, a: &Self::Element, b: &Self::Element) -> (Self::Element, Self::Element) {
        (self.div(a, b), self.zero())
    }

    fn gcd(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        a.gcd(b)
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> Field
    for RationalPolynomialField<R, E>
where
    RationalPolynomial<R, E>: FromNumeratorAndDenominator<R, R, E>,
{
    fn div(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        a / b
    }

    fn div_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.div(a, b);
    }

    fn inv(&self, a: &Self::Element) -> Self::Element {
        a.clone().inv()
    }
}

/// Polynomial GCD support needed when `Q(parameters)` is itself used as the
/// coefficient field of a simple algebraic quotient.
///
/// The current implementation is intentionally limited to univariate
/// polynomials, which is the case used by primitive-element adjoining.
impl<R: EuclideanDomain + PolynomialGCD<PE>, PE: PositiveExponent, E: PositiveExponent>
    PolynomialGCD<E> for RationalPolynomialField<R, PE>
where
    RationalPolynomial<R, PE>: FromNumeratorAndDenominator<R, R, PE>,
{
    fn heuristic_gcd(
        _a: &MultivariatePolynomial<Self, E>,
        _b: &MultivariatePolynomial<Self, E>,
    ) -> Option<(
        MultivariatePolynomial<Self, E>,
        MultivariatePolynomial<Self, E>,
        MultivariatePolynomial<Self, E>,
    )> {
        None
    }

    fn gcd_multiple(
        polynomials: Vec<MultivariatePolynomial<Self, E>>,
    ) -> MultivariatePolynomial<Self, E> {
        MultivariatePolynomial::repeated_gcd(polynomials)
    }

    fn gcd(
        a: &MultivariatePolynomial<Self, E>,
        b: &MultivariatePolynomial<Self, E>,
        vars: &[usize],
        bounds: &mut [E],
    ) -> MultivariatePolynomial<Self, E> {
        let active_variables = vars
            .iter()
            .filter(|variable| {
                a.degree(**variable) != E::zero() || b.degree(**variable) != E::zero()
            })
            .copied()
            .collect::<Vec<_>>();
        assert!(
            active_variables.len() <= 1,
            "Multivariate polynomial GCDs over rational-function fields are not implemented"
        );

        let result = a.univariate_gcd(b);
        if let Some(variable) = active_variables.first() {
            bounds[*variable] = result.degree(*variable);
        }
        result
    }

    fn get_gcd_var_bounds(
        a: &MultivariatePolynomial<Self, E>,
        b: &MultivariatePolynomial<Self, E>,
        vars: &[usize],
    ) -> smallvec::SmallVec<[E; crate::poly::INLINED_EXPONENTS]> {
        let mut bounds = (0..a.nvars())
            .map(|_| E::zero())
            .collect::<smallvec::SmallVec<[E; crate::poly::INLINED_EXPONENTS]>>();
        for variable in vars {
            bounds[*variable] = a.degree(*variable).min(b.degree(*variable));
        }
        bounds
    }

    fn normalize(a: MultivariatePolynomial<Self, E>) -> MultivariatePolynomial<Self, E> {
        a.make_monic()
    }
}

impl<'a, R: EuclideanDomain + PolynomialGCD<E> + PolynomialGCD<E>, E: PositiveExponent>
    Add<&'a RationalPolynomial<R, E>> for &RationalPolynomial<R, E>
where
    RationalPolynomial<R, E>: FromNumeratorAndDenominator<R, R, E>,
{
    type Output = RationalPolynomial<R, E>;

    fn add(self, other: &'a RationalPolynomial<R, E>) -> Self::Output {
        if self.get_variables() != other.get_variables() {
            let mut a = self.clone();
            let mut b = other.clone();
            a.unify_variables(&mut b);
            return &a + &b;
        }

        if self.denominator == other.denominator {
            return RationalPolynomial::from_num_den(
                &self.numerator + &other.numerator,
                self.denominator.clone(),
                self.numerator.ring(),
                true,
            );
        }

        let (denom_gcd, a_denom_red, b_denom_red) =
            self.denominator.gcd_with_cofactors_cow(&other.denominator);

        let num1 = &self.numerator * &b_denom_red;
        let num2 = &other.numerator * &a_denom_red;
        let num = num1 + num2;

        // a common factor of the numerator and the denominator divides `denom_gcd`
        let (g, num, denom_gcd_red) = num.into_gcd_with_cofactors(denom_gcd);

        let den = if g.is_one() {
            // prefer small * large over medium * medium sized polynomials
            if self.denominator.nterms() > other.denominator.nterms()
                && self.denominator.nterms() > a_denom_red.nterms()
            {
                b_denom_red.as_ref() * &self.denominator
            } else {
                a_denom_red.as_ref() * &other.denominator
            }
        } else {
            // den / g = a_denom_red * b_denom_red * (denom_gcd / g); multiply the smallest first
            let mut factors = [a_denom_red.as_ref(), b_denom_red.as_ref(), &denom_gcd_red];
            factors.sort_by_key(|f| f.nterms());
            &(factors[0] * factors[1]) * factors[2]
        };

        RationalPolynomial {
            numerator: num,
            denominator: den,
        }
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> RationalPolynomial<R, E>
where
    RationalPolynomial<R, E>: FromNumeratorAndDenominator<R, R, E>,
{
    /// Add all rational functions at once. The numerators of summands with the
    /// same denominator are added at once with [`MultivariatePolynomial::sum`]
    /// and reduced with one gcd, and the
    /// sums for distinct denominators are added pairwise in a balanced tree,
    /// instead of adding every summand to a growing sum.
    /// The variable maps are unified as in [`Self::unify_variables_list`].
    /// Returns `None` if there are no summands.
    pub fn sum(terms: impl IntoIterator<Item = Self>) -> Option<Self> {
        let mut terms = terms.into_iter().collect::<Vec<_>>();
        if terms.len() <= 2 {
            let last = terms.pop()?;
            return Some(match terms.pop() {
                Some(first) => &first + &last,
                None => last,
            });
        }

        Self::unify_variables_list(&mut terms);

        // A zero would form a group of its own, with denominator one, which
        // unbalances the additions of the groups. The order of the other terms
        // is kept, as it determines the pairing of the additions.
        if let Some(i) = terms.iter().position(|t| t.numerator.is_zero()) {
            let zero = terms.remove(i);
            terms.retain(|t| !t.numerator.is_zero());
            if terms.len() <= 2 {
                let Some(last) = terms.pop() else {
                    return Some(zero);
                };
                return Some(match terms.pop() {
                    Some(first) => &first + &last,
                    None => last,
                });
            }
        }

        // Denominators are normalized, so equal denominators compare equal. They also
        // share one variable map now, so equal denominators have equal hashes.
        let state = thread_local_hash_state();
        let groups = group_by_hash(
            terms,
            |t| state.hash_one(&t.denominator),
            |a, b| a.denominator == b.denominator,
        );

        let mut sums = groups
            .into_iter()
            .map(|group| {
                let mut group = group.into_iter();
                let first = group.next().unwrap();
                if group.len() == 0 {
                    return first;
                }
                let denominator = first.denominator;
                let numerators = std::iter::once(first.numerator).chain(group.map(|t| t.numerator));
                let ring = denominator.ring().clone();
                let numerator = MultivariatePolynomial::sum(numerators).unwrap();
                RationalPolynomial::from_num_den(numerator, denominator, &ring, true)
            })
            .collect::<Vec<_>>();

        while sums.len() > 1 {
            let mut next = Vec::with_capacity(sums.len().div_ceil(2));
            let mut sums_iter = sums.into_iter();
            while let Some(a) = sums_iter.next() {
                next.push(match sums_iter.next() {
                    Some(b) => &a + &b,
                    None => a,
                });
            }
            sums = next;
        }
        sums.pop()
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> std::iter::Sum
    for RationalPolynomial<R, E>
where
    RationalPolynomial<R, E>: FromNumeratorAndDenominator<R, R, E>,
{
    /// Add the rational functions at once using [`RationalPolynomial::sum`].
    ///
    /// # Panics
    ///
    /// Panics if the iterator is empty, as the coefficient ring of the sum is unknown.
    /// Use [`Ring::sum`] of the rational polynomial field to obtain zero for an empty sum.
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        RationalPolynomial::sum(iter).expect("cannot add an empty iterator of rational polynomials")
    }
}

impl<'a, R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> std::iter::Sum<&'a Self>
    for RationalPolynomial<R, E>
where
    RationalPolynomial<R, E>: FromNumeratorAndDenominator<R, R, E>,
{
    /// Add the rational functions at once using [`RationalPolynomial::sum`].
    ///
    /// # Panics
    ///
    /// Panics if the iterator is empty, as the coefficient ring of the sum is unknown.
    /// Use [`Ring::sum`] of the rational polynomial field to obtain zero for an empty sum.
    fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.cloned().sum()
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> Sub for RationalPolynomial<R, E>
where
    RationalPolynomial<R, E>: FromNumeratorAndDenominator<R, R, E>,
{
    type Output = Self;

    fn sub(self, other: Self) -> Self::Output {
        self.add(&other.neg())
    }
}

impl<'a, R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent>
    Sub<&'a RationalPolynomial<R, E>> for &RationalPolynomial<R, E>
where
    RationalPolynomial<R, E>: FromNumeratorAndDenominator<R, R, E>,
{
    type Output = RationalPolynomial<R, E>;

    fn sub(self, other: &'a RationalPolynomial<R, E>) -> Self::Output {
        self.add(&other.clone().neg())
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> Neg for RationalPolynomial<R, E> {
    type Output = Self;
    fn neg(self) -> Self::Output {
        RationalPolynomial {
            numerator: self.numerator.neg(),
            denominator: self.denominator,
        }
    }
}

impl<'a, R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent>
    Mul<&'a RationalPolynomial<R, E>> for &RationalPolynomial<R, E>
where
    RationalPolynomial<R, E>: FromNumeratorAndDenominator<R, R, E>,
{
    type Output = RationalPolynomial<R, E>;

    fn mul(self, other: &'a RationalPolynomial<R, E>) -> Self::Output {
        if self.get_variables() != other.get_variables() {
            let mut a = self.clone();
            let mut b = other.clone();
            a.unify_variables(&mut b);
            return &a * &b;
        }

        // the cofactors borrow the inputs when the gcds are one
        let (_, num1, den2) = self.numerator.gcd_with_cofactors_cow(&other.denominator);
        let (_, den1, num2) = self.denominator.gcd_with_cofactors_cow(&other.numerator);

        RationalPolynomial {
            numerator: num1.as_ref() * num2.as_ref(),
            denominator: den1.as_ref() * den2.as_ref(),
        }
    }
}

impl<'a, R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent>
    Div<&'a RationalPolynomial<R, E>> for &RationalPolynomial<R, E>
where
    RationalPolynomial<R, E>: FromNumeratorAndDenominator<R, R, E>,
{
    type Output = RationalPolynomial<R, E>;

    fn div(self, other: &'a RationalPolynomial<R, E>) -> Self::Output {
        // TODO: optimize
        self * &other.clone().inv()
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> RationalPolynomial<R, E>
where
    RationalPolynomial<R, E>: FromNumeratorAndDenominator<R, R, E>,
{
    /// Compute the derivative of the rational polynomial in `var`.
    pub fn derivative(&self, var: usize) -> Self {
        if self.numerator.degree(var) == E::zero() && self.denominator.degree(var) == E::zero() {
            return RationalPolynomial {
                numerator: self.numerator.zero(),
                denominator: self.denominator.one(),
            };
        }

        let dn = self.numerator.derivative(var);
        let a = RationalPolynomial::from_num_den(
            dn,
            self.denominator.clone(),
            self.numerator.ring(),
            true, // derivative may expose scalar content
        );
        if self.denominator.degree(var) == E::zero() {
            // A parameter-only denominator contributes no quotient-rule
            // term. Keep the normalization above: differentiation can
            // expose scalar or polynomial factors in the numerator.
            return a;
        }

        let dd = self.denominator.derivative(var);
        let b = RationalPolynomial::from_num_den(
            &self.numerator * &dd,
            &self.denominator * &self.denominator,
            self.numerator.ring(),
            true,
        );

        &a - &b
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> Derivable
    for RationalPolynomialField<R, E>
where
    RationalPolynomial<R, E>: FromNumeratorAndDenominator<R, R, E>,
{
    type Variable = PolyVariable;

    fn derivative(
        &self,
        p: &RationalPolynomial<R, E>,
        x: &PolyVariable,
    ) -> RationalPolynomial<R, E> {
        if let Some(pos) = p.get_variables().iter().position(|v| v == x) {
            p.derivative(pos)
        } else {
            self.zero()
        }
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> RationalPolynomial<R, E>
where
    RationalPolynomial<R, E>: FromNumeratorAndDenominator<R, R, E>,
    MultivariatePolynomial<R, E>: Factorize,
{
    /// Compute the partial fraction decomposition of the rational polynomial in `var`.
    pub fn apart(&self, var: usize) -> Vec<Self> {
        self.apart_factored_denominators(var)
            .into_iter()
            .map(|(numerator, denominator, exponent)| {
                &numerator / &denominator.pow(exponent as u64)
            })
            .collect()
    }

    /// Compute the partial fraction decomposition of the rational polynomial in `var`,
    /// returning tuples `(numerator, denominator, exponent)` representing terms of the form
    /// `numerator / denominator^exponent`.
    ///
    /// The denominator in every proper fraction is one of the irreducible factors found while
    /// decomposing the original denominator. It is not expanded to its indicated power or
    /// recovered by factoring the resulting rational polynomial again.
    pub fn apart_factored_denominators(&self, var: usize) -> Vec<(Self, Self, usize)> {
        if self.denominator.degree(var) == E::zero() {
            return vec![(self.clone(), self.numerator.one().into(), 1)];
        }

        let rat_field = RationalPolynomialField::from_poly(&self.numerator);
        let n = self
            .numerator
            .to_univariate(var)
            .map_coeff(|c| c.clone().into(), rat_field.clone());

        let mut hs = vec![];

        let rem = if self.numerator.degree(var) >= self.denominator.degree(var) {
            let d = self
                .denominator
                .to_univariate(var)
                .map_coeff(|c| c.clone().into(), rat_field.clone());
            let (q, r) = n.quot_rem(&d);
            if !q.is_zero() {
                hs.push((Self::from_univariate(q), self.numerator.one().into(), 1));
            }
            r
        } else {
            n
        };

        let mut fs = self
            .denominator
            .factor()
            .into_iter()
            .map(|(x, p)| (x.to_univariate(var), p))
            .collect::<Vec<_>>();

        let mut constant = fs[0].0.one();
        fs.retain(|x| {
            if x.0.is_constant() {
                constant = &constant * &x.0.pow(x.1);
                false
            } else {
                true
            }
        });

        let constant =
            Self::from_univariate(constant.map_coeff(|c| c.clone().into(), rat_field.clone()))
                .inv();

        assert!(!fs.is_empty());

        let mut expanded = fs
            .iter()
            .map(|(f, p)| f.pow(*p).map_coeff(|c| c.clone().into(), rat_field.clone()))
            .collect::<Vec<_>>();

        // perform partial fractioning
        let deltas = if expanded.len() > 1 {
            UnivariatePolynomial::diophantine(&mut expanded, &rem)
        } else {
            vec![rem]
        };

        let fs = fs
            .into_iter()
            .map(|(x, e)| (x.map_coeff(|c| c.clone().into(), rat_field.clone()), e))
            .collect::<Vec<_>>();

        for (d, (p, p_pow)) in deltas.into_iter().zip(fs) {
            let exp = d.p_adic_expansion(&p);
            let p_rat = Self::from_univariate(p);
            for (pow, d_exp) in exp.into_iter().enumerate() {
                if d_exp.is_zero() {
                    continue;
                }
                hs.push((
                    &Self::from_univariate(d_exp) * &constant,
                    p_rat.clone(),
                    p_pow - pow,
                ));
            }
        }

        hs
    }
}

impl<R: EuclideanDomain + UpgradeToField + PolynomialGCD<E>, E: PositiveExponent>
    RationalPolynomial<R, E>
where
    RationalPolynomial<R, E>: FromNumeratorAndDenominator<R, R, E>,
    RationalPolynomial<R, E>: FromNumeratorAndDenominator<<R as UpgradeToField>::Upgraded, R, E>,
    <R as UpgradeToField>::Upgraded: Echelonize,
    MultivariatePolynomial<R, E>: Factorize,
{
    /// Compute the multivariate partial fraction decomposition.
    /// Based on [MultivariateApart](https://arxiv.org/abs/2101.08283v1) by Heller and von Manteuffel.
    pub fn apart_multivariate(&self) -> Vec<Self> {
        self.apart_multivariate_with_factors(self.denominator.factor())
            .into_iter()
            .map(|part| {
                Self::from_num_den(
                    part.numerator,
                    part.denominator,
                    self.numerator.ring(),
                    false,
                )
            })
            .collect()
    }
}

impl<R: EuclideanDomain + UpgradeToField + PolynomialGCD<E>, E: PositiveExponent>
    RationalPolynomial<R, E>
where
    <R as UpgradeToField>::Upgraded: Echelonize,
{
    /// Compute the multivariate partial fraction decomposition using a known
    /// factorization of the denominator.
    pub(crate) fn apart_multivariate_with_factors(
        &self,
        mut fs: Vec<(MultivariatePolynomial<R, E>, usize)>,
    ) -> Vec<RationalPolynomial<<R as UpgradeToField>::Upgraded, E>> {
        // sort by number of variables
        // TODO: block sort
        fs.sort_by_key(|(f, _)| {
            std::cmp::Reverse((0..f.nvars()).filter(|v| f.contains(*v)).count())
        });

        let mut vars = (0..fs.len())
            .map(PolyVariable::Temporary)
            .collect::<Vec<_>>();
        for v in self.numerator.get_vars_ref() {
            vars.push(v.clone());
        }

        let mut r = self.numerator.rearrange_with_growth(&vars).unwrap();
        let mut exp = vec![E::zero(); vars.len()];
        let mut system = Vec::with_capacity(fs.len());
        for (var, (f, p)) in fs.iter().enumerate() {
            exp[var] = E::from_u32(*p as u32);
            r = r.mul_exp(&exp);

            exp[var] = E::one();
            let f = f
                .rearrange_with_growth(&vars)
                .unwrap()
                .mul_exp(&exp)
                .add_constant(f.ring().neg(&f.ring().one()));

            system.push(f.reorder::<GrevLexOrder>().map_coeff(
                |c| f.ring().upgrade_element(c.clone()),
                f.ring().clone().upgrade(),
            ));
            exp[var] = E::zero();
        }

        // Preserve an exact decomposition when the upgraded field is Q.
        let g = GroebnerBasisOptions::new().modular(false).compute(&system);
        let res = r
            .map_coeff(
                |c| r.ring().upgrade_element(c.clone()),
                r.ring().clone().upgrade(),
            )
            .reorder::<GrevLexOrder>()
            .reduce(g.system())
            .reorder::<LexOrder>();

        let fc = fs
            .iter()
            .map(|(f, _)| {
                f.map_coeff(
                    |c| r.ring().upgrade_element(c.clone()),
                    r.ring().clone().upgrade(),
                )
            })
            .collect::<Vec<_>>();

        let mut parts = vec![];
        let mut exp = vec![E::zero(); self.numerator.nvars()];
        for term in &res {
            let mut num = self
                .numerator
                .map_coeff(
                    |c| r.ring().upgrade_element(c.clone()),
                    r.ring().clone().upgrade(),
                )
                .constant(term.coefficient.clone());
            let mut den = num.one();
            for (i, v) in term.exponents.iter().enumerate() {
                if *v != E::zero() {
                    if i < fc.len() {
                        if *v == E::one() {
                            den = den * &fc[i];
                        } else {
                            den = den * &fc[i].pow(v.to_u32() as usize);
                        }
                    } else {
                        exp[i - fc.len()] = *v;
                        num = num.mul_exp(&exp);
                        exp[i - fc.len()] = E::zero();
                    }
                }
            }
            parts.push(RationalPolynomial {
                numerator: num,
                denominator: den,
            });
        }

        parts
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> RationalPolynomial<R, E>
where
    RationalPolynomial<R, E>: FromNumeratorAndDenominator<R, R, E>,
    MultivariatePolynomial<R, E>: Factorize,
{
    /// Integrate the rational function in `var`.
    ///
    /// The returned [`RationalIntegral`] stores rational terms separately from logarithmic terms.
    /// The antiderivative is the sum of all rational parts and all logarithmic parts. A logarithmic
    /// term with coefficient `r` and argument `a` represents `sum_(r(z) = 0) z*log(a(var, z))` if
    /// `r` depends on the temporary root-sum variable `z`; otherwise it represents `r*log(a)`.
    pub fn integrate(&self, var: usize) -> RationalIntegral<R, E> {
        let rat_field = RationalPolynomialField::from_poly(&self.numerator);
        let n = self
            .numerator
            .to_univariate(var)
            .map_coeff(|c| c.clone().into(), rat_field.clone());

        let d = self
            .denominator
            .to_univariate(var)
            .map_coeff(|c| c.clone().into(), rat_field.clone());

        if d.is_constant() {
            let r = &Self::from_univariate(n.integrate()) / &Self::from_univariate(d);
            return RationalIntegral {
                rational_parts: vec![r],
                logarithmic_parts: vec![],
            };
        }

        let (q, r) = n.quot_rem(&d);

        let mut v = if q.is_zero() {
            vec![]
        } else {
            let n_conv = q.map_coeff(|c| c.clone(), rat_field.clone());
            vec![Self::from_univariate(n_conv.integrate())]
        };

        // partial fraction the denominator
        let mut fs = self
            .denominator
            .square_free_factorization()
            .into_iter()
            .map(|(x, p)| (x.to_univariate(var), p))
            .collect::<Vec<_>>();

        let mut constant = fs[0].0.one();
        fs.retain(|x| {
            if x.0.is_constant() {
                constant = &constant * &x.0.pow(x.1);
                false
            } else {
                true
            }
        });

        let mut constant =
            Self::from_univariate(constant.map_coeff(|c| c.clone().into(), rat_field.clone()))
                .inv();

        assert!(!fs.is_empty());

        let mut expanded = fs
            .iter()
            .map(|(f, p)| f.pow(*p).map_coeff(|c| c.clone().into(), rat_field.clone()))
            .collect::<Vec<_>>();

        let rem = r.map_coeff(|c| c.clone(), rat_field.clone());

        // perform partial fractioning
        let deltas = if expanded.len() > 1 {
            UnivariatePolynomial::diophantine(&mut expanded, &rem)
        } else {
            vec![rem]
        };

        let fs = fs
            .into_iter()
            .map(|(x, e)| (x.map_coeff(|c| c.clone().into(), rat_field.clone()), e))
            .collect::<Vec<_>>();

        let mut hs = vec![];
        for (d, (p, p_pow)) in deltas.into_iter().zip(&fs) {
            let p_diff = p.derivative();
            let (_, s, t) = p.extended_gcd(&p_diff);

            let p_full = Self::from_univariate(p.clone());

            let mut d_exp = d.p_adic_expansion(p);

            // grow to the same level as the pow
            if d_exp.len() < *p_pow {
                d_exp.resize(*p_pow, d.zero());
            }

            // highest degree in 1/p last
            d_exp.reverse();

            // perform Hermite reduction
            for i in (1..d_exp.len()).rev() {
                let dd = d_exp[i].clone();
                let s_cor = s.clone() * &dd;
                let t_cor = t.clone() * &dd;

                d_exp[i - 1] = d_exp[i - 1].clone()
                    + s_cor
                    + t_cor.derivative().div_coeff(&(t_cor.ring.nth(i.into())));

                let t_full = Self::from_univariate(t_cor);

                let r = -(&t_full / &(&rat_field.nth(i.into()) * &p_full.pow(i as u64)));
                if !r.is_zero() {
                    v.push(&r * &constant);
                }
            }

            // keep the logarithmic numerator together with its denominator, since
            // a factor without a logarithmic part has no entry
            if !d_exp[0].is_zero() {
                hs.push((d_exp.swap_remove(0), p.clone()));
            }
        }

        // create new temporary variable, appended to the variable map such that
        // unification with `t` does not change the position of `var`
        let x_var = self.numerator.get_vars_ref()[var].clone();
        let mut t_vars = self.numerator.get_vars_ref().to_vec();
        t_vars.push(PolyVariable::Temporary(0));
        let mut t_exp = vec![E::zero(); t_vars.len()];
        t_exp[t_vars.len() - 1] = E::one();
        let mut t = MultivariatePolynomial::new(self.numerator.ring(), None, Arc::new(t_vars))
            .monomial(self.numerator.ring().one(), t_exp)
            .into();

        let mut w = vec![];

        for (mut h, mut p) in hs {
            for c in &mut p.coefficients {
                c.unify_variables(&mut t);
            }
            for c in &mut h.coefficients {
                c.unify_variables(&mut t);
            }

            constant.unify_variables(&mut t);

            let coeff_vars = p.coefficients[0].get_variables();
            let var = coeff_vars.iter().position(|v| *v == x_var).unwrap();
            let new_var = coeff_vars
                .iter()
                .position(|v| *v == PolyVariable::Temporary(0))
                .unwrap();

            let b = h.clone() - p.derivative().mul_coeff(&t);

            // TODO: use resultant_brown instead?
            let r = p.resultant_euclidean(&b);

            // drop the denominator as it is constant in x
            let mut sqf = r.numerator.square_free_factorization();
            sqf.retain(|(x, _)| x.degree(new_var) > E::zero());

            let factors: Vec<(Vec<_>, _, _)> = sqf
                .into_iter()
                .map(|(s, p)| (s.factor().into_iter().map(|x| x.0).collect(), s, p))
                .collect();

            // TODO: if there is only one factor, we know there will be no merging and we can give the result
            // in terms of a root sum of the original denominator instead of the more complicated one
            // this requires returning 3 terms: the root to solve for, the residue and the log content

            // perform monic euclidean algorithm and collect the remainders of the powers that appear in the factorized resultant
            // TODO: this may be wrong, see
            // A Note on Subresultants and the Lazard/Rioboo/Trager Formula in Rational Function Integration
            let mut prs = vec![];
            prs.push(p.clone().make_monic());
            prs.push(b.clone().make_monic());
            while !prs.last().unwrap().is_zero() {
                let r = prs[prs.len() - 2].rem(&prs[prs.len() - 1]);
                if r.lcoeff().is_zero() {
                    break;
                }
                prs.push(r.make_monic());
            }

            // the square-free factorization may contain several entries with the same
            // multiplicity, for example when it splits off content, and the roots of
            // each of them contribute
            for (r, (xs, sqf, _)) in prs.iter().flat_map(|r| {
                factors
                    .iter()
                    .filter(move |(_, _, pp)| r.degree() == *pp)
                    .map(move |f| (r, f))
            }) {
                // write the polynomial as a polynomial in x and t only with rational polynomial
                // coefficients in all other variables
                // since we will make the polynomial monic, the denominator drops out
                let ll = RationalPolynomial::from_univariate(r.clone())
                    .numerator
                    .to_multivariate_polynomial_list(&[var, new_var], true);

                let mut bivar_poly = MultivariatePolynomial::new(
                    &p.ring,
                    Some(ll.len()),
                    p.coefficients[0].get_variables().clone(),
                );
                for (e, p) in ll {
                    bivar_poly.append_monomial(p.into(), &e);
                }

                // convert defining polynomial to a univariate polynomial in t with rational polynomial coefficients
                let def_uni = sqf
                    .to_univariate(new_var)
                    .map_coeff(|c| c.clone().into(), p.ring.clone());

                // write the polynomial in x and t as a polynomial in x with rational polynomial coefficients in t and
                // all other variables and solve a diophantine equation
                let lcoeff = bivar_poly.to_univariate(var).lcoeff();
                let aa = lcoeff.to_univariate_from_univariate(new_var);
                let (_, s, _) = aa.extended_gcd(&def_uni);

                // convert the s to a multivariate polynomial and multiply with the bivariate polynomial
                // and mod with the defining polynomial
                // this is equivalent to making the bivariate polynomial monic in Q[t][x]
                // TODO: write conversion routine
                let mut ss = bivar_poly.zero();
                let mut exp = vec![E::zero(); bivar_poly.nvars()];
                for (e, p) in s.coefficients.into_iter().enumerate() {
                    exp[new_var] = E::from_u32(e as u32);
                    ss.append_monomial(p, &exp);
                }

                let bivar_poly_scaled = bivar_poly * &ss;

                let mut def_biv = lcoeff.zero();
                for (e, p) in def_uni.coefficients.into_iter().enumerate() {
                    exp[new_var] = E::from_u32(e as u32);
                    def_biv.append_monomial(p, &exp);
                }

                let monic = bivar_poly_scaled.rem(&def_biv);

                // convert the result to a multivariate rational polynomial
                let mut res = p.ring.zero();
                for t in &monic {
                    let mut exp = vec![E::zero(); p.lcoeff().numerator.nvars()];
                    exp.copy_from_slice(t.exponents);
                    let mm = p.coefficients[0]
                        .numerator
                        .monomial(self.numerator.ring().one(), exp);
                    res = &res + &(t.coefficient * &mm.into());
                }

                for ff in xs {
                    // solve linear equation
                    if ff.degree(new_var) == E::one() {
                        let a = ff.to_univariate(new_var);
                        let sol = RationalPolynomial::from_num_den(
                            -a.coefficients[0].clone(),
                            a.coefficients[1].clone(),
                            &a.coefficients[0].ring(),
                            true,
                        );

                        // a zero residue does not contribute
                        if sol.is_zero() {
                            continue;
                        }

                        let eval = monic.replace(new_var, &sol);

                        let mut res = p.ring.zero();
                        for t in &eval {
                            let mut exp = vec![E::zero(); p.lcoeff().numerator.nvars()];
                            exp.copy_from_slice(t.exponents);
                            let mm = p.coefficients[0]
                                .numerator
                                .monomial(self.numerator.ring().one(), exp);
                            res = &res + &(t.coefficient * &mm.into());
                        }

                        w.push(LogarithmicIntegralTerm {
                            coefficient: &sol * &constant,
                            argument: res,
                        });
                    } else {
                        w.push(LogarithmicIntegralTerm {
                            coefficient: &RationalPolynomial::from(ff.clone()) * &constant,
                            argument: res.clone(),
                        });
                    }
                }
            }
        }

        RationalIntegral {
            rational_parts: v,
            logarithmic_parts: w,
        }
    }
}

#[cfg(test)]
mod test {
    use std::sync::Arc;

    use crate::{
        atom::AtomCore,
        domains::{
            InternalOrdering, Ring, SelfRing,
            finite_field::{ToFiniteField, Zp},
            integer::{Integer, Z},
            rational::Q,
            rational_polynomial::RationalPolynomial,
        },
        parse,
        poly::factor::Factorize,
        symbol,
    };

    use super::{FromNumeratorAndDenominator, RationalPolynomialField};

    #[test]
    fn rational_polynomial_roots() {
        use crate::domains::{
            PowerError, RootRing,
            factorized_rational_polynomial::{
                FactorizedRationalPolynomial, FactorizedRationalPolynomialField,
            },
        };

        fn check<R: RootRing>(field: R, f: R::Element) {
            let cube = field.pow(&f, 3);
            assert_eq!(field.try_pow(&cube, (1, 3)), Ok(f.clone()));
            assert_eq!(field.try_root(&f, 2), Err(PowerError::NoRoot));
        }

        let expr = parse!("-2*(x+1)^2/(3*(x-1)*(x+2)^2)");
        let f: RationalPolynomial<Z> = expr.to_rational_polynomial(&Q, &Z, None);
        check(RationalPolynomialField::new(Z), f);
        let g: FactorizedRationalPolynomial<Z> =
            expr.to_factorized_rational_polynomial(&Q, &Z, None);
        check(
            FactorizedRationalPolynomialField::new_from_poly(&g.numerator),
            g,
        );

        // Neither -1 nor -x^2 is a square modulo 7, but their product is.
        let minus_square: FactorizedRationalPolynomial<Z> =
            parse!("-x^2").to_factorized_rational_polynomial(&Q, &Z, None);
        let square = -minus_square.to_finite_field(&Zp::new(7));
        let field = FactorizedRationalPolynomialField::new_from_poly(&square.numerator);
        let root = field.try_root(&square, 2).unwrap();
        assert_eq!(
            field.pow(&root, 2).numerator,
            parse!("x^2").to_polynomial(&Zp::new(7), None)
        );
    }

    #[test]
    fn sparse_partial_fractions_preserve_maps_and_skip_zero_terms() {
        let variables = Arc::new(vec![symbol!("x").into(), symbol!("unused").into()]);
        let input: RationalPolynomial<_, u16> = parse!("1+1/(x+1)^3+1/(x+1)+1/(x+2)")
            .to_rational_polynomial(&Q, &Z, Some(variables.clone()));
        let terms = input.apart_factored_denominators(0);
        assert_eq!(terms.len(), 4);
        let mut sum: RationalPolynomial<_, u16> = input.numerator.zero().into();
        for (num, den, power) in terms {
            assert!(!num.is_zero());
            for term in [&num, &den] {
                assert!(variables.iter().all(|v| term.get_variables().contains(v)));
            }
            sum = &sum + &(&num / &den.pow(power as u64));
        }
        let mut expected = input;
        sum.unify_variables(&mut expected);
        assert_eq!(sum, expected);
    }

    #[test]
    fn integer_content_is_removed_from_disjoint_variables() {
        let variables = Arc::new(vec![
            crate::poly::PolyVariable::Symbol(symbol!("content_x")),
            crate::poly::PolyVariable::Symbol(symbol!("content_y")),
        ]);
        let numerator = parse!("21+63*content_x^2+21*content_x^20")
            .to_polynomial::<_, u16>(&Z, Some(variables.clone()));
        let denominator =
            parse!("21+21*content_y").to_polynomial::<_, u16>(&Z, Some(variables.clone()));

        assert_eq!(
            numerator.gcd(&denominator),
            numerator.constant(Integer::from(21))
        );

        let normalized = RationalPolynomial::from_num_den(numerator, denominator, &Z, true);
        let expected: RationalPolynomial<_> = parse!(
            "(1+3*content_x^2+content_x^20)/(1+content_y)"
        )
        .to_rational_polynomial(&Z, &Z, Some(variables));

        assert_eq!(normalized, expected);
    }

    #[test]
    fn eval_map() {
        let a = parse!(" (x^2 + 19) / (x + 44) ").to_rational_polynomial::<_, _, u8>(&Z, &Z, None);
        let f = Zp::new(17);
        let res = a.evaluate_with_coeff_map(|c| c.to_finite_field(&f), &[f.nth(3.into())], &f);
        assert_eq!(res, f.nth(10.into()));
    }

    #[test]
    fn field() {
        let field = RationalPolynomialField::<_, u8>::new(Z);
        let one = field.one();
        let t = format!("{}", field.printer(&one));
        assert_eq!(t, "1");
    }

    #[test]
    fn gcd_unifies_numerator_and_denominator_variables() {
        let field = RationalPolynomialField::<_, u8>::new(Z);
        let one = field.one();
        let parameter: RationalPolynomial<_, u8> =
            parse!("a/b").to_rational_polynomial(&Q, &Z, None);

        let gcd = one.gcd(&parameter);

        assert_eq!(gcd.numerator.variables(), gcd.denominator.variables());
        assert!((&gcd * &gcd.clone().inv()).is_one());
    }

    /// Check that the derivative of the integral in the first variable is the input,
    /// for integrals without root sums.
    fn assert_integral_derivative(input: &str, vars: &[&str]) {
        let vars = Arc::new(vars.iter().map(|v| symbol!(v).into()).collect::<Vec<_>>());
        let p: RationalPolynomial<_, u8> =
            parse!(input).to_rational_polynomial(&Q, &Z, Some(vars.clone()));
        let integral = p.integrate(0);
        assert!(!integral.logarithmic_parts.is_empty());

        let n_rational = integral.rational_parts.len();
        let mut parts = vec![p];
        parts.extend(integral.rational_parts);
        for l in integral.logarithmic_parts {
            parts.push(l.coefficient);
            parts.push(l.argument);
        }
        RationalPolynomial::unify_variables_list(&mut parts);

        let mut derivative: RationalPolynomial<_, u8> = parts[0].numerator.zero().into();
        for r in &parts[1..=n_rational] {
            derivative = &derivative + &r.derivative(0);
        }
        for l in parts[n_rational + 1..].chunks(2) {
            derivative = &derivative + &(&(&l[0] * &l[1].derivative(0)) / &l[1]);
        }
        assert_eq!(derivative, parts[0], "wrong integral of {input}");
    }

    #[test]
    fn integrate_factor_without_logarithmic_part() {
        // the logarithmic part of 1/(x+1)^2 is zero, so it has no entry for x+1
        assert_integral_derivative("1/(x+1)^2+1/(x+2)", &["x"]);
        assert_integral_derivative("1/(x+1)^2+1/(x+2)+1/(x+3)^3", &["x"]);
        assert_integral_derivative("1/(x+1)+1/(x+2)^2", &["x"]);

        let p: RationalPolynomial<_, u8> =
            parse!("1/(x+1)^2+1/(x+2)").to_rational_polynomial(&Q, &Z, None);
        let integral = p.integrate(0);
        assert_eq!(integral.logarithmic_parts.len(), 1);
        let l = &integral.logarithmic_parts[0];
        assert!(l.coefficient.is_one());
        assert_eq!(
            l.argument.numerator.to_string(),
            parse!("x+2")
                .to_polynomial::<_, u8>(&Z, l.argument.numerator.get_vars().clone())
                .to_string()
        );
    }

    #[test]
    fn integrate_residues_with_same_multiplicity() {
        // the resultant (t-1)*(t-y) has a square-free factorization with two entries
        // of multiplicity 1
        assert_integral_derivative("((1+y)*x+1-y)/(x^2-1)", &["x", "y"]);
        assert_integral_derivative("1/(x-1)+y/(x-2)+y^2/(x-3)", &["x", "y"]);
        // a zero residue
        assert_integral_derivative("-1/(x-1)^2-1/(x+1)^2+1/(x+1)", &["x"]);
        assert_integral_derivative("1/(x^2-y^2)", &["x", "y"]);
    }

    #[test]
    fn hermite_reduction() {
        let p: RationalPolynomial<_, _> =
            parse!("1/(v1 + 1)^5").to_rational_polynomial::<_, _, u8>(&Q, &Z, None);

        let integral = p.integrate(0);
        let r = integral.rational_parts;
        let l = integral.logarithmic_parts;

        assert_eq!(
            r,
            vec![
                parse!("-1/(4+16*v1+24*v1^2+16*v1^3+4*v1^4)").to_rational_polynomial::<_, _, u8>(
                    &Q,
                    &Z,
                    r[0].get_variables().clone()
                )
            ]
        );
        assert_eq!(l, vec![]);
    }

    #[test]
    fn constant() {
        let p: RationalPolynomial<_, _> = parse!("(v1^4+v2+v1*v2+2*v1)/(v2 + 1)")
            .to_rational_polynomial::<_, _, u8>(
                &Q,
                &Z,
                Some(Arc::new(vec![symbol!("v1").into(), symbol!("v2").into()])),
            );

        let integral = p.integrate(0);
        let r = integral.rational_parts;
        let l = integral.logarithmic_parts;
        assert_eq!(
            r,
            vec![
                parse!("(10*v1*v2+10*v1^2+5*v1^2*v2+2*v1^5)/(10+10*v2)")
                    .to_rational_polynomial::<_, _, u8>(&Q, &Z, r[0].get_variables().clone())
            ]
        );
        assert_eq!(l, vec![]);
    }

    #[test]
    fn mixed_denominator() {
        let p: RationalPolynomial<_, _> = parse!("(v1^4+v2+v1*v2+2*v1)/(v1)/(v2 + 1)")
            .to_rational_polynomial::<_, _, u8>(
                &Q,
                &Z,
                Some(Arc::new(vec![symbol!("v1").into(), symbol!("v2").into()])),
            );

        let integral = p.integrate(0);
        let r = integral.rational_parts;
        let l = integral
            .logarithmic_parts
            .into_iter()
            .map(|x| (x.coefficient, x.argument))
            .collect::<Vec<_>>();

        let v = l[0].0.get_variables().clone();

        assert_eq!(
            r,
            vec![
                parse!("(8*v1+4*v1*v2+v1^4)/(4+4*v2)").to_rational_polynomial::<_, _, u8>(
                    &Q,
                    &Z,
                    r[0].get_variables().clone()
                )
            ]
        );
        assert_eq!(
            l,
            vec![(
                parse!("v2/(1+v2)").to_rational_polynomial::<_, _, u8>(&Q, &Z, v.clone()),
                parse!("v1").to_rational_polynomial::<_, _, u8>(&Q, &Z, v.clone()),
            ),]
        );
    }

    #[test]
    fn three_factors() {
        let p: RationalPolynomial<_, _> =
            parse!("(36v1^2+1167v1+3549/2)/(v1^3+23/30v1^2-2/15v1-2/15)")
                .to_rational_polynomial::<_, _, u8>(&Q, &Z, None);

        let integral = p.integrate(0);
        let r = integral.rational_parts;
        let mut l = integral
            .logarithmic_parts
            .into_iter()
            .map(|x| (x.coefficient, x.argument))
            .collect::<Vec<_>>();
        l.sort_by(|a, b| a.0.internal_cmp(&b.0).then(a.1.internal_cmp(&b.1)));

        let v = l[0].0.get_variables().clone();

        assert!(r.is_empty());
        assert_eq!(
            l,
            vec![
                (
                    parse!("-8000").to_rational_polynomial::<_, _, u8>(&Q, &Z, v.clone()),
                    parse!("(1+2*v1)/2").to_rational_polynomial::<_, _, u8>(&Q, &Z, v.clone()),
                ),
                (
                    parse!("37451/16").to_rational_polynomial::<_, _, u8>(&Q, &Z, v.clone()),
                    parse!("(-2+5*v1)/5").to_rational_polynomial::<_, _, u8>(&Q, &Z, v.clone()),
                ),
                (
                    parse!("91125/16").to_rational_polynomial::<_, _, u8>(&Q, &Z, v.clone()),
                    parse!("(2+3*v1)/3").to_rational_polynomial::<_, _, u8>(&Q, &Z, v.clone()),
                ),
            ]
        );
    }

    #[test]
    fn multiple_residues() {
        let p: RationalPolynomial<_, _> = parse!(
            "(7v1^13+10v1^8+4v1^7-7v1^6-4v1^3-4v1^2+3v1+3)/(v1^14-2v1^8-2v1^7-2v1^4-4v1^3-v1^2+2v1+1)"
        )
        .to_rational_polynomial::<_, _, u8>(&Q, &Z, None);

        let integral = p.integrate(0);
        let r = integral.rational_parts;
        let mut l = integral
            .logarithmic_parts
            .into_iter()
            .map(|x| (x.coefficient, x.argument))
            .collect::<Vec<_>>();
        let new_var = symbol!("v2");

        // root sum in the answer, rename the temporary variable
        // TODO: add rename function
        let mut v = l[0].0.get_variables().as_ref().clone();
        *v.last_mut().unwrap() = new_var.into();
        let new_map = Arc::new(v);

        l[0].0.numerator.set_variables(new_map.clone());
        l[0].0.denominator.set_variables(new_map.clone());
        l[0].1.numerator.set_variables(new_map.clone());
        l[0].1.denominator.set_variables(new_map.clone());

        assert!(r.is_empty());
        assert_eq!(
            l,
            vec![(
                parse!("-1-4*v2+4*v2^2").to_rational_polynomial::<_, _, u8>(
                    &Q,
                    &Z,
                    new_map.clone()
                ),
                parse!("-1-2*v1*v2+v1^2-2*v1^2*v2+v1^7").to_rational_polynomial::<_, _, u8>(
                    &Q,
                    &Z,
                    new_map.clone()
                ),
            )]
        );
    }

    #[test]
    fn multi_factor() {
        let p: RationalPolynomial<_, _> =
            parse!("1/(v1^3+v1)").to_rational_polynomial::<_, _, u8>(&Q, &Z, None);

        let integral = p.integrate(0);
        let r = integral.rational_parts;
        let mut l = integral
            .logarithmic_parts
            .into_iter()
            .map(|x| (x.coefficient, x.argument))
            .collect::<Vec<_>>();
        l.sort_by(|a, b| a.0.internal_cmp(&b.0).then(a.1.internal_cmp(&b.1)));

        let v = l[0].0.get_variables().clone();

        assert!(r.is_empty());
        assert_eq!(
            l,
            vec![
                (
                    parse!("-1/2").to_rational_polynomial::<_, _, u8>(&Q, &Z, v.clone()),
                    parse!("1+v1^2").to_rational_polynomial::<_, _, u8>(&Q, &Z, v.clone()),
                ),
                (
                    parse!("1").to_rational_polynomial::<_, _, u8>(&Q, &Z, v.clone()),
                    parse!("v1").to_rational_polynomial::<_, _, u8>(&Q, &Z, v.clone()),
                )
            ]
        );
    }

    #[test]
    fn multiple_variables() {
        let p: RationalPolynomial<_, _> = parse!("(v1^4+v2+v1*v2+2*v1)/((v1-v2)(v1-2)(v1-4))")
            .to_rational_polynomial::<_, _, u8>(&Q, &Z, None);

        let integral = p.integrate(0);
        let r = integral.rational_parts;
        let mut l = integral
            .logarithmic_parts
            .into_iter()
            .map(|x| (x.coefficient, x.argument))
            .collect::<Vec<_>>();
        l.sort_by(|a, b| a.0.internal_cmp(&b.0).then(a.1.internal_cmp(&b.1)));

        let v = l[0].0.get_variables().clone();

        assert_eq!(
            r,
            vec![
                parse!("(12*v1+2*v1*v2+v1^2)/2").to_rational_polynomial::<_, _, u8>(
                    &Q,
                    &Z,
                    r[0].get_variables().clone()
                )
            ]
        );
        assert_eq!(
            l,
            vec![
                (
                    parse!("(-264-5*v2)/(-8+2*v2)").to_rational_polynomial::<_, _, u8>(
                        &Q,
                        &Z,
                        v.clone()
                    ),
                    parse!("-4+v1").to_rational_polynomial::<_, _, u8>(&Q, &Z, v.clone()),
                ),
                (
                    parse!("(20+3*v2)/(-4+2*v2)").to_rational_polynomial::<_, _, u8>(
                        &Q,
                        &Z,
                        v.clone()
                    ),
                    parse!("-2+v1").to_rational_polynomial::<_, _, u8>(&Q, &Z, v.clone()),
                ),
                (
                    parse!("(3*v2+v2^2+v2^4)/(8-6*v2+v2^2)").to_rational_polynomial::<_, _, u8>(
                        &Q,
                        &Z,
                        v.clone()
                    ),
                    parse!("-v2+v1").to_rational_polynomial::<_, _, u8>(&Q, &Z, v.clone()),
                )
            ]
        );
    }

    #[test]
    fn apart_preserves_factored_denominators() {
        let p: RationalPolynomial<_, _> =
            parse!("(v1^7+v1^3*v2+2*v1+3)/(6*(v1+1)^3*(v1^2+v2+1)^2)")
                .to_rational_polynomial::<_, _, u8>(&Q, &Z, None);

        let terms = p.apart_factored_denominators(0);
        let mut reconstructed: RationalPolynomial<_, _> = p.numerator.zero().into();
        for (numerator, denominator, exponent) in &terms {
            reconstructed = &reconstructed + &(numerator / &denominator.pow(*exponent as u64));
        }

        assert_eq!(reconstructed, p);

        let denominator_factors = p
            .denominator
            .factor()
            .into_iter()
            .filter(|(factor, _)| !factor.is_constant())
            .collect::<Vec<_>>();

        for (_, denominator, exponent) in terms {
            if denominator.is_one() {
                continue;
            }

            let (_, multiplicity) = denominator_factors
                .iter()
                .find(|(factor, _)| denominator.numerator == *factor)
                .expect("partial-fraction denominator should be an original factor");
            assert!(exponent <= *multiplicity);
            assert!(denominator.denominator.is_one());
        }
    }

    #[test]
    fn sum_groups_repeated_denominators_like_addition() {
        let term = |s: String| -> RationalPolynomial<_, u16> {
            parse!(s.as_str()).to_rational_polynomial(&Q, &Z, None)
        };

        // 50 distinct denominators, each at six non-consecutive positions
        let mut terms = (0..300)
            .map(|i| term(format!("{}/(x+{})", i % 7 + 1, i % 50)))
            .collect::<Vec<_>>();
        // a group that sums to zero, a group whose numerators add up to its denominator,
        // and constant denominators
        terms.extend(
            [
                "x/(x+60)",
                "1/(x+60)",
                "-x/(x+60)",
                "-1/(x+60)",
                "x/(x+61)",
                "61/(x+61)",
                "x/3",
                "x/6",
                "1/3",
            ]
            .map(|s| term(s.to_string())),
        );

        let folded = terms[1..]
            .iter()
            .fold(terms[0].clone(), |sum, term| &sum + term);
        assert_eq!(RationalPolynomial::sum(terms).unwrap(), folded);
    }

    /// With `BATCHED_SUM`, two or more products are added with one call of
    /// `sum`; the result agrees with separate multiplications and additions.
    #[test]
    fn products_are_added_many() {
        use crate::domains::RingOps;

        let vars =
            std::sync::Arc::new(vec![crate::symbol!("x").into(), crate::symbol!("y").into()]);
        let p = |s: &str| -> RationalPolynomial<_, u16> {
            parse!(s).to_rational_polynomial(&Z, &Z, Some(vars.clone()))
        };
        let (a, b, c, d) = (
            p("x/(y+1)"),
            p("(x-y)/(x+2)"),
            p("y^2/(y+1)"),
            p("1/(x*y-3)"),
        );
        let acc0 = p("7*x/(x+2)");
        let field = RationalPolynomialField::<_, u16>::new(Z);
        let expected = field.sub(
            &field.add(&field.add(&acc0, &field.mul(&a, &b)), &field.mul(&c, &d)),
            &field.mul(&a, &c),
        );

        let mut acc = acc0.clone();
        field.add_mul_assign_many(&mut acc, [(&a, &b), (&c, &d)]);
        field.sub_mul_assign_many(&mut acc, [(&a, &c)]);
        assert_eq!(acc, expected);

        let mut acc = acc0.clone();
        field.add_mul_assign_many(&mut acc, [(&a, &b), (&c, &d)]);
        field.sub_mul_assign_many(&mut acc, [(&a, &c), (&d, &d)]);
        field.add_mul_assign(&mut acc, &d, &d);
        assert_eq!(acc, expected);

        let mut acc = acc0.clone();
        field.add_mul_assign_many(&mut acc, std::iter::empty::<(&_, &_)>());
        assert_eq!(acc, acc0);

        assert_eq!(
            crate::arith!(field, &a * &b .+ &c * &d .+ -(&a * &c) .+ acc0.clone()),
            expected
        );
        assert_eq!(
            crate::arith!(&field, &(&a + &b) * &c - &d * &2),
            field.sub(&field.mul(&field.add(&a, &b), &c), &field.add(&d, &d))
        );
    }
}
