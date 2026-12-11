//! Rational polynomial field with factorized denominator.

mod apart;

#[cfg(test)]
mod constructor_tests;

use std::{
    borrow::Cow,
    cmp::Ordering,
    fmt::{Display, Error},
    marker::PhantomData,
    ops::{Add, Div, Mul, Neg, Sub},
    sync::Arc,
};

use crate::{
    domains::{RingOps, Set, algebraic::AlgebraicExtension},
    poly::{
        PolyVariable, PositiveExponent, factor::Factorize, gcd::PolynomialGCD,
        polynomial::MultivariatePolynomial,
    },
    printer::{PrintOptions, PrintState},
    utils::{group_by_hash, thread_local_hash_state},
};

use super::{
    EuclideanDomain, Field, InternalOrdering, Ring, SelfRing,
    finite_field::{FiniteField, FiniteFieldCore, FiniteFieldWorkspace, ToFiniteField},
    integer::{Integer, IntegerRing, Z},
    rational::RationalField,
};

/// A rational polynomial field with a factorized denominator.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct FactorizedRationalPolynomialField<R: Ring, E: PositiveExponent = u16> {
    ring: R,
    var_map: Arc<Vec<PolyVariable>>,
    _phantom_exp: PhantomData<E>,
}

impl<R: Ring, E: PositiveExponent> FactorizedRationalPolynomialField<R, E> {
    /// Create a rational-function field with the given coefficient ring and
    /// ordered polynomial variables.
    pub fn new(
        coeff_ring: R,
        var_map: Arc<Vec<PolyVariable>>,
    ) -> FactorizedRationalPolynomialField<R, E> {
        FactorizedRationalPolynomialField {
            ring: coeff_ring,
            var_map,
            _phantom_exp: PhantomData,
        }
    }

    /// Create a field using the coefficient ring and variables of `poly`.
    pub fn new_from_poly(
        poly: &MultivariatePolynomial<R, E>,
    ) -> FactorizedRationalPolynomialField<R, E> {
        FactorizedRationalPolynomialField {
            ring: poly.ring().clone(),
            var_map: poly.variables().clone(),
            _phantom_exp: PhantomData,
        }
    }
}

/// Construct rational functions from a numerator and denominator factors,
/// converting coefficients from `R` to `OR` as supported by the implementation.
pub trait FromNumeratorAndFactorizedDenominator<R: Ring, OR: Ring, E: PositiveExponent> {
    /// Construct a rational polynomial from a numerator and a factorized denominator.
    /// An empty denominator means a denominator of 1.
    fn from_num_den(
        num: MultivariatePolynomial<R, E>,
        dens: Vec<(MultivariatePolynomial<R, E>, usize)>,
        field: &OR,
        do_factor: bool,
    ) -> FactorizedRationalPolynomial<OR, E>;
}

/// A rational polynomial with a factorized denominator.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct FactorizedRationalPolynomial<R: Ring, E: PositiveExponent = u16> {
    /// The polynomial part of the numerator, multiplied by [`Self::numer_coeff`].
    pub numerator: MultivariatePolynomial<R, E>,
    /// The scalar numerator factor.
    pub numer_coeff: R::Element,
    /// The nonzero scalar denominator factor.
    pub denom_coeff: R::Element,
    /// Nonconstant denominator factors paired with their positive multiplicities.
    /// Their product, multiplied by [`Self::denom_coeff`], forms the denominator.
    pub denominators: Vec<(MultivariatePolynomial<R, E>, usize)>, // TODO: sort factors?
}

impl<R: Ring, E: PositiveExponent> InternalOrdering for FactorizedRationalPolynomial<R, E> {
    /// An ordering of rational polynomials that has no intuitive meaning.
    fn internal_cmp(&self, _other: &Self) -> Ordering {
        todo!()
    }
}

impl<R: Ring, E: PositiveExponent> FactorizedRationalPolynomial<R, E> {
    /// Create the zero rational function over `field` with the given variable order.
    pub fn new(field: &R, var_map: Arc<Vec<PolyVariable>>) -> FactorizedRationalPolynomial<R, E> {
        let num = MultivariatePolynomial::new(field, None, var_map);

        FactorizedRationalPolynomial {
            numerator: num,
            numer_coeff: field.zero(),
            denom_coeff: field.one(),
            denominators: vec![],
        }
    }

    /// Borrow the ordered variables of the polynomial representation.
    pub fn get_variables(&self) -> &[PolyVariable] {
        self.numerator.get_vars_ref()
    }

    /// Return whether the numerator is constant and no polynomial denominator
    /// factors remain.
    pub fn is_constant(&self) -> bool {
        self.numerator.is_constant() && self.denominators.is_empty()
    }

    /// Convert the coefficient from the current field to a finite field.
    pub fn to_finite_field<UField: FiniteFieldWorkspace>(
        &self,
        field: &FiniteField<UField>,
    ) -> FactorizedRationalPolynomial<FiniteField<UField>, E>
    where
        R::Element: ToFiniteField<UField>,
        FiniteField<UField>: FiniteFieldCore<UField>,
        <FiniteField<UField> as Set>::Element: Copy,
    {
        let constant = field.div(
            &self.numer_coeff.to_finite_field(field),
            &self.denom_coeff.to_finite_field(field),
        );

        // check the gcd, since the rational polynomial may simplify
        FactorizedRationalPolynomial::from_num_den(
            self.numerator
                .map_coeff(|c| c.to_finite_field(field), field.clone())
                .mul_coeff(constant),
            self.denominators
                .iter()
                .map(|(f, p)| (f.map_coeff(|c| c.to_finite_field(field), field.clone()), *p))
                .collect(),
            field,
            true,
        )
    }

    /// Return whether the numerator polynomial is zero.
    pub fn is_zero(&self) -> bool {
        self.numerator.is_zero()
    }

    /// Return whether all stored numerator and denominator factors represent one.
    pub fn is_one(&self) -> bool {
        self.numerator.is_one()
            && self.denominators.is_empty()
            && self.numerator.ring().is_one(&self.numer_coeff)
            && self.numerator.ring().is_one(&self.denom_coeff)
    }
}

impl<R: Ring, E: PositiveExponent> SelfRing for FactorizedRationalPolynomial<R, E> {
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
    ) -> Result<bool, Error> {
        let ring = &self.numerator.ring();
        let has_numer_coeff = !ring.is_one(&self.numer_coeff);
        let has_denom_coeff = !ring.is_one(&self.denom_coeff);

        if opts.explicit_rational_polynomial {
            if state.in_sum {
                f.write_char('+')?;
            }

            if !ring.is_zero(&self.numer_coeff) && has_numer_coeff {
                f.write_char('[')?;
                self.numerator
                    .ring()
                    .format(&self.numer_coeff, opts, PrintState::new(), f)?;
                f.write_str("]*")?;
            }

            if self.denominators.is_empty() && !has_denom_coeff {
                if self.numerator.is_zero() {
                    if state.in_sum {
                        f.write_str("+0")?;
                    } else {
                        f.write_char('0')?;
                    }
                } else {
                    f.write_char('[')?;
                    self.numerator.format(opts, PrintState::new(), f)?;
                    f.write_str("]")?;
                }
            } else {
                f.write_char('[')?;
                self.numerator.format(opts, PrintState::new(), f)?;

                if has_denom_coeff {
                    f.write_char(',')?;
                    self.numerator
                        .ring()
                        .format(&self.denom_coeff, opts, PrintState::new(), f)?;
                    f.write_str(",1")?;
                }

                for (d, p) in &self.denominators {
                    f.write_char(',')?;
                    d.format(opts, PrintState::new(), f)?;
                    f.write_fmt(format_args!(",{p}"))?;
                }

                f.write_char(']')?;
            }

            return Ok(false);
        }

        if ring.is_zero(&self.numer_coeff) {
            if state.in_sum {
                f.write_str("+0")?;
            } else {
                f.write_char('0')?;
            }

            return Ok(false);
        }

        if self.denominators.is_empty() && !has_denom_coeff {
            let write_par =
                has_numer_coeff && !self.numerator.is_one() && (state.in_exp || state.in_exp_base);
            if write_par {
                if state.in_sum {
                    state.in_sum = false;
                    f.write_char('+')?;
                }

                f.write_char('(')?;
                state.in_exp = false;
                state.in_exp_base = false;
            }

            if has_numer_coeff {
                state.in_product |= !self.numerator.is_one();
                self.numerator
                    .ring()
                    .format(&self.numer_coeff, opts, state, f)?;
                state.in_sum = false;

                if self.numerator.is_one() {
                    return Ok(false);
                }
                f.write_char(opts.multiplication_operator)?;
            }

            if write_par {
                self.numerator.format(opts, state, f)?;
                f.write_char(')')?;
                return Ok(false);
            } else {
                return self.numerator.format(opts, state, f);
            }
        }

        state.suppress_one = false;

        let write_par = state.in_exp || state.in_exp_base;
        if write_par {
            if state.in_sum {
                state.in_sum = false;
                f.write_char('+')?;
            }

            f.write_char('(')?;
            state.in_exp = false;
            state.in_exp_base = false;
        }

        if opts.mode.is_latex() {
            if has_numer_coeff {
                state.suppress_one = true;
                state.in_product = true;
                self.numerator
                    .ring()
                    .format(&self.numer_coeff, opts, state, f)?;
                state.suppress_one = false;
            }

            f.write_str("\\frac{")?;
            self.numerator.format(opts, PrintState::new(), f)?;
            f.write_str("}{")?;

            if has_denom_coeff {
                self.numerator.ring().format(
                    &self.denom_coeff,
                    opts,
                    state.step(false, !self.denominators.is_empty(), false, false),
                    f,
                )?;
            }

            for (d, p) in &self.denominators {
                d.format(opts, state.step(false, true, false, *p != 1), f)?;

                if *p != 1 {
                    f.write_fmt(format_args!("^{p}"))?;
                }
            }

            f.write_char('}')?;

            if write_par {
                f.write_char(')')?;
            }

            return Ok(false);
        }

        state.in_product = true;
        if has_numer_coeff || self.numerator.is_one() {
            self.numerator
                .ring()
                .format(&self.numer_coeff, opts, state, f)?;
            state.in_sum = false;

            if !self.numerator.is_one() {
                f.write_char(opts.multiplication_operator)?;
            }
        }

        if !self.numerator.is_one() {
            self.numerator.format(opts, state, f)?;
        }

        f.write_char('/')?;

        if self.denominators.is_empty() {
            return self.numerator.ring().format(
                &self.denom_coeff,
                opts,
                state.step(false, true, false, false),
                f,
            );
        }

        state.in_product = has_denom_coeff || self.denominators.len() > 1;

        if state.in_product {
            f.write_char('(')?;
        }

        if has_denom_coeff {
            self.numerator.ring().format(
                &self.denom_coeff,
                opts,
                state.step(false, true, false, false),
                f,
            )?;
        }

        for (i, (d, p)) in self.denominators.iter().enumerate() {
            if has_denom_coeff || i > 0 {
                f.write_char(opts.multiplication_operator)?;
            }

            d.format(opts, state.step(false, true, false, *p != 1), f)?;

            if *p != 1 {
                f.write_fmt(format_args!(
                    "{}{}",
                    if opts.double_star_for_exponentiation {
                        "**"
                    } else {
                        "^"
                    },
                    p
                ))?;
            }
        }

        if state.in_product {
            f.write_char(')')?;
        }

        if write_par {
            f.write_char(')')?;
        }

        Ok(false)
    }
}

/// Validate and cancel powered bases without expanding the denominator.
fn prepare_denominators<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent>(
    num: &mut MultivariatePolynomial<R, E>,
    dens: &mut Vec<(MultivariatePolynomial<R, E>, usize)>,
    do_factor: bool,
) where
    MultivariatePolynomial<R, E>: Factorize,
{
    dens.retain(|(_, power)| *power != 0);
    for (d, _) in dens.iter() {
        assert!(!d.is_zero(), "Zero denominator");
    }
    let mut polys = vec![&mut *num];
    polys.extend(dens.iter_mut().map(|(d, _)| d));
    MultivariatePolynomial::unify_variables_mut(&mut polys);
    if num.is_zero() {
        dens.clear();
        return;
    }
    if !do_factor {
        return;
    }
    let mut remaining = Vec::new();
    for (d, power) in std::mem::take(dens) {
        for (base, multiplicity) in d.factor() {
            let mut power = power
                .checked_mul(multiplicity)
                .expect("denominator factor exponent overflow");
            while power != 0 {
                let (gcd, num_red, rest) = num.gcd_with_cofactors_cow(&base);
                if gcd.is_one() {
                    break;
                }
                let (num_red, rest) = (num_red.into_owned(), rest.into_owned());
                *num = num_red;
                if !rest.is_one() {
                    remaining.push((rest, 1));
                }
                power -= 1;
            }
            if power != 0 && !base.is_one() {
                remaining.push((base, power));
            }
        }
    }
    *dens = remaining;
}

fn merge_denominators<R: Ring, E: PositiveExponent>(
    dens: &mut Vec<(MultivariatePolynomial<R, E>, usize)>,
) {
    let mut merged: Vec<(MultivariatePolynomial<R, E>, usize)> = Vec::new();
    for (base, power) in std::mem::take(dens) {
        if let Some((_, existing_power)) = merged.iter_mut().find(|(d, _)| *d == base) {
            *existing_power = existing_power
                .checked_add(power)
                .expect("denominator factor exponent overflow");
        } else {
            merged.push((base, power));
        }
    }
    *dens = merged;
}

impl<E: PositiveExponent> FromNumeratorAndFactorizedDenominator<RationalField, IntegerRing, E>
    for FactorizedRationalPolynomial<IntegerRing, E>
{
    fn from_num_den(
        num: MultivariatePolynomial<RationalField, E>,
        dens: Vec<(MultivariatePolynomial<RationalField, E>, usize)>,
        field: &IntegerRing,
        do_factor: bool,
    ) -> FactorizedRationalPolynomial<IntegerRing, E> {
        // Clear each polynomial's coefficient denominators independently. A
        // denominator base's scale contributes once for every power of it.
        let num_scale = num.content().denominator();
        let mut num_int = num.map_coeff(|c| c.numerator() * (&num_scale / c.denominator()), Z);
        let mut dens_int = Vec::new();
        for (d, p) in dens {
            if p == 0 {
                continue;
            }
            assert!(!d.is_zero(), "Zero denominator");
            let scale = d.content().denominator();
            num_int = num_int.mul_coeff(scale.pow(p as u64));
            dens_int.push((
                d.map_coeff(|c| c.numerator() * (&scale / c.denominator()), Z),
                p,
            ));
        }
        if !num_scale.is_one() {
            dens_int.push((num_int.constant(num_scale), 1));
        }

        <FactorizedRationalPolynomial<IntegerRing, E> as FromNumeratorAndFactorizedDenominator<
            IntegerRing,
            IntegerRing,
            E,
        >>::from_num_den(num_int, dens_int, field, do_factor)
    }
}

impl<E: PositiveExponent> FromNumeratorAndFactorizedDenominator<IntegerRing, IntegerRing, E>
    for FactorizedRationalPolynomial<IntegerRing, E>
{
    fn from_num_den(
        mut num: MultivariatePolynomial<IntegerRing, E>,
        mut dens: Vec<(MultivariatePolynomial<IntegerRing, E>, usize)>,
        _field: &IntegerRing,
        do_factor: bool,
    ) -> Self {
        prepare_denominators(&mut num, &mut dens, do_factor);

        let mut num_const = num.ring().one();
        let mut den_const = num.ring().one();

        if num.is_zero() {
            return Self::new(num.ring(), num.variables().clone());
        }

        if dens.is_empty() {
            let g = num.content();
            if !g.is_one() {
                num = num.div_coeff(&g);
                num_const = g;
            }

            if num.lcoeff().is_negative() {
                num_const = num_const.neg();
                num = -num;
            }

            return FactorizedRationalPolynomial {
                numerator: num,
                numer_coeff: num_const,
                denom_coeff: den_const,
                denominators: dens,
            };
        }

        dens.retain(|f| {
            if f.0.is_constant() {
                den_const = &den_const * &f.0.lcoeff().pow(f.1 as u64);
                false
            } else {
                true
            }
        });

        if den_const.is_negative() {
            num_const = num_const.neg();
            den_const = den_const.neg();
        }

        // normalize denominator to have positive leading coefficient
        for (d, power) in &mut dens {
            if d.lcoeff().is_negative() {
                if *power % 2 != 0 {
                    num_const = num_const.neg();
                }
                *d = -d.clone(); // TODO: prevent clone
            }
        }
        merge_denominators(&mut dens);

        // TODO: add flag for this?
        let g = num.content();
        if !g.is_one() {
            num = num.div_coeff(&g);
            num_const = &num_const * &g;
        }

        // normalize numerator to have positive leading coefficient
        if num.lcoeff().is_negative() {
            num_const = num_const.neg();
            num = -num;
        }

        FactorizedRationalPolynomial {
            numerator: num,
            numer_coeff: num_const,
            denom_coeff: den_const,
            denominators: dens,
        }
    }
}

impl<UField: FiniteFieldWorkspace, E: PositiveExponent>
    FromNumeratorAndFactorizedDenominator<FiniteField<UField>, FiniteField<UField>, E>
    for FactorizedRationalPolynomial<FiniteField<UField>, E>
where
    FiniteField<UField>: FiniteFieldCore<UField>,
    <FiniteField<UField> as Set>::Element: Copy,
{
    fn from_num_den(
        mut num: MultivariatePolynomial<FiniteField<UField>, E>,
        mut dens: Vec<(MultivariatePolynomial<FiniteField<UField>, E>, usize)>,
        field: &FiniteField<UField>,
        do_factor: bool,
    ) -> Self {
        prepare_denominators(&mut num, &mut dens, do_factor);

        if num.is_zero() {
            return Self::new(num.ring(), num.variables().clone());
        }

        let mut constant = num.ring().one();

        if dens.is_empty() {
            return FactorizedRationalPolynomial {
                numerator: num,
                numer_coeff: constant,
                denom_coeff: constant,
                denominators: dens,
            };
        }

        dens.retain(|f| {
            if f.0.is_constant() {
                field.mul_assign(&mut constant, &field.pow(&f.0.coefficients[0], f.1 as u64));
                false
            } else {
                true
            }
        });

        num = num.mul_coeff(field.inv(&constant));
        constant = field.one();

        // normalize denominator to have leading coefficient of one
        for (d, power) in &mut dens {
            if !field.is_one(&d.lcoeff()) {
                let c = field.inv(&d.lcoeff());
                num = num.mul_coeff(field.pow(&c, *power as u64));
                *d = d.clone().mul_coeff(c); // TODO: prevent clone
            }
        }
        merge_denominators(&mut dens);

        FactorizedRationalPolynomial {
            numerator: num,
            numer_coeff: constant,
            denom_coeff: constant,
            denominators: dens,
        }
    }
}

impl<F: Field, E: PositiveExponent>
    FromNumeratorAndFactorizedDenominator<AlgebraicExtension<F>, AlgebraicExtension<F>, E>
    for FactorizedRationalPolynomial<AlgebraicExtension<F>, E>
where
    AlgebraicExtension<F>: Field + PolynomialGCD<E>,
    MultivariatePolynomial<AlgebraicExtension<F>, E>: Factorize,
{
    fn from_num_den(
        mut num: MultivariatePolynomial<AlgebraicExtension<F>, E>,
        mut dens: Vec<(MultivariatePolynomial<AlgebraicExtension<F>, E>, usize)>,
        field: &AlgebraicExtension<F>,
        do_factor: bool,
    ) -> FactorizedRationalPolynomial<AlgebraicExtension<F>, E> {
        prepare_denominators(&mut num, &mut dens, do_factor);

        if num.is_zero() {
            return Self::new(num.ring(), num.variables().clone());
        }

        let mut constant = num.ring().one();

        if dens.is_empty() {
            return FactorizedRationalPolynomial {
                numerator: num,
                numer_coeff: constant.clone(),
                denom_coeff: constant.clone(),
                denominators: dens,
            };
        }

        dens.retain(|f| {
            if f.0.is_constant() {
                field.mul_assign(&mut constant, &field.pow(&f.0.coefficients[0], f.1 as u64));
                false
            } else {
                true
            }
        });

        num = num.mul_coeff(field.inv(&constant));
        constant = field.one();

        // normalize denominator to have leading coefficient of one
        for (d, power) in &mut dens {
            if !field.is_one(&d.lcoeff()) {
                let c = field.inv(&d.lcoeff());
                num = num.mul_coeff(field.pow(&c, *power as u64));
                *d = d.clone().mul_coeff(c); // TODO: prevent clone
            }
        }
        merge_denominators(&mut dens);

        FactorizedRationalPolynomial {
            numerator: num,
            numer_coeff: constant.clone(),
            denom_coeff: constant,
            denominators: dens,
        }
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> FactorizedRationalPolynomial<R, E>
where
    Self: FromNumeratorAndFactorizedDenominator<R, R, E>,
    MultivariatePolynomial<R, E>: Factorize,
{
    /// Invert a factored rational polynomial. This is an expensive operation, as it requires
    /// factoring the numerator.
    #[inline]
    pub fn inv(self) -> Self {
        if self.numerator.is_zero() {
            panic!("Cannot invert 0");
        }

        let mut num = self.numerator.constant(self.denom_coeff);
        for (d, p) in self.denominators {
            num = num * &d.pow(p);
        }

        let mut dens = self.numerator.factor();
        dens.push((self.numerator.constant(self.numer_coeff), 1));

        let field = self.numerator.ring().clone();
        Self::from_num_den(num, dens, &field, false)
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> FactorizedRationalPolynomial<R, E>
where
    Self: FromNumeratorAndFactorizedDenominator<R, R, E>,
{
    /// Unify the variable maps of both rational functions, such that the numerators
    /// and all denominator factors share the same variable map.
    /// See [`MultivariatePolynomial::unify_variables`] for which variable map is chosen.
    ///
    /// If the variables of a rational function are permuted, its normalization,
    /// which depends on the leading coefficients, is restored.
    pub fn unify_variables(&mut self, other: &mut Self) {
        if self.numerator.variables() == other.numerator.variables() {
            return;
        }

        let old_self_vars = self.numerator.variables().clone();
        let old_other_vars = other.numerator.variables().clone();

        self.numerator.unify_variables(&mut other.numerator);

        for d in self.denominators.iter_mut().chain(&mut other.denominators) {
            d.0.unify_variables(&mut self.numerator);
        }

        debug_assert!(
            self.numerator.variables() == other.numerator.variables()
                && self
                    .denominators
                    .iter()
                    .chain(&other.denominators)
                    .all(|d| d.0.variables() == self.numerator.variables())
        );

        let new_vars = self.numerator.variables().clone();
        for (p, old_vars) in [(self, old_self_vars), (other, old_other_vars)] {
            if !Self::preserves_term_order(&old_vars, &new_vars) {
                p.renormalize();
            }
        }
    }

    /// Sort the variable map by [`PolyVariable`]'s ordering.
    pub(crate) fn sort_variables(&mut self) {
        if let Some(vars) =
            MultivariatePolynomial::<R, E>::sorted_variable_map(self.numerator.variables())
        {
            self.numerator.embed_in_variable_map(&vars);
            for (d, _) in &mut self.denominators {
                d.embed_in_variable_map(&vars);
            }
            self.renormalize();
        }
    }

    /// Unify the variable maps of all rational functions in the slice, such that
    /// all numerators and denominator factors share the same variable map.
    /// See [`MultivariatePolynomial::unify_variables_list`] for which variable
    /// map is chosen. Normalizations that depend on the variable order are restored.
    pub fn unify_variables_list(polys: &mut [Self]) {
        let Some(vars) = MultivariatePolynomial::<R, E>::unified_variable_map(
            polys.iter().map(|p| p.numerator.variables()),
        ) else {
            return;
        };

        for p in polys {
            if p.numerator.variables() == &vars {
                continue;
            }
            let old_vars = p.numerator.variables().clone();
            p.numerator.embed_in_variable_map(&vars);
            for (d, _) in &mut p.denominators {
                d.embed_in_variable_map(&vars);
            }
            if !Self::preserves_term_order(&old_vars, &vars) {
                p.renormalize();
            }
        }
    }

    /// Add all rational functions at once, instead of adding every summand to a
    /// growing sum. The numerators of summands with the same denominator factors are
    /// added at once and cancelled against those factors once, and the sums for
    /// distinct denominator factors are added pairwise in a balanced tree.
    /// The variable maps are unified as in [`Self::unify_variables_list`].
    /// Returns `None` if there are no summands.
    pub fn sum(terms: impl IntoIterator<Item = Self>) -> Option<Self> {
        let mut terms = terms.into_iter().collect::<Vec<_>>();
        // keep one zero if all terms are zero, so that only an empty sum gives `None`
        if terms.iter().all(|t| t.is_zero()) {
            return terms.pop();
        }
        terms.retain(|t| !t.is_zero());
        if terms.len() <= 2 {
            let last = terms.pop()?;
            return Some(match terms.pop() {
                Some(first) => &first + &last,
                None => last,
            });
        }

        Self::unify_variables_list(&mut terms);

        // The variable maps are unified now, so equal denominators have equal hashes.
        let state = thread_local_hash_state();
        let groups = group_by_hash(
            terms,
            |t| state.hash_one(&t.denominators),
            |a, b| a.denominators == b.denominators,
        );

        // Adding the group sums in a balanced tree cancels common factors early,
        // instead of expanding every numerator over the denominators of all groups.
        let mut sums = groups
            .into_iter()
            .map(Self::sum_with_equal_denominators)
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

    /// Add rational functions that have the same denominator factors; `terms` must be
    /// non-empty. The scalar denominator becomes the least common multiple of the scalar
    /// denominators, the numerators are added at once, and the result is normalized
    /// like a sum with `+`.
    fn sum_with_equal_denominators(mut terms: Vec<Self>) -> Self {
        if terms.len() == 1 {
            return terms.pop().unwrap();
        }

        let ring = terms[0].numerator.ring().clone();
        let mut denominators = std::mem::take(&mut terms[0].denominators);
        let mut denom_coeff = terms[0].denom_coeff.clone();
        for t in &terms[1..] {
            if t.denom_coeff != denom_coeff {
                let g = ring.gcd(&denom_coeff, &t.denom_coeff);
                ring.mul_assign(&mut denom_coeff, &ring.quot_rem(&t.denom_coeff, &g).0);
            }
        }
        let numerators = terms.into_iter().map(|t| {
            let mut c = t.numer_coeff;
            if t.denom_coeff != denom_coeff {
                ring.mul_assign(&mut c, &ring.quot_rem(&denom_coeff, &t.denom_coeff).0);
            }
            t.numerator.mul_coeff(c)
        });
        let mut numerator = MultivariatePolynomial::sum(numerators).unwrap();

        if numerator.is_zero() {
            return FactorizedRationalPolynomial {
                numerator,
                numer_coeff: ring.zero(),
                denom_coeff: ring.one(),
                denominators: vec![],
            };
        }

        for (d, p) in &mut denominators {
            while *p > 0 {
                if let Some(q) = numerator.try_div(d) {
                    numerator = q;
                    *p -= 1;
                } else {
                    break;
                }
            }
        }
        denominators.retain(|(_, p)| *p > 0);

        // normalize the numerator and cancel the scalar factors
        let mut r = FactorizedRationalPolynomial::from_num_den(numerator, vec![], &ring, false);
        let g = ring.gcd(&r.numer_coeff, &denom_coeff);
        if !ring.is_one(&g) {
            r.numer_coeff = ring.quot_rem(&r.numer_coeff, &g).0;
            denom_coeff = ring.quot_rem(&denom_coeff, &g).0;
        }
        r.denom_coeff = denom_coeff;
        r.denominators = denominators;
        r
    }

    /// Check if rewriting a polynomial in the variables `old` into the variables `new`,
    /// which contain all variables of `old`, keeps the variables in the same relative order.
    /// If so, the term order and therefore the leading coefficients are unchanged.
    fn preserves_term_order(old: &[PolyVariable], new: &[PolyVariable]) -> bool {
        old.iter()
            .map(|v| new.iter().position(|x| x == v))
            .is_sorted()
    }

    /// Restore the normalization of the numerator and the denominator factors,
    /// which depends on the variable order.
    fn renormalize(&mut self) {
        let ring = self.numerator.ring().clone();
        let zero = self.numerator.zero();
        let numerator = std::mem::replace(&mut self.numerator, zero)
            .mul_coeff(std::mem::replace(&mut self.numer_coeff, ring.one()));
        let mut denominators = std::mem::take(&mut self.denominators);
        if !ring.is_one(&self.denom_coeff) {
            denominators.push((
                numerator.constant(std::mem::replace(&mut self.denom_coeff, ring.one())),
                1,
            ));
        }
        *self = Self::from_num_den(numerator, denominators, &ring, false);
    }

    /// Raise this rational function to the nonnegative integer power `e`.
    /// Returns one for exponent zero.
    ///
    /// # Panics
    ///
    /// Panics if `e` exceeds `u32::MAX`.
    pub fn pow(&self, e: u64) -> Self {
        if e > u32::MAX as u64 {
            panic!("Power of exponentiation is larger than 2^32: {e}");
        }
        let e = e as u32;

        // TODO: do binary exponentiation
        let mut poly = FactorizedRationalPolynomial {
            numerator: self.numerator.constant(self.numerator.ring().one()),
            numer_coeff: self.numerator.ring().one(),
            denom_coeff: self.numerator.ring().one(),
            denominators: vec![],
        };

        for _ in 0..e {
            poly = &poly * self;
        }
        poly
    }

    /// Compute a GCD using polynomial numerators, scalar coefficients, and
    /// the stored denominator factors, reconciling variables when needed.
    pub fn gcd(&self, other: &Self) -> Self {
        if self.get_variables() != other.get_variables() {
            let mut a = self.clone();
            let mut b = other.clone();
            a.unify_variables(&mut b);
            return a.gcd(&b);
        }

        let gcd_num = self.numerator.gcd(&other.numerator);

        let mut disjoint_factors = vec![];

        for (d, p) in &self.denominators {
            let mut found = false;
            for (d2, p2) in &other.denominators {
                if d == d2 {
                    disjoint_factors.push((d.clone(), *p.min(p2)));
                    found = true;
                    break;
                }
            }

            if !found {
                disjoint_factors.push((d.clone(), *p));
            }
        }

        for (d, p) in &other.denominators {
            let mut found = false;
            for (d2, _) in &self.denominators {
                if d == d2 {
                    found = true;
                    break;
                }
            }

            if !found {
                disjoint_factors.push((d.clone(), *p));
            }
        }

        let field = &self.numerator.ring();
        FactorizedRationalPolynomial {
            numerator: gcd_num,
            numer_coeff: field.gcd(&self.numer_coeff, &other.numer_coeff),
            denom_coeff: field.mul(
                &field
                    .quot_rem(
                        &self.denom_coeff,
                        &field.gcd(&self.denom_coeff, &other.denom_coeff),
                    )
                    .0,
                &other.denom_coeff,
            ),
            denominators: disjoint_factors,
        }
    }
}

impl<R: Field, E: PositiveExponent> FactorizedRationalPolynomial<R, E> {
    /// Evaluate the rational polynomial.
    pub fn evaluate(&self, x: &[R::Element]) -> R::Element {
        let ring = &self.numerator.ring();
        let mut num = self.numerator.replace_all(x);
        ring.mul_assign(&mut num, &self.numer_coeff);

        let mut den = self.denom_coeff.clone();
        for (d, p) in &self.denominators {
            let mut eval = d.replace_all(x);
            if *p != 1 {
                eval = ring.pow(&eval, *p as u64);
            }

            ring.mul_assign(&mut den, &eval);
        }

        ring.div(&num, &den)
    }
}

impl<R: Ring, E: PositiveExponent> FactorizedRationalPolynomial<R, E> {
    /// Evaluate the rational polynomial at the given point, mapping coefficients to the ring `U`.
    pub fn evaluate_with_coeff_map<U: Field, T: Fn(&R::Element) -> U::Element + Clone>(
        &self,
        map_coeff: T,
        point: &[U::Element],
        ring: &U,
    ) -> U::Element {
        let mut num = self
            .numerator
            .evaluate_with_coeff_map(map_coeff.clone(), point, ring);
        ring.mul_assign(&mut num, &map_coeff(&self.numer_coeff));

        let mut den = map_coeff(&self.denom_coeff);
        for (d, p) in &self.denominators {
            let mut eval = d.evaluate_with_coeff_map(map_coeff.clone(), point, ring);
            if *p != 1 {
                eval = ring.pow(&eval, *p as u64);
            }

            ring.mul_assign(&mut den, &eval);
        }

        ring.div(&num, &den)
    }
}

impl<R: Ring, E: PositiveExponent> Display for FactorizedRationalPolynomial<R, E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.format(&PrintOptions::from_fmt(f), PrintState::from_fmt(f), f)
            .map(|_| ())
    }
}

impl<R: Ring, E: PositiveExponent> Display for FactorizedRationalPolynomialField<R, E> {
    fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        Ok(())
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> Set
    for FactorizedRationalPolynomialField<R, E>
where
    FactorizedRationalPolynomial<R, E>: FromNumeratorAndFactorizedDenominator<R, R, E>,
    MultivariatePolynomial<R, E>: Factorize,
{
    type Element = FactorizedRationalPolynomial<R, E>;

    fn size(&self) -> Option<Integer> {
        None
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent>
    RingOps<FactorizedRationalPolynomial<R, E>> for FactorizedRationalPolynomialField<R, E>
where
    FactorizedRationalPolynomial<R, E>: FromNumeratorAndFactorizedDenominator<R, R, E>,
    MultivariatePolynomial<R, E>: Factorize,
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

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent>
    RingOps<&FactorizedRationalPolynomial<R, E>> for FactorizedRationalPolynomialField<R, E>
where
    FactorizedRationalPolynomial<R, E>: FromNumeratorAndFactorizedDenominator<R, R, E>,
    MultivariatePolynomial<R, E>: Factorize,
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

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> Ring
    for FactorizedRationalPolynomialField<R, E>
where
    FactorizedRationalPolynomial<R, E>: FromNumeratorAndFactorizedDenominator<R, R, E>,
    MultivariatePolynomial<R, E>: Factorize,
{
    fn zero(&self) -> Self::Element {
        FactorizedRationalPolynomial {
            numerator: MultivariatePolynomial::new(&self.ring, None, self.var_map.clone()),
            numer_coeff: self.ring.zero(),
            denom_coeff: self.ring.one(),
            denominators: vec![],
        }
    }

    const BATCHED_SUM: bool = true;

    /// Add the rational functions at once using [`FactorizedRationalPolynomial::sum`].
    fn sum<I>(&self, elements: I) -> Self::Element
    where
        I: IntoIterator<Item = Self::Element>,
    {
        FactorizedRationalPolynomial::sum(elements).unwrap_or_else(|| self.zero())
    }

    fn one(&self) -> Self::Element {
        FactorizedRationalPolynomial {
            numerator: MultivariatePolynomial::new(&self.ring, None, self.var_map.clone()).one(),
            numer_coeff: self.ring.one(),
            denom_coeff: self.ring.one(),
            denominators: vec![],
        }
    }

    fn nth(&self, n: Integer) -> Self::Element {
        let c = self.ring.nth(n);
        // Zero has an empty numerator, rather than a zero coefficient.
        if self.ring.is_zero(&c) {
            return self.zero();
        }
        let mut r = self.one();
        r.numer_coeff = c;
        r
    }

    fn pow(&self, b: &Self::Element, e: u64) -> Self::Element {
        if e > u32::MAX as u64 {
            panic!("Power of exponentiation is larger than 2^32: {e}");
        }
        let e = e as u32;

        // TODO: do binary exponentiation
        let mut poly = FactorizedRationalPolynomial {
            numerator: b.numerator.constant(self.ring.one()),
            numer_coeff: self.ring.one(),
            denom_coeff: self.ring.one(),
            denominators: vec![],
        };

        for _ in 0..e {
            poly = self.mul(&poly, b);
        }
        poly
    }

    fn is_zero(&self, a: &Self::Element) -> bool {
        a.numerator.is_zero()
    }

    fn is_one(&self, a: &Self::Element) -> bool {
        a.numerator.is_one()
            && a.denominators.is_empty()
            && a.numerator.ring().is_one(&a.numer_coeff)
            && a.numerator.ring().is_one(&a.denom_coeff)
    }

    fn one_is_gcd_unit() -> bool {
        false
    }

    fn characteristic(&self) -> Integer {
        self.ring.characteristic()
    }

    fn try_inv(&self, a: &Self::Element) -> Option<Self::Element> {
        if a.is_zero() {
            None
        } else {
            Some(a.clone().inv())
        }
    }

    fn try_div(&self, a: &Self::Element, b: &Self::Element) -> Option<Self::Element> {
        if b.is_zero() {
            None
        } else {
            let (q, r) = self.quot_rem(a, b);
            if r.is_zero() { Some(q) } else { None }
        }
    }

    fn format<W: std::fmt::Write>(
        &self,
        element: &Self::Element,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<bool, Error> {
        element.format(opts, state, f)
    }

    fn has_independent_elements(&self) -> bool {
        true
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> EuclideanDomain
    for FactorizedRationalPolynomialField<R, E>
where
    FactorizedRationalPolynomial<R, E>: FromNumeratorAndFactorizedDenominator<R, R, E>,
    MultivariatePolynomial<R, E>: Factorize,
{
    fn rem(&self, a: &Self::Element, _: &Self::Element) -> Self::Element {
        FactorizedRationalPolynomial {
            numerator: a.numerator.zero(),
            numer_coeff: self.ring.one(),
            denom_coeff: self.ring.one(),
            denominators: vec![],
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
    for FactorizedRationalPolynomialField<R, E>
where
    FactorizedRationalPolynomial<R, E>: FromNumeratorAndFactorizedDenominator<R, R, E>,
    MultivariatePolynomial<R, E>: Factorize,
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

impl<'a, R: EuclideanDomain + PolynomialGCD<E> + PolynomialGCD<E>, E: PositiveExponent>
    Add<&'a FactorizedRationalPolynomial<R, E>> for &FactorizedRationalPolynomial<R, E>
where
    FactorizedRationalPolynomial<R, E>: FromNumeratorAndFactorizedDenominator<R, R, E>,
{
    type Output = FactorizedRationalPolynomial<R, E>;

    fn add(self, other: &'a FactorizedRationalPolynomial<R, E>) -> Self::Output {
        if self.is_zero() {
            return other.clone();
        } else if other.is_zero() {
            return self.clone();
        }

        if self.get_variables() != other.get_variables() {
            let mut a = self.clone();
            let mut b = other.clone();
            a.unify_variables(&mut b);
            return &a + &b;
        }

        let mut den = Vec::with_capacity(self.denominators.len() + other.denominators.len());
        let mut num_1 = self.numerator.clone();
        let mut num_2 = other.numerator.clone();

        for (d, p) in &self.denominators {
            if let Some((_, p2)) = other.denominators.iter().find(|(d2, _)| d == d2) {
                if p > p2 {
                    num_2 = num_2 * &d.pow(*p - *p2);
                } else if p < p2 {
                    num_1 = num_1 * &d.pow(*p2 - *p);
                }
                den.push((d.clone(), *p.max(p2)));
                continue;
            }
            num_2 = num_2 * &d.pow(*p);
            den.push((d.clone(), *p));
        }
        for (d, p) in &other.denominators {
            if self.denominators.iter().any(|(d2, _)| d == d2) {
                continue;
            }
            num_1 = num_1 * &d.pow(*p);
            den.push((d.clone(), *p));
        }

        let ring = &self.numerator.ring();
        let mut coeff1 = self.numer_coeff.clone();
        let mut coeff2 = other.numer_coeff.clone();
        let mut new_denom = self.denom_coeff.clone();

        if self.denom_coeff != other.denom_coeff {
            let d_coeff = ring.gcd(&self.denom_coeff, &other.denom_coeff);
            ring.mul_assign(&mut coeff1, &ring.quot_rem(&other.denom_coeff, &d_coeff).0);
            ring.mul_assign(&mut coeff2, &ring.quot_rem(&self.denom_coeff, &d_coeff).0);
            ring.mul_assign(
                &mut new_denom,
                &ring.quot_rem(&other.denom_coeff, &d_coeff).0,
            );
        }

        let num_gcd = ring.gcd(&coeff1, &coeff2);
        let mut num = num_1.mul_coeff(ring.quot_rem(&coeff1, &num_gcd).0)
            + num_2.mul_coeff(ring.quot_rem(&coeff2, &num_gcd).0);

        if num.is_zero() {
            return FactorizedRationalPolynomial {
                numerator: num,
                numer_coeff: self.numerator.ring().zero(),
                denom_coeff: self.numerator.ring().one(),
                denominators: vec![],
            };
        }

        // TODO: are there some factors we can skip the division check for?
        for (d, p) in &mut den {
            while *p > 0 {
                if let Some(q) = num.try_div(d) {
                    num = q;
                    *p -= 1;
                } else {
                    break;
                }
            }
        }

        den.retain(|(_, p)| *p > 0);

        // make sure the numerator is properly normalized
        let mut r =
            FactorizedRationalPolynomial::from_num_den(num, vec![], &self.numerator.ring(), false);

        let field = &r.numerator.ring();
        field.mul_assign(&mut r.numer_coeff, &num_gcd);
        let g = r.numerator.ring().gcd(&r.numer_coeff, &new_denom);
        if !field.is_one(&g) {
            r.numer_coeff = field.quot_rem(&r.numer_coeff, &g).0;
            new_denom = field.quot_rem(&new_denom, &g).0;
        }

        r.denom_coeff = new_denom;
        r.denominators = den;

        r
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> std::iter::Sum
    for FactorizedRationalPolynomial<R, E>
where
    FactorizedRationalPolynomial<R, E>: FromNumeratorAndFactorizedDenominator<R, R, E>,
{
    /// Add the rational functions at once using [`FactorizedRationalPolynomial::sum`].
    ///
    /// # Panics
    ///
    /// Panics if the iterator is empty, as the coefficient ring of the sum is unknown.
    /// Use [`Ring::sum`] of the factorized rational polynomial field to obtain zero for an empty sum.
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        FactorizedRationalPolynomial::sum(iter)
            .expect("cannot add an empty iterator of factorized rational polynomials")
    }
}

impl<'a, R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> std::iter::Sum<&'a Self>
    for FactorizedRationalPolynomial<R, E>
where
    FactorizedRationalPolynomial<R, E>: FromNumeratorAndFactorizedDenominator<R, R, E>,
{
    /// Add the rational functions at once using [`FactorizedRationalPolynomial::sum`].
    ///
    /// # Panics
    ///
    /// Panics if the iterator is empty, as the coefficient ring of the sum is unknown.
    /// Use [`Ring::sum`] of the factorized rational polynomial field to obtain zero for an empty sum.
    fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.cloned().sum()
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> Sub
    for FactorizedRationalPolynomial<R, E>
where
    FactorizedRationalPolynomial<R, E>: FromNumeratorAndFactorizedDenominator<R, R, E>,
{
    type Output = Self;

    fn sub(self, other: Self) -> Self::Output {
        self.add(&other.neg())
    }
}

impl<'a, R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent>
    Sub<&'a FactorizedRationalPolynomial<R, E>> for &FactorizedRationalPolynomial<R, E>
where
    FactorizedRationalPolynomial<R, E>: FromNumeratorAndFactorizedDenominator<R, R, E>,
{
    type Output = FactorizedRationalPolynomial<R, E>;

    fn sub(self, other: &'a FactorizedRationalPolynomial<R, E>) -> Self::Output {
        (self.clone()).sub(other.clone())
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> Neg
    for FactorizedRationalPolynomial<R, E>
where
    FactorizedRationalPolynomial<R, E>: FromNumeratorAndFactorizedDenominator<R, R, E>,
{
    type Output = Self;
    fn neg(self) -> Self::Output {
        FactorizedRationalPolynomial {
            numer_coeff: self.numerator.ring().neg(&self.numer_coeff),
            numerator: self.numerator,
            denom_coeff: self.denom_coeff,
            denominators: self.denominators,
        }
    }
}

impl<'a, R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent>
    Mul<&'a FactorizedRationalPolynomial<R, E>> for &FactorizedRationalPolynomial<R, E>
where
    FactorizedRationalPolynomial<R, E>: FromNumeratorAndFactorizedDenominator<R, R, E>,
{
    type Output = FactorizedRationalPolynomial<R, E>;

    fn mul(self, other: &'a FactorizedRationalPolynomial<R, E>) -> Self::Output {
        if self.is_one() {
            return other.clone();
        } else if other.is_one() {
            return self.clone();
        }

        if self.get_variables() != other.get_variables() {
            let mut a = self.clone();
            let mut b = other.clone();
            a.unify_variables(&mut b);
            return &a * &b;
        }

        let mut reduced_numerator_1 = Cow::Borrowed(&self.numerator);
        let mut reduced_numerator_2 = Cow::Borrowed(&other.numerator);

        let mut den = Vec::with_capacity(self.denominators.len() + other.denominators.len());

        for (d, p) in &other.denominators {
            if let Some((_, p2)) = self.denominators.iter().find(|(d2, _)| d == d2) {
                den.push((d.clone(), p + p2));
                continue;
            }

            let mut p = *p;
            while p > 0 {
                if let Some(q) = reduced_numerator_1.try_div(d) {
                    reduced_numerator_1 = Cow::Owned(q);
                    p -= 1;
                } else {
                    break;
                }
            }

            if p > 0 {
                den.push((d.clone(), p));
            }
        }

        for (d, p) in &self.denominators {
            if other.denominators.iter().any(|(d2, _)| d == d2) {
                continue;
            }

            let mut p = *p;
            while p > 0 {
                if let Some(q) = reduced_numerator_2.try_div(d) {
                    reduced_numerator_2 = Cow::Owned(q);
                    p -= 1;
                } else {
                    break;
                }
            }

            if p > 0 {
                den.push((d.clone(), p));
            }
        }

        let field = &self.numerator.ring();
        let mut constant = field.one();

        let mut numer_coeff;
        if !field.is_one(&self.denom_coeff) {
            let g = field.gcd(&other.numer_coeff, &self.denom_coeff);
            numer_coeff = field.quot_rem(&other.numer_coeff, &g).0;
            constant = field.quot_rem(&self.denom_coeff, &g).0;
        } else {
            numer_coeff = other.numer_coeff.clone();
        }
        if !field.is_one(&other.denom_coeff) {
            let g = field.gcd(&self.numer_coeff, &other.denom_coeff);
            field.mul_assign(&mut numer_coeff, &field.quot_rem(&self.numer_coeff, &g).0);
            field.mul_assign(&mut constant, &field.quot_rem(&other.denom_coeff, &g).0);
        } else {
            field.mul_assign(&mut numer_coeff, &self.numer_coeff);
        }

        FactorizedRationalPolynomial {
            numerator: reduced_numerator_1.as_ref() * reduced_numerator_2.as_ref(),
            numer_coeff,
            denom_coeff: constant,
            denominators: den,
        }
    }
}

impl<'a, R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent>
    Div<&'a FactorizedRationalPolynomial<R, E>> for &FactorizedRationalPolynomial<R, E>
where
    FactorizedRationalPolynomial<R, E>: FromNumeratorAndFactorizedDenominator<R, R, E>,
    MultivariatePolynomial<R, E>: Factorize,
{
    type Output = FactorizedRationalPolynomial<R, E>;

    fn div(self, other: &'a FactorizedRationalPolynomial<R, E>) -> Self::Output {
        if other.is_one() {
            return self.clone();
        }
        if other.is_zero() {
            panic!("Cannot invert 0");
        }

        if self.get_variables() != other.get_variables() {
            let mut a = self.clone();
            let mut b = other.clone();
            a.unify_variables(&mut b);
            return &a / &b;
        }

        let mut reduced_numerator_1 = Cow::Borrowed(&self.numerator);

        let mut den = Vec::with_capacity(self.denominators.len() + 1);

        let mut reduced_numerator_2 = self.numerator.one();

        for (d, p) in &other.denominators {
            if let Some((_, p2)) = self.denominators.iter().find(|(d2, _)| d == d2) {
                if p > p2 {
                    reduced_numerator_2 = reduced_numerator_2 * &d.pow(p - p2);
                } else if p < p2 {
                    den.push((d.clone(), p2 - p));
                }
            } else {
                reduced_numerator_2 = reduced_numerator_2 * &d.pow(*p);
            }
        }
        for (d, p) in &self.denominators {
            if !other.denominators.iter().any(|(d2, _)| d == d2) {
                den.push((d.clone(), *p));
            }
        }

        // factorize the numerator and normalize
        let r = FactorizedRationalPolynomial::from_num_den(
            self.numerator.one(),
            other.numerator.factor(),
            &self.numerator.ring(),
            false,
        );

        for (d, mut p) in r.denominators {
            if let Some((_, p2)) = den.iter_mut().find(|(d2, _)| &d == d2) {
                *p2 += p;
                continue;
            }

            while p > 0 {
                if let Some(q) = reduced_numerator_1.try_div(&d) {
                    reduced_numerator_1 = Cow::Owned(q);
                    p -= 1;
                } else {
                    break;
                }
            }

            if p > 0 {
                den.push((d, p));
            }
        }

        let field = &self.numerator.ring();

        let denom_coeff = field.mul(&r.denom_coeff, &other.numer_coeff);
        let mut numer_coeff = other.denom_coeff.clone();

        // multiply the numerator factor that appears during normalization of the new denominators
        if !field.is_one(&r.numerator.lcoeff()) {
            field.mul_assign(&mut numer_coeff, &r.numerator.lcoeff());
        }

        let mut constant = field.one();

        if !field.is_one(&self.denom_coeff) {
            let g = field.gcd(&numer_coeff, &self.denom_coeff);
            numer_coeff = field.quot_rem(&numer_coeff, &g).0;
            constant = field.quot_rem(&self.denom_coeff, &g).0;
        }
        if !field.is_one(&denom_coeff) {
            let g = field.gcd(&self.numer_coeff, &denom_coeff);
            field.mul_assign(&mut numer_coeff, &field.quot_rem(&self.numer_coeff, &g).0);
            field.mul_assign(&mut constant, &field.quot_rem(&denom_coeff, &g).0);
        } else {
            field.mul_assign(&mut numer_coeff, &self.numer_coeff);
        }
        let num = reduced_numerator_2 * &reduced_numerator_1;
        if !num.ring().is_one(&constant) {
            den.push((num.constant(constant), 1));
        }

        // properly normalize the rational polynomial
        let mut r =
            FactorizedRationalPolynomial::from_num_den(num, den, &self.numerator.ring(), false);
        field.mul_assign(&mut r.numer_coeff, &numer_coeff);
        r
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> FactorizedRationalPolynomial<R, E>
where
    FactorizedRationalPolynomial<R, E>: FromNumeratorAndFactorizedDenominator<R, R, E>,
    MultivariatePolynomial<R, E>: Factorize,
{
    /// Compute the partial fraction decomposition of the rational polynomial in `var`.
    pub fn apart(&self, var: usize) -> Vec<Self> {
        if self.denominators.len() <= 1 {
            return vec![self.clone()];
        }

        let rat_field = FactorizedRationalPolynomialField::new_from_poly(&self.numerator);

        let mut poly_univ = vec![];
        for (f, p) in &self.denominators {
            let f = f.clone().pow(*p);

            let l = f.to_univariate_polynomial_list(var);
            let mut res: MultivariatePolynomial<_, E> = MultivariatePolynomial::new(
                &rat_field,
                Some(l.len()),
                self.numerator.variables().clone(),
            );

            let mut exp = vec![E::zero(); self.numerator.nvars()];
            for (p, e) in l {
                exp[var] = e;
                res.append_monomial(
                    FactorizedRationalPolynomial::from_num_den(
                        p,
                        vec![],
                        &self.numerator.ring(),
                        false,
                    ),
                    &exp,
                );
            }
            poly_univ.push(res);
        }

        let rhs = poly_univ[0].one();
        let deltas = MultivariatePolynomial::diophantine_univariate(&mut poly_univ, &rhs);

        let mut factors = Vec::with_capacity(deltas.len());
        for (d, (p, pe)) in deltas.into_iter().zip(&self.denominators) {
            let mut unfold = rat_field.zero();
            for (c, e) in d
                .coefficients
                .into_iter()
                .zip(d.exponents.chunks(self.numerator.nvars()))
            {
                unfold = &unfold
                    + &(&c
                        * &FactorizedRationalPolynomial::from_num_den(
                            unfold
                                .numerator
                                .monomial(self.numerator.ring().one(), e.to_vec()),
                            vec![],
                            &self.numerator.ring(),
                            true,
                        ));
            }

            unfold = &unfold
                * &(&FactorizedRationalPolynomial::from_num_den(
                    self.numerator.clone(),
                    vec![
                        (p.clone(), *pe),
                        (self.numerator.constant(self.denom_coeff.clone()), 1),
                    ],
                    &self.numerator.ring(),
                    false,
                ) * &FactorizedRationalPolynomial {
                    numerator: self.numerator.one(),
                    numer_coeff: self.numer_coeff.clone(),
                    denom_coeff: self.numerator.ring().one(),
                    denominators: vec![],
                });

            factors.push(unfold.clone());
        }

        factors
    }
}

#[cfg(test)]
mod test {
    use crate::{
        atom::AtomCore,
        domains::{
            Ring,
            finite_field::{ToFiniteField, Zp},
            integer::Z,
            rational::Q,
        },
        parse,
    };

    use super::*;
    use crate::domains::rational_polynomial::{FromNumeratorAndDenominator, RationalPolynomial};

    fn materialize<R>(value: FactorizedRationalPolynomial<R, u16>) -> RationalPolynomial<R, u16>
    where
        R: EuclideanDomain + PolynomialGCD<u16>,
        RationalPolynomial<R, u16>: FromNumeratorAndDenominator<R, R, u16>,
    {
        let num = value.numerator.mul_coeff(value.numer_coeff);
        let den = value
            .denominators
            .into_iter()
            .fold(num.constant(value.denom_coeff), |product, (base, power)| {
                product * &base.pow(power)
            });
        let ring = num.ring().clone();
        RationalPolynomial::from_num_den(num, den, &ring, true)
    }

    fn check_powered_bases<R>(base: MultivariatePolynomial<R, u16>)
    where
        R: EuclideanDomain + PolynomialGCD<u16>,
        FactorizedRationalPolynomial<R, u16>: FromNumeratorAndFactorizedDenominator<R, R, u16>,
        RationalPolynomial<R, u16>: FromNumeratorAndDenominator<R, R, u16>,
    {
        for do_factor in [false, true] {
            for power in 0..=4 {
                for num in [base.zero(), base.one(), base.clone(), base.pow(3)] {
                    let expected = RationalPolynomial::from_num_den(
                        num.clone(),
                        base.pow(power),
                        base.ring(),
                        true,
                    );
                    let actual = FactorizedRationalPolynomial::from_num_den(
                        num,
                        vec![(base.clone(), power)],
                        base.ring(),
                        do_factor,
                    );
                    assert_eq!(materialize(actual), expected);
                }
            }
            let zero = base.zero();
            let unit = FactorizedRationalPolynomial::from_num_den(
                base.one(),
                vec![(zero.clone(), 0)],
                base.ring(),
                do_factor,
            );
            assert!(materialize(unit).is_one());
            for num in [base.zero(), base.one()] {
                assert!(
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        FactorizedRationalPolynomial::from_num_den(
                            num,
                            vec![(zero.clone(), 2)],
                            base.ring(),
                            do_factor,
                        )
                    }))
                    .is_err()
                );
            }
        }
    }

    #[test]
    fn powered_denominators_over_integer_and_extension_fields() {
        check_powered_bases(parse!("-2*x-2").to_polynomial(&Z, None));
        check_powered_bases(parse!("3*x+3").to_polynomial(&Zp::new(17), None));
        let field = AlgebraicExtension::new(parse!("a^2-2").to_polynomial::<_, u16>(&Q, None));
        check_powered_bases(
            parse!("x+1")
                .to_polynomial(&field, None)
                .mul_coeff(field.generator()),
        );
    }

    #[test]
    fn rational_coefficient_scales_respect_powers() {
        for do_factor in [false, true] {
            for power in 0..=4 {
                let num = parse!("x/2+1/3").to_polynomial::<_, u16>(&Q, None);
                let base = parse!("-x/3-1/2").to_polynomial::<_, u16>(&Q, None);
                let expected =
                    RationalPolynomial::from_num_den(num.clone(), base.pow(power), &Z, true);
                let actual = FactorizedRationalPolynomial::from_num_den(
                    num,
                    vec![(base, power)],
                    &Z,
                    do_factor,
                );
                assert_eq!(materialize(actual), expected);
            }
        }
    }

    #[test]
    fn duplicate_bases_support_arithmetic() {
        let base = parse!("x+1").to_polynomial::<_, u16>(&Z, None);
        for do_factor in [false, true] {
            let a = FactorizedRationalPolynomial::from_num_den(
                base.one(),
                vec![(base.clone(), 1), (-base.clone(), 1)],
                &Z,
                do_factor,
            );
            assert_eq!(a.denominators.len(), 1);
            let b = FactorizedRationalPolynomial::from_num_den(
                base.one(),
                vec![(base.clone(), 1)],
                &Z,
                do_factor,
            );
            let av = materialize(a.clone());
            let bv = materialize(b.clone());
            assert_eq!(materialize(&a + &b), &av + &bv);
            assert_eq!(materialize(&a * &b), &av * &bv);
            assert_eq!(materialize(&a / &b), &av / &bv);
        }
    }

    #[test]
    fn eval_map() {
        let a = parse!("3 (x^2 + 19) / (4 (x + 44)(x-4)(x+4)) ")
            .to_factorized_rational_polynomial::<_, _, u8>(&Q, &Z, None);
        let f = Zp::new(17);
        let res = a.evaluate_with_coeff_map(|c| c.to_finite_field(&f), &[f.nth(3.into())], &f);
        assert_eq!(res, f.nth(5.into()));
    }

    fn sum_term(s: &str) -> FactorizedRationalPolynomial<IntegerRing, u16> {
        parse!(s).to_factorized_rational_polynomial(&Q, &Z, None)
    }

    #[test]
    fn sum_cancels_telescoping_denominators() {
        // the sum of 1/((x+i)(x+i+1)) is 100/(x(x+100)). All denominators differ, so the
        // summands are added pairwise in a tree, which cancels the shared factors early
        // instead of expanding the numerators over a common denominator of all summands.
        let terms = (0..100)
            .map(|i| sum_term(&format!("1/((x+{i})*(x+{}))", i + 1)))
            .collect::<Vec<_>>();
        let folded = terms[1..]
            .iter()
            .fold(terms[0].clone(), |sum, term| &sum + term);

        let sum = FactorizedRationalPolynomial::sum(terms).unwrap();
        assert_eq!(sum.denominators.len(), 2);
        let expected = parse!("100/(x*(x+100))").to_rational_polynomial(&Q, &Z, None);
        assert_eq!(materialize(sum), expected);
        assert_eq!(materialize(folded), expected);
    }

    #[test]
    fn sum_adds_groups_of_equal_denominators_like_addition() {
        let terms = [
            // a group that sums to zero, next to a group of 5/(x+2)
            "1/(x+1)",
            "2/(x+2)",
            "-1/(x+1)",
            "3/(x+2)",
            // the numerators add up to the denominator factor
            "x/(x+4)",
            "4/(x+4)",
            // the numerator and the scalar denominator share a factor
            "1/(6*(x+5))",
            "1/(6*(x+5))",
            "1/(6*(x+5))",
            // the same factors with different scalar denominators
            "x/(3*(x+3))",
            "1/((x+2)*(x+3))",
            "x/(6*(x+3))",
            "5/3",
        ]
        .map(sum_term);
        let folded = terms[1..]
            .iter()
            .fold(terms[0].clone(), |sum, term| &sum + term);
        let sum = FactorizedRationalPolynomial::sum(terms).unwrap();

        let sorted_denominators = |r: &FactorizedRationalPolynomial<IntegerRing, u16>| {
            let mut d = r.denominators.clone();
            d.sort_by(|a, b| a.0.internal_cmp(&b.0).then(a.1.cmp(&b.1)));
            d
        };
        assert_eq!(sum.numerator, folded.numerator);
        assert_eq!(sum.numer_coeff, folded.numer_coeff);
        assert_eq!(sum.denom_coeff, folded.denom_coeff);
        assert_eq!(sorted_denominators(&sum), sorted_denominators(&folded));
        assert_eq!(materialize(sum), materialize(folded));
    }

    /// `nth(0)` is a proper zero, which can be added to and multiplied with.
    #[test]
    fn nth_zero() {
        let vars = std::sync::Arc::new(vec![
            crate::symbol!("fz_x").into(),
            crate::symbol!("fz_y").into(),
        ]);
        let p: FactorizedRationalPolynomial<_, u16> =
            parse!("fz_x/(fz_y-1)").to_factorized_rational_polynomial(&Z, &Z, Some(vars));
        let field = FactorizedRationalPolynomialField::new_from_poly(&p.numerator);
        let zero = field.nth(0.into());
        assert!(field.is_zero(&zero));
        assert!(field.is_zero(&field.sub(&zero, &zero)));
        assert!(field.is_zero(&field.mul(&p, &zero)));
        assert!(field.is_zero(&crate::arith!(field, &p * &0 ++ &0 * &p ++ -0)));
        assert_eq!(crate::arith!(field, &0 + &p), p);
    }

    /// With `BATCHED_SUM`, two or more products are added with one call of
    /// `sum`; the result agrees with separate multiplications and additions.
    #[test]
    fn products_are_added_many() {
        use crate::domains::RingOps;

        let vars =
            std::sync::Arc::new(vec![crate::symbol!("x").into(), crate::symbol!("y").into()]);
        let p = |s: &str| -> FactorizedRationalPolynomial<_, u16> {
            parse!(s).to_factorized_rational_polynomial(&Z, &Z, Some(vars.clone()))
        };
        let (a, b, c, d) = (
            p("x/(y+1)"),
            p("(x-y)/(x+2)"),
            p("y^2/(y+1)"),
            p("1/(x*y-3)"),
        );
        let acc0 = p("7*x/(x+2)");
        let field = FactorizedRationalPolynomialField::new_from_poly(&a.numerator);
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
            crate::arith!(field, &a * &b ++ &c * &d ++ -(&a * &c) ++ acc0.clone()),
            expected
        );
        assert_eq!(
            crate::arith!(&field, &(&a + &b) * &c - &d * &2),
            field.sub(&field.mul(&field.add(&a, &b), &c), &field.add(&d, &d))
        );
    }
}
