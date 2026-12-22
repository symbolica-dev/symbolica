//! Direct Laurent expansion of polynomial quotients.
use super::{PolyVariable, Series, SeriesDepth, SeriesError, SeriesOperationError};
use crate::{
    domains::{
        EuclideanDomain, Field, Ring, Set, UpgradeToField,
        factorized_rational_polynomial::{
            FactorizedRationalPolynomial, FactorizedRationalPolynomialField,
            FromNumeratorAndFactorizedDenominator,
        },
        rational_polynomial::{
            FromNumeratorAndDenominator, RationalPolynomial, RationalPolynomialField,
        },
    },
    poly::{
        PositiveExponent, factor::Factorize, gcd::PolynomialGCD,
        polynomial::MultivariatePolynomial, univariate::Dense,
    },
};

impl<R: Ring, E: PositiveExponent> RationalPolynomial<R, E> {
    pub(crate) fn depends_on(&self, i: usize) -> bool {
        self.numerator.contains(i) || self.denominator.contains(i)
    }
}

impl<R: Ring, E: PositiveExponent> FactorizedRationalPolynomial<R, E> {
    pub(crate) fn depends_on(&self, i: usize) -> bool {
        self.numerator.contains(i) || self.denominators.iter().any(|(p, _)| p.contains(i))
    }
}

fn expansion_variable(
    vars: &[PolyVariable],
    var: usize,
) -> Result<&PolyVariable, SeriesOperationError> {
    vars.get(var)
        .ok_or(SeriesOperationError::InvalidVariableIndex(var))
}

impl<R: UpgradeToField, E: PositiveExponent> RationalPolynomial<R, E> {
    /// Expand a univariate rational function in variable index `var` around
    /// `expansion_point`. Integer coefficients are promoted to rationals.
    /// Coefficients already in a field stay in that field.
    ///
    /// An absolute depth includes that power. [`SeriesDepth::relative`] counts
    /// from the lowest power, including any pole. Unused variables are allowed.
    /// For other active variables use [`Self::series_with_parameters`].
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// let f: RationalPolynomial<Z> = parse!("1/(x^2*(2-x))")
    ///     .to_rational_polynomial(&Q, &Z, None);
    /// let s: Series<Q> = f.series(0, 0, 1).unwrap();
    /// assert_eq!(s.coefficient((-2).into()), Some((1, 2).into()));
    /// assert_eq!(s.coefficient(1.into()), Some((1, 16).into()));
    /// assert_eq!(s.absolute_order(), 2);
    /// ```
    pub fn series(
        &self,
        var: usize,
        expansion_point: impl Into<<R::Upgraded as Set>::Element>,
        depth: impl Into<SeriesDepth>,
    ) -> Result<Series<R::Upgraded>, SeriesOperationError> {
        let variable = expansion_variable(self.get_variables(), var)?;
        if (0..self.get_variables().len()).any(|i| i != var && self.depends_on(i)) {
            return Err(SeriesOperationError::NotUnivariateIn(variable.clone()));
        }

        Series::from_quotient(
            self.numerator.ring().clone().upgrade(),
            variable,
            expansion_point.into(),
            depth.into(),
            univariate_terms(&self.numerator, var),
            [(univariate_terms(&self.denominator, var), 1)],
        )
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> RationalPolynomial<R, E>
where
    Self: FromNumeratorAndDenominator<R, R, E>,
{
    /// Expand in variable index `var`, treating the remaining variables as
    /// parameters. The coefficients and expansion point are rational functions
    /// independent of `var`. For a univariate input, [`Self::series`] avoids
    /// rational-function arithmetic in the coefficients.
    pub fn series_with_parameters(
        &self,
        var: usize,
        expansion_point: &Self,
        depth: impl Into<SeriesDepth>,
    ) -> Result<Series<RationalPolynomialField<R, E>>, SeriesOperationError> {
        let variable = expansion_variable(self.get_variables(), var)?;
        if let Some(i) = expansion_point
            .get_variables()
            .iter()
            .position(|v| v == variable)
            && expansion_point.depends_on(i)
        {
            return Err(SeriesOperationError::VariableExpansionPoint(
                variable.clone(),
            ));
        }
        let terms = |p: &MultivariatePolynomial<R, E>| {
            p.to_univariate_polynomial_list(var)
                .into_iter()
                .map(|(c, e)| (e.to_u32() as usize, c.into()))
        };
        Series::from_quotient(
            RationalPolynomialField::from_poly(&self.numerator),
            variable,
            expansion_point.clone(),
            depth.into(),
            terms(&self.numerator),
            [(terms(&self.denominator), 1)],
        )
    }
}

impl<R: UpgradeToField, E: PositiveExponent> FactorizedRationalPolynomial<R, E> {
    /// Expand a univariate rational function without multiplying out the
    /// denominator. Each factor contributes its pole order with multiplicity.
    /// The coefficient field and depth follow [`RationalPolynomial::series`].
    pub fn series(
        &self,
        var: usize,
        expansion_point: impl Into<<R::Upgraded as Set>::Element>,
        depth: impl Into<SeriesDepth>,
    ) -> Result<Series<R::Upgraded>, SeriesOperationError> {
        let variable = expansion_variable(self.get_variables(), var)?;
        if (0..self.get_variables().len()).any(|i| i != var && self.depends_on(i)) {
            return Err(SeriesOperationError::NotUnivariateIn(variable.clone()));
        }

        let ring = self.numerator.ring();
        let field = ring.clone().upgrade();
        let scale = field
            .try_div(
                &ring.upgrade_element(self.numer_coeff.clone()),
                &ring.upgrade_element(self.denom_coeff.clone()),
            )
            .ok_or(SeriesError::DivisionByZero)?;
        let result = Series::from_quotient(
            field,
            variable,
            expansion_point.into(),
            depth.into(),
            univariate_terms(&self.numerator, var),
            self.denominators
                .iter()
                .map(|(p, power)| (univariate_terms(p, var), *power)),
        )?;
        Ok(result.scale_quotient(&scale))
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> FactorizedRationalPolynomial<R, E>
where
    Self: FromNumeratorAndFactorizedDenominator<R, R, E>,
    MultivariatePolynomial<R, E>: Factorize,
{
    /// Expand in variable index `var`, keeping the remaining variables in
    /// factorized rational-function coefficients. The expansion point must
    /// be independent of `var`.
    pub fn series_with_parameters(
        &self,
        var: usize,
        expansion_point: &Self,
        depth: impl Into<SeriesDepth>,
    ) -> Result<Series<FactorizedRationalPolynomialField<R, E>>, SeriesOperationError> {
        let variable = expansion_variable(self.get_variables(), var)?;
        if let Some(i) = expansion_point
            .get_variables()
            .iter()
            .position(|v| v == variable)
            && expansion_point.depends_on(i)
        {
            return Err(SeriesOperationError::VariableExpansionPoint(
                variable.clone(),
            ));
        }
        let ring = self.numerator.ring();
        let terms = |p: &MultivariatePolynomial<R, E>| {
            p.to_univariate_polynomial_list(var)
                .into_iter()
                .map(|(c, e)| {
                    (
                        e.to_u32() as usize,
                        Self::from_num_den(c, vec![], ring, false),
                    )
                })
        };
        let result = Series::from_quotient(
            FactorizedRationalPolynomialField::new_from_poly(&self.numerator),
            variable,
            expansion_point.clone(),
            depth.into(),
            terms(&self.numerator),
            self.denominators
                .iter()
                .map(|(p, power)| (terms(p), *power)),
        )?;
        let scale = Self {
            numerator: self.numerator.one(),
            numer_coeff: self.numer_coeff.clone(),
            denom_coeff: self.denom_coeff.clone(),
            denominators: vec![],
        };
        Ok(result.scale_quotient(&scale))
    }
}

// Lex order gives increasing powers. At zero, upgrade only the terms needed
// for the requested prefix, even for sparse inputs of very high degree.
fn univariate_terms<R: UpgradeToField, E: PositiveExponent>(
    p: &MultivariatePolynomial<R, E>,
    var: usize,
) -> impl Iterator<Item = (usize, <R::Upgraded as Set>::Element)> {
    p.into_iter().map(move |m| {
        (
            m.exponents[var].to_u32() as usize,
            p.ring().upgrade_element(m.coefficient.clone()),
        )
    })
}

// At zero, keep the sparse input. Otherwise each synthetic division by
// x - point yields one Taylor coefficient and leaves the quotient in place.
// This also works in positive characteristic, without factorials.
fn local_terms<F: Field>(
    field: &F,
    point: &F::Element,
    mut terms: impl Iterator<Item = (usize, F::Element)>,
) -> impl Iterator<Item = (usize, F::Element)> {
    let at_zero = field.is_zero(point);
    let mut dense = Vec::new();
    if !at_zero {
        for (power, coefficient) in &mut terms {
            dense.resize_with(power, || field.zero());
            dense.push(coefficient);
        }
        dense.reverse();
    }
    let mut power = 0;
    std::iter::from_fn(move || {
        if at_zero {
            return terms.next();
        }
        for i in 1..dense.len() {
            let (higher, lower) = dense.split_at_mut(i);
            field.add_mul_assign(&mut lower[0], &higher[i - 1], point);
        }
        let coefficient = dense.pop()?;
        power += 1;
        Some((power - 1, coefficient))
    })
    .skip_while(|(_, c)| field.is_zero(c))
}

impl<F: Field> Series<F> {
    fn from_quotient<I: Iterator<Item = (usize, F::Element)>>(
        field: F,
        variable: &PolyVariable,
        point: F::Element,
        depth: SeriesDepth,
        numerator: impl Iterator<Item = (usize, F::Element)>,
        denominators: impl IntoIterator<Item = (I, usize)>,
    ) -> Result<Self, SeriesOperationError> {
        use SeriesOperationError::OrderOverflow;
        let requested = depth.order();
        let units = requested.numerator_ref().to_i64().ok_or(OrderOverflow)?;
        let ram = requested.denominator_ref().to_i64().ok_or(OrderOverflow)?;
        if !depth.is_absolute() && units <= 0 {
            return Err(SeriesError::NonPositiveRelativeDepth { depth }.into());
        }

        // Determine the valuation before choosing the relative precision.
        // Retain the iterators so shifted factors only need one Taylor pass.
        let mut factors = smallvec::SmallVec::<[_; 1]>::new();
        let mut pole = 0i64;
        for (terms, power) in denominators {
            if power == 0 {
                continue;
            }
            let mut den = local_terms(&field, &point, terms);
            let (d, d0) = den.next().ok_or(SeriesError::DivisionByZero)?;
            let contribution = d
                .checked_mul(power)
                .and_then(|v| i64::try_from(v).ok())
                .ok_or(OrderOverflow)?;
            pole = pole.checked_add(contribution).ok_or(OrderOverflow)?;
            factors.push((d, d0, den, power));
        }
        let mut num = local_terms(&field, &point, numerator).peekable();
        let start = num.peek().map(|(n, _)| *n);
        let shift = start
            .map_or(0, |n| n as i64 - pole)
            .checked_mul(ram)
            .ok_or(OrderOverflow)?;
        let end = units
            .checked_add(if depth.is_absolute() { 1 } else { shift })
            .ok_or(OrderOverflow)?;
        let shift = if start.is_none() { end } else { shift.min(end) };
        let order = end
            .checked_sub(shift)
            .filter(|&n| n < i64::MAX)
            .ok_or(OrderOverflow)?;
        let order = usize::try_from(order).map_err(|_| OrderOverflow)?;
        let stride = usize::try_from(ram).map_err(|_| OrderOverflow)?;
        let count = order.div_ceil(stride);
        // Work with units (valuation zero) on an integer grid. Restore the
        // Laurent shift and fractional precision only after all divisions.
        let mut result = Self {
            field: field.clone(),
            variable: variable.clone().into(),
            expansion_point: point.clone(),
            coefficients: Vec::new(),
            shift: 0,
            order: count,
            ramification: 1,
        };
        if let Some(n) = start.filter(|_| count > 0) {
            for (i, c) in num.take_while(|(i, _)| *i - n < count) {
                result.coefficients.resize_with(i - n, || field.zero());
                result.coefficients.push(c);
            }
            let dense = Dense { field: &field };
            for (d, d0, den, power) in factors {
                let tail: Vec<_> = den
                    .map(|(i, a)| (i - d, a))
                    .take_while(|(i, _)| *i < count)
                    .filter(|(_, a)| !field.is_zero(a))
                    .collect();
                let inverse = (!field.is_one(&d0)).then(|| field.inv(&d0));
                if tail.is_empty() && inverse.is_none() {
                    continue;
                }
                // Sparse divisions cost O(count * tail.len()) each. Switch to
                // binary powering of the truncated reciprocal when repeating
                // them would cost more than a dense series multiplication.
                if power == 1 || (!tail.is_empty() && power <= count / tail.len()) {
                    for _ in 0..power {
                        dense.divide_series_unit(
                            &mut result.coefficients,
                            count,
                            inverse.as_ref(),
                            &tail,
                        );
                    }
                } else {
                    let mut reciprocal = result.one();
                    dense.divide_series_unit(
                        &mut reciprocal.coefficients,
                        count,
                        inverse.as_ref(),
                        &tail,
                    );
                    result = result * &reciprocal.npow(power);
                }
            }
            if stride > 1 && result.coefficients.len() > 1 {
                result.change_ramification(stride);
            }
            result.truncate();
        }
        result.shift = shift.try_into().map_err(|_| OrderOverflow)?;
        result.order = order;
        result.ramification = stride;
        Ok(result)
    }

    fn scale_quotient(self, scale: &F::Element) -> Self {
        if self.field.is_one(scale) {
            self
        } else {
            self.mul_coeff(scale)
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::prelude::*;

    #[test]
    fn rescale_with_parameters() {
        let vars = [symbol!("x"), symbol!("a")];
        let f: RationalPolynomial<Z> =
            parse!("x/(x-a)").to_rational_polynomial(&Q, &Z, vars.clone());
        let a = parse!("a").to_rational_polynomial(&Q, &Z, vars.clone());
        let scale: RationalPolynomial<Z> =
            parse!("2*a").to_rational_polynomial(&Q, &Z, vars.clone());
        let s = f
            .series_with_parameters(0, &a, 2)
            .unwrap()
            .rescale(scale)
            .unwrap();
        let half = parse!("1/2").to_rational_polynomial(&Q, &Z, vars);
        assert_eq!(s.coefficient((-1).into()), Some(half));
    }

    #[test]
    fn rescale_laurent_expansion() {
        let expr = parse!("3*d/((d-4)^3*(d-2))");
        let f: RationalPolynomial<Z> = expr.to_rational_polynomial(&Q, &Z, None);
        let g: FactorizedRationalPolynomial<Z> =
            expr.to_factorized_rational_polynomial(&Q, &Z, None);
        let expected: RationalPolynomial<Z> =
            parse!("3*(4-2*t)/((-2*t)^3*(2-2*t))").to_rational_polynomial(&Q, &Z, None);
        for depth in [
            SeriesDepth::absolute((5, 2)),
            SeriesDepth::relative(4),
            SeriesDepth::absolute(-4),
        ] {
            let s = f.series(0, 4, depth.clone()).unwrap().rescale(-2).unwrap();
            assert_eq!(s.get_expansion_point(), 0);
            assert_eq!(
                s,
                g.series(0, 4, depth.clone()).unwrap().rescale(-2).unwrap()
            );
            let reference = expected.series(0, 0, depth).unwrap();
            assert_eq!(s.absolute_order(), reference.absolute_order());
            assert_eq!(s.with_variable(symbol!("t")), reference);
        }
        assert_eq!(
            f.series(0, 4, 2).unwrap().rescale(0),
            Err(super::SeriesOperationError::ZeroScale)
        );
    }

    #[test]
    fn rescale_in_positive_characteristic_and_series_division() {
        let field = Zp::new(5);
        let f: RationalPolynomial<Z> = parse!("1/(x^5-1)").to_rational_polynomial(&Q, &Z, None);
        let s = f
            .to_finite_field(&field)
            .series(0, field.one(), 2)
            .unwrap()
            .rescale(field.to_element(2))
            .unwrap();
        assert_eq!(s.coefficient((-5).into()), Some(field.to_element(3)));
        assert_eq!(
            s.inv().unwrap().coefficient(5.into()),
            Some(field.to_element(2))
        );
        assert!((&s / &s).is_one());
        let other = Zp::new(7);
        let t = f
            .to_finite_field(&other)
            .series(0, other.zero(), 2)
            .unwrap();
        assert_eq!(
            s.try_div(&t),
            Err(super::SeriesOperationError::IncompatibleSeries)
        );
    }

    #[test]
    fn laurent_precision() {
        let f: RationalPolynomial<Z> =
            parse!("1/(x*(1-x^2))").to_rational_polynomial(&Q, &Z, [symbol!("a"), symbol!("x")]);
        let s = f.series(1, 0, (5, 2)).unwrap();
        assert_eq!(s.absolute_order(), 3);
        assert_eq!(s.coefficient((-1).into()), Some(1.into()));
        assert_eq!(s.coefficient((1, 2).into()), Some(0.into()));
        assert_eq!(s.coefficient(1.into()), Some(1.into()));
        assert_eq!(s.coefficient(3.into()), None);
        let empty = f.series(1, 0, -3).unwrap();
        assert!(empty.is_zero());
        assert_eq!(empty.absolute_order(), -2);
    }

    #[test]
    fn shifted_pole_in_positive_characteristic() {
        // In characteristic five, x^5 - 1 = (x - 1)^5 despite vanishing derivatives.
        let field = Zp::new(5);
        let expr = parse!("(x+1)/(x^5-1)");
        let f: RationalPolynomial<Z> = expr.to_rational_polynomial(&Q, &Z, None);
        let g: FactorizedRationalPolynomial<Z> =
            expr.to_factorized_rational_polynomial(&Q, &Z, None);
        let s = f
            .to_finite_field(&field)
            .series(0, field.one(), -3)
            .unwrap();
        assert_eq!(s.coefficient((-5).into()), Some(field.to_element(2)));
        assert_eq!(s.coefficient((-4).into()), Some(field.one()));
        assert_eq!(
            s,
            g.to_finite_field(&field)
                .series(0, field.one(), -3)
                .unwrap()
        );
    }

    #[test]
    fn large_factor_multiplicities() {
        // Both powers exceed the polynomial exponent type. Only three terms are needed.
        let mut f: FactorizedRationalPolynomial<Z> =
            parse!("1/(x*(x-1))").to_factorized_rational_polynomial(&Q, &Z, None);
        for (_, power) in &mut f.denominators {
            *power = 1_000_000;
        }
        let s = f.series(0, 0, SeriesDepth::relative(3)).unwrap();
        assert_eq!(s.get_trailing_exponent(), -1_000_000);
        assert_eq!(s.absolute_order(), -999_997);
        assert_eq!(
            s.coefficient((-999_998).into()),
            Some(500_000_500_000i64.into())
        );
    }
}
