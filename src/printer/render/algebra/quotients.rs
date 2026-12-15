//! Format factored denominators and partial fractions without expanding them.
use super::*;
use crate::domains::{
    Field,
    factorized_rational_polynomial::{
        FactorizedRationalPolynomial, FactorizedRationalPolynomialField,
    },
    partial_fraction::{PartialFraction, PartialFractionRing},
};

impl<P: Printer, R: Ring, X: PositiveExponent> PrintableRing<P>
    for FactorizedRationalPolynomialField<R, X>
where
    Self: Ring<Element = FactorizedRationalPolynomial<R, X>>,
    FactorizedRationalPolynomial<R, X>: Printable<P>,
{
    fn print_element(&self, value: &Self::Element, p: &mut P) -> PrintResult<P> {
        value.print_to(p)
    }
}

impl<'s, E, R: PrintableRing<RenderSession<'s, E>>, X: PositiveExponent>
    Printable<RenderSession<'s, E>> for FactorizedRationalPolynomial<R, X>
{
    fn print_to(&self, p: &mut RenderSession<'s, E>) -> PrintResult<RenderSession<'s, E>> {
        self.print_with(p, R::print_element)
    }
}

impl<'s, E> RenderSession<'s, E> {
    fn powered_factor(
        &mut self,
        index: usize,
        power: usize,
        base: impl FnOnce(&mut Self) -> PrintResult<Self>,
    ) -> PrintResult<Self> {
        if power == 1 {
            return self.child(index, PrintRole::Factor, base);
        }
        self.visit()?;
        let math = self.options.mode.is_mathml();
        if math {
            self.out.write_str("<msup>")?;
        }
        self.child(index, PrintRole::PowerBase, base)?;
        if math {
            write!(self.out, "<mn>{power}</mn></msup>")?;
        } else if let Some((open, close)) = AtomPrinter::exponent_delimiters(self.opts, || true) {
            write!(self.out, "{open}{power}{close}")?;
        } else {
            Script::Super.write_integer(&power.to_string(), &mut self.out)?;
        }
        Ok(Printed::shown(()))
    }

    fn factor_separator(&mut self) -> fmt::Result {
        if !self.opts.mode.is_latex() {
            self.times()?;
        }
        Ok(())
    }
}

impl<R: Ring, X: PositiveExponent> AlgebraicSource for FactorizedRationalPolynomial<R, X> {
    type Coefficients = R;
    fn print_with<'s, E>(
        &self,
        p: &mut RenderSession<'s, E>,
        emit: impl Fn(&R, &R::Element, &mut RenderSession<'s, E>) -> PrintResult<RenderSession<'s, E>>
        + Copy,
    ) -> PrintResult<RenderSession<'s, E>> {
        let ring = self.numerator.ring();
        if ring.is_zero(&self.numer_coeff) || self.numerator.is_zero() {
            return crate::domains::integer::Integer::zero().print_to(p);
        }
        let scalar = !ring.is_one(&self.denom_coeff);
        let factors = self.denominators.len() + usize::from(scalar);
        let math = p.options.mode.is_mathml();
        if p.opts.explicit_rational_polynomial && !math {
            if p.frame.signed {
                p.plus()?;
            }
            if !ring.is_one(&self.numer_coeff) {
                p.write_char('[')?;
                p.child(0, PrintRole::Numerator, |p| {
                    emit(ring, &self.numer_coeff, p)
                })?;
                p.write_str("]*")?;
            }
            p.write_char('[')?;
            p.child(1, PrintRole::Numerator, |p| {
                self.numerator.print_with(p, emit)
            })?;
            if scalar {
                p.write_char(',')?;
                p.child(2, PrintRole::Denominator, |p| {
                    emit(ring, &self.denom_coeff, p)
                })?;
                p.write_str(",1")?;
            }
            for (i, (d, power)) in self.denominators.iter().enumerate() {
                p.write_char(',')?;
                p.child(i + 3, PrintRole::Denominator, |p| d.print_with(p, emit))?;
                write!(p, ",{power}")?;
            }
            p.write_char(']')?;
            return Ok(Printed::shown(()));
        }
        let magnitude = p
            .options
            .mode
            .fraction_magnitude(factors > 0 && p.frame.signed, || {
                ring.negative_magnitude(&self.numer_coeff)
            });
        let coeff = magnitude.as_ref().unwrap_or(&self.numer_coeff);
        let numerator = |p: &mut RenderSession<'s, E>| {
            if ring.is_one(coeff) {
                return self.numerator.print_with(p, emit);
            }
            if self.numerator.is_one() {
                return emit(ring, coeff, p);
            }
            let group = matches!(p.frame.parent, Parent::Power);
            p.begin_sum(group, false)?;
            p.term(
                0,
                true,
                group,
                |p| emit(ring, coeff, p),
                |p, omit| {
                    if !omit {
                        p.factor_separator()?;
                    }
                    p.child(1, PrintRole::Factor, |p| self.numerator.print_with(p, emit))?;
                    Ok(())
                },
            )?;
            p.end_sum(group)?;
            Ok(Printed::shown(()))
        };
        if factors == 0 {
            return numerator(p);
        }
        p.quotient(magnitude.is_some(), numerator, |p| {
            if self.denominators.is_empty() {
                return emit(ring, &self.denom_coeff, p);
            }
            if factors == 1 && self.denominators[0].1 == 1 {
                return self.denominators[0].0.print_with(p, emit);
            }
            let group = factors > 1 && matches!(p.frame.parent, Parent::Power);
            p.begin_sum(group, false)?;
            let range = p.range(factors);
            let mut end = range.start;
            let before = p.out.remaining;
            for i in range.clone() {
                if i > range.start {
                    p.factor_separator()?;
                }
                if scalar && i == 0 {
                    p.child(i, PrintRole::Factor, |p| emit(ring, &self.denom_coeff, p))?;
                } else {
                    let (base, power) = &self.denominators[i - usize::from(scalar)];
                    p.powered_factor(i, *power, |p| base.print_with(p, emit))?;
                }
                end = i + 1;
                if p.preview_full(before) {
                    break;
                }
            }
            p.finish_range(range.start, end, factors, "<mo>⁢</mo>")?;
            p.end_sum(group)?;
            Ok(Printed::shown(()))
        })
    }
}

impl<'s, E, F: Field + PrintableRing<RenderSession<'s, E>>> PrintableRing<RenderSession<'s, E>>
    for PartialFractionRing<F>
{
    fn print_element(
        &self,
        value: &PartialFraction<F>,
        p: &mut RenderSession<'s, E>,
    ) -> PrintResult<RenderSession<'s, E>> {
        (self, value).print_with(p, F::print_element)
    }
}

impl<F: Field> AlgebraicSource for (&PartialFractionRing<F>, &PartialFraction<F>) {
    type Coefficients = F;

    fn print_with<'s, E>(
        &self,
        p: &mut RenderSession<'s, E>,
        emit: impl Fn(&F, &F::Element, &mut RenderSession<'s, E>) -> PrintResult<RenderSession<'s, E>>
        + Copy,
    ) -> PrintResult<RenderSession<'s, E>> {
        let (ring, value) = *self;
        let field = ring.field();
        let dense = |coeffs: &[F::Element], p: &mut RenderSession<'s, E>| {
            p.dense(field, ring.variable(), coeffs, emit)
        };
        let poly = value.polynomial_part();
        let fractions = ring.terms_for_display(value);
        if fractions.clone().next().is_none() {
            return dense(poly, p);
        }
        let terms = (!poly.is_empty())
            .then_some((poly, &[][..], 0))
            .into_iter()
            .chain(fractions);
        let total = if p.page.is_some() {
            terms.clone().count()
        } else if terms.clone().nth(1).is_some() {
            usize::MAX
        } else {
            1
        };
        let range = p.range(total);
        let group = total > 1 && matches!(p.frame.parent, Parent::Product | Parent::Power);
        p.visit()?;
        p.begin_sum(group, total > 1)?;
        let mut end = range.start;
        let before = p.out.remaining;
        let limit = p.term_limit();
        for (i, (block, factor, power)) in range.clone().zip(terms.skip(range.start)) {
            if i == limit {
                p.ellipsis(i, group)?;
                break;
            }
            let mut frame = p.frame.child(PrintRole::Term);
            frame.parent = if total == 1 {
                p.frame.parent
            } else {
                Parent::Sum
            };
            frame.signed = i > 0 || (p.frame.signed && !group);
            p.with_frame(i, frame, |p| {
                if power == 0 {
                    return dense(block, p);
                }
                let magnitude = p.options.mode.fraction_magnitude(
                    p.frame.signed && block[1..].iter().all(|x| field.is_zero(x)),
                    || field.negative_magnitude(&block[0]),
                );
                p.quotient(
                    magnitude.is_some(),
                    |p| match &magnitude {
                        Some(c) => emit(field, c, p),
                        None => dense(block, p),
                    },
                    |p| p.powered_factor(0, power, |p| dense(factor, p)),
                )
            })?;
            end = i + 1;
            if p.preview_full(before) {
                break;
            }
        }
        p.finish_range(range.start, end, total, PLUS)?;
        p.end_sum(group)?;
        Ok(Printed::shown(()))
    }
}
