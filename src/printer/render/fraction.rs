//! Format fractions over arbitrary rings and quotients of polynomials.
use super::*;
use crate::domains::rational::{Fraction, FractionField};
use numerica::printer::composite::Operand;

impl<'a, E, R: PrintableRing<RenderSession<'a, E>>> PrintableRing<RenderSession<'a, E>>
    for FractionField<R>
where
    Self: Ring<Element = Fraction<R>>,
{
    fn print_element(
        &self,
        value: &Fraction<R>,
        p: &mut RenderSession<'a, E>,
    ) -> PrintResult<RenderSession<'a, E>> {
        let ring = self.ring();
        p.fraction(
            value,
            |x| ring.is_one(x),
            |x| ring.negative_magnitude(x),
            |x, p| ring.print_element(x, p),
        )
    }
}

impl<'a, E, R: Ring> Printable<RenderSession<'a, E>> for Fraction<R>
where
    R::Element: SelfRing + Printable<RenderSession<'a, E>>,
{
    fn print_to(&self, p: &mut RenderSession<'a, E>) -> PrintResult<RenderSession<'a, E>> {
        p.fraction(
            self,
            SelfRing::is_one,
            SelfRing::negative_magnitude,
            Printable::print_to,
        )
    }
}

impl<'a, E> RenderSession<'a, E> {
    fn fraction<R: Ring>(
        &mut self,
        value: &Fraction<R>,
        is_one: impl FnOnce(&R::Element) -> bool,
        negative_magnitude: impl FnOnce(&R::Element) -> Option<R::Element>,
        emit: impl Fn(&R::Element, &mut Self) -> PrintResult<Self>,
    ) -> PrintResult<Self> {
        let numerator = value.numerator_ref();
        if is_one(value.denominator_ref()) {
            return emit(numerator, self);
        }
        let magnitude = self
            .options
            .mode
            .fraction_magnitude(self.frame.position.signed, || negative_magnitude(numerator));
        self.quotient(
            magnitude.is_some(),
            |p| emit(magnitude.as_ref().unwrap_or(numerator), p),
            |p| emit(value.denominator_ref(), p),
        )
    }

    pub(super) fn quotient(
        &mut self,
        negative: bool,
        numerator: impl FnOnce(&mut RenderSession<'a, E>) -> PrintResult<RenderSession<'a, E>>,
        denominator: impl FnOnce(&mut RenderSession<'a, E>) -> PrintResult<RenderSession<'a, E>>,
    ) -> PrintResult<RenderSession<'a, E>> {
        self.visit()?;
        if let Some((&index, rest)) = self.selection.split_first() {
            return match index {
                0 => self.focus(self.frame.child(PrintRole::Numerator), rest, numerator),
                1 => self.focus(self.frame.child(PrintRole::Denominator), rest, denominator),
                _ => Ok(Printed::shown(())),
            };
        }
        self.options.mode.write_quotient(
            self,
            self.frame.position.signed,
            negative,
            matches!(self.frame.position.parent, Parent::Power)
                || self.frame.position.role == PrintRole::Exponent,
            |p, position| {
                p.with_frame(
                    0,
                    p.frame.operand(PrintRole::Numerator, position),
                    numerator,
                )
            },
            |p, position| {
                p.with_frame(
                    1,
                    p.frame.operand(PrintRole::Denominator, position),
                    denominator,
                )
            },
        )
    }
}

impl Frame {
    fn operand(&self, role: PrintRole, position: Operand) -> Self {
        let mut frame = self.child(role);
        match position {
            Operand::Free => (),
            Operand::Product { signed } => {
                frame.position.parent = Parent::Product;
                frame.position.signed = signed;
            }
            Operand::Power => frame.position.parent = Parent::Power,
        }
        frame
    }
}
