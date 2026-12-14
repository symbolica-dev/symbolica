//! Streaming layout operations. Operands write into this session only when visible.
use super::*;
use crate::domains::rational::Q;

const FLOW: &str = "<mrow data-symbolica-flow=\"\" style=\"display:flex;flex-wrap:wrap;align-items:baseline;max-width:var(--symbolica-wrap-width,100%);row-gap:.45em\">";

impl<E> RenderSession<'_, E> {
    fn term_limit(&self) -> usize {
        match self.options.mode {
            PrintMode::Symbolica | PrintMode::Latex | PrintMode::Typst => {
                self.options.layout.max_terms.unwrap_or(usize::MAX)
            }
            _ => usize::MAX,
        }
    }

    fn ellipsis(&mut self, index: usize, group: bool) -> fmt::Result {
        if index > 0 || (self.frame.position.signed && !group) {
            self.plus()?;
        }
        self.out.write_str("...")
    }

    pub(super) fn domain<R: Ring>(&mut self, ring: &R) -> fmt::Result {
        if self.frame.position.depth == self.page_depth
            && self.options.print_ring
            && !ring.has_independent_elements()
        {
            if self.options.mode.is_mathml() {
                let mut text = String::new();
                write!(text, "{ring}")?;
                self.out.write_str("<mspace width=\".5em\"/>")?;
                self.out
                    .write_str(&mathml::Renderer::token("mtext", &text))?;
            } else {
                write!(self.out, "{ring}")?;
            }
        }
        Ok(())
    }

    #[inline]
    pub(super) fn times(&mut self) -> fmt::Result {
        if self.options.mode.is_mathml() {
            self.out
                .write_str(&self.options.style.mathml_product(false))
        } else {
            AtomPrinter::multiplication(&mut self.out, self.options)
        }
    }

    // Parentheses consume the outer sign. The first coefficient inside the
    // parentheses starts a fresh sum, regardless of the outer product.
    pub(super) fn begin_sum(&mut self, group: bool, many: bool) -> fmt::Result {
        if group {
            if self.frame.position.signed {
                self.plus()?;
            }
            self.fence(true)?;
        } else if self.options.mode.is_mathml() {
            self.out
                .write_str(if self.frame.position.depth == self.page_depth && many {
                    FLOW
                } else {
                    "<mrow>"
                })?;
        }
        Ok(())
    }
    pub(super) fn end_sum(&mut self, group: bool) -> fmt::Result {
        if group {
            self.fence(false)?;
        } else if self.options.mode.is_mathml() {
            self.out.write_str("</mrow>")?;
        }
        Ok(())
    }

    // A term is a product of a coefficient and zero or more factors. Only
    // the coefficient can consume a sign or omit its unit. The term itself
    // supplies a stable path for its coefficient and factors.
    #[inline(always)]
    pub(super) fn term(
        &mut self,
        index: usize,
        product: bool,
        group: bool,
        emit: impl FnOnce(&mut Self) -> PrintResult<Self>,
        factors: impl FnOnce(&mut Self, bool) -> Result<(), PrintError<E>>,
    ) -> Result<(), PrintError<E>> {
        let term = self.frame.child(PrintRole::Term);
        let mut coefficient = term.child(PrintRole::Coefficient);
        if let Some((&slot, rest)) = self.selection.split_first() {
            if slot == 0 {
                self.focus(coefficient, rest, emit)?;
            }
            return Ok(());
        }
        coefficient.position.signed = index > 0 || (self.frame.position.signed && !group);
        coefficient.position.unit = product;
        coefficient.position.parent = if product {
            Parent::Product
        } else {
            Parent::Sum
        };
        let math = self.options.mode.is_mathml();
        if math {
            self.out.write_str("<mrow>")?;
        }
        self.with_frame(index, coefficient, |p| {
            let omit = p.at_path(0, emit)?.suppressed_unit;
            if product {
                p.frame = term;
                factors(p, omit)?;
            }
            Ok(())
        })?;
        if math {
            self.out.write_str("</mrow>")?;
        }
        Ok(())
    }

    pub(super) fn term_range(&self, total: usize) -> std::ops::Range<usize> {
        if let Some(&i) = self.selection.first() {
            let start = i.min(total.saturating_sub(1));
            return start..start.saturating_add(1).min(total);
        }
        self.range(total)
    }

    // The iterator is positioned at the first requested term. A final None
    // emits the domain annotation or order term after any omission marker.
    #[inline]
    pub(super) fn sum<I: Iterator>(
        &mut self,
        total: usize,
        group: bool,
        many: bool,
        mut terms: I,
        mut term: impl FnMut(&mut Self, usize, Option<I::Item>, usize) -> Result<(), PrintError<E>>,
    ) -> PrintResult<Self> {
        let before = self.out.remaining;
        if let Some((&i, rest)) = self.selection.split_first() {
            if i < total
                && let Some(value) = terms.next()
            {
                self.selection = rest;
                term(self, i, Some(value), before)?;
            }
            return Ok(Printed::shown(()));
        }
        self.begin_sum(group, many)?;
        let range = self.range(total);
        let mut end = range.start;
        let limit = self.term_limit();
        for (i, value) in range.clone().zip(terms) {
            if i == limit {
                self.ellipsis(i, group)?;
                end = i + 1;
                break;
            }
            term(self, i, Some(value), before)?;
            end = i + 1;
            if self.preview_full(before) {
                break;
            }
        }
        self.finish_range(range.start, end.max(1), total.max(1), PLUS)?;
        term(self, end, None, before)?;
        self.end_sum(group)?;
        Ok(Printed::shown(()))
    }

    pub(super) fn order_term(
        &mut self,
        end: usize,
        total: usize,
        group: bool,
        body: impl FnOnce(&mut Self) -> Result<(), PrintError<E>>,
    ) -> Result<(), PrintError<E>> {
        let p = self;
        if p.options.mode.is_mathml() {
            p.out.write_str("<mrow>")?;
        }
        if end > 0 || (p.frame.position.signed && !group) {
            p.plus()?;
        }
        let (open, close) = match p.options.mode {
            PrintMode::MathML => (
                "<mi>𝒪</mi><mo>⁡</mo><mrow><mo>(</mo>",
                "<mo>)</mo></mrow></mrow>",
            ),
            PrintMode::Latex => (r"\mathcal{O}\left(", r"\right)"),
            _ => ("𝒪(", ")"),
        };
        p.out.write_str(open)?;
        let order_index = if p.page.is_some() { total } else { end };
        p.child(order_index, PrintRole::Argument, body)?;
        p.out.write_str(close)?;
        Ok(())
    }

    #[inline]
    pub(super) fn begin_power(&mut self) -> fmt::Result {
        if self.options.mode.is_mathml() {
            self.out.write_str("<msup>")?;
        }
        Ok(())
    }

    // A cached variable label may already include the opening delimiter.
    #[inline]
    pub(super) fn integer_power(
        &mut self,
        power: impl fmt::Display,
        delimiters: Option<(&str, &str)>,
        opened: bool,
    ) -> fmt::Result {
        if self.options.mode.is_mathml() {
            write!(self.out, "<mn>{power}</mn></msup>")
        } else if let Some((open, close)) = delimiters {
            if !opened {
                self.out.write_str(open)?;
            }
            write!(self.out, "{power}")?;
            if !close.is_empty() {
                self.out.write_str(close)?;
            }
            Ok(())
        } else {
            Script::Super.write_integer(&power.to_string(), &mut self.out)
        }
    }

    pub(super) fn rational_power(
        &mut self,
        index: usize,
        e: &Rational,
    ) -> Result<(), PrintError<E>> {
        if self.options.mode.is_mathml() {
            self.out.write_str("<mrow>")?;
            self.child(index, PrintRole::Exponent, |p| Q.print_element(e, p))?;
            self.out.write_str("</mrow></msup>")?;
        } else {
            AtomPrinter::rational_exponent(e, self.options, Frame::ROOT, &mut self.out)?;
        }
        Ok(())
    }

    pub(super) fn finish_product(&mut self, start: usize, end: usize, total: usize) -> fmt::Result {
        self.finish_range(start, end, total, &self.options.style.mathml_product(false))
    }
}
