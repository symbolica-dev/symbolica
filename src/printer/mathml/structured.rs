//! Preview terms of polynomials and series in MathML.
use super::*;
use crate::domains::SelfRing;

impl AtomView<'_> {
    pub(crate) fn write_mathml_coefficient<W: std::fmt::Write>(
        self,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<bool, std::fmt::Error> {
        let state = Frame::from_legacy(state);
        if self.suppress_mathml_unit(state.clone(), f)? {
            return Ok(true);
        }
        let mut body = String::new();
        self.format_mathml(
            &mut body,
            &RenderOptions::from(opts.clone()).into_mathml(),
            Frame::ROOT,
        )?;
        self.write_mathml_body(state, body, f)?;
        Ok(false)
    }

    pub(crate) fn suppress_mathml_unit(
        self,
        state: Frame,
        f: &mut impl std::fmt::Write,
    ) -> Result<bool, std::fmt::Error> {
        if state.position.unit && self.is_one() {
            if state.position.signed {
                f.write_str("<mo form=\"infix\">+</mo>")?;
            }
            return Ok(true);
        }
        if state.position.unit && self == Atom::num(-1).as_view() {
            f.write_str(if state.position.signed {
                "<mo form=\"infix\">−</mo>"
            } else {
                "<mo>−</mo>"
            })?;
            return Ok(true);
        }
        Ok(false)
    }

    pub(crate) fn write_mathml_body(
        self,
        state: Frame,
        mut body: String,
        f: &mut impl std::fmt::Write,
    ) -> std::fmt::Result {
        let fence = match state.position.role {
            PrintRole::PowerBase | PrintRole::ScriptBase => {
                state.position.parent.groups_native(self, PrintMode::MathML)
            }
            _ => {
                state.position.product()
                    && (matches!(self, AtomView::Add(_)) || self.mathml_complex_coefficient())
            }
        };
        if state.position.signed && (fence || Renderer::leading_minus(self, &body).is_none()) {
            f.write_str("<mo form=\"infix\">+</mo>")?;
        }
        if state.position.signed
            && !fence
            && let Some(offset) = Renderer::leading_minus(self, &body)
        {
            body.replace_range(
                offset..offset + "<mo>−</mo>".len(),
                "<mo form=\"infix\">−</mo>",
            );
        }
        if fence {
            body = Renderer::fence(body);
        }
        f.write_str(&body)
    }
}

/// Browse a polynomial, rational polynomial or series one page at a time.
/// Pass an empty path to start at the whole value. For a rational polynomial,
/// use `&[0]` for the numerator or `&[1]` for the denominator.
///
/// ```
/// use symbolica::prelude::*;
/// use symbolica::printer::mathml::{AlgebraicMathMl, MathMlPageOptions};
///
/// let p = parse!("x^3 + 2*x^2 + 3*x + 4").to_polynomial::<_, u8>(&Z, [symbol!("x")]);
/// let page = p.page(&PrintOptions::new(), &[], &MathMlPageOptions::new().limit(2)).unwrap();
/// assert_eq!((page.end, page.total), (2, 4));
/// assert_eq!(p.kind(), "Polynomial");
/// ```
pub trait AlgebraicMathMl: SelfRing {
    /// Show a page at `path`, or return `None` if the path does not exist.
    /// Expansion paths are relative to this selection. Layout limits apply to nested terms.
    fn page(
        &self,
        opts: &PrintOptions,
        path: &[usize],
        page: &MathMlPageOptions<'_>,
    ) -> Option<MathMlPage>;

    /// A short name for the kind of object, such as `"Polynomial"`.
    fn kind(&self) -> &'static str;
}
