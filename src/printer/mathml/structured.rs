//! Preview terms of polynomials and series in MathML.
use super::*;
use crate::{
    domains::{Ring, SelfRing, rational_polynomial::RationalPolynomial},
    poly::{
        Exponent, MonomialOrder, PositiveExponent, polynomial::MultivariatePolynomial,
        series::Series, univariate::UnivariatePolynomial,
    },
};

impl AtomView<'_> {
    pub(crate) fn write_mathml_coefficient<W: std::fmt::Write>(
        self,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<bool, std::fmt::Error> {
        if self.suppress_mathml_unit(state, f)? {
            return Ok(true);
        }
        let mut body = String::new();
        self.format_mathml(&mut body, opts, PrintState::new())?;
        self.write_mathml_body(state, body, f)?;
        Ok(false)
    }

    pub(crate) fn suppress_mathml_unit(
        self,
        state: PrintState,
        f: &mut impl std::fmt::Write,
    ) -> Result<bool, std::fmt::Error> {
        if state.suppress_one && self.is_one() {
            if state.in_sum {
                f.write_str("<mo form=\"infix\">+</mo>")?;
            }
            return Ok(true);
        }
        if state.suppress_one && self == Atom::num(-1).as_view() {
            f.write_str(if state.in_sum {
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
        state: PrintState,
        mut body: String,
        f: &mut impl std::fmt::Write,
    ) -> std::fmt::Result {
        let fence = state.in_product
            && (matches!(self, AtomView::Add(_)) || self.mathml_complex_coefficient());
        if state.in_sum && (fence || Renderer::leading_minus(self, &body).is_none()) {
            f.write_str("<mo form=\"infix\">+</mo>")?;
        }
        if state.in_sum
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
    /// Expansion paths are relative to this selection. The page layout
    /// setting does not affect the arrangement of polynomial or series terms.
    fn page(
        &self,
        opts: &PrintOptions,
        path: &[usize],
        page: &MathMlPageOptions<'_>,
    ) -> Option<MathMlPage>;

    /// A short name for the kind of object, such as `"Polynomial"`.
    fn kind(&self) -> &'static str;
}

impl<R: Ring, E: Exponent, O: MonomialOrder> AlgebraicMathMl for MultivariatePolynomial<R, E, O> {
    fn kind(&self) -> &'static str {
        "Polynomial"
    }
    fn page(
        &self,
        opts: &PrintOptions,
        path: &[usize],
        page: &MathMlPageOptions<'_>,
    ) -> Option<MathMlPage> {
        if !path.is_empty() {
            return None;
        }
        self.legacy_page(opts, page)
    }
}

impl<R: Ring> AlgebraicMathMl for UnivariatePolynomial<R> {
    fn kind(&self) -> &'static str {
        "Polynomial"
    }
    fn page(
        &self,
        opts: &PrintOptions,
        path: &[usize],
        page: &MathMlPageOptions<'_>,
    ) -> Option<MathMlPage> {
        if !path.is_empty() {
            return None;
        }
        self.legacy_page(opts, page)
    }
}

impl<R: Ring> AlgebraicMathMl for Series<R> {
    fn kind(&self) -> &'static str {
        "Series"
    }
    fn page(
        &self,
        opts: &PrintOptions,
        path: &[usize],
        page: &MathMlPageOptions<'_>,
    ) -> Option<MathMlPage> {
        if !path.is_empty() {
            return None;
        }
        self.legacy_page(opts, page)
    }
}

impl<R: Ring, E: PositiveExponent> AlgebraicMathMl for RationalPolynomial<R, E> {
    fn kind(&self) -> &'static str {
        "Rational polynomial"
    }
    fn page(
        &self,
        opts: &PrintOptions,
        path: &[usize],
        page: &MathMlPageOptions<'_>,
    ) -> Option<MathMlPage> {
        let plain = MathMlPageOptions::new().start(page.start).limit(page.limit);
        if let Some((part, rest)) = path.split_first() {
            return match part {
                0 => self.numerator.page(opts, rest, &plain),
                1 => self.denominator.page(opts, rest, &plain),
                _ => None,
            };
        }
        self.legacy_page(opts, page)
    }
}
