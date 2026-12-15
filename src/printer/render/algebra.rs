//! Print polynomials, quotients and series with shared coefficient and variable formatting.
use super::*;
mod quotients;
use crate::{
    domains::{
        rational::Q,
        rational_polynomial::{RationalPolynomial, RationalPolynomialField},
    },
    poly::{
        Exponent, MonomialOrder, PolyVariable, PositiveExponent,
        polynomial::{MultivariatePolynomial, PolynomialRing},
        series::Series,
        univariate::{UnivariatePolynomial, UnivariatePolynomialRing},
    },
};

impl<P: Printer, R: Ring, X: Exponent> PrintableRing<P> for PolynomialRing<R, X>
where
    MultivariatePolynomial<R, X>: Printable<P>,
{
    fn print_element(&self, e: &Self::Element, p: &mut P) -> PrintResult<P> {
        e.print_to(p)
    }
}

impl<P: Printer, R: Ring> PrintableRing<P> for UnivariatePolynomialRing<R>
where
    UnivariatePolynomial<R>: Printable<P>,
{
    fn print_element(&self, e: &Self::Element, p: &mut P) -> PrintResult<P> {
        e.print_to(p)
    }
}

impl<P: Printer, R: Ring, X: PositiveExponent> PrintableRing<P> for RationalPolynomialField<R, X>
where
    Self: Ring<Element = RationalPolynomial<R, X>>,
    RationalPolynomial<R, X>: Printable<P>,
{
    fn print_element(&self, e: &Self::Element, p: &mut P) -> PrintResult<P> {
        e.print_to(p)
    }
}

impl<'s, E, R: PrintableRing<RenderSession<'s, E>>, X: Exponent, O: MonomialOrder>
    Printable<RenderSession<'s, E>> for MultivariatePolynomial<R, X, O>
{
    fn print_to(&self, p: &mut RenderSession<'s, E>) -> PrintResult<RenderSession<'s, E>> {
        self.print_with(p, R::print_element)
    }
}

impl<R: Ring, X: Exponent, O: MonomialOrder> AlgebraicSource for MultivariatePolynomial<R, X, O> {
    type Coefficients = R;

    fn print_with<'s, E>(
        &self,
        p: &mut RenderSession<'s, E>,
        emit: impl Fn(&R, &R::Element, &mut RenderSession<'s, E>) -> PrintResult<RenderSession<'s, E>>,
    ) -> PrintResult<RenderSession<'s, E>> {
        // Seek before mapping. Skipping a mapped iterator may still visit
        // all preceding terms on a late page.
        let terms =
            |start| (start..self.nterms()).map(|i| (&self.coefficients[i], self.exponents(i)));
        p.print_terms(
            self.ring(),
            self.variables(),
            self.nterms(),
            terms,
            (X::zero(), X::one()),
            emit,
        )
    }
}

impl<'s, E, R: PrintableRing<RenderSession<'s, E>>> Printable<RenderSession<'s, E>>
    for UnivariatePolynomial<R>
{
    fn print_to(&self, p: &mut RenderSession<'s, E>) -> PrintResult<RenderSession<'s, E>> {
        self.print_with(p, R::print_element)
    }
}

impl<R: Ring> AlgebraicSource for UnivariatePolynomial<R> {
    type Coefficients = R;

    fn print_with<'s, E>(
        &self,
        p: &mut RenderSession<'s, E>,
        emit: impl Fn(&R, &R::Element, &mut RenderSession<'s, E>) -> PrintResult<RenderSession<'s, E>>,
    ) -> PrintResult<RenderSession<'s, E>> {
        p.dense(
            self.coefficient_ring(),
            self.get_vars_ref(),
            self.coefficients(),
            emit,
        )
    }
}

impl<'s, E> RenderSession<'s, E> {
    // A page counts nonzero terms, while exponents use coefficient slots.
    // Seek directly in dense data, or from the nearer end when there are gaps.
    fn nonzero_terms<'b, R: Ring>(
        &self,
        ring: &'b R,
        coefficients: &'b [R::Element],
    ) -> (
        Option<usize>,
        impl Iterator<Item = (usize, &'b R::Element)> + Clone + use<'b, R, E>,
    ) {
        let terms = |start| {
            coefficients
                .iter()
                .enumerate()
                .skip(start)
                .filter(move |(_, c)| !ring.is_zero(c))
        };
        if self.page.is_none() {
            return (None, terms(0));
        }
        let count = coefficients.iter().filter(|c| !ring.is_zero(c)).count();
        let start = self.range(count).start;
        let slot = if start == 0 || count == coefficients.len() {
            start
        } else if start < count / 2 {
            terms(0).nth(start).unwrap().0
        } else {
            terms(0).nth_back(count - 1 - start).unwrap().0
        };
        (Some(count), terms(slot))
    }

    fn dense<R: Ring>(
        &mut self,
        ring: &R,
        variable: &PolyVariable,
        coefficients: &[R::Element],
        emit: impl Fn(&R, &R::Element, &mut Self) -> PrintResult<Self>,
    ) -> PrintResult<Self> {
        let (total, terms) = self.nonzero_terms(ring, coefficients);
        let mut terms = terms.map(|(i, c)| (c, [i]));
        // Two terms suffice to choose parentheses. Keep them so that even a
        // long run of zero coefficients is scanned only once in text output.
        let first = terms.next();
        let second = terms.next();
        let count = total.unwrap_or(match (&first, &second) {
            (None, _) => 0,
            (_, None) => 1,
            _ => usize::MAX,
        });
        let terms = first.into_iter().chain(second).chain(terms);
        self.print_terms(
            ring,
            std::slice::from_ref(variable),
            count,
            |_| terms,
            (0, 1),
            emit,
        )
    }

    fn term_limit(&self) -> usize {
        match self.options.mode {
            PrintMode::Symbolica | PrintMode::Latex | PrintMode::Typst => {
                self.options.layout.max_terms.unwrap_or(usize::MAX)
            }
            _ => usize::MAX,
        }
    }

    fn ellipsis(&mut self, index: usize, group: bool) -> fmt::Result {
        if index > 0 || (self.frame.signed && !group) {
            self.plus()?;
        }
        self.out.write_str("...")
    }

    // Sparse polynomials lend an exponent slice. Dense univariates supply
    // their degree as a single-element array. Neither needs a converted copy.
    fn print_terms<'a, R: Ring, X: fmt::Display + Eq, Powers: AsRef<[X]>, I>(
        &mut self,
        ring: &R,
        variables: &[PolyVariable],
        total: usize,
        terms_from: impl FnOnce(usize) -> I,
        (zero, one): (X, X),
        emit: impl Fn(&R, &R::Element, &mut RenderSession<'s, E>) -> PrintResult<RenderSession<'s, E>>,
    ) -> PrintResult<RenderSession<'s, E>>
    where
        R::Element: 'a,
        I: Iterator<Item = (&'a R::Element, Powers)> + Clone,
    {
        if total == 0 {
            return crate::domains::integer::Integer::zero().print_to(self);
        }
        let annotation =
            self.frame.depth == 0 && self.opts.print_ring && !ring.has_independent_elements();
        let range = self.range(total);
        let terms = terms_from(range.start);
        let many = total > 1;
        let mut compound = many || annotation;
        if !compound {
            let (value, powers) = terms.clone().next().unwrap();
            let mut nonzero = powers.as_ref().iter().filter(|&x| *x != zero);
            // A constant is its coefficient. It introduces no new operator
            // and carries the outer request to omit a unit unchanged.
            let Some(first) = nonzero.next() else {
                return emit(ring, value, self);
            };
            if matches!(self.frame.parent, Parent::Power) {
                compound = (self.frame.role == PrintRole::PowerBase && *first != one)
                    || nonzero.next().is_some()
                    || !ring.is_one(value);
            }
        }
        self.visit()?;
        let group = compound && matches!(self.frame.parent, Parent::Product | Parent::Power);
        self.begin_sum(group, many)?;
        let mut labels = Labels::new(self, variables);
        let delimiters = AtomPrinter::exponent_delimiters(self.opts, || true);
        let mut end = range.start;
        let math = self.opts.mode.is_mathml();
        let before = self.out.remaining;
        let limit = self.term_limit();
        for (i, (coefficient, powers)) in range.clone().zip(terms) {
            if i == limit {
                self.ellipsis(i, group)?;
                break;
            }
            let powers = powers.as_ref();
            let product = powers.iter().any(|x| *x != zero);
            self.term(
                i,
                product,
                group,
                |p| emit(ring, coefficient, p),
                |p, mut omit| {
                    for (j, e) in powers.iter().enumerate() {
                        if *e == zero {
                            continue;
                        }
                        if math && p.preview_full(before) {
                            if !omit {
                                p.times()?;
                            }
                            p.omission("Remaining factors exceed preview size", j + 1)?;
                            break;
                        }
                        let powered = *e != one;
                        if let Labels::Dense(names) = &labels
                            && let Some(label) = &names[j]
                        {
                            p.out.write_str(label.factor(omit, powered))?;
                        } else {
                            if !omit && !p.opts.mode.is_latex() {
                                p.times()?;
                            }
                            if math && powered {
                                p.out.write_str("<msup>")?;
                            }
                            p.variable(&variables[j], powered, j + 1, &mut labels)?;
                            if powered
                                && !math
                                && let Some((open, _)) = delimiters
                            {
                                p.out.write_str(open)?;
                            }
                        }
                        omit = false;
                        if powered {
                            if math {
                                write!(p.out, "<mn>{e}</mn></msup>")?;
                            } else if let Some((_, close)) = delimiters {
                                write!(p.out, "{e}")?;
                                if !close.is_empty() {
                                    p.out.write_str(close)?;
                                }
                            } else {
                                Script::Super.write_integer(&e.to_string(), &mut p.out)?;
                            }
                        }
                    }
                    Ok(())
                },
            )?;
            end = i + 1;
            if self.preview_full(before) {
                break;
            }
        }
        self.finish_range(range.start, end, total, PLUS)?;
        self.domain(ring)?;
        self.end_sum(group)?;
        Ok(Printed::shown(()))
    }
}

impl<'s, E, R: PrintableRing<RenderSession<'s, E>>> Printable<RenderSession<'s, E>> for Series<R> {
    fn print_to(&self, p: &mut RenderSession<'s, E>) -> PrintResult<RenderSession<'s, E>> {
        self.print_with(p, R::print_element)
    }
}

impl<R: Ring> AlgebraicSource for Series<R> {
    type Coefficients = R;

    fn print_with<'s, E>(
        &self,
        p: &mut RenderSession<'s, E>,
        emit: impl Fn(&R, &R::Element, &mut RenderSession<'s, E>) -> PrintResult<RenderSession<'s, E>>,
    ) -> PrintResult<RenderSession<'s, E>> {
        p.visit()?;
        let math = p.opts.mode.is_mathml();
        let ring = self.get_field();
        let offset = self.display_offset();
        let shifted = offset.is_some();
        let mut labels = Labels::new(p, std::slice::from_ref(self.get_vars_ref()));
        let mut power = |p: &mut RenderSession<'s, E>, e: &Rational| -> Result<(), PrintError<E>> {
            let powered = !e.is_one();
            if math && powered {
                p.out.write_str("<msup>")?;
            }
            if shifted {
                p.fence(true)?;
            }
            p.variable(self.get_vars_ref(), !shifted && powered, 1, &mut labels)?;
            if let Some(point) = &offset {
                let mut offset = p.frame.child(PrintRole::ExpansionPoint);
                offset.signed = true;
                offset.parent = Parent::Sum;
                p.with_frame(2, offset, |p| emit(ring, point, p))?;
                p.fence(false)?;
            }
            if powered {
                if math {
                    p.out.write_str("<mrow>")?;
                    p.child(3, PrintRole::Exponent, |p| Q.print_element(e, p))?;
                    p.out.write_str("</mrow></msup>")?;
                } else {
                    AtomPrinter::rational_exponent(e, p.opts, PrintState::new(), &mut p.out)?;
                }
            }
            Ok(())
        };
        let (total, terms) = p.nonzero_terms(ring, self.coefficients());
        let total = total.unwrap_or(usize::MAX);
        let range = p.range(total);
        let mut end = range.start;
        let group = matches!(p.frame.parent, Parent::Product | Parent::Power);
        p.begin_sum(group, total != 0)?;
        let before = p.out.remaining;
        let limit = p.term_limit();
        for (i, (slot, c)) in range.clone().zip(terms) {
            if i == limit {
                p.ellipsis(i, group)?;
                end = i + 1;
                break;
            }
            let exponent = self.get_exponent(slot);
            let product = !exponent.is_zero();
            p.term(
                i,
                product,
                group,
                |p| emit(ring, c, p),
                |p, omit| {
                    if !omit {
                        p.times()?;
                    }
                    power(p, &exponent)
                },
            )?;
            end = i + 1;
            if p.preview_full(before) {
                break;
            }
        }
        p.finish_range(range.start, end.max(1), total.max(1), PLUS)?;
        if math {
            p.out.write_str("<mrow>")?;
        }
        if end > 0 || (p.frame.signed && !group) {
            p.plus()?;
        }
        let (open, close) = match p.opts.mode {
            PrintMode::MathML => (
                "<mi>𝒪</mi><mo>⁡</mo><mrow><mo>(</mo>",
                "<mo>)</mo></mrow></mrow>",
            ),
            PrintMode::Latex => (r"\mathcal{O}\left(", r"\right)"),
            _ => ("𝒪(", ")"),
        };
        p.out.write_str(open)?;
        let order_index = if p.page.is_some() { total } else { end };
        p.child(order_index, PrintRole::Argument, |p| {
            power(p, &self.absolute_order())
        })?;
        p.out.write_str(close)?;
        p.end_sum(group)?;
        Ok(Printed::shown(()))
    }
}

impl<'s, E, R: PrintableRing<RenderSession<'s, E>>, X: PositiveExponent>
    Printable<RenderSession<'s, E>> for RationalPolynomial<R, X>
{
    fn print_to(&self, p: &mut RenderSession<'s, E>) -> PrintResult<RenderSession<'s, E>> {
        self.print_with(p, R::print_element)
    }
}

impl<R: Ring, X: PositiveExponent> AlgebraicSource for RationalPolynomial<R, X> {
    type Coefficients = R;

    fn print_with<'s, E>(
        &self,
        p: &mut RenderSession<'s, E>,
        emit: impl Fn(&R, &R::Element, &mut RenderSession<'s, E>) -> PrintResult<RenderSession<'s, E>>
        + Copy,
    ) -> PrintResult<RenderSession<'s, E>> {
        if p.opts.explicit_rational_polynomial && !p.opts.mode.is_mathml() {
            if p.frame.signed {
                p.plus()?;
            }
            if self.numerator.is_zero() {
                p.out.write_char('0')?;
            } else {
                p.out.write_char('[')?;
                p.child(0, PrintRole::Numerator, |p| {
                    self.numerator.print_with(p, emit)
                })?;
                if !self.denominator.is_one() {
                    p.out.write_char(',')?;
                    p.child(1, PrintRole::Denominator, |p| {
                        self.denominator.print_with(p, emit)
                    })?;
                }
                p.out.write_char(']')?;
            }
            return Ok(Printed::shown(()));
        }
        if self.denominator.is_one() {
            return self.numerator.print_with(p, emit);
        }
        let result = p.quotient(
            false,
            |p| self.numerator.print_with(p, emit),
            |p| self.denominator.print_with(p, emit),
        )?;
        p.domain(self.numerator.ring())?;
        Ok(result)
    }
}

const FLOW: &str = "<mrow data-symbolica-flow=\"\" style=\"display:flex;flex-wrap:wrap;align-items:baseline;max-width:var(--symbolica-wrap-width,100%);row-gap:.45em\">";

// Dense text output reuses variable labels at every term. A page only
// resolves the labels it needs, even if there are thousands of variables.
enum Labels {
    Dense(Vec<Option<Label>>),
    Sparse(ahash::HashMap<usize, String>),
    Dynamic,
}

// Keep one string per plain variable, including the optional surrounding
// operators. Every occurrence is a single write, including e.g. "*x^".
struct Label {
    text: String,
    start: usize,
    end: usize,
}

impl Label {
    fn new(v: &PolyVariable, opts: &PrintOptions) -> Self {
        let mut text = String::new();
        if !opts.mode.is_latex() {
            AtomPrinter::format_multiplication(&mut text, opts).unwrap();
        }
        let start = text.len();
        text.push_str(&v.format_string(opts, PrintState::new()));
        let end = text.len();
        if let Some((open, _)) = AtomPrinter::exponent_delimiters(opts, || true) {
            text.push_str(open);
        }
        Self { text, start, end }
    }

    fn factor(&self, leading: bool, powered: bool) -> &str {
        let start = if leading { self.start } else { 0 };
        let end = if powered { self.text.len() } else { self.end };
        &self.text[start..end]
    }
}

impl Labels {
    fn plain(v: &PolyVariable) -> bool {
        matches!(v, PolyVariable::Symbol(s)
            if s.get_print_function().is_none() && s.get_display().is_none())
    }

    fn new<E>(p: &RenderSession<'_, E>, vars: &[PolyVariable]) -> Self {
        if p.callback.is_some() || p.limits.is_some() {
            Self::Dynamic
        } else if p.page.is_some() || vars.len() > 1024 {
            Self::Sparse(ahash::HashMap::default())
        } else {
            Self::Dense(
                vars.iter()
                    .map(|v| Self::plain(v).then(|| Label::new(v, p.opts)))
                    .collect(),
            )
        }
    }

    #[inline]
    fn get(&mut self, index: usize, v: &PolyVariable, opts: &PrintOptions) -> Option<&str> {
        match self {
            Self::Dense(labels) => labels[index].as_ref().map(|l| l.factor(true, false)),
            Self::Sparse(labels) if Self::plain(v) => Some(
                labels
                    .entry(index)
                    .or_insert_with(|| v.format_string(opts, PrintState::new()))
                    .as_str(),
            ),
            _ => None,
        }
    }
}

impl<E> RenderSession<'_, E> {
    fn domain<R: Ring>(&mut self, ring: &R) -> fmt::Result {
        if self.frame.depth == 0 && self.opts.print_ring && !ring.has_independent_elements() {
            if self.opts.mode.is_mathml() {
                let mut text = String::new();
                ring.format_ring(self.numbers.as_ref().unwrap(), PrintState::new(), &mut text)?;
                self.out.write_str("<mspace width=\".5em\"/>")?;
                self.out
                    .write_str(&mathml::Renderer::token("mtext", &text))?;
            } else {
                ring.format_ring(self.opts, self.frame.legacy(), &mut self.out)?;
            }
        }
        Ok(())
    }

    #[inline]
    fn times(&mut self) -> fmt::Result {
        if self.opts.mode.is_mathml() {
            self.out
                .write_str("<mo>⁢</mo><mspace width=\"thinmathspace\"/>")
        } else {
            AtomPrinter::format_multiplication(&mut self.out, self.opts)
        }
    }

    // Parentheses consume the outer sign. The first coefficient inside the
    // parentheses starts a fresh sum, regardless of the outer product.
    fn begin_sum(&mut self, group: bool, many: bool) -> fmt::Result {
        if group {
            if self.frame.signed {
                self.plus()?;
            }
            self.fence(true)?;
        } else if self.opts.mode.is_mathml() {
            self.out.write_str(if self.frame.depth == 0 && many {
                FLOW
            } else {
                "<mrow>"
            })?;
        }
        Ok(())
    }
    fn end_sum(&mut self, group: bool) -> fmt::Result {
        if group {
            self.fence(false)?;
        } else if self.opts.mode.is_mathml() {
            self.out.write_str("</mrow>")?;
        }
        Ok(())
    }

    // A term is a product of a coefficient and zero or more factors. Only
    // the coefficient can consume a sign or omit its unit. The term itself
    // supplies a stable path for its coefficient and factors.
    #[inline(always)]
    fn term(
        &mut self,
        index: usize,
        product: bool,
        group: bool,
        emit: impl FnOnce(&mut Self) -> PrintResult<Self>,
        factors: impl FnOnce(&mut Self, bool) -> Result<(), PrintError<E>>,
    ) -> Result<(), PrintError<E>> {
        let term = self.frame.child(PrintRole::Term);
        let coefficient = Frame {
            signed: index > 0 || (self.frame.signed && !group),
            unit: product,
            parent: if product {
                Parent::Product
            } else {
                Parent::Sum
            },
            ..term.child(PrintRole::Coefficient)
        };
        let math = self.opts.mode.is_mathml();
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

    #[inline]
    fn variable(
        &mut self,
        v: &PolyVariable,
        powered: bool,
        index: usize,
        labels: &mut Labels,
    ) -> Result<(), PrintError<E>> {
        if let Some(label) = labels.get(index - 1, v, self.opts) {
            self.out.write_str(label)?;
            return Ok(());
        }
        self.dynamic_variable(v, powered, index)
    }

    fn dynamic_variable(
        &mut self,
        v: &PolyVariable,
        powered: bool,
        index: usize,
    ) -> Result<(), PrintError<E>> {
        let mut frame = self.frame.child(PrintRole::Variable);
        frame.parent = if powered {
            Parent::Power
        } else {
            Parent::Product
        };
        self.with_frame(index, frame, |p| {
            match v {
                PolyVariable::Temporary(_) => {
                    p.out
                        .write_str(&v.format_string(p.opts, p.frame.legacy()))?;
                }
                PolyVariable::Symbol(s) if p.opts.lossless_floats && !p.opts.mode.is_mathml() => {
                    p.out.write_str(s.get_stripped_name())?;
                }
                PolyVariable::Symbol(s) => {
                    p.expression(Atom::var(*s).as_view())?;
                }
                PolyVariable::Function(_, a) => {
                    p.expression(a.as_view())?;
                }
                PolyVariable::Power(a) => {
                    let radical = match a.as_view() {
                        AtomView::Pow(pow) => matches!(pow.get_exp(), AtomView::Num(n)
                            if matches!(n.get_coeff_view(), CoefficientView::Natural(1, 2, 0, 1))),
                        _ => false,
                    };
                    let fence = p.opts.mode.is_mathml() && !radical;
                    if fence {
                        p.fence(true)?;
                    }
                    p.expression(a.as_view())?;
                    if fence {
                        p.fence(false)?;
                    }
                }
            }
            Ok(())
        })
    }
}

// Display is available for every Ring, including rings that supply only Ring::format.
struct RingDisplay<'a, T>(&'a T);

impl<'a, T: AlgebraicSource> Printable<RenderSession<'a>> for RingDisplay<'_, T> {
    fn print_to(&self, p: &mut RenderSession<'a>) -> PrintResult<RenderSession<'a>> {
        self.0.print_with(p, |ring, value, p| {
            let state = p.frame.legacy();
            let suppressed_unit = p.opts.write_element(ring, value, state, &mut p.out)?;
            Ok(Printed {
                part: (),
                suppressed_unit,
            })
        })
    }
}

// The same traversal accepts either a structural coefficient printer or the
// original Ring hooks used by Display and downstream rings.
pub(crate) trait AlgebraicSource: Sized {
    fn fmt_display(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&RingDisplay(self).render(), f)
    }

    type Coefficients: Ring;

    fn print_with<'s, E>(
        &self,
        p: &mut RenderSession<'s, E>,
        emit: impl Fn(
            &Self::Coefficients,
            &<Self::Coefficients as crate::domains::Set>::Element,
            &mut RenderSession<'s, E>,
        ) -> PrintResult<RenderSession<'s, E>>
        + Copy,
    ) -> PrintResult<RenderSession<'s, E>>;

    fn legacy_format(
        &self,
        opts: &PrintOptions,
        state: PrintState,
        out: &mut impl fmt::Write,
    ) -> Result<bool, fmt::Error> {
        let frame = Frame::nested(state, Parent::native(state));
        let value = RingDisplay(self);
        let options = RenderOptions::from(opts.clone());
        let printed = if opts.mode.is_mathml() {
            Render::new(options).write_in(&value, out, frame)
        } else {
            let mut session = RenderSession::new(&options, opts, out);
            session.frame = frame;
            value.print_to(&mut session)
        };
        printed.map(|v| v.suppressed_unit).map_err(|_| fmt::Error)
    }

    fn legacy_page(&self, opts: &PrintOptions, page: &MathMlPageOptions<'_>) -> Option<MathMlPage> {
        Render::new(opts.clone())
            .mathml_page(&RingDisplay(self), page)
            .ok()
    }
}
