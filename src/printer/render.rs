//! Format values with a common set of options and custom symbol names.
use super::legacy::{PrintOptions, PrintState};
use super::*;
use crate::domains::Ring;
use mathml::{MathMlLimits, MathMlMarker, MathMlPage, MathMlPageOptions};
use std::{borrow::Cow, convert::Infallible};

mod options;
pub use options::*;
mod algebra;
pub(crate) use algebra::AlgebraicSource;
mod backend;
pub use backend::SymbolicPrinter;
mod display;
mod fraction;
mod matrix;
pub use display::{RenderExt, Rendered};

const PLUS: &str = "<mo form=\"infix\">+</mo>";

pub(super) type ContextCallback<'a, E> =
    dyn FnMut(AtomView<'_>, PrintContext<'_>) -> Result<Option<PrintOutput>, E> + 'a;

/// Format expressions and algebraic values using the same notation.
///
/// Use [`Render::default`] for terminal-aware text or [`Render::new`] to choose a format.
/// For a single value in `println!`, see [`RenderExt::render`].
/// A [custom printer](Self::with_print) can change how a symbol appears in a
/// particular position. Here `x` becomes `u` only when it is a polynomial variable.
///
/// ```
/// use symbolica::prelude::*;
/// let x = symbol!("render_example::x");
/// let p = parse!("render_example::x^2").to_polynomial::<_, u16>(&Z, [x]);
/// let mut render = Render::new(RenderOptions::latex()).with_print(|atom, ctx| {
///     (ctx.role() == PrintRole::Variable && atom.get_symbol() == Some(x))
///         .then(|| PrintFragment::text("u"))
/// });
/// assert_eq!(render.format(&p).unwrap(), "u^{2}");
/// assert_eq!(render.format(&Atom::var(x)).unwrap(), "x");
/// ```
pub struct Render<'a, E = Infallible> {
    options: Cow<'a, RenderOptions>,
    strict: bool,
    callback: Option<Box<ContextCallback<'a, E>>>,
}

impl Default for Render<'static> {
    fn default() -> Self {
        Self::borrowed(&display::DEFAULT)
    }
}

impl Render<'static> {
    /// Create a printer from [`RenderOptions`] or [`PrintOptions`].
    pub fn new(options: impl Into<RenderOptions>) -> Self {
        Self {
            options: Cow::Owned(options.into()),
            strict: false,
            callback: None,
        }
    }
}

impl<'a> Render<'a> {
    fn borrowed(options: &'a RenderOptions) -> Self {
        Self {
            options: Cow::Borrowed(options),
            strict: false,
            callback: None,
        }
    }
}

impl<E> Render<'_, E> {
    /// The settings used by [`Self::format`] and [`Self::write_to`].
    pub fn options(&self) -> &RenderOptions {
        &self.options
    }

    /// When enabled, return [`PrintError::Rejected`] if a layout cannot be
    /// applied, for example when it refers to a missing argument. By default
    /// the printer falls back to the usual notation. Returning `None` from a
    /// callback is always allowed.
    pub fn strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    /// Customize variable and function notation for this printer.
    ///
    /// Return `Some(layout)` to use a [`PrintFragment`] or `None` to try the
    /// next printer. By default this callback runs before the symbol's own
    /// printer. Change the order with [`RenderOptions::printer_order()`].
    ///
    /// The callback can run more than once for the same symbol, including
    /// inside coefficients and matrix entries. Use [`PrintContext::role`]
    /// to distinguish occurrences. You can reuse a layout by returning an
    /// `Arc<PrintFragment>` or a `&'static PrintFragment`.
    pub fn with_print<'a, T: Into<PrintOutput>>(
        self,
        mut callback: impl FnMut(AtomView<'_>, PrintContext<'_>) -> Option<T> + 'a,
    ) -> Render<'a> {
        self.with_try_print(move |a, ctx| Ok(callback(a, ctx)))
    }

    /// Like [`Self::with_print`], but the callback can return `Err(e)` to
    /// stop printing and return [`PrintError::Callback`] with the original error.
    pub fn with_try_print<'a, T: Into<PrintOutput>, Err>(
        self,
        mut callback: impl FnMut(AtomView<'_>, PrintContext<'_>) -> Result<Option<T>, Err> + 'a,
    ) -> Render<'a, Err> {
        Render {
            options: Cow::Owned(self.options.into_owned()),
            strict: self.strict,
            callback: Some(Box::new(move |a, ctx| {
                callback(a, ctx).map(|x| x.map(Into::into))
            })),
        }
    }

    fn session<'s>(
        callback: &'s mut Option<Box<ContextCallback<'_, E>>>,
        strict: bool,
        options: &'s RenderOptions,
        opts: &'s PrintOptions,
        out: &'s mut dyn fmt::Write,
    ) -> RenderSession<'s, E> {
        let mut session = RenderSession::new(options, opts, out);
        session.callback = callback
            .as_deref_mut()
            .map(|f| f as &mut ContextCallback<'_, E>);
        session.strict = strict;
        session
    }

    /// Format a value as a string.
    ///
    /// In MathML mode the result fits inside a `<math>` element and may
    /// contain ellipses. Use [`Self::mathml`] for a complete element.
    pub fn format<T>(&mut self, value: &T) -> Result<String, PrintError<E>>
    where
        T: for<'r> Printable<RenderSession<'r, E>>,
    {
        let mut out = String::new();
        self.write_to(value, &mut out)?;
        Ok(out)
    }

    /// Append the formatted value to a string or another [`std::fmt::Write`]
    /// destination. A failed write or callback can leave partial output.
    pub fn write_to<T>(&mut self, value: &T, out: &mut impl fmt::Write) -> Result<(), PrintError<E>>
    where
        T: for<'r> Printable<RenderSession<'r, E>>,
    {
        self.write_in(value, out, Frame::ROOT).map(|_| ())
    }

    fn write_in<T>(
        &mut self,
        value: &T,
        out: &mut impl fmt::Write,
        frame: Frame,
    ) -> Result<Printed<()>, PrintError<E>>
    where
        T: for<'r> Printable<RenderSession<'r, E>>,
    {
        if self.options.mode.is_mathml() {
            let page = MathMlPageOptions::new().limit(self.options.layout.max_terms.unwrap_or(100));
            let (preview, printed) = self.page_in(&page, frame, |p| value.print_to(p))?;
            out.write_str(&preview.fragment())?;
            return Ok(printed);
        }
        let opts = self.options.legacy();
        let mut session = Self::session(&mut self.callback, self.strict, &self.options, &opts, out);
        session.frame = frame;
        value.print_to(&mut session)
    }

    /// Preview part of a value as MathML, regardless of the selected output format.
    ///
    /// Use [`MathMlPage::static_html`] to show the page with ellipses, or
    /// [`MathMlPage::html`] to show numbered markers for omitted parts.
    /// To advance, use the previous page's `end` as the next `start`.
    ///
    /// ```
    /// use symbolica::{prelude::*, printer::mathml::MathMlPageOptions};
    ///
    /// let expr = parse!("1+x+x^2+x^3");
    /// let mut render = Render::default();
    /// let page = MathMlPageOptions::new().limit(2);
    /// let first = render.mathml_page(&expr, &page).unwrap();
    /// assert!(first.end < first.total);
    /// let next = render.mathml_page(&expr, &page.start(first.end)).unwrap();
    /// assert_eq!((next.start, next.end, next.total), (2, 4, 4));
    /// ```
    pub fn mathml_page<T>(
        &mut self,
        value: &T,
        page: &MathMlPageOptions<'_>,
    ) -> Result<MathMlPage, PrintError<E>>
    where
        T: for<'r> Printable<RenderSession<'r, E>>,
    {
        self.page_in(page, Frame::ROOT, |p| value.print_to(p))
            .map(|(page, _)| page)
    }

    /// Browse an expression with the current custom printer. Reuse the same
    /// cache for successive pages of the expression or its subexpressions.
    pub fn mathml_page_cached(
        &mut self,
        atom: AtomView<'_>,
        page: &MathMlPageOptions<'_>,
        cursors: &mathml::MathMlCursorCache<'_>,
    ) -> Result<MathMlPage, PrintError<E>> {
        self.page_in(page, Frame::ROOT, |p| {
            p.expression_cached(atom, Some(cursors))
        })
        .map(|(page, _)| page)
    }

    fn page_in(
        &mut self,
        page: &MathMlPageOptions<'_>,
        frame: Frame,
        print: impl FnOnce(&mut RenderSession<'_, E>) -> Result<Printed<()>, PrintError<E>>,
    ) -> Result<(MathMlPage, Printed<()>), PrintError<E>> {
        let mut out = String::new();
        let (options, opts) = self.options.for_mathml();
        let mut session = Self::session(&mut self.callback, self.strict, &options, &opts, &mut out);
        session.frame = frame;
        session.preview(*page);
        let printed = print(&mut session)?;
        let mut result = session.result;
        result.body = out;
        Ok((result, printed))
    }

    /// Export the complete value as a `<math>` element using this printer's
    /// custom notation. Page size and `max_terms` are ignored. Exceeding a
    /// [limit](MathMlLimits) returns an error instead of truncated output.
    pub fn mathml<T>(&mut self, value: &T, limits: &MathMlLimits) -> Result<String, PrintError<E>>
    where
        T: for<'r> Printable<RenderSession<'r, E>>,
    {
        let mut out = String::new();
        let (options, opts) = self.options.for_mathml();
        let mut session = Self::session(
            &mut self.callback,
            self.strict || limits.strict,
            &options,
            &opts,
            &mut out,
        );
        session.frame = Frame::nested(limits.initial_state, Parent::native(limits.initial_state));
        session.limits = Some(*limits);
        session.out.remaining = limits.body_bytes()?;
        session.nodes = limits.max_nodes;
        let result = value.print_to(&mut session);
        if session.out.exceeded {
            return Err(PrintError::ByteLimit);
        }
        result?;
        Ok(mathml::Renderer::surround(
            out,
            mathml::MATH_OPEN,
            mathml::MATH_CLOSE,
        ))
    }
}

#[derive(Clone, Copy, Debug)]
struct Frame {
    role: PrintRole,
    parent: Parent,
    signed: bool,
    unit: bool,
    depth: usize,
}

impl Frame {
    const ROOT: Self = Self {
        role: PrintRole::Root,
        parent: Parent::Free,
        signed: false,
        unit: false,
        depth: 0,
    };

    fn nested(s: PrintState, parent: Parent) -> Self {
        let role = if s.in_exp_base {
            PrintRole::PowerBase
        } else if s.in_exp || s.superscript {
            PrintRole::Exponent
        } else if matches!(parent, Parent::Script) {
            PrintRole::Script
        } else if s.suppress_one {
            PrintRole::Coefficient
        } else if s.in_product || matches!(parent, Parent::Product) {
            PrintRole::Factor
        } else if s.in_sum || matches!(parent, Parent::Sum) {
            PrintRole::Term
        } else if s.level == 0 {
            PrintRole::Root
        } else {
            PrintRole::Argument
        };
        Self {
            role,
            parent,
            signed: s.in_sum,
            unit: s.suppress_one,
            depth: s.level as usize,
        }
    }

    fn child(self, role: PrintRole) -> Self {
        Self {
            role,
            depth: self.depth + 1,
            ..Self::ROOT
        }
    }

    #[inline]
    fn number_state(self) -> NumberState {
        NumberState {
            signed: self.signed,
            suppress_one: self.unit,
        }
    }

    #[inline]
    fn legacy(self) -> PrintState {
        PrintState {
            level: self.depth.min(u16::MAX as usize) as u16,
            in_sum: self.signed,
            suppress_one: self.unit,
            in_product: matches!(self.parent, Parent::Product),
            in_exp_base: matches!(self.parent, Parent::Power),
            in_exp: self.role == PrintRole::Exponent,
            top_level_add_child: self.depth <= 1,
            ..PrintState::new()
        }
    }
}

/// The printer passed to [`Printable::print_to`] during a call to [`Render`].
/// Use [`Self::child`] for a single component or [`Self::items`] for a pageable
/// sequence. Both keep the caller's options and callbacks. You can write
/// delimiters with [`std::fmt::Write`]. In MathML mode, write valid markup
/// and escape any text supplied by the user.
pub struct RenderSession<'a, E = Infallible> {
    options: &'a RenderOptions,
    opts: &'a PrintOptions,
    numbers: Option<PrintOptions>,
    out: Output<'a>,
    frame: Frame,
    callback: Option<&'a mut ContextCallback<'a, E>>,
    strict: bool,
    page: Option<MathMlPageOptions<'a>>,
    result: MathMlPage,
    path: Vec<usize>,
    limits: Option<MathMlLimits>,
    nodes: usize,
}

impl<E> fmt::Write for RenderSession<'_, E> {
    #[inline]
    fn write_str(&mut self, text: &str) -> fmt::Result {
        self.out.write_str(text)
    }

    #[inline]
    fn write_fmt(&mut self, args: fmt::Arguments<'_>) -> fmt::Result {
        self.out.write_fmt(args)
    }
}

struct Output<'a> {
    writer: &'a mut dyn fmt::Write,
    remaining: usize,
    exceeded: bool,
}

impl fmt::Write for Output<'_> {
    #[inline]
    fn write_str(&mut self, text: &str) -> fmt::Result {
        if self.remaining == usize::MAX {
            return self.writer.write_str(text);
        }
        if text.len() > self.remaining {
            self.exceeded = true;
            return Err(fmt::Error);
        }
        self.remaining -= text.len();
        self.writer.write_str(text)
    }

    #[inline]
    fn write_fmt(&mut self, args: fmt::Arguments<'_>) -> fmt::Result {
        if self.remaining == usize::MAX {
            self.writer.write_fmt(args)
        } else {
            fmt::write(self, args)
        }
    }
}

impl<'a, E> RenderSession<'a, E> {
    fn new(
        options: &'a RenderOptions,
        opts: &'a PrintOptions,
        out: &'a mut dyn fmt::Write,
    ) -> Self {
        let hex = options.numbers.integer_format == IntegerFormat::HexLarge;
        let color = opts.color_builtin_symbols
            && AnsiWrap::<&str>::should_colorize_with_mode(opts.color_mode);
        let numbers = (opts.mode.is_mathml()
            || hex != opts.explicit_rational_polynomial
            || color != opts.color_builtin_symbols)
            .then(|| {
                let mut numeric = opts.clone();
                numeric.explicit_rational_polynomial = hex;
                numeric.color_builtin_symbols = color;
                if opts.mode.is_mathml() {
                    numeric.mode = PrintMode::Symbolica;
                    numeric.color_mode = ColorMode::Never;
                    numeric.color_builtin_symbols = false;
                }
                numeric
            });
        Self {
            options,
            opts,
            numbers,
            out: Output {
                writer: out,
                remaining: usize::MAX,
                exceeded: false,
            },
            frame: Frame::ROOT,
            callback: None,
            strict: false,
            page: None,
            result: MathMlPage::new("", 0, 1, 1),
            path: Vec::new(),
            limits: None,
            nodes: usize::MAX,
        }
    }

    fn preview(&mut self, page: MathMlPageOptions<'a>) {
        self.page = Some(page);
        // Track bytes for preview pagination. usize::MAX identifies
        // unrestricted flat writes, which can go straight to the sink.
        self.out.remaining = usize::MAX - 1;
    }

    /// The current notation, nesting depth and position within the parent.
    pub fn context(&self) -> PrintContext<'a> {
        PrintContext {
            options: self.options,
            frame: self.frame,
        }
    }

    /// Count one composite value against the MathML export limits. Call this
    /// once before writing your own layout. [`Self::items`] counts the sequence itself.
    #[inline]
    pub fn visit(&mut self) -> Result<(), PrintError<E>> {
        if let Some(limits) = self.limits {
            if self.path.len() >= limits.max_depth.min(64) {
                return Err(PrintError::DepthLimit);
            }
            self.nodes = self.nodes.checked_sub(1).ok_or(PrintError::NodeLimit)?;
        }
        Ok(())
    }

    /// Print a child at a zero-based path index. Its role determines grouping,
    /// for example a sum used as a [`PrintRole::Factor`] gets parentheses.
    /// A [`PrintRole::Coefficient`] receives the parent's sign and can omit
    /// a unit. Check [`Printed::suppressed_unit`] before writing a multiplication sign.
    /// The surrounding context is restored even if the child fails.
    #[inline]
    pub fn child<T>(
        &mut self,
        index: usize,
        role: PrintRole,
        print: impl FnOnce(&mut Self) -> Result<T, PrintError<E>>,
    ) -> Result<T, PrintError<E>> {
        let mut frame = self.frame.child(role);
        frame.parent = match role {
            PrintRole::Factor | PrintRole::Coefficient => Parent::Product,
            PrintRole::PowerBase => Parent::Power,
            PrintRole::Script => Parent::Script,
            PrintRole::Term => Parent::Sum,
            _ => Parent::Free,
        };
        if role == PrintRole::Coefficient {
            frame.unit = true;
            frame.signed = self.frame.signed;
        }
        self.with_frame(index, frame, print)
    }

    /// Write a separated sequence of arguments. Only visible indices are
    /// visited in a MathML preview. A complete export visits every argument.
    /// Supply the separator in the current output format.
    pub fn items(
        &mut self,
        len: usize,
        separator: &str,
        mut item: impl FnMut(&mut Self, usize) -> PrintResult<Self>,
    ) -> PrintResult<Self> {
        self.visit()?;
        let range = self.range(len);
        let before = self.out.remaining;
        let mut end = range.start;
        for i in range.clone() {
            if i != range.start {
                self.write_str(separator)?;
            }
            self.child(i, PrintRole::Argument, |p| item(p, i))?;
            end = i + 1;
            if self.preview_full(before) {
                break;
            }
        }
        self.finish_range(range.start, end, len, separator)?;
        Ok(Printed::shown(()))
    }

    // Restore lexical context even on early errors. Budgets, output and
    // callback state are shared by the whole traversal.
    #[inline(always)]
    fn with_frame<T>(
        &mut self,
        index: usize,
        frame: Frame,
        f: impl FnOnce(&mut Self) -> Result<T, PrintError<E>>,
    ) -> Result<T, PrintError<E>> {
        let prev = std::mem::replace(&mut self.frame, frame);
        let result = self.at_path(index, f);
        self.frame = prev;
        result
    }

    #[inline(always)]
    fn at_path<T>(
        &mut self,
        index: usize,
        f: impl FnOnce(&mut Self) -> Result<T, PrintError<E>>,
    ) -> Result<T, PrintError<E>> {
        let trace = self.page.is_some() || self.strict || self.limits.is_some();
        if trace {
            self.path.push(index);
        }
        let result = f(self);
        if trace {
            self.path.pop();
        }
        result
    }

    fn range(&self, len: usize) -> std::ops::Range<usize> {
        let Some(page) = self.page else { return 0..len };
        let start = if self.path.is_empty() {
            page.start.min(len.saturating_sub(1))
        } else {
            0
        };
        let limit = page
            .expansion(&self.path)
            .unwrap_or(page.limit)
            .max(page.limit)
            .clamp(1, 500);
        start..start.saturating_add(limit).min(len)
    }

    #[inline]
    fn preview_full(&self, before: usize) -> bool {
        self.page.is_some() && before - self.out.remaining >= mathml::MAX_TEXT_BYTES
    }

    fn omission(&mut self, label: &str, start: usize) -> fmt::Result {
        let index = self.result.markers.len();
        self.result.markers.push(MathMlMarker::new(
            self.path.clone(),
            format!("{label} [{}]", index + 1),
            start,
        ));
        self.out.write_str(&MathMlMarker::token(index))
    }

    fn finish_range(
        &mut self,
        start: usize,
        end: usize,
        total: usize,
        separator: &str,
    ) -> fmt::Result {
        if self.page.is_none() {
            return Ok(());
        }
        if self.path.is_empty() {
            self.result.start = start;
            self.result.end = end;
            self.result.total = total;
        }
        if end < total {
            if !separator.is_empty() {
                self.out.write_str("<mrow>")?;
            }
            self.out.write_str(separator)?;
            self.omission("Inspect omitted items", end)?;
            if !separator.is_empty() {
                self.out.write_str("</mrow>")?;
            }
        }
        Ok(())
    }
}
