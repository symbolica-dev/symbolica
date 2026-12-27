//! Format values with a common set of options and custom symbol names.
mod compat;
use super::*;
use crate::domains::Ring;
use mathml::{MathMlLimits, MathMlMarker, MathMlPage, MathMlPageOptions};
use std::{borrow::Cow, convert::Infallible, sync::Arc};

mod options;
pub use options::*;
mod algebra;
pub(crate) use compat::{AlgebraicSource, LegacyOptions};
mod backend;
pub use backend::SymbolicPrinter;
mod display;
mod fraction;
mod matrix;
mod operations;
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
    pub(crate) initial: Frame,
    strict: bool,
    callback: Option<Box<ContextCallback<'a, E>>>,
}

impl Default for Render<'static> {
    fn default() -> Self {
        Self::borrowed(&display::DEFAULT)
    }
}

impl Render<'static> {
    /// Create a printer with the given [`RenderOptions`].
    pub fn new(options: impl Into<RenderOptions>) -> Self {
        Self {
            options: Cow::Owned(options.into()),
            initial: Frame::ROOT,
            strict: false,
            callback: None,
        }
    }
}

impl<'a> Render<'a> {
    pub(crate) fn borrowed(options: &'a RenderOptions) -> Self {
        Self {
            options: Cow::Borrowed(options),
            initial: Frame::ROOT,
            strict: false,
            callback: None,
        }
    }
}

impl<'opts, E> Render<'opts, E> {
    /// The settings used by [`Self::format`] and [`Self::write_to`].
    pub fn options(&self) -> &RenderOptions {
        &self.options
    }

    /// Format a value as it would appear in the given position.
    ///
    /// # Examples
    /// ```
    /// use symbolica::prelude::*;
    /// let mut r = Render::default().in_role(PrintRole::Factor);
    /// assert_eq!(r.format(&parse!("a+b")).unwrap(), "(a+b)");
    /// ```
    pub fn in_role(mut self, role: PrintRole) -> Self {
        self.initial = self.initial.in_role(role);
        self
    }

    /// Resume an omitted expression with its original role, depth and enclosing accents.
    /// Use the marker path to locate the expression in its cursor cache. The
    /// resumed page is standalone: unlike the omitted part in its original
    /// position, it is not fenced or signed for the enclosing operator.
    ///
    /// # Examples
    /// ```
    /// use symbolica::{prelude::*, printer::mathml::{MathMlCursorCache, MathMlPageOptions}};
    /// let e = parse!("x+y+z");
    /// let cache = MathMlCursorCache::new(e.as_view());
    /// let page = MathMlPageOptions::new().limit(1);
    /// let first = Render::default().mathml_page(&e, &page).unwrap();
    /// let m = &first.markers[0];
    /// let value = cache.locate(&m.path).unwrap();
    /// let next = Render::default().at_marker(m)
    ///     .mathml_page_cached(value, &page.start(m.start), &cache).unwrap();
    /// assert_eq!(next.start, 1);
    /// ```
    pub fn at_marker(mut self, marker: &MathMlMarker) -> Self {
        self.initial = marker.frame.standalone();
        self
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
    /// to distinguish occurrences. To reuse a layout, return an
    /// `Arc<PrintFragment>` or a `&'static PrintFragment`.
    pub fn with_print<'a, T: Into<PrintOutput>>(
        self,
        mut callback: impl FnMut(AtomView<'_>, PrintContext<'_>) -> Option<T> + 'a,
    ) -> Render<'a>
    where
        'opts: 'a,
    {
        self.with_try_print(move |a, ctx| Ok(callback(a, ctx)))
    }

    /// Like [`Self::with_print`], but the callback can return `Err(e)` to
    /// stop printing and return [`PrintError::Callback`] with the original error.
    pub fn with_try_print<'a, T: Into<PrintOutput>, Err>(
        self,
        mut callback: impl FnMut(AtomView<'_>, PrintContext<'_>) -> Result<Option<T>, Err> + 'a,
    ) -> Render<'a, Err>
    where
        'opts: 'a,
    {
        Render {
            options: self.options,
            initial: self.initial,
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
        out: &'s mut dyn fmt::Write,
    ) -> RenderSession<'s, E> {
        let mut session = RenderSession::new(options, out);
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
        self.write_in(value, out, self.initial.clone()).map(|_| ())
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
        let mut session = Self::session(&mut self.callback, self.strict, &self.options, out);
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
        self.page_in(page, self.initial.clone(), |p| value.print_to(p))
            .map(|(page, _)| page)
    }

    /// Open a child page by its structural path. An empty path selects the
    /// whole value. For a quotient, `[0]` selects the numerator and `[1]`
    /// selects the denominator. The returned marker paths and expansions
    /// are relative to the selection. Unknown paths return `Ok(None)`.
    ///
    /// # Examples
    /// ```
    /// use symbolica::{prelude::*, printer::mathml::MathMlPageOptions};
    /// let x = symbol!("page_at::x");
    /// let q = RationalPolynomial {
    ///     numerator: parse!("1").to_polynomial::<_, u8>(&Z, [x]),
    ///     denominator: parse!("1+page_at::x").to_polynomial::<_, u8>(&Z, [x]),
    /// };
    /// let request = MathMlPageOptions::new().limit(1);
    /// let page = Render::default().mathml_page_at(&q, &[1], &request).unwrap().unwrap();
    /// assert_eq!((page.end, page.total), (1, 2));
    /// ```
    pub fn mathml_page_at<T>(
        &mut self,
        value: &T,
        path: &[usize],
        page: &MathMlPageOptions<'_>,
    ) -> Result<Option<MathMlPage>, PrintError<E>>
    where
        T: for<'r> Printable<RenderSession<'r, E>>,
    {
        self.page_at(page, self.initial.clone(), path, |p| value.print_to(p))
            .map(|result| result.map(|(page, _)| page))
    }

    /// Browse an expression with the current custom printer. Reuse the same
    /// cache for successive pages of the expression or its subexpressions.
    pub fn mathml_page_cached(
        &mut self,
        atom: AtomView<'_>,
        page: &MathMlPageOptions<'_>,
        cursors: &mathml::MathMlCursorCache<'_>,
    ) -> Result<MathMlPage, PrintError<E>> {
        self.page_in(page, self.initial.clone(), |p| {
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
        self.page_at(page, frame, &[], print)
            .map(|r| r.expect("the root is always present"))
    }

    fn page_at(
        &mut self,
        page: &MathMlPageOptions<'_>,
        frame: Frame,
        selection: &[usize],
        print: impl FnOnce(&mut RenderSession<'_, E>) -> Result<Printed<()>, PrintError<E>>,
    ) -> Result<Option<(MathMlPage, Printed<()>)>, PrintError<E>> {
        let mut out = String::new();
        let options = self.options.as_ref().clone().into_mathml();
        let mut session = Self::session(&mut self.callback, self.strict, &options, &mut out);
        session.frame = frame;
        session.selection = selection;
        session.preview(*page);
        let printed = print(&mut session)?;
        if !session.selection.is_empty() {
            return Ok(None);
        }
        let mut result = session.result;
        result.body = out;
        Ok(Some((result, printed)))
    }

    /// Export the complete value as a `<math>` element using this printer's
    /// custom notation. Page size and `max_terms` are ignored. Exceeding a
    /// [limit](MathMlLimits) returns an error instead of truncated output.
    pub fn mathml<T>(&mut self, value: &T, limits: &MathMlLimits) -> Result<String, PrintError<E>>
    where
        T: for<'r> Printable<RenderSession<'r, E>>,
    {
        let mut out = String::new();
        let options = self.options.as_ref().clone().into_mathml();
        let mut session = Self::session(
            &mut self.callback,
            self.strict || limits.strict,
            &options,
            &mut out,
        );
        session.frame = self.initial.clone();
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Position {
    pub(crate) role: PrintRole,
    pub(crate) parent: Parent,
    pub(crate) signed: bool,
    pub(crate) unit: bool,
    pub(crate) depth: usize,
    pub(super) script_depth: usize,
    pub(super) accent: Option<Accent>,
    pub(super) accents: u16,
    pub(crate) exponent: bool,
    pub(crate) top_level_add_child: bool,
    pub(crate) superscript: bool,
    pub(crate) bracket_level: u16,
    pub(crate) indentation_level: u16,
}

// Only entering a named role allocates. Descendants and continuation markers
// share the immutable chain, and callbacks borrow it for the duration of the call.
#[derive(Debug, PartialEq, Eq, Hash)]
pub(crate) struct RoleScope {
    name: Arc<str>,
    outer: Option<Arc<Self>>,
}

impl RoleScope {
    pub(crate) fn names(&self) -> impl Iterator<Item = &str> {
        std::iter::successors(Some(self), |s| s.outer.as_deref()).map(|s| s.name.as_ref())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Frame {
    pub(crate) position: Position,
    roles: Option<Arc<RoleScope>>,
}

impl From<Position> for Frame {
    fn from(position: Position) -> Self {
        Self {
            position,
            roles: None,
        }
    }
}

impl Default for Frame {
    fn default() -> Self {
        Self::ROOT
    }
}

impl Position {
    const ROOT: Self = Self {
        role: PrintRole::Root,
        parent: Parent::Free,
        signed: false,
        unit: false,
        depth: 0,
        script_depth: 0,
        accent: None,
        accents: 0,
        exponent: false,
        top_level_add_child: true,
        superscript: false,
        bracket_level: 0,
        indentation_level: 0,
    };

    fn initial(role: PrintRole) -> Self {
        let mut position = Self::ROOT;
        position.place(role);
        position.parent = Self::parent_for(role);
        position.exponent = role == PrintRole::Exponent;
        position
    }

    fn parent_for(role: PrintRole) -> Parent {
        match role {
            PrintRole::Factor | PrintRole::Coefficient => Parent::Product,
            PrintRole::PowerBase => Parent::Power,
            PrintRole::ScriptBase => Parent::Script,
            PrintRole::Term => Parent::Sum,
            _ => Parent::Free,
        }
    }

    fn place(&mut self, role: PrintRole) {
        self.role = role;
        if matches!(
            role,
            PrintRole::Script | PrintRole::Subscript | PrintRole::Superscript | PrintRole::Exponent
        ) {
            self.script_depth += 1;
        }
    }

    // Native operators can consume the parent's sign and grouping after
    // entering a child. A fresh child starts with neither.
    pub(crate) fn descend(&mut self, role: PrintRole) {
        self.top_level_add_child = self.depth == 0 && role == PrintRole::Term;
        self.depth += 1;
        self.place(role);
    }
}

impl Frame {
    pub(crate) const ROOT: Self = Self {
        position: Position::ROOT,
        roles: None,
    };

    fn in_role(mut self, role: PrintRole) -> Self {
        if let PrintRole::Custom(name) = role {
            return self.named(name.into());
        }
        self.position = Position::initial(role);
        self
    }

    pub(crate) fn placed(mut self, role: PrintRole) -> Self {
        if let PrintRole::Custom(name) = role {
            return self.named(name.into());
        }
        self.position.place(role);
        self
    }

    pub(crate) fn with_parent(mut self, parent: Parent) -> Self {
        self.position.parent = parent;
        self
    }

    pub(crate) fn named(mut self, name: Arc<str>) -> Self {
        self.roles = Some(Arc::new(RoleScope {
            name,
            outer: self.roles,
        }));
        self
    }

    pub(crate) fn decorated(mut self, accent: Accent) -> Self {
        self.position.accent = Some(accent);
        self.position.accents |= 1 << accent as u8;
        self
    }

    /// The frame of an omitted subexpression shown as a page of its own.
    /// Keep the notation context that custom printers can use: named roles,
    /// the structural role, depth, script depth and accents. Drop the context
    /// of the enclosing operator, which is not part of the page: a standalone
    /// page is never fenced, signed or shortened as a unit factor.
    pub(crate) fn standalone(&self) -> Self {
        let mut frame = self.clone();
        let p = &mut frame.position;
        p.parent = Parent::Free;
        p.signed = false;
        p.unit = false;
        p.exponent = false;
        frame
    }

    pub(crate) fn child(&self, role: PrintRole) -> Self {
        let mut child = self.clone();
        let p = &mut child.position;
        p.parent = Parent::Free;
        p.signed = false;
        p.unit = false;
        p.exponent = role == PrintRole::Exponent;
        p.superscript = false;
        if let PrintRole::Custom(name) = role {
            p.descend(PrintRole::Argument);
            return child.named(name.into());
        }
        p.descend(role);
        child
    }
}

impl Position {
    pub(crate) fn binding(&self) -> Parent {
        match self.parent {
            Parent::Free if self.exponent => Parent::Product,
            Parent::Free if self.signed => Parent::Sum,
            parent => parent,
        }
    }
    pub(crate) fn power_base(&self) -> bool {
        matches!(self.parent, Parent::Power | Parent::Script)
    }
    pub(crate) fn product(&self) -> bool {
        matches!(self.parent, Parent::Product)
    }

    #[inline]
    fn number_state(&self) -> NumberState {
        NumberState {
            signed: self.signed,
            suppress_one: self.unit,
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
    out: Output<'a>,
    frame: Frame,
    callback: Option<&'a mut ContextCallback<'a, E>>,
    strict: bool,
    page: Option<MathMlPageOptions<'a>>,
    selection: &'a [usize],
    page_depth: usize,
    result: MathMlPage,
    path: Vec<usize>,
    limits: Option<MathMlLimits>,
    nodes: usize,
    numeric_compat: LegacyOptions,
    printers: PrintCache,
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
    fn new(options: &'a RenderOptions, out: &'a mut dyn fmt::Write) -> Self {
        Self {
            options,
            out: Output {
                writer: out,
                remaining: usize::MAX,
                exceeded: false,
            },
            frame: Frame::ROOT,
            callback: None,
            strict: false,
            page: None,
            selection: &[],
            page_depth: 0,
            result: MathMlPage::new("", 0, 1, 1),
            path: Vec::new(),
            limits: None,
            nodes: usize::MAX,
            numeric_compat: Default::default(),
            printers: PrintCache::default(),
        }
    }

    // A selected child starts a new page but keeps its depth and notation.
    fn focus<T>(
        &mut self,
        frame: Frame,
        rest: &'a [usize],
        print: impl FnOnce(&mut Self) -> T,
    ) -> T {
        self.page_depth = frame.position.depth;
        let outer = std::mem::replace(&mut self.frame, frame);
        self.selection = rest;
        let result = print(self);
        self.frame = outer;
        result
    }

    fn preview(&mut self, page: MathMlPageOptions<'a>) {
        self.page = Some(page);
        // Track bytes for preview pagination. usize::MAX identifies
        // unrestricted flat writes, which can go straight to the sink.
        self.out.remaining = usize::MAX - 1;
    }

    /// The current notation, nesting depth and position within the parent.
    pub fn context(&self) -> PrintContext<'_> {
        PrintContext::at(self.options, &self.frame, self.frame.position.parent)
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
        frame.position.parent = Position::parent_for(role);
        if role == PrintRole::Coefficient {
            frame.position.unit = true;
            frame.position.signed = self.frame.position.signed;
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
        if let Some((&index, rest)) = self.selection.split_first() {
            if index >= len {
                return Ok(Printed::shown(()));
            }
            return self.focus(self.frame.child(PrintRole::Argument), rest, |p| {
                item(p, index)
            });
        }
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
        let base = if self.path.is_empty() {
            page.limit
        } else {
            page.limit.min(page.layout.nested_limit())
        };
        let limit = page
            .expansion(&self.path)
            .unwrap_or(base)
            .max(base)
            .clamp(1, 500);
        start..start.saturating_add(limit).min(len)
    }

    #[inline]
    fn preview_full(&self, before: usize) -> bool {
        self.page.is_some() && before - self.out.remaining >= mathml::MAX_TEXT_BYTES
    }

    fn omission(&mut self, label: &str, start: usize) -> fmt::Result {
        let index = self.result.markers.len();
        let mut marker =
            MathMlMarker::new(self.path.clone(), format!("{label} [{}]", index + 1), start);
        marker.frame = self.frame.clone();
        self.result.markers.push(marker);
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

impl RenderOptions {
    pub(super) fn write_printable<T: RenderExt>(
        &self,
        value: &T,
        frame: Frame,
        out: &mut impl fmt::Write,
    ) -> Result<bool, fmt::Error> {
        Render::borrowed(self)
            .write_in(value, out, frame)
            .map(|v| v.suppressed_unit)
            .map_err(|_| fmt::Error)
    }
}
