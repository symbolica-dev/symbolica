//! Format expressions, polynomials, series and matrices as text or typeset mathematics.
//!
//! Use [`RenderExt::render`] for a preset, or pass [`RenderOptions`] to
//! [`Rendered::with`] to share settings across values.
//!
//! ```
//! use symbolica::prelude::*;
//!
//! let expr = parse!("x^2");
//! let poly = expr.to_polynomial::<_, u16>(&Z, [symbol!("x")]);
//! println!("{expr}");
//! assert_eq!(expr.render().latex().to_string(), "x^{2}");
//! let opts = RenderOptions::new().num_exp_as_superscript(true);
//! assert_eq!(poly.render().with(&opts).to_string(), "x²");
//! ```
//!
//! - To change how a symbol looks for one printer, use [`Render::with_print`].
//!   To give it a default appearance, pass a [`PrintFragment`] to `symbol!(…, print = …)`.
//! - To browse a large expression, use [`Render::mathml_page`]. To export the
//!   whole expression as a single `<math>` element, use [`Render::mathml`].
//! - To add printing support to your own value or ring, implement [`Printable`]
//!   or [`PrintableRing`].

use std::{
    fmt::{self, Error, Write},
    sync::LazyLock,
};

use crate::{
    atom::{
        AddView, Atom, AtomCore, AtomView, FunctionBuilder, InlineVar, MulView, NumView, PowView,
        Symbol, VarView, representation::FunView,
    },
    coefficient::CoefficientView,
    domains::{SelfRing, finite_field::FiniteFieldCore, float::Complex, rational::Rational},
    state::State,
    utils::minimum_rotation_by,
};

pub use numerica::printer::*;

mod alphabet;
pub use alphabet::MathStyle;
mod precedence;
pub(crate) use precedence::Parent;
pub use precedence::{Associativity, InfixOperator, Precedence};
mod fragment;
#[doc(hidden)]
pub use fragment::{ApplyPrint, PrintSpec};
pub use fragment::{
    ArgumentSeparator, IndexPosition, PrintFragment, PrintOutput, PrintTransform, ScriptPair,
    TensorIndex,
};
pub(crate) use fragment::{CustomPrint, LayoutChecks, RegisteredDisplay};
mod render;
pub use render::*;
mod scoped;
use scoped::{Dispatch, PrintScope};
pub(crate) use scoped::{FlatScope, PrintCache};
pub use scoped::{PrintError, PrintRejection};
mod layout;
pub use layout::Accent;
pub mod mathml;
mod notation;
mod view;
use layout::{Delimiters, Script};
use view::{Backend, PrintFragmentView};

/// Track if Symbolica should colorize output, based on the `SYMBOLICA_COLOR` environment variable or if stdout is a terminal.
static SHOULD_COLORIZE: LazyLock<bool> = LazyLock::new(|| {
    std::env::var("SYMBOLICA_COLOR")
        .map(|v| v != "0")
        .unwrap_or_else(|_| *TERMINAL_OUTPUT)
});

/// Wrap a printable object with ANSI escape codes for coloring and styling in terminal output.
pub struct AnsiWrap<T> {
    /// The object to display.
    pub value: T,
    /// ANSI style code; the styling methods set its bold, dimmed, and italic bits.
    pub mode: u8,
    /// Foreground color index in the ANSI 256-color palette.
    pub color: u8,
    /// Policy controlling whether escape codes are emitted.
    pub color_mode: ColorMode,
}

impl<T: fmt::Display> From<T> for AnsiWrap<T> {
    fn from(value: T) -> Self {
        AnsiWrap::new(value)
    }
}

impl<T> AnsiWrap<T> {
    /// Wrap a value with automatic color detection and no text style.
    pub const fn new(value: T) -> Self {
        Self {
            value,
            mode: 0,
            color: 0,
            color_mode: ColorMode::Auto,
        }
    }

    /// Wrap a value with a red foreground.
    pub const fn red(value: T) -> Self {
        Self::new(value).color(1)
    }

    /// Wrap a value with a yellow foreground.
    pub const fn yellow(value: T) -> Self {
        Self::new(value).color(3)
    }

    /// Wrap a value with a purple foreground.
    pub const fn purple(value: T) -> Self {
        Self::new(value).color(5)
    }

    /// Wrap a value with a cyan foreground.
    pub const fn cyan(value: T) -> Self {
        Self::new(value).color(6)
    }

    /// Wrap a value with a bright magenta foreground.
    pub const fn bright_magenta(value: T) -> Self {
        Self::new(value).color(13)
    }

    /// Set the foreground color using an ANSI 256-color palette index.
    pub const fn color(mut self, color: u8) -> Self {
        self.color = color;
        self
    }

    /// Set whether styling is automatic, always enabled, or disabled.
    pub const fn color_mode(mut self, color_mode: ColorMode) -> Self {
        self.color_mode = color_mode;
        self
    }

    /// Enable bold styling.
    pub const fn bold(mut self) -> Self {
        self.mode |= 1;
        self
    }

    /// Enable dimmed styling.
    pub const fn dimmed(mut self) -> Self {
        self.mode |= 2;
        self
    }

    /// Enable italic styling.
    pub const fn italic(mut self) -> Self {
        self.mode |= 4;
        self
    }

    /// Return the cached automatic color decision. `SYMBOLICA_COLOR=0` disables
    /// color, any other value enables it; when unset, stdout must be a terminal.
    pub fn should_colorize() -> bool {
        *SHOULD_COLORIZE
    }

    fn write_start(&self, out: &mut impl fmt::Write) -> fmt::Result {
        write!(out, "\x1b[{};38;5;{}m", self.mode, self.color)
    }

    /// Return whether styling is enabled under the given policy.
    pub fn should_colorize_with_mode(color_mode: ColorMode) -> bool {
        match color_mode {
            ColorMode::Auto => *SHOULD_COLORIZE,
            ColorMode::Always => true,
            ColorMode::Never => false,
        }
    }

    /// Calculate the character length after stripping ANSI escape codes, for use in alignment and formatting decisions.
    pub fn ansi_stripped_len(a: T) -> usize
    where
        T: AsRef<str>,
    {
        let s = a.as_ref();
        let mut in_ansi = false;
        let mut len = 0;
        for c in s.chars() {
            if c == '\x1b' {
                in_ansi = true;
            } else if in_ansi && c == 'm' {
                in_ansi = false;
            } else if !in_ansi {
                len += 1;
            }
        }
        len
    }
}

impl<T: fmt::Display> fmt::Display for AnsiWrap<T> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        if Self::should_colorize_with_mode(self.color_mode) {
            self.write_start(f)?;
            write!(f, "{}\x1b[0m", self.value)
        } else {
            write!(f, "{}", self.value)
        }
    }
}

enum AnsiHtmlStyle {
    Reset,
    Open { mode: u8, color: Option<u8> },
}

/// A wrapper around an ANSI escaped string that converts it to HTML color tags
/// when displayed.
pub struct AnsiHtmlFormatter<'a> {
    formatted: &'a str,
}

impl<'a> AnsiHtmlFormatter<'a> {
    /// Creates a new formatter with the given formatted string.
    pub const fn new(formatted: &'a str) -> Self {
        Self { formatted }
    }

    /// Escape text that will be embedded into an HTML fragment.
    pub fn escape_html(input: &str) -> String {
        let mut out = String::with_capacity(input.len());

        for c in input.chars() {
            match c {
                '&' => out.push_str("&amp;"),
                '<' => out.push_str("&lt;"),
                '>' => out.push_str("&gt;"),
                '"' => out.push_str("&quot;"),
                '\'' => out.push_str("&#39;"),
                _ => out.push(c),
            }
        }

        out
    }

    fn parse_style(input: &str) -> Option<(AnsiHtmlStyle, &str)> {
        let sequence = input.strip_prefix("\u{1b}[")?;
        let sequence_end = sequence.find('m')?;
        let params = &sequence[..sequence_end];
        let rest = &sequence[sequence_end + 1..];

        if params.is_empty() || params == "0" {
            return Some((AnsiHtmlStyle::Reset, rest));
        }

        let parts: Vec<u8> = params
            .split(';')
            .map(str::parse)
            .collect::<Result<_, _>>()
            .ok()?;

        if parts.len() == 4 && parts[1] == 38 && parts[2] == 5 {
            return Some((
                AnsiHtmlStyle::Open {
                    mode: parts[0],
                    color: Some(parts[3]),
                },
                rest,
            ));
        }

        let mut mode = 0;
        let mut color = None;
        let mut i = 0;

        while i < parts.len() {
            match parts[i] {
                0 => {
                    mode = 0;
                    color = None;
                }
                1 => mode |= 1,
                2 => mode |= 2,
                3 => mode |= 4,
                22 => mode &= !(1 | 2),
                23 => mode &= !4,
                30..=37 => color = Some(parts[i] - 30),
                39 => color = None,
                90..=97 => color = Some(parts[i] - 90 + 8),
                38 if i + 2 < parts.len() && parts[i + 1] == 5 => {
                    color = Some(parts[i + 2]);
                    i += 2;
                }
                _ => {}
            }

            i += 1;
        }

        if mode == 0 && color.is_none() {
            Some((AnsiHtmlStyle::Reset, rest))
        } else {
            Some((AnsiHtmlStyle::Open { mode, color }, rest))
        }
    }

    fn write_escaped<W: Write>(html: &mut W, text: &str) -> fmt::Result {
        for c in text.chars() {
            match c {
                '&' => html.write_str("&amp;")?,
                '<' => html.write_str("&lt;")?,
                '>' => html.write_str("&gt;")?,
                _ => html.write_char(c)?,
            }
        }

        Ok(())
    }

    fn write_span<W: Write>(html: &mut W, mode: u8, color: Option<u8>) -> fmt::Result {
        html.write_str("<span")?;

        if mode != 0 || color.is_some() {
            html.write_str(" style=\"")?;

            let mut needs_separator = false;

            if let Some(color) = color {
                let (red, green, blue) = Self::xterm_color(color);
                write!(html, "color: rgb({red}, {green}, {blue})")?;
                needs_separator = true;
            }

            if mode & 1 != 0 {
                if needs_separator {
                    html.write_str("; ")?;
                }
                html.write_str("font-weight: bold")?;
                needs_separator = true;
            }

            if mode & 2 != 0 {
                if needs_separator {
                    html.write_str("; ")?;
                }
                html.write_str("opacity: 0.65")?;
                needs_separator = true;
            }

            if mode & 4 != 0 {
                if needs_separator {
                    html.write_str("; ")?;
                }
                html.write_str("font-style: italic")?;
            }

            html.write_str("\"")?;
        }

        html.write_str(">")
    }

    fn xterm_color(color: u8) -> (u8, u8, u8) {
        const ANSI_COLORS: [(u8, u8, u8); 16] = [
            (0, 0, 0),
            (205, 0, 0),
            (0, 205, 0),
            (205, 205, 0),
            (0, 0, 238),
            (205, 0, 205),
            (0, 205, 205),
            (229, 229, 229),
            (127, 127, 127),
            (255, 0, 0),
            (0, 255, 0),
            (255, 255, 0),
            (92, 92, 255),
            (255, 0, 255),
            (0, 255, 255),
            (255, 255, 255),
        ];
        const COLOR_CUBE: [u8; 6] = [0, 95, 135, 175, 215, 255];

        if color < 16 {
            return ANSI_COLORS[color as usize];
        }

        if color < 232 {
            let color = color - 16;
            return (
                COLOR_CUBE[(color / 36) as usize],
                COLOR_CUBE[((color / 6) % 6) as usize],
                COLOR_CUBE[(color % 6) as usize],
            );
        }

        let level = 8 + (color - 232) * 10;
        (level, level, level)
    }
}

impl fmt::Display for AnsiHtmlFormatter<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut remaining = self.formatted;
        let mut span_is_open = false;

        f.write_str("<div style=\"white-space: pre-wrap; margin: 0;\">")?;

        while let Some(escape_start) = remaining.find('\u{1b}') {
            Self::write_escaped(f, &remaining[..escape_start])?;
            remaining = &remaining[escape_start..];

            if let Some((style, rest)) = Self::parse_style(remaining) {
                if span_is_open {
                    f.write_str("</span>")?;
                    span_is_open = false;
                }

                if let AnsiHtmlStyle::Open { mode, color } = style {
                    Self::write_span(f, mode, color)?;
                    span_is_open = true;
                }

                remaining = rest;
            } else {
                remaining = &remaining['\u{1b}'.len_utf8()..];
            }
        }

        Self::write_escaped(f, remaining)?;

        if span_is_open {
            f.write_str("</span>")?;
        }

        f.write_str("</div>")
    }
}

/// A function that takes an atom and prints it in a custom way.
/// If the function returns `None`, the default printing is used.
pub type PrintFunction = Box<
    dyn Fn(AtomView, &legacy::PrintOptions, &legacy::PrintState) -> Option<String> + Send + Sync,
>;

macro_rules! define_formatters {
    ($($a:ident),*) => {
        $(
        trait $a {
            fn fmt_debug(
                &self,
                f: &mut fmt::Formatter,
            ) -> fmt::Result;

            fn fmt_output<W: std::fmt::Write>(
                &self,
                f: &mut W,
                print_opts: &RenderOptions,
                print_state: Frame,
                scope: &mut FlatScope<'_>,
            ) -> Result<bool, Error>;
        })+
    };
}

define_formatters!(
    FormattedPrintVar,
    FormattedPrintNum,
    FormattedPrintFn,
    FormattedPrintPow,
    FormattedPrintMul,
    FormattedPrintAdd
);

/// Display an expression with [`PrintOptions`]. For presets see [`RenderExt`].
///
/// # Examples
///
/// ```
/// use symbolica::prelude::*;
/// let a = parse!("x + y");
/// println!("{}", AtomPrinter::new_with_options(a.as_view(), PrintOptions::latex()));
/// ```
pub struct AtomPrinter<'a> {
    /// The expression to display.
    pub atom: AtomView<'a>,
    /// Options controlling expression layout, notation, and styling.
    pub print_opts: legacy::PrintOptions,
}

impl<'a> AtomPrinter<'a> {
    /// Create a new atom printer with default printing options.
    pub fn new(atom: AtomView<'a>) -> AtomPrinter<'a> {
        AtomPrinter {
            atom,
            print_opts: legacy::PrintOptions::for_display(),
        }
    }

    /// Create a printer for `atom` using the supplied formatting options.
    pub fn new_with_options(
        atom: AtomView<'a>,
        print_opts: legacy::PrintOptions,
    ) -> AtomPrinter<'a> {
        AtomPrinter { atom, print_opts }
    }

    /// Write a multiplication sign with the original formatting settings.
    pub fn format_multiplication<W: fmt::Write>(
        f: &mut W,
        opts: &legacy::PrintOptions,
    ) -> fmt::Result {
        Self::multiplication(f, &opts.clone().into())
    }

    /// Write a bracket with the original formatting settings.
    pub fn format_bracket<W: fmt::Write>(
        bracket: char,
        f: &mut W,
        opts: &legacy::PrintOptions,
        state: legacy::PrintState,
    ) -> fmt::Result {
        Self::bracket(bracket, f, &opts.clone().into(), &Frame::from_legacy(state))
    }

    /// Format integer digits with the original formatting settings.
    pub fn format_digits<W: fmt::Write>(
        s: String,
        opts: &legacy::PrintOptions,
        state: &legacy::PrintState,
        f: &mut W,
    ) -> fmt::Result {
        Self::digits(s, &opts.clone().into(), &Frame::from_legacy(*state), f)
    }

    /// Write the separator between two factors of a product. LaTeX and Typst
    /// use implicit multiplication, as in typeset mathematics.
    pub(crate) fn multiplication<W: std::fmt::Write>(
        f: &mut W,
        opts: &RenderOptions,
    ) -> fmt::Result {
        if opts.mode.is_latex() || opts.mode.is_typst() {
            f.write_char(' ')
        } else {
            f.write_char(opts.style.multiplication_operator.unwrap_or('*'))
        }
    }

    /// Write a bracket using the selected output format and bracket color.
    pub(crate) fn bracket<W: std::fmt::Write>(
        bracket: char,
        f: &mut W,
        opts: &RenderOptions,
        print_state: &Frame,
    ) -> fmt::Result {
        if opts.mode.is_latex() {
            return if bracket == '(' {
                f.write_str("\\left(")
            } else if bracket == ')' {
                f.write_str("\\right)")
            } else {
                f.write_char(bracket)
            };
        }

        if let Some(bracket_colors) = opts.style.bracket_level_colors {
            f.write_fmt(format_args!(
                "{}",
                AnsiWrap::new(bracket.encode_utf8(&mut [0; 4]))
                    .color(bracket_colors[print_state.position.bracket_level.min(15) as usize])
                    .color_mode(opts.style.color_mode)
            ))?;
        } else {
            f.write_char(bracket)?;
        }
        Ok(())
    }

    // None means a compact Unicode superscript. Defer the integer check
    // until the output actually supports compact scripts.
    pub(crate) fn exponent_delimiters(
        opts: &RenderOptions,
        integer: impl FnOnce() -> bool,
    ) -> Option<(&'static str, &'static str)> {
        if opts.mode.is_symbolica() && opts.style.num_exp_as_superscript && integer() {
            None
        } else if opts.mode.is_latex() {
            let d = Script::Super.delimiters(opts.mode);
            Some((d.between, d.close))
        } else if opts.mode.is_sympy() || opts.style.double_star_for_exponentiation {
            Some(("**", ""))
        } else {
            Some(("^", ""))
        }
    }

    fn exponent<W: fmt::Write>(
        f: &mut W,
        opts: &RenderOptions,
        mut state: Frame,
        integer: impl FnOnce() -> bool,
        value: impl FnOnce(&mut W, Frame) -> fmt::Result,
    ) -> fmt::Result {
        let delimiters = Self::exponent_delimiters(opts, integer);
        state = state.placed(PrintRole::Exponent);
        state.position.parent = Parent::Free;
        state.position.unit = false;
        state.position.superscript = delimiters.is_none();
        state.position.exponent = !state.position.superscript && !opts.mode.is_latex();
        if let Some((open, _)) = delimiters {
            f.write_str(open)?;
        }
        value(f, state)?;
        if let Some((_, close)) = delimiters
            && !close.is_empty()
        {
            f.write_str(close)?;
        }
        Ok(())
    }

    pub(crate) fn rational_exponent<W: fmt::Write>(
        e: &Rational,
        opts: &RenderOptions,
        state: Frame,
        f: &mut W,
    ) -> fmt::Result {
        Self::exponent(
            f,
            opts,
            state,
            || e.is_integer(),
            |f, state| {
                if state.position.superscript {
                    Script::Super.write_integer(&e.numerator_ref().to_string(), f)
                } else {
                    opts.write_printable(e, state, f).map(|_| ())
                }
            },
        )
    }

    /// Format an integer. Input must be digits only.
    pub(crate) fn digits<W: std::fmt::Write>(
        s: String,
        opts: &RenderOptions,
        print_state: &Frame,
        f: &mut W,
    ) -> fmt::Result {
        if print_state.position.superscript && opts.mode.is_symbolica() {
            return Script::Super.write_integer(&s, f);
        }

        opts.numbers.write_digits(&s, f)
    }
}

impl fmt::Display for AtomPrinter<'_> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        self.atom
            .format(
                f,
                &self.print_opts.clone().update_with_fmt(f),
                legacy::PrintState::from_fmt(f),
            )
            .map(|_| ())
    }
}

/// Settings for canonical ordering of atoms when printing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CanonicalOrderingSettings {
    pub(crate) include_namespace: bool,
    pub(crate) include_attributes: bool,
    pub(crate) hide_namespace: Option<&'static str>,
}

impl Default for CanonicalOrderingSettings {
    fn default() -> Self {
        Self {
            include_namespace: true,
            include_attributes: true,
            hide_namespace: None,
        }
    }
}

impl CanonicalOrderingSettings {
    fn write_symbol(&self, symbol: Symbol, out: &mut String) {
        let mut opts = RenderOptions::file()
            .include_attributes(self.include_attributes)
            .hide_all_namespaces(!self.include_namespace && !self.include_attributes);
        if self.include_namespace && !self.include_attributes {
            opts.namespaces.hide_namespace = self.hide_namespace.map(std::borrow::Cow::Borrowed);
        }
        symbol
            .format_with_custom(&opts, Frame::ROOT, false, out)
            .unwrap();
    }

    /// Create canonical ordering settings with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Enable or disable namespaces in the canonical ordering.
    pub fn include_namespace(mut self, include_namespace: bool) -> Self {
        self.include_namespace = include_namespace;
        self
    }

    /// Enable or disable attributes in the canonical ordering.
    pub fn include_attributes(mut self, include_attributes: bool) -> Self {
        self.include_attributes = include_attributes;
        self
    }

    /// Hide a namespace during canonical ordering.
    pub fn hide_namespace(mut self, hide_namespace: Option<&'static str>) -> Self {
        self.hide_namespace = hide_namespace;
        self
    }
}

impl AtomView<'_> {
    fn fmt_debug(&self, fmt: &mut fmt::Formatter) -> fmt::Result {
        match self {
            AtomView::Num(n) => n.fmt_debug(fmt),
            AtomView::Var(v) => v.fmt_debug(fmt),
            AtomView::Fun(f) => f.fmt_debug(fmt),
            AtomView::Pow(p) => p.fmt_debug(fmt),
            AtomView::Mul(m) => m.fmt_debug(fmt),
            AtomView::Add(a) => a.fmt_debug(fmt),
        }
    }

    pub(crate) fn format<W: std::fmt::Write>(
        &self,
        fmt: &mut W,
        opts: &legacy::PrintOptions,
        print_state: legacy::PrintState,
    ) -> Result<bool, Error> {
        let options = RenderOptions::from(opts.clone());
        let frame = Frame::from_legacy(print_state);
        if opts.mode.is_mathml() {
            return self.format_mathml(fmt, &options, frame);
        }
        self.format_scoped(fmt, &options, frame, &mut PrintCache::default().flat())
    }

    fn format_scoped<W: fmt::Write>(
        &self,
        fmt: &mut W,
        opts: &RenderOptions,
        print_state: Frame,
        scope: &mut FlatScope<'_>,
    ) -> Result<bool, Error> {
        match self {
            AtomView::Num(n) => n.fmt_output(fmt, opts, print_state, scope),
            AtomView::Var(v) => v.fmt_output(fmt, opts, print_state, scope),
            AtomView::Fun(f) => f.fmt_output(fmt, opts, print_state, scope),
            AtomView::Pow(p) => p.fmt_output(fmt, opts, print_state, scope),
            AtomView::Mul(t) => t.fmt_output(fmt, opts, print_state, scope),
            AtomView::Add(e) => e.fmt_output(fmt, opts, print_state, scope),
        }
    }

    // A symbol may have a structured display of its own. Carry the parent
    // through dispatch so we never probe a callback to ask how it binds.
    fn format_operand<W: fmt::Write>(
        self,
        out: &mut W,
        opts: &RenderOptions,
        state: Frame,
        parent: Parent,
        scope: &mut FlatScope<'_>,
    ) -> fmt::Result {
        match self {
            AtomView::Fun(f) => {
                f.format_in(None, out, opts, state, parent, scope)?;
            }
            AtomView::Var(v) => {
                v.format_in(out, opts, state, parent, scope)?;
            }
            _ => {
                let wrap = parent.groups_native(self, opts.mode);
                if wrap && opts.mode.is_symbolica() {
                    AtomPrinter::bracket('(', out, opts, &state)?;
                } else if wrap {
                    out.write_char('(')?;
                }
                self.format_scoped(out, opts, state.clone(), scope)?;
                if wrap && opts.mode.is_symbolica() {
                    AtomPrinter::bracket(')', out, opts, &state)?;
                } else if wrap {
                    out.write_char(')')?;
                }
            }
        }
        Ok(())
    }

    /// Construct a printer for the atom with special options.
    pub(crate) fn printer(&self, opts: legacy::PrintOptions) -> AtomPrinter<'_> {
        AtomPrinter::new_with_options(*self, opts)
    }

    pub(crate) fn to_canonically_ordered_string(
        &self,
        settings: CanonicalOrderingSettings,
    ) -> String {
        let fixed = self.canonical_string_sign_fix(&settings);
        fixed.as_view().to_canonical_string_symmetric(&settings)
    }

    /// Print the atom in a form that is unique and independent of any implementation details.
    pub(crate) fn to_canonical_string(&self) -> String {
        let settings = CanonicalOrderingSettings::default();
        let fixed = self.canonical_string_sign_fix(&settings);
        fixed.as_view().to_canonical_string_symmetric(&settings)
    }

    /// Print the atom in a form that is unique and independent of any implementation details,
    /// treating all antisymmetric functions as symmetric.
    fn to_canonical_string_symmetric(&self, settings: &CanonicalOrderingSettings) -> String {
        let mut s = String::new();
        self.to_canonical_view_impl(settings, &mut s);
        s
    }

    /// Fix the sign of antisymmetric functions so that they can be treated as symmetric under
    /// canonical string ordering.
    fn canonical_string_sign_fix(&self, settings: &CanonicalOrderingSettings) -> Atom {
        match self {
            AtomView::Num(_) | AtomView::Var(_) => self.to_owned(),
            AtomView::Fun(f) => {
                let mut fb = FunctionBuilder::new(f.get_symbol());
                for aa in f.iter() {
                    fb = fb.add_arg(aa.canonical_string_sign_fix(settings));
                }

                // sign changes in the arguments may cause a reordering, and linearity may
                // move minus sign out of the function
                let res = fb.finish();

                if f.is_antisymmetric() {
                    fn sort_args(ff: &FunView, settings: &CanonicalOrderingSettings) -> Atom {
                        let mut args = vec![];
                        for (i, aa) in ff.iter().enumerate() {
                            // all antisymmetric functions in the arguments can be treated as symmetric under canonical string ordering
                            args.push((aa.to_canonical_string_symmetric(settings), i));
                        }

                        args.sort();

                        if ff.is_antisymmetric() {
                            // find the number of swaps needed to sort the arguments
                            let mut order: Vec<_> = (0..args.len())
                                .map(|i| args.iter().position(|(_, j)| *j == i).unwrap())
                                .collect();
                            let mut swaps = 0;
                            for i in 0..order.len() {
                                let pos = order[i..].iter().position(|&x| x == i).unwrap();
                                order.copy_within(i..i + pos, i + 1);
                                swaps += pos;
                            }

                            if swaps % 2 == 1 {
                                return -ff.as_view();
                            }
                        }

                        ff.as_view().to_owned()
                    }

                    match res.as_view() {
                        AtomView::Fun(ff) => sort_args(&ff, settings),
                        AtomView::Mul(m) => {
                            // find the antisymmetric function in the product
                            let mut it = m.iter();
                            let first = it.next().unwrap_or_else(|| {
                                panic!("Expected at least two terms in product: {}", self)
                            });
                            let second = it.next().unwrap_or_else(|| {
                                panic!("Expected at least one term in product: {}", self)
                            });
                            if it.next().is_some() {
                                panic!("Expected at most two terms in product: {}", self);
                            }

                            if let AtomView::Fun(fff) = first {
                                sort_args(&fff, settings) * second
                            } else if let AtomView::Fun(fff) = second {
                                sort_args(&fff, settings) * first
                            } else {
                                panic!(
                                    "Expected one term in product to be antisymmetric function: {}",
                                    self
                                );
                            }
                        }
                        _ => panic!(
                            "Unexpected result from antisymmetric function sign fix of {}",
                            self
                        ),
                    }
                } else {
                    res
                }
            }
            AtomView::Pow(p) => {
                let (b, e) = p.get_base_exp();
                b.canonical_string_sign_fix(settings)
                    .pow(e.canonical_string_sign_fix(settings))
            }
            AtomView::Mul(m) => {
                let mut terms = vec![];
                for x in m.iter() {
                    terms.push(x.canonical_string_sign_fix(settings));
                }

                Atom::product(&terms)
            }
            AtomView::Add(a) => {
                let mut terms = vec![];
                for x in a.iter() {
                    terms.push(x.canonical_string_sign_fix(settings));
                }

                Atom::sum(&terms)
            }
        }
    }

    fn to_canonical_view_impl(&self, settings: &CanonicalOrderingSettings, out: &mut String) {
        fn add_paren(cur: AtomView, s: AtomView) -> bool {
            if let AtomView::Pow(_) = cur {
                match s {
                    AtomView::Var(_) => false,
                    AtomView::Num(n) => match n.get_coeff_view() {
                        CoefficientView::Natural(c, d, ic, _) => c < 0 || ic != 0 || d != 1,
                        CoefficientView::Large(r, i) => {
                            r.is_negative() || !i.is_zero() || !r.to_rat().is_integer()
                        }
                        _ => true,
                    },
                    _ => true,
                }
            } else if let AtomView::Mul(_) = cur {
                matches!(s, AtomView::Add(_))
                    || matches!(s, AtomView::Num(n) if !n.get_coeff_view().is_real())
            } else {
                false
            }
        }

        match self {
            AtomView::Num(_) => write!(out, "{}", self.render().file()).unwrap(),
            AtomView::Var(v) => settings.write_symbol(v.get_symbol(), out),
            AtomView::Fun(f) => {
                settings.write_symbol(f.get_symbol(), out);
                out.push('(');

                let mut args = vec![];

                for x in f.iter() {
                    let mut arg = String::new();
                    x.to_canonical_view_impl(settings, &mut arg);
                    args.push(arg);
                }

                // The potential sign flip for antisymmetric functions should have been
                // taken into account in the input, by the canonical_string_sign_fix() function
                if f.is_symmetric() || f.is_antisymmetric() {
                    args.sort();
                } else if f.is_cyclesymmetric() {
                    // Atom ordering depends on registration; choose a rotation
                    // only after recursively rendering the canonical arguments.
                    let start = minimum_rotation_by(&args, Ord::cmp);
                    args.rotate_left(start);
                }

                for (i, arg) in args.iter().enumerate() {
                    if i > 0 {
                        write!(out, ",").unwrap();
                    }
                    write!(out, "{arg}").unwrap();
                }

                write!(out, ")").unwrap();
            }
            AtomView::Pow(p) => {
                let (b, e) = p.get_base_exp();

                if add_paren(*self, b) {
                    write!(out, "(").unwrap();
                    b.to_canonical_view_impl(settings, out);
                    write!(out, ")").unwrap();
                } else {
                    b.to_canonical_view_impl(settings, out);
                }

                if add_paren(*self, e) {
                    write!(out, "^(").unwrap();
                    e.to_canonical_view_impl(settings, out);
                    write!(out, ")").unwrap();
                } else {
                    write!(out, "^").unwrap();
                    e.to_canonical_view_impl(settings, out);
                }
            }
            AtomView::Mul(m) => {
                let mut terms = vec![];

                for x in m.iter() {
                    let mut term = if add_paren(*self, x) {
                        "(".to_string()
                    } else {
                        String::new()
                    };

                    x.to_canonical_view_impl(settings, &mut term);

                    if add_paren(*self, x) {
                        term.push(')');
                    }

                    terms.push(term);
                }

                terms.sort();

                for (i, term) in terms.iter().enumerate() {
                    if i > 0 {
                        write!(out, "*").unwrap();
                    }

                    write!(out, "{term}").unwrap();
                }
            }
            AtomView::Add(a) => {
                let mut terms = vec![];

                for x in a.iter() {
                    let mut term = if add_paren(*self, x) {
                        "(".to_string()
                    } else {
                        String::new()
                    };

                    x.to_canonical_view_impl(settings, &mut term);

                    if add_paren(*self, x) {
                        term.push(')');
                    }

                    terms.push(term);
                }

                terms.sort();

                for (i, term) in terms.iter().enumerate() {
                    if i > 0 {
                        write!(out, "+").unwrap();
                    }
                    write!(out, "{term}").unwrap();
                }
            }
        }
    }

    /// Estimate the length of the string representation of the atom, for use in deciding when to split terms onto new lines.
    fn estimate_char_length(&self, opts: &RenderOptions) -> usize {
        match self {
            AtomView::Num(n) => match n.get_coeff_view() {
                CoefficientView::Natural(num, den, num_i, den_i) => {
                    let mut len = 0;
                    if num <= 0 {
                        len += 1;
                    }
                    if num_i < 0 {
                        len += 1;
                    }
                    if num != 0 && num_i != 1 {
                        len += 1;
                    }

                    if num != 0 {
                        len += num.unsigned_abs().ilog10();
                    }
                    if num_i != 0 {
                        len += num_i.unsigned_abs().ilog10();
                    }
                    if den != 1 {
                        len += 1 + den.unsigned_abs().ilog10();
                    }
                    if den_i != 1 {
                        len += 1 + den_i.unsigned_abs().ilog10();
                    }

                    len as usize
                }
                CoefficientView::Large(_, _) => {
                    (self.get_byte_size() as f64 * 1.6) as usize // stored in hex
                }
                CoefficientView::Indeterminate | CoefficientView::Infinity(None) => 1,
                _ => self.get_byte_size(),
            },
            AtomView::Var(v) => {
                if !opts.namespaces.hide_all_namespaces {
                    v.get_symbol().get_name().len()
                } else {
                    v.get_symbol().get_stripped_name().len()
                }
            }
            AtomView::Fun(f) => {
                let mut len = 2;
                if !opts.namespaces.hide_all_namespaces {
                    len += f.get_symbol().get_name().len();
                } else {
                    len += f.get_symbol().get_stripped_name().len();
                }

                let iter = f.iter();
                if iter.len() > 0 {
                    len += iter.len() - 1;
                }
                for x in iter {
                    len += x.estimate_char_length(opts);
                }
                len
            }
            AtomView::Pow(p) => {
                let (b, e) = p.get_base_exp();
                b.estimate_char_length(opts) + e.estimate_char_length(opts) + 1
            }
            AtomView::Mul(m) => {
                let mut len = 0;
                let iter = m.iter();
                if iter.len() > 0 {
                    len += iter.len() - 1;
                }
                for x in iter {
                    len += x.estimate_char_length(opts);
                }
                len
            }
            AtomView::Add(a) => {
                let mut len = 0;
                let iter = a.iter();
                if iter.len() > 0 {
                    len += iter.len() - 1;
                }
                for x in iter {
                    len += x.estimate_char_length(opts);
                }
                len
            }
        }
    }
}

impl fmt::Debug for AtomView<'_> {
    fn fmt(&self, fmt: &mut fmt::Formatter) -> fmt::Result {
        if fmt.alternate() {
            self.fmt_debug(fmt)
        } else {
            std::fmt::Display::fmt(
                &AtomPrinter::new_with_options(*self, legacy::PrintOptions::file()),
                fmt,
            )
        }
    }
}

impl FormattedPrintVar for VarView<'_> {
    fn fmt_output<W: std::fmt::Write>(
        &self,
        f: &mut W,
        opts: &RenderOptions,
        print_state: Frame,
        scope: &mut FlatScope<'_>,
    ) -> Result<bool, Error> {
        self.format_in(
            f,
            opts,
            print_state.clone(),
            print_state.position.binding(),
            scope,
        )
    }

    fn fmt_debug(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_fmt(format_args!("{:?}", self))
    }
}

impl VarView<'_> {
    fn format_in<W: fmt::Write>(
        &self,
        f: &mut W,
        opts: &RenderOptions,
        print_state: Frame,
        parent: Parent,
        scope: &mut FlatScope<'_>,
    ) -> Result<bool, Error> {
        if print_state.position.signed {
            if print_state.position.top_level_add_child
                && opts.mode.is_symbolica()
                && opts.style.color_top_level_sum
            {
                f.write_fmt(format_args!(
                    "{}",
                    AnsiWrap::yellow("+").color_mode(opts.style.color_mode)
                ))?;
            } else {
                f.write_char('+')?;
            }
        }

        let id = self.get_symbol();
        if !id.write_display(self.as_view(), opts, print_state.clone(), parent, f, scope)? {
            id.format_with_custom(opts, print_state, false, f)?;
        }
        Ok(false)
    }
}

impl FormattedPrintNum for NumView<'_> {
    fn fmt_debug(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_fmt(format_args!("{:?}", self))
    }

    fn fmt_output<W: std::fmt::Write>(
        &self,
        f: &mut W,
        opts: &RenderOptions,
        mut print_state: Frame,
        _scope: &mut FlatScope<'_>,
    ) -> Result<bool, Error> {
        let d = self.get_coeff_view();

        let global_negative = match d {
            CoefficientView::Natural(n, _, ni, _) => n < 0 && ni == 0 || ni < 0 && n == 0,
            CoefficientView::Large(r, ri) => {
                r.is_negative() && ri.is_zero() || ri.is_negative() && r.is_zero()
            }
            _ => false,
        } && print_state.position.signed;

        print_state.position.superscript &= match d {
            CoefficientView::Natural(_, d, ni, _) => d == 1 && ni == 0,
            CoefficientView::Large(r, ri) => r.to_rat().is_integer() && ri.is_zero(),
            _ => false,
        };

        if global_negative {
            if print_state.position.top_level_add_child
                && opts.mode.is_symbolica()
                && opts.style.color_top_level_sum
            {
                f.write_fmt(format_args!(
                    "{}",
                    AnsiWrap::yellow("-").color_mode(opts.style.color_mode)
                ))?;
            } else if print_state.position.superscript {
                f.write_char('⁻')?;
            } else {
                f.write_char('-')?;
            }

            print_state.position.signed = false;
        } else if print_state.position.signed {
            if print_state.position.top_level_add_child
                && opts.mode.is_symbolica()
                && opts.style.color_top_level_sum
            {
                f.write_fmt(format_args!(
                    "{}",
                    AnsiWrap::yellow("+").color_mode(opts.style.color_mode)
                ))?;
            } else {
                f.write_char('+')?;
            }

            print_state.position.signed = false;
        }

        // Ordinary integer coefficients and exponents need neither a pair
        // of rationals nor the grouping rules for complex numbers.
        if let CoefficientView::Natural(n, 1, 0, _) = d
            && (n >= 0 || global_negative)
            && !print_state.position.superscript
            && opts.numbers.thousands_separator.is_none()
        {
            let magnitude = n.unsigned_abs();
            if print_state.position.unit && magnitude == 1 {
                return Ok(true);
            }
            write!(f, "{magnitude}")?;
            return Ok(false);
        }

        let i_str = if opts.mode.is_symbolica()
            && opts.style.color_builtin_symbols
            && AnsiWrap::<&str>::should_colorize_with_mode(opts.style.color_mode)
        {
            "\u{1b}\u{5b}\u{33}\u{35}\u{6d}\u{1d456}\u{1b}\u{5b}\u{30}\u{6d}"
        } else if opts.mode.is_mathematica() {
            "I"
        } else if opts.mode.is_latex() {
            "i"
        } else {
            "𝑖"
        };

        fn print_complex_rational<W: std::fmt::Write>(
            real: Rational,
            imag: Rational,
            global_negative: bool,
            i_str: &str,
            print_state: Frame,
            f: &mut W,
            opts: &RenderOptions,
        ) -> Result<bool, Error> {
            if imag.is_zero()
                && real.denominator_ref().is_one()
                && print_state.position.unit
                && (real.numerator_ref().is_one() || *real.numerator_ref() == -1)
            {
                if *real.numerator_ref() == -1 && !global_negative {
                    f.write_char('-')?;
                }
                return Ok(true);
            }

            let need_paren = (print_state.position.product()
                || print_state.position.exponent
                || print_state.position.power_base())
                && (!real.is_zero() && !imag.is_zero())
                || print_state.position.power_base()
                    && (real.is_negative() || !imag.is_zero() || !real.is_integer())
                || print_state.position.exponent && (!real.is_integer() || !imag.is_zero());

            if need_paren {
                AtomPrinter::bracket('(', f, opts, &print_state)?;
            }

            let suppress_imaginary_one =
                !opts.mode.is_mathematica() && imag.numerator_ref().abs().is_one();
            // Typst's slash only includes the adjacent factor unless the numerator is grouped.
            let group_imaginary_numerator =
                opts.mode.is_typst() && !imag.is_integer() && !suppress_imaginary_one;

            if !opts.mode.is_latex()
                && (opts.numbers.thousands_separator.is_some() || print_state.position.superscript)
            {
                if !real.is_zero() || imag.is_zero() {
                    if !global_negative && real.is_negative() {
                        if print_state.position.superscript {
                            f.write_char('⁻')?;
                        } else {
                            f.write_char('-')?;
                        }
                    }

                    AtomPrinter::digits(
                        real.numerator_ref().abs().to_string(),
                        opts,
                        &print_state,
                        f,
                    )?;
                    if !real.is_integer() {
                        f.write_char('/')?;
                        AtomPrinter::digits(
                            real.denominator_ref().to_string(),
                            opts,
                            &print_state,
                            f,
                        )?;
                    }
                }

                if !real.is_zero() && !imag.is_zero() && !imag.is_negative() {
                    f.write_char('+')?;
                }

                if !imag.is_zero() {
                    if !global_negative && imag.is_negative() {
                        f.write_char('-')?;
                    }
                    if group_imaginary_numerator {
                        f.write_char('(')?;
                    }
                    if !suppress_imaginary_one {
                        AtomPrinter::digits(
                            imag.numerator_ref().abs().to_string(),
                            opts,
                            &print_state,
                            f,
                        )?;
                    }
                    f.write_str(i_str)?;
                    if group_imaginary_numerator {
                        f.write_char(')')?;
                    }
                    if !imag.is_integer() {
                        f.write_char('/')?;
                        AtomPrinter::digits(
                            imag.denominator_ref().to_string(),
                            opts,
                            &print_state,
                            f,
                        )?;
                    }
                }
            } else {
                if !real.is_zero() || imag.is_zero() {
                    if !global_negative && real.is_negative() {
                        f.write_char('-')?;
                    }
                    if !real.is_integer() {
                        if opts.mode.is_latex() {
                            f.write_fmt(format_args!(
                                "\\frac{{{}}}{{{}}}",
                                real.numerator_ref().abs(),
                                real.denominator_ref()
                            ))?;
                        } else {
                            f.write_fmt(format_args!(
                                "{}/{}",
                                real.numerator_ref().abs(),
                                real.denominator_ref()
                            ))?;
                        }
                    } else {
                        f.write_fmt(format_args!("{}", real.numerator_ref().abs()))?;
                    }
                }

                if !real.is_zero() && !imag.is_zero() && !imag.is_negative() {
                    f.write_char('+')?;
                }

                if !imag.is_zero() {
                    if !global_negative && imag.is_negative() {
                        f.write_char('-')?;
                    }

                    if !imag.is_integer() && opts.mode.is_latex() {
                        f.write_str("\\frac{")?;
                        if !suppress_imaginary_one {
                            f.write_fmt(format_args!("{}", imag.numerator_ref().abs()))?;
                        }
                        f.write_fmt(format_args!("{i_str}}}{{{}}}", imag.denominator_ref()))?;
                    } else {
                        if group_imaginary_numerator {
                            f.write_char('(')?;
                        }
                        if !suppress_imaginary_one {
                            f.write_fmt(format_args!("{}", imag.numerator_ref().abs()))?;
                        }
                        f.write_str(i_str)?;
                        if group_imaginary_numerator {
                            f.write_char(')')?;
                        }
                        if !imag.is_integer() {
                            f.write_fmt(format_args!("/{}", imag.denominator_ref()))?;
                        }
                    }
                }
            }

            if need_paren {
                AtomPrinter::bracket(')', f, opts, &print_state)?;
            }

            Ok(false)
        }

        match d {
            CoefficientView::Natural(num, den, num_i, den_i) => {
                let real = Rational::from_int_unchecked(num, den);
                let imag = Rational::from_int_unchecked(num_i, den_i);

                print_complex_rational(real, imag, global_negative, i_str, print_state, f, opts)
            }
            CoefficientView::Float(r, i) => {
                if i.is_zero() {
                    opts.write_printable(&r.to_float(), print_state, f)
                } else {
                    opts.write_printable(&Complex::new(r.to_float(), i.to_float()), print_state, f)
                }
            }
            CoefficientView::Large(r, i) => {
                let real = r.to_rat();
                let imag = i.to_rat();

                print_complex_rational(real, imag, global_negative, i_str, print_state, f, opts)
            }
            CoefficientView::Indeterminate => {
                f.write_char('¿')?;
                Ok(false)
            }
            CoefficientView::Infinity(None) => {
                f.write_char('⧞')?;
                Ok(false)
            }
            CoefficientView::Infinity(Some((r, i))) => {
                let real = r.to_rat();
                let imag = i.to_rat();

                if imag.is_zero() {
                    if real.is_negative() {
                        if opts.mode.is_latex() {
                            f.write_str("-\\infty")?;
                        } else {
                            f.write_str("-∞")?;
                        }
                    } else if opts.mode.is_latex() {
                        f.write_str("\\infty")?;
                    } else {
                        f.write_char('∞')?;
                    }
                } else {
                    print_state.position.parent = Parent::Product;
                    print_complex_rational(
                        real,
                        imag,
                        global_negative,
                        i_str,
                        print_state,
                        f,
                        opts,
                    )?;

                    if opts.mode.is_latex() {
                        f.write_str(" \\infty")?;
                    } else {
                        AtomPrinter::multiplication(f, opts)?;
                        f.write_str(if opts.mode.is_typst() {
                            "infinity"
                        } else {
                            "∞"
                        })?;
                    }
                }
                Ok(false)
            }
            CoefficientView::FiniteField(num, fi) => {
                let ff = State::get_finite_field(fi);
                f.write_fmt(format_args!(
                    "[{}%{}]",
                    ff.from_element(&num),
                    ff.get_prime()
                ))?;
                Ok(false)
            }
            CoefficientView::RationalPolynomial(p) => {
                f.write_char('[')?;
                opts.write_printable(&p.deserialize(), print_state, f)?;
                f.write_char(']').map(|_| false)
            }
        }
    }
}

impl FormattedPrintMul for MulView<'_> {
    fn fmt_debug(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_fmt(format_args!("{:?}", self))
    }

    fn fmt_output<W: std::fmt::Write>(
        &self,
        f: &mut W,
        opts: &RenderOptions,
        mut print_state: Frame,
        scope: &mut FlatScope<'_>,
    ) -> Result<bool, Error> {
        let add_paren = print_state.position.exponent || print_state.position.power_base();
        if add_paren {
            if print_state.position.signed {
                print_state.position.signed = false;
                f.write_char('+')?;
            }

            AtomPrinter::bracket('(', f, opts, &print_state)?;
            print_state.position.exponent = false;
            print_state.position.parent = Parent::Free;
            print_state.position.bracket_level += 1;
        }

        print_state.position.parent = Parent::Product;

        let mut num_count = 0;
        let mut den_count = 0;

        let fraction = Delimiters::fraction(opts.mode);
        let stacked_fraction = if opts.mode.is_latex() || opts.mode.is_typst() {
            let den_count = self
                .iter()
                .filter(|x| {
                    if let AtomView::Pow(p) = x
                        && let AtomView::Num(n) = p.get_exp()
                        && let CoefficientView::Natural(num, _, 0, 1) = n.get_coeff_view()
                    {
                        num < 0
                    } else {
                        false
                    }
                })
                .count();

            if den_count > 0 {
                if self.get_nargs() - den_count == 1 {
                    print_state.position.parent = Parent::Free;
                }

                true
            } else {
                false
            }
        } else {
            false
        };

        if stacked_fraction {
            if print_state.position.signed {
                print_state.position.signed = false;
                f.write_char('+')?;
            }

            f.write_str(fraction.open)?;
        }

        // write the coefficient first
        let mut first = true;
        let mut skip_num = false;
        if let Some(AtomView::Num(n)) = self.iter().next() {
            // suppress one if there is another factor in the numerator
            print_state.position.unit = self.iter().skip(1).any(|x| {
                if let AtomView::Pow(p) = x {
                    let (_, e) = p.get_base_exp();
                    if let AtomView::Num(n) = e
                        && let CoefficientView::Natural(num, _, 0, 1) = n.get_coeff_view()
                        && num < 0
                    {
                        return false;
                    }
                }
                true
            });
            first = n.fmt_output(f, opts, print_state.clone(), scope)?;
            print_state.position.unit = false;
            skip_num = true;
            num_count += 1;
        } else if print_state.position.signed {
            if print_state.position.top_level_add_child
                && opts.mode.is_symbolica()
                && opts.style.color_top_level_sum
            {
                f.write_fmt(format_args!(
                    "{}",
                    AnsiWrap::yellow("+").color_mode(opts.style.color_mode)
                ))?;
            } else {
                f.write_char('+')?;
            }
        }

        print_state.position.descend(PrintRole::Factor);
        print_state.position.signed = false;

        let global_split = if !opts.layout.fill_indented_lines
            && let Some(max) = opts.layout.max_line_length
        {
            self.get_byte_size() > max + max / 2
                || self.as_view().estimate_char_length(opts)
                    + print_state.position.indentation_level as usize * opts.layout.indentation
                    > max
        } else {
            false
        };

        let mut last_factor_has_brackets = false;
        let old_ident_level = print_state.position.indentation_level;
        let mut char_count =
            print_state.position.indentation_level as usize * opts.layout.indentation;
        let mut den_char_count = 0;
        let mut count = 0; //if skip_num { 1 } else { 0 };
        let mut was_split = false;
        for x in self.iter().skip(if skip_num { 1 } else { 0 }) {
            // count and skip denominators
            if let AtomView::Pow(p) = x {
                let (_, e) = p.get_base_exp();
                if let AtomView::Num(n) = e
                    && let CoefficientView::Natural(num, _, 0, 1) = n.get_coeff_view()
                    && num < 0
                {
                    den_count += 1;

                    if opts.layout.fill_indented_lines && opts.layout.max_line_length.is_some() {
                        den_char_count += x.estimate_char_length(opts);
                    }
                    continue;
                }
            }

            num_count += 1;

            let (local_split, arg_char_len, arg_splits_with_brackets) =
                if opts.layout.fill_indented_lines
                    && let Some(max) = opts.layout.max_line_length
                {
                    let arg_char_len = x.estimate_char_length(opts);
                    (
                        char_count + arg_char_len > max,
                        arg_char_len,
                        matches!(x, AtomView::Fun(_) | AtomView::Add(_))
                            && arg_char_len
                                + print_state.position.indentation_level as usize
                                    * opts.layout.indentation
                                > max,
                    )
                } else {
                    (false, 0, false)
                };

            if global_split || local_split {
                if count >= 1 {
                    print_state.position.indentation_level = old_ident_level + 1;
                }

                if count > 0 && !last_factor_has_brackets {
                    f.write_char('\n')?;

                    for _ in
                        0..print_state.position.indentation_level as usize * opts.layout.indentation
                    {
                        f.write_char(' ')?;
                    }

                    was_split = true;
                    char_count = print_state.position.indentation_level as usize
                        * opts.layout.indentation
                        + 1;
                }
            }

            // if the current arg ends with a bracket on a new line, reset the char count of the current line
            last_factor_has_brackets = arg_splits_with_brackets;
            if last_factor_has_brackets {
                char_count =
                    print_state.position.indentation_level as usize * opts.layout.indentation + 1;
            } else {
                char_count += arg_char_len;
            }

            if !first {
                AtomPrinter::multiplication(f, opts)?;
            }

            x.format_scoped(f, opts, print_state.clone(), scope)?;

            first = false;
            count += 1;
        }

        if den_count > 0 {
            if num_count == 0 {
                f.write_char('1')?;
            }

            print_state.position.parent = Parent::Product;

            if stacked_fraction {
                f.write_str(fraction.between)?;
                if den_count == 1 {
                    print_state.position.parent = Parent::Free;
                }
            }

            // always do a global check on the args to see if we need to put
            // the division on a new line
            if (global_split
                || opts.layout.fill_indented_lines
                    && if let Some(max) = opts.layout.max_line_length {
                        char_count + den_char_count > max
                    } else {
                        false
                    })
                && count >= 1
            {
                print_state.position.indentation_level = old_ident_level + 1;

                f.write_char('\n')?;
                for _ in
                    0..print_state.position.indentation_level as usize * opts.layout.indentation
                {
                    f.write_char(' ')?;
                }

                char_count =
                    print_state.position.indentation_level as usize * opts.layout.indentation + 2;
            } else {
                char_count += 2;
            }

            if !opts.mode.is_latex() && !opts.mode.is_typst() {
                f.write_char('/')?;
            }

            if !opts.mode.is_latex() && !opts.mode.is_typst() && den_count > 1 {
                AtomPrinter::bracket('(', f, opts, &print_state)?;
                print_state.position.bracket_level += 1;
            }

            count = 0;
            first = true;
            last_factor_has_brackets = false;
            for x in self.iter() {
                if let AtomView::Pow(p) = x {
                    let (b, e) = p.get_base_exp();
                    if let AtomView::Num(n) = e
                        && let CoefficientView::Natural(num, den, 0, 1) = n.get_coeff_view()
                        && num < 0
                    {
                        let (local_split, arg_char_len, arg_splits_with_brackets) =
                            if opts.layout.fill_indented_lines
                                && let Some(max) = opts.layout.max_line_length
                            {
                                let arg_char_len = x.estimate_char_length(opts);
                                (
                                    char_count + arg_char_len > max,
                                    arg_char_len,
                                    matches!(x, AtomView::Fun(_) | AtomView::Add(_))
                                        && arg_char_len
                                            + print_state.position.indentation_level as usize
                                                * opts.layout.indentation
                                            > max,
                                )
                            } else {
                                (false, 0, false)
                            };

                        if global_split || local_split {
                            if count >= 1 {
                                print_state.position.indentation_level = old_ident_level + 2;
                            }

                            if count > 0 && !last_factor_has_brackets {
                                f.write_char('\n')?;

                                for _ in 0..print_state.position.indentation_level as usize
                                    * opts.layout.indentation
                                {
                                    f.write_char(' ')?;
                                }

                                was_split = true;
                                char_count = print_state.position.indentation_level as usize
                                    * opts.layout.indentation
                                    + 1;
                            }
                        }

                        // if the current arg ends with a bracket on a new line, reset the char count of the current line
                        last_factor_has_brackets = arg_splits_with_brackets;
                        if last_factor_has_brackets {
                            char_count = print_state.position.indentation_level as usize
                                * opts.layout.indentation
                                + 1;
                        } else {
                            char_count += arg_char_len;
                        }

                        if !first {
                            AtomPrinter::multiplication(f, opts)?;
                        }

                        count += 1;
                        first = false;

                        let exp = Rational::new(num, den).neg();

                        let mut new_print_state = print_state.clone();
                        if exp.is_one() {
                            new_print_state.position.descend(PrintRole::Denominator);
                        } else {
                            new_print_state.position.descend(PrintRole::PowerBase);
                            new_print_state.position.parent = Parent::Power;
                        }
                        b.format_scoped(f, opts, new_print_state.clone(), scope)?;

                        if exp.is_one() {
                            continue;
                        }

                        AtomPrinter::rational_exponent(&exp, opts, new_print_state, f)?;
                    }
                }
            }

            if !opts.mode.is_latex() && !opts.mode.is_typst() && den_count > 1 {
                print_state.position.bracket_level -= 1;
                AtomPrinter::bracket(')', f, opts, &print_state)?;
            }

            if stacked_fraction {
                f.write_str(fraction.close)?;
            }
        }

        if add_paren {
            if was_split {
                print_state.position.indentation_level -= 1;
                f.write_char('\n')?;
                for _ in
                    0..print_state.position.indentation_level as usize * opts.layout.indentation
                {
                    f.write_char(' ')?;
                }
            }

            print_state.position.bracket_level -= 1;
            AtomPrinter::bracket(')', f, opts, &print_state)?;
        }
        Ok(false)
    }
}

impl<'a> FunView<'a> {
    // Only abbreviate der(d1,...,dn,f,x1,...,xn) for integer orders and
    // a bare name. In particular, taking the symbol of H(x) would lose x.
    pub(crate) fn derivative_head(&self) -> Option<(usize, AtomView<'a>)> {
        let n = self.get_nargs();
        if self.get_symbol() != Symbol::DERIVATIVE || n < 3 || n % 2 == 0 {
            return None;
        }
        let mut args = self.iter();
        let count = n / 2;
        if !args
            .by_ref()
            .take(count)
            .all(|d| alphabet::nonnegative_integer(d).is_some())
        {
            return None;
        }
        let head @ AtomView::Var(_) = args.next()? else {
            return None;
        };
        Some((count, head))
    }

    /// Format the function, potentially with a custom head.
    pub fn format<W: std::fmt::Write>(
        &self,
        custom_head: Option<&str>,
        f: &mut W,
        opts: &legacy::PrintOptions,
        print_state: legacy::PrintState,
    ) -> Result<bool, Error> {
        let print_state = Frame::from_legacy(print_state);
        self.format_in(
            custom_head,
            f,
            &opts.clone().into(),
            print_state.clone(),
            print_state.position.binding(),
            &mut PrintCache::default().flat(),
        )
    }

    fn format_in<W: fmt::Write>(
        &self,
        custom_head: Option<&str>,
        f: &mut W,
        opts: &RenderOptions,
        mut print_state: Frame,
        parent: Parent,
        scope: &mut FlatScope<'_>,
    ) -> Result<bool, Error> {
        if print_state.position.signed {
            if print_state.position.top_level_add_child
                && opts.mode.is_symbolica()
                && opts.style.color_top_level_sum
            {
                f.write_fmt(format_args!(
                    "{}",
                    AnsiWrap::yellow("+").color_mode(opts.style.color_mode)
                ))?;
            } else {
                f.write_char('+')?;
            }

            print_state.position.signed = false;
        }

        let id = self.get_symbol();

        if custom_head.is_none()
            && id.write_display(self.as_view(), opts, print_state.clone(), parent, f, scope)?
        {
            return Ok(false);
        }

        self.format_native(custom_head, f, opts, print_state, parent, scope)
    }

    fn format_native<W: fmt::Write>(
        &self,
        custom_head: Option<&str>,
        f: &mut W,
        opts: &RenderOptions,
        mut print_state: Frame,
        parent: Parent,
        scope: &mut FlatScope<'_>,
    ) -> Result<bool, Error> {
        let id = self.get_symbol();
        if opts.mode.is_symbolica()
            && opts.style.num_exp_as_superscript
            && let Some((count, head)) = self.derivative_head()
        {
            let child = print_state.child(PrintRole::Argument);
            head.format_operand(f, opts, child.clone(), Parent::DerivativeHead, scope)?;
            let mut arg_iter = self.iter();
            f.write_char('⁽')?;
            let mut superscript_state = child.placed(PrintRole::Superscript);
            superscript_state.position.superscript = true;
            for (i, order) in arg_iter.by_ref().take(count).enumerate() {
                if i > 0 {
                    f.write_char('˒')?;
                }
                order.format_scoped(f, opts, superscript_state.clone(), scope)?;
            }
            f.write_char('⁾')?;

            arg_iter.next(); // skip function name

            if print_state.position.bracket_level == 0 {
                print_state.position.bracket_level = 1;
            }

            let brackets = opts.style.function_brackets;

            AtomPrinter::bracket(brackets.0, f, opts, &print_state)?;
            print_state.position.bracket_level += 1;
            print_state = print_state.child(PrintRole::Argument);
            print_state.position.top_level_add_child = false;

            let mut first = true;
            for arg in arg_iter {
                if !first {
                    f.write_char(',')?;
                }
                first = false;
                arg.format_scoped(f, opts, print_state.clone(), scope)?;
            }

            print_state.position.bracket_level -= 1;
            AtomPrinter::bracket(brackets.1, f, opts, &print_state)?;
            return Ok(false);
        }

        let mut custom_head = custom_head;
        if custom_head.is_none()
            && (opts.mode.is_latex() || opts.mode.is_typst())
            && let Some(notation) = notation::notation(id)
        {
            let mut state = print_state.clone();
            state.position.bracket_level = state.position.bracket_level.max(1);
            let mut output = fragment::Flat::new(self.as_view(), opts, state, f, scope);
            if let Some(result) = output.builtin(notation, *self, parent) {
                result?;
                return Ok(false);
            }
            custom_head = notation.head().map(|h| h.name(opts.mode));
        }

        if let Some(custom_head) = custom_head {
            f.write_str(custom_head)?;
        } else if opts.mode.is_typst() {
            f.write_str("op(")?;
            id.format_with_custom(opts, print_state.clone(), false, f)?;
            f.write_str(")")?;
        } else {
            id.format_with_custom(opts, print_state.clone(), false, f)?;
        }

        if print_state.position.bracket_level == 0 {
            // the first level is only for top level products
            print_state.position.bracket_level = 1;
        }

        let brackets = opts.style.function_brackets;

        if opts.mode.is_latex() {
            f.write_str("\\!\\left(")?;
        } else if opts.mode.is_mathematica() {
            f.write_char('[')?;
        } else {
            AtomPrinter::bracket(brackets.0, f, opts, &print_state)?;
        }

        print_state.position.bracket_level += 1;

        print_state = print_state.child(PrintRole::Argument);
        print_state.position.top_level_add_child = false;

        let iter = self.iter();

        let global_split = if !opts.layout.fill_indented_lines
            && let Some(max) = opts.layout.max_line_length
        {
            self.get_byte_size() > max + max / 2
                || self.as_view().estimate_char_length(opts)
                    + print_state.position.indentation_level as usize * opts.layout.indentation
                    > max
        } else {
            false
        };

        let old_ident_level = print_state.position.indentation_level;

        // Only the line-filling algorithm needs the estimated head width.
        let fill_width = opts
            .layout
            .max_line_length
            .filter(|_| opts.layout.fill_indented_lines);
        let mut char_count = if fill_width.is_some() {
            print_state.position.indentation_level as usize * opts.layout.indentation
                + InlineVar::new(id).as_view().estimate_char_length(opts)
        } else {
            0
        };

        if global_split {
            print_state.position.indentation_level += 1;
        }

        let mut was_split = false;
        let mut first = true;
        for (arg_index, x) in iter.enumerate() {
            if opts.mode.is_mathematica() {
                if let AtomView::Var(s) = x
                    && s.get_symbol() == Symbol::SEP
                {
                    first = true;
                    f.write_str("][")?;
                    continue;
                }

                // curry the derivative function
                if id == Symbol::DERIVATIVE
                    && self.get_nargs() >= 3
                    && self.get_nargs() % 2 == 1
                    && arg_index == (self.get_nargs() - 1) / 2
                {
                    f.write_str("][")?;
                    x.format_scoped(f, opts, print_state.clone(), scope)?;
                    f.write_str("][")?;
                    first = true;
                    continue;
                }

                if id == Symbol::DERIVATIVE
                    && let AtomView::Fun(fun) = x
                {
                    f.write_str("][")?;
                    fun.get_symbol()
                        .format_with_custom(opts, print_state.clone(), true, f)?;
                    f.write_str("][")?;

                    first = true;
                    for x2 in fun.iter() {
                        if !first {
                            f.write_char(',')?;
                        } else {
                            first = false;
                        }

                        x2.format_scoped(f, opts, print_state.clone(), scope)?;
                    }
                    continue;
                }
            }

            if !first {
                f.write_char(',')?;
            }

            let (local_split, arg_char_len, arg_split) = if let Some(max) = fill_width {
                let arg_char_len = x.estimate_char_length(opts);
                (
                    char_count + arg_char_len > max,
                    arg_char_len,
                    print_state.position.indentation_level as usize * opts.layout.indentation
                        + arg_char_len
                        > max,
                )
            } else {
                (false, 0, false)
            };

            if !opts.mode.is_mathematica() {
                if !global_split && local_split {
                    print_state.position.indentation_level = old_ident_level + 1;
                }

                if local_split && first {
                    // the first argument splits, so move the closing
                    // bracket of a function to a new line
                    was_split = true;
                }

                if global_split || (local_split && (!first || !arg_split)) {
                    f.write_char('\n')?;
                    for _ in 0..print_state.position.indentation_level {
                        for _ in 0..opts.layout.indentation {
                            f.write_char(' ')?;
                        }
                    }

                    was_split = true;

                    char_count =
                        print_state.position.indentation_level as usize * opts.layout.indentation;
                }

                char_count += arg_char_len;
            }

            first = false;

            x.format_scoped(f, opts, print_state.clone(), scope)?;
        }

        if was_split {
            print_state.position.indentation_level -= 1;
            f.write_char('\n')?;
            for _ in 0..print_state.position.indentation_level as usize * opts.layout.indentation {
                f.write_char(' ')?;
            }
        }

        print_state.position.bracket_level -= 1;
        if opts.mode.is_latex() {
            f.write_str("\\right)")?;
        } else if opts.mode.is_mathematica() {
            f.write_char(']')?;
        } else {
            AtomPrinter::bracket(brackets.1, f, opts, &print_state)?;
        }

        Ok(false)
    }
}

impl FormattedPrintFn for FunView<'_> {
    fn fmt_output<W: std::fmt::Write>(
        &self,
        f: &mut W,
        opts: &RenderOptions,
        print_state: Frame,
        scope: &mut FlatScope<'_>,
    ) -> Result<bool, Error> {
        self.format_in(
            None,
            f,
            opts,
            print_state.clone(),
            print_state.position.binding(),
            scope,
        )
    }

    fn fmt_debug(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_fmt(format_args!("{:?}", self))
    }
}

impl FormattedPrintPow for PowView<'_> {
    fn fmt_output<W: std::fmt::Write>(
        &self,
        f: &mut W,
        opts: &RenderOptions,
        mut print_state: Frame,
        scope: &mut FlatScope<'_>,
    ) -> Result<bool, Error> {
        if print_state.position.signed {
            if opts.mode.is_symbolica()
                && print_state.position.top_level_add_child
                && opts.style.color_top_level_sum
            {
                f.write_fmt(format_args!(
                    "{}",
                    AnsiWrap::yellow("+").color_mode(opts.style.color_mode)
                ))?;
            } else {
                f.write_char('+')?;
            }
        }

        let mut add_paren = print_state.position.power_base(); // right associative
        if add_paren {
            AtomPrinter::bracket('(', f, opts, &print_state)?;
            print_state.position.exponent = false;
            print_state.position.parent = Parent::Free;
            print_state.position.bracket_level += 1;
        }

        let b = self.get_base();
        let e = self.get_exp();

        print_state = print_state
            .child(PrintRole::PowerBase)
            .with_parent(Parent::Power);

        let fraction = Delimiters::fraction(opts.mode);
        // handle n-th roots
        if (opts.mode.is_latex() || opts.mode.is_typst())
            && let Ok(r) = Rational::try_from(e)
            && !r.is_integer()
        {
            let abs_num = r.numerator().abs();
            let has_pow = abs_num != 1;
            if r < 0 {
                if print_state.position.exponent && !add_paren {
                    add_paren = true;
                    AtomPrinter::bracket('(', f, opts, &print_state)?;
                    print_state.position.exponent = false;
                    print_state.position.bracket_level += 1;
                }

                f.write_str(fraction.open)?;
                f.write_char('1')?;
                f.write_str(fraction.between)?;
            }

            print_state.position.parent = Parent::Free;
            let indexed = *r.denominator_ref() != 2;
            let root = Delimiters::root(opts.mode, indexed);
            f.write_str(root.open)?;
            if indexed {
                opts.write_printable(r.denominator_ref(), print_state.clone(), f)?;
                f.write_str(root.between)?;
            }
            b.format_scoped(f, opts, print_state.clone(), scope)?;
            f.write_str(root.close)?;

            if has_pow {
                if opts.mode.is_latex() {
                    f.write_str("^{")?;
                    opts.write_printable(&abs_num, print_state.clone(), f)?;
                    f.write_char('}')?;
                } else {
                    f.write_char('^')?;
                    print_state.position.exponent = true;
                    opts.write_printable(&abs_num, print_state.clone(), f)?;
                }
            }

            if r < 0 {
                f.write_str(fraction.close)?;
            }
        } else {
            // detect denominator
            if let AtomView::Num(n) = e
                && let CoefficientView::Natural(num, den, 0, 1) = n.get_coeff_view()
                && num < 0
            {
                if print_state.position.exponent && !add_paren {
                    add_paren = true;
                    AtomPrinter::bracket('(', f, opts, &print_state)?;
                    print_state.position.exponent = false;
                    print_state.position.bracket_level += 1;
                }

                let exp = Rational::new(num, den).neg();

                if exp.is_one() {
                    print_state.position.role = PrintRole::Denominator;
                    if !fraction.open.is_empty() {
                        print_state.position.parent = Parent::Free;
                    }
                }
                f.write_str(fraction.open)?;
                f.write_char('1')?;
                f.write_str(fraction.between)?;

                b.format_scoped(f, opts, print_state.clone(), scope)?;

                print_state.position.parent = Parent::Free;

                if !exp.is_one() {
                    AtomPrinter::rational_exponent(&exp, opts, print_state.clone(), f)?;
                }

                if !fraction.close.is_empty() {
                    f.write_str(fraction.close)?;
                }
            } else {
                b.format_scoped(f, opts, print_state.clone(), scope)?;

                AtomPrinter::exponent(
                    f,
                    opts,
                    print_state.clone(),
                    || matches!(e, AtomView::Num(n) if n.get_coeff_view().is_integer()),
                    |f, state| e.format_scoped(f, opts, state, scope).map(|_| ()),
                )?;
            }
        }

        if add_paren {
            print_state.position.bracket_level -= 1;
            AtomPrinter::bracket(')', f, opts, &print_state)?;
        }

        Ok(false)
    }

    fn fmt_debug(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_fmt(format_args!("{:?}", self))
    }
}

impl FormattedPrintAdd for AddView<'_> {
    fn fmt_output<W: std::fmt::Write>(
        &self,
        f: &mut W,
        opts: &RenderOptions,
        mut print_state: Frame,
        scope: &mut FlatScope<'_>,
    ) -> Result<bool, Error> {
        print_state.position.descend(PrintRole::Term);
        print_state.position.unit = false;

        let add_paren = print_state.position.product()
            || print_state.position.exponent
            || print_state.position.power_base();
        if add_paren {
            if print_state.position.signed {
                if opts.mode.is_symbolica()
                    && print_state.position.top_level_add_child
                    && opts.style.color_top_level_sum
                {
                    f.write_fmt(format_args!(
                        "{}",
                        AnsiWrap::yellow("+").color_mode(opts.style.color_mode)
                    ))?;
                } else {
                    f.write_char('+')?;
                }
            }

            print_state.position.signed = false;
            print_state.position.parent = Parent::Free;
            print_state.position.exponent = false;

            if opts.mode.is_latex() {
                f.write_str("\\left(")?;
            } else {
                AtomPrinter::bracket('(', f, opts, &print_state)?;
            }

            print_state.position.bracket_level += 1;
        }

        print_state.position.parent = Parent::Sum;
        let global_split = print_state.position.top_level_add_child
            && opts.layout.terms_on_new_line
            || if !opts.layout.fill_indented_lines
                && let Some(max) = opts.layout.max_line_length
            {
                self.get_byte_size() > max + max / 2
                    || self.as_view().estimate_char_length(opts)
                        + print_state.position.indentation_level as usize * opts.layout.indentation
                        > max
            } else {
                false
            };

        let old_ident_level = print_state.position.indentation_level;
        let mut last_arg_splits_with_brackets = false;
        let mut count = 0;
        let mut char_count =
            print_state.position.indentation_level as usize * opts.layout.indentation;
        let mut was_split = false;
        for x in self.iter() {
            if let Some(max_terms) = opts.layout.max_terms
                && (opts.mode.is_symbolica() || opts.mode.is_latex() || opts.mode.is_typst())
                && count >= max_terms
            {
                break;
            }

            let (local_split, arg_char_len, arg_splits_with_brackets) =
                if opts.layout.fill_indented_lines
                    && let Some(max) = opts.layout.max_line_length
                {
                    let arg_char_len = x.estimate_char_length(opts);
                    (
                        char_count + arg_char_len > max,
                        arg_char_len,
                        matches!(x, AtomView::Fun(_))
                            && arg_char_len
                                + print_state.position.indentation_level as usize
                                    * opts.layout.indentation
                                > max,
                    )
                } else {
                    (false, 0, false)
                };

            if global_split || local_split {
                if count >= 1 {
                    print_state.position.indentation_level = old_ident_level + 1;
                }

                if count > 0 && !last_arg_splits_with_brackets {
                    if opts.mode.is_latex() && print_state.position.top_level_add_child {
                        f.write_str("\\\\\n")?;
                    } else {
                        f.write_char('\n')?;
                    }

                    if print_state.position.top_level_add_child && opts.layout.terms_on_new_line {
                        char_count = 0; // do not indent top-level sum
                    } else {
                        for _ in 0..print_state.position.indentation_level as usize
                            * opts.layout.indentation
                        {
                            f.write_char(' ')?;
                        }

                        char_count = print_state.position.indentation_level as usize
                            * opts.layout.indentation;
                    }

                    was_split = true;
                }
            }

            if matches!(x, AtomView::Fun(_) | AtomView::Var(_)) {
                x.format_operand(f, opts, print_state.clone(), Parent::Sum, scope)?;
            } else {
                x.format_scoped(f, opts, print_state.clone(), scope)?;
            }

            last_arg_splits_with_brackets = arg_splits_with_brackets;
            if last_arg_splits_with_brackets {
                char_count =
                    print_state.position.indentation_level as usize * opts.layout.indentation + 1;
            } else {
                char_count += arg_char_len;
            }

            print_state.position.signed = true;
            count += 1;
        }

        if count == 0 && count < self.get_nargs() {
            f.write_str("...")?;
        } else if opts.layout.max_terms.is_some() && count < self.get_nargs() {
            if was_split
                || print_state.position.top_level_add_child && opts.layout.terms_on_new_line
            {
                f.write_char('\n')?;
            }
            if print_state.position.top_level_add_child
                && opts.mode.is_symbolica()
                && opts.style.color_top_level_sum
            {
                f.write_fmt(format_args!(
                    "{0}...",
                    AnsiWrap::yellow("+").color_mode(opts.style.color_mode)
                ))?;
            } else {
                f.write_str("+...")?;
            }
        }

        if add_paren {
            print_state.position.bracket_level -= 1;
            if was_split {
                print_state.position.indentation_level -= 1;
                f.write_char('\n')?;
                for _ in
                    0..print_state.position.indentation_level as usize * opts.layout.indentation
                {
                    f.write_char(' ')?;
                }
            }

            if opts.mode.is_latex() {
                f.write_str("\\right)")?;
            } else {
                AtomPrinter::bracket(')', f, opts, &print_state)?;
            }
        }
        Ok(false)
    }

    fn fmt_debug(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_fmt(format_args!("{:?}", self))
    }
}

#[cfg(test)]
#[allow(deprecated)]
mod test {
    use crate::{
        atom::{AtomCore, AtomView},
        domains::{SelfRing, finite_field::Zp, integer::Z},
        function, parse, parse_lit,
        printer::{
            AnsiHtmlFormatter, AnsiWrap, AtomPrinter, ColorMode, PrintOptions, PrintState,
            RenderExt, RenderOptions,
        },
        symbol,
    };

    #[test]
    fn builtin_functions_use_conventional_latex_and_typst() {
        let print =
            |input: &str, opts: PrintOptions| parse!(input).format_string(&opts, PrintState::new());
        for (input, latex, typst) in [
            ("gamma(x)^2", "\\Gamma\\!\\left(x\\right)^{2}", "Gamma(x)^2"),
            ("zeta(s)", "\\zeta\\!\\left(s\\right)", "zeta(s)"),
            ("polygamma(0,x)", "\\psi\\!\\left(x\\right)", "psi(x)"),
            (
                "polygamma(2,x)",
                "\\psi^{(2)}\\!\\left(x\\right)",
                "psi^((2))(x)",
            ),
            (
                "dzeta(1,s)",
                "\\zeta^{(1)}\\!\\left(s\\right)",
                "zeta^((1))(s)",
            ),
            (
                "polylog(2,1-x)",
                "\\operatorname{Li}_{2}\\!\\left(1-x\\right)",
                "op(\"Li\")_(2)(1-x)",
            ),
            (
                "bessel_k(n+1,x^2)",
                "K_{1+n}\\!\\left(x^{2}\\right)",
                "K_(1+n)(x^2)",
            ),
            (
                "erf(x)",
                "\\operatorname{erf}\\!\\left(x\\right)",
                "op(\"erf\")(x)",
            ),
            ("tan(x)", "\\tan\\!\\left(x\\right)", "op(\"tan\")(x)"),
            (
                "asin(x)",
                "\\arcsin\\!\\left(x\\right)",
                "op(\"arcsin\")(x)",
            ),
            (
                "asinh(x)",
                "\\operatorname{arsinh}\\!\\left(x\\right)",
                "op(\"arsinh\")(x)",
            ),
            ("abs(x+y)^2", "\\left|x+y\\right|^{2}", "abs(x+y)^2"),
            ("conj(x)", "{x}^{*}", "x^*"),
            ("conj(x)^2", "\\left({x}^{*}\\right)^{2}", "(x^*)^2"),
            // Other argument counts keep the ordinary layout.
            ("bessel_j(1,2,3)", "J\\!\\left(1,2,3\\right)", "J(1,2,3)"),
        ] {
            assert_eq!(print(input, PrintOptions::latex()), latex, "{input}");
            assert_eq!(print(input, PrintOptions::typst()), typst, "{input}");
        }
    }

    #[test]
    fn typst_products_use_implicit_multiplication() {
        // Like LaTeX, Typst ignores the operator. A `·` would also continue a
        // Typst identifier, so that `pi·x` would be one unknown name.
        for operator in [' ', '·', '*'] {
            let opts = PrintOptions {
                multiplication_operator: operator,
                ..PrintOptions::typst()
            };
            assert_eq!(
                parse!("pi*x*sin(y)").format_string(&opts, PrintState::new()),
                "pi x op(sin)(y)"
            );
        }
    }

    #[test]
    fn typst_imaginary_fractions() {
        for separator in [None, Some('_')] {
            let opts = PrintOptions {
                number_thousands_separator: separator,
                ..PrintOptions::typst()
            };
            for (input, expected) in [
                ("81i/64", "(81𝑖)/64"),
                ("-81i/64", "-(81𝑖)/64"),
                ("2+81i/64", "2+(81𝑖)/64"),
                ("2-81i/64", "2-(81𝑖)/64"),
                ("1i/64", "𝑖/64"),
                ("-1i/64", "-𝑖/64"),
                ("81i", "81𝑖"),
                ("81/64", "81/64"),
                (
                    "123456789012345678901234567891i/64",
                    "(123456789012345678901234567891𝑖)/64",
                ),
            ] {
                let output = parse!(input).format_string(&opts, PrintState::new());
                assert_eq!(output.replace('_', ""), expected, "{input}");
            }
        }
    }

    #[test]
    fn unicode_imaginary_unit() {
        for separator in [None, Some('_')] {
            let opts = PrintOptions {
                number_thousands_separator: separator,
                ..PrintOptions::file_no_namespace()
            };
            for (input, expected) in [
                ("1i", "𝑖"),
                ("-1i", "-𝑖"),
                ("2+1i", "2+𝑖"),
                ("2-1i", "2-𝑖"),
                ("2i", "2𝑖"),
                ("-2i", "-2𝑖"),
                ("1i/2", "𝑖/2"),
                ("-1i/2", "-𝑖/2"),
                ("3-1i/2", "3-𝑖/2"),
                ("3+1i/2", "3+𝑖/2"),
                ("3-2i/3", "3-2𝑖/3"),
                (
                    "1i/123456789012345678901234567890",
                    "𝑖/123456789012345678901234567890",
                ),
                (
                    "123456789012345678901234567890+1i",
                    "123456789012345678901234567890+𝑖",
                ),
            ] {
                let atom = parse!(input);
                let output = atom.format_string(&opts, PrintState::new());
                assert_eq!(output.replace('_', ""), expected);
                assert_eq!(parse!(output), atom);
            }
        }

        for input in [
            "x-1i",
            "-1i*x",
            "(2-1i)*x",
            "(-1i)^x",
            "x^(1i)",
            "x-1i/2",
            "-1i*x/2",
            "(3-1i/2)*x",
            "(-1i/2)^x",
            "x^(1i/2)",
        ] {
            let atom = parse!(input);
            for color_mode in [ColorMode::Never, ColorMode::Always] {
                let output = atom.format_string(
                    &PrintOptions {
                        color_mode,
                        ..PrintOptions::new()
                    },
                    PrintState::new(),
                );
                assert!(!output.contains("1𝑖"), "{output}");
                assert_eq!(parse!(output), atom);
            }
        }

        assert_eq!(
            parse!("-1i").format_string(&PrintOptions::latex(), PrintState::new()),
            "-i"
        );
        assert_eq!(
            parse!("-1i").format_string(&PrintOptions::mathematica(), PrintState::new()),
            "-1I"
        );
        assert_eq!(
            parse!("3-1i/2").format_string(&PrintOptions::mathematica(), PrintState::new()),
            "3-1I/2"
        );
    }

    #[test]
    fn ansi_wrap_respects_color_mode() {
        assert_eq!(
            AnsiWrap::yellow("+")
                .color_mode(ColorMode::Always)
                .to_string(),
            "\u{1b}[0;38;5;3m+\u{1b}[0m"
        );
        assert_eq!(
            AnsiWrap::yellow("+")
                .color_mode(ColorMode::Never)
                .to_string(),
            "+"
        );
    }

    #[test]
    fn ansi_html_escapes_text() {
        assert_eq!(
            AnsiHtmlFormatter::new("a<&b").to_string(),
            "<div style=\"white-space: pre-wrap; margin: 0;\">a&lt;&amp;b</div>"
        );
        assert_eq!(AnsiHtmlFormatter::escape_html("a\"b'c"), "a&quot;b&#39;c");
    }

    #[test]
    fn ansi_html_converts_color_spans() {
        assert_eq!(
            AnsiHtmlFormatter::new("a\u{1b}[0;38;5;3m+\u{1b}[0mb").to_string(),
            "<div style=\"white-space: pre-wrap; margin: 0;\">a<span style=\"color: rgb(205, 205, 0)\">+</span>b</div>"
        );
    }

    #[test]
    fn ansi_html_converts_standard_sgr_color_spans() {
        assert_eq!(
            AnsiHtmlFormatter::new("[[\u{1b}[1;95mt\u{1b}[0m]]").to_string(),
            "<div style=\"white-space: pre-wrap; margin: 0;\">[[<span style=\"color: rgb(255, 0, 255); font-weight: bold\">t</span>]]</div>"
        );
    }

    #[test]
    fn ansi_html_formats_forced_color_output() {
        let a = parse!("f(x)+y");
        let formatted = a.format_string(
            &PrintOptions {
                color_mode: ColorMode::Always,
                hide_all_namespaces: true,
                ..PrintOptions::new()
            },
            PrintState::new(),
        );

        assert!(formatted.contains('\u{1b}'));

        let html = AnsiHtmlFormatter::new(&formatted).to_string();
        assert!(html.contains("<span style=\"color: rgb("));
        assert!(!html.contains('\u{1b}'));
    }

    #[test]
    fn nested() {
        let b = parse_lit!(
            3 + v1
                * v2
                * v3
                * f(
                    87238723, sda98as9d8, dsdjsdjsd, dskdjaskj, sdkjsdksd, djksdskdj
                )
                / (f(x, y, z, a, b, c, e, f, g, g(x), h(x, y, z))
                    * g(x, y, z, a, b, c, e, f, g, g(x), h(x, y, z))
                    * h(x, y, z, a, b, c, e, f, g, g(x), h(x, y, z)))
                + h(4),
            default_namespace = "printer_nested"
        );

        let out = b.format_string(
            &PrintOptions {
                max_line_length: Some(40),
                hide_all_namespaces: true,
                ..PrintOptions::file()
            },
            PrintState::default(),
        );

        assert_eq!(
            out,
            "3
    +v1*v2*v3
        *f(87238723,sda98as9d8,dsdjsdjsd,
            dskdjaskj,sdkjsdksd,djksdskdj
        )
        /(f(x,y,z,a,b,c,e,f,g,g(x),h(x,y,z))
            *g(x,y,z,a,b,c,e,f,g,g(x),h(x,y,z))
            *h(x,y,z,a,b,c,e,f,g,g(x),h(x,y,z)))
    +h(4)"
        );
    }

    #[test]
    fn atoms() {
        // Keep symbol registration order independent of concurrently running tests.
        const NAMESPACE: &str = "symbolica::printer_test_atoms";
        let a = parse!("f(x,y^2)^(x+z)/5+3", default_namespace = NAMESPACE);

        // These symbols are in a private namespace, so only operators and brackets are colored.
        for (color_mode, expected) in [
            (
                ColorMode::Always,
                "3\u{1b}[0;38;5;3m+\u{1b}[0m1/5*f\u{1b}[0;38;5;25m(\u{1b}[0mx,y^2\u{1b}[0;38;5;25m)\u{1b}[0m^\u{1b}[0;38;5;244m(\u{1b}[0mx+z\u{1b}[0;38;5;244m)\u{1b}[0m",
            ),
            (ColorMode::Never, "3+1/5*f(x,y^2)^(x+z)"),
        ] {
            assert_eq!(
                format!(
                    "{}",
                    a.render()
                        .with(&RenderOptions::new().color_mode(color_mode))
                ),
                expected
            );
        }

        assert_eq!(
            format!(
                "{}",
                AtomPrinter::new_with_options(a.as_view(), PrintOptions::latex())
            ),
            "3+\\frac{1}{5} f\\!\\left(x,y^{2}\\right)^{x+z}"
        );

        assert_eq!(
            format!(
                "{}",
                AtomPrinter::new_with_options(
                    a.as_view(),
                    PrintOptions {
                        hide_namespace: Some(NAMESPACE.into()),
                        ..PrintOptions::mathematica()
                    }
                )
            ),
            "3+1/5 f[x,y^2]^(x+z)"
        );

        let a = parse!("8127389217 x^2", default_namespace = NAMESPACE);
        assert_eq!(
            format!(
                "{}",
                AtomPrinter::new_with_options(
                    a.as_view(),
                    PrintOptions {
                        number_thousands_separator: Some('_'),
                        multiplication_operator: ' ',
                        num_exp_as_superscript: true,
                        ..PrintOptions::file()
                    }
                )
            ),
            "8_127_389_217 symbolica::printer_test_atoms::x²"
        );

        let a = parse!("der(3,5,f,x,y)", default_namespace = NAMESPACE);
        assert_eq!(
            format!(
                "{}",
                AtomPrinter::new_with_options(
                    a.as_view(),
                    PrintOptions {
                        num_exp_as_superscript: true,
                        ..PrintOptions::file_no_namespace()
                    }
                )
            ),
            "f⁽³˒⁵⁾(x,y)"
        );
    }

    #[test]
    fn polynomials() {
        let a = parse!("15 x^2").to_polynomial::<_, u8>(&Zp::new(17), None);

        let mut s = String::new();
        a.format(
            &PrintOptions {
                print_ring: true,
                symmetric_representation_for_finite_field: true,
                ..PrintOptions::file()
            },
            PrintState::new(),
            &mut s,
        )
        .unwrap();

        assert_eq!(s, "-2*x^2 % 17");
    }

    #[test]
    fn rational_polynomials() {
        let a = parse!("15 x^2 / (1+x)").to_rational_polynomial::<_, _, u8>(&Z, &Z, None);
        assert_eq!(format!("{a}"), "15*x^2/(1+x)");

        let a = parse!("(15 x^2 + 6) / (1+x)").to_rational_polynomial::<_, _, u8>(&Z, &Z, None);
        assert_eq!(format!("{a}"), "(6+15*x^2)/(1+x)");
    }

    #[test]
    fn factorized_rational_polynomials() {
        let a = parse!("15 x^2 / ((1+x)(x+2))")
            .to_factorized_rational_polynomial::<_, _, u8>(&Z, &Z, None);
        assert!(
            format!("{a}") == "15*x^2/((1+x)*(2+x))" || format!("{a}") == "15*x^2/((2+x)*(1+x))"
        );

        let a = parse!("(15 x^2 + 6) / ((1+x)(x+2))")
            .to_factorized_rational_polynomial::<_, _, u8>(&Z, &Z, None);
        assert!(
            format!("{a}") == "3*(2+5*x^2)/((1+x)*(2+x))"
                || format!("{a}") == "3*(2+5*x^2)/((2+x)*(1+x))"
        );

        let a = parse!("1/(v1*v2)").to_factorized_rational_polynomial::<_, _, u8>(&Z, &Z, None);
        assert!(format!("{a}") == "1/(v1*v2)" || format!("{a}") == "1/(v2*v1)");

        let a = parse!("-1/(2+v1)").to_factorized_rational_polynomial::<_, _, u8>(&Z, &Z, None);
        assert!(format!("{a}") == "-1/(2+v1)");
    }

    #[test]
    fn base_parentheses() {
        let a = parse!("-(1/2)^x+(-1)^(1+x)");
        assert_eq!(
            format!(
                "{}",
                AtomPrinter::new_with_options(a.as_view(), PrintOptions::file_no_namespace())
            ),
            "-(1/2)^x+(-1)^(1+x)"
        )
    }

    #[test]
    fn canon() {
        let _ = symbol!("canon_f"; Symmetric);
        let _ = symbol!("canon_y");
        let _ = symbol!("canon_x");

        let a = parse!(
            "canon_x^2 + 2*canon_x*canon_y + canon_y^2*(canon_x+canon_y) + canon_f(canon_x,canon_y)"
        );
        assert_eq!(
            a.to_canonical_string(),
            "(symbolica::{}::canon_x+symbolica::{}::canon_y)*symbolica::{}::canon_y^2+2*symbolica::{}::canon_x*symbolica::{}::canon_y+symbolica::{symmetric}::canon_f(symbolica::{}::canon_x,symbolica::{}::canon_y)+symbolica::{}::canon_x^2"
        );
    }

    #[test]
    fn canon_antisymmetric() {
        let (y, x) = symbol!(
            "symbolica::canon_antisymmetric::y",
            "symbolica::canon_antisymmetric::x"
        );
        let f = symbol!("symbolica::canon_antisymmetric::f"; Antisymmetric);
        let f_l = symbol!("symbolica::canon_antisymmetric::f_l"; Antisymmetric, Linear);
        let r1 = (function!(f, y, x) + 2).to_canonical_string();
        assert_eq!(
            r1,
            "-1*symbolica::canon_antisymmetric::{antisymmetric}::f(symbolica::canon_antisymmetric::{}::x,symbolica::canon_antisymmetric::{}::y)+2"
        );

        let r2 = (function!(f_l, function!(f, y, x), x) * 3).to_canonical_string();
        assert_eq!(
            r2,
            "-3*symbolica::canon_antisymmetric::{antisymmetric,linear}::f_l(symbolica::canon_antisymmetric::{antisymmetric}::f(symbolica::canon_antisymmetric::{}::x,symbolica::canon_antisymmetric::{}::y),symbolica::canon_antisymmetric::{}::x)"
        );
    }

    #[test]
    fn canon_cyclic_registration_order() {
        const CHILD: &str = "SYMBOLICA_CANON_CYCLIC_CHILD";
        if let Ok(order) = std::env::var(CHILD) {
            // Each registration order runs in a fresh process: the symbol
            // registry is global, and in-process reordering cannot test this.
            if order == "forward" {
                let _ = symbol!("x", "y", "z");
            } else {
                let _ = symbol!("z", "y", "x");
            }
            let _ = symbol!("c"; Cyclesymmetric);
            let _ = symbol!("a"; Antisymmetric);
            let _ = symbol!("al"; Antisymmetric, Linear);
            let expressions = [
                "c(x,y,z)",
                "c(y,z,x)",
                "c(z,x,y)",
                "c(x,z,y)",
                "c()",
                "c(x)",
                "c(x,y,x,y)",
                "c(y,x,y,x)",
                "a(c(x,y,z),c(x,z,y))",
                "a(c(x,z,y),c(x,y,z))",
                "c(a(x,y),z,x)",
                "al(c(x,y,z)+x,c(x,z,y))",
                "(1+2i/3)*c(x+y,y*z,z^-2)^2+c(z,x,y)",
                "c(canon_other::x,x,y)",
            ];
            let atoms: Vec<_> = expressions.iter().map(|input| parse!(input)).collect();
            assert_eq!(atoms[0], atoms[1]);
            assert_eq!(atoms[0], atoms[2]);
            assert_ne!(atoms[0], atoms[3]);
            assert_eq!(atoms[6], atoms[7]);
            assert_eq!(atoms[8], -&atoms[9]);
            for (index, atom) in atoms.iter().enumerate() {
                let text = atom.to_canonical_string();
                assert_eq!(parse!(text.as_str()), *atom, "roundtrip {index}");
                println!("CANONICAL[{index}]={text}");
            }
            return;
        }
        let outputs: Vec<Vec<String>> = ["forward", "reverse"]
            .into_iter()
            .map(|order| {
                let output = std::process::Command::new(std::env::current_exe().unwrap())
                    .args([
                        "--exact",
                        "printer::test::canon_cyclic_registration_order",
                        "--nocapture",
                    ])
                    .env(CHILD, order)
                    .output()
                    .unwrap();
                assert!(
                    output.status.success(),
                    "child {order}: {}\n{}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
                let rows: Vec<_> = String::from_utf8(output.stdout)
                    .unwrap()
                    .lines()
                    .filter(|line| line.starts_with("CANONICAL["))
                    .map(str::to_owned)
                    .collect();
                assert_eq!(rows.len(), 14);
                rows
            })
            .collect();
        assert_eq!(outputs[0], outputs[1]);
    }

    #[test]
    fn custom_print() {
        let _ = symbol!(
            "printer_custom_print::mu",
            print = |a, opt, _state| {
                if !opt.mode.is_latex() {
                    return None; // use default printer
                }

                let mut fmt = String::new();
                fmt.push_str("\\mu");
                if let AtomView::Fun(f) = a {
                    fmt.push_str("_{");
                    let n_args = f.get_nargs();

                    for (i, a) in f.iter().enumerate() {
                        a.format(&mut fmt, opt, PrintState::new()).unwrap();
                        if i < n_args - 1 {
                            fmt.push(',');
                        }
                    }

                    fmt.push('}');
                }

                Some(fmt)
            }
        );

        let e = crate::parse!(
            "printer_custom_print::mu^2 + printer_custom_print::mu(1) + printer_custom_print::mu(1,2)"
        );
        let s = e.render().latex().to_string();
        assert_eq!(s, "\\mu_{1}+\\mu_{1,2}+\\mu^{2}");
    }
}
