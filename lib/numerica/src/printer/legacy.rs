//! Settings and callbacks for the original ring formatting API.
//!
//! Use these types when implementing a ring or callback that accepts
//! explicit settings and an initial state. To display values in Symbolica,
//! use `value.render()` or `value.render().with(&options)`.
use super::{ColorMode, PrintMode, PrintUserData, PrinterOrder, TERMINAL_OUTPUT};
use crate::domains::{Ring, SelfRing};
use ahash::HashMap;
use std::borrow::Cow;
use std::fmt;

#[doc(hidden)]
impl PrintOptions {
    /// Forward one coefficient to the appropriate formatting hook on its ring.
    #[inline]
    #[allow(deprecated)]
    pub fn write_element<R: Ring>(
        &self,
        ring: &R,
        value: &R::Element,
        state: PrintState,
        out: &mut impl fmt::Write,
    ) -> Result<bool, fmt::Error> {
        if self.mode.is_mathml() {
            ring.format_mathml(value, self, state, out)
        } else {
            ring.format(value, self, state, out)
        }
    }

    #[inline]
    #[allow(deprecated)]
    pub fn write_value<T: SelfRing>(
        &self,
        value: &T,
        state: PrintState,
        out: &mut impl fmt::Write,
    ) -> Result<bool, fmt::Error> {
        value.format(self, state, out)
    }

    /// Render a value using its original ring settings and initial context.
    pub fn format_value<T: SelfRing>(&self, item: &T, state: PrintState) -> String {
        let mut out = String::new();
        self.write_value(item, state, &mut out)
            .expect("Could not write to string");
        out
    }

    /// Forward to a structural ring's normal formatter in MathML mode.
    #[allow(deprecated)]
    pub fn write_in_mathml<R: Ring>(
        &self,
        ring: &R,
        value: &R::Element,
        state: PrintState,
        out: &mut impl fmt::Write,
    ) -> Result<bool, fmt::Error> {
        let math;
        let opts = if self.mode.is_mathml() {
            self
        } else {
            math = self.clone().mode(super::PrintMode::MathML);
            &math
        };
        ring.format(value, opts, state, out)
    }
}

/// Choose an output format, numeric precision and appearance for printed values.
#[derive(Debug, Clone)]
pub struct PrintOptions {
    /// The overall print mode.
    pub mode: PrintMode,
    /// Priority of per-render and symbol-specific printers.
    pub printer_order: PrinterOrder,
    /// The maximum line length before splitting into multiple lines. If None, no splitting is done.
    pub max_line_length: Option<usize>,
    /// The number of spaces to use for indentation.
    pub indentation: usize,
    /// Whether to fill indented lines with as many operator arguments as possible, or whether
    /// to put each operator argument on a new line.
    pub fill_indented_lines: bool,
    /// Whether to put each term of a top-level sum on a new line.
    pub terms_on_new_line: bool,
    /// Whether color/style escape codes should be emitted.
    pub color_mode: ColorMode,
    /// Whether to color the top-level `+` and `-`.
    pub color_top_level_sum: bool,
    /// Whether to color built-in symbols.
    pub color_builtin_symbols: bool,
    /// Colors for different bracket levels.
    pub bracket_level_colors: Option<[u8; 16]>,
    /// Whether to print the ring.
    pub print_ring: bool,
    /// Whether to use a symmetric representation for finite fields.
    pub symmetric_representation_for_finite_field: bool,
    /// Use bracket notation for rational polynomials, for example `[x,y]` for `x/y`.
    pub explicit_rational_polynomial: bool,
    /// The character to use as a thousands separator in numbers. If None, no separator is used.
    pub number_thousands_separator: Option<char>,
    /// The character to use for multiplication. LaTeX and Typst use implicit
    /// multiplication instead.
    pub multiplication_operator: char,
    /// Whether to use `**` for exponentiation (e.g. for sympy) instead of `^`.
    pub double_star_for_exponentiation: bool,
    /// The open and close brackets to use for function application.
    pub function_brackets: (char, char),
    /// Whether to print the exponent of numbers as a superscript.
    pub num_exp_as_superscript: bool,
    /// Use Unicode subscripts for exact integer indices in plain output.
    pub num_sub_as_subscript: bool,
    /// Whether to print the tracked precision of floating point coefficients.
    pub print_precision: bool,
    /// Preserve floating-point values, precisions and error estimates in
    /// machine-readable literals. Enabled by [`Self::file`].
    pub lossless_floats: bool,
    /// The precision of floating point numbers to print. If None, the available precision is used.
    pub precision: Option<usize>,
    /// Whether to print matrices in a tabular format (e.g. with newlines and indentation).
    pub pretty_matrix: bool,
    /// The namespace to hide when printing. If None, no namespace is hidden.
    pub hide_namespace: Option<Cow<'static, str>>,
    /// Whether to hide all namespaces when printing.
    pub hide_all_namespaces: bool,
    /// Include symbol attributes and tags.
    pub include_attributes: bool,
    /// Whether to color namespaces.
    pub color_namespace: bool,
    /// The maximum number of terms to print for a top-level sum.
    pub max_terms: Option<usize>,
    /// Named settings your custom print callbacks can read.
    pub custom_print_mode: HashMap<String, PrintUserData>,
}

impl PrintOptions {
    /// Select the priority of per-render and symbol-specific printers.
    pub const fn printer_order(mut self, order: PrinterOrder) -> Self {
        self.printer_order = order;
        self
    }

    /// Use Unicode subscripts for exact integer indices in plain output.
    pub const fn num_sub_as_subscript(mut self, enabled: bool) -> Self {
        self.num_sub_as_subscript = enabled;
        self
    }

    /// Print an expression as a bounded MathML fragment, suitable for embedding
    /// inside a `<math>` element. Custom printers should also return fragments.
    pub fn mathml() -> Self {
        Self {
            mode: PrintMode::MathML,
            color_mode: ColorMode::Never,
            color_builtin_symbols: false,
            num_exp_as_superscript: false,
            ..Self::new()
        }
    }

    pub fn new() -> Self {
        Self {
            max_line_length: None,
            indentation: 4,
            fill_indented_lines: true,
            terms_on_new_line: false,
            color_mode: ColorMode::Auto,
            color_top_level_sum: true,
            color_builtin_symbols: true,
            bracket_level_colors: Some([
                244, 25, 97, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60,
            ]),
            print_ring: true,
            symmetric_representation_for_finite_field: false,
            explicit_rational_polynomial: false,
            number_thousands_separator: None,
            multiplication_operator: '*',
            double_star_for_exponentiation: false,
            function_brackets: ('(', ')'),
            printer_order: PrinterOrder::ScopedFirst,
            num_sub_as_subscript: false,
            num_exp_as_superscript: false,
            mode: PrintMode::Symbolica,
            print_precision: false,
            lossless_floats: false,
            precision: None,
            pretty_matrix: false,
            hide_namespace: None,
            hide_all_namespaces: true,
            include_attributes: false,
            color_namespace: true,
            max_terms: None,
            custom_print_mode: HashMap::default(),
        }
    }

    fn uncolored(mode: PrintMode) -> Self {
        Self {
            mode,
            color_mode: ColorMode::Never,
            color_top_level_sum: false,
            color_builtin_symbols: false,
            color_namespace: false,
            bracket_level_colors: None,
            ..Self::new()
        }
    }

    /// Print the output in a Mathematica-readable format.
    pub fn mathematica() -> PrintOptions {
        Self {
            multiplication_operator: ' ',
            function_brackets: ('[', ']'),
            print_precision: true,
            hide_namespace: Some(Cow::Borrowed("symbolica")),
            hide_all_namespaces: false,
            ..Self::uncolored(PrintMode::Mathematica)
        }
    }

    /// Print the output in a LaTeX input format.
    pub fn latex() -> PrintOptions {
        Self::uncolored(PrintMode::Latex).multiplication_operator(' ')
    }

    /// Print the output in a Typst-readable format.
    pub fn typst() -> PrintOptions {
        Self::uncolored(PrintMode::Typst).multiplication_operator(' ')
    }

    /// Print the output suitable for a file.
    pub fn file() -> PrintOptions {
        Self {
            print_ring: false,
            print_precision: true,
            lossless_floats: true,
            hide_all_namespaces: false,
            ..Self::uncolored(PrintMode::Symbolica)
        }
    }

    /// Print the output suitable for a file without namespaces.
    pub fn file_no_namespace() -> PrintOptions {
        Self {
            hide_all_namespaces: true,
            ..Self::file()
        }
    }

    /// Print the output suitable for a file with namespaces
    /// and attributes and tags.
    pub fn full() -> PrintOptions {
        Self {
            include_attributes: true,
            ..Self::file()
        }
    }

    /// Print the output with namespaces suppressed.
    pub fn short() -> PrintOptions {
        Self {
            hide_all_namespaces: true,
            ..Self::new()
        }
    }

    /// Print the output in a sympy input format.
    pub fn sympy() -> PrintOptions {
        Self {
            double_star_for_exponentiation: true,
            mode: PrintMode::Sympy,
            ..Self::file()
        }
    }

    /// Default human-readable output. Use Unicode integer scripts at a terminal
    /// and ordinary text when standard output is redirected.
    pub fn for_display() -> Self {
        Self::new()
            .num_exp_as_superscript(*TERMINAL_OUTPUT)
            .num_sub_as_subscript(*TERMINAL_OUTPUT)
    }

    /// Apply the formatting flags from `write!` or `println!` to the display defaults.
    pub fn from_fmt(f: &std::fmt::Formatter) -> PrintOptions {
        Self::for_display().update_with_fmt(f)
    }

    pub fn update_with_fmt(mut self, f: &std::fmt::Formatter) -> Self {
        if let Some(precision) = f.precision() {
            self.precision = Some(precision);
        }

        if f.alternate() {
            self.hide_all_namespaces = false;
        }

        if let Some(width) = f.width() {
            self.max_line_length = Some(width);
        }

        if let Some(a) = f.align() {
            self.terms_on_new_line = a == std::fmt::Alignment::Right;
        }
        self
    }

    /// Set the overall print mode.
    pub const fn mode(mut self, mode: PrintMode) -> Self {
        self.mode = mode;
        self
    }

    /// Set the maximum line length before splitting into multiple lines.
    pub const fn max_line_length(mut self, max_line_length: Option<usize>) -> Self {
        self.max_line_length = max_line_length;
        self
    }

    /// Set the number of spaces to use for indentation.
    pub const fn indentation(mut self, indentation: usize) -> Self {
        self.indentation = indentation;
        self
    }

    /// Set whether indented lines should be filled with as many operator arguments as possible.
    pub const fn fill_indented_lines(mut self, fill_indented_lines: bool) -> Self {
        self.fill_indented_lines = fill_indented_lines;
        self
    }

    /// Set whether each term of a top-level sum should be put on a new line.
    pub const fn terms_on_new_line(mut self, terms_on_new_line: bool) -> Self {
        self.terms_on_new_line = terms_on_new_line;
        self
    }

    /// Set when color/style escape codes should be emitted.
    pub const fn color_mode(mut self, color_mode: ColorMode) -> Self {
        self.color_mode = color_mode;
        self
    }

    /// Set whether the top-level `+` and `-` should be colorized.
    pub const fn color_top_level_sum(mut self, color_top_level_sum: bool) -> Self {
        self.color_top_level_sum = color_top_level_sum;
        self
    }

    /// Set whether built-in symbols should be colorized.
    pub const fn color_builtin_symbols(mut self, color_builtin_symbols: bool) -> Self {
        self.color_builtin_symbols = color_builtin_symbols;
        self
    }

    /// Set the colors for successive bracket levels.
    pub const fn bracket_level_colors(mut self, bracket_level_colors: Option<[u8; 16]>) -> Self {
        self.bracket_level_colors = bracket_level_colors;
        self
    }

    /// Set whether the ring should be printed.
    pub const fn print_ring(mut self, print_ring: bool) -> Self {
        self.print_ring = print_ring;
        self
    }

    /// Set whether finite fields should use a symmetric representation.
    pub const fn symmetric_representation_for_finite_field(
        mut self,
        symmetric_representation_for_finite_field: bool,
    ) -> Self {
        self.symmetric_representation_for_finite_field = symmetric_representation_for_finite_field;
        self
    }

    /// Set whether rational polynomials should be printed explicitly.
    pub const fn explicit_rational_polynomial(
        mut self,
        explicit_rational_polynomial: bool,
    ) -> Self {
        self.explicit_rational_polynomial = explicit_rational_polynomial;
        self
    }

    /// Set the thousands separator for numbers.
    pub const fn number_thousands_separator(
        mut self,
        number_thousands_separator: Option<char>,
    ) -> Self {
        self.number_thousands_separator = number_thousands_separator;
        self
    }

    /// Set the multiplication operator character.
    pub const fn multiplication_operator(mut self, multiplication_operator: char) -> Self {
        self.multiplication_operator = multiplication_operator;
        self
    }

    /// Set whether exponentiation should be printed as `**` instead of `^`.
    pub const fn double_star_for_exponentiation(
        mut self,
        double_star_for_exponentiation: bool,
    ) -> Self {
        self.double_star_for_exponentiation = double_star_for_exponentiation;
        self
    }

    /// Set the open and close brackets used for function application.
    pub const fn function_brackets(mut self, function_brackets: (char, char)) -> Self {
        self.function_brackets = function_brackets;
        self
    }

    /// Set whether numeric exponents should be printed as superscripts.
    pub const fn num_exp_as_superscript(mut self, num_exp_as_superscript: bool) -> Self {
        self.num_exp_as_superscript = num_exp_as_superscript;
        self
    }

    /// Set the precision used when printing floating point numbers.
    pub const fn precision(mut self, precision: Option<usize>) -> Self {
        self.precision = precision;
        self
    }

    /// Set whether matrices should be printed in a tabular format.
    pub const fn pretty_matrix(mut self, pretty_matrix: bool) -> Self {
        self.pretty_matrix = pretty_matrix;
        self
    }

    /// Set the namespace to hide.
    pub fn hide_namespace<T: Into<Cow<'static, str>>>(mut self, namespace: T) -> Self {
        self.hide_namespace = Some(namespace.into());
        self
    }

    /// Set whether all namespaces should be hidden.
    pub const fn hide_all_namespaces(mut self, hide_all_namespaces: bool) -> Self {
        self.hide_all_namespaces = hide_all_namespaces;
        self
    }

    /// Set whether attributes and tags should be printed.
    pub const fn include_attributes(mut self, include_attributes: bool) -> Self {
        self.include_attributes = include_attributes;
        self
    }

    /// Set whether namespaces should be colorized.
    pub const fn color_namespace(mut self, color_namespace: bool) -> Self {
        self.color_namespace = color_namespace;
        self
    }

    /// Set the maximum number of terms to print for a top-level sum.
    pub const fn max_terms(mut self, max_terms: Option<usize>) -> Self {
        self.max_terms = max_terms;
        self
    }
}

impl Default for PrintOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// Where the current value appears in a larger expression.
///
/// Use [`Self::new`] for a standalone value. When formatting a coefficient,
/// check `in_product` to decide whether to surround a sum with parentheses
/// and `suppress_one` to decide whether to omit a unit coefficient.
#[derive(Debug, Copy, Clone)]
pub struct PrintState {
    pub in_sum: bool,
    pub in_product: bool,
    pub suppress_one: bool,
    pub in_exp: bool,
    pub in_exp_base: bool,
    pub top_level_add_child: bool,
    pub superscript: bool,
    pub level: u16,
    pub bracket_level: u16,
    pub indentation_level: u16,
}

impl Default for PrintState {
    fn default() -> Self {
        Self::new()
    }
}

impl PrintState {
    pub const fn new() -> PrintState {
        Self {
            in_sum: false,
            in_product: false,
            in_exp: false,
            in_exp_base: false,
            suppress_one: false,
            top_level_add_child: true,
            superscript: false,
            level: 0,
            bracket_level: 0,
            indentation_level: 0,
        }
    }

    pub fn from_fmt(f: &std::fmt::Formatter) -> PrintState {
        PrintState {
            in_sum: f.sign_plus(),
            ..Default::default()
        }
    }

    pub fn update_with_fmt(mut self, f: &std::fmt::Formatter) -> Self {
        self.in_sum = f.sign_plus();
        self
    }

    pub fn step(self, in_sum: bool, in_product: bool, in_exp: bool, in_exp_base: bool) -> Self {
        Self {
            in_sum,
            in_product,
            in_exp,
            in_exp_base,
            level: self.level + 1,
            bracket_level: self.bracket_level,
            indentation_level: self.indentation_level,
            ..self
        }
    }
}
