use super::*;
use std::borrow::Cow;

/// Choose the output format and customize how [`Render`] displays a value.
///
/// Start with [`Self::new`] for plain text, or choose a preset such as
/// [`Self::latex`] or [`Self::typst`]. Adjust individual settings before
/// passing the options to [`RenderExt::render_with`] or [`Render::new`].
/// Later settings override earlier ones. For example, `.layout(layout).max_terms(5)`
/// keeps the wrapping and indentation from `layout` and shows up to five terms.
///
/// ```
/// use symbolica::prelude::*;
///
/// let layout = LayoutOptions::new().max_line_length(80).indentation(2);
/// let options = RenderOptions::new()
///     .layout(layout)
///     .num_exp_as_superscript(true)
///     .multiplication_operator('·');
/// assert_eq!(parse!("2*x^3").render_with(&options).to_string(), "2·x³");
/// ```
#[derive(Clone, Debug)]
#[must_use]
#[non_exhaustive]
pub struct RenderOptions {
    /// Output format. The presets also set the matching delimiters and styles.
    pub mode: PrintMode,
    /// Numeric precision, digit grouping and finite field representatives.
    pub numbers: NumberOptions,
    /// Line wrapping and preview length.
    pub layout: LayoutOptions,
    /// Operators, scripts and terminal colors.
    pub style: StyleOptions,
    /// Which namespaces, attributes and tags to show.
    pub namespaces: NamespaceOptions,
    /// Show the coefficient ring when it supplies information such as a modulus.
    pub print_ring: bool,
    /// Write rational polynomials as `[numerator,denominator]` in text output.
    /// A denominator of one gives `[numerator]`, and zero prints as `0`.
    pub explicit_rational_polynomial: bool,
    /// Which printer gets the first chance to format a variable or function.
    pub printer_order: PrinterOrder,
    /// Named settings available to callbacks through [`PrintContext::options`].
    pub custom_print_mode: ahash::HashMap<String, PrintUserData>,
}

// Define each setting once, with matching setters on the group and RenderOptions.
macro_rules! forward_options {
    ($group:ident, $slot:ident, { $($(#[$doc:meta])* $name:ident: $ty:ty,)* }) => {
        impl RenderOptions {
            #[doc = concat!("Replace all [`", stringify!($group), "`] settings.")]
            pub fn $slot(mut self, options: $group) -> Self {
                self.$slot = options;
                self
            }

            $(
                $(#[$doc])*
                pub fn $name(mut self, value: $ty) -> Self {
                    self.$slot = self.$slot.$name(value);
                    self
                }
            )*
        }
    }
}

forward_options!(NumberOptions, numbers, {
    /// Set the display precision for floats. Pass `None` to use the available precision.
    precision: impl Into<Option<usize>>,
    /// Include the tracked precision of floating-point coefficients.
    print_precision: bool,
    /// Preserve floating-point values, precisions and error estimates in literals.
    lossless_floats: bool,
    /// Use signed representatives, for example `-1` for `6` modulo 7.
    symmetric_finite_field: bool,
    /// Separate groups of three digits. Pass `None` to remove the separator.
    thousands_separator: impl Into<Option<char>>,
    /// Choose decimal or hexadecimal notation for large integers.
    integer_format: IntegerFormat,
});

macro_rules! option_group {
    ($(#[$docs:meta])* $group:ident, $slot:ident, {
        $($(#[$doc:meta])* $name:ident: $ty:ty $(=> $conversion:ident)?,)*
    }) => {
        $(#[$docs])*
        #[derive(Clone, Debug)]
        #[must_use]
        #[non_exhaustive]
        pub struct $group {
            $($(#[$doc])* pub $name: $ty,)*
        }

        impl Default for $group {
            fn default() -> Self {
                RenderOptions::new().$slot
            }
        }

        impl $group {
            /// Start with the settings for Symbolica text output.
            pub fn new() -> Self {
                Self::default()
            }

            $(
                $(#[$doc])*
                pub fn $name(mut self, value: option_group!(@input $ty $(, $conversion)?)) -> Self {
                    option_group!(@set self, $name, value $(, $conversion)?);
                    self
                }
            )*
        }
        forward_options!($group, $slot, {
            $($(#[$doc])* $name: option_group!(@input $ty $(, $conversion)?),)*
        });
    };
    (@input $ty:ty) => { $ty };
    (@input $ty:ty, into) => { impl Into<$ty> };
    (@input $ty:ty, namespace) => { impl Into<Cow<'static, str>> };
    (@set $this:ident, $name:ident, $value:ident) => { $this.$name = $value };
    (@set $this:ident, $name:ident, $value:ident, into) => { $this.$name = $value.into() };
    (@set $this:ident, $name:ident, $value:ident, namespace) => {
        $this.$name = Some($value.into());
        $this.hide_all_namespaces = false;
    };
}

option_group! {
    /// Line wrapping, indentation and the number of terms to display.
    LayoutOptions, layout, {
        /// Wrap long expressions near this line length. `None` disables automatic wrapping.
        max_line_length: Option<usize> => into,
        /// Spaces per indentation level on continuation lines.
        indentation: usize,
        /// Fit several arguments on a wrapped line when possible. Set to `false`
        /// to put each argument on its own line.
        fill_indented_lines: bool,
        /// Start each term of the outermost sum on a separate line.
        terms_on_new_line: bool,
        /// Use line breaks and indentation to separate matrix rows in text output.
        pretty_matrix: bool,
        /// Limit the terms shown in a sum or the items shown in a MathML preview
        /// from [`Render::format`]. For [`Render::mathml_page`], set [`MathMlPageOptions::limit()`].
        max_terms: Option<usize> => into,
    }
}

option_group! {
    /// Choose how operators, powers, indices and terminal colors appear.
    StyleOptions, style, {
        /// When to emit ANSI colors and styles. Use [`ColorMode::Never`] for plain text files.
        color_mode: ColorMode,
        /// Highlight the `+` and `-` signs of the outermost sum.
        color_top_level_sum: bool,
        /// Highlight built-in symbols such as `sin`.
        color_builtin_symbols: bool,
        /// ANSI color indices for successive levels of nested brackets.
        /// Use `None` to leave brackets uncolored.
        bracket_level_colors: Option<[u8; 16]> => into,
        /// Character between factors in text output, for example `*` or `·`.
        multiplication_operator: char,
        /// Write powers as `x**2` instead of `x^2`.
        double_star_for_exponentiation: bool,
        /// Opening and closing characters around function arguments.
        function_brackets: (char, char),
        /// Use Unicode superscripts for integer powers in plain text, as in `x²`.
        num_exp_as_superscript: bool,
        /// Use Unicode subscripts for integer indices in plain text, as in `p₄`.
        num_sub_as_subscript: bool,
    }
}

option_group! {
    /// Control which parts of a qualified symbol name are visible.
    NamespaceOptions, namespaces, {
        /// Omit this namespace while showing others.
        hide_namespace: Option<Cow<'static, str>> => namespace,
        /// Show short names such as `x` for `model::x`.
        hide_all_namespaces: bool,
        /// Include symbol attributes and tags in Symbolica output.
        include_attributes: bool,
        /// Highlight visible namespace prefixes in terminal output.
        color_namespace: bool,
    }
}

impl From<PrintOptions> for RenderOptions {
    fn from(o: PrintOptions) -> Self {
        Self {
            mode: o.mode,
            numbers: NumberOptions::from(&o),
            layout: LayoutOptions {
                max_line_length: o.max_line_length,
                indentation: o.indentation,
                fill_indented_lines: o.fill_indented_lines,
                terms_on_new_line: o.terms_on_new_line,
                pretty_matrix: o.pretty_matrix,
                max_terms: o.max_terms,
            },
            style: StyleOptions {
                color_mode: o.color_mode,
                color_top_level_sum: o.color_top_level_sum,
                color_builtin_symbols: o.color_builtin_symbols,
                bracket_level_colors: o.bracket_level_colors,
                multiplication_operator: o.multiplication_operator,
                double_star_for_exponentiation: o.double_star_for_exponentiation,
                function_brackets: o.function_brackets,
                num_exp_as_superscript: o.num_exp_as_superscript,
                num_sub_as_subscript: o.num_sub_as_subscript,
            },
            namespaces: NamespaceOptions {
                hide_namespace: o.hide_namespace,
                hide_all_namespaces: o.hide_all_namespaces,
                include_attributes: o.include_attributes,
                color_namespace: o.color_namespace,
            },
            print_ring: o.print_ring,
            explicit_rational_polynomial: o.explicit_rational_polynomial,
            printer_order: o.printer_order,
            custom_print_mode: o.custom_print_mode,
        }
    }
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl RenderOptions {
    /// Use Symbolica text notation with short symbol names, `*` for products and `^` for powers.
    pub fn new() -> Self {
        PrintOptions::new().into()
    }
    /// Use Unicode powers and indices when standard output is a terminal.
    pub fn for_display() -> Self {
        PrintOptions::for_display().into()
    }
    /// Format values for use in LaTeX math mode.
    pub fn latex() -> Self {
        PrintOptions::latex().into()
    }
    /// Format values for use in Typst math mode.
    pub fn typst() -> Self {
        PrintOptions::typst().into()
    }
    /// Make [`Render::format`] return a MathML preview for embedding inside `<math>`.
    pub fn mathml() -> Self {
        PrintOptions::mathml().into()
    }
    /// Write Symbolica text with namespaces and lossless floating-point literals.
    pub fn file() -> Self {
        PrintOptions::file().into()
    }
    /// Write Symbolica text with short symbol names and lossless floating-point literals.
    pub fn file_no_namespace() -> Self {
        Self::file().hide_all_namespaces(true)
    }
    /// Use SymPy syntax, including `**` for powers.
    pub fn sympy() -> Self {
        PrintOptions::sympy().into()
    }
    /// Use Mathematica syntax, including square brackets for function calls.
    pub fn mathematica() -> Self {
        PrintOptions::mathematica().into()
    }

    /// Change the output format while keeping the current styles and delimiters.
    pub fn mode(mut self, mode: PrintMode) -> Self {
        self.mode = mode;
        self
    }

    /// Show the coefficient ring when it supplies information such as a modulus.
    pub fn print_ring(mut self, enabled: bool) -> Self {
        self.print_ring = enabled;
        self
    }

    /// Write rational polynomials as `[numerator,denominator]` in text output.
    pub fn explicit_rational_polynomial(mut self, enabled: bool) -> Self {
        self.explicit_rational_polynomial = enabled;
        self
    }

    /// Choose whether to try the callback on [`Render`] or the symbol's own printer first.
    pub fn printer_order(mut self, order: PrinterOrder) -> Self {
        self.printer_order = order;
        self
    }

    /// Supply named settings to callbacks through [`PrintContext::options`].
    pub fn custom_print_mode(
        mut self,
        settings: impl IntoIterator<Item = (String, PrintUserData)>,
    ) -> Self {
        self.custom_print_mode = settings.into_iter().collect();
        self
    }

    pub(super) fn for_mathml(&self) -> (Self, PrintOptions) {
        let options = self.clone().into_mathml();
        let opts = options.legacy();
        (options, opts)
    }

    pub(in crate::printer) fn into_mathml(mut self) -> Self {
        self.mode = PrintMode::MathML;
        self.style.color_mode = ColorMode::Never;
        self.style.color_builtin_symbols = false;
        self.style.num_exp_as_superscript = false;
        self.style.num_sub_as_subscript = false;
        self.layout.max_line_length = None;
        self.layout.max_terms = None;
        self.numbers.thousands_separator = None;
        self
    }

    // Project once per render, never once per coefficient or callback.
    pub(super) fn legacy(&self) -> PrintOptions {
        self.clone().into_legacy()
    }

    pub(in crate::printer) fn into_legacy(self) -> PrintOptions {
        PrintOptions {
            mode: self.mode,
            printer_order: self.printer_order,
            max_line_length: self.layout.max_line_length,
            indentation: self.layout.indentation,
            fill_indented_lines: self.layout.fill_indented_lines,
            terms_on_new_line: self.layout.terms_on_new_line,
            pretty_matrix: self.layout.pretty_matrix,
            max_terms: self.layout.max_terms,
            color_mode: self.style.color_mode,
            color_top_level_sum: self.style.color_top_level_sum,
            color_builtin_symbols: self.style.color_builtin_symbols,
            bracket_level_colors: self.style.bracket_level_colors,
            multiplication_operator: self.style.multiplication_operator,
            double_star_for_exponentiation: self.style.double_star_for_exponentiation,
            function_brackets: self.style.function_brackets,
            num_exp_as_superscript: self.style.num_exp_as_superscript,
            num_sub_as_subscript: self.style.num_sub_as_subscript,
            print_ring: self.print_ring,
            explicit_rational_polynomial: self.explicit_rational_polynomial,
            symmetric_representation_for_finite_field: self.numbers.symmetric_finite_field,
            number_thousands_separator: self.numbers.thousands_separator,
            print_precision: self.numbers.print_precision,
            lossless_floats: self.numbers.lossless_floats,
            precision: self.numbers.precision,
            hide_namespace: self.namespaces.hide_namespace,
            hide_all_namespaces: self.namespaces.hide_all_namespaces,
            include_attributes: self.namespaces.include_attributes,
            color_namespace: self.namespaces.color_namespace,
            custom_print_mode: self.custom_print_mode,
        }
    }
}

/// How the current value is used in the expression being printed.
///
/// For example, when printing the polynomial `a*x²` in `x`, a callback can
/// distinguish the coefficient `a` from the variable `x`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PrintRole {
    /// The value passed to the printer.
    #[default]
    Root,
    /// An argument of a function.
    Argument,
    /// A term of a sum.
    Term,
    /// A factor of a product.
    Factor,
    /// A polynomial or series coefficient.
    Coefficient,
    /// A polynomial or series variable.
    Variable,
    /// The signed offset in a shifted series variable, such as `-a` in `(x-a)²`.
    ExpansionPoint,
    /// The numerator of a fraction.
    Numerator,
    /// The denominator of a fraction.
    Denominator,
    /// The base of a power.
    PowerBase,
    /// The exponent of a power.
    Exponent,
    /// A subscript or superscript in a custom layout.
    Script,
    /// A matrix entry, identified by its zero-based row and column.
    MatrixEntry(usize, usize),
}

/// The output format and position of the symbol a callback is formatting.
///
/// Use [`Self::mode`] for format-specific notation and [`Self::role`] to
/// distinguish a standalone symbol from a coefficient, variable or index.
#[derive(Clone, Copy, Debug)]
pub struct PrintContext<'a> {
    pub(super) options: &'a RenderOptions,
    pub(super) frame: Frame,
}

impl<'a> PrintContext<'a> {
    /// The settings in effect for this occurrence of the symbol.
    pub fn options(self) -> &'a RenderOptions {
        self.options
    }
    /// The current output format. Both MathML preview and export use [`PrintMode::MathML`].
    pub fn mode(self) -> PrintMode {
        self.options.mode
    }
    /// The symbol's position in the surrounding expression.
    pub fn role(self) -> PrintRole {
        self.frame.role
    }
    /// Nesting depth, starting at zero for a standalone value.
    pub fn depth(self) -> usize {
        self.frame.depth
    }
    /// Whether the symbol appears in an exponent, subscript or superscript.
    pub fn is_script(self) -> bool {
        matches!(self.role(), PrintRole::Script | PrintRole::Exponent)
    }
    /// The binding strength of the surrounding operator, or `None` when
    /// there is no operator to consider for parentheses.
    pub fn parent_precedence(self) -> Option<Precedence> {
        match self.frame.parent {
            Parent::Free => None,
            Parent::Sum => Some(Precedence::Sum),
            Parent::Product => Some(Precedence::Product),
            Parent::Power | Parent::Script | Parent::DerivativeHead => Some(Precedence::Power),
            Parent::Operand(prec, _) => Some(prec),
        }
    }

    pub(crate) fn at(self, state: PrintState, parent: Parent) -> Self {
        if state.level as usize <= self.frame.depth {
            return self;
        }
        Self {
            options: self.options,
            frame: Frame::nested(state, parent),
        }
    }

    pub(crate) fn legacy(options: &'a RenderOptions, state: PrintState) -> Self {
        Self {
            options,
            frame: Frame::nested(state, Parent::native(state)),
        }
    }
}
