use super::*;
use std::borrow::Cow;

/// Choose the output format and customize how [`Render`] displays a value.
///
/// Start with [`Self::new`] for plain text, or choose a preset such as
/// [`Self::latex`] or [`Self::typst`]. Adjust individual settings before
/// passing the options to [`Rendered::with`] or [`Render::new`].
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
/// assert_eq!(parse!("2*x^3").render().with(&options).to_string(), "2·x³");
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
        /// Character between factors. By default text uses `*` and MathML uses implicit
        /// multiplication, with a dot between adjacent numbers. LaTeX and Typst ignore this setting.
        multiplication_operator: Option<char> => into,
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

impl Default for RenderOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl RenderOptions {
    /// Use Symbolica text notation with short symbol names, `*` for products and `^` for powers.
    pub fn new() -> Self {
        Self {
            mode: PrintMode::Symbolica,
            numbers: NumberOptions::new(),
            layout: LayoutOptions {
                max_line_length: None,
                indentation: 4,
                fill_indented_lines: true,
                terms_on_new_line: false,
                pretty_matrix: false,
                max_terms: None,
            },
            style: StyleOptions {
                color_mode: ColorMode::Auto,
                color_top_level_sum: true,
                color_builtin_symbols: true,
                bracket_level_colors: Some([
                    244, 25, 97, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60,
                ]),
                multiplication_operator: None,
                double_star_for_exponentiation: false,
                function_brackets: ('(', ')'),
                num_exp_as_superscript: false,
                num_sub_as_subscript: false,
            },
            namespaces: NamespaceOptions {
                hide_namespace: None,
                hide_all_namespaces: true,
                include_attributes: false,
                color_namespace: true,
            },
            print_ring: true,
            explicit_rational_polynomial: false,
            printer_order: PrinterOrder::ScopedFirst,
            custom_print_mode: Default::default(),
        }
    }

    fn uncolored(mode: PrintMode) -> Self {
        Self::new()
            .mode(mode)
            .color_mode(ColorMode::Never)
            .color_top_level_sum(false)
            .color_builtin_symbols(false)
            .color_namespace(false)
            .bracket_level_colors(None)
    }
    /// Use Unicode powers and indices when standard output is a terminal.
    pub fn for_display() -> Self {
        Self::new()
            .num_exp_as_superscript(*TERMINAL_OUTPUT)
            .num_sub_as_subscript(*TERMINAL_OUTPUT)
    }
    /// Format values for use in LaTeX math mode.
    pub fn latex() -> Self {
        Self::uncolored(PrintMode::Latex).multiplication_operator(' ')
    }
    /// Format values for use in Typst math mode.
    pub fn typst() -> Self {
        Self::uncolored(PrintMode::Typst).multiplication_operator(' ')
    }
    /// Make [`Render::format`] return a MathML preview for embedding inside `<math>`.
    pub fn mathml() -> Self {
        Self::new().into_mathml()
    }
    /// Write Symbolica text with namespaces and lossless floating-point literals.
    pub fn file() -> Self {
        Self::uncolored(PrintMode::Symbolica)
            .print_ring(false)
            .print_precision(true)
            .lossless_floats(true)
            .hide_all_namespaces(false)
    }
    /// Write Symbolica text with short symbol names and lossless floating-point literals.
    pub fn file_no_namespace() -> Self {
        Self::file().hide_all_namespaces(true)
    }
    /// Use SymPy syntax, including `**` for powers.
    pub fn sympy() -> Self {
        Self::file()
            .mode(PrintMode::Sympy)
            .double_star_for_exponentiation(true)
    }
    /// Use Mathematica syntax, including square brackets for function calls.
    pub fn mathematica() -> Self {
        Self::uncolored(PrintMode::Mathematica)
            .multiplication_operator(' ')
            .function_brackets(('[', ']'))
            .print_precision(true)
            .hide_namespace("symbolica")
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

    pub(crate) fn into_mathml(mut self) -> Self {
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
}

/// How the current value is used in the expression being printed.
///
/// For example, when printing the polynomial `a*x²` in `x`, a callback can
/// distinguish the coefficient `a` from the variable `x`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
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
    /// The base carrying a subscript or superscript.
    ScriptBase,
    /// A lower index.
    Subscript,
    /// An upper index.
    Superscript,
    /// Add an application-defined name, for example `"spenso::trace"`.
    /// Test it with [PrintContext::has_role]. The structural [PrintContext::role] is preserved.
    Custom(&'static str),
    /// A matrix entry, identified by its zero-based row and column.
    MatrixEntry(usize, usize),
}

/// The output format and position of the symbol a callback is formatting.
///
/// Use [`Self::mode`] for format-specific notation and [`Self::role`] to
/// distinguish a standalone symbol from a coefficient, variable or index.
#[derive(Clone, Copy, Debug)]
pub struct PrintContext<'a> {
    pub(in crate::printer) options: &'a RenderOptions,
    pub(in crate::printer) position: Position,
    roles: Option<&'a Arc<RoleScope>>,
    direct: Option<&'static str>,
}

impl<'a> PrintContext<'a> {
    /// Start at the root of a value with the given settings.
    ///
    /// # Examples
    /// ```
    /// use symbolica::prelude::*;
    /// let options = RenderOptions::latex();
    /// assert_eq!(PrintContext::new(&options).role(), PrintRole::Root);
    /// ```
    pub fn new(options: &'a RenderOptions) -> Self {
        Self {
            options,
            position: Position::ROOT,
            roles: None,
            direct: None,
        }
    }

    /// Set the initial position for a direct call to a symbol printer.
    ///
    /// # Examples
    /// ```
    /// use symbolica::prelude::*;
    /// let options = RenderOptions::new();
    /// let ctx = PrintContext::new(&options).with_role(PrintRole::Subscript);
    /// assert!(ctx.is_script());
    /// ```
    pub fn with_role(mut self, role: PrintRole) -> Self {
        if let PrintRole::Custom(name) = role {
            self.direct = Some(name);
        } else {
            self.position = Position::initial(role);
        }
        self
    }

    pub(in crate::printer) fn at(
        options: &'a RenderOptions,
        state: &'a Frame,
        parent: Parent,
    ) -> Self {
        Self {
            options,
            position: Position {
                parent,
                ..state.position
            },
            roles: state.roles.as_ref(),
            direct: None,
        }
    }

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
        self.position.role
    }
    /// Nesting depth, starting at zero for a standalone value.
    pub fn depth(self) -> usize {
        self.position.depth
    }
    /// Whether the symbol appears in an exponent, subscript or superscript.
    pub fn is_script(self) -> bool {
        self.script_depth() != 0
    }

    /// Number of enclosing exponents and indices, including the current one.
    pub fn script_depth(self) -> usize {
        self.position.script_depth
    }

    /// The innermost accent around this occurrence.
    pub fn accent(self) -> Option<Accent> {
        self.position.accent
    }

    /// Whether an enclosing layout applies this accent, including through nested accents.
    pub fn has_accent(self, accent: Accent) -> bool {
        self.position.accents & (1 << accent as u8) != 0
    }

    #[cfg(any(feature = "python_api", feature = "python_export"))]
    pub(crate) fn accent_mask(self) -> u16 {
        self.position.accents
    }

    #[cfg(any(feature = "python_api", feature = "python_export"))]
    pub(crate) fn role_snapshot(self) -> Option<Arc<RoleScope>> {
        let outer = self.roles.cloned();
        match self.direct {
            Some(name) => Some(Arc::new(RoleScope {
                name: name.into(),
                outer,
            })),
            None => outer,
        }
    }

    /// The nearest application-defined role surrounding this occurrence.
    pub fn custom_role(self) -> Option<&'a str> {
        self.custom_roles().next()
    }

    /// Iterate through custom roles from the innermost to the outermost.
    ///
    /// # Examples
    /// ```
    /// use symbolica::prelude::*;
    /// let options = RenderOptions::new();
    /// let ctx = PrintContext::new(&options).with_role(PrintRole::Custom("trace"));
    /// assert_eq!(ctx.custom_roles().next(), Some("trace"));
    /// ```
    pub fn custom_roles(self) -> impl Iterator<Item = &'a str> {
        self.direct
            .into_iter()
            .chain(self.roles.into_iter().flat_map(|scope| scope.names()))
    }

    /// Check for any enclosing custom role. Structural roles remain available via [Self::role].
    ///
    /// # Examples
    /// ```
    /// use symbolica::prelude::*;
    /// let options = RenderOptions::new();
    /// let ctx = PrintContext::new(&options).with_role(PrintRole::Custom("trace"));
    /// assert!(ctx.has_role("trace"));
    /// ```
    pub fn has_role(self, name: &str) -> bool {
        self.custom_roles().any(|r| r == name)
    }

    /// The binding strength of the surrounding operator, or `None` when
    /// there is no operator to consider for parentheses.
    pub fn parent_precedence(self) -> Option<Precedence> {
        match self.position.parent {
            Parent::Free => None,
            Parent::Sum => Some(Precedence::Sum),
            Parent::Product => Some(Precedence::Product),
            Parent::Power | Parent::Script | Parent::DerivativeHead => Some(Precedence::Power),
            Parent::Operand(prec, _) => Some(prec),
        }
    }
}
