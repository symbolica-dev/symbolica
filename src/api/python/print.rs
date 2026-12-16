use super::*;
use crate::printer::{
    Accent, ArgumentSeparator, Associativity, InfixOperator, MathStyle, Precedence, ScriptPair,
};

/// Position and notation of one variable or call. Use a second parameter
/// named `ctx` or `context` to receive it in a print callback.
///
/// Examples
/// --------
/// >>> from symbolica import Print, S
/// >>> def label(atom, ctx):
/// ...     return Print.text("i" if ctx.is_script() else "index")
/// >>> i = S("contextDemo::index", print=label)
/// >>> t = S("contextDemo::tensor", print=Print.text("T").subscript(Print.arg(0)))
/// >>> t(i).format()
/// 'T_(i)'
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(frozen, name = "PrintContext", module = "symbolica.core")]
pub struct PythonPrintContext {
    /// Output format for this occurrence.
    #[pyo3(get)]
    mode: PythonPrintMode,
    /// Current position, such as "subscript", "term" or "power_base".
    #[pyo3(get)]
    role: &'static str,
    /// Expression depth, starting at zero.
    #[pyo3(get)]
    depth: usize,
    /// Number of enclosing scripts and exponents.
    #[pyo3(get)]
    script_depth: usize,
    roles: Option<Arc<crate::printer::RoleScope>>,
    /// Innermost accent, if present.
    #[pyo3(get)]
    accent: Option<&'static str>,
    /// Binding strength of the enclosing operator.
    #[pyo3(get)]
    parent_precedence: Option<PythonPrecedence>,
    settings: PyOnceLock<Py<PyDict>>,
    accents: u16,
}

impl PythonPrintContext {
    pub(super) fn new(py: Python<'_>, ctx: PrintContext<'_>) -> PyResult<Self> {
        let role = match ctx.role() {
            PrintRole::Root => "root",
            PrintRole::Argument => "argument",
            PrintRole::Term => "term",
            PrintRole::Factor => "factor",
            PrintRole::Coefficient => "coefficient",
            PrintRole::Variable => "variable",
            PrintRole::ExpansionPoint => "expansion_point",
            PrintRole::Numerator => "numerator",
            PrintRole::Denominator => "denominator",
            PrintRole::PowerBase => "power_base",
            PrintRole::Exponent => "exponent",
            PrintRole::Script => "script",
            PrintRole::ScriptBase => "script_base",
            PrintRole::Subscript => "subscript",
            PrintRole::Superscript => "superscript",
            PrintRole::MatrixEntry(..) => "matrix_entry",
            PrintRole::Custom(name) => name,
        };
        let parent_precedence = ctx.parent_precedence().map(|p| match p {
            Precedence::Lowest => PythonPrecedence::Lowest,
            Precedence::Relation => PythonPrecedence::Relation,
            Precedence::Sum => PythonPrecedence::Sum,
            Precedence::Product => PythonPrecedence::Product,
            Precedence::Power => PythonPrecedence::Power,
            Precedence::Atom => PythonPrecedence::Atom,
        });
        let settings = PyOnceLock::new();
        if !ctx.options().custom_print_mode.is_empty() {
            settings
                .set(py, custom_settings(py, ctx.options())?.unbind())
                .unwrap();
        }
        Ok(Self {
            mode: ctx.mode().into(),
            role,
            depth: ctx.depth(),
            script_depth: ctx.script_depth(),
            roles: ctx.role_snapshot(),
            accent: ctx.accent().map(|a| match a {
                Accent::Hat => "hat",
                Accent::Tilde => "tilde",
                Accent::Bar => "bar",
                Accent::Vec => "vec",
                Accent::Dot => "dot",
                Accent::DDot => "ddot",
                Accent::Slashed => "slashed",
                Accent::Cancel => "cancel",
                Accent::Overline => "overline",
                Accent::Underline => "underline",
            }),
            parent_precedence,
            settings,
            accents: ctx.accent_mask(),
        })
    }
}

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[pymethods]
impl PythonPrintContext {
    /// Settings supplied through custom_print_mode.
    #[getter]
    fn custom_print_mode(&self, py: Python<'_>) -> Py<PyDict> {
        self.settings
            .get_or_init(py, || PyDict::new(py).unbind())
            .clone_ref(py)
    }

    /// The nearest enclosing custom role, or None.
    #[getter]
    fn custom_role(&self) -> Option<&str> {
        self.roles.as_ref()?.names().next()
    }

    /// Check whether a named role surrounds this occurrence.
    ///
    /// Examples
    /// --------
    /// >>> def momentum(atom, ctx):
    /// ...     return Print.text("p") if ctx.has_role("trace") else None
    ///
    /// Parameters
    /// ----------
    /// name : str
    ///     Role set with Print.in_role.
    fn has_role(&self, name: &str) -> bool {
        self.roles
            .as_ref()
            .is_some_and(|scope| scope.names().any(|r| r == name))
    }

    /// Whether the occurrence is inside an index or exponent.
    ///
    /// Examples
    /// --------
    /// >>> def label(atom, ctx):
    /// ...     return Print.text("i") if ctx.is_script() else None
    ///
    /// Parameters
    /// ----------
    /// None
    fn is_script(&self) -> bool {
        self.script_depth != 0
    }

    /// Check for an accent, including through other nested accents.
    ///
    /// Examples
    /// --------
    /// >>> def vector(atom, ctx):
    /// ...     p = Print.text("p")
    /// ...     return p if ctx.has_accent("slashed") else p.vec()
    ///
    /// Parameters
    /// ----------
    /// kind : str
    ///     An accent name accepted by Print.accent.
    fn has_accent(&self, kind: &str) -> PyResult<bool> {
        Ok(self.accents & (1 << PythonPrint::parse_accent(kind)? as u8) != 0)
    }
}

/// Binding strength from weakest to strongest.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass_enum)]
#[pyclass(from_py_object, name = "Precedence", eq, module = "symbolica.core")]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PythonPrecedence {
    Lowest,
    Relation,
    Sum,
    Product,
    Power,
    Atom,
}

impl From<PythonPrecedence> for Precedence {
    fn from(value: PythonPrecedence) -> Self {
        match value {
            PythonPrecedence::Lowest => Self::Lowest,
            PythonPrecedence::Relation => Self::Relation,
            PythonPrecedence::Sum => Self::Sum,
            PythonPrecedence::Product => Self::Product,
            PythonPrecedence::Power => Self::Power,
            PythonPrecedence::Atom => Self::Atom,
        }
    }
}

/// Sides on which equal-precedence operands may omit parentheses.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass_enum)]
#[pyclass(from_py_object, name = "Associativity", eq, module = "symbolica.core")]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PythonAssociativity {
    NonAssociative,
    Left,
    Right,
    Both,
}

impl From<PythonAssociativity> for Associativity {
    fn from(value: PythonAssociativity) -> Self {
        match value {
            PythonAssociativity::NonAssociative => Self::NonAssociative,
            PythonAssociativity::Left => Self::Left,
            PythonAssociativity::Right => Self::Right,
            PythonAssociativity::Both => Self::Both,
        }
    }
}

/// Strings in a composition are escaped literal text. Raw source requires
/// an explicit Print.raw, as in the standalone template API.
#[derive(FromPyObject)]
enum PrintPart {
    Fragment(PythonPrint),
    Text(String),
}

#[cfg(feature = "python_stubgen")]
impl_stub_type!(PrintPart = PythonPrint | String);

impl From<PrintPart> for PrintFragment {
    fn from(value: PrintPart) -> Self {
        match value {
            PrintPart::Fragment(part) => part.into_fragment(),
            PrintPart::Text(text) => Self::text(text),
        }
    }
}

#[derive(FromPyObject)]
enum StyleInput {
    Single(String),
    Multiple(Vec<String>),
}

#[cfg(feature = "python_stubgen")]
impl_stub_type!(StyleInput = String | Vec<String>);

impl StyleInput {
    fn parse(&self) -> PyResult<MathStyle> {
        let names = match self {
            StyleInput::Single(name) => std::slice::from_ref(name),
            StyleInput::Multiple(names) => names.as_slice(),
        };
        let mut styles = names.iter().map(|name| match name.as_str() {
            "upright" => Ok(MathStyle::Upright),
            "italic" => Ok(MathStyle::Italic),
            "bold" => Ok(MathStyle::Bold),
            "calligraphic" => Ok(MathStyle::Calligraphic),
            "blackboard" => Ok(MathStyle::Blackboard),
            "fraktur" => Ok(MathStyle::Fraktur),
            _ => Err(exceptions::PyValueError::new_err(
                "expected style upright, italic, bold, calligraphic, blackboard or fraktur",
            )),
        });
        let Some(first) = styles.next() else {
            return Err(exceptions::PyValueError::new_err(
                "expected at least one style",
            ));
        };
        let mut combined = first?;
        for next in styles {
            combined = combined | next?;
        }
        Ok(combined)
    }
}

type ScriptColumn = (Option<PrintPart>, Option<PrintPart>);

fn script_columns(columns: Option<Vec<ScriptColumn>>) -> PyResult<Vec<ScriptPair>> {
    columns
        .unwrap_or_default()
        .into_iter()
        .map(|(lower, upper)| {
            Ok(match (lower, upper) {
                (Some(lower), Some(upper)) => ScriptPair::both(lower, upper),
                (Some(lower), None) => PrintFragment::from(lower).lower(),
                (None, Some(upper)) => PrintFragment::from(upper).upper(),
                (None, None) => {
                    return Err(exceptions::PyValueError::new_err(
                        "a script column needs a lower or upper script",
                    ));
                }
            })
        })
        .collect()
}

/// An immutable display template for a variable or function.
///
/// Strings inside a layout are escaped literal text. Select each argument
/// at most once. A missing argument restores ordinary printing for the
/// whole call. Use Print.arguments() to show all arguments with paging.
///
/// Examples
/// --------
/// >>> from symbolica import Print, S
/// >>> p = S("printDemo::momentum", print=Print.text("p", style="bold").subscript(Print.arg(0)))
/// >>> dot = S("printDemo::dot", print=Print.infix("·"))
/// >>> print(dot(p(1), p(2)))
/// 𝐩₁·𝐩₂
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(frozen, from_py_object, name = "Print", module = "symbolica.core")]
#[derive(Clone)]
pub struct PythonPrint(Arc<PrintFragment>);

impl From<PythonPrint> for PrintOutput {
    fn from(value: PythonPrint) -> Self {
        Self::Shared(value.into_shared())
    }
}

impl PythonPrint {
    fn parse_accent(kind: &str) -> PyResult<Accent> {
        Ok(match kind {
            "hat" => Accent::Hat,
            "tilde" => Accent::Tilde,
            "bar" => Accent::Bar,
            "vec" => Accent::Vec,
            "dot" => Accent::Dot,
            "ddot" => Accent::DDot,
            "slashed" => Accent::Slashed,
            "cancel" => Accent::Cancel,
            "overline" => Accent::Overline,
            "underline" => Accent::Underline,
            _ => {
                return Err(exceptions::PyValueError::new_err(format!(
                    "unknown accent {kind:?}"
                )));
            }
        })
    }

    fn new(fragment: PrintFragment) -> Self {
        Self(Arc::new(fragment))
    }

    /// Borrow the Rust layout of a Python `Print` object.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::api::python::PythonPrint;
    ///
    /// fn check(layout: &PythonPrint) -> Result<(), &'static str> {
    ///     layout.fragment().validate()
    /// }
    /// ```
    pub fn fragment(&self) -> &PrintFragment {
        &self.0
    }

    /// Share the layout between Rust callbacks. A [`SymbolBuilder::with_print_output`]
    /// callback can also return a cloned `PythonPrint` directly.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::{api::python::PythonPrint, atom::SymbolBuilder};
    ///
    /// fn configure(builder: SymbolBuilder, layout: PythonPrint) -> SymbolBuilder {
    ///     let shared = layout.into_shared();
    ///     builder.with_print_output(move |_, _| Some(shared.clone()))
    /// }
    /// ```
    pub fn into_shared(self) -> Arc<PrintFragment> {
        self.0
    }

    /// Convert the template to a Rust layout for [`SymbolBuilder::with_display`].
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::{api::python::PythonPrint, atom::SymbolBuilder};
    ///
    /// fn configure(builder: SymbolBuilder, layout: PythonPrint) -> SymbolBuilder {
    ///     builder.with_display(layout.into_fragment())
    /// }
    /// ```
    pub fn into_fragment(self) -> PrintFragment {
        Arc::unwrap_or_clone(self.0)
    }

    fn transform_part(
        transform: &Bound<'_, PyAny>,
        part: PrintFragment,
    ) -> PyResult<PrintFragment> {
        transform
            .call1((Self::new(part),))?
            .extract::<PrintPart>()
            .map(PrintFragment::from)
    }

    fn decorate(&self, kind: Accent) -> PyResult<Self> {
        Self::checked(self.0.as_ref().clone().accent(kind))
    }

    fn checked(fragment: PrintFragment) -> PyResult<Self> {
        fragment
            .check()
            .map_err(exceptions::PyValueError::new_err)?;
        Ok(Self::new(fragment))
    }
}

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[pymethods]
impl PythonPrint {
    /// Check the layout without applying it to an expression. Raise ValueError for
    /// conflicting argument references or an invalid layout.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print
    /// >>> Print.fraction().validate()
    ///
    /// Parameters
    /// ----------
    /// None
    fn validate(&self) -> PyResult<()> {
        self.fragment()
            .validate()
            .map_err(exceptions::PyValueError::new_err)
    }

    /// Check that the layout fits an expression. Raise ValueError for invalid
    /// layouts or missing arguments, including inside Print.at.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> pair = S("pair")
    /// >>> Print.fraction().validate_for(pair(1, 2))
    ///
    /// Parameters
    /// ----------
    /// expression : Expression
    ///     Variable or call whose arguments the layout will use.
    fn validate_for(&self, expression: &PythonExpression) -> PyResult<()> {
        self.fragment()
            .validate_for(expression.expr.as_view())
            .map_err(exceptions::PyValueError::new_err)
    }

    /// Create a literal identifier. The renderer escapes special characters for
    /// each output format.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> f = S("printDemo::velocity", print=Print.text("v", style=("bold", "italic")))
    /// >>> f.format()
    /// '𝒗'
    ///
    /// Parameters
    /// ----------
    /// text : str
    ///     Label to display.
    /// style : str | Sequence[str] | None
    ///     Use "upright" or "italic" for shape and at most one of "calligraphic",
    ///     "blackboard" and "fraktur" for the family. A family takes priority over
    ///     shape. Combine "bold" with ordinary, calligraphic or fraktur letters.
    ///     None uses the default lettering.
    #[staticmethod]
    #[pyo3(signature = (text, style=None))]
    fn text(text: String, style: Option<StyleInput>) -> PyResult<Self> {
        let Some(style) = style else {
            return Ok(Self::new(PrintFragment::text(text)));
        };
        Self::checked(PrintFragment::styled(text, style.parse()?))
    }

    /// Change the lettering of a literal base and keep its scripts. Composite bases
    /// are unchanged.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> p = Print.text("p").subscript(Print.arg(0))
    /// >>> S("printDemo::bold", print=p.with_style("bold"))(2).format()
    /// '𝐩₂'
    ///
    /// Parameters
    /// ----------
    /// style : str | Sequence[str]
    ///     One style name or a combination such as ("bold", "italic"). See
    ///     Print.text for available styles.
    fn with_style(&self, style: StyleInput) -> PyResult<Self> {
        Self::checked(self.fragment().clone().with_style(style.parse()?))
    }

    /// Replace the base while keeping its scripts, head color and precedence.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> p = Print.text("p").subscript(Print.arg(0))
    /// >>> S("printDemo::renamed", print=p.with_base("q"))(2).format()
    /// 'q₂'
    ///
    /// Parameters
    /// ----------
    /// base : Print | str
    ///     New base for the existing scripts.
    fn with_base(&self, base: PrintPart) -> PyResult<Self> {
        Self::checked(self.fragment().clone().with_base(base))
    }

    /// Set or replace the subscript, keeping any aligned superscript.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> t = Print.text("T").scripts("i", "j")
    /// >>> S("printDemo::editsub", print=t.with_subscript("k")).format()
    /// 'T_(k)^(j)'
    ///
    /// Parameters
    /// ----------
    /// script : Print | str
    ///     New subscript.
    fn with_subscript(&self, script: PrintPart) -> PyResult<Self> {
        Self::checked(self.fragment().clone().with_subscript(script))
    }

    /// Set or replace the superscript, keeping any aligned subscript.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> t = Print.text("T").scripts("i", "j")
    /// >>> S("printDemo::editsuper", print=t.with_superscript("k")).format()
    /// 'T_(i)^(k)'
    ///
    /// Parameters
    /// ----------
    /// script : Print | str
    ///     New superscript.
    fn with_superscript(&self, script: PrintPart) -> PyResult<Self> {
        Self::checked(self.fragment().clone().with_superscript(script))
    }

    /// Transform the base beneath the scripts. The original template stays
    /// unchanged.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> p = Print.text("p").subscript(Print.arg(0))
    /// >>> S("printDemo::unit", print=p.map_base(Print.hat))(1).format()
    /// 'hat(p)₁'
    ///
    /// Parameters
    /// ----------
    /// transform : Callable[[Print], Print | str]
    ///     Function that receives the base and returns its replacement.
    fn map_base(&self, transform: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::checked(
            self.fragment()
                .clone()
                .try_map_base(|base| Self::transform_part(transform, base))?,
        )
    }

    /// Edit a child's usual layout just for this call. Use Print.at to supply a
    /// replacement layout instead. A failed edit keeps the original layout unless
    /// strict printing is enabled.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> p = S("printDemo::p", print=Print.text("p").subscript(Print.arg(0)))
    /// >>> edit = Print.map_arg(0, lambda child: child.map_base(Print.hat))
    /// >>> unit = S("printDemo::unitVector", print=edit)
    /// >>> unit(p(1)).format()
    /// 'hat(p)₁'
    ///
    /// Parameters
    /// ----------
    /// index : int
    ///     Zero-based position of the argument to show.
    /// transform : Callable[[Print], Print | str]
    ///     Function that receives the child's layout. Argument references in the
    ///     result select that child's arguments.
    #[staticmethod]
    fn map_arg(index: usize, transform: &Bound<'_, PyAny>) -> PyResult<Self> {
        if !transform.is_callable() {
            return Err(exceptions::PyTypeError::new_err(
                "transform must be callable",
            ));
        }
        let key = python_callable_fingerprint(transform)?;
        let transform = transform.clone().unbind();
        Self::checked(PrintFragment::map_arg_with_key(
            index,
            Some(key),
            move |child| {
                Python::attach(|py| Self::transform_part(transform.bind(py), child)).map_err(
                    |err| {
                        error!("Python print transformation failed: {err}");
                        "child print transformation failed"
                    },
                )
            },
        ))
    }

    /// Use the terminal color for function names. Apply this before attaching a
    /// script to color only the base.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> layout = Print.text("p").as_head().subscript(Print.arg(0))
    /// >>> p = S("printDemo::head", print=layout)
    /// >>> p(2).format(color=False)
    /// 'p₂'
    ///
    /// Parameters
    /// ----------
    /// None
    fn as_head(&self) -> PyResult<Self> {
        Self::checked(self.fragment().clone().as_head())
    }

    /// Decorate this fragment, including any scripts already attached. Apply the
    /// accent first to decorate only the base.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> layout = Print.text("p").accent("hat").subscript(Print.arg(0))
    /// >>> S("printDemo::axis", print=layout)(1).format()
    /// 'hat(p)₁'
    ///
    /// Parameters
    /// ----------
    /// kind : str
    ///     One of "hat", "tilde", "bar", "vec", "dot", "ddot", "slashed", "cancel",
    ///     "overline" or "underline".
    fn accent(&self, kind: &str) -> PyResult<Self> {
        self.decorate(Self::parse_accent(kind)?)
    }

    /// Place a hat over the fragment, for example to mark a unit vector.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> f = S("printDemo::hat", print=Print.text("n").hat())
    /// >>> f.format()
    /// 'hat(n)'
    ///
    /// Parameters
    /// ----------
    /// None
    fn hat(&self) -> PyResult<Self> {
        self.decorate(Accent::Hat)
    }

    /// Place a tilde over the fragment, for example to mark a transformed quantity.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> f = S("printDemo::tilde", print=Print.text("f").tilde())
    /// >>> f.format()
    /// 'tilde(f)'
    ///
    /// Parameters
    /// ----------
    /// None
    fn tilde(&self) -> PyResult<Self> {
        self.decorate(Accent::Tilde)
    }

    /// Place a short bar over the fragment. Use Print.overline for a line spanning
    /// several symbols.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> f = S("printDemo::bar", print=Print.text("z").bar())
    /// >>> f.format()
    /// 'bar(z)'
    ///
    /// Parameters
    /// ----------
    /// None
    fn bar(&self) -> PyResult<Self> {
        self.decorate(Accent::Bar)
    }

    /// Mark a vector with a right arrow.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> f = S("printDemo::vec", print=Print.text("v").vec())
    /// >>> f.format()
    /// 'vec(v)'
    ///
    /// Parameters
    /// ----------
    /// None
    fn vec(&self) -> PyResult<Self> {
        self.decorate(Accent::Vec)
    }

    /// Place one dot above the fragment, for example for a time derivative. Use
    /// Print.infix("·") for a dot product.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> f = S("printDemo::dot", print=Print.text("x").dot())
    /// >>> f.format()
    /// 'dot(x)'
    ///
    /// Parameters
    /// ----------
    /// None
    fn dot(&self) -> PyResult<Self> {
        self.decorate(Accent::Dot)
    }

    /// Place two dots above the fragment to denote a second time derivative.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> f = S("printDemo::ddot", print=Print.text("x").ddot())
    /// >>> f.format()
    /// 'ddot(x)'
    ///
    /// Parameters
    /// ----------
    /// None
    fn ddot(&self) -> PyResult<Self> {
        self.decorate(Accent::DDot)
    }

    /// Apply Feynman slash notation. LaTeX output requires the slashed package.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> p, q = S("p", "q")
    /// >>> slash = S("printDemo::slash", is_linear=True, print=Print.arg(0).slashed())
    /// >>> slash(p + q).format()
    /// 'slashed(p)+slashed(q)'
    ///
    /// Parameters
    /// ----------
    /// None
    fn slashed(&self) -> PyResult<Self> {
        self.decorate(Accent::Slashed)
    }

    /// Strike through the fragment. LaTeX output requires the cancel package.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> f = S("printDemo::cancel", print=Print.text("x").cancel())
    /// >>> f.format()
    /// 'cancel(x)'
    ///
    /// Parameters
    /// ----------
    /// None
    fn cancel(&self) -> PyResult<Self> {
        self.decorate(Accent::Cancel)
    }

    /// Draw a line across the full width of the fragment.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> f = S("printDemo::overline", print=Print.text("AB").overline())
    /// >>> f.format()
    /// 'overline(AB)'
    ///
    /// Parameters
    /// ----------
    /// None
    fn overline(&self) -> PyResult<Self> {
        self.decorate(Accent::Overline)
    }

    /// Underline the full width of the fragment.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> f = S("printDemo::underline", print=Print.text("AB").underline())
    /// >>> f.format()
    /// 'underline(AB)'
    ///
    /// Parameters
    /// ----------
    /// None
    fn underline(&self) -> PyResult<Self> {
        self.decorate(Accent::Underline)
    }

    /// Insert source verbatim. Only use trusted input intended for the selected
    /// format. Use Print.text for an escaped label.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S, PrintMode
    /// >>> x = S("printDemo::raw", print=Print.raw("<mi>x</mi>"))
    /// >>> x.format(mode=PrintMode.MathML)
    /// '<mrow><mi>x</mi></mrow>'
    ///
    /// Parameters
    /// ----------
    /// source : str
    ///     Source in the target format, inserted without escaping.
    #[staticmethod]
    fn raw(source: String) -> Self {
        Self::new(PrintFragment::raw(source))
    }

    /// Show one argument using its own notation. Unselected arguments stay hidden.
    /// A missing argument restores ordinary printing for the whole call.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> f = S("printDemo::second", print=Print.arg(1))
    /// >>> f(3, 5, 7).format()
    /// '5'
    ///
    /// Parameters
    /// ----------
    /// index : int
    ///     Zero-based position of the argument to show.
    #[staticmethod]
    fn arg(index: usize) -> PyResult<Self> {
        Self::checked(PrintFragment::arg(index))
    }

    /// Display an argument with a local layout. Visible descendants keep their
    /// printers and MathML paths. A missing reference restores ordinary printing
    /// for the outer call.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> slot = S("slot")
    /// >>> layout = Print.text("T").superscript(Print.at(0, Print.arg(1)))
    /// >>> T = S("printDemo::tensorSlot", print=layout)
    /// >>> T(slot(4, S("mu"))).format()
    /// 'T^(mu)'
    ///
    /// Parameters
    /// ----------
    /// index : int
    ///     Zero-based position of the argument to show.
    /// layout : Print
    ///     Layout whose references select arguments of the chosen child.
    #[staticmethod]
    fn at(index: usize, layout: PythonPrint) -> PyResult<Self> {
        Self::checked(PrintFragment::at(index, layout.0))
    }

    /// Display nonnegative integers below 2**63 as i, j, …, h, ii, ij, and so on.
    /// Other values retain their notation. Use Print.arg to keep numeric indices.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> layout = Print.text("p").subscript(Print.index(0))
    /// >>> p = S("printDemo::indexed", print=layout)
    /// >>> p(4).format()
    /// 'p_(m)'
    ///
    /// Parameters
    /// ----------
    /// argument : int
    ///     Zero-based position of the argument to name.
    #[staticmethod]
    fn index(argument: usize) -> PyResult<Self> {
        Self::checked(PrintFragment::index(argument))
    }

    /// Join two or more arguments with an operator. Supplying either operand
    /// selects a binary layout. Parentheses follow the binding strength and
    /// associativity of the operator.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> concat = S("printDemo::concat", print=Print.infix("++"))
    /// >>> concat(1, 2, 3).format()
    /// '1++2++3'
    /// >>> reverse = S("printDemo::reverse", print=Print.infix("/", Print.arg(1), Print.arg(0)))
    /// >>> reverse(2, 3).format()
    /// '3/2'
    ///
    /// Parameters
    /// ----------
    /// operator : str
    ///     Operator to place between operands.
    /// left : Print | str | None
    ///     Left operand for a binary layout. Defaults to Print.arg(0).
    /// right : Print | str | None
    ///     Right operand for a binary layout. Defaults to Print.arg(1).
    /// precedence : Precedence | None
    ///     Binding strength. Relations, sums and powers are recognized. Other
    ///     operators default to product precedence.
    /// associativity : Associativity | None
    ///     Sides on which operands of equal precedence may omit parentheses. The
    ///     default groups both sides.
    #[staticmethod]
    #[pyo3(signature = (operator, left=None, right=None, *, precedence=None, associativity=None))]
    fn infix(
        operator: String,
        left: Option<PrintPart>,
        right: Option<PrintPart>,
        precedence: Option<PythonPrecedence>,
        associativity: Option<PythonAssociativity>,
    ) -> PyResult<Self> {
        let mut operator = InfixOperator::from(operator);
        if let Some(p) = precedence {
            operator.precedence = p.into();
        }
        if let Some(a) = associativity {
            operator.associativity = a.into();
        }
        if left.is_none() && right.is_none() {
            return Ok(Self::new(PrintFragment::infix(operator)));
        }
        Self::checked(PrintFragment::infix_between(
            left.map_or_else(|| PrintFragment::arg(0), PrintFragment::from),
            operator,
            right.map_or_else(|| PrintFragment::arg(1), PrintFragment::from),
        ))
    }

    /// Give this layout a name that child printers can test with ctx.has_role.
    /// The structural position in ctx.role stays the same.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> def momentum(atom, ctx):
    /// ...     return Print.text("p") if ctx.has_role("trace") else None
    /// >>> p = S("demoRole::momentum", print=momentum)
    /// >>> tr = S("demoRole::tr", print=Print.arguments().in_role("trace"))
    /// >>> tr(p).format()
    /// 'p'
    ///
    /// Parameters
    /// ----------
    /// name : str
    ///     Application-defined role for this layout and its descendants.
    fn in_role(&self, name: &str) -> PyResult<Self> {
        Self::checked(PrintFragment::WithCustomRole(
            name.into(),
            Box::new(self.0.as_ref().clone()),
        ))
    }

    /// Set the binding strength of the fragment. For an infix operator this also
    /// controls how its operands are grouped.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S, Precedence
    /// >>> layout = Print.infix("⊕").with_precedence(Precedence.Sum)
    /// >>> add = S("printDemo::add", print=layout)
    /// >>> dot = S("printDemo::product", print=Print.infix("·"))
    /// >>> dot(add(1, 2), 3).format()
    /// '(1⊕2)·3'
    ///
    /// Parameters
    /// ----------
    /// precedence : Precedence
    ///     Binding strength used when deciding where to add parentheses.
    fn with_precedence(&self, precedence: PythonPrecedence) -> PyResult<Self> {
        Self::checked(self.0.as_ref().clone().with_precedence(precedence.into()))
    }

    /// Display a fraction. The numerator and denominator can be paged independently
    /// in MathML.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> f = S("printDemo::ratio", print=Print.fraction())
    /// >>> f(1, 2).format()
    /// '1/2'
    ///
    /// Parameters
    /// ----------
    /// numerator : Print | str | None
    ///     Top of the fraction. Defaults to Print.arg(0).
    /// denominator : Print | str | None
    ///     Bottom of the fraction. Defaults to Print.arg(1).
    #[staticmethod]
    #[pyo3(signature = (numerator=None, denominator=None))]
    fn fraction(numerator: Option<PrintPart>, denominator: Option<PrintPart>) -> PyResult<Self> {
        Self::checked(PrintFragment::fraction(
            numerator.map_or_else(|| PrintFragment::arg(0), PrintFragment::from),
            denominator.map_or_else(|| PrintFragment::arg(1), PrintFragment::from),
        ))
    }

    /// Display a square root or a root of a specified degree.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> f = S("printDemo::cubeRoot", print=Print.root(degree="3"))
    /// >>> f(8).format()
    /// 'root(3,8)'
    ///
    /// Parameters
    /// ----------
    /// radicand : Print | str | None
    ///     Expression under the radical. Defaults to Print.arg(0).
    /// degree : Print | str | None
    ///     Index of the root. None selects a square root.
    #[staticmethod]
    #[pyo3(signature = (radicand=None, degree=None))]
    fn root(radicand: Option<PrintPart>, degree: Option<PrintPart>) -> PyResult<Self> {
        Self::checked(PrintFragment::root(
            radicand.map_or_else(|| PrintFragment::arg(0), PrintFragment::from),
            degree.map(PrintFragment::from),
        ))
    }

    /// Show all arguments with commas and MathML paging. Use Print.args to select a
    /// range or change the separator.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> f = S("printDemo::list", print=Print.fenced("[", Print.arguments(), "]"))
    /// >>> f(1, 2, 3).format()
    /// '[1,2,3]'
    ///
    /// Parameters
    /// ----------
    /// None
    #[staticmethod]
    fn arguments() -> Self {
        Self::new(PrintFragment::arguments())
    }

    /// Display a pageable range of arguments. Arguments outside the range can
    /// appear elsewhere in the layout.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> f = S("printDemo::slice", print=Print.args(1, 3))
    /// >>> f(1, 2, 3, 4).format()
    /// '2,3'
    ///
    /// Parameters
    /// ----------
    /// start : int
    ///     Zero-based position of the first argument to show.
    /// stop : int | None
    ///     Exclusive end of the range. None includes all remaining arguments.
    /// separator : str
    ///     Use "comma", "space" or "product". The renderer chooses spacing and
    ///     multiplication notation.
    #[staticmethod]
    #[pyo3(signature = (start=0, stop=None, *, separator="comma"))]
    fn args(start: usize, stop: Option<usize>, separator: &str) -> PyResult<Self> {
        let separator = match separator {
            "comma" => ArgumentSeparator::Comma,
            "space" => ArgumentSeparator::Space,
            "product" => ArgumentSeparator::Product,
            _ => {
                return Err(exceptions::PyValueError::new_err(
                    "expected comma, space or product",
                ));
            }
        };
        Self::checked(PrintFragment::ArgumentRange {
            start,
            end: stop,
            separator,
        })
    }

    /// Display the selected arguments as a product in their original order. Sums
    /// are grouped with parentheses.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> x, y, z = S("x", "y", "z")
    /// >>> chain = S("printDemo::chain", print=Print.factors())
    /// >>> chain(x + y, z).format()
    /// '(x+y)·z'
    ///
    /// Parameters
    /// ----------
    /// start : int
    ///     Zero-based position of the first argument to show.
    /// stop : int | None
    ///     Exclusive end of the range. None includes all remaining arguments.
    #[staticmethod]
    #[pyo3(signature = (start=0, stop=None))]
    fn factors(start: usize, stop: Option<usize>) -> PyResult<Self> {
        Self::args(start, stop, "product")
    }

    /// Place fragments next to one another in order, without a separator.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> f = S("printDemo::delta", print=Print.sequence(["Δ", Print.arg(0)]))
    /// >>> f(S("x")).format()
    /// 'Δx'
    ///
    /// Parameters
    /// ----------
    /// parts : Sequence[Print | str]
    ///     Fragments and literal labels to display from left to right.
    #[staticmethod]
    fn sequence(parts: Vec<PrintPart>) -> PyResult<Self> {
        Self::checked(PrintFragment::sequence(
            parts.into_iter().map(PrintFragment::from),
        ))
    }

    /// Surround a fragment with literal delimiters.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> f = S("printDemo::abs", print=Print.fenced("|", Print.arg(0), "|"))
    /// >>> f(-3).format()
    /// '|-3|'
    ///
    /// Parameters
    /// ----------
    /// open : str
    ///     Opening delimiter.
    /// body : Print | str
    ///     Content between the delimiters.
    /// close : str
    ///     Closing delimiter.
    #[staticmethod]
    fn fenced(open: String, body: PrintPart, close: String) -> PyResult<Self> {
        Self::checked(PrintFragment::fenced(open, body.into(), close))
    }

    /// Attach an ordered sequence of upper and lower indices. Use Print.scripts to
    /// align a lower and an upper index in one column.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> R = S("printDemo::curvature", print=Print.tensor("R", "^___"))
    /// >>> R(0, 1, 2, 3).format()
    /// 'R⁰₍₁,₂,₃₎'
    /// >>> layout = Print.tensor("g", "__", indices=[Print.index(0), Print.index(1)])
    /// >>> S("printDemo::metric", print=layout)(0, 1).format()
    /// 'g_(i,j)'
    ///
    /// Parameters
    /// ----------
    /// base : Print | str
    ///     Symbol or layout to annotate.
    /// positions : str
    ///     One character per index, "^" for upper and "_" for lower.
    /// indices : Sequence[Print | str] | None
    ///     One layout per position. By default the arguments appear in order with
    ///     their numeric values.
    #[staticmethod]
    #[pyo3(signature = (base, positions, *, indices=None))]
    fn tensor(base: PrintPart, positions: &str, indices: Option<Vec<PrintPart>>) -> PyResult<Self> {
        let result = match indices {
            Some(indices) => PrintFragment::tensor_with_indices(
                base,
                positions,
                indices.into_iter().map(PrintFragment::from),
            ),
            None => PrintFragment::tensor(base, positions),
        };
        result
            .map(Self::new)
            .map_err(exceptions::PyValueError::new_err)
    }

    /// Align a subscript and superscript in one column to the right of the base.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> layout = Print.text("T").scripts(lower=Print.arg(0), upper="a")
    /// >>> S("printDemo::component", print=layout)(2).format()
    /// 'T₂^(a)'
    ///
    /// Parameters
    /// ----------
    /// lower : Print | str
    ///     Subscript in the column.
    /// upper : Print | str
    ///     Superscript in the same column.
    fn scripts(&self, lower: PrintPart, upper: PrintPart) -> PyResult<Self> {
        Self::checked(self.0.as_ref().clone().scripts(lower, upper))
    }

    /// Place columns of scripts on either side of the base. Each column is a
    /// (lower, upper) pair. Use None for a missing script and supply at least one
    /// column.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> layout = Print.text("C").multiscripts(
    /// ...     left=[(Print.arg(0), Print.arg(1))], right=[(None, "+")])
    /// >>> S("printDemo::carbon", print=layout)(6, 14).format()
    /// '₆¹⁴C^(+)'
    ///
    /// Parameters
    /// ----------
    /// left : Sequence[tuple[Print | str | None, Print | str | None]] | None
    ///     Columns on the left, in left-to-right order.
    /// right : Sequence[tuple[Print | str | None, Print | str | None]] | None
    ///     Columns on the right, in left-to-right order.
    #[pyo3(signature = (*, left=None, right=None))]
    fn multiscripts(
        &self,
        left: Option<Vec<ScriptColumn>>,
        right: Option<Vec<ScriptColumn>>,
    ) -> PyResult<Self> {
        self.0
            .as_ref()
            .clone()
            .multiscripts(script_columns(left)?, script_columns(right)?)
            .map(Self::new)
            .map_err(exceptions::PyValueError::new_err)
    }

    /// Attach a script below the base. Use Print.scripts to align a subscript and a
    /// superscript in one column.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> layout = Print.text("p").subscript(Print.arg(0))
    /// >>> p = S("printDemo::subscript", print=layout)
    /// >>> print(p(2))
    /// p₂
    ///
    /// Parameters
    /// ----------
    /// script : Print | str
    ///     Label or argument to display below the base. Use Print.arg for numbers
    ///     and Print.index for index names.
    fn subscript(&self, script: PrintPart) -> PyResult<Self> {
        Self::checked(self.0.as_ref().clone().subscript(script.into()))
    }

    /// Attach a script above the base. Use Print.scripts to align a subscript and a
    /// superscript in one column.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Print, S
    /// >>> layout = Print.text("p").superscript(Print.arg(0))
    /// >>> p = S("printDemo::superscript", print=layout)
    /// >>> p(2).format()
    /// 'p²'
    ///
    /// Parameters
    /// ----------
    /// script : Print | str
    ///     Label or argument to display above the base. Use Print.arg for numbers
    ///     and Print.index for index names.
    fn superscript(&self, script: PrintPart) -> PyResult<Self> {
        Self::checked(self.0.as_ref().clone().superscript(script.into()))
    }
}
