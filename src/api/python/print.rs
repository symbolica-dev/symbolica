use super::*;
use crate::printer::{
    Accent, ArgumentSeparator, Associativity, InfixOperator, MathStyle, Precedence, ScriptPair,
};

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

/// An immutable display template. Strings in a composition are literal text.
/// Select the arguments to show, at most once each. A missing argument
/// makes the whole template fall back to ordinary printing. Use
/// `Print.arguments()` to show all arguments with paging.
/// You can return the same `Print` object from several calls. Each call
/// fills in the template with its own arguments.
///
/// >>> f = S("bracketed", print=Print.fenced("[", Print.arg(0), "]"))
/// >>> f(1).format()
/// '[1]'
/// >>> p = S("momentum", print=Print.text("p", style="bold").subscript(Print.index(0)))
/// >>> dot = S("scalar_product", print=Print.infix("·"))
/// >>> dot(p(0), p(1)).format()
/// '𝐩_(i)·𝐩_(j)'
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
    fn new(fragment: PrintFragment) -> Self {
        Self(Arc::new(fragment))
    }

    /// Borrow the Rust layout of a Python `Print` object.
    pub fn fragment(&self) -> &PrintFragment {
        &self.0
    }

    /// Share the layout between Rust callbacks. A [`SymbolBuilder::with_print_output`]
    /// callback can also return a cloned `PythonPrint` directly.
    pub fn into_shared(self) -> Arc<PrintFragment> {
        self.0
    }

    /// Convert the template to a Rust layout for [`SymbolBuilder::with_display`].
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
    /// Raise ValueError if this layout is structurally invalid.
    fn validate(&self) -> PyResult<()> {
        self.fragment()
            .validate()
            .map_err(exceptions::PyValueError::new_err)
    }

    /// Check every argument reference against this expression, including nested at() scopes.
    fn validate_for(&self, expression: &PythonExpression) -> PyResult<()> {
        self.fragment()
            .validate_for(expression.expr.as_view())
            .map_err(exceptions::PyValueError::new_err)
    }

    /// A literal identifier, escaped for the output format. Supply a single
    /// style or combine styles, e.g. Print.text("p", style=("bold", "italic")).
    /// Choose at most one of upright and italic, and one of calligraphic,
    /// blackboard and fraktur. Special families take priority over shape.
    /// Bold is available for ordinary, calligraphic and fraktur lettering.
    #[staticmethod]
    #[pyo3(signature = (text, style=None))]
    fn text(text: String, style: Option<StyleInput>) -> PyResult<Self> {
        let Some(style) = style else {
            return Ok(Self::new(PrintFragment::text(text)));
        };
        Self::checked(PrintFragment::styled(text, style.parse()?))
    }

    /// Change the lettering of a literal base while keeping its scripts.
    fn with_style(&self, style: StyleInput) -> PyResult<Self> {
        Self::checked(self.fragment().clone().with_style(style.parse()?))
    }

    /// Replace the base beneath the scripts.
    fn with_base(&self, base: PrintPart) -> PyResult<Self> {
        Self::checked(self.fragment().clone().with_base(base))
    }

    /// Set the lower script and preserve any aligned upper script.
    fn with_subscript(&self, script: PrintPart) -> PyResult<Self> {
        Self::checked(self.fragment().clone().with_subscript(script))
    }

    /// Set the upper script and preserve any aligned lower script.
    fn with_superscript(&self, script: PrintPart) -> PyResult<Self> {
        Self::checked(self.fragment().clone().with_superscript(script))
    }

    /// Transform just the base beneath the scripts, leaving this layout intact.
    fn map_base(&self, transform: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::checked(
            self.fragment()
                .clone()
                .try_map_base(|base| Self::transform_part(transform, base))?,
        )
    }

    /// Change how argument `index` appears inside this function. The callback
    /// receives the argument's usual layout and returns a `Print` or literal text.
    /// For example, use `map_base` to put a hat on a letter while keeping its index.
    /// A failed edit keeps the original layout unless strict printing is enabled.
    ///
    /// >>> p = S("mapDemo::p", print=Print.text("p").subscript(Print.index(0)))
    /// >>> hat = S("mapDemo::hat", print=Print.map_arg(0, lambda child: child.map_base(Print.hat)))
    /// >>> hat(p(1)).format()
    /// 'hat(p)_(j)'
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

    /// Color this fragment like a built-in symbol in terminal output.
    /// Apply before attaching indices to color only the base.
    fn as_head(&self) -> PyResult<Self> {
        Self::checked(self.fragment().clone().as_head())
    }

    /// Decorate the entire fragment. Apply before a subscript to decorate
    /// the base alone, or afterwards to include the script.
    fn accent(&self, kind: &str) -> PyResult<Self> {
        self.decorate(match kind {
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

    /// Place a hat over this fragment.
    fn hat(&self) -> PyResult<Self> {
        self.decorate(Accent::Hat)
    }

    /// Place a tilde over this fragment.
    fn tilde(&self) -> PyResult<Self> {
        self.decorate(Accent::Tilde)
    }

    /// Place a short bar over this fragment.
    fn bar(&self) -> PyResult<Self> {
        self.decorate(Accent::Bar)
    }

    /// Mark a vector with a right arrow.
    fn vec(&self) -> PyResult<Self> {
        self.decorate(Accent::Vec)
    }

    /// Place one dot above this fragment.
    fn dot(&self) -> PyResult<Self> {
        self.decorate(Accent::Dot)
    }

    /// Place two dots above this fragment.
    fn ddot(&self) -> PyResult<Self> {
        self.decorate(Accent::DDot)
    }

    /// Apply Feynman slash notation. LaTeX requires the `slashed` package.
    fn slashed(&self) -> PyResult<Self> {
        self.decorate(Accent::Slashed)
    }

    /// Strike through this fragment. LaTeX requires the `cancel` package.
    fn cancel(&self) -> PyResult<Self> {
        self.decorate(Accent::Cancel)
    }

    /// Draw a line over the full width of this fragment.
    fn overline(&self) -> PyResult<Self> {
        self.decorate(Accent::Overline)
    }

    /// Draw a line under the full width of this fragment.
    fn underline(&self) -> PyResult<Self> {
        self.decorate(Accent::Underline)
    }

    /// Insert trusted source for the current mode. Use text() for arbitrary input.
    #[staticmethod]
    fn raw(source: String) -> Self {
        Self::new(PrintFragment::raw(source))
    }

    /// Render the child at this zero-based index using its own notation.
    /// Unselected arguments are hidden. For example, `Print.arg(1)` selects
    /// `b` from `f(a, b, c)` and falls back to ordinary printing for `f(a)`.
    #[staticmethod]
    fn arg(index: usize) -> PyResult<Self> {
        Self::checked(PrintFragment::arg(index))
    }

    /// Render child `index` with a local layout. References inside it select
    /// that child's arguments and may omit metadata. Visible descendants keep
    /// their printers and MathML paths. A missing argument makes the entire
    /// outer template fall back to native notation.
    ///
    /// >>> slot = S("slot")
    /// >>> T = S("tensor", print=Print.text("T").superscript(Print.at(0, Print.arg(1))))
    /// >>> T(slot(4, S("mu"))).format()
    /// 'T^(mu)'
    #[staticmethod]
    fn at(index: usize, layout: PythonPrint) -> PyResult<Self> {
        Self::checked(PrintFragment::at(index, layout.0))
    }

    /// Name integer arguments from 0 to 2**63 - 1 as i, j, …, h, ii, ij,
    /// and so on. Other arguments keep their notation and paging.
    /// Use Print.arg(argument) to keep numeric subscripts.
    #[staticmethod]
    fn index(argument: usize) -> PyResult<Self> {
        Self::checked(PrintFragment::index(argument))
    }

    /// Join all arguments of a call with at least two arguments. Giving
    /// either operand selects a binary layout, defaulting missing left/right
    /// operands to arguments 0/1. Defaults recognize relations, sums and powers. Other symbols
    /// use product precedence. Equal-precedence operands are grouped unless
    /// associativity permits omitting the parentheses on that side.
    ///
    /// >>> concat = S("concat", print=Print.infix("++"))
    /// >>> concat(1, 2, 3).format()
    /// '1++2++3'
    /// >>> plus = S("plus", print=Print.infix("⊕", precedence=Precedence.Sum))
    /// >>> S("dot", print=Print.infix("·"))(plus(1, 2), 3).format()
    /// '(1⊕2)·3'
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

    /// Set the binding strength of this fragment. For an infix operator
    /// this also controls the grouping of its operands.
    fn with_precedence(&self, precedence: PythonPrecedence) -> PyResult<Self> {
        Self::checked(self.0.as_ref().clone().with_precedence(precedence.into()))
    }

    /// Render a fraction using arguments 0 and 1 by default. The numerator
    /// and denominator remain independently pageable in MathML.
    ///
    /// >>> ratio = S("ratio", print=Print.fraction())
    /// >>> ratio(E("x+y"), E("a+b")).format()
    /// '(x+y)/(a+b)'
    #[staticmethod]
    #[pyo3(signature = (numerator=None, denominator=None))]
    fn fraction(numerator: Option<PrintPart>, denominator: Option<PrintPart>) -> PyResult<Self> {
        Self::checked(PrintFragment::fraction(
            numerator.map_or_else(|| PrintFragment::arg(0), PrintFragment::from),
            denominator.map_or_else(|| PrintFragment::arg(1), PrintFragment::from),
        ))
    }

    /// Display a square root by default, or an indexed root with a degree.
    /// Both operands keep their original expression paths in MathML.
    #[staticmethod]
    #[pyo3(signature = (radicand=None, degree=None))]
    fn root(radicand: Option<PrintPart>, degree: Option<PrintPart>) -> PyResult<Self> {
        Self::checked(PrintFragment::root(
            radicand.map_or_else(|| PrintFragment::arg(0), PrintFragment::from),
            degree.map(PrintFragment::from),
        ))
    }

    /// Render all arguments with native separators and pagination.
    #[staticmethod]
    fn arguments() -> Self {
        Self::new(PrintFragment::arguments())
    }

    /// Render a pageable slice of arguments with an exclusive stop. Fixed slots
    /// outside the slice may be displayed separately. The renderer chooses
    /// spacing for "space" and multiplication notation for "product".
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

    /// Display an ordered product of arguments, grouping sums as factors.
    #[staticmethod]
    #[pyo3(signature = (start=0, stop=None))]
    fn factors(start: usize, stop: Option<usize>) -> PyResult<Self> {
        Self::args(start, stop, "product")
    }

    /// Juxtapose a sequence of fragments.
    #[staticmethod]
    fn sequence(parts: Vec<PrintPart>) -> PyResult<Self> {
        Self::checked(PrintFragment::sequence(
            parts.into_iter().map(PrintFragment::from),
        ))
    }

    /// Surround a fragment with literal delimiters.
    #[staticmethod]
    fn fenced(open: String, body: PrintPart, close: String) -> PyResult<Self> {
        Self::checked(PrintFragment::fenced(open, body.into(), close))
    }

    /// Attach ordered tensor indices. Each ^ places an argument above the
    /// baseline and each _ places one below it. By default, each position
    /// uses the corresponding argument, preserving numeric values.
    /// Supply indices to reorder arguments or insert literal labels.
    ///
    /// >>> R = S("curvature", print=Print.tensor("R", "^___"))
    /// >>> R(0, 1, 2, 3).format()
    /// 'R^(0)_(1,2,3)'
    /// >>> g = S("metric", print=Print.tensor("g", "__", indices=[Print.index(0), Print.index(1)]))
    /// >>> g(0, 1).format()
    /// 'g_(i,j)'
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

    /// Attach lower and upper labels in the same column. Use tensor() when
    /// the two indices should occupy separate positions.
    ///
    /// >>> T = S("component", print=Print.text("T").scripts(lower=Print.arg(0), upper="a"))
    /// >>> T(2).format()
    /// 'T_(2)^(a)'
    fn scripts(&self, lower: PrintPart, upper: PrintPart) -> PyResult<Self> {
        Self::checked(self.0.as_ref().clone().scripts(lower, upper))
    }

    /// Attach columns on either side in left-to-right order. Each column is
    /// a (lower, upper) pair. Use None for a missing script.
    ///
    /// >>> carbon = S("carbon", print=Print.text("C").multiscripts(
    /// ...     left=[(Print.arg(0), Print.arg(1))], right=[(None, "+")]))
    /// >>> carbon(6, 14).format()
    /// '_(6)^(14)C^(+)'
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

    /// Attach a subscript.
    fn subscript(&self, script: PrintPart) -> PyResult<Self> {
        Self::checked(self.0.as_ref().clone().subscript(script.into()))
    }

    /// Attach a superscript.
    fn superscript(&self, script: PrintPart) -> PyResult<Self> {
        Self::checked(self.0.as_ref().clone().superscript(script.into()))
    }
}
