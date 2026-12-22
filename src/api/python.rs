//! Python API bindings.
//!
//! All Symbolica community extensions must implement the [SymbolicaCommunityModule] trait.

use std::{
    borrow::Cow,
    cell::RefCell,
    fs::File,
    hash::{Hash, Hasher},
    io::{BufReader, BufWriter},
    ops::{Deref, Neg},
    sync::{
        Arc, LazyLock, Mutex, RwLock,
        atomic::{
            AtomicBool, AtomicU32,
            Ordering::{Acquire, Relaxed, Release},
        },
    },
};

use ahash::{HashMap, HashSet};
use brotli::CompressorWriter;
use numpy::{
    Complex64,
    ndarray::{ArrayD, Axis, CowArray, Ix1, IxDyn},
};
use pyo3::{
    Borrowed, Bound, FromPyObject, IntoPyObject, IntoPyObjectExt, Py, PyAny, PyErr, PyRef,
    PyResult, PyTypeInfo, Python,
    exceptions::{self, PyIndexError},
    intern,
    pybacked::PyBackedStr,
    pyclass::CompareOp,
    pyfunction, pymethods,
    sync::PyOnceLock,
    types::{
        PyAnyMethods, PyBytes, PyBytesMethods, PyCode, PyComplex, PyDict, PyDictMethods, PyInt,
        PyIterator, PyModule, PyNone, PyTuple, PyTupleMethods, PyType, PyTypeMethods,
    },
    wrap_pyfunction,
};
use pyo3::{pyclass, types::PyModuleMethods};

#[cfg(feature = "python_stubgen")]
use pyo3::types::PyList;

#[cfg(feature = "python_stubgen")]
use pyo3_stub_gen::{
    PyStubType, TypeInfo,
    derive::{gen_stub_pyclass, gen_stub_pyclass_enum, gen_stub_pyfunction, gen_stub_pymethods},
    impl_stub_type,
    inventory::submit,
    type_info::{
        MethodInfo, MethodType, ParameterDefault, ParameterInfo, ParameterKind, PyFunctionInfo,
        PyMethodsInfo,
    },
};
#[cfg(not(feature = "python_stubgen"))]
use pyo3_stub_gen_derive::remove_gen_stub;

use rand::{Rng, RngCore};
use self_cell::self_cell;
use smallvec::SmallVec;
use smartstring::{LazyCompact, SmartString};

#[cfg(feature = "python_api")]
use pyo3::pymodule;

use crate::{
    atom::{
        Atom, AtomCore, AtomType, AtomView, DefaultNamespace, EvaluationInfo, Indeterminate,
        ListIterator, Symbol, SymbolAttribute, SymbolBuilder, UserData, UserDataKey,
    },
    coefficient::{Coefficient, CoefficientView, ConvertToRing},
    domains::{
        Ring, RingOps,
        algebraic::{AlgebraicContext, AlgebraicExtension},
        atom::AtomField,
        dual::HyperDual,
        finite_field::{FiniteFieldCore, PrimeIteratorU64, ToFiniteField, Z2, Zp64},
        float::{
            Complex, DoubleFloat, F64, Float, PythonComplexFloat, PythonFloat,
            PythonMultiPrecisionComplex, PythonMultiPrecisionFloat, RealScalar,
            register_python_floats,
        },
        integer::{FromFiniteField, Integer, IntegerRelationError, IntegerRing, Z},
        rational::{Q, Rational, RationalField},
        rational_polynomial::{
            FromNumeratorAndDenominator, RationalPolynomial, RationalPolynomialField,
        },
    },
    error,
    evaluate::{
        ComplexEvaluatorSettings, Dualizer, ExportedInstructions, ExportedSubEvaluator,
        ExpressionEvaluator, FunctionMap, Instruction, OptimizationSettings, Slot,
    },
    graph::{GenerationSettings, Graph, HalfEdge},
    id::{
        Condition, ConditionResult, Evaluate, Match, MatchSettings, MatchStack, Pattern,
        PatternAtomTreeIterator, PatternRestriction, Relation, ReplaceIterator, ReplaceSettings,
        ReplaceWith, Replacement, WildcardRestriction,
    },
    license::{
        InheritedLibraryUnlock, LicenseManager, UnlockClaims, bypass_license_check_internal,
    },
    numerical_integration::{ContinuousGrid, DiscreteGrid, Grid, MonteCarloRng, Probe, Sample},
    parser::{ParseMode, ParseSettings, Token},
    poly::{
        GrevLexOrder, INLINED_EXPONENTS, LexOrder, PolyVariable, factor::Factorize,
        gcd::PolynomialGCD, groebner::GroebnerBasisOptions, polynomial::MultivariatePolynomial,
        series::Series,
    },
    printer::{
        AtomPrinter, ColorMode, PrintContext, PrintFragment, PrintMode, PrintOutput, PrintRole,
        PrintUserData, PrintUserDataKey, PrinterOrder, Render, RenderOptions,
        legacy::{PrintOptions, PrintState},
    },
    solve::{Solution, SolutionCondition, SolveDomain},
    state::{RecycledAtom, State, Workspace},
    streaming::{TermStreamer, TermStreamerConfig},
    tensors::matrix::Matrix,
    transcendental::TranscendentalFunctions,
    transformer::{StatsOptions, Transformer, TransformerError, TransformerState},
    try_parse,
};

#[cfg(feature = "native_code_generation")]
use crate::evaluate::{
    CompileOptions, CompiledComplexEvaluator, CompiledCudaComplexEvaluator,
    CompiledCudaRealEvaluator, CompiledNumber, CompiledRealEvaluator, CompiledSimdComplexEvaluator,
    CompiledSimdRealEvaluator, CudaComplexf64, CudaLoadSettings, CudaRealf64, EvaluatorLoader,
    ExportSettings, InlineASM,
};
#[cfg(symbolica_jit)]
use crate::evaluate::{JITCompilationSettings, JITCompiledEvaluator, JITCompiledNumber};

#[cfg(feature = "python_stubgen")]
static NONE_ARG: fn() -> String = || "None".into();

static DEFAULT_PRINT_OPTIONS: std::sync::LazyLock<RenderOptions> = std::sync::LazyLock::new(|| {
    RenderOptions::new()
        .hide_namespace("python")
        .hide_all_namespaces(true)
        .num_sub_as_subscript(true)
});

static PLAIN_PRINT_OPTIONS: std::sync::LazyLock<RenderOptions> =
    std::sync::LazyLock::new(|| RenderOptions::file().hide_namespace("python"));

static LATEX_PRINT_OPTIONS: std::sync::LazyLock<RenderOptions> = std::sync::LazyLock::new(|| {
    RenderOptions::latex()
        .hide_namespace("python")
        .hide_all_namespaces(true)
});

mod array;
mod atom;
mod citation;
mod condition;
mod display;
use display::PythonDisplay;
mod evaluator;
mod expression;
#[cfg_attr(
    not(any(feature = "python_export", test)),
    expect(dead_code, reason = "extension providers use the exported Rust API")
)]
mod extensions;
mod graph;
mod integer;
#[cfg(feature = "python_stubgen")]
pub use integer::stub_info;
mod integration;
mod matrix;
mod polynomial;
mod print;
mod reconstruction;
mod series;
mod symbolic_integration;

use array::EvaluationInput;
pub use atom::*;
pub use citation::Citation;
#[cfg(feature = "python_export")]
pub use display::{
    MathMLMarker, MathMLPage, MathMLPageRequest, MathMLPageSource, MathMLViewer, mathml_viewer,
};
pub use evaluator::*;
pub use expression::*;
pub use extensions::*;
pub use graph::*;
pub use integer::*;
pub use integration::*;
pub use matrix::*;
pub use polynomial::*;
pub use print::{PythonAssociativity, PythonPrecedence, PythonPrint, PythonPrintContext};
pub use series::*;
pub use symbolic_integration::*;

/// Trait for registering Python submodules for Symbolica, which enables
/// multiple crates to use the same Symbolica kernel.
///
/// You must create a global variable called `CommunityModule`:
/// ```rust
/// pub struct CommunityModule;
///
/// impl SymbolicaCommunityModule for CommunityModule {
///     fn get_name() -> String {
///         "NAME".to_string()
///     }
///
///     fn register_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
///         // add your functions and classes
///         Ok(())
///     }
/// }
/// ```
///
/// And you must set the modules of your functions and classes to
/// `symbolica.community.NAME`, .i.e,
/// ```
/// #[pyclass(module = "symbolica.community.NAME")]
/// struct MyPythonStruct {}
/// ```
#[cfg(feature = "python_export")]
pub trait SymbolicaCommunityModule {
    /// The name of the submodule. Must be used in all defined Python structures, as such:
    /// ```
    /// #[pyclass(module = "symbolica.community.NAME")]
    /// struct MyPythonStruct {}
    /// ```
    fn get_name() -> String;

    /// Register all classes, functions and methods in the submodule `m`.
    /// This function must not register any Symbolica symbols. All initialization
    /// should be performed in the [SymbolicaCommunityModule::initialize] function.
    fn register_module(m: &Bound<'_, PyModule>) -> PyResult<()>;

    /// Initialize the community module. Called when the submodule is imported.
    fn initialize(_py: Python) -> PyResult<()> {
        Ok(())
    }

    /// Get the citations to scientific literature used by this community
    /// package.
    fn get_citations() -> Vec<Citation> {
        vec![]
    }
}

/// Specifies the print mode.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass_enum)]
#[pyclass(
    from_py_object,
    name = "ParseMode",
    eq,
    eq_int,
    module = "symbolica.core"
)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum PythonParseMode {
    /// parse using Symbolica notation.
    Symbolica,
    /// Parse using Mathematica notation.
    Mathematica,
}

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[pymethods]
impl PythonParseMode {
    fn __hash__(&self) -> usize {
        // Match the integer hash because this enum supports integer equality.
        *self as usize
    }
}

/// A domain supported by the exact equation solver.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass_enum)]
#[pyclass(
    from_py_object,
    name = "SolveDomain",
    eq,
    eq_int,
    module = "symbolica.core"
)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum PythonSolveDomain {
    Integers,
    Rationals,
    Reals,
    Complexes,
}

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[pymethods]
impl PythonSolveDomain {
    fn __hash__(&self) -> usize {
        // Match the integer hash because this enum supports integer equality.
        *self as usize
    }
}

impl From<PythonSolveDomain> for crate::solve::SolveDomain {
    fn from(domain: PythonSolveDomain) -> Self {
        match domain {
            PythonSolveDomain::Integers => Self::Integers,
            PythonSolveDomain::Rationals => Self::Rationals,
            PythonSolveDomain::Reals => Self::Reals,
            PythonSolveDomain::Complexes => Self::Complexes,
        }
    }
}

impl From<SolveDomain> for PythonSolveDomain {
    fn from(domain: SolveDomain) -> Self {
        match domain {
            SolveDomain::Integers => Self::Integers,
            SolveDomain::Rationals => Self::Rationals,
            SolveDomain::Reals => Self::Reals,
            SolveDomain::Complexes => Self::Complexes,
        }
    }
}

mod solution;
pub use solution::*;

impl From<PythonParseMode> for ParseMode {
    fn from(mode: PythonParseMode) -> Self {
        match mode {
            PythonParseMode::Symbolica => ParseMode::Symbolica,
            PythonParseMode::Mathematica => ParseMode::Mathematica,
        }
    }
}

/// Specifies the print mode.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass_enum)]
#[pyclass(
    from_py_object,
    name = "PrintMode",
    eq,
    eq_int,
    module = "symbolica.core"
)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum PythonPrintMode {
    /// Print using Symbolica notation.
    Symbolica,
    /// Print using LaTeX notation.
    Latex,
    /// Print using Mathematica notation.
    Mathematica,
    /// Print using Sympy notation.
    Sympy,
    /// Print using Typst notation.
    Typst,
    /// Print a native MathML fragment.
    MathML,
}

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[pymethods]
impl PythonPrintMode {
    fn __hash__(&self) -> usize {
        // Match the integer hash because PrintMode supports integer equality.
        *self as usize
    }
}

impl From<PrintMode> for PythonPrintMode {
    fn from(mode: PrintMode) -> Self {
        match mode {
            PrintMode::Symbolica => PythonPrintMode::Symbolica,
            PrintMode::Latex => PythonPrintMode::Latex,
            PrintMode::Mathematica => PythonPrintMode::Mathematica,
            PrintMode::Sympy => PythonPrintMode::Sympy,
            PrintMode::Typst => PythonPrintMode::Typst,
            PrintMode::MathML => PythonPrintMode::MathML,
            _ => {
                error!("Unsupported PrintMode: {:?}", mode);
                PythonPrintMode::Symbolica
            }
        }
    }
}

impl From<PythonPrintMode> for PrintMode {
    fn from(mode: PythonPrintMode) -> Self {
        match mode {
            PythonPrintMode::Symbolica => PrintMode::Symbolica,
            PythonPrintMode::Latex => PrintMode::Latex,
            PythonPrintMode::Mathematica => PrintMode::Mathematica,
            PythonPrintMode::Sympy => PrintMode::Sympy,
            PythonPrintMode::Typst => PrintMode::Typst,
            PythonPrintMode::MathML => PrintMode::MathML,
        }
    }
}

/// A representation produced by [`PythonFormattedOutput::lazy`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FormattedOutputBackend {
    Text,
    Html,
    Latex,
}

impl FormattedOutputBackend {
    fn index(self) -> usize {
        match self {
            Self::Text => 0,
            Self::Html => 1,
            Self::Latex => 2,
        }
    }
}

type FormattedOutputRenderer =
    dyn Fn(Python<'_>, FormattedOutputBackend) -> PyResult<Option<String>> + Send + Sync;

struct NotebookOutput {
    create: Box<dyn Fn(Python<'_>) -> PyResult<Py<PyAny>> + Send + Sync>,
    value: PyOnceLock<Py<PyAny>>,
}

enum FormattedOutputContent {
    Ready([Option<String>; 3]),
    Lazy {
        renderer: Box<FormattedOutputRenderer>,
        outputs: [PyOnceLock<Option<String>>; 3],
    },
}

thread_local! {
    // PyOnceLock handles concurrent requests, but recursive initialization would
    // deadlock. Track active callbacks without holding a borrow across user code.
    static FORMATTED_OUTPUT_RENDERING: RefCell<Vec<(usize, FormattedOutputBackend)>> =
        const { RefCell::new(Vec::new()) };
}

struct FormattedOutputRenderGuard;

impl Drop for FormattedOutputRenderGuard {
    fn drop(&mut self) {
        FORMATTED_OUTPUT_RENDERING.with(|active| {
            active.borrow_mut().pop();
        });
    }
}

/// A formatted string with rich notebook display representations.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(
    name = "FormattedOutput",
    skip_from_py_object,
    module = "symbolica.core"
)]
#[derive(Clone)]
pub struct PythonFormattedOutput {
    content: Arc<FormattedOutputContent>,
    notebook: Option<Arc<NotebookOutput>>,
}

impl PythonFormattedOutput {
    /// Defer formatting until a representation is requested.
    ///
    /// The renderer runs attached to Python and must return text for `Text`;
    /// `Html` and `Latex` may return `None` when unsupported. Successful results,
    /// including `None`, are cached independently and shared by clones. Errors
    /// propagate to the caller and may be retried on the next request.
    /// Recursively requesting a backend currently rendering on the same thread
    /// raises `RuntimeError` instead of blocking.
    pub fn lazy(
        renderer: impl Fn(Python<'_>, FormattedOutputBackend) -> PyResult<Option<String>>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        Self {
            notebook: None,
            content: Arc::new(FormattedOutputContent::Lazy {
                renderer: Box::new(renderer),
                outputs: std::array::from_fn(|_| PyOnceLock::new()),
            }),
        }
    }

    /// Attach an optional live notebook representation, without eagerly rendering it.
    pub fn with_notebook(
        mut self,
        create: impl Fn(Python<'_>) -> PyResult<Py<PyAny>> + Send + Sync + 'static,
    ) -> Self {
        self.notebook = Some(Arc::new(NotebookOutput {
            create: Box::new(create),
            value: PyOnceLock::new(),
        }));
        self
    }

    fn notebook_value(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.notebook
            .as_ref()
            .map(|provider| {
                provider
                    .value
                    .get_or_try_init(py, || (provider.create)(py))
                    .map(|value| value.clone_ref(py))
            })
            .transpose()
    }

    /// Obtain one representation, rendering and caching it if necessary.
    pub fn render(
        &self,
        py: Python<'_>,
        backend: FormattedOutputBackend,
    ) -> PyResult<Option<String>> {
        match self.content.as_ref() {
            FormattedOutputContent::Ready(outputs) => Ok(outputs[backend.index()].clone()),
            FormattedOutputContent::Lazy { renderer, outputs } => {
                let output = &outputs[backend.index()];
                if let Some(value) = output.get(py) {
                    return Ok(value.clone());
                }
                let key = (Arc::as_ptr(&self.content) as usize, backend);
                if FORMATTED_OUTPUT_RENDERING.with(|active| active.borrow().contains(&key)) {
                    return Err(exceptions::PyRuntimeError::new_err(format!(
                        "recursive {backend:?} rendering of FormattedOutput"
                    )));
                }
                output
                    .get_or_try_init(py, || {
                        FORMATTED_OUTPUT_RENDERING.with(|active| active.borrow_mut().push(key));
                        let _guard = FormattedOutputRenderGuard;
                        let value = renderer(py, backend)?;
                        if backend == FormattedOutputBackend::Text && value.is_none() {
                            return Err(exceptions::PyRuntimeError::new_err(
                                "FormattedOutput renderer must provide plain text",
                            ));
                        }
                        Ok(value)
                    })
                    .cloned()
            }
        }
    }
}

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonFormattedOutput {
    /// Create a formatted output object.
    #[new]
    #[pyo3(signature = (text, html = None, latex = None))]
    pub fn new(text: String, html: Option<String>, latex: Option<String>) -> Self {
        Self {
            notebook: None,
            content: Arc::new(FormattedOutputContent::Ready([Some(text), html, latex])),
        }
    }

    /// Convert the formatted output into plain text.
    pub fn __str__(&self, py: Python<'_>) -> PyResult<String> {
        self.format_plain(py)
    }

    /// Convert the formatted output into plain text.
    pub fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        self.format_plain(py)
    }

    /// Convert the formatted output into plain text.
    pub fn format_plain(&self, py: Python<'_>) -> PyResult<String> {
        // Both constructors and lazy rendering enforce the mandatory text backend.
        Ok(self.render(py, FormattedOutputBackend::Text)?.unwrap())
    }

    /// Return the underlying MathML viewer, when provided by this output.
    /// This does not import notebook or widget packages. Retain the viewer to
    /// serve bounded pages, and close it when its display is removed.
    #[gen_stub(override_return_type(type_repr = "MathMLViewer | None"))]
    pub fn mathml_viewer(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        Ok(self
            .notebook_value(py)?
            .filter(|value| display::is_mathml_viewer(value.bind(py))))
    }

    /// Supply a live display to marimo, or the existing static representation.
    pub fn _display_(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if let Some(value) = self.notebook_value(py)? {
            return Ok(value.call_method0(py, "_display_")?);
        }
        let html = match self.render(py, FormattedOutputBackend::Html)? {
            Some(html) => html,
            None => crate::printer::AnsiHtmlFormatter::escape_html(&self.format_plain(py)?),
        };
        Ok(py
            .import("marimo")?
            .getattr("Html")?
            .call1((html,))?
            .unbind())
    }

    /// Supply a live Jupyter representation when the producer supports it.
    #[pyo3(signature = (include=None, exclude=None))]
    pub fn _repr_mimebundle_(
        &self,
        py: Python<'_>,
        include: Option<Vec<String>>,
        exclude: Option<Vec<String>>,
    ) -> PyResult<Py<PyAny>> {
        if let Some(value) = self.notebook_value(py)? {
            let kwargs = PyDict::new(py);
            kwargs.set_item("include", include)?;
            kwargs.set_item("exclude", exclude)?;
            let bundle = value.call_method(py, "_repr_mimebundle_", (), Some(&kwargs))?;
            if let Ok(data) = bundle.bind(py).cast::<PyDict>()
                && data.contains("text/plain")?
            {
                data.set_item("text/plain", self.format_plain(py)?)?;
            }
            return Ok(bundle);
        }
        let bundle = PyDict::new(py);
        for (mime, backend) in [
            ("text/plain", FormattedOutputBackend::Text),
            ("text/html", FormattedOutputBackend::Html),
            ("text/latex", FormattedOutputBackend::Latex),
        ] {
            if include.as_ref().is_none_or(|v| v.iter().any(|s| s == mime))
                && !exclude
                    .as_ref()
                    .is_some_and(|v| v.iter().any(|s| s == mime))
            {
                if let Some(value) = self.render(py, backend)? {
                    bundle.set_item(mime, value)?;
                }
            }
        }
        Ok(bundle.into_any().unbind())
    }

    /// Convert the formatted output into an HTML representation.
    pub fn _repr_html_(&self, py: Python<'_>) -> PyResult<Option<String>> {
        self.render(py, FormattedOutputBackend::Html)
    }

    /// Convert the formatted output into a LaTeX representation.
    pub fn _repr_latex_(&self, py: Python<'_>) -> PyResult<Option<String>> {
        self.render(py, FormattedOutputBackend::Latex)
    }

    /// Convert the formatted output into a pretty string representation.
    pub fn _repr_pretty_(&self, pretty: &Bound<'_, PyAny>, cycle: bool) -> PyResult<()> {
        let text = if cycle {
            "...".into()
        } else {
            self.format_plain(pretty.py())?
        };
        pretty.call_method1("text", (text,))?;
        Ok(())
    }
}

/// Create a Symbolica Python module.
pub fn create_symbolica_module<'a, 'b>(
    m: &'b Bound<'a, PyModule>,
) -> PyResult<&'b Bound<'a, PyModule>> {
    // Registering the Python API initializes some built-in Symbolica objects. Defer the first real
    // license check until user code invokes an operation, so a library can register its unlock
    // after the extension has been imported.
    let _license_guard = bypass_license_check_internal();

    register_python_floats(m)?;
    m.add_class::<Citation>()?;
    m.add_class::<PythonFormattedOutput>()?;
    display::register(m)?;
    m.add_class::<PythonSymbol>()?;
    m.add_class::<PythonExpression>()?;
    // Pickle resolves Expression through the module that actually exposes it,
    // including hosts that embed the API under their own module name.
    m.py()
        .get_type::<PythonExpression>()
        .setattr("__module__", m.name()?)?;
    m.add_class::<PythonIntegrationStep>()?;
    m.add_class::<PythonHeldExpression>()?;
    m.add_class::<PythonTransformer>()?;
    m.add_class::<PythonRootLocation>()?;
    m.add_class::<PythonIsolatedRoot>()?;
    m.add_class::<PythonPolynomial>()?;
    m.add_class::<PythonFiniteFieldPolynomial>()?;
    m.add_class::<PythonNumberFieldPolynomial>()?;
    m.add_class::<PythonRationalPolynomial>()?;
    m.add_class::<PythonFactorizedRationalPolynomial>()?;
    m.add_class::<PythonFiniteFieldRationalPolynomial>()?;
    m.add_class::<PythonMatrix>()?;
    m.add_class::<PythonNumericalIntegrator>()?;
    m.add_class::<PythonSample>()?;
    m.add_class::<PythonProbe>()?;
    m.add_class::<PythonAtomType>()?;
    m.add_class::<PythonAtomTree>()?;
    m.add_class::<PythonSymbolAttribute>()?;
    m.add_class::<PythonParseMode>()?;
    m.add_class::<PythonSolveDomain>()?;
    m.add_class::<PythonSolutionCondition>()?;
    m.add_class::<PythonSolution>()?;
    m.add_class::<PythonSolutionSet>()?;
    m.add(
        "SolveError",
        m.py().get_type::<solution::errors::SolveError>(),
    )?;
    m.add(
        "UnsupportedProblem",
        m.py().get_type::<solution::errors::UnsupportedProblem>(),
    )?;
    m.add(
        "IncompleteCoverage",
        m.py().get_type::<solution::errors::IncompleteCoverage>(),
    )?;
    m.add(
        "ReconstructionError",
        reconstruction::errors::reconstruction_error_type(m.py())?,
    )?;
    m.add(
        "UnusablePrime",
        m.py().get_type::<reconstruction::errors::UnusablePrime>(),
    )?;
    m.add_class::<PythonPrintMode>()?;
    m.add_class::<PythonPrecedence>()?;
    m.add_class::<PythonAssociativity>()?;
    m.add_class::<PythonPrint>()?;
    m.add_class::<PythonPrintContext>()?;
    m.add_class::<PythonCondition>()?;
    m.add_class::<PythonReplacement>()?;
    m.add_class::<PythonFunctionDefinition>()?;
    m.add_class::<PythonEvaluatorInstructions>()?;
    m.add_class::<PythonEvaluatorConstantFunction>()?;
    m.add_class::<PythonEvaluatorFunction>()?;
    m.add_class::<PythonExpressionEvaluator>()?;
    #[cfg(feature = "native_code_generation")]
    {
        m.add_class::<PythonCompiledRealExpressionEvaluator>()?;
        m.add_class::<PythonCompiledComplexExpressionEvaluator>()?;
        m.add_class::<PythonCompiledSimdRealExpressionEvaluator>()?;
        m.add_class::<PythonCompiledSimdComplexExpressionEvaluator>()?;
        m.add_class::<PythonCompiledCudaRealExpressionEvaluator>()?;
        m.add_class::<PythonCompiledCudaComplexExpressionEvaluator>()?;
    }
    m.add_class::<PythonRandomNumberGenerator>()?;
    m.add_class::<PythonPatternRestriction>()?;
    m.add_class::<PythonTermStreamer>()?;
    m.add_class::<PythonSeries>()?;
    m.add_class::<PythonHalfEdge>()?;
    m.add_class::<PythonGraph>()?;
    m.add_class::<PythonInteger>()?;

    m.add("Integers", PythonSolveDomain::Integers)?;
    m.add("Rationals", PythonSolveDomain::Rationals)?;
    m.add("Reals", PythonSolveDomain::Reals)?;
    m.add("Complexes", PythonSolveDomain::Complexes)?;

    m.add_function(wrap_pyfunction!(symbol_shorthand, m)?)?;
    m.add_function(wrap_pyfunction!(number_shorthand, m)?)?;
    m.add_function(wrap_pyfunction!(expression_shorthand, m)?)?;
    m.add_function(wrap_pyfunction!(transformer_shorthand, m)?)?;
    m.add_function(wrap_pyfunction!(poly_shorthand, m)?)?;

    m.add_function(wrap_pyfunction!(get_version, m)?)?;
    m.add_function(wrap_pyfunction!(is_licensed, m)?)?;
    m.add_function(wrap_pyfunction!(set_license_key, m)?)?;
    m.add_function(wrap_pyfunction!(request_hobbyist_license, m)?)?;
    m.add_function(wrap_pyfunction!(request_trial_license, m)?)?;
    m.add_function(wrap_pyfunction!(request_sublicense, m)?)?;
    m.add_function(wrap_pyfunction!(get_license_key, m)?)?;
    m.add_function(wrap_pyfunction!(use_custom_logger, m)?)?;
    m.add_function(wrap_pyfunction!(get_namespace, m)?)?;
    m.add_function(wrap_pyfunction!(set_namespace, m)?)?;
    m.add_function(wrap_pyfunction!(set_library_key, m)?)?;

    m.add("__version__", env!("CARGO_PKG_VERSION"))?;

    Ok(m)
}

fn custom_settings<'py>(py: Python<'py>, options: &RenderOptions) -> PyResult<Bound<'py, PyDict>> {
    let settings = PyDict::new(py);
    for (name, value) in &options.custom_print_mode {
        settings.set_item(name, PythonBorrowedPrintUserData(value))?;
    }
    Ok(settings)
}

fn print_options_to_dict<'py>(
    options: &RenderOptions,
    state: &PrintState,
    py: Python<'py>,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("mode", PythonPrintMode::from(options.mode))?;
    dict.set_item("max_line_length", options.layout.max_line_length)?;
    dict.set_item("indentation", options.layout.indentation)?;
    dict.set_item("fill_indented_lines", options.layout.fill_indented_lines)?;
    dict.set_item("terms_on_new_line", options.layout.terms_on_new_line)?;
    dict.set_item("color_top_level_sum", options.style.color_top_level_sum)?;
    dict.set_item("color_builtin_symbols", options.style.color_builtin_symbols)?;
    dict.set_item("bracket_level_colors", options.style.bracket_level_colors)?;
    dict.set_item("print_ring", options.print_ring)?;
    dict.set_item(
        "symmetric_representation_for_finite_field",
        options.numbers.symmetric_finite_field,
    )?;
    dict.set_item(
        "explicit_rational_polynomial",
        options.explicit_rational_polynomial,
    )?;
    dict.set_item(
        "number_thousands_separator",
        options.numbers.thousands_separator,
    )?;
    dict.set_item(
        "multiplication_operator",
        options.style.multiplication_operator,
    )?;
    dict.set_item(
        "double_star_for_exponentiation",
        options.style.double_star_for_exponentiation,
    )?;
    dict.set_item("function_brackets", options.style.function_brackets)?;
    dict.set_item(
        "num_exp_as_superscript",
        options.style.num_exp_as_superscript,
    )?;
    dict.set_item("num_sub_as_subscript", options.style.num_sub_as_subscript)?;
    dict.set_item(
        "printer_order",
        match options.printer_order {
            PrinterOrder::ScopedFirst => "scoped_first",
            PrinterOrder::RegisteredFirst => "registered_first",
        },
    )?;
    dict.set_item("precision", options.numbers.precision)?;
    dict.set_item("pretty_matrix", options.layout.pretty_matrix)?;
    dict.set_item(
        "hide_namespace",
        options.namespaces.hide_namespace.as_deref(),
    )?;
    dict.set_item(
        "hide_all_namespaces",
        options.namespaces.hide_all_namespaces,
    )?;
    dict.set_item("color_namespace", options.namespaces.color_namespace)?;
    dict.set_item("max_terms", options.layout.max_terms)?;
    dict.set_item("custom_print_mode", custom_settings(py, options)?)?;

    dict.set_item("level", state.level)?;
    dict.set_item("bracket_level", state.bracket_level)?;
    dict.set_item("indentation_level", state.indentation_level)?;
    for (name, value) in [
        ("in_sum", state.in_sum),
        ("in_product", state.in_product),
        ("suppress_one", state.suppress_one),
        ("in_exp", state.in_exp),
        ("in_exp_base", state.in_exp_base),
        ("top_level_add_child", state.top_level_add_child),
        ("superscript", state.superscript),
    ] {
        dict.set_item(name, value)?;
    }

    Ok(dict)
}

/// Represents user-defined data that can be used as a key in [PythonPrintUserData].
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct PythonPrintUserDataKey(pub PrintUserDataKey);

impl<'py> FromPyObject<'_, 'py> for PythonPrintUserDataKey {
    type Error = PyErr;

    fn extract(ob: Borrowed<'_, 'py, pyo3::PyAny>) -> PyResult<Self> {
        if let Ok(num) = ob.extract::<i64>() {
            Ok(PythonPrintUserDataKey(PrintUserDataKey::Integer(num)))
        } else if let Ok(s) = ob.extract::<PyBackedStr>() {
            Ok(PythonPrintUserDataKey(PrintUserDataKey::String(
                s.to_string(),
            )))
        } else {
            Err(exceptions::PyTypeError::new_err(
                "Cannot convert to PrintUserDataKey",
            ))
        }
    }
}

/// Represents user-defined data that can be attached to [PrintOptions] in Python.
#[derive(Clone)]
pub struct PythonPrintUserData(pub PrintUserData);

#[cfg(feature = "python_stubgen")]
impl_stub_type!(PythonPrintUserData = i64 | PyBackedStr | PyDict | PyList);

impl<'py> FromPyObject<'_, 'py> for PythonPrintUserData {
    type Error = PyErr;

    fn extract(ob: Borrowed<'_, 'py, pyo3::PyAny>) -> PyResult<Self> {
        if let Ok(num) = ob.extract::<i64>() {
            Ok(PythonPrintUserData(PrintUserData::Integer(num)))
        } else if let Ok(s) = ob.extract::<PyBackedStr>() {
            Ok(PythonPrintUserData(PrintUserData::String(s.to_string())))
        } else if let Ok(list) = ob.extract::<Vec<PythonPrintUserData>>() {
            Ok(PythonPrintUserData(PrintUserData::List(
                list.into_iter().map(|x| x.0).collect(),
            )))
        } else if let Ok(map) = ob.extract::<HashMap<PythonPrintUserDataKey, PythonPrintUserData>>()
        {
            Ok(PythonPrintUserData(PrintUserData::Map(
                map.into_iter().map(|(k, v)| (k.0, v.0)).collect(),
            )))
        } else {
            Err(exceptions::PyTypeError::new_err(
                "Cannot convert to PrintUserData",
            ))
        }
    }
}

pub(super) struct PythonBorrowedPrintUserData<'a>(pub(super) &'a PrintUserData);

impl<'a, 'py> IntoPyObject<'py> for PythonBorrowedPrintUserData<'a> {
    type Target = PyAny;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        match self.0 {
            PrintUserData::Integer(i) => i.into_bound_py_any(py),
            PrintUserData::String(s) => s.into_bound_py_any(py),
            PrintUserData::List(l) => {
                let pl: Vec<PythonBorrowedPrintUserData> =
                    l.iter().map(PythonBorrowedPrintUserData).collect();
                pl.into_bound_py_any(py)
            }
            PrintUserData::Map(m) => {
                let dict = PyDict::new(py);
                for (key, value) in m {
                    match key {
                        PrintUserDataKey::Integer(i) => {
                            dict.set_item(i, PythonBorrowedPrintUserData(value))?
                        }
                        PrintUserDataKey::String(s) => {
                            dict.set_item(s, PythonBorrowedPrintUserData(value))?
                        }
                    }
                }
                dict.into_bound_py_any(py)
            }
        }
    }
}

/// Set the Symbolica namespace for the calling module.
/// All subsequently created symbols in the calling module will be defined within this namespace.
///
/// This function sets the `SYMBOLICA_NAMESPACE` variable in the global scope of the calling module.
///
/// Parameters
/// ----------
/// namespace: str
///     The namespace to set for subsequently created symbols.
#[cfg_attr(
    feature = "python_stubgen",
    gen_stub_pyfunction(module = "symbolica.core")
)]
#[pyfunction]
pub fn set_namespace(py: Python, namespace: String) -> PyResult<()> {
    let ptr = unsafe { pyo3::ffi::PyEval_GetGlobals() };

    if ptr.is_null() {
        return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
            "No active Python frame found to inject globals into.",
        ));
    }

    let globals = unsafe { Bound::from_borrowed_ptr(py, ptr) };

    globals.set_item("SYMBOLICA_NAMESPACE", namespace)?;

    Ok(())
}

static INTERNED_STRINGS: std::sync::LazyLock<Mutex<HashSet<&'static str>>> =
    std::sync::LazyLock::new(|| Mutex::new(HashSet::default()));

fn intern_string(string: &str) -> &'static str {
    let mut ns = INTERNED_STRINGS.lock().unwrap();
    if let Some(s) = ns.get::<str>(&string) {
        s
    } else {
        let b = Box::leak(string.to_string().into_boxed_str()) as &'static str;
        ns.insert(b);
        b
    }
}

/// Get the Symbolica namespace for the calling module.
#[cfg_attr(
    feature = "python_stubgen",
    gen_stub_pyfunction(module = "symbolica.core")
)]
#[pyfunction]
pub fn get_namespace(py: Python) -> PyResult<&'static str> {
    let ptr = unsafe { pyo3::ffi::PyEval_GetGlobals() };

    if ptr.is_null() {
        return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
            "No active Python frame found",
        ));
    }

    let globals = unsafe { Bound::from_borrowed_ptr(py, ptr) };
    Ok(
        match globals.cast::<PyDict>()?.get_item("SYMBOLICA_NAMESPACE") {
            Ok(Some(val)) => intern_string(&val.extract::<PyBackedStr>()?),
            Err(_) => "python",
            Ok(None) => "python",
        },
    )
}

struct RegisteredLibraryUnlock {
    claims: UnlockClaims,
    module_globals: Vec<Py<PyDict>>,
    checked_pid: AtomicU32,
    enabled: RwLock<Arc<AtomicBool>>,
}

impl RegisteredLibraryUnlock {
    fn with_active_license<T>(
        &self,
        resolve: impl FnOnce(&Arc<AtomicBool>) -> T,
    ) -> PyResult<Option<T>> {
        let pid = std::process::id();
        if self.checked_pid.load(Acquire) != pid {
            let enabled = crate::license::start_license_check(&self.claims)
                .map_err(exceptions::PyPermissionError::new_err)?;
            *self.enabled.write().unwrap() = enabled;
            self.checked_pid.store(pid, Release);
        }
        let enabled = self.enabled.read().unwrap();
        Ok(enabled.load(Relaxed).then(|| resolve(&enabled)))
    }
}

static REGISTERED_LIBRARY_UNLOCKS: LazyLock<RwLock<Vec<RegisteredLibraryUnlock>>> =
    LazyLock::new(|| RwLock::new(Vec::new()));

fn is_loaded_module_globals(
    py: Python,
    module_name: &str,
    globals: &Bound<'_, PyDict>,
) -> PyResult<bool> {
    let modules = PyModule::import(py, "sys")?
        .getattr("modules")?
        .cast_into::<PyDict>()?;
    let Some(module) = modules.get_item(module_name)? else {
        return Ok(false);
    };
    Ok(module.getattr("__dict__")?.is(globals))
}

fn register_library_unlock_module(
    claims: UnlockClaims,
    globals: &Bound<'_, PyDict>,
    enabled: Arc<AtomicBool>,
) -> PyResult<()> {
    let mut packages = REGISTERED_LIBRARY_UNLOCKS.write().unwrap();
    if let Some(registered) = packages
        .iter_mut()
        .find(|registered| registered.claims.package == claims.package)
    {
        if registered.claims != claims {
            return Err(exceptions::PyPermissionError::new_err(format!(
                "Conflicting Symbolica library unlock token registered for package '{}'",
                claims.package
            )));
        }
        if !registered
            .module_globals
            .iter()
            .any(|registered_globals| registered_globals.as_ptr() == globals.as_ptr())
        {
            registered.module_globals.push(globals.clone().unbind());
        }
    } else {
        packages.push(RegisteredLibraryUnlock {
            claims,
            module_globals: vec![globals.clone().unbind()],
            checked_pid: AtomicU32::new(std::process::id()),
            enabled: RwLock::new(enabled),
        });
    }
    Ok(())
}

fn registered_module_license<T>(
    py: Python,
    globals: &Bound<'_, PyDict>,
    resolve: impl FnOnce(&Arc<AtomicBool>) -> T,
) -> PyResult<Option<T>> {
    {
        let packages = REGISTERED_LIBRARY_UNLOCKS.read().unwrap();
        if let Some(registered) = packages.iter().find(|registered| {
            registered
                .module_globals
                .iter()
                .any(|registered_globals| registered_globals.as_ptr() == globals.as_ptr())
        }) {
            return registered.with_active_license(resolve);
        }
    }

    let Some(module_name) = globals.get_item(intern!(py, "__name__"))? else {
        return Ok(None);
    };
    let module_name = module_name.extract::<PyBackedStr>()?;
    let module_name_str: &str = &module_name;
    let matching_package = {
        let packages = REGISTERED_LIBRARY_UNLOCKS.read().unwrap();
        packages.iter().position(|registered| {
            module_name_str == registered.claims.package
                || module_name_str
                    .strip_prefix(&registered.claims.package)
                    .is_some_and(|suffix| suffix.starts_with('.'))
        })
    };
    let Some(matching_package) = matching_package else {
        return Ok(None);
    };

    // Do not trust a frame's mutable `__name__` alone. Require its globals to be the dictionary of
    // the correspondingly named loaded module before caching the pointer-identity fast path.
    if !is_loaded_module_globals(py, module_name_str, globals)? {
        return Ok(None);
    }

    let mut packages = REGISTERED_LIBRARY_UNLOCKS.write().unwrap();
    let Some(registered) = packages.get_mut(matching_package) else {
        return Ok(None);
    };
    let license = registered.with_active_license(resolve)?;
    if !registered
        .module_globals
        .iter()
        .any(|registered_globals| registered_globals.as_ptr() == globals.as_ptr())
    {
        registered.module_globals.push(globals.clone().unbind());
    }
    Ok(license)
}

#[cfg(test)]
fn is_registered_module_globals(py: Python, globals: &Bound<'_, PyDict>) -> PyResult<bool> {
    Ok(registered_module_license(py, globals, |_| ())?.is_some())
}

fn library_unlock_frame_attached<T>(
    py: Python,
    resolve: impl Fn(&Arc<AtomicBool>) -> T,
) -> PyResult<Option<T>> {
    let frame = unsafe { pyo3::ffi::PyEval_GetFrame() };
    if frame.is_null() {
        return Ok(None);
    }

    let mut frame = unsafe {
        Bound::<PyAny>::from_borrowed_ptr(py, frame.cast())
            .clone()
            .unbind()
    };
    loop {
        let frame_bound = frame.bind(py);
        let globals = frame_bound
            .getattr(intern!(py, "f_globals"))?
            .cast_into::<PyDict>()?;
        if let Some(license) = registered_module_license(py, &globals, &resolve)? {
            return Ok(Some(license));
        }

        let back = frame_bound.getattr(intern!(py, "f_back"))?;
        if back.is_none() {
            return Ok(None);
        }
        frame = back.unbind();
    }
}

fn with_library_unlock_frame<T>(resolve: impl Fn(&Arc<AtomicBool>) -> T) -> Option<T> {
    if REGISTERED_LIBRARY_UNLOCKS.read().unwrap().is_empty() {
        return None;
    }
    // A thread without a Python thread state has no current Python frames. Do not
    // acquire the GIL here: its Python caller may hold it while waiting for this worker.
    // SAFETY: this query does not require holding the GIL or attaching the thread.
    if unsafe { pyo3::ffi::PyGILState_GetThisThreadState() }.is_null() {
        return None;
    }
    Python::try_attach(|py| library_unlock_frame_attached(py, resolve).ok().flatten()).flatten()
}

/// Return whether the current Python call stack contains a library unlock frame.
pub(crate) fn has_library_unlock_frame() -> bool {
    with_library_unlock_frame(|_| ()).is_some()
}

/// Capture the live license backing an authorized frame on the current Python call stack.
pub(crate) fn library_unlock_frame_license() -> Option<Arc<AtomicBool>> {
    with_library_unlock_frame(Arc::clone)
}

/// Run `f` detached from the Python interpreter, so that other Python threads can
/// run, while keeping the library unlock of the calling Python frames.
///
/// The unlock is captured before detaching. Otherwise every license check in `f`
/// would attach again to walk the Python frames. Python callbacks that `f` reaches
/// attach again by themselves.
pub(crate) fn detach<T: Send>(py: Python<'_>, f: impl Send + FnOnce() -> T) -> T {
    let unlock = InheritedLibraryUnlock::capture();
    py.detach(move || {
        let _unlock = unlock.activate();
        f()
    })
}

/// Return whether the interpreter runs with a GIL: always on a default build, and on a
/// free-threaded build that enabled it.
pub(crate) fn gil_enabled(py: Python<'_>) -> bool {
    // A free-threaded build can enable the GIL later on, but never disables it again.
    static ENABLED: AtomicBool = AtomicBool::new(false);
    if ENABLED.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    let enabled = py
        .import("sys")
        .and_then(|sys| match sys.getattr("_is_gil_enabled") {
            Ok(is_enabled) => is_enabled.call0()?.extract::<bool>(),
            // before Python 3.13
            Err(_) => Ok(true),
        })
        .unwrap_or(true);
    if enabled {
        ENABLED.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    enabled
}

/// Run `f`, which may call Python callbacks on this thread, without the GIL, unless the
/// interpreter has a GIL and `keep_gil_for_callbacks` is set.
///
/// With a GIL, every callback of a detached `f` waits to take the GIL back, which
/// takes long when another Python thread is busy. Set `keep_gil_for_callbacks` only
/// if `f` calls Python callbacks and does not wait for other threads that may call
/// them, as those threads would wait for the GIL forever.
pub(crate) fn detach_unless_callbacks<T: Send>(
    py: Python<'_>,
    keep_gil_for_callbacks: bool,
    f: impl Send + FnOnce() -> T,
) -> T {
    if keep_gil_for_callbacks && gil_enabled(py) {
        f()
    } else {
        detach(py, f)
    }
}

fn validated_library_unlock_caller_globals<'py>(
    py: Python<'py>,
    claims: &UnlockClaims,
) -> PyResult<Bound<'py, PyDict>> {
    let ptr = unsafe { pyo3::ffi::PyEval_GetGlobals() };
    if ptr.is_null() {
        return Err(exceptions::PyRuntimeError::new_err(
            "No active Python frame found for library unlock validation",
        ));
    }

    let globals = unsafe { Bound::from_borrowed_ptr(py, ptr) }.cast_into::<PyDict>()?;
    let module = globals
        .get_item("__name__")?
        .ok_or_else(|| exceptions::PyRuntimeError::new_err("Calling module has no __name__"))?
        .extract::<PyBackedStr>()?;
    let package_prefix = format!("{}.", claims.package);
    if module.as_ref() != claims.package && !module.starts_with(&package_prefix) {
        return Err(exceptions::PyPermissionError::new_err(format!(
            "Library unlock token for package '{}' cannot be activated from module '{}'",
            claims.package, module
        )));
    }
    if !is_loaded_module_globals(py, &module, &globals)? {
        return Err(exceptions::PyPermissionError::new_err(format!(
            "Library unlock token for package '{}' cannot be activated from globals that do not belong to loaded module '{}'",
            claims.package, module
        )));
    }

    Ok(globals)
}

/// Set the Symbolica library key for this Python package.
///
/// Obtaining and using a library key requires a separate agreement with Symbolica.
/// Contact license@symbolica.io to arrange one. Possessing a copied or stolen key
/// does not authorize its use, even if Symbolica accepts it.
///
/// Call this from your package during import, before using Symbolica. It lets users run
/// your library without their own Symbolica license; it does not license their other code.
/// The key must be issued for your package.
///
/// Expired keys synchronously check for an online extension. If renewal cannot
/// be confirmed, registration succeeds with a warning and leaves the library
/// restricted to one core unless the user has another valid license. Explicit
/// revocation also warns and falls back. Renew the key to keep using it offline.
///
/// Parameters
/// ----------
/// key: str
///     The Symbolica library key issued for your package.
#[cfg_attr(
    feature = "python_stubgen",
    gen_stub_pyfunction(module = "symbolica.core")
)]
#[pyfunction]
pub fn set_library_key(py: Python, key: &str) -> PyResult<()> {
    let claims = crate::license::verify_token(key).map_err(exceptions::PyValueError::new_err)?;
    let globals = validated_library_unlock_caller_globals(py, &claims)?;
    let enabled = crate::license::start_license_check(&claims)
        .map_err(exceptions::PyPermissionError::new_err)?;
    register_library_unlock_module(claims, &globals, enabled)?;
    Ok(())
}

/// Symbolica is a blazing fast computer algebra system.
///
/// It can be used to perform mathematical operations,
/// such as symbolic differentiation, integration, simplification,
/// pattern matching and solving equations.
///
/// Threads
/// -------
/// Heavy computations, such as factorization, expansion, solving and the evaluation
/// of batches, release the GIL, so that other Python threads can run meanwhile.
///
/// Python callbacks, such as pattern conditions, `map` functions and the `eval`,
/// `print`, `normalize` and `derivative` functions of symbols, can run concurrently
/// on several OS threads, such as Symbolica's worker threads. They must be thread
/// safe.
///
/// Do not modify or resize a NumPy array while a call reads it.
///
/// An `Evaluator` and the compiled evaluators can be shared between threads: several
/// threads can evaluate the same evaluator at the same time, without making copies. A
/// `TermStreamer` can be shared as well: calls on it wait for each other. So do the
/// in-place methods of a `Matrix`, such as `row_reduce`. See the documentation of these
/// classes.
///
/// Do not share other objects with mutating methods, such as `NumericalIntegrator`,
/// `RandomNumberGenerator` and iterators, between threads. Using one from several
/// threads at the same time can raise a `RuntimeError` saying that it is already
/// borrowed. Give each thread its own object instead, for example a copy made with
/// `copy.copy`.
///
/// Examples
/// --------
///
/// >>> from symbolica import *
/// >>> e = E('x^2*log(2*x + y) + exp(3*x)')
/// >>> a = e.derivative(S('x'))
/// >>> print("d/dx {} = {}".format(e, a))
#[cfg(feature = "python_api")]
#[pymodule]
fn symbolica(m: &Bound<'_, PyModule>) -> PyResult<()> {
    pyo3_log::init();
    create_symbolica_module(m).map(|_| ())
}

/// Enable logging using Python's logging module instead of using the default logging.
/// This is useful when using Symbolica in a Jupyter notebook or other environments
/// where stdout is not easily accessible.
///
/// This function must be called before any Symbolica logging events are emitted.
#[pyfunction]
fn use_custom_logger() {
    crate::GLOBAL_SETTINGS
        .initialize_tracing
        .store(false, std::sync::atomic::Ordering::Relaxed);
}

/// Get the current Symbolica version.
#[cfg_attr(
    feature = "python_stubgen",
    gen_stub_pyfunction(module = "symbolica.core")
)]
#[pyfunction]
fn get_version() -> String {
    LicenseManager::get_version().to_string()
}

/// Check if the current Symbolica instance has a valid license key set.
#[cfg_attr(
    feature = "python_stubgen",
    gen_stub_pyfunction(module = "symbolica.core")
)]
#[pyfunction]
fn is_licensed() -> bool {
    LicenseManager::is_licensed()
}

/// Set the Symbolica license key for this computer. Can only be called before calling any other Symbolica functions
/// and before importing any community modules.
///
/// Parameters
/// ----------
/// key: str
///     The license key to register for this machine.
#[cfg_attr(
    feature = "python_stubgen",
    gen_stub_pyfunction(module = "symbolica.core")
)]
#[pyfunction]
fn set_license_key(key: String) -> PyResult<()> {
    LicenseManager::set_license_key(&key).map_err(exceptions::PyException::new_err)
}

/// Request a key for **non-professional** use for the user `name`, that will be sent to the e-mail address `email`.
///
/// Parameters
/// ----------
/// name: str
///     The name of the user.
/// email: str
///     The email address that should receive the license.
#[cfg_attr(
    feature = "python_stubgen",
    gen_stub_pyfunction(module = "symbolica.core")
)]
#[pyfunction]
fn request_hobbyist_license(py: Python<'_>, name: String, email: String) -> PyResult<()> {
    py.detach(|| LicenseManager::request_hobbyist_license(&name, &email))
        .map(|_| println!("A license key was sent to your e-mail address."))
        .map_err(exceptions::PyConnectionError::new_err)
}

/// Request a key for a trial license for the user `name` working at `company`, that will be sent to the e-mail address `email`.
///
/// Parameters
/// ----------
/// name: str
///     The name of the user.
/// email: str
///     The email address that should receive the license.
/// company: str
///     The company of the user.
#[cfg_attr(
    feature = "python_stubgen",
    gen_stub_pyfunction(module = "symbolica.core")
)]
#[pyfunction]
fn request_trial_license(
    py: Python<'_>,
    name: String,
    email: String,
    company: String,
) -> PyResult<()> {
    py.detach(|| LicenseManager::request_trial_license(&name, &email, &company))
        .map(|_| println!("A license key was sent to your e-mail address."))
        .map_err(exceptions::PyConnectionError::new_err)
}

/// Request a sublicense key for the user `name` working at `company` that has the site-wide license `super_license`.
/// The key will be sent to the e-mail address `email`.
///
/// Parameters
/// ----------
/// name: str
///     The name of the sublicense user.
/// email: str
///     The email address that should receive the sublicense.
/// company: str
///     The company of the sublicense user.
/// super_license: str
///     The parent site-wide license key.
#[cfg_attr(
    feature = "python_stubgen",
    gen_stub_pyfunction(module = "symbolica.core")
)]
#[pyfunction]
fn request_sublicense(
    py: Python<'_>,
    name: String,
    email: String,
    company: String,
    super_license: String,
) -> PyResult<()> {
    py.detach(|| LicenseManager::request_sublicense(&name, &email, &company, &super_license))
        .map(|_| println!("A license key was sent to your e-mail address."))
        .map_err(exceptions::PyConnectionError::new_err)
}

/// Get the license key for the account registered with the provided email address.
///
/// Parameters
/// ----------
/// email: str
///     The email address of the licensed account.
#[cfg_attr(
    feature = "python_stubgen",
    gen_stub_pyfunction(module = "symbolica.core")
)]
#[pyfunction]
fn get_license_key(py: Python<'_>, email: String) -> PyResult<()> {
    py.detach(|| LicenseManager::get_license_key(&email))
        .map(|_| println!("A license key was sent to your e-mail address."))
        .map_err(exceptions::PyConnectionError::new_err)
}

fn append_fingerprint_part(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn append_python_identity(value: &Bound<'_, PyAny>, out: &mut Vec<u8>) -> PyResult<()> {
    out.push(b'I');
    let type_name = value
        .get_type()
        .fully_qualified_name()?
        .extract::<String>()?;
    append_fingerprint_part(out, type_name.as_bytes());
    out.extend_from_slice(&(value.as_ptr() as usize as u64).to_le_bytes());
    Ok(())
}

fn marshal_python_value(value: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    PyModule::import(value.py(), "marshal")?
        .getattr("dumps")?
        .call1((value,))?
        .cast_into::<PyBytes>()
        .map(|bytes| bytes.as_bytes().to_vec())
        .map_err(Into::into)
}

fn normalize_python_code<'py>(code: &Bound<'py, PyCode>) -> PyResult<Option<Bound<'py, PyCode>>> {
    if !code.hasattr("replace")? {
        // CodeType.replace was added in Python 3.8. On Python 3.7 we retain
        // identity-only matching rather than making callback registration fail.
        return Ok(None);
    }

    let constants = code.getattr("co_consts")?.cast_into::<PyTuple>()?;
    let mut normalized_constants = Vec::with_capacity(constants.len());
    for constant in constants {
        if let Ok(nested_code) = constant.cast::<PyCode>() {
            let Some(normalized) = normalize_python_code(nested_code)? else {
                return Ok(None);
            };
            normalized_constants.push(normalized.into_any().unbind());
        } else {
            normalized_constants.push(constant.unbind());
        }
    }

    let kwargs = PyDict::new(code.py());
    kwargs.set_item("co_consts", PyTuple::new(code.py(), normalized_constants)?)?;
    kwargs.set_item("co_filename", "")?;
    kwargs.set_item("co_firstlineno", 1)?;
    if code.hasattr("co_linetable")? {
        kwargs.set_item("co_linetable", PyBytes::new(code.py(), &[]))?;
    } else if code.hasattr("co_lnotab")? {
        kwargs.set_item("co_lnotab", PyBytes::new(code.py(), &[]))?;
    }
    Ok(Some(
        code.call_method("replace", (), Some(&kwargs))?
            .cast_into::<PyCode>()?,
    ))
}

fn append_python_code_fingerprint(code: &Bound<'_, PyCode>, out: &mut Vec<u8>) -> PyResult<()> {
    if let Some(normalized) = normalize_python_code(code)? {
        out.push(b'C');
        append_fingerprint_part(out, &marshal_python_value(normalized.as_any())?);
    } else {
        append_python_identity(code.as_any(), out)?;
    }
    Ok(())
}

fn append_python_value_fingerprint(value: &Bound<'_, PyAny>, out: &mut Vec<u8>) -> PyResult<()> {
    if let Ok(code) = value.cast_exact::<PyCode>() {
        return append_python_code_fingerprint(code, out);
    }

    match marshal_python_value(value) {
        Ok(marshaled) => {
            out.push(b'V');
            append_fingerprint_part(out, &marshaled);
            return Ok(());
        }
        Err(error) if error.is_instance_of::<exceptions::PyValueError>(value.py()) => {}
        Err(error) => return Err(error),
    }

    // marshal deliberately supports only simple Python values. User-defined
    // values fall back to identity instead of relying on potentially misleading
    // pickle implementations.
    append_python_identity(value, out)
}

fn append_optional_python_value(
    callable: &Bound<'_, PyAny>,
    attribute: &str,
    out: &mut Vec<u8>,
) -> PyResult<()> {
    append_fingerprint_part(out, attribute.as_bytes());
    if let Some(value) = callable.getattr_opt(attribute)? {
        out.push(1);
        let mut value_fingerprint = Vec::new();
        append_python_value_fingerprint(&value, &mut value_fingerprint)?;
        append_fingerprint_part(out, &value_fingerprint);
    } else {
        out.push(0);
    }
    Ok(())
}

fn append_closure_fingerprint(callable: &Bound<'_, PyAny>, out: &mut Vec<u8>) -> PyResult<()> {
    append_fingerprint_part(out, b"__closure__");
    let Some(closure) = callable.getattr_opt("__closure__")? else {
        out.push(0);
        return Ok(());
    };
    if closure.is_none() {
        out.push(0);
        return Ok(());
    }

    let closure = closure.cast::<PyTuple>()?;
    out.push(1);
    out.extend_from_slice(&(closure.len() as u64).to_le_bytes());
    for cell in closure {
        match cell.getattr("cell_contents") {
            Ok(value) => {
                out.push(1);
                let mut value_fingerprint = Vec::new();
                append_python_value_fingerprint(&value, &mut value_fingerprint)?;
                append_fingerprint_part(out, &value_fingerprint);
            }
            Err(error) if error.is_instance_of::<exceptions::PyValueError>(cell.py()) => {
                out.push(0)
            }
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

fn append_python_callable_fingerprint(
    callable: &Bound<'_, PyAny>,
    out: &mut Vec<u8>,
    depth: usize,
    printer: bool,
) -> PyResult<()> {
    if depth > 16 {
        return append_python_identity(callable, out);
    }

    if let Some(code) = callable.getattr_opt("__code__")? {
        let code = code.cast::<PyCode>()?;
        out.push(b'P');
        append_python_code_fingerprint(code, out)?;

        append_fingerprint_part(out, b"__globals__");
        if let Some(globals) = callable.getattr_opt("__globals__")? {
            out.push(1);
            if printer && let Ok(dict) = globals.cast_exact::<PyDict>() {
                PythonPrinter::append_globals(code, dict, out)?;
            } else {
                append_python_identity(&globals, out)?;
            }
        } else {
            out.push(0);
        }

        append_optional_python_value(callable, "__defaults__", out)?;
        append_optional_python_value(callable, "__kwdefaults__", out)?;
        append_closure_fingerprint(callable, out)?;
        return Ok(());
    }

    if let (Some(function), Some(instance)) = (
        callable.getattr_opt("__func__")?,
        callable.getattr_opt("__self__")?,
    ) {
        out.push(b'M');
        let mut function_fingerprint = Vec::new();
        append_python_callable_fingerprint(
            &function,
            &mut function_fingerprint,
            depth + 1,
            printer,
        )?;
        append_fingerprint_part(out, &function_fingerprint);
        append_python_identity(&instance, out)?;
        return Ok(());
    }

    // Builtins and arbitrary callable instances have no generally useful
    // structural definition. Exact identity is the conservative fallback.
    append_python_identity(callable, out)
}

fn python_callable_fingerprint(callable: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    let mut out = Vec::new();
    append_python_callable_fingerprint(callable, &mut out, 0, false)?;
    Ok(out)
}

struct PythonPrinter {
    function: Py<PyAny>,
    contextual: bool,
}

impl PythonPrinter {
    fn fingerprint(callable: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
        let mut out = Vec::new();
        append_python_callable_fingerprint(callable, &mut out, 0, true)?;
        Ok(out)
    }

    // A notebook can recreate the globals dict on each run. A simple layout
    // such as lambda p: p.map_base(Print.hat) only needs the same type aliases.
    // Keep namespace identity for nested code, builtins and stateful globals.
    fn append_globals(
        code: &Bound<'_, PyCode>,
        globals: &Bound<'_, PyDict>,
        out: &mut Vec<u8>,
    ) -> PyResult<()> {
        let constants = code.getattr("co_consts")?;
        if constants
            .cast::<PyTuple>()?
            .iter()
            .any(|v| v.is_instance_of::<PyCode>())
        {
            return append_python_identity(globals.as_any(), out);
        }
        let builtins = code.py().import("builtins")?.dict();
        let mut aliases = Vec::new();
        for name in code.getattr("co_names")?.cast::<PyTuple>()?.iter() {
            match globals.get_item(&name)? {
                Some(value) if value.is_instance_of::<PyType>() => {
                    append_fingerprint_part(&mut aliases, name.extract::<String>()?.as_bytes());
                    append_python_identity(&value, &mut aliases)?;
                }
                None if !builtins.contains(&name)? => {}
                _ => return append_python_identity(globals.as_any(), out),
            }
        }
        out.push(b'T');
        append_fingerprint_part(out, &aliases);
        Ok(())
    }

    fn new(py: Python<'_>, function: &Py<PyAny>) -> Self {
        // Inspect once when binding the callback. Retrying a failed callback
        // with a different signature can repeat user side effects.
        let contextual = (|| -> PyResult<bool> {
            let params = py
                .import("inspect")?
                .call_method1("signature", (function,))?
                .getattr("parameters")?;
            let Some(param) = params.call_method0("values")?.try_iter()?.nth(1) else {
                return Ok(false);
            };
            let param = param?;
            let name = param.getattr("name")?.extract::<String>()?;
            Ok(matches!(name.as_str(), "ctx" | "context")
                && param.getattr("kind")?.extract::<u8>()? <= 1)
        })()
        .unwrap_or(false);
        Self {
            function: function.clone_ref(py),
            contextual,
        }
    }

    fn call(
        &self,
        py: Python<'_>,
        input: AtomView<'_>,
        ctx: PrintContext<'_>,
    ) -> PyResult<Option<PrintOutput>> {
        let expr = PythonExpression::from(input.to_owned());
        let result = if self.contextual {
            self.function
                .call1(py, (expr, PythonPrintContext::new(py, ctx)?))?
        } else {
            let kwargs = print_options_to_dict(ctx.options(), &ctx.legacy_state(), py)?;
            self.function.call(py, (expr,), Some(&kwargs))?
        };
        if result.is_none(py) {
            Ok(None)
        } else if let Ok(fragment) = result.extract::<PythonPrint>(py) {
            Ok(Some(fragment.into()))
        } else {
            Ok(Some(
                PrintFragment::raw(result.extract::<String>(py)?).into(),
            ))
        }
    }
}

enum PythonPrintDefinition {
    Template(Arc<PrintFragment>),
    Callback(Py<PyAny>, Vec<u8>),
    Formats(Vec<(PythonPrintMode, String)>, Vec<u8>),
}

impl PythonPrintDefinition {
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(template) = value.extract::<PythonPrint>() {
            Ok(Self::Template(template.into_shared()))
        } else if let Ok(dict) = value.cast::<PyDict>() {
            let mut formats = Vec::with_capacity(dict.len());
            for (key, value) in dict.iter() {
                let mode = if let Ok(mode) = key.extract::<PythonPrintMode>() {
                    mode
                } else if let Ok(name) = key.extract::<String>() {
                    match name.to_ascii_lowercase().as_str() {
                        "symbolica" => PythonPrintMode::Symbolica,
                        "latex" => PythonPrintMode::Latex,
                        "mathematica" => PythonPrintMode::Mathematica,
                        "sympy" => PythonPrintMode::Sympy,
                        "typst" => PythonPrintMode::Typst,
                        "mathml" => PythonPrintMode::MathML,
                        _ => {
                            return Err(exceptions::PyValueError::new_err(format!(
                                "Unknown print mode {name:?}; expected symbolica, latex, mathematica, sympy, typst, or mathml"
                            )));
                        }
                    }
                } else {
                    return Err(exceptions::PyTypeError::new_err(
                        "print dictionary keys must be strings or PrintMode values",
                    ));
                };
                let text = value.extract::<String>().map_err(|_| {
                    exceptions::PyTypeError::new_err("print dictionary values must be strings")
                })?;
                if formats.iter().any(|(existing, _)| *existing == mode) {
                    return Err(exceptions::PyValueError::new_err(
                        "print dictionary contains duplicate entries for the same mode",
                    ));
                }
                formats.push((mode, text));
            }

            // Normalize aliases and insertion order for symbol redefinition checks.
            formats.sort_by_key(|(mode, _)| *mode as usize);
            let mut fingerprint = b"python-print-dict".to_vec();
            for (mode, text) in &formats {
                fingerprint.push(*mode as u8);
                append_fingerprint_part(&mut fingerprint, text.as_bytes());
            }
            Ok(Self::Formats(formats, fingerprint))
        } else if value.is_callable() {
            Ok(Self::Callback(
                value.clone().unbind(),
                PythonPrinter::fingerprint(value)?,
            ))
        } else {
            Err(exceptions::PyTypeError::new_err(
                "print must be a callable or a dictionary or a Print template",
            ))
        }
    }

    fn apply_to(&self, py: Python<'_>, symbol: SymbolBuilder) -> SymbolBuilder {
        match self {
            Self::Template(display) => symbol.with_display(display.as_ref().clone()),
            Self::Formats(formats, key) => {
                let formats = formats.clone();
                symbol.with_keyed_context_print(
                    move |_, ctx| {
                        formats.iter().find_map(|(mode, text)| {
                            (PrintMode::from(*mode) == ctx.mode())
                                .then(|| PrintFragment::raw(text.clone()).into())
                        })
                    },
                    key.clone(),
                )
            }
            Self::Callback(function, key) => {
                let printer = PythonPrinter::new(py, function);
                symbol.with_keyed_context_print(
                    move |input, ctx| match Python::attach(|py| printer.call(py, input, ctx)) {
                        Ok(value) => value,
                        Err(err) => {
                            error!("Python custom print callback failed: {err}");
                            None
                        }
                    },
                    key.clone(),
                )
            }
        }
    }
}

fn python_evaluation_fingerprint(eval: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    let dict = eval
        .cast::<PyDict>()
        .map_err(|_| exceptions::PyTypeError::new_err("eval must be a dictionary"))?;
    let mut out = Vec::new();
    for key in PythonEvalSpec::ALLOWED_KEYS {
        append_fingerprint_part(&mut out, key.as_bytes());
        if let Some(value) = dict.get_item(*key)? {
            out.push(1);
            let value_fingerprint = if matches!(
                *key,
                "float" | "complex" | "decimal" | "decimal_complex" | "constant"
            ) {
                python_callable_fingerprint(&value)?
            } else {
                let mut fingerprint = Vec::new();
                append_python_value_fingerprint(&value, &mut fingerprint)?;
                fingerprint
            };
            append_fingerprint_part(&mut out, &value_fingerprint);
        } else {
            out.push(0);
        }
    }
    Ok(out)
}

#[pyfunction(name = "S", signature = (*names,is_symmetric=None,is_antisymmetric=None,is_cyclesymmetric=None,is_linear=None,is_flat=None,is_scalar=None,is_real=None,is_integer=None,is_positive=None,tags=None,aliases=None,normalization=None,print=None,derivative=None,series=None,eval=None,data=None))]
/// Create new symbols from `names`. Symbols can have attributes,
/// such as symmetries. If no attributes
/// are specified and the symbol was previously defined, the attributes are inherited.
/// Once attributes are defined on a symbol, they cannot be redefined later.
///
/// Examples
/// --------
/// Define a regular symbol and use it as a variable:
/// >>> x = S('x')
/// >>> e = x**2 + 5
/// >>> print(e)  # x**2 + 5
///
/// Define a regular symbol and use it as a function:
/// >>> f = S('f')
/// >>> e = f(1,2)
/// >>> print(e)  # f(1,2)
///
/// Define a symmetric function:
/// >>> f = S('f', is_symmetric=True)
/// >>> e = f(2,1)
/// >>> print(e)  # f(1,2)
///
/// Display vectors with numeric subscripts and a symmetric, linear dot product.
/// >>> from symbolica import Print, S
/// >>> p = S("p", print=Print.text("p", style="bold").subscript(Print.arg(0)))
/// >>> dot = S("dot", is_symmetric=True, is_linear=True, print=Print.infix("·"))
/// >>> dot(p(1), p(2)).format()
/// '𝐩₁·𝐩₂'
/// >>> dot(p(1) + p(2), p(3)).format()
/// '𝐩₁·𝐩₃+𝐩₂·𝐩₃'
///
/// Define a custom normalization function:
/// >>> e = S('real_log', normalization=T().replace(E("x_(exp(x1_))"), E("x1_")))
/// >>> E("real_log(exp(x)) + real_log(5)")
///
/// Define a custom derivative function:
/// >>> tag = S('tag', derivative=lambda f, index: f)
/// >>> x = S('x')
/// >>> tag(3, x).derivative(x)
///
/// Define a custom series function that returns the principal part and the regular part,
/// or `None` if a standard construction through the derivative can be used:
/// >>> def inv_series(args: Sequence[Series]) -> tuple[Expression, Expression] | None:
/// >>>     return (N(0), args[0].pow(-1).to_expression())
/// >>>
/// >>> t = S('t')
/// >>> inv = S('inv', series=inv_series)
///
/// Define a function with a custom evaluation:
/// >>> cosh = S(
/// >>>     "my_cosh",
/// >>>     eval={
/// >>>         "float": lambda args: math.cosh(args[0]),
/// >>>         "complex": lambda args: cmath.cosh(args[0]),
/// >>>         "cpp": "template<typename T> T python_my_cosh(T a) { return std::cosh(a); }",
/// >>>     },
/// >>> )
///
/// Add custom data to a symbol:
/// >>> x = S('x', data={'my_tag': 'my_value'})
/// >>> r = x.get_symbol_data('my_tag')
///
/// Parameters
/// ----------
/// *names : str
///     The name of the symbol
/// is_symmetric : bool | None
///     Set to true if the symbol is symmetric.
/// is_antisymmetric : bool | None
///     Set to true if the symbol is antisymmetric.
/// is_cyclesymmetric : bool | None
///     Set to true if the symbol is cyclesymmetric.
/// is_linear : bool | None
///     Set to true if the symbol is linear.
/// is_flat : bool | None
///     Set to true if the symbol is flat (associative).
/// is_scalar : bool | None
///     Set to true if the symbol is a scalar. It will be moved out of linear functions.
/// is_real : bool | None
///     Set to true if the symbol is a real number.
/// is_integer : bool | None
///     Set to true if the symbol is an integer.
/// is_positive : bool | None
///     Set to true if the symbol is a positive number.
/// tags: Sequence[str] | None = None
///     A list of tags to associate with the symbol.
/// aliases: Sequence[str] | None = None
///     A list of aliases to associate with the symbol.
/// normalization : Transformer | Callable[[Expression], Expression] | None
///     A transformer or callable that is applied after every normalization. A callable
///     receives the normalized function and returns its replacement. The symbol name
///     cannot be used in a transformer, as this would define the symbol recursively;
///     use a wildcard with the same attributes instead.
/// print : Print | Callable[..., str | Print | None] | dict[str | PrintMode, str] | None:
///     Pass a `Print` template, even for an existing symbol, or a function receiving the variable or call as its first argument.
///     Return a `Print` template for pageable arguments, `None` for default printing, or a verbatim string.
///     Use `def printer(atom, ctx)` to receive a PrintContext, or `def printer(atom, **options)` for formatting keywords.
///     Alternatively, provide a dictionary mapping mode names (case-insensitive strings
///     or `PrintMode` values) to strings, e.g. `{'latex': r'\overline{a}', PrintMode.Typst: '#overline(a)'}`.
///     Values replace the entire variable or function call verbatim. Missing modes use default printing.
///     The dictionary is copied when the symbol is defined; duplicate modes are rejected.
/// derivative: Callable[[Expression, int], Expression] | None:
///     A function that is called when computing the derivative of a function in a given argument.
/// series: Callable[[Sequence[Series]], tuple[Expression, Expression] | None] | None:
///     A function that is called for custom series expansion. It receives the argument series and can return
///     the singular factor and regularized expression, or `None` to use the default series expansion.
/// eval: dict[str, Any] | None:
///     Numeric evaluation function(s). The dictionary may contain:
///     - `tag_count: int`: the number of leading symbolic tag arguments.
///     - `cpp: str`: a C++ function definition inserted into exported C++ code for this symbol.
///
///     For arbitrary precision evaluation of constant functions, register a function that
///     maps the tags and the requested decimal precision to a number:
///     - `constant`: (Sequence[Expression], int) -> Float | ComplexFloat | Decimal | float | complex | tuple[Decimal, Decimal]
///
///     Evaluators for non-constant functions when `tag_count = 0`:
///     - `float`: Sequence[float] -> float
///     - `complex`: Sequence[complex] -> complex
///     - `decimal`: Sequence[Float] -> Float
///     - `decimal_complex`: Sequence[ComplexFloat] -> ComplexFloat
///
///     Evaluators for non-constant functions when `tag_count > 0` are generators:
///     - `float`: Sequence[Expression] -> (Sequence[float] -> float)
///     - `complex`: Sequence[Expression] -> (Sequence[complex] -> complex)
///     - `decimal`: Sequence[Expression] -> (Sequence[Float] -> Float)
///     - `decimal_complex`: Sequence[Expression] -> (Sequence[ComplexFloat] -> ComplexFloat)
/// data: str | int | Expression | bytes | list | dict | None = None
///     Custom user data to associate with the symbol.
fn symbol_shorthand(
    names: &Bound<'_, PyTuple>,
    is_symmetric: Option<bool>,
    is_antisymmetric: Option<bool>,
    is_cyclesymmetric: Option<bool>,
    is_linear: Option<bool>,
    is_flat: Option<bool>,
    is_scalar: Option<bool>,
    is_real: Option<bool>,
    is_integer: Option<bool>,
    is_positive: Option<bool>,
    tags: Option<Vec<String>>,
    aliases: Option<Vec<String>>,
    normalization: Option<PythonNormalization>,
    print: Option<Py<PyAny>>,
    derivative: Option<Py<PyAny>>,
    series: Option<Py<PyAny>>,
    eval: Option<Py<PyAny>>,
    data: Option<PythonUserData>,
    py: Python,
) -> PyResult<Py<PyAny>> {
    PythonExpression::symbol(
        &PythonExpression::type_object(py),
        py,
        names,
        is_symmetric,
        is_antisymmetric,
        is_cyclesymmetric,
        is_linear,
        is_flat,
        is_scalar,
        is_real,
        is_integer,
        is_positive,
        tags,
        aliases,
        normalization,
        print,
        derivative,
        series,
        eval,
        data,
    )
}

struct PythonEvalSpec {
    tag_count: usize,
    float: Option<Py<PyAny>>,
    complex: Option<Py<PyAny>>,
    decimal: Option<Py<PyAny>>,
    decimal_complex: Option<Py<PyAny>>,
    constant: Option<Py<PyAny>>,
    cpp: Option<String>,
}

impl PythonEvalSpec {
    const ALLOWED_KEYS: &[&str] = &[
        "tag_count",
        "float",
        "complex",
        "decimal",
        "decimal_complex",
        "constant",
        "cpp",
    ];

    fn from_py(py: Python, eval: Py<PyAny>) -> PyResult<Self> {
        let eval_bound = eval.bind(py);

        let dict = eval_bound
            .cast::<PyDict>()
            .map_err(|_| exceptions::PyTypeError::new_err("eval must be a dictionary"))?;
        Self::validate_eval_dict_keys(dict)?;

        let tag_count = match dict.get_item("tag_count") {
            Ok(Some(t)) => t.extract::<usize>()?,
            Ok(None) => 0,
            Err(_) => 0,
        };

        let spec = Self {
            tag_count,
            float: Self::get_eval_callable(dict, "float")?,
            complex: Self::get_eval_callable(dict, "complex")?,
            decimal: Self::get_eval_callable(dict, "decimal")?,
            decimal_complex: Self::get_eval_callable(dict, "decimal_complex")?,
            constant: Self::get_eval_callable(dict, "constant")?,
            cpp: Self::get_eval_string(dict, "cpp")?,
        };

        if spec.constant.is_some()
            && (spec.float.is_some()
                || spec.complex.is_some()
                || spec.decimal.is_some()
                || spec.decimal_complex.is_some())
        {
            return Err(exceptions::PyValueError::new_err(
                "eval['constant'] cannot be combined with other eval callbacks",
            ));
        }

        Ok(spec)
    }

    fn validate_eval_dict_keys(dict: &Bound<'_, PyDict>) -> PyResult<()> {
        for key in dict.keys() {
            let key = key.extract::<String>().map_err(|_| {
                exceptions::PyTypeError::new_err("eval dictionary keys must be strings")
            })?;

            if !Self::ALLOWED_KEYS.contains(&key.as_str()) {
                return Err(exceptions::PyValueError::new_err(format!(
                    "Unknown eval dictionary entry '{key}'. Allowed entries are: {}",
                    Self::ALLOWED_KEYS.join(", ")
                )));
            }
        }

        Ok(())
    }

    fn into_evaluation_info(self) -> EvaluationInfo {
        let tag_count = self.tag_count;
        // Python callables are captured behind an `Arc`, so that cloning the
        // evaluation functions does not require the thread to be attached.
        let mut info = if let Some(f) = self.constant {
            let f = Arc::new(f);
            EvaluationInfo::constant(move |tags, prec| {
                if tags.len() != tag_count {
                    return Err(format!(
                        "Python eval expected {tag_count} tags, got {}",
                        tags.len()
                    ));
                }

                Python::attach(|py| {
                    let f = Self::python_eval_callable(py, &f, tags, tag_count)?;
                    let decimal_prec = Self::decimal_digits_from_binary_prec(prec);
                    let args = Vec::<PythonMultiPrecisionComplex>::new();
                    let value = f.call1(py, (args.into_py_any(py)?, decimal_prec))?;
                    Self::extract_python_constant(py, value)
                })
                .map_err(|e| e.to_string())
            })
            .with_tags(tag_count)
        } else {
            EvaluationInfo::new().with_tags(tag_count)
        };

        if let Some(f) = self.float {
            let f = Arc::new(f);
            if tag_count == 0 {
                info = info.register(move |args: &[f64]| {
                    match Python::attach(|py| {
                        f.call1(py, (args.to_vec().into_py_any(py)?,))?
                            .extract::<f64>(py)
                    }) {
                        Ok(value) => value,
                        Err(err) => {
                            error!("Python eval callback for f64 failed: {err}");
                            f64::NAN
                        }
                    }
                });
            } else {
                info = info.register_tagged(move |tags| {
                    let f = match Python::attach(|py| {
                        Self::python_eval_callable(py, &f, tags, tag_count)
                    }) {
                        Ok(f) => Arc::new(f),
                        Err(err) => {
                            error!("Python tagged eval callback for f64 failed: {err}");
                            return Box::new(|_: &[f64]| f64::NAN);
                        }
                    };
                    Box::new(move |args: &[f64]| {
                        match Python::attach(|py| {
                            f.call1(py, (args.to_vec().into_py_any(py)?,))?
                                .extract::<f64>(py)
                        }) {
                            Ok(value) => value,
                            Err(err) => {
                                error!("Python eval callback for f64 failed: {err}");
                                f64::NAN
                            }
                        }
                    })
                });
            }
        }

        if let Some(f) = self.complex {
            let f = Arc::new(f);
            if tag_count == 0 {
                info = info.register(move |args: &[Complex<f64>]| {
                    match Python::attach(|py| {
                        let args = args
                            .iter()
                            .map(|x| PyComplex::from_doubles(py, x.re, x.im))
                            .collect::<Vec<_>>();
                        f.call1(py, (args.into_py_any(py)?,))?
                            .extract::<Complex<f64>>(py)
                    }) {
                        Ok(value) => value,
                        Err(err) => {
                            error!("Python eval callback for complex f64 failed: {err}");
                            Complex::new(f64::NAN, f64::NAN)
                        }
                    }
                });
            } else {
                info = info.register_tagged(move |tags| {
                    let f = match Python::attach(|py| {
                        Self::python_eval_callable(py, &f, tags, tag_count)
                    }) {
                        Ok(f) => Arc::new(f),
                        Err(err) => {
                            error!("Python tagged eval callback for complex f64 failed: {err}");
                            return Box::new(|_: &[Complex<f64>]| Complex::new(f64::NAN, f64::NAN));
                        }
                    };
                    Box::new(move |args: &[Complex<f64>]| {
                        match Python::attach(|py| {
                            let args = args
                                .iter()
                                .map(|x| PyComplex::from_doubles(py, x.re, x.im))
                                .collect::<Vec<_>>();
                            f.call1(py, (args.into_py_any(py)?,))?
                                .extract::<Complex<f64>>(py)
                        }) {
                            Ok(value) => value,
                            Err(err) => {
                                error!("Python eval callback for complex f64 failed: {err}");
                                Complex::new(f64::NAN, f64::NAN)
                            }
                        }
                    })
                });
            }
        }

        if let Some(f) = self.decimal {
            let f = Arc::new(f);
            if tag_count == 0 {
                info = info.register(move |args: &[Float]| {
                    match Python::attach(|py| {
                        let args = args
                            .iter()
                            .cloned()
                            .map(PythonMultiPrecisionFloat)
                            .collect::<Vec<_>>();
                        f.call1(py, (args.into_py_any(py)?,))?
                            .extract::<PythonMultiPrecisionFloat>(py)
                            .map(|x| x.0)
                    }) {
                        Ok(value) => value,
                        Err(err) => {
                            error!("Python eval callback for decimal failed: {err}");
                            Float::with_val(53, f64::NAN)
                        }
                    }
                });
            } else {
                info = info.register_tagged(move |tags| {
                    let f = match Python::attach(|py| {
                        Self::python_eval_callable(py, &f, tags, tag_count)
                    }) {
                        Ok(f) => Arc::new(f),
                        Err(err) => {
                            error!("Python tagged eval callback for decimal failed: {err}");
                            return Box::new(|_: &[Float]| Float::with_val(53, f64::NAN));
                        }
                    };
                    Box::new(move |args: &[Float]| {
                        match Python::attach(|py| {
                            let args = args
                                .iter()
                                .cloned()
                                .map(PythonMultiPrecisionFloat)
                                .collect::<Vec<_>>();
                            f.call1(py, (args.into_py_any(py)?,))?
                                .extract::<PythonMultiPrecisionFloat>(py)
                                .map(|x| x.0)
                        }) {
                            Ok(value) => value,
                            Err(err) => {
                                error!("Python eval callback for decimal failed: {err}");
                                Float::with_val(53, f64::NAN)
                            }
                        }
                    })
                });
            }
        }

        if let Some(f) = self.decimal_complex {
            let f = Arc::new(f);
            if tag_count == 0 {
                info = info.register(move |args: &[Complex<Float>]| {
                    match Python::attach(|py| {
                        let args = args
                            .iter()
                            .cloned()
                            .map(PythonMultiPrecisionComplex)
                            .collect::<Vec<_>>();
                        f.call1(py, (args.into_py_any(py)?,))?
                            .extract::<PythonMultiPrecisionComplex>(py)
                            .map(|x| x.0)
                    }) {
                        Ok(value) => value,
                        Err(err) => {
                            error!("Python eval callback for decimal complex failed: {err}");
                            Complex::new(
                                Float::with_val(53, f64::NAN),
                                Float::with_val(53, f64::NAN),
                            )
                        }
                    }
                });
            } else {
                info = info.register_tagged(move |tags| {
                    let f = match Python::attach(|py| {
                        Self::python_eval_callable(py, &f, tags, tag_count)
                    }) {
                        Ok(f) => Arc::new(f),
                        Err(err) => {
                            error!("Python tagged eval callback for decimal complex failed: {err}");
                            return Box::new(|_: &[Complex<Float>]| {
                                Complex::new(
                                    Float::with_val(53, f64::NAN),
                                    Float::with_val(53, f64::NAN),
                                )
                            });
                        }
                    };
                    Box::new(move |args: &[Complex<Float>]| {
                        match Python::attach(|py| {
                            let args = args
                                .iter()
                                .cloned()
                                .map(PythonMultiPrecisionComplex)
                                .collect::<Vec<_>>();
                            f.call1(py, (args.into_py_any(py)?,))?
                                .extract::<PythonMultiPrecisionComplex>(py)
                                .map(|x| x.0)
                        }) {
                            Ok(value) => value,
                            Err(err) => {
                                error!("Python eval callback for decimal complex failed: {err}");
                                Complex::new(
                                    Float::with_val(53, f64::NAN),
                                    Float::with_val(53, f64::NAN),
                                )
                            }
                        }
                    })
                });
            }
        }

        if let Some(snippet) = self.cpp {
            info.with_cpp(snippet)
        } else {
            info
        }
    }

    fn get_eval_callable(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<Py<PyAny>>> {
        if let Ok(Some(value)) = dict.get_item(key) {
            if !value.is_callable() {
                return Err(exceptions::PyTypeError::new_err(format!(
                    "eval['{key}'] must be callable"
                )));
            }

            return Ok(Some(value.unbind()));
        }

        Ok(None)
    }

    fn get_eval_string(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<String>> {
        if let Ok(Some(value)) = dict.get_item(key) {
            return value.extract::<String>().map(Some).map_err(|_| {
                exceptions::PyTypeError::new_err(format!("eval['{key}'] must be a string"))
            });
        }

        Ok(None)
    }

    fn decimal_digits_from_binary_prec(prec: u32) -> u32 {
        ((prec as f64 / std::f64::consts::LOG2_10).ceil() as u32).max(1)
    }

    fn extract_python_constant(py: Python, value: Py<PyAny>) -> PyResult<Complex<Float>> {
        if let Ok((re, im)) = value.extract::<(PythonExpression, PythonExpression)>(py)
            && let Ok(re_f) = Float::try_from(&re.expr)
            && let Ok(im_f) = Float::try_from(&im.expr)
        {
            Ok(Complex::new(re_f, im_f))
        } else if let Ok(re) = value.extract::<PythonExpression>(py)
            && let Ok(re_f) = Float::try_from(&re.expr)
        {
            Ok(re_f.into())
        } else if let Ok(value) = value.extract::<PythonMultiPrecisionComplex>(py) {
            Ok(value.0)
        } else {
            Err(exceptions::PyTypeError::new_err(
                "eval['constant'] must return a number or a (real, imag) tuple",
            ))
        }
    }

    fn atom_view_tags_to_python(py: Python, tags: &[AtomView]) -> PyResult<Py<PyAny>> {
        tags.iter()
            .map(|x| PythonExpression::from(x.to_owned()))
            .collect::<Vec<_>>()
            .into_py_any(py)
    }

    fn python_eval_callable(
        py: Python,
        f: &Py<PyAny>,
        tags: &[AtomView],
        tag_count: usize,
    ) -> PyResult<Py<PyAny>> {
        if tags.len() != tag_count {
            return Err(exceptions::PyValueError::new_err(format!(
                "Python eval expected {tag_count} tags, got {}",
                tags.len()
            )));
        }

        if tag_count == 0 {
            Ok(f.clone_ref(py))
        } else {
            let tagged = f.call1(py, (Self::atom_view_tags_to_python(py, tags)?,))?;
            if tagged.bind(py).is_callable() {
                Ok(tagged)
            } else {
                Err(exceptions::PyTypeError::new_err(
                    "tagged Python eval callback must return a callable",
                ))
            }
        }
    }
}

#[cfg(test)]
mod expression_copy_tests {
    use super::*;

    #[test]
    fn copy_and_pickle_without_a_symbolica_package() {
        Python::initialize();
        Python::attach(|py| -> PyResult<()> {
            let host = PyModule::new(py, "symbolica_copy_test_host")?;
            create_symbolica_module(&host)?;
            let globals = PyDict::new(py);
            globals.set_item("api", &host)?;
            py.run(
                c"
import builtins
import copy
import pickle
import sys

original_import = builtins.__import__
def block_symbolica(name, *args, **kwargs):
    if name == 'symbolica' or name.startswith('symbolica.'):
        raise ImportError('blocked import of ' + name)
    return original_import(name, *args, **kwargs)

expr = api.E('pickle_copy::x^2 + pickle_copy::f(pickle_copy::y, 3/4)')
native_objects = [
    expr.to_polynomial(),
    expr.to_rational_polynomial(),
    api.Matrix.eye([expr]),
    api.Graph(),
    api.RandomNumberGenerator(17, 0),
    api.NumericalIntegrator.continuous(1),
    api.E('3').evaluator([], jit_compile=False),
]
assert api.Expression.__module__ == api.__name__
sys.modules[api.__name__] = api
builtins.__import__ = block_symbolica
try:
    for clone in (copy.copy(expr), copy.deepcopy(expr), copy.deepcopy(expr, {})):
        assert type(clone) is api.Expression and clone == expr
    nested = copy.deepcopy({'k': [expr, (expr, 1)]})
    assert nested['k'][0] == expr and nested['k'][1][0] == expr
    for original in native_objects:
        for cloned in (copy.copy(original), copy.deepcopy(original)):
            assert type(cloned) is type(original) and cloned is not original
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        restored = pickle.loads(pickle.dumps([expr, expr], protocol=protocol))
        assert restored[0] == expr and restored[0] is restored[1]
finally:
    builtins.__import__ = original_import
    del sys.modules[api.__name__]
",
                Some(&globals),
                None,
            )
        })
        .unwrap();
    }
}

#[cfg(feature = "python_stubgen")]
submit! {
PyFunctionInfo {
            name: "S",
            parameters: &[
                ParameterInfo {
                    name: "name0",
                    kind: ParameterKind::PositionalOnly,
                    default: ParameterDefault::None,
                    type_info: || <&str>::type_input(),
                },
                ParameterInfo {
                    name: "name1",
                    kind: ParameterKind::PositionalOnly,
                    default: ParameterDefault::None,
                    type_info: || <&str>::type_input(),
                },
                ParameterInfo {
                    name: "names",
                    kind: ParameterKind::VarPositional,
                    type_info: || <&str>::type_input(),
                    default: ParameterDefault::Expr(NONE_ARG),
                },
                ParameterInfo {
                    name: "is_symmetric",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || Option::<bool>::type_input(),
                },
                ParameterInfo {
                    name: "is_antisymmetric",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || Option::<bool>::type_input(),
                },
                ParameterInfo {
                    name: "is_cyclesymmetric",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || Option::<bool>::type_input(),
                },
                ParameterInfo {
                    name: "is_linear",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || Option::<bool>::type_input(),
                },
                ParameterInfo {
                    name: "is_flat",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || Option::<bool>::type_input(),
                },
                ParameterInfo {
                    name: "is_scalar",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || Option::<bool>::type_input(),
                },
                ParameterInfo {
                    name: "is_real",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || Option::<bool>::type_input(),
                },
                ParameterInfo {
                    name: "is_integer",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || Option::<bool>::type_input(),
                },
                ParameterInfo {
                    name: "is_positive",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || Option::<bool>::type_input(),
                },
                ParameterInfo {
                    name: "tags",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || Option::<Vec<String>>::type_input(),
                },
                ParameterInfo {
                    name: "aliases",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || Option::<Vec<String>>::type_input(),
                },
                ParameterInfo {
                    name: "normalization",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || Option::<PythonNormalization>::type_input(),
                },
                ParameterInfo {
                    name: "print",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || TypeInfo::unqualified("typing.Optional[Print | typing.Callable[..., typing.Optional[str | Print]] | dict[str, str] | dict[PrintMode, str] | dict[str | PrintMode, str]]"),
                },
                ParameterInfo {
                    name: "derivative",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || TypeInfo::unqualified("typing.Optional[typing.Callable[[Expression, int], Expression]]"),
                },
                ParameterInfo {
                    name: "series",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || TypeInfo::unqualified("typing.Optional[typing.Callable[[typing.Sequence[Series]], typing.Optional[tuple[Expression, Expression]]]]"),
                },
                ParameterInfo {
                    name: "eval",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || TypeInfo::unqualified("typing.Optional[dict[str, typing.Any]]"),
                },
                ParameterInfo {
                    name: "data",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || TypeInfo::unqualified("typing.Optional[str | int | Expression | bytes | list | dict]"),
                },
            ],
            r#return: || Vec::<PythonExpression>::type_output(),
            doc:
            r#"Create new symbols from `names`. Symbols can have attributes,
such as symmetries. If no attributes
are specified and the symbol was previously defined, the attributes are inherited.
Once attributes are defined on a symbol, they cannot be redefined later.

Examples
--------
Define two regular symbols:
>>> x, y = S('x', 'y')

Define two symmetric functions:
>>> f, g = S('f', 'g', is_symmetric=True)
>>> e = f(2,1)
>>> print(e)  # f(1,2)

Parameters
----------
*names : str
    The name of the symbol
is_symmetric : bool | None
    Set to true if the symbol is symmetric.
is_antisymmetric : bool | None
    Set to true if the symbol is antisymmetric.
is_cyclesymmetric : bool | None
    Set to true if the symbol is cyclesymmetric.
is_linear : bool | None
    Set to true if the symbol is multilinear.
is_flat : bool | None
    Set to true if the symbol is flat (associative).
is_scalar : bool | None
    Set to true if the symbol is a scalar. It will be moved out of linear functions.
is_real : bool | None
    Set to true if the symbol is a real number.
is_integer : bool | None
    Set to true if the symbol is an integer.
is_positive : bool | None
    Set to true if the symbol is a positive number.
tags: Sequence[str] | None = None
    A list of tags to associate with the symbol."#,
            module: Some("symbolica.core"),
            is_async: false,
            deprecated: None,
            type_ignored: None,
            is_overload: true,
            file: "symbolica.rs",
            line: line!(),
            column: column!(),
            index: 0,
        }
}

#[cfg(test)]
mod formatted_output_tests {
    use std::sync::{Barrier, OnceLock, atomic::AtomicUsize};

    use pyo3::types::PyStringMethods;

    use super::*;

    #[test]
    fn notebook_provider_is_lazy_and_shared_by_clones() {
        let calls = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&calls);
        let output =
            PythonFormattedOutput::lazy(|_, _| Ok(Some("plain".into()))).with_notebook(move |py| {
                observed.fetch_add(1, Relaxed);
                Ok(py
                    .import("types")?
                    .getattr("SimpleNamespace")?
                    .call0()?
                    .unbind())
            });
        Python::initialize();
        Python::attach(|py| {
            assert_eq!(output.format_plain(py).unwrap(), "plain");
            assert_eq!(calls.load(Relaxed), 0);
            let first = output.notebook_value(py).unwrap().unwrap();
            let second = output.clone().notebook_value(py).unwrap().unwrap();
            assert!(first.is(&second));
            assert_eq!(calls.load(Relaxed), 1);
        });
    }

    #[test]
    fn ready_formatted_output_preserves_python_protocols() {
        Python::initialize();
        Python::attach(|py| -> PyResult<()> {
            let class = py.get_type::<PythonFormattedOutput>();
            let output = class.call1(("plain", "<b>rich</b>"))?;
            assert_eq!(output.str()?.to_cow()?, "plain");
            assert_eq!(output.repr()?.to_cow()?, "plain");
            assert_eq!(
                output.call_method0("format_plain")?.extract::<String>()?,
                "plain"
            );
            assert_eq!(
                output.call_method0("_repr_html_")?.extract::<String>()?,
                "<b>rich</b>"
            );
            assert!(output.call_method0("_repr_latex_")?.is_none());
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn lazy_backends_are_requested_independently_and_shared_by_clones() {
        let calls = Arc::new(std::array::from_fn::<_, 3, _>(|_| AtomicUsize::new(0)));
        let observed = calls.clone();
        let output = PythonFormattedOutput::lazy(move |_, backend| {
            observed[backend.index()].fetch_add(1, Relaxed);
            Ok(match backend {
                FormattedOutputBackend::Text => Some("plain".into()),
                FormattedOutputBackend::Html => Some("<b>rich</b>".into()),
                FormattedOutputBackend::Latex => None,
            })
        });
        let cloned = output.clone();
        assert!(Arc::ptr_eq(&output.content, &cloned.content));
        assert!(calls.iter().all(|count| count.load(Relaxed) == 0));
        Python::initialize();
        Python::attach(|py| -> PyResult<()> {
            let pretty = py.import("types")?.getattr("SimpleNamespace")?.call0()?;
            let recorded = pyo3::types::PyList::empty(py);
            pretty.setattr("text", recorded.getattr("append")?)?;
            output._repr_pretty_(&pretty, true)?;
            assert!(calls.iter().all(|count| count.load(Relaxed) == 0));
            assert_eq!(output._repr_html_(py)?.as_deref(), Some("<b>rich</b>"));
            assert_eq!(cloned._repr_html_(py)?.as_deref(), Some("<b>rich</b>"));
            assert_eq!(calls[0].load(Relaxed), 0);
            assert_eq!(calls[2].load(Relaxed), 0);
            assert_eq!(output.__str__(py)?, "plain");
            assert_eq!(output.__repr__(py)?, "plain");
            assert_eq!(cloned.format_plain(py)?, "plain");
            output._repr_pretty_(&pretty, false)?;
            assert_eq!(recorded.extract::<Vec<String>>()?, ["...", "plain"]);
            assert_eq!(output._repr_latex_(py)?, None);
            assert_eq!(cloned._repr_latex_(py)?, None);
            Ok(())
        })
        .unwrap();
        assert!(calls.iter().all(|count| count.load(Relaxed) == 1));
    }

    #[test]
    fn failed_backends_retry_without_invalidating_other_backends() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let observed = attempts.clone();
        let output = PythonFormattedOutput::lazy(move |_, backend| {
            if backend == FormattedOutputBackend::Html && observed.fetch_add(1, Relaxed) == 0 {
                return Err(exceptions::PyValueError::new_err(
                    "temporary renderer failure",
                ));
            }
            Ok(Some("rendered".into()))
        });
        Python::initialize();
        Python::attach(|py| -> PyResult<()> {
            assert_eq!(output.format_plain(py)?, "rendered");
            let error = output._repr_html_(py).unwrap_err();
            assert!(error.is_instance_of::<exceptions::PyValueError>(py));
            assert_eq!(output.format_plain(py)?, "rendered");
            assert_eq!(output._repr_html_(py)?.as_deref(), Some("rendered"));
            assert_eq!(output._repr_html_(py)?.as_deref(), Some("rendered"));
            assert_eq!(attempts.load(Relaxed), 2);
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn missing_text_is_an_error_but_optional_backends_can_be_absent() {
        let output = PythonFormattedOutput::lazy(|_, _| Ok(None));
        Python::initialize();
        Python::attach(|py| {
            assert!(
                output
                    .format_plain(py)
                    .unwrap_err()
                    .is_instance_of::<exceptions::PyRuntimeError>(py)
            );
            assert_eq!(output._repr_html_(py).unwrap(), None);
            assert_eq!(output._repr_latex_(py).unwrap(), None);
        });
    }

    #[test]
    fn recursive_rendering_raises_and_leaves_the_backend_retryable() {
        let slot = Arc::new(OnceLock::<PythonFormattedOutput>::new());
        let weak = Arc::downgrade(&slot);
        let first = AtomicBool::new(true);
        let output = PythonFormattedOutput::lazy(move |py, backend| {
            if first.swap(false, Relaxed) {
                return weak.upgrade().unwrap().get().unwrap().render(py, backend);
            }
            Ok(Some("recovered".into()))
        });
        assert!(slot.set(output.clone()).is_ok());
        Python::initialize();
        Python::attach(|py| {
            let error = output._repr_html_(py).unwrap_err();
            assert!(error.is_instance_of::<exceptions::PyRuntimeError>(py));
            assert!(error.to_string().contains("recursive Html rendering"));
            assert_eq!(
                output._repr_html_(py).unwrap().as_deref(),
                Some("recovered")
            );
        });
    }

    #[test]
    fn concurrent_requests_render_once_while_releasing_python() {
        Python::initialize();
        let calls = Arc::new(AtomicUsize::new(0));
        let observed = calls.clone();
        let output = PythonFormattedOutput::lazy(move |py, _| {
            observed.fetch_add(1, Relaxed);
            // Other attached threads must wait for the cache without retaining
            // the GIL, since this callback needs to reattach before completing.
            py.detach(|| std::thread::sleep(std::time::Duration::from_millis(25)));
            let rendered = py
                .import("builtins")?
                .getattr("str")?
                .call1(("rendered",))?;
            Ok(Some(rendered.extract()?))
        });
        let barrier = Arc::new(Barrier::new(4));
        let threads: Vec<_> = (0..4)
            .map(|_| {
                let output = output.clone();
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    barrier.wait();
                    Python::attach(|py| {
                        assert_eq!(output._repr_html_(py).unwrap().as_deref(), Some("rendered"));
                    });
                })
            })
            .collect();
        for thread in threads {
            thread.join().unwrap();
        }
        assert_eq!(calls.load(Relaxed), 1);
    }
}

#[cfg(test)]
mod library_registration_tests {
    use super::*;

    #[test]
    fn expired_library_frames_do_not_grant_unlocks() {
        Python::initialize();
        Python::attach(|py| -> PyResult<()> {
            let mut claims =
                crate::license::verify_token(crate::license::TEST_UNLOCK_TOKEN).unwrap();
            claims.package = "symbolica_expiry_registration_test".into();
            let package = claims.package.clone();
            let globals = PyDict::new(py);
            let enabled = Arc::new(AtomicBool::new(false));
            register_library_unlock_module(claims, &globals, enabled.clone())?;
            assert!(!is_registered_module_globals(py, &globals)?);

            // A submodule must also retain the disabled outcome after its
            // globals dictionary is cached by the pointer-identity fast path.
            let submodule = format!("{package}.child");
            let module = PyModule::new(py, &submodule)?;
            let modules = PyModule::import(py, "sys")?
                .getattr("modules")?
                .cast_into::<PyDict>()?;
            modules.set_item(&submodule, &module)?;
            assert!(!is_registered_module_globals(py, &module.dict())?);
            assert!(!is_registered_module_globals(py, &module.dict())?);
            enabled.store(true, Relaxed);
            assert!(is_registered_module_globals(py, &globals)?);
            assert!(is_registered_module_globals(py, &module.dict())?);
            let captured = registered_module_license(py, &globals, Arc::clone)?.unwrap();
            assert!(Arc::ptr_eq(&captured, &enabled));
            enabled.store(false, Relaxed);
            assert!(!is_registered_module_globals(py, &globals)?);
            assert!(!is_registered_module_globals(py, &module.dict())?);
            {
                let packages = REGISTERED_LIBRARY_UNLOCKS.read().unwrap();
                let registered = packages
                    .iter()
                    .find(|r| r.claims.package == package)
                    .unwrap();
                // Simulate a fork: the development fixture rechecks as valid.
                registered.checked_pid.store(0, Release);
                let rechecked = registered.with_active_license(Arc::clone)?.unwrap();
                assert!(rechecked.load(Relaxed));
                assert!(!Arc::ptr_eq(&rechecked, &enabled));
            }
            assert!(is_registered_module_globals(py, &globals)?);
            assert!(is_registered_module_globals(py, &module.dict())?);
            REGISTERED_LIBRARY_UNLOCKS
                .write()
                .unwrap()
                .retain(|r| r.claims.package != package);
            modules.del_item(&submodule)?;
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn workers_inherit_python_frame_license_and_rejection() {
        use pyo3::types::PyCFunction;

        Python::initialize();
        Python::attach(|py| -> PyResult<()> {
            let mut claims =
                crate::license::verify_token(crate::license::TEST_UNLOCK_TOKEN).unwrap();
            claims.package = "symbolica_worker_frame_registration_test".into();
            let package = claims.package.clone();
            let globals = PyDict::new(py);
            let enabled = Arc::new(AtomicBool::new(true));
            register_library_unlock_module(claims, &globals, enabled.clone())?;
            assert!(library_unlock_frame_license().is_none());

            let observed = enabled.clone();
            let exercise = PyCFunction::new_closure(
                py,
                Some(c"exercise_inherited_unlock"),
                None,
                move |args, _| -> PyResult<()> {
                    assert!(has_library_unlock_frame());
                    let captured = library_unlock_frame_license().unwrap();
                    assert!(Arc::ptr_eq(&captured, &observed));
                    let unlock = crate::license::InheritedLibraryUnlock::capture();
                    // Keep the caller attached while its worker runs: inherited
                    // authorization must not need Python or the caller's GIL.
                    std::thread::scope(|threads| {
                        let (completed, completion) = std::sync::mpsc::channel();
                        let observed = observed.clone();
                        let worker = threads.spawn(move || {
                            assert!(!crate::license::current_thread_is_unlocked());
                            assert!(!has_library_unlock_frame());
                            {
                                let _guard = unlock.activate();
                                assert!(crate::license::current_thread_is_unlocked());
                                assert!(LicenseManager::is_licensed());
                                {
                                    let nested = crate::license::InheritedLibraryUnlock::capture();
                                    let _nested_guard = nested.activate();
                                    assert!(crate::license::current_thread_is_unlocked());
                                }
                                observed.store(false, Relaxed);
                                assert!(!crate::license::current_thread_is_unlocked());
                                {
                                    let nested = crate::license::InheritedLibraryUnlock::capture();
                                    let _nested_guard = nested.activate();
                                    assert!(!crate::license::current_thread_is_unlocked());
                                }
                            }
                            assert!(!crate::license::current_thread_is_unlocked());
                            completed.send(()).unwrap();
                        });
                        let completed = completion.recv_timeout(std::time::Duration::from_secs(5));
                        // A regression that attaches on the worker must fail
                        // this test without deadlocking its automatic join.
                        let joined = args.py().detach(|| worker.join());
                        assert!(completed.is_ok(), "worker needed the caller's GIL");
                        joined.unwrap();
                    });
                    assert!(!has_library_unlock_frame());
                    assert!(library_unlock_frame_license().is_none());
                    Ok(())
                },
            )?;
            globals.set_item("exercise_inherited_unlock", exercise)?;
            py.run(c"exercise_inherited_unlock()", Some(&globals), None)?;
            assert!(!enabled.load(Relaxed));
            assert!(library_unlock_frame_license().is_none());
            REGISTERED_LIBRARY_UNLOCKS
                .write()
                .unwrap()
                .retain(|r| r.claims.package != package);
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn detach_keeps_python_frame_license() {
        use pyo3::types::PyCFunction;

        Python::initialize();
        Python::attach(|py| -> PyResult<()> {
            let mut claims =
                crate::license::verify_token(crate::license::TEST_UNLOCK_TOKEN).unwrap();
            claims.package = "symbolica_detach_registration_test".into();
            let package = claims.package.clone();
            let globals = PyDict::new(py);
            register_library_unlock_module(claims, &globals, Arc::new(AtomicBool::new(true)))?;

            let exercise = PyCFunction::new_closure(
                py,
                Some(c"exercise_detach"),
                None,
                move |args, _| -> PyResult<()> {
                    let py = args.py();
                    // A plain detach leaves the unlock to a frame walk that attaches again.
                    assert!(!py.detach(crate::license::current_thread_is_unlocked));
                    assert!(detach(py, crate::license::current_thread_is_unlocked));
                    assert!(!crate::license::current_thread_is_unlocked());
                    Ok(())
                },
            )?;
            globals.set_item("exercise_detach", exercise)?;
            py.run(c"exercise_detach()", Some(&globals), None)?;
            REGISTERED_LIBRARY_UNLOCKS
                .write()
                .unwrap()
                .retain(|r| r.claims.package != package);
            Ok(())
        })
        .unwrap();
    }
}

#[cfg(test)]
mod callback_fingerprint_tests {
    use pyo3::types::{PyCode, PyCodeInput, PyCodeMethods};

    use super::*;

    #[test]
    fn ignores_notebook_source_locations() {
        Python::initialize();
        Python::attach(|py| {
            let globals = PyDict::new(py);
            let first = PyCode::compile(
                py,
                c"lambda x, _mode, **kwargs: f'a = {x}'",
                c"<ipython-input-1>",
                PyCodeInput::Eval,
            )?
            .run(Some(&globals), None)?;
            let repeated = PyCode::compile(
                py,
                c"\n\n(       lambda x, _mode, **kwargs: f'a = {x}')",
                c"<ipython-input-2>",
                PyCodeInput::Eval,
            )?
            .run(Some(&globals), None)?;

            assert_eq!(
                python_callable_fingerprint(&first)?,
                python_callable_fingerprint(&repeated)?
            );

            // Nested code objects, such as comprehensions, carry their own
            // filename and line metadata and must be normalized recursively.
            let nested = PyCode::compile(
                py,
                c"lambda values: [value + 1 for value in values]",
                c"<ipython-input-3>",
                PyCodeInput::Eval,
            )?
            .run(Some(&globals), None)?;
            let nested_repeated = PyCode::compile(
                py,
                c"\n\nlambda values: [value + 1 for value in values]",
                c"<ipython-input-4>",
                PyCodeInput::Eval,
            )?
            .run(Some(&globals), None)?;
            assert_eq!(
                python_callable_fingerprint(&nested)?,
                python_callable_fingerprint(&nested_repeated)?
            );
            Ok::<_, PyErr>(())
        })
        .unwrap();
    }

    #[test]
    fn detects_code_and_closure_changes() {
        Python::initialize();
        Python::attach(|py| {
            let globals = PyDict::new(py);
            let first = py.eval(c"lambda x: x + 1", Some(&globals), None)?;
            let changed = py.eval(c"lambda x: x + 2", Some(&globals), None)?;
            assert_ne!(
                python_callable_fingerprint(&first)?,
                python_callable_fingerprint(&changed)?
            );

            let factory = py.eval(c"lambda value: (lambda x: x + value)", Some(&globals), None)?;
            let closure_one = factory.call1((1,))?;
            let closure_one_again = factory.call1((1,))?;
            let closure_two = factory.call1((2,))?;
            assert_eq!(
                python_callable_fingerprint(&closure_one)?,
                python_callable_fingerprint(&closure_one_again)?
            );
            assert_ne!(
                python_callable_fingerprint(&closure_one)?,
                python_callable_fingerprint(&closure_two)?
            );
            Ok::<_, PyErr>(())
        })
        .unwrap();
    }
}

#[cfg(feature = "python_stubgen")]
submit! {
PyFunctionInfo {
            name: "S",
            parameters: &[
                ParameterInfo {
                    name: "name",
                    kind: ParameterKind::PositionalOnly,
                    default: ParameterDefault::None,
                    type_info: || <&str>::type_input(),
                },
                ParameterInfo {
                    name: "is_symmetric",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || Option::<bool>::type_input(),
                },
                ParameterInfo {
                    name: "is_antisymmetric",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || Option::<bool>::type_input(),
                },
                ParameterInfo {
                    name: "is_cyclesymmetric",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || Option::<bool>::type_input(),
                },
                ParameterInfo {
                    name: "is_linear",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || Option::<bool>::type_input(),
                },
                ParameterInfo {
                    name: "is_flat",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || Option::<bool>::type_input(),
                },
                ParameterInfo {
                    name: "is_scalar",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || Option::<bool>::type_input(),
                },
                ParameterInfo {
                    name: "is_real",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || Option::<bool>::type_input(),
                },
                ParameterInfo {
                    name: "is_integer",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || Option::<bool>::type_input(),
                },
                ParameterInfo {
                    name: "is_positive",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || Option::<bool>::type_input(),
                },
                ParameterInfo {
                    name: "tags",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || Option::<Vec<String>>::type_input(),
                },
                ParameterInfo {
                    name: "aliases",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || Option::<Vec<String>>::type_input(),
                },
                ParameterInfo {
                    name: "normalization",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || Option::<PythonNormalization>::type_input(),
                },
                ParameterInfo {
                    name: "print",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || TypeInfo::unqualified("typing.Optional[Print | typing.Callable[..., typing.Optional[str | Print]] | dict[str, str] | dict[PrintMode, str] | dict[str | PrintMode, str]]"),
                },
                ParameterInfo {
                    name: "derivative",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || TypeInfo::unqualified("typing.Optional[typing.Callable[[Expression, int], Expression]]"),
                },
                ParameterInfo {
                    name: "series",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || TypeInfo::unqualified("typing.Optional[typing.Callable[[typing.Sequence[Series]], typing.Optional[tuple[Expression, Expression]]]]"),
                },
                ParameterInfo {
                    name: "eval",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || TypeInfo::unqualified("typing.Optional[dict[str, typing.Any]]"),
                },
                ParameterInfo {
                    name: "data",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || TypeInfo::unqualified("typing.Optional[str | int | Expression | bytes | list | dict]"),
                },
            ],
            r#return: || PythonExpression::type_output(),
            doc:
            r#"Create new symbols from `names`. Symbols can have attributes,
such as symmetries. If no attributes
are specified and the symbol was previously defined, the attributes are inherited.
Once attributes are defined on a symbol, they cannot be redefined later.

Examples
--------
Define a regular symbol and use it as a variable:
>>> x = S('x')
>>> e = x**2 + 5
>>> print(e)  # x**2 + 5

Define a regular symbol and use it as a function:
>>> f = S('f')
>>> e = f(1,2)
>>> print(e)  # f(1,2)

Define a symmetric function:
>>> f = S('f', is_symmetric=True)
>>> e = f(2,1)
>>> print(e)  # f(1,2)

Display vectors with numeric subscripts and a symmetric, linear dot product.
>>> from symbolica import Print, S
>>> p = S("p", print=Print.text("p", style="bold").subscript(Print.arg(0)))
>>> dot = S("dot", is_symmetric=True, is_linear=True, print=Print.infix("·"))
>>> dot(p(1), p(2)).format()
'𝐩₁·𝐩₂'
>>> dot(p(1) + p(2), p(3)).format()
'𝐩₁·𝐩₃+𝐩₂·𝐩₃'

Define a custom normalization function:
>>> e = S('real_log', normalization=T().replace(E("x_(exp(x1_))"), E("x1_")))
>>> E("real_log(exp(x)) + real_log(5)")

Define a custom derivative function:
>>> tag = S('tag', derivative=lambda f, index: f)
>>> x = S('x')
>>> tag(3, x).derivative(x)

Define a custom series function that returns the principal part and the regular part,
or `None` if a standard construction through the derivative can be used:
>>> def inv_series(args: Sequence[Series]) -> tuple[Expression, Expression] | None:
>>>     return (N(0), args[0].pow(-1).to_expression())
>>>
>>> t = S('t')
>>> inv = S('inv', series=inv_series)

Define a function with a custom evaluation:
>>> cosh = S(
>>>     "my_cosh",
>>>     eval={
>>>         "float": lambda args: math.cosh(args[0]),
>>>         "complex": lambda args: cmath.cosh(args[0]),
>>>         "cpp": "template<typename T> T python_my_cosh(T a) { return std::cosh(a); }",
>>>     },
>>> )

Add custom data to a symbol:
>>> x = S('x', data={'my_tag': 'my_value'})
>>> r = x.get_symbol_data('my_tag')

Parameters
----------
name : str
    The name of the symbol
is_symmetric : bool | None
    Set to true if the symbol is symmetric.
is_antisymmetric : bool | None
    Set to true if the symbol is antisymmetric.
is_cyclesymmetric : bool | None
    Set to true if the symbol is cyclesymmetric.
is_linear : bool | None
    Set to true if the symbol is linear.
is_scalar : bool | None
    Set to true if the symbol is a scalar. It will be moved out of linear functions.
is_real : bool | None
    Set to true if the symbol is a real number.
is_integer : bool | None
    Set to true if the symbol is an integer.
is_positive : bool | None
    Set to true if the symbol is a positive number.
tags: Sequence[str] | None = None
    A list of tags to associate with the symbol.
aliases: Sequence[str] | None = None
    A list of aliases to associate with the symbol.
normalization : Transformer | Callable[[Expression], Expression] | None
    A transformer or callable that is applied after every normalization. A callable
    receives the normalized function and returns its replacement. The symbol name
    cannot be used in a transformer, as this would define the symbol recursively;
    use a wildcard with the same attributes instead.
print : Print | Callable[..., str | Print | None] | dict[str | PrintMode, str] | None:
    Pass a `Print` template, even for an existing symbol, or a function receiving the variable or call as its first argument.
    Return a `Print` template for pageable arguments, `None` for default printing, or a verbatim string.
    Use `def printer(atom, ctx)` to receive a PrintContext, or `def printer(atom, **options)` for formatting keywords.
    Alternatively, provide a dictionary mapping mode names (case-insensitive strings
    or `PrintMode` values) to strings, e.g. `{'latex': r'\overline{a}', PrintMode.Typst: '#overline(a)'}`.
    Values replace the entire variable or function call verbatim. Missing modes use default printing.
    The dictionary is copied when the symbol is defined; duplicate modes are rejected.
derivative: Callable[[Expression, int], Expression] | None:
    A function that is called when computing the derivative of a function in a given argument.
series: Callable[[Sequence[Series]], tuple[Expression, Expression] | None] | None:
    A function that is called for custom series expansion. It receives the argument series and can return
    the singular factor and regularized expression, or `None` to use the default series expansion.
eval: dict[str, Any] | None:
    Numeric evaluation function(s). The dictionary may contain:
    - `tag_count: int`: the number of leading symbolic tag arguments.
    - `cpp: str`: a C++ function definition inserted into exported C++ code for this symbol.

    For arbitrary precision evaluation of constant functions, register a function that
    maps the tags and the requested decimal precision to a number:
    - `constant`: (Sequence[Expression], int) -> Float | ComplexFloat | Decimal | float | complex | tuple[Decimal, Decimal]

    Evaluators for non-constant functions when `tag_count = 0`:
    - `float`: Sequence[float] -> float
    - `complex`: Sequence[complex] -> complex
    - `decimal`: Sequence[Float] -> Float
    - `decimal_complex`: Sequence[ComplexFloat] -> ComplexFloat

    Evaluators for non-constant functions when `tag_count > 0` are generators:
    - `float`: Sequence[Expression] -> (Sequence[float] -> float)
    - `complex`: Sequence[Expression] -> (Sequence[complex] -> complex)
    - `decimal`: Sequence[Expression] -> (Sequence[Float] -> Float)
    - `decimal_complex`: Sequence[Expression] -> (Sequence[ComplexFloat] -> ComplexFloat)
data: str | int | Expression | bytes | list | dict | None = None
    Custom user data to associate with the symbol."#,
            module: Some("symbolica.core"),
            is_async: false,
            deprecated: None,
            type_ignored: None,
            is_overload: true,
            file: "symbolica.rs",
            line: line!(),
            column: column!(),
            index: 1,
        }
}

/// Create a new Symbolica number from an int, a float, or a string.
/// A floating point number is kept as a float with the same precision as the input,
/// but it can also be converted to the smallest rational number given a `relative_error`.
///
/// Examples
/// --------
/// >>> e = N(1) / 2
/// >>> print(e)  # 1/2
///
/// >>> print(N(1/3))
/// >>> print(N(0.33, 0.1))
/// >>> print(N('0.333`3'))
/// >>> print(N(Decimal('0.1234')))
/// 3.3333333333333331e-1
/// 1/3
/// 3.33e-1
/// 1.2340e-1
///
/// Parameters
/// ----------
/// num: int | float | complex | str | Float | ComplexFloat | Decimal
///     The value to convert into a Symbolica number.
/// relative_error: float | None
///     The maximum relative error used when converting floating-point input to a rational number.
#[cfg_attr(
    feature = "python_stubgen",
    gen_stub_pyfunction(module = "symbolica.core")
)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pyfunction(name = "N", signature = (num,relative_error=None))]
fn number_shorthand(
    #[gen_stub(override_type(type_repr = "int | float | complex | str | Float | ComplexFloat | decimal.Decimal", imports = ("decimal")))]
    num: Py<PyAny>,
    relative_error: Option<f64>,
    py: Python,
) -> PyResult<PythonExpression> {
    PythonExpression::num(&PythonExpression::type_object(py), py, num, relative_error)
}

/// Parse a Symbolica expression from a string.
///
/// Examples
/// --------
/// >>> e = E('x^2+y+y*4')
/// >>> print(e)
/// x^2+5*y
///
/// >>> e = E('Cos[test`x] (2+ 3 I)', mode=ParseMode.Mathematica)
/// >>> print(e)
///
/// `cos(test::x)(2+3i)`
///
/// Parameters
/// ----------
/// expr: str
///     An input string. UTF-8 characters are allowed.
/// mode: ParseMode
///     The parsing mode to use. Use `ParseMode.Mathematica` to parse Mathematica expressions.
/// default_namespace: str
///     The default namespace to use when parsing symbols.
///
/// Raises
/// ------
/// ValueError
///     If the input is not a valid expression.
#[cfg_attr(
    feature = "python_stubgen",
    gen_stub_pyfunction(module = "symbolica.core")
)]
#[pyfunction(name = "E", signature = (expr, mode=PythonParseMode::Symbolica, default_namespace=None))]
fn expression_shorthand(
    expr: &str,
    mode: PythonParseMode,
    default_namespace: Option<String>,
    py: Python,
) -> PyResult<PythonExpression> {
    PythonExpression::parse(
        &PythonExpression::type_object(py),
        py,
        expr,
        mode,
        default_namespace,
    )
}

/// Create a new transformer that maps an expression.
#[cfg_attr(
    feature = "python_stubgen",
    gen_stub_pyfunction(module = "symbolica.core")
)]
#[pyfunction(name = "T")]
fn transformer_shorthand() -> PythonTransformer {
    PythonTransformer::new()
}

#[pyfunction(name = "P", signature = (expr, default_namespace=None, modulus = None, power = None, minimal_poly = None, vars = None))]
/// Parse a string to a polynomial, optionally, with the variables and the ordering specified in `vars`.
/// All non-polynomial elements will be converted to new independent variables.
///
/// The coefficients will be converted to finite field elements modulo `modulus`.
/// If on top a `power` is provided, for example `(2, a)`, the polynomial will be converted to the Galois field
/// `GF(modulus^2)` where `a` is the variable of the minimal polynomial of the field.
///
/// If a `minimal_poly` is provided, the Galois field will be created with `minimal_poly` as the minimal polynomial.
///
/// Parameters
/// ----------
/// expr: str
///     The polynomial expression to parse.
/// modulus: int
///     The modulus that defines the finite field.
/// default_namespace: str | None
///     The namespace assumed for unqualified symbols during parsing.
/// power: tuple[int, Expression] | None
///     The extension degree and generator that define the finite field.
/// minimal_poly: Polynomial | None
///     The minimal polynomial that defines the algebraic extension.
/// vars: Sequence[Expression] | None
///     The variables to treat as polynomial variables, in the given order.
fn poly_shorthand(
    expr: &str,
    default_namespace: Option<String>,
    modulus: Option<u64>,
    power: Option<(u16, Symbol)>,
    minimal_poly: Option<PythonPolynomial>,
    vars: Option<Vec<PythonExpression>>,
    py: Python,
) -> PyResult<Py<PyAny>> {
    PythonExpression::parse(
        &PythonExpression::type_object(py),
        py,
        expr,
        PythonParseMode::Symbolica,
        default_namespace,
    )?
    .to_polynomial(modulus, power, minimal_poly, vars, None, py)
}

#[cfg(feature = "python_stubgen")]
submit! {
PyFunctionInfo {
        name: "P",
        parameters: &[
            ParameterInfo {
                name: "poly",
                kind: ParameterKind::PositionalOrKeyword,
                default: ParameterDefault::None,
                type_info: || <&str>::type_input(),
            },
            ParameterInfo {
                name: "default_namespace",
                kind: ParameterKind::PositionalOrKeyword,
                default: ParameterDefault::Expr(NONE_ARG),
                type_info: || <Option<&str>>::type_input(),
            },
            ParameterInfo {
                name: "vars",
                kind: ParameterKind::PositionalOrKeyword,
                default: ParameterDefault::Expr(NONE_ARG),
                type_info: || Option::<Vec<PythonExpression>>::type_input(),
            },
        ],
        r#return: || PythonPolynomial::type_output(),
        doc:
        r#"Parse a string to a polynomial, optionally, with the variable ordering specified in `vars`.
All non-polynomial parts will be converted to new, independent variables.

Parameters
----------
poly: str
    The polynomial expression to parse.
default_namespace: str | None
    The namespace assumed for unqualified symbols during parsing.
vars: Sequence[Expression] | None
    The variables to treat as polynomial variables, in the given order."#,
        module: Some("symbolica.core"),
        is_async: false,
        deprecated: None,
        type_ignored: None,
        is_overload: true,
        file: "symbolica.rs",
        line: line!(),
        column: column!(),
        index: 0,
        }
    }

#[cfg(feature = "python_stubgen")]
submit! {
    PyFunctionInfo {
        name: "P",
        parameters: &[
            ParameterInfo {
                name: "poly",
                kind: ParameterKind::PositionalOrKeyword,
                default: ParameterDefault::None,
                type_info: || <&str>::type_input(),
            },
            ParameterInfo {
                name: "minimal_poly",
                kind: ParameterKind::PositionalOrKeyword,
                default: ParameterDefault::None,
                type_info: || PythonPolynomial::type_input(),
            },
            ParameterInfo {
                name: "default_namespace",
                kind: ParameterKind::PositionalOrKeyword,
                default: ParameterDefault::Expr(NONE_ARG),
                type_info: || <Option<&str>>::type_input(),
            },
            ParameterInfo {
                name: "vars",
                kind: ParameterKind::PositionalOrKeyword,
                default: ParameterDefault::Expr(NONE_ARG),
                type_info: || Option::<Vec<PythonExpression>>::type_input(),
            },
        ],
        r#return: || PythonNumberFieldPolynomial::type_output(),
        doc:
        r#"Parse a string to a polynomial, optionally, with the variables and the ordering specified in `vars`.
All non-polynomial elements will be converted to new independent variables.

The coefficients will be converted to a number field with the minimal polynomial `minimal_poly`.
The minimal polynomial must be a monic, irreducible univariate polynomial.

Parameters
----------
poly: str
    The polynomial expression to parse.
minimal_poly: Polynomial
    The minimal polynomial that defines the algebraic extension.
default_namespace: str | None
    The namespace assumed for unqualified symbols during parsing.
vars: Sequence[Expression] | None
    The variables to treat as polynomial variables, in the given order."#,
        module: Some("symbolica.core"),
        is_async: false,
        deprecated: None,
        type_ignored: None,
        is_overload: true,
        file: "symbolica.rs",
        line: line!(),
        column: column!(),
        index: 1,
    }
}

#[cfg(feature = "python_stubgen")]
submit! {
    PyFunctionInfo {
        name: "P",
        parameters: &[
            ParameterInfo {
                name: "poly",
                kind: ParameterKind::PositionalOrKeyword,
                default: ParameterDefault::None,
                type_info: || <&str>::type_input(),
            },
            ParameterInfo {
                name: "modulus",
                kind: ParameterKind::PositionalOrKeyword,
                default: ParameterDefault::None,
                type_info: || usize::type_input(),
            },
            ParameterInfo {
                name: "power",
                kind: ParameterKind::PositionalOrKeyword,
                default: ParameterDefault::Expr(NONE_ARG),
                type_info: || Option::<(usize, PythonExpression)>::type_input(),
            },
            ParameterInfo {
                name: "default_namespace",
                kind: ParameterKind::PositionalOrKeyword,
                default: ParameterDefault::Expr(NONE_ARG),
                type_info: || <Option<&str>>::type_input(),
            },
            ParameterInfo {
                name: "minimal_poly",
                kind: ParameterKind::PositionalOrKeyword,
                default: ParameterDefault::Expr(NONE_ARG),
                type_info: || Option::<PythonPolynomial>::type_input(),
            },
            ParameterInfo {
                name: "vars",
                kind: ParameterKind::PositionalOrKeyword,
                default: ParameterDefault::Expr(NONE_ARG),
                type_info: || Option::<Vec<PythonExpression>>::type_input(),
            },
        ],
        r#return: || PythonFiniteFieldPolynomial::type_output(),
        doc:
        r#"Parse a string to a polynomial, optionally, with the variables and the ordering specified in `vars`.
All non-polynomial elements will be converted to new independent variables.

The coefficients will be converted to finite field elements modulo `modulus`.
If on top a `power` is provided, for example `(2, a)`, the polynomial will be converted to the Galois field
`GF(modulus^2)` where `a` is the variable of the minimal polynomial of the field.

If a `minimal_poly` is provided, the Galois field will be created with `minimal_poly` as the minimal polynomial.

Parameters
----------
poly: str
    The polynomial expression to parse.
modulus: int
    The modulus that defines the finite field.
default_namespace: str | None
    The namespace assumed for unqualified symbols during parsing.
power: tuple[int, Expression] | None
    The extension degree and generator that define the finite field.
minimal_poly: Polynomial | None
    The minimal polynomial that defines the algebraic extension.
vars: Sequence[Expression] | None
    The variables to treat as polynomial variables, in the given order."#,
        module: Some("symbolica.core"),
        is_async: false,
        deprecated: None,
        type_ignored: None,
        is_overload: true,
        file: "symbolica.rs",
        line: line!(),
        column: column!(),
        index: 2,
    }
}
