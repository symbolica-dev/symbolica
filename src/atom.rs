//! Defines the core structures and functions for handling general mathematical expressions.
//!
//! This module provides the core functionality for representing and manipulating mathematical symbols and expressions.
//! It includes definitions for various types of atoms (numbers, variables, functions, etc.), as well as utilities for
//! parsing, printing, and transforming these expressions.
//!
//! # Examples
//!
//! Parse a new expression and expand it:
//!
//! ```
//! use symbolica::prelude::*;
//!
//! let a = parse!("(x+1)^2");
//! let b = a.expand();
//! let r = parse!("x^2+2x+1");
//! assert_eq!(b, r);
//! ```
//!
//! Create a new symbol and use it in an expression:
//!
//! ```
//! use symbolica::prelude::*;
//!
//! let x = symbol!("x");
//! let expr = Atom::var(x) + 1;
//! let p = parse!("x + 1");
//! assert_eq!(expr, p);
//! ```
//!
//! Define a function with attributes and use it in an expression:
//!
//! ```
//! use symbolica::prelude::*;
//!
//! let f = symbol!("f"; Symmetric);
//! let expr = function!(f, 3, 2) + (1, 4);
//! let p = parse!("f(2,3) + 1/4");
//! assert_eq!(expr, p);
//! ```
mod alias;
mod coefficient;
mod core;
mod properties;
pub mod representation;
mod zero_test;

use ahash::{HashMap, HashSet};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use numerica::domains::float::Float;
use once_cell::sync::OnceCell;
use smartstring::{LazyCompact, SmartString};

use crate::{
    coefficient::Coefficient,
    domains::{Ring, Set, atom::AtomField, float::Complex, integer::Integer, rational::Rational},
    evaluate::ExternalFunction,
    parser::{ParseSettings, Token},
    poly::series::Series,
    printer::{
        AnsiWrap, CustomPrint, PrintFragment, PrintFunction, PrintOutput, RegisteredDisplay,
        RenderExt,
        legacy::{PrintOptions, PrintState},
    },
    state::{CustomFunctionDefinitionKeys, RecycledAtom, State, StateMap, SymbolData, Workspace},
    transformer::StatsOptions,
    utils::{BorrowedOrOwned, Settable},
    warn,
};

use std::{
    any::{Any, TypeId},
    borrow::{Borrow, Cow},
    cmp::Ordering,
    hash::Hash,
    io::{Read, Write},
    ops::DerefMut,
};

pub use self::alias::{AliasedAtom, AliasedAtomPrinter};
pub use self::core::AtomCore;
pub use self::representation::{
    Add, AddView, CompactAtomView, Fun, InlineNum, InlineVar, KeyLookup, ListIterator, ListSlice,
    Mul, MulView, Num, NumView, Pow, PowView, Var, VarView,
};
use self::representation::{FunView, RawAtom};
pub use self::zero_test::ZeroTestSettings;
pub use crate::{
    evaluate::EvaluationError,
    poly::{PolynomialConversionError, series::SeriesError},
    tensors::TensorCanonicalizationError,
};

/// A symbol with a namespace, and optional positional data (file and line) of its definition.
/// Can be created with the [wrap_symbol!](crate::wrap_symbol) macro or by converting from a string that is
/// written as `namespace::symbol`.
#[derive(Clone)]
pub struct NamespacedSymbol {
    /// The namespace containing the symbol.
    pub namespace: Cow<'static, str>,
    /// The fully qualified symbol name, including its namespace.
    pub symbol: Cow<'static, str>,
    /// The source file of the definition, or an empty string when unavailable.
    pub file: Cow<'static, str>,
    /// The source line of the definition, or zero when unavailable.
    pub line: usize,
}

impl NamespacedSymbol {
    /// Parse a string into a namespaced symbol.
    /// Panics if input does not contain a symbol in the format `namespace::symbol`.
    pub fn parse(s: &str) -> NamespacedSymbol {
        let (namespace, _partial_symbol) = s.rsplit_once("::").unwrap_or_else(|| {
            panic!("Input {s} does not contain a symbol in the format `namespace::symbol`.")
        });

        NamespacedSymbol {
            namespace: namespace.to_string().into(),
            symbol: s.to_string().into(),
            file: "".into(),
            line: 0,
        }
    }

    /// Parse a string into a namespaced symbol.
    pub fn try_parse<S: AsRef<str>>(s: S) -> Option<NamespacedSymbol> {
        let (namespace, _partial_symbol) = s.as_ref().rsplit_once("::")?;
        Some(NamespacedSymbol {
            namespace: namespace.to_string().into(),
            symbol: s.as_ref().to_string().into(),
            file: "".into(),
            line: 0,
        })
    }

    /// Parse a string into a namespaced symbol.
    pub fn try_parse_lit(s: &'static str) -> Option<NamespacedSymbol> {
        let (namespace, _partial_symbol) = s.rsplit_once("::")?;
        Some(NamespacedSymbol {
            namespace: namespace.into(),
            symbol: s.into(),
            file: "".into(),
            line: 0,
        })
    }
}

impl TryFrom<&str> for NamespacedSymbol {
    type Error = String;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        NamespacedSymbol::try_parse(value).ok_or_else(|| {
            format!("Input {value} does not contain a symbol in the format `namespace::symbol`.")
        })
    }
}

/// Wrap a symbol with the current namespace and positional data (file and line).
/// Use [symbol] or [parse] instead.
#[doc(hidden)]
#[macro_export]
macro_rules! wrap_symbol {
    ($e:literal) => {{
        if let Some(mut s) = $crate::atom::NamespacedSymbol::try_parse_lit($e) {
            s.file = file!().into();
            s.line = line!() as usize;
            s
        } else {
            let ns = if $crate::state::State::is_builtin(&$e) {
                "symbolica"
            } else {
                $crate::namespace!()
            };
            $crate::atom::NamespacedSymbol {
                symbol: format!("{}::{}", ns, $e).into(),
                namespace: ns.into(),
                file: file!().into(),
                line: line!() as usize,
            }
        }
    }};
    ($e:expr) => {{
        if let Some(mut s) = $crate::atom::NamespacedSymbol::try_parse($e) {
            s.file = file!().into();
            s.line = line!() as usize;
            s
        } else {
            let ns = if $crate::state::State::is_builtin(&$e) {
                "symbolica"
            } else {
                $crate::namespace!()
            };
            $crate::atom::NamespacedSymbol {
                symbol: format!("{}::{}", ns, $e).into(),
                namespace: ns.into(),
                file: file!().into(),
                line: line!() as usize,
            }
        }
    }};
}

/// A string representation of an expression with a namespace, and optional positional data (file and line).
/// Can be created with the [wrap_input!](crate::wrap_input) macro.
pub struct DefaultNamespace<T> {
    /// The default namespace for unqualified symbols in the input.
    pub namespace: Cow<'static, str>,
    /// The expression input to parse.
    pub data: T,
    /// The source file of the input, or an empty string when unavailable.
    pub file: Cow<'static, str>,
    /// The source line of the input, or zero when unavailable.
    pub line: usize,
}

impl<T> DefaultNamespace<T> {
    /// Parse a string into a namespaced string, not checking if the name is built-in.
    pub(crate) fn attach_namespace_no_builtin(&self, s: &str) -> NamespacedSymbol {
        if let Some(mut s) = NamespacedSymbol::try_parse(s) {
            s.file = self.file.clone();
            s.line = self.line;
            s
        } else {
            NamespacedSymbol {
                symbol: format!("{}::{}", self.namespace, s).into(),
                namespace: self.namespace.clone(),
                file: self.file.clone(),
                line: self.line,
            }
        }
    }

    /// Parse a string into a namespaced string.
    pub fn attach_namespace(&self, s: &str) -> NamespacedSymbol {
        if let Some(mut s) = NamespacedSymbol::try_parse(s) {
            s.file = self.file.clone();
            s.line = self.line;
            s
        } else if State::is_builtin(s) {
            NamespacedSymbol {
                symbol: format!("symbolica::{}", s).into(),
                namespace: "symbolica".into(),
                file: self.file.clone(),
                line: self.line,
            }
        } else {
            NamespacedSymbol {
                symbol: format!("{}::{}", self.namespace, s).into(),
                namespace: self.namespace.clone(),
                file: self.file.clone(),
                line: self.line,
            }
        }
    }
}

#[doc(hidden)]
#[macro_export]
macro_rules! wrap_input {
    ($e:expr) => {
        $crate::atom::DefaultNamespace {
            data: $e,
            namespace: $crate::namespace!().into(),
            file: file!().into(),
            line: line!() as usize,
        }
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! with_default_namespace {
    ($e:expr, $namespace: expr) => {
        $crate::atom::DefaultNamespace {
            data: $e,
            namespace: $namespace.into(),
            file: file!().into(),
            line: line!() as usize,
        }
    };
}

/// Get the current namespace, based on the location of the macro invocation.
#[macro_export]
macro_rules! namespace {
    () => {{ env!("CARGO_CRATE_NAME") }};
}

/// Hide the current namespace when printing an atom.
#[macro_export]
macro_rules! hide_namespace {
    ($e:expr) => {
        $crate::atom::AtomCore::printer(
            &$e,
            $crate::printer::legacy::PrintOptions {
                hide_namespace: Some($crate::namespace!().into()),
                ..$crate::printer::legacy::PrintOptions::new()
            },
        )
    };
}

/// A function that is called after normalization of the arguments.
/// Additional modifications on `view` can be made and the result
/// can be written into `out`.
/// If no further normalization is needed, `out` must be left untouched.
///
/// # Examples
///
/// ```
/// use symbolica::atom::{Atom, AtomView, NormalizationFunction};
///
/// let normalize_fn: NormalizationFunction = Box::new(|view, out| {
///     // Example normalization logic
///     if view.is_zero() {
///         out.to_num(0);
///     }
/// });
/// ```
pub type NormalizationFunction = Box<dyn Fn(AtomView, &mut Settable<Atom>) + Send + Sync>;

/// A function that is called when a derivative of its arguments gets taken.
/// The argument index to derive is specified in `arg`.
/// If the default derivative should be taken, do not modify `out`.
/// Otherwise, set the `out` argument to the normalized value.
///
/// # Examples
///
/// ```
/// use symbolica::atom::{Atom, DerivativeFunction};
///
/// let derivative_fn: DerivativeFunction = Box::new(|view, arg, out| {
///     // Example derivative logic for a transparent function
///     out.to_num(1);
/// });
/// ```
pub type DerivativeFunction = Box<dyn Fn(AtomView, usize, &mut Settable<Atom>) + Send + Sync>;

/// A custom Laurent-series transform for a function near a singular argument value.
/// The callback receives the local Puiseux series of the function arguments.
/// It should return a pair `(singular_factor, regularized_expression)` where the singular factor
/// captures the full local divergence and the regularized expression can be Taylor expanded.
/// If the default expansion should be used, return `None`.
///
/// # Examples
///
/// ```
/// use symbolica::{atom::{Atom, AtomCore}, parse, symbol};
/// let inv = symbol!("inv", series = |args| {
///     Some((Atom::Zero, args[0].rpow((-1).into()).unwrap().to_atom()))
/// });
/// let s = parse!("inv(1/t)").series(symbol!("t"), 0, 0).unwrap();
/// assert_eq!(s.to_atom(), 0);
/// ```
pub type SeriesExpansionFunction =
    dyn for<'a> Fn(&'a [Series<AtomField>]) -> Option<(Atom, Atom)> + Send + Sync;

/// Numeric evaluation implementations for a symbol.
///
/// It can hold implementations for multiple numeric domains, such as `f64`,
/// `Complex<f64>`, `Float`, or `Complex<Float>` an will automatically try to losslessly cast
/// values from other domains if an implementation is not provided.
///
/// Leading arguments can be flagged as tags. For example, `bessel_j(2, x)`
/// has `2` as a tag.
///
/// Register tagless implementations with [`EvaluationInfo::register`], and register tagged implementations with
/// [`EvaluationInfo::register_tagged`].
///
/// Constants that do not have numeric arguments should use [`EvaluationInfo::constant`]
/// so the requested arbitrary precision can be passed explicitly.
///
/// # Examples
///
/// Register a tagless function:
/// ```
/// use symbolica::prelude::*;
///
/// let _ = symbol!(
///     "double",
///     eval = EvaluationInfo::new().register(|args: &[f64]| 2.0 * args[0])
/// );
/// ```
///
/// Register a tagged function. Here the first symbolic argument is interpreted as a
/// tag when creating the numeric callable:
/// ```
/// use symbolica::{atom::{AtomCore, AtomView, EvaluationInfo, EvalFn}, symbol};
///
/// let _ = symbol!(
///     "scale",
///     eval = EvaluationInfo::new().with_tags(1).register_tagged(
///         |tags: &[AtomView]| -> EvalFn<f64> {
///             if tags[0] == 1 {
///                 Box::new(move |args: &[f64]| args[0]) // meters
///             } else {
///                 Box::new(move |args: &[f64]| args[0] * 1.093613) //yards
///             }
///         }
///     )
/// );
/// ```
///
/// Register an arbitrary-precision constant:
/// ```
/// use symbolica::prelude::*;
///
/// let _ = symbol!(
///     "e",
///     eval = EvaluationInfo::constant(|_tags, prec| Ok(Float::new(prec).e().into()))
/// );
/// ```
pub struct EvaluationInfo {
    /// The number of symbolic arguments that are interpreted as tags.
    tag_count: usize,
    /// A precision-aware evaluator for constants, where no numeric arguments exist to carry precision.
    constant_eval: Option<ErasedConstantEval>,
    /// A cached double-precision value for the constant evaluation, if the symbol has no tags.
    constant_eval_cache: OnceCell<Complex<Float>>,
    /// A fallible evaluator preserving numerical uncertainty at fixed working precision.
    tracked_eval: Option<TrackedEvalFn>,
    /// A map from the evaluation result type to either a direct tagless implementation or a tagged generator.
    eval_fns: HashMap<TypeId, ErasedEvalFn>,
    /// Factories keyed by the ring type, not its element type.
    ring_fns: HashMap<TypeId, Box<dyn Any + Send + Sync>>,
    /// C++ source, or a generator for tag-dependent C++ source.
    cpp: Option<CppCode>,
}

/// A boxed numerical implementation of an external symbolic function.
pub type EvalFn<T> = Box<dyn ExternalFunction<T>>;
type RingEvalFactory<R> =
    Box<dyn Fn(&R, &[AtomView]) -> Result<EvalFn<<R as Set>::Element>, String> + Send + Sync>;
type ErasedConstantEval =
    Box<dyn Fn(&[AtomView], u32) -> Result<Complex<Float>, String> + Send + Sync>;
type TrackedEvalFn = Box<
    dyn Fn(
            &[AtomView],
            &[numerica::domains::float::TrackedComplex],
            u32,
        ) -> Result<numerica::domains::float::TrackedComplex, String>
        + Send
        + Sync,
>;
type ErasedTaggedEvalGen = Box<dyn Fn(&[AtomView]) -> Box<dyn Any> + Send + Sync>;

enum CppCode {
    Snippet(String),
    Generated(Box<dyn Fn(&str, &[AtomView]) -> String + Send + Sync>),
}

enum ErasedEvalFn {
    Direct(Box<dyn Any + Send + Sync>),
    Tagged(ErasedTaggedEvalGen),
}

impl EvaluationInfo {
    /// Create a new tagless `EvaluationInfo` with no evaluators.
    ///
    /// This is the starting point for ordinary functions. Register direct tagless
    /// implementations with [`EvaluationInfo::register`]. If the function has
    /// leading symbolic tags, call [`EvaluationInfo::with_tags`] and then use
    /// [`EvaluationInfo::register_tagged`].
    ///
    /// For constants, prefer [`EvaluationInfo::constant`] instead.
    pub fn new() -> Self {
        Self {
            tag_count: 0,
            constant_eval: None,
            constant_eval_cache: OnceCell::new(),
            tracked_eval: None,
            eval_fns: HashMap::default(),
            ring_fns: HashMap::default(),
            cpp: None,
        }
    }

    /// Create a new tagless `EvaluationInfo` with a precision-aware constant evaluator.
    ///
    /// The callback receives the symbolic tags, if any, and the requested binary
    /// precision. For tagless constants, the double-precision value is cached after
    /// the first request at precision 53.
    ///
    /// Use [`EvaluationInfo::with_tags`] after this constructor for tagged constants.
    pub fn constant(
        f: impl Fn(&[AtomView], u32) -> Result<Complex<Float>, String> + Send + Sync + 'static,
    ) -> Self {
        Self {
            tag_count: 0,
            constant_eval: Some(Box::new(f)),
            constant_eval_cache: OnceCell::new(),
            tracked_eval: None,
            eval_fns: HashMap::default(),
            ring_fns: HashMap::default(),
            cpp: None,
        }
    }

    /// Set the number of leading symbolic function arguments that are interpreted as tags.
    ///
    /// Tagged arguments are not passed to the numeric evaluator as numeric values.
    /// Instead, they are passed once to a [`EvaluationInfo::register_tagged`] generator,
    /// which returns the numeric callable for the remaining arguments.
    ///
    /// `EvaluationInfo::new()` defaults to zero tags.
    pub fn with_tags(mut self, num_tags: usize) -> Self {
        self.tag_count = num_tags;
        if num_tags > 0 {
            self.constant_eval_cache = OnceCell::new();
        }
        self
    }

    /// Return the number of leading symbolic arguments interpreted as tags.
    pub fn get_tag_count(&self) -> usize {
        self.tag_count
    }

    /// Attach a C++ snippet that defines this external function for exported code.
    ///
    /// The snippet is inserted verbatim into C++ output when an evaluator exports a
    /// call to this symbol as an external function. It should define a function
    /// with the exported name, which is derived from the symbol's ASCII name.
    pub fn with_cpp(mut self, snippet: impl Into<String>) -> Self {
        self.cpp = Some(CppCode::Snippet(snippet.into()));
        self
    }

    /// Generate a C++ definition for each exported specialization of this function.
    ///
    /// The callback receives the exported C++ function name and the leading symbolic
    /// tags. It should return source defining that function, with the tags embedded
    /// in its body; only numeric arguments are passed at evaluation time.
    /// The generated source is inserted verbatim, just like [`Self::with_cpp`].
    /// Calling this method replaces any previously attached snippet or generator.
    pub fn with_cpp_generator(
        mut self,
        generator: impl Fn(&str, &[AtomView]) -> String + Send + Sync + 'static,
    ) -> Self {
        self.cpp = Some(CppCode::Generated(Box::new(generator)));
        self
    }

    /// Return the attached fixed C++ snippet, if any. Generators are not invoked.
    pub fn get_cpp(&self) -> Option<&str> {
        match self.cpp.as_ref()? {
            CppCode::Snippet(snippet) => Some(snippet),
            CppCode::Generated(_) => None,
        }
    }

    pub(crate) fn has_cpp_generator(&self) -> bool {
        matches!(self.cpp, Some(CppCode::Generated(_)))
    }

    /// Return the C++ source for a particular exported name and set of tags.
    pub fn generate_cpp(&self, name: &str, tags: &[AtomView]) -> Option<Cow<'_, str>> {
        Some(match self.cpp.as_ref()? {
            CppCode::Snippet(snippet) => Cow::Borrowed(snippet),
            CppCode::Generated(generator) => Cow::Owned(generator(name, tags)),
        })
    }

    /// Return true if a precision-aware constant evaluator is registered.
    pub fn has_constant_evaluator(&self) -> bool {
        self.constant_eval.is_some()
    }

    /// Register a tagless numeric implementation for type `T`.
    ///
    /// The callable receives only numeric arguments and returns a value of the same
    /// numeric domain. Use this for ordinary functions whose implementation does
    /// not depend on symbolic tags.
    ///
    /// Multiple implementations for different numeric domains may be registered on
    /// the same `EvaluationInfo`.
    pub fn register<T: 'static>(mut self, f: impl ExternalFunction<T> + 'static) -> Self {
        let f: EvalFn<T> = Box::new(f);
        self.eval_fns.insert(
            TypeId::of::<T>(),
            ErasedEvalFn::Direct(Box::new(f) as Box<dyn Any + Send + Sync>),
        );
        self
    }

    /// Register a callback factory for [crate::evaluate::ExpressionEvaluator::into_ring_evaluator].
    /// The factory receives the chosen ring and the symbolic tags set by [Self::with_tags].
    /// It can reject unsupported rings or tags. The returned function receives the remaining
    /// arguments as ring elements. Calls with only numeric literals, including calls with no
    /// arguments, are evaluated during mapping.
    ///
    /// ```
    /// use symbolica::{atom::EvaluationInfo, domains::finite_field::Zp64, prelude::*};
    /// let _ = symbol!("square_mod", eval = EvaluationInfo::new().register_ring::<Zp64>(
    ///     |field, _| {
    ///         let field = field.clone();
    ///         Ok(Box::new(move |args| field.pow(&args[0], 2)))
    ///     }
    /// ));
    /// let field = Zp64::new(17);
    /// let mut evaluator = parse!("square_mod(x) + square_mod(3)")
    ///     .evaluator(&[parse!("x")]).build().unwrap().into_ring_evaluator(&field).unwrap();
    /// assert_eq!(evaluator.evaluate_single(&[field.nth(4.into())]),
    ///            field.nth(8.into()));
    /// ```
    pub fn register_ring<R: Ring + 'static>(
        mut self,
        f: impl Fn(&R, &[AtomView]) -> Result<EvalFn<R::Element>, String> + Send + Sync + 'static,
    ) -> Self {
        let factory: RingEvalFactory<R> = Box::new(f);
        self.ring_fns.insert(TypeId::of::<R>(), Box::new(factory));
        self
    }

    pub(crate) fn ring_evaluator<R: Ring + 'static>(
        &self,
        ring: &R,
        tags: &[AtomView],
    ) -> Option<Result<EvalFn<R::Element>, String>> {
        let factory = self
            .ring_fns
            .get(&TypeId::of::<R>())?
            .downcast_ref::<RingEvalFactory<R>>()?;
        Some(factory(ring, tags))
    }

    /// Register a fallible, precision-aware evaluator that retains numerical errors.
    ///
    /// The leading symbolic tags selected by [`Self::with_tags`] are passed
    /// unchanged. The remaining arguments carry their own uncertainty; raising
    /// the working precision must never erase it. This callback is used by
    /// [`AtomCore::evaluate_tracked`] for both functions and constants, and is
    /// independent of the ordinary center-only evaluation callbacks.
    pub fn register_tracked(
        mut self,
        f: impl Fn(
            &[AtomView],
            &[numerica::domains::float::TrackedComplex],
            u32,
        ) -> Result<numerica::domains::float::TrackedComplex, String>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        self.tracked_eval = Some(Box::new(f));
        self
    }

    /// Whether this symbol has an uncertainty-preserving numerical evaluator.
    pub fn has_tracked_evaluator(&self) -> bool {
        self.tracked_eval.is_some()
    }

    /// Evaluate with the registered tracked callback, without retrying precision.
    pub fn evaluate_tracked(
        &self,
        tags: &[AtomView],
        arguments: &[numerica::domains::float::TrackedComplex],
        working_bits: u32,
    ) -> Result<numerica::domains::float::TrackedComplex, String> {
        self.tracked_eval
            .as_ref()
            .ok_or_else(|| "No uncertainty-preserving evaluator registered".to_owned())?(
            tags,
            arguments,
            working_bits,
        )
    }

    /// Register a tagged numeric implementation generator for type `T`.
    ///
    /// The generator receives the symbolic tags and must return the numeric callable
    /// for the non-tag arguments. Use this when the function has leading symbolic
    /// arguments that specialize the evaluator, such as an integer order.
    ///
    /// Set the number of tags with [`EvaluationInfo::with_tags`].
    pub fn register_tagged<T: 'static>(
        mut self,
        f: impl Fn(&[AtomView]) -> EvalFn<T> + Send + Sync + 'static,
    ) -> Self {
        self.eval_fns.insert(
            TypeId::of::<T>(),
            ErasedEvalFn::Tagged(Box::new(move |tags| Box::new(f(tags)) as Box<dyn Any>)),
        );
        self
    }

    /// Evaluate a precision-aware constant.
    ///
    /// This is used internally by numeric evaluation. It calls the evaluator installed
    /// by [`EvaluationInfo::constant`], passing the symbolic tags and requested binary
    /// precision.
    pub fn evaluate_constant(
        &self,
        tags: &[AtomView],
        precision: u32,
    ) -> Result<Complex<Float>, String> {
        if precision == 53
            && self.tag_count == 0
            && let Some(eval) = &self.constant_eval
        {
            if let Some(v) = self.constant_eval_cache.get() {
                return Ok(v.clone());
            }

            // Evaluate outside of the cell, so that a slow or re-entrant evaluator
            // (e.g. a Python callback that needs the interpreter, or one that refers
            // to its own constant) cannot block or deadlock other threads.
            // Only a successful value is cached, so errors leave the cell empty.
            let result = eval(&[], 53)?;
            let _ = self.constant_eval_cache.set(result);
            return Ok(self.constant_eval_cache.get().unwrap().clone());
        }

        if let Some(eval) = &self.constant_eval {
            return eval(tags, precision);
        };

        Err("No precision-aware constant evaluator registered".to_owned())
    }

    /// Resolve the numeric evaluator for type `T` and the given symbolic tags.
    ///
    /// For tagless registrations, the direct callable is returned. For tagged
    /// registrations, this calls the registered generator with `tags` and returns
    /// the generated callable.
    pub fn get_evaluator<T: 'static>(&self, tags: &[AtomView]) -> Option<EvalFn<T>> {
        match self.eval_fns.get(&TypeId::of::<T>())? {
            ErasedEvalFn::Direct(boxed) => Some(
                boxed
                    .downcast_ref::<EvalFn<T>>()
                    .expect("stored eval function had the wrong concrete type")
                    .clone(),
            ),
            ErasedEvalFn::Tagged(erased) => {
                let boxed = erased(tags);
                Some(
                    *boxed
                        .downcast::<EvalFn<T>>()
                        .expect("stored eval generator had the wrong concrete type"),
                )
            }
        }
    }
}

/// Keys for the extended symbol data map.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum UserDataKey {
    /// A small integer value.
    Integer(i64),
    /// A string value.
    String(String),
    /// An expression.
    Atom(Atom),
}

/// Structured data associated with a symbol that can be used for custom behavior.
/// For example, for a symbol representing an index, the structure can store the dimension
/// or representation of the index.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UserData {
    /// No additional data.
    None,
    /// A small integer value.
    Integer(i64),
    /// A string value.
    String(String),
    /// An expression.
    Atom(Atom),
    /// A list of extended symbol data.
    List(Vec<UserData>),
    /// A map from extended symbol data to extended symbol data.
    Map(HashMap<UserDataKey, UserData>),
    /// A serialized byte array.
    Serialized(Vec<u8>),
}

impl UserData {
    /// Returns all symbols used in this user data, including those from nested atoms and lists.
    pub fn get_symbols(&self, symbols: &mut HashSet<Symbol>) {
        match self {
            UserData::Atom(atom) => {
                atom.as_view().get_all_symbols_impl(true, symbols);
            }
            UserData::List(list) => {
                for item in list {
                    item.get_symbols(symbols);
                }
            }
            UserData::Map(map) => {
                for (key, item) in map {
                    if let UserDataKey::Atom(atom) = key {
                        atom.as_view().get_all_symbols_impl(true, symbols);
                    }
                    item.get_symbols(symbols);
                }
            }
            _ => {}
        }
    }

    /// Rename all symbols in this user data using the given state map.
    pub(crate) fn rename_symbols(self, state_map: &StateMap) -> Self {
        match self {
            UserData::Atom(atom) => UserData::Atom(atom.as_view().rename(state_map)),
            UserData::List(list) => UserData::List(
                list.into_iter()
                    .map(|item| item.rename_symbols(state_map))
                    .collect(),
            ),
            UserData::Map(map) => UserData::Map(
                map.into_iter()
                    .map(|(key, item)| {
                        if let UserDataKey::Atom(atom) = key {
                            (
                                UserDataKey::Atom(atom.as_view().rename(state_map)),
                                item.rename_symbols(state_map),
                            )
                        } else {
                            (key, item.rename_symbols(state_map))
                        }
                    })
                    .collect(),
            ),
            x => x,
        }
    }
}

/// Attributes that can be assigned to symbols.
#[derive(Debug, Clone, PartialEq)]
pub enum SymbolAttribute {
    /// The function is symmetric.
    Symmetric,
    /// The function is antisymmetric.
    Antisymmetric,
    /// The function is cyclesymmetric.
    Cyclesymmetric,
    /// The function is linear.
    Linear,
    /// The function is flat (associative). A flat function removes nesting.
    Flat,
    /// The symbol represents a scalar. It will be moved out of linear functions.
    Scalar,
    /// The symbol represents a real number.
    Real,
    /// The symbol represents an integer.
    Integer,
    /// The symbol represents a positive number.
    Positive,
}

/// A symbol, for example the name of a variable or the name of a function,
/// together with its properties.
///
/// Every symbol has a namespace, which is either assigned explicitly
/// as `namespace::symbol` or is assigned by the [symbol!](crate::symbol) or
/// [parse!](crate::parse) macros based on the location of the macro invocation.
///
/// # Examples
///
/// ```
/// use symbolica::prelude::*;
///
/// let x = symbol!("x");
/// let (x, y) = symbol!("x", "y");
/// let f = symbol!("f"; Symmetric);
/// ```
#[derive(Copy, Clone, Eq)]
pub struct Symbol {
    id: u32,
    wildcard_level: u8,
    is_symmetric: bool,
    is_antisymmetric: bool,
    is_cyclesymmetric: bool,
    is_linear: bool,
    is_flat: bool,
    is_scalar: bool,
    is_real: bool,
    is_integer: bool,
    is_positive: bool,
}

#[cfg(feature = "serde")]
impl serde::Serialize for Symbol {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut data = vec![];
        self.export(&mut data).map_err(serde::ser::Error::custom)?;
        data.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Symbol {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let data = Vec::<u8>::deserialize(deserializer)?;
        let mut source = data.as_slice();
        let symbol = Symbol::import(&mut source)
            .map_err(|e| serde::de::Error::custom(format!("Failed to deserialize Symbol: {e}")))?;
        if !source.is_empty() {
            return Err(serde::de::Error::custom(
                "Trailing data in serialized Symbol",
            ));
        }
        Ok(symbol)
    }
}

#[cfg(feature = "bincode")]
impl bincode::Encode for Symbol {
    fn encode<E: bincode::enc::Encoder>(
        &self,
        encoder: &mut E,
    ) -> Result<(), bincode::error::EncodeError> {
        let mut data = vec![];
        self.export(&mut data)
            .map_err(|e| bincode::error::EncodeError::OtherString(e.to_string()))?;
        bincode::Encode::encode(&data, encoder)
    }
}

#[cfg(feature = "bincode")]
impl<Context> bincode::Decode<Context> for Symbol {
    fn decode<D: bincode::de::Decoder<Context = Context>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        let v: Vec<u8> = bincode::Decode::decode(decoder)?;
        Symbol::import(&mut v.as_slice())
            .map_err(|e| bincode::error::DecodeError::OtherString(e.to_string()))
    }
}

#[cfg(feature = "bincode")]
impl<'de, C> bincode::de::BorrowDecode<'de, C> for Symbol {
    fn borrow_decode<D: bincode::de::BorrowDecoder<'de, Context = C>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        let v: Vec<u8> = bincode::Decode::decode(decoder)?;
        Symbol::import(&mut v.as_slice())
            .map_err(|e| bincode::error::DecodeError::OtherString(e.to_string()))
    }
}

impl Ord for Symbol {
    fn cmp(&self, other: &Self) -> Ordering {
        self.id.cmp(&other.id)
    }
}

impl PartialOrd for Symbol {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl std::hash::Hash for Symbol {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.id.hash(state);
    }
}

impl PartialEq for Symbol {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl std::fmt::Debug for Symbol {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if f.alternate() {
            let data = self.get_global_data();
            write!(
                f,
                "Symbol(name: {}, id: {}, attributes: {:?}, tags: {:?})",
                data.name,
                self.id,
                self.get_attributes(),
                data.tags
            )
        } else {
            self.format(&PrintOptions::file(), PrintState::default(), f)
        }
    }
}

impl std::fmt::Display for Symbol {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render().fmt(f)
    }
}

impl<T: AtomCore> PartialEq<T> for Symbol {
    fn eq(&self, other: &T) -> bool {
        match other.as_atom_view() {
            AtomView::Var(v) => self.get_id() == v.get_symbol_id(),
            _ => false,
        }
    }
}

/// A builder for creating symbols with optional attributes.
pub struct SymbolBuilder {
    symbol: NamespacedSymbol,
    attributes: Option<Cow<'static, [SymbolAttribute]>>,
    tags: Vec<String>,
    aliases: Vec<String>,
    normalization_function: Option<NormalizationFunction>,
    print_function: Option<CustomPrint>,
    display: Option<PrintFragment>,
    derivative_function: Option<DerivativeFunction>,
    series_function: Option<Box<SeriesExpansionFunction>>,
    evaluation_function: Option<EvaluationInfo>,
    custom_function_keys: CustomFunctionDefinitionKeys,
    generator: Option<Box<dyn Fn(&[Symbol], SymbolBuilder) -> SymbolBuilder + Send + Sync>>,
    user_data: Option<UserData>,
}

impl SymbolBuilder {
    /// Create a new symbol builder with the given name and namespace.
    /// Use the [symbol!](crate::symbol) macro instead to define symbols with the current namespace.
    pub fn new(symbol: NamespacedSymbol) -> Self {
        SymbolBuilder {
            symbol,
            attributes: None,
            tags: vec![],
            aliases: vec![],
            normalization_function: None,
            print_function: None,
            display: None,
            derivative_function: None,
            series_function: None,
            evaluation_function: None,
            custom_function_keys: CustomFunctionDefinitionKeys::default(),
            generator: None,
            user_data: None,
        }
    }

    /// Set symbol attributes.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::{atom::{SymbolBuilder, SymbolAttribute}, wrap_symbol};
    ///
    /// let f = SymbolBuilder::new(wrap_symbol!("f")).with_attributes(&[SymbolAttribute::Symmetric]).build().unwrap();
    /// ```
    pub fn with_attributes(
        mut self,
        attributes: impl Into<Cow<'static, [SymbolAttribute]>>,
    ) -> Self {
        self.attributes = Some(attributes.into());
        self
    }

    /// Set symbol tag. The tag must contain a namespace.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::{atom::{SymbolBuilder, SymbolAttribute}, wrap_symbol};
    ///
    /// let f = SymbolBuilder::new(wrap_symbol!("f")).with_tags(["tag::real"]).build().unwrap();
    /// ```
    pub fn with_tags<T: AsRef<[U]>, U: AsRef<str>>(mut self, tags: T) -> Self {
        self.tags = tags.as_ref().iter().map(|x| x.as_ref().into()).collect();
        self
    }

    /// Set symbol aliases. All aliases will refer to the same symbol.
    /// Aliases must satisfy the same namespace and name rules as symbols.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::{atom::{SymbolBuilder, SymbolAttribute}, wrap_symbol};
    ///
    /// let f = SymbolBuilder::new(wrap_symbol!("f")).with_aliases(["alias1", "alias2"]).build().unwrap();
    /// ```
    pub fn with_aliases<T: AsRef<[U]>, U: AsRef<str>>(mut self, aliases: T) -> Self {
        self.aliases = aliases.as_ref().iter().map(|x| x.as_ref().into()).collect();
        self
    }

    /// ```
    /// use symbolica::{atom::{AtomView, SymbolBuilder}, wrap_symbol};
    ///
    /// let f = SymbolBuilder::new(wrap_symbol!("f")).with_normalization_function(|view, out| {
    ///     // Example normalization logic that sets odd-length function to 0
    ///     if let AtomView::Fun(f) = view {
    ///         if f.get_nargs() % 2 == 1 {
    ///             out.to_num(0);
    ///         }
    ///     } else {
    ///         unreachable!()
    ///     }
    /// }).build().unwrap();
    /// ```
    pub fn with_normalization_function(
        mut self,
        normalization_function: impl Fn(AtomView, &mut Settable<Atom>) + Send + Sync + 'static,
    ) -> Self {
        self.normalization_function = Some(Box::new(normalization_function));
        self.custom_function_keys.normalization = None;
        self
    }

    #[cfg(any(feature = "python_api", feature = "python_export"))]
    pub(crate) fn with_keyed_normalization_function(
        mut self,
        normalization_function: impl Fn(AtomView, &mut Settable<Atom>) + Send + Sync + 'static,
        key: Vec<u8>,
    ) -> Self {
        self.normalization_function = Some(Box::new(normalization_function));
        self.custom_function_keys.normalization = Some(key);
        self
    }

    /// Return verbatim output for the selected format, or `None` for default printing.
    /// For a template with pageable arguments, use [Self::with_display].
    pub fn with_print_function(
        self,
        print_function: impl Fn(AtomView, &PrintOptions, &PrintState) -> Option<String>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        self.with_custom_print(CustomPrint::Flat(Box::new(print_function)))
    }

    pub(crate) fn with_custom_print(mut self, print: CustomPrint) -> Self {
        self.print_function = Some(print);
        self.custom_function_keys.print = None;
        self
    }

    /// Set the symbol's notation, including in previously parsed expressions.
    /// Repeating the same template is allowed. A different template, a print
    /// callback or a built-in symbol causes [`Self::build`] to return an error.
    pub fn with_display(mut self, display: PrintFragment) -> Self {
        self.display = Some(display);
        self
    }

    /// Choose a layout at print time, or return `None` for native notation.
    /// The callback receives the atom and its [`PrintContext`](crate::printer::PrintContext).
    /// Return a [`PrintFragment`], `&'static PrintFragment`, or `Arc<PrintFragment>`.
    /// Use [`PrintOutput`] to mix these in a single callback.
    ///
    /// # Examples
    /// ```
    /// use std::sync::LazyLock;
    /// use symbolica::{atom::SymbolBuilder, printer::PrintFragment as P, wrap_symbol};
    ///
    /// static BRACKETS: LazyLock<P> = LazyLock::new(|| P::fenced("[", P::arg(0), "]"));
    /// let f = SymbolBuilder::new(wrap_symbol!("example::bracket"))
    ///     .with_print_output(|_, ctx| ctx.mode().is_latex().then(|| &*BRACKETS))
    ///     .build().unwrap();
    /// ```
    pub fn with_print_output<R: Into<PrintOutput>>(
        self,
        callback: impl Fn(AtomView, crate::printer::PrintContext<'_>) -> Option<R>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        self.with_custom_print(CustomPrint::layout(move |a, ctx, _| {
            callback(a, ctx).map(Into::into)
        }))
    }

    #[cfg(any(feature = "python_api", feature = "python_export"))]
    pub(crate) fn with_keyed_context_print(
        self,
        callback: impl Fn(AtomView, crate::printer::PrintContext<'_>) -> Option<PrintOutput>
        + Send
        + Sync
        + 'static,
        key: Vec<u8>,
    ) -> Self {
        let mut builder = self.with_print_output(callback);
        builder.custom_function_keys.print = Some(key);
        builder
    }

    /// Add a derivative function.
    ///
    /// # Example
    ///
    /// ```
    /// use symbolica::{atom::{Atom, SymbolBuilder}, wrap_symbol};
    ///
    /// let f = SymbolBuilder::new(wrap_symbol!("tag")).with_derivative_function(|view, arg, out| {
    ///       if arg == 1 {
    ///          out.to_num(1);
    ///       } else {
    ///          out.to_num(0);
    ///       }
    /// }).build().unwrap();
    /// ```
    pub fn with_derivative_function(
        mut self,
        derivative_function: impl Fn(AtomView, usize, &mut Settable<Atom>) + Send + Sync + 'static,
    ) -> Self {
        self.derivative_function = Some(Box::new(derivative_function));
        self.custom_function_keys.derivative = None;
        self
    }

    #[cfg(any(feature = "python_api", feature = "python_export"))]
    pub(crate) fn with_keyed_derivative_function(
        mut self,
        derivative_function: impl Fn(AtomView, usize, &mut Settable<Atom>) + Send + Sync + 'static,
        key: Vec<u8>,
    ) -> Self {
        self.derivative_function = Some(Box::new(derivative_function));
        self.custom_function_keys.derivative = Some(key);
        self
    }

    /// Add a custom Laurent-series transform for singular expansions of this symbol.
    pub fn with_series_function(
        mut self,
        series_function: impl for<'a> Fn(&'a [Series<AtomField>]) -> Option<(Atom, Atom)>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        self.series_function = Some(Box::new(series_function));
        self.custom_function_keys.series = None;
        self
    }

    #[cfg(any(feature = "python_api", feature = "python_export"))]
    pub(crate) fn with_keyed_series_function(
        mut self,
        series_function: impl for<'a> Fn(&'a [Series<AtomField>]) -> Option<(Atom, Atom)>
        + Send
        + Sync
        + 'static,
        key: Vec<u8>,
    ) -> Self {
        self.series_function = Some(Box::new(series_function));
        self.custom_function_keys.series = Some(key);
        self
    }

    /// Add evaluation info.
    pub fn with_evaluation_info(mut self, evaluation_info: EvaluationInfo) -> Self {
        self.evaluation_function = Some(evaluation_info);
        self.custom_function_keys.evaluation = None;
        self
    }

    #[cfg(any(feature = "python_api", feature = "python_export"))]
    pub(crate) fn with_keyed_evaluation_info(
        mut self,
        evaluation_info: EvaluationInfo,
        key: Vec<u8>,
    ) -> Self {
        self.evaluation_function = Some(evaluation_info);
        self.custom_function_keys.evaluation = Some(key);
        self
    }

    /// Add a custom generator function that receives the list of all jointly defined symbols.
    /// Can be used to define custom normalization/derivative functions that depend on each other.
    pub fn with_generator(
        mut self,
        f: impl Fn(&[Symbol], SymbolBuilder) -> SymbolBuilder + Send + Sync + 'static,
    ) -> Self {
        self.generator = Some(Box::new(f));
        self
    }

    /// Create multiple symbols from a list of builders. The symbols can have interdependent generators.
    pub fn build_group(
        builders: Vec<SymbolBuilder>,
    ) -> Result<Vec<Symbol>, SmartString<LazyCompact>> {
        let state = &mut State::get_state_mut();

        // now that the state is locked, we can build symbol representatives, knowing their index
        // they are not yet inserted into the state
        let mut next_index = state.get_next_symbol_index();
        let mut symbols = vec![];
        for b in &builders {
            if state.fetch_symbol(&b.symbol.symbol).is_some() {
                return Err(format!("Symbol {} is already defined.", b.symbol.symbol).into());
            }

            if let Some(attr) = b.attributes.as_ref() {
                symbols.push(Symbol::raw_fn(
                    next_index,
                    State::get_wildcard_level(&b.symbol.symbol),
                    attr.contains(&SymbolAttribute::Symmetric),
                    attr.contains(&SymbolAttribute::Antisymmetric),
                    attr.contains(&SymbolAttribute::Cyclesymmetric),
                    attr.contains(&SymbolAttribute::Linear),
                    attr.contains(&SymbolAttribute::Flat),
                    attr.contains(&SymbolAttribute::Scalar),
                    attr.contains(&SymbolAttribute::Real),
                    attr.contains(&SymbolAttribute::Integer),
                    attr.contains(&SymbolAttribute::Positive),
                ));
            } else {
                symbols.push(Symbol::raw_var(
                    next_index,
                    State::get_wildcard_level(&b.symbol.symbol),
                ));
            }

            next_index += 1;
        }

        let mut result = Vec::with_capacity(builders.len());
        for mut b in builders {
            if let Some(f) = b.generator.take() {
                b = (f)(&symbols, b);
            }

            result.push(b.build_with_state(state)?);
        }
        Ok(result)
    }

    /// Add extended structured symbol data.
    pub fn with_user_data(mut self, data: UserData) -> Self {
        self.user_data = Some(data);
        self
    }

    /// Create a new symbol or return the existing symbol with the same name.
    ///
    /// This function will return an error when an existing symbol is redefined
    /// with different attributes.
    pub fn build(self) -> Result<Symbol, SmartString<LazyCompact>> {
        self.build_with_state(&mut State::get_state_mut())
    }

    pub(crate) fn build_with_state(
        self,
        state: &mut State,
    ) -> Result<Symbol, SmartString<LazyCompact>> {
        let (namespace, partial_symbol) =
            self.symbol.symbol.rsplit_once("::").ok_or_else(|| {
                SmartString::from(format!(
                    "Input {} does not contain a symbol in the format `namespace::symbol`.",
                    self.symbol.symbol,
                ))
            })?;

        for tag in &self.tags {
            if !tag.contains("::") {
                return Err(format!("Tag {} must contain a namespace", tag).into());
            }
        }

        Token::check_symbol_namespace(namespace)?;
        Token::check_symbol_name(partial_symbol)?;

        if self.display.is_some() && self.print_function.is_some() {
            return Err("cannot combine a display template with a print callback".into());
        }
        let display = self.display.map(RegisteredDisplay::new).transpose()?;
        let symbol = if self.attributes.is_none()
            && self.normalization_function.is_none()
            && self.print_function.is_none()
            && self.derivative_function.is_none()
            && self.series_function.is_none()
            && self.evaluation_function.is_none()
            && self.tags.is_empty()
            && self.aliases.is_empty()
            && self.user_data.is_none()
        {
            state.get_symbol(self.symbol)
        } else {
            state.get_symbol_with_attributes(
                self.symbol,
                self.attributes.as_ref().map(|x| x.as_ref()).unwrap_or(&[]),
                self.normalization_function,
                self.print_function,
                self.derivative_function,
                self.series_function,
                self.evaluation_function,
                self.custom_function_keys,
                self.tags,
                self.aliases,
                self.user_data,
            )
        }?;
        if let Some(display) = display {
            symbol.install_display(display)?;
        }
        Ok(symbol)
    }
}

impl Symbol {
    /// The built-in function represents a list of function arguments.
    pub const ARG: Symbol = State::ARG;
    /// The built-in function that converts a rational polynomial to a coefficient.
    pub const COEFF: Symbol = State::COEFF;
    /// The exponent function.
    pub const EXP: Symbol = State::EXP;
    /// The logarithm function.
    pub const LOG: Symbol = State::LOG;
    /// The sine function.
    pub const SIN: Symbol = State::SIN;
    /// The cosine function.
    pub const COS: Symbol = State::COS;
    /// The square root function.
    pub const SQRT: Symbol = State::SQRT;
    /// The complex conjugate function.
    pub const CONJ: Symbol = State::CONJ;
    /// The complex absolute value function.
    pub const ABS: Symbol = State::ABS;
    /// The built-in function that represents a conditional expression.
    /// The first argument is the condition, the second argument is the value if the condition is true,
    /// and the third argument is the value if the condition is false.
    /// The condition is a numerical expression that is considered true if it is nonzero and false if it is zero.
    pub const IF: Symbol = State::IF;
    /// The built-in function that represents a logical separator of function arguments.
    pub const SEP: Symbol = State::SEP;
    /// The built-in function that represents an optional pattern.
    pub const OPT: Symbol = State::OPT;
    /// The built-in function that represents an alternative pattern.
    pub const ALT: Symbol = State::ALT;
    /// The built-in function that represents an abstract derivative.
    pub const DERIVATIVE: Symbol = State::DERIVATIVE;
    /// The constant `𝑒`, the base of the natural logarithm, approximately `2.7182`.
    pub const E: Symbol = State::E;
    /// The mathematical constant `π`, approximately `3.1415`.
    pub const PI: Symbol = State::PI;
    /// The string representation of the constant `π`.
    pub const PI_STR: &'static str = "𝜋";
    /// The string representation of the constant `e`.
    pub const E_STR: &'static str = "𝑒";
    /// The string representation of [Symbol::SEP].
    pub const SEP_STR: &'static str = "‖";

    pub(crate) const ARG_ID: u32 = State::ARG.id;
    pub(crate) const EXP_ID: u32 = State::EXP.id;
    pub(crate) const LOG_ID: u32 = State::LOG.id;
    pub(crate) const SIN_ID: u32 = State::SIN.id;
    pub(crate) const COS_ID: u32 = State::COS.id;
    pub(crate) const SQRT_ID: u32 = State::SQRT.id;
    pub(crate) const CONJ_ID: u32 = State::CONJ.id;
    pub(crate) const ABS_ID: u32 = State::ABS.id;
    pub(crate) const IF_ID: u32 = State::IF.id;
    pub(crate) const DERIVATIVE_ID: u32 = State::DERIVATIVE.id;
    pub(crate) const E_ID: u32 = State::E.id;
    pub(crate) const PI_ID: u32 = State::PI.id;

    /// Parse a symbol from a string with optional namespace and attributes.
    ///
    /// Existing symbols are reused if they have all specified attributes and tags,
    /// preserving any additional properties such as aliases and custom functions.
    ///
    /// Use the [symbol!](crate::symbol) macro instead to define symbols in the current namespace.
    pub fn parse<T: AsRef<str>>(
        name: T,
        namespace: impl Into<Cow<'static, str>>,
    ) -> Result<Self, String> {
        Token::parse_symbol(
            name.as_ref(),
            &DefaultNamespace {
                namespace: namespace.into(),
                data: name.as_ref(),
                file: Cow::default(),
                line: 0,
            },
            &mut HashMap::default(),
            &mut State::get_state_mut(),
        )
    }

    /// Parse a symbol from a string with optional namespace and attributes.
    ///
    /// Existing symbols are reused if they have all specified attributes and tags,
    /// preserving any additional properties such as aliases and custom functions.
    ///
    /// Use the [symbol!](crate::symbol) macro instead to define symbols in the current namespace.
    pub fn parse_with_default_namespace<T: AsRef<str>>(
        name: DefaultNamespace<T>,
    ) -> Result<Self, String> {
        Token::parse_symbol(
            name.data.as_ref(),
            &name,
            &mut HashMap::default(),
            &mut State::get_state_mut(),
        )
    }

    /// Looks up a symbol by its namespaced name without creating it.
    /// Use the [get_symbol!](crate::get_symbol) macro instead to get symbols in the current namespace.
    pub fn get_symbol(name: NamespacedSymbol) -> Option<Symbol> {
        State::get_global_state()
            .read()
            .unwrap()
            .fetch_symbol(name.symbol.as_ref())
    }

    /// Create a new variable from the symbol.
    pub fn to_atom(self) -> Atom {
        Atom::var(self)
    }

    /// Create a new function from the symbol.
    ///
    /// Multiple arguments are passed as a tuple.
    /// For arguments from an iterator, use [Symbol::call_args].
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// let (x, y) = symbol!("x", "y");
    /// let f = x.call(3);
    /// assert_eq!(f, function!(x, 3));
    ///
    /// let f = x.call((1, 2, 3, y));
    /// assert_eq!(f, function!(x, 1, 2, 3, y));
    /// ```
    pub fn call<A: FunctionArguments>(self, args: A) -> Atom {
        args.add_args_to_function_builder(FunctionBuilder::new(self))
            .finish()
    }

    /// Create a new function from the symbol with arguments from an iterator.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// let x = symbol!("x");
    /// let f = x.call_args([1, 2, 3]);
    /// assert_eq!(f, function!(x, 1, 2, 3));
    /// ```
    pub fn call_args<'a, I, T>(self, args: I) -> Atom
    where
        I: IntoIterator<Item = T>,
        T: Into<AtomOrView<'a>>,
    {
        FunctionBuilder::new(self).add_args(args).finish()
    }

    /// Get the name of the symbol, which includes its namespace.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// let x = symbol!("test::x");
    /// assert_eq!(x.get_name(), "test::x");
    /// ```
    pub fn get_name(&self) -> &str {
        State::get_name(*self)
    }

    /// Get the name of the symbol with ASCII-only characters, replacing `::` with `_`.
    /// If the name is not ASCII, it will try to convert its aliases to ASCII.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// let x = symbol!("test::γ", aliases = ["gamma"]);
    /// assert_eq!(x.get_ascii_name(), Some("test_gamma".to_string()));
    /// ```
    pub fn get_ascii_name(&self) -> Option<String> {
        if self.get_name().is_ascii() {
            return Some(self.get_name().replace("::", "_"));
        } else {
            for x in self.get_aliases() {
                if x.is_ascii() {
                    return Some(x.replace("::", "_"));
                }
            }
        }

        None
    }

    /// Get the name of the symbol with ASCII-only characters, without the namespace.
    /// If the name is not ASCII, it will try to convert its aliases to ASCII.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// let x = symbol!("test::γ", aliases = ["gamma"]);
    /// assert_eq!(x.get_stripped_ascii_name(), Some("gamma"));
    /// ```
    pub fn get_stripped_ascii_name(&self) -> Option<&str> {
        if self.get_stripped_name().is_ascii() {
            return Some(self.get_stripped_name());
        } else {
            for x in self.get_aliases() {
                if let Some((_, name)) = x.rsplit_once("::")
                    && name.is_ascii()
                {
                    return Some(name);
                } else if x.is_ascii() {
                    return Some(x);
                }
            }
        }

        None
    }

    /// Get the name of the symbol without the namespace.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// let x = symbol!("test::x");
    /// assert_eq!(x.get_stripped_name(), "x");
    /// ```
    pub fn get_stripped_name(&self) -> &str {
        let d = self.get_global_data();
        &d.name[d.namespace.len() + 2..]
    }

    /// Get the internal id of the symbol.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// let x = symbol!("x");
    /// println!("id = {}", x.get_id());
    /// ```
    #[inline(always)]
    pub fn get_id(&self) -> u32 {
        self.id
    }

    /// Get the definition location of the symbol.
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// let x = symbol!("test::x");
    /// assert_eq!(x.get_namespace(), "test");
    /// ```
    pub fn get_namespace(&self) -> &'static str {
        State::get_symbol_namespace(*self)
    }

    /// Get the wildcard level of the symbol. This property
    /// is used for pattern matching.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// let x = symbol!("x");
    /// let x_ = symbol!("x_");
    /// let x__ = symbol!("x__");
    /// let x___ = symbol!("x___");
    /// assert_eq!(x.get_wildcard_level(), 0);
    /// assert_eq!(x_.get_wildcard_level(), 1);
    /// assert_eq!(x__.get_wildcard_level(), 2);
    /// assert_eq!(x___.get_wildcard_level(), 3);
    /// ```
    pub fn get_wildcard_level(&self) -> u8 {
        self.wildcard_level
    }

    /// Check if the symbol is symmetric.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// let f = symbol!("f"; Symmetric);
    /// assert!(f.is_symmetric());
    /// ```
    pub fn is_symmetric(&self) -> bool {
        self.is_symmetric
    }

    /// Check if the symbol is antisymmetric.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// let f = symbol!("f"; Antisymmetric);
    /// assert!(f.is_antisymmetric());
    /// ```
    pub fn is_antisymmetric(&self) -> bool {
        self.is_antisymmetric
    }

    /// Check if the symbol is cyclesymmetric.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// let f = symbol!("f"; Cyclesymmetric);
    /// assert!(f.is_cyclesymmetric());
    /// ```
    pub fn is_cyclesymmetric(&self) -> bool {
        self.is_cyclesymmetric
    }

    /// Check if the symbol is linear.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// let f = symbol!("f"; Linear);
    /// assert!(f.is_linear());
    /// ```
    pub fn is_linear(&self) -> bool {
        self.is_linear
    }

    /// Check if the symbol is flat (associative).
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// let f = symbol!("f"; Flat);
    /// assert!(f.is_flat());
    /// ```
    pub fn is_flat(&self) -> bool {
        self.is_flat
    }

    /// Check whether the symbol carries the `Scalar` attribute.
    /// `false` means the attribute is absent, not that nonscalarity is proven.
    /// Use [`AtomCore::is_scalar`] to query an expression's mathematical property.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// let f = symbol!("f"; Scalar);
    /// assert!(f.is_scalar());
    /// ```
    pub fn is_scalar(&self) -> bool {
        self.is_scalar
    }

    /// Check whether the symbol carries the `Real` attribute.
    /// `false` means the attribute is absent, not that nonrealness is proven.
    /// Use [`AtomCore::is_real`] to query an expression's mathematical property.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// let f = symbol!("f"; Real);
    /// assert!(f.is_real());
    /// ```
    pub fn is_real(&self) -> bool {
        self.is_real
    }

    /// Check whether the symbol carries the `Integer` attribute.
    /// `false` means the attribute is absent, not that nonintegrality is proven.
    /// Use [`AtomCore::is_integer`] to query an expression's mathematical property.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// let f = symbol!("f"; Integer);
    /// assert!(f.is_integer());
    /// ```
    pub fn is_integer(&self) -> bool {
        self.is_integer
    }

    /// Check whether the symbol carries the `Positive` attribute.
    /// `false` means the attribute is absent, not that nonpositivity is proven.
    /// Use [`AtomCore::is_positive`] to query an expression's mathematical property.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// let f = symbol!("f"; Positive);
    /// assert!(f.is_positive());
    /// ```
    pub fn is_positive(&self) -> bool {
        self.is_positive
    }

    /// Turn a wildcard symbol into an optional wildcard which will match a default value if the wildcard is not matched.
    /// Identical to wrapping `x_` in `opt(x_)`.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// let b_ = symbol!("b_");
    /// let p_ = symbol!("p_").optional();
    /// let result = parse!("x").replace(b_.pow(p_)).with(1);
    /// assert_eq!(result, 1);
    /// ```
    pub fn optional(&self) -> Atom {
        Symbol::OPT.call(self)
    }

    /// Returns `true` iff this identifier is a hardcoded definition by Symbolica.
    pub(crate) fn is_fixed_builtin(self) -> bool {
        State::is_fixed_builtin(self)
    }

    /// Returns `true` iff this identifier is defined by Symbolica.
    pub fn is_builtin(self) -> bool {
        State::is_fixed_builtin(self) || self.get_namespace() == "symbolica"
    }

    /// Get all tags of the symbol.
    pub fn get_tags(&self) -> &[String] {
        &self.get_global_data().tags
    }

    /// Return the registered alternative names for this symbol.
    pub fn get_aliases(&self) -> &[String] {
        &self.get_global_data().aliases
    }

    /// Check if the symbol has the tag `tag`.
    pub fn has_tag(&self, tag: impl AsRef<str>) -> bool {
        let r = tag.as_ref();
        self.get_global_data().tags.iter().any(|x| x == r)
    }

    /// Whether normalization, differentiation, series or evaluation uses a
    /// custom callback. Print callbacks and display templates are excluded.
    pub fn has_semantic_callbacks(&self) -> bool {
        self.get_normalization_function().is_some()
            || self.get_derivative_function().is_some()
            || self.get_series_function().is_some()
            || self.get_evaluation_info().is_some()
    }

    /// Whether the symbol can be exported without losing registered callbacks.
    /// Display templates do not affect this flag.
    pub fn is_exportable(&self) -> bool {
        !self.has_semantic_callbacks() && self.get_global_data().custom_print.is_none()
    }

    fn install_display(self, display: RegisteredDisplay) -> Result<(), &'static str> {
        let data = self.get_global_data();
        if self.is_builtin() || data.custom_print.is_some() {
            return Err("cannot replace built-in notation or a print callback");
        }
        if let Err(other) = data.display.set(Box::new(display))
            && data.display.get() != Some(&other)
        {
            return Err("a different display template is already registered");
        }
        Ok(())
    }

    /// Get the display template supplied with `print`, if any.
    pub fn get_display(&self) -> Option<&PrintFragment> {
        self.get_global_data().display.get().map(|d| &d.fragment)
    }

    /// Get the custom normalization function of the symbol, if any.
    pub fn get_normalization_function(&self) -> Option<&'static NormalizationFunction> {
        self.get_global_data().custom_normalization.as_ref()
    }

    /// Get the custom derivative function of the symbol, if any.
    pub fn get_derivative_function(&self) -> Option<&'static DerivativeFunction> {
        self.get_global_data().custom_derivative.as_ref()
    }

    /// Get the custom Laurent-series transform of the symbol, if any.
    pub fn get_series_function(&self) -> Option<&'static SeriesExpansionFunction> {
        self.get_global_data().custom_series.as_deref()
    }

    /// Ask the registered printer for its layout without invoking a render-local callback.
    /// Returns `None` when the symbol uses ordinary notation.
    ///
    /// # Examples
    /// ```
    /// use symbolica::prelude::*;
    /// fn label(_: AtomView<'_>, ctx: PrintContext<'_>) -> Option<PrintFragment> {
    ///     ctx.is_script().then(|| PrintFragment::text("i"))
    /// }
    /// let x = symbol!("context_demo::x", print = label);
    /// let opts = RenderOptions::new();
    /// let ctx = PrintContext::new(&opts).with_role(PrintRole::Subscript);
    /// assert!(x.print_output(Atom::var(x).as_view(), ctx).is_some());
    /// ```
    pub fn print_output(
        self,
        atom: AtomView<'_>,
        ctx: crate::printer::PrintContext<'_>,
    ) -> Option<PrintOutput> {
        if atom.get_symbol() != Some(self) {
            return None;
        }
        let data = self.get_global_data();
        if let Some(callback) = &data.custom_print {
            return callback.call(atom, ctx, &Default::default());
        }
        data.display
            .get()?
            .resolve(atom)
            .ok()
            .map(PrintOutput::Borrowed)
    }

    /// Get a callback that formats this symbol as a string, if one is registered.
    /// Use [`Self::print_output`] when you need to inspect the layout or
    /// page through its arguments in MathML.
    pub fn get_print_function(&self) -> Option<&'static PrintFunction> {
        self.get_global_data()
            .custom_print
            .as_ref()
            .map(CustomPrint::flat)
    }

    /// Get the custom evaluation function of the symbol, if any.
    pub fn get_evaluation_info(&self) -> Option<&'static EvaluationInfo> {
        self.get_global_data().custom_evaluation.as_ref()
    }

    /// Get all tags of the symbol.
    pub fn get_attributes(&self) -> Vec<SymbolAttribute> {
        let mut attrs = vec![];
        if self.is_symmetric {
            attrs.push(SymbolAttribute::Symmetric);
        }
        if self.is_antisymmetric {
            attrs.push(SymbolAttribute::Antisymmetric);
        }
        if self.is_cyclesymmetric {
            attrs.push(SymbolAttribute::Cyclesymmetric);
        }
        if self.is_linear {
            attrs.push(SymbolAttribute::Linear);
        }
        if self.is_flat {
            attrs.push(SymbolAttribute::Flat);
        }
        if self.is_scalar {
            attrs.push(SymbolAttribute::Scalar);
        }
        if self.is_real {
            attrs.push(SymbolAttribute::Real);
        }
        if self.is_integer {
            attrs.push(SymbolAttribute::Integer);
        }
        if self.is_positive {
            attrs.push(SymbolAttribute::Positive);
        }
        attrs
    }

    /// Test `self` has all the attributes and tags of `s`.
    ///
    /// # Example
    /// ```rust
    /// use symbolica::prelude::*;
    /// let a = symbol!("symbolica::attr::x"; Linear, Antisymmetric; tags = [tag!("mytag"), "python::test2".to_string()]);
    /// let b = symbol!("symbolica::attr::y"; Linear; tags = [tag!("mytag")]);
    /// assert!(a.has_attributes_of(b));
    /// ```
    pub fn has_attributes_of(&self, s: Symbol) -> bool {
        for t in s.get_tags() {
            if !self.has_tag(t) {
                return false;
            }
        }

        (!s.is_antisymmetric() || self.is_antisymmetric())
            && (!s.is_symmetric() || self.is_symmetric())
            && (!s.is_cyclesymmetric() || self.is_cyclesymmetric())
            && (!s.is_linear() || self.is_linear())
            && (!s.is_flat() || self.is_flat())
            && (!s.is_positive() || self.is_positive())
            && (!s.is_integer() || self.is_integer())
            && (!s.is_real() || self.is_real())
            && (!s.is_scalar() || self.is_scalar())
    }

    /// Get the user data associated with the symbol.
    pub fn get_data(&self) -> &'static UserData {
        &self.get_global_data().user_data
    }

    /// Check if the symbol has attributes or tags.
    #[inline(always)]
    pub fn has_attributes(&self) -> bool {
        self.is_antisymmetric()
            || self.is_symmetric()
            || self.is_cyclesymmetric()
            || self.is_linear()
            || self.is_flat()
            || self.is_positive()
            || self.is_integer()
            || self.is_real()
            || self.is_scalar()
            || !self.get_tags().is_empty()
    }

    /// Take `self` to the power `exp`.
    pub fn pow<'a, T: Into<AtomOrView<'a>>>(&self, exp: T) -> Atom {
        let mut t = Atom::new();
        Workspace::get_local().with(|ws| {
            InlineVar::new(*self)
                .as_view()
                .pow_no_norm(ws, exp.into().as_atom_view())
                .as_view()
                .normalize(ws, &mut t);
            t
        })
    }

    pub(crate) fn import_impl<R: Read>(
        source: &mut R,
        symbols: Option<&crate::state::ImportedSymbols>,
    ) -> Result<
        (
            String,
            String,
            Vec<SymbolAttribute>,
            Vec<String>,
            UserData,
            Vec<String>,
            bool,
        ),
        std::io::Error,
    > {
        let l = source.read_u32::<LittleEndian>()?;
        let mut v = vec![0; l as usize];
        source.read_exact(&mut v)?;

        let str: String = std::string::String::from_utf8(v)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

        let l = source.read_u32::<LittleEndian>()?;
        let mut v = vec![0; l as usize];
        source.read_exact(&mut v)?;

        let namespace: String = std::string::String::from_utf8(v)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

        let flags = source.read_u8()?;
        let extra_flags = source.read_u32::<LittleEndian>()?;

        let s = Symbol::decode_flags(0, flags, extra_flags);

        let mut tags = vec![];
        let num_tags = source.read_u16::<LittleEndian>()?;

        for _ in 0..num_tags {
            let l = source.read_u32::<LittleEndian>()?;
            let mut v = vec![0; l as usize];
            source.read_exact(&mut v)?;

            let tag: String = std::string::String::from_utf8(v)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

            tags.push(tag);
        }

        let mut aliases = vec![];
        let num_aliases = source.read_u16::<LittleEndian>()?;

        for _ in 0..num_aliases {
            let l = source.read_u32::<LittleEndian>()?;
            let mut v = vec![0; l as usize];
            source.read_exact(&mut v)?;

            let alias: String = std::string::String::from_utf8(v)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

            aliases.push(alias);
        }

        let extra_data = UserData::read_with_symbols(source, symbols)?;

        let is_exportable = source.read_u8()? != 0;

        let mut attributes = vec![];
        if s.is_antisymmetric() {
            attributes.push(SymbolAttribute::Antisymmetric);
        }
        if s.is_symmetric() {
            attributes.push(SymbolAttribute::Symmetric);
        }
        if s.is_cyclesymmetric() {
            attributes.push(SymbolAttribute::Cyclesymmetric);
        }
        if s.is_linear() {
            attributes.push(SymbolAttribute::Linear);
        }
        if s.is_flat() {
            attributes.push(SymbolAttribute::Flat);
        }
        if s.is_scalar() {
            attributes.push(SymbolAttribute::Scalar);
        }
        if s.is_real() {
            attributes.push(SymbolAttribute::Real);
        }
        if s.is_integer() {
            attributes.push(SymbolAttribute::Integer);
        }
        if s.is_positive() {
            attributes.push(SymbolAttribute::Positive);
        }

        Ok((
            str.to_string(),
            namespace.to_string(),
            attributes,
            tags,
            extra_data,
            aliases,
            is_exportable,
        ))
    }

    /// Import a symbol from a binary format. The symbol must have been exported with the [export](Self::export) function.
    pub fn import<R: Read>(source: &mut R) -> Result<Symbol, std::io::Error> {
        let (name, namespace, attributes, tags, extra_data, aliases, is_exportable) =
            Self::import_impl(source, None)?;

        match SymbolBuilder::new(NamespacedSymbol {
            symbol: name.clone().into(),
            namespace: namespace.into(),
            file: "Imported".into(),
            line: 0,
        })
        .with_attributes(attributes.clone())
        .with_tags(tags.clone())
        .with_user_data(extra_data.clone())
        .with_aliases(aliases.clone())
        .build()
        {
            Ok(symbol) => {
                if !is_exportable && symbol.is_exportable() {
                    warn!(
                        "Imported symbol {name} was previously defined with user-defined functions, but the imported version does not have any."
                    );
                }
                Ok(symbol)
            }
            Err(e) => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                e.to_string(),
            )),
        }
    }

    /// Export the symbol to a binary format. Any user registered functions cannot be exported.
    pub fn export<W: Write>(&self, dest: &mut W) -> Result<(), std::io::Error> {
        let n = self.get_name();
        dest.write_u32::<LittleEndian>(n.len() as u32)?;
        dest.write_all(n.as_bytes())?;

        let namespace = self.get_namespace();
        dest.write_u32::<LittleEndian>(namespace.len() as u32)?;
        dest.write_all(namespace.as_bytes())?;

        let (flags, extra_flags) = self.encode_flags();
        dest.write_u8(flags)?;
        dest.write_u32::<LittleEndian>(extra_flags)?;

        dest.write_u16::<LittleEndian>(self.get_tags().len() as u16)?;
        for t in self.get_tags() {
            dest.write_u32::<LittleEndian>(t.len() as u32)?;
            dest.write_all(t.as_bytes())?;
        }

        dest.write_u16::<LittleEndian>(self.get_aliases().len() as u16)?;
        for t in self.get_aliases() {
            dest.write_u32::<LittleEndian>(t.len() as u32)?;
            dest.write_all(t.as_bytes())?;
        }

        self.get_data().write(dest)?;

        dest.write_u8(self.is_exportable() as u8)
    }

    /// Expert use: create a new variable symbol. This constructor should be used with care as there are no checks
    /// about the validity of the identifier.
    pub(crate) const fn raw_var(id: u32, wildcard_level: u8) -> Self {
        Symbol {
            id,
            wildcard_level,
            is_symmetric: false,
            is_antisymmetric: false,
            is_cyclesymmetric: false,
            is_linear: false,
            is_flat: false,
            is_scalar: false,
            is_real: false,
            is_integer: false,
            is_positive: false,
        }
    }

    /// Expert use: create a new function symbol. This constructor should be used with care as there are no checks
    /// about the validity of the identifier.
    ///
    /// Sets related attributes automatically, e.g., a symbol that is marked as `integer` is also marked as `real`.
    pub(crate) const fn raw_fn(
        id: u32,
        wildcard_level: u8,
        is_symmetric: bool,
        is_antisymmetric: bool,
        is_cyclesymmetric: bool,
        is_linear: bool,
        is_flat: bool,
        is_scalar: bool,
        is_real: bool,
        is_integer: bool,
        is_positive: bool,
    ) -> Self {
        Symbol {
            id,
            wildcard_level,
            is_symmetric,
            is_antisymmetric,
            is_cyclesymmetric,
            is_linear,
            is_flat,
            is_scalar,
            is_real: is_real || is_integer || is_positive,
            is_integer,
            is_positive,
        }
    }

    fn get_attributes_tuple_str(&self) -> [(&'static str, bool); 9] {
        [
            ("symmetric", self.is_symmetric),
            ("antisymmetric", self.is_antisymmetric),
            ("cyclesymmetric", self.is_cyclesymmetric),
            ("linear", self.is_linear),
            ("flat", self.is_flat),
            ("scalar", self.is_scalar),
            ("real", self.is_real),
            ("integer", self.is_integer),
            ("positive", self.is_positive),
        ]
    }

    /// Get the attributes of the symbol as a tuple of (attribute, bool).
    pub fn get_attributes_tuple(&self) -> [(SymbolAttribute, bool); 9] {
        [
            (SymbolAttribute::Symmetric, self.is_symmetric),
            (SymbolAttribute::Antisymmetric, self.is_antisymmetric),
            (SymbolAttribute::Cyclesymmetric, self.is_cyclesymmetric),
            (SymbolAttribute::Linear, self.is_linear),
            (SymbolAttribute::Flat, self.is_flat),
            (SymbolAttribute::Scalar, self.is_scalar),
            (SymbolAttribute::Real, self.is_real),
            (SymbolAttribute::Integer, self.is_integer),
            (SymbolAttribute::Positive, self.is_positive),
        ]
    }

    /// Write the symbol using `opts` and the surrounding formatting `state`,
    /// including its custom formatter when one is registered.
    pub fn format<W: std::fmt::Write>(
        &self,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<(), std::fmt::Error> {
        self.format_with_custom(
            &opts.clone().into(),
            crate::printer::Frame::from_legacy(state),
            true,
            f,
        )
    }

    pub(crate) fn format_with_custom<W: std::fmt::Write>(
        &self,
        opts: &crate::printer::RenderOptions,
        state: crate::printer::Frame,
        with_custom: bool,
        f: &mut W,
    ) -> Result<(), std::fmt::Error> {
        let data = self.get_global_data();
        let (namespace, name) = (&data.namespace, &data.name[data.namespace.len() + 2..]);

        if with_custom
            && self.write_display(
                InlineVar::new(*self).as_view(),
                opts,
                state.clone(),
                state.position.binding(),
                f,
                &mut crate::printer::PrintCache::default().flat(),
            )?
        {
            return Ok(());
        }

        if opts.mode.is_mathml() {
            return f.write_str(&crate::printer::mathml::symbol_html(*self, opts));
        }

        if opts.mode.is_latex() {
            match self.get_id() {
                Symbol::E_ID => f.write_char('e'),
                Symbol::PI_ID => f.write_str("\\pi"),
                Symbol::COS_ID => f.write_str("\\cos"),
                Symbol::SIN_ID => f.write_str("\\sin"),
                Symbol::EXP_ID => f.write_str("\\exp"),
                Symbol::LOG_ID => f.write_str("\\log"),
                _ => {
                    f.write_str(name)?;
                    if !opts.namespaces.hide_all_namespaces {
                        f.write_fmt(format_args!("_{{\\tiny \text{{{namespace}}}}}"))
                    } else {
                        Ok(())
                    }
                }
            }
        } else if opts.mode.is_typst() {
            match self.get_id() {
                Symbol::E_ID => f.write_char('e'),
                Symbol::PI_ID => f.write_str("pi"),
                Symbol::COS_ID => f.write_str("cos"),
                Symbol::SIN_ID => f.write_str("sin"),
                Symbol::EXP_ID => f.write_str("exp"),
                Symbol::LOG_ID => f.write_str("log"),
                _ => {
                    if opts.namespaces.hide_all_namespaces && name.chars().count() == 1 {
                        f.write_str(name)
                    } else if !opts.namespaces.hide_all_namespaces {
                        f.write_char('"')?;
                        f.write_fmt(format_args!("{}::{}", namespace, name))?;
                        f.write_char('"')
                    } else {
                        f.write_char('"')?;
                        f.write_str(name)?;
                        f.write_char('"')
                    }
                }
            }
        } else {
            if (!opts.namespaces.hide_all_namespaces || opts.namespaces.include_attributes)
                && !State::is_fixed_builtin(*self)
                && (opts.namespaces.hide_namespace.as_deref() != Some(namespace)
                    || opts.namespaces.include_attributes)
            {
                if opts.namespaces.color_namespace && opts.mode.is_symbolica() {
                    f.write_fmt(format_args!(
                        "{}",
                        AnsiWrap::new(namespace)
                            .dimmed()
                            .italic()
                            .color_mode(opts.style.color_mode)
                    ))?;

                    if opts.namespaces.include_attributes {
                        f.write_fmt(format_args!(
                            "{}",
                            AnsiWrap::new("::{")
                                .dimmed()
                                .color_mode(opts.style.color_mode)
                        ))?;
                        let mut first = true;
                        for (x, t) in self.get_attributes_tuple_str() {
                            if t {
                                if !first {
                                    f.write_fmt(format_args!(
                                        "{}",
                                        AnsiWrap::new(",")
                                            .dimmed()
                                            .color_mode(opts.style.color_mode)
                                    ))?;
                                }
                                first = false;
                                f.write_fmt(format_args!(
                                    "{}",
                                    AnsiWrap::new(x).dimmed().color_mode(opts.style.color_mode)
                                ))?;
                            }
                        }

                        if !self.get_tags().is_empty() {
                            for tag in self.get_tags() {
                                if !first {
                                    f.write_fmt(format_args!(
                                        "{}",
                                        AnsiWrap::new(",")
                                            .dimmed()
                                            .color_mode(opts.style.color_mode)
                                    ))?;
                                }
                                first = false;
                                f.write_fmt(format_args!(
                                    "{}",
                                    AnsiWrap::new(tag)
                                        .dimmed()
                                        .color_mode(opts.style.color_mode)
                                ))?;
                            }
                        }

                        f.write_fmt(format_args!(
                            "{}",
                            AnsiWrap::new("}")
                                .dimmed()
                                .color_mode(opts.style.color_mode)
                        ))?;
                    }

                    f.write_fmt(format_args!(
                        "{}",
                        AnsiWrap::new("::")
                            .dimmed()
                            .color_mode(opts.style.color_mode)
                    ))?;
                } else {
                    if opts.mode.is_mathematica() {
                        for part in namespace.split("::") {
                            let mut inside_full_form_unicode = false;
                            for c in part.split(Symbol::SEP_STR) {
                                if inside_full_form_unicode {
                                    f.write_fmt(format_args!("\\[{}]", c))?;
                                } else {
                                    f.write_str(c)?;
                                }
                                inside_full_form_unicode = !inside_full_form_unicode;
                            }

                            f.write_char('`')?;
                        }
                    } else {
                        f.write_fmt(format_args!("{namespace}::"))?;
                    }

                    if opts.mode.is_symbolica() && opts.namespaces.include_attributes {
                        f.write_str("{")?;
                        let mut first = true;
                        for (x, t) in self.get_attributes_tuple_str() {
                            if t {
                                if !first {
                                    f.write_char(',')?;
                                }
                                first = false;
                                f.write_str(x)?;
                            }
                        }

                        if !self.get_tags().is_empty() {
                            for tag in self.get_tags() {
                                if !first {
                                    f.write_char(',')?;
                                }
                                first = false;
                                f.write_str(tag)?;
                            }
                        }

                        f.write_str("}::")?;
                    }
                }
            }

            if opts.mode.is_symbolica() && opts.style.color_builtin_symbols && name.ends_with('_') {
                f.write_fmt(format_args!(
                    "{}",
                    AnsiWrap::cyan(name)
                        .italic()
                        .color_mode(opts.style.color_mode)
                ))
            } else if opts.mode.is_symbolica()
                && opts.style.color_builtin_symbols
                && self.is_builtin()
            {
                f.write_fmt(format_args!(
                    "{}",
                    AnsiWrap::purple(name).color_mode(opts.style.color_mode)
                ))
            } else if opts.mode.is_mathematica() {
                let ascii_name = self.get_stripped_ascii_name().unwrap_or(name);
                if namespace == "symbolica"
                    && let Some(mathematica_name) =
                        crate::parser::symbolica_to_mathematica_name(ascii_name)
                {
                    f.write_str(mathematica_name)
                } else if self.is_fixed_builtin() {
                    match self.get_id() {
                        Symbol::E_ID => f.write_str("E"),
                        Symbol::PI_ID => f.write_str("Pi"),
                        Symbol::COS_ID => f.write_str("Cos"),
                        Symbol::SIN_ID => f.write_str("Sin"),
                        Symbol::EXP_ID => f.write_str("Exp"),
                        Symbol::LOG_ID => f.write_str("Log"),
                        Symbol::SQRT_ID => f.write_str("Sqrt"),
                        Symbol::CONJ_ID => f.write_str("Conjugate"),
                        Symbol::DERIVATIVE_ID => f.write_str("Derivative"),
                        _ => f.write_str(name),
                    }
                } else {
                    let mut inside_full_form_unicode = false;
                    for c in name.split(Symbol::SEP_STR) {
                        if inside_full_form_unicode {
                            f.write_fmt(format_args!("\\[{}]", c))?;
                        } else {
                            f.write_str(c)?;
                        }
                        inside_full_form_unicode = !inside_full_form_unicode;
                    }
                    Ok(())
                }
            } else {
                f.write_str(name)
            }
        }
    }

    /// Get data related to the symbol.
    pub(crate) fn get_global_data(self) -> &'static SymbolData {
        State::get_symbol_data(self)
    }
}

/// A symbol or a function.
///
/// ```rust
/// use symbolica::prelude::*;
/// let x: Indeterminate = symbol!("x").into();
/// let f: Indeterminate = parse!("f(x)").try_into().unwrap();
/// ```
#[derive(Clone, Hash, Eq, PartialOrd, Ord, Debug)]
#[cfg_attr(
    feature = "bincode",
    derive(bincode_trait_derive::Encode),
    derive(bincode_trait_derive::BorrowDecodeFromDecode),
    trait_decode(trait = crate::state::HasStateMap)
)]
pub enum Indeterminate {
    /// A symbol, for example x, y, z, etc.
    Symbol(Symbol, InlineVar),
    /// A function, for example f(x), sin(x), etc.
    Function(Symbol, Atom),
}

#[cfg(feature = "bincode")]
impl<C: crate::state::HasStateMap> bincode::Decode<C> for Indeterminate {
    fn decode<D: bincode::de::Decoder<Context = C>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        match <u32 as bincode::Decode<C>>::decode(decoder)? {
            0 => {
                let symbol = Symbol::decode(decoder)?;
                // Preserve the wire format, but discard this process-local cache:
                // importing the symbol may have assigned it a different identity.
                let _: InlineVar = bincode::Decode::decode(decoder)?;
                Ok(symbol.into())
            }
            1 => Ok(Self::Function(
                bincode::Decode::decode(decoder)?,
                bincode::Decode::decode(decoder)?,
            )),
            variant => Err(bincode::error::DecodeError::OtherString(format!(
                "Unknown Indeterminate variant {variant}"
            ))),
        }
    }
}

impl std::fmt::Display for Indeterminate {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        self.render().fmt(f)
    }
}

impl From<Symbol> for Indeterminate {
    fn from(i: Symbol) -> Indeterminate {
        Indeterminate::Symbol(i, i.into())
    }
}

impl PartialEq<Symbol> for Indeterminate {
    fn eq(&self, other: &Symbol) -> bool {
        match self {
            Indeterminate::Symbol(s, _) => s == other,
            _ => false,
        }
    }
}

impl From<Symbol> for BorrowedOrOwned<'_, Indeterminate> {
    fn from(atom: Symbol) -> Self {
        BorrowedOrOwned::Owned(Indeterminate::from(atom))
    }
}

impl<T: AtomCore> PartialEq<T> for Indeterminate {
    fn eq(&self, other: &T) -> bool {
        self.as_view() == other.as_atom_view()
    }
}

impl<T: Into<Coefficient>> From<T> for Atom {
    fn from(t: T) -> Self {
        Atom::num(t)
    }
}

impl TryFrom<Atom> for Indeterminate {
    type Error = String;

    fn try_from(a: Atom) -> Result<Indeterminate, Self::Error> {
        match a {
            Atom::Var(v) => {
                let s = v.get_symbol();
                Ok(Indeterminate::Symbol(s, InlineVar::new(s)))
            }
            Atom::Fun(f) => Ok(Indeterminate::Function(f.get_symbol(), Atom::Fun(f))),
            _ => Err(format!(
                "Cannot convert {a} to a variable as it can be decomposed into a polynomial part"
            )),
        }
    }
}

impl TryFrom<Atom> for BorrowedOrOwned<'_, Indeterminate> {
    type Error = String;
    fn try_from(atom: Atom) -> Result<Self, Self::Error> {
        Ok(BorrowedOrOwned::Owned(Indeterminate::try_from(atom)?))
    }
}

impl From<Indeterminate> for Atom {
    fn from(val: Indeterminate) -> Self {
        match val {
            Indeterminate::Symbol(s, _) => Atom::var(s),
            Indeterminate::Function(_, a) => a,
        }
    }
}

impl Indeterminate {
    /// Get the head symbol of the indeterminate.
    pub fn get_symbol(&self) -> Symbol {
        match self {
            Indeterminate::Symbol(s, _) => *s,
            Indeterminate::Function(s, _) => *s,
        }
    }

    /// Borrow this indeterminate as a variable or function-call expression.
    pub fn as_view(&self) -> AtomView<'_> {
        match self {
            Indeterminate::Symbol(_, v) => v.as_view(),
            Indeterminate::Function(_, a) => a.as_view(),
        }
    }
}

/// The type (variant) of an atom.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AtomType {
    /// A numerical coefficient.
    Num,
    /// A symbolic variable.
    Var,
    /// A sum.
    Add,
    /// A product.
    Mul,
    /// A power.
    Pow,
    /// A function call.
    Fun,
}

impl std::fmt::Display for AtomType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AtomType::Num => write!(f, "Num"),
            AtomType::Var => write!(f, "Var"),
            AtomType::Add => write!(f, "Add"),
            AtomType::Mul => write!(f, "Mul"),
            AtomType::Pow => write!(f, "Pow"),
            AtomType::Fun => write!(f, "Fun"),
        }
    }
}

/// The type (variant) of a slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SliceType {
    /// Terms taken from a sum.
    Add,
    /// Factors taken from a product.
    Mul,
    /// Arguments taken from a function call.
    Arg,
    /// A single expression viewed as a one-element slice.
    One,
    /// The base and exponent of a power, in that order.
    Pow,
    /// An empty slice with no parent operation.
    Empty,
}

/// A (immutable) view of an [Atom].
pub enum AtomView<'a> {
    /// A borrowed numerical coefficient.
    Num(NumView<'a>),
    /// A borrowed symbolic variable.
    Var(VarView<'a>),
    /// A borrowed function call.
    Fun(FunView<'a>),
    /// A borrowed power.
    Pow(PowView<'a>),
    /// A borrowed product.
    Mul(MulView<'a>),
    /// A borrowed sum.
    Add(AddView<'a>),
}

impl Clone for AtomView<'_> {
    fn clone(&self) -> Self {
        *self
    }
}

impl Copy for AtomView<'_> {}

impl Eq for AtomView<'_> {}

impl<T: AtomCore> PartialEq<T> for AtomView<'_> {
    #[inline]
    fn eq(&self, other: &T) -> bool {
        self.get_data() == other.as_atom_view().get_data()
    }
}

impl<T: AtomCore> PartialEq<T> for Atom {
    #[inline]
    fn eq(&self, other: &T) -> bool {
        self.as_view() == other.as_atom_view()
    }
}

impl<T: AtomCore> PartialOrd<T> for AtomView<'_> {
    #[inline]
    fn partial_cmp(&self, other: &T) -> Option<Ordering> {
        Some(self.cmp(&other.as_atom_view()))
    }
}

impl<T: AtomCore> PartialOrd<T> for Atom {
    #[inline]
    fn partial_cmp(&self, other: &T) -> Option<Ordering> {
        Some(self.as_view().cmp(&other.as_atom_view()))
    }
}

macro_rules! impl_atom_eq_for_symbol {
    ($rhs:ty, $symbol:expr) => {
        impl PartialEq<$rhs> for AtomView<'_> {
            #[inline]
            fn eq(&self, other: &$rhs) -> bool {
                let other = InlineVar::new($symbol(other));
                *self == other.as_view()
            }
        }

        impl PartialEq<$rhs> for Atom {
            #[inline]
            fn eq(&self, other: &$rhs) -> bool {
                let other = InlineVar::new($symbol(other));
                self.as_view() == other.as_view()
            }
        }

        impl PartialOrd<$rhs> for AtomView<'_> {
            #[inline]
            fn partial_cmp(&self, other: &$rhs) -> Option<Ordering> {
                let other = InlineVar::new($symbol(other));
                Some(self.cmp(&other.as_view()))
            }
        }

        impl PartialOrd<$rhs> for Atom {
            #[inline]
            fn partial_cmp(&self, other: &$rhs) -> Option<Ordering> {
                let other = InlineVar::new($symbol(other));
                Some(self.as_view().cmp(&other.as_view()))
            }
        }
    };
}

impl_atom_eq_for_symbol!(Symbol, |other: &Symbol| *other);
impl_atom_eq_for_symbol!(&Symbol, |other: &&Symbol| **other);

impl PartialEq<Symbol> for &Atom {
    #[inline]
    fn eq(&self, other: &Symbol) -> bool {
        let other = InlineVar::new(*other);
        self.as_view() == other.as_view()
    }
}

impl PartialOrd<Symbol> for &Atom {
    #[inline]
    fn partial_cmp(&self, other: &Symbol) -> Option<Ordering> {
        let other = InlineVar::new(*other);
        Some(self.as_view().cmp(&other.as_view()))
    }
}

macro_rules! impl_ref_atom_eq {
    ($($rhs:ty),+ $(,)?) => {
        $(
            impl PartialEq<$rhs> for &Atom {
                #[inline]
                fn eq(&self, other: &$rhs) -> bool {
                    self.as_view() == other.as_atom_view()
                }
            }
        )+
    };
}

impl_ref_atom_eq!(
    AtomView<'_>,
    AtomOrView<'_>,
    InlineVar,
    InlineNum,
    Indeterminate,
    RecycledAtom,
    AliasedAtom,
);

#[inline]
fn eq_atom_num<T: Into<Coefficient>>(lhs: AtomView<'_>, rhs: T) -> bool {
    let rhs = Atom::num(rhs);
    lhs == rhs.as_view()
}

#[inline]
fn cmp_atom_num<T: Into<Coefficient>>(lhs: AtomView<'_>, rhs: T) -> Ordering {
    let rhs = Atom::num(rhs);
    lhs.cmp(&rhs.as_view())
}

macro_rules! impl_atom_eq_for_num {
    ($($ty:ty, $num:expr, $ref_num:expr;)+) => {
        $(
            impl PartialEq<$ty> for AtomView<'_> {
                #[inline]
                fn eq(&self, other: &$ty) -> bool {
                    eq_atom_num(*self, ($num)(other))
                }
            }

            impl PartialEq<&$ty> for AtomView<'_> {
                #[inline]
                fn eq(&self, other: &&$ty) -> bool {
                    eq_atom_num(*self, ($ref_num)(other))
                }
            }

            impl PartialEq<$ty> for Atom {
                #[inline]
                fn eq(&self, other: &$ty) -> bool {
                    eq_atom_num(self.as_view(), ($num)(other))
                }
            }

            impl PartialEq<&$ty> for Atom {
                #[inline]
                fn eq(&self, other: &&$ty) -> bool {
                    eq_atom_num(self.as_view(), ($ref_num)(other))
                }
            }

            impl PartialEq<$ty> for &Atom {
                #[inline]
                fn eq(&self, other: &$ty) -> bool {
                    eq_atom_num(self.as_view(), ($num)(other))
                }
            }

            impl PartialOrd<$ty> for AtomView<'_> {
                #[inline]
                fn partial_cmp(&self, other: &$ty) -> Option<Ordering> {
                    Some(cmp_atom_num(*self, ($num)(other)))
                }
            }

            impl PartialOrd<&$ty> for AtomView<'_> {
                #[inline]
                fn partial_cmp(&self, other: &&$ty) -> Option<Ordering> {
                    Some(cmp_atom_num(*self, ($ref_num)(other)))
                }
            }

            impl PartialOrd<$ty> for Atom {
                #[inline]
                fn partial_cmp(&self, other: &$ty) -> Option<Ordering> {
                    Some(cmp_atom_num(self.as_view(), ($num)(other)))
                }
            }

            impl PartialOrd<&$ty> for Atom {
                #[inline]
                fn partial_cmp(&self, other: &&$ty) -> Option<Ordering> {
                    Some(cmp_atom_num(self.as_view(), ($ref_num)(other)))
                }
            }

            impl PartialOrd<$ty> for &Atom {
                #[inline]
                fn partial_cmp(&self, other: &$ty) -> Option<Ordering> {
                    Some(cmp_atom_num(self.as_view(), ($num)(other)))
                }
            }
        )+
    };
}

macro_rules! impl_atom_eq_for_coefficient {
    ($($ty:ty),+ $(,)?) => {
        impl_atom_eq_for_num!(
            $($ty, |other: &$ty| other.clone(), |other: &&$ty| (*other).clone();)+
        );
    };
}

impl_atom_eq_for_coefficient!(
    Coefficient,
    Integer,
    Rational,
    Float,
    Complex<Rational>,
    Complex<Float>,
    i8,
    i16,
    i32,
    i64,
    i128,
    isize,
    u8,
    u16,
    u32,
    u64,
    u128,
    usize,
    f64,
    (i8, i8),
    (i16, i16),
    (i32, i32),
    (i64, i64),
    (i128, i128),
    (isize, isize),
    (u8, u8),
    (u16, u16),
    (u32, u32),
    (u64, u64),
    (u128, u128),
    (usize, usize),
);

impl_atom_eq_for_num!(
    crate::coefficient::CoefficientView<'_>,
    |other: &crate::coefficient::CoefficientView<'_>| other.to_owned(),
    |other: &&crate::coefficient::CoefficientView<'_>| (*other).to_owned();
);

#[cfg(feature = "integer-gmp")]
impl_atom_eq_for_coefficient!(rug::Integer, rug::Rational);

impl Ord for AtomView<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.get_data().cmp(other.get_data())
    }
}

impl Hash for AtomView<'_> {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        match self {
            AtomView::Num(a) => a.hash(state),
            AtomView::Var(a) => a.hash(state),
            AtomView::Fun(a) => a.hash(state),
            AtomView::Pow(a) => a.hash(state),
            AtomView::Mul(a) => a.hash(state),
            AtomView::Add(a) => a.hash(state),
        }
    }
}

impl std::fmt::Display for AtomView<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render().fmt(f)
    }
}

impl From<Symbol> for Atom {
    /// Convert a symbol to an atom. This will allocate memory.
    fn from(symbol: Symbol) -> Atom {
        Atom::var(symbol)
    }
}

impl From<&Symbol> for Atom {
    /// Convert a symbol to an atom. This will allocate memory.
    fn from(symbol: &Symbol) -> Atom {
        Atom::var(*symbol)
    }
}

impl From<AtomView<'_>> for Atom {
    /// Convert an `AtomView` to an atom. This will allocate memory.
    fn from(view: AtomView) -> Atom {
        view.to_owned()
    }
}

impl<'a> From<NumView<'a>> for AtomView<'a> {
    fn from(n: NumView<'a>) -> AtomView<'a> {
        AtomView::Num(n)
    }
}

impl<'a> From<VarView<'a>> for AtomView<'a> {
    fn from(n: VarView<'a>) -> AtomView<'a> {
        AtomView::Var(n)
    }
}

impl<'a> From<FunView<'a>> for AtomView<'a> {
    fn from(n: FunView<'a>) -> AtomView<'a> {
        AtomView::Fun(n)
    }
}

impl<'a> From<MulView<'a>> for AtomView<'a> {
    fn from(n: MulView<'a>) -> AtomView<'a> {
        AtomView::Mul(n)
    }
}

impl<'a> From<AddView<'a>> for AtomView<'a> {
    fn from(n: AddView<'a>) -> AtomView<'a> {
        AtomView::Add(n)
    }
}

/// A copy-on-write structure for `Atom` and `AtomView`.
#[derive(Clone, Debug)]
pub enum AtomOrView<'a> {
    /// An owned expression.
    Atom(Atom),
    /// A variable stored inline without a heap allocation.
    InlineVar(InlineVar),
    /// A borrowed expression.
    View(AtomView<'a>),
}

impl Borrow<[u8]> for AtomOrView<'_> {
    fn borrow(&self) -> &[u8] {
        self.as_view().get_data()
    }
}

impl KeyLookup for AtomOrView<'_> {}

impl std::fmt::Display for AtomOrView<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_view().fmt(f)
    }
}

impl PartialEq for AtomOrView<'_> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_view().eq(&other.as_view())
    }
}

impl Eq for AtomOrView<'_> {}

impl PartialOrd for AtomOrView<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for AtomOrView<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.as_view().cmp(&other.as_view())
    }
}

impl Hash for AtomOrView<'_> {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.as_view().hash(state)
    }
}

impl<'a, T> From<T> for AtomOrView<'a>
where
    T: Into<Coefficient>,
{
    fn from(v: T) -> AtomOrView<'a> {
        AtomOrView::Atom(Atom::num(v.into()))
    }
}

impl<'a> From<Symbol> for AtomOrView<'a> {
    fn from(s: Symbol) -> AtomOrView<'a> {
        AtomOrView::InlineVar(InlineVar::new(s))
    }
}

impl<'a> From<&'a Symbol> for AtomOrView<'a> {
    fn from(s: &'a Symbol) -> AtomOrView<'a> {
        (*s).into()
    }
}

impl<'a> From<Atom> for AtomOrView<'a> {
    fn from(a: Atom) -> AtomOrView<'a> {
        AtomOrView::Atom(a)
    }
}

impl<'a> From<&'a Atom> for AtomOrView<'a> {
    fn from(a: &'a Atom) -> AtomOrView<'a> {
        AtomOrView::View(a.as_view())
    }
}

impl<'a> From<InlineVar> for AtomOrView<'a> {
    fn from(a: InlineVar) -> AtomOrView<'a> {
        AtomOrView::InlineVar(a)
    }
}

impl<'a> From<&'a InlineVar> for AtomOrView<'a> {
    fn from(a: &'a InlineVar) -> AtomOrView<'a> {
        AtomOrView::InlineVar(*a)
    }
}

impl<'a> From<AtomView<'a>> for AtomOrView<'a> {
    fn from(a: AtomView<'a>) -> AtomOrView<'a> {
        AtomOrView::View(a)
    }
}

impl<'a> From<&AtomView<'a>> for AtomOrView<'a> {
    fn from(a: &AtomView<'a>) -> AtomOrView<'a> {
        AtomOrView::View(*a)
    }
}

impl<'a> AtomOrView<'a> {
    /// Return an owned expression, copying the contents only when they are borrowed
    /// or stored as an inline variable.
    pub fn into_owned(self) -> Atom {
        match self {
            AtomOrView::Atom(a) => a,
            AtomOrView::InlineVar(v) => Atom::var(v.get_symbol()),
            AtomOrView::View(a) => a.to_owned(),
        }
    }

    #[inline(always)]
    /// Borrow the expression without allocating.
    pub fn as_view(&'a self) -> AtomView<'a> {
        match self {
            AtomOrView::Atom(a) => a.as_view(),
            AtomOrView::InlineVar(v) => v.as_view(),
            AtomOrView::View(a) => *a,
        }
    }

    /// Return mutable owned storage, first copying a borrowed expression or
    /// materializing an inline variable when necessary.
    pub fn as_mut(&mut self) -> &mut Atom {
        match self {
            AtomOrView::Atom(a) => a,
            AtomOrView::InlineVar(v) => {
                let mut oa = Atom::default();
                oa.set_from_view(&v.as_view());
                *self = AtomOrView::Atom(oa);
                match self {
                    AtomOrView::Atom(a) => a,
                    _ => unreachable!(),
                }
            }
            AtomOrView::View(a) => {
                let mut oa = Atom::default();
                oa.set_from_view(a);
                *self = AtomOrView::Atom(oa);
                match self {
                    AtomOrView::Atom(a) => a,
                    _ => unreachable!(),
                }
            }
        }
    }
}

impl<'a> AtomView<'a> {
    /// Returns the `index`-th child of this atom, if it exists.
    pub fn index(&self, index: usize) -> Option<AtomView<'a>> {
        match self {
            AtomView::Num(_) => None,
            AtomView::Var(_) => None,
            AtomView::Fun(f) => f.iter().nth(index),
            AtomView::Pow(p) => p.iter().nth(index),
            AtomView::Mul(m) => m.iter().nth(index),
            AtomView::Add(a) => a.iter().nth(index),
        }
    }

    /// Returns the `index[0]`-th child of this atom, and recursively applies `multi_index` to the remaining indices.
    pub fn multi_index(&self, index: &[usize]) -> Option<AtomView<'a>> {
        if index.is_empty() {
            return Some(*self);
        }
        self.index(index[0])
            .and_then(|view| view.multi_index(&index[1..]))
    }
}

impl AtomView<'_> {
    /// Copy this view into a new owned expression.
    pub fn to_owned(&self) -> Atom {
        match self {
            AtomView::Num(value) => Atom::Num(value.to_owned()),
            AtomView::Var(value) => Atom::Var(value.to_owned()),
            AtomView::Fun(value) => Atom::Fun(value.to_owned()),
            AtomView::Pow(value) => Atom::Pow(value.to_owned()),
            AtomView::Mul(value) => Atom::Mul(value.to_owned()),
            AtomView::Add(value) => Atom::Add(value.to_owned()),
        }
    }

    /// Replace `target` with a copy of this view, reusing its allocation.
    pub fn clone_into(&self, target: &mut Atom) {
        target.set_from_view(self);
    }

    /// Print the view using the portable [`PrintOptions::file()`] options.
    pub fn to_plain_string(&self) -> String {
        self.render().file().to_string()
    }

    /// Get the number of terms.
    pub fn nterms(&self) -> usize {
        if let AtomView::Add(a) = self {
            a.get_nargs()
        } else {
            1
        }
    }

    /// Print statistics about the operation `op`, such as its duration and term growth.
    pub fn with_stats<F: Fn(AtomView) -> Atom>(&self, op: F, o: &StatsOptions) -> Atom {
        let start_time = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or(std::time::Duration::from_secs(0));

        let t = std::time::Instant::now();
        let out = op(*self);
        let dt = t.elapsed();
        o.print(*self, out.as_view(), start_time, dt);
        out
    }

    /// Return whether the expression is already the number zero.
    ///
    /// An expression that is mathematically zero but has not simplified to zero
    /// returns `false`. Use [`check_zero`](Self::check_zero) to test such identities.
    /// See [`AtomCore::is_zero`] for examples.
    #[inline]
    pub fn is_zero(&self) -> bool {
        if let AtomView::Num(n) = self {
            n.is_zero()
        } else {
            false
        }
    }

    #[inline]
    /// Return whether this view is a numerical one; no symbolic simplification is performed.
    pub fn is_one(&self) -> bool {
        if let AtomView::Num(n) = self {
            n.is_one()
        } else {
            false
        }
    }

    /// Subtract two atoms and return the buffer that contains the unnormalized result.
    pub(crate) fn sub_no_norm(&self, workspace: &Workspace, rhs: AtomView<'_>) -> RecycledAtom {
        let mut e = workspace.new_atom();
        let a = e.to_add();

        // TODO: check if self or rhs is add
        a.extend(*self);
        a.extend(rhs.neg_no_norm(workspace).as_view());
        e
    }

    /// Multiply two atoms and return the buffer that contains the unnormalized result.
    pub(crate) fn mul_no_norm(&self, workspace: &Workspace, rhs: AtomView<'_>) -> RecycledAtom {
        let mut e = workspace.new_atom();
        let a = e.to_mul();

        // TODO: check if self or rhs is mul
        a.extend(*self);
        a.extend(rhs);
        e
    }

    /// Construct `self^exp` and return the buffer that contains the unnormalized result.
    pub(crate) fn pow_no_norm(&self, workspace: &Workspace, exp: AtomView<'_>) -> RecycledAtom {
        let mut e = workspace.new_atom();
        e.to_pow(*self, exp);
        e
    }

    /// Divide `self` by `div` and return the buffer that contains the unnormalized result.
    pub(crate) fn div_no_norm(&self, workspace: &Workspace, div: AtomView<'_>) -> RecycledAtom {
        self.mul_no_norm(
            workspace,
            div.pow_no_norm(workspace, workspace.new_num(-1).as_view())
                .as_view(),
        )
    }

    /// Negate `self` and return the buffer that contains the unnormalized result.
    pub(crate) fn neg_no_norm(&self, workspace: &Workspace) -> RecycledAtom {
        self.mul_no_norm(workspace, workspace.new_num(-1).as_view())
    }

    /// Add `self` and `rhs`, writing the result in `out`.
    pub fn add_with_ws_into(&self, workspace: &Workspace, rhs: AtomView<'_>, out: &mut Atom) {
        self.add_normalized(rhs, workspace, out);
    }

    /// Subtract `rhs` from `self, writing the result in `out`.
    pub fn sub_with_ws_into(&self, workspace: &Workspace, rhs: AtomView<'_>, out: &mut Atom) {
        self.sub_no_norm(workspace, rhs)
            .as_view()
            .normalize(workspace, out);
    }

    /// Multiply `self` and `rhs`, writing the result in `out`.
    pub fn mul_with_ws_into(&self, workspace: &Workspace, rhs: AtomView<'_>, out: &mut Atom) {
        self.mul_no_norm(workspace, rhs)
            .as_view()
            .normalize(workspace, out);
    }

    /// Construct `self^exp`, writing the result in `out`.
    pub fn pow_with_ws_into(&self, workspace: &Workspace, exp: AtomView<'_>, out: &mut Atom) {
        self.pow_no_norm(workspace, exp)
            .as_view()
            .normalize(workspace, out);
    }

    /// Divide `self` by `div`, writing the result in `out`.
    pub fn div_with_ws_into(&self, workspace: &Workspace, div: AtomView<'_>, out: &mut Atom) {
        self.div_no_norm(workspace, div)
            .as_view()
            .normalize(workspace, out);
    }

    /// Negate `self`, writing the result in `out`.
    pub fn neg_with_ws_into(&self, workspace: &Workspace, out: &mut Atom) {
        self.neg_no_norm(workspace)
            .as_view()
            .normalize(workspace, out);
    }

    /// Return the size in bytes of the expression's encoded representation,
    /// excluding separately stored symbol metadata.
    pub fn get_byte_size(&self) -> usize {
        self.get_data().len()
    }
}

/// A mathematical expression.
///
/// Most operations are implemented in the [AtomCore] trait.
///
/// With the `serde` feature, serialization uses [`AtomCore::export`] to include
/// the expression and its required state. Deserialization uses [`Atom::import`]
/// and returns an error if imported symbols conflict with the current state.
///
/// # Examples
///
/// Parse a new expression and expand it:
///
/// ```
/// use symbolica::prelude::*;
///
/// let a = parse!("(x+1)^2");
/// let b = a.expand();
/// let r = parse!("x^2+2x+1");
/// assert_eq!(b, r);
/// ```
///
/// Create a new symbol and use it in an expression:
///
/// ```
/// use symbolica::prelude::*;
///
/// let x = symbol!("x");
/// let expr = Atom::var(x) + 1;
/// let p = parse!("x + 1");
/// assert_eq!(expr, p);
/// ```
///
/// Define a function with attributes and use it in an expression:
///
/// ```
/// use symbolica::prelude::*;
///
/// let f = symbol!("f"; Symmetric);
/// let expr = function!(f, 3, 2) + (1, 4);
/// let p = parse!("f(2,3) + 1/4");
/// assert_eq!(expr, p);
/// ```
///
/// # Output
///
/// The output can be controlled with
/// ```
/// use symbolica::prelude::*;
/// let a = parse!("x^2+cos(x)");
/// println!("{:80}", a); // print the expression with indentation and line breaks to fit within 80 characters
/// println!("{:+}", a); // print with a leading sign
/// println!("{:#}", a); // print the namespace in front of every variable (e.g. `test::x`)
/// println!("{}", hide_namespace!(a)); // hide the current namespace
/// println!("{:>+}", a); // print with a leading sign and print every term on a new line
/// ```
///
/// Choose a preset with [`RenderExt::render`] or customize it with
/// [`crate::printer::RenderOptions`]. Use `a.render().file()` to include
/// namespaces and preserve floating-point precision.
///
/// ```
/// use symbolica::prelude::*;
/// let a = parse!("x^2+cos(x)");
/// println!("{}", a.render().latex());
/// println!("{}", a.render().mathematica());
/// println!("{}", a.render().file());
/// let options = RenderOptions::new().color_builtin_symbols(true);
/// println!("{}", a.render().with(&options));
/// ```
#[must_use]
#[derive(Clone)]
#[cfg_attr(
    feature = "bincode",
    derive(bincode_trait_derive::BorrowDecodeFromDecode),
    trait_decode(trait = crate::state::HasStateMap)
)]
pub enum Atom {
    /// An owned numerical coefficient.
    Num(Num),
    /// An owned symbolic variable.
    Var(Var),
    /// An owned function call.
    Fun(Fun),
    /// An owned power.
    Pow(Pow),
    /// An owned product.
    Mul(Mul),
    /// An owned sum.
    Add(Add),
    /// The exact number zero, requiring no heap allocation.
    Zero,
}

impl Atom {
    /// The number suffix that represents the imaginary unit.
    /// The suffix `i` can also be used for parsing (e.g. `2+3𝑖` or `2+3i`).
    pub const I_STR: &'static str = "𝑖";

    /// The imaginary unit.
    pub fn i() -> Atom {
        Atom::num(Complex::<Rational>::new_i())
    }

    /// The zero atom.
    pub fn zero() -> Atom {
        Atom::Zero
    }

    /// The one atom.
    pub fn one() -> Atom {
        Atom::num(1)
    }
}

impl Default for Atom {
    /// Create an atom that represents the number 0.
    #[inline]
    fn default() -> Self {
        Atom::Zero
    }
}

impl std::fmt::Display for Atom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.render().fmt(f)
    }
}

impl std::fmt::Debug for Atom {
    fn fmt(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_view().fmt(fmt)
    }
}

impl From<Num> for Atom {
    fn from(n: Num) -> Atom {
        Atom::Num(n)
    }
}

impl From<Var> for Atom {
    fn from(n: Var) -> Atom {
        Atom::Var(n)
    }
}

impl From<Add> for Atom {
    fn from(n: Add) -> Atom {
        Atom::Add(n)
    }
}

impl From<Mul> for Atom {
    fn from(n: Mul) -> Atom {
        Atom::Mul(n)
    }
}

impl From<Fun> for Atom {
    fn from(n: Fun) -> Atom {
        Atom::Fun(n)
    }
}

impl Eq for Atom {}

impl Hash for Atom {
    #[inline(always)]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.as_view().get_data().hash(state)
    }
}

impl Ord for Atom {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        if self.as_view().get_data() == other.as_view().get_data() {
            Ordering::Equal
        } else {
            self.cmp_unequal(other)
        }
    }
}

impl Atom {
    // Equal owned keys need only their bytes. Keep full view construction in
    // this fallback so it does not enlarge the common equality-only path.
    #[inline(never)]
    fn cmp_unequal(&self, other: &Self) -> Ordering {
        self.as_view().cmp_structural(&other.as_view())
    }
}

/// Access a child expression by a single index or by a path of nested indices.
pub trait AtomIndex<T> {
    /// Returns the `index`-th sub-atom of this atom
    fn index(&self, index: T) -> Option<AtomView<'_>>;
}

impl<T: AtomCore> AtomIndex<usize> for T {
    fn index(&self, index: usize) -> Option<AtomView<'_>> {
        self.as_atom_view().index(index)
    }
}

impl<T: AtomCore, I: AsRef<[usize]> + ?Sized> AtomIndex<&I> for T {
    fn index(&self, index: &I) -> Option<AtomView<'_>> {
        self.as_atom_view().multi_index(index.as_ref())
    }
}

impl<T: AtomCore, const N: usize> AtomIndex<[usize; N]> for T {
    fn index(&self, index: [usize; N]) -> Option<AtomView<'_>> {
        self.as_atom_view().multi_index(index.as_slice())
    }
}

impl<T: AtomCore> AtomIndex<(usize, usize)> for T {
    fn index(&self, index: (usize, usize)) -> Option<AtomView<'_>> {
        self.as_atom_view().multi_index(&[index.0, index.1])
    }
}

impl<T: AtomCore> AtomIndex<(usize, usize, usize)> for T {
    fn index(&self, index: (usize, usize, usize)) -> Option<AtomView<'_>> {
        self.as_atom_view()
            .multi_index(&[index.0, index.1, index.2])
    }
}

impl<T: AtomCore> AtomIndex<(usize, usize, usize, usize)> for T {
    fn index(&self, index: (usize, usize, usize, usize)) -> Option<AtomView<'_>> {
        self.as_atom_view()
            .multi_index(&[index.0, index.1, index.2, index.3])
    }
}

impl Atom {
    /// Create an atom that represents the number 0.
    pub fn new() -> Atom {
        Atom::default()
    }

    /// Parse an atom from a string, using `namespace` if no explicit namespace is provided.
    /// Prefer to use [parse!](crate::parse) instead, as this attaches positional information
    /// for new symbol definitions.
    ///
    /// # Examples
    /// ```rust
    /// use symbolica::prelude::*;
    /// let x = Atom::parse("x", "test", Default::default()).unwrap();
    /// assert_eq!(x.to_canonical_string(), "test::{}::x");
    /// ```
    pub fn parse<T: AsRef<str>, U: Into<Cow<'static, str>>>(
        input: T,
        namespace: U,
        settings: ParseSettings,
    ) -> Result<Atom, String> {
        Self::parse_with_default_namespace(
            DefaultNamespace {
                namespace: namespace.into(),
                data: input.as_ref(),
                file: "".into(),
                line: 0,
            },
            settings,
        )
    }

    /// Parse an atom from a namespaced string. Prefer to use [parse!](crate::parse) instead.
    ///
    /// # Examples
    /// ```rust
    /// use symbolica::{atom::Atom, wrap_input, with_default_namespace, parser::ParseSettings};
    /// let x = Atom::parse_with_default_namespace(wrap_input!("x"), ParseSettings::default()).unwrap();
    /// let x_2 = Atom::parse_with_default_namespace(with_default_namespace!("x_2", "b"), ParseSettings::default()).unwrap();
    /// assert!(x != x_2);
    /// ```
    pub fn parse_with_default_namespace<T: AsRef<str>>(
        input: DefaultNamespace<T>,
        settings: ParseSettings,
    ) -> Result<Atom, String> {
        let mut name_map = HashMap::default();
        Workspace::get_local().with(|ws| {
            let t = Token::parse_with_atom_info(
                input.data.as_ref(),
                settings,
                Some((&input, &mut name_map, ws)),
            )?;

            // drop the input data before parsing further
            let ns = DefaultNamespace {
                data: "",
                namespace: input.namespace,
                file: input.file,
                line: input.line,
            };
            drop(input.data);

            t.to_atom(&ns, &mut name_map, ws)
        })
    }

    /// Create a new atom that represents a variable.
    #[inline]
    pub fn var(id: Symbol) -> Atom {
        Var::new(id).into()
    }

    /// Create a new atom that represents a number.
    #[inline]
    pub fn num<T: Into<Coefficient>>(num: T) -> Atom {
        let c = num.into();
        if c.is_zero() {
            Atom::Zero
        } else {
            Num::new(c).into()
        }
    }

    /// Return whether the expression is already the number zero.
    ///
    /// An expression that is mathematically zero but has not simplified to zero
    /// returns `false`. Use [`check_zero`](Self::check_zero) to test such identities.
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// assert!(parse!("0").is_zero());
    /// let identity = parse!("(x+1)^2-x^2-2*x-1");
    /// assert!(!identity.is_zero());
    /// assert_eq!(identity.check_zero(), ConditionResult::True);
    /// ```
    #[inline]
    pub fn is_zero(&self) -> bool {
        self.as_view().is_zero()
    }

    /// Test whether this expression is identically zero using the default settings.
    ///
    /// Returns `True` for a zero identity, `False` for a nonzero result, or
    /// `Inconclusive` if undecided. See [`AtomCore::check_zero`] for examples and
    /// the numerical and user-defined function limitations on nonzero results.
    #[inline]
    pub fn check_zero(&self) -> crate::id::ConditionResult {
        self.as_view().check_zero()
    }

    /// Test for an identically zero expression with configurable sampling and precision.
    /// Defaults match [`check_zero`](Self::check_zero). See [`AtomCore::check_zero_with`]
    /// for examples and the interpretation of floating coefficients.
    #[inline]
    pub fn check_zero_with(&self, settings: &ZeroTestSettings) -> crate::id::ConditionResult {
        self.as_view().check_zero_with(settings)
    }

    /// Test whether two expressions are mathematically equal using the default settings.
    ///
    /// Returns `True`, `False`, or `Inconclusive`. See [`AtomCore::check_equal`]
    /// for examples and the numerical and user-defined function limitations.
    #[inline]
    pub fn check_equal<'a, T: Into<AtomOrView<'a>>>(&self, other: T) -> crate::id::ConditionResult {
        self.as_view().check_equal(other)
    }

    /// Test mathematical equality with configurable sampling and precision.
    /// See [`AtomCore::check_equal_with`] for examples and the interpretation of
    /// floating coefficients in both expressions.
    #[inline]
    pub fn check_equal_with<'a, T: Into<AtomOrView<'a>>>(
        &self,
        other: T,
        settings: &ZeroTestSettings,
    ) -> crate::id::ConditionResult {
        self.as_view().check_equal_with(other, settings)
    }

    #[inline]
    /// Return whether this atom is a numerical one; no symbolic simplification is performed.
    pub fn is_one(&self) -> bool {
        self.as_view().is_one()
    }

    /// Get the number of terms in the expression.
    pub fn nterms(&self) -> usize {
        self.as_view().nterms()
    }

    /// Print the atom using the portable [`PrintOptions::file()`] options.
    pub fn to_plain_string(&self) -> String {
        self.render().file().to_string()
    }

    /// Print statistics about the operation `op`, such as its duration and term growth.
    pub fn with_stats<F: Fn(AtomView) -> Atom>(&self, op: F, o: &StatsOptions) -> Atom {
        self.as_view().with_stats(op, o)
    }

    /// Repeatedly apply an operation on the atom until the atom no longer changes.
    pub fn repeat_map<F: Fn(AtomView) -> Atom>(&mut self, op: F) {
        let mut res;
        loop {
            res = op(self.as_view());
            if res == *self {
                break;
            }
            std::mem::swap(self, &mut res);
        }
    }

    #[inline]
    /// Replace this atom with a coefficient, reusing its allocation, and return
    /// mutable access to the new number.
    pub fn to_num<T: Into<Coefficient>>(&mut self, coeff: T) -> &mut Num {
        match self {
            Atom::Num(value) => {
                value.set_from_coeff(coeff.into());
                value
            }
            atom => {
                let buffer = std::mem::replace(atom, Atom::Zero).into_raw();
                *atom = Atom::Num(Num::new_into(coeff.into(), buffer));
                let Atom::Num(value) = atom else {
                    unreachable!()
                };
                value
            }
        }
    }

    #[inline]
    /// Replace this atom with the variable `id`, reusing its allocation.
    pub fn to_var(&mut self, id: Symbol) -> &mut Var {
        let buffer = std::mem::replace(self, Atom::Zero).into_raw();
        *self = Atom::Var(Var::new_into(id, buffer));
        if let Atom::Var(n) = self {
            n
        } else {
            unreachable!()
        }
    }

    #[inline]
    /// Replace this atom with an empty function call headed by `id`, reusing
    /// its allocation. Normalize after adding arguments.
    pub fn to_fun(&mut self, id: Symbol) -> &mut Fun {
        let buffer = std::mem::replace(self, Atom::Zero).into_raw();
        *self = Atom::Fun(Fun::new_into(id, buffer));
        if let Atom::Fun(n) = self {
            n
        } else {
            unreachable!()
        }
    }

    #[inline]
    /// Replace this atom with the unnormalized power `base^exp`, reusing its allocation.
    pub fn to_pow(&mut self, base: AtomView, exp: AtomView) -> &mut Pow {
        match self {
            Atom::Pow(value) => {
                value.set_from_base_and_exp(base, exp);
                value
            }
            atom => {
                let buffer = std::mem::replace(atom, Atom::Zero).into_raw();
                *atom = Atom::Pow(Pow::new_into(base, exp, buffer));
                let Atom::Pow(value) = atom else {
                    unreachable!()
                };
                value
            }
        }
    }

    #[inline]
    /// Replace this atom with an empty, unnormalized product, reusing its allocation.
    /// Normalize after adding factors.
    pub fn to_mul(&mut self) -> &mut Mul {
        match self {
            Atom::Mul(value) => {
                value.clear();
                value
            }
            atom => {
                let buffer = std::mem::replace(atom, Atom::Zero).into_raw();
                *atom = Atom::Mul(Mul::new_into(buffer));
                let Atom::Mul(value) = atom else {
                    unreachable!()
                };
                value
            }
        }
    }

    #[inline]
    /// Replace this atom with an empty, unnormalized sum, reusing its allocation.
    /// Normalize after adding terms.
    pub fn to_add(&mut self) -> &mut Add {
        match self {
            Atom::Add(value) => {
                value.clear();
                value
            }
            atom => {
                let buffer = std::mem::replace(atom, Atom::Zero).into_raw();
                *atom = Atom::Add(Add::new_into(buffer));
                let Atom::Add(value) = atom else {
                    unreachable!()
                };
                value
            }
        }
    }

    #[inline(always)]
    /// Consume the atom and return its underlying byte buffer. The allocation-free
    /// zero variant returns an empty buffer.
    pub fn into_raw(self) -> RawAtom {
        match self {
            Atom::Num(n) => n.into_raw(),
            Atom::Var(v) => v.into_raw(),
            Atom::Fun(f) => f.into_raw(),
            Atom::Pow(p) => p.into_raw(),
            Atom::Mul(m) => m.into_raw(),
            Atom::Add(a) => a.into_raw(),
            Atom::Zero => RawAtom::new(),
        }
    }

    #[inline(always)]
    /// Replace this atom with a copy of `view`, reusing its allocation.
    pub fn set_from_view(&mut self, view: &AtomView) {
        match (self, view) {
            (Atom::Num(out), AtomView::Num(input)) => out.set_from_view(input),
            (Atom::Var(out), AtomView::Var(input)) => out.set_from_view(input),
            (Atom::Fun(out), AtomView::Fun(input)) => out.set_from_view(input),
            (Atom::Pow(out), AtomView::Pow(input)) => out.set_from_view(input),
            (Atom::Mul(out), AtomView::Mul(input)) => out.set_from_view(input),
            (Atom::Add(out), AtomView::Add(input)) => out.set_from_view(*input),
            (atom, _) => {
                let buffer = std::mem::replace(atom, Atom::Zero).into_raw();
                *atom = match view {
                    AtomView::Num(n) => Atom::Num(Num::from_view_into(n, buffer)),
                    AtomView::Var(v) => Atom::Var(Var::from_view_into(v, buffer)),
                    AtomView::Fun(f) => Atom::Fun(Fun::from_view_into(f, buffer)),
                    AtomView::Pow(p) => Atom::Pow(Pow::from_view_into(p, buffer)),
                    AtomView::Mul(m) => Atom::Mul(Mul::from_view_into(m, buffer)),
                    AtomView::Add(a) => Atom::Add(Add::from_view_into(a, buffer)),
                };
            }
        }
    }

    #[inline(always)]
    /// Borrow the expression without copying its storage.
    pub fn as_view(&self) -> AtomView<'_> {
        match self {
            Atom::Num(n) => AtomView::Num(n.to_num_view()),
            Atom::Var(v) => AtomView::Var(v.to_var_view()),
            Atom::Fun(f) => AtomView::Fun(f.to_fun_view()),
            Atom::Pow(p) => AtomView::Pow(p.to_pow_view()),
            Atom::Mul(m) => AtomView::Mul(m.to_mul_view()),
            Atom::Add(a) => AtomView::Add(a.to_add_view()),
            Atom::Zero => AtomView::ZERO,
        }
    }

    #[inline(always)]
    pub(crate) fn set_normalized(&mut self, normalized: bool) {
        match self {
            Atom::Num(_) => {}
            Atom::Var(_) => {}
            Atom::Fun(a) => a.set_normalized(normalized),
            Atom::Pow(a) => a.set_normalized(normalized),
            Atom::Mul(a) => a.set_normalized(normalized),
            Atom::Add(a) => a.set_normalized(normalized),
            Atom::Zero => {}
        }
    }
}

/// A constructor of a function. Consider using the [function!](crate::function) macro instead.
///
/// For example:
/// ```
/// # use symbolica::prelude::*;
/// # fn main() {
/// let f_id = symbol!("f"; Symmetric);
/// let fb = FunctionBuilder::new(f_id);
/// let a = fb
///     .add_arg(&Atom::num(3))
///     .add_arg(&Atom::num(2))
///     .add_arg(&Atom::num(1))
///     .finish();
///
/// println!("{}", a);
/// # }
/// ```
#[derive(Clone)]
pub struct FunctionBuilder {
    handle: RecycledAtom,
}

impl FunctionBuilder {
    /// Create a new `FunctionBuilder`.
    pub fn new(name: Symbol) -> FunctionBuilder {
        let mut a = RecycledAtom::new();
        a.to_fun(name);
        FunctionBuilder { handle: a }
    }

    /// Create a new `FunctionBuilder` from a variable or function. For other input, this function will panic.
    ///
    /// ```
    /// # use symbolica::prelude::*;
    /// let f_id = parse!("f(1,2)");
    /// let fb = FunctionBuilder::from_atom(parse!("f(1,2)")).add_arg(3).finish();
    /// assert_eq!(fb, parse!("f(1,2,3)"));
    /// ```
    pub fn from_atom<'a, T: Into<AtomOrView<'a>>>(atom: T) -> FunctionBuilder {
        Self::try_from_atom(atom).unwrap()
    }

    /// Try to create a new `FunctionBuilder` from an atom that is a variable or function, otherwise return an error.
    pub fn try_from_atom<'a, T: Into<AtomOrView<'a>>>(atom: T) -> Result<FunctionBuilder, String> {
        let a = atom.into();
        if let AtomView::Fun(_) = a.as_view() {
            Ok(FunctionBuilder {
                handle: a.into_owned().into(),
            })
        } else if let AtomView::Var(v) = a.as_view() {
            Ok(FunctionBuilder::new(v.get_symbol()))
        } else {
            Err("Atom must be a function or variable".to_string())
        }
    }

    /// Add an argument to the function.
    pub fn add_arg<'a, T: Into<AtomOrView<'a>>>(mut self, arg: T) -> FunctionBuilder {
        if let Atom::Fun(f) = self.handle.deref_mut() {
            f.add_arg(arg.into().as_view());
        }

        self
    }

    /// Add multiple arguments to the function.
    pub fn add_args<'a, I, T>(mut self, args: I) -> FunctionBuilder
    where
        I: IntoIterator<Item = T>,
        T: Into<AtomOrView<'a>>,
    {
        if let Atom::Fun(f) = self.handle.deref_mut() {
            f.add_args_iter(args.into_iter().map(Into::into));
        }

        self
    }

    /// Finish the function construction and return an `Atom`.
    pub fn finish(self) -> Atom {
        Workspace::get_local().with(|ws| {
            let mut f = ws.new_atom();
            self.handle.as_view().normalize(ws, &mut f);
            f.into_inner()
        })
    }
}

/// A trait that allows to add an argument to a function builder.
pub trait FunctionArgument {
    /// Append this value as an argument and return the updated builder.
    fn add_arg_to_function_builder(&self, f: FunctionBuilder) -> FunctionBuilder;
}

/// A trait that allows to add multiple arguments to a function builder.
pub trait FunctionArguments {
    /// Append these values as arguments and return the updated builder.
    fn add_args_to_function_builder(self, f: FunctionBuilder) -> FunctionBuilder;
}

impl FunctionArguments for () {
    fn add_args_to_function_builder(self, f: FunctionBuilder) -> FunctionBuilder {
        f
    }
}

macro_rules! impl_single_function_arguments {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl FunctionArguments for $ty {
                fn add_args_to_function_builder(self, f: FunctionBuilder) -> FunctionBuilder {
                    <$ty as FunctionArgument>::add_arg_to_function_builder(&self, f)
                }
            }
        )+
    };
}

// explicit list required, since x.call((1, 2)) can mean x(1,2) or x(1/2)
impl_single_function_arguments!(
    Atom,
    &Atom,
    &mut Atom,
    AtomView<'_>,
    &AtomView<'_>,
    Symbol,
    &Symbol,
    Coefficient,
    &Coefficient,
    Integer,
    Rational,
    Float,
    Complex<Rational>,
    Complex<Float>,
    i8,
    &i8,
    i16,
    &i16,
    i32,
    &i32,
    i64,
    &i64,
    i128,
    &i128,
    isize,
    &isize,
    u8,
    &u8,
    u16,
    &u16,
    u32,
    &u32,
    u64,
    &u64,
    u128,
    &u128,
    usize,
    &usize,
    f64,
    &f64,
);

macro_rules! impl_function_arguments {
    ($(($ty:ident, $var:ident)),+) => {
        impl<$($ty: FunctionArgument),+> FunctionArguments for ($($ty,)+) {
            fn add_args_to_function_builder(self, f: FunctionBuilder) -> FunctionBuilder {
                let ($($var,)+) = self;
                $(
                    let f = FunctionArgument::add_arg_to_function_builder(&$var, f);
                )+
                f
            }
        }
    };
}

impl_function_arguments!((A, a));
impl_function_arguments!((A, a), (B, b));
impl_function_arguments!((A, a), (B, b), (C, c));
impl_function_arguments!((A, a), (B, b), (C, c), (D, d));
impl_function_arguments!((A, a), (B, b), (C, c), (D, d), (E, e));
impl_function_arguments!((A, a), (B, b), (C, c), (D, d), (E, e), (F, f));
impl_function_arguments!((A, a), (B, b), (C, c), (D, d), (E, e), (F, f), (G, g));
impl_function_arguments!(
    (A, a),
    (B, b),
    (C, c),
    (D, d),
    (E, e),
    (F, f),
    (G, g),
    (H, h)
);
impl_function_arguments!(
    (A, a),
    (B, b),
    (C, c),
    (D, d),
    (E, e),
    (F, f),
    (G, g),
    (H, h),
    (I, i)
);
impl_function_arguments!(
    (A, a),
    (B, b),
    (C, c),
    (D, d),
    (E, e),
    (F, f),
    (G, g),
    (H, h),
    (I, i),
    (J, j)
);
impl_function_arguments!(
    (A, a),
    (B, b),
    (C, c),
    (D, d),
    (E, e),
    (F, f),
    (G, g),
    (H, h),
    (I, i),
    (J, j),
    (K, k)
);
impl_function_arguments!(
    (A, a),
    (B, b),
    (C, c),
    (D, d),
    (E, e),
    (F, f),
    (G, g),
    (H, h),
    (I, i),
    (J, j),
    (K, k),
    (L, l)
);

impl<T: FunctionArgument> FunctionArguments for &[T] {
    fn add_args_to_function_builder(self, mut f: FunctionBuilder) -> FunctionBuilder {
        for x in self {
            f = x.add_arg_to_function_builder(f);
        }
        f
    }
}

impl<T: FunctionArgument> FunctionArguments for &Vec<T> {
    fn add_args_to_function_builder(self, f: FunctionBuilder) -> FunctionBuilder {
        self.as_slice().add_args_to_function_builder(f)
    }
}

impl FunctionArgument for Atom {
    fn add_arg_to_function_builder(&self, f: FunctionBuilder) -> FunctionBuilder {
        f.add_arg(self.as_view())
    }
}

impl FunctionArgument for &Atom {
    fn add_arg_to_function_builder(&self, f: FunctionBuilder) -> FunctionBuilder {
        f.add_arg(self.as_view())
    }
}

impl FunctionArgument for &mut Atom {
    fn add_arg_to_function_builder(&self, f: FunctionBuilder) -> FunctionBuilder {
        f.add_arg(self.as_view())
    }
}

impl FunctionArgument for AtomView<'_> {
    fn add_arg_to_function_builder(&self, f: FunctionBuilder) -> FunctionBuilder {
        f.add_arg(*self)
    }
}

impl FunctionArgument for &AtomView<'_> {
    fn add_arg_to_function_builder(&self, f: FunctionBuilder) -> FunctionBuilder {
        f.add_arg(**self)
    }
}

impl FunctionArgument for Symbol {
    fn add_arg_to_function_builder(&self, f: FunctionBuilder) -> FunctionBuilder {
        let t = InlineVar::new(*self);
        f.add_arg(t.as_view())
    }
}

impl FunctionArgument for &Symbol {
    fn add_arg_to_function_builder(&self, f: FunctionBuilder) -> FunctionBuilder {
        let t = InlineVar::new(**self);
        f.add_arg(t.as_view())
    }
}

impl<T: Into<Coefficient> + Clone> FunctionArgument for T {
    fn add_arg_to_function_builder(&self, f: FunctionBuilder) -> FunctionBuilder {
        f.add_arg(Atom::num(self.clone()))
    }
}

/// Create a new function by providing its name as the first argument,
/// followed by the list of arguments. This macro uses [`FunctionBuilder`].
///
/// # Examples
///
/// ```
/// use symbolica::prelude::*;
/// let f_id = symbol!("f");
/// let f = function!(symbol!("f"), 3, parse!("x"));
/// ```
///
/// Extend a function:
///
/// ```
/// use symbolica::prelude::*;
/// let f = function!(parse!("f(1,2,3)"), 4);
/// assert_eq!(f, parse!("f(1,2,3,4)"));
/// ```
#[macro_export]
macro_rules! function {
    ($name: expr) => {
        {
            $crate::atom::FunctionBuilder::from_atom($name).finish()
        }
    };
    ($name: expr, $($id: expr),*) => {
        {
            let mut f = $crate::atom::FunctionBuilder::from_atom($name);
            $(
                f = $crate::atom::FunctionArgument::add_arg_to_function_builder(&$id, f);
            )+
            f.finish()
        }
    };
}

/// Create a tag in the current project namespace if no explicit namespace is set.
/// This macro can be used in the `symbol!` macro:
/// ```
/// use symbolica::prelude::*;
/// let x = symbol!("tagged_x", tag = tag!("nonzero"));
/// assert_eq!(x.has_tag("symbolica::nonzero"), true);
/// ```
#[macro_export]
macro_rules! tag {
    ($name: expr) => {
        if !$name.contains("::") {
            let mut s = String::from($crate::namespace!());
            s.push_str("::");
            s.push_str($name.as_ref());
            s
        } else {
            String::from($name)
        }
    };
}

/// Create a new symbol or fetch the existing one with the same name.
/// If no namespace is specified, the symbol is created in the
/// current namespace. Use [get_symbol!](crate::get_symbol) to only fetch existing symbols.
///
/// For example:
/// ```no_run
/// use symbolica::prelude::*;
/// let x = symbol!("x");
/// let (x, y, z) = symbol!("x", "y", "z");
/// let x_remote = symbol!("remote::x");
/// ```
///
/// Since no attributes were specified in the example above, the symbols
/// will inherit the attributes if the symbol already exists or will be
/// created with the default attributes.
///
/// You can specify attributes for the symbol, using `;` as a separator
/// between symbol names and attributes. See [SymbolAttribute] for all options.
///
/// ```no_run
/// use symbolica::prelude::*;
/// let x = symbol!("x"; Symmetric, Linear);
/// let (x, y, z) = symbol!("x", "y", "z"; Symmetric); // define all as symmetric
/// ```
///
/// Explicitly specifying a symbol without attributes:
/// ```no_run
/// use symbolica::prelude::*;
/// let x = symbol!("x";);
/// ```
/// will panic if the symbol was previously defined with attributes. Use
/// [try_symbol!](crate::try_symbol) for a fallible version.
///
/// Special settings can be defined for a single symbol by following
/// the symbol name with a `,` as shown next.
///
/// ### Tags
/// You can set tags using `tag` or `tags` flags:
/// ```no_run
/// use symbolica::prelude::*;
/// let x = symbol!("x", tag = tag!("nonzero"));
/// let y = symbol!("y", tags = ["test::a", "test::b"]);
/// let (w, z) = symbol!("w", "z"; tags = ["test::a", "test::b"]);
/// ```
/// Tags can be used to create logical groups and can be queried and filtered on.
///
/// ### Aliases
/// You can set aliases using `aliases`:
/// ```no_run
/// use symbolica::prelude::*;
/// let x = symbol!("x", aliases = ["alias1", "alias2"]);
/// ```
///
/// All aliases will refer to the same symbol.
///
/// ### Normalization
/// You can specify a normalization function for the symbol using `norm` flag:
///
/// ```no_run
/// use symbolica::prelude::*;
/// let x = symbol!("f", norm = |f, out| {
///     if let AtomView::Fun(ff) = f {
///         if ff.get_nargs() % 2 == 1 {
///            out.to_num(0);
///         }
///     }
/// });
/// ```
/// See [NormalizationFunction] for more details.
///
/// ### Printing
/// Use [PrintFragment::arg] to display the first argument as a numeric
/// subscript and [PrintFragment::infix] to put a dot between the vectors.
/// Separate the symbol attributes from the print template with a semicolon.
///
/// ```
/// use symbolica::prelude::*;
/// use PrintFragment as P;
///
/// let p = symbol!("vectors::p", print = P::styled("p", MathStyle::Bold).subscript(P::arg(0)));
/// let dot = symbol!("vectors::dot"; Symmetric, Linear; print = P::infix("·"));
/// let expr = function!(dot, function!(p, 1), function!(p, 2));
/// let opts = RenderOptions::new().num_sub_as_subscript(true);
/// assert_eq!(expr.render().with(&opts).to_string(), "𝐩₁·𝐩₂");
/// ```
///
/// You can also set `print` to a template after parsing a symbol. The
/// template applies to existing expressions and keeps the symbol exportable.
/// For dynamic notation, a callback can return a [`PrintFragment`],
/// `&'static PrintFragment`, or `Arc<PrintFragment>`. Return `None` for default printing.
///
/// ```
/// use std::sync::Arc;
/// use symbolica::prelude::*;
/// let upper = Arc::new(PrintFragment::tensor("T", "^").unwrap());
/// let lower = Arc::new(PrintFragment::tensor("T", "_").unwrap());
/// let up = symbol!("example::up", print = PrintFragment::arg(0));
/// let down = symbol!("example::down", print = PrintFragment::arg(0));
/// let t = symbol!("example::position", print = move |atom, _, _| {
///     let AtomView::Fun(call) = atom else { return None };
///     match call.iter().next()?.get_symbol()? {
///         s if s == up => Some(upper.clone()),
///         s if s == down => Some(lower.clone()),
///         _ => None,
///     }
/// });
/// assert_eq!(function!(t, function!(up, 1)).to_string(), "T^(1)");
/// assert_eq!(function!(t, function!(down, 2)).to_string(), "T_(2)");
/// ```
///
/// ### Derivatives
/// You can define a custom derivative function using the `der` flag:
/// ```no_run
/// use symbolica::prelude::*;
/// let _ = symbol!("tag", der = |a, arg, out| {
///     out.set_from_view(&a); // function behaves as a tag
/// });
/// ```
/// See [DerivativeFunction] for more details.
///
/// ### Series
/// You can define a function that returns the principal part and the regular part
/// when evaluated at a pole using the `series` flag:
/// ```no_run
/// use symbolica::prelude::*;
/// let inv = symbol!("inv", series = |args| {
///     Some((Atom::Zero, args[0].rpow((-1).into()).unwrap().to_atom()))
/// });
/// let s = parse!("inv(1/t)").series(symbol!("t"), 0, 0).unwrap();
/// assert_eq!(s.to_atom(), 0);
/// ```
/// If the arguments (which are of type [Series]) are not centered around a pole, you can also return `None`.
/// See [SeriesExpansionFunction] for more details.
///
/// ### Evaluation
/// You can attach numeric evaluation implementations using the `eval` flag:
/// ```no_run
/// use symbolica::prelude::*;
///
/// let _ = symbol!(
///     "double",
///     eval = EvaluationInfo::new().register(|args: &[f64]| 2.0 * args[0])
/// );
/// ```
/// Constants that need arbitrary-precision evaluation can use [EvaluationInfo::constant]:
/// ```no_run
/// use symbolica::prelude::*;
///
/// let _ = symbol!(
///     "e",
///     eval = EvaluationInfo::constant(|_tags, prec| Ok(Float::new(prec).e().into()))
/// );
/// ```
/// See [EvaluationInfo] for registering implementations for other numeric types and tagged functions.
///
/// ### User data
///
/// You can attach custom user data to the symbol using the `data` flag:
/// ```no_run
/// use symbolica::prelude::*;
/// let _ = symbol!("my_symbol", data = UserData::String("custom user data".to_owned()));
/// ```
/// It can be retrieved later using [Symbol::get_data]. See [UserData] for more details.
#[macro_export]
macro_rules! symbol {
    ($id: expr) => {
        $crate::atom::SymbolBuilder::new($crate::wrap_symbol!($id)).build().unwrap_or_else(|e| panic!("{}", e))
    };
    ($id: expr; $($attr: ident),*) => {
        $crate::atom::SymbolBuilder::new($crate::wrap_symbol!($id)).with_attributes(&[$($crate::atom::SymbolAttribute::$attr,)*]).build().unwrap_or_else(|e| panic!("{}", e))
    };
    ($id: expr, $key:ident = $($rest:tt)+) => {
        $crate::try_symbol!($id, $key = $($rest)+).unwrap_or_else(|e| panic!("{}", e))
    };
    ($id: expr; $($attr:ident),+; $key:ident = $($rest:tt)+) => {
        $crate::try_symbol!($id; $($attr),+; $key = $($rest)+).unwrap_or_else(|e| panic!("{}", e))
    };
    ($($id: expr),*) => {
        {
            (
                $(
                    $crate::atom::SymbolBuilder::new($crate::wrap_symbol!($id)).build().unwrap_or_else(|e| panic!("{}", e)),
                )+
            )
        }
    };
    ($($id: expr),*; tag = $tag: expr) => {
        {
                (
                $(
                    $crate::atom::SymbolBuilder::new($crate::wrap_symbol!($id)).with_tags(std::slice::from_ref(&$tag)).build().unwrap_or_else(|e| panic!("{}", e)),
                )+
            )
        }
    };
    ($($id: expr),*; tags = $tags: expr) => {
        {
                (
                $(
                    $crate::atom::SymbolBuilder::new($crate::wrap_symbol!($id)).with_tags($tags).build().unwrap_or_else(|e| panic!("{}", e)),
                )+
            )
        }
    };
    ($($id: expr),*; $($attr: ident),*) => {
        {
            macro_rules! gen_attr {
                () => {
                    &[$($crate::atom::SymbolAttribute::$attr,)*]
                };
            }

            (
                $(
                    $crate::atom::SymbolBuilder::new($crate::wrap_symbol!($id)).with_attributes(gen_attr!()).build().unwrap_or_else(|e| panic!("{}", e)),
                )+
            )
        }
    };
    ($($id: expr),*; $($attr: ident),*; tag = $tag: expr) => {
        {
            macro_rules! gen_attr {
                () => {
                    &[$($crate::atom::SymbolAttribute::$attr,)*]
                };
            }

            (
                $(
                    $crate::atom::SymbolBuilder::new($crate::wrap_symbol!($id)).with_attributes(gen_attr!()).with_tags(std::slice::from_ref(&$tag)).build().unwrap_or_else(|e| panic!("{}", e)),
                )+
            )
        }
    };
    ($($id: expr),*; $($attr: ident),*; tags = $tags: expr) => {
        {
            macro_rules! gen_attr {
                () => {
                    &[$($crate::atom::SymbolAttribute::$attr,)*]
                };
            }

            (
                $(
                    $crate::atom::SymbolBuilder::new($crate::wrap_symbol!($id)).with_attributes(gen_attr!()).with_tags($tags).build().unwrap_or_else(|e| panic!("{}", e)),
                )+
            )
        }
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! symbol_set_attr {
    () => {{}};
    ($b: expr, norm = $norm: expr) => {
        $b.with_normalization_function($norm)
    };
    // Match named values and literals before capturing the entire expression.
    // Everything else, including an opaque expr forwarded by another macro,
    // receives the original Fn signature so Rust can infer closure parameters.
    (@list $b:ident, print = | $a:tt, $ctx:tt | $($rest:tt)+) => {
        $crate::symbol_set_attr!(@context $b, |$a,$ctx| $($rest)+);
    };
    (@list $b:ident, print = move | $a:tt, $ctx:tt | $($rest:tt)+) => {
        $crate::symbol_set_attr!(@context $b, move |$a,$ctx| $($rest)+);
    };
    (@context $b:ident, $value:expr $(, $($tail:tt)+)?) => {
        $b = $b.with_print_output($value);
        $($crate::symbol_set_attr!(@list $b, $($tail)+);)?
    };
    (@list $b:ident, print = move | $($rest:tt)+) => {
        $crate::symbol_set_attr!(@next $b, print = move | $($rest)+);
    };
    (@list $b:ident, print = $name:ident $($rest:tt)*) => {
        $crate::symbol_set_attr!(@value $b, $name $($rest)*);
    };
    (@list $b:ident, print = :: $($rest:tt)+) => {
        $crate::symbol_set_attr!(@value $b, :: $($rest)+);
    };
    (@list $b:ident, print = $label:literal $($rest:tt)*) => {
        $crate::symbol_set_attr!(@value $b, $label $($rest)*);
    };
    (@list $b:ident, $($attrs:tt)+) => {
        $crate::symbol_set_attr!(@next $b, $($attrs)+);
    };
    (@value $b:ident, $value:expr $(, $($tail:tt)+)?) => {
        $b = $crate::symbol_set_attr!(@apply $b, $crate::printer::PrintSpec($value));
        $($crate::symbol_set_attr!(@list $b, $($tail)+);)?
    };
    (@next $b:ident, $key:ident = $value:expr $(, $($tail:tt)+)?) => {
        $b = $crate::symbol_set_attr!($b, $key = $value);
        $($crate::symbol_set_attr!(@list $b, $($tail)+);)?
    };
    ($b:expr, print = $callback:expr) => {
        $crate::symbol_set_attr!(@apply $b, $crate::printer::PrintSpec::callback($callback))
    };
    (@apply $b:expr, $spec:expr) => {{
        #[allow(unused_imports)]
        use $crate::printer::ApplyPrint as _;
        $spec.apply($b)
    }};
    ($b: expr, der = $der: expr) => {
        $b.with_derivative_function($der)
    };
    ($b: expr, series = $series: expr) => {
        $b.with_series_function($series)
    };
    ($b: expr, data = $user_data: expr) => {
        $b.with_user_data($user_data)
    };
    ($b: expr, tag = $tag: expr) => {
        $b.with_tags(std::slice::from_ref(&$tag))
    };
    ($b: expr, tags = $tags: expr) => {
        $b.with_tags($tags)
    };
    ($b: expr, aliases = $aliases: expr) => {
        $b.with_aliases($aliases)
    };
    ($b: expr, eval = $eval: expr) => {
        $b.with_evaluation_info($eval)
    };
}

/// Try to create a new symbol or fetch the existing one with the same name.
/// This is a fallible version of the [symbol!](crate::symbol) macro.
#[macro_export]
macro_rules! try_symbol {
    ($id: expr) => {
        $crate::atom::SymbolBuilder::new($crate::wrap_symbol!($id)).build()
    };
    ($id: expr; $($attr: ident),*) => {
        $crate::atom::SymbolBuilder::new($crate::wrap_symbol!($id)).with_attributes(&[$($crate::atom::SymbolAttribute::$attr,)*]).build()
    };
    ($id: expr, $key:ident = $($rest:tt)+) => {{
        let mut b = $crate::atom::SymbolBuilder::new($crate::wrap_symbol!($id));
        $crate::symbol_set_attr!(@list b, $key = $($rest)+);
        b.build()
    }};
    ($id: expr; $($attr:ident),+; $key:ident = $($rest:tt)+) => {{
        let mut b = $crate::atom::SymbolBuilder::new($crate::wrap_symbol!($id))
            .with_attributes(&[$($crate::atom::SymbolAttribute::$attr,)*]);
        $crate::symbol_set_attr!(@list b, $key = $($rest)+);
        b.build()
    }};
    ($($id: expr),*) => {
        {
            (
                $(
                    $crate::atom::SymbolBuilder::new($crate::wrap_symbol!($id)).build(),
                )+
            )
        }
    };
    ($($id: expr),*; $($attr: ident),*) => {
        {
            macro_rules! gen_attr {
                () => {
                    &[$($crate::atom::SymbolAttribute::$attr,)*]
                };
            }

            (
                $(
                    $crate::atom::SymbolBuilder::new($crate::wrap_symbol!($id)).with_attributes(gen_attr!()).build(),
                )+
            )
        }
    };
}

/// Looks up a symbol by its name without creating it.
/// Use [symbol!](crate::symbol) to define new symbols.
///
/// Returns `None` if the symbol has not been defined yet.
/// ```
/// use symbolica::prelude::*;
/// let x = symbolica::get_symbol!("newsymbol::x");
/// assert!(x.is_none());
/// let sin = symbolica::get_symbol!("sin");
/// assert!(sin.is_some());
/// ```
#[macro_export]
macro_rules! get_symbol {
    ($id: expr) => {
        $crate::atom::Symbol::get_symbol($crate::wrap_symbol!($id))
    };
    ($($id: expr),*) => {
        {
            (
                $(
                    $crate::atom::Symbol::get_symbol($crate::wrap_symbol!($id)),
                )+
            )
        }
    };
}

/// Define new symbols that depend on each other for their custom normalization/derivatives etc.
/// For a fallible version, see [try_symbol_group!](crate::try_symbol_group).
///
/// Each symbol specifies a generator function that receives the list of all newly defined symbols
/// that can be used inside symbol functions (see [SymbolBuilder::with_generator]).
///
/// The structure is as follows:
///
/// ```no_run
/// # use symbolica::prelude::*;
/// symbol_group!("name1"; Linear; |symbols, b| { b },
///               "name2";; |symbols, b| { b });
/// ```
///
/// For example, to define `tan` and `sec` with custom derivatives that depend on each other:
/// ```
/// use symbolica::prelude::*;
/// let _ = symbol_group!("test::tan";;
///     |symbs, b| {
///         let sec = symbs[1];
///         b.with_derivative_function(move |f, index, out| {
///             **out = function!(sec, f.as_fun_view().unwrap().get(index)).pow(2)
///         })
///     },
///     "test::sec";;
///     |symbs, b| {
///         let tan = symbs[0];
///         b.with_derivative_function(move |f, index, out| {
///             let sec_f = f.as_fun_view().unwrap();
///             let arg = sec_f.get(index);
///             **out = function!(tan, arg) * function!(sec_f.get_symbol(), arg)
///         })
///     }
/// );
/// ```
#[macro_export]
macro_rules! symbol_group {
    ($($id: expr; $($attr: ident),*; $gen: expr),+) => {
        $crate::try_symbol_group!($($id; $($attr),*; $gen),+).unwrap()
    };
}

/// A fallible version of the [symbol_group!] macro.
#[macro_export]
macro_rules! try_symbol_group {
    ($($id: expr; $($attr: ident),*; $gen: expr),+) => {
        {
            let mut v = vec![];
            $(
                let b = $crate::atom::SymbolBuilder::new($crate::wrap_symbol!($id)).with_attributes(&[$($crate::atom::SymbolAttribute::$attr,)*]).
                    with_generator($gen);
                v.push(b);
            )+

            $crate::atom::SymbolBuilder::build_group(v)
        }
    };
}

/// Parse an atom from a string.
/// Use [parse_lit!](crate::parse_lit) to parse from literal code and
/// [try_parse!](crate::try_parse) for fallible parsing.
///
/// # Examples
/// Parse from a literal string:
/// ```
/// use symbolica::prelude::*;
/// let a = parse!("x^2 + 5 + f(x)");
/// println!("{}", a);
/// ```
///
/// Parse a constructed string:
/// ```
/// use symbolica::prelude::*;
/// let s = format!("x^{}", 2);
/// let a = parse!(s);
/// println!("{}", a);
/// ```
///
/// Parse using another default namespace:
/// ```
/// use symbolica::prelude::*;
/// let a = parse!("test::x + y", default_namespace = "custom");
/// assert_eq!(a, parse!("test::x + custom::y"));
/// ```
///
/// Parse a complex number:
/// ```
/// use symbolica::prelude::*;
/// let a = parse!("(2+3i)*x");
/// println!("{}", a);
/// ```
///
/// Parse a floating-point number in exponential notation with
/// a custom precision of 5 decimal digits:
/// ```
/// use symbolica::prelude::*;
/// let a = parse!("1.23456e-6`5");
/// println!("{}", a);
/// ```
///
/// Parse Mathematica code:
/// ```
/// use symbolica::prelude::*;
/// let a = parse!("Cos[x] + Sqrt[Conjugate[x]] + Test`y + Exp[x] + Log[x]", Mathematica);
/// println!("{}", a);
/// ```
///
/// Conversion from a subset of `InputForm` is supported, excluding certain operators
/// such as `.` and `->`. For maximal compatibility use `NumberMarks->False`,
/// or `FullForm` for expressions involving non-supported structures.
///
///
/// Parse with custom settings:
/// ```
/// use symbolica::prelude::*;
/// let a = parse!("Cos[x]", settings = ParseSettings::mathematica());
/// println!("{}", a);
/// ```
#[macro_export]
macro_rules! parse {
    ($($all_args:tt)*) => {
        $crate::try_parse!($($all_args)*).unwrap_or_else(|e| panic!("{}", e))
    };
}

/// Try to parse an atom from a string.
/// This is a fallible version of the [parse!](crate::parse) macro.
#[macro_export]
macro_rules! try_parse {
    ($s: expr) => {
        $crate::atom::Atom::parse_with_default_namespace(
            $crate::wrap_input!($s),
            $crate::parser::ParseSettings::symbolica(),
        )
    };
    ($s: expr, Mathematica) => {{
        $crate::atom::Atom::parse_with_default_namespace(
            $crate::wrap_input!($s),
            $crate::parser::ParseSettings::mathematica(),
        )
    }};
    ($s: expr, settings = $settings: expr) => {{ $crate::atom::Atom::parse_with_default_namespace($crate::wrap_input!($s), $settings) }};

    ($s: expr, default_namespace = $ns: expr) => {
        $crate::atom::Atom::parse_with_default_namespace(
            $crate::with_default_namespace!($s, $ns),
            $crate::parser::ParseSettings::symbolica(),
        )
    };
    ($s: expr, Mathematica, default_namespace = $ns: expr) => {{
        $crate::atom::Atom::parse_with_default_namespace(
            $crate::with_default_namespace!($s, $ns),
            $crate::parser::ParseSettings::mathematica(),
        )
    }};
    ($s: expr, settings = $settings: expr, default_namespace = $ns: expr) => {{
        $crate::atom::Atom::parse_with_default_namespace(
            $crate::with_default_namespace!($s, $ns),
            $settings,
        )
    }};
}

/// Parse an atom from literal code. Use [parse!](crate::parse) to parse from a string.
/// Any new symbols are defined in the current namespace. Use [try_parse_lit](crate::try_parse_lit) for fallible parsing.
///
/// # Examples
/// ```
/// use symbolica::prelude::*;
/// let a = parse_lit!(x ^ 2 + 5 + f(x));
/// println!("{}", a);
/// ```
///
/// Parse using another default namespace:
/// ```
/// use symbolica::prelude::*;
/// let a = parse_lit!(test::x + y, default_namespace = "custom");
/// assert_eq!(a, parse!("test::x + custom::y"));
/// ```
#[macro_export]
macro_rules! parse_lit {
    ($s: expr) => {{
        $crate::atom::Atom::parse_with_default_namespace(
            $crate::wrap_input!(stringify!($s)),
            $crate::parser::ParseSettings::symbolica(),
        )
        .unwrap_or_else(|e| panic!("{}", e))
    }};
    ($s: expr, default_namespace = $ns: expr) => {{
        $crate::atom::Atom::parse_with_default_namespace(
            $crate::with_default_namespace!(stringify!($s), $ns),
            $crate::parser::ParseSettings::symbolica(),
        )
        .unwrap_or_else(|e| panic!("{}", e))
    }};
}

/// Try to parse an atom from literal code. Use [parse_lit!](crate::parse_lit) for parsing that panics on an error.
#[macro_export]
macro_rules! try_parse_lit {
    ($s: expr) => {{
        $crate::atom::Atom::parse_with_default_namespace(
            $crate::wrap_input!(stringify!($s)),
            $crate::parser::ParseSettings::symbolica(),
        )
    }};
    ($s: expr, default_namespace = $ns: expr) => {{
        $crate::atom::Atom::parse_with_default_namespace(
            $crate::with_default_namespace!(stringify!($s), $ns),
            $crate::parser::ParseSettings::symbolica(),
        )
    }};
}

impl Atom {
    /// Add the atoms in `args` by sorting all of their terms at once.
    ///
    /// This method should be preferred over repeated addition when adding many atoms.
    pub fn sum<'a, I, T>(args: I) -> Atom
    where
        I: IntoIterator<Item = T>,
        T: Into<AtomOrView<'a>>,
    {
        let args = args.into_iter().map(Into::into).collect::<Vec<_>>();
        let mut out = Atom::new();
        Workspace::get_local().with(|ws| {
            AtomView::add_normalized_slice(&args, ws, &mut out);
        });
        out
    }

    /// Multiply the atoms in `args`.
    ///
    /// This method should be preferred over repeated multiplication when multiplying many atoms.
    pub fn product<'a, I, T>(args: I) -> Atom
    where
        I: IntoIterator<Item = T>,
        T: Into<AtomOrView<'a>>,
    {
        let mut out = Atom::new();
        Workspace::get_local().with(|ws| {
            let mut t = ws.new_atom();
            let add = t.to_mul();
            for a in args {
                add.extend(a.into().as_atom_view());
            }

            t.as_view().normalize(ws, &mut out);
        });
        out
    }

    /// Add the atoms in `args` by sorting all of their terms at once.
    #[deprecated(note = "Use `Atom::sum` instead.")]
    pub fn add_many<'a, I, T>(args: I) -> Atom
    where
        I: IntoIterator<Item = T>,
        T: Into<AtomOrView<'a>>,
    {
        Atom::sum(args)
    }

    /// Multiply the atoms in `args`.
    #[deprecated(note = "Use `Atom::product` instead.")]
    pub fn mul_many<'a, I, T>(args: I) -> Atom
    where
        I: IntoIterator<Item = T>,
        T: Into<AtomOrView<'a>>,
    {
        Atom::product(args)
    }
}

impl<'a, T> std::iter::FromIterator<T> for Atom
where
    T: Into<AtomOrView<'a>>,
{
    /// Add atoms from an iterator using [`Atom::sum`].
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        Atom::sum(iter)
    }
}

impl<'a, T> std::iter::Sum<T> for Atom
where
    T: Into<AtomOrView<'a>>,
{
    /// Add atoms from an iterator using [`Atom::sum`].
    fn sum<I: Iterator<Item = T>>(iter: I) -> Self {
        Atom::sum(iter)
    }
}

impl<'a, T> std::iter::Product<T> for Atom
where
    T: Into<AtomOrView<'a>>,
{
    /// Multiply atoms from an iterator using [`Atom::product`].
    fn product<I: Iterator<Item = T>>(iter: I) -> Self {
        Atom::product(iter)
    }
}

mod ops;

impl AsRef<Atom> for Atom {
    fn as_ref(&self) -> &Atom {
        self
    }
}

#[cfg(test)]
mod test {
    use crate::{
        atom::{Atom, AtomCore, AtomView, Symbol, SymbolAttribute, UserData},
        coefficient::Coefficient,
        domains::{integer::Integer, rational::Rational},
    };

    use super::FunctionBuilder;

    #[test]
    fn copying_views_preserves_content_and_normalization() {
        let mut values = vec![
            Atom::Zero,
            Atom::num((-7, 13)),
            parse!("copy_view_x"),
            parse!("copy_view_f(x,y)"),
            parse!("copy_view_x^3"),
            parse!("2*copy_view_x*copy_view_y"),
            parse!("copy_view_x+copy_view_y+3"),
        ];
        let dirty: Vec<_> = values
            .iter()
            .cloned()
            .filter_map(|mut atom| {
                atom.set_normalized(false);
                atom.as_view().needs_normalization().then_some(atom)
            })
            .collect();
        values.extend(dirty);

        for initial in &values {
            for source in &values {
                let mut out = initial.clone();
                for expected in [source, initial, source] {
                    out.set_from_view(&expected.as_view());
                    assert_eq!(out.as_view().get_data(), expected.as_view().get_data());
                    assert_eq!(
                        out.as_view().needs_normalization(),
                        expected.as_view().needs_normalization()
                    );
                }
            }
        }
    }

    #[test]
    fn constructors_reuse_and_reset_atom_variants() {
        let base = parse!("reuse_base(x)");
        let exp = Atom::num(3);
        let inputs = [
            Atom::Zero,
            Atom::num(42),
            parse!("reuse_x"),
            parse!("reuse_f(x,y)"),
            parse!("reuse_x^2"),
            parse!("reuse_x*reuse_y"),
            parse!("reuse_x+reuse_y"),
        ];
        for initial in inputs {
            for kind in 0..4 {
                let mut out = initial.clone();
                // First convert from each possible variant, then reset the
                // matching variant after it contains a nonempty expression.
                for _ in 0..2 {
                    let mut fresh = Atom::new();
                    for atom in [&mut out, &mut fresh] {
                        match kind {
                            0 => {
                                atom.to_num((-7, 13));
                            }
                            1 => {
                                atom.to_pow(base.as_view(), exp.as_view());
                            }
                            2 => {
                                let mul = atom.to_mul();
                                assert_eq!(mul.to_mul_view().get_nargs(), 0);
                                mul.extend(base.as_view());
                            }
                            _ => {
                                let add = atom.to_add();
                                assert_eq!(add.to_add_view().get_nargs(), 0);
                                add.extend(base.as_view());
                            }
                        }
                    }
                    assert_eq!(out.as_view().get_data(), fresh.as_view().get_data());
                    assert_eq!(out.as_view().needs_normalization(), kind != 0);
                    out.set_normalized(true);
                }
            }
        }
    }

    #[test]
    fn parse_macro() {
        assert_eq!(parse_lit!(x ^ 2 + 5 + f(x)), parse!("x ^ 2 + 5 + f(x)"));
    }

    #[test]
    fn iterator_arithmetic() {
        let (x, y, z) = symbol!("x", "y", "z");
        let terms = [Atom::from(x), Atom::from(y), Atom::from(z)];

        let collected: Atom = terms.iter().collect();
        assert_eq!(collected, parse!("x+y+z"));

        let sum: Atom = terms.iter().sum();
        assert_eq!(sum, parse!("x+y+z"));

        let product: Atom = terms.iter().product();
        assert_eq!(product, parse!("x*y*z"));

        let symbol_sum: Atom = [x, y, z].into_iter().sum();
        assert_eq!(symbol_sum, parse!("x+y+z"));

        let empty_sum: Atom = std::iter::empty::<Atom>().sum();
        assert_eq!(empty_sum, Atom::Zero);

        let empty_product: Atom = std::iter::empty::<Atom>().product();
        assert_eq!(empty_product, Atom::num(1));
    }

    #[test]
    fn debug() {
        let x = parse!("v1+f1(v2)");
        assert_eq!(
            format!("{x:#?}"),
            "AddView { data: [5, 17, 2, 11, 2, 1, 17, 3, 1, 5, 1, 47, 2, 1, 18] }"
        );
        assert_eq!(
            x.get_all_symbols(true),
            [symbol!("v1"), symbol!("v2"), symbol!("f1")]
                .into_iter()
                .collect(),
        );
        assert_eq!(x.as_view().get_byte_size(), 15);
    }

    #[test]
    fn composition() {
        let v1 = parse!("v1");
        let v2 = parse!("v2");
        let f1_id = symbol!("f1");

        let f1 = function!(f1_id, v1, v2, Atom::num(2));

        let r = (-(&v2 + &v1 + 2) * &v2 * 6).pow(5) / &v2.pow(&v1) * &f1 / 4;

        let res = parse!("1/4*(v2^v1)^-1*(-6*v2*(v1+v2+2))^5*f1(v1,v2,2)");
        assert_eq!(res, r);
    }

    #[test]
    fn pow() {
        let x = parse!("x");
        let res = parse!("x^x");
        assert_eq!(res, x.pow(symbol!("x")));
    }

    #[test]
    fn building() {
        let _ = FunctionBuilder::new(symbol!("a"))
            .add_arg(1)
            .add_args([1, 2])
            .add_arg(symbol!("a"))
            .add_args([symbol!("b")])
            .add_args([parse!("a")])
            .add_arg(parse!("a"))
            .add_arg(parse!("a"))
            .add_arg(parse!("a").as_view())
            .finish();
    }

    #[test]
    fn generic_atom_comparisons() {
        let x = symbol!("generic_atom_comparisons::x");
        let a = Atom::var(x);
        let view = a.as_view();

        assert!(view == a.clone());
        assert!(view == &a);
        assert!(view == a.as_view());
        assert!(view == x);
        assert!(view >= x);
        assert!(a == view);
        assert!(a == &a);
        assert!(a >= x);
        assert!(&a == view);
        assert!(&a >= x);

        let n = Atom::num(2);
        let n_view = n.as_view();
        let integer = Integer::from(2);
        let one = Integer::from(1);
        let rational = Rational::from((2, 1));
        let coefficient = Coefficient::from(2);

        assert!(n_view == 2);
        assert!(n_view == (2, 1));
        assert!(n_view == integer);
        assert!(n_view == rational);
        assert!(n_view == coefficient);
        assert!(n_view == &Integer::from(2));
        assert!(n == 2);
        assert!(&n == 2);
        assert!(n == &Integer::from(2));
        assert!(&n == &Integer::from(2));
        assert!(n != 3);
        assert!(n_view > 1);
        assert!(n_view > &one);
        assert!(n > 1);
        assert!(&n > 1);
        assert!(n < 3);
    }

    #[test]
    fn call_symbol_as_function() {
        let (x, y) = symbol!("x", "y");

        assert_eq!(x.call(()), function!(x));
        assert_eq!(x.call(3), function!(x, 3));
        assert_eq!(x.call(y), function!(x, y));
        assert_eq!(x.call((1, 2, 3, y)), function!(x, 1, 2, 3, y));
        assert_eq!(x.call_args([1, 2, 3]), function!(x, 1, 2, 3));
        assert_eq!(x.call_args(1..=3), function!(x, 1, 2, 3));
    }

    #[test]
    fn arithmetic_combinations() {
        let (x, y) = symbol!("x", "y");
        let xa = Atom::from(x);
        let ya = Atom::from(y);

        assert_eq!(&xa + y, parse!("x+y"));
        assert_eq!(&xa - y, parse!("x-y"));
        assert_eq!(&xa * y, parse!("x*y"));
        assert_eq!(&xa / y, parse!("x/y"));

        assert_eq!(xa.as_view() + y, parse!("x+y"));
        assert_eq!(xa.as_view() - y, parse!("x-y"));
        assert_eq!(xa.as_view() * y, parse!("x*y"));
        assert_eq!(xa.as_view() / y, parse!("x/y"));

        assert_eq!(x + ya.clone(), parse!("x+y"));
        assert_eq!(x - ya.clone(), parse!("x-y"));
        assert_eq!(x * ya.clone(), parse!("x*y"));
        assert_eq!(x / ya.clone(), parse!("x/y"));

        assert_eq!(x + &ya, parse!("x+y"));
        assert_eq!(x - &ya, parse!("x-y"));
        assert_eq!(x * &ya, parse!("x*y"));
        assert_eq!(x / &ya, parse!("x/y"));

        assert_eq!(x + ya.as_view(), parse!("x+y"));
        assert_eq!(x - ya.as_view(), parse!("x-y"));
        assert_eq!(x * ya.as_view(), parse!("x*y"));
        assert_eq!(x / ya.as_view(), parse!("x/y"));

        assert_eq!(x + 2, parse!("x+2"));
        assert_eq!(x - 2, parse!("x-2"));
        assert_eq!(x * 2, parse!("2*x"));
        assert_eq!(x / 2, parse!("x/2"));
        assert_eq!(&xa + 2, parse!("x+2"));
        assert_eq!(&xa - 2, parse!("x-2"));
        assert_eq!(&xa * 2, parse!("2*x"));
        assert_eq!(&xa / 2, parse!("x/2"));

        assert_eq!(2 + x, parse!("x+2"));
        assert_eq!(2 - x, parse!("2-x"));
        assert_eq!(x * y, parse!("x*y"));
        assert_eq!(2 * x, parse!("2*x"));
        assert_eq!(2 / x, parse!("2/x"));
        assert_eq!(2 + x, parse!("x+2"));
        assert_eq!(2 - &xa, parse!("2-x"));
        assert_eq!(2 * &xa, parse!("2*x"));
        assert_eq!(2 / &xa, parse!("2/x"));

        assert_eq!(Integer::from(2) * xa.as_view(), parse!("2*x"));
        assert_eq!(Rational::from((2, 3)) * xa.as_view(), parse!("2/3*x"));
        assert_eq!(Integer::from(2) * xa.clone(), parse!("2*x"));
        assert_eq!(Rational::from((2, 3)) * xa.clone(), parse!("2/3*x"));

        let mut a = Atom::from(x);
        a += y;
        assert_eq!(a, parse!("x+y"));
    }

    #[test]
    fn user_data() {
        let s = crate::symbol!("user_data::test", data = UserData::Integer(42));
        assert_eq!(s.get_data(), &UserData::Integer(42));
    }

    #[test]
    fn symbol_import_export() {
        let s = crate::symbol!("export_test::s", data = UserData::String("test".to_owned()));
        let mut e = vec![];
        s.export(&mut e).unwrap();
        let imported = Symbol::import(&mut e.as_slice()).unwrap();
        assert_eq!(s, imported);
        assert_eq!(s.get_data(), imported.get_data());
    }

    #[test]
    fn flat_symbol_encoding_roundtrip() {
        let flat = crate::symbol!("flat_encoding::f_"; Flat);
        assert!(flat.is_flat());
        assert_eq!(flat.get_attributes(), vec![SymbolAttribute::Flat]);

        let variable = Atom::var(flat);
        let AtomView::Var(variable) = variable.as_view() else {
            panic!("expected variable");
        };
        assert!(variable.get_symbol().is_flat());
        assert_eq!(variable.get_wildcard_level(), 1);

        let function = flat.call((1, 2));
        let AtomView::Fun(function) = function.as_view() else {
            panic!("expected function");
        };
        assert!(function.get_symbol().is_flat());
        assert_eq!(function.get_symbol().get_wildcard_level(), 1);

        let mut exported = vec![];
        flat.export(&mut exported).unwrap();
        let imported = Symbol::import(&mut exported.as_slice()).unwrap();
        assert!(imported.is_flat());
        assert_eq!(imported.get_wildcard_level(), 1);
    }

    #[test]
    fn constant_evaluator_may_reenter_its_cache() {
        use super::EvaluationInfo;
        use numerica::domains::float::Float;
        use std::sync::{
            OnceLock,
            atomic::{AtomicUsize, Ordering},
        };

        static INFO: OnceLock<EvaluationInfo> = OnceLock::new();
        static CALLS: AtomicUsize = AtomicUsize::new(0);

        // The evaluator asks for its own cached value. This used to deadlock,
        // as it was called while the cache cell was being initialized.
        let info = INFO.get_or_init(|| {
            EvaluationInfo::constant(|_, prec| {
                if CALLS.fetch_add(1, Ordering::SeqCst) == 0 {
                    INFO.get().unwrap().evaluate_constant(&[], prec)
                } else {
                    Ok(Float::with_val(prec, 2).into())
                }
            })
        });

        // Evaluate on another thread, so that a deadlock fails the test instead of
        // hanging it.
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = sender.send(info.evaluate_constant(&[], 53).unwrap().to_f64().re);
        });
        let v = receiver
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("evaluating the constant deadlocks");
        assert_eq!(v, 2.);
        assert_eq!(CALLS.load(Ordering::SeqCst), 2);

        // The value is cached afterwards.
        assert_eq!(info.evaluate_constant(&[], 53).unwrap().to_f64().re, 2.);
        assert_eq!(CALLS.load(Ordering::SeqCst), 2);
    }
}
