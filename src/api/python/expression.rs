use super::*;
use crate::atom::{FunctionBuilder, NormalizationFunction, ZeroTestSettings};
use crate::printer::{RenderExt, RenderOptions};
use crate::utils::Settable;
use pyo3::types::{PySlice, PySliceMethods, PyString, PyStringMethods};

/// A deferred symbolic computation. Call the object to execute it.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(
    from_py_object,
    name = "HeldExpression",
    subclass,
    module = "symbolica.core"
)]
#[derive(Clone)]
pub struct PythonHeldExpression {
    /// The pattern describing the deferred computation.
    pub expr: Pattern,
}

impl From<Pattern> for PythonHeldExpression {
    fn from(expr: Pattern) -> Self {
        PythonHeldExpression { expr }
    }
}

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonHeldExpression {
    /// Execute a bound transformer. If the transformer is unbound,
    /// you can call it with an expression as an argument.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x = S('x')
    /// >>> e = (x+1)**5
    /// >>> e = e.hold(T().expand())()
    /// >>> print(e)
    pub fn __call__(&self, py: Python) -> PyResult<PythonExpression> {
        let mut out = Atom::default();

        // TODO: pass a transformer state?
        detach(py, || {
            Workspace::get_local()
                .with(|workspace| {
                    self.expr.replace_wildcards_with_matches_impl(
                        workspace,
                        &mut out,
                        &MatchStack::new(),
                        true,
                        None,
                    )
                })
                .map_err(|e| match e {
                    TransformerError::Interrupt => {
                        exceptions::PyKeyboardInterrupt::new_err("Interrupted by user")
                    }
                    TransformerError::ValueError(v) => exceptions::PyValueError::new_err(v),
                })
        })?;

        Ok(out.into())
    }

    /// Compare object identity without executing this computation. Use .eq() for a Condition.
    #[gen_stub(override_return_type(type_repr = "bool"))]
    fn __eq__(
        slf: PyRef<'_, Self>,
        #[gen_stub(override_type(type_repr = "object"))] other: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        if slf.as_ptr() == other.as_ptr() {
            true.into_py_any(other.py())
        } else {
            Ok(other.py().NotImplemented())
        }
    }

    /// Construct a deferred equality Condition on the results after execution.
    pub fn eq(&self, other: ConvertibleToOpenPattern) -> PyResult<PythonCondition> {
        Ok(condition::relation(
            self.expr.clone(),
            other.to_pattern()?.expr,
            CompareOp::Eq,
        ))
    }

    /// Compare object identity without executing this computation. Use .ne() for a Condition.
    #[gen_stub(override_return_type(type_repr = "bool"))]
    fn __ne__(
        slf: PyRef<'_, Self>,
        #[gen_stub(override_type(type_repr = "object"))] other: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        if slf.as_ptr() == other.as_ptr() {
            false.into_py_any(other.py())
        } else {
            Ok(other.py().NotImplemented())
        }
    }

    /// Construct a deferred disequality Condition on the results after execution.
    pub fn ne(&self, other: ConvertibleToOpenPattern) -> PyResult<PythonCondition> {
        Ok(condition::relation(
            self.expr.clone(),
            other.to_pattern()?.expr,
            CompareOp::Ne,
        ))
    }

    /// Construct a deferred Condition using mathematical real ordering after execution.
    fn __lt__(&self, other: ConvertibleToOpenPattern) -> PyResult<PythonCondition> {
        Ok(condition::relation(
            self.expr.clone(),
            other.to_pattern()?.expr,
            CompareOp::Lt,
        ))
    }

    /// Construct a deferred Condition using mathematical real ordering after execution.
    fn __le__(&self, other: ConvertibleToOpenPattern) -> PyResult<PythonCondition> {
        Ok(condition::relation(
            self.expr.clone(),
            other.to_pattern()?.expr,
            CompareOp::Le,
        ))
    }

    /// Construct a deferred Condition using mathematical real ordering after execution.
    fn __gt__(&self, other: ConvertibleToOpenPattern) -> PyResult<PythonCondition> {
        Ok(condition::relation(
            self.expr.clone(),
            other.to_pattern()?.expr,
            CompareOp::Gt,
        ))
    }

    /// Construct a deferred Condition using mathematical real ordering after execution.
    fn __ge__(&self, other: ConvertibleToOpenPattern) -> PyResult<PythonCondition> {
        Ok(condition::relation(
            self.expr.clone(),
            other.to_pattern()?.expr,
            CompareOp::Ge,
        ))
    }

    /// Test if the expression is of a certain type.
    pub fn is_type(&self, atom_type: PythonAtomType) -> PythonCondition {
        PythonCondition {
            condition: Condition::Yield(Relation::IsType(
                self.expr.clone(),
                match atom_type {
                    PythonAtomType::Num => AtomType::Num,
                    PythonAtomType::Var => AtomType::Var,
                    PythonAtomType::Add => AtomType::Add,
                    PythonAtomType::Mul => AtomType::Mul,
                    PythonAtomType::Pow => AtomType::Pow,
                    PythonAtomType::Fn => AtomType::Fun,
                },
            )),
        }
    }

    /// Returns true iff `self` contains `a` literally.
    pub fn contains(&self, s: ConvertibleToOpenPattern) -> PyResult<PythonCondition> {
        Ok(PythonCondition {
            condition: Condition::Yield(Relation::Contains(
                self.expr.clone(),
                s.to_pattern()?.expr,
            )),
        })
    }

    /// Create a transformer that tests whether the pattern is found in the expression.
    /// Restrictions on the pattern can be supplied through `cond`.
    #[pyo3(signature = (lhs, cond = None, min_level=0, max_level=None, level_is_tree_depth = false, partial=true))]
    pub fn matches(
        &self,
        lhs: ConvertibleToPattern,
        cond: Option<ConvertibleToPatternRestriction>,
        min_level: usize,
        max_level: Option<usize>,
        level_is_tree_depth: bool,
        partial: bool,
    ) -> PyResult<PythonCondition> {
        let conditions = cond.map(|r| r.0).unwrap_or_default();
        let settings = MatchSettings {
            level_range: (min_level, max_level),
            level_is_tree_depth,
            partial,
            ..MatchSettings::default()
        };

        Ok(PythonCondition {
            condition: Condition::Yield(Relation::Matches(
                self.expr.clone(),
                lhs.to_pattern()?.expr,
                conditions,
                settings,
            )),
        })
    }

    /// Add this transformer to `other`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: HeldExpression | Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The other operand to combine or compare with.
    pub fn __add__(&self, rhs: ConvertibleToPattern) -> PyResult<PythonHeldExpression> {
        let res = Workspace::get_local().with(|workspace| {
            Ok::<Pattern, PyErr>(self.expr.add(&rhs.to_pattern()?.expr, workspace))
        })?;

        Ok(res.into())
    }

    /// Add this transformer to `other`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: HeldExpression | Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The other operand to combine or compare with.
    pub fn __radd__(&self, rhs: ConvertibleToPattern) -> PyResult<PythonHeldExpression> {
        self.__add__(rhs)
    }

    /// Subtract `other` from this transformer, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: HeldExpression | Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The other operand to combine or compare with.
    pub fn __sub__(&self, rhs: ConvertibleToPattern) -> PyResult<PythonHeldExpression> {
        self.__add__(ConvertibleToPattern::Held(rhs.to_pattern()?.__neg__()?))
    }

    /// Subtract this transformer from `other`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: HeldExpression | Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The other operand to combine or compare with.
    pub fn __rsub__(&self, rhs: ConvertibleToPattern) -> PyResult<PythonHeldExpression> {
        rhs.to_pattern()?
            .__add__(ConvertibleToPattern::Held(self.__neg__()?))
    }

    /// Add this transformer to `other`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: HeldExpression | Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The other operand to combine or compare with.
    pub fn __mul__(&self, rhs: ConvertibleToPattern) -> PyResult<PythonHeldExpression> {
        let res = Workspace::get_local().with(|workspace| {
            Ok::<Pattern, PyErr>(self.expr.mul(&rhs.to_pattern()?.expr, workspace))
        });

        Ok(res?.into())
    }

    /// Add this transformer to `other`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: HeldExpression | Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The other operand to combine or compare with.
    pub fn __rmul__(&self, rhs: ConvertibleToPattern) -> PyResult<PythonHeldExpression> {
        self.__mul__(rhs)
    }

    /// Divide this transformer by `other`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: HeldExpression | Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The other operand to combine or compare with.
    pub fn __truediv__(&self, rhs: ConvertibleToPattern) -> PyResult<PythonHeldExpression> {
        let res = Workspace::get_local().with(|workspace| {
            Ok::<Pattern, PyErr>(self.expr.div(&rhs.to_pattern()?.expr, workspace))
        });

        Ok(res?.into())
    }

    /// Divide `other` by this transformer, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: HeldExpression | Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The other operand to combine or compare with.
    pub fn __rtruediv__(&self, rhs: ConvertibleToPattern) -> PyResult<PythonHeldExpression> {
        rhs.to_pattern()?
            .__truediv__(ConvertibleToPattern::Held(self.clone()))
    }

    /// Take `self` to power `exp`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// exponent: HeldExpression | Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The exponent.
    pub fn __pow__(
        &self,
        exponent: ConvertibleToPattern,
        modulo: Option<i64>,
    ) -> PyResult<PythonHeldExpression> {
        if modulo.is_some() {
            return Err(exceptions::PyValueError::new_err(
                "Optional number argument not supported",
            ));
        }

        let res = Workspace::get_local().with(|workspace| {
            Ok::<_, PyErr>(self.expr.pow(&exponent.to_pattern()?.expr, workspace))
        });

        Ok(res?.into())
    }

    /// Take `base` to power `self`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// base: HeldExpression | Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The base expression.
    pub fn __rpow__(
        &self,
        base: ConvertibleToPattern,
        modulo: Option<i64>,
    ) -> PyResult<PythonHeldExpression> {
        base.to_pattern()?
            .__pow__(ConvertibleToPattern::Held(self.clone()), modulo)
    }

    /// Returns a warning that `**` should be used instead of `^` for taking a power.
    ///
    /// Parameters
    /// ----------
    /// rhs: Any
    ///     The operand passed with `^`; use `**` for exponentiation instead.
    pub fn __xor__(&self, _rhs: Py<PyAny>) -> PyResult<PythonHeldExpression> {
        Err(exceptions::PyTypeError::new_err(
            "Cannot xor an expression. Did you mean to write a power? Use ** instead, i.e. x**2",
        ))
    }

    /// Returns a warning that `**` should be used instead of `^` for taking a power.
    ///
    /// Parameters
    /// ----------
    /// rhs: Any
    ///     The operand passed with `^`; use `**` for exponentiation instead.
    pub fn __rxor__(&self, _rhs: Py<PyAny>) -> PyResult<PythonHeldExpression> {
        Err(exceptions::PyTypeError::new_err(
            "Cannot xor an expression. Did you mean to write a power? Use ** instead, i.e. x**2",
        ))
    }

    /// Negate the current transformer, returning the result.
    pub fn __neg__(&self) -> PyResult<PythonHeldExpression> {
        let res =
            Workspace::get_local().with(|workspace| Ok::<Pattern, PyErr>(self.expr.neg(workspace)));

        Ok(res?.into())
    }
}

/// Operations that transform an expression.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(
    frozen,
    from_py_object,
    name = "Transformer",
    subclass,
    module = "symbolica.core"
)]
#[derive(Clone)]
pub struct PythonTransformer {
    pub chain: Vec<Transformer>,
}

pub enum PythonNormalization {
    Transformer(PythonTransformer),
    Callable(Py<PyAny>),
}

impl<'py> FromPyObject<'_, 'py> for PythonNormalization {
    type Error = PyErr;

    fn extract(ob: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(transformer) = ob.extract::<PythonTransformer>() {
            Ok(Self::Transformer(transformer))
        } else if ob.is_callable() {
            Ok(Self::Callable(ob.extract::<Py<PyAny>>()?))
        } else {
            Err(exceptions::PyTypeError::new_err(
                "normalization must be a Transformer or callable",
            ))
        }
    }
}

#[cfg(feature = "python_stubgen")]
impl PyStubType for PythonNormalization {
    fn type_output() -> TypeInfo {
        TypeInfo::unqualified("Transformer | typing.Callable[[Expression], Expression]")
    }
}

fn condition_has_opaque_callback<T>(condition: &Condition<T>, leaf: fn(&T) -> bool) -> bool {
    match condition {
        Condition::And(conditions) | Condition::Or(conditions) => {
            condition_has_opaque_callback(&conditions.0, leaf)
                || condition_has_opaque_callback(&conditions.1, leaf)
        }
        Condition::Not(condition) => condition_has_opaque_callback(condition, leaf),
        Condition::Yield(value) => leaf(value),
        Condition::True | Condition::False => false,
    }
}

fn restriction_has_opaque_callback(restriction: &PatternRestriction) -> bool {
    match restriction {
        PatternRestriction::MatchStack(_) => true,
        PatternRestriction::Wildcard((_, restriction)) => matches!(
            restriction,
            WildcardRestriction::Filter(_) | WildcardRestriction::Cmp(_, _)
        ),
    }
}

fn relation_has_opaque_callback(relation: &Relation) -> bool {
    match relation {
        Relation::Eq(lhs, rhs)
        | Relation::Ne(lhs, rhs)
        | Relation::Gt(lhs, rhs)
        | Relation::Ge(lhs, rhs)
        | Relation::Lt(lhs, rhs)
        | Relation::Le(lhs, rhs)
        | Relation::Contains(lhs, rhs) => {
            pattern_has_opaque_callback(lhs) || pattern_has_opaque_callback(rhs)
        }
        Relation::IsType(pattern, _) => pattern_has_opaque_callback(pattern),
        Relation::Matches(lhs, rhs, condition, _) => {
            pattern_has_opaque_callback(lhs)
                || pattern_has_opaque_callback(rhs)
                || condition_has_opaque_callback(condition, restriction_has_opaque_callback)
        }
    }
}

fn pattern_has_opaque_callback(pattern: &Pattern) -> bool {
    match pattern {
        Pattern::Literal(_) | Pattern::Wildcard(_, _) => false,
        Pattern::Fn(_, arguments)
        | Pattern::Mul(arguments)
        | Pattern::Add(arguments)
        | Pattern::Alternative(arguments) => arguments.iter().any(pattern_has_opaque_callback),
        Pattern::Pow(arguments) => arguments.iter().any(pattern_has_opaque_callback),
        Pattern::Transformer(transformer) => {
            transformer
                .0
                .as_ref()
                .is_some_and(pattern_has_opaque_callback)
                || transformer_chain_has_opaque_callback(&transformer.1)
        }
    }
}

fn replace_with_has_opaque_callback(replacement: &ReplaceWith<'_>) -> bool {
    match replacement {
        ReplaceWith::Pattern(pattern) => pattern_has_opaque_callback(pattern),
        ReplaceWith::Map(_) => true,
    }
}

fn pattern_has_transformer(pattern: &Pattern) -> bool {
    match pattern {
        Pattern::Literal(_) | Pattern::Wildcard(_, _) => false,
        Pattern::Fn(_, arguments)
        | Pattern::Mul(arguments)
        | Pattern::Add(arguments)
        | Pattern::Alternative(arguments) => arguments.iter().any(pattern_has_transformer),
        Pattern::Pow(arguments) => arguments.iter().any(pattern_has_transformer),
        Pattern::Transformer(_) => true,
    }
}

/// Whether a replacement or match with `rhs` and `condition` should keep the GIL, see
/// [detach_unless_callbacks]: it has a callback, which runs on the calling thread, and
/// no held transformer, which may run Python callbacks on worker threads. A callback
/// may be a Rust closure, such as that of a comparison, which then keeps the GIL too.
pub(crate) fn replacement_keeps_gil(
    rhs: Option<&ReplaceWith<'_>>,
    condition: Option<&Condition<PatternRestriction>>,
) -> bool {
    let has_transformer = match rhs {
        Some(ReplaceWith::Pattern(pattern)) => pattern_has_transformer(pattern),
        _ => false,
    };
    !has_transformer
        && (rhs.is_some_and(|rhs| matches!(rhs, ReplaceWith::Map(_)))
            || condition.is_some_and(|condition| {
                condition_has_opaque_callback(condition, restriction_has_opaque_callback)
            }))
}

fn transformer_has_opaque_callback(transformer: &Transformer) -> bool {
    match transformer {
        Transformer::IfElse(condition, if_block, else_block) => {
            condition_has_opaque_callback(condition, relation_has_opaque_callback)
                || transformer_chain_has_opaque_callback(if_block)
                || transformer_chain_has_opaque_callback(else_block)
        }
        Transformer::IfChanged(condition, if_block, else_block) => {
            transformer_chain_has_opaque_callback(condition)
                || transformer_chain_has_opaque_callback(if_block)
                || transformer_chain_has_opaque_callback(else_block)
        }
        Transformer::Collect(_, key_map, coefficient_map)
        | Transformer::CollectSymbol(_, key_map, coefficient_map) => {
            transformer_chain_has_opaque_callback(key_map)
                || transformer_chain_has_opaque_callback(coefficient_map)
        }
        Transformer::ReplaceAll(pattern, replacement, condition, _, _) => {
            pattern_has_opaque_callback(pattern)
                || replace_with_has_opaque_callback(replacement)
                || condition_has_opaque_callback(condition, restriction_has_opaque_callback)
        }
        Transformer::ReplaceAllMultiple(replacements, _) => {
            replacements.iter().any(|replacement| {
                pattern_has_opaque_callback(&replacement.pat)
                    || replace_with_has_opaque_callback(&replacement.rhs)
                    || replacement.conditions.as_ref().is_some_and(|condition| {
                        condition_has_opaque_callback(condition, restriction_has_opaque_callback)
                    })
            })
        }
        Transformer::Map(_) => true,
        Transformer::ForEach(chain)
        | Transformer::MapTerms(chain, _)
        | Transformer::Repeat(chain)
        | Transformer::Stats(_, chain) => transformer_chain_has_opaque_callback(chain),
        _ => false,
    }
}

fn transformer_chain_has_opaque_callback(chain: &[Transformer]) -> bool {
    chain.iter().any(transformer_has_opaque_callback)
}

fn python_transformer_fingerprint(transformer: &PythonTransformer) -> Option<Vec<u8>> {
    if transformer_chain_has_opaque_callback(&transformer.chain) {
        None
    } else {
        let mut fingerprint = b"symbolica-python-transformer-v1\0".to_vec();
        fingerprint.extend(format!("{:?}", transformer.chain).into_bytes());
        Some(fingerprint)
    }
}

fn transformer_normalization_function(chain: Vec<Transformer>) -> NormalizationFunction {
    Box::new(move |input: AtomView<'_>, out: &mut Settable<Atom>| {
        let _ = Workspace::get_local()
            .with(|ws| {
                Transformer::execute_chain(
                    input,
                    &chain,
                    ws,
                    &TransformerState::default(),
                    &mut *out,
                )
            })
            .unwrap();
    })
}

fn callable_normalization_function(function: Py<PyAny>) -> NormalizationFunction {
    Box::new(move |input: AtomView<'_>, out: &mut Settable<Atom>| {
        match Python::attach(|py| -> PyResult<PythonExpression> {
            Ok(function
                .call1(py, (PythonExpression::from(input.to_owned()),))?
                .extract::<ConvertibleToExpression>(py)?
                .to_expression())
        }) {
            Ok(value) => **out = value.expr,
            Err(err) => {
                error!("Python custom normalization callback failed: {err}");
                **out = input.to_owned();
            }
        }
    })
}

impl PythonNormalization {
    fn fingerprint(&self, py: Python<'_>) -> PyResult<Option<Vec<u8>>> {
        match self {
            Self::Transformer(transformer) => Ok(python_transformer_fingerprint(transformer)),
            Self::Callable(function) => {
                let mut fingerprint = b"symbolica-python-normalization-callable-v1\0".to_vec();
                fingerprint.extend(python_callable_fingerprint(function.bind(py))?);
                Ok(Some(fingerprint))
            }
        }
    }

    fn into_function(self) -> NormalizationFunction {
        match self {
            Self::Transformer(transformer) => transformer_normalization_function(transformer.chain),
            Self::Callable(function) => callable_normalization_function(function),
        }
    }

    fn clone_function(&self, py: Python<'_>) -> NormalizationFunction {
        match self {
            Self::Transformer(transformer) => {
                transformer_normalization_function(transformer.chain.clone())
            }
            Self::Callable(function) => callable_normalization_function(function.clone_ref(py)),
        }
    }
}

impl PythonTransformer {
    fn append_transformer(&self, transformer: Transformer) -> PyResult<PythonTransformer> {
        let mut r = self.clone();
        r.chain.push(transformer);
        Ok(r)
    }

    fn to_pattern(&self) -> Pattern {
        Pattern::Transformer(Box::new((None, self.chain.clone())))
    }
}

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonTransformer {
    /// Create a new transformer.
    #[new]
    pub fn new() -> PythonTransformer {
        PythonTransformer { chain: vec![] }
    }

    /// Execute an unbound transformer on the given expression. If the transformer
    /// is bound, use `execute()` instead.
    ///
    /// Examples
    /// --------
    /// >>> x = S('x')
    /// >>> e = T().expand()((1+x)**2)
    ///
    /// Parameters
    /// ----------
    /// expr: Expression
    ///     The expression to transform.
    /// stats_to_file: str, optional
    ///     If set, the output of the `stats` transformer will be written to a file in JSON format.
    #[pyo3(signature = (expr, stats_to_file = None))]
    pub fn __call__(
        &self,
        expr: ConvertibleToExpression,
        stats_to_file: Option<String>,
        py: Python,
    ) -> PyResult<PythonExpression> {
        let e = expr.to_expression();

        let mut out = Atom::new();

        let state = if let Some(stats_to_file) = stats_to_file {
            let file = File::create(stats_to_file).map_err(|e| {
                exceptions::PyIOError::new_err(format!(
                    "Could not create file for transformer statistics: {e}",
                ))
            })?;
            TransformerState {
                stats_export: Some(Arc::new(Mutex::new(BufWriter::new(file)))),
                ..Default::default()
            }
        } else {
            TransformerState::default()
        };

        let _ = detach(py, || {
            Workspace::get_local()
                .with(|ws| {
                    Transformer::execute_chain(e.as_view(), &self.chain, ws, &state, &mut out)
                })
                .map_err(|e| match e {
                    TransformerError::Interrupt => {
                        exceptions::PyKeyboardInterrupt::new_err("Interrupted by user")
                    }
                    TransformerError::ValueError(v) => exceptions::PyValueError::new_err(v),
                })
        })?;

        Ok(out.into())
    }

    /// Compare object identity without executing this computation. Use .eq() for a Condition.
    #[gen_stub(override_return_type(type_repr = "bool"))]
    fn __eq__(
        slf: PyRef<'_, Self>,
        #[gen_stub(override_type(type_repr = "object"))] other: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        if slf.as_ptr() == other.as_ptr() {
            true.into_py_any(other.py())
        } else {
            Ok(other.py().NotImplemented())
        }
    }

    /// Construct a deferred equality Condition on the results after execution.
    pub fn eq(&self, other: ConvertibleToOpenPattern) -> PyResult<PythonCondition> {
        Ok(condition::relation(
            self.to_pattern(),
            other.to_pattern()?.expr,
            CompareOp::Eq,
        ))
    }

    /// Compare object identity without executing this computation. Use .ne() for a Condition.
    #[gen_stub(override_return_type(type_repr = "bool"))]
    fn __ne__(
        slf: PyRef<'_, Self>,
        #[gen_stub(override_type(type_repr = "object"))] other: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        if slf.as_ptr() == other.as_ptr() {
            false.into_py_any(other.py())
        } else {
            Ok(other.py().NotImplemented())
        }
    }

    /// Construct a deferred disequality Condition on the results after execution.
    pub fn ne(&self, other: ConvertibleToOpenPattern) -> PyResult<PythonCondition> {
        Ok(condition::relation(
            self.to_pattern(),
            other.to_pattern()?.expr,
            CompareOp::Ne,
        ))
    }

    /// Construct a deferred Condition using mathematical real ordering after execution.
    fn __lt__(&self, other: ConvertibleToOpenPattern) -> PyResult<PythonCondition> {
        Ok(condition::relation(
            self.to_pattern(),
            other.to_pattern()?.expr,
            CompareOp::Lt,
        ))
    }

    /// Construct a deferred Condition using mathematical real ordering after execution.
    fn __le__(&self, other: ConvertibleToOpenPattern) -> PyResult<PythonCondition> {
        Ok(condition::relation(
            self.to_pattern(),
            other.to_pattern()?.expr,
            CompareOp::Le,
        ))
    }

    /// Construct a deferred Condition using mathematical real ordering after execution.
    fn __gt__(&self, other: ConvertibleToOpenPattern) -> PyResult<PythonCondition> {
        Ok(condition::relation(
            self.to_pattern(),
            other.to_pattern()?.expr,
            CompareOp::Gt,
        ))
    }

    /// Construct a deferred Condition using mathematical real ordering after execution.
    fn __ge__(&self, other: ConvertibleToOpenPattern) -> PyResult<PythonCondition> {
        Ok(condition::relation(
            self.to_pattern(),
            other.to_pattern()?.expr,
            CompareOp::Ge,
        ))
    }

    /// Test if the expression is of a certain type.
    pub fn is_type(&self, atom_type: PythonAtomType) -> PythonCondition {
        PythonCondition {
            condition: Condition::Yield(Relation::IsType(
                self.to_pattern(),
                match atom_type {
                    PythonAtomType::Num => AtomType::Num,
                    PythonAtomType::Var => AtomType::Var,
                    PythonAtomType::Add => AtomType::Add,
                    PythonAtomType::Mul => AtomType::Mul,
                    PythonAtomType::Pow => AtomType::Pow,
                    PythonAtomType::Fn => AtomType::Fun,
                },
            )),
        }
    }

    /// Returns true iff `self` contains `a` literally.
    pub fn contains(&self, s: ConvertibleToOpenPattern) -> PyResult<PythonCondition> {
        Ok(PythonCondition {
            condition: Condition::Yield(Relation::Contains(
                self.to_pattern(),
                s.to_pattern()?.expr,
            )),
        })
    }

    /// Create a transformer that tests whether the pattern is found in the expression.
    /// Restrictions on the pattern can be supplied through `cond`.
    #[pyo3(signature = (lhs, cond = None, min_level=0, max_level=None, level_is_tree_depth = false, partial=true))]
    pub fn matches(
        &self,
        lhs: ConvertibleToOpenPattern,
        cond: Option<ConvertibleToPatternRestriction>,
        min_level: usize,
        max_level: Option<usize>,
        level_is_tree_depth: bool,
        partial: bool,
    ) -> PyResult<PythonCondition> {
        let conditions = cond.map(|r| r.0).unwrap_or_default();
        let settings = MatchSettings {
            level_range: (min_level, max_level),
            level_is_tree_depth,
            partial,
            ..MatchSettings::default()
        };

        Ok(PythonCondition {
            condition: Condition::Yield(Relation::Matches(
                self.to_pattern(),
                lhs.to_pattern()?.expr,
                conditions,
                settings,
            )),
        })
    }

    /// Create a transformer that expands products and powers. Optionally, expand in `var` only.
    ///
    /// Using `via_poly=True` may give a significant speedup for large expressions.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x, x_ = S('x', 'x_')
    /// >>> f = S('f')
    /// >>> e = f((x+1)**2).replace(f(x_), x_.hold(T().expand()))
    /// >>> print(e)
    ///
    /// Parameters
    /// ----------
    /// var: Expression | None
    ///     The variable to expand with respect to. If omitted, expand all variables.
    /// via_poly: bool | None
    ///     Whether the operation should use an intermediate polynomial representation.
    #[pyo3(signature = (var = None, via_poly = None))]
    pub fn expand(
        &self,
        var: Option<ConvertibleToExpression>,
        via_poly: Option<bool>,
    ) -> PyResult<PythonTransformer> {
        if let Some(var) = var {
            let e = var.to_expression();
            if matches!(e.expr, Atom::Var(_) | Atom::Fun(_)) {
                self.append_transformer(Transformer::Expand(
                    Some(e.expr),
                    via_poly.unwrap_or(false),
                ))
            } else {
                Err(exceptions::PyValueError::new_err(
                    "Expansion must be done wrt an indeterminate",
                ))
            }
        } else {
            self.append_transformer(Transformer::Expand(None, via_poly.unwrap_or(false)))
        }
    }

    /// Create a transformer that distributes numbers in the expression, for example:
    /// `2*(x+y)` -> `2*x+2*y`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> x, y = S('x', 'y')
    /// >>> e = 3*(x+y)*(4*x+5*y)
    /// >>> print(Transformer().expand_num()(e))
    ///
    /// yields
    ///
    /// ```log
    /// (3*x+3*y)*(4*x+5*y)
    /// ```
    pub fn expand_num(&self) -> PyResult<PythonTransformer> {
        self.append_transformer(Transformer::ExpandNum)
    }

    /// Create a transformer that computes the product of a list of arguments.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Expression, T
    /// >>> x__ = S('x__')
    /// >>> f = S('f')
    /// >>> e = f(2,3).replace(f(x__), x__.hold(T().prod()))
    /// >>> print(e)
    pub fn prod(&self) -> PyResult<PythonTransformer> {
        self.append_transformer(Transformer::Product)
    }

    /// Create a transformer that computes the sum of a list of arguments.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Expression, T
    /// >>> x__ = S('x__')
    /// >>> f = S('f')
    /// >>> e = f(2,3).replace(f(x__), x__.hold(T().sum()))
    /// >>> print(e)
    pub fn sum(&self) -> PyResult<PythonTransformer> {
        let mut r = self.clone();
        r.chain.push(Transformer::Sum);
        Ok(r)
    }

    /// Create a transformer that returns the number of arguments.
    /// If the argument is not a function, return 0.
    ///
    /// If `only_for_arg_fun` is `True`, only count the number of arguments
    /// in the `arg()` function and return 1 if the input is not `arg`.
    /// This is useful for obtaining the length of a range during pattern matching.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x__ = S('x__')
    /// >>> f = S('f')
    /// >>> e = f(2,3,4).replace(f(x__), x__.hold(T().nargs()))
    /// >>> print(e)
    ///
    /// Parameters
    /// ----------
    /// only_for_arg_fun: bool
    ///     Whether the transformer should only count arguments of `arg(...)`.
    #[pyo3(signature = (only_for_arg_fun = false))]
    pub fn nargs(&self, only_for_arg_fun: bool) -> PyResult<PythonTransformer> {
        self.append_transformer(Transformer::ArgCount(only_for_arg_fun))
    }

    /// Create a transformer that linearizes a function, optionally extracting `symbols`
    /// as well.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> x, y, z, w, f, x__ = S('x', 'y', 'z', 'w', 'f', 'x__')
    /// >>> e = f(x+y, 4*z*w+3).replace(f(x__), f(x__).hold(T().linearize([z])))
    /// >>> print(e)  # f(x,3)+f(y,3)+4*z*f(x,w)+4*z*f(y,w)
    /// Parameters
    /// ----------
    /// symbols: Sequence[Expression] | None
    ///     The symbols to linearize with respect to.
    #[pyo3(signature = (symbols = None))]
    pub fn linearize(&self, symbols: Option<Vec<PythonExpression>>) -> PyResult<PythonTransformer> {
        let mut c_symbols = vec![];
        if let Some(symbols) = symbols {
            for s in symbols {
                if let AtomView::Var(v) = s.expr.as_view() {
                    c_symbols.push(v.get_symbol());
                } else {
                    return Err(exceptions::PyValueError::new_err(
                        "Can only linearize in variables",
                    ));
                }
            }
        }

        self.append_transformer(Transformer::Linearize(if c_symbols.is_empty() {
            None
        } else {
            Some(c_symbols)
        }))
    }

    /// Create a transformer that sorts a list of arguments.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Expression, T
    /// >>> x_ = S('x__')
    /// >>> f = S('f')
    /// >>> e = f(3,2,1).replace(f(x__), x__.hold(T().sort()))
    /// >>> print(e)
    pub fn sort(&self) -> PyResult<PythonTransformer> {
        self.append_transformer(Transformer::Sort)
    }

    /// Create a transformer that cycle-symmetrizes a function.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Expression, T
    /// >>> x_ = S('x__')
    /// >>> f = S('f')
    /// >>> e = f(1,2,4,1,2,3).replace(f(x__), x_.hold(T().cycle_symmetrize()))
    /// >>> print(e)
    ///
    /// Yields `f(1,2,3,1,2,4)`.
    pub fn cycle_symmetrize(&self) -> PyResult<PythonTransformer> {
        self.append_transformer(Transformer::CycleSymmetrize)
    }

    /// Create a transformer that removes elements from a list if they occur
    /// earlier in the list as well.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Expression, T
    /// >>> x__ = S('x__')
    /// >>> f = S('f')
    /// >>> e = f(1,2,1,2).replace(f(x__), x__.hold(T().deduplicate()))
    /// >>> print(e)
    ///
    /// Yields `f(1,2)`.
    pub fn deduplicate(&self) -> PyResult<PythonTransformer> {
        self.append_transformer(Transformer::Deduplicate)
    }

    /// Create a transformer that extracts a rational polynomial from a coefficient.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Expression, T
    /// >>> e = Expression.COEFF((x^2+1)/y^2).hold(T().from_coeff())
    /// >>> print(e)
    pub fn from_coeff(&self) -> PyResult<PythonTransformer> {
        self.append_transformer(Transformer::FromNumber)
    }

    /// Create a transformer that split a sum or product into a list of arguments.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Expression, T
    /// >>> x, x__ = S('x', 'x__')
    /// >>> f = S('f')
    /// >>> e = (x + 1).replace(x__, f(x__.hold(T().split())))
    /// >>> print(e)
    pub fn split(&self) -> PyResult<PythonTransformer> {
        self.append_transformer(Transformer::Split)
    }

    /// Create a transformer that partitions a list of arguments into named bins of a given length,
    /// returning all partitions and their multiplicity.
    ///
    /// If the unordered list `elements` is larger than the bins, setting the flag `fill_last`
    /// will add all remaining elements to the last bin.
    ///
    /// Setting the flag `repeat` means that the bins will be repeated to exactly fit all elements,
    /// if possible.
    ///
    /// Note that the functions names to be provided for the bin names must be generated through `Expression.var`.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x_, f_id, g_id = S('x__', 'f', 'g')
    /// >>> f = S('f')
    /// >>> e = f(1,2,1,3).replace(f(x_), x_.hold(T().partitions([(f_id, 2), (g_id, 1), (f_id, 1)])))
    /// >>> print(e)
    ///
    /// yields:
    /// ```
    /// 2*f(1)*f(1,2)*g(3)+2*f(1)*f(1,3)*g(2)+2*f(1)*f(2,3)*g(1)+f(2)*f(1,1)*g(3)+2*f(2)*f(1,3)*g(1)+f(3)*f(1,1)*g(2)+2*f(3)*f(1,2)*g(1)
    /// ```
    ///
    /// Parameters
    /// ----------
    /// bins: Sequence[tuple[Transformer | Expression, int]]
    ///     The output bins and their required lengths.
    /// fill_last: bool
    ///     Whether any remaining elements should be placed in the last bin.
    /// repeat: bool
    ///     Whether the transformation should be applied repeatedly until it no longer changes the expression.
    #[pyo3(signature = (bins, fill_last = false, repeat = false))]
    pub fn partitions(
        &self,
        bins: Vec<(ConvertibleToPattern, usize)>,
        fill_last: bool,
        repeat: bool,
    ) -> PyResult<PythonTransformer> {
        let mut conv_bins = vec![];

        for (x, len) in bins {
            let id = match &x.to_pattern()?.expr {
                Pattern::Literal(x) => {
                    if let AtomView::Var(x) = x.as_view() {
                        x.get_symbol()
                    } else {
                        return Err(exceptions::PyValueError::new_err(
                            "Derivative must be taken wrt a variable",
                        ));
                    }
                }
                Pattern::Wildcard(x, _) => *x,
                _ => {
                    return Err(exceptions::PyValueError::new_err(
                        "Derivative must be taken wrt a variable",
                    ));
                }
            };

            conv_bins.push((id, len));
        }

        self.append_transformer(Transformer::Partition(conv_bins, fill_last, repeat))
    }

    /// Create a transformer that generates all permutations of a list of arguments.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x_, f_id = S('x__', 'f')
    /// >>> f = S('f')
    /// >>> e = f(1,2,1,2).replace(f(x_), x_.hold(T().permutations(f_id)))
    /// >>> print(e)
    ///
    /// yields:
    /// ```
    /// 4*f(1,1,2,2)+4*f(1,2,1,2)+4*f(1,2,2,1)+4*f(2,1,1,2)+4*f(2,1,2,1)+4*f(2,2,1,1)
    /// ```
    ///
    /// Parameters
    /// ----------
    /// function_name: Transformer | Expression
    ///     The function symbol used to wrap each generated permutation.
    pub fn permutations(&self, function_name: ConvertibleToPattern) -> PyResult<PythonTransformer> {
        let id = match &function_name.to_pattern()?.expr {
            Pattern::Literal(x) => {
                if let AtomView::Var(x) = x.as_view() {
                    x.get_symbol()
                } else {
                    return Err(exceptions::PyValueError::new_err(
                        "Derivative must be taken wrt a variable",
                    ));
                }
            }
            Pattern::Wildcard(x, _) => *x,
            _ => {
                return Err(exceptions::PyValueError::new_err(
                    "Derivative must be taken wrt a variable",
                ));
            }
        };

        self.append_transformer(Transformer::Permutations(id))
    }

    /// Create a transformer that applies a Python function.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x_ = S('x_')
    /// >>> f = S('f')
    /// >>> e = f(2).replace(f(x_), x_.hold(T().map(lambda r: r**2)))
    /// >>> print(e)
    ///
    /// Parameters
    /// ----------
    /// f: Callable[[Expression], Expression | int | float | complex | Float | ComplexFloat | Decimal]
    ///     The callback or function to apply.
    pub fn map(
        &self,
        #[gen_stub(override_type(
            type_repr = "typing.Callable[[Expression], Expression | int | float | complex | Float | ComplexFloat | decimal.Decimal]"
        ))]
        f: Py<PyAny>,
    ) -> PyResult<PythonTransformer> {
        // Capture behind an `Arc`, so that cloning the transformer does not require
        // the thread to be attached.
        let f = Arc::new(f);
        let transformer = Transformer::Map(Box::new(move |expr, _state, out| {
            let expr = PythonExpression {
                expr: expr.to_owned(),
            };

            let res = Python::attach(|py| {
                f.call(py, (expr,), None)
                    .map_err(|e| {
                        TransformerError::ValueError(format!("Bad callback function: {e}"))
                    })?
                    .extract::<ConvertibleToExpression>(py)
                    .map_err(|e| {
                        TransformerError::ValueError(format!(
                            "Function does not return a pattern, but {e}",
                        ))
                    })
            });

            match res {
                Ok(res) => {
                    out.set_from_view(&res.to_expression().expr.as_view());
                    Ok(())
                }
                Err(e) => Err(e),
            }
        }));

        self.append_transformer(transformer)
    }

    /// Map a chain of transformer over the terms of the expression, optionally using multiple cores.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x, y = S('x', 'y')
    /// >>> t = T().map_terms(T().print(), n_cores=2)
    /// >>> e = t(x + y)
    ///
    /// Parameters
    /// ----------
    /// transformers: Transformer
    ///     The transformers to chain or apply.
    /// n_cores: int
    ///     The number of CPU cores used to map over terms.
    #[pyo3(signature = (*transformers, n_cores=1))]
    pub fn map_terms(
        &self,
        transformers: &Bound<'_, PyTuple>,
        n_cores: usize,
    ) -> PyResult<PythonTransformer> {
        let mut rep_chain = vec![];
        // fuse all sub-transformers into one chain
        for r in transformers {
            let p = r.extract::<PythonTransformer>()?;
            rep_chain.extend(p.chain);
        }

        let n_cores = LicenseManager::max_threads(n_cores);
        let pool = if n_cores < 2 {
            None
        } else {
            Some(Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(n_cores)
                    .build()
                    .map_err(|e| {
                        exceptions::PyValueError::new_err(format!(
                            "Could not create thread pool: {e}",
                        ))
                    })?,
            ))
        };

        self.append_transformer(Transformer::MapTerms(rep_chain, pool))
    }

    /// Create a transformer that applies a transformer chain to every argument of the `arg()` function.
    /// If the input is not `arg()`, the transformer is applied to the input.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x = S('x')
    /// >>> f = S('f')
    /// >>> t = T().split().for_each(T().map(f))
    /// >>> e = t(1+x)
    ///
    /// Parameters
    /// ----------
    /// transformers: Transformer
    ///     The transformers to chain or apply.
    #[pyo3(signature = (*transformers))]
    pub fn for_each(&self, transformers: &Bound<'_, PyTuple>) -> PyResult<PythonTransformer> {
        let mut rep_chain = vec![];
        // fuse all sub-transformers into one chain
        for r in transformers {
            let p = r.extract::<PythonTransformer>()?;
            rep_chain.extend(p.chain);
        }

        self.append_transformer(Transformer::ForEach(rep_chain))
    }

    /// Create a transformer that checks for a Python interrupt,
    /// such as ctrl-c and aborts the current transformer.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x_ = S('x_')
    /// >>> f = S('f')
    /// >>> f(10).hold(T().repeat(T().replace(
    /// >>> f(x_), f(x_+1)).check_interrupt()))()
    pub fn check_interrupt(&self) -> PyResult<PythonTransformer> {
        let transformer = Transformer::Map(Box::new(move |expr, _state, out| {
            out.set_from_view(&expr);
            Python::attach(|py| py.check_signals()).map_err(|_| TransformerError::Interrupt)
        }));

        self.append_transformer(transformer)
    }

    /// Create a transformer that repeatedly executes the arguments in order
    /// until there are no more changes.
    /// The output from one transformer is inserted into the next.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x_ = S('x_')
    /// >>> f = S('f')
    /// >>> t = T().repeat(
    /// >>>     T().expand(),
    /// >>>     T().replace(f(x_), f(x_ - 1) + f(x_ - 2), x_.req_gt(1))
    /// >>> )
    /// >>> e = t(f(5))
    ///
    /// Parameters
    /// ----------
    /// transformers: Transformer
    ///     The transformers to chain or apply.
    #[pyo3(signature = (*transformers))]
    pub fn repeat(&self, transformers: &Bound<'_, PyTuple>) -> PyResult<PythonTransformer> {
        let mut rep_chain = vec![];
        // fuse all sub-transformers into one chain
        for r in transformers {
            let p = r.extract::<PythonTransformer>()?;
            rep_chain.extend(p.chain);
        }

        self.append_transformer(Transformer::Repeat(rep_chain))
    }

    /// Evaluate the condition and apply the `if_block` if the condition is true, otherwise apply the `else_block`.
    /// The expression that is the input of the transformer is the input for the condition, the `if_block` and the `else_block`.
    ///
    /// Examples
    /// --------
    /// >>> t = T().map_terms(T().if_then(T().contains(x), T().print()))
    /// >>> t(x + y + 4)
    ///
    /// prints `x`.
    ///
    /// Parameters
    /// ----------
    /// condition: Condition
    ///     The condition to evaluate.
    /// if_block: Transformer
    ///     The transformer to apply when the condition is true.
    /// else_block: Transformer | None
    ///     The transformer to apply when the condition is false.
    #[pyo3(signature = (condition, if_block, else_block = None))]
    pub fn if_then(
        &self,
        condition: PythonCondition,
        if_block: PythonTransformer,
        else_block: Option<PythonTransformer>,
    ) -> PyResult<PythonTransformer> {
        self.append_transformer(Transformer::IfElse(
            condition.condition,
            if_block.chain,
            else_block.map(|x| x.chain).unwrap_or_default(),
        ))
    }

    /// Execute the `condition` transformer. If the result of the `condition` transformer is different from the input expression,
    /// apply the `if_block`, otherwise apply the `else_block`. The input expression of the `if_block` is the output
    /// of the `condition` transformer.
    ///
    /// Examples
    /// --------
    /// >>> t = T().map_terms(T().if_changed(T().replace(x, y), T().print()))
    /// >>> print(t(x + y + 4))
    ///
    /// prints
    /// ```
    /// y
    /// 2*y+4
    /// ```
    ///
    /// Parameters
    /// ----------
    /// condition: Transformer
    ///     The condition to evaluate.
    /// if_block: Transformer
    ///     The transformer to apply when the condition is true.
    /// else_block: Transformer | None
    ///     The transformer to apply when the condition is false.
    #[pyo3(signature = (condition, if_block, else_block = None))]
    pub fn if_changed(
        &self,
        condition: PythonTransformer,
        if_block: PythonTransformer,
        else_block: Option<PythonTransformer>,
    ) -> PyResult<PythonTransformer> {
        self.append_transformer(Transformer::IfChanged(
            condition.chain,
            if_block.chain,
            else_block.map(|x| x.chain).unwrap_or_default(),
        ))
    }

    /// Break the current chain and all higher-level chains containing `if` transformers.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> t = T.map_terms(T.repeat(
    /// >>>     T.replace(y, 4),
    /// >>>     T.if_changed(T.replace(x, y),
    /// >>>                 T.break_chain()),
    /// >>>     T.print()  # print of y is never reached
    /// >>> ))
    /// >>> print(t(x))
    pub fn break_chain(&self) -> PyResult<PythonTransformer> {
        self.append_transformer(Transformer::BreakChain)
    }

    /// Chain several transformers. `chain(A,B,C)` is the same as `A.B.C`,
    /// where `A`, `B`, `C` are transformers.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x_ = S('x_')
    /// >>> f = S('f')
    /// >>> e = E("f(5)")
    /// >>> t = T().chain(
    /// >>>     T().expand(),
    /// >>>     T().replace(f(x_), f(5))
    /// >>> )
    /// >>> e = t(f(5))
    ///
    /// Parameters
    /// ----------
    /// transformers: Transformer
    ///     The transformers to chain or apply.
    #[pyo3(signature = (*transformers))]
    pub fn chain(&self, transformers: &Bound<'_, PyTuple>) -> PyResult<PythonTransformer> {
        let mut r = self.clone();
        for t in transformers {
            let p = t.extract::<PythonTransformer>()?;
            r.chain.extend(p.chain);
        }

        Ok(r)
    }

    /// Set the coefficient ring to contain the variables in the `vars` list.
    /// This will move all variables into a rational polynomial function.
    ///
    /// Parameters
    /// ----------
    /// vars: List[Expression]
    ///     A list of variables
    pub fn set_coefficient_ring(&self, vars: Vec<PythonExpression>) -> PyResult<PythonTransformer> {
        let mut var_map: Vec<PolyVariable> = vec![];
        for v in vars {
            var_map.push(
                v.expr
                    .try_into()
                    .map_err(|e: String| exceptions::PyValueError::new_err(e.to_string()))?,
            );
        }

        let a = Arc::new(var_map);

        self.append_transformer(Transformer::Map(Box::new(move |i, _state, o| {
            *o = i.set_coefficient_ring(&a);
            Ok(())
        })))
    }

    /// Create a transformer that collects terms involving the same power of `x`,
    /// where `x` is an indeterminate.
    /// Return the list of key-coefficient pairs and the remainder that matched no key.
    ///
    /// Both the key (the quantity collected in) and its coefficient can be mapped using
    /// `key_map` and `coeff_map` transformers respectively.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Expression, T
    /// >>> x, y = S('x', 'y')
    /// >>> e = 5*x + x * y + x**2 + 5
    /// >>>
    /// >>> print(e.hold(T().collect(x))())
    ///
    /// yields `x^2+x*(y+5)+5`.
    ///
    /// >>> from symbolica import Expression, T
    /// >>> x, y, x_, var, coeff = S('x', 'y', 'x_', 'var', 'coeff')
    /// >>> e = 5*x + x * y + x**2 + 5
    /// >>> print(e.collect(
    /// >>>     x,
    /// >>>     key_map=T().replace(x_, var(x_)),
    /// >>>     coeff_map=T().replace(x_, coeff(x_)),
    /// >>> ))
    ///
    /// yields `var(1)*coeff(5)+var(x)*coeff(y+5)+var(x^2)*coeff(1)`.
    ///
    /// Parameters
    /// ----------
    /// x: Expression
    ///     The variable to collect terms in
    /// key_map: Transformer
    ///     A transformer to be applied to the quantity collected in
    /// coeff_map: Transformer
    ///     A transformer to be applied to the coefficient
    #[pyo3(signature = (*x, key_map = None, coeff_map = None))]
    pub fn collect(
        &self,
        x: Bound<'_, PyTuple>,
        key_map: Option<PythonTransformer>,
        coeff_map: Option<PythonTransformer>,
    ) -> PyResult<PythonTransformer> {
        let mut xs = vec![];
        for a in x {
            if let Ok(r) = a.extract::<PythonExpression>() {
                if matches!(r.expr, Atom::Var(_) | Atom::Fun(_)) {
                    xs.push(r.expr);
                } else {
                    return Err(exceptions::PyValueError::new_err(
                        "Collect must be done wrt a variable or function",
                    ));
                }
            } else {
                return Err(exceptions::PyValueError::new_err(
                    "Collect must be done wrt a variable or function",
                ));
            }
        }

        let key_map = if let Some(key_map) = key_map {
            key_map.chain
        } else {
            vec![]
        };

        let coeff_map = if let Some(coeff_map) = coeff_map {
            coeff_map.chain
        } else {
            vec![]
        };

        self.append_transformer(Transformer::Collect(xs, key_map, coeff_map))
    }

    /// Create a transformer that collects terms involving the same power of variables or functions with the name `x`.
    ///
    /// Both the key (the quantity collected in) and its coefficient can be mapped using
    /// `key_map` and `coeff_map` transformers respectively.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import Expression, T
    /// >>> x, f = S('x', 'f')
    /// >>> e = f(1,2) + x*f(1,2)
    /// >>>
    /// >>> print(e.hold(T().collect_symbol(x))())
    ///
    /// yields `(1+x)*f(1,2)`.
    ///
    /// Parameters
    /// ----------
    /// x: Expression
    ///      The symbol to collect in
    /// key_map: Transformer
    ///     A transformer to be applied to the quantity collected in
    /// coeff_map: Transformer
    ///     A transformer to be applied to the coefficient
    #[pyo3(signature = (x, key_map = None, coeff_map = None))]
    pub fn collect_symbol(
        &self,
        x: PythonExpression,
        key_map: Option<PythonTransformer>,
        coeff_map: Option<PythonTransformer>,
    ) -> PyResult<PythonTransformer> {
        let Some(x) = x.expr.get_symbol() else {
            return Err(exceptions::PyValueError::new_err(
                "Collect must be done wrt a variable or function",
            ));
        };

        let key_map = if let Some(key_map) = key_map {
            key_map.chain
        } else {
            vec![]
        };

        let coeff_map = if let Some(coeff_map) = coeff_map {
            coeff_map.chain
        } else {
            vec![]
        };

        self.append_transformer(Transformer::CollectSymbol(x, key_map, coeff_map))
    }

    /// Create a transformer that collects common factors from (nested) sums.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> e = E('x*(x+y*x+x^2+y*(x+x^2))')
    /// >>> e.hold(T().collect_factors())()
    ///
    /// yields
    ///
    /// ```log
    /// v1^2*(1+v1+v2+v2*(1+v1))
    /// ```
    pub fn collect_factors(&self) -> PyResult<PythonTransformer> {
        self.append_transformer(Transformer::CollectFactors)
    }

    /// Iteratively extract the minimal common powers of an indeterminate `v` for every term that contains `v`
    /// and continue to the next indeterminate in `variables`.
    /// This is a generalization of Horner's method for polynomials.
    ///
    /// If no variables are provided, a heuristically determined variable ordering is used
    /// that minimizes the number of operations.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> expr = E('v1 + v1*v2 + 2 v1*v2*v3 + v1^2 + v1^3*y + v1^4*z')
    /// >>> collected = expr.hold(T().collect_horner([S('v1'), S('v2')]))()
    ///
    /// yields `v1*(1+v1*(1+v1*(v1*z+y))+v2*(1+2*v3))`.
    #[pyo3(signature = (vars=None))]
    pub fn collect_horner(
        &self,
        vars: Option<Vec<PythonExpression>>,
    ) -> PyResult<PythonTransformer> {
        let vars = if let Some(vars) = vars {
            let vars: Vec<_> = vars
                .into_iter()
                .map(|e| Indeterminate::try_from(e.expr))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?;
            Some(vars)
        } else {
            None
        };

        self.append_transformer(Transformer::CollectHorner(vars))
    }

    /// Create a transformer that collects numerical factors by removing the numerical content from additions.
    /// For example, `-2*x + 4*x^2 + 6*x^3` will be transformed into `-2*(x - 2*x^2 - 3*x^3)`.
    ///
    /// The first argument of the addition is normalized to a positive quantity.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>>
    /// >>> x, y = S('x', 'y')
    /// >>> e = (-3*x+6*y)(2*x+2*y)
    /// >>> print(Transformer().collect_num()(e))
    ///
    /// yields
    ///
    /// ```log
    /// -6*(x-2*y)*(x+y)
    /// ```
    pub fn collect_num(&self) -> PyResult<PythonTransformer> {
        self.append_transformer(Transformer::CollectNum)
    }

    /// Create a transformer that collects terms that have the same numerical coefficient.
    /// For example, `2*x + 2*x^2 + x^3` will be transformed into `2*(x+x^2)+x^3`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>>
    /// >>> x = S('x')
    /// >>> e = 2*x + 2*x**2 + x**3
    /// >>> print(Transformer().collect_by_coefficient()(e))
    ///
    /// yields
    ///
    /// ```log
    /// x^3+2*(x+x^2)
    /// ```
    pub fn collect_by_coefficient(&self) -> PyResult<PythonTransformer> {
        self.append_transformer(Transformer::CollectByCoefficient)
    }

    /// Complex conjugate the expression.
    pub fn conjugate(&self) -> PyResult<PythonTransformer> {
        self.append_transformer(Transformer::Conjugate)
    }

    /// Create a transformer that collects terms involving the literal occurrence of `x`.
    ///
    /// Parameters
    /// ----------
    /// x: Expression
    ///     The variable whose coefficient should be extracted.
    pub fn coefficient(&self, x: ConvertibleToExpression) -> PyResult<PythonTransformer> {
        let a = x.to_expression().expr;
        self.append_transformer(Transformer::Map(Box::new(move |i, _state, o| {
            *o = i.coefficient(a.as_view());
            Ok(())
        })))
    }

    /// Create a transformer that computes the partial fraction decomposition in `x`.
    ///
    /// Parameters
    /// ----------
    /// x: Expression
    ///     The variable with respect to which to perform the partial-fraction decomposition.
    pub fn apart(&self, x: PythonExpression) -> PyResult<PythonTransformer> {
        self.append_transformer(Transformer::Map(Box::new(move |i, _state, o| {
            let poly = i
                .try_to_rational_polynomial::<_, _, u32>(&Q, &Z, None)
                .map_err(|e| {
                    TransformerError::ValueError(format!(
                        "Could not convert expression to rational polynomial: {e}",
                    ))
                })?;

            let x = poly
                .get_variables()
                .iter()
                .position(|v| match (v, x.expr.as_view()) {
                    (PolyVariable::Symbol(y), AtomView::Var(vv)) => *y == vv.get_symbol(),
                    (PolyVariable::Function(_, f) | PolyVariable::Power(f), a) => f.as_view() == a,
                    _ => false,
                })
                .ok_or(TransformerError::ValueError(format!(
                    "Variable {} not found in polynomial",
                    x.expr
                )))?;

            let fs = poly.apart(x);

            Workspace::get_local().with(|ws| {
                let mut res = ws.new_atom();
                let a = res.to_add();
                for f in fs {
                    a.extend(f.to_expression().as_view());
                }

                res.as_view().normalize(ws, o);
            });

            Ok(())
        })))
    }

    /// Create a transformer that writes the expression over a common denominator.
    pub fn together(&self) -> PyResult<PythonTransformer> {
        self.append_transformer(Transformer::Map(Box::new(|i, _state, o| {
            let poly = i
                .try_to_rational_polynomial::<_, _, u32>(&Q, &Z, None)
                .map_err(|e| {
                    TransformerError::ValueError(format!(
                        "Could not convert expression to rational polynomial: {e}",
                    ))
                })?;
            *o = poly.to_expression();
            Ok(())
        })))
    }

    /// Create a transformer that cancels common factors between numerators and denominators.
    /// Any non-canceling parts of the expression will not be rewritten.
    pub fn cancel(&self) -> PyResult<PythonTransformer> {
        self.append_transformer(Transformer::Map(Box::new(|i, _state, o| {
            *o = i.cancel();
            Ok(())
        })))
    }

    /// Create a transformer that factors the expression over the rationals, or over the
    /// complex rationals if `complex` is set to `True` or if an `i` is present in the expression.
    #[pyo3(signature = (complex = false))]
    pub fn factor(&self, complex: bool) -> PyResult<PythonTransformer> {
        self.append_transformer(Transformer::Map(Box::new(move |i, _state, o| {
            *o = if complex {
                i.factor_complex()
            } else {
                i.factor()
            };
            Ok(())
        })))
    }

    /// Create a transformer that derives `self` w.r.t the variable `x`.
    ///
    /// Parameters
    /// ----------
    /// x: HeldExpression | Expression
    ///     The variable with respect to which to differentiate.
    pub fn derivative(&self, x: PythonExpression) -> PyResult<PythonTransformer> {
        let id = x.expr.try_into().map_err(|e| {
            exceptions::PyValueError::new_err(format!(
                "Derivative must be taken wrt a variable: {e}"
            ))
        })?;

        self.append_transformer(Transformer::Derivative(id))
    }

    /// Create a transformer that series expands in `x` around `expansion_point` to depth `depth`.
    ///
    /// Examples
    /// -------
    /// >>> from symbolica import *
    /// >>> x, y = S('x', 'y')
    /// >>> f = S('f')
    /// >>>
    /// >>> e = 2* x**2 * y + f(x)
    /// >>> e = e.series(x, 0, 2)
    /// >>>
    /// >>> print(e)
    ///
    /// yields `f(0)+x*der(1,f,0)+1/2*x^2*(der(2,f,0)+4*y)`.
    ///
    /// Parameters
    /// ----------
    /// x: Expression
    ///     The variable around which the series is expanded.
    /// expansion_point: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The point around which the series should be expanded.
    /// depth: int
    ///     The numerator of the expansion depth.
    /// depth_denom: int
    ///     The denominator of the fractional expansion depth.
    /// depth_is_absolute: bool
    ///     Whether the requested depth is measured as an absolute order instead of relative to the leading term.
    #[pyo3(signature = (x, expansion_point, depth, depth_denom = 1, depth_is_absolute = true))]
    pub fn series(
        &self,
        x: PythonExpression,
        expansion_point: ConvertibleToExpression,
        depth: i64,
        depth_denom: i64,
        depth_is_absolute: bool,
    ) -> PyResult<PythonTransformer> {
        let id = x.expr.try_into().map_err(|e| {
            exceptions::PyValueError::new_err(format!(
                "Derivative must be taken wrt a variable: {e}",
            ))
        })?;

        self.append_transformer(Transformer::Series(
            id,
            expansion_point.to_expression().expr.clone(),
            if depth_is_absolute {
                crate::poly::series::SeriesDepth::absolute((depth, depth_denom))
            } else {
                crate::poly::series::SeriesDepth::relative((depth, depth_denom))
            },
        ))
    }

    /// Create a transformer that replaces all subexpressions matching the pattern `lhs` by the right-hand side `rhs`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> x, w1_, w2_ = S('x','w1_','w2_')
    /// >>> f = S('f')
    /// >>> t = T().replace(f(w1_, w2_), f(w1_ - 1, w2_**2), w1_ >= 1)
    /// >>> r = t(f(3,x))
    /// >>> print(r)
    ///
    /// Parameters
    /// ----------
    /// lhs:
    ///     The pattern to match.
    /// rhs:
    ///     The right-hand side to replace the matched subexpression with. Can be a transformer, expression or a function that maps a dictionary of wildcards to an expression.
    /// cond: PatternRestriction | Condition, optional
    ///     Conditions on the pattern.
    /// non_greedy_wildcards: Sequence[Expression], optional
    ///     Wildcards that try to match as little as possible.
    /// min_level: int, optional
    ///     The minimum level at which the pattern is allowed to match. The first level is 0 and the level is increased when going into a function or one level deeper in the expression tree, depending on `level_is_tree_depth`.
    /// max_level: int | None, optional
    ///     The maximum level at which the pattern is allowed to match. `None` means no maximum.
    /// level_is_tree_depth: bool, optional
    ///     If set to `True`, the level is increased when going one level deeper in the expression tree.
    /// partial: bool, optional
    ///     If set to `True`, allow the pattern to match to a part of a term. For example, with `partial=True`, the pattern `x+y` matches to `x+2+y`.
    /// allow_new_wildcards_on_rhs: bool, optional
    ///     If set to `True`, allow wildcards that do not appear in the pattern on the right-hand side.
    /// rhs_cache_size: int, optional
    ///     Cache the first `rhs_cache_size` substituted patterns. If set to `None`, an internally determined cache size is used.
    ///     **Warning**: caching should be disabled (`rhs_cache_size=0`) if the right-hand side contains side effects, such as updating a global variable.
    /// once: bool, optional
    ///     If set to `True`, only the first match will be replaced, instead of all non-overlapping matches.
    /// bottom_up: bool, optional
    ///     Replace deepest nested matches first instead of replacing the outermost matches first.
    ///     For example, replacing `f(x_)` with `x_^2` in `f(f(x))` would yield `f(x)^2` with the default settings and `f(x^2)` with bottom-up replacement.
    /// nested: bool, optional
    ///     Replace nested matches, starting from the deepest first and acting on the result of that replacement.
    ///     For example, replacing `f(x_)` with `x_^2` in `f(f(x))` would yield `f(x)^2` with the default settings and `f(x^2)^2` with nested replacement.
    #[pyo3(signature = (lhs, rhs, cond = None, non_greedy_wildcards = None, min_level=0, max_level=None, level_is_tree_depth = false, partial=true, allow_new_wildcards_on_rhs = false, rhs_cache_size = None, once = false, bottom_up = false, nested = false))]
    pub fn replace(
        &self,
        lhs: ConvertibleToExpression,
        rhs: ConvertibleToReplaceWith,
        cond: Option<ConvertibleToPatternRestriction>,
        non_greedy_wildcards: Option<Vec<PythonExpression>>,
        min_level: usize,
        max_level: Option<usize>,
        level_is_tree_depth: bool,
        partial: bool,
        allow_new_wildcards_on_rhs: bool,
        rhs_cache_size: Option<usize>,
        once: bool,
        bottom_up: bool,
        nested: bool,
    ) -> PyResult<PythonTransformer> {
        let mut settings = MatchSettings::cached();

        if let Some(ngw) = non_greedy_wildcards {
            settings.non_greedy_wildcards = ngw
                .iter()
                .map(|x| match x.expr.as_view() {
                    AtomView::Var(v) => {
                        let name = v.get_symbol();
                        if v.get_wildcard_level() == 0 {
                            return Err(exceptions::PyTypeError::new_err(
                                "Only wildcards can be restricted.",
                            ));
                        }
                        Ok(name)
                    }
                    _ => Err(exceptions::PyTypeError::new_err(
                        "Only wildcards can be restricted.",
                    )),
                })
                .collect::<Result<_, _>>()?;
        }

        settings.level_range = (min_level, max_level);
        settings.partial = partial;
        settings.level_is_tree_depth = level_is_tree_depth;
        settings.allow_new_wildcards_on_rhs = allow_new_wildcards_on_rhs;

        if let Some(rhs_cache_size) = rhs_cache_size {
            settings.rhs_cache_size = rhs_cache_size;
        }

        let lhs = lhs.to_expression().expr.to_pattern();
        let rhs = rhs.to_replace_with()?;

        if !allow_new_wildcards_on_rhs {
            if let ReplaceWith::Pattern(p) = &rhs
                && let Some(w) = lhs.find_new_wildcard(p.borrow())
            {
                return Err(exceptions::PyTypeError::new_err(format!(
                    "Wildcard {} does not appear in pattern",
                    w.get_name()
                )));
            }
        }

        self.append_transformer(Transformer::ReplaceAll(
            lhs,
            rhs,
            cond.map(|r| r.0).unwrap_or_default(),
            settings,
            ReplaceSettings {
                once,
                bottom_up,
                nested,
            },
        ))
    }

    /// Create a transformer that replaces all atoms matching the patterns. See `replace` for more information.
    ///
    /// Examples
    /// --------
    ///
    /// >>> x, y, f = S('x', 'y', 'f')
    /// >>> t = T().replace_multiple([Replacement(x, y), Replacement(y, x)])
    /// >>> r = t(f(x,y))
    /// >>> print(r)
    ///
    /// Parameters
    /// ----------
    /// replacements: Sequence[Replacement]
    ///     The replacements to apply.
    /// once: bool
    ///     Whether only the first matching replacement should be applied.
    /// bottom_up: bool
    ///     Whether the transformation should traverse the expression from leaves to root.
    /// nested: bool
    ///     Whether matches created by replacements may be matched again inside the same pass.
    #[pyo3(signature = (replacements, once = false, bottom_up = false, nested = false))]
    pub fn replace_multiple(
        &self,
        replacements: Vec<PythonReplacement>,
        once: bool,
        bottom_up: bool,
        nested: bool,
    ) -> PyResult<PythonTransformer> {
        self.append_transformer(Transformer::ReplaceAllMultiple(
            replacements.into_iter().map(|r| r.replacement).collect(),
            ReplaceSettings {
                once,
                bottom_up,
                nested,
            },
        ))
    }

    /// Create a transformer that prints the expression.
    ///
    /// Examples
    /// --------
    /// >>> T().print(terms_on_new_line = True)
    ///
    /// Parameters
    /// ----------
    /// mode: PrintMode
    ///     The mode that controls how the input is interpreted or formatted.
    /// max_line_length: int | None
    ///     The preferred maximum line length before wrapping.
    /// indentation: int
    ///     The number of spaces used for wrapped lines.
    /// fill_indented_lines: bool
    ///     Whether wrapped lines should be padded to the configured indentation.
    /// terms_on_new_line: bool
    ///     Whether wrapped output should place terms on separate lines.
    /// color_top_level_sum: bool
    ///     Whether top-level sums should be colorized.
    /// color_builtin_symbols: bool
    ///     Whether built-in symbols should be colorized.
    /// bracket_level_colors: Sequence[int] | None
    ///     The colors assigned to successive nested bracket levels.
    /// print_ring: bool
    ///     Whether the coefficient ring should be included in the printed output.
    /// symmetric_representation_for_finite_field: bool
    ///     Whether finite-field elements should be printed using symmetric representatives.
    /// explicit_rational_polynomial: bool
    ///     Whether rational polynomials should be printed explicitly as numerator and denominator.
    /// number_thousands_separator: str | None
    ///     The separator inserted between groups of digits in printed integers.
    /// multiplication_operator: str
    ///     The string used to print multiplication. LaTeX and Typst use implicit multiplication.
    /// double_star_for_exponentiation: bool
    ///     Whether exponentiation should be printed as `**` instead of `^`.
    /// function_brackets: tuple[str, str]
    ///     The opening and closing brackets used when printing function arguments.
    /// num_exp_as_superscript: bool
    ///     Whether small integer exponents should be printed as superscripts.
    /// show_namespaces: bool
    ///     Whether namespaces should be included in the formatted output.
    /// hide_namespace: str | None
    ///     A namespace prefix to omit from printed symbol names.
    /// include_attributes: bool
    ///     Whether symbol attributes should be included in the printed output.
    /// max_terms: int | None
    ///     The maximum number of terms to print before truncating the output.
    /// custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None
    ///     Custom print data passed through to custom print callbacks.
    #[pyo3(signature =
        (mode = PythonPrintMode::Symbolica,
            max_line_length = Some(80),
            indentation = 4,
            fill_indented_lines = true,
            terms_on_new_line = false,
            color_top_level_sum = true,
            color_builtin_symbols = true,
            bracket_level_colors = Some([
                244, 25, 97, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60,
            ]),
            print_ring = true,
            symmetric_representation_for_finite_field = false,
            explicit_rational_polynomial = false,
            number_thousands_separator = None,
            multiplication_operator = '·',
            double_star_for_exponentiation = false,
            function_brackets = ('(',')'),
            num_exp_as_superscript = true,
            precision = None,
            show_namespaces = false,
            hide_namespace = None,
            include_attributes = false,
            max_terms = None,
            custom_print_mode = None)
        )]
    pub fn print(
        &self,
        mode: PythonPrintMode,
        max_line_length: Option<usize>,
        indentation: usize,
        fill_indented_lines: bool,
        terms_on_new_line: bool,
        color_top_level_sum: bool,
        color_builtin_symbols: bool,
        bracket_level_colors: Option<[u8; 16]>,
        print_ring: bool,
        symmetric_representation_for_finite_field: bool,
        explicit_rational_polynomial: bool,
        number_thousands_separator: Option<char>,
        multiplication_operator: char,
        double_star_for_exponentiation: bool,
        function_brackets: (char, char),
        num_exp_as_superscript: bool,
        precision: Option<usize>,
        show_namespaces: bool,
        hide_namespace: Option<&str>,
        include_attributes: bool,
        max_terms: Option<usize>,
        custom_print_mode: Option<HashMap<String, PythonPrintUserData>>,
    ) -> PyResult<PythonTransformer> {
        self.append_transformer(Transformer::Print(
            display::print_options(
                mode,
                max_line_length,
                indentation,
                fill_indented_lines,
                terms_on_new_line,
                color_top_level_sum,
                color_builtin_symbols,
                bracket_level_colors,
                print_ring,
                symmetric_representation_for_finite_field,
                explicit_rational_polynomial,
                number_thousands_separator,
                multiplication_operator,
                double_star_for_exponentiation,
                function_brackets,
                num_exp_as_superscript,
                precision,
                show_namespaces,
                hide_namespace,
                include_attributes,
                max_terms,
                custom_print_mode,
            )
            .color_mode(ColorMode::Auto),
        ))
    }

    /// Print statistics of a transformer, tagging it with `tag`.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x_ = S('x_')
    /// >>> f = S('f')
    /// >>> t = T().stats('replace', T().replace(f(x_), 1)).execute()
    /// >>> t(eE('f(5)'))
    ///
    /// yields
    /// ```
    /// Stats for replace:
    ///     In  │ 1 │  10.00 B │
    ///     Out │ 1 │   3.00 B │ ⧗ 40.15µs
    /// ```
    ///
    /// Parameters
    /// ----------
    /// tag: str
    ///     The tag to test or require.
    /// transformer: Transformer
    ///     The transformer whose statistics should be recorded.
    /// color_medium_change_threshold: float | None
    ///     The percentage change threshold that should be highlighted as a medium change.
    /// color_large_change_threshold: float | None
    ///     The percentage change threshold that should be highlighted as a large change.
    #[pyo3(signature =
        (tag,
            transformer,
            color_medium_change_threshold = Some(10.),
            color_large_change_threshold = Some(100.))
        )]
    pub fn stats(
        &self,
        tag: String,
        transformer: PythonTransformer,
        color_medium_change_threshold: Option<f64>,
        color_large_change_threshold: Option<f64>,
    ) -> PyResult<PythonTransformer> {
        self.append_transformer(Transformer::Stats(
            StatsOptions {
                tag,
                color_medium_change_threshold,
                color_large_change_threshold,
            },
            transformer.chain,
        ))
    }
}

/// A Symbolica expression.
///
/// Supports standard arithmetic operations, such
/// as addition and multiplication.
///
/// Examples
/// --------
/// >>> x = S('x')
/// >>> e = x**2 + 2 - x + 1 / x**4
/// >>> print(e)
///
/// Attributes
/// ----------
/// E: Expression
///     Euler's number `e`, approximately `2.7182`.
/// PI: Expression
///     The mathematical constant `π`, approximately `3.1415`.
/// EULER_GAMMA: Expression
///     The Euler-Mascheroni constant `γ`, approximately `0.57721`.
/// I: Expression
///     The mathematical constant `i`, where `i^2 = -1`.
/// COEFF: Expression
///     The built-in function that converts a rational polynomial to a coefficient.
/// COS: Expression
///     The built-in cosine function.
/// SIN: Expression
///     The built-in sine function.
/// EXP: Expression
///     The built-in exponential function.
/// LOG: Expression
///     The built-in logarithm function.
/// SQRT: Expression
///     The built-in square root function.
/// ABS: Expression
///    The built-in absolute value function.
/// CONJ: Expression
///     The built-in complex conjugate function.
/// IF: Expression
///    The built-in function for piecewise-defined expressions. `IF(cond, true_expr, false_expr)` evaluates to `true_expr` if `cond` is non-zero and `false_expr` otherwise.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(
    frozen,
    from_py_object,
    name = "Expression",
    subclass,
    module = "symbolica.core"
)]
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct PythonExpression {
    pub expr: Atom,
}

/// Built-in Symbolica symbols.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(frozen, name = "Symbol", module = "symbolica.core")]
pub struct PythonSymbol;

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonSymbol {
    /// Euler's number `e`, approximately `2.7182`.
    #[classattr]
    #[pyo3(name = "E")]
    pub fn e() -> PythonExpression {
        Atom::var(Symbol::E).into()
    }

    /// The mathematical constant `π`, approximately `3.1415`.
    #[classattr]
    #[pyo3(name = "PI")]
    pub fn pi() -> PythonExpression {
        Atom::var(Symbol::PI).into()
    }

    /// The Euler-Mascheroni constant `γ`, approximately `0.57721`.
    #[classattr]
    #[pyo3(name = "EULER_GAMMA")]
    pub fn euler_gamma() -> PythonExpression {
        Atom::from(crate::transcendental::euler_gamma()).into()
    }

    /// The mathematical constant `i`, where `i^2 = -1`.
    #[classattr]
    #[pyo3(name = "I")]
    pub fn i() -> PythonExpression {
        Atom::i().into()
    }

    /// The number that represents infinity: `∞`.
    #[classattr]
    #[pyo3(name = "INFINITY")]
    pub fn inf() -> PythonExpression {
        Atom::num(Coefficient::Infinity(Some(Rational::one().into()))).into()
    }

    /// The number that represents infinity with an unknown complex phase: `⧞`.
    #[classattr]
    #[pyo3(name = "COMPLEX_INFINITY")]
    pub fn cinf() -> PythonExpression {
        Atom::num(Coefficient::Infinity(None)).into()
    }

    /// The number that represents indeterminacy: `¿`.
    #[classattr]
    #[pyo3(name = "INDETERMINATE")]
    pub fn indeterminate() -> PythonExpression {
        Atom::num(Coefficient::Indeterminate).into()
    }

    /// The built-in function that converts a rational polynomial to a coefficient.
    #[classattr]
    #[pyo3(name = "COEFF")]
    pub fn coeff() -> PythonExpression {
        Atom::var(Symbol::COEFF).into()
    }

    /// The built-in cosine function.
    #[classattr]
    #[pyo3(name = "COS")]
    pub fn cos() -> PythonExpression {
        Atom::var(Symbol::COS).into()
    }

    /// The built-in sine function.
    #[classattr]
    #[pyo3(name = "SIN")]
    pub fn sin() -> PythonExpression {
        Atom::var(Symbol::SIN).into()
    }

    /// The built-in exponential function.
    #[classattr]
    #[pyo3(name = "EXP")]
    pub fn exp() -> PythonExpression {
        Atom::var(Symbol::EXP).into()
    }

    /// The built-in logarithm function.
    #[classattr]
    #[pyo3(name = "LOG")]
    pub fn log() -> PythonExpression {
        Atom::var(Symbol::LOG).into()
    }

    /// The built-in square root function.
    #[classattr]
    #[pyo3(name = "SQRT")]
    pub fn sqrt() -> PythonExpression {
        Atom::var(Symbol::SQRT).into()
    }

    /// The built-in absolute value function.
    #[classattr]
    #[pyo3(name = "ABS")]
    pub fn abs() -> PythonExpression {
        Atom::var(Symbol::ABS).into()
    }

    /// The built-in complex conjugate function.
    #[classattr]
    #[pyo3(name = "CONJ")]
    pub fn conj() -> PythonExpression {
        Atom::var(Symbol::CONJ).into()
    }

    /// The built-in if function.
    #[classattr]
    #[pyo3(name = "IF")]
    pub fn if_attr() -> PythonExpression {
        Atom::var(Symbol::IF).into()
    }

    /// The built-in tangent function.
    #[classattr]
    #[pyo3(name = "TAN")]
    pub fn tan() -> PythonExpression {
        Atom::from(crate::transcendental::tan()).into()
    }

    /// The built-in cotangent function.
    #[classattr]
    #[pyo3(name = "COT")]
    pub fn cot() -> PythonExpression {
        Atom::from(crate::transcendental::cot()).into()
    }

    /// The built-in secant function.
    #[classattr]
    #[pyo3(name = "SEC")]
    pub fn sec() -> PythonExpression {
        Atom::from(crate::transcendental::sec()).into()
    }

    /// The built-in cosecant function.
    #[classattr]
    #[pyo3(name = "CSC")]
    pub fn csc() -> PythonExpression {
        Atom::from(crate::transcendental::csc()).into()
    }

    /// The built-in inverse sine function.
    #[classattr]
    #[pyo3(name = "ASIN")]
    pub fn asin() -> PythonExpression {
        Atom::from(crate::transcendental::asin()).into()
    }

    /// The built-in inverse cosine function.
    #[classattr]
    #[pyo3(name = "ACOS")]
    pub fn acos() -> PythonExpression {
        Atom::from(crate::transcendental::acos()).into()
    }

    /// The built-in inverse tangent function.
    #[classattr]
    #[pyo3(name = "ATAN")]
    pub fn atan() -> PythonExpression {
        Atom::from(crate::transcendental::atan()).into()
    }

    /// The built-in inverse cotangent function.
    #[classattr]
    #[pyo3(name = "ACOT")]
    pub fn acot() -> PythonExpression {
        Atom::from(crate::transcendental::acot()).into()
    }

    /// The built-in inverse secant function.
    #[classattr]
    #[pyo3(name = "ASEC")]
    pub fn asec() -> PythonExpression {
        Atom::from(crate::transcendental::asec()).into()
    }

    /// The built-in inverse cosecant function.
    #[classattr]
    #[pyo3(name = "ACSC")]
    pub fn acsc() -> PythonExpression {
        Atom::from(crate::transcendental::acsc()).into()
    }

    /// The built-in hyperbolic sine function.
    #[classattr]
    #[pyo3(name = "SINH")]
    pub fn sinh() -> PythonExpression {
        Atom::from(crate::transcendental::sinh()).into()
    }

    /// The built-in hyperbolic cosine function.
    #[classattr]
    #[pyo3(name = "COSH")]
    pub fn cosh() -> PythonExpression {
        Atom::from(crate::transcendental::cosh()).into()
    }

    /// The built-in hyperbolic tangent function.
    #[classattr]
    #[pyo3(name = "TANH")]
    pub fn tanh() -> PythonExpression {
        Atom::from(crate::transcendental::tanh()).into()
    }

    /// The built-in hyperbolic cotangent function.
    #[classattr]
    #[pyo3(name = "COTH")]
    pub fn coth() -> PythonExpression {
        Atom::from(crate::transcendental::coth()).into()
    }

    /// The built-in hyperbolic secant function.
    #[classattr]
    #[pyo3(name = "SECH")]
    pub fn sech() -> PythonExpression {
        Atom::from(crate::transcendental::sech()).into()
    }

    /// The built-in hyperbolic cosecant function.
    #[classattr]
    #[pyo3(name = "CSCH")]
    pub fn csch() -> PythonExpression {
        Atom::from(crate::transcendental::csch()).into()
    }

    /// The built-in inverse hyperbolic sine function.
    #[classattr]
    #[pyo3(name = "ASINH")]
    pub fn asinh() -> PythonExpression {
        Atom::from(crate::transcendental::asinh()).into()
    }

    /// The built-in inverse hyperbolic cosine function.
    #[classattr]
    #[pyo3(name = "ACOSH")]
    pub fn acosh() -> PythonExpression {
        Atom::from(crate::transcendental::acosh()).into()
    }

    /// The built-in inverse hyperbolic tangent function.
    #[classattr]
    #[pyo3(name = "ATANH")]
    pub fn atanh() -> PythonExpression {
        Atom::from(crate::transcendental::atanh()).into()
    }

    /// The built-in inverse hyperbolic cotangent function.
    #[classattr]
    #[pyo3(name = "ACOTH")]
    pub fn acoth() -> PythonExpression {
        Atom::from(crate::transcendental::acoth()).into()
    }

    /// The built-in inverse hyperbolic secant function.
    #[classattr]
    #[pyo3(name = "ASECH")]
    pub fn asech() -> PythonExpression {
        Atom::from(crate::transcendental::asech()).into()
    }

    /// The built-in inverse hyperbolic cosecant function.
    #[classattr]
    #[pyo3(name = "ACSCH")]
    pub fn acsch() -> PythonExpression {
        Atom::from(crate::transcendental::acsch()).into()
    }

    /// The built-in Riemann zeta function.
    #[classattr]
    #[pyo3(name = "ZETA")]
    pub fn zeta() -> PythonExpression {
        Atom::from(crate::transcendental::zeta()).into()
    }

    /// The built-in gamma function.
    #[classattr]
    #[pyo3(name = "GAMMA")]
    pub fn gamma() -> PythonExpression {
        Atom::from(crate::transcendental::gamma()).into()
    }

    /// The built-in error function.
    #[classattr]
    #[pyo3(name = "ERF")]
    pub fn erf() -> PythonExpression {
        Atom::from(crate::transcendental::erf()).into()
    }

    /// The built-in polygamma function.
    #[classattr]
    #[pyo3(name = "POLYGAMMA")]
    pub fn polygamma() -> PythonExpression {
        Atom::from(crate::transcendental::polygamma()).into()
    }

    /// The built-in polylogarithm function.
    #[classattr]
    #[pyo3(name = "POLYLOG")]
    pub fn polylog() -> PythonExpression {
        Atom::from(crate::transcendental::polylog()).into()
    }

    /// The built-in cylindrical Bessel function of the first kind.
    #[classattr]
    #[pyo3(name = "BESSEL_J")]
    pub fn bessel_j() -> PythonExpression {
        Atom::from(crate::transcendental::bessel_j()).into()
    }

    /// The built-in cylindrical Bessel function of the second kind.
    #[classattr]
    #[pyo3(name = "BESSEL_Y")]
    pub fn bessel_y() -> PythonExpression {
        Atom::from(crate::transcendental::bessel_y()).into()
    }

    /// The built-in modified Bessel function of the first kind.
    #[classattr]
    #[pyo3(name = "BESSEL_I")]
    pub fn bessel_i() -> PythonExpression {
        Atom::from(crate::transcendental::bessel_i()).into()
    }

    /// The built-in modified Bessel function of the second kind.
    #[classattr]
    #[pyo3(name = "BESSEL_K")]
    pub fn bessel_k() -> PythonExpression {
        Atom::from(crate::transcendental::bessel_k()).into()
    }

    /// The built-in algebraic root function.
    #[classattr]
    #[pyo3(name = "ROOT")]
    pub fn root() -> PythonExpression {
        Atom::from(crate::transcendental::root()).into()
    }

    /// The built-in alternative-pattern function.
    #[classattr]
    #[pyo3(name = "ALT")]
    pub fn alt() -> PythonExpression {
        Atom::var(Symbol::ALT).into()
    }

    /// Returns the variable with the given name, if it exists.
    #[classmethod]
    pub fn get(
        _cls: &Bound<'_, PyType>,
        name: &str,
        py: Python<'_>,
    ) -> PyResult<Option<PythonExpression>> {
        let namespace = DefaultNamespace {
            namespace: get_namespace(py)?.into(),
            data: "",
            file: "".into(),
            line: 0,
        };

        let name = namespace.attach_namespace(name);
        Ok(Symbol::get_symbol(name).map(|s| Atom::var(s).into()))
    }
}

pub struct PythonEvaluationValue(PythonMultiPrecisionComplex);

impl PythonEvaluationValue {
    fn to_complex_f64(&self) -> Complex<f64> {
        Complex::new(self.0.0.re.to_f64(), self.0.0.im.to_f64())
    }
    fn to_complex_float(&self, prec: u32) -> Complex<Float> {
        let mut value = self.0.0.clone();
        value.re.set_prec(prec);
        value.im.set_prec(prec);
        value
    }
}
impl<'py> FromPyObject<'_, 'py> for PythonEvaluationValue {
    type Error = PyErr;
    fn extract(ob: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        ob.extract::<PythonMultiPrecisionComplex>().map(Self)
    }
}
#[cfg(feature = "python_stubgen")]
impl PyStubType for PythonEvaluationValue {
    fn type_output() -> TypeInfo {
        PythonMultiPrecisionComplex::type_input()
    }
}

impl From<Atom> for PythonExpression {
    fn from(expr: Atom) -> Self {
        PythonExpression { expr }
    }
}

impl Deref for PythonExpression {
    type Target = Atom;

    fn deref(&self) -> &Self::Target {
        &self.expr
    }
}

/// A restriction on wildcards.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(from_py_object, name = "PatternRestriction", module = "symbolica.core")]
#[derive(Clone)]
pub struct PythonPatternRestriction {
    pub condition: Condition<PatternRestriction>,
}

impl From<Condition<PatternRestriction>> for PythonPatternRestriction {
    fn from(condition: Condition<PatternRestriction>) -> Self {
        PythonPatternRestriction { condition }
    }
}

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonPatternRestriction {
    /// Create a new pattern restriction that is the logical 'and' operation between two restrictions (i.e., both should hold).
    pub fn __and__(&self, other: Self) -> PythonPatternRestriction {
        (self.condition.clone() & other.condition.clone()).into()
    }

    /// Create a new pattern restriction that is the logical 'or' operation between two restrictions (i.e., one of the two should hold).
    pub fn __or__(&self, other: Self) -> PythonPatternRestriction {
        (self.condition.clone() | other.condition.clone()).into()
    }

    /// Create a new pattern restriction that takes the logical 'not' of the current restriction.
    pub fn __invert__(&self) -> PythonPatternRestriction {
        (!self.condition.clone()).into()
    }

    /// Create a restriction from a callback receiving the currently matched wildcards.
    /// Return `True` to accept, `False` to reject, or `None` when undecidable.
    /// The dictionary may be incomplete: return `None` until the required wildcards
    /// are present. A completed match is accepted only when the restriction is true.
    /// A returned `Condition` is evaluated using the same three-valued contract.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> f, x_, y_, z_ = S('f', 'x_', 'y_', 'z_')
    /// >>> def ordered(m: dict[Expression, Expression]) -> Condition | None:
    /// ...     if not all(w in m for w in (x_, y_, z_)):
    /// ...         return None
    /// ...     return (m[x_] <= m[y_]) & (m[y_] <= m[z_])
    /// >>> e = f(1, 2, 3).replace(f(x_, y_, z_), 1,
    /// ...     PatternRestriction.req_matches(ordered))
    /// >>> assert e == 1
    #[classmethod]
    pub fn req_matches(
        _cls: &Bound<'_, PyType>,
        #[gen_stub(override_type(
            type_repr = "typing.Callable[[dict[Expression, Expression]], bool | None | Condition]"
        ))]
        match_fn: Py<PyAny>,
    ) -> PyResult<PythonPatternRestriction> {
        // Capture behind an `Arc`, so that cloning the restriction does not require
        // the thread to be attached.
        let match_fn = Arc::new(match_fn);
        Ok(PythonPatternRestriction {
            condition: PatternRestriction::MatchStack(Box::new(move |m| {
                let matches: HashMap<PythonExpression, PythonExpression> = m
                    .get_matches()
                    .iter()
                    .map(|(s, t)| (Atom::var(*s).into(), t.to_atom().into()))
                    .collect();

                condition::report_match_callback_result(Python::attach(|py| {
                    let result = match_fn.call1(py, (matches,))?;
                    condition::match_callback_decision(result.bind(py))
                }))
            }))
            .into(),
        })
    }
}

/// A deferred relation or logical combination for Transformers, matching, and solve.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(from_py_object, name = "Condition", module = "symbolica.core")]
#[derive(Clone)]
pub struct PythonCondition {
    pub condition: Condition<Relation>,
}

impl From<Condition<Relation>> for PythonCondition {
    fn from(condition: Condition<Relation>) -> Self {
        PythonCondition { condition }
    }
}

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonCondition {
    /// Return a string representation of the condition.
    pub fn __repr__(&self) -> String {
        format!("{:?}", self.condition)
    }

    /// Return a string representation of the condition.
    pub fn __str__(&self) -> String {
        format!("{}", self.condition)
    }

    /// Render algebraic expressions in the condition using native HTML formatting.
    pub fn _repr_html_(&self) -> String {
        display::with_math(|atom| {
            format_algebraic_condition(&self.condition, &|a| atom(a))
                .unwrap_or_else(|| self.__str__())
        })
    }

    /// Evaluate the condition, returning None when its truth is undecidable.
    /// Unbound Transformers require an input and cannot be evaluated here.
    pub fn eval(&self, py: Python) -> PyResult<Option<bool>> {
        // Held transformers may run Python callbacks on worker threads, which
        // deadlock if this thread keeps the GIL while it waits for them.
        detach(py, || {
            if let Ok(truth) = algebraic_condition_truth(&self.condition) {
                return Ok(truth);
            }

            Ok(
                match self
                    .condition
                    .evaluate(&None)
                    .map_err(exceptions::PyValueError::new_err)?
                {
                    ConditionResult::True => Some(true),
                    ConditionResult::False => Some(false),
                    ConditionResult::Inconclusive => None,
                },
            )
        })
    }

    /// Convert a decidable condition to bool; raise TypeError for unknown truth.
    pub fn __bool__(&self, py: Python) -> PyResult<bool> {
        self.eval(py)?.ok_or_else(|| {
            exceptions::PyTypeError::new_err("The truth of this Condition is undecidable.")
        })
    }

    /// Create a new pattern restriction that is the logical 'and' operation between two restrictions (i.e., both should hold).
    pub fn __and__(&self, other: Self) -> PythonCondition {
        (self.condition.clone() & other.condition.clone()).into()
    }

    /// Create a new pattern restriction that is the logical 'or' operation between two restrictions (i.e., one of the two should hold).
    pub fn __or__(&self, other: Self) -> PythonCondition {
        (self.condition.clone() | other.condition.clone()).into()
    }

    /// Create a new pattern restriction that takes the logical 'not' of the current restriction.
    pub fn __invert__(&self) -> PythonCondition {
        (!self.condition.clone()).into()
    }

    /// Convert the condition to a pattern restriction.
    pub fn to_req(&self) -> PyResult<PythonPatternRestriction> {
        self.condition
            .clone()
            .try_into()
            .map(|e| PythonPatternRestriction { condition: e })
            .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))
    }
}

impl TryFrom<Relation> for PatternRestriction {
    type Error = &'static str;

    fn try_from(value: Relation) -> Result<Self, &'static str> {
        match value {
            Relation::Eq(..)
            | Relation::Ne(..)
            | Relation::Gt(..)
            | Relation::Ge(..)
            | Relation::Lt(..)
            | Relation::Le(..) => condition::matching_relation(value),
            Relation::Contains(atom, atom1) => {
                if let Pattern::Wildcard(name, _) = atom {
                    if name.get_wildcard_level() == 0 {
                        return Err("Only wildcards can be restricted.");
                    }

                    if !matches!(&atom1, &Pattern::Literal(_)) {
                        return Err("Pattern must be literal");
                    }

                    Ok(PatternRestriction::Wildcard((
                        name,
                        WildcardRestriction::Filter(Box::new(move |m| {
                            let val = if let Pattern::Literal(a) = &atom1 {
                                a.as_view()
                            } else {
                                unreachable!()
                            };
                            match m {
                                Match::Single(v) => v.contains(val),
                                Match::Multiple(_, v) => v.iter().any(|x| x.contains(val)),
                                Match::FunctionName(_) => false,
                            }
                        })),
                    )))
                } else {
                    Err("LHS must be wildcard")
                }
            }
            Relation::Matches(atom, pattern, cond, settings) => {
                if let Pattern::Wildcard(name, _) = atom {
                    if name.get_wildcard_level() == 0 {
                        return Err("Only wildcards can be restricted.");
                    }

                    Ok(PatternRestriction::Wildcard((
                        name,
                        WildcardRestriction::Filter(Box::new(move |m| {
                            m.to_atom()
                                .pattern_match(&pattern, Some(&cond), Some(&settings))
                                .next_detailed()
                                .is_some()
                        })),
                    )))
                } else {
                    Err("LHS must be wildcard")
                }
            }
            Relation::IsType(atom, atom_type) => {
                if let Pattern::Wildcard(name, _) = atom {
                    Ok(PatternRestriction::Wildcard((
                        name,
                        WildcardRestriction::IsAtomType(atom_type),
                    )))
                } else {
                    Err("LHS must be wildcard")
                }
            }
        }
    }
}

impl TryFrom<Condition<Relation>> for Condition<PatternRestriction> {
    type Error = &'static str;

    fn try_from(value: Condition<Relation>) -> Result<Self, &'static str> {
        Ok(match value {
            Condition::True => Condition::True,
            Condition::False => Condition::False,
            Condition::Yield(r) => Condition::Yield(r.try_into()?),
            Condition::And(a) => Condition::And(Box::new((a.0.try_into()?, a.1.try_into()?))),
            Condition::Or(a) => Condition::Or(Box::new((a.0.try_into()?, a.1.try_into()?))),
            Condition::Not(a) => Condition::Not(Box::new((*a).try_into()?)),
        })
    }
}

/// An object that can be converted to a pattern restriction.
pub struct ConvertibleToPatternRestriction(Condition<PatternRestriction>);

impl<'py> FromPyObject<'_, 'py> for ConvertibleToPatternRestriction {
    type Error = PyErr;

    fn extract(ob: Borrowed<'_, 'py, pyo3::PyAny>) -> PyResult<Self> {
        if let Ok(a) = ob.extract::<PythonPatternRestriction>() {
            Ok(ConvertibleToPatternRestriction(a.condition))
        } else if let Ok(a) = ob.extract::<PythonCondition>() {
            Ok(ConvertibleToPatternRestriction(
                a.condition
                    .try_into()
                    .map_err(|e: &'static str| exceptions::PyValueError::new_err(e.to_string()))?,
            ))
        } else {
            Err(exceptions::PyTypeError::new_err(
                "Cannot convert to pattern restriction",
            ))
        }
    }
}

#[cfg(feature = "python_stubgen")]
impl_stub_type!(ConvertibleToPatternRestriction = PythonPatternRestriction | PythonCondition);

/// Read concrete operands without admitting pattern predicates into equation solving.
fn algebraic_operands(relation: &Relation) -> Option<(Atom, Atom)> {
    let (a, b) = match relation {
        Relation::Eq(a, b)
        | Relation::Ne(a, b)
        | Relation::Lt(a, b)
        | Relation::Le(a, b)
        | Relation::Gt(a, b)
        | Relation::Ge(a, b) => (a, b),
        _ => return None,
    };
    let a = a.to_atom().ok()?;
    let b = b.to_atom().ok()?;
    if [&a, &b].iter().any(|a| {
        a.get_all_symbols(true)
            .iter()
            .any(|s| s.get_wildcard_level() > 0)
    }) {
        return None;
    }
    Some((a, b))
}

/// Evaluate concrete algebraic comparisons while retaining operand definedness.
fn algebraic_condition_truth(condition: &Condition<Relation>) -> Result<Option<bool>, ()> {
    let and = |a, b| match (a, b) {
        (Some(false), _) | (_, Some(false)) => Some(false),
        (Some(true), Some(true)) => Some(true),
        _ => None,
    };
    Ok(match condition {
        Condition::True => Some(true),
        Condition::False => Some(false),
        Condition::Not(c) => algebraic_condition_truth(c)?.map(|v| !v),
        Condition::And(c) => and(
            algebraic_condition_truth(&c.0)?,
            algebraic_condition_truth(&c.1)?,
        ),
        Condition::Or(c) => match (
            algebraic_condition_truth(&c.0)?,
            algebraic_condition_truth(&c.1)?,
        ) {
            (Some(true), _) | (_, Some(true)) => Some(true),
            (Some(false), Some(false)) => Some(false),
            _ => None,
        },
        Condition::Yield(relation) => {
            let (a, b) = algebraic_operands(relation).ok_or(())?;
            let mut defined = Some(true);
            for denominator in [&a, &b]
                .iter()
                .filter_map(|a| crate::solve::rational_denominator::<u16>(a.as_view()))
            {
                let nonzero = crate::id::exact_numeric_value(denominator.as_view())
                    .map(|v| !v.re.is_zero() || !v.im.is_zero());
                defined = and(defined, nonzero);
            }
            let difference = a - b;
            let truth = if !difference.is_finite() {
                Some(false)
            } else if let Some(value) = crate::id::exact_numeric_value(difference.as_view()) {
                let zero = Rational::from(0);
                match relation {
                    Relation::Eq(..) => Some(value.re == zero && value.im == zero),
                    Relation::Ne(..) => Some(value.re != zero || value.im != zero),
                    _ if value.im != zero => None,
                    Relation::Lt(..) => Some(value.re < zero),
                    Relation::Le(..) => Some(value.re <= zero),
                    Relation::Gt(..) => Some(value.re > zero),
                    Relation::Ge(..) => Some(value.re >= zero),
                    _ => unreachable!(),
                }
            } else {
                None
            };
            and(defined, truth)
        }
    })
}

fn format_algebraic_condition(
    condition: &Condition<Relation>,
    atom: &impl Fn(&Atom) -> String,
) -> Option<String> {
    Some(match condition {
        Condition::True => "True".into(),
        Condition::False => "False".into(),
        Condition::And(c) => format!(
            "({} & {})",
            format_algebraic_condition(&c.0, atom)?,
            format_algebraic_condition(&c.1, atom)?
        ),
        Condition::Or(c) => format!(
            "({} | {})",
            format_algebraic_condition(&c.0, atom)?,
            format_algebraic_condition(&c.1, atom)?
        ),
        Condition::Not(c) => format!("~({})", format_algebraic_condition(c, atom)?),
        Condition::Yield(relation) => {
            let (a, b) = algebraic_operands(relation)?;
            let guards = [&a, &b]
                .iter()
                .filter_map(|a| crate::solve::rational_denominator::<u16>(a.as_view()))
                .collect::<Vec<_>>();
            let op = match relation {
                Relation::Eq(..) => "=",
                Relation::Ne(..) => "!=",
                Relation::Lt(..) => "<",
                Relation::Le(..) => "<=",
                Relation::Gt(..) => ">",
                Relation::Ge(..) => ">=",
                _ => unreachable!(),
            };
            let mut text = format!("{} {op} 0", atom(&(a - b)));
            for guard in guards {
                text.push_str(&format!(" & {} != 0", atom(&guard)));
            }
            text
        }
    })
}

/// Equations and poles retained before comparing their left and right sides.
pub struct ConvertibleToSolveInput {
    equations: Vec<Atom>,
    denominators: Vec<Atom>,
}
impl ConvertibleToSolveInput {
    fn append_condition(&mut self, condition: &Condition<Relation>) -> PyResult<()> {
        match condition {
            Condition::True => {},
            Condition::False => self.equations.push(Atom::num(1)),
            Condition::And(c) => { self.append_condition(&c.0)?; self.append_condition(&c.1)?; },
            Condition::Yield(relation @ Relation::Eq(..)) => {
                let (a,b) = algebraic_operands(relation).ok_or_else(|| exceptions::PyTypeError::new_err("Solve requires concrete equations without wildcards or pattern predicates"))?;
                self.denominators.extend([&a,&b].iter().filter_map(|a| crate::solve::rational_denominator::<u16>(a.as_view())));
                self.equations.push(a-b);
            }
            _ => return Err(solution::solve_error(crate::solve::SolveError::UnsupportedProblem("solve accepts equalities only; inequalities and general Boolean combinations are not supported".into()))),
        }
        Ok(())
    }
}
impl<'py> FromPyObject<'_, 'py> for ConvertibleToSolveInput {
    type Error = PyErr;
    fn extract(ob: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        let mut input = Self {
            equations: Vec::new(),
            denominators: Vec::new(),
        };
        // bool is an integer subtype, but True imposes no equation.
        if ob.is_instance_of::<pyo3::types::PyBool>() {
            if !ob.extract::<bool>()? {
                input.equations.push(Atom::num(1));
            }
        } else if let Ok(c) = ob.extract::<PythonCondition>() {
            input.append_condition(&c.condition)?;
        } else if let Ok(e) = ob.extract::<ConvertibleToExpression>() {
            input.equations.push(e.to_expression().expr);
        } else if let Ok(items) = ob.extract::<Vec<Bound<'py, PyAny>>>() {
            for item in items {
                let item = item.extract::<ConvertibleToSolveInput>()?;
                input.equations.extend(item.equations);
                input.denominators.extend(item.denominators);
            }
        } else {
            return Err(exceptions::PyTypeError::new_err(
                "Expected an equation, expression, bool, or sequence",
            ));
        }
        Ok(input)
    }
}
#[cfg(feature = "python_stubgen")]
struct SolveScalarStub;
#[cfg(feature = "python_stubgen")]
impl_stub_type!(SolveScalarStub = ConvertibleToExpression | PythonCondition | bool);
#[cfg(feature = "python_stubgen")]
impl_stub_type!(ConvertibleToSolveInput = SolveScalarStub | Vec<SolveScalarStub>);

impl<'py> FromPyObject<'_, 'py> for ConvertibleToExpression {
    type Error = PyErr;

    fn extract(ob: Borrowed<'_, 'py, pyo3::PyAny>) -> PyResult<Self> {
        if let Ok(a) = ob.extract::<PythonExpression>() {
            Ok(ConvertibleToExpression(a))
        } else if let Ok(num) = ob.extract::<i64>() {
            Ok(ConvertibleToExpression(Atom::num(num).into()))
        } else if let Ok(num) = ob.cast::<PyInt>() {
            let i = num.extract::<Integer>()?;
            Ok(ConvertibleToExpression(Atom::num(i).into()))
        } else if ob.extract::<PyBackedStr>().is_ok() {
            // disallow direct string conversion
            Err(exceptions::PyTypeError::new_err(
                "Cannot convert to expression",
            ))
        } else if let Ok(f) = ob.extract::<PythonMultiPrecisionFloat>() {
            Ok(ConvertibleToExpression(Atom::num(f.0).into()))
        } else if let Ok(num) = ob.extract::<PythonMultiPrecisionComplex>() {
            Ok(ConvertibleToExpression(Atom::num(num.0).into()))
        } else {
            Err(exceptions::PyTypeError::new_err(
                "Cannot convert to expression",
            ))
        }
    }
}

#[cfg(feature = "python_stubgen")]
impl_stub_type!(
    ConvertibleToExpression =
        PythonExpression | PyInt | PythonMultiPrecisionFloat | PythonMultiPrecisionComplex
);

impl<'py> FromPyObject<'_, 'py> for Symbol {
    type Error = PyErr;

    fn extract(ob: Borrowed<'_, 'py, pyo3::PyAny>) -> PyResult<Self> {
        if let Ok(a) = ob.extract::<PythonExpression>() {
            match a.expr.as_view() {
                AtomView::Var(v) => Ok(v.get_symbol()),
                e => Err(exceptions::PyTypeError::new_err(format!(
                    "Expected variable instead of {e}",
                ))),
            }
        } else {
            Err(exceptions::PyTypeError::new_err("Not a valid variable"))
        }
    }
}

#[cfg(feature = "python_stubgen")]
impl_stub_type!(Symbol = PythonExpression);

impl<'py> FromPyObject<'_, 'py> for PolyVariable {
    type Error = PyErr;

    fn extract(ob: Borrowed<'_, 'py, pyo3::PyAny>) -> PyResult<Self> {
        PythonExpression::extract(ob)?
            .expr
            .try_into()
            .map_err(|_| exceptions::PyTypeError::new_err("Not a valid polynomial variable"))
    }
}

impl<'py> IntoPyObject<'py> for PolyVariable {
    type Target = PythonExpression;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        PythonExpression::from(self.to_atom()).into_pyobject(py)
    }
}

#[cfg(feature = "python_stubgen")]
impl_stub_type!(PolyVariable = PythonExpression);

/// An object that can be converted to an expression.
pub struct ConvertibleToExpression(PythonExpression);

impl ConvertibleToExpression {
    pub fn to_expression(self) -> PythonExpression {
        self.0
    }
}

macro_rules! req_cmp {
    ($self:ident,$num:ident,$cmp_any_atom:ident,$c:ident) => {{
        let num = $num.to_expression();

        if !$cmp_any_atom && !matches!(num.expr.as_view(), AtomView::Num(_)) {
            return Err(exceptions::PyTypeError::new_err(
                "Can only compare to number",
            ));
        };

        match $self.expr.as_view() {
            AtomView::Var(v) => {
                let name = v.get_symbol();
                if v.get_wildcard_level() == 0 {
                    return Err(exceptions::PyTypeError::new_err(
                        "Only wildcards can be restricted.",
                    ));
                }

                Ok(PythonPatternRestriction {
                    condition: (
                        name,
                        WildcardRestriction::Filter(Box::new(move |v: &Match| {
                            let k = num.expr.as_view();

                            if let Match::Single(m) = v {
                                if !$cmp_any_atom {
                                    if let AtomView::Num(_) = m {
                                        return m.cmp(&k).$c();
                                    }
                                } else {
                                    return m.cmp(&k).$c();
                                }
                            }

                            false
                        })),
                    )
                        .into(),
                })
            }
            _ => Err(exceptions::PyTypeError::new_err(
                "Only wildcards can be restricted.",
            )),
        }
    }};
}

macro_rules! req_wc_cmp {
    ($self:ident,$other:ident,$cmp_any_atom:ident,$c:ident) => {{
        let id = match $self.expr.as_view() {
            AtomView::Var(v) => {
                let name = v.get_symbol();
                if v.get_wildcard_level() == 0 {
                    return Err(exceptions::PyTypeError::new_err(
                        "Only wildcards can be restricted.",
                    ));
                }
                name
            }
            _ => {
                return Err(exceptions::PyTypeError::new_err(
                    "Only wildcards can be restricted.",
                ));
            }
        };

        let other_id = match $other.expr.as_view() {
            AtomView::Var(v) => {
                let name = v.get_symbol();
                if v.get_wildcard_level() == 0 {
                    return Err(exceptions::PyTypeError::new_err(
                        "Only wildcards can be restricted.",
                    ));
                }
                name
            }
            _ => {
                return Err(exceptions::PyTypeError::new_err(
                    "Only wildcards can be restricted.",
                ));
            }
        };

        Ok(PythonPatternRestriction {
            condition: (
                id,
                WildcardRestriction::Cmp(
                    other_id,
                    Box::new(move |m1: &Match, m2: &Match| {
                        if let Match::Single(a1) = m1 {
                            if let Match::Single(a2) = m2 {
                                if !$cmp_any_atom {
                                    if let AtomView::Num(_) = a1 {
                                        if let AtomView::Num(_) = a2 {
                                            return a1.cmp(a2).$c();
                                        }
                                    }
                                } else {
                                    return a1.cmp(a2).$c();
                                }
                            }
                        }
                        false
                    }),
                ),
            )
                .into(),
        })
    }};
}

impl PythonExpression {
    /// Convert a real or complex scalar for `Expression.num`, optionally
    /// rounding it to a rational within `relative_error`.
    fn num_from_scalar(
        real: PyResult<PythonMultiPrecisionFloat>,
        complex: impl FnOnce() -> PyResult<PythonMultiPrecisionComplex>,
        relative_error: Option<f64>,
    ) -> PyResult<PythonExpression> {
        if let Ok(f) = real {
            if let Some(relative_error) = relative_error {
                let err = relative_error
                    .try_into()
                    .map_err(|e: &'static str| exceptions::PyValueError::new_err(e.to_string()))?;
                let mut r: Rational = f
                    .0
                    .try_into()
                    .map_err(|e: &'static str| exceptions::PyValueError::new_err(e.to_string()))?;
                r = r.round(&err);
                Ok(Atom::num(r).into())
            } else {
                Ok(Atom::num(f.0).into())
            }
        } else if let Ok(f) = complex() {
            if let Some(relative_error) = relative_error {
                let err = relative_error
                    .try_into()
                    .map_err(|e: &'static str| exceptions::PyValueError::new_err(e.to_string()))?;
                let r = Rational::try_from(f.0.re)
                    .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?
                    .round(&err);
                let i = Rational::try_from(f.0.im)
                    .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?
                    .round(&err);
                Ok(Atom::num(Complex::new(r, i)).into())
            } else {
                Ok(Atom::num(f.0).into())
            }
        } else {
            Err(exceptions::PyValueError::new_err("Not a valid number"))
        }
    }

    fn wrap_latex_body(body: String) -> String {
        if body.contains("\\\\\n") {
            format!("$$\\begin{{gathered}}\n{body}\n\\end{{gathered}}$$")
        } else {
            format!("$${body}$$")
        }
    }

    fn printer_order(value: &str) -> PyResult<PrinterOrder> {
        match value {
            "scoped_first" => Ok(PrinterOrder::ScopedFirst),
            "registered_first" => Ok(PrinterOrder::RegisteredFirst),
            _ => Err(exceptions::PyValueError::new_err(
                "printer_order must be 'scoped_first' or 'registered_first'",
            )),
        }
    }

    pub(super) fn render_text(
        &self,
        py: Python<'_>,
        options: &PrintOptions,
        print: Option<&Py<PyAny>>,
        strict: bool,
    ) -> PyResult<String> {
        if print.is_none() && !strict {
            return Ok(self.expr.display_text(options));
        }
        if print.is_some_and(|f| !f.bind(py).is_callable()) {
            return Err(exceptions::PyTypeError::new_err("print must be callable"));
        }
        self.expr
            .as_view()
            .try_format_with_printer(options, strict, |a, o, s| match print {
                Some(function) => call_print_function(py, function, a, o, s),
                None => Ok(None),
            })
            .map_err(Self::print_error)
    }

    fn print_error(error: crate::printer::PrintError<PyErr>) -> PyErr {
        match error {
            crate::printer::PrintError::Callback(err) => err,
            other => exceptions::PyValueError::new_err(other.to_string()),
        }
    }
}

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonExpression {
    /// Create a new symbol from a `name`. Symbols carry information about their attributes.
    /// The symbol can signal that it is symmetric if it is used as a function
    /// using `is_symmetric=True`, antisymmetric using `is_antisymmetric=True`,
    /// cyclesymmetric using `is_cyclesymmetric=True` and
    /// multilinear using `is_linear=True`. If no attributes
    /// are specified, the attributes are inherited from the symbol if it was already defined,
    /// otherwise all attributes are set to `false`.  A transformer that is executed
    /// after normalization can be defined with `normalization`.
    ///
    /// Once attributes are defined on a symbol, they cannot be redefined later.
    ///
    /// Examples
    /// --------
    /// Define a regular symbol and use it as a variable:
    /// >>> x = S('x')
    /// >>> e = x**2 + 5
    /// >>> print(e)
    /// x**2 + 5
    ///
    /// Define a regular symbol and use it as a function:
    /// >>> f = S('f')
    /// >>> e = f(1,2)
    /// >>> print(e)
    /// f(1,2)
    ///
    /// Define a symmetric function:
    /// >>> f = S('f', is_symmetric=True)
    /// >>> e = f(2,1)
    /// >>> print(e)
    /// f(1,2)
    ///
    /// Define a linear and symmetric function:
    /// >>> p1, p2, p3, p4 = S('p1', 'p2', 'p3', 'p4')
    /// >>> dot = S('dot', is_symmetric=True, is_linear=True)
    /// >>> e = dot(p2+2*p3,p1+3*p2-p3)
    /// dot(p1,p2)+2*dot(p1,p3)+3*dot(p2,p2)-dot(p2,p3)+6*dot(p2,p3)-2*dot(p3,p3)
    ///
    ///
    /// Define a custom normalization function:
    /// >>> e = S('real_log', normalization=Transformer().replace(E("x_(exp(x1_))"), E("x1_")))
    /// >>> E("real_log(exp(x)) + real_log(5)")
    ///
    /// Define a custom series function that returns the principal part and the regular part,
    /// or `None` if a standard construction through the derivative can be used:
    /// >>> def inv_series(args: Sequence[Series]) -> tuple[Expression, Expression] | None:
    /// >>>     return (N(0), args[0].pow(-1).to_expression())
    /// >>>
    /// >>> t = S('t')
    /// >>> inv = S('inv', series=inv_series)

    /// Define a function with a custom evaluation:
    /// >>> cosh = S(
    /// >>>     "my_cosh",
    /// >>>     eval={
    /// >>>         "float": lambda args: math.cosh(args[0]),
    /// >>>         "complex": lambda args: cmath.cosh(args[0]),
    /// >>>         "cpp": "template<typename T> T python_my_cosh(T a) { return std::cosh(a); }",
    /// >>>     },
    /// >>> )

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
    ///
    /// Define a symmetric function:
    /// >>> f = S('f', is_symmetric=True)
    /// >>> e = f(2,1)
    /// >>> print(e)  # f(1,2)
    ///
    ///
    /// Define a linear and symmetric function:
    /// >>> p1, p2, p3, p4 = S('p1', 'p2', 'p3', 'p4')
    /// >>> dot = S('dot', is_symmetric=True, is_linear=True)
    /// >>> e = dot(p2+2*p3,p1+3*p2-p3)
    /// dot(p1,p2)+2*dot(p1,p3)+3*dot(p2,p2)-dot(p2,p3)+6*dot(p2,p3)-2*dot(p3,p3)
    ///
    /// Define a custom normalization function:
    /// >>> e = S('real_log', normalization=T().replace(E("x_(exp(x1_))"), E("x1_")))
    /// >>> E("real_log(exp(x)) + real_log(5)")
    ///
    /// Define a custom print function:
    /// >>> def print_mu(mu: Expression, mode: PrintMode, **kwargs) -> str | None:
    /// >>>     if mode == PrintMode.Latex:
    /// >>>         if mu.get_type() == AtomType.Fn:
    /// >>>             return "\\mu_{" + ",".join(a.format() for a in mu) + "}"
    /// >>>         else:
    /// >>>             return "\\mu"
    /// >>> mu = S("mu", print=print_mu)
    /// >>> expr = E("mu + mu(1,2)")
    /// >>> print(expr.to_latex())
    ///
    /// If the function returns `None`, the default print function is used.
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
    /// tags: Sequence[str] | None
    ///     A list of tags to associate with the symbol.
    /// aliases: Sequence[str] | None
    ///     A list of aliases to associate with the symbol.
    /// normalization : Transformer | Callable[[Expression], Expression] | None
    ///     A transformer or callable that is applied after every normalization. A callable
    ///     receives the normalized function and returns its replacement. The symbol name
    ///     cannot be used in a transformer, as this would define the symbol recursively;
    ///     use a wildcard with the same attributes instead.
    /// print : Print | Callable[..., str | Print | None] | dict[str | PrintMode, str] | None:
    ///     Pass a static `Print` template or a function receiving the variable or call as its first argument.
    ///     Return a string, a `Print` template with pageable children, or `None` for default printing.
    ///     The custom print function takes in keyword arguments that are the same as the arguments of the `format` function.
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
    #[gen_stub(skip)]
    #[pyo3(signature = (*names,is_symmetric=None,is_antisymmetric=None,is_cyclesymmetric=None,is_linear=None,is_flat=None,is_scalar=None,is_real=None,is_integer=None,is_positive=None,tags=None,aliases=None,normalization=None, print=None, derivative=None, series=None, eval=None, data=None))]
    #[classmethod]
    pub fn symbol(
        _cls: &Bound<'_, PyType>,
        py: Python,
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
    ) -> PyResult<Py<PyAny>> {
        if names.is_empty() {
            return Err(exceptions::PyValueError::new_err(
                "At least one name must be provided",
            ));
        }

        let namespace = DefaultNamespace {
            namespace: get_namespace(py)?.into(),
            data: "",
            file: "".into(),
            line: 0,
        };

        if is_symmetric.is_none()
            && is_antisymmetric.is_none()
            && is_cyclesymmetric.is_none()
            && is_linear.is_none()
            && is_flat.is_none()
            && is_scalar.is_none()
            && is_real.is_none()
            && is_integer.is_none()
            && is_positive.is_none()
            && tags.is_none()
            && aliases.is_none()
            && normalization.is_none()
            && print.is_none()
            && derivative.is_none()
            && series.is_none()
            && eval.is_none()
            && data.is_none()
        {
            if names.len() == 1 {
                let name = names.get_item(0).unwrap().extract::<PyBackedStr>()?;

                let id = SymbolBuilder::new(namespace.attach_namespace(&name))
                    .build()
                    .map_err(|e| exceptions::PyTypeError::new_err(e.to_string()))?;
                let r = PythonExpression::from(Atom::var(id));
                return r.into_py_any(py);
            } else {
                let mut result = vec![];
                for a in names {
                    let name = a.extract::<PyBackedStr>()?;
                    let id = SymbolBuilder::new(namespace.attach_namespace(&name))
                        .build()
                        .map_err(|e| exceptions::PyTypeError::new_err(e.to_string()))?;

                    let r = PythonExpression::from(Atom::var(id));
                    result.push(r);
                }

                return result.into_py_any(py);
            }
        }

        let count = (is_symmetric == Some(true)) as u8
            + (is_antisymmetric == Some(true)) as u8
            + (is_cyclesymmetric == Some(true)) as u8;

        if count > 1 {
            Err(exceptions::PyValueError::new_err(
                "Function cannot be both symmetric, antisymmetric or cyclesymmetric",
            ))?;
        }

        let mut opts = vec![];

        if let Some(true) = is_symmetric {
            opts.push(SymbolAttribute::Symmetric);
        }

        if let Some(true) = is_antisymmetric {
            opts.push(SymbolAttribute::Antisymmetric);
        }

        if let Some(true) = is_cyclesymmetric {
            opts.push(SymbolAttribute::Cyclesymmetric);
        }

        if let Some(true) = is_linear {
            opts.push(SymbolAttribute::Linear);
        }

        if let Some(true) = is_flat {
            opts.push(SymbolAttribute::Flat);
        }

        if let Some(true) = is_scalar {
            opts.push(SymbolAttribute::Scalar);
        }

        if let Some(true) = is_real {
            opts.push(SymbolAttribute::Real);
        }

        if let Some(true) = is_integer {
            opts.push(SymbolAttribute::Integer);
        }

        if let Some(true) = is_positive {
            opts.push(SymbolAttribute::Positive);
        }

        let print = print
            .map(|definition| PythonPrintDefinition::from_py(definition.bind(py)))
            .transpose()?;

        if names.len() == 1 {
            let name = names.get_item(0).unwrap().extract::<PyBackedStr>()?;
            let name = namespace.attach_namespace(&name);

            let derivative = derivative
                .map(|function| {
                    let key = python_callable_fingerprint(function.bind(py))?;
                    Ok::<_, PyErr>((function, key))
                })
                .transpose()?;
            let series = series
                .map(|function| {
                    let key = python_callable_fingerprint(function.bind(py))?;
                    Ok::<_, PyErr>((function, key))
                })
                .transpose()?;
            let eval = eval
                .map(|definition| {
                    let key = python_evaluation_fingerprint(definition.bind(py))?;
                    let spec = PythonEvalSpec::from_py(py, definition)?;
                    Ok::<_, PyErr>((spec, key))
                })
                .transpose()?;

            let mut symbol = SymbolBuilder::new(name).with_attributes(opts);

            if let Some(f) = normalization {
                let key = f.fingerprint(py)?;
                let normalization_function = f.into_function();
                symbol = if let Some(key) = key {
                    symbol.with_keyed_normalization_function(normalization_function, key)
                } else {
                    symbol.with_normalization_function(normalization_function)
                };
            }

            if let Some(print) = &print {
                symbol = print.apply_to(py, symbol);
            }

            if let Some((f, key)) = derivative {
                symbol = symbol.with_keyed_derivative_function(
                    move |input: AtomView<'_>, arg: usize, out: &mut Settable<Atom>| {
                        match Python::attach(|py| -> PyResult<PythonExpression> {
                            Ok(
                                f.call1(py, (PythonExpression::from(input.to_owned()), arg))?
                                    .extract::<PythonExpression>(py)?,
                            )
                        }) {
                            Ok(value) => **out = value.expr,
                            Err(err) => {
                                error!("Python custom derivative callback failed: {err}");
                                **out = input.to_owned();
                            }
                        }
                    },
                    key,
                )
            }

            if let Some((f, key)) = series {
                symbol = symbol.with_keyed_series_function(
                    move |args: &[Series<AtomField>]| match Python::attach(
                        |py| -> PyResult<Option<(Atom, Atom)>> {
                            let args = args
                                .iter()
                                .cloned()
                                .map(|series| PythonSeries { series })
                                .collect::<Vec<_>>();
                            let value = f
                                .call1(py, (args,))?
                                .extract::<Option<(PythonExpression, PythonExpression)>>(py)?;
                            Ok(value
                                .map(|(singular, regularized)| (singular.expr, regularized.expr)))
                        },
                    ) {
                        Ok(value) => value,
                        Err(err) => {
                            error!("Python custom series callback failed: {err}");
                            None
                        }
                    },
                    key,
                )
            }

            if let Some((eval, key)) = eval {
                symbol = symbol.with_keyed_evaluation_info(eval.into_evaluation_info(), key);
            }

            if let Some(t) = tags {
                symbol = symbol.with_tags(
                    t.into_iter()
                        .map(|x| {
                            if x.contains("::") {
                                x
                            } else {
                                format!("python::{x}")
                            }
                        })
                        .collect::<Vec<_>>(),
                );
            }

            if let Some(a) = aliases {
                symbol = symbol.with_aliases(a);
            }

            if let Some(t) = data {
                symbol = symbol.with_user_data(t.0);
            }

            let symbol = symbol
                .build()
                .map_err(|e| exceptions::PyTypeError::new_err(e.to_string()))?;

            let r = PythonExpression::from(Atom::var(symbol));
            r.into_py_any(py)
        } else {
            let mut result = vec![];
            for a in names {
                let name = a.extract::<PyBackedStr>()?;
                let name = namespace.attach_namespace(&name);
                let mut symbol = SymbolBuilder::new(name).with_attributes(opts.clone());

                if let Some(print) = &print {
                    symbol = print.apply_to(py, symbol);
                }

                if let Some(f) = &normalization {
                    let key = f.fingerprint(py)?;
                    let normalization_function = f.clone_function(py);
                    symbol = if let Some(key) = key {
                        symbol.with_keyed_normalization_function(normalization_function, key)
                    } else {
                        symbol.with_normalization_function(normalization_function)
                    };
                }

                if let Some(t) = tags.as_ref() {
                    symbol = symbol.with_tags(
                        t.into_iter()
                            .map(|x| {
                                if x.contains("::") {
                                    x.clone()
                                } else {
                                    format!("python::{x}")
                                }
                            })
                            .collect::<Vec<_>>(),
                    );
                }

                let symbol = symbol
                    .build()
                    .map_err(|e| exceptions::PyTypeError::new_err(e.to_string()))?;
                let r = PythonExpression::from(Atom::var(symbol));
                result.push(r);
            }

            result.into_py_any(py)
        }
    }

    /// Create a new Symbolica number from an int, a float, or a string.
    /// A floating point number is kept as a float with the same precision as the input,
    /// but it can also be converted to the smallest rational number given a `relative_error`.
    ///
    /// Examples
    /// --------
    /// >>> e = Expression.num(1) / 2
    /// >>> print(e)  # 1/2
    ///
    /// >>> print(Expression.num(1/3))
    /// >>> print(Expression.num(0.33, 0.1))
    /// >>> print(Expression.num('0.333`3'))
    /// >>> print(Expression.num(Decimal('0.1234')))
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
    #[pyo3(signature = (num, relative_error = None))]
    #[classmethod]
    pub fn num(
        _cls: &Bound<'_, PyType>,
        py: Python,
        #[gen_stub(override_type(
            type_repr = "int | float | complex | str | decimal.Decimal | Float | ComplexFloat",
            imports = ("decimal")
        ))]
        num: Py<PyAny>,
        relative_error: Option<f64>,
    ) -> PyResult<PythonExpression> {
        if let Ok(num) = num.extract::<i64>(py) {
            Ok(Atom::num(num).into())
        } else if let Ok(num) = num.cast_bound::<PyInt>(py) {
            let a = format!("{num}");
            PythonExpression::parse(_cls, py, &a, PythonParseMode::Symbolica, None)
        } else {
            // Only this constructor parses strings; the numeric input adapters reject them.
            let text = match num.cast_bound::<PyString>(py) {
                Ok(text) => Some(text.to_cow()?),
                Err(_) => None,
            };
            let real = match &text {
                Some(text) => PythonMultiPrecisionFloat::parse(text),
                None => num.extract::<PythonMultiPrecisionFloat>(py),
            };
            let complex = || match &text {
                Some(text) => PythonMultiPrecisionComplex::parse(text),
                None => num.extract::<PythonMultiPrecisionComplex>(py),
            };
            Self::num_from_scalar(real, complex, relative_error)
        }
    }

    /// Add all expressions in `terms` at once.
    ///
    /// This is much faster than repeated addition, such as with Python's built-in `sum`
    /// or `+=` in a loop, which copies the growing sum for every term and therefore
    /// scales quadratically with the number of terms.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x = S('x')
    /// >>> e = Expression.sum(x**i for i in range(5))
    /// >>> print(e)
    /// 1+x+x^2+x^3+x^4
    ///
    /// Parameters
    /// ----------
    /// terms: Iterable[Expression | int | float | complex | Float | ComplexFloat | Decimal]
    ///     The terms to add. An empty iterable gives `0`.
    #[classmethod]
    pub fn sum(
        _cls: &Bound<'_, PyType>,
        py: Python,
        #[gen_stub(override_type(
            type_repr = "typing.Iterable[Expression | int | float | complex | Float | ComplexFloat | decimal.Decimal]",
            imports = ("typing", "decimal")
        ))]
        terms: &Bound<'_, PyAny>,
    ) -> PyResult<PythonExpression> {
        let terms = terms
            .try_iter()?
            .map(|t| {
                t?.extract::<ConvertibleToExpression>()
                    .map(|t| t.to_expression().expr)
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(detach(py, || Atom::sum(&terms)).into())
    }

    /// Multiply all expressions in `factors` at once.
    ///
    /// This is much faster than repeated multiplication, such as with `math.prod`
    /// or `*=` in a loop, which renormalizes the growing product for every factor.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x = S('x')
    /// >>> e = Expression.product(x + i for i in range(3))
    /// >>> print(e)
    /// x*(1+x)*(2+x)
    ///
    /// Parameters
    /// ----------
    /// factors: Iterable[Expression | int | float | complex | Float | ComplexFloat | Decimal]
    ///     The factors to multiply. An empty iterable gives `1`.
    #[classmethod]
    pub fn product(
        _cls: &Bound<'_, PyType>,
        py: Python,
        #[gen_stub(override_type(
            type_repr = "typing.Iterable[Expression | int | float | complex | Float | ComplexFloat | decimal.Decimal]",
            imports = ("typing", "decimal")
        ))]
        factors: &Bound<'_, PyAny>,
    ) -> PyResult<PythonExpression> {
        let factors = factors
            .try_iter()?
            .map(|t| {
                t?.extract::<ConvertibleToExpression>()
                    .map(|t| t.to_expression().expr)
            })
            .collect::<PyResult<Vec<_>>>()?;
        Ok(detach(py, || Atom::product(&factors)).into())
    }

    #[doc = reconstruction::number_reconstruct_doc!()]
    #[gen_stub(skip)]
    #[classmethod]
    #[pyo3(signature = (black_box, *, verification_primes = 1, max_primes = None, max_time = None, n_cores = 1, lookahead = "certain", progress = None, replay = None, return_stats = false))]
    #[allow(clippy::too_many_arguments)]
    pub fn reconstruct_number(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        black_box: Bound<'_, PyAny>,
        verification_primes: i64,
        max_primes: Option<i64>,
        max_time: Option<f64>,
        n_cores: i64,
        lookahead: &str,
        progress: Option<Py<PyAny>>,
        replay: Option<Py<PyAny>>,
        return_stats: bool,
    ) -> PyResult<Py<PyAny>> {
        let settings = reconstruction::Settings::number(
            verification_primes,
            max_primes,
            max_time,
            n_cores,
            lookahead,
            progress,
            replay,
        );
        let (number, stats) = reconstruction::reconstruct::<Rational>(
            py,
            &Q,
            &black_box,
            vec![],
            settings,
            |py, number| PythonExpression::from(Atom::num(number)).into_py_any(py),
        )?;
        reconstruction::output(
            py,
            PythonExpression::from(Atom::num(number)),
            &stats,
            return_stats,
        )
    }

    #[doc = reconstruction::number_reconstruct_multiple_doc!()]
    #[gen_stub(skip)]
    #[classmethod]
    #[pyo3(signature = (black_box, *, verification_primes = 1, max_primes = None, max_time = None, n_cores = 1, lookahead = "certain", progress = None, replay = None, return_stats = false))]
    #[allow(clippy::too_many_arguments)]
    pub fn reconstruct_numbers(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        black_box: Bound<'_, PyAny>,
        verification_primes: i64,
        max_primes: Option<i64>,
        max_time: Option<f64>,
        n_cores: i64,
        lookahead: &str,
        progress: Option<Py<PyAny>>,
        replay: Option<Py<PyAny>>,
        return_stats: bool,
    ) -> PyResult<Py<PyAny>> {
        let settings = reconstruction::Settings::number(
            verification_primes,
            max_primes,
            max_time,
            n_cores,
            lookahead,
            progress,
            replay,
        );
        let results = reconstruction::reconstruct_multiple::<Rational>(
            py,
            &Q,
            &black_box,
            vec![],
            settings,
            |py, number| PythonExpression::from(Atom::num(number)).into_py_any(py),
        )?;
        reconstruction::multiple_output(
            py,
            results,
            |number| PythonExpression::from(Atom::num(number)),
            return_stats,
        )
    }

    /// Euler's number `e`, approximately `2.7182`.
    #[classattr]
    #[pyo3(name = "E")]
    pub fn e() -> PythonExpression {
        Atom::var(Symbol::E).into()
    }

    /// The mathematical constant `π`, approximately `3.1415`.
    #[classattr]
    #[pyo3(name = "PI")]
    pub fn pi() -> PythonExpression {
        Atom::var(Symbol::PI).into()
    }

    /// The Euler-Mascheroni constant `γ`, approximately `0.57721`.
    #[classattr]
    #[pyo3(name = "EULER_GAMMA")]
    pub fn euler_gamma() -> PythonExpression {
        Atom::from(crate::transcendental::euler_gamma()).into()
    }

    /// The mathematical constant `i`, where
    /// `i^2 = -1`.
    #[classattr]
    #[pyo3(name = "I")]
    pub fn i() -> PythonExpression {
        Atom::i().into()
    }

    /// The number that represents infinity: `∞`.
    #[classattr]
    #[pyo3(name = "INFINITY")]
    pub fn inf() -> PythonExpression {
        Atom::num(Coefficient::Infinity(Some(Rational::one().into()))).into()
    }

    /// The number that represents infinity with an unknown complex phase: `⧞`.
    #[classattr]
    #[pyo3(name = "COMPLEX_INFINITY")]
    pub fn cinf() -> PythonExpression {
        Atom::num(Coefficient::Infinity(None)).into()
    }

    /// The number that represents indeterminacy: `¿`.
    #[classattr]
    #[pyo3(name = "INDETERMINATE")]
    pub fn indeterminate() -> PythonExpression {
        Atom::num(Coefficient::Indeterminate).into()
    }

    /// The built-in function that converts a rational polynomial to a coefficient.
    #[classattr]
    #[pyo3(name = "COEFF")]
    pub fn coeff() -> PythonExpression {
        Atom::var(Symbol::COEFF).into()
    }

    /// The built-in cosine function.
    #[classattr]
    #[pyo3(name = "COS")]
    pub fn cos_attr() -> PythonExpression {
        Atom::var(Symbol::COS).into()
    }

    /// The built-in sine function.
    #[classattr]
    #[pyo3(name = "SIN")]
    pub fn sin_attr() -> PythonExpression {
        Atom::var(Symbol::SIN).into()
    }

    /// The built-in tangent function.
    #[classattr]
    #[pyo3(name = "TAN")]
    pub fn tan_attr() -> PythonExpression {
        Atom::from(crate::transcendental::tan()).into()
    }

    /// The built-in cotangent function.
    #[classattr]
    #[pyo3(name = "COT")]
    pub fn cot_attr() -> PythonExpression {
        Atom::from(crate::transcendental::cot()).into()
    }

    /// The built-in secant function.
    #[classattr]
    #[pyo3(name = "SEC")]
    pub fn sec_attr() -> PythonExpression {
        Atom::from(crate::transcendental::sec()).into()
    }

    /// The built-in cosecant function.
    #[classattr]
    #[pyo3(name = "CSC")]
    pub fn csc_attr() -> PythonExpression {
        Atom::from(crate::transcendental::csc()).into()
    }

    /// The built-in inverse sine function.
    #[classattr]
    #[pyo3(name = "ASIN")]
    pub fn asin_attr() -> PythonExpression {
        Atom::from(crate::transcendental::asin()).into()
    }

    /// The built-in inverse cosine function.
    #[classattr]
    #[pyo3(name = "ACOS")]
    pub fn acos_attr() -> PythonExpression {
        Atom::from(crate::transcendental::acos()).into()
    }

    /// The built-in inverse tangent function.
    #[classattr]
    #[pyo3(name = "ATAN")]
    pub fn atan_attr() -> PythonExpression {
        Atom::from(crate::transcendental::atan()).into()
    }

    /// The built-in inverse cotangent function.
    #[classattr]
    #[pyo3(name = "ACOT")]
    pub fn acot_attr() -> PythonExpression {
        Atom::from(crate::transcendental::acot()).into()
    }

    /// The built-in inverse secant function.
    #[classattr]
    #[pyo3(name = "ASEC")]
    pub fn asec_attr() -> PythonExpression {
        Atom::from(crate::transcendental::asec()).into()
    }

    /// The built-in inverse cosecant function.
    #[classattr]
    #[pyo3(name = "ACSC")]
    pub fn acsc_attr() -> PythonExpression {
        Atom::from(crate::transcendental::acsc()).into()
    }

    /// The built-in hyperbolic sine function.
    #[classattr]
    #[pyo3(name = "SINH")]
    pub fn sinh_attr() -> PythonExpression {
        Atom::from(crate::transcendental::sinh()).into()
    }

    /// The built-in hyperbolic cosine function.
    #[classattr]
    #[pyo3(name = "COSH")]
    pub fn cosh_attr() -> PythonExpression {
        Atom::from(crate::transcendental::cosh()).into()
    }

    /// The built-in hyperbolic tangent function.
    #[classattr]
    #[pyo3(name = "TANH")]
    pub fn tanh_attr() -> PythonExpression {
        Atom::from(crate::transcendental::tanh()).into()
    }

    /// The built-in hyperbolic cotangent function.
    #[classattr]
    #[pyo3(name = "COTH")]
    pub fn coth_attr() -> PythonExpression {
        Atom::from(crate::transcendental::coth()).into()
    }

    /// The built-in hyperbolic secant function.
    #[classattr]
    #[pyo3(name = "SECH")]
    pub fn sech_attr() -> PythonExpression {
        Atom::from(crate::transcendental::sech()).into()
    }

    /// The built-in hyperbolic cosecant function.
    #[classattr]
    #[pyo3(name = "CSCH")]
    pub fn csch_attr() -> PythonExpression {
        Atom::from(crate::transcendental::csch()).into()
    }

    /// The built-in inverse hyperbolic sine function.
    #[classattr]
    #[pyo3(name = "ASINH")]
    pub fn asinh_attr() -> PythonExpression {
        Atom::from(crate::transcendental::asinh()).into()
    }

    /// The built-in inverse hyperbolic cosine function.
    #[classattr]
    #[pyo3(name = "ACOSH")]
    pub fn acosh_attr() -> PythonExpression {
        Atom::from(crate::transcendental::acosh()).into()
    }

    /// The built-in inverse hyperbolic tangent function.
    #[classattr]
    #[pyo3(name = "ATANH")]
    pub fn atanh_attr() -> PythonExpression {
        Atom::from(crate::transcendental::atanh()).into()
    }

    /// The built-in inverse hyperbolic cotangent function.
    #[classattr]
    #[pyo3(name = "ACOTH")]
    pub fn acoth_attr() -> PythonExpression {
        Atom::from(crate::transcendental::acoth()).into()
    }

    /// The built-in inverse hyperbolic secant function.
    #[classattr]
    #[pyo3(name = "ASECH")]
    pub fn asech_attr() -> PythonExpression {
        Atom::from(crate::transcendental::asech()).into()
    }

    /// The built-in inverse hyperbolic cosecant function.
    #[classattr]
    #[pyo3(name = "ACSCH")]
    pub fn acsch_attr() -> PythonExpression {
        Atom::from(crate::transcendental::acsch()).into()
    }

    /// The built-in exponential function.
    #[classattr]
    #[pyo3(name = "EXP")]
    pub fn exp_attr() -> PythonExpression {
        Atom::var(Symbol::EXP).into()
    }

    /// The built-in logarithm function.
    #[classattr]
    #[pyo3(name = "LOG")]
    pub fn log_attr() -> PythonExpression {
        Atom::var(Symbol::LOG).into()
    }

    /// The built-in square root function.
    #[classattr]
    #[pyo3(name = "SQRT")]
    pub fn sqrt_attr() -> PythonExpression {
        Atom::var(Symbol::SQRT).into()
    }

    /// The built-in absolute value function.
    #[classattr]
    #[pyo3(name = "ABS")]
    pub fn abs_attr() -> PythonExpression {
        Atom::var(Symbol::ABS).into()
    }

    /// The built-in Riemann zeta function.
    #[classattr]
    #[pyo3(name = "ZETA")]
    pub fn zeta_attr() -> PythonExpression {
        Atom::from(crate::transcendental::zeta()).into()
    }

    /// The built-in gamma function.
    #[classattr]
    #[pyo3(name = "GAMMA")]
    pub fn gamma_attr() -> PythonExpression {
        Atom::from(crate::transcendental::gamma()).into()
    }

    /// The built-in error function.
    #[classattr]
    #[pyo3(name = "ERF")]
    pub fn erf_attr() -> PythonExpression {
        Atom::from(crate::transcendental::erf()).into()
    }

    /// The built-in polygamma function.
    #[classattr]
    #[pyo3(name = "POLYGAMMA")]
    pub fn polygamma_attr() -> PythonExpression {
        Atom::from(crate::transcendental::polygamma()).into()
    }

    /// The built-in polylogarithm function.
    #[classattr]
    #[pyo3(name = "POLYLOG")]
    pub fn polylog_attr() -> PythonExpression {
        Atom::from(crate::transcendental::polylog()).into()
    }

    /// The built-in cylindrical Bessel function of the first kind.
    #[classattr]
    #[pyo3(name = "BESSEL_J")]
    pub fn bessel_j_attr() -> PythonExpression {
        Atom::from(crate::transcendental::bessel_j()).into()
    }

    /// The built-in cylindrical Bessel function of the second kind.
    #[classattr]
    #[pyo3(name = "BESSEL_Y")]
    pub fn bessel_y_attr() -> PythonExpression {
        Atom::from(crate::transcendental::bessel_y()).into()
    }

    /// The built-in modified Bessel function of the first kind.
    #[classattr]
    #[pyo3(name = "BESSEL_I")]
    pub fn bessel_i_attr() -> PythonExpression {
        Atom::from(crate::transcendental::bessel_i()).into()
    }

    /// The built-in modified Bessel function of the second kind.
    #[classattr]
    #[pyo3(name = "BESSEL_K")]
    pub fn bessel_k_attr() -> PythonExpression {
        Atom::from(crate::transcendental::bessel_k()).into()
    }

    /// The built-in algebraic root function.
    #[classattr]
    #[pyo3(name = "ROOT")]
    pub fn root_attr() -> PythonExpression {
        Atom::from(crate::transcendental::root()).into()
    }

    /// The built-in complex conjugate function.
    #[classattr]
    #[pyo3(name = "CONJ")]
    pub fn conj_attr() -> PythonExpression {
        Atom::var(Symbol::CONJ).into()
    }

    /// The built-in if function.
    #[classattr]
    #[pyo3(name = "IF")]
    pub fn if_attr() -> PythonExpression {
        Atom::var(Symbol::IF).into()
    }

    /// The built-in alternative-pattern function.
    #[classattr]
    #[pyo3(name = "ALT")]
    pub fn alt_attr() -> PythonExpression {
        Atom::var(Symbol::ALT).into()
    }

    /// Return all defined symbol names (function names and variables).
    #[classmethod]
    pub fn get_all_symbol_names(_cls: &Bound<'_, PyType>) -> PyResult<Vec<String>> {
        Ok(State::symbol_iter().map(|(_, x)| x.to_string()).collect())
    }

    /// Parse a Symbolica expression from a string.
    ///
    /// Parameters
    /// ----------
    /// input: str
    ///     An input string. UTF-8 characters are allowed.
    /// mode: ParseMode
    ///     The parsing mode to use. Use `ParseMode.Mathematica` to parse Mathematica expressions.
    /// default_namespace: str
    ///     The default namespace to use when parsing symbols.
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
    /// Raises
    /// ------
    /// ValueError
    ///     If the input is not a valid expression.
    #[pyo3(signature = (input, mode = PythonParseMode::Symbolica, default_namespace = None))]
    #[classmethod]
    pub fn parse(
        _cls: &Bound<'_, PyType>,
        py: Python,
        input: &str,
        mode: PythonParseMode,
        default_namespace: Option<String>,
    ) -> PyResult<PythonExpression> {
        let namespace = if let Some(ns) = default_namespace {
            intern_string(&ns)
        } else {
            get_namespace(py)?
        };

        let e = try_parse!(
            input,
            settings = ParseSettings {
                mode: mode.into(),
                ..ParseSettings::default()
            },
            default_namespace = namespace
        )
        .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(e.into())
    }

    /// Create a new expression that represents 0.
    #[new]
    pub fn __new__() -> PythonExpression {
        Atom::new().into()
    }

    /// Get a serialized version of the expression and its required state.
    pub fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        self.save(py, None, 9)?
            .cast_into::<PyBytes>()
            .map_err(Into::into)
    }

    /// Pickle the expression and its required state. Unpickling merges the state
    /// into the current session and raises ValueError on a symbol conflict.
    /// Older pickles without state are not supported.
    ///
    /// Pickling requires the module exposing Expression to be importable.
    pub fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Py<PyAny>, (Py<PyBytes>,))> {
        let reconstruct = py.get_type::<Self>().getattr("load")?.unbind();
        let state = self.__getstate__(py)?.unbind();

        Ok((reconstruct, (state,)))
    }

    /// Copy the expression.
    pub fn __copy__(&self) -> PythonExpression {
        self.expr.clone().into()
    }

    /// Copy the expression (equivalent to `__copy__`).
    ///
    /// Parameters
    /// ----------
    /// memo : dict
    ///     Memo dictionary supplied by copy.deepcopy.
    pub fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> PythonExpression {
        self.expr.clone().into()
    }

    /// Convert the expression into a portable string.
    pub fn __repr__(&self) -> PyResult<String> {
        Ok(self.expr.display_text(&PLAIN_PRINT_OPTIONS))
    }

    /// Convert the expression into a human-readable string.
    pub fn __str__(&self) -> PyResult<String> {
        Ok(self.expr.display_text(&PrintOptions {
            max_terms: Some(100),
            num_exp_as_superscript: *crate::printer::TERMINAL_OUTPUT,
            num_sub_as_subscript: *crate::printer::TERMINAL_OUTPUT,
            ..(*DEFAULT_PRINT_OPTIONS).clone()
        }))
    }

    /// Convert the expression into a bounded native MathML representation.
    pub fn _repr_html_(&self) -> PyResult<String> {
        Ok(display::preview(
            &self.expr.as_view().display_page(
                &display::default_options(),
                &crate::printer::mathml::MathMlPageOptions::new(),
            ),
            None,
        ))
    }

    /// Prefer native MathML, with live zoom and pagination.
    #[pyo3(signature = (include=None, exclude=None))]
    pub fn _repr_mimebundle_(
        slf: Py<Self>,
        py: Python<'_>,
        include: Option<Vec<String>>,
        exclude: Option<Vec<String>>,
    ) -> PyResult<Py<PyAny>> {
        display::formatted_preview(py, slf, display::default_options())?
            ._repr_mimebundle_(py, include, exclude)
    }

    /// Deprecated and undocumented: use `formatted(...).mathml_viewer()`, which
    /// also accepts print options and `font_size`. Kept for compatibility.
    #[pyo3(signature = (page_size=None))]
    #[gen_stub(override_return_type(type_repr = "MathMLViewer"))]
    pub fn mathml_viewer(
        slf: Py<Self>,
        py: Python<'_>,
        page_size: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        display::viewer(
            py,
            slf,
            display::default_options(),
            page_size,
            None,
            None,
            false,
        )
    }

    /// Return native MathML or a live pager in marimo notebooks.
    pub fn _display_(slf: Py<Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        display::formatted_preview(py, slf, display::default_options())?._display_(py)
    }

    /// Convert the expression into a LaTeX representation.
    pub fn _repr_latex_(&self) -> PyResult<String> {
        if self
            .expr
            .as_view()
            .display_page(
                &display::default_options(),
                &crate::printer::mathml::MathMlPageOptions::new(),
            )
            .is_partial()
        {
            return Ok(r"$$\text{Large expression: use the MathML viewer}$$".to_owned());
        }
        Python::attach(|py| self.to_latex(py, Some(80), None, false, "scoped_first"))
    }

    /// Convert the expression into a pretty string representation.
    pub fn _repr_pretty_(&self, pretty: &Bound<'_, PyAny>, cycle: bool) -> PyResult<()> {
        let text = if cycle {
            "...".to_string()
        } else {
            self.expr.display_text(
                &PrintOptions::new()
                    .max_line_length(Some(80))
                    .multiplication_operator('·')
                    .num_exp_as_superscript(true)
                    .num_sub_as_subscript(true)
                    .max_terms(Some(100)),
            )
        };

        pretty.call_method1("text", (text,))?;
        Ok(())
    }

    /// Convert the expression into a canonical string that
    /// is independent on the order of the variables and other
    /// implementation details.
    pub fn to_canonical_string(&self) -> PyResult<String> {
        Ok(self.expr.to_canonical_string())
    }

    pub fn __contains__(&self, expr: &PythonExpression) -> bool {
        self.expr.contains(&expr.expr)
    }

    /// Get the number of bytes that this expression takes up in memory.
    pub fn get_byte_size(&self) -> usize {
        self.expr.as_view().get_byte_size()
    }

    /// Convert the expression into a human-readable string, with tunable settings.
    /// Use `formatted` instead if you need rich output for interactive notebooks.
    ///
    /// Examples
    /// --------
    /// >>> a = E('128378127123 z^(2/3)*w^2/x/y + y^4 + z^34 + x^(x+2)+3/5+f(x,x^2)')
    /// >>> print(a.format(number_thousands_separator='_', multiplication_operator=' '))
    ///
    /// Yields `z³⁴+x^(x+2)+y⁴+f(x,x²)+128_378_127_123 z^(2/3) w² x⁻¹ y⁻¹+3/5`.
    ///
    /// >>> print(E('x^2 + f(x)').format(PrintMode.Sympy))
    ///
    /// yields `x**2+f(x)`
    ///
    /// >>> print(E('x^2 + f(x)').format(PrintMode.Mathematica))
    ///
    /// yields `x^2 + f[x]`
    ///
    /// `mode=PrintMode.MathML` returns a bounded MathML fragment for embedding
    /// inside `<math>`. Use `formatted(mode=PrintMode.MathML)` for notebook display.
    ///
    /// Parameters
    /// ----------
    /// max_terms: int | None
    ///     The maximum number of terms to print before truncating the output.
    /// mode: PrintMode
    ///     The mode that controls how the input is interpreted or formatted.
    /// max_line_length: int | None
    ///     The preferred maximum line length before wrapping.
    /// indentation: int
    ///     The number of spaces used for wrapped lines.
    /// fill_indented_lines: bool
    ///     Whether wrapped lines should be padded to the configured indentation.
    /// terms_on_new_line: bool
    ///     Whether wrapped output should place terms on separate lines.
    /// color_top_level_sum: bool
    ///     Whether top-level sums should be colorized.
    /// color_builtin_symbols: bool
    ///     Whether built-in symbols should be colorized.
    /// bracket_level_colors: Sequence[int] | None
    ///     The colors assigned to successive nested bracket levels.
    /// print_ring: bool
    ///     Whether the coefficient ring should be included in the printed output.
    /// symmetric_representation_for_finite_field: bool
    ///     Whether finite-field elements should be printed using symmetric representatives.
    /// explicit_rational_polynomial: bool
    ///     Whether rational polynomials should be printed explicitly as numerator and denominator.
    /// number_thousands_separator: str | None
    ///     The separator inserted between groups of digits in printed integers.
    /// multiplication_operator: str
    ///     The string used to print multiplication. LaTeX and Typst use implicit multiplication.
    /// double_star_for_exponentiation: bool
    ///     Whether exponentiation should be printed as `**` instead of `^`.
    /// function_brackets: tuple[str, str]
    ///     The opening and closing brackets used when printing function arguments.
    /// num_sub_as_subscript: bool
    ///     Use Unicode subscripts for exact integer indices in plain output.
    /// printer_order: str
    ///     Use 'registered_first' to let symbol printers delegate to print.
    ///     The default 'scoped_first' tries print first.
    /// num_exp_as_superscript: bool
    ///     Whether small integer exponents should be printed as superscripts.
    /// precision: int | None
    ///     The number of digits to use when printing approximate numbers.
    /// show_namespaces: bool
    ///     Whether namespaces should be included in the formatted output.
    /// hide_namespace: str | None
    ///     A namespace prefix to omit from printed symbol names.
    /// include_attributes: bool
    ///     Whether symbol attributes should be included in the printed output.
    /// custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None
    ///     Custom print data passed through to custom print callbacks.
    /// print: Callable | None
    ///     Override notation for this render. Return Print, trusted source text or None to delegate.
    /// strict: bool
    ///     Raise ValueError when a supplied layout would fall back to ordinary notation.
    /// color: bool | None
    ///     Enable or disable ANSI colors in Symbolica mode. None detects a terminal.
    #[pyo3(signature =
        (max_terms = Some(100),
            mode = PythonPrintMode::Symbolica,
            max_line_length = Some(80),
            indentation = 4,
            fill_indented_lines = true,
            terms_on_new_line = false,
            color_top_level_sum = true,
            color_builtin_symbols = true,
            bracket_level_colors = Some([
                244, 25, 97, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60,
            ]),
            print_ring = true,
            symmetric_representation_for_finite_field = false,
            explicit_rational_polynomial = false,
            number_thousands_separator = None,
            multiplication_operator = '·',
            double_star_for_exponentiation = false,
            function_brackets = ('(',')'),
            num_exp_as_superscript = true,
            precision = None,
            show_namespaces = false,
            hide_namespace = None,
            include_attributes = false,
            custom_print_mode = None, *, print = None, strict = false, color = None, num_sub_as_subscript=true, printer_order="scoped_first")
        )]
    // inspect.signature tokenizes extension signatures as ASCII. Escape the
    // middle-dot default so notebook completion can read all parameters.
    #[pyo3(
        text_signature = "($self, max_terms=100, mode=..., max_line_length=80, \
        indentation=4, fill_indented_lines=True, terms_on_new_line=False, \
        color_top_level_sum=True, color_builtin_symbols=True, \
        bracket_level_colors=[244, 25, 97, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60], \
        print_ring=True, symmetric_representation_for_finite_field=False, \
        explicit_rational_polynomial=False, number_thousands_separator=None, \
        multiplication_operator='\\u00b7', double_star_for_exponentiation=False, \
        function_brackets=('(', ')'), num_exp_as_superscript=True, precision=None, \
        show_namespaces=False, hide_namespace=None, include_attributes=False, custom_print_mode=None, *, print=None, strict=False, color=None, num_sub_as_subscript=True, printer_order='scoped_first')"
    )]
    pub fn format(
        &self,
        py: Python<'_>,
        max_terms: Option<usize>,
        mode: PythonPrintMode,
        max_line_length: Option<usize>,
        indentation: usize,
        fill_indented_lines: bool,
        terms_on_new_line: bool,
        color_top_level_sum: bool,
        color_builtin_symbols: bool,
        bracket_level_colors: Option<[u8; 16]>,
        print_ring: bool,
        symmetric_representation_for_finite_field: bool,
        explicit_rational_polynomial: bool,
        number_thousands_separator: Option<char>,
        multiplication_operator: char,
        double_star_for_exponentiation: bool,
        function_brackets: (char, char),
        num_exp_as_superscript: bool,
        precision: Option<usize>,
        show_namespaces: bool,
        hide_namespace: Option<&str>,
        include_attributes: bool,
        custom_print_mode: Option<HashMap<String, PythonPrintUserData>>,
        #[gen_stub(override_type(type_repr = "typing.Callable[..., str | Print | None] | None"))]
        print: Option<Py<PyAny>>,
        strict: bool,
        color: Option<bool>,
        num_sub_as_subscript: bool,
        printer_order: &str,
    ) -> PyResult<String> {
        let options = display::print_options(
            mode,
            max_line_length,
            indentation,
            fill_indented_lines,
            terms_on_new_line,
            color_top_level_sum,
            color_builtin_symbols,
            bracket_level_colors,
            print_ring,
            symmetric_representation_for_finite_field,
            explicit_rational_polynomial,
            number_thousands_separator,
            multiplication_operator,
            double_star_for_exponentiation,
            function_brackets,
            num_exp_as_superscript,
            precision,
            show_namespaces,
            hide_namespace,
            include_attributes,
            max_terms,
            custom_print_mode,
        )
        .num_sub_as_subscript(num_sub_as_subscript)
        .printer_order(Self::printer_order(printer_order)?)
        .color_mode(match (mode, color) {
            (PythonPrintMode::Symbolica, Some(true)) => ColorMode::Always,
            (PythonPrintMode::Symbolica, None) => ColorMode::Auto,
            _ => ColorMode::Never,
        });
        self.render_text(py, &options, print.as_ref(), strict)
    }

    /// Convert the expression into a rich display object, with tunable settings.
    /// Set printer_order='registered_first' to give symbol printers priority.
    /// num_sub_as_subscript controls exact integer subscripts in plain output.
    ///
    /// In notebooks, the returned object displays as native MathML. Large expressions
    /// use a bounded, live pager (`symbolica[notebook]`). `page_size` controls the
    /// number of items per page (1–500). The default, `None`, shows 25 items and
    /// lets a compact product extend that preview when it fits, as in automatic
    /// display. `font_size` sets the MathML font size in CSS pixels. Use
    /// `.mathml_viewer()` on the result for a pager without notebook packages,
    /// for example to connect a custom frontend. Paged output uses a short text summary;
    /// `max_terms` controls text in the legacy view and for complete small expressions.
    /// Set `mathml=False` to restore the highlighted text view. Non-Symbolica
    /// print modes retain their original text notation; `mode=PrintMode.MathML`
    /// explicitly selects MathML. Text-layout options
    /// apply to the text view; MathML uses native fractions, powers and fences.
    /// The local `print` callback can return a Print layout, trusted source
    /// for the requested mode, or None to delegate. Each representation is
    /// rendered separately. With strict=True, rendering raises ValueError for
    /// rejected layouts. Page omissions remain navigable.
    #[pyo3(signature =
        (max_terms = Some(100),
            mode = PythonPrintMode::Symbolica,
            max_line_length = Some(80),
            indentation = 4,
            fill_indented_lines = true,
            terms_on_new_line = false,
            color_top_level_sum = true,
            color_builtin_symbols = true,
            bracket_level_colors = Some([
                244, 25, 97, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60,
            ]),
            print_ring = true,
            symmetric_representation_for_finite_field = false,
            explicit_rational_polynomial = false,
            number_thousands_separator = None,
            multiplication_operator = '·',
            double_star_for_exponentiation = false,
            function_brackets = ('(',')'),
            num_exp_as_superscript = true,
            precision = None,
            show_namespaces = false,
            hide_namespace = None,
            include_attributes = false,
            custom_print_mode = None, *, mathml = true, page_size = None, font_size = None, print = None, strict = false, num_sub_as_subscript=true, printer_order="scoped_first")
        )]
    #[pyo3(
        text_signature = "($self, max_terms=100, mode=..., max_line_length=80, \
        indentation=4, fill_indented_lines=True, terms_on_new_line=False, \
        color_top_level_sum=True, color_builtin_symbols=True, \
        bracket_level_colors=[244, 25, 97, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60], \
        print_ring=True, symmetric_representation_for_finite_field=False, \
        explicit_rational_polynomial=False, number_thousands_separator=None, \
        multiplication_operator='\\u00b7', double_star_for_exponentiation=False, \
        function_brackets=('(', ')'), num_exp_as_superscript=True, precision=None, \
        show_namespaces=False, hide_namespace=None, include_attributes=False, \
        custom_print_mode=None, *, mathml=True, page_size=None, font_size=None, print=None, strict=False, num_sub_as_subscript=True, printer_order='scoped_first')"
    )]
    pub fn formatted(
        slf: Py<Self>,
        py: Python<'_>,
        max_terms: Option<usize>,
        mode: PythonPrintMode,
        max_line_length: Option<usize>,
        indentation: usize,
        fill_indented_lines: bool,
        terms_on_new_line: bool,
        color_top_level_sum: bool,
        color_builtin_symbols: bool,
        bracket_level_colors: Option<[u8; 16]>,
        print_ring: bool,
        symmetric_representation_for_finite_field: bool,
        explicit_rational_polynomial: bool,
        number_thousands_separator: Option<char>,
        multiplication_operator: char,
        double_star_for_exponentiation: bool,
        function_brackets: (char, char),
        num_exp_as_superscript: bool,
        precision: Option<usize>,
        show_namespaces: bool,
        hide_namespace: Option<&str>,
        include_attributes: bool,
        custom_print_mode: Option<HashMap<String, PythonPrintUserData>>,
        mathml: bool,
        page_size: Option<usize>,
        font_size: Option<f64>,
        #[gen_stub(override_type(type_repr = "typing.Callable[..., str | Print | None] | None"))]
        print: Option<Py<PyAny>>,
        strict: bool,
        num_sub_as_subscript: bool,
        printer_order: &str,
    ) -> PyResult<PythonFormattedOutput> {
        if print.as_ref().is_some_and(|f| !f.bind(py).is_callable()) {
            return Err(exceptions::PyTypeError::new_err("print must be callable"));
        }
        let options = display::print_options(
            mode,
            max_line_length,
            indentation,
            fill_indented_lines,
            terms_on_new_line,
            color_top_level_sum,
            color_builtin_symbols,
            bracket_level_colors,
            print_ring,
            symmetric_representation_for_finite_field,
            explicit_rational_polynomial,
            number_thousands_separator,
            multiplication_operator,
            double_star_for_exponentiation,
            function_brackets,
            num_exp_as_superscript,
            precision,
            show_namespaces,
            hide_namespace,
            include_attributes,
            max_terms,
            custom_print_mode,
        )
        .num_sub_as_subscript(num_sub_as_subscript)
        .printer_order(Self::printer_order(printer_order)?);

        if matches!(mode, PythonPrintMode::MathML)
            || (mathml && matches!(mode, PythonPrintMode::Symbolica))
        {
            return display::formatted(py, slf, options, page_size, font_size, print, strict);
        }
        Ok(PythonFormattedOutput::lazy(move |py, backend| {
            let expr = slf.get();
            let mut opts = options.clone();
            match backend {
                FormattedOutputBackend::Text => expr
                    .render_text(py, &opts, print.as_ref(), strict)
                    .map(Some),
                FormattedOutputBackend::Html => {
                    if opts.mode.is_symbolica() {
                        opts.color_mode = ColorMode::Always;
                    }
                    let text = expr.render_text(py, &opts, print.as_ref(), strict)?;
                    Ok(Some(
                        crate::printer::AnsiHtmlFormatter::new(&text).to_string(),
                    ))
                }
                FormattedOutputBackend::Latex => {
                    let latex = PrintOptions {
                        max_line_length,
                        max_terms,
                        precision,
                        include_attributes,
                        hide_all_namespaces: opts.hide_all_namespaces,
                        hide_namespace: opts.hide_namespace,
                        printer_order: opts.printer_order,
                        custom_print_mode: opts.custom_print_mode,
                        ..(*LATEX_PRINT_OPTIONS).clone()
                    };
                    expr.render_text(py, &latex, print.as_ref(), strict)
                        .map(Self::wrap_latex_body)
                        .map(Some)
                }
            }
        }))
    }

    /// Convert the expression into a plain string, useful for importing and exporting.
    ///
    /// Examples
    /// --------
    /// >>> a = E('5 + x^2')
    /// >>> print(a.to_plain())
    ///
    /// Yields `5 + x^2`, without any coloring.
    pub fn format_plain(&self) -> PyResult<String> {
        Ok(self.expr.display_text(&PLAIN_PRINT_OPTIONS))
    }

    /// Convert the expression into a LaTeX string.
    ///
    /// Examples
    /// --------
    /// >>> a = E('128378127123 z^(2/3)*w^2/x/y + y^4 + z^34 + x^(x+2)+3/5+f(x,x^2)')
    /// >>> print(a.to_latex())
    ///
    /// Yields `$$z^{34}+x^{x+2}+y^{4}+f(x,x^{2})+128378127123 z^{\\frac{2}{3}} w^{2} \\frac{1}{x} \\frac{1}{y}+\\frac{3}{5}$$`.
    ///
    /// Parameters
    /// ----------
    /// max_line_length: int | None
    ///     The preferred maximum line length before wrapping top-level sums.
    /// print: Callable | None
    ///     Override notation for this render.
    /// strict: bool
    ///     Raise ValueError on a rejected layout.
    /// Set printer_order='registered_first' to let symbol printers delegate to print.
    #[pyo3(signature = (max_line_length = None, *, print=None, strict=false, printer_order="scoped_first"))]
    pub fn to_latex(
        &self,
        py: Python<'_>,
        max_line_length: Option<usize>,
        #[gen_stub(override_type(type_repr = "typing.Callable[..., str | Print | None] | None"))]
        print: Option<Py<PyAny>>,
        strict: bool,
        printer_order: &str,
    ) -> PyResult<String> {
        let options = PrintOptions {
            max_line_length,
            max_terms: Some(100),
            printer_order: Self::printer_order(printer_order)?,
            hide_all_namespaces: true,
            hide_namespace: None,
            ..(*LATEX_PRINT_OPTIONS).clone()
        };
        self.render_text(py, &options, print.as_ref(), strict)
            .map(Self::wrap_latex_body)
    }

    /// Convert the expression into a Typst string.
    ///
    /// Examples
    /// --------
    /// >>> a = E('f(x+2i + 3) * 2 / x')
    /// >>> print(a.to_typst())
    ///
    /// Yields ```(2 op(f)(3+2𝑖+x))/x```.
    ///
    /// Parameters
    /// ----------
    /// show_namespaces: bool
    ///     Whether namespaces should be included in the formatted output.
    /// print: Callable | None
    ///     Override notation for this render.
    /// strict: bool
    ///     Raise ValueError on a rejected layout.
    /// Set printer_order='registered_first' to let symbol printers delegate to print.
    #[pyo3(signature = (show_namespaces = false, *, print=None, strict=false, printer_order="scoped_first"))]
    pub fn to_typst(
        &self,
        py: Python<'_>,
        show_namespaces: bool,
        #[gen_stub(override_type(type_repr = "typing.Callable[..., str | Print | None] | None"))]
        print: Option<Py<PyAny>>,
        strict: bool,
        printer_order: &str,
    ) -> PyResult<String> {
        let options = PrintOptions {
            printer_order: Self::printer_order(printer_order)?,
            hide_all_namespaces: !show_namespaces,
            hide_namespace: None,
            ..PrintOptions::typst()
        };
        self.render_text(py, &options, print.as_ref(), strict)
    }

    /// Export a complete MathML element. Limits count rendered expression
    /// visits, UTF-8 bytes including the math element, and nesting levels
    /// (up to 64). Exceeding any limit raises ValueError. Use formatted()
    /// for a bounded, interactive preview. A print callback may return a
    /// Print layout, trusted MathML source or None to delegate. With strict=True,
    /// a rejected template raises ValueError instead of falling back.
    /// Set preserve_letters=True to keep the original letters and put styling in mathvariant.
    /// Set printer_order='registered_first' to let symbol printers delegate to print.
    #[pyo3(signature = (*, max_nodes=1_000_000, max_bytes=16_777_216, max_depth=64, show_namespaces=false, preserve_letters=false, print=None, strict=false, printer_order="scoped_first"))]
    pub fn to_mathml(
        &self,
        py: Python<'_>,
        max_nodes: usize,
        max_bytes: usize,
        max_depth: usize,
        show_namespaces: bool,
        preserve_letters: bool,
        #[gen_stub(override_type(type_repr = "typing.Callable[..., str | Print | None] | None"))]
        print: Option<Py<PyAny>>,
        strict: bool,
        printer_order: &str,
    ) -> PyResult<String> {
        use crate::printer::mathml::MathMlLimits;
        let limits = MathMlLimits::new()
            .max_nodes(max_nodes)
            .max_bytes(max_bytes)
            .max_depth(max_depth)
            .preserve_letters(preserve_letters)
            .strict(strict);
        let opts = PrintOptions {
            printer_order: Self::printer_order(printer_order)?,
            hide_all_namespaces: !show_namespaces,
            ..PrintOptions::mathml()
        };
        let atom = self.expr.as_view();
        if let Some(function) = print {
            if !function.bind(py).is_callable() {
                return Err(exceptions::PyTypeError::new_err("print must be callable"));
            }
            // Python callbacks receive the full state, including bracket and indentation levels.
            #[allow(deprecated)]
            let result = atom.render_mathml_with_printer(&opts, &limits, |a, o, s| {
                call_print_function(py, &function, a, o, s)
            });
            result.map_err(Self::print_error)
        } else {
            crate::printer::Render::new(opts)
                .mathml(&atom, &limits)
                .map_err(|err| exceptions::PyValueError::new_err(err.to_string()))
        }
    }

    /// Convert the expression into a Sympy-parsable string.
    ///
    /// Examples
    /// --------
    /// >>> from sympy import *
    /// >>> s = sympy.parse_expr(E('x^2+f((1+x)^y)').to_sympy())
    pub fn to_sympy(&self) -> PyResult<String> {
        Ok(self.expr.render().sympy().to_string())
    }

    /// Convert the expression into a Mathematica-parsable string.
    ///
    /// Examples
    /// --------
    /// >>> a = E('cos(x+2i + 3)+sqrt(conj(x)) + test::y')
    /// >>> print(a.to_mathematica(show_namespaces=True))
    ///
    /// Yields ```test`y+Cos[x+3+2I]+Sqrt[Conjugate[x]]```.
    ///
    /// Parameters
    /// ----------
    /// show_namespaces: bool
    ///     Whether namespaces should be included in the formatted output.
    #[pyo3(signature = (show_namespaces = true))]
    pub fn to_mathematica(&self, show_namespaces: bool) -> PyResult<String> {
        let options = RenderOptions::mathematica().namespaces(
            crate::printer::NamespaceOptions::new().hide_all_namespaces(!show_namespaces),
        );
        Ok(self.expr.render_with(&options).to_string())
    }

    /// Hash the expression, using Python-compatible hashes for scalar numbers.
    pub fn __hash__(&self, py: Python) -> PyResult<isize> {
        condition::expression_hash(self.expr.as_view(), py)
    }

    /// Save the expression and its state to a binary file, or return bytes if
    /// no filename is supplied. Pickling uses the same format.
    /// The data is compressed and the compression level can be set between 0 and 11.
    ///
    /// The data can be loaded using `Expression.load`.
    ///
    /// Examples
    /// --------
    /// >>> e = E("f(x)+f(y)").expand()
    /// >>> e.save('export.dat')
    ///
    /// Parameters
    /// ----------
    /// filename: str | None
    ///     The file path to save to. Omit it to return the serialized bytes.
    /// compression_level: int
    ///     The compression level for serialized output.
    #[pyo3(signature = (filename=None, compression_level=9))]
    #[gen_stub(override_return_type(type_repr = "bytes | None"))]
    pub fn save<'py>(
        &self,
        py: Python<'py>,
        filename: Option<&str>,
        compression_level: u32,
    ) -> PyResult<Bound<'py, PyAny>> {
        // compressing takes a while, even for small expressions
        let bytes = detach(py, || -> PyResult<Vec<u8>> {
            let mut bytes = Vec::new();
            {
                let output: Box<dyn std::io::Write> = if let Some(filename) = filename {
                    let f = File::create(filename).map_err(|e| {
                        exceptions::PyIOError::new_err(format!("Could not create file: {e}"))
                    })?;
                    Box::new(BufWriter::new(f))
                } else {
                    Box::new(&mut bytes)
                };
                let mut writer = CompressorWriter::new(output, 4096, compression_level, 22);

                self.expr.as_view().export(&mut writer).map_err(|e| {
                    exceptions::PyIOError::new_err(format!("Could not write data: {e}"))
                })?;
            }
            Ok(bytes)
        })?;
        if filename.is_some() {
            Ok(py.None().into_bound(py))
        } else {
            Ok(PyBytes::new(py, &bytes).into_any())
        }
    }

    /// Load an expression and its state from a file or bytes returned by save().
    /// The state will be merged
    /// with the current one. If a symbol has conflicting attributes, the conflict
    /// can be resolved using the renaming function `conflict_fn`.
    ///
    /// Expressions can be saved using `Expression.save`.
    ///
    /// Examples
    /// --------
    /// If `export.dat` contains a serialized expression: `f(x)+f(y)`:
    /// >>> e = Expression.load('export.dat')
    ///
    /// whill yield `f(x)+f(y)`.
    ///
    /// If we have defined symbols in a different order:
    /// >>> y, x = S('y', 'x')
    /// >>> e = Expression.load('export.dat')
    ///
    /// we get `f(y)+f(x)`.
    ///
    /// If we define a symbol with conflicting attributes, we can resolve the conflict
    /// using a renaming function:
    ///
    /// >>> x = S('x', is_symmetric=True)
    /// >>> e = Expression.load('export.dat', lambda x: x + '_new')
    /// print(e)
    ///
    /// will yield `f(x_new)+f(y)`.
    ///
    /// Parameters
    /// ----------
    /// filename: str | bytes
    ///     The file path to load from, or the serialized bytes.
    /// conflict_fn: Callable[[str], str] | None
    ///     A callback that resolves symbol conflicts during loading.
    #[pyo3(signature = (filename, conflict_fn=None))]
    #[classmethod]
    pub fn load(
        _cls: &Bound<'_, PyType>,
        #[gen_stub(override_type(type_repr = "str | bytes"))] filename: &Bound<'_, PyAny>,
        #[gen_stub(override_type(type_repr = "typing.Optional[typing.Callable[[str], str]]"))]
        conflict_fn: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let is_bytes = filename.is_instance_of::<PyBytes>();
        // bytes objects are immutable, so their data can be read without the GIL
        let input: Box<dyn std::io::Read + Send> = if is_bytes {
            Box::new(filename.cast::<PyBytes>()?.as_bytes())
        } else {
            let filename = filename.extract::<String>()?;
            let f = File::open(filename)
                .map_err(|e| exceptions::PyIOError::new_err(format!("Could not read file: {e}")))?;
            Box::new(BufReader::new(f))
        };

        // the conflict function attaches again when it is called
        detach(filename.py(), move || {
            let mut reader = brotli::Decompressor::new(input, 4096);
            Atom::import(
                &mut reader,
                match conflict_fn {
                    Some(f) => Some(Box::new(move |name: &str| -> SmartString<LazyCompact> {
                        Python::attach(|py| {
                            f.call1(py, (name,)).unwrap().extract::<String>(py).unwrap()
                        })
                        .into()
                    })),
                    None => None,
                },
            )
        })
        .map(|a| a.into())
        .map_err(|e| {
            if is_bytes {
                exceptions::PyValueError::new_err(e.to_string())
            } else {
                exceptions::PyIOError::new_err(format!("Could not read file: {e}"))
            }
        })
    }

    /// Get the type of the atom.
    pub fn get_type(&self) -> PythonAtomType {
        match self.expr.as_ref() {
            Atom::Num(_) => PythonAtomType::Num,
            Atom::Var(_) => PythonAtomType::Var,
            Atom::Fun(_) => PythonAtomType::Fn,
            Atom::Add(_) => PythonAtomType::Add,
            Atom::Mul(_) => PythonAtomType::Mul,
            Atom::Pow(_) => PythonAtomType::Pow,
            Atom::Zero => PythonAtomType::Num,
        }
    }

    /// Convert the expression to a tree.
    pub fn to_atom_tree(&self) -> PyResult<PythonAtomTree> {
        self.expr.as_view().into()
    }

    /// Get the name of a variable or function if the current atom
    /// is a variable or function, otherwise throw an error.
    pub fn get_name(&self) -> PyResult<String> {
        match self.expr.as_ref() {
            Atom::Var(v) => Ok(v.get_symbol().get_name().to_string()),
            Atom::Fun(f) => Ok(f.get_symbol().get_name().to_string()),
            _ => Err(exceptions::PyTypeError::new_err(format!(
                "The expression {} is not a variable or function",
                self.expr
            ))),
        }
    }

    /// Get the function symbol of a function or return the variable itself.
    /// Throw an error if the current atom is neither a variable nor a function.
    ///
    /// Examples
    /// --------
    /// >>> x, f = S('x', 'f')
    /// >>> f(x).get_head() == f
    /// True
    /// >>> x.get_head() == x
    /// True
    pub fn get_head(&self) -> PyResult<PythonExpression> {
        match self.expr.as_ref() {
            Atom::Var(v) => Ok(Atom::var(v.get_symbol()).into()),
            Atom::Fun(f) => Ok(Atom::var(f.get_symbol()).into()),
            _ => Err(exceptions::PyTypeError::new_err(format!(
                "The expression {} is not a variable or function",
                self.expr
            ))),
        }
    }

    /// Get the attributes of a variable or function if the current atom
    /// is a variable or function, otherwise throw an error.
    pub fn get_attributes(&self) -> PyResult<Vec<PythonSymbolAttribute>> {
        match self.expr.as_ref() {
            Atom::Var(v) => Ok(v
                .get_symbol()
                .get_attributes()
                .into_iter()
                .map(|a| a.into())
                .collect()),
            Atom::Fun(f) => Ok(f
                .get_symbol()
                .get_attributes()
                .into_iter()
                .map(|a| a.into())
                .collect()),
            _ => Err(exceptions::PyTypeError::new_err(format!(
                "The expression {} is not a variable or function",
                self.expr
            ))),
        }
    }

    /// Register a process-local template for the symbol of this variable or
    /// function. Already parsed expressions use it too. Repeating an identical
    /// registration is allowed. Conflicting registrations raise ValueError.
    ///
    /// >>> expr = E("coef(x)")
    /// >>> S("coef").register_display(Print.fenced("[", Print.arg(0), "]"))
    /// >>> expr.format()
    /// '[x]'
    pub fn register_display(&self, display: PythonPrint) -> PyResult<()> {
        let symbol = self
            .expr
            .get_symbol()
            .ok_or_else(|| exceptions::PyTypeError::new_err("expected a variable or function"))?;
        symbol
            .register_display(display.into_fragment())
            .map_err(exceptions::PyValueError::new_err)
    }

    /// Get the data of a variable or function if the current atom
    /// is a variable or function, otherwise throw an error.
    /// Optionally, provide a key to access a specific entry in the data map, if
    /// the data is a map.
    ///
    /// Examples
    /// --------
    /// >>> x = S('x', data={'my_tag': 'my_value'})
    /// >>> print(x.get_symbol_data('my_tag'))  # my_value
    /// >>> y = S('y', data=3)
    /// >>> print(y.get_symbol_data())  # 3
    /// Parameters
    /// ----------
    /// key: str | int | Expression | None
    ///     The symbol-data key to retrieve. Omit it to return all stored data.
    #[gen_stub(override_return_type(
        type_repr = "Expression | int | float | complex | str | bytes | dict[Expression | int | float | complex | str, typing.Any] | list[typing.Any]"
    ))]
    #[pyo3(signature = (key=None))]
    pub fn get_symbol_data(
        &self,
        #[gen_stub(override_type(
            type_repr = "typing.Optional[Expression | int | float | complex | str]"
        ))]
        key: Option<Py<PyAny>>,
        py: Python,
    ) -> PyResult<Py<PyAny>> {
        let data = match self.expr.as_ref() {
            Atom::Var(v) => v.get_symbol().get_data(),
            Atom::Fun(f) => f.get_symbol().get_data(),
            _ => Err(exceptions::PyTypeError::new_err(format!(
                "The expression {} is not a variable or function",
                self.expr
            )))?,
        };

        if let Some(key) = key
            && let UserData::Map(map) = data
        {
            let key = key.extract::<PythonUserDataKey>(py)?;
            if let Some(value) = map.get(&key.0) {
                return PythonBorrowedUserData(value).into_py_any(py);
            } else {
                return Err(exceptions::PyKeyError::new_err(format!(
                    "The symbol data does not contain the key '{:?}'",
                    key.0
                )));
            }
        } else {
            PythonBorrowedUserData(data).into_py_any(py)
        }
    }

    /// Get the tags of a variable or function if the current atom
    /// is a variable or function, otherwise throw an error.
    pub fn get_tags(&self) -> PyResult<Vec<String>> {
        match self.expr.as_ref() {
            Atom::Var(v) => Ok(v.get_symbol().get_tags().to_vec()),
            Atom::Fun(f) => Ok(f.get_symbol().get_tags().to_vec()),
            _ => Err(exceptions::PyTypeError::new_err(format!(
                "The expression {} is not a variable or function",
                self.expr
            ))),
        }
    }

    /// Test whether the expression is identically zero wherever it is defined.
    ///
    /// Returns True when zero is established, False when the expression is found
    /// to be nonzero, and None when the test cannot decide. Use `is True` when
    /// proof of zero is required. This tests an identity: `S('x')` returns False
    /// even though it vanishes at x = 0. Small values are never treated as zero
    /// using a numerical tolerance.
    ///
    /// Numerical nonzero results are heuristic; set numerical_samples=0 to
    /// disable them. Calls to user-defined functions without evaluation info
    /// are assumed independent unless identical, which can give false nonzero
    /// results for identities involving those functions.
    ///
    /// Parameters
    /// ----------
    /// finite_field_samples: int, optional
    ///     Maximum finite-field samples (default: 5). Zero disables this stage;
    ///     values above five have no additional effect.
    /// numerical_samples: int, optional
    ///     Maximum numerical sample points (default: 5). Zero disables this stage.
    /// max_precision: int, optional
    ///     Maximum numerical working precision in binary bits (default: 1024).
    ///     Values below 128 restrict numerical testing to machine precision.
    /// exact_fallback: bool, optional
    ///     Allow more expensive symbolic checks (default: True). Disable this
    ///     to limit work, accepting more inconclusive results.
    /// treat_floats_as_exact: bool, optional
    ///     Interpret finite floating coefficients as their exact stored values
    ///     (default: False), including in function arguments and exponents.
    ///     This ignores their rounding uncertainty and cannot recover lost accuracy.
    ///
    /// Examples
    /// --------
    /// >>> E('(x+1)^2-x^2-2*x-1').check_zero()
    /// True
    /// >>> E('sin(x)^2+cos(x)^2-1').check_zero()
    /// True
    /// >>> E('x').check_zero()
    /// False
    /// >>> E('log(2)+log(3)-log(6)').check_zero() is None
    /// True
    #[pyo3(signature = (*, finite_field_samples = 5, numerical_samples = 5, max_precision = 1024, exact_fallback = true, treat_floats_as_exact = false))]
    pub fn check_zero(
        &self,
        py: Python<'_>,
        finite_field_samples: usize,
        numerical_samples: usize,
        max_precision: u32,
        exact_fallback: bool,
        treat_floats_as_exact: bool,
    ) -> Option<bool> {
        let settings = ZeroTestSettings::new()
            .finite_field_samples(finite_field_samples)
            .numerical_samples(numerical_samples)
            .max_precision(max_precision)
            .exact_fallback(exact_fallback)
            .treat_floats_as_exact(treat_floats_as_exact);
        detach(py, || self.expr.check_zero_with(&settings)).into()
    }

    /// Check if the expression is a scalar. Symbols must have the scalar attribute.
    ///
    /// Returns None when the property is unknown. Use `is True` or `is False`
    /// to distinguish a proof from an inconclusive result.
    ///
    /// Examples
    /// --------
    /// >>> x = S('x', is_scalar=True)
    /// >>> e = (x +1)**2 + 5
    /// >>> print(e.is_scalar())
    /// True
    pub fn is_scalar(&self) -> Option<bool> {
        self.expr.is_scalar().into()
    }

    /// Check if the expression is real. Symbols must have the real attribute.
    ///
    /// Returns None when the property is unknown. Use `is True` or `is False`
    /// to distinguish a proof from an inconclusive result.
    ///
    /// Examples
    /// --------
    /// >>> x = S('x', is_real=True)
    /// >>> e = (x + 1)**2 / 2 + 5
    /// >>> print(e.is_real())
    /// True
    pub fn is_real(&self) -> Option<bool> {
        self.expr.is_real().into()
    }

    /// Check if the expression is integer. Symbols must have the integer attribute.
    ///
    /// Returns None when the property is unknown. Use `is True` or `is False`
    /// to distinguish a proof from an inconclusive result.
    ///
    /// Examples
    /// --------
    /// >>> x = S('x', is_integer=True)
    /// >>> e = (x + 1)**2 + 5
    /// >>> print(e.is_integer())
    /// True
    pub fn is_integer(&self) -> Option<bool> {
        self.expr.is_integer().into()
    }

    /// Check if the expression is strictly positive. Zero returns False.
    /// A real square may vanish: use is_nonnegative() for a weak inequality.
    ///
    /// Returns None when the property is unknown. Use `is True` or `is False`
    /// to distinguish a proof from an inconclusive result.
    ///
    /// Examples
    /// --------
    /// >>> x = S('x', is_positive=True)
    /// >>> e = (x + 1)**2 + 5
    /// >>> print(e.is_positive())
    /// True
    pub fn is_positive(&self) -> Option<bool> {
        self.expr.is_positive().into()
    }

    /// Check if the expression is real and greater than or equal to zero.
    /// Returns None when its sign is unknown. This does not test absence of poles.
    pub fn is_nonnegative(&self) -> Option<bool> {
        self.expr.is_nonnegative().into()
    }

    /// Check if the expression has no infinities and is not indeterminate.
    ///
    /// Examples
    /// --------
    /// >>> e = E('x + x^2 + log(0)')
    /// >>> print(e.is_finite())
    /// False
    pub fn is_finite(&self) -> bool {
        self.expr.is_finite()
    }

    /// Check if the expression is constant, i.e. contains no user-defined symbols or functions.
    ///
    /// Examples
    /// --------
    /// >>> e = E('cos(2 + exp(3)) + 5')
    /// >>> print(e.is_constant())
    /// True
    pub fn is_constant(&self) -> bool {
        self.expr.is_constant()
    }

    /// Add this expression to `other`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The other operand to combine or compare with.
    pub fn __add__(&self, rhs: ConvertibleToExpression) -> PyResult<PythonExpression> {
        let rhs = rhs.to_expression();
        Ok((self.expr.as_ref() + rhs.expr.as_ref()).into())
    }

    /// Add this expression to `other`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The other operand to combine or compare with.
    pub fn __radd__(&self, rhs: ConvertibleToExpression) -> PyResult<PythonExpression> {
        self.__add__(rhs)
    }

    /// Subtract `other` from this expression, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The other operand to combine or compare with.
    pub fn __sub__(&self, rhs: ConvertibleToExpression) -> PyResult<PythonExpression> {
        self.__add__(ConvertibleToExpression(rhs.to_expression().__neg__()?))
    }

    /// Subtract this expression from `other`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The other operand to combine or compare with.
    pub fn __rsub__(&self, rhs: ConvertibleToExpression) -> PyResult<PythonExpression> {
        rhs.to_expression()
            .__add__(ConvertibleToExpression(self.__neg__()?))
    }

    /// Multiply this expression with `other`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The other operand to combine or compare with.
    pub fn __mul__(&self, rhs: ConvertibleToExpression) -> PyResult<PythonExpression> {
        let rhs = rhs.to_expression();
        Ok((self.expr.as_ref() * rhs.expr.as_ref()).into())
    }

    /// Multiply this expression with `other`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The other operand to combine or compare with.
    pub fn __rmul__(&self, rhs: ConvertibleToExpression) -> PyResult<PythonExpression> {
        self.__mul__(rhs)
    }

    /// Divide this expression by `other`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The other operand to combine or compare with.
    pub fn __truediv__(&self, rhs: ConvertibleToExpression) -> PyResult<PythonExpression> {
        let rhs = rhs.to_expression();
        Ok((self.expr.as_ref() / rhs.expr.as_ref()).into())
    }

    /// Divide `other` by this expression, returning the result.
    ///
    /// Parameters
    /// ----------
    /// rhs: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The other operand to combine or compare with.
    pub fn __rtruediv__(&self, rhs: ConvertibleToExpression) -> PyResult<PythonExpression> {
        rhs.to_expression()
            .__truediv__(ConvertibleToExpression(self.clone()))
    }

    /// Take `self` to power `exp`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// exponent: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The exponent.
    pub fn __pow__(
        &self,
        exponent: ConvertibleToExpression,
        modulo: Option<i64>,
    ) -> PyResult<PythonExpression> {
        if modulo.is_some() {
            return Err(exceptions::PyValueError::new_err(
                "Optional number argument not supported",
            ));
        }

        let exponent = exponent.to_expression();
        Ok(self.expr.pow(&exponent.expr).into())
    }

    /// Take `base` to power `self`, returning the result.
    ///
    /// Parameters
    /// ----------
    /// base: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The base expression.
    pub fn __rpow__(
        &self,
        base: ConvertibleToExpression,
        modulo: Option<i64>,
    ) -> PyResult<PythonExpression> {
        base.to_expression()
            .__pow__(ConvertibleToExpression(self.clone()), modulo)
    }

    /// Returns a warning that `**` should be used instead of ` ^ ` for taking a power.
    ///
    /// Parameters
    /// ----------
    /// rhs: Any
    ///     The operand passed with `^`; use `**` for exponentiation instead.
    pub fn __xor__(&self, _rhs: Py<PyAny>) -> PyResult<PythonExpression> {
        Err(exceptions::PyTypeError::new_err(
            "Cannot xor an expression. Did you mean to write a power? Use ** instead, i.e. x**2",
        ))
    }

    /// Returns a warning that `**` should be used instead of ` ^ ` for taking a power.
    ///
    /// Parameters
    /// ----------
    /// rhs: Any
    ///     The operand passed with `^`; use `**` for exponentiation instead.
    pub fn __rxor__(&self, _rhs: Py<PyAny>) -> PyResult<PythonExpression> {
        Err(exceptions::PyTypeError::new_err(
            "Cannot xor an expression. Did you mean to write a power? Use ** instead, i.e. x**2",
        ))
    }

    /// Negate the current expression, returning the result.
    pub fn __neg__(&self) -> PyResult<PythonExpression> {
        Ok((-self.expr.as_ref()).into())
    }

    /// Return the length of the atom.
    fn __len__(&self) -> usize {
        match self.expr.as_view() {
            AtomView::Add(a) => a.get_nargs(),
            AtomView::Mul(a) => a.get_nargs(),
            AtomView::Fun(a) => a.get_nargs(),
            AtomView::Pow(_) => 2,
            _ => 1,
        }
    }

    /// Numeric truth for scalar numbers; general symbolic truth is ambiguous.
    fn __bool__(&self, py: Python) -> PyResult<bool> {
        if let Some((re, im)) = condition::numeric_parts(self.expr.as_view(), py)? {
            return Ok(re.is_truthy()? || im.is_truthy()?);
        }
        Err(exceptions::PyTypeError::new_err(
            "The truth of a symbolic expression is ambiguous. Compare explicitly or construct a Condition.",
        ))
    }

    fn __int__(&self) -> PyResult<Integer> {
        if let Ok(f) = Integer::try_from(&self.expr) {
            return Ok(f);
        }

        Err(exceptions::PyTypeError::new_err(format!(
            "Cannot convert {} to int",
            self.expr
        )))
    }

    fn __float__(&self) -> PyResult<f64> {
        if let Ok(f) = f64::try_from(&self.expr) {
            return Ok(f);
        }

        Err(exceptions::PyTypeError::new_err(format!(
            "Cannot convert {} to float",
            self.expr
        )))
    }

    fn __complex__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyComplex>> {
        if let Ok(c) = Complex::<f64>::try_from(&self.expr) {
            return Ok(PyComplex::from_doubles(py, c.re, c.im));
        }

        Err(exceptions::PyTypeError::new_err(format!(
            "Cannot convert {} to complex",
            self.expr
        )))
    }

    /// Create a Symbolica expression or transformer by calling the function with appropriate arguments.
    ///
    /// Examples
    /// -------
    /// >>> x, f = S('x', 'f')
    /// >>> e = f(3,x)
    /// >>> print(e)  # f(3,x)
    ///
    /// Parameters
    /// ----------
    /// args: HeldExpression | Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The arguments passed to the expression or transformer call.
    #[gen_stub(skip)]
    #[pyo3(signature = (*args,))]
    pub fn __call__(&self, args: &Bound<'_, PyTuple>, py: Python) -> PyResult<Py<PyAny>> {
        let id = match self.expr.as_view() {
            AtomView::Var(v) => v.get_symbol(),
            _ => {
                return Err(exceptions::PyTypeError::new_err(
                    "Only symbols can be called as functions",
                ));
            }
        };

        pub enum ExpressionOrTransformer {
            Expression(PythonExpression),
            Transformer(ConvertibleToPattern),
        }

        let mut fn_args = Vec::with_capacity(args.len());

        for arg in args {
            if let Ok(a) = arg.extract::<ConvertibleToExpression>() {
                fn_args.push(ExpressionOrTransformer::Expression(a.to_expression()));
            } else if let Ok(a) = arg.extract::<ConvertibleToPattern>() {
                fn_args.push(ExpressionOrTransformer::Transformer(a));
            } else {
                let msg = format!("Unknown type: {}", arg.get_type().name().unwrap());
                return Err(exceptions::PyTypeError::new_err(msg));
            }
        }

        if fn_args
            .iter()
            .all(|x| matches!(x, ExpressionOrTransformer::Expression(_)))
        {
            // simplify to literal expression
            Workspace::get_local().with(|workspace| {
                let mut fun_b = workspace.new_atom();
                let fun = fun_b.to_fun(id);

                for x in fn_args {
                    if let ExpressionOrTransformer::Expression(a) = x {
                        fun.add_arg(a.expr.as_view());
                    }
                }

                let mut out = Atom::default();
                fun_b.as_view().normalize(workspace, &mut out);

                PythonExpression::from(out).into_py_any(py)
            })
        } else {
            // convert all wildcards back from literals
            let mut transformer_args = Vec::with_capacity(args.len());
            for arg in fn_args {
                match arg {
                    ExpressionOrTransformer::Transformer(t) => {
                        transformer_args.push(t.to_pattern()?.expr);
                    }
                    ExpressionOrTransformer::Expression(a) => {
                        transformer_args.push(a.expr.to_pattern());
                    }
                }
            }

            let p = Pattern::Fn(id, transformer_args);
            PythonHeldExpression::from(p).into_py_any(py)
        }
    }

    /// Compute the cosine of the expression.
    pub fn cos(&self) -> PythonExpression {
        self.expr.cos().into()
    }

    /// Compute the sine of the expression.
    pub fn sin(&self) -> PythonExpression {
        self.expr.sin().into()
    }

    /// Compute the tangent of the expression.
    /// `tan(z)` is meromorphic with simple poles at `pi/2 + k pi`.
    pub fn tan(&self) -> PythonExpression {
        crate::function!(crate::transcendental::tan(), self.expr.clone()).into()
    }

    /// Compute the cotangent of the expression.
    /// `cot(z)` is meromorphic with simple poles at `k pi`.
    pub fn cot(&self) -> PythonExpression {
        crate::function!(crate::transcendental::cot(), self.expr.clone()).into()
    }

    /// Compute the secant of the expression.
    /// `sec(z)` is meromorphic with simple poles at `pi/2 + k pi`.
    pub fn sec(&self) -> PythonExpression {
        crate::function!(crate::transcendental::sec(), self.expr.clone()).into()
    }

    /// Compute the cosecant of the expression.
    /// `csc(z)` is meromorphic with simple poles at `k pi`.
    pub fn csc(&self) -> PythonExpression {
        crate::function!(crate::transcendental::csc(), self.expr.clone()).into()
    }

    /// Compute the inverse sine of the expression.
    /// Uses the principal branch with cuts on `(-infinity, -1]` and `[1, +infinity)`.
    pub fn asin(&self) -> PythonExpression {
        crate::function!(crate::transcendental::asin(), self.expr.clone()).into()
    }

    /// Compute the inverse cosine of the expression.
    /// Uses the principal branch with cuts on `(-infinity, -1]` and `[1, +infinity)`.
    pub fn acos(&self) -> PythonExpression {
        crate::function!(crate::transcendental::acos(), self.expr.clone()).into()
    }

    /// Compute the inverse tangent of the expression.
    /// Uses the principal branch with cuts on `(-i infinity, -i]` and `[i, i infinity)`.
    ///
    /// If `y` is provided, compute `atan(self, y)`, the quadrant-aware inverse tangent
    /// equivalent to `atan2(y, self)` for real numeric inputs.
    #[pyo3(signature = (y = None))]
    pub fn atan(&self, y: Option<ConvertibleToExpression>) -> PythonExpression {
        if let Some(y) = y {
            crate::function!(
                crate::transcendental::atan(),
                self.expr.clone(),
                y.to_expression().expr
            )
            .into()
        } else {
            crate::function!(crate::transcendental::atan(), self.expr.clone()).into()
        }
    }

    /// Compute the inverse cotangent of the expression.
    /// Uses the principal branch with cuts on `(-i infinity, -i]` and `[i, i infinity)`.
    pub fn acot(&self) -> PythonExpression {
        crate::function!(crate::transcendental::acot(), self.expr.clone()).into()
    }

    /// Compute the inverse secant of the expression.
    /// Uses the principal branch with branch cut on `[-1, 1]`.
    pub fn asec(&self) -> PythonExpression {
        crate::function!(crate::transcendental::asec(), self.expr.clone()).into()
    }

    /// Compute the inverse cosecant of the expression.
    /// Uses the principal branch with branch cut on `[-1, 1]`.
    pub fn acsc(&self) -> PythonExpression {
        crate::function!(crate::transcendental::acsc(), self.expr.clone()).into()
    }

    /// Compute the hyperbolic sine of the expression.
    /// `sinh(z)` is entire.
    pub fn sinh(&self) -> PythonExpression {
        crate::function!(crate::transcendental::sinh(), self.expr.clone()).into()
    }

    /// Compute the hyperbolic cosine of the expression.
    /// `cosh(z)` is entire.
    pub fn cosh(&self) -> PythonExpression {
        crate::function!(crate::transcendental::cosh(), self.expr.clone()).into()
    }

    /// Compute the hyperbolic tangent of the expression.
    /// `tanh(z)` is meromorphic with simple poles at `i (pi/2 + k pi)`.
    pub fn tanh(&self) -> PythonExpression {
        crate::function!(crate::transcendental::tanh(), self.expr.clone()).into()
    }

    /// Compute the hyperbolic cotangent of the expression.
    /// `coth(z)` is meromorphic with simple poles at `i k pi`.
    pub fn coth(&self) -> PythonExpression {
        crate::function!(crate::transcendental::coth(), self.expr.clone()).into()
    }

    /// Compute the hyperbolic secant of the expression.
    /// `sech(z)` is meromorphic with simple poles at `i (pi/2 + k pi)`.
    pub fn sech(&self) -> PythonExpression {
        crate::function!(crate::transcendental::sech(), self.expr.clone()).into()
    }

    /// Compute the hyperbolic cosecant of the expression.
    /// `csch(z)` is meromorphic with simple poles at `i k pi`.
    pub fn csch(&self) -> PythonExpression {
        crate::function!(crate::transcendental::csch(), self.expr.clone()).into()
    }

    /// Compute the inverse hyperbolic sine of the expression.
    /// Uses the principal branch with cuts on `(-i infinity, -i]` and `[i, i infinity)`.
    pub fn asinh(&self) -> PythonExpression {
        crate::function!(crate::transcendental::asinh(), self.expr.clone()).into()
    }

    /// Compute the inverse hyperbolic cosine of the expression.
    /// Uses the principal branch with branch cut on `(-infinity, 1]`.
    pub fn acosh(&self) -> PythonExpression {
        crate::function!(crate::transcendental::acosh(), self.expr.clone()).into()
    }

    /// Compute the inverse hyperbolic tangent of the expression.
    /// Uses the principal branch with cuts on `(-infinity, -1]` and `[1, +infinity)`.
    pub fn atanh(&self) -> PythonExpression {
        crate::function!(crate::transcendental::atanh(), self.expr.clone()).into()
    }

    /// Compute the inverse hyperbolic cotangent of the expression.
    /// Uses the principal branch with branch cut on `[-1, 1]`.
    pub fn acoth(&self) -> PythonExpression {
        crate::function!(crate::transcendental::acoth(), self.expr.clone()).into()
    }

    /// Compute the inverse hyperbolic secant of the expression.
    /// Uses the principal branch with cuts on `(-infinity, 0]` and `[1, +infinity)`.
    pub fn asech(&self) -> PythonExpression {
        crate::function!(crate::transcendental::asech(), self.expr.clone()).into()
    }

    /// Compute the inverse hyperbolic cosecant of the expression.
    /// Uses the principal branch with branch cut on the imaginary interval `[-i, i]`.
    pub fn acsch(&self) -> PythonExpression {
        crate::function!(crate::transcendental::acsch(), self.expr.clone()).into()
    }

    /// Compute the exponential of the expression.
    pub fn exp(&self) -> PythonExpression {
        self.expr.exp().into()
    }

    /// Compute the natural logarithm of the expression.
    pub fn log(&self) -> PythonExpression {
        self.expr.log().into()
    }

    /// Compute the square root of the expression.
    pub fn sqrt(&self) -> PythonExpression {
        self.expr.sqrt().into()
    }

    /// Construct the root with index `index` of the polynomial represented by
    /// this expression. If `variable` is provided, explicitly select it as the
    /// polynomial variable.
    /// Indices start at zero and count multiplicity. Real roots come first in
    /// increasing order, followed by nonreal roots ordered by real and imaginary
    /// part. For parametric polynomials, the index selects a root after substitution.
    ///
    /// Examples
    /// --------
    /// >>> E("x^3-1").root(1) == E("root(x^3-1,1)")
    /// True
    ///
    /// If the polynomial contains parameters, explicitly select the polynomial
    /// variable:
    /// >>> x = E("x")
    /// >>> E("x^2-a").root(1, x) == E("root(x^2-a,x,1)")
    /// True
    #[pyo3(signature = (index, variable = None))]
    pub fn root(
        &self,
        index: usize,
        variable: Option<ConvertibleToExpression>,
    ) -> PythonExpression {
        if let Some(variable) = variable {
            crate::transcendental::root()
                .call((
                    self.expr.as_view(),
                    variable.to_expression().expr.as_view(),
                    index,
                ))
                .into()
        } else {
            self.expr.root(index).into()
        }
    }

    /// Compute the absolute value of the expression.
    pub fn abs(&self) -> PythonExpression {
        self.expr.abs().into()
    }

    /// Compute the Riemann zeta function symbol `zeta`.
    /// `zeta(s)` is meromorphic with a simple pole at `s = 1` and no branch cuts.
    pub fn zeta(&self) -> PythonExpression {
        crate::function!(crate::transcendental::zeta(), self.expr.clone()).into()
    }

    /// Compute the gamma function of the expression.
    /// `gamma(z)` is meromorphic with simple poles at the non-positive integers.
    pub fn gamma(&self) -> PythonExpression {
        crate::function!(crate::transcendental::gamma(), self.expr.clone()).into()
    }

    /// Compute the error function of the expression.
    /// `erf(z)` is entire and odd, with derivative `2*exp(-z^2)/sqrt(pi)`.
    pub fn erf(&self) -> PythonExpression {
        crate::function!(crate::transcendental::erf(), self.expr.clone()).into()
    }

    /// Compute the polygamma function of order `n` at the expression.
    /// For fixed non-negative integer `n`, this is meromorphic with poles at the non-positive integers.
    pub fn polygamma(&self, n: ConvertibleToExpression) -> PythonExpression {
        crate::function!(
            crate::transcendental::polygamma(),
            n.to_expression().expr,
            self.expr.clone()
        )
        .into()
    }

    /// Compute the polylogarithm of order `s` at the expression.
    /// Uses the principal branch in `z`, with the standard branch cut on `[1, +infinity)`.
    pub fn polylog(&self, s: ConvertibleToExpression) -> PythonExpression {
        crate::function!(
            crate::transcendental::polylog(),
            s.to_expression().expr,
            self.expr.clone()
        )
        .into()
    }

    /// Compute the cylindrical Bessel function of the first kind of order `nu` at the expression.
    /// For fixed `nu`, `bessel_j(nu, z)` is entire in `z`.
    pub fn bessel_j(&self, nu: ConvertibleToExpression) -> PythonExpression {
        let a = nu.to_expression().expr;
        crate::function!(crate::transcendental::bessel_j(), a, self.expr.clone()).into()
    }

    /// Compute the cylindrical Bessel function of the second kind of order `nu` at the expression.
    /// Uses the principal branch in `z`, with branch cut on `(-infinity, 0]`.
    pub fn bessel_y(&self, nu: ConvertibleToExpression) -> PythonExpression {
        crate::function!(
            crate::transcendental::bessel_y(),
            nu.to_expression().expr,
            self.expr.clone()
        )
        .into()
    }

    /// Compute the modified Bessel function of the first kind of order `nu` at the expression.
    /// For fixed `nu`, `bessel_i(nu, z)` is entire in `z`.
    pub fn bessel_i(&self, nu: ConvertibleToExpression) -> PythonExpression {
        crate::function!(
            crate::transcendental::bessel_i(),
            nu.to_expression().expr,
            self.expr.clone()
        )
        .into()
    }

    /// Compute the modified Bessel function of the second kind of order `nu` at the expression.
    /// Uses the principal branch in `z`, with branch cut on `(-infinity, 0]`.
    pub fn bessel_k(&self, nu: ConvertibleToExpression) -> PythonExpression {
        crate::function!(
            crate::transcendental::bessel_k(),
            nu.to_expression().expr,
            self.expr.clone()
        )
        .into()
    }

    /// Take the complex conjugate of this expression, returning the result.
    ///
    /// Examples
    /// --------
    /// >>> e = E('x+2 + 3^x + (5+2i) * (test::{real}::real) + (-2)^x')
    /// >>> print(e.conj())
    ///
    /// Yields `(5-2𝑖)*real+3^conj(x)+conj(x)+conj((-2)^x)+2`.
    pub fn conj(&self) -> PythonExpression {
        self.expr.conj().into()
    }

    /// Create a held expression that delays the execution of the transformer `t` until the
    /// resulting held expression is called. Held expressions can be composed like regular expressions
    /// and are useful for the right-hand side of pattern matching, to act a transformer
    /// on a wildcard *after* it has been substituted.
    ///
    /// Examples
    /// -------
    /// >>> f, x, x_ = S('f', 'x', 'x_')
    /// >>> e = f((x+1)**2)
    /// >>> e = e.replace(f(x_), f(x_.hold(T().expand())))
    ///
    /// Parameters
    /// ----------
    /// t: Transformer
    ///     The transformer to bind to the expression.
    pub fn hold(&self, t: PythonTransformer) -> PyResult<PythonHeldExpression> {
        Ok(Pattern::Transformer(Box::new((Some(self.expr.to_pattern()), t.chain))).into())
    }

    /// Create an alternative pattern that matches this expression or any of the
    /// supplied alternatives.
    ///
    /// Examples
    /// --------
    /// >>> x, y, z, w_ = S('x', 'y', 'z', 'w_')
    /// >>> next(E('y*a').match(x.alt(y, z) * w_), None) is not None
    /// True
    ///
    /// Parameters
    /// ----------
    /// other: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The first alternative.
    /// others: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     Additional alternatives.
    #[pyo3(signature = (other, *others))]
    pub fn alt(
        &self,
        other: ConvertibleToExpression,
        #[gen_stub(override_type(type_repr = "Expression | int | float | complex | Float | ComplexFloat | decimal.Decimal", imports = ("decimal")))]
        others: &Bound<'_, PyTuple>,
    ) -> PyResult<PythonExpression> {
        let mut alternatives = Vec::with_capacity(others.len() + 2);
        alternatives.push(self.expr.clone());
        alternatives.push(other.to_expression().expr);

        for alternative in others {
            alternatives.push(
                alternative
                    .extract::<ConvertibleToExpression>()?
                    .to_expression()
                    .expr,
            );
        }

        Ok(FunctionBuilder::new(Symbol::ALT)
            .add_args(alternatives)
            .finish()
            .into())
    }

    /// Turn a wildcard into an optional wildcard which will match a default value if the wildcard is not matched.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x, b_, e_ = S('x', 'b_', 'e_')
    /// >>> x.replace(b_**e_.opt(), 1) # 1
    pub fn opt(&self) -> PyResult<PythonExpression> {
        if let AtomView::Var(s) = self.expr.as_view()
            && let s = s.get_symbol()
            && s.get_wildcard_level() > 0
        {
            Ok(s.optional().into())
        } else {
            Err(exceptions::PyValueError::new_err(
                "Cannot convert non-wildcard symbol to optional",
            ))
        }
    }

    /// Get a component or a slice of the expression's immediate children.
    ///
    /// An integer returns one expression; a slice returns a list of expressions
    /// in the same order as iteration. Negative indices count from the end.
    /// Slices follow Python's usual bounds and step rules, including reverse slices.
    /// Leaf expressions cannot be indexed or sliced.
    ///
    /// Examples
    /// --------
    /// >>> f, x, y, z = S('f', 'x', 'y', 'z')
    /// >>> f(x, y, z)[1:]
    /// [y, z]
    /// >>> f(x, y, z)[::-1]
    /// [z, y, x]
    ///
    /// Parameters
    /// ----------
    /// idx: int | slice
    ///     The zero-based index or slice to access.
    #[gen_stub(skip)]
    fn __getitem__(&self, idx: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let slice = match self.expr.as_view() {
            AtomView::Add(a) => a.to_slice(),
            AtomView::Mul(m) => m.to_slice(),
            AtomView::Fun(f) => f.to_slice(),
            AtomView::Pow(p) => p.to_slice(),
            _ => Err(PyIndexError::new_err("Cannot access child of leaf node"))?,
        };

        if let Ok(range) = idx.cast::<PySlice>() {
            let indices = range.indices(slice.len() as isize)?;
            let mut children: Vec<PythonExpression> = if indices.slicelength == 0 {
                Vec::new()
            } else {
                let step = indices.step.unsigned_abs();
                // Scan the packed children once, even for reverse slices.
                let start = if indices.step < 0 {
                    indices.start as usize - (indices.slicelength - 1) * step
                } else {
                    indices.start as usize
                };
                slice
                    .fast_forward(start)
                    .iter()
                    .step_by(step)
                    .take(indices.slicelength)
                    .map(|child| child.to_owned().into())
                    .collect()
            };
            if indices.step < 0 {
                children.reverse();
            }
            return children.into_py_any(idx.py());
        }

        let index = idx.extract::<isize>()?;
        let position = if index < 0 {
            slice.len().checked_sub(index.unsigned_abs())
        } else {
            Some(index as usize)
        };
        if let Some(position) = position.filter(|&position| position < slice.len()) {
            let child: PythonExpression = slice.get(position).to_owned().into();
            child.into_py_any(idx.py())
        } else {
            Err(PyIndexError::new_err(format!(
                "Index {} out of bounds: the atom only has {} children.",
                index,
                slice.len(),
            )))
        }
    }

    /// Returns true iff `self` contains `a` literally.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x, y, z = S('x', 'y', 'z')
    /// >>> e = x * y * z
    /// >>> e.contains(x) # True
    /// >>> e.contains(x*y*z) # True
    /// >>> e.contains(x*y) # False
    ///
    /// Parameters
    /// ----------
    /// s: Transformer | HeldExpression | Expression | int | float | Decimal
    ///     The subexpression or pattern that should be contained literally.
    pub fn contains(&self, s: ConvertibleToOpenPattern) -> PyResult<PythonCondition> {
        Ok(PythonCondition {
            condition: Condition::Yield(Relation::Contains(
                self.expr.to_pattern(),
                s.to_pattern()?.expr,
            )),
        })
    }

    /// Get all symbols in the current expression, optionally including function symbols.
    /// The symbols are sorted in Symbolica's internal ordering.
    ///
    /// Parameters
    /// ----------
    /// include_function_symbols: bool
    ///     Whether function symbols should be included in the collected symbol set.
    #[pyo3(signature = (include_function_symbols = true))]
    pub fn get_all_symbols(&self, include_function_symbols: bool) -> Vec<PythonExpression> {
        let mut s: Vec<PythonExpression> = self
            .expr
            .get_all_symbols(include_function_symbols)
            .into_iter()
            .map(|x| Atom::var(x).into())
            .collect();
        s.sort_by(|x, y| x.expr.cmp(&y.expr));
        s
    }

    /// Get all symbols and functions in the current expression, optionally including function symbols.
    /// The symbols are sorted in Symbolica's internal ordering.
    ///
    /// Parameters
    /// ----------
    /// enter_functions: bool
    ///     Whether function arguments should be traversed when collecting indeterminates.
    #[pyo3(signature = (enter_functions = true))]
    pub fn get_all_indeterminates(&self, enter_functions: bool) -> Vec<PythonExpression> {
        let mut s: Vec<PythonExpression> = self
            .expr
            .get_all_indeterminates(enter_functions)
            .into_iter()
            .map(|x| x.to_owned().into())
            .collect();
        s.sort_by(|x, y| x.expr.cmp(&y.expr));
        s
    }

    /// Convert all coefficients and built-in functions to floats with a given precision `decimal_prec`.
    /// The precision of floating point coefficients in the input will be truncated to `decimal_prec`.
    ///
    /// Parameters
    /// ----------
    /// decimal_prec: int
    ///     The decimal precision used during numerical evaluation.
    #[pyo3(signature = (decimal_prec = 16))]
    pub fn to_float(&self, decimal_prec: u32) -> PythonExpression {
        self.expr.to_float(decimal_prec).into()
    }

    /// Map all floating point and rational coefficients to the best rational approximation
    /// in the interval `[self*(1-relative_error),self*(1+relative_error)]`.
    ///
    /// Parameters
    /// ----------
    /// relative_error: float
    ///     The maximum relative error used when converting floating-point input to a rational number.
    #[pyo3(signature = (relative_error = 0.01))]
    pub fn rationalize(&self, relative_error: f64) -> PyResult<PythonExpression> {
        if relative_error <= 0. || relative_error > 1. {
            return Err(exceptions::PyValueError::new_err(
                "Relative error must be between 0 and 1",
            ));
        }

        Ok(self
            .expr
            .rationalize(
                &relative_error
                    .try_into()
                    .map_err(|e: &'static str| exceptions::PyValueError::new_err(e.to_string()))?,
            )
            .into())
    }

    /// Create a pattern restriction based on the wildcard length before downcasting.
    ///
    /// Parameters
    /// ----------
    /// min_length: int
    ///     The minimum required match length.
    /// max_length: int | None
    ///     The maximum allowed match length.
    #[pyo3(signature = (min_length, max_length=None))]
    pub fn req_len(
        &self,
        min_length: usize,
        max_length: Option<usize>,
    ) -> PyResult<PythonPatternRestriction> {
        match self.expr.as_view() {
            AtomView::Var(v) => {
                let name = v.get_symbol();
                if v.get_wildcard_level() == 0 {
                    return Err(exceptions::PyTypeError::new_err(
                        "Only wildcards can be restricted.",
                    ));
                }

                Ok(PythonPatternRestriction {
                    condition: (name, WildcardRestriction::Length(min_length, max_length)).into(),
                })
            }
            _ => Err(exceptions::PyTypeError::new_err(
                "Only wildcards can be restricted.",
            )),
        }
    }

    /// Create a pattern restriction that tests the type of the atom.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x, x_ = S('x', 'x_')
    /// >>> f = S('f')
    /// >>> e = f(x)*f(2)*f(f(3))
    /// >>> e = e.replace(f(x_), 1, x_.req_type(AtomType.Num))
    /// >>> print(e)  # f(x)*f(1)
    /// Parameters
    /// ----------
    /// atom_type: AtomType
    ///     The atom type to test or require.
    pub fn req_type(&self, atom_type: PythonAtomType) -> PyResult<PythonPatternRestriction> {
        match self.expr.as_view() {
            AtomView::Var(v) => {
                let name = v.get_symbol();
                if v.get_wildcard_level() == 0 {
                    return Err(exceptions::PyTypeError::new_err(
                        "Only wildcards can be restricted.",
                    ));
                }

                Ok(PythonPatternRestriction {
                    condition: (
                        name,
                        WildcardRestriction::IsAtomType(match atom_type {
                            PythonAtomType::Num => AtomType::Num,
                            PythonAtomType::Var => AtomType::Var,
                            PythonAtomType::Add => AtomType::Add,
                            PythonAtomType::Mul => AtomType::Mul,
                            PythonAtomType::Pow => AtomType::Pow,
                            PythonAtomType::Fn => AtomType::Fun,
                        }),
                    )
                        .into(),
                })
            }
            _ => Err(exceptions::PyTypeError::new_err(
                "Only wildcards can be restricted.",
            )),
        }
    }

    /// Create a pattern restriction based on the tag of a matched variable or function.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x = S('x', tags=['a', 'b'])
    /// >>> x_ = S('x_')
    /// >>> e = x.replace(x_, 1, x_.req_tag('b'))
    /// >>> print(e)  # 1
    /// Parameters
    /// ----------
    /// tag: str
    ///     The tag to test or require.
    pub fn req_tag(&self, tag: &str) -> PyResult<PythonPatternRestriction> {
        match self.expr.as_view() {
            AtomView::Var(v) => {
                let name = v.get_symbol();
                if v.get_wildcard_level() == 0 {
                    return Err(exceptions::PyTypeError::new_err(
                        "Only wildcards can be restricted.",
                    ));
                }

                if tag.contains("::") {
                    Ok(PythonPatternRestriction {
                        condition: (name.filter_tag(tag.to_string())).into(),
                    })
                } else {
                    Ok(PythonPatternRestriction {
                        condition: (name.filter_tag(format!("python::{tag}"))).into(),
                    })
                }
            }
            _ => Err(exceptions::PyTypeError::new_err(
                "Only wildcards can be restricted.",
            )),
        }
    }

    /// Create a pattern restriction based on the attributes of a matched variable or function.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x = S('f', is_linear=True)
    /// >>> x_ = S('x_')
    /// >>> print(E('f(x)').replace(E('x_(x)'), 1, ~S('x_').req_attr(SymbolAttribute.Linear)))
    /// >>> print(e)  # f(x)
    /// Parameters
    /// ----------
    /// attribute: SymbolAttribute
    ///     The symbol attribute to test or require.
    pub fn req_attr(&self, attribute: PythonSymbolAttribute) -> PyResult<PythonPatternRestriction> {
        match self.expr.as_view() {
            AtomView::Var(v) => {
                let name = v.get_symbol();
                if v.get_wildcard_level() == 0 {
                    return Err(exceptions::PyTypeError::new_err(
                        "Only wildcards can be restricted.",
                    ));
                }

                let f = move |s: Symbol| match attribute {
                    PythonSymbolAttribute::Symmetric => s.is_symmetric(),
                    PythonSymbolAttribute::Antisymmetric => s.is_antisymmetric(),
                    PythonSymbolAttribute::Cyclesymmetric => s.is_cyclesymmetric(),
                    PythonSymbolAttribute::Linear => s.is_linear(),
                    PythonSymbolAttribute::Flat => s.is_flat(),
                    PythonSymbolAttribute::Scalar => s.is_scalar(),
                    PythonSymbolAttribute::Real => s.is_real(),
                    PythonSymbolAttribute::Integer => s.is_integer(),
                    PythonSymbolAttribute::Positive => s.is_positive(),
                };

                Ok(PythonPatternRestriction {
                    condition: name
                        .filter_match(move |m| match m {
                            Match::Single(v) => v.get_symbol().map(|s| f(s)).unwrap_or(false),
                            Match::Multiple(_, _) => false,
                            Match::FunctionName(n) => f(*n),
                        })
                        .into(),
                })
            }
            _ => Err(exceptions::PyTypeError::new_err(
                "Only wildcards can be restricted.",
            )),
        }
    }

    /// Create a pattern restriction that filters for expressions that contain `a`.
    ///
    /// Parameters
    /// ----------
    /// a: Expression
    ///     The expression that must occur inside the match.
    pub fn req_contains(&self, a: PythonExpression) -> PyResult<PythonPatternRestriction> {
        match self.expr.as_view() {
            AtomView::Var(v) => {
                let name = v.get_symbol();
                if v.get_wildcard_level() == 0 {
                    return Err(exceptions::PyTypeError::new_err(
                        "Only wildcards can be restricted.",
                    ));
                }

                Ok(PythonPatternRestriction {
                    condition: (
                        name,
                        WildcardRestriction::Filter(Box::new(move |m| match m {
                            Match::Single(v) => v.contains(a.expr.as_view()),
                            Match::Multiple(_, v) => v.iter().any(|x| x.contains(a.expr.as_view())),
                            Match::FunctionName(_) => false,
                        })),
                    )
                        .into(),
                })
            }
            _ => Err(exceptions::PyTypeError::new_err(
                "Only wildcards can be restricted.",
            )),
        }
    }

    /// Create a pattern restriction that treats the wildcard as a literal variable,
    /// so that it only matches to itself.
    pub fn req_lit(&self) -> PyResult<PythonPatternRestriction> {
        match self.expr.as_view() {
            AtomView::Var(v) => {
                let name = v.get_symbol();
                if v.get_wildcard_level() == 0 {
                    return Err(exceptions::PyTypeError::new_err(
                        "Only wildcards can be restricted.",
                    ));
                }

                Ok(PythonPatternRestriction {
                    condition: (name, WildcardRestriction::IsLiteralWildcard(name)).into(),
                })
            }
            _ => Err(exceptions::PyTypeError::new_err(
                "Only wildcards can be restricted.",
            )),
        }
    }

    /// Test if the expression is of a certain type.
    ///
    /// Parameters
    /// ----------
    /// atom_type: AtomType
    ///     The atom type to test or require.
    pub fn is_type(&self, atom_type: PythonAtomType) -> PythonCondition {
        PythonCondition {
            condition: Condition::Yield(Relation::IsType(
                self.expr.to_pattern(),
                match atom_type {
                    PythonAtomType::Num => AtomType::Num,
                    PythonAtomType::Var => AtomType::Var,
                    PythonAtomType::Add => AtomType::Add,
                    PythonAtomType::Mul => AtomType::Mul,
                    PythonAtomType::Pow => AtomType::Pow,
                    PythonAtomType::Fn => AtomType::Fun,
                },
            )),
        }
    }

    /// Compare structural equality, or exact values for scalar numbers. Use .eq() for a Condition.
    #[gen_stub(override_return_type(type_repr = "bool"))]
    fn __eq__(
        &self,
        #[gen_stub(override_type(type_repr = "object"))] other: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        condition::expression_compare(self, other, CompareOp::Eq)
    }

    /// Construct a deferred equality Condition for solve, matching, or Transformers.
    /// Predicate evaluation compares substituted expressions structurally, with exact-value equality for scalar numbers.
    pub fn eq(&self, other: ConvertibleToOpenPattern) -> PyResult<PythonCondition> {
        Ok(condition::relation(
            self.expr.to_pattern(),
            other.to_pattern()?.expr,
            CompareOp::Eq,
        ))
    }

    /// Compare structural inequality, or exact values for scalar numbers. Use .ne() for a Condition.
    #[gen_stub(override_return_type(type_repr = "bool"))]
    fn __ne__(
        &self,
        #[gen_stub(override_type(type_repr = "object"))] other: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        condition::expression_compare(self, other, CompareOp::Ne)
    }

    /// Construct a deferred disequality Condition for solve, matching, or Transformers.
    /// Predicate evaluation compares substituted expressions structurally, with exact-value equality for scalar numbers.
    pub fn ne(&self, other: ConvertibleToOpenPattern) -> PyResult<PythonCondition> {
        Ok(condition::relation(
            self.expr.to_pattern(),
            other.to_pattern()?.expr,
            CompareOp::Ne,
        ))
    }

    /// Construct a deferred mathematical less-than Condition.
    #[gen_stub(override_return_type(type_repr = "Condition"))]
    fn __lt__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        condition::expression_compare(self, other, CompareOp::Lt)
    }

    /// Construct a deferred mathematical less-than-or-equal Condition.
    #[gen_stub(override_return_type(type_repr = "Condition"))]
    fn __le__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        condition::expression_compare(self, other, CompareOp::Le)
    }

    /// Construct a deferred mathematical greater-than Condition.
    #[gen_stub(override_return_type(type_repr = "Condition"))]
    fn __gt__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        condition::expression_compare(self, other, CompareOp::Gt)
    }

    /// Construct a deferred mathematical greater-than-or-equal Condition.
    #[gen_stub(override_return_type(type_repr = "Condition"))]
    fn __ge__(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        condition::expression_compare(self, other, CompareOp::Ge)
    }

    /// Compare the internal structural order, returning -1, 0, or 1.
    /// This is not a mathematical inequality and may change between versions.
    pub fn compare_structure(&self, other: PythonExpression) -> i8 {
        match self.expr.as_view().cmp(&other.expr.as_view()) {
            std::cmp::Ordering::Less => -1,
            std::cmp::Ordering::Equal => 0,
            std::cmp::Ordering::Greater => 1,
        }
    }

    /// Create a pattern restriction that passes when the wildcard is smaller than `other`.
    /// If the matched wildcard is not a number, the pattern fails.
    ///
    /// When the option `cmp_any_atom` is set to `True`, this function compares atoms
    /// of any type. The result depends on the internal ordering and may change between
    /// different Symbolica versions.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x_ = S('x_')
    /// >>> f = S('f')
    /// >>> e = f(1)*f(2)*f(3)
    /// >>> e = e.replace(f(x_), 1, x_.req_lt(2))
    ///
    /// Parameters
    /// ----------
    /// other: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The value that the match is compared against.
    /// cmp_any_atom: bool
    ///     Whether the comparison may be satisfied by any atom in the expression instead of only the whole match.
    #[pyo3(signature =(other, cmp_any_atom = false))]
    pub fn req_lt(
        &self,
        other: ConvertibleToExpression,
        cmp_any_atom: bool,
    ) -> PyResult<PythonPatternRestriction> {
        req_cmp!(self, other, cmp_any_atom, is_lt)
    }

    /// Create a pattern restriction that passes when the wildcard is greater than `other`.
    /// If the matched wildcard is not a number, the pattern fails.
    ///
    /// When the option `cmp_any_atom` is set to `True`, this function compares atoms
    /// of any type. The result depends on the internal ordering and may change between
    /// different Symbolica versions.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x_ = S('x_')
    /// >>> f = S('f')
    /// >>> e = f(1)*f(2)*f(3)
    /// >>> e = e.replace(f(x_), 1, x_.req_gt(2))
    ///
    /// Parameters
    /// ----------
    /// other: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The value that the match is compared against.
    /// cmp_any_atom: bool
    ///     Whether the comparison may be satisfied by any atom in the expression instead of only the whole match.
    #[pyo3(signature =(other, cmp_any_atom = false))]
    pub fn req_gt(
        &self,
        other: ConvertibleToExpression,
        cmp_any_atom: bool,
    ) -> PyResult<PythonPatternRestriction> {
        req_cmp!(self, other, cmp_any_atom, is_gt)
    }

    /// Create a pattern restriction that passes when the wildcard is smaller than or equal to `other`.
    /// If the matched wildcard is not a number, the pattern fails.
    ///
    /// When the option `cmp_any_atom` is set to `True`, this function compares atoms
    /// of any type. The result depends on the internal ordering and may change between
    /// different Symbolica versions.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x_ = S('x_')
    /// >>> f = S('f')
    /// >>> e = f(1)*f(2)*f(3)
    /// >>> e = e.replace(f(x_), 1, x_.req_le(2))
    ///
    /// Parameters
    /// ----------
    /// other: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The value that the match is compared against.
    /// cmp_any_atom: bool
    ///     Whether the comparison may be satisfied by any atom in the expression instead of only the whole match.
    #[pyo3(signature =(other, cmp_any_atom = false))]
    pub fn req_le(
        &self,
        other: ConvertibleToExpression,
        cmp_any_atom: bool,
    ) -> PyResult<PythonPatternRestriction> {
        req_cmp!(self, other, cmp_any_atom, is_le)
    }

    /// Create a pattern restriction that passes when the wildcard is greater than or equal to `other`.
    /// If the matched wildcard is not a number, the pattern fails.
    ///
    /// When the option `cmp_any_atom` is set to `True`, this function compares atoms
    /// of any type. The result depends on the internal ordering and may change between
    /// different Symbolica versions.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x_ = S('x_')
    /// >>> f = S('f')
    /// >>> e = f(1)*f(2)*f(3)
    /// >>> e = e.replace(f(x_), 1, x_.req_ge(2))
    ///
    /// Parameters
    /// ----------
    /// other: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The value that the match is compared against.
    /// cmp_any_atom: bool
    ///     Whether the comparison may be satisfied by any atom in the expression instead of only the whole match.
    #[pyo3(signature =(other, cmp_any_atom = false))]
    pub fn req_ge(
        &self,
        other: ConvertibleToExpression,
        cmp_any_atom: bool,
    ) -> PyResult<PythonPatternRestriction> {
        req_cmp!(self, other, cmp_any_atom, is_ge)
    }

    /// Restrict a wildcard using a callback receiving its matched expression.
    /// Return `True` to accept, `False` to reject, or `None` when undecidable.
    /// A returned `Condition` is evaluated explicitly and may also be undecidable.
    /// Unknown decisions stay unknown under negation and do not complete a match.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x_ = S('x_')
    /// >>> f = S('f')
    /// >>> e = f(1)*f(2)*f(3)
    /// >>> e = e.replace(f(x_), 1, x_.req(lambda m: m == 2 or m == 3))
    ///
    /// Parameters
    /// ----------
    /// filter_fn: Callable[[Expression], bool | None | Condition]
    ///     A callback deciding whether the wildcard value is accepted.
    pub fn req(
        &self,
        #[gen_stub(override_type(
            type_repr = "typing.Callable[[Expression], bool | None | Condition]"
        ))]
        filter_fn: Py<PyAny>,
    ) -> PyResult<PythonPatternRestriction> {
        // Capture behind an `Arc`, so that cloning the restriction does not require
        // the thread to be attached.
        let filter_fn = Arc::new(filter_fn);
        let id = match self.expr.as_view() {
            AtomView::Var(v) => {
                let name = v.get_symbol();
                if v.get_wildcard_level() == 0 {
                    return Err(exceptions::PyTypeError::new_err(
                        "Only wildcards can be restricted.",
                    ));
                }
                name
            }
            _ => {
                return Err(exceptions::PyTypeError::new_err(
                    "Only wildcards can be restricted.",
                ));
            }
        };

        Ok(PythonPatternRestriction {
            condition: PatternRestriction::MatchStack(Box::new(move |stack| {
                let Some(matched) = stack.get(id) else {
                    return ConditionResult::Inconclusive;
                };
                let data: PythonExpression = matched.to_atom().into();
                condition::report_match_callback_result(Python::attach(|py| {
                    let result = filter_fn.call1(py, (data,))?;
                    condition::match_callback_decision(result.bind(py))
                }))
            }))
            .into(),
        })
    }

    /// Create a pattern restriction that passes when the wildcard is smaller than another wildcard.
    /// If the matched wildcards are not a numbers, the pattern fails.
    ///
    /// When the option `cmp_any_atom` is set to `True`, this function compares atoms
    /// of any type. The result depends on the internal ordering and may change between
    /// different Symbolica versions.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x_, y_ = S('x_', 'y_')
    /// >>> f = S('f')
    /// >>> e = f(1,2)
    /// >>> e = e.replace(f(x_,y_), 1, x_.req_cmp_lt(y_))
    ///
    /// Parameters
    /// ----------
    /// other: Expression
    ///     The expression that the match is compared against.
    /// cmp_any_atom: bool
    ///     Whether the comparison may be satisfied by any atom in the expression instead of only the whole match.
    #[pyo3(signature =(other, cmp_any_atom = false))]
    pub fn req_cmp_lt(
        &self,
        other: PythonExpression,
        cmp_any_atom: bool,
    ) -> PyResult<PythonPatternRestriction> {
        req_wc_cmp!(self, other, cmp_any_atom, is_lt)
    }

    /// Create a pattern restriction that passes when the wildcard is greater than another wildcard.
    /// If the matched wildcards are not a numbers, the pattern fails.
    ///
    /// When the option `cmp_any_atom` is set to `True`, this function compares atoms
    /// of any type. The result depends on the internal ordering and may change between
    /// different Symbolica versions.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x_, y_ = S('x_', 'y_')
    /// >>> f = S('f')
    /// >>> e = f(1,2)
    /// >>> e = e.replace(f(x_,y_), 1, x_.req_cmp_gt(y_))
    ///
    /// Parameters
    /// ----------
    /// other: Expression
    ///     The expression that the match is compared against.
    /// cmp_any_atom: bool
    ///     Whether the comparison may be satisfied by any atom in the expression instead of only the whole match.
    #[pyo3(signature =(other, cmp_any_atom = false))]
    pub fn req_cmp_gt(
        &self,
        other: PythonExpression,
        cmp_any_atom: bool,
    ) -> PyResult<PythonPatternRestriction> {
        req_wc_cmp!(self, other, cmp_any_atom, is_gt)
    }

    /// Create a pattern restriction that passes when the wildcard is smaller than or equal to another wildcard.
    /// If the matched wildcards are not a numbers, the pattern fails.
    ///
    /// When the option `cmp_any_atom` is set to `True`, this function compares atoms
    /// of any type. The result depends on the internal ordering and may change between
    /// different Symbolica versions.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x_, y_ = S('x_', 'y_')
    /// >>> f = S('f')
    /// >>> e = f(1,2)
    /// >>> e = e.replace(f(x_,y_), 1, x_.req_cmp_le(y_))
    ///
    /// Parameters
    /// ----------
    /// other: Expression
    ///     The expression that the match is compared against.
    /// cmp_any_atom: bool
    ///     Whether the comparison may be satisfied by any atom in the expression instead of only the whole match.
    #[pyo3(signature =(other, cmp_any_atom = false))]
    pub fn req_cmp_le(
        &self,
        other: PythonExpression,
        cmp_any_atom: bool,
    ) -> PyResult<PythonPatternRestriction> {
        req_wc_cmp!(self, other, cmp_any_atom, is_le)
    }

    /// Create a pattern restriction that passes when the wildcard is greater than or equal to another wildcard.
    /// If the matched wildcards are not a numbers, the pattern fails.
    ///
    /// When the option `cmp_any_atom` is set to `True`, this function compares atoms
    /// of any type. The result depends on the internal ordering and may change between
    /// different Symbolica versions.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x_, y_ = S('x_', 'y_')
    /// >>> f = S('f')
    /// >>> e = f(1,2)
    /// >>> e = e.replace(f(x_,y_), 1, x_.req_cmp_ge(y_))
    ///
    /// Parameters
    /// ----------
    /// other: Expression
    ///     The expression that the match is compared against.
    /// cmp_any_atom: bool
    ///     Whether the comparison may be satisfied by any atom in the expression instead of only the whole match.
    #[pyo3(signature =(other, cmp_any_atom = false))]
    pub fn req_cmp_ge(
        &self,
        other: PythonExpression,
        cmp_any_atom: bool,
    ) -> PyResult<PythonPatternRestriction> {
        req_wc_cmp!(self, other, cmp_any_atom, is_ge)
    }

    /// Restrict two wildcards using a callback receiving their matched expressions.
    /// The callback runs only once both wildcards have values.
    /// Return `True` to accept, `False` to reject, or `None` when undecidable.
    /// A returned `Condition` is evaluated explicitly and may also be undecidable.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x_, y_ = S('x_', 'y_')
    /// >>> f = S('f')
    /// >>> e = f(1)*f(2)*f(3)
    /// >>> e = e.replace(f(x_)*f(y_), 1, x_.req_cmp(y_, lambda m1, m2: m1 + m2 == 4))
    ///
    /// Parameters
    /// ----------
    /// other: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The other operand to combine or compare with.
    /// cmp_fn: Callable[[Expression, Expression], bool | None | Condition]
    ///     The comparison callback applied to the matched values.
    pub fn req_cmp(
        &self,
        other: PythonExpression,
        #[gen_stub(override_type(
            type_repr = "typing.Callable[[Expression, Expression], bool | None | Condition]"
        ))]
        cmp_fn: Py<PyAny>,
    ) -> PyResult<PythonPatternRestriction> {
        // Capture behind an `Arc`, so that cloning the restriction does not require
        // the thread to be attached.
        let cmp_fn = Arc::new(cmp_fn);
        let id = match self.expr.as_view() {
            AtomView::Var(v) => {
                let name = v.get_symbol();
                if v.get_wildcard_level() == 0 {
                    return Err(exceptions::PyTypeError::new_err(
                        "Only wildcards can be restricted.",
                    ));
                }
                name
            }
            _ => {
                return Err(exceptions::PyTypeError::new_err(
                    "Only wildcards can be restricted.",
                ));
            }
        };

        let other_id = match other.expr.as_view() {
            AtomView::Var(v) => {
                let name = v.get_symbol();
                if v.get_wildcard_level() == 0 {
                    return Err(exceptions::PyTypeError::new_err(
                        "Only wildcards can be restricted.",
                    ));
                }
                name
            }
            _ => {
                return Err(exceptions::PyTypeError::new_err(
                    "Only wildcards can be restricted.",
                ));
            }
        };

        Ok(PythonPatternRestriction {
            condition: PatternRestriction::MatchStack(Box::new(move |stack| {
                let (Some(left), Some(right)) = (stack.get(id), stack.get(other_id)) else {
                    return ConditionResult::Inconclusive;
                };
                let data1: PythonExpression = left.to_atom().into();
                let data2: PythonExpression = right.to_atom().into();
                condition::report_match_callback_result(Python::attach(|py| {
                    let result = cmp_fn.call1(py, (data1, data2))?;
                    condition::match_callback_decision(result.bind(py))
                }))
            }))
            .into(),
        })
    }

    /// Create an iterator over all sub-atoms in the expression.
    fn __iter__(slf: PyRef<'_, Self>) -> PyResult<PythonAtomIterator> {
        match slf.expr.as_view() {
            AtomView::Add(_) | AtomView::Mul(_) | AtomView::Fun(_) | AtomView::Pow(_) => {}
            x => {
                return Err(exceptions::PyValueError::new_err(format!(
                    "Non-iterable type: {}",
                    x
                )));
            }
        };

        Ok(PythonAtomIterator::from_expr(slf.into()))
    }

    /// Iterator over all terms in the expression.
    pub fn terms(slf: PyRef<'_, Self>) -> PythonAtomIterator {
        PythonAtomIterator::term_iter(slf.into())
    }

    /// Map the transformations to every term in the expression.
    /// The execution happens in parallel using `n_cores`.
    ///
    /// Examples
    /// --------
    /// >>> x, x_ = S('x', 'x_')
    /// >>> e = (1+x)**2
    /// >>> r = e.map(T().expand().replace(x, 6))
    /// >>> print(r)
    ///
    /// Parameters
    /// ----------
    /// op: Transformer
    ///     The transformations to apply.
    /// n_cores: int, optional
    ///     The number of CPU cores used for parallel execution.
    /// stats_to_file: str, optional
    ///     If set, the output of the `stats` transformer will be written to a file in JSON format.
    #[pyo3(signature = (op, n_cores = None, stats_to_file = None))]
    pub fn map(
        &self,
        op: PythonTransformer,
        py: Python,
        n_cores: Option<usize>,
        stats_to_file: Option<String>,
    ) -> PyResult<PythonExpression> {
        let state = if let Some(stats_to_file) = stats_to_file {
            let file = File::create(stats_to_file).map_err(|e| {
                exceptions::PyIOError::new_err(format!(
                    "Could not create file for transformer statistics: {e}",
                ))
            })?;
            TransformerState {
                stats_export: Some(Arc::new(Mutex::new(BufWriter::new(file)))),
                ..Default::default()
            }
        } else {
            TransformerState::default()
        };

        // release the GIL as Python functions may be called from
        // within the term mapper
        let failure = Mutex::new(None);
        let failure_ref = &failure;
        let r = detach(py, move || {
            self.expr.as_view().map_terms(
                |x| {
                    if failure_ref.lock().unwrap().is_some() {
                        return Atom::Zero;
                    }
                    let mut out = Atom::default();
                    Workspace::get_local().with(|ws| {
                        if let Err(error) =
                            Transformer::execute_chain(x, &op.chain, ws, &state, &mut out)
                        {
                            failure_ref.lock().unwrap().get_or_insert(error);
                            out = Atom::Zero;
                        }
                    });
                    out
                },
                n_cores.unwrap_or(1),
            )
        });

        if let Some(error) = failure.into_inner().unwrap() {
            return Err(match error {
                TransformerError::Interrupt => {
                    exceptions::PyKeyboardInterrupt::new_err("Interrupted by user")
                }
                TransformerError::ValueError(message) => exceptions::PyValueError::new_err(message),
            });
        }
        Ok(r.into())
    }

    /// Set the coefficient ring to contain the variables in the `vars` list.
    /// This will move all variables into a rational polynomial function.
    ///
    /// Parameters
    /// ----------
    /// vars: List[Expression]
    ///     A list of variables
    pub fn set_coefficient_ring(&self, vars: Vec<PythonExpression>) -> PyResult<PythonExpression> {
        let mut var_map: Vec<PolyVariable> = vec![];
        for v in vars {
            var_map.push(
                v.expr
                    .try_into()
                    .map_err(|e: String| exceptions::PyValueError::new_err(e.to_string()))?,
            );
        }

        let b = self.expr.as_view().set_coefficient_ring(&Arc::new(var_map));

        Ok(b.into())
    }

    /// Expand the expression. Optionally, expand in `var` only. `var` can be a variable or a function.
    /// If it is a variable, any function with that variable name is also expanded in.
    /// To expand in multiple functions at the same time, wrap them in a function with the same symbol first,
    /// using a match and replace, and then expand in that function.
    ///
    /// Using `via_poly=True` may give a significant speedup for large expressions.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x, y, f, g = S('x', 'y', 'f', 'g')
    /// >>> e = (f(1) + g(2))*(f(3) + (y+1)**2)
    /// >>> print(e.expand(f))
    ///
    /// yields `f(1)*f(3)+f(3)*g(2)+(1+y)^2*f(1)+(1+y)^2*g(2)`.
    ///
    /// Parameters
    /// ----------
    /// var: Expression | None
    ///     The variable to expand with respect to. If omitted, expand all variables.
    /// via_poly: bool | None
    ///     Whether the operation should use an intermediate polynomial representation.
    #[pyo3(signature = (var = None, via_poly = None))]
    pub fn expand(
        &self,
        var: Option<ConvertibleToExpression>,
        via_poly: Option<bool>,
        py: Python,
    ) -> PyResult<PythonExpression> {
        if let Some(var) = var {
            let e = var.to_expression();

            if matches!(e.expr, Atom::Var(_) | Atom::Fun(_)) {
                if via_poly.unwrap_or(false) {
                    let b = detach(py, || {
                        self.expr
                            .as_view()
                            .expand_via_poly::<i16>(Some(e.expr.as_view()))
                    });
                    Ok(b.into())
                } else {
                    let b = detach(py, || self.expr.as_view().expand_in(e.expr.as_view()));
                    Ok(b.into())
                }
            } else {
                Err(exceptions::PyValueError::new_err(
                    "Expansion must be done wrt an indeterminate",
                ))
            }
        } else if via_poly.unwrap_or(false) {
            let b = detach(py, || self.expr.as_view().expand_via_poly::<i16>(None));
            Ok(b.into())
        } else {
            let b = detach(py, || self.expr.as_view().expand());
            Ok(b.into())
        }
    }

    /// Distribute numbers in the expression, for example:
    /// `2*(x+y)` -> `2*x+2*y`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> x, y = S('x', 'y')
    /// >>> e = 3*(x+y)*(4*x+5*y)
    /// >>> print(e.expand_num())
    ///
    /// yields
    ///
    /// ```log
    /// (3*x+3*y)*(4*x+5*y)
    /// ```
    pub fn expand_num(&self) -> PythonExpression {
        self.expr.expand_num().into()
    }

    /// Collect terms involving the same power of the indeterminate(s) `x`.
    /// Return the list of key-coefficient pairs and the remainder that matched no key.
    ///
    /// Both the key (the quantity collected in) and its coefficient can be mapped using
    /// `key_map` and `coeff_map` respectively.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x, y = S('x', 'y')
    /// >>> e = 5*x + x * y + x**2 + 5
    /// >>>
    /// >>> print(e.collect(x))  # x^2+x*(y+5)+5
    /// >>> from symbolica import *
    /// >>> x, y = S('x', 'y')
    /// >>> var, coeff = S('var', 'coeff')
    /// >>> e = 5*x + x * y + x**2 + 5
    /// >>>
    /// >>> print(e.collect(x, key_map=lambda x: var(x), coeff_map=lambda x: coeff(x)))
    ///
    /// yields `var(1)*coeff(5)+var(x)*coeff(y+5)+var(x^2)*coeff(1)`.
    ///
    /// Parameters
    /// ----------
    /// *x: Expression
    ///     The variable(s) or function(s) to collect terms in
    /// key_map
    ///     A function to be applied to the quantity collected in
    /// coeff_map
    ///     A function to be applied to the coefficient
    #[pyo3(signature = (*x, key_map = None, coeff_map = None))]
    pub fn collect(
        &self,
        x: &Bound<'_, PyTuple>,
        #[gen_stub(override_type(
            type_repr = "typing.Optional[typing.Callable[[Expression], Expression]]"
        ))]
        key_map: Option<Py<PyAny>>,
        #[gen_stub(override_type(
            type_repr = "typing.Optional[typing.Callable[[Expression], Expression]]"
        ))]
        coeff_map: Option<Py<PyAny>>,
    ) -> PyResult<PythonExpression> {
        if x.is_empty() {
            return Err(exceptions::PyValueError::new_err(
                "No variable or function specified",
            ));
        }

        let mut xs = vec![];
        for a in x {
            if let Ok(r) = a.extract::<PythonExpression>() {
                if matches!(r.expr, Atom::Var(_) | Atom::Fun(_)) {
                    xs.push(r.expr);
                } else {
                    return Err(exceptions::PyValueError::new_err(
                        "Collect must be done wrt a variable or function",
                    ));
                }
            } else {
                return Err(exceptions::PyValueError::new_err(
                    "Collect must be done wrt a variable or function",
                ));
            }
        }

        let xs = Arc::new(xs);
        let b = if key_map.is_none() && coeff_map.is_none() {
            self.expr.collect_multiple::<i16>(&xs)
        } else {
            let key_map_fn: Box<dyn Fn(AtomView, &mut Settable<'_, Atom>)> =
                if let Some(key_map) = key_map {
                    Box::new(move |key, out| {
                        match Python::attach(|py| -> PyResult<PythonExpression> {
                            let key: PythonExpression = key.to_owned().into();

                            Ok(key_map
                                .call(py, (key,), None)?
                                .extract::<PythonExpression>(py)?)
                        }) {
                            Ok(value) => **out = value.expr,
                            Err(err) => {
                                error!("Python collect key_map callback failed: {err}");
                                **out = key.to_owned();
                            }
                        }
                    })
                } else {
                    Box::new(|_, _| {})
                };

            let coeff_map_fn: Box<dyn Fn(AtomView, &mut Settable<'_, Atom>)> =
                if let Some(coeff_map) = coeff_map {
                    Box::new(move |coeff, out| {
                        match Python::attach(|py| -> PyResult<PythonExpression> {
                            let coeff: PythonExpression = coeff.to_owned().into();

                            Ok(coeff_map
                                .call(py, (coeff,), None)?
                                .extract::<PythonExpression>(py)?)
                        }) {
                            Ok(value) => **out = value.expr,
                            Err(err) => {
                                error!("Python collect coeff_map callback failed: {err}");
                                **out = coeff.to_owned();
                            }
                        }
                    })
                } else {
                    Box::new(|_, _| {})
                };

            self.expr.collect_multiple_mapped::<i16>(
                &xs,
                key_map_fn.as_ref(),
                coeff_map_fn.as_ref(),
            )
        };

        Ok(b.into())
    }

    /// Collect terms involving the same power of variables or functions with the name `x`.
    ///
    /// Both the *key* (the quantity collected in) and its coefficient can be mapped using
    /// `key_map` and `coeff_map` respectively.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> x, f = S('x', 'f')
    /// >>> e = f(1,2) + x*f(1,2)
    /// >>>
    /// >>> print(e.collect_symbol(f))  # (1+x)*f(1,2)
    /// Parameters
    /// ----------
    /// x: Expression
    ///     The symbol to collect in
    /// key_map
    ///     A function to be applied to the quantity collected in
    /// coeff_map
    ///     A function to be applied to the coefficient
    #[pyo3(signature = (x, key_map = None, coeff_map = None))]
    pub fn collect_symbol(
        &self,
        x: PythonExpression,
        #[gen_stub(override_type(
            type_repr = "typing.Optional[typing.Callable[[Expression], Expression]]"
        ))]
        key_map: Option<Py<PyAny>>,
        #[gen_stub(override_type(
            type_repr = "typing.Optional[typing.Callable[[Expression], Expression]]"
        ))]
        coeff_map: Option<Py<PyAny>>,
    ) -> PyResult<PythonExpression> {
        let Some(x) = x.expr.get_symbol() else {
            return Err(exceptions::PyValueError::new_err(
                "Collect must be done wrt a variable or function",
            ));
        };

        let b = if key_map.is_none() && coeff_map.is_none() {
            self.expr.collect_symbol::<i16>(x)
        } else {
            let key_map_fn: Box<dyn Fn(AtomView, &mut Settable<'_, Atom>)> =
                if let Some(key_map) = key_map {
                    Box::new(move |key, out| {
                        match Python::attach(|py| -> PyResult<PythonExpression> {
                            let key: PythonExpression = key.to_owned().into();

                            Ok(key_map
                                .call(py, (key,), None)?
                                .extract::<PythonExpression>(py)?)
                        }) {
                            Ok(value) => **out = value.expr,
                            Err(err) => {
                                error!("Python collect_symbol key_map callback failed: {err}");
                                **out = key.to_owned();
                            }
                        }
                    })
                } else {
                    Box::new(|_, _| {})
                };

            let coeff_map_fn: Box<dyn Fn(AtomView, &mut Settable<'_, Atom>)> =
                if let Some(coeff_map) = coeff_map {
                    Box::new(move |coeff, out| {
                        match Python::attach(|py| -> PyResult<PythonExpression> {
                            let coeff: PythonExpression = coeff.to_owned().into();

                            Ok(coeff_map
                                .call(py, (coeff,), None)?
                                .extract::<PythonExpression>(py)?)
                        }) {
                            Ok(value) => **out = value.expr,
                            Err(err) => {
                                error!("Python collect_symbol coeff_map callback failed: {err}");
                                **out = coeff.to_owned();
                            }
                        }
                    })
                } else {
                    Box::new(|_, _| {})
                };

            self.expr
                .collect_symbol_mapped::<i16>(x, key_map_fn.as_ref(), coeff_map_fn.as_ref())
        };

        Ok(b.into())
    }

    /// Collect common factors from (nested) sums.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> e = E('x*(x+y*x+x^2+y*(x+x^2))')
    /// >>> e.collect_factors()
    ///
    /// yields
    ///
    /// ```log
    /// v1^2*(1+v1+v2+v2*(1+v1))
    /// ```
    pub fn collect_factors(&self) -> PythonExpression {
        self.expr.collect_factors().into()
    }

    /// Iteratively extract the minimal common powers of an indeterminate `v` for every term that contains `v`
    /// and continue to the next indeterminate in `variables`.
    /// This is a generalization of Horner's method for polynomials.
    ///
    /// If no variables are provided, a heuristically determined variable ordering is used
    /// that minimizes the number of operations.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> expr = E('v1 + v1*v2 + 2 v1*v2*v3 + v1^2 + v1^3*y + v1^4*z')
    /// >>> collected = expr.collect_horner([S('v1'), S('v2')])
    ///
    /// yields `v1*(1+v1*(1+v1*(v1*z+y))+v2*(1+2*v3))`.
    #[pyo3(signature = (vars=None))]
    pub fn collect_horner(
        &self,
        vars: Option<Vec<PythonExpression>>,
    ) -> PyResult<PythonExpression> {
        if let Some(vars) = vars {
            let vars: Vec<_> = vars
                .into_iter()
                .map(|e| Indeterminate::try_from(e.expr))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?;
            Ok(self.expr.collect_horner(Some(&vars)).into())
        } else {
            Ok(self.expr.collect_horner::<Indeterminate>(None).into())
        }
    }

    /// Collect numerical factors by removing the numerical content from additions.
    /// For example, `-2*x + 4*x^2 + 6*x^3` will be transformed into `-2*(x - 2*x^2 - 3*x^3)`.
    ///
    /// The first argument of the addition is normalized to a positive quantity.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>>
    /// >>> x, y = S('x', 'y')
    /// >>> e = (-3*x+6*y)(2*x+2*y)
    /// >>> print(e.collect_num())
    ///
    /// yields
    ///
    /// ```log
    /// -6*(x-2*y)*(x+y)
    /// ```
    pub fn collect_num(&self) -> PythonExpression {
        self.expr.collect_num().into()
    }

    /// Collect terms that have the same numerical coefficient.
    /// For example, `2*x + 2*x^2 + x^3` will be transformed into `2*(x+x^2)+x^3`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>>
    /// >>> x = S('x')
    /// >>> e = 2*x + 2*x**2 + x**3
    /// >>> print(e.collect_by_coefficient())
    ///
    /// yields
    ///
    /// ```log
    /// x^3+2*(x+x^2)
    /// ```
    pub fn collect_by_coefficient(&self) -> PythonExpression {
        self.expr.collect_by_coefficient().into()
    }

    /// Collect terms involving the literal occurrence of `x`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> x, y = S('x', 'y')
    /// >>> e = 5*x + x * y + x**2 + y*x**2
    /// >>> print(e.coefficient(x**2))
    ///
    /// yields
    ///
    /// ```
    /// y + 1
    /// ```
    ///
    /// Parameters
    /// ----------
    /// x: Expression
    ///     The variable whose coefficient should be extracted.
    pub fn coefficient(&self, x: ConvertibleToExpression) -> PythonExpression {
        let r = self.expr.coefficient(x.to_expression().expr.as_view());
        r.into()
    }

    /// Collect terms involving the same power of `x`, where `x` are variables or functions.
    /// Return the list of key-coefficient pairs.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> x, y = S('x', 'y')
    /// >>> e = 5*x + x * y + x**2 + 5
    /// >>>
    /// >>> for a in e.coefficient_list(x):
    /// >>>     print(a[0], a[1])
    ///
    /// yields
    /// ```
    /// x y+5
    /// x^2 1
    /// 1 5
    /// ```
    ///
    /// Parameters
    /// ----------
    /// x: Expression
    ///     The variables whose coefficient exponents should be listed.
    #[pyo3(signature = (*x,))]
    pub fn coefficient_list(
        &self,
        x: Bound<'_, PyTuple>,
    ) -> PyResult<Vec<(PythonExpression, PythonExpression)>> {
        if x.is_empty() {
            return Err(exceptions::PyValueError::new_err(
                "No variable or function specified",
            ));
        }

        let mut xs = vec![];
        for a in x {
            if let Ok(r) = a.extract::<PythonExpression>() {
                if matches!(r.expr, Atom::Var(_) | Atom::Fun(_)) {
                    xs.push(r.expr);
                } else {
                    return Err(exceptions::PyValueError::new_err(
                        "Collect must be done wrt a variable or function",
                    ));
                }
            } else {
                return Err(exceptions::PyValueError::new_err(
                    "Collect must be done wrt a variable or function",
                ));
            }
        }

        let list = self.expr.coefficient_list::<i16>(&xs);

        let py_list: Vec<_> = list
            .into_iter()
            .map(|e| (e.0.to_owned().into(), e.1.into()))
            .collect();

        Ok(py_list)
    }

    /// Derive the expression w.r.t the variable `x`.
    ///
    /// Parameters
    /// ----------
    /// x: Expression
    ///     The variable with respect to which to differentiate.
    pub fn derivative(&self, x: ConvertibleToExpression) -> PyResult<PythonExpression> {
        let id = if let AtomView::Var(x) = x.to_expression().expr.as_view() {
            x.get_symbol()
        } else {
            return Err(exceptions::PyValueError::new_err(
                "Derivative must be taken wrt a variable",
            ));
        };

        let b = self.expr.derivative(id);

        Ok(b.into())
    }

    /// Series expand in `x` around `expansion_point`, including powers through
    /// `depth / depth_denom`. The remainder starts at `Series.get_absolute_order()`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> p = E('cos(x)/(x+1)')
    /// >>> print(p.series(S('x'), 0, 3))
    ///
    /// yields `1-x+1/2*x^2-1/2*x^3+𝒪(x^4)`
    ///
    /// Parameters
    /// ----------
    ///
    /// x : Expression
    ///     The variable to expand in.
    /// expansion_point : Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The point around which to expand.
    /// depth : int
    ///     The depth of the expansion.
    /// depth_denom : int, optional
    ///     The denominator of the depth (for a rational depth), by default 1.
    /// depth_is_absolute : bool, optional
    ///     If `True`, `depth` is the absolute depth in `x`; if `False`, `depth` is the
    ///     relative to the lowest order encountered in the expression.
    #[pyo3(signature = (x, expansion_point, depth, depth_denom = 1, depth_is_absolute = true))]
    pub fn series(
        &self,
        x: PythonExpression,
        expansion_point: ConvertibleToExpression,
        depth: i64,
        depth_denom: i64,
        depth_is_absolute: bool,
    ) -> PyResult<PythonSeries> {
        let id: crate::atom::Indeterminate = x.expr.try_into().map_err(|_| {
            exceptions::PyValueError::new_err(format!(
                "Series expansion must be done wrt a variable"
            ))
        })?;

        let depth = if depth_is_absolute {
            crate::poly::series::SeriesDepth::absolute((depth, depth_denom))
        } else {
            crate::poly::series::SeriesDepth::relative((depth, depth_denom))
        };

        let result =
            match self
                .expr
                .series(id, expansion_point.to_expression().expr.as_view(), depth)
            {
                Ok(s) => Ok(PythonSeries { series: s }),
                Err(e) => Err(exceptions::PyValueError::new_err(e.to_string())),
            };
        result
    }

    /// Integrate the expression with respect to `x`.
    ///
    /// If the integral cannot be completely solved, the best-effort result is
    /// returned and may contain an unevaluated integral.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x = S('x')
    /// >>> e = 1/(x**2+1)
    /// >>> print(e.integrate(x))  # atan(x)
    ///
    /// Parameters
    /// ----------
    /// x: Expression
    ///     The variable with respect to which to integrate.
    pub fn integrate(&self, py: Python, x: PythonExpression) -> PyResult<PythonExpression> {
        let Some(x) = x.expr.get_symbol() else {
            return Err(exceptions::PyValueError::new_err(
                "Integration must be done with respect to a variable",
            ));
        };

        let functions = PYTHON_INTEGRATION.get().map_err(|error| match error {
            ExtensionError::MissingImplementation { .. } => {
                exceptions::PyNotImplementedError::new_err(
                    "No symbolic integration backend is linked into this Symbolica build",
                )
            }
            error => error.into(),
        })?;
        let result = detach(py, || (functions.integrate)(&self.expr, x));
        Ok(match result {
            Ok(result) | Err(result) => result.into(),
        })
    }

    /// Integrate the expression and return the result, an overview of the steps, and each individual transformation step.
    /// Steps are ordered from the outer transformation to recursively solved
    /// subintegrals.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x = S('x')
    /// >>> e = x/(1+x)
    /// >>> result, overview, steps = e.integrate_with_steps(x)
    /// >>> print(overview)
    ///
    /// yields
    ///
    /// ```log
    /// ∫ x/(1+x) dx = ∫ 1-1/(1+x) dx
    ///     ∫ 1-1/(1+x) dx = ∫ 1 dx+∫ 1/(-1-x) dx
    ///         ∫ 1 dx = x
    ///         ∫ -1/(1+x) dx = -log(1+x)
    ///     = x-log(1+x)
    /// ```
    ///
    /// Parameters
    /// ----------
    /// x: Expression
    ///     The variable with respect to which to integrate.
    pub fn integrate_with_steps(
        &self,
        py: Python,
        x: PythonExpression,
    ) -> PyResult<(PythonExpression, String, Vec<PythonIntegrationStep>)> {
        let Some(x) = x.expr.get_symbol() else {
            return Err(exceptions::PyValueError::new_err(
                "Integration must be done with respect to a variable",
            ));
        };

        let functions = PYTHON_INTEGRATION.get().map_err(|error| match error {
            ExtensionError::MissingImplementation { .. } => {
                exceptions::PyNotImplementedError::new_err(
                    "No symbolic integration backend is linked into this Symbolica build",
                )
            }
            error => error.into(),
        })?;
        let (result, overview, steps) =
            detach(py, || (functions.integrate_with_steps)(&self.expr, x));
        Ok((
            match result {
                Ok(result) | Err(result) => result.into(),
            },
            overview,
            steps,
        ))
    }

    /// Compute a partial fraction decomposition in the specified variables.
    ///
    /// A single variable uses univariate partial fractioning. Multiple variables
    /// use multivariate partial fractioning in the chosen variables. With no
    /// arguments, the expression is decomposed in all variables. Multivariate
    /// decomposition computes a Groebner basis and may be expensive.
    ///
    ///
    /// Examples
    /// --------
    ///
    /// >>> p = E('1/((x+y)*(x^2+x*y+1)(x+1))')
    /// >>> print(p.apart(S('x')))
    ///
    /// Multivariate partial fractioning:
    /// >>> p = E('(2y-x)/(y*(x+y)*(y-x))')
    /// >>> print(p.apart())
    ///
    /// yields `3/2*y^-1*(x+y)^-1+1/2*y^-1*(-x+y)^-1`
    ///
    /// Multivariate partial fractioning in chosen variables:
    /// >>> p = E('(2*y-x)/(y*(x+z*y)*(y-x))')
    /// >>> print(p.apart(S('x'), S('y')))
    ///
    /// Parameters
    /// ----------
    /// variables: Expression
    ///     No variables for decomposition in all variables, one variable for
    ///     univariate decomposition, or multiple chosen variables for
    ///     multivariate decomposition.
    #[pyo3(signature = (*variables))]
    pub fn apart(
        &self,
        #[gen_stub(override_type(type_repr = "Expression"))] variables: &Bound<'_, PyTuple>,
    ) -> PyResult<PythonExpression> {
        let py = variables.py();
        if variables.is_empty() {
            return Ok(detach(py, || self.expr.as_view().apart_multivariate(&[])).into());
        }

        if variables.len() == 1 {
            let x = variables.get_item(0)?.extract::<PythonExpression>()?;
            return if let Some(r) = x.expr.get_symbol() {
                Ok(detach(py, || self.expr.apart(r)).into())
            } else {
                Err(exceptions::PyValueError::new_err(
                    "Univariate partial fraction decomposition must be done with respect to a symbol",
                ))
            };
        }

        let variables = variables
            .iter()
            .map(|variable| -> PyResult<_> {
                let variable = variable.extract::<PythonExpression>()?;
                Indeterminate::try_from(variable.expr).map_err(exceptions::PyValueError::new_err)
            })
            .collect::<PyResult<Vec<_>>>()?;

        Ok(detach(py, || self.expr.as_view().apart_multivariate(&variables)).into())
    }

    /// Write the expression over a common denominator.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> p = E('v1^2/2+v1^3/v4*v2+v3/(1+v4)')
    /// >>> print(p.together())
    pub fn together(&self, py: Python) -> PyResult<PythonExpression> {
        Ok(detach(py, || self.expr.together()).into())
    }

    /// Cancel common factors between numerators and denominators.
    /// Any non-canceling parts of the expression will not be rewritten.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> p = E('1+(y+1)^10*(x+1)/(x^2+2x+1)')
    /// >>> print(p.cancel())
    /// 1+(y+1)**10/(x+1)
    pub fn cancel(&self, py: Python) -> PyResult<PythonExpression> {
        Ok(detach(py, || self.expr.cancel()).into())
    }

    /// Factor the expression over the rationals, over the complex rationals, or
    /// over an algebraic number field generated by `extension`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import Expression
    /// >>> p = E('(6 + x)/(7776 + 6480*x + 2160*x^2 + 360*x^3 + 30*x^4 + x^5)')
    /// >>> print(p.factor())
    /// (x+6)**-4
    /// >>> E("x^2-2").factor(extension=[E("sqrt(2)")])
    ///
    /// Parameters
    /// ----------
    /// complex: bool
    ///     If `True`, factor over the complex rationals.
    /// extension: Sequence[Expression] | None
    ///     Algebraic generators to adjoin. Algebraic numbers already present
    ///     in the expression define the initial field.
    #[pyo3(signature = (complex = false, extension = None))]
    pub fn factor(
        &self,
        complex: bool,
        extension: Option<Vec<ConvertibleToExpression>>,
        py: Python,
    ) -> PyResult<PythonExpression> {
        if let Some(extension) = extension {
            let mut generators = extension
                .into_iter()
                .map(|generator| generator.to_expression().expr)
                .collect::<Vec<_>>();
            if complex {
                generators.push(Atom::i());
            }
            detach(py, || self.expr.factor_in_extension(&generators))
                .map(Into::into)
                .map_err(exceptions::PyValueError::new_err)
        } else {
            Ok(detach(py, || {
                if complex {
                    self.expr.factor_complex()
                } else {
                    self.expr.factor()
                }
            })
            .into())
        }
    }

    /// Convert the expression to a polynomial, optionally, with the variables and the ordering specified in `vars`.
    /// All non-polynomial elements will be converted to new independent variables.
    ///
    /// The coefficients will be converted to finite field elements modulo `modulus`.
    /// If on top a `power` is provided, for example `(2, a)`, the polynomial will be converted to the Galois field
    /// `GF(modulus^2)` where `a` is the variable of the minimal polynomial of the field.
    ///
    /// If a `minimal_poly` is provided, the Galois field will be created with `minimal_poly` as the minimal polynomial.
    ///
    /// Set `extensions` to an empty sequence to automatically place algebraic
    /// coefficients in a common number field. Additional generators in the
    /// sequence are adjoined to that field. When `extensions` is `None`,
    /// algebraic expressions such as `sqrt(2)` remain independent polynomial
    /// variables, preserving the default behavior.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import E, S
    /// >>> x = S('x')
    /// >>> default = E('x+sqrt(2)').to_polynomial()
    /// >>> sqrt_2_is_a_variable = E('sqrt(2)') in default.get_variables()
    /// >>> automatic = E('x+sqrt(2)').to_polynomial(extensions=[])
    /// >>> automatic.get_variables() == [x]
    /// True
    ///
    /// Parameters
    /// ----------
    /// modulus: int
    ///     The modulus that defines the finite field.
    /// power: tuple[int, Expression] | None
    ///     The extension degree and generator that define the finite field.
    /// minimal_poly: Polynomial | None
    ///     The minimal polynomial that defines the algebraic extension.
    /// vars: Sequence[Expression] | None
    ///     The variables treated as polynomial variables, in the given order.
    /// extensions: Sequence[Expression] | None
    ///     If set, automatically construct an algebraic number field and
    ///     adjoin the supplied generators. An empty sequence enables automatic
    ///     discovery without adjoining additional generators.
    #[gen_stub(skip)]
    #[pyo3(signature = (modulus = None, power = None, minimal_poly = None, vars = None, *, extensions = None))]
    pub fn to_polynomial(
        &self,
        modulus: Option<u64>,
        mut power: Option<(u16, Symbol)>,
        minimal_poly: Option<PythonPolynomial>,
        vars: Option<Vec<PythonExpression>>,
        extensions: Option<Vec<ConvertibleToExpression>>,
        py: Python,
    ) -> PyResult<Py<PyAny>> {
        let mut var_map: Vec<PolyVariable> = vec![];
        if let Some(vm) = vars {
            for v in vm {
                var_map.push(
                    v.expr
                        .try_into()
                        .map_err(|e: String| exceptions::PyValueError::new_err(e.to_string()))?,
                );
            }
        }

        let var_map = if var_map.is_empty() {
            None
        } else {
            Some(Arc::new(var_map))
        };

        if let Some(extensions) = extensions {
            if modulus.is_some() || power.is_some() || minimal_poly.is_some() {
                return Err(exceptions::PyValueError::new_err(
                    "extensions cannot be combined with modulus, power, or minimal_poly",
                ));
            }

            let generators = extensions
                .into_iter()
                .map(|generator| generator.to_expression().expr)
                .collect::<Vec<_>>();
            let mut context = AlgebraicContext::from_atom(self.expr.as_view())
                .map_err(exceptions::PyValueError::new_err)?;
            context
                .adjoin_generators(&generators)
                .map_err(exceptions::PyValueError::new_err)?;
            if !context.is_trivial() {
                let generator = context.field().generator();
                if let Some(atom) = context.atom_for_element(&generator)
                    && let Ok(variable) = PolyVariable::try_from(atom)
                {
                    context.rename_generator(variable);
                }
            }
            let poly = context
                .to_polynomial::<u16>(self.expr.as_view(), var_map)
                .map_err(exceptions::PyValueError::new_err)?;
            return PythonNumberFieldPolynomial { poly }.into_py_any(py);
        }

        if power.is_some() && modulus.is_none() {
            return Err(exceptions::PyValueError::new_err(
                "Extension field requires a modulus to be set",
            ));
        }

        let poly = minimal_poly.map(|x| x.poly);
        if let Some(p) = &poly {
            if p.nvars() != 1 {
                return Err(exceptions::PyValueError::new_err(
                    "Minimal polynomial must be a univariate polynomial",
                ));
            }

            if power.is_none() {
                if let PolyVariable::Symbol(name) = p.get_vars_ref()[0] {
                    power = Some((p.degree(0) as u16, name));
                } else {
                    return Err(exceptions::PyValueError::new_err(format!(
                        "Extension field polynomial {p} must have a symbol as a variable"
                    )));
                }
            }
        }

        if let Some(m) = modulus {
            if let Some((e, name)) = power {
                if let Some(p) = &poly {
                    if e != p.degree(0) {
                        return Err(exceptions::PyValueError::new_err(
                            "Extension field degree must match the minimal polynomial degree",
                        ));
                    }

                    if PolyVariable::Symbol(name) != p.get_vars_ref()[0] {
                        return Err(exceptions::PyValueError::new_err(
                            "Extension variable must be the same as the variable in the minimal polynomial",
                        ));
                    }

                    if m == 2 {
                        let p = p.map_coeff(|c| c.to_finite_field(&Z2), Z2);
                        if !p.is_irreducible() || e != p.degree(0) {
                            return Err(exceptions::PyValueError::new_err(
                                "Minimal polynomial must be irreducible and monic",
                            ));
                        }

                        let g = AlgebraicExtension::new(p);
                        PythonGaloisFieldPrimeTwoPolynomial {
                            poly: self
                                .expr
                                .try_to_polynomial(&Z2, var_map)
                                .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?
                                .to_number_field(&g),
                        }
                        .into_py_any(py)
                    } else {
                        let f = Zp64::new(m);
                        let p = p.map_coeff(|c| c.to_finite_field(&f), f.clone());
                        if !p.is_irreducible() || !f.is_one(&p.lcoeff()) || e != p.degree(0) {
                            return Err(exceptions::PyValueError::new_err(
                                "Minimal polynomial must be irreducible and monic",
                            ));
                        }

                        let g = AlgebraicExtension::new(p);
                        PythonGaloisFieldPolynomial {
                            poly: self
                                .expr
                                .try_to_polynomial(&f, var_map)
                                .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?
                                .to_number_field(&g),
                        }
                        .into_py_any(py)
                    }
                } else if m == 2 {
                    let g = AlgebraicExtension::galois_field(Z2, e as usize, name.into());
                    PythonGaloisFieldPrimeTwoPolynomial {
                        poly: self
                            .expr
                            .try_to_polynomial(&Z2, var_map)
                            .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?
                            .to_number_field(&g),
                    }
                    .into_py_any(py)
                } else {
                    let f = Zp64::new(m);
                    let g = AlgebraicExtension::galois_field(Zp64::new(m), e as usize, name.into());
                    PythonGaloisFieldPolynomial {
                        poly: self
                            .expr
                            .try_to_polynomial(&f, var_map)
                            .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?
                            .to_number_field(&g),
                    }
                    .into_py_any(py)
                }
            } else if m == 2 {
                PythonPrimeTwoPolynomial {
                    poly: self
                        .expr
                        .try_to_polynomial(&Z2, var_map)
                        .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?,
                }
                .into_py_any(py)
            } else {
                PythonFiniteFieldPolynomial {
                    poly: self
                        .expr
                        .try_to_polynomial(&Zp64::new(m), var_map)
                        .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?,
                }
                .into_py_any(py)
            }
            // FIXME: ignoring minimal poly!
        } else if let Some(p) = poly {
            if !p.is_irreducible() || !p.lcoeff().is_one() {
                return Err(exceptions::PyValueError::new_err(
                    "Minimal polynomial must be irreducible and monic",
                ));
            }

            let f = AlgebraicExtension::new(p);
            if f.poly().exponents == [0, 2] && f.poly().get_constant() == Rational::one() {
                // convert complex coefficients
                PythonNumberFieldPolynomial {
                    poly: self
                        .expr
                        .try_to_polynomial(&f, var_map)
                        .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?,
                }
                .into_py_any(py)
            } else {
                PythonNumberFieldPolynomial {
                    poly: self
                        .expr
                        .try_to_polynomial(&Q, var_map)
                        .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?
                        .to_number_field(&f),
                }
                .into_py_any(py)
            }
        } else {
            PythonPolynomial {
                poly: self
                    .expr
                    .try_to_polynomial(&Q, var_map)
                    .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?,
            }
            .into_py_any(py)
        }
    }

    /// Convert the expression to a rational polynomial, optionally, with the variable ordering specified in `vars`.
    /// The latter is useful if it is known in advance that more variables may be added in the future to the
    /// rational polynomial through composition with other rational polynomials.
    ///
    /// All non-rational polynomial parts are converted to new, independent variables.
    ///
    /// Examples
    /// --------
    /// >>> a = E('(1 + 3*x1 + 5*x2 + 7*x3 + 9*x4 + 11*x5 + 13*x6 + 15*x7)^2 - 1').to_rational_polynomial()
    /// >>> print(a)
    ///
    /// Parameters
    /// ----------
    /// vars: Sequence[Expression] | None
    ///     The variables treated as polynomial variables, in the given order.
    #[pyo3(signature = (vars = None))]
    pub fn to_rational_polynomial(
        &self,
        vars: Option<Vec<PythonExpression>>,
    ) -> PyResult<PythonRationalPolynomial> {
        let mut var_map: Vec<PolyVariable> = vec![];
        if let Some(vm) = vars {
            for v in vm {
                var_map.push(
                    v.expr
                        .try_into()
                        .map_err(|e: String| exceptions::PyValueError::new_err(e.to_string()))?,
                );
            }
        }

        let var_map = if var_map.is_empty() {
            None
        } else {
            Some(Arc::new(var_map))
        };

        let poly = self
            .expr
            .try_to_rational_polynomial(&Q, &Z, var_map)
            .map_err(|e| {
                exceptions::PyValueError::new_err(format!(
                    "Could not convert expression to rational polynomial: {e}",
                ))
            })?;

        Ok(PythonRationalPolynomial { poly })
    }

    /// Convert to a rational polynomial with a factorized denominator.
    /// The optional `vars` list sets the variable order.
    #[pyo3(signature = (vars = None))]
    pub fn to_factorized_rational_polynomial(
        &self,
        vars: Option<Vec<PolyVariable>>,
        py: Python<'_>,
    ) -> PyResult<PythonFactorizedRationalPolynomial> {
        let vars = vars.filter(|v| !v.is_empty()).map(Arc::new);
        let poly = detach(py, || {
            self.expr
                .try_to_factorized_rational_polynomial(&Q, &Z, vars)
        })
        .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?;
        Ok(PythonFactorizedRationalPolynomial { poly })
    }

    /// Return an iterator over the pattern `self` matching to `lhs`.
    /// Restrictions on the pattern can be supplied through `cond`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> x, x_ = S('x','x_')
    /// >>> f = S('f')
    /// >>> e = f(x)*f(1)*f(2)*f(3)
    /// >>> for match in e.match(f(x_)):
    /// >>>    for map in match:
    /// >>>        print(map[0],'=', map[1])
    #[pyo3(name = "match", signature = (lhs, cond = None, min_level=0, max_level=None, level_is_tree_depth = false, partial=true))]
    pub fn pattern_match(
        &self,
        lhs: ConvertibleToExpression,
        cond: Option<ConvertibleToPatternRestriction>,
        min_level: usize,
        max_level: Option<usize>,
        level_is_tree_depth: bool,
        partial: bool,
    ) -> PyResult<PythonMatchIterator> {
        let conditions = cond.map(|r| r.0).unwrap_or_default();
        let settings = MatchSettings {
            level_range: (min_level, max_level),
            level_is_tree_depth,
            partial,
            ..MatchSettings::default()
        };
        Ok(PythonMatchIterator::new(
            (
                lhs.to_expression().expr.to_pattern(),
                self.expr.clone(),
                conditions,
                settings,
            ),
            move |(lhs, target, res, settings)| {
                PatternAtomTreeIterator::new(lhs, target.as_view(), Some(res), Some(settings))
            },
        ))
    }

    /// Test whether the pattern is found in the expression.
    /// Restrictions on the pattern can be supplied through `cond`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> f = S('f')
    /// >>> if f(1).matches(f(2)):
    /// >>>    print('match')
    #[pyo3(signature = (lhs, cond = None, min_level=0, max_level=None, level_is_tree_depth = false, partial=true))]
    pub fn matches(
        &self,
        lhs: ConvertibleToExpression,
        cond: Option<ConvertibleToPatternRestriction>,
        min_level: usize,
        max_level: Option<usize>,
        level_is_tree_depth: bool,
        partial: bool,
    ) -> PyResult<PythonCondition> {
        let conditions = cond.map(|r| r.0).unwrap_or_default();
        let settings = MatchSettings {
            level_range: (min_level, max_level),
            level_is_tree_depth,
            partial,
            ..MatchSettings::default()
        };

        Ok(PythonCondition {
            condition: Condition::Yield(Relation::Matches(
                self.expr.to_pattern(),
                lhs.to_expression().expr.to_pattern(),
                conditions,
                settings,
            )),
        })
    }

    /// Return an iterator over the pattern `self` matching to `lhs`.
    /// Restrictions on the pattern can be supplied through `cond`.
    ///
    /// `min_level` and `max_level` specify the inclusive matching bounds.
    /// The first level is 0 and the level is increased when going into a function or one level deeper in the expression tree,
    /// depending on `level_is_tree_depth`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> x, x_ = S('x','x_')
    /// >>> f = S('f')
    /// >>> e = f(x)*f(1)*f(2)*f(3)
    /// >>> for match in e.match(f(x_)):
    /// >>>    for map in match:
    /// >>>        print(map[0],'=', map[1])
    ///
    /// Parameters
    /// ----------
    /// lhs: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ///     The expression to match against.
    /// cond: PatternRestriction | Condition | None
    ///     An additional restriction that a match or replacement must satisfy.
    /// min_level: int
    ///     The minimum level at which a match is allowed.
    /// max_level: int | None
    ///     The maximum level at which a match is allowed.
    /// level_is_tree_depth: bool
    ///     Whether levels should be measured by tree depth instead of function nesting.
    /// partial: bool
    ///     Whether matches are allowed inside larger expressions instead of only at the top level.
    #[pyo3(signature = (lhs, rhs, cond = None, min_level=0, max_level=None, level_is_tree_depth = false, partial=true, allow_new_wildcards_on_rhs = false))]
    pub fn replace_iter(
        &self,
        lhs: ConvertibleToExpression,
        rhs: ConvertibleToReplaceWith,
        cond: Option<ConvertibleToPatternRestriction>,
        min_level: usize,
        max_level: Option<usize>,
        level_is_tree_depth: bool,
        partial: bool,
        allow_new_wildcards_on_rhs: bool,
    ) -> PyResult<PythonReplaceIterator> {
        let conditions = cond.map(|r| r.0.clone()).unwrap_or_default();
        let settings = MatchSettings {
            level_range: (min_level, max_level),
            level_is_tree_depth,
            allow_new_wildcards_on_rhs,
            partial,
            ..MatchSettings::default()
        };

        let lhs = lhs.to_expression().expr.to_pattern();
        let rhs = rhs.to_replace_with()?;

        if !allow_new_wildcards_on_rhs {
            if let ReplaceWith::Pattern(p) = &rhs
                && let Some(w) = lhs.find_new_wildcard(p.borrow())
            {
                return Err(exceptions::PyTypeError::new_err(format!(
                    "Wildcard {} does not appear in pattern",
                    w.get_name()
                )));
            }
        }

        Ok(PythonReplaceIterator::new(
            (lhs, self.expr.clone(), rhs, conditions, settings),
            move |(lhs, target, rhs, res, settings)| {
                ReplaceIterator::new(
                    lhs,
                    target.as_view(),
                    rhs.clone(),
                    Some(res),
                    Some(settings),
                )
            },
        ))
    }

    /// Replace all subexpressions matching the pattern `pattern` by the right-hand side `rhs`.
    /// The right-hand side can be an expression with wildcards, a held expression (see :meth:`Expression.hold`) or
    /// a function that maps a dictionary of wildcards to an expression.
    ///
    /// Examples
    /// --------
    ///
    /// >>> x, w1_, w2_ = S('x','w1_','w2_')
    /// >>> f = S('f')
    /// >>> e = f(3,x)
    /// >>> r = e.replace(f(w1_,w2_), f(w1_ - 1, w2_**2), w1_ >= 1)
    /// >>> print(r)
    ///
    /// Parameters
    /// ----------
    /// pattern:
    ///     The pattern to match.
    /// rhs:
    ///     The right-hand side to replace the matched subexpression with. Can be a transformer, expression or a function that maps a dictionary of wildcards to an expression.
    /// cond: PatternRestriction | Condition, optional
    ///     Conditions on the pattern.
    /// non_greedy_wildcards: Sequence[Expression], optional
    ///     Wildcards that try to match as little as possible.
    /// min_level: int, optional
    ///     The minimum level at which the pattern is allowed to match. The first level is 0 and the level is increased when going into a function or one level deeper in the expression tree, depending on `level_is_tree_depth`.
    /// max_level: int | None, optional
    ///     The maximum level at which the pattern is allowed to match. `None` means no maximum.
    /// level_is_tree_depth: bool, optional
    ///     If set to `True`, the level is increased when going one level deeper in the expression tree.
    /// partial: bool, optional
    ///     If set to `True`, allow the pattern to match to a part of a term. For example, with `partial=True`, the pattern `x+y` matches to `x+2+y`.
    /// allow_new_wildcards_on_rhs: bool, optional
    ///     If set to `True`, allow wildcards that do not appear in the pattern on the right-hand side.
    /// rhs_cache_size: int, optional
    ///     Cache the first `rhs_cache_size` substituted patterns. If set to `None`, an internally determined cache size is used.
    ///     **Warning**: caching should be disabled (`rhs_cache_size=0`) if the right-hand side contains side effects, such as updating a global variable.
    /// repeat: bool, optional
    ///     If set to `True`, the entire operation will be repeated until there are no more matches.
    /// once: bool, optional
    ///     If set to `True`, only the first match will be replaced, instead of all non-overlapping matches.
    /// bottom_up: bool, optional
    ///     Replace deepest nested matches first instead of replacing the outermost matches first.
    ///     For example, replacing `f(x_)` with `x_^2` in `f(f(x))` would yield `f(x)^2` with the default settings and `f(x^2)` with bottom-up replacement.
    /// nested: bool, optional
    ///     Replace nested matches, starting from the deepest first and acting on the result of that replacement.
    ///     For example, replacing `f(x_)` with `x_^2` in `f(f(x))` would yield `f(x)^2` with the default settings and `f(x^2)^2` with nested replacement.
    #[pyo3(signature = (pattern, rhs, cond = None, non_greedy_wildcards = None, min_level=0, max_level=None, level_is_tree_depth = false, partial=true, allow_new_wildcards_on_rhs = false, rhs_cache_size = None, repeat = false, once = false, bottom_up = false, nested = false))]
    pub fn replace(
        &self,
        pattern: ConvertibleToExpression,
        rhs: ConvertibleToReplaceWith,
        cond: Option<ConvertibleToPatternRestriction>,
        non_greedy_wildcards: Option<Vec<PythonExpression>>,
        min_level: usize,
        max_level: Option<usize>,
        level_is_tree_depth: bool,
        partial: bool,
        allow_new_wildcards_on_rhs: bool,
        rhs_cache_size: Option<usize>,
        repeat: bool,
        once: bool,
        bottom_up: bool,
        nested: bool,
        py: Python,
    ) -> PyResult<PythonExpression> {
        let pattern = pattern.to_expression().expr.to_pattern();
        let rhs = &rhs.to_replace_with()?;

        let mut settings = MatchSettings::cached();

        if let Some(ngw) = non_greedy_wildcards {
            settings.non_greedy_wildcards = ngw
                .iter()
                .map(|x| match x.expr.as_view() {
                    AtomView::Var(v) => {
                        let name = v.get_symbol();
                        if v.get_wildcard_level() == 0 {
                            return Err(exceptions::PyTypeError::new_err(
                                "Only wildcards can be restricted.",
                            ));
                        }
                        Ok(name)
                    }
                    _ => Err(exceptions::PyTypeError::new_err(
                        "Only wildcards can be restricted.",
                    )),
                })
                .collect::<Result<_, _>>()?;
        }

        settings.level_range = (min_level, max_level);
        settings.partial = partial;
        settings.level_is_tree_depth = level_is_tree_depth;
        settings.allow_new_wildcards_on_rhs = allow_new_wildcards_on_rhs;

        if !allow_new_wildcards_on_rhs {
            if let ReplaceWith::Pattern(p) = rhs
                && let Some(w) = pattern.find_new_wildcard(p.borrow())
            {
                return Err(exceptions::PyTypeError::new_err(format!(
                    "Wildcard {} does not appear in pattern",
                    w.get_name()
                )));
            }
        }

        if let Some(rhs_cache_size) = rhs_cache_size {
            settings.rhs_cache_size = rhs_cache_size;
        }

        let cond = cond.map(|r| r.0);

        // Held transformers in the right-hand side may run Python callbacks on worker
        // threads, which deadlock if this thread keeps the GIL while it waits for them.
        let keep_gil = replacement_keeps_gil(Some(rhs), cond.as_ref());
        let out = detach_unless_callbacks(py, keep_gil, || {
            let mut expr_ref = self.expr.as_view();
            let mut out = RecycledAtom::new();
            let mut out2 = RecycledAtom::new();
            while expr_ref.replace_into(
                &pattern,
                rhs,
                cond.as_ref(),
                Some(&settings),
                ReplaceSettings {
                    once,
                    bottom_up,
                    nested,
                },
                &mut out,
            ) {
                if !repeat {
                    break;
                }

                std::mem::swap(&mut out, &mut out2);
                expr_ref = out2.as_view();
            }
            out.into_inner()
        });

        Ok(out.into())
    }

    /// Replace all atoms matching the patterns. See `replace` for more information.
    ///
    /// The entire operation can be repeated until there are no more matches using `repeat=True`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> x, y, f = S('x', 'y', 'f')
    /// >>> e = f(x,y)
    /// >>> r = e.replace_multiple([Replacement(x, y), Replacement(y, x)])
    /// >>> print(r)
    /// f(y,x)
    ///
    /// Parameters
    /// ----------
    /// replacements: Sequence[Replacement]
    ///     The list of replacements to apply.
    /// repeat: bool, optional
    ///     If set to `True`, the entire operation will be repeated until there are no more matches.
    #[pyo3(signature = (replacements, repeat = false, once = false, bottom_up = false, nested = false))]
    pub fn replace_multiple(
        &self,
        replacements: Vec<PythonReplacement>,
        repeat: bool,
        once: bool,
        bottom_up: bool,
        nested: bool,
        py: Python,
    ) -> PyResult<PythonExpression> {
        let reps = replacements
            .into_iter()
            .map(|x| x.replacement)
            .collect::<Vec<_>>();

        let settings = ReplaceSettings {
            once,
            bottom_up,
            nested,
        };

        // Held transformers may run Python callbacks on worker threads, see `replace`.
        let has_transformer = reps
            .iter()
            .any(|r| matches!(&r.rhs, ReplaceWith::Pattern(p) if pattern_has_transformer(p)));
        let keep_gil = !has_transformer
            && reps
                .iter()
                .any(|r| replacement_keeps_gil(Some(&r.rhs), r.conditions.as_ref()));
        let out = detach_unless_callbacks(py, keep_gil, || {
            let mut expr_ref = self.expr.as_view();
            let mut out = RecycledAtom::new();
            let mut out2 = RecycledAtom::new();
            while expr_ref.replace_multiple_into(&reps, settings, &mut out) {
                if !repeat {
                    break;
                }

                std::mem::swap(&mut out, &mut out2);
                expr_ref = out2.as_view();
            }
            out.into_inner()
        });

        Ok(out.into())
    }

    /// Replace all wildcards in the expression with the corresponding values in `replacements`.
    /// This function can be used to substitute the result from (see :meth:`Expression.match`)
    /// into its pattern.
    ///
    /// Examples
    /// --------
    ///
    /// >>> x, x_, f= S('x', 'x_', 'f')
    /// >>> e = 1 + x + f(2)
    /// >>> p = f(x_)
    /// >>> r = next(e.match(p))
    /// >>> p.replace_wildcards(r)
    /// f(2)
    ///
    /// Parameters
    /// ----------
    /// replacements: dict[Expression, Expression]
    ///     A map of wildcards to their replacements.
    pub fn replace_wildcards(
        &self,
        replacements: HashMap<PythonExpression, PythonExpression>,
    ) -> PyResult<PythonExpression> {
        let mut reps = HashMap::default();
        for (k, v) in replacements {
            let k = k.expr.as_view();
            let s = if let AtomView::Var(v) = k {
                if v.get_wildcard_level() == 0 {
                    return Err(exceptions::PyTypeError::new_err(
                        "Only wildcards can be replaced.",
                    ));
                }
                v.get_symbol()
            } else {
                return Err(exceptions::PyTypeError::new_err(
                    "Only wildcards can be replaced.",
                ));
            };
            reps.insert(s, v.expr);
        }

        let res = self
            .expr
            .to_pattern()
            .replace_wildcards(&reps)
            .map_err(|e| exceptions::PyValueError::new_err(e))?;

        Ok(res.into())
    }

    /// Find exact solutions to an equation or a system of equations.
    ///
    /// An expression represents an equation equal to zero; a list asks for solutions
    /// that satisfy every equation. The returned SolutionSet contains solution
    /// branches. Each branch maps solved variables directly to Expressions and may
    /// include conditions on when those assignments are valid.
    ///
    /// Examples
    /// --------
    /// Solve a linear system, then read an individual value or extract a dictionary:
    ///
    /// >>> from symbolica import Expression, S, Reals
    /// >>> x, y, a = S("x", "y", "a")
    /// >>> result = Expression.solve([x + y - 3, x - y - 1], [x, y])
    /// >>> result[0][x]
    /// 2
    /// >>> dict(result[0])
    /// {x: 2, y: 1}
    ///
    /// Use ``eq`` to write a right-hand side. Python ``==`` tests equality immediately
    /// instead of constructing an equation:
    ///
    /// >>> Expression.solve(x.eq(2), [x])[0][x]
    /// 2
    ///
    /// Nonlinear systems can have several solutions. Iterate over the result to
    /// collect them; their order is not guaranteed:
    ///
    /// >>> result = Expression.solve([x**2 + y**2 - 5, x*y - 2], [x, y])
    /// >>> len(result)
    /// 4
    /// >>> points = [dict(branch) for branch in result]
    /// >>> {x: 1, y: 2} in points
    /// True
    ///
    /// Solutions are complex by default. Choose Reals to keep only real solutions:
    ///
    /// >>> len(Expression.solve(x**2 + 1, [x]))
    /// 2
    /// >>> Expression.solve(x**2 + 1, [x], domain=Reals).is_empty()
    /// True
    /// >>> roots = Expression.solve(x**2 - 1, [x], domain=Reals)
    /// >>> {branch[x] for branch in roots} == {-1, 1}
    /// True
    ///
    /// A branch can describe a whole family. Free variables are omitted from its
    /// dictionary and are available through ``free_variables()``:
    ///
    /// >>> family = Expression.solve(x + y - 1, [x, y])
    /// >>> dict(family[0])
    /// {x: 1-y}
    /// >>> family[0].free_variables()
    /// [y]
    ///
    /// Symbols outside the variables list act as parameters. A symbolic answer may
    /// exclude some parameter values; inspect ``coverage_guard`` before substituting
    /// values. Excluded values may need to be solved separately:
    ///
    /// >>> result = Expression.solve(a*x - 1, [x])
    /// >>> result[0][x]
    /// 1/a
    /// >>> print(result.coverage_guard)
    /// a != 0
    ///
    /// Other restrictions stay with the branch. For example, a denominator must
    /// remain nonzero even when it no longer appears in the answer:
    ///
    /// >>> branch = Expression.solve(x/y, [x, y])[0]
    /// >>> dict(branch)
    /// {x: 0}
    /// >>> print(branch.conditions()[0])
    /// y != 0
    ///
    /// Parameters
    /// ----------
    /// system: Expression, Condition, bool, number, or sequence of these
    ///     Equation or equations to satisfy, written as expressions equal to zero
    ///     or using ``eq``. Supports polynomial and rational equations and some
    ///     equations involving rational powers. Inequalities and general Boolean
    ///     combinations are not supported. True and an empty list impose no
    ///     constraints; False has no solutions. Use exact coefficients, such as
    ///     ``Expression.parse("1/10")`` instead of the Python float ``0.1``.
    /// variables: Sequence[Expression]
    ///     Variables to solve for. Earlier variables are solved for preferentially,
    ///     leaving later ones free when possible. For ``x + y = 1``, ``[x, y]``
    ///     gives x = 1 - y; ``[y, x]`` gives y = 1 - x. Symbols outside this list
    ///     are parameters.
    /// domain: SolveDomain | None
    ///     Domain of variables and parameters: Complexes (default), Reals,
    ///     Rationals, or Integers. Symbol attributes, such as ``is_integer=True``,
    ///     can restrict individual symbols further. For example, Reals also treats
    ///     parameters as real for this solve, without changing their attributes.
    ///     Any domain restrictions that cannot be resolved remain in
    ///     ``branch.conditions()``.
    #[pyo3(signature = (system, variables, *, domain = None))]
    #[classmethod]
    pub fn solve(
        _cls: &Bound<'_, PyType>,
        system: ConvertibleToSolveInput,
        variables: Vec<PythonExpression>,
        domain: Option<PythonSolveDomain>,
    ) -> PyResult<PythonSolutionSet> {
        let domain = domain.unwrap_or(PythonSolveDomain::Complexes).into();
        let variables = variables.into_iter().map(|v| v.expr).collect::<Vec<_>>();
        let set = detach(_cls.py(), move || {
            let mut builder = Atom::solve(&system.equations).over(domain);
            builder.denominators = system.denominators;
            builder.wrt(&variables)
        })
        .map_err(solution::solve_error)?;
        Ok(PythonSolutionSet { set })
    }

    /// Find the root of an expression in `x` numerically over the reals using Newton's method.
    /// Use `init` as the initial guess for the root. This method uses the same precision as `init`.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> a = E("x^2-2").nsolve(
    /// ...     E("x"),
    /// ...     Decimal("1.000000000000000000000000000000000000000000000000000000000000000000000000"),
    /// ...     1e-74,
    /// ...     1000000,
    /// ... )
    ///
    /// Parameters
    /// ----------
    /// variable: Expression
    ///     The variable to solve for.
    /// init: Float | int | float | Decimal
    ///     The initial guess for Newton's method.
    /// prec: float
    ///     The absolute tolerance on the Newton step, independent of the scale of the expression.
    /// max_iterations: int
    ///     The maximum number of Newton iterations.
    #[gen_stub(override_return_type(type_repr = "Float"))]
    #[pyo3(signature =
        (variable,
        init,
        prec = 1e-4,
        max_iterations = 1000),
        )]
    pub fn nsolve(
        &self,
        variable: PythonExpression,
        init: PythonMultiPrecisionFloat,
        prec: f64,
        max_iterations: usize,
        py: Python,
    ) -> PyResult<Py<PyAny>> {
        let id: crate::atom::Indeterminate = variable.expr.try_into().map_err(|_| {
            exceptions::PyValueError::new_err(format!("Solve must be done wrt a variable"))
        })?;

        if init.0.prec() == 53 {
            let r = self
                .expr
                .nsolve::<F64, _>(id, init.0.to_f64().into(), prec.into(), max_iterations)
                .map_err(|e| {
                    exceptions::PyValueError::new_err(format!("Could not solve system: {e}"))
                })?;
            PythonMultiPrecisionFloat(Float::from(r.into_inner())).into_py_any(py)
        } else {
            PythonMultiPrecisionFloat(
                self.expr
                    .nsolve(id, init.0, prec.into(), max_iterations)
                    .map_err(|e| {
                        exceptions::PyValueError::new_err(format!("Could not solve system: {e}"))
                    })?,
            )
            .into_py_any(py)
        }
    }

    /// Find a common root of multiple expressions in `variables` numerically over the reals using Newton's method.
    /// Use `init` as the initial guess for the root. This method uses the same precision as `init`.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> a = Expression.nsolve_system(
    /// ...     [E("5x^2+x*y^2+sin(2y)^2 - 2"), E("exp(2x-y)+4y - 3")],
    /// ...     [S("x"), S("y")],
    /// ...     [Decimal("1.00000000000000000"), Decimal("1.00000000000000000")],
    /// ...     1e-20,
    /// ...     1000000,
    /// ... )
    ///
    /// Parameters
    /// ----------
    /// system: Sequence[Expression]
    ///     The equations or polynomials that define the system.
    /// variables: Sequence[Expression]
    ///     The variables to solve for, in order.
    /// init: Sequence[Float | int | float | Decimal]
    ///     The initial guess for Newton's method.
    /// prec: float
    ///     The absolute tolerance on each component of the Newton step, independent of the scale of the equations.
    /// max_iterations: int
    ///     The maximum number of Newton iterations.
    #[pyo3(signature =
        (system,
        variables,
        init,
        prec = 1e-4,
        max_iterations = 1000),
        )]
    #[classmethod]
    pub fn nsolve_system(
        _cls: &Bound<'_, PyType>,
        system: Vec<ConvertibleToExpression>,
        variables: Vec<PythonExpression>,
        init: Vec<PythonMultiPrecisionFloat>,
        prec: f64,
        max_iterations: usize,
    ) -> PyResult<Vec<PythonMultiPrecisionFloat>> {
        let system: Vec<_> = system.into_iter().map(|x| x.to_expression()).collect();
        let system_b: Vec<_> = system.iter().map(|x| x.expr.as_view()).collect();

        let mut vars = vec![];
        for v in variables {
            let id: crate::atom::Indeterminate = v.expr.try_into().map_err(|_| {
                exceptions::PyValueError::new_err(format!("Solve must be done wrt a variable"))
            })?;
            vars.push(id);
        }

        if init[0].0.prec() == 53 {
            let init: Vec<_> = init.into_iter().map(|x| x.0.to_f64().into()).collect();

            let res: Vec<F64> =
                AtomView::nsolve_system(&system_b, &vars, &init, prec.into(), max_iterations)
                    .map_err(|e| {
                        exceptions::PyValueError::new_err(format!("Could not solve system: {e}"))
                    })?;

            Ok(res
                .into_iter()
                .map(|x| Float::from(x.into_inner()).into())
                .collect())
        } else {
            let init: Vec<_> = init.into_iter().map(|x| x.0).collect();

            let res: Vec<Float> =
                AtomView::nsolve_system(&system_b, &vars, &init, prec.into(), max_iterations)
                    .map_err(|e| {
                        exceptions::PyValueError::new_err(format!("Could not solve system: {e}"))
                    })?;

            Ok(res
                .into_iter()
                .map(|x| PythonMultiPrecisionFloat(x))
                .collect())
        }
    }

    /// Evaluate the expression, using a map of all constants and user functions.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x, f = S('x', 'f')
    /// >>> e = E('cos(x)')*3 + f(2)
    /// >>> print(e.evaluate({x: 1, f(2): 4.}))
    ///
    /// Parameters
    /// ----------
    /// constants: dict[Expression, int | float | complex | Float | ComplexFloat | Decimal | tuple[Decimal, Decimal]]
    ///     The constant substitutions applied during evaluation.
    /// decimal_digit_precision: int | None
    ///     If omitted, evaluates at double precision and returns a complex.
    ///     If specified, sets the working precision in decimal digits and returns a ComplexFloat.
    #[pyo3(signature = (constants, decimal_digit_precision = None))]
    #[gen_stub(override_return_type(type_repr = "complex | ComplexFloat"))]
    pub fn evaluate(
        &self,
        py: Python,
        mut constants: HashMap<PythonExpression, PythonEvaluationValue>,
        decimal_digit_precision: Option<u32>,
    ) -> PyResult<Py<PyAny>> {
        // A root's polynomial is an unevaluated tag. Specialize its parameters
        // before numerical root isolation, preserving the bound polynomial variable.
        // Cache the value under the original root so other map keys keep their meaning.
        if self.expr.contains_symbol(crate::transcendental::root()) && !constants.is_empty() {
            let root_variable = crate::transcendental::root_var();
            let replacements: Vec<_> = constants
                .iter()
                .filter(|(k, v)| {
                    !k.expr.contains_symbol(root_variable)
                        && crate::domains::float::Scalar::is_finite(&v.0.0)
                })
                .map(|(k, v)| {
                    (
                        k.expr.clone(),
                        Atom::num(Complex::new(v.0.0.re.to_rational(), v.0.0.im.to_rational())),
                    )
                })
                .collect();
            let mut roots = Vec::new();
            self.expr.visitor(&mut |atom| {
                if constants.keys().any(|k| k.expr.as_view() == atom) {
                    return false;
                }
                if let AtomView::Fun(f) = atom
                    && f.get_symbol() == crate::transcendental::root()
                    && replacements
                        .iter()
                        .any(|(key, _)| atom.contains(key.as_view()))
                    && !roots.contains(&atom.to_owned())
                {
                    roots.push(atom.to_owned());
                }
                true
            });
            let prec = match decimal_digit_precision {
                Some(digits) => Float::decimal_digits_to_bits(digits as f64)
                    .map_err(exceptions::PyValueError::new_err)?,
                None => 53,
            };
            for root in roots {
                let specialized = root.as_view().replace_map_bottom_up(
                    |atom, _, out| {
                        if let Some((_, value)) =
                            replacements.iter().find(|(key, _)| key.as_view() == atom)
                        {
                            **out = value.clone();
                        }
                    },
                    true,
                );
                let empty: HashMap<Atom, Complex<Float>> = HashMap::default();
                // Leave failures to normal evaluation: this root may belong to
                // an unselected branch of `if`, whose arguments are evaluated lazily.
                if let Ok(value) = specialized.evaluate_with_prec(&empty, prec) {
                    constants.insert(
                        root.into(),
                        PythonEvaluationValue(PythonMultiPrecisionComplex(value)),
                    );
                }
            }
        }
        let Some(decimal_digit_precision) = decimal_digit_precision else {
            let constants: HashMap<AtomView, Complex<f64>> = constants
                .iter()
                .map(|(k, v)| (k.expr.as_view(), v.to_complex_f64()))
                .collect();

            let r = self.expr.evaluate(&constants).map_err(|e| {
                exceptions::PyValueError::new_err(format!("Could not evaluate expression: {e}"))
            })?;
            return PyComplex::from_doubles(py, r.re, r.im).into_py_any(py);
        };

        let prec = Float::decimal_digits_to_bits(decimal_digit_precision as f64)
            .map_err(exceptions::PyValueError::new_err)?;
        let constants: HashMap<AtomView, Complex<Float>> = constants
            .iter()
            .map(|(k, v)| (k.expr.as_view(), v.to_complex_float(prec)))
            .collect();

        let r = self
            .expr
            .evaluate_with_prec(&constants, prec)
            .map_err(|e| {
                exceptions::PyValueError::new_err(format!("Could not evaluate expression: {e}"))
            })?;
        PythonMultiPrecisionComplex(r).into_py_any(py)
    }

    /// Create an evaluator that can evaluate (nested) expressions in an optimized fashion.
    /// Function definitions can be provided with `functions`.
    /// All free parameters should be provided in the `params` list.
    ///
    /// If `KeyboardInterrupt` is triggered during the optimization, the optimization will stop and will yield the
    /// current best result.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x, y, z, pi, f, g = S('x', 'y', 'z', 'pi', 'f', 'g')
    /// >>>
    /// >>> e1 = E("x + pi + cos(x) + f(g(x+1), x*2)")
    /// >>> fd = E("y^2 + z^2*y^2")
    /// >>> gd = E("y + 5")
    /// >>>
    /// >>> ev = e1.evaluator(
    /// >>>     [x],
    /// >>>     functions=[
    /// >>>         FunctionDefinition(f, [y, z], fd, inlining="never"),
    /// >>>         FunctionDefinition(g, [y], gd),
    /// >>>     ],
    /// >>> )
    /// >>> res = ev.evaluate([[1.], [2.], [3.]])  # evaluate at x=1, x=2, x=3
    /// >>> print(res)
    ///
    /// The built-in `if` yields `x+1` when `y != 0` and `x+2` when `y == 0`:
    ///
    /// >>> E("if(y, x + 1, x + 2)").evaluator([S("x"), S("y")])
    ///
    /// Parameters
    /// ----------
    /// params: Sequence[Expression]
    ///     A list of free parameters.
    /// functions: Sequence[FunctionDefinition] = []
    ///     Function definitions available to the evaluator.
    /// iterations: int, optional
    ///     The number of Horner schemes to try.
    /// cpe_iterations: Optional[int], optional
    ///     The maximum number of common-pair elimination iterations. If `None`, continue until no more pairs are eliminated.
    /// n_cores: int, optional
    ///     The number of cores to use for the optimization.
    /// verbose: bool, optional
    ///     Print the progress of the optimization.
    /// jit_compile: bool, optional
    ///    If set to `True`, the optimized expression will be compiled using JIT compilation.
    ///    In WebAssembly builds, such as Pyodide, an evaluator that cannot be compiled to
    ///    WebAssembly is interpreted, with a `RuntimeWarning`.
    /// direct_translation: bool, optional
    ///    If set to `True`, the optimized expression will be directly constructed from atom manipulations without building a tree.
    /// jit_direct_translation: bool, optional
    ///    If set to `True`, JIT compilation directly translates Symbolica instructions to SymJIT IR.
    /// jit_optimization_level: int, optional
    ///    The optimization level to use for JIT compilation.
    /// jit_options: dict[str, str], optional
    ///    Additional options to pass to the JIT compiler.
    /// max_horner_scheme_variables: int, optional
    ///     The maximum number of variables in a Horner scheme.
    /// max_common_pair_cache_entries: int, optional
    ///     The maximum number of entries in the common pair cache.
    /// max_common_pair_distance: int, optional
    ///     The maximum distance between common pairs. Used when clearing cache entries.
    /// horner_use_cpe: bool, optional
    ///     If `False` (the default), rank Horner candidates using common-subexpression elimination only.
    ///     If `True`, also run common-pair elimination for each candidate; this can improve the selected scheme but is more expensive.
    ///     The selected scheme receives final common-pair elimination in either mode, controlled by `cpe_iterations`.
    #[pyo3(signature =
        (
        params,
        functions = Vec::default(),
        iterations = 1,
        cpe_iterations = None,
        n_cores = 4,
        verbose = false,
        jit_compile = true,
        direct_translation = true,
        jit_direct_translation = false,
        jit_optimization_level = 3,
        jit_options = HashMap::default(),
        max_horner_scheme_variables = 500,
        max_common_pair_cache_entries = 1_000_000,
        max_common_pair_distance = 100,
        horner_use_cpe = false),
        )]
    pub fn evaluator(
        &self,
        params: Vec<PythonExpression>,
        functions: Vec<PythonFunctionDefinition>,
        iterations: usize,
        cpe_iterations: Option<usize>,
        n_cores: usize,
        verbose: bool,
        jit_compile: bool,
        direct_translation: bool,
        jit_direct_translation: bool,
        jit_optimization_level: u8,
        jit_options: HashMap<String, String>,
        max_horner_scheme_variables: usize,
        max_common_pair_cache_entries: usize,
        max_common_pair_distance: usize,
        horner_use_cpe: bool,
        py: Python,
    ) -> PyResult<PythonExpressionEvaluator> {
        #[cfg(not(symbolica_jit))]
        let _ = (jit_direct_translation, jit_optimization_level, &jit_options);

        let mut fn_map = FunctionMap::new();

        for function in functions {
            function.register(&mut fn_map)?;
        }

        let abort_check = Box::new(move || {
            Python::attach(|py| {
                py.check_signals().map_err(|e| {
                    if verbose {
                        if e.is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>(py) {
                            crate::info!("Ctrl-c detected. Continuing to next optimization step.");
                        } else {
                            crate::warn!(
                                "Signal received: {:?}.  Continuing to next optimization step.",
                                e
                            );
                        }
                    }
                    ()
                })
            })
            .map(|_| false)
            .unwrap_or(true)
        });

        let settings = OptimizationSettings {
            horner_iterations: iterations,
            horner_use_cpe,
            cpe_iterations,
            n_cores,
            verbose: verbose.into(),
            abort_check: Some(abort_check),
            max_horner_scheme_variables,
            max_common_pair_cache_entries,
            max_common_pair_distance,
            direct_translation,
            ..OptimizationSettings::default()
        };

        let params: Vec<_> = params.iter().map(|x| x.expr.clone()).collect();

        let eval = detach(py, move || {
            self.expr
                .evaluator(&params)
                .function_map(fn_map)
                .optimization_settings(settings)
                .build()
        })
        .map_err(|e| {
            exceptions::PyValueError::new_err(format!("Could not create evaluator: {e}"))
        })?;

        #[cfg(symbolica_jit)]
        let mut jit_settings = JITCompilationSettings::new()
            .direct_translation(jit_direct_translation)
            .optimization_level(jit_optimization_level);
        #[cfg(symbolica_jit)]
        for (k, v) in jit_options {
            jit_settings = jit_settings.with_option(k, v);
        }

        #[allow(unused_mut)]
        let mut evaluator = PythonExpressionEvaluator::new(eval, jit_compile);
        #[cfg(symbolica_jit)]
        {
            evaluator.jit_settings = jit_settings;
        }
        Ok(evaluator)
    }

    /// Create an evaluator that can jointly evaluate (nested) expressions in an optimized fashion.
    /// See `Expression.evaluator()` for more information.
    ///
    /// Examples
    /// --------
    /// >>> from symbolica import *
    /// >>> x = S('x')
    /// >>> e1 = E("x^2 + 1")
    /// >>> e2 = E("x^2 + 2")
    /// >>> ev = Expression.evaluator_multiple([e1, e2], [x])
    ///
    /// will recycle the `x^2`
    ///
    /// Parameters
    /// ----------
    /// exprs: Sequence[Expression]
    ///     The expressions to compile into a joint evaluator.
    /// params: Sequence[Expression]
    ///     The evaluator parameters, in input order.
    /// functions: Sequence[FunctionDefinition]
    ///     Function definitions available to the evaluator.
    /// iterations: int
    ///     The number of Horner schemes to try.
    /// cpe_iterations: int | None
    ///     The maximum number of common-pair elimination iterations. If `None`, continue until no more pairs are eliminated.
    /// n_cores: int
    ///     The number of CPU cores used for parallel optimization.
    /// verbose: bool
    ///     Whether verbose output should be enabled.
    /// jit_compile: bool
    ///     Whether JIT compilation should be enabled. In WebAssembly builds, such as Pyodide, an
    ///     evaluator that cannot be compiled to WebAssembly is interpreted, with a `RuntimeWarning`.
    /// direct_translation: bool
    ///     Whether to prefer direct translation when compiling the evaluator.
    /// jit_direct_translation: bool
    ///     Whether to directly translate Symbolica instructions to SymJIT IR.
    /// jit_optimization_level: int
    ///     The optimization level to use for JIT compilation.
    /// jit_options: dict[str, str]
    ///     Additional options to pass to the JIT compiler.
    /// max_horner_scheme_variables: int
    ///     The maximum number of variables considered for Horner-scheme optimization.
    /// max_common_pair_cache_entries: int
    ///     The maximum number of common-subexpression pairs to cache.
    /// max_common_pair_distance: int
    ///     The maximum distance between factors when searching for common pairs.
    /// horner_use_cpe: bool
    ///     If `False` (the default), rank Horner candidates using common-subexpression elimination only.
    ///     If `True`, also run common-pair elimination for each candidate; this can improve the selected scheme but is more expensive.
    ///     The selected scheme receives final common-pair elimination in either mode, controlled by `cpe_iterations`.
    #[classmethod]
    #[pyo3(signature =
        (exprs,
        params,
        functions = Vec::default(),
        iterations = 1,
        cpe_iterations = None,
        n_cores = 4,
        verbose = false,
        jit_compile = true,
        direct_translation = true,
        jit_direct_translation = false,
        jit_optimization_level = 3,
        jit_options = HashMap::default(),
        max_horner_scheme_variables = 500,
        max_common_pair_cache_entries = 1_000_000,
        max_common_pair_distance = 100,
        horner_use_cpe = false)
    )]
    pub fn evaluator_multiple(
        _cls: &Bound<'_, PyType>,
        exprs: Vec<PythonExpression>,
        params: Vec<PythonExpression>,
        functions: Vec<PythonFunctionDefinition>,
        iterations: usize,
        cpe_iterations: Option<usize>,
        n_cores: usize,
        verbose: bool,
        jit_compile: bool,
        direct_translation: bool,
        jit_direct_translation: bool,
        jit_optimization_level: u8,
        jit_options: HashMap<String, String>,
        max_horner_scheme_variables: usize,
        max_common_pair_cache_entries: usize,
        max_common_pair_distance: usize,
        horner_use_cpe: bool,
        py: Python,
    ) -> PyResult<PythonExpressionEvaluator> {
        #[cfg(not(symbolica_jit))]
        let _ = (jit_direct_translation, jit_optimization_level, &jit_options);

        let mut fn_map = FunctionMap::new();

        for function in functions {
            function.register(&mut fn_map)?;
        }

        let abort_check = Box::new(move || {
            Python::attach(|py| {
                py.check_signals().map_err(|e| {
                    if verbose {
                        if e.is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>(py) {
                            crate::info!("Ctrl-c detected. Continuing to next optimization step.");
                        } else {
                            crate::warn!(
                                "Signal received: {:?}. Continuing to next optimization step.",
                                e
                            );
                        }
                    }
                    ()
                })
            })
            .map(|_| false)
            .unwrap_or(true)
        });

        let settings = OptimizationSettings {
            horner_iterations: iterations,
            horner_use_cpe,
            cpe_iterations,
            n_cores,
            verbose: verbose.into(),
            abort_check: Some(abort_check),
            max_horner_scheme_variables,
            max_common_pair_cache_entries,
            max_common_pair_distance,
            direct_translation,
            ..OptimizationSettings::default()
        };

        let params: Vec<_> = params.into_iter().map(|x| x.expr).collect();
        let exprs: Vec<_> = exprs.into_iter().map(|x| x.expr).collect();

        let eval = detach(py, move || {
            Atom::evaluator_multiple(&exprs, &params)
                .function_map(fn_map)
                .optimization_settings(settings)
                .build()
        })
        .map_err(|e| {
            exceptions::PyValueError::new_err(format!("Could not create evaluator: {e}"))
        })?;

        #[cfg(symbolica_jit)]
        let mut jit_settings = JITCompilationSettings::new()
            .direct_translation(jit_direct_translation)
            .optimization_level(jit_optimization_level);
        #[cfg(symbolica_jit)]
        for (k, v) in jit_options {
            jit_settings = jit_settings.with_option(k, v);
        }

        #[allow(unused_mut)]
        let mut evaluator = PythonExpressionEvaluator::new(eval, jit_compile);
        #[cfg(symbolica_jit)]
        {
            evaluator.jit_settings = jit_settings;
        }
        Ok(evaluator)
    }

    /// Canonize (products of) tensors in the expression by relabeling repeated indices.
    /// The tensors must be written as functions, with its indices as the arguments.
    /// Subexpressions, constants and open indices are supported.
    ///
    /// If the contracted indices are distinguishable (for example in their dimension),
    /// you can provide a group marker as the second element in the tuple of the index
    /// specification.
    /// This makes sure that an index will not be renamed to an index from a different group.
    ///
    /// Returns the canonical expression, as well as the external indices and ordered dummy indices
    /// appearing in the canonical expression.
    ///
    /// Examples
    /// --------
    /// >>> g = S('g', is_symmetric=True)
    /// >>> fc = S('fc', is_cyclesymmetric=True)
    /// >>> mu1, mu2, mu3, mu4, k1 = S('mu1', 'mu2', 'mu3', 'mu4', 'k1')
    /// >>> e = g(mu2, mu3)*fc(mu4, mu2, k1, mu4, k1, mu3)
    /// >>> (r, external, dummy) = e.canonize_tensors([(mu1, 0), (mu2, 0), (mu3, 0), (mu4, 0)])
    /// >>> print(r)
    ///
    /// yields `g(mu1, mu2)*fc(mu1, mu3, mu2, k1, mu3, k1)`.
    ///
    /// Parameters
    /// ----------
    /// contracted_indices: Sequence[tuple[Expression | int, Expression | int]]
    ///     The index patterns that should be treated as contracted, optionally grouped by a marker.
    fn canonize_tensors(
        &self,
        contracted_indices: Vec<(ConvertibleToExpression, ConvertibleToExpression)>,
    ) -> PyResult<(
        PythonExpression,
        Vec<(PythonExpression, PythonExpression)>,
        Vec<(PythonExpression, PythonExpression)>,
    )> {
        let contracted_indices = contracted_indices
            .into_iter()
            .map(|x| (x.0.to_expression().expr, x.1.to_expression().expr))
            .collect::<Vec<_>>();

        let r = self
            .expr
            .canonize_tensors(contracted_indices)
            .map_err(|e| {
                exceptions::PyValueError::new_err(format!("Could not canonize tensors: {e}"))
            })?;

        Ok((
            r.canonical_form.into(),
            r.external_indices
                .into_iter()
                .map(|(t, g)| (t.into(), g.into()))
                .collect(),
            r.dummy_indices
                .into_iter()
                .map(|(t, g)| (t.into(), g.into()))
                .collect(),
        ))
    }
}

/// A raplacement, which is a pattern and a right-hand side, with optional conditions and settings.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(from_py_object, name = "Replacement", module = "symbolica.core")]
#[derive(Clone)]
pub struct PythonReplacement {
    replacement: Replacement,
}

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonReplacement {
    #[pyo3(signature = (pattern, rhs, cond=None, non_greedy_wildcards=None, min_level=0, max_level=None, level_is_tree_depth=false, partial=true, allow_new_wildcards_on_rhs=false, rhs_cache_size=100))]
    #[new]
    pub fn new(
        pattern: ConvertibleToExpression,
        rhs: ConvertibleToReplaceWith,
        cond: Option<ConvertibleToPatternRestriction>,
        non_greedy_wildcards: Option<Vec<PythonExpression>>,
        min_level: usize,
        max_level: Option<usize>,
        level_is_tree_depth: bool,
        partial: bool,
        allow_new_wildcards_on_rhs: bool,
        rhs_cache_size: usize,
    ) -> PyResult<Self> {
        let pattern = pattern.to_expression().expr.to_pattern();
        let rhs = rhs.to_replace_with()?;

        let mut w = Vec::new();
        if let Some(ngw) = non_greedy_wildcards {
            w = ngw
                .iter()
                .map(|x| match x.expr.as_view() {
                    AtomView::Var(v) => {
                        let name = v.get_symbol();
                        if v.get_wildcard_level() == 0 {
                            return Err(exceptions::PyTypeError::new_err(
                                "Only wildcards can be restricted.",
                            ));
                        }
                        Ok(name)
                    }
                    _ => Err(exceptions::PyTypeError::new_err(
                        "Only wildcards can be restricted.",
                    )),
                })
                .collect::<Result<_, _>>()?;
        }

        if !allow_new_wildcards_on_rhs {
            if let ReplaceWith::Pattern(p) = &rhs
                && let Some(w) = pattern.find_new_wildcard(p.borrow())
            {
                return Err(exceptions::PyTypeError::new_err(format!(
                    "Wildcard {} does not appear in pattern",
                    w.get_name()
                )));
            }
        }

        Ok(Self {
            replacement: Replacement::new(pattern, rhs)
                .when(cond.map(|r| r.0).unwrap_or_default())
                .min_level(min_level)
                .max_level(max_level)
                .partial(partial)
                .level_is_tree_depth(level_is_tree_depth)
                .allow_new_wildcards_on_rhs(allow_new_wildcards_on_rhs)
                .rhs_cache_size(rhs_cache_size)
                .non_greedy_wildcards(w),
        })
    }

    #[getter]
    fn pattern(&self) -> PyResult<PythonExpression> {
        Ok(self
            .replacement
            .pat
            .to_atom()
            .map_err(|e| {
                exceptions::PyValueError::new_err(format!("Could not convert pattern to atom: {e}"))
            })?
            .into())
    }
}

#[cfg(feature = "python_stubgen")]
submit! {
PyMethodsInfo {
        struct_id: std::any::TypeId::of::<PythonExpression>,
        attrs: &[],
        getters: &[],
        setters: &[],
        file: "python.rs",
        line: line!(),
        column: column!(),
        methods: &[
            MethodInfo {
            name: "symbol",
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
                    type_info: || TypeInfo::unqualified("typing.Optional[typing.Callable[[typing.Sequence[complex]], complex] | dict[str, typing.Any]]"),
                },
                ParameterInfo {
                    name: "data",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || TypeInfo::unqualified("typing.Optional[str | int | Expression | bytes | list | dict]"),
                },
            ],
            r#type: MethodType::Class,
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


Define a linear and symmetric function:
>>> p1, p2, p3, p4 = S('p1', 'p2', 'p3', 'p4')
>>> dot = S('dot', is_symmetric=True, is_linear=True)
>>> e = dot(p2+2*p3,p1+3*p2-p3)
dot(p1,p2)+2*dot(p1,p3)+3*dot(p2,p2)-dot(p2,p3)+6*dot(p2,p3)-2*dot(p3,p3)

Define a custom normalization function:
>>> e = S('real_log', normalization=T().replace(E("x_(exp(x1_))"), E("x1_")))
>>> E("real_log(exp(x)) + real_log(5)")

Define a custom print function:
>>> def print_mu(mu: Expression, mode: PrintMode, **kwargs) -> str | None:
>>>     if mode == PrintMode.Latex:
>>>         if mu.get_type() == AtomType.Fn:
>>>             return "\\mu_{" + ",".join(a.format() for a in mu) + "}"
>>>         else:
>>>             return "\\mu"
>>> mu = S("mu", print=print_mu)
>>> expr = E("mu + mu(1,2)")
>>> print(expr.to_latex())

If the function returns `None`, the default print function is used.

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
tags: Sequence[str] | None
    A list of tags to associate with the symbol.
aliases: Sequence[str] | None
    A list of aliases to associate with the symbol.
normalization : Transformer | Callable[[Expression], Expression] | None
    A transformer or callable that is applied after every normalization. A callable
    receives the normalized function and returns its replacement. The symbol name
    cannot be used in a transformer, as this would define the symbol recursively;
    use a wildcard with the same attributes instead.
print : Print | Callable[..., str | Print | None] | dict[str | PrintMode, str] | None:
    Pass a static `Print` template or a function receiving the variable or call as its first argument.
    Return a string, a `Print` template with pageable children, or `None` for default printing.
    The custom print function takes in keyword arguments that are the same as the arguments of the `format` function.
    Alternatively, provide a dictionary mapping mode names (case-insensitive strings
    or `PrintMode` values) to strings, e.g. `{'latex': r'\overline{a}', PrintMode.Typst: '#overline(a)'}`.
    Values replace the entire variable or function call verbatim. Missing modes use default printing.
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
            is_async: false,
            deprecated: None,
            type_ignored: None,
            is_overload: true,
        },
            MethodInfo {
            name: "symbol",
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
                    type_info: || TypeInfo::unqualified("typing.Optional[typing.Callable[[typing.Sequence[complex]], complex] | dict[str, typing.Any]]"),
                },
                ParameterInfo {
                    name: "data",
                    kind: ParameterKind::KeywordOnly,
                    default: ParameterDefault::Expr(NONE_ARG),
                    type_info: || TypeInfo::unqualified("typing.Optional[str | int | Expression | bytes | list | dict]"),
                },
            ],
            r#type: MethodType::Class,
            r#return: || TypeInfo::unqualified("list[Expression]"),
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
is_scalar : bool | None
    Set to true if the symbol is a scalar. It will be moved out of linear functions.
is_real : bool | None
    Set to true if the symbol is a real number.
is_integer : bool | None
    Set to true if the symbol is an integer.
is_positive : bool | None
    Set to true if the symbol is a positive number.
tags: Sequence[str] | None
    A list of tags to associate with the symbol."#,
            is_async: false,
            deprecated: None,
            type_ignored: None,
            is_overload: true,
        }

          ],
    }
}

#[cfg(feature = "python_stubgen")]
submit! {
    PyMethodsInfo {
        struct_id: std::any::TypeId::of::<PythonExpression>,
        attrs: &[],
        getters: &[],
        setters: &[],
        file: "python.rs",
        line: line!(),
        column: column!(),
        methods: &[
            MethodInfo {
                name: "to_polynomial",
                parameters: &[
                    ParameterInfo {
                        name: "extensions",
                        kind: ParameterKind::KeywordOnly,
                        default: ParameterDefault::None,
                        type_info: || Vec::<ConvertibleToExpression>::type_input(),
                    },
                    ParameterInfo {
                        name: "vars",
                        kind: ParameterKind::KeywordOnly,
                        default: ParameterDefault::Expr(NONE_ARG),
                        type_info: || Option::<Vec<PythonExpression>>::type_input(),
                    },
                ],
                r#type: MethodType::Instance,
                r#return: || PythonNumberFieldPolynomial::type_output(),
                doc:
                r#"Convert the expression to a polynomial over an automatically constructed algebraic number field.

An empty `extensions` sequence discovers algebraic coefficients already in the
expression. Any supplied generators are adjoined to the discovered field.

Parameters
----------
extensions: Sequence[Expression]
    Additional algebraic generators to adjoin. Use an empty sequence for
    automatic discovery only.
vars: Sequence[Expression] | None
    The variables treated as polynomial variables, in the given order."#,
                is_async: false,
                deprecated: None,
                type_ignored: None,
                is_overload: true,
            },
            MethodInfo {
                name: "to_polynomial",
                parameters: &[
                    ParameterInfo {
                        name: "vars",
                        kind: ParameterKind::KeywordOnly,
                        default: ParameterDefault::Expr(NONE_ARG),
                        type_info: || Option::<Vec<PythonExpression>>::type_input(),
                    },
                    ParameterInfo {
                        name: "extensions",
                        kind: ParameterKind::KeywordOnly,
                        default: ParameterDefault::Expr(NONE_ARG),
                        type_info: TypeInfo::none,
                    },
                ],
                r#type: MethodType::Instance,
                r#return: || PythonPolynomial::type_output(),
                doc:
                r#"Convert the expression to a polynomial, optionally, with the variable ordering specified in `vars`.
All non-polynomial parts will be converted to new, independent variables.

Parameters
----------
vars: Sequence[Expression] | None
    The variables treated as polynomial variables, in the given order."#,
                is_async: false,
                deprecated: None,
                type_ignored: None,
                is_overload: true,
            },
            MethodInfo {
                name: "to_polynomial",
                parameters: &[
                    ParameterInfo {
                        name: "minimal_poly",
                        kind: ParameterKind::KeywordOnly,
                        default: ParameterDefault::None,
                        type_info: || PythonPolynomial::type_input(),
                    },
                    ParameterInfo {
                        name: "vars",
                        kind: ParameterKind::KeywordOnly,
                        default: ParameterDefault::Expr(NONE_ARG),
                        type_info: || Option::<Vec<PythonExpression>>::type_input(),
                    },
                    ParameterInfo {
                        name: "extensions",
                        kind: ParameterKind::KeywordOnly,
                        default: ParameterDefault::Expr(NONE_ARG),
                        type_info: TypeInfo::none,
                    },
                ],
                r#type: MethodType::Instance,
                r#return: || PythonNumberFieldPolynomial::type_output(),
                doc:
                r#"Convert the expression to a polynomial, optionally, with the variables and the ordering specified in `vars`.
All non-polynomial elements will be converted to new independent variables.

The coefficients will be converted to a number field with the minimal polynomial `minimal_poly`.
The minimal polynomial must be a monic, irreducible univariate polynomial.

Parameters
----------
minimal_poly: Polynomial
    The minimal polynomial that defines the algebraic extension.
vars: Sequence[Expression] | None
    The variables treated as polynomial variables, in the given order."#,
                is_async: false,
                deprecated: None,
                type_ignored: None,
                is_overload: true,
            },
             MethodInfo {
                name: "to_polynomial",
                parameters: &[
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
                    ParameterInfo {
                        name: "extensions",
                        kind: ParameterKind::KeywordOnly,
                        default: ParameterDefault::Expr(NONE_ARG),
                        type_info: TypeInfo::none,
                    },
                ],
                r#type: MethodType::Instance,
                r#return: || PythonFiniteFieldPolynomial::type_output(),
                doc:
                r#"Convert the expression to a polynomial, optionally, with the variables and the ordering specified in `vars`.
All non-polynomial elements will be converted to new independent variables.

The coefficients will be converted to finite field elements modulo `modulus`.
If on top a `power` is provided, for example `(2, a)`, the polynomial will be converted to the Galois field
`GF(modulus^2)` where `a` is the variable of the minimal polynomial of the field.

If a `minimal_poly` is provided, the Galois field will be created with `minimal_poly` as the minimal polynomial.

Parameters
----------
modulus: int
    The modulus that defines the finite field.
power: tuple[int, Expression] | None
    The extension degree and generator that define the finite field.
minimal_poly: Polynomial | None
    The minimal polynomial that defines the algebraic extension.
vars: Sequence[Expression] | None
    The variables treated as polynomial variables, in the given order."#,
                is_async: false,
                deprecated: None,
                type_ignored: None,
                is_overload: true,
            }
        ],
    }
}

#[cfg(feature = "python_stubgen")]
submit! {
    PyMethodsInfo {
        struct_id: std::any::TypeId::of::<PythonExpression>,
        attrs: &[],
        getters: &[],
        setters: &[],
        file: "python.rs",
        line: line!(),
        column: column!(),
        methods: &[
            MethodInfo {
                name: "__call__",
                parameters: &[
                    ParameterInfo {
                        name: "args",
                        kind: ParameterKind::VarPositional,
                        default: ParameterDefault::None,
                        type_info: || ConvertibleToExpression::type_input(),
                    },
                ],
                r#type: MethodType::Instance,
                r#return: || PythonExpression::type_output(),
                doc:
                r#"Create a Symbolica expression or transformer by calling the function with appropriate arguments.

Examples
-------
>>> x, f = S('x', 'f')
>>> e = f(3,x)
>>> print(e)  # f(3,x)

Parameters
----------
args: Expression | int | float | complex | Float | ComplexFloat | Decimal
    The arguments passed to the expression call."#,
                is_async: false,
                deprecated: None,
                type_ignored: None,
                is_overload: true,
            },
            MethodInfo {
                name: "__call__",
                parameters: &[
                    ParameterInfo {
                        name: "args",
                        kind: ParameterKind::VarPositional,
                        default: ParameterDefault::None,
                        type_info: || PythonHeldExpression::type_input() | ConvertibleToExpression::type_input(),
                    },
                ],
                r#type: MethodType::Instance,
                r#return: || PythonHeldExpression::type_output(),
                doc:
                r#"Create a Symbolica expression or transformer by calling the function with appropriate arguments.

Examples
-------
>>> x, f = S('x', 'f')
>>> e = f(3,x)
>>> print(e)  # f(3,x)

Parameters
----------
args: HeldExpression | Expression | int | float | complex | Float | ComplexFloat | Decimal
    The arguments passed to the expression or transformer call."#,
                is_async: false,
                deprecated: None,
                type_ignored: None,
                is_overload: true,
            }
        ],
    }
}

#[cfg(feature = "python_stubgen")]
submit! {
    PyMethodsInfo {
        struct_id: std::any::TypeId::of::<PythonExpression>,
        attrs: &[],
        getters: &[],
        setters: &[],
        file: file!(),
        line: line!(),
        column: column!(),
        methods: &[
            MethodInfo {
                name: "__getitem__",
                parameters: &[
                    ParameterInfo {
                        name: "idx",
                        kind: ParameterKind::PositionalOnly,
                        default: ParameterDefault::None,
                        type_info: || isize::type_input(),
                    },
                ],
                r#type: MethodType::Instance,
                r#return: || PythonExpression::type_output(),
                doc: "Get a child expression by index. Negative indices count from the end. Leaf expressions cannot be indexed.",
                is_async: false,
                deprecated: None,
                type_ignored: None,
                is_overload: true,
            },
            MethodInfo {
                name: "__getitem__",
                parameters: &[
                    ParameterInfo {
                        name: "idx",
                        kind: ParameterKind::PositionalOnly,
                        default: ParameterDefault::None,
                        type_info: || PySlice::type_input(),
                    },
                ],
                r#type: MethodType::Instance,
                r#return: || Vec::<PythonExpression>::type_output(),
                doc: "Get a list of immediate children using Python slice bounds and step rules, in iteration order. Leaf expressions cannot be sliced.",
                is_async: false,
                deprecated: None,
                type_ignored: None,
                is_overload: true,
            },
        ],
    }
}

/// An enum that can be either a series or an expression.
#[derive(FromPyObject)]
pub enum SeriesOrExpression {
    Series(PythonSeries),
    Expression(PythonExpression),
}

#[cfg(feature = "python_stubgen")]
impl_stub_type!(SeriesOrExpression = PythonSeries | PythonExpression);
