use super::*;
#[cfg(feature = "native_code_generation")]
use crate::evaluate::{CompiledCode, ExportedCode};
use crate::evaluate::{ExportedConstantFunction, FunctionRegistrationOptions, InliningPolicy};
use crate::state::StateMap;

// A saved evaluator starts with the magic, a version byte, and a native code generation flag.
// Version 1 is followed by the state. Version 2 is followed by a flag that says whether the
// state follows, so evaluators without symbolic data do not store it.
const SAVED_EVALUATOR_MAGIC: &[u8] = b"\xffSYMEVAL";
const SAVED_EVALUATOR_VERSION: u8 = 2;

fn encode_saved_evaluator<T: bincode::Encode>(
    evaluator: T,
    include_state: bool,
) -> PyResult<Vec<u8>> {
    let mut bytes = SAVED_EVALUATOR_MAGIC.to_vec();
    bytes.push(SAVED_EVALUATOR_VERSION);
    bytes.push(u8::from(cfg!(feature = "native_code_generation")));
    bytes.push(u8::from(include_state));
    if include_state {
        State::export(&mut bytes)
            .map_err(|error| exceptions::PyIOError::new_err(error.to_string()))?;
    }
    bincode::encode_into_std_write(evaluator, &mut bytes, bincode::config::standard())
        .map_err(|error| exceptions::PyIOError::new_err(error.to_string()))?;
    Ok(bytes)
}

fn decode_saved_evaluator<T: bincode::Decode<StateMap>>(bytes: &[u8]) -> PyResult<T> {
    let Some([version, native_code_generation, bytes @ ..]) =
        bytes.strip_prefix(SAVED_EVALUATOR_MAGIC)
    else {
        return Err(exceptions::PyIOError::new_err(
            "Evaluator serialization format changed; recreate and save the evaluator again.",
        ));
    };
    let (include_state, mut bytes) = match (*version, bytes) {
        (1, bytes) => (true, bytes),
        (SAVED_EVALUATOR_VERSION, [include_state @ (0 | 1), bytes @ ..]) => {
            (*include_state == 1, bytes)
        }
        (SAVED_EVALUATOR_VERSION, _) => {
            return Err(exceptions::PyIOError::new_err(
                "Invalid state flag in the saved evaluator.",
            ));
        }
        (version, _) => {
            return Err(exceptions::PyIOError::new_err(format!(
                "Unsupported evaluator serialization version {version}; recreate and save the evaluator again.",
            )));
        }
    };
    if *native_code_generation != u8::from(cfg!(feature = "native_code_generation")) {
        return Err(exceptions::PyIOError::new_err(
            "The saved evaluator requires a build with matching native code generation support.",
        ));
    }
    let state_map = if include_state {
        State::import(&mut bytes, None)
            .map_err(|error| exceptions::PyIOError::new_err(error.to_string()))?
    } else {
        StateMap::default()
    };
    let (evaluator, consumed) =
        bincode::decode_from_slice_with_context(bytes, bincode::config::standard(), state_map)
            .map_err(|error| exceptions::PyIOError::new_err(error.to_string()))?;
    if consumed != bytes.len() {
        return Err(exceptions::PyIOError::new_err(
            "Unexpected trailing data in the saved evaluator.",
        ));
    }
    Ok(evaluator)
}

/// A function definition and its evaluator registration settings.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(from_py_object, name = "FunctionDefinition", module = "symbolica.core")]
#[derive(Clone)]
pub struct PythonFunctionDefinition {
    function: PolyVariable,
    arguments: Vec<PolyVariable>,
    body: Atom,
    options: FunctionRegistrationOptions,
}

impl PythonFunctionDefinition {
    pub(super) fn register(self, function_map: &mut FunctionMap) -> PyResult<()> {
        let Self {
            function,
            arguments,
            body,
            options,
        } = self;
        let arguments = arguments
            .into_iter()
            .map(|argument| match argument {
                PolyVariable::Symbol(symbol) => Ok(Indeterminate::Symbol(symbol, symbol.into())),
                PolyVariable::Function(symbol, function) => {
                    Ok(Indeterminate::Function(symbol, function))
                }
                _ => Err(exceptions::PyValueError::new_err(format!(
                    "Bad function argument {argument} in function {function}",
                ))),
            })
            .collect::<Result<Vec<_>, _>>()?;

        match function {
            PolyVariable::Symbol(symbol) => {
                function_map.add_function_with_options(symbol, arguments, body, options)
            }
            PolyVariable::Function(symbol, function) => {
                let tags = function
                    .as_fun_view()
                    .unwrap()
                    .iter()
                    .map(|tag| tag.to_owned())
                    .collect();
                function_map
                    .add_tagged_function_with_options(symbol, tags, arguments, body, options)
            }
            _ => {
                return Err(exceptions::PyValueError::new_err(format!(
                    "Expected function name instead of {function:?}",
                )));
            }
        }
        .map_err(|error| exceptions::PyValueError::new_err(error.to_string()))
    }
}

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonFunctionDefinition {
    /// Define a function for an evaluator.
    ///
    /// `inlining` can be `"always"`, `"never"`, or `"auto"`.
    #[new]
    #[pyo3(signature = (function, arguments, body, inlining = "auto"))]
    fn new(
        function: PolyVariable,
        arguments: Vec<PolyVariable>,
        body: PythonExpression,
        inlining: &str,
    ) -> PyResult<Self> {
        let inlining = match inlining {
            "always" => InliningPolicy::Always,
            "never" => InliningPolicy::Never,
            "auto" => InliningPolicy::Auto,
            _ => {
                return Err(exceptions::PyValueError::new_err(format!(
                    "Unknown inlining policy '{inlining}'; expected 'always', 'never', or 'auto'",
                )));
            }
        };

        Ok(Self {
            function,
            arguments,
            body: body.expr,
            options: FunctionRegistrationOptions::new().inlining(inlining),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evaluate::Expression;
    use crate::{parse, symbol};

    #[test]
    fn python_function_definition_registers_non_inline_evaluator() {
        let function = symbol!("symbolica::python::function_definition");
        let tags = vec![
            parse!("1"),
            parse!("symbolica::python::tag"),
            parse!("symbolica::python::tag + 2"),
        ];
        let definition = PythonFunctionDefinition::new(
            PolyVariable::try_from(parse!(
                "symbolica::python::function_definition(1, symbolica::python::tag, symbolica::python::tag + 2)"
            ))
            .unwrap(),
            vec![symbol!("y").into()],
            parse!("y^2").into(),
            "never",
        )
        .unwrap();
        let mut function_map = FunctionMap::new();
        definition.register(&mut function_map).unwrap();

        let evaluator = parse!(
            "symbolica::python::function_definition(1, symbolica::python::tag, symbolica::python::tag + 2, x)"
        )
            .evaluator(&[parse!("x")])
            .function_map(function_map)
            .build()
            .unwrap();
        let exported = evaluator
            .clone()
            .map_coeff(&|coefficient| coefficient.re.to_f64())
            .export_instructions();
        assert_eq!(exported.sub_evaluators.len(), 1);
        assert_eq!(exported.sub_evaluators[0].symbol, function);
        assert_eq!(exported.sub_evaluators[0].tags, tags);
        assert!(exported.instructions.iter().any(|instruction| {
            matches!(
                instruction,
                Instruction::Fun(_, function, _)
                    if function.0 == exported.sub_evaluators[0].symbol
                        && function.1 == tags
                        && function.2.len() == 1
            )
        }));
        assert_eq!(exported.sub_evaluators[0].input_count, 1);

        let wrapped = PythonEvaluatorInstructions::from(evaluator.export_instructions());
        let functions = wrapped.sub_evaluators();
        assert_eq!(
            functions[0]
                .tags()
                .into_iter()
                .map(|tag| tag.expr)
                .collect::<Vec<_>>(),
            tags,
        );
        Python::initialize();
        Python::attach(|py| -> PyResult<()> {
            let instructions = wrapped.instruction_tuples(py)?;
            let mut function_count = 0;
            for instruction in instructions {
                if instruction.get_item(0)?.extract::<String>()? == "fun" {
                    let instruction_tags = instruction
                        .get_item(3)?
                        .extract::<Vec<PythonExpression>>()?;
                    assert_eq!(
                        instruction_tags
                            .into_iter()
                            .map(|tag| tag.expr)
                            .collect::<Vec<_>>(),
                        tags,
                    );
                    function_count += 1;
                }
            }
            assert_eq!(function_count, 1);
            Ok(())
        })
        .unwrap();
        let body = functions[0].evaluator();
        assert!(Arc::ptr_eq(
            &body.exported,
            &wrapped.exported.sub_evaluators[0].instructions,
        ));
        assert!(Arc::ptr_eq(&body.exported, &body.clone().exported));

        let mut evaluator = evaluator.map_coeff(&|coefficient| coefficient.re.to_f64());
        let mut output = [0.];
        evaluator.evaluate(&[3.], &mut output);
        assert_eq!(output, [9.]);
    }

    fn python_evaluator(
        evaluator: &ExpressionEvaluator<Complex<Rational>>,
    ) -> PythonExpressionEvaluator {
        PythonExpressionEvaluator {
            rational_constants: evaluator.get_constants().to_vec(),
            eval_complex: evaluator
                .clone()
                .map_coeff(&|c| Complex::new(c.re.to_f64(), c.im.to_f64())),
            eval_real: None,
            #[cfg(feature = "native_code_generation")]
            jit_real: None,
            #[cfg(feature = "native_code_generation")]
            jit_complex: None,
            eval_double_float: None,
            eval_double_float_complex: None,
            eval_arb_prec: None,
            eval_arb_prec_complex: None,
            jit_compile: false,
            #[cfg(feature = "native_code_generation")]
            jit_settings: JITCompilationSettings::default(),
        }
    }

    /// Return the version, native code generation flag, and state flag of a saved evaluator.
    fn saved_evaluator_header(bytes: &[u8]) -> &[u8] {
        let header = bytes.strip_prefix(SAVED_EVALUATOR_MAGIC).unwrap();
        &header[..3]
    }

    #[test]
    fn python_evaluator_save_load_restores_symbolic_hot_start() {
        let hot_start = Expression::Fun(
            0,
            symbol!("symbolica::python::saved_function"),
            vec![parse!("symbolica::python::saved_tag + 2")],
            vec![Expression::Parameter(0, 0)],
        );
        let evaluator = parse!("x^2")
            .evaluator(&[parse!("x")])
            .direct_translation(true)
            .horner_iterations(0)
            .hot_start(Some(vec![hot_start]))
            .build()
            .unwrap();
        let expected = bincode::encode_to_vec(&evaluator, bincode::config::standard()).unwrap();
        let original = python_evaluator(&evaluator);

        Python::initialize();
        Python::attach(|py| -> PyResult<()> {
            let bytes = original.save(py)?;
            assert_eq!(
                saved_evaluator_header(bytes.as_bytes()),
                [
                    SAVED_EVALUATOR_VERSION,
                    u8::from(cfg!(feature = "native_code_generation")),
                    1
                ]
            );
            let mut loaded = PythonExpressionEvaluator::load(
                &py.get_type::<PythonExpressionEvaluator>(),
                bytes,
            )?;
            assert_eq!(
                bincode::encode_to_vec(
                    loaded.eval_complex.set_coeff(&loaded.rational_constants),
                    bincode::config::standard(),
                )
                .unwrap(),
                expected,
            );
            let mut output = [Complex::new(0., 0.)];
            loaded
                .eval_complex
                .evaluate(&[Complex::new(3., 0.)], &mut output);
            assert_eq!(output, [Complex::new(9., 0.)]);

            let legacy = PyBytes::new(py, &expected);
            let error = PythonExpressionEvaluator::load(
                &py.get_type::<PythonExpressionEvaluator>(),
                legacy,
            )
            .err()
            .expect("Unversioned evaluator bytes must not be decoded as state-aware data");
            assert!(error.is_instance_of::<exceptions::PyIOError>(py));
            assert!(error.to_string().contains("recreate and save"));
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn python_evaluator_save_omits_state_without_symbolic_data() {
        // Built-in functions and constants are the same in every state.
        let evaluator = parse!("x^2 + sin(x) + pi*x + exp(2)")
            .evaluator(&[parse!("x")])
            .build()
            .unwrap();
        assert!(
            !evaluator
                .clone()
                .map_coeff(&|c| c.re.to_f64())
                .export_instructions()
                .constant_functions
                .is_empty()
        );
        let expected = bincode::encode_to_vec(&evaluator, bincode::config::standard()).unwrap();
        let original = python_evaluator(&evaluator);

        Python::initialize();
        Python::attach(|py| -> PyResult<()> {
            let bytes = original.save(py)?;
            assert_eq!(
                saved_evaluator_header(bytes.as_bytes()),
                [
                    SAVED_EVALUATOR_VERSION,
                    u8::from(cfg!(feature = "native_code_generation")),
                    0
                ]
            );
            let mut loaded = PythonExpressionEvaluator::load(
                &py.get_type::<PythonExpressionEvaluator>(),
                bytes,
            )?;
            assert_eq!(
                bincode::encode_to_vec(
                    loaded.eval_complex.set_coeff(&loaded.rational_constants),
                    bincode::config::standard(),
                )
                .unwrap(),
                expected,
            );
            let mut output = [Complex::new(0., 0.)];
            loaded
                .eval_complex
                .evaluate(&[Complex::new(2., 0.)], &mut output);
            let x = 2f64;
            let reference = x * x + x.sin() + std::f64::consts::PI * x + 2f64.exp();
            assert!((output[0].re - reference).abs() < 1e-12);
            assert_eq!(output[0].im, 0.);
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn saved_evaluator_version_1_still_loads() {
        let evaluator = parse!("x^2 + 1").evaluator(&[parse!("x")]).build().unwrap();
        let payload = bincode::encode_to_vec(&evaluator, bincode::config::standard()).unwrap();

        // Version 1 always stored the state without a flag.
        let mut bytes = SAVED_EVALUATOR_MAGIC.to_vec();
        bytes.extend([1, u8::from(cfg!(feature = "native_code_generation"))]);
        State::export(&mut bytes).unwrap();
        bytes.extend(&payload);

        Python::initialize();
        Python::attach(|_py| {
            let decoded: ExpressionEvaluator<Complex<Rational>> =
                decode_saved_evaluator(&bytes).unwrap();
            assert_eq!(
                bincode::encode_to_vec(&decoded, bincode::config::standard()).unwrap(),
                payload
            );
        });
    }
}

/// A structured instruction stream for evaluating an expression.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(
    from_py_object,
    name = "EvaluatorInstructions",
    module = "symbolica.core"
)]
#[derive(Clone)]
pub struct PythonEvaluatorInstructions {
    exported: Arc<ExportedInstructions<Complex<Rational>>>,
}

/// A registered constant or fixed-argument function in an instruction stream's constant slots.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(
    from_py_object,
    name = "EvaluatorConstantFunction",
    module = "symbolica.core"
)]
#[derive(Clone)]
pub struct PythonEvaluatorConstantFunction {
    constant: ExportedConstantFunction,
}

/// A non-inlined function evaluator referenced by an instruction stream.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(from_py_object, name = "EvaluatorFunction", module = "symbolica.core")]
#[derive(Clone)]
pub struct PythonEvaluatorFunction {
    function: Symbol,
    tags: Vec<Atom>,
    evaluator: PythonEvaluatorInstructions,
}

impl From<ExportedInstructions<Complex<Rational>>> for PythonEvaluatorInstructions {
    fn from(exported: ExportedInstructions<Complex<Rational>>) -> Self {
        Self {
            exported: Arc::new(exported),
        }
    }
}

impl From<&ExportedConstantFunction> for PythonEvaluatorConstantFunction {
    fn from(constant: &ExportedConstantFunction) -> Self {
        Self {
            constant: constant.clone(),
        }
    }
}

impl From<&ExportedSubEvaluator<Complex<Rational>>> for PythonEvaluatorFunction {
    fn from(sub: &ExportedSubEvaluator<Complex<Rational>>) -> Self {
        Self {
            function: sub.symbol,
            tags: sub.tags.clone(),
            evaluator: PythonEvaluatorInstructions {
                exported: sub.instructions.clone(),
            },
        }
    }
}

impl PythonEvaluatorInstructions {
    fn instruction_tuples<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyTuple>>> {
        fn slot_to_object(slot: &Slot) -> (&str, usize) {
            match slot {
                Slot::Const(x) => ("const", *x),
                Slot::Param(x) => ("param", *x),
                Slot::Temp(x) => ("temp", *x),
                Slot::Out(x) => ("out", *x),
            }
        }

        let mut result = vec![];
        for instruction in &self.exported.instructions {
            match instruction {
                Instruction::Add(out, args, real_args) | Instruction::Mul(out, args, real_args) => {
                    result.push(PyTuple::new(
                        py,
                        [
                            if matches!(instruction, Instruction::Add(_, _, _)) {
                                "add"
                            } else {
                                "mul"
                            }
                            .into_pyobject(py)?
                            .as_any(),
                            slot_to_object(out).into_pyobject(py)?.as_any(),
                            args.iter()
                                .map(slot_to_object)
                                .collect::<Vec<_>>()
                                .into_pyobject(py)?
                                .as_any(),
                            real_args.into_pyobject(py)?.as_any(),
                        ],
                    )?);
                }
                Instruction::Pow(out, base, exponent, is_real) => {
                    result.push(PyTuple::new(
                        py,
                        [
                            "pow".into_pyobject(py)?.as_any(),
                            slot_to_object(out).into_pyobject(py)?.as_any(),
                            slot_to_object(base).into_pyobject(py)?.as_any(),
                            exponent.into_pyobject(py)?.as_any(),
                            is_real.into_pyobject(py)?.as_any(),
                        ],
                    )?);
                }
                Instruction::Powf(out, base, exponent, is_real) => {
                    result.push(PyTuple::new(
                        py,
                        [
                            "powf".into_pyobject(py)?.as_any(),
                            slot_to_object(out).into_pyobject(py)?.as_any(),
                            slot_to_object(base).into_pyobject(py)?.as_any(),
                            slot_to_object(exponent).into_pyobject(py)?.as_any(),
                            is_real.into_pyobject(py)?.as_any(),
                        ],
                    )?);
                }
                Instruction::Fun(out, function, is_real) => {
                    let (name, tags, args) = &**function;
                    result.push(PyTuple::new(
                        py,
                        [
                            "fun".into_pyobject(py)?.as_any(),
                            slot_to_object(out).into_pyobject(py)?.as_any(),
                            PythonExpression::from(Atom::var(*name))
                                .into_pyobject(py)?
                                .as_any(),
                            tags.iter()
                                .cloned()
                                .map(PythonExpression::from)
                                .collect::<Vec<_>>()
                                .into_pyobject(py)?
                                .as_any(),
                            args.iter()
                                .map(slot_to_object)
                                .collect::<Vec<_>>()
                                .into_pyobject(py)?
                                .as_any(),
                            is_real.into_pyobject(py)?.as_any(),
                        ],
                    )?);
                }
                Instruction::Assign(out, input) => {
                    result.push(PyTuple::new(
                        py,
                        [
                            "assign".into_pyobject(py)?.as_any(),
                            slot_to_object(out).into_pyobject(py)?.as_any(),
                            slot_to_object(input).into_pyobject(py)?.as_any(),
                        ],
                    )?);
                }
                Instruction::IfElse(condition, label) => {
                    result.push(PyTuple::new(
                        py,
                        [
                            "if_else".into_pyobject(py)?.as_any(),
                            slot_to_object(condition).into_pyobject(py)?.as_any(),
                            label.into_pyobject(py)?.as_any(),
                        ],
                    )?);
                }
                Instruction::Join(out, condition, if_true, if_false) => {
                    result.push(PyTuple::new(
                        py,
                        [
                            "join".into_pyobject(py)?.as_any(),
                            slot_to_object(out).into_pyobject(py)?.as_any(),
                            slot_to_object(condition).into_pyobject(py)?.as_any(),
                            slot_to_object(if_true).into_pyobject(py)?.as_any(),
                            slot_to_object(if_false).into_pyobject(py)?.as_any(),
                        ],
                    )?);
                }
                Instruction::Goto(label) => {
                    result.push(PyTuple::new(
                        py,
                        [
                            "goto".into_pyobject(py)?.as_any(),
                            label.into_pyobject(py)?.as_any(),
                        ],
                    )?);
                }
                Instruction::Label(label) => {
                    result.push(PyTuple::new(
                        py,
                        [
                            "label".into_pyobject(py)?.as_any(),
                            label.into_pyobject(py)?.as_any(),
                        ],
                    )?);
                }
            }
        }
        Ok(result)
    }
}

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonEvaluatorInstructions {
    /// The number of input parameter values expected by this instruction stream.
    #[getter]
    fn input_count(&self) -> usize {
        self.exported.input_count
    }

    /// The number of output values produced by this instruction stream.
    #[getter]
    fn output_count(&self) -> usize {
        self.exported.output_count
    }

    /// The linear evaluation instructions.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "list[tuple]"))]
    fn instructions<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyTuple>>> {
        self.instruction_tuples(py)
    }

    /// The number of temporary storage slots required by `instructions`.
    #[getter]
    fn temporary_count(&self) -> usize {
        self.exported.temporary_count
    }

    /// Exact constants referenced by `('const', index)` slots.
    #[getter]
    fn constants(&self) -> Vec<PythonExpression> {
        self.exported
            .constants
            .iter()
            .map(|constant| Atom::num(constant.clone()).into())
            .collect()
    }

    /// Symbolic definitions of constant slots held by registered constants or
    /// fixed-argument functions, such as `pi` or `exp(1)`.
    /// The exact `constants` contain placeholders at each entry's `index`.
    /// Evaluate its `function` with its `tags` and exact `arguments` at the target
    /// precision before using that slot.
    #[getter]
    fn constant_functions(&self) -> Vec<PythonEvaluatorConstantFunction> {
        self.exported
            .constant_functions
            .iter()
            .map(PythonEvaluatorConstantFunction::from)
            .collect()
    }

    /// Non-inlined function bodies referenced by `fun` instructions in this stream.
    #[getter]
    fn sub_evaluators(&self) -> Vec<PythonEvaluatorFunction> {
        self.exported
            .sub_evaluators
            .iter()
            .map(PythonEvaluatorFunction::from)
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "EvaluatorInstructions(input_count={}, output_count={}, instructions={}, temporary_count={}, constants={}, constant_functions={}, sub_evaluators={})",
            self.exported.input_count,
            self.exported.output_count,
            self.exported.instructions.len(),
            self.exported.temporary_count,
            self.exported.constants.len(),
            self.exported.constant_functions.len(),
            self.exported.sub_evaluators.len()
        )
    }
}

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonEvaluatorConstantFunction {
    /// The index of the `('const', index)` slot in `EvaluatorInstructions.constants`.
    #[getter]
    fn index(&self) -> usize {
        self.constant.index
    }

    /// The registered constant or function symbol, as an `Expression`.
    #[getter]
    fn function(&self) -> PythonExpression {
        Atom::var(self.constant.symbol).into()
    }

    /// The expression tags used to distinguish this function implementation.
    #[getter]
    fn tags(&self) -> Vec<PythonExpression> {
        self.constant
            .tags
            .iter()
            .cloned()
            .map(PythonExpression::from)
            .collect()
    }

    /// The exact numerical arguments, as expressions; empty for a registered constant.
    #[getter]
    fn arguments(&self) -> Vec<PythonExpression> {
        self.constant
            .fixed_args
            .iter()
            .map(|argument| Atom::num(argument.clone()).into())
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "EvaluatorConstantFunction(index={}, function={}, tags={:?}, arguments={:?})",
            self.constant.index,
            Atom::var(self.constant.symbol),
            self.constant.tags,
            self.constant
                .fixed_args
                .iter()
                .map(|argument| Atom::num(argument.clone()))
                .collect::<Vec<_>>()
        )
    }
}

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonEvaluatorFunction {
    /// The function referenced by the calling `fun` instruction.
    #[getter]
    fn function(&self) -> PythonExpression {
        Atom::var(self.function).into()
    }

    /// The expression tags used to distinguish this function implementation.
    #[getter]
    fn tags(&self) -> Vec<PythonExpression> {
        self.tags
            .iter()
            .cloned()
            .map(PythonExpression::from)
            .collect()
    }

    /// The exported instruction body of this sub-evaluator.
    #[getter]
    fn evaluator(&self) -> PythonEvaluatorInstructions {
        self.evaluator.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "EvaluatorFunction(function={}, tags={:?})",
            Atom::var(self.function),
            self.tags
        )
    }
}

/// An optimized evaluator for expressions.
///
/// Notes
/// -----
/// `evaluate` and `evaluate_complex` release the GIL while they evaluate more than one
/// input row. With JIT compilation enabled (the default), several threads can call them on
/// the same evaluator concurrently. The first call compiles the evaluator; on free-threaded
/// Python, make that call before sharing the evaluator between threads.
///
/// Without JIT compilation, a batch of rows is evaluated on a temporary copy of the
/// evaluator, so several threads can call them on the same evaluator as well. Single
/// rows, `evaluate_with_prec` and `evaluate_complex_with_prec` use buffers owned by the
/// evaluator. With the GIL, threads that call them on one evaluator run one after the
/// other. On free-threaded Python, calling them from several threads at the same time
/// raises a `RuntimeError` saying that the evaluator is already borrowed. Give each
/// thread its own copy instead:
///
/// >>> import copy
/// >>> from symbolica import *
/// >>> ev = E('x^2').evaluator([S('x')])
/// >>> ev_for_thread = copy.copy(ev)
///
/// Copies share the JIT-compiled code. Do not modify a NumPy input array while it is being
/// evaluated.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(from_py_object, name = "Evaluator", module = "symbolica.core")]
#[derive(Clone)]
pub struct PythonExpressionEvaluator {
    pub rational_constants: Vec<Complex<Rational>>,
    pub eval_complex: ExpressionEvaluator<Complex<f64>>,
    pub eval_real: Option<ExpressionEvaluator<f64>>,
    #[cfg(feature = "native_code_generation")]
    pub jit_real: Option<Arc<JITCompiledEvaluator<f64>>>,
    #[cfg(feature = "native_code_generation")]
    pub jit_complex: Option<Arc<JITCompiledEvaluator<Complex<f64>>>>,
    pub eval_double_float: Option<ExpressionEvaluator<DoubleFloat>>,
    pub eval_double_float_complex: Option<ExpressionEvaluator<Complex<DoubleFloat>>>,
    pub eval_arb_prec: Option<(u32, ExpressionEvaluator<Float>)>,
    pub eval_arb_prec_complex: Option<(u32, ExpressionEvaluator<Complex<Float>>)>,
    pub jit_compile: bool,
    #[cfg(feature = "native_code_generation")]
    pub jit_settings: JITCompilationSettings,
}

impl PythonExpressionEvaluator {
    fn evaluate_double_float<'py>(
        &mut self,
        inputs: Vec<PythonMultiPrecisionFloat>,
    ) -> PyResult<Vec<PythonMultiPrecisionFloat>> {
        if self.rational_constants.iter().any(|c| !c.is_real()) {
            return Err(exceptions::PyValueError::new_err(
                "Evaluator contains complex coefficients. Use evaluate_complex instead.",
            ));
        }

        if self.eval_double_float.is_none() {
            self.eval_double_float = Some(
                self.eval_complex
                    .set_coeff(&self.rational_constants)
                    .map_coeff(&|x| (&x.re).into()),
            );
        }

        let eval = &mut self.eval_double_float.as_mut().unwrap();

        let inputs = inputs
            .into_iter()
            .map(|x| x.0.to_double_float())
            .collect::<Vec<_>>();
        let mut out = vec![0f64.into(); self.eval_complex.get_output_len()];
        eval.try_evaluate(&inputs, &mut out)
            .map_err(|error| exceptions::PyValueError::new_err(error.to_string()))?;
        Ok(out.into_iter().map(|x| Float::from(x).into()).collect())
    }

    fn evaluate_double_float_complex(
        &mut self,
        inputs: Vec<PythonMultiPrecisionComplex>,
    ) -> PyResult<Vec<PythonMultiPrecisionComplex>> {
        if self.eval_double_float_complex.is_none() {
            self.eval_double_float_complex = Some(
                self.eval_complex
                    .set_coeff(&self.rational_constants)
                    .map_coeff(&|x| Complex::new((&x.re).into(), (&x.im).into())),
            );
        }

        let eval = &mut self.eval_double_float_complex.as_mut().unwrap();

        let inputs = inputs
            .into_iter()
            .map(|x| Complex::new(x.0.re.to_double_float(), x.0.im.to_double_float()))
            .collect::<Vec<_>>();
        let mut out =
            vec![Complex::from(DoubleFloat::from(0.)); self.eval_complex.get_output_len()];
        eval.try_evaluate(&inputs, &mut out)
            .map_err(|error| exceptions::PyValueError::new_err(error.to_string()))?;
        Ok(out
            .into_iter()
            .map(|x| {
                PythonMultiPrecisionComplex(Complex::new(Float::from(x.re), Float::from(x.im)))
            })
            .collect())
    }

    /// Export the evaluator to C++ while it is borrowed.
    #[cfg(feature = "native_code_generation")]
    fn export_cpp<T: CompiledNumber>(
        slf: &Bound<'_, Self>,
        filename: &str,
        function_name: &str,
        settings: ExportSettings,
    ) -> PyResult<ExportedCode<T>> {
        slf.try_borrow()?
            .eval_complex
            .export_cpp::<T>(filename, function_name, settings)
            .map_err(|e| exceptions::PyValueError::new_err(format!("Export error: {}", e)))
    }

    /// Return the real JIT evaluator with its input and output lengths, compiling it on
    /// first use, or `None` if JIT compilation is disabled.
    ///
    /// The evaluator is only borrowed while the `Arc` is cloned, so that several threads
    /// can run the kernel of the same evaluator concurrently.
    #[cfg(feature = "native_code_generation")]
    fn jit_real_snapshot(
        slf: &Bound<'_, Self>,
    ) -> PyResult<Option<(Arc<JITCompiledEvaluator<f64>>, usize, usize)>> {
        {
            let this = slf.try_borrow()?;
            if !this.jit_compile {
                return Ok(None);
            }
            if let Some(eval) = &this.jit_real {
                return Ok(Some((
                    eval.clone(),
                    this.eval_complex.get_input_len(),
                    this.eval_complex.get_output_len(),
                )));
            }
        }

        // Compile with the GIL held: mapping the coefficients clones the
        // external functions, which may hold Python callbacks.
        let mut this = slf.try_borrow_mut()?;
        if !this.jit_compile {
            return Ok(None);
        }
        let eval = match &this.jit_real {
            Some(eval) => eval.clone(),
            None => {
                let eval = Arc::new(
                    this.eval_complex
                        .clone()
                        .map_coeff(&|x| x.re)
                        .jit_compile(this.jit_settings.clone())
                        .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?,
                );
                this.jit_real = Some(eval.clone());
                eval
            }
        };
        Ok(Some((
            eval,
            this.eval_complex.get_input_len(),
            this.eval_complex.get_output_len(),
        )))
    }

    /// Return the complex JIT evaluator with its input and output lengths, compiling it
    /// on first use, or `None` if JIT compilation is disabled.
    ///
    /// The evaluator is only borrowed while the `Arc` is cloned, so that several threads
    /// can run the kernel of the same evaluator concurrently.
    #[cfg(feature = "native_code_generation")]
    fn jit_complex_snapshot(
        slf: &Bound<'_, Self>,
    ) -> PyResult<Option<(Arc<JITCompiledEvaluator<Complex<f64>>>, usize, usize)>> {
        {
            let this = slf.try_borrow()?;
            if !this.jit_compile {
                return Ok(None);
            }
            if let Some(eval) = &this.jit_complex {
                return Ok(Some((
                    eval.clone(),
                    this.eval_complex.get_input_len(),
                    this.eval_complex.get_output_len(),
                )));
            }
        }

        // Compile with the GIL held: the external functions may hold Python callbacks.
        let mut this = slf.try_borrow_mut()?;
        if !this.jit_compile {
            return Ok(None);
        }
        let eval = match &this.jit_complex {
            Some(eval) => eval.clone(),
            None => {
                let eval = Arc::new(
                    this.eval_complex
                        .jit_compile(this.jit_settings.clone())
                        .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?,
                );
                this.jit_complex = Some(eval.clone());
                eval
            }
        };
        Ok(Some((
            eval,
            this.eval_complex.get_input_len(),
            this.eval_complex.get_output_len(),
        )))
    }
}

/// Run `f` without the GIL if there is more than one input row. For a single
/// row, releasing and reacquiring the GIL costs more than the evaluation.
///
/// Python callbacks that `f` reaches attach again by themselves.
fn detach_for_batch<T: Send>(py: Python<'_>, n_inputs: usize, f: impl Send + FnOnce() -> T) -> T {
    if n_inputs > 1 { detach(py, f) } else { f() }
}

/// Borrow `slf` mutably. While another thread holds a borrow, wait for it without the
/// GIL instead of raising a `RuntimeError` saying that `slf` is already borrowed.
///
/// Only for objects whose borrows are never held while Python code runs, such as the
/// compiled evaluators, which do not call back into Python. Otherwise a callback that
/// uses `slf` again on the thread that holds the borrow would wait forever.
#[cfg(feature = "native_code_generation")]
fn borrow_mut_waiting<'py, T: pyo3::PyClass<Frozen = pyo3::pyclass::boolean_struct::False>>(
    slf: &Bound<'py, T>,
) -> PyResult<pyo3::PyRefMut<'py, T>> {
    let mut wait = std::time::Duration::from_micros(10);
    loop {
        if let Ok(this) = slf.try_borrow_mut() {
            return Ok(this);
        }
        slf.py().detach(|| std::thread::sleep(wait));
        slf.py().check_signals()?;
        wait = (wait * 2).min(std::time::Duration::from_millis(1));
    }
}

/// Compile exported code and load the library without the GIL, as compilers can
/// take a long time. Compiled code does not call back into Python.
#[cfg(feature = "native_code_generation")]
fn compile_and_load<T: CompiledNumber>(
    py: Python<'_>,
    code: ExportedCode<T>,
    library_name: &str,
    options: CompileOptions,
    load: impl Send + FnOnce(CompiledCode<T>) -> Result<T::Evaluator, String>,
) -> PyResult<T::Evaluator>
where
    ExportedCode<T>: Send,
    T::Evaluator: Send,
{
    detach(py, move || {
        let compiled = code
            .compile(library_name, options)
            .map_err(|e| exceptions::PyValueError::new_err(format!("Compilation error: {}", e)))?;
        load(compiled)
            .map_err(|e| exceptions::PyValueError::new_err(format!("Library loading error: {}", e)))
    })
}

fn reshape_evaluator_inputs<T: Clone>(
    arr: CowArray<'_, T, IxDyn>,
    input_len: usize,
) -> PyResult<CowArray<'_, T, IxDyn>> {
    let arr = if arr.shape().len() == 1 {
        let orig_len = arr.len();

        if input_len == 0 {
            if arr.is_empty() {
                arr.into_shape_with_order((1, 0))
                    .map_err(|_| {
                        exceptions::PyValueError::new_err(format!(
                            "Failed to reshape input array. Expected (_, {}), but got {:?}",
                            input_len,
                            [orig_len],
                        ))
                    })?
                    .into_dyn()
            } else {
                return Err(exceptions::PyValueError::new_err(format!(
                    "Input length mismatch: expected (_, {}), but got {:?}",
                    input_len,
                    [orig_len],
                )));
            }
        } else {
            let target_shape = (orig_len / input_len, input_len);

            let arr = if !arr.is_standard_layout() {
                CowArray::from(arr.as_standard_layout().into_owned())
            } else {
                arr
            };

            arr.into_shape_with_order(target_shape)
                .map_err(|_| {
                    exceptions::PyValueError::new_err(format!(
                        "Failed to reshape input array. Expected (_, {}), but got {:?}",
                        input_len,
                        [orig_len],
                    ))
                })?
                .into_dyn()
        }
    } else {
        arr
    };

    if arr.shape().len() != 2 || arr.shape()[1] != input_len {
        return Err(exceptions::PyValueError::new_err(format!(
            "Input length mismatch: expected (_, {}), but got {:?}",
            input_len,
            arr.shape(),
        )));
    }

    Ok(arr)
}

#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonExpressionEvaluator {
    /// Create an evaluator from the output of `get_instructions()`.
    ///
    /// Retained function bodies and registered constant definitions are preserved.
    /// External functions must still be registered on their symbols. JIT compilation
    /// can be enabled afterwards with `jit_compile(True)`.
    #[classmethod]
    fn from_instructions(
        _cls: &Bound<'_, PyType>,
        instructions: &PythonEvaluatorInstructions,
    ) -> PyResult<Self> {
        let eval = ExpressionEvaluator::from_instructions(&instructions.exported)
            .map_err(exceptions::PyValueError::new_err)?;
        Ok(Self {
            rational_constants: eval.get_constants().to_vec(),
            eval_complex: eval.map_coeff(&|c| Complex::new(c.re.to_f64(), c.im.to_f64())),
            eval_real: None,
            #[cfg(feature = "native_code_generation")]
            jit_real: None,
            #[cfg(feature = "native_code_generation")]
            jit_complex: None,
            eval_double_float: None,
            eval_double_float_complex: None,
            eval_arb_prec: None,
            eval_arb_prec_complex: None,
            jit_compile: false,
            #[cfg(feature = "native_code_generation")]
            jit_settings: JITCompilationSettings::default(),
        })
    }

    /// Copy the evaluator.
    pub fn __copy__(&self) -> PythonExpressionEvaluator {
        PythonExpressionEvaluator {
            rational_constants: self.rational_constants.clone(),
            eval_complex: self.eval_complex.clone(),
            eval_real: self.eval_real.clone(),
            #[cfg(feature = "native_code_generation")]
            jit_real: self.jit_real.clone(),
            #[cfg(feature = "native_code_generation")]
            jit_complex: self.jit_complex.clone(),
            eval_double_float: self.eval_double_float.clone(),
            eval_double_float_complex: self.eval_double_float_complex.clone(),
            eval_arb_prec: self.eval_arb_prec.clone(),
            eval_arb_prec_complex: self.eval_arb_prec_complex.clone(),
            jit_compile: self.jit_compile,
            #[cfg(feature = "native_code_generation")]
            jit_settings: self.jit_settings.clone(),
        }
    }

    /// Deep copy the evaluator without serializing it.
    pub fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    /// Set whether to use JIT compilation, optionally updating the JIT settings.
    #[pyo3(signature = (jit_compile, direct_translation = None, optimization_level = None, options = None))]
    fn jit_compile(
        &mut self,
        jit_compile: bool,
        direct_translation: Option<bool>,
        optimization_level: Option<u8>,
        options: Option<HashMap<String, String>>,
    ) -> PyResult<()> {
        #[cfg(not(feature = "native_code_generation"))]
        {
            let _ = (direct_translation, optimization_level, options);
            self.jit_compile = false;
            if jit_compile {
                return Err(exceptions::PyRuntimeError::new_err(
                    "JIT compilation is not available in this Symbolica build.",
                ));
            }
            return Ok(());
        }

        #[cfg(feature = "native_code_generation")]
        {
            self.jit_compile = jit_compile;
            self.jit_real = None;
            self.jit_complex = None;

            let mut jit_settings = self.jit_settings.clone();

            if let Some(direct_translation) = direct_translation {
                jit_settings = jit_settings.direct_translation(direct_translation);
            }

            if let Some(optimization_level) = optimization_level {
                jit_settings = jit_settings.optimization_level(optimization_level);
            }

            if let Some(options) = options {
                for (key, value) in options {
                    jit_settings = jit_settings.with_option(key, value);
                }
            }

            self.jit_settings = jit_settings;
            Ok(())
        }
    }

    /// Load the evaluator into memory, preparing it for evaluation.
    ///
    /// Parameters
    /// ----------
    /// evaluator: bytes
    ///     The serialized evaluator state.
    #[classmethod]
    fn load(_cls: &Bound<'_, PyType>, evaluator: Bound<'_, PyBytes>) -> PyResult<Self> {
        #[cfg(not(feature = "native_code_generation"))]
        {
            let bytes: &[u8] = evaluator.extract()?;
            let eval: ExpressionEvaluator<Complex<Rational>> = decode_saved_evaluator(bytes)?;

            return Ok(PythonExpressionEvaluator {
                rational_constants: eval.get_constants().to_vec(),
                eval_complex: eval.map_coeff(&|c| Complex::new(c.re.to_f64(), c.im.to_f64())),
                eval_real: None,
                eval_double_float: None,
                eval_double_float_complex: None,
                eval_arb_prec: None,
                eval_arb_prec_complex: None,
                jit_compile: false,
            });
        }

        #[cfg(feature = "native_code_generation")]
        {
            type SavedEvaluator = (
                bool,
                JITCompilationSettings,
                ExpressionEvaluator<Complex<Rational>>,
                Option<JITCompiledEvaluator<f64>>,
                Option<JITCompiledEvaluator<Complex<f64>>>,
            );
            let bytes: &[u8] = evaluator.extract()?;
            let (jit_compile, jit_settings, eval, jit_real, jit_complex): SavedEvaluator =
                decode_saved_evaluator(bytes)?;

            Ok(PythonExpressionEvaluator {
                rational_constants: eval.get_constants().to_vec(),
                eval_complex: eval.map_coeff(&|c| Complex::new(c.re.to_f64(), c.im.to_f64())),
                eval_real: None,
                jit_real: jit_real.map(Arc::new),
                jit_complex: jit_complex.map(Arc::new),
                eval_double_float: None,
                eval_double_float_complex: None,
                eval_arb_prec: None,
                eval_arb_prec_complex: None,
                jit_compile,
                jit_settings,
            })
        }
    }

    /// Save the evaluator to a byte string that can be imported in another thread or machine.
    /// The external functions are not exported, so they need to be provided separately when importing.
    /// If the evaluator refers to functions or tags that are not built-in, Symbolica's symbolic
    /// state is included and restored automatically by `load`.
    fn save<'p>(&self, py: Python<'p>) -> PyResult<Bound<'p, PyBytes>> {
        let evaluator = self.eval_complex.set_coeff(&self.rational_constants);
        let include_state = evaluator.uses_symbolic_state();
        #[cfg(not(feature = "native_code_generation"))]
        let bytes = encode_saved_evaluator(evaluator, include_state)?;
        #[cfg(feature = "native_code_generation")]
        let bytes = encode_saved_evaluator(
            &(
                self.jit_compile,
                &self.jit_settings,
                evaluator,
                &self.jit_real,
                &self.jit_complex,
            ),
            include_state
                || self
                    .jit_real
                    .as_ref()
                    .is_some_and(|jit| jit.uses_symbolic_state())
                || self
                    .jit_complex
                    .as_ref()
                    .is_some_and(|jit| jit.uses_symbolic_state()),
        )?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Export the serialized SymJIT application used for double or complex evaluation.
    /// It can later be imported by the `symjit` module.
    ///
    /// The evaluator must be configured for JIT compilation and materialized by
    /// calling `evaluate_complex` once. Evaluators with external functions are
    /// rejected because those definitions are not self-contained.
    #[cfg(feature = "native_code_generation")]
    #[pyo3(signature = (complex = false))]
    fn export_symjit<'py>(&self, py: Python<'py>, complex: bool) -> PyResult<Bound<'py, PyBytes>> {
        if !self.jit_compile {
            return Err(exceptions::PyRuntimeError::new_err(
                "Cannot export a SymJIT application because this evaluator is not configured for JIT compilation.",
            ));
        }

        if complex {
            let evaluator = self.jit_complex.as_ref().ok_or_else(|| {
                exceptions::PyRuntimeError::new_err(
                    "Cannot export a SymJIT application because the JIT payload has not been compiled. Call evaluate_complex() once before exporting it.",
                )
            })?;
            if evaluator.has_external_functions() {
                return Err(exceptions::PyRuntimeError::new_err(
                    "Cannot export a self-contained SymJIT application because the selected JIT payload uses external functions.",
                ));
            }
            Ok(PyBytes::new(py, evaluator.as_bytes()))
        } else {
            let evaluator = self.jit_real.as_ref().ok_or_else(|| {
                exceptions::PyRuntimeError::new_err(
                    "Cannot export a SymJIT application because the JIT payload has not been compiled. Call evaluate_double() once before exporting it.",
                )
            })?;
            if evaluator.has_external_functions() {
                return Err(exceptions::PyRuntimeError::new_err(
                    "Cannot export a self-contained SymJIT application because the selected JIT payload uses external functions.",
                ));
            }
            Ok(PyBytes::new(py, evaluator.as_bytes()))
        }
    }

    /// Return a structured instruction representation for efficiently evaluating the expression.
    /// This can be used to generate code for the expression evaluation in any programming
    /// language.
    /// Function names and tags remain `Expression` objects.
    ///
    /// There are four lists that are used in the evaluation instructions:
    /// - `param`: the list of input parameters.
    /// - `temp`: the list of temporary slots. Its size is available as `temporary_count`.
    /// - `const`: the list of constants.
    /// - `out`: the list of outputs.
    ///
    /// The instructions are of the form:
    /// - `('add', ('out', 0), [('const', 1), ('param', 0)], 0)` which means `out[0] = const[1] + param[0]`, where the first `0` arguments are real.
    /// - `('mul', ('out', 0), [('temp', 0), ('param', 0)], 1)` which means `out[0] = temp[0] * param[0]`, where the first `1` arguments are real.
    /// - `('pow', ('out', 0), ('param', 0), -1, true)` which means `out[0] = param[0]^-1` and the output is real (`true`).
    /// - `('powf', ('out', 0), ('param', 0), ('param', 1), false)` which means `out[0] = param[0]^param[1]`.
    /// - `('fun', ('temp', 1), f, [Expression.num(0)], [('param', 0)], true)` which means `temp[1] = f(0, param[0])` and the output is real (`true`).
    /// - `('assign', ('out', 1), ('const', 2))` which means `out[1] = const[2]`.
    /// - `('if_else', ('temp', 0), 5)` which means `if temp[0] == 0 goto label 5` (false branch).
    /// - `('goto', 10)` which means `goto label 10`.
    /// - `('label', 3)` which means `label 3`.
    /// - `('join', ('out', 0), ('temp', 0), 3, 7)` which means `out[0] = (temp[0] != 0) ? label 3 : label 7`.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> exported = E('x^2+5/3+cos(x)').evaluator([S('x')]).get_instructions()
    /// >>>
    /// >>> for x in exported.instructions:
    /// >>>     print(x)
    /// >>> print('temp list length:', exported.temporary_count)
    /// >>> print('constants:', exported.constants)
    /// >>> print('sub-evaluators:', exported.sub_evaluators)
    ///
    /// yields
    ///
    /// ```log
    /// ('mul', ('out', 0), [('param', 0), ('param', 0), 0])
    /// ('fun', ('temp', 1), cos, ('param', 0), false)
    /// ('add', ('out', 0), [('const', 0), ('out', 0), ('temp', 1)])
    /// temp list length: 2
    /// constants: [5/3]
    /// sub-evaluators: []
    /// ```
    fn get_instructions(&self) -> PythonEvaluatorInstructions {
        self.eval_complex
            .set_coeff(&self.rational_constants)
            .export_instructions()
            .into()
    }

    /// Merge evaluator `other` into `self`. The parameters must be the same, and
    /// the outputs will be concatenated.
    ///
    /// The optional `cpe_iterations` parameter can be used to limit the number of common
    /// pair elimination rounds after the merge.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> e1 = E('x').evaluator([S('x')])
    /// >>> e2 = E('x+1').evaluator([S('x')])
    /// >>> e1.merge(e2)
    /// >>> e1.evaluate([[2.]])
    ///
    /// yields `[2, 3]`.
    ///
    /// Parameters
    /// ----------
    /// other: Evaluator
    ///     The evaluator to merge into this one.
    /// cpe_iterations: int | None
    ///     The number of common subexpression elimination iterations to perform.
    #[pyo3(signature = (other, cpe_iterations = None))]
    fn merge(
        &mut self,
        other: PythonExpressionEvaluator,
        cpe_iterations: Option<usize>,
    ) -> PyResult<()> {
        let mut r = self.eval_complex.set_coeff(&self.rational_constants);

        r.merge(
            other.eval_complex.set_coeff(&other.rational_constants),
            cpe_iterations,
        )
        .map_err(|e| {
            exceptions::PyValueError::new_err(format!("Could not merge evaluators: {e}",))
        })?;

        self.rational_constants = r.get_constants().to_vec();
        self.eval_complex = r.map_coeff(&|c| Complex::new(c.re.to_f64(), c.im.to_f64()));
        self.eval_real = None;
        #[cfg(feature = "native_code_generation")]
        {
            self.jit_real = None;
            self.jit_complex = None;
        }
        self.eval_arb_prec = None;
        self.eval_arb_prec_complex = None;

        Ok(())
    }

    /// Evaluate the expression for multiple inputs and return the result.
    /// For best performance, use NumPy arrays for input; results are returned as
    /// NumPy arrays when NumPy is installed and as nested Python lists otherwise.
    ///
    /// On the first call, the expression is JIT compiled using SymJIT.
    ///
    /// Examples
    /// --------
    /// Evaluate the function for three sets of inputs:
    ///
    /// >>> from symbolica import *
    /// >>> import numpy as np
    /// >>> ev = E('x * y + 2').evaluator([S('x'), S('y')])
    /// >>> print(ev.evaluate(np.array([1., 2., 3., 4., 5., 6.]).reshape((3, 2))))
    ///
    /// Yields `[[ 4.] [ 8.] [14.]]`
    ///
    /// Parameters
    /// ----------
    /// inputs: npt.ArrayLike
    ///     The input values or batches to evaluate.
    #[gen_stub(override_return_type(
        type_repr = "numpy.typing.NDArray[numpy.float64]",
        imports = ("numpy.typing", "numpy")
    ))]
    #[pyo3(signature = (inputs))]
    fn evaluate<'py>(
        slf: &Bound<'py, Self>,
        #[gen_stub(override_type(
            type_repr = "numpy.typing.ArrayLike",
            imports = ("numpy.typing",),
        ))]
        inputs: EvaluationInput<'py, f64, IxDyn>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if slf
            .try_borrow()?
            .rational_constants
            .iter()
            .any(|c| !c.is_real())
        {
            return Err(exceptions::PyValueError::new_err(
                "Evaluator contains complex coefficients. Use evaluate_complex_flat instead.",
            ));
        }

        #[cfg(feature = "native_code_generation")]
        if let Some((eval, input_len, output_len)) = Self::jit_real_snapshot(slf)? {
            let arr = reshape_evaluator_inputs(CowArray::from(inputs.as_array()), input_len)?;

            let n_inputs = arr.shape()[0];
            let arr = if n_inputs > 1 && !arr.is_standard_layout() {
                CowArray::from(arr.as_standard_layout().into_owned())
            } else {
                arr
            };
            let mut out = ArrayD::zeros(&[n_inputs, output_len][..]);

            if n_inputs > 1 {
                let args = arr.as_slice().ok_or_else(|| {
                    exceptions::PyValueError::new_err("Failed to convert input to slice")
                })?;
                let out_slice = out.as_slice_mut().ok_or_else(|| {
                    exceptions::PyValueError::new_err("Failed to convert output to slice")
                })?;
                // Python eval callbacks attach again, also from SymJIT worker threads.
                detach(py, || eval.batch_evaluate(args, out_slice, n_inputs));
            } else {
                for (i, mut o) in arr.axis_iter(Axis(0)).zip(out.axis_iter_mut(Axis(0))) {
                    eval.evaluate(
                        i.as_slice().ok_or_else(|| {
                            exceptions::PyValueError::new_err("Failed to convert input to slice")
                        })?,
                        o.as_slice_mut().ok_or_else(|| {
                            exceptions::PyValueError::new_err("Failed to convert output to slice")
                        })?,
                    );
                }
            }
            return inputs.output(out, py);
        }

        if slf.try_borrow()?.eval_real.is_none() {
            let mut this = slf.try_borrow_mut()?;
            let this = &mut *this;
            if this.eval_real.is_none() {
                this.eval_real = Some(this.eval_complex.clone().map_coeff(&|x| x.re));
            }
        }

        let this = slf.try_borrow()?;
        let arr = reshape_evaluator_inputs(
            CowArray::from(inputs.as_array()),
            this.eval_complex.get_input_len(),
        )?;

        let n_inputs = arr.shape()[0];
        let mut out = ArrayD::zeros(&[n_inputs, this.eval_complex.get_output_len()][..]);

        // Evaluate a batch, which runs detached, on a copy and do not keep the evaluator
        // borrowed: with the GIL, other threads that use it meanwhile would raise that it
        // is already borrowed instead of waiting for the GIL.
        let mut copy;
        let mut this_mut;
        let eval = if n_inputs > 1 {
            copy = this.eval_real.clone().unwrap();
            drop(this);
            &mut copy
        } else {
            drop(this);
            this_mut = slf.try_borrow_mut()?;
            this_mut.eval_real.as_mut().unwrap()
        };
        detach_for_batch(py, n_inputs, || -> PyResult<()> {
            for (i, mut o) in arr.axis_iter(Axis(0)).zip(out.axis_iter_mut(Axis(0))) {
                eval.try_evaluate(
                    i.as_slice().ok_or_else(|| {
                        exceptions::PyValueError::new_err("Failed to convert input to slice")
                    })?,
                    o.as_slice_mut().ok_or_else(|| {
                        exceptions::PyValueError::new_err("Failed to convert output to slice")
                    })?,
                )
                .map_err(|error| exceptions::PyValueError::new_err(error.to_string()))?;
            }
            Ok(())
        })?;

        inputs.output(out, py)
    }

    /// Evaluate the expression for a single input. The precision of the input parameters is honored, and
    /// all constants are converted to a float with a decimal precision set by `decimal_digit_precision`.
    ///
    /// If `decimal_digit_precision` is set to 32, a much faster evaluation using double-float arithmetic is performed.
    ///
    /// Examples
    /// --------
    /// Evaluate the function for a single input with 50 digits of precision:
    ///
    /// >>> from symbolica import *
    /// >>> ev = E('x^2').evaluator([S('x')])
    /// >>> print(ev.evaluate_with_prec([Decimal('1.234567890121223456789981273238947212312338947923')], 50))
    ///
    /// Yields `1.524157875318369274550121833760353508310334033629`
    ///
    /// Parameters
    /// ----------
    /// inputs: Sequence[Float | int | float | str | Decimal]
    ///     The input values or batches to evaluate.
    /// decimal_digit_precision: int
    ///     Positive decimal precision. Invalid precision or input counts raise ValueError.
    fn evaluate_with_prec<'py>(
        &mut self,
        inputs: Vec<PythonMultiPrecisionFloat>,
        decimal_digit_precision: u32,
    ) -> PyResult<Vec<PythonMultiPrecisionFloat>> {
        if decimal_digit_precision == 32 {
            return self.evaluate_double_float(inputs);
        }

        let prec = Float::decimal_digits_to_bits(decimal_digit_precision as f64)
            .map_err(exceptions::PyValueError::new_err)?;

        if self.rational_constants.iter().any(|c| !c.is_real()) {
            return Err(exceptions::PyValueError::new_err(
                "Evaluator contains complex coefficients. Use evaluate_complex instead.",
            ));
        }

        if self
            .eval_arb_prec
            .as_ref()
            .is_none_or(|(cached_prec, _)| *cached_prec != prec)
        {
            self.eval_arb_prec = Some((
                prec,
                self.eval_complex
                    .set_coeff(&self.rational_constants)
                    .map_coeff_with_prec(&|x| x.re.to_multi_prec_float(prec), prec),
            ));
        }

        let eval = &mut self.eval_arb_prec.as_mut().unwrap().1;

        let inputs = inputs.into_iter().map(|x| x.0).collect::<Vec<_>>();
        let mut out = vec![Float::with_val(prec, 0); self.eval_complex.get_output_len()];
        eval.try_evaluate(&inputs, &mut out)
            .map_err(|error| exceptions::PyValueError::new_err(error.to_string()))?;
        Ok(out.into_iter().map(|x| x.into()).collect())
    }

    /// Evaluate the expression for multiple inputs and return the result.
    /// For best performance, use NumPy arrays with dtype `np.complex128` for input;
    /// results are returned as NumPy arrays when NumPy is installed and as nested
    /// Python lists otherwise.
    ///
    /// On the first call, the expression is JIT compiled using SymJIT.
    ///
    /// Examples
    /// --------
    /// Evaluate the function for three sets of inputs:
    ///
    /// >>> from symbolica import *
    /// >>> import numpy as np
    /// >>> ev = E('x * y + 2').evaluator([S('x'), S('y')])
    /// >>> print(ev.evaluate(np.array([1.+2j, 2., 3., 4., 5., 6.]).reshape((3, 2))))
    ///
    /// Yields `[[ 4.+4.j] [14.+0.j] [32.+0.j]]`
    ///
    /// Parameters
    /// ----------
    /// inputs: npt.ArrayLike
    ///     The input values or batches to evaluate.
    #[gen_stub(override_return_type(
        type_repr = "numpy.typing.NDArray[numpy.complex128]",
        imports = ("numpy.typing", "numpy")
    ))]
    #[pyo3(signature = (inputs))]
    fn evaluate_complex<'py>(
        slf: &Bound<'py, Self>,
        py: Python<'py>,
        #[gen_stub(override_type(
            type_repr = "numpy.typing.ArrayLike",
            imports = ("numpy.typing",),
        ))]
        inputs: EvaluationInput<'py, Complex64, IxDyn>,
    ) -> PyResult<Bound<'py, PyAny>> {
        #[cfg(feature = "native_code_generation")]
        if let Some((eval, input_len, output_len)) = Self::jit_complex_snapshot(slf)? {
            let arr = reshape_evaluator_inputs(CowArray::from(inputs.as_array()), input_len)?;

            let n_inputs = arr.shape()[0];
            let arr = if n_inputs > 1 && !arr.is_standard_layout() {
                CowArray::from(arr.as_standard_layout().into_owned())
            } else {
                arr
            };
            let mut out = ArrayD::zeros(&[n_inputs, output_len][..]);

            if n_inputs > 1 {
                let sc = unsafe {
                    std::mem::transmute::<&[Complex64], &[Complex<f64>]>(
                        arr.as_slice().ok_or_else(|| {
                            exceptions::PyValueError::new_err("Failed to convert input to slice")
                        })?,
                    )
                };
                let os = unsafe {
                    std::mem::transmute::<&mut [Complex64], &mut [Complex<f64>]>(
                        out.as_slice_mut().ok_or_else(|| {
                            exceptions::PyValueError::new_err("Failed to convert output to slice")
                        })?,
                    )
                };

                // Python eval callbacks attach again, also from SymJIT worker threads.
                detach(py, || eval.batch_evaluate(sc, os, n_inputs));
            } else {
                for (i, mut o) in arr.axis_iter(Axis(0)).zip(out.axis_iter_mut(Axis(0))) {
                    let sc = unsafe {
                        std::mem::transmute::<&[Complex64], &[Complex<f64>]>(
                            i.as_slice().ok_or_else(|| {
                                exceptions::PyValueError::new_err(
                                    "Failed to convert input to slice",
                                )
                            })?,
                        )
                    };
                    let os = unsafe {
                        std::mem::transmute::<&mut [Complex64], &mut [Complex<f64>]>(
                            o.as_slice_mut().ok_or_else(|| {
                                exceptions::PyValueError::new_err(
                                    "Failed to convert output to slice",
                                )
                            })?,
                        )
                    };

                    eval.evaluate(sc, os);
                }
            }
            return inputs.output(out, py);
        }

        let this = slf.try_borrow()?;
        let arr = reshape_evaluator_inputs(
            CowArray::from(inputs.as_array()),
            this.eval_complex.get_input_len(),
        )?;

        let n_inputs = arr.shape()[0];
        let mut out = ArrayD::zeros(&[n_inputs, this.eval_complex.get_output_len()][..]);

        // Evaluate a batch on a copy, see `evaluate`.
        let mut copy;
        let mut this_mut;
        let eval = if n_inputs > 1 {
            copy = this.eval_complex.clone();
            drop(this);
            &mut copy
        } else {
            drop(this);
            this_mut = slf.try_borrow_mut()?;
            &mut this_mut.eval_complex
        };
        detach_for_batch(py, n_inputs, || -> PyResult<()> {
            for (i, mut o) in arr.axis_iter(Axis(0)).zip(out.axis_iter_mut(Axis(0))) {
                let sc = unsafe {
                    std::mem::transmute::<&[Complex64], &[Complex<f64>]>(i.as_slice().ok_or_else(
                        || exceptions::PyValueError::new_err("Failed to convert input to slice"),
                    )?)
                };
                let os = unsafe {
                    std::mem::transmute::<&mut [Complex64], &mut [Complex<f64>]>(
                        o.as_slice_mut().ok_or_else(|| {
                            exceptions::PyValueError::new_err("Failed to convert output to slice")
                        })?,
                    )
                };

                eval.try_evaluate(sc, os)
                    .map_err(|error| exceptions::PyValueError::new_err(error.to_string()))?;
            }
            Ok(())
        })?;

        inputs.output(out, py)
    }

    /// Evaluate the expression for a single complex input, represented as a tuple of real and imaginary parts.
    /// The precision of the input parameters is honored, and all constants are converted to a float with a decimal precision set by `decimal_digit_precision`.
    ///
    /// If `decimal_digit_precision` is set to 32, a much faster evaluation using double-float arithmetic is performed.
    ///
    /// Examples
    /// --------
    /// Evaluate the function for a single input with 50 digits of precision:
    ///
    /// >>> from symbolica import *
    /// >>> ev = E('x^2').evaluator([S('x')])
    /// >>> print(ev.evaluate_complex_with_prec(
    /// >>>     [(Decimal('1.234567890121223456789981273238947212312338947923'), Decimal('3.434567890121223356789981273238947212312338947923'))], 50))
    ///
    /// Returns a list of ComplexFloat values. Use `to_decimal_tuple()` for Decimal components.
    ///
    /// Parameters
    /// ----------
    /// inputs: Sequence[ComplexFloat | complex | tuple[Float | float | str | Decimal, Float | float | str | Decimal]]
    ///     The input values or batches to evaluate.
    /// decimal_digit_precision: int
    ///     Positive decimal precision. Invalid precision or input counts raise ValueError.
    fn evaluate_complex_with_prec<'py>(
        &mut self,
        inputs: Vec<PythonMultiPrecisionComplex>,
        decimal_digit_precision: u32,
    ) -> PyResult<Vec<PythonMultiPrecisionComplex>> {
        if decimal_digit_precision == 32 {
            return self.evaluate_double_float_complex(inputs);
        }

        let prec = Float::decimal_digits_to_bits(decimal_digit_precision as f64)
            .map_err(exceptions::PyValueError::new_err)?;

        if self
            .eval_arb_prec_complex
            .as_ref()
            .is_none_or(|(cached_prec, _)| *cached_prec != prec)
        {
            // build a new arb prec evaluator with the desired precision
            self.eval_arb_prec_complex = Some((
                prec,
                self.eval_complex
                    .set_coeff(&self.rational_constants)
                    .map_coeff_with_prec(
                        &|x| {
                            Complex::new(
                                x.re.to_multi_prec_float(prec),
                                x.im.to_multi_prec_float(prec),
                            )
                        },
                        prec,
                    ),
            ));
        }

        let eval = &mut self.eval_arb_prec_complex.as_mut().unwrap().1;

        let inputs = inputs.into_iter().map(|x| x.0).collect::<Vec<_>>();
        let mut out = vec![
            Complex::new(Float::with_val(prec, 0), Float::with_val(prec, 0));
            self.eval_complex.get_output_len()
        ];
        eval.try_evaluate(&inputs, &mut out)
            .map_err(|error| exceptions::PyValueError::new_err(error.to_string()))?;
        Ok(out.into_iter().map(PythonMultiPrecisionComplex).collect())
    }

    /// Dualize the evaluator to support hyper-dual numbers with the given shape,
    /// indicating the number of derivatives in every variable per term.
    /// This allows for efficient computation of derivatives.
    ///
    /// For example, to compute first derivatives in two variables `x` and `y`,
    /// use `dual_shape = [[0, 0], [1, 0], [0, 1]]`.
    ///
    /// External functions are dualized automatically using their symbolic derivative
    /// rules. Functions appearing in those derivatives must support evaluation.
    /// An explicit function with the suffix `_v` overrides automatic dualization
    /// and computes one component per vector-index tag. The input to these functions
    /// is the flattened vector of all components of all parameters,
    /// followed by all previously computed output components.
    ///
    /// Examples
    /// --------
    ///
    /// >>> from symbolica import *
    /// >>> e1 = E('x^2 + y*x').evaluator([S('x'), S('y')])
    /// >>> e1.dualize([[0, 0], [1, 0], [0, 1]])
    /// >>> r = e1.evaluate([[2., 1., 0., 3., 0., 1.]])
    /// >>> print(r)  # [10, 7, 2]
    ///
    /// Parameters
    /// ----------
    /// dual_shape : list[list[int]]
    ///     The shape of the dual numbers, indicating the number of derivatives
    ///     in every variable per term.
    /// zero_components : Optional[list[tuple[int, int]]]
    ///     A list of components that are known to be zero and can be skipped in the dualization.
    ///     Each component is specified as a tuple of (parameter index, dual index).
    #[pyo3(signature = (dual_shape, zero_components = Vec::new()))]
    fn dualize(
        &mut self,
        dual_shape: Vec<Vec<usize>>,
        zero_components: Vec<(usize, usize)>,
    ) -> PyResult<()> {
        let zero = (0..dual_shape.len())
            .map(|_| Complex::new(Q.zero(), Q.zero()))
            .collect();
        let dual = Dualizer::new(HyperDual::from_values(dual_shape, zero), zero_components);

        let r = self
            .eval_complex
            .set_coeff(&self.rational_constants)
            .vectorize(&dual)
            .map_err(|e| {
                exceptions::PyValueError::new_err(format!("Could not dualize evaluator: {}", e))
            })?;

        self.rational_constants = r.get_constants().to_vec();
        self.eval_complex = r.map_coeff(&|c| Complex::new(c.re.to_f64(), c.im.to_f64()));
        self.eval_real = None;
        #[cfg(feature = "native_code_generation")]
        {
            self.jit_real = None;
            self.jit_complex = None;
        }
        self.eval_arb_prec = None;
        self.eval_arb_prec_complex = None;

        Ok(())
    }

    /// Set which parameters are fully real. This allows for more optimal
    /// assembly output that uses real arithmetic instead of complex arithmetic
    /// where possible.
    ///
    /// You can also set if all encountered sqrt, log, powf, and custom evaluator
    /// operations with real arguments are expected to yield real results.
    ///
    /// Must be called after all optimization functions and merging are performed
    /// on the evaluator, or the registration will be lost.
    ///
    /// Parameters
    /// ----------
    /// real_params: list[int]
    ///     The parameter indices that should be treated as real.
    /// sqrt_real: bool
    ///     Whether square roots should be assumed real.
    /// log_real: bool
    ///     Whether logarithms should be assumed real.
    /// powf_real: bool
    ///     Whether fractional powers should be assumed real.
    /// real_if_args_real: bool
    ///     Whether custom evaluators should yield real results for real arguments.
    /// verbose: bool
    ///     Whether verbose output should be enabled.
    #[pyo3(signature = (real_params, sqrt_real = false, log_real = false, powf_real = false, real_if_args_real = false, verbose = false))]
    fn set_real_params(
        &mut self,
        real_params: Vec<usize>,
        sqrt_real: bool,
        log_real: bool,
        powf_real: bool,
        real_if_args_real: bool,
        verbose: bool,
    ) -> PyResult<()> {
        #[cfg(feature = "native_code_generation")]
        {
            self.jit_complex = None; // force a recompilation
        }
        let mut settings = ComplexEvaluatorSettings::new(sqrt_real, log_real, powf_real, verbose);
        if real_if_args_real {
            settings = settings.real_if_args_real();
        }
        self.eval_complex
            .set_real_params(&real_params, settings)
            .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))
    }

    /// Compile the evaluator to a shared library using C++ and optionally inline assembly and load it.
    ///
    /// You may have to specify `-code=sm_XY` for your architecture `XY` in the compiler flags to prevent a potentially long
    /// JIT compilation upon the first evaluation.
    ///
    /// Parameters
    /// ----------
    /// function_name : str
    ///     The name of the function to generate and compile.
    /// filename : str
    ///     The name of the file to generate.
    /// library_name : str
    ///     The name of the shared library to generate.
    /// number_type :  Literal['real'] | Literal['complex'] | Literal['real_4x'] | Literal['complex_4x'] | Literal['cuda_real'] | Literal['cuda_complex']
    ///     The numeric backend to generate. Use 'real' for double precision or 'complex' for complex double.
    ///     For 4x SIMD runs, use 'real_4x' or 'complex_4x'.
    ///     For GPU runs with CUDA, use 'cuda_real' or 'cuda_complex'.
    /// inline_asm : str
    ///     The inline ASM option can be set to 'default', 'x64', 'avx2', 'aarch64' or 'none'.
    /// optimization_level : int
    ///     The compiler optimization level. This can be set to 0, 1, 2 or 3.
    /// native: bool
    ///     If `True`, compile for the native architecture. This may produce faster code, but is less portable.
    /// compiler_path : str | None
    ///     The custom path to the compiler executable.
    /// compiler_flags : Sequence[str] | None
    ///     The custom flags to pass to the compiler.
    /// custom_header : str | None
    ///     The custom header to include in the generated code.
    /// cuda_number_of_evaluations: int | None
    ///     The number of parallel evaluations to perform on the CUDA device. The input to evaluate must
    ///     have the length `cuda_number_of_evaluations * arg_len`.
    /// cuda_block_size: int | None
    ///     The block size for CUDA kernel launches.
    #[gen_stub(skip)]
    #[cfg(feature = "native_code_generation")]
    #[pyo3(signature =
        (function_name,
        filename,
        library_name,
        number_type,
        inline_asm = "default",
        optimization_level = 3,
        native = true,
        compiler_path = None,
        compiler_flags = None,
        custom_header = None,
        cuda_number_of_evaluations = 1,
        cuda_block_size = 512
    ))]
    fn compile(
        slf: &Bound<'_, Self>,
        function_name: &str,
        filename: &str,
        library_name: &str,
        number_type: &str,
        inline_asm: &str,
        optimization_level: u8,
        native: bool,
        compiler_path: Option<&str>,
        compiler_flags: Option<Vec<String>>,
        custom_header: Option<String>,
        cuda_number_of_evaluations: usize,
        cuda_block_size: usize,
        py: Python,
    ) -> PyResult<Py<PyAny>> {
        let mut options = match number_type {
            "real" | "complex" => CompileOptions {
                optimization_level: optimization_level as usize,
                native,
                ..f64::get_default_compile_options()
            },
            "real_4x" | "complex_4x" => CompileOptions {
                optimization_level: optimization_level as usize,
                native,
                ..<wide::f64x4>::get_default_compile_options()
            },
            "cuda_real" | "cuda_complex" => CompileOptions {
                optimization_level: optimization_level as usize,
                ..CudaRealf64::get_default_compile_options()
            },
            _ => {
                return Err(exceptions::PyValueError::new_err(format!(
                    "Invalid number type {} specified.",
                    number_type,
                )));
            }
        };

        if let Some(compiler_path) = compiler_path {
            options.compiler = compiler_path.to_string();
        }

        if let Some(compiler_flags) = compiler_flags {
            options.args = compiler_flags;
        }

        let inline_asm = match inline_asm.to_lowercase().as_str() {
            "default" => InlineASM::default(),
            "x64" => InlineASM::X64,
            "avx2" => InlineASM::AVX2,
            "aarch64" => InlineASM::AArch64,
            "none" => InlineASM::None,
            _ => {
                return Err(exceptions::PyValueError::new_err(
                    "Invalid inline assembly type specified.",
                ));
            }
        };

        let settings = ExportSettings {
            include_header: true,
            inline_asm,
            custom_header,
            ..Default::default()
        };
        let cuda_settings = CudaLoadSettings {
            number_of_evaluations: cuda_number_of_evaluations,
            block_size: cuda_block_size,
        };

        match number_type {
            "real" => PythonCompiledRealExpressionEvaluator {
                eval: compile_and_load(
                    py,
                    Self::export_cpp::<f64>(slf, filename, function_name, settings)?,
                    library_name,
                    options,
                    |code| code.load(),
                )?,
            }
            .into_py_any(py),
            "complex" => PythonCompiledComplexExpressionEvaluator {
                eval: compile_and_load(
                    py,
                    Self::export_cpp::<Complex<f64>>(slf, filename, function_name, settings)?,
                    library_name,
                    options,
                    |code| code.load(),
                )?,
            }
            .into_py_any(py),
            "real_4x" => PythonCompiledSimdRealExpressionEvaluator {
                eval: compile_and_load(
                    py,
                    Self::export_cpp::<wide::f64x4>(slf, filename, function_name, settings)?,
                    library_name,
                    options,
                    |code| code.load(),
                )?,
            }
            .into_py_any(py),
            "complex_4x" => PythonCompiledSimdComplexExpressionEvaluator {
                eval: compile_and_load(
                    py,
                    Self::export_cpp::<Complex<wide::f64x4>>(
                        slf,
                        filename,
                        function_name,
                        settings,
                    )?,
                    library_name,
                    options,
                    |code| code.load(),
                )?,
            }
            .into_py_any(py),
            "cuda_real" => PythonCompiledCudaRealExpressionEvaluator {
                eval: compile_and_load(
                    py,
                    Self::export_cpp::<CudaRealf64>(slf, filename, function_name, settings)?,
                    library_name,
                    options,
                    |code| code.load_with_settings(cuda_settings),
                )?,
            }
            .into_py_any(py),
            "cuda_complex" => PythonCompiledCudaComplexExpressionEvaluator {
                eval: compile_and_load(
                    py,
                    Self::export_cpp::<CudaComplexf64>(slf, filename, function_name, settings)?,
                    library_name,
                    options,
                    |code| code.load_with_settings(cuda_settings),
                )?,
            }
            .into_py_any(py),
            _ => Err(exceptions::PyValueError::new_err(format!(
                "Invalid number type {} specified.",
                number_type,
            ))),
        }
    }
}

#[cfg(all(feature = "python_stubgen", feature = "native_code_generation"))]
mod compile_stub {
    use super::*;

    static ONE: fn() -> String = || "1".into();
    static THREE: fn() -> String = || "3".into();
    static TRUE_ARG: fn() -> String = || "True".into();
    static CUDA_BLOCK_DEFAULT: fn() -> String = || "256".into();
    static DEFAULT: fn() -> String = || "\"default\"".into();

    submit! {
    PyMethodsInfo {
            struct_id: std::any::TypeId::of::<PythonExpressionEvaluator>,
            attrs: &[],
            getters: &[],
            setters: &[],
            file: "python.rs",
            line: line!(),
            column: column!(),
            methods: &[
                MethodInfo {
                name: "compile",
                parameters: &[
                    ParameterInfo {
                        name: "function_name",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::None,
                        type_info: || <&str>::type_input(),
                    },
                    ParameterInfo {
                        name: "filename",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::None,
                        type_info: || <&str>::type_input(),
                    },
                    ParameterInfo {
                        name: "library_name",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::None,
                        type_info: || <&str>::type_input(),
                    },
                    ParameterInfo {
                        name: "number_type",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::None,
                        type_info: || TypeInfo::unqualified("typing.Literal['real']"),
                    },
                    ParameterInfo {
                        name: "inline_asm",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(DEFAULT),
                        type_info: || <&str>::type_input(),
                    },
                    ParameterInfo {
                        name: "optimization_level",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(THREE),
                        type_info: || Option::<u8>::type_input(),
                    },
                    ParameterInfo {
                        name: "native",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(TRUE_ARG),
                        type_info: || bool::type_input(),
                    },
                    ParameterInfo {
                        name: "compiler_path",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(NONE_ARG),
                        type_info: || Option::<String>::type_input(),
                    },
                    ParameterInfo {
                        name: "compiler_flags",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(NONE_ARG),
                        type_info: || Option::<Vec<String>>::type_input(),
                    },
                    ParameterInfo {
                        name: "custom_header",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(NONE_ARG),
                        type_info: || Option::<String>::type_input(),
                    },

                ],
                is_overload: true,
                r#type: MethodType::Class,
                r#return: || PythonCompiledRealExpressionEvaluator::type_output(),
                doc:
                r#"Compile the evaluator to a shared library using C++ and optionally inline assembly and load it.

Parameters
----------
function_name : str
    The name of the function to generate and compile.
filename : str
    The name of the file to generate.
library_name : str
    The name of the shared library to generate.
number_type : Literal['real'] | Literal['complex'] | Literal['real_4x'] | Literal['complex_4x'] | Literal['cuda_real'] | Literal['cuda_complex']
    The numeric backend to generate. Use 'real' for double precision or 'complex' for complex double.
    For 4x SIMD runs, use 'real_4x' or 'complex_4x'.
    For GPU runs with CUDA, use 'cuda_real' or 'cuda_complex'.
inline_asm : str
    The inline ASM option can be set to 'default', 'x64', 'avx2', 'aarch64' or 'none'.
optimization_level : int
    The compiler optimization level. This can be set to 0, 1, 2 or 3.
native: bool
    If `True`, compile for the native architecture. This may produce faster code, but is less portable.
compiler_path : str | None
    The custom path to the compiler executable.
compiler_flags : Sequence[str] | None
    The custom flags to pass to the compiler.
custom_header : str | None
    The custom header to include in the generated code."#,
                is_async: false,
                deprecated: None,
                type_ignored: None,
            },
            MethodInfo {
                name: "compile",
                parameters: &[
                    ParameterInfo {
                        name: "function_name",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::None,
                        type_info: || <&str>::type_input(),
                    },
                    ParameterInfo {
                        name: "filename",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::None,
                        type_info: || <&str>::type_input(),
                    },
                    ParameterInfo {
                        name: "library_name",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::None,
                        type_info: || <&str>::type_input(),
                    },
                    ParameterInfo {
                        name: "number_type",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::None,
                        type_info: || TypeInfo::unqualified("typing.Literal['complex']"),
                    },
                    ParameterInfo {
                        name: "inline_asm",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(DEFAULT),
                        type_info: || <&str>::type_input(),
                    },
                    ParameterInfo {
                        name: "optimization_level",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(THREE),
                        type_info: || Option::<u8>::type_input(),
                    },
                    ParameterInfo {
                        name: "native",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(TRUE_ARG),
                        type_info: || bool::type_input(),
                    },
                    ParameterInfo {
                        name: "compiler_path",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(NONE_ARG),
                        type_info: || Option::<String>::type_input(),
                    },
                    ParameterInfo {
                        name: "compiler_flags",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(NONE_ARG),
                        type_info: || Option::<Vec<String>>::type_input(),
                    },
                    ParameterInfo {
                        name: "custom_header",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(NONE_ARG),
                        type_info: || Option::<String>::type_input(),
                    },

                ],
                r#type: MethodType::Class,
                r#return: || PythonCompiledComplexExpressionEvaluator::type_output(),
                doc:
                r#"Compile the evaluator to a shared library using C++ and optionally inline assembly and load it.

Parameters
----------
function_name : str
    The name of the function to generate and compile.
filename : str
    The name of the file to generate.
library_name : str
    The name of the shared library to generate.
number_type : Literal['real'] | Literal['complex'] | Literal['real_4x'] | Literal['complex_4x'] | Literal['cuda_real'] | Literal['cuda_complex']
    The numeric backend to generate. Use 'real' for double precision or 'complex' for complex double.
    For 4x SIMD runs, use 'real_4x' or 'complex_4x'.
    For GPU runs with CUDA, use 'cuda_real' or 'cuda_complex'.
inline_asm : str
    The inline ASM option can be set to 'default', 'x64', 'avx2', 'aarch64' or 'none'.
optimization_level : int
    The compiler optimization level. This can be set to 0, 1, 2 or 3.
native: bool
    If `True`, compile for the native architecture. This may produce faster code, but is less portable.
compiler_path : str | None
    The custom path to the compiler executable.
compiler_flags : Sequence[str] | None
    The custom flags to pass to the compiler.
custom_header : str | None
    The custom header to include in the generated code."#,
                is_async: false,
                deprecated: None,
                type_ignored: None,
                is_overload: true,
            },
            MethodInfo {
                name: "compile",
                parameters: &[
                    ParameterInfo {
                        name: "function_name",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::None,
                        type_info: || <&str>::type_input(),
                    },
                    ParameterInfo {
                        name: "filename",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::None,
                        type_info: || <&str>::type_input(),
                    },
                    ParameterInfo {
                        name: "library_name",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::None,
                        type_info: || <&str>::type_input(),
                    },
                    ParameterInfo {
                        name: "number_type",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::None,
                        type_info: || TypeInfo::unqualified("typing.Literal['real_4x']"),
                    },
                    ParameterInfo {
                        name: "inline_asm",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(DEFAULT),
                        type_info: || <&str>::type_input(),
                    },
                    ParameterInfo {
                        name: "optimization_level",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(THREE),
                        type_info: || Option::<u8>::type_input(),
                    },
                    ParameterInfo {
                        name: "native",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(TRUE_ARG),
                        type_info: || bool::type_input(),
                    },
                    ParameterInfo {
                        name: "compiler_path",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(NONE_ARG),
                        type_info: || Option::<String>::type_input(),
                    },
                    ParameterInfo {
                        name: "compiler_flags",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(NONE_ARG),
                        type_info: || Option::<Vec<String>>::type_input(),
                    },
                    ParameterInfo {
                        name: "custom_header",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(NONE_ARG),
                        type_info: || Option::<String>::type_input(),
                    },

                ],
                r#type: MethodType::Class,
                r#return: || PythonCompiledSimdRealExpressionEvaluator::type_output(),
                doc:
                r#"Compile the evaluator to a shared library with 4x SIMD using C++ and optionally inline assembly and load it.

Parameters
----------
function_name : str
    The name of the function to generate and compile.
filename : str
    The name of the file to generate.
library_name : str
    The name of the shared library to generate.
number_type : Literal['real'] | Literal['complex'] | Literal['real_4x'] | Literal['complex_4x'] | Literal['cuda_real'] | Literal['cuda_complex']
    The numeric backend to generate. Use 'real' for double precision or 'complex' for complex double.
    For 4x SIMD runs, use 'real_4x' or 'complex_4x'.
    For GPU runs with CUDA, use 'cuda_real' or 'cuda_complex'.
inline_asm : str
    The inline ASM option can be set to 'default', 'x64', 'avx2', 'aarch64' or 'none'.
optimization_level : int
    The compiler optimization level. This can be set to 0, 1, 2 or 3.
native: bool
    If `True`, compile for the native architecture. This may produce faster code, but is less portable.
compiler_path : str | None
    The custom path to the compiler executable.
compiler_flags : Sequence[str] | None
    The custom flags to pass to the compiler.
custom_header : str | None
    The custom header to include in the generated code."#,
                is_async: false,
                deprecated: None,
                type_ignored: None,
                is_overload: true,
            },
            MethodInfo {
                name: "compile",
                parameters: &[
                    ParameterInfo {
                        name: "function_name",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::None,
                        type_info: || <&str>::type_input(),
                    },
                    ParameterInfo {
                        name: "filename",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::None,
                        type_info: || <&str>::type_input(),
                    },
                    ParameterInfo {
                        name: "library_name",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::None,
                        type_info: || <&str>::type_input(),
                    },
                    ParameterInfo {
                        name: "number_type",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::None,
                        type_info: || TypeInfo::unqualified("typing.Literal['complex_4x']"),
                    },
                    ParameterInfo {
                        name: "inline_asm",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(DEFAULT),
                        type_info: || <&str>::type_input(),
                    },
                    ParameterInfo {
                        name: "optimization_level",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(THREE),
                        type_info: || Option::<u8>::type_input(),
                    },
                    ParameterInfo {
                        name: "native",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(TRUE_ARG),
                        type_info: || bool::type_input(),
                    },
                    ParameterInfo {
                        name: "compiler_path",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(NONE_ARG),
                        type_info: || Option::<String>::type_input(),
                    },
                    ParameterInfo {
                        name: "compiler_flags",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(NONE_ARG),
                        type_info: || Option::<Vec<String>>::type_input(),
                    },
                    ParameterInfo {
                        name: "custom_header",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(NONE_ARG),
                        type_info: || Option::<String>::type_input(),
                    },

                ],
                r#type: MethodType::Class,
                r#return: || PythonCompiledSimdComplexExpressionEvaluator::type_output(),
                doc:
                r#"Compile the evaluator to a shared library with 4x SIMD using C++ and optionally inline assembly and load it.

Parameters
----------
function_name : str
    The name of the function to generate and compile.
filename : str
    The name of the file to generate.
library_name : str
    The name of the shared library to generate.
number_type : Literal['real'] | Literal['complex'] | Literal['real_4x'] | Literal['complex_4x'] | Literal['cuda_real'] | Literal['cuda_complex']
    The numeric backend to generate. Use 'real' for double precision or 'complex' for complex double.
    For 4x SIMD runs, use 'real_4x' or 'complex_4x'.
    For GPU runs with CUDA, use 'cuda_real' or 'cuda_complex'.
inline_asm : str
    The inline ASM option can be set to 'default', 'x64', 'avx2', 'aarch64' or 'none'.
optimization_level : int
    The compiler optimization level. This can be set to 0, 1, 2 or 3.
native: bool
    If `True`, compile for the native architecture. This may produce faster code, but is less portable.
compiler_path : str | None
    The custom path to the compiler executable.
compiler_flags : Sequence[str] | None
    The custom flags to pass to the compiler.
custom_header : str | None
    The custom header to include in the generated code."#,
                is_async: false,
                deprecated: None,
                type_ignored: None,
                is_overload: true,
            },
            MethodInfo {
                name: "compile",
                parameters: &[
                    ParameterInfo {
                        name: "function_name",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::None,
                        type_info: || <&str>::type_input(),
                    },
                    ParameterInfo {
                        name: "filename",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::None,
                        type_info: || <&str>::type_input(),
                    },
                    ParameterInfo {
                        name: "library_name",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::None,
                        type_info: || <&str>::type_input(),
                    },
                    ParameterInfo {
                        name: "number_type",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::None,
                        type_info: || TypeInfo::unqualified("typing.Literal['cuda_real']"),
                    },
                    ParameterInfo {
                        name: "inline_asm",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(DEFAULT),
                        type_info: || <&str>::type_input(),
                    },
                    ParameterInfo {
                        name: "optimization_level",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(THREE),
                        type_info: || Option::<u8>::type_input(),
                    },
                    ParameterInfo {
                        name: "native",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(TRUE_ARG),
                        type_info: || bool::type_input(),
                    },
                    ParameterInfo {
                        name: "compiler_path",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(NONE_ARG),
                        type_info: || Option::<String>::type_input(),
                    },
                    ParameterInfo {
                        name: "compiler_flags",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(NONE_ARG),
                        type_info: || Option::<Vec<String>>::type_input(),
                    },
                    ParameterInfo {
                        name: "custom_header",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(NONE_ARG),
                        type_info: || Option::<String>::type_input(),
                    },
                    ParameterInfo {
                        name: "cuda_number_of_evaluations",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(ONE),
                        type_info: || Option::<usize>::type_input(),
                    },
                    ParameterInfo {
                        name: "cuda_block_size",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(CUDA_BLOCK_DEFAULT),
                        type_info: || Option::<usize>::type_input(),
                    },
                ],
                r#type: MethodType::Class,
                r#return: || PythonCompiledCudaRealExpressionEvaluator::type_output(),
                doc:
                r#"Compile the evaluator to a shared library using C++ and optionally inline assembly and load it.

You may have to specify `-code=sm_XY` for your architecture `XY` in the compiler flags to prevent a potentially long
JIT compilation upon the first evaluation.

Parameters
----------
function_name : str
    The name of the function to generate and compile.
filename : str
    The name of the file to generate.
library_name : str
    The name of the shared library to generate.
number_type : Literal['real'] | Literal['complex'] | Literal['real_4x'] | Literal['complex_4x'] | Literal['cuda_real'] | Literal['cuda_complex']
    The numeric backend to generate. Use 'real' for double precision or 'complex' for complex double.
    For 4x SIMD runs, use 'real_4x' or 'complex_4x'.
    For GPU runs with CUDA, use 'cuda_real' or 'cuda_complex'.
inline_asm : str
    The inline ASM option can be set to 'default', 'x64', 'avx2', 'aarch64' or 'none'.
optimization_level : int
    The compiler optimization level. This can be set to 0, 1, 2 or 3.
native: bool
    If `True`, compile for the native architecture. This may produce faster code, but is less portable.
compiler_path : str | None
    The custom path to the compiler executable.
compiler_flags : Sequence[str] | None
    The custom flags to pass to the compiler.
custom_header : str | None
    The custom header to include in the generated code.
cuda_number_of_evaluations: int | None
    The number of parallel evaluations to perform on the CUDA device. The input to evaluate must
    have the length `cuda_number_of_evaluations * arg_len`.
cuda_block_size: int | None
    The block size for CUDA kernel launches."#,
                is_async: false,
                deprecated: None,
                type_ignored: None,
                is_overload: true,
            },
            MethodInfo {
                name: "compile",
                parameters: &[
                    ParameterInfo {
                        name: "function_name",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::None,
                        type_info: || <&str>::type_input(),
                    },
                    ParameterInfo {
                        name: "filename",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::None,
                        type_info: || <&str>::type_input(),
                    },
                    ParameterInfo {
                        name: "library_name",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::None,
                        type_info: || <&str>::type_input(),
                    },
                    ParameterInfo {
                        name: "number_type",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::None,
                        type_info: || TypeInfo::unqualified("typing.Literal['cuda_complex']"),
                    },
                    ParameterInfo {
                        name: "inline_asm",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(DEFAULT),
                        type_info: || <&str>::type_input(),
                    },
                    ParameterInfo {
                        name: "optimization_level",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(THREE),
                        type_info: || Option::<u8>::type_input(),
                    },
                    ParameterInfo {
                        name: "native",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(TRUE_ARG),
                        type_info: || bool::type_input(),
                    },
                    ParameterInfo {
                        name: "compiler_path",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(NONE_ARG),
                        type_info: || Option::<String>::type_input(),
                    },
                    ParameterInfo {
                        name: "compiler_flags",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(NONE_ARG),
                        type_info: || Option::<Vec<String>>::type_input(),
                    },
                    ParameterInfo {
                        name: "custom_header",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(NONE_ARG),
                        type_info: || Option::<String>::type_input(),
                    },
                    ParameterInfo {
                        name: "cuda_number_of_evaluations",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(ONE),
                        type_info: || Option::<usize>::type_input(),
                    },
                    ParameterInfo {
                        name: "cuda_block_size",
                        kind: ParameterKind::PositionalOrKeyword,
                        default: ParameterDefault::Expr(CUDA_BLOCK_DEFAULT),
                        type_info: || Option::<usize>::type_input(),
                    },
                ],
                r#type: MethodType::Class,
                r#return: || PythonCompiledCudaComplexExpressionEvaluator::type_output(),
                doc:
                r#"Compile the evaluator to a shared library using C++ and optionally inline assembly and load it.

You may have to specify `-code=sm_XY` for your architecture `XY` in the compiler flags to prevent a potentially long
JIT compilation upon the first evaluation.

Parameters
----------
function_name : str
    The name of the function to generate and compile.
filename : str
    The name of the file to generate.
library_name : str
    The name of the shared library to generate.
number_type :  Literal['real'] | Literal['complex'] | Literal['real_4x'] | Literal['complex_4x'] | Literal['cuda_real'] | Literal['cuda_complex']
    The numeric backend to generate. Use 'real' for double precision or 'complex' for complex double.
    For 4x SIMD runs, use 'real_4x' or 'complex_4x'.
    For GPU runs with CUDA, use 'cuda_real' or 'cuda_complex'.
inline_asm : str
    The inline ASM option can be set to 'default', 'x64', 'avx2', 'aarch64' or 'none'.
optimization_level : int
    The compiler optimization level. This can be set to 0, 1, 2 or 3.
native: bool
    If `True`, compile for the native architecture. This may produce faster code, but is less portable.
compiler_path : str | None
    The custom path to the compiler executable.
compiler_flags : Sequence[str] | None
    The custom flags to pass to the compiler.
custom_header : str | None
    The custom header to include in the generated code.
cuda_number_of_evaluations: int | None
    The number of parallel evaluations to perform on the CUDA device. The input to evaluate must
    have the length `cuda_number_of_evaluations * arg_len`.
cuda_block_size: int | None
    The block size for CUDA kernel launches."#,
                is_async: false,
                deprecated: None,
                type_ignored: None,
                is_overload: true,
            }

              ],
        }
    }
}

/// A compiled and optimized evaluator for expressions.
///
/// `evaluate` releases the GIL while it evaluates a batch. Threads that share an evaluator
/// evaluate one after the other, so give each thread its own copy, made with `copy.copy`,
/// to evaluate in parallel.
#[cfg(feature = "native_code_generation")]
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(
    from_py_object,
    name = "CompiledRealEvaluator",
    module = "symbolica.core"
)]
#[derive(Clone)]
pub struct PythonCompiledRealExpressionEvaluator {
    pub eval: CompiledRealEvaluator,
}

#[cfg(feature = "native_code_generation")]
#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonCompiledRealExpressionEvaluator {
    /// Load a compiled library, previously generated with `Evaluator.compile`.
    #[classmethod]
    fn load(_cls: &Bound<'_, PyType>, filename: &str, function_name: &str) -> PyResult<Self> {
        Ok(Self {
            eval: CompiledRealEvaluator::load(filename, function_name)
                .map_err(|e| exceptions::PyValueError::new_err(format!("Load error: {}", e)))?,
        })
    }

    /// Copy the evaluator. The copy shares the loaded library but has its own
    /// evaluation buffers, so that each thread can evaluate its own copy.
    fn __copy__(&self) -> Self {
        self.clone()
    }

    /// Copy the evaluator. The copy shares the loaded library but has its own
    /// evaluation buffers.
    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    /// Evaluate the expression for multiple inputs and return the results.
    /// For best performance, use NumPy arrays for input; results are returned as
    /// NumPy arrays when NumPy is installed and as nested Python lists otherwise.
    #[gen_stub(override_return_type(
        type_repr = "numpy.typing.NDArray[numpy.float64]",
        imports = ("numpy.typing", "numpy")
    ))]
    #[pyo3(signature = (inputs))]
    fn evaluate<'py>(
        slf: &Bound<'py, Self>,
        #[gen_stub(override_type(
            type_repr = "numpy.typing.ArrayLike",
            imports = ("numpy.typing",),
        ))]
        inputs: EvaluationInput<'py, f64, IxDyn>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut this = borrow_mut_waiting(slf)?;
        let arr =
            reshape_evaluator_inputs(CowArray::from(inputs.as_array()), this.eval.get_input_len())?;

        let n_inputs = arr.shape()[0];
        let mut out = ArrayD::zeros(&[n_inputs, this.eval.get_output_len()][..]);
        let eval = &mut this.eval;
        detach_for_batch(py, n_inputs, || -> PyResult<()> {
            for (i, mut o) in arr.axis_iter(Axis(0)).zip(out.axis_iter_mut(Axis(0))) {
                eval.evaluate(
                    i.as_slice().ok_or_else(|| {
                        exceptions::PyValueError::new_err("Failed to convert input to slice")
                    })?,
                    o.as_slice_mut().ok_or_else(|| {
                        exceptions::PyValueError::new_err("Failed to convert output to slice")
                    })?,
                );
            }
            Ok(())
        })?;

        inputs.output(out, py)
    }
}

/// A compiled and optimized evaluator for expressions.
///
/// `evaluate` releases the GIL while it evaluates a batch. Threads that share an evaluator
/// evaluate one after the other, so give each thread its own copy, made with `copy.copy`,
/// to evaluate in parallel.
#[cfg(feature = "native_code_generation")]
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(
    from_py_object,
    name = "CompiledSimdRealEvaluator",
    module = "symbolica.core"
)]
#[derive(Clone)]
pub struct PythonCompiledSimdRealExpressionEvaluator {
    pub eval: CompiledSimdRealEvaluator,
}

#[cfg(feature = "native_code_generation")]
#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonCompiledSimdRealExpressionEvaluator {
    /// Load a compiled library, previously generated with `Evaluator.compile`.
    #[classmethod]
    fn load(_cls: &Bound<'_, PyType>, filename: &str, function_name: &str) -> PyResult<Self> {
        Ok(Self {
            eval: CompiledSimdRealEvaluator::load(filename, function_name)
                .map_err(|e| exceptions::PyValueError::new_err(format!("Load error: {}", e)))?,
        })
    }

    /// Copy the evaluator. The copy shares the loaded library but has its own
    /// evaluation buffers, so that each thread can evaluate its own copy.
    fn __copy__(&self) -> Self {
        self.clone()
    }

    /// Copy the evaluator. The copy shares the loaded library but has its own
    /// evaluation buffers.
    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    /// Evaluate the expression for multiple inputs and return the results.
    /// For best performance, use NumPy arrays for input; results are returned as
    /// NumPy arrays when NumPy is installed and as nested Python lists otherwise.
    #[gen_stub(override_return_type(
        type_repr = "numpy.typing.NDArray[numpy.float64]",
        imports = ("numpy.typing", "numpy")
    ))]
    #[pyo3(signature = (inputs))]
    fn evaluate<'py>(
        slf: &Bound<'py, Self>,
        #[gen_stub(override_type(
            type_repr = "numpy.typing.ArrayLike",
            imports = ("numpy.typing",),
        ))]
        inputs: EvaluationInput<'py, f64, IxDyn>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut this = borrow_mut_waiting(slf)?;
        let arr =
            reshape_evaluator_inputs(CowArray::from(inputs.as_array()), this.eval.get_input_len())?;

        let n_inputs = arr.shape()[0];
        let mut out = ArrayD::zeros(&[n_inputs, this.eval.get_output_len()][..]);

        let args = arr
            .as_slice()
            .ok_or_else(|| exceptions::PyValueError::new_err("Failed to convert input to slice"))?;
        let out_slice = out.as_slice_mut().ok_or_else(|| {
            exceptions::PyValueError::new_err("Failed to convert output to slice")
        })?;
        let eval = &mut this.eval;
        detach_for_batch(py, n_inputs, || {
            eval.evaluate_batch(n_inputs, args, out_slice)
        })
        .map_err(|e| exceptions::PyValueError::new_err(format!("Batch error: {}", e)))?;

        inputs.output(out, py)
    }
}

/// A compiled and optimized evaluator for expressions.
///
/// `evaluate` releases the GIL while it evaluates a batch. Threads that share an evaluator
/// evaluate one after the other, so give each thread its own copy, made with `copy.copy`,
/// to evaluate in parallel.
#[cfg(feature = "native_code_generation")]
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(
    from_py_object,
    name = "CompiledCudaRealEvaluator",
    module = "symbolica.core"
)]
#[derive(Clone)]
pub struct PythonCompiledCudaRealExpressionEvaluator {
    pub eval: CompiledCudaRealEvaluator,
}

#[cfg(feature = "native_code_generation")]
#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonCompiledCudaRealExpressionEvaluator {
    /// Load a compiled library, previously generated with `Evaluator.compile`.
    #[pyo3(signature =
        (filename, function_name, number_of_evaluations, block_size = 512))]
    #[classmethod]
    fn load(
        _cls: &Bound<'_, PyType>,
        filename: &str,
        function_name: &str,
        number_of_evaluations: usize,
        block_size: usize,
    ) -> PyResult<Self> {
        Ok(Self {
            eval: CompiledCudaRealEvaluator::load_with_settings(
                filename,
                function_name,
                CudaLoadSettings {
                    number_of_evaluations,
                    block_size,
                },
            )
            .map_err(|e| exceptions::PyValueError::new_err(format!("Load error: {}", e)))?,
        })
    }

    /// Copy the evaluator. The copy shares the loaded library but has its own
    /// evaluation buffers, so that each thread can evaluate its own copy.
    fn __copy__(&self) -> Self {
        self.clone()
    }

    /// Copy the evaluator. The copy shares the loaded library but has its own
    /// evaluation buffers.
    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    /// Evaluate the expression for multiple inputs and return the results.
    /// For best performance, use NumPy arrays for input; results are returned as
    /// NumPy arrays when NumPy is installed and as nested Python lists otherwise.
    #[gen_stub(override_return_type(
        type_repr = "numpy.typing.NDArray[numpy.float64]",
        imports = ("numpy.typing", "numpy")
    ))]
    #[pyo3(signature = (inputs))]
    fn evaluate<'py>(
        slf: &Bound<'py, Self>,
        #[gen_stub(override_type(
            type_repr = "numpy.typing.ArrayLike",
            imports = ("numpy.typing",),
        ))]
        inputs: EvaluationInput<'py, f64, IxDyn>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut this = borrow_mut_waiting(slf)?;
        let arr =
            reshape_evaluator_inputs(CowArray::from(inputs.as_array()), this.eval.get_input_len())?;

        let n_inputs = arr.shape()[0];
        let mut out = ArrayD::zeros(&[n_inputs, this.eval.get_output_len()][..]);

        let args = arr
            .as_slice()
            .ok_or_else(|| exceptions::PyValueError::new_err("Failed to convert input to slice"))?;
        let out_slice = out.as_slice_mut().ok_or_else(|| {
            exceptions::PyValueError::new_err("Failed to convert output to slice")
        })?;
        let eval = &mut this.eval;
        detach(py, || eval.evaluate(args, out_slice))
            .map_err(|e| exceptions::PyValueError::new_err(format!("Evaluation error: {}", e)))?;

        inputs.output(out, py)
    }
}

/// A compiled and optimized evaluator for expressions.
///
/// `evaluate` releases the GIL while it evaluates a batch. Threads that share an evaluator
/// evaluate one after the other, so give each thread its own copy, made with `copy.copy`,
/// to evaluate in parallel.
#[cfg(feature = "native_code_generation")]
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(
    from_py_object,
    name = "CompiledCudaComplexEvaluator",
    module = "symbolica.core"
)]
#[derive(Clone)]
pub struct PythonCompiledCudaComplexExpressionEvaluator {
    pub eval: CompiledCudaComplexEvaluator,
}

#[cfg(feature = "native_code_generation")]
#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonCompiledCudaComplexExpressionEvaluator {
    /// Load a compiled library, previously generated with `Evaluator.compile`.
    #[pyo3(signature =
        (filename, function_name, number_of_evaluations, block_size = 512))]
    #[classmethod]
    fn load(
        _cls: &Bound<'_, PyType>,
        filename: &str,
        function_name: &str,
        number_of_evaluations: usize,
        block_size: usize,
    ) -> PyResult<Self> {
        Ok(Self {
            eval: CompiledCudaComplexEvaluator::load_with_settings(
                filename,
                function_name,
                CudaLoadSettings {
                    number_of_evaluations,
                    block_size,
                },
            )
            .map_err(|e| exceptions::PyValueError::new_err(format!("Load error: {}", e)))?,
        })
    }

    /// Copy the evaluator. The copy shares the loaded library but has its own
    /// evaluation buffers, so that each thread can evaluate its own copy.
    fn __copy__(&self) -> Self {
        self.clone()
    }

    /// Copy the evaluator. The copy shares the loaded library but has its own
    /// evaluation buffers.
    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    /// Evaluate the expression for multiple inputs and return the results.
    /// For best performance, use NumPy arrays for input; results are returned as
    /// NumPy arrays when NumPy is installed and as nested Python lists otherwise.
    #[gen_stub(override_return_type(
        type_repr = "numpy.typing.NDArray[numpy.complex128]",
        imports = ("numpy.typing", "numpy")
    ))]
    #[pyo3(signature = (inputs))]
    fn evaluate<'py>(
        slf: &Bound<'py, Self>,
        #[gen_stub(override_type(
            type_repr = "numpy.typing.ArrayLike",
            imports = ("numpy.typing",),
        ))]
        inputs: EvaluationInput<'py, Complex64, IxDyn>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut this = borrow_mut_waiting(slf)?;
        let arr =
            reshape_evaluator_inputs(CowArray::from(inputs.as_array()), this.eval.get_input_len())?;

        let n_inputs = arr.shape()[0];
        let mut out = ArrayD::zeros(&[n_inputs, this.eval.get_output_len()][..]);

        let sc = unsafe {
            std::mem::transmute::<&[Complex64], &[Complex<f64>]>(arr.as_slice().ok_or_else(
                || exceptions::PyValueError::new_err("Failed to convert input to slice"),
            )?)
        };
        let os = unsafe {
            std::mem::transmute::<&mut [Complex64], &mut [Complex<f64>]>(
                out.as_slice_mut().ok_or_else(|| {
                    exceptions::PyValueError::new_err("Failed to convert output to slice")
                })?,
            )
        };

        let eval = &mut this.eval;
        detach(py, || eval.evaluate(sc, os))
            .map_err(|e| exceptions::PyValueError::new_err(format!("Evaluation error: {}", e)))?;

        inputs.output(out, py)
    }
}

/// A compiled and optimized evaluator for expressions.
///
/// `evaluate` releases the GIL while it evaluates a batch. Threads that share an evaluator
/// evaluate one after the other, so give each thread its own copy, made with `copy.copy`,
/// to evaluate in parallel.
#[cfg(feature = "native_code_generation")]
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(
    from_py_object,
    name = "CompiledComplexEvaluator",
    module = "symbolica.core"
)]
#[derive(Clone)]
pub struct PythonCompiledComplexExpressionEvaluator {
    pub eval: CompiledComplexEvaluator,
}

#[cfg(feature = "native_code_generation")]
#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonCompiledComplexExpressionEvaluator {
    /// Load a compiled library, previously generated with `Evaluator.compile`.
    #[classmethod]
    fn load(_cls: &Bound<'_, PyType>, filename: &str, function_name: &str) -> PyResult<Self> {
        Ok(Self {
            eval: CompiledComplexEvaluator::load(filename, function_name)
                .map_err(|e| exceptions::PyValueError::new_err(format!("Load error: {}", e)))?,
        })
    }

    /// Copy the evaluator. The copy shares the loaded library but has its own
    /// evaluation buffers, so that each thread can evaluate its own copy.
    fn __copy__(&self) -> Self {
        self.clone()
    }

    /// Copy the evaluator. The copy shares the loaded library but has its own
    /// evaluation buffers.
    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    /// Evaluate the expression for multiple inputs and return the results.
    /// For best performance, use NumPy arrays for input; results are returned as
    /// NumPy arrays when NumPy is installed and as nested Python lists otherwise.
    #[gen_stub(override_return_type(
        type_repr = "numpy.typing.NDArray[numpy.complex128]",
        imports = ("numpy.typing", "numpy")
    ))]
    #[pyo3(signature = (inputs))]
    fn evaluate<'py>(
        slf: &Bound<'py, Self>,
        #[gen_stub(override_type(
            type_repr = "numpy.typing.ArrayLike",
            imports = ("numpy.typing",),
        ))]
        inputs: EvaluationInput<'py, Complex64, IxDyn>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut this = borrow_mut_waiting(slf)?;
        let arr =
            reshape_evaluator_inputs(CowArray::from(inputs.as_array()), this.eval.get_input_len())?;

        let n_inputs = arr.shape()[0];
        let mut out = ArrayD::zeros(&[n_inputs, this.eval.get_output_len()][..]);
        let eval = &mut this.eval;
        detach_for_batch(py, n_inputs, || -> PyResult<()> {
            for (i, mut o) in arr.axis_iter(Axis(0)).zip(out.axis_iter_mut(Axis(0))) {
                let sc = unsafe {
                    std::mem::transmute::<&[Complex64], &[Complex<f64>]>(i.as_slice().ok_or_else(
                        || exceptions::PyValueError::new_err("Failed to convert input to slice"),
                    )?)
                };
                let os = unsafe {
                    std::mem::transmute::<&mut [Complex64], &mut [Complex<f64>]>(
                        o.as_slice_mut().ok_or_else(|| {
                            exceptions::PyValueError::new_err("Failed to convert output to slice")
                        })?,
                    )
                };

                eval.evaluate(sc, os);
            }
            Ok(())
        })?;

        inputs.output(out, py)
    }
}

/// A compiled and optimized evaluator for expressions.
///
/// `evaluate` releases the GIL while it evaluates a batch. Threads that share an evaluator
/// evaluate one after the other, so give each thread its own copy, made with `copy.copy`,
/// to evaluate in parallel.
#[cfg(feature = "native_code_generation")]
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(
    from_py_object,
    name = "CompiledSimdComplexEvaluator",
    module = "symbolica.core"
)]
#[derive(Clone)]
pub struct PythonCompiledSimdComplexExpressionEvaluator {
    pub eval: CompiledSimdComplexEvaluator,
}

#[cfg(feature = "native_code_generation")]
#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonCompiledSimdComplexExpressionEvaluator {
    /// Load a compiled library, previously generated with `Evaluator.compile`.
    #[classmethod]
    fn load(_cls: &Bound<'_, PyType>, filename: &str, function_name: &str) -> PyResult<Self> {
        Ok(Self {
            eval: CompiledSimdComplexEvaluator::load(filename, function_name)
                .map_err(|e| exceptions::PyValueError::new_err(format!("Load error: {}", e)))?,
        })
    }

    /// Copy the evaluator. The copy shares the loaded library but has its own
    /// evaluation buffers, so that each thread can evaluate its own copy.
    fn __copy__(&self) -> Self {
        self.clone()
    }

    /// Copy the evaluator. The copy shares the loaded library but has its own
    /// evaluation buffers.
    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    /// Evaluate the expression for multiple inputs and return the results.
    /// For best performance, use NumPy arrays for input; results are returned as
    /// NumPy arrays when NumPy is installed and as nested Python lists otherwise.
    #[gen_stub(override_return_type(
        type_repr = "numpy.typing.NDArray[numpy.complex128]",
        imports = ("numpy.typing", "numpy")
    ))]
    #[pyo3(signature = (inputs))]
    fn evaluate<'py>(
        slf: &Bound<'py, Self>,
        #[gen_stub(override_type(
            type_repr = "numpy.typing.ArrayLike",
            imports = ("numpy.typing",),
        ))]
        inputs: EvaluationInput<'py, Complex64, IxDyn>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut this = borrow_mut_waiting(slf)?;
        let arr =
            reshape_evaluator_inputs(CowArray::from(inputs.as_array()), this.eval.get_input_len())?;

        let n_inputs = arr.shape()[0];
        let mut out = ArrayD::zeros(&[n_inputs, this.eval.get_output_len()][..]);

        let sc = unsafe {
            std::mem::transmute::<&[Complex64], &[Complex<f64>]>(arr.as_slice().ok_or_else(
                || exceptions::PyValueError::new_err("Failed to convert input to slice"),
            )?)
        };
        let os = unsafe {
            std::mem::transmute::<&mut [Complex64], &mut [Complex<f64>]>(
                out.as_slice_mut().ok_or_else(|| {
                    exceptions::PyValueError::new_err("Failed to convert output to slice")
                })?,
            )
        };

        let eval = &mut this.eval;
        detach_for_batch(py, n_inputs, || eval.evaluate_batch(n_inputs, sc, os))
            .map_err(|e| exceptions::PyValueError::new_err(format!("Batch error: {}", e)))?;

        inputs.output(out, py)
    }
}
