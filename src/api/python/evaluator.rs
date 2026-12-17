use super::*;
use crate::domains::float::{ElementaryFunctions, Float256};
#[cfg(feature = "native_code_generation")]
use crate::evaluate::CompiledEvaluatorScratch;
#[cfg(feature = "native_code_generation")]
use crate::evaluate::{CompiledCode, ExportedCode};
use crate::evaluate::{
    EvaluationDomain, EvaluatorScratch, ExportedConstantFunction, FunctionRegistrationOptions,
    InliningPolicy,
};
use crate::state::StateMap;
#[cfg(feature = "native_code_generation")]
use pyo3::sync::MutexExt;

// A saved evaluator starts with the magic, a version byte, and a JIT layout flag.
// Version 1 is followed by the state. Version 2 is followed by a flag that says whether the
// state follows, so evaluators without symbolic data do not store it.
//
// The JIT layout flag says what follows the state:
// - [NO_JIT_LAYOUT]: the evaluator. Builds without JIT compilation write it.
// - [JIT_LAYOUT]: [SavedJITLayout], the evaluator with its JIT configuration and the JIT
//   payloads of native builds. Builds with JIT compilation write it. WebAssembly builds do not
//   store their JIT payloads: they are rebuilt quickly, and a payload is only trusted by the
//   kind of build that wrote it.
//
// Every build loads both layouts, so that evaluators saved by native and WebAssembly (Pyodide)
// builds load in each other. Only native builds load stored JIT payloads. Other builds skip
// them and JIT-compile the evaluator again when it is first evaluated.
const SAVED_EVALUATOR_MAGIC: &[u8] = b"\xffSYMEVAL";
const SAVED_EVALUATOR_VERSION: u8 = 2;
/// The JIT layout flag of a saved evaluator without JIT data.
const NO_JIT_LAYOUT: u8 = 0;
/// The JIT layout flag of a saved evaluator with JIT data, see [SavedJITLayout].
const JIT_LAYOUT: u8 = 1;
/// The JIT layout that this build writes.
#[cfg_attr(symbolica_jit_wasm, allow(dead_code))] // See `encode_saved_evaluator_without_jit_payloads`.
const SAVED_JIT_LAYOUT: u8 = if cfg!(symbolica_jit) {
    JIT_LAYOUT
} else {
    NO_JIT_LAYOUT
};

/// The JIT settings of a saved evaluator, which builds without JIT compilation skip.
#[cfg(symbolica_jit)]
type SavedJITSettings = JITCompilationSettings;
#[cfg(not(symbolica_jit))]
type SavedJITSettings = SkippedJITSettings;

/// A stored JIT payload, which only native builds load.
#[cfg(symbolica_jit_native)]
type SavedJITPayload<T> = JITCompiledEvaluator<T>;
#[cfg(not(symbolica_jit_native))]
type SavedJITPayload<T> = SkippedJITPayload<T>;

/// The payload of a saved evaluator with the JIT layout flag [JIT_LAYOUT]: whether JIT
/// compilation is enabled, the JIT settings, the evaluator, and the JIT-compiled evaluators
/// for real and complex numbers, if they were compiled and stored.
type SavedJITLayout = (
    bool,
    SavedJITSettings,
    ExpressionEvaluator<Complex<Rational>>,
    Option<SavedJITPayload<f64>>,
    Option<SavedJITPayload<Complex<f64>>>,
);

/// The bincode layout of `JITCompilationSettings`, for builds without JIT compilation. It
/// is decoded and dropped.
#[cfg(any(not(symbolica_jit), test))]
#[derive(bincode::Decode)]
#[allow(dead_code)] // The fields are only decoded.
struct SkippedJITSettings {
    direct_translation: bool,
    optimization_level: u8,
    options: HashMap<String, String>,
}

/// A stored JIT payload that is decoded and dropped. It has the bincode layout of a
/// `JITCompiledEvaluator`: the external functions, the SymJIT application and the JIT
/// settings. The application is a native SymJIT application that can only be loaded by a
/// native build: in other builds, the evaluator is JIT-compiled again.
#[cfg(any(not(symbolica_jit_native), test))]
struct SkippedJITPayload<T>(std::marker::PhantomData<T>);

#[cfg(any(not(symbolica_jit_native), test))]
impl<Context, T: crate::evaluate::EvaluationDomain> bincode::Decode<Context>
    for SkippedJITPayload<T>
{
    fn decode<D: bincode::de::Decoder<Context = Context>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        let _: Vec<crate::evaluate::ExternalFunctionContainer<T>> =
            bincode::Decode::decode(decoder)?;
        let _: Vec<u8> = bincode::Decode::decode(decoder)?;
        let _: SavedJITSettings = bincode::Decode::decode(decoder)?;
        Ok(Self(std::marker::PhantomData))
    }
}

/// A decoded saved evaluator.
#[allow(clippy::large_enum_variant)] // Only returned by `decode_saved_evaluator`.
enum SavedEvaluator {
    /// A save with the JIT layout flag [NO_JIT_LAYOUT].
    Evaluator(ExpressionEvaluator<Complex<Rational>>),
    /// A save with the JIT layout flag [JIT_LAYOUT].
    WithJIT(SavedJITLayout),
}

fn encode_saved_evaluator<T: bincode::Encode>(
    evaluator: T,
    jit_layout: u8,
    include_state: bool,
) -> PyResult<Vec<u8>> {
    let mut bytes = SAVED_EVALUATOR_MAGIC.to_vec();
    bytes.push(SAVED_EVALUATOR_VERSION);
    bytes.push(jit_layout);
    bytes.push(u8::from(include_state));
    if include_state {
        State::export(&mut bytes)
            .map_err(|error| exceptions::PyIOError::new_err(error.to_string()))?;
    }
    bincode::encode_into_std_write(evaluator, &mut bytes, bincode::config::standard())
        .map_err(|error| exceptions::PyIOError::new_err(error.to_string()))?;
    Ok(bytes)
}

fn decode_saved_evaluator(bytes: &[u8]) -> PyResult<SavedEvaluator> {
    let (jit_layout, state_map, bytes) = split_saved_evaluator(bytes)?;
    if jit_layout == JIT_LAYOUT {
        decode_saved_payload(bytes, state_map).map(SavedEvaluator::WithJIT)
    } else {
        decode_saved_payload(bytes, state_map).map(SavedEvaluator::Evaluator)
    }
}

/// Return the JIT layout flag ([NO_JIT_LAYOUT] or [JIT_LAYOUT]), the imported state, and the
/// payload of a saved evaluator.
fn split_saved_evaluator(bytes: &[u8]) -> PyResult<(u8, StateMap, &[u8])> {
    let Some([version, jit_layout, bytes @ ..]) = bytes.strip_prefix(SAVED_EVALUATOR_MAGIC) else {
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
    if !matches!(*jit_layout, NO_JIT_LAYOUT | JIT_LAYOUT) {
        return Err(exceptions::PyIOError::new_err(format!(
            "Unsupported JIT layout {jit_layout} in the saved evaluator; it may have been saved by a newer version of Symbolica.",
        )));
    }
    let state_map = if include_state {
        State::import(&mut bytes, None)
            .map_err(|error| exceptions::PyIOError::new_err(error.to_string()))?
    } else {
        StateMap::default()
    };
    Ok((*jit_layout, state_map, bytes))
}

/// Decode the payload of a saved evaluator, which must use all bytes.
fn decode_saved_payload<T: bincode::Decode<StateMap>>(
    bytes: &[u8],
    state_map: StateMap,
) -> PyResult<T> {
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
        PythonExpressionEvaluator::new(evaluator.clone(), false)
    }

    /// Return the version, JIT layout flag, and state flag of a saved evaluator.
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
                [SAVED_EVALUATOR_VERSION, SAVED_JIT_LAYOUT, 1]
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
                [SAVED_EVALUATOR_VERSION, SAVED_JIT_LAYOUT, 0]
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
        bytes.extend([1, NO_JIT_LAYOUT]);
        State::export(&mut bytes).unwrap();
        bytes.extend(&payload);

        Python::initialize();
        Python::attach(|_py| {
            let Ok(SavedEvaluator::Evaluator(decoded)) = decode_saved_evaluator(&bytes) else {
                panic!("Expected an evaluator without JIT data");
            };
            assert_eq!(
                bincode::encode_to_vec(&decoded, bincode::config::standard()).unwrap(),
                payload
            );
        });
    }

    /// Save `evaluator` with the given JIT layout.
    fn saved_evaluator_bytes<T: bincode::Encode>(payload: T, jit_layout: u8) -> Vec<u8> {
        Python::initialize();
        Python::attach(|_py| encode_saved_evaluator(payload, jit_layout, false).unwrap())
    }

    fn load_saved_evaluator(bytes: &[u8]) -> PyResult<PythonExpressionEvaluator> {
        Python::initialize();
        Python::attach(|py| {
            PythonExpressionEvaluator::load(
                &py.get_type::<PythonExpressionEvaluator>(),
                PyBytes::new(py, bytes),
            )
        })
    }

    fn evaluate_real(evaluator: &PythonExpressionEvaluator, x: f64) -> f64 {
        Python::attach(|py| {
            let input = ArrayD::from_shape_vec(IxDyn(&[1, 1]), vec![x]).unwrap();
            let output = evaluator
                .evaluate(EvaluationInput::Sequence(input), py)
                .unwrap();
            output.extract::<Vec<Vec<f64>>>().unwrap()[0][0]
        })
    }

    #[cfg(symbolica_jit_native)]
    fn evaluate_complex(evaluator: &PythonExpressionEvaluator, x: Complex64) -> Complex64 {
        Python::attach(|py| {
            let input = ArrayD::from_shape_vec(IxDyn(&[1, 1]), vec![x]).unwrap();
            let output = evaluator
                .evaluate_complex(py, EvaluationInput::Sequence(input))
                .unwrap();
            output.extract::<Vec<Vec<Complex64>>>().unwrap()[0][0]
        })
    }

    /// JIT settings that differ from the default.
    #[cfg(symbolica_jit)]
    fn test_jit_settings(
        direct_translation: bool,
        optimization_level: u8,
    ) -> JITCompilationSettings {
        JITCompilationSettings::new()
            .direct_translation(direct_translation)
            .optimization_level(optimization_level)
            .with_option("cse", "true")
    }

    #[test]
    fn saved_evaluator_without_jit_data_enables_jit() {
        let evaluator = parse!("x^2 + 1").evaluator(&[parse!("x")]).build().unwrap();
        let bytes = saved_evaluator_bytes(&evaluator, NO_JIT_LAYOUT);
        let loaded = load_saved_evaluator(&bytes).unwrap();
        // Builds without JIT compilation always interpret.
        assert_eq!(loaded.jit_compile, cfg!(symbolica_jit));
        assert_eq!(evaluate_real(&loaded, 3.), 10.);
    }

    #[cfg(symbolica_jit)]
    #[test]
    fn saved_evaluator_with_jit_settings_but_no_payload_loads() {
        // The layout that WebAssembly builds write: JIT settings, but no JIT payloads.
        let evaluator = parse!("x^2 + 1").evaluator(&[parse!("x")]).build().unwrap();
        let settings = test_jit_settings(false, 2);
        for jit_compile in [false, true] {
            Python::initialize();
            let bytes = Python::attach(|_py| {
                encode_saved_evaluator_without_jit_payloads(
                    jit_compile,
                    &settings,
                    evaluator.clone(),
                    false,
                )
                .unwrap()
            });
            assert_eq!(
                bytes,
                saved_evaluator_bytes(
                    (jit_compile, &settings, &evaluator, None::<()>, None::<()>),
                    JIT_LAYOUT,
                )
            );
            let loaded = load_saved_evaluator(&bytes).unwrap();
            assert_eq!(loaded.jit_compile, jit_compile);
            assert_eq!(
                bincode::encode_to_vec(&loaded.jit_settings, bincode::config::standard()).unwrap(),
                bincode::encode_to_vec(&settings, bincode::config::standard()).unwrap(),
            );
            Python::attach(|py| {
                assert!(loaded.jit_real.get(py).is_none());
                assert!(loaded.jit_complex.get(py).is_none());
            });
            // The JIT-compiled evaluator is built again on first use.
            assert_eq!(evaluate_real(&loaded, 3.), 10.);
            Python::attach(|py| {
                assert_eq!(
                    loaded.jit_real.get(py).is_some_and(Option::is_some),
                    jit_compile
                );
            });
        }
    }

    #[test]
    fn jit_fallback_warns_once_until_reset() {
        use std::sync::atomic::{AtomicBool, Ordering};

        Python::initialize();
        Python::attach(|py| {
            let warnings = py.import("warnings").unwrap();
            let reported = AtomicBool::new(false);
            let options = pyo3::types::PyDict::new(py);
            options.set_item("record", true).unwrap();
            let caught = warnings
                .call_method("catch_warnings", (), Some(&options))
                .unwrap();
            let log = caught.call_method0("__enter__").unwrap();
            warnings.call_method1("simplefilter", ("always",)).unwrap();
            warn_jit_fallback(py, &reported, "no host").unwrap();
            warn_jit_fallback(py, &reported, "no host").unwrap();
            assert!(reported.load(Ordering::Relaxed));
            assert_eq!(log.len().unwrap(), 1);
            let warning = log.get_item(0).unwrap();
            assert!(
                warning
                    .getattr("category")
                    .unwrap()
                    .is(py.get_type::<exceptions::PyRuntimeWarning>())
            );
            assert!(
                warning
                    .getattr("message")
                    .unwrap()
                    .str()
                    .unwrap()
                    .to_string()
                    .ends_with("so it is interpreted instead: no host")
            );

            // Reset, as by `jit_compile(...)`: the next failure warns again.
            reported.store(false, Ordering::Relaxed);
            warn_jit_fallback(py, &reported, "again").unwrap();
            assert_eq!(log.len().unwrap(), 2);

            // A warning that is an error is raised every time.
            reported.store(false, Ordering::Relaxed);
            warnings.call_method1("simplefilter", ("error",)).unwrap();
            for _ in 0..2 {
                let error = warn_jit_fallback(py, &reported, "error").unwrap_err();
                assert!(error.is_instance_of::<exceptions::PyRuntimeWarning>(py));
                assert!(!reported.load(Ordering::Relaxed));
            }
            caught
                .call_method1("__exit__", (py.None(), py.None(), py.None()))
                .unwrap();
        });
    }

    /// JIT settings with the bincode layout of `JITCompilationSettings`, in every build.
    fn jit_settings_layout() -> (bool, u8, HashMap<String, String>) {
        let mut options = HashMap::default();
        options.insert("cse".to_string(), "true".to_string());
        (false, 2, options)
    }

    #[test]
    fn saved_evaluator_with_jit_layout_loads_in_every_build() {
        let evaluator = parse!("x^2 + 1").evaluator(&[parse!("x")]).build().unwrap();
        let bytes = saved_evaluator_bytes(
            &(
                true,
                jit_settings_layout(),
                &evaluator,
                None::<()>,
                None::<()>,
            ),
            JIT_LAYOUT,
        );
        let loaded = load_saved_evaluator(&bytes).unwrap();
        assert_eq!(loaded.jit_compile, cfg!(symbolica_jit));
        assert_eq!(evaluate_real(&loaded, 3.), 10.);
    }

    /// Builds without the native JIT skip stored JIT payloads, which they cannot trust.
    #[cfg(not(symbolica_jit_native))]
    #[test]
    fn stored_jit_payloads_are_skipped_without_native_jit() {
        let evaluator = parse!("x^2 + 1").evaluator(&[parse!("x")]).build().unwrap();
        // The layout of a `JITCompiledEvaluator`, with an application that is not valid.
        let payload = (
            Vec::<crate::evaluate::ExternalFunctionContainer<f64>>::new(),
            vec![0xffu8; 16],
            jit_settings_layout(),
        );
        let bytes = saved_evaluator_bytes(
            &(
                true,
                jit_settings_layout(),
                &evaluator,
                Some(&payload),
                Some(&payload),
            ),
            JIT_LAYOUT,
        );
        let loaded = load_saved_evaluator(&bytes).unwrap();
        assert_eq!(evaluate_real(&loaded, 3.), 10.);
    }

    #[test]
    fn interpreter_evaluates_inputs_without_standard_layout() {
        let evaluator = parse!("x + 2*y")
            .evaluator(&[parse!("x"), parse!("y")])
            .build()
            .unwrap();
        let evaluator = PythonExpressionEvaluator::new(evaluator, false);
        // The rows (1, 2) and (3, 4), in column-major order.
        let input = ArrayD::from_shape_vec(IxDyn(&[2, 2]), vec![1., 3., 2., 4.])
            .unwrap()
            .reversed_axes();
        assert!(!input.is_standard_layout());
        Python::initialize();
        Python::attach(|py| {
            let output = evaluator
                .evaluate(EvaluationInput::Sequence(input.clone()), py)
                .unwrap();
            assert_eq!(output.extract::<Vec<Vec<f64>>>().unwrap(), [[5.], [11.]]);
            let input = input.mapv(|x| Complex64::new(x, 1.));
            let output = evaluator
                .evaluate_complex(py, EvaluationInput::Sequence(input))
                .unwrap();
            assert_eq!(
                output.extract::<Vec<Vec<Complex64>>>().unwrap(),
                [[Complex64::new(5., 3.)], [Complex64::new(11., 3.)]]
            );
        });
    }

    /// A single row whose values are not contiguous, through the JIT (if any) and the
    /// interpreter.
    #[test]
    fn single_rows_without_standard_layout_are_evaluated() {
        use numpy::ndarray::Slice;

        let exact = parse!("x + 2*y")
            .evaluator(&[parse!("x"), parse!("y")])
            .build()
            .unwrap();
        // The row (1, 2), with a stride of 2.
        let mut input = ArrayD::from_shape_vec(IxDyn(&[1, 3]), vec![1., 0., 2.]).unwrap();
        input.slice_axis_inplace(Axis(1), Slice::new(0, None, 2));
        assert_eq!(input.shape(), [1, 2]);
        assert!(!input.is_standard_layout());
        Python::initialize();
        for jit_compile in [true, false] {
            let evaluator = PythonExpressionEvaluator::new(exact.clone(), jit_compile);
            Python::attach(|py| {
                let output = evaluator
                    .evaluate(EvaluationInput::Sequence(input.clone()), py)
                    .unwrap();
                assert_eq!(output.extract::<Vec<Vec<f64>>>().unwrap(), [[5.]]);
                let input = input.mapv(|x| Complex64::new(x, 1.));
                let output = evaluator
                    .evaluate_complex(py, EvaluationInput::Sequence(input))
                    .unwrap();
                assert_eq!(
                    output.extract::<Vec<Vec<Complex64>>>().unwrap(),
                    [[Complex64::new(5., 3.)]]
                );
            });
        }
    }

    /// Unaligned NumPy arrays (here at an odd offset of a buffer) are copied when they are
    /// extracted: rows are passed on as slices, and the WebAssembly JIT passes their address
    /// on to JavaScript.
    #[test]
    fn unaligned_numpy_inputs_are_evaluated() {
        Python::initialize();
        Python::attach(|py| {
            if py.import("numpy").is_err() {
                eprintln!("numpy is not installed: skipped");
                return;
            }
            let locals = pyo3::types::PyDict::new(py);
            py.run(
                c"import numpy as np
real = np.frombuffer(bytearray(8 * 4 + 1), dtype=np.float64, count=4, offset=1)
real[:] = [1., 2., 3., 4.]
real = real.reshape(4, 1)
complex_ = np.frombuffer(bytearray(16 * 2 + 1), dtype=np.complex128, count=2, offset=1)
complex_[:] = [1. + 1j, 2. - 1j]
complex_ = complex_.reshape(2, 1)
assert not real.flags.aligned and not complex_.flags.aligned",
                None,
                Some(&locals),
            )
            .unwrap();
            let real = locals.get_item("real").unwrap().unwrap();
            let complex = locals.get_item("complex_").unwrap().unwrap();
            let exact = parse!("x^2 + 1").evaluator(&[parse!("x")]).build().unwrap();
            for jit_compile in [true, false] {
                let evaluator = PythonExpressionEvaluator::new(exact.clone(), jit_compile);
                let input: EvaluationInput<'_, f64, IxDyn> = real.extract().unwrap();
                assert!(input.as_array().as_ptr().is_aligned());
                let output = evaluator.evaluate(input, py).unwrap();
                assert_eq!(
                    output.extract::<Vec<Vec<f64>>>().unwrap(),
                    [[2.], [5.], [10.], [17.]]
                );
                let input: EvaluationInput<'_, Complex64, IxDyn> = complex.extract().unwrap();
                assert!(input.as_array().as_ptr().is_aligned());
                let output = evaluator.evaluate_complex(py, input).unwrap();
                assert_eq!(
                    output.extract::<Vec<Vec<Complex64>>>().unwrap(),
                    [[Complex64::new(1., 2.)], [Complex64::new(4., -4.)]]
                );
            }
        });
    }

    /// The check of emscripten builds whether JavaScript may evaluate code from strings, with
    /// a stand-in for Pyodide's `js` module.
    #[test]
    fn javascript_eval_refusal_is_detected() {
        Python::initialize();
        Python::attach(|py| {
            let modules = py.import("sys").unwrap().getattr("modules").unwrap();
            let previous = modules.get_item("js").ok();
            let check = |eval: &str| {
                let js = PyModule::from_code(
                    py,
                    &std::ffi::CString::new(eval).unwrap(),
                    c"js.py",
                    c"js",
                )
                .unwrap();
                modules.set_item("js", js).unwrap();
                javascript_eval_refusal(py)
            };
            let refusal = check(
                "def eval(code):\n    raise RuntimeError('EvalError: Code generation from strings disallowed')",
            )
            .unwrap();
            assert!(refusal.contains("Code generation from strings disallowed"));
            assert!(check("def eval(code):\n    return 0").is_none());
            assert!(check("").is_none());
            match previous {
                Some(js) => modules.set_item("js", js).unwrap(),
                None => modules.del_item("js").unwrap(),
            }
        });
    }

    #[test]
    fn saved_evaluator_with_unknown_jit_layout_is_rejected() {
        let evaluator = parse!("x^2 + 1").evaluator(&[parse!("x")]).build().unwrap();
        let bytes = saved_evaluator_bytes(&evaluator, 2);
        let error = load_saved_evaluator(&bytes).err().unwrap();
        assert!(error.to_string().contains("Unsupported JIT layout 2"));
    }

    #[cfg(symbolica_jit)]
    #[test]
    fn skipped_jit_settings_have_the_layout_of_jit_settings() {
        let settings = test_jit_settings(true, 1);
        let bytes = bincode::encode_to_vec(&settings, bincode::config::standard()).unwrap();
        let (skipped, consumed): (SkippedJITSettings, usize) =
            bincode::decode_from_slice(&bytes, bincode::config::standard()).unwrap();
        assert_eq!(consumed, bytes.len());
        assert!(skipped.direct_translation);
        assert_eq!(skipped.optimization_level, 1);
        assert_eq!(skipped.options.get("cse").map(String::as_str), Some("true"));
    }

    /// Native JIT payloads are reused by native builds, and skipped by the decoding of
    /// WebAssembly builds and builds without JIT compilation.
    #[cfg(symbolica_jit_native)]
    #[test]
    fn native_jit_payloads_are_reused_natively_and_skipped_elsewhere() {
        // A retained function body is stored as an external function of the JIT payloads.
        let definition = PythonFunctionDefinition::new(
            PolyVariable::try_from(parse!("symbolica::python::saved_jit_body(2)")).unwrap(),
            vec![symbol!("y").into()],
            parse!("y^2 + 1").into(),
            "never",
        )
        .unwrap();
        let mut function_map = FunctionMap::new();
        definition.register(&mut function_map).unwrap();
        let evaluator = parse!("symbolica::python::saved_jit_body(2, x) + x")
            .evaluator(&[parse!("x")])
            .function_map(function_map)
            .build()
            .unwrap();
        let expected = bincode::encode_to_vec(&evaluator, bincode::config::standard()).unwrap();

        let mut original = PythonExpressionEvaluator::new(evaluator, true);
        original.jit_settings = test_jit_settings(false, 3);
        Python::initialize();
        assert_eq!(evaluate_real(&original, 3.), 13.);
        assert_eq!(
            evaluate_complex(&original, Complex64::new(0., 1.)),
            Complex64::new(0., 1.)
        );
        let bytes = Python::attach(|py| original.save(py).unwrap().as_bytes().to_vec());
        assert_eq!(
            saved_evaluator_header(&bytes),
            [SAVED_EVALUATOR_VERSION, JIT_LAYOUT, 1]
        );

        let loaded = load_saved_evaluator(&bytes).unwrap();
        Python::attach(|py| {
            assert!(loaded.jit_real.get(py).is_some_and(Option::is_some));
            assert!(loaded.jit_complex.get(py).is_some_and(Option::is_some));
        });
        assert_eq!(evaluate_real(&loaded, 3.), 13.);

        // The decoding of other builds, see `SavedJITLayout`.
        Python::attach(|_py| {
            let (jit_layout, state_map, payload) = split_saved_evaluator(&bytes).unwrap();
            assert_eq!(jit_layout, JIT_LAYOUT);
            type SkippedJITLayout = (
                bool,
                SkippedJITSettings,
                ExpressionEvaluator<Complex<Rational>>,
                Option<SkippedJITPayload<f64>>,
                Option<SkippedJITPayload<Complex<f64>>>,
            );
            let (jit_compile, settings, eval, jit_real, jit_complex): SkippedJITLayout =
                decode_saved_payload(payload, state_map).unwrap();
            assert!(jit_compile);
            assert_eq!(settings.optimization_level, 3);
            assert!(jit_real.is_some() && jit_complex.is_some());
            assert_eq!(
                bincode::encode_to_vec(&eval, bincode::config::standard()).unwrap(),
                expected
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

/// The largest number of scratches that a [ScratchPool] keeps for reuse. More threads
/// can evaluate at the same time; the scratches they need on top are dropped afterwards.
fn max_pooled_scratches() -> usize {
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| std::thread::available_parallelism().map_or(8, |n| n.get()))
}

/// Working memory (evaluation stacks or buffers) for evaluating one shared evaluator from
/// several threads at the same time, so that only the working memory is duplicated.
///
/// The lock is only held to take or return a scratch, never during an evaluation or a
/// call into Python, so a thread that holds the GIL can safely wait for it.
struct ScratchPool<S> {
    scratches: Mutex<Vec<S>>,
}

impl<S> ScratchPool<S> {
    const fn new() -> Self {
        Self {
            scratches: Mutex::new(Vec::new()),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<S>> {
        // The pool stays consistent if a thread panicked while holding the lock.
        self.scratches
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Run `f` with a scratch from the pool, or with one made by `new_scratch` if the
    /// pool is empty, and put the scratch back into the pool afterwards.
    fn with<R>(&self, new_scratch: impl FnOnce() -> S, f: impl FnOnce(&mut S) -> R) -> R {
        let pooled = self.lock().pop();
        let mut scratch = pooled.unwrap_or_else(new_scratch);
        let result = f(&mut scratch);
        let mut scratches = self.lock();
        if scratches.len() < max_pooled_scratches() {
            scratches.push(scratch);
        }
        result
    }

    fn len(&self) -> usize {
        self.lock().len()
    }
}

impl<S> Clone for ScratchPool<S> {
    /// A copy starts with an empty pool.
    fn clone(&self) -> Self {
        Self::new()
    }
}

/// An interpreted evaluator that several threads can evaluate at the same time, each
/// with a scratch from its pool.
struct PooledEvaluator<T> {
    evaluator: ExpressionEvaluator<T>,
    scratches: ScratchPool<EvaluatorScratch<T>>,
}

impl<T: ElementaryFunctions> PooledEvaluator<T> {
    fn new(evaluator: ExpressionEvaluator<T>) -> Self {
        Self {
            evaluator,
            scratches: ScratchPool::new(),
        }
    }

    fn with_scratch<R>(&self, f: impl FnOnce(&mut EvaluatorScratch<T>) -> R) -> R {
        self.scratches.with(|| self.evaluator.new_scratch(), f)
    }

    fn evaluate(&self, params: &[T], out: &mut [T]) -> PyResult<()> {
        self.with_scratch(|scratch| self.evaluator.try_evaluate_with(scratch, params, out))
            .map_err(|error| exceptions::PyValueError::new_err(error.to_string()))
    }
}

/// The number of most recently used precisions for which an evaluator is kept.
const MAX_CACHED_PRECISIONS: usize = 4;

/// Shared multiple-precision evaluators for the most recently used precisions.
///
/// The lock is only held to look up or insert an evaluator. An evaluator is built
/// without holding it, so that other threads keep evaluating in the meantime.
struct PrecisionCache<T> {
    entries: Mutex<Vec<(u32, Arc<PooledEvaluator<T>>)>>,
}

impl<T: ElementaryFunctions> PrecisionCache<T> {
    const fn new() -> Self {
        Self {
            entries: Mutex::new(Vec::new()),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<(u32, Arc<PooledEvaluator<T>>)>> {
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Find the evaluator for `prec` and mark it as the most recently used, by moving
    /// it to the back, so that the least recently used evaluator is evicted first.
    fn find(
        entries: &mut Vec<(u32, Arc<PooledEvaluator<T>>)>,
        prec: u32,
    ) -> Option<Arc<PooledEvaluator<T>>> {
        let index = entries
            .iter()
            .position(|(cached_prec, _)| *cached_prec == prec)?;
        let entry = entries.remove(index);
        let evaluator = entry.1.clone();
        entries.push(entry);
        Some(evaluator)
    }

    /// Return the evaluator for `prec`, building it with `build` if it is not cached.
    /// Threads that need the same new precision at the same time may each build it, and
    /// the first one is kept.
    fn get_or_build(
        &self,
        prec: u32,
        build: impl FnOnce() -> ExpressionEvaluator<T>,
    ) -> Arc<PooledEvaluator<T>> {
        if let Some(evaluator) = Self::find(&mut self.lock(), prec) {
            return evaluator;
        }

        let built = Arc::new(PooledEvaluator::new(build()));
        let mut entries = self.lock();
        if let Some(evaluator) = Self::find(&mut entries, prec) {
            return evaluator;
        }
        let evicted = (entries.len() >= MAX_CACHED_PRECISIONS).then(|| entries.remove(0));
        entries.push((prec, built.clone()));
        // Drop an evicted evaluator, which may hold Python callbacks, after unlocking.
        drop(entries);
        drop(evicted);
        built
    }

    fn pooled_scratch_count(&self) -> usize {
        self.lock()
            .iter()
            .map(|(_, evaluator)| evaluator.scratches.len())
            .sum()
    }
}

impl<T> Clone for PrecisionCache<T> {
    /// A copy shares the cached evaluators, which are not modified after they are built.
    fn clone(&self) -> Self {
        let entries = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        Self {
            entries: Mutex::new(entries),
        }
    }
}

/// Copy the value of a cell, which is not modified after it is set.
fn clone_once_lock<T: Clone>(py: Python<'_>, cell: &PyOnceLock<T>) -> PyOnceLock<T> {
    let copy = PyOnceLock::new();
    if let Some(value) = cell.get(py) {
        let _ = copy.set(py, value.clone());
    }
    copy
}

/// An optimized evaluator for expressions.
///
/// Notes
/// -----
/// An evaluator can be shared between threads: several threads can call its evaluation
/// methods on the same evaluator at the same time, without making copies. Each call
/// takes its own working memory from a small pool that the evaluator keeps, while the
/// instructions, the JIT-compiled code and the registered functions are shared.
/// `evaluate` and `evaluate_complex` release the GIL while they evaluate more than one
/// input row, so that threads evaluate in parallel. Python functions registered with
/// `eval` are called with the GIL held. If the evaluator calls such functions, a build
/// of Python with a GIL keeps it during the whole evaluation, as taking it back for
/// every call is slow, unless the JIT-compiled code evaluates on several threads.
///
/// The first evaluation compiles the evaluator if JIT compilation is enabled (the
/// default), and the first evaluation with a precision prepares an evaluator for that
/// precision; threads that evaluate in the meantime wait for the compilation. Methods
/// that change the evaluator, such as `merge`, `dualize`, `set_real_params` and
/// `jit_compile`, raise a `RuntimeError` saying that the evaluator is already borrowed
/// when another thread is evaluating it at that moment.
///
/// In WebAssembly builds, such as Pyodide, the JIT compiles the evaluator to a WebAssembly
/// module. Registered `eval` functions are supported, as are retained function bodies with
/// one output. If the evaluator cannot be compiled, a
/// `RuntimeWarning` is issued once and the evaluator is interpreted. An evaluation that the
/// JavaScript host refuses, such as evaluating the evaluator again from one of its own
/// `eval` functions, is interpreted as well.
///
/// Do not modify a NumPy input array while it is being evaluated.
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(from_py_object, name = "Evaluator", module = "symbolica.core")]
pub struct PythonExpressionEvaluator {
    pub rational_constants: Vec<Complex<Rational>>,
    pub eval_complex: ExpressionEvaluator<Complex<f64>>,
    complex_scratches: ScratchPool<EvaluatorScratch<Complex<f64>>>,
    // Evaluators derived from `eval_complex` on first use. They are not modified after
    // they are built, so that threads (and copies) can share them.
    eval_real: PyOnceLock<Arc<PooledEvaluator<f64>>>,
    // `None` if the JIT compilation failed and the interpreter is used instead, which only
    // happens in WebAssembly builds, see [Self::jit_or_fallback].
    #[cfg(symbolica_jit)]
    jit_real: PyOnceLock<Option<Arc<JITCompiledEvaluator<f64>>>>,
    #[cfg(symbolica_jit)]
    jit_complex: PyOnceLock<Option<Arc<JITCompiledEvaluator<Complex<f64>>>>>,
    eval_double_float: PyOnceLock<Arc<PooledEvaluator<DoubleFloat>>>,
    eval_double_float_complex: PyOnceLock<Arc<PooledEvaluator<Complex<DoubleFloat>>>>,
    eval_float256: PyOnceLock<Arc<PooledEvaluator<Float256>>>,
    eval_float256_complex: PyOnceLock<Arc<PooledEvaluator<Complex<Float256>>>>,
    complex_branch_cut: std::sync::OnceLock<bool>,
    eval_arb_prec: PrecisionCache<Float>,
    eval_arb_prec_complex: PrecisionCache<Complex<Float>>,
    pub jit_compile: bool,
    #[cfg(symbolica_jit)]
    pub jit_settings: JITCompilationSettings,
    /// Whether a failed JIT compilation was reported with a warning.
    #[cfg(symbolica_jit_wasm)]
    jit_failure_reported: std::sync::atomic::AtomicBool,
}

impl Clone for PythonExpressionEvaluator {
    /// Copy the evaluator. The copy shares the evaluators that were built from it,
    /// including JIT-compiled code, but not its working memory.
    fn clone(&self) -> Self {
        Python::attach(|py| Self {
            rational_constants: self.rational_constants.clone(),
            eval_complex: self.eval_complex.clone(),
            complex_scratches: ScratchPool::new(),
            eval_real: clone_once_lock(py, &self.eval_real),
            #[cfg(symbolica_jit)]
            jit_real: clone_once_lock(py, &self.jit_real),
            #[cfg(symbolica_jit)]
            jit_complex: clone_once_lock(py, &self.jit_complex),
            eval_double_float: clone_once_lock(py, &self.eval_double_float),
            eval_double_float_complex: clone_once_lock(py, &self.eval_double_float_complex),
            eval_float256: clone_once_lock(py, &self.eval_float256),
            eval_float256_complex: clone_once_lock(py, &self.eval_float256_complex),
            complex_branch_cut: self.complex_branch_cut.clone(),
            eval_arb_prec: self.eval_arb_prec.clone(),
            eval_arb_prec_complex: self.eval_arb_prec_complex.clone(),
            jit_compile: self.jit_compile,
            #[cfg(symbolica_jit)]
            jit_settings: self.jit_settings.clone(),
            #[cfg(symbolica_jit_wasm)]
            jit_failure_reported: self
                .jit_failure_reported
                .load(std::sync::atomic::Ordering::Relaxed)
                .into(),
        })
    }
}

impl PythonExpressionEvaluator {
    /// Wrap an evaluator with exact coefficients for use in Python.
    ///
    /// If `jit_compile` is true and JIT support is available, compilation uses
    /// the default settings on first evaluation.
    pub fn new(eval: ExpressionEvaluator<Complex<Rational>>, jit_compile: bool) -> Self {
        Self {
            rational_constants: eval.get_constants().to_vec(),
            eval_complex: eval.map_coeff(&|c| Complex::new(c.re.to_f64(), c.im.to_f64())),
            complex_scratches: ScratchPool::new(),
            eval_real: PyOnceLock::new(),
            #[cfg(symbolica_jit)]
            jit_real: PyOnceLock::new(),
            #[cfg(symbolica_jit)]
            jit_complex: PyOnceLock::new(),
            eval_double_float: PyOnceLock::new(),
            eval_double_float_complex: PyOnceLock::new(),
            eval_float256: PyOnceLock::new(),
            eval_float256_complex: PyOnceLock::new(),
            complex_branch_cut: std::sync::OnceLock::new(),
            eval_arb_prec: PrecisionCache::new(),
            eval_arb_prec_complex: PrecisionCache::new(),
            jit_compile: jit_compile && cfg!(symbolica_jit),
            #[cfg(symbolica_jit)]
            jit_settings: JITCompilationSettings::default(),
            #[cfg(symbolica_jit_wasm)]
            jit_failure_reported: false.into(),
        }
    }

    /// Replace the evaluator and drop everything that was derived from the old one.
    fn replace_evaluator(&mut self, eval: ExpressionEvaluator<Complex<Rational>>) {
        let jit_compile = self.jit_compile;
        #[cfg(symbolica_jit)]
        let jit_settings = std::mem::take(&mut self.jit_settings);
        *self = Self::new(eval, jit_compile);
        #[cfg(symbolica_jit)]
        {
            self.jit_settings = jit_settings;
        }
    }

    fn real_evaluator(&self, py: Python<'_>) -> &PooledEvaluator<f64> {
        self.eval_real.get_or_init(py, || {
            Arc::new(PooledEvaluator::new(
                self.eval_complex.clone().map_coeff(&|x| x.re),
            ))
        })
    }

    // A fixed-precision evaluation can be retried in Float if the inputs
    // are still available and no user code can run twice. A failed scratch
    // is discarded by ScratchPool::with; the cached evaluator is immutable.
    fn try_float256<'a, R>(
        &self,
        digits: u32,
        mut components: impl Iterator<Item = &'a Float>,
        evaluate: impl FnOnce() -> PyResult<R>,
    ) -> Option<PyResult<R>> {
        // ceil(77 * log2(10)) = 256. Float256 has no non-finite values or
        // signed zero, which can select a side of a complex branch cut.
        if digits != 77
            || !self.eval_complex.can_retry_with_float()
            || components
                .any(|x| !x.as_raw().is_finite() || (x.is_sign_negative() && x.as_raw().is_zero()))
        {
            return None;
        }
        Float256::catch_arithmetic(std::panic::AssertUnwindSafe(evaluate)).ok()
    }

    fn evaluate_fixed<T>(
        &self,
        py: Python<'_>,
        cache: &PyOnceLock<Arc<PooledEvaluator<T>>>,
        inputs: &[PythonMultiPrecisionFloat],
        convert: fn(&Float) -> T,
    ) -> PyResult<Vec<PythonMultiPrecisionFloat>>
    where
        T: ElementaryFunctions + EvaluationDomain + for<'a> From<&'a Rational> + Into<Float>,
    {
        let eval = cache.get_or_init(py, || {
            Arc::new(PooledEvaluator::new(
                self.eval_complex
                    .set_coeff(&self.rational_constants)
                    .map_coeff(&|x| T::from(&x.re)),
            ))
        });
        let inputs = inputs.iter().map(|x| convert(&x.0)).collect::<Vec<_>>();
        let mut out = vec![T::new_zero(); self.eval_complex.get_output_len()];
        eval.evaluate(&inputs, &mut out)?;
        Ok(out
            .into_iter()
            .map(|x| PythonMultiPrecisionFloat(x.into()))
            .collect())
    }

    fn evaluate_fixed_complex<T>(
        &self,
        py: Python<'_>,
        cache: &PyOnceLock<Arc<PooledEvaluator<Complex<T>>>>,
        inputs: &[PythonMultiPrecisionComplex],
        convert: fn(&Float) -> T,
    ) -> PyResult<Vec<PythonMultiPrecisionComplex>>
    where
        T: ElementaryFunctions + for<'a> From<&'a Rational> + Into<Float>,
        Complex<T>: ElementaryFunctions + EvaluationDomain,
    {
        let eval = cache.get_or_init(py, || {
            Arc::new(PooledEvaluator::new(
                self.eval_complex
                    .set_coeff(&self.rational_constants)
                    .map_coeff(&|x| Complex::new(T::from(&x.re), T::from(&x.im))),
            ))
        });
        let inputs = inputs
            .iter()
            .map(|x| Complex::new(convert(&x.0.re), convert(&x.0.im)))
            .collect::<Vec<_>>();
        let mut out =
            vec![Complex::new(T::new_zero(), T::new_zero()); self.eval_complex.get_output_len()];
        eval.evaluate(&inputs, &mut out)?;
        Ok(out
            .into_iter()
            .map(|x| PythonMultiPrecisionComplex(Complex::new(x.re.into(), x.im.into())))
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

    /// Return the real JIT evaluator, compiling it on first use, or `None` if JIT
    /// compilation is disabled or failed in a WebAssembly build.
    ///
    /// The compilation runs with the GIL held, as mapping the coefficients clones the
    /// external functions, which may hold Python callbacks. Threads that need the
    /// evaluator in the meantime wait without the GIL.
    #[cfg(symbolica_jit)]
    fn jit_real(&self, py: Python<'_>) -> PyResult<Option<&JITCompiledEvaluator<f64>>> {
        if !self.jit_compile {
            return Ok(None);
        }
        let eval = self.jit_real.get_or_try_init(py, || {
            #[cfg(symbolica_jit_wasm_emscripten)]
            check_javascript_eval(py);
            let compiled = self
                .eval_complex
                .clone()
                .map_coeff(&|x| x.re)
                .jit_compile(self.jit_settings.clone());
            self.jit_or_fallback(py, compiled)
        })?;
        Ok(eval.as_deref())
    }

    /// Return the complex JIT evaluator, compiling it on first use, or `None` if JIT
    /// compilation is disabled or failed in a WebAssembly build. See [Self::jit_real].
    #[cfg(symbolica_jit)]
    fn jit_complex(&self, py: Python<'_>) -> PyResult<Option<&JITCompiledEvaluator<Complex<f64>>>> {
        if !self.jit_compile {
            return Ok(None);
        }
        let eval = self.jit_complex.get_or_try_init(py, || {
            #[cfg(symbolica_jit_wasm_emscripten)]
            check_javascript_eval(py);
            let compiled = self.eval_complex.jit_compile(self.jit_settings.clone());
            self.jit_or_fallback(py, compiled)
        })?;
        Ok(eval.as_deref())
    }

    /// Handle the result of a JIT compilation. In native builds, a failed compilation is an
    /// error.
    #[cfg(symbolica_jit_native)]
    fn jit_or_fallback<T>(
        &self,
        _py: Python<'_>,
        compiled: Result<JITCompiledEvaluator<T>, String>,
    ) -> PyResult<Option<Arc<JITCompiledEvaluator<T>>>> {
        compiled
            .map(|eval| Some(Arc::new(eval)))
            .map_err(exceptions::PyValueError::new_err)
    }

    /// Handle the result of a JIT compilation. In WebAssembly builds, the JIT cannot compile
    /// every evaluator (for example retained function bodies with several outputs) and may
    /// be unavailable in the JavaScript host. A failed compilation is reported with a
    /// `RuntimeWarning`, once per evaluator, and `None` is returned so that the interpreter is
    /// used instead.
    #[cfg(symbolica_jit_wasm)]
    fn jit_or_fallback<T>(
        &self,
        py: Python<'_>,
        compiled: Result<JITCompiledEvaluator<T>, String>,
    ) -> PyResult<Option<Arc<JITCompiledEvaluator<T>>>> {
        match compiled {
            Ok(eval) => Ok(Some(Arc::new(eval))),
            Err(error) => {
                warn_jit_fallback(py, &self.jit_failure_reported, &error)?;
                Ok(None)
            }
        }
    }

    /// The number of scratches that the evaluator keeps for reuse.
    fn pooled_scratch_count(&self, py: Python<'_>) -> usize {
        self.complex_scratches.len()
            + self
                .eval_real
                .get(py)
                .map_or(0, |eval| eval.scratches.len())
            + self
                .eval_double_float
                .get(py)
                .map_or(0, |eval| eval.scratches.len())
            + self
                .eval_double_float_complex
                .get(py)
                .map_or(0, |eval| eval.scratches.len())
            + self
                .eval_float256
                .get(py)
                .map_or(0, |eval| eval.scratches.len())
            + self
                .eval_float256_complex
                .get(py)
                .map_or(0, |eval| eval.scratches.len())
            + self.eval_arb_prec.pooled_scratch_count()
            + self.eval_arb_prec_complex.pooled_scratch_count()
    }
}

/// Report with a `RuntimeWarning` that the JIT compilation of an evaluator failed with
/// `error`, so that it is interpreted instead, unless `reported` says that this was already
/// reported. If the warning is an error (for example with `-W error`), return it and keep
/// `reported` unset, so that every evaluation raises it.
///
/// Only WebAssembly builds fall back to the interpreter; the function is also compiled in
/// native tests.
#[cfg(any(symbolica_jit_wasm, test))]
fn warn_jit_fallback(
    py: Python<'_>,
    reported: &std::sync::atomic::AtomicBool,
    error: &str,
) -> PyResult<()> {
    use std::sync::atomic::Ordering;

    if reported.swap(true, Ordering::Relaxed) {
        return Ok(());
    }
    let message =
        format!("JIT compilation of the evaluator failed, so it is interpreted instead: {error}")
            .replace('\0', " ");
    let message = std::ffi::CString::new(message).unwrap_or_default();
    let category = py.get_type::<exceptions::PyRuntimeWarning>();
    PyErr::warn(py, &category, &message, 1).inspect_err(|_| {
        reported.store(false, Ordering::Relaxed);
    })
}

/// Before the first JIT compilation in an emscripten build, disable the WebAssembly JIT host
/// if JavaScript may not evaluate code from strings: installing the host would then abort the
/// program (see `evaluate/jit/wasm/host/emscripten.rs`), and JIT compilation returns an error
/// instead, so that the evaluator is interpreted.
#[cfg(symbolica_jit_wasm_emscripten)]
fn check_javascript_eval(py: Python<'_>) {
    use std::sync::atomic::{AtomicBool, Ordering};

    static CHECKED: AtomicBool = AtomicBool::new(false);
    if CHECKED.swap(true, Ordering::Relaxed) {
        return;
    }
    if let Some(reason) = javascript_eval_refusal(py) {
        crate::evaluate::disable_wasm_jit_host(&reason);
    }
}

/// Return why JavaScript may not evaluate code from strings, if Pyodide's `js` module (the
/// JavaScript global scope) shows it: `js.eval` then raises, for example under a Content
/// Security Policy without `unsafe-eval`. Return `None` if `eval` works, or if there is no
/// `js` module.
///
/// Only emscripten builds check this; the function is also compiled in native tests.
#[cfg(any(symbolica_jit_wasm_emscripten, test))]
fn javascript_eval_refusal(py: Python<'_>) -> Option<String> {
    let eval = py.import("js").and_then(|js| js.getattr("eval")).ok()?;
    let error = eval.call1(("0",)).err()?;
    Some(format!(
        "JavaScript may not evaluate code from strings, which the host needs to install its \
         glue (for example a Content Security Policy without 'unsafe-eval'): {error}"
    ))
}

/// Encode a saved evaluator in the layout that WebAssembly builds write: the JIT layout
/// [JIT_LAYOUT] with whether JIT compilation is enabled and the JIT settings, but without JIT
/// payloads, which other builds could not load (see [SavedJITLayout]). Old native builds load
/// these saves as well.
///
/// Only WebAssembly builds save evaluators this way; the function is also compiled in native
/// tests.
#[cfg(any(symbolica_jit_wasm, all(test, symbolica_jit)))]
fn encode_saved_evaluator_without_jit_payloads(
    jit_compile: bool,
    settings: &JITCompilationSettings,
    evaluator: ExpressionEvaluator<Complex<Rational>>,
    include_state: bool,
) -> PyResult<Vec<u8>> {
    encode_saved_evaluator(
        &(jit_compile, settings, evaluator, None::<()>, None::<()>),
        JIT_LAYOUT,
        include_state,
    )
}

/// Run `f` without the GIL if there is more than one input row. For a single
/// row, releasing and reacquiring the GIL costs more than the evaluation.
///
/// Python callbacks that `f` reaches attach again by themselves. If `f` evaluates on
/// this thread only and `callbacks` is set, as the evaluator may call registered
/// functions, keep the GIL, see [detach_unless_callbacks].
fn detach_for_batch<T: Send>(
    py: Python<'_>,
    n_inputs: usize,
    callbacks: bool,
    f: impl Send + FnOnce() -> T,
) -> T {
    if n_inputs > 1 {
        detach_unless_callbacks(py, callbacks, f)
    } else {
        f()
    }
}

/// Whether a batch evaluation with `eval` should keep the GIL, see [detach_for_batch].
/// SymJIT evaluates a batch on worker threads if it is configured to use threads. The
/// callbacks on those threads then need the GIL, so the batch must not hold it.
#[cfg(symbolica_jit)]
fn jit_batch_keeps_gil<T>(eval: &JITCompiledEvaluator<T>) -> bool {
    eval.calls_external_implementations() && !eval.batch_uses_threads()
}

/// Evaluate `rows` rows of inputs with a JIT-compiled evaluator. Return whether the
/// evaluation succeeded: native evaluations always do.
#[cfg(symbolica_jit_native)]
fn jit_evaluate_rows<T: JITCompiledNumber>(
    eval: &JITCompiledEvaluator<T>,
    args: &[T],
    out: &mut [T],
    rows: usize,
) -> bool {
    if rows == 1 {
        eval.evaluate(args, out);
    } else {
        eval.batch_evaluate(args, out, rows);
    }
    true
}

/// Evaluate `rows` rows of inputs with a JIT-compiled evaluator. Return whether the
/// evaluation succeeded. In WebAssembly builds, the JavaScript host refuses for example to
/// evaluate an evaluator again from one of its own callbacks; the caller then uses the
/// interpreter for this evaluation.
#[cfg(symbolica_jit_wasm)]
fn jit_evaluate_rows<T: JITCompiledNumber>(
    eval: &JITCompiledEvaluator<T>,
    args: &[T],
    out: &mut [T],
    rows: usize,
) -> bool {
    eval.try_batch_evaluate(args, out, rows).is_ok()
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
        Ok(Self::new(eval, false))
    }

    /// Copy the evaluator. The copy shares the JIT-compiled code. Copies are not needed
    /// to evaluate from several threads, as an evaluator can be shared between threads.
    pub fn __copy__(&self) -> PythonExpressionEvaluator {
        self.clone()
    }

    /// Deep copy the evaluator without serializing it.
    pub fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    /// Return the number of evaluation buffers that the evaluator keeps for reuse
    /// by later calls. This is at most the number of CPUs per number type.
    #[gen_stub(skip)]
    fn _pooled_scratch_count(&self, py: Python<'_>) -> usize {
        self.pooled_scratch_count(py)
    }

    /// Set whether to use JIT compilation, optionally updating the JIT settings.
    ///
    /// The evaluator is compiled when it is first evaluated. In WebAssembly builds, such as
    /// Pyodide, the JIT compiles to WebAssembly modules: if it cannot compile the evaluator,
    /// for example because it uses a retained function body with several outputs, a
    /// `RuntimeWarning` is issued and the evaluator is interpreted instead.
    #[pyo3(signature = (jit_compile, direct_translation = None, optimization_level = None, options = None))]
    fn jit_compile(
        &mut self,
        jit_compile: bool,
        direct_translation: Option<bool>,
        optimization_level: Option<u8>,
        options: Option<HashMap<String, String>>,
    ) -> PyResult<()> {
        #[cfg(not(symbolica_jit))]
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

        #[cfg(symbolica_jit)]
        {
            self.jit_compile = jit_compile;
            self.jit_real = PyOnceLock::new();
            self.jit_complex = PyOnceLock::new();
            #[cfg(symbolica_jit_wasm)]
            {
                self.jit_failure_reported = false.into();
            }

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
    /// Evaluators saved by native and WebAssembly (Pyodide) builds can be loaded in both. A
    /// JIT-compiled evaluator stored by a native build is only reused by native builds;
    /// other builds JIT-compile the evaluator again when it is first evaluated.
    ///
    /// Parameters
    /// ----------
    /// evaluator: bytes
    ///     The serialized evaluator state.
    #[classmethod]
    fn load(_cls: &Bound<'_, PyType>, evaluator: Bound<'_, PyBytes>) -> PyResult<Self> {
        let bytes: &[u8] = evaluator.extract()?;
        match decode_saved_evaluator(bytes)? {
            // Saved without JIT data: enable JIT compilation, as `Expression.evaluator` does.
            SavedEvaluator::Evaluator(eval) => Ok(PythonExpressionEvaluator::new(eval, true)),
            #[cfg(not(symbolica_jit))]
            SavedEvaluator::WithJIT((_, _, eval, _, _)) => {
                Ok(PythonExpressionEvaluator::new(eval, false))
            }
            #[cfg(symbolica_jit)]
            SavedEvaluator::WithJIT((jit_compile, jit_settings, eval, jit_real, jit_complex)) => {
                let mut loaded = PythonExpressionEvaluator::new(eval, jit_compile);
                loaded.jit_settings = jit_settings;
                #[cfg(symbolica_jit_native)]
                {
                    let py = _cls.py();
                    if let Some(jit_real) = jit_real {
                        let _ = loaded.jit_real.set(py, Some(Arc::new(jit_real)));
                    }
                    if let Some(jit_complex) = jit_complex {
                        let _ = loaded.jit_complex.set(py, Some(Arc::new(jit_complex)));
                    }
                }
                #[cfg(not(symbolica_jit_native))]
                let _ = (jit_real, jit_complex);
                Ok(loaded)
            }
        }
    }

    /// Save the evaluator to a byte string that can be imported in another thread or machine.
    /// The external functions are not exported, so they need to be provided separately when importing.
    /// If the evaluator refers to functions or tags that are not built-in, Symbolica's symbolic
    /// state is included and restored automatically by `load`.
    ///
    /// Native builds also store the JIT-compiled code; WebAssembly (Pyodide) builds store
    /// only the JIT settings.
    fn save<'p>(&self, py: Python<'p>) -> PyResult<Bound<'p, PyBytes>> {
        let evaluator = self.eval_complex.set_coeff(&self.rational_constants);
        let include_state = evaluator.uses_symbolic_state();
        #[cfg(not(symbolica_jit))]
        let bytes = encode_saved_evaluator(evaluator, SAVED_JIT_LAYOUT, include_state)?;
        #[cfg(symbolica_jit_native)]
        let bytes = {
            let jit_real = self.jit_real.get(py).and_then(Option::as_ref);
            let jit_complex = self.jit_complex.get(py).and_then(Option::as_ref);
            encode_saved_evaluator(
                &(
                    self.jit_compile,
                    &self.jit_settings,
                    evaluator,
                    jit_real,
                    jit_complex,
                ),
                SAVED_JIT_LAYOUT,
                include_state
                    || jit_real.is_some_and(|jit| jit.uses_symbolic_state())
                    || jit_complex.is_some_and(|jit| jit.uses_symbolic_state()),
            )?
        };
        // The JIT payloads are not stored, see `SAVED_EVALUATOR_MAGIC`.
        #[cfg(symbolica_jit_wasm)]
        let bytes = encode_saved_evaluator_without_jit_payloads(
            self.jit_compile,
            &self.jit_settings,
            evaluator,
            include_state,
        )?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Export the serialized SymJIT application used for double or complex evaluation.
    /// It can later be imported by the `symjit` module.
    ///
    /// The evaluator must be configured for JIT compilation and materialized by
    /// calling `evaluate_complex` once. Evaluators with external functions are
    /// rejected because those definitions are not self-contained.
    ///
    /// Only native builds can export a SymJIT application: in WebAssembly (Pyodide)
    /// builds, this raises a `RuntimeError`, as their JIT compiles to WebAssembly modules,
    /// which the `symjit` module cannot import.
    #[cfg(symbolica_jit)]
    #[pyo3(signature = (complex = false))]
    fn export_symjit<'py>(&self, py: Python<'py>, complex: bool) -> PyResult<Bound<'py, PyBytes>> {
        if cfg!(symbolica_jit_wasm) {
            return Err(exceptions::PyRuntimeError::new_err(
                "Cannot export a SymJIT application in a WebAssembly build: its JIT compiles to WebAssembly modules, which the symjit module cannot import.",
            ));
        }

        if !self.jit_compile {
            return Err(exceptions::PyRuntimeError::new_err(
                "Cannot export a SymJIT application because this evaluator is not configured for JIT compilation.",
            ));
        }

        if complex {
            let evaluator = self.jit_complex.get(py).and_then(Option::as_ref).ok_or_else(|| {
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
            let evaluator = self.jit_real.get(py).and_then(Option::as_ref).ok_or_else(|| {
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

        self.replace_evaluator(r);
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
    fn evaluate<'py>(
        &self,
        #[gen_stub(override_type(
            type_repr = "numpy.typing.ArrayLike",
            imports = ("numpy.typing",),
        ))]
        inputs: EvaluationInput<'py, f64, IxDyn>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if self.rational_constants.iter().any(|c| !c.is_real()) {
            return Err(exceptions::PyValueError::new_err(
                "Evaluator contains complex coefficients. Use evaluate_complex_flat instead.",
            ));
        }

        let input_len = self.eval_complex.get_input_len();
        let output_len = self.eval_complex.get_output_len();

        #[cfg(symbolica_jit)]
        if let Some(eval) = self.jit_real(py)? {
            let arr = reshape_evaluator_inputs(CowArray::from(inputs.as_array()), input_len)?;

            let n_inputs = arr.shape()[0];
            // The rows are evaluated as slices, also a single row, which requires the
            // standard layout.
            let arr = if arr.is_standard_layout() {
                arr
            } else {
                CowArray::from(arr.as_standard_layout().into_owned())
            };
            let mut out = ArrayD::zeros(&[n_inputs, output_len][..]);

            let mut evaluated = true;
            if n_inputs > 1 {
                let args = arr.as_slice().ok_or_else(|| {
                    exceptions::PyValueError::new_err("Failed to convert input to slice")
                })?;
                let out_slice = out.as_slice_mut().ok_or_else(|| {
                    exceptions::PyValueError::new_err("Failed to convert output to slice")
                })?;
                // Python eval callbacks attach again, also from SymJIT worker threads.
                evaluated = detach_unless_callbacks(py, jit_batch_keeps_gil(eval), || {
                    jit_evaluate_rows(eval, args, out_slice, n_inputs)
                });
            } else {
                for (i, mut o) in arr.axis_iter(Axis(0)).zip(out.axis_iter_mut(Axis(0))) {
                    evaluated &= jit_evaluate_rows(
                        eval,
                        i.as_slice().ok_or_else(|| {
                            exceptions::PyValueError::new_err("Failed to convert input to slice")
                        })?,
                        o.as_slice_mut().ok_or_else(|| {
                            exceptions::PyValueError::new_err("Failed to convert output to slice")
                        })?,
                        1,
                    );
                }
            }
            // Otherwise, the interpreter evaluates the inputs below.
            if evaluated {
                return inputs.output(out, py);
            }
        }

        let eval = self.real_evaluator(py);
        let arr = reshape_evaluator_inputs(CowArray::from(inputs.as_array()), input_len)?;
        // Rows are evaluated as slices, which requires the standard layout. This interpreter
        // is also the fallback of a failed JIT compilation in WebAssembly builds.
        let arr = if arr.is_standard_layout() {
            arr
        } else {
            CowArray::from(arr.as_standard_layout().into_owned())
        };

        let n_inputs = arr.shape()[0];
        let mut out = ArrayD::zeros(&[n_inputs, output_len][..]);

        let callbacks = eval.evaluator.calls_external_implementations();
        detach_for_batch(py, n_inputs, callbacks, || {
            eval.with_scratch(|scratch| -> PyResult<()> {
                for (i, mut o) in arr.axis_iter(Axis(0)).zip(out.axis_iter_mut(Axis(0))) {
                    eval.evaluator
                        .try_evaluate_with(
                            scratch,
                            i.as_slice().ok_or_else(|| {
                                exceptions::PyValueError::new_err(
                                    "Failed to convert input to slice",
                                )
                            })?,
                            o.as_slice_mut().ok_or_else(|| {
                                exceptions::PyValueError::new_err(
                                    "Failed to convert output to slice",
                                )
                            })?,
                        )
                        .map_err(|error| exceptions::PyValueError::new_err(error.to_string()))?;
                }
                Ok(())
            })
        })?;

        inputs.output(out, py)
    }

    /// Evaluate one set of real inputs.
    ///
    /// A request for 32 decimal digits selects 106-bit double-float arithmetic and
    /// a request for 77 selects 256-bit Float256 arithmetic. These fixed precisions
    /// apply to inputs, constants and intermediate results. They cannot recover
    /// digits already lost in the inputs.
    ///
    /// Other precisions use arbitrary-precision arithmetic, which keeps input
    /// precision and uses `decimal_digit_precision` for constants. At 77 digits,
    /// evaluations with user callbacks, negative zero inputs or values outside
    /// the Float256 range also use this path.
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
    /// inputs: Sequence[Float | int | float | Decimal]
    ///     The input values or batches to evaluate.
    /// decimal_digit_precision: int
    ///     Positive decimal precision. Invalid precision or input counts raise ValueError.
    fn evaluate_with_prec(
        &self,
        inputs: Vec<PythonMultiPrecisionFloat>,
        decimal_digit_precision: u32,
        py: Python<'_>,
    ) -> PyResult<Vec<PythonMultiPrecisionFloat>> {
        let prec = Float::decimal_digits_to_bits(decimal_digit_precision as f64)
            .map_err(exceptions::PyValueError::new_err)?;

        if self.rational_constants.iter().any(|c| !c.is_real()) {
            return Err(exceptions::PyValueError::new_err(
                "Evaluator contains complex coefficients. Use evaluate_complex instead.",
            ));
        }

        if decimal_digit_precision == 32 {
            return self.evaluate_fixed(
                py,
                &self.eval_double_float,
                &inputs,
                Float::to_double_float,
            );
        }
        if let Some(result) =
            self.try_float256(decimal_digit_precision, inputs.iter().map(|x| &x.0), || {
                self.evaluate_fixed(py, &self.eval_float256, &inputs, Float256::from_float)
            })
        {
            return result;
        }

        let eval = self.eval_arb_prec.get_or_build(prec, || {
            self.eval_complex
                .set_coeff(&self.rational_constants)
                .map_coeff_with_prec(&|x| x.re.to_multi_prec_float(prec), prec)
        });

        let inputs = inputs.into_iter().map(|x| x.0).collect::<Vec<_>>();
        let mut out = vec![Float::with_val(prec, 0); self.eval_complex.get_output_len()];
        eval.evaluate(&inputs, &mut out)?;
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
    fn evaluate_complex<'py>(
        &self,
        py: Python<'py>,
        #[gen_stub(override_type(
            type_repr = "numpy.typing.ArrayLike",
            imports = ("numpy.typing",),
        ))]
        inputs: EvaluationInput<'py, Complex64, IxDyn>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let input_len = self.eval_complex.get_input_len();
        let output_len = self.eval_complex.get_output_len();

        #[cfg(symbolica_jit)]
        if let Some(eval) = self.jit_complex(py)? {
            let arr = reshape_evaluator_inputs(CowArray::from(inputs.as_array()), input_len)?;

            let n_inputs = arr.shape()[0];
            // The rows are evaluated as slices, also a single row, which requires the
            // standard layout.
            let arr = if arr.is_standard_layout() {
                arr
            } else {
                CowArray::from(arr.as_standard_layout().into_owned())
            };
            let mut out = ArrayD::zeros(&[n_inputs, output_len][..]);

            let mut evaluated = true;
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
                evaluated = detach_unless_callbacks(py, jit_batch_keeps_gil(eval), || {
                    jit_evaluate_rows(eval, sc, os, n_inputs)
                });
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

                    evaluated &= jit_evaluate_rows(eval, sc, os, 1);
                }
            }
            // Otherwise, the interpreter evaluates the inputs below.
            if evaluated {
                return inputs.output(out, py);
            }
        }

        let eval = &self.eval_complex;
        let scratches = &self.complex_scratches;
        let arr = reshape_evaluator_inputs(CowArray::from(inputs.as_array()), input_len)?;
        // Rows are evaluated as slices, which requires the standard layout. This interpreter
        // is also the fallback of a failed JIT compilation in WebAssembly builds.
        let arr = if arr.is_standard_layout() {
            arr
        } else {
            CowArray::from(arr.as_standard_layout().into_owned())
        };

        let n_inputs = arr.shape()[0];
        let mut out = ArrayD::zeros(&[n_inputs, output_len][..]);

        let callbacks = eval.calls_external_implementations();
        detach_for_batch(py, n_inputs, callbacks, || {
            scratches.with(
                || eval.new_scratch(),
                |scratch| -> PyResult<()> {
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

                        eval.try_evaluate_with(scratch, sc, os).map_err(|error| {
                            exceptions::PyValueError::new_err(error.to_string())
                        })?;
                    }
                    Ok(())
                },
            )
        })?;

        inputs.output(out, py)
    }

    /// Evaluate one set of complex inputs.
    ///
    /// A request for 32 decimal digits selects 106-bit double-float arithmetic and
    /// a request for 77 selects 256-bit Float256 arithmetic. These fixed precisions
    /// apply to inputs, constants and intermediate results. They cannot recover
    /// digits already lost in the inputs.
    ///
    /// Other precisions use arbitrary-precision arithmetic, which keeps input
    /// precision and uses `decimal_digit_precision` for constants. At 77 digits,
    /// evaluations with user callbacks, negative zero inputs or values outside
    /// the Float256 range also use this path. Complex square roots, logarithms
    /// and general powers of intermediate results use arbitrary precision
    /// to preserve signed zeros on branch cuts.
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
    /// inputs: Sequence[ComplexFloat | complex | tuple[Float | float | Decimal, Float | float | Decimal]]
    ///     The input values or batches to evaluate.
    /// decimal_digit_precision: int
    ///     Positive decimal precision. Invalid precision or input counts raise ValueError.
    fn evaluate_complex_with_prec(
        &self,
        inputs: Vec<PythonMultiPrecisionComplex>,
        decimal_digit_precision: u32,
        py: Python<'_>,
    ) -> PyResult<Vec<PythonMultiPrecisionComplex>> {
        if decimal_digit_precision == 32 {
            return self.evaluate_fixed_complex(
                py,
                &self.eval_double_float_complex,
                &inputs,
                Float::to_double_float,
            );
        }
        if decimal_digit_precision == 77
            && !*self
                .complex_branch_cut
                .get_or_init(|| self.eval_complex.has_complex_branch_cut_on_intermediate())
            && let Some(result) = self.try_float256(
                decimal_digit_precision,
                inputs.iter().flat_map(|x| [&x.0.re, &x.0.im]),
                || {
                    self.evaluate_fixed_complex(
                        py,
                        &self.eval_float256_complex,
                        &inputs,
                        Float256::from_float,
                    )
                },
            )
        {
            return result;
        }

        let prec = Float::decimal_digits_to_bits(decimal_digit_precision as f64)
            .map_err(exceptions::PyValueError::new_err)?;

        let eval = self.eval_arb_prec_complex.get_or_build(prec, || {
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
                )
        });

        let inputs = inputs.into_iter().map(|x| x.0).collect::<Vec<_>>();
        let mut out = vec![
            Complex::new(Float::with_val(prec, 0), Float::with_val(prec, 0));
            self.eval_complex.get_output_len()
        ];
        eval.evaluate(&inputs, &mut out)?;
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

        self.replace_evaluator(r);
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
        #[cfg(symbolica_jit)]
        {
            self.jit_complex = PyOnceLock::new(); // force a recompilation
        }
        self.complex_scratches = ScratchPool::new();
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
            "real" => PythonCompiledRealExpressionEvaluator::new(compile_and_load(
                py,
                Self::export_cpp::<f64>(slf, filename, function_name, settings)?,
                library_name,
                options,
                |code| code.load(),
            )?)
            .into_py_any(py),
            "complex" => PythonCompiledComplexExpressionEvaluator::new(compile_and_load(
                py,
                Self::export_cpp::<Complex<f64>>(slf, filename, function_name, settings)?,
                library_name,
                options,
                |code| code.load(),
            )?)
            .into_py_any(py),
            "real_4x" => PythonCompiledSimdRealExpressionEvaluator::new(compile_and_load(
                py,
                Self::export_cpp::<wide::f64x4>(slf, filename, function_name, settings)?,
                library_name,
                options,
                |code| code.load(),
            )?)
            .into_py_any(py),
            "complex_4x" => PythonCompiledSimdComplexExpressionEvaluator::new(compile_and_load(
                py,
                Self::export_cpp::<Complex<wide::f64x4>>(slf, filename, function_name, settings)?,
                library_name,
                options,
                |code| code.load(),
            )?)
            .into_py_any(py),
            "cuda_real" => PythonCompiledCudaRealExpressionEvaluator::new(compile_and_load(
                py,
                Self::export_cpp::<CudaRealf64>(slf, filename, function_name, settings)?,
                library_name,
                options,
                |code| code.load_with_settings(cuda_settings),
            )?)
            .into_py_any(py),
            "cuda_complex" => PythonCompiledCudaComplexExpressionEvaluator::new(compile_and_load(
                py,
                Self::export_cpp::<CudaComplexf64>(slf, filename, function_name, settings)?,
                library_name,
                options,
                |code| code.load_with_settings(cuda_settings),
            )?)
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
/// An evaluator can be shared between threads: several threads can call `evaluate` on
/// the same evaluator at the same time, without making copies. Each call takes its own
/// evaluation buffer from a small pool that the evaluator keeps, while the loaded library
/// is shared. `evaluate` releases the GIL while it evaluates a batch.
#[cfg(feature = "native_code_generation")]
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(
    from_py_object,
    name = "CompiledRealEvaluator",
    module = "symbolica.core"
)]
#[derive(Clone)]
pub struct PythonCompiledRealExpressionEvaluator {
    pub eval: Arc<CompiledRealEvaluator>,
    scratches: ScratchPool<CompiledEvaluatorScratch<f64>>,
}

#[cfg(feature = "native_code_generation")]
impl PythonCompiledRealExpressionEvaluator {
    fn new(eval: CompiledRealEvaluator) -> Self {
        Self {
            eval: Arc::new(eval),
            scratches: ScratchPool::new(),
        }
    }
}

#[cfg(feature = "native_code_generation")]
#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonCompiledRealExpressionEvaluator {
    /// Load a compiled library, previously generated with `Evaluator.compile`.
    #[classmethod]
    fn load(_cls: &Bound<'_, PyType>, filename: &str, function_name: &str) -> PyResult<Self> {
        Ok(Self::new(
            CompiledRealEvaluator::load(filename, function_name)
                .map_err(|e| exceptions::PyValueError::new_err(format!("Load error: {}", e)))?,
        ))
    }

    /// Copy the evaluator. The copy shares the loaded library. Copies are not needed
    /// to evaluate from several threads, as an evaluator can be shared between threads.
    fn __copy__(&self) -> Self {
        self.clone()
    }

    /// Copy the evaluator. The copy shares the loaded library.
    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    /// Return the number of evaluation buffers that the evaluator keeps for reuse
    /// by later calls. This is at most the number of CPUs.
    #[gen_stub(skip)]
    fn _pooled_scratch_count(&self) -> usize {
        self.scratches.len()
    }

    /// Evaluate the expression for multiple inputs and return the results.
    /// For best performance, use NumPy arrays for input; results are returned as
    /// NumPy arrays when NumPy is installed and as nested Python lists otherwise.
    #[gen_stub(override_return_type(
        type_repr = "numpy.typing.NDArray[numpy.float64]",
        imports = ("numpy.typing", "numpy")
    ))]
    fn evaluate<'py>(
        &self,
        #[gen_stub(override_type(
            type_repr = "numpy.typing.ArrayLike",
            imports = ("numpy.typing",),
        ))]
        inputs: EvaluationInput<'py, f64, IxDyn>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let arr =
            reshape_evaluator_inputs(CowArray::from(inputs.as_array()), self.eval.get_input_len())?;

        let n_inputs = arr.shape()[0];
        let mut out = ArrayD::zeros(&[n_inputs, self.eval.get_output_len()][..]);
        let eval = &*self.eval;
        detach_for_batch(py, n_inputs, false, || {
            self.scratches.with(
                || eval.new_scratch(),
                |scratch| -> PyResult<()> {
                    for (i, mut o) in arr.axis_iter(Axis(0)).zip(out.axis_iter_mut(Axis(0))) {
                        eval.evaluate_with(
                            scratch,
                            i.as_slice().ok_or_else(|| {
                                exceptions::PyValueError::new_err(
                                    "Failed to convert input to slice",
                                )
                            })?,
                            o.as_slice_mut().ok_or_else(|| {
                                exceptions::PyValueError::new_err(
                                    "Failed to convert output to slice",
                                )
                            })?,
                        );
                    }
                    Ok(())
                },
            )
        })?;

        inputs.output(out, py)
    }
}

/// A compiled and optimized evaluator for expressions.
///
/// An evaluator can be shared between threads: several threads can call `evaluate` on
/// the same evaluator at the same time, without making copies. Each call takes its own
/// evaluation buffer from a small pool that the evaluator keeps, while the loaded library
/// is shared. `evaluate` releases the GIL while it evaluates a batch.
#[cfg(feature = "native_code_generation")]
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(
    from_py_object,
    name = "CompiledSimdRealEvaluator",
    module = "symbolica.core"
)]
#[derive(Clone)]
pub struct PythonCompiledSimdRealExpressionEvaluator {
    pub eval: Arc<CompiledSimdRealEvaluator>,
    scratches: ScratchPool<CompiledEvaluatorScratch<wide::f64x4>>,
}

#[cfg(feature = "native_code_generation")]
impl PythonCompiledSimdRealExpressionEvaluator {
    fn new(eval: CompiledSimdRealEvaluator) -> Self {
        Self {
            eval: Arc::new(eval),
            scratches: ScratchPool::new(),
        }
    }
}

#[cfg(feature = "native_code_generation")]
#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonCompiledSimdRealExpressionEvaluator {
    /// Load a compiled library, previously generated with `Evaluator.compile`.
    #[classmethod]
    fn load(_cls: &Bound<'_, PyType>, filename: &str, function_name: &str) -> PyResult<Self> {
        Ok(Self::new(
            CompiledSimdRealEvaluator::load(filename, function_name)
                .map_err(|e| exceptions::PyValueError::new_err(format!("Load error: {}", e)))?,
        ))
    }

    /// Copy the evaluator. The copy shares the loaded library. Copies are not needed
    /// to evaluate from several threads, as an evaluator can be shared between threads.
    fn __copy__(&self) -> Self {
        self.clone()
    }

    /// Copy the evaluator. The copy shares the loaded library.
    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    /// Return the number of evaluation buffers that the evaluator keeps for reuse
    /// by later calls. This is at most the number of CPUs.
    #[gen_stub(skip)]
    fn _pooled_scratch_count(&self) -> usize {
        self.scratches.len()
    }

    /// Evaluate the expression for multiple inputs and return the results.
    /// For best performance, use NumPy arrays for input; results are returned as
    /// NumPy arrays when NumPy is installed and as nested Python lists otherwise.
    #[gen_stub(override_return_type(
        type_repr = "numpy.typing.NDArray[numpy.float64]",
        imports = ("numpy.typing", "numpy")
    ))]
    fn evaluate<'py>(
        &self,
        #[gen_stub(override_type(
            type_repr = "numpy.typing.ArrayLike",
            imports = ("numpy.typing",),
        ))]
        inputs: EvaluationInput<'py, f64, IxDyn>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let arr =
            reshape_evaluator_inputs(CowArray::from(inputs.as_array()), self.eval.get_input_len())?;

        let n_inputs = arr.shape()[0];
        let mut out = ArrayD::zeros(&[n_inputs, self.eval.get_output_len()][..]);

        let args = arr
            .as_slice()
            .ok_or_else(|| exceptions::PyValueError::new_err("Failed to convert input to slice"))?;
        let out_slice = out.as_slice_mut().ok_or_else(|| {
            exceptions::PyValueError::new_err("Failed to convert output to slice")
        })?;
        let eval = &*self.eval;
        detach_for_batch(py, n_inputs, false, || {
            self.scratches.with(
                || eval.new_scratch(),
                |scratch| eval.evaluate_batch_with(scratch, n_inputs, args, out_slice),
            )
        })
        .map_err(|e| exceptions::PyValueError::new_err(format!("Batch error: {}", e)))?;

        inputs.output(out, py)
    }
}

/// A compiled and optimized evaluator for expressions.
///
/// An evaluator can be shared between threads. `evaluate` releases the GIL while it
/// evaluates, but calls on the same evaluator run one at a time, as they use the device
/// buffers of the evaluator. A copy made with `copy.copy` has its own device buffers, so
/// that threads with their own copy can launch evaluations concurrently.
#[cfg(feature = "native_code_generation")]
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(
    from_py_object,
    name = "CompiledCudaRealEvaluator",
    module = "symbolica.core"
)]
pub struct PythonCompiledCudaRealExpressionEvaluator {
    // CUDA evaluations of one evaluator share its device buffers, so they run one at a
    // time. The lock is only taken without the GIL, see `evaluate`.
    eval: Mutex<CompiledCudaRealEvaluator>,
    input_len: usize,
    output_len: usize,
}

#[cfg(feature = "native_code_generation")]
impl PythonCompiledCudaRealExpressionEvaluator {
    fn new(eval: CompiledCudaRealEvaluator) -> Self {
        Self {
            input_len: eval.get_input_len(),
            output_len: eval.get_output_len(),
            eval: Mutex::new(eval),
        }
    }
}

#[cfg(feature = "native_code_generation")]
impl Clone for PythonCompiledCudaRealExpressionEvaluator {
    /// Copy the evaluator. The copy shares the loaded library but allocates its own
    /// device buffers.
    fn clone(&self) -> Self {
        // Wait without the GIL for an evaluation of another thread to finish.
        Python::attach(|py| {
            let eval = self
                .eval
                .lock_py_attached(py)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Self::new(eval.clone())
        })
    }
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
        Ok(Self::new(
            CompiledCudaRealEvaluator::load_with_settings(
                filename,
                function_name,
                CudaLoadSettings {
                    number_of_evaluations,
                    block_size,
                },
            )
            .map_err(|e| exceptions::PyValueError::new_err(format!("Load error: {}", e)))?,
        ))
    }

    /// Copy the evaluator. The copy shares the loaded library but has its own device
    /// buffers, so that threads with their own copy can evaluate concurrently.
    fn __copy__(&self) -> Self {
        self.clone()
    }

    /// Copy the evaluator. The copy shares the loaded library but has its own device
    /// buffers.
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
    fn evaluate<'py>(
        &self,
        #[gen_stub(override_type(
            type_repr = "numpy.typing.ArrayLike",
            imports = ("numpy.typing",),
        ))]
        inputs: EvaluationInput<'py, f64, IxDyn>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let arr = reshape_evaluator_inputs(CowArray::from(inputs.as_array()), self.input_len)?;

        let n_inputs = arr.shape()[0];
        let mut out = ArrayD::zeros(&[n_inputs, self.output_len][..]);

        let args = arr
            .as_slice()
            .ok_or_else(|| exceptions::PyValueError::new_err("Failed to convert input to slice"))?;
        let out_slice = out.as_slice_mut().ok_or_else(|| {
            exceptions::PyValueError::new_err("Failed to convert output to slice")
        })?;
        // Take the lock without the GIL, as another thread may hold it for a long time.
        detach(py, || {
            self.eval
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .evaluate(args, out_slice)
        })
        .map_err(|e| exceptions::PyValueError::new_err(format!("Evaluation error: {}", e)))?;

        inputs.output(out, py)
    }
}

/// A compiled and optimized evaluator for expressions.
///
/// An evaluator can be shared between threads. `evaluate` releases the GIL while it
/// evaluates, but calls on the same evaluator run one at a time, as they use the device
/// buffers of the evaluator. A copy made with `copy.copy` has its own device buffers, so
/// that threads with their own copy can launch evaluations concurrently.
#[cfg(feature = "native_code_generation")]
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(
    from_py_object,
    name = "CompiledCudaComplexEvaluator",
    module = "symbolica.core"
)]
pub struct PythonCompiledCudaComplexExpressionEvaluator {
    // CUDA evaluations of one evaluator share its device buffers, so they run one at a
    // time. The lock is only taken without the GIL, see `evaluate`.
    eval: Mutex<CompiledCudaComplexEvaluator>,
    input_len: usize,
    output_len: usize,
}

#[cfg(feature = "native_code_generation")]
impl PythonCompiledCudaComplexExpressionEvaluator {
    fn new(eval: CompiledCudaComplexEvaluator) -> Self {
        Self {
            input_len: eval.get_input_len(),
            output_len: eval.get_output_len(),
            eval: Mutex::new(eval),
        }
    }
}

#[cfg(feature = "native_code_generation")]
impl Clone for PythonCompiledCudaComplexExpressionEvaluator {
    /// Copy the evaluator. The copy shares the loaded library but allocates its own
    /// device buffers.
    fn clone(&self) -> Self {
        // Wait without the GIL for an evaluation of another thread to finish.
        Python::attach(|py| {
            let eval = self
                .eval
                .lock_py_attached(py)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Self::new(eval.clone())
        })
    }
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
        Ok(Self::new(
            CompiledCudaComplexEvaluator::load_with_settings(
                filename,
                function_name,
                CudaLoadSettings {
                    number_of_evaluations,
                    block_size,
                },
            )
            .map_err(|e| exceptions::PyValueError::new_err(format!("Load error: {}", e)))?,
        ))
    }

    /// Copy the evaluator. The copy shares the loaded library but has its own device
    /// buffers, so that threads with their own copy can evaluate concurrently.
    fn __copy__(&self) -> Self {
        self.clone()
    }

    /// Copy the evaluator. The copy shares the loaded library but has its own device
    /// buffers.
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
    fn evaluate<'py>(
        &self,
        #[gen_stub(override_type(
            type_repr = "numpy.typing.ArrayLike",
            imports = ("numpy.typing",),
        ))]
        inputs: EvaluationInput<'py, Complex64, IxDyn>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let arr = reshape_evaluator_inputs(CowArray::from(inputs.as_array()), self.input_len)?;

        let n_inputs = arr.shape()[0];
        let mut out = ArrayD::zeros(&[n_inputs, self.output_len][..]);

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

        // Take the lock without the GIL, as another thread may hold it for a long time.
        detach(py, || {
            self.eval
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .evaluate(sc, os)
        })
        .map_err(|e| exceptions::PyValueError::new_err(format!("Evaluation error: {}", e)))?;

        inputs.output(out, py)
    }
}

/// A compiled and optimized evaluator for expressions.
///
/// An evaluator can be shared between threads: several threads can call `evaluate` on
/// the same evaluator at the same time, without making copies. Each call takes its own
/// evaluation buffer from a small pool that the evaluator keeps, while the loaded library
/// is shared. `evaluate` releases the GIL while it evaluates a batch.
#[cfg(feature = "native_code_generation")]
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(
    from_py_object,
    name = "CompiledComplexEvaluator",
    module = "symbolica.core"
)]
#[derive(Clone)]
pub struct PythonCompiledComplexExpressionEvaluator {
    pub eval: Arc<CompiledComplexEvaluator>,
    scratches: ScratchPool<CompiledEvaluatorScratch<Complex<f64>>>,
}

#[cfg(feature = "native_code_generation")]
impl PythonCompiledComplexExpressionEvaluator {
    fn new(eval: CompiledComplexEvaluator) -> Self {
        Self {
            eval: Arc::new(eval),
            scratches: ScratchPool::new(),
        }
    }
}

#[cfg(feature = "native_code_generation")]
#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonCompiledComplexExpressionEvaluator {
    /// Load a compiled library, previously generated with `Evaluator.compile`.
    #[classmethod]
    fn load(_cls: &Bound<'_, PyType>, filename: &str, function_name: &str) -> PyResult<Self> {
        Ok(Self::new(
            CompiledComplexEvaluator::load(filename, function_name)
                .map_err(|e| exceptions::PyValueError::new_err(format!("Load error: {}", e)))?,
        ))
    }

    /// Copy the evaluator. The copy shares the loaded library. Copies are not needed
    /// to evaluate from several threads, as an evaluator can be shared between threads.
    fn __copy__(&self) -> Self {
        self.clone()
    }

    /// Copy the evaluator. The copy shares the loaded library.
    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    /// Return the number of evaluation buffers that the evaluator keeps for reuse
    /// by later calls. This is at most the number of CPUs.
    #[gen_stub(skip)]
    fn _pooled_scratch_count(&self) -> usize {
        self.scratches.len()
    }

    /// Evaluate the expression for multiple inputs and return the results.
    /// For best performance, use NumPy arrays for input; results are returned as
    /// NumPy arrays when NumPy is installed and as nested Python lists otherwise.
    #[gen_stub(override_return_type(
        type_repr = "numpy.typing.NDArray[numpy.complex128]",
        imports = ("numpy.typing", "numpy")
    ))]
    fn evaluate<'py>(
        &self,
        #[gen_stub(override_type(
            type_repr = "numpy.typing.ArrayLike",
            imports = ("numpy.typing",),
        ))]
        inputs: EvaluationInput<'py, Complex64, IxDyn>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let arr =
            reshape_evaluator_inputs(CowArray::from(inputs.as_array()), self.eval.get_input_len())?;

        let n_inputs = arr.shape()[0];
        let mut out = ArrayD::zeros(&[n_inputs, self.eval.get_output_len()][..]);
        let eval = &*self.eval;
        detach_for_batch(py, n_inputs, false, || {
            self.scratches.with(
                || eval.new_scratch(),
                |scratch| -> PyResult<()> {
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

                        eval.evaluate_with(scratch, sc, os);
                    }
                    Ok(())
                },
            )
        })?;

        inputs.output(out, py)
    }
}

/// A compiled and optimized evaluator for expressions.
///
/// An evaluator can be shared between threads: several threads can call `evaluate` on
/// the same evaluator at the same time, without making copies. Each call takes its own
/// evaluation buffer from a small pool that the evaluator keeps, while the loaded library
/// is shared. `evaluate` releases the GIL while it evaluates a batch.
#[cfg(feature = "native_code_generation")]
#[cfg_attr(feature = "python_stubgen", gen_stub_pyclass)]
#[pyclass(
    from_py_object,
    name = "CompiledSimdComplexEvaluator",
    module = "symbolica.core"
)]
#[derive(Clone)]
pub struct PythonCompiledSimdComplexExpressionEvaluator {
    pub eval: Arc<CompiledSimdComplexEvaluator>,
    scratches: ScratchPool<CompiledEvaluatorScratch<Complex<wide::f64x4>>>,
}

#[cfg(feature = "native_code_generation")]
impl PythonCompiledSimdComplexExpressionEvaluator {
    fn new(eval: CompiledSimdComplexEvaluator) -> Self {
        Self {
            eval: Arc::new(eval),
            scratches: ScratchPool::new(),
        }
    }
}

#[cfg(feature = "native_code_generation")]
#[cfg_attr(feature = "python_stubgen", gen_stub_pymethods)]
#[cfg_attr(not(feature = "python_stubgen"), remove_gen_stub)]
#[pymethods]
impl PythonCompiledSimdComplexExpressionEvaluator {
    /// Load a compiled library, previously generated with `Evaluator.compile`.
    #[classmethod]
    fn load(_cls: &Bound<'_, PyType>, filename: &str, function_name: &str) -> PyResult<Self> {
        Ok(Self::new(
            CompiledSimdComplexEvaluator::load(filename, function_name)
                .map_err(|e| exceptions::PyValueError::new_err(format!("Load error: {}", e)))?,
        ))
    }

    /// Copy the evaluator. The copy shares the loaded library. Copies are not needed
    /// to evaluate from several threads, as an evaluator can be shared between threads.
    fn __copy__(&self) -> Self {
        self.clone()
    }

    /// Copy the evaluator. The copy shares the loaded library.
    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    /// Return the number of evaluation buffers that the evaluator keeps for reuse
    /// by later calls. This is at most the number of CPUs.
    #[gen_stub(skip)]
    fn _pooled_scratch_count(&self) -> usize {
        self.scratches.len()
    }

    /// Evaluate the expression for multiple inputs and return the results.
    /// For best performance, use NumPy arrays for input; results are returned as
    /// NumPy arrays when NumPy is installed and as nested Python lists otherwise.
    #[gen_stub(override_return_type(
        type_repr = "numpy.typing.NDArray[numpy.complex128]",
        imports = ("numpy.typing", "numpy")
    ))]
    fn evaluate<'py>(
        &self,
        #[gen_stub(override_type(
            type_repr = "numpy.typing.ArrayLike",
            imports = ("numpy.typing",),
        ))]
        inputs: EvaluationInput<'py, Complex64, IxDyn>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let arr =
            reshape_evaluator_inputs(CowArray::from(inputs.as_array()), self.eval.get_input_len())?;

        let n_inputs = arr.shape()[0];
        let mut out = ArrayD::zeros(&[n_inputs, self.eval.get_output_len()][..]);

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

        let eval = &*self.eval;
        detach_for_batch(py, n_inputs, false, || {
            self.scratches.with(
                || eval.new_scratch(),
                |scratch| eval.evaluate_batch_with(scratch, n_inputs, sc, os),
            )
        })
        .map_err(|e| exceptions::PyValueError::new_err(format!("Batch error: {}", e)))?;

        inputs.output(out, py)
    }
}
