use super::*;
use crate::evaluate::FunctionBody;
use crate::{
    atom::{AtomCore, EvaluationInfo, Symbol},
    evaluate::{FunctionMap, FunctionRegistrationOptions, InliningPolicy},
    parse, symbol,
};

/// The (module, field) names of the function imports of a WebAssembly module.
fn function_imports(module: &[u8]) -> Vec<(String, String)> {
    const IMPORT_SECTION: u8 = 2;
    let mut imports = vec![];
    for (_, contents) in ModuleReader::sections(module)
        .unwrap()
        .into_iter()
        .filter(|(id, _)| *id == IMPORT_SECTION)
    {
        let mut reader = ModuleReader {
            bytes: contents,
            position: 0,
        };
        for _ in 0..reader.leb128().unwrap() {
            let mut name = || {
                let len = reader.leb128().unwrap();
                String::from_utf8(reader.bytes(len).unwrap().to_vec()).unwrap()
            };
            let (module, field) = (name(), name());
            match reader.byte().unwrap() {
                0 => {
                    reader.leb128().unwrap();
                    imports.push((module, field));
                }
                1 => {
                    reader.byte().unwrap();
                    let flags = reader.byte().unwrap();
                    reader.leb128().unwrap();
                    if flags & 1 != 0 {
                        reader.leb128().unwrap();
                    }
                }
                2 => {
                    let flags = reader.byte().unwrap();
                    reader.leb128().unwrap();
                    if flags & 1 != 0 {
                        reader.leb128().unwrap();
                    }
                }
                3 => {
                    reader.bytes(2).unwrap();
                }
                kind => panic!("unknown import kind {kind}"),
            }
        }
    }
    imports
}

/// The fields of the imports of a module that are not math functions of symjit-wasm.
fn user_imports(module: &[u8]) -> Vec<String> {
    function_imports(module)
        .into_iter()
        .inspect(|(module, _)| assert_eq!(module, sj::IMPORT_MODULE))
        .map(|(_, field)| field)
        .filter(|field| field.starts_with("ext") || field.starts_with("cplx_ext"))
        .collect()
}

fn settings(direct: bool) -> JITCompilationSettings {
    JITCompilationSettings::new()
        .direct_translation(direct)
        .optimization_level(2)
        .with_option("use_threads", "false")
}

fn assert_close(actual: f64, expected: f64, context: &str) {
    assert!(
        (actual - expected).abs() <= 1e-12 * expected.abs().max(1.)
            || actual.is_nan() && expected.is_nan(),
        "{context}: {actual} != {expected}"
    );
}

/// Compare the bytecode interpreter of symjit-wasm on `app` with Symbolica's evaluator.
fn check_interpreter<T: WasmJITNumber + ElementaryFunctions + Default + Copy>(
    app: &mut sj::Application,
    evaluator: &mut ExpressionEvaluator<T>,
    inputs: &[Vec<T>],
    context: &str,
) {
    let width = if T::COMPLEX { 2 } else { 1 };
    let outputs = evaluator.result_indices.len();
    for input in inputs {
        let mut expected = vec![T::default(); outputs];
        evaluator.evaluate(input, &mut expected);
        let args = input
            .iter()
            .flat_map(|x| {
                let (re, im) = x.to_parts();
                [re, im].into_iter().take(width)
            })
            .collect::<Vec<_>>();
        let mut actual = vec![0.; width * outputs];
        app.try_interpret(&args, &mut actual).unwrap();
        for (i, e) in expected.iter().enumerate() {
            let (re, im) = e.to_parts();
            assert_close(actual[width * i], re, context);
            if T::COMPLEX {
                assert_close(actual[width * i + 1], im, context);
            }
        }
    }
}

/// Check the structure of a module without user functions and compare the bytecode
/// interpreter of symjit-wasm, after a save and load round trip, with Symbolica's evaluator.
fn check_module<T: WasmJITNumber + ElementaryFunctions + Default + Copy>(
    module: &WasmJITModule,
    evaluator: &mut ExpressionEvaluator<T>,
    inputs: &[Vec<T>],
    context: &str,
) {
    let width = if T::COMPLEX { 2 } else { 1 };
    let outputs = evaluator.result_indices.len();
    assert_eq!(&module.wasm()[..8], b"\0asm\x01\0\0\0", "{context}");
    assert!(!module.is_shared(), "{context}");
    assert_eq!(module.stack_size(), None, "{context}");
    assert!(user_imports(module.wasm()).is_empty(), "{context}");
    assert_eq!(
        module.shape(),
        WasmJITShape {
            params: width * evaluator.param_count,
            outputs: width * outputs,
            memory: module.shape().memory,
            complex: T::COMPLEX,
        },
        "{context}"
    );
    assert!(module.shape().memory >= module.shape().outputs, "{context}");

    let mut app = module.load_application().unwrap();
    let reloaded = app.wasm().expect("a loaded application has a module");
    assert_eq!(
        reloaded,
        module.wasm(),
        "{context}: the round trip changes the module"
    );
    check_interpreter(&mut app, evaluator, inputs, context);
}

/// The number of functions defined in a module (`run` and the applets).
fn function_count(module: &[u8]) -> usize {
    const CODE_SECTION: u8 = 10;
    let (_, code) = ModuleReader::sections(module)
        .unwrap()
        .into_iter()
        .find(|(id, _)| *id == CODE_SECTION)
        .unwrap();
    ModuleReader {
        bytes: code,
        position: 0,
    }
    .leb128()
    .unwrap()
}

const REAL_MODELS: &[&str] = &[
    "x",
    "5",
    "x^3+2*x*y-y^2+5+x^-2",
    "sin(x)+exp(y)+sqrt(x)+x^y+log(x)+cos(x)^(3/2)+abs(y)+exp(x)^(1/3)",
    "x/(1+y^2)-z*sqrt(x^2+z^2)",
    "if(x-y, x^2+z, y^3-z)",
    "if(x, if(y, x+y, x-7), y+11)*z",
    "(x+y+z+1)^8",
    "exp(-x^2/2)*cos(3*y)+log(1+z^2)",
];

#[test]
fn real_function_free_models_match_interpreter() {
    let params = [parse!("x"), parse!("y"), parse!("z")];
    let inputs = vec![
        vec![0.5, 1.25, -0.75],
        vec![2.0, 0.125, 3.5],
        vec![1.5, 1.5, 0.],
    ];
    for model in REAL_MODELS {
        for expanded in [false, true] {
            let expression = if expanded {
                parse!(model).expand()
            } else {
                parse!(model)
            };
            let exact = expression.evaluator(&params).build().unwrap();
            let mut numeric = exact.clone().map_coeff(&|c| c.re.to_f64());
            for direct in [false, true] {
                let context = format!("{model} (expanded: {expanded}, direct: {direct})");
                let settings = settings(direct);
                for module in [
                    exact.export_wasm_module::<f64>(settings.clone()).unwrap(),
                    numeric.export_wasm_module(settings.clone()).unwrap(),
                ] {
                    assert_eq!(function_count(module.wasm()), 1, "{context}");
                    check_module(&module, &mut numeric, &inputs, &context);
                }
            }
        }
    }
}

#[test]
fn complex_function_free_models_match_interpreter() {
    let params = [parse!("x"), parse!("y")];
    let inputs = vec![
        vec![Complex::new(0.5, 0.25), Complex::new(1.25, -2.)],
        vec![Complex::new(-1.5, 0.75), Complex::new(0.125, 0.5)],
    ];
    for model in [
        "x*y+1i",
        "(1+2i)*x^2-y/(3-1i)",
        "exp(1i*y)+sqrt(x)+x^(1/3)",
        "sin(x)/x+log(y)+y^x+conj(x)",
        "abs(x)+if(y, x, 2i)",
        "(x+y+1i)^6",
    ] {
        let exact = parse!(model).evaluator(&params).build().unwrap();
        let mut numeric = exact
            .clone()
            .map_coeff(&|c| Complex::new(c.re.to_f64(), c.im.to_f64()));
        for direct in [false, true] {
            let context = format!("{model} (direct: {direct})");
            let settings = settings(direct);
            for module in [
                exact
                    .export_wasm_module::<Complex<f64>>(settings.clone())
                    .unwrap(),
                numeric.export_wasm_module(settings.clone()).unwrap(),
            ] {
                check_module(&module, &mut numeric, &inputs, &context);
            }
        }
    }
}

#[test]
fn modules_are_produced_for_many_evaluators() {
    let params = [parse!("x"), parse!("y")];
    let expressions = (1..=12)
        .map(|n| parse!(format!("(x+2*y+1)^{n}+sin(x)^{n}")).expand())
        .collect::<Vec<_>>();
    for n in 1..=expressions.len() {
        let exact = Atom::evaluator_multiple(&expressions[..n], &params)
            .build()
            .unwrap();
        for module in [
            exact
                .export_wasm_module::<f64>(JITCompilationSettings::default())
                .unwrap(),
            exact
                .export_wasm_module::<Complex<f64>>(JITCompilationSettings::default())
                .unwrap(),
        ] {
            let width = if module.shape().complex { 2 } else { 1 };
            assert_eq!(module.shape().params, 2 * width);
            assert_eq!(module.shape().outputs, n * width);
            assert!(user_imports(module.wasm()).is_empty());
            assert!(!module.ir().is_empty());
            check_function_sizes(module.wasm()).unwrap();
        }
    }
}

#[test]
fn real_constants_are_required_for_f64_modules() {
    let exact = parse!("x+2i").evaluator(&[parse!("x")]).build().unwrap();
    let error = exact
        .export_wasm_module::<f64>(JITCompilationSettings::default())
        .unwrap_err();
    assert!(error.contains("complex constants"), "{error}");
    exact
        .export_wasm_module::<Complex<f64>>(JITCompilationSettings::default())
        .unwrap();
}

/// Compile the evaluator `exact` for `T` as [compile_program] does, but to a bytecode
/// application without module: a native build cannot make modules that call registered
/// implementations, but symjit-wasm's interpreter calls them. Function bodies are not
/// supported here.
fn interpreted_with_callbacks<T: WasmJITNumber>(
    exact: &ExpressionEvaluator<Complex<Rational>>,
    panicked: &Arc<AtomicBool>,
) -> sj::Application {
    let input = exact.jit_input::<T>(|value| Ok(value.to_parts())).unwrap();
    let functions = &input.external_functions;
    let resolver = CallResolver::new(functions);
    let mut called = vec![];
    resolver
        .scan(
            &input.instructions,
            &mut vec![None; functions.len()],
            &mut called,
        )
        .unwrap();
    let mut defuns = sj::Defuns::new();
    for index in called {
        let imp = functions[index].imp.clone().unwrap();
        T::add_callback(&mut defuns, &resolver.names[index], imp, panicked.clone()).unwrap();
    }
    let mut config = sj::Config::builtin();
    config.ty = sj::CompilerType::ByteCode;
    config.set_complex(T::COMPLEX);
    config.set_defuns(defuns);
    let constants = input
        .constants
        .iter()
        .map(|(re, im)| sj::Complex::new(*re, *im))
        .collect();
    translate_to_symjit(
        &input.instructions,
        constants,
        input.param_count,
        config,
        |symbol, tags| resolver.call_name(symbol, tags),
    )
    .unwrap()
    .compile()
    .unwrap()
}

#[test]
fn callbacks_of_any_arity_are_sliced_functions() {
    let _ = symbol!(
        "symbolica::wasm_jit::f1",
        eval = EvaluationInfo::new()
            .register(|args: &[f64]| args[0] + 1.)
            .register(|args: &[Complex<f64>]| args[0] + Complex::new(1., 0.))
    );
    let _ = symbol!(
        "symbolica::wasm_jit::f3",
        eval = EvaluationInfo::new()
            .register(|args: &[f64]| args[0] * args[1] - args[2])
            .register(|args: &[Complex<f64>]| args[0] * args[1] - args[2])
    );
    let _ = symbol!(
        "symbolica::wasm_jit::f5",
        eval = EvaluationInfo::new()
            .register(|args: &[f64]| args
                .iter()
                .enumerate()
                .map(|(i, a)| (i + 1) as f64 * a)
                .sum())
            .register(|args: &[Complex<f64>]| {
                args.iter()
                    .enumerate()
                    .fold(Complex::new(0., 0.), |s, (i, a)| {
                        s + Complex::new((i + 1) as f64, 0.5) * a
                    })
            })
    );
    let exact = parse!(
        "symbolica::wasm_jit::f1(x)*symbolica::wasm_jit::f3(x, y, x*y) + sin(y) \
         + symbolica::wasm_jit::f5(x, y, 1, x+y, x^2)"
    )
    .evaluator(&[parse!("x"), parse!("y")])
    .build()
    .unwrap();

    // A native build cannot make the module.
    let error = exact
        .export_wasm_module::<f64>(JITCompilationSettings::default())
        .unwrap_err();
    assert!(error.contains("sliced function"), "{error}");

    let panicked = Arc::new(AtomicBool::new(false));
    let mut real = exact.clone().map_coeff(&|c| c.re.to_f64());
    let inputs = vec![vec![0.5, 1.25], vec![-2., 3.5]];
    let mut app = interpreted_with_callbacks::<f64>(&exact, &panicked);
    check_interpreter(&mut app, &mut real, &inputs, "real");

    let mut complex = exact
        .clone()
        .map_coeff(&|c| Complex::new(c.re.to_f64(), c.im.to_f64()));
    let inputs = vec![vec![Complex::new(0.5, -1.), Complex::new(1.25, 2.)]];
    let mut app = interpreted_with_callbacks::<Complex<f64>>(&exact, &panicked);
    check_interpreter(&mut app, &mut complex, &inputs, "complex");
    assert!(!panicked.load(Ordering::Relaxed));
}

#[test]
fn panics_of_callbacks_are_caught() {
    let _ = symbol!(
        "symbolica::wasm_jit::fragile",
        eval = EvaluationInfo::new()
            .register(|args: &[f64]| {
                assert!(args[0] < 10., "fragile");
                2. * args[0]
            })
            .register(|args: &[Complex<f64>]| {
                assert!(args[0].re < 10., "fragile");
                args[0] + args[0]
            })
    );
    let exact = parse!("symbolica::wasm_jit::fragile(x) + 1")
        .evaluator(&[parse!("x")])
        .build()
        .unwrap();
    let panicked = Arc::new(AtomicBool::new(false));
    let mut app = interpreted_with_callbacks::<f64>(&exact, &panicked);
    let mut out = [0.];
    app.try_interpret(&[3.], &mut out).unwrap();
    assert_eq!(out, [7.]);
    assert!(!panicked.load(Ordering::Relaxed));
    app.try_interpret(&[30.], &mut out).unwrap();
    assert!(out[0].is_nan());
    assert!(panicked.swap(false, Ordering::Relaxed));

    let mut app = interpreted_with_callbacks::<Complex<f64>>(&exact, &panicked);
    let mut out = [0.; 2];
    app.try_interpret(&[30., 1.], &mut out).unwrap();
    assert!(out[0].is_nan() && out[1].is_nan());
    assert!(panicked.load(Ordering::Relaxed));
}

#[test]
fn user_function_names_are_unique_and_not_operators() {
    assert_eq!(user_function_name(0, "symbolica_erf"), "ext0_symbolica_erf");
    assert_eq!(user_function_name(3, "abs"), "ext3_abs");
    assert_eq!(user_function_name(1, "f_x::y"), "ext1_f_x__y");
    assert_ne!(user_function_name(1, "a:b"), user_function_name(2, "a_b"));
    assert_eq!(user_function_name(0, &"x".repeat(100)).len(), 5 + 48);
}

#[test]
fn only_calls_of_bodies_need_one_arity() {
    let call = |f: Symbol, args: Vec<Slot>| {
        Instruction::Fun(Slot::Out(0), Box::new((f, vec![], args)), true)
    };
    let (callback, body) = (
        symbol!("symbolica::wasm_jit::variadic"),
        symbol!("symbolica::wasm_jit::body"),
    );
    let functions = vec![
        ExternalFunctionContainer::<f64>::new(callback, vec![], vec![]),
        ExternalFunctionContainer::<f64>::with_body(
            body,
            vec![],
            Arc::new(FunctionBody {
                instructions: vec![],
                param_count: 1,
                result_index: 0,
                stack_size: 1,
            }),
        ),
    ];
    let resolver = CallResolver::new(&functions);
    let mut arities = vec![None; 2];
    let mut called = vec![];
    resolver
        .scan(
            &[
                call(callback, vec![]),
                call(callback, vec![Slot::Param(0)]),
                call(body, vec![Slot::Param(0)]),
            ],
            &mut arities,
            &mut called,
        )
        .unwrap();
    assert_eq!(arities, [None, Some(1)]);
    assert_eq!(called, [0, 1]);
    let error = resolver
        .scan(
            &[call(body, vec![Slot::Param(0), Slot::Param(1)])],
            &mut arities,
            &mut called,
        )
        .unwrap_err();
    assert!(error.contains("with 1 and with 2 arguments"), "{error}");
}

#[test]
fn unknown_functions_are_rejected() {
    let instructions = [Instruction::Fun(
        Slot::Out(0),
        Box::new((
            symbol!("symbolica::wasm_jit::unknown"),
            vec![],
            vec![Slot::Param(0)],
        )),
        true,
    )];
    let resolver = CallResolver::<f64>::new(&[]);
    let error = resolver
        .scan(&instructions, &mut [], &mut vec![])
        .unwrap_err();
    assert!(
        error.contains("cannot be compiled to WebAssembly"),
        "{error}"
    );
}

#[test]
fn bodies_become_applets() {
    // `g` is called by the evaluator and by `h`; `k3` has three inputs, and `sq` and `ab`
    // get hoisted constants as extra inputs (`z^2+z` becomes `z*(z+1)`).
    let mut fn_map = FunctionMap::new();
    let never = FunctionRegistrationOptions::new().inlining(InliningPolicy::Never);
    for (name, args, body) in [
        ("g", &["z"][..], "sin(z)*z"),
        ("h", &["a"][..], "symbolica::wasm_jit::g(a)*a"),
        ("k3", &["a", "b", "c"][..], "a^2*b-c"),
        ("sq", &["z"][..], "z^2+z"),
        ("ab", &["a", "b"][..], "a*b+a"),
        ("outer", &["u"][..], "symbolica::wasm_jit::ab(u, u+2)*3 + 5"),
    ] {
        fn_map
            .add_function_with_options(
                symbol!(format!("symbolica::wasm_jit::{name}")),
                args.iter().map(|a| symbol!(*a)).collect(),
                parse!(body),
                never.clone(),
            )
            .unwrap();
    }
    let exact = parse!(
        "symbolica::wasm_jit::h(x) + symbolica::wasm_jit::g(x + y) \
         + symbolica::wasm_jit::k3(x, y, x*y) + symbolica::wasm_jit::sq(x) \
         + symbolica::wasm_jit::sq(y) + symbolica::wasm_jit::ab(x, y) \
         + symbolica::wasm_jit::outer(x*y)"
    )
    .evaluator(&[parse!("x"), parse!("y")])
    .function_map(fn_map)
    .build()
    .unwrap();

    let mut real = exact.clone().map_coeff(&|c| c.re.to_f64());
    let mut complex = exact
        .clone()
        .map_coeff(&|c| Complex::new(c.re.to_f64(), c.im.to_f64()));
    for direct in [false, true] {
        let context = format!("direct: {direct}");
        let settings = settings(direct);
        let module = exact.export_wasm_module::<f64>(settings.clone()).unwrap();
        // `run` and the six applets.
        assert_eq!(function_count(module.wasm()), 7, "{context}");
        check_module(
            &module,
            &mut real,
            &[vec![0.5, 1.25], vec![-1.75, 0.5]],
            &context,
        );

        let module = exact.export_wasm_module::<Complex<f64>>(settings).unwrap();
        assert_eq!(function_count(module.wasm()), 7, "{context}");
        check_module(
            &module,
            &mut complex,
            &[vec![Complex::new(0.5, 0.25), Complex::new(1.25, -2.)]],
            &context,
        );
    }
}

#[test]
fn unreachable_bodies_are_not_compiled() {
    let mut fn_map = FunctionMap::new();
    fn_map
        .add_function_with_options(
            symbol!("symbolica::wasm_jit::unused"),
            vec![symbol!("a"), symbol!("b"), symbol!("c")],
            parse!("a*b*c"),
            FunctionRegistrationOptions::new().inlining(InliningPolicy::Never),
        )
        .unwrap();
    let exact = parse!("x+1")
        .evaluator(&[parse!("x")])
        .function_map(fn_map)
        .build()
        .unwrap();
    let module = exact
        .export_wasm_module::<f64>(JITCompilationSettings::default())
        .unwrap();
    assert_eq!(function_count(module.wasm()), 1);
}

#[test]
fn oversized_functions_are_rejected() {
    let module = |size: usize| {
        let mut code = vec![];
        leb128(1, &mut code);
        leb128(size, &mut code);
        code.resize(code.len() + size, 0);
        let mut module = b"\0asm\x01\0\0\0".to_vec();
        module.push(10);
        leb128(code.len(), &mut module);
        module.extend(code);
        module
    };
    check_function_sizes(&module(WASM_JIT_MAX_FUNCTION_SIZE)).unwrap();
    let error = check_function_sizes(&module(WASM_JIT_MAX_FUNCTION_SIZE + 1)).unwrap_err();
    assert!(error.contains("at most 7654321 bytes"), "{error}");
    check_function_sizes(b"\0asm\x01\0\0\0\x0a\x05").unwrap_err();
    check_function_sizes(b"not a module").unwrap_err();
}

fn leb128(mut value: usize, out: &mut Vec<u8>) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

/// Append the section `id` with `contents` to `module`.
fn section(module: &mut Vec<u8>, id: u8, contents: &[u8]) {
    module.push(id);
    leb128(contents.len(), module);
    module.extend_from_slice(contents);
}

#[test]
fn the_stack_size_of_shared_modules_is_read() {
    let name = |s: &str| [&[s.len() as u8][..], s.as_bytes()].concat();
    // Imports: a function, a global, the table and the memory of the instance.
    let imports = [
        &[4u8][..],
        &name("symjit"),
        &name("sin"),
        &[0, 0],
        &name("env"),
        &name("g"),
        &[3, 0x7f, 0],
        &name("symjit"),
        &name("__indirect_function_table"),
        &[1, 0x70, 0, 0],
        &name("symjit"),
        &name("memory"),
        &[2, 0, 0],
    ]
    .concat();
    // Three globals: an i64, `__stack_pointer` and `__stack_size` = 70000.
    let globals = [
        &[3u8, 0x7e, 1, 0x42, 5, 0x0b][..],
        &[0x7f, 1, 0x41, 0, 0x0b],
        &[0x7f, 0, 0x41, 0xf0, 0xa2, 0x04, 0x0b],
    ]
    .concat();
    // Global 0 is the import, so `__stack_size` is global 3.
    let exports = [
        &[2u8][..],
        &name("__stack_pointer"),
        &[3, 2],
        &name("__stack_size"),
        &[3, 3],
    ]
    .concat();
    let mut module = b"\0asm\x01\0\0\0".to_vec();
    section(&mut module, 2, &imports);
    section(&mut module, 6, &globals);
    section(&mut module, 7, &exports);
    assert_eq!(shared_stack_size(&module).unwrap(), Some(70000));

    // Without the memory import, the module has its own memory.
    let own = [&[1u8][..], &name("symjit"), &name("sin"), &[0, 0]].concat();
    let mut module = b"\0asm\x01\0\0\0".to_vec();
    section(&mut module, 2, &own);
    assert_eq!(shared_stack_size(&module).unwrap(), None);
    assert_eq!(shared_stack_size(b"\0asm\x01\0\0\0").unwrap(), None);

    // A shared module without `__stack_size` is malformed.
    let mut module = b"\0asm\x01\0\0\0".to_vec();
    section(&mut module, 2, &imports);
    section(&mut module, 6, &globals);
    shared_stack_size(&module).unwrap_err();
}

#[test]
fn invalid_settings_are_reported() {
    let exact = parse!("x").evaluator(&[parse!("x")]).build().unwrap();
    exact
        .export_wasm_module::<f64>(JITCompilationSettings::new().with_option("no_such_option", "1"))
        .unwrap_err();
}

fn body_code() -> BodyCode {
    BodyCode {
        instructions: vec![],
        input_count: 1,
        output_count: 1,
    }
}

#[test]
fn recursive_bodies_are_rejected() {
    let bodies = vec![Some(body_code()), Some(body_code())];
    let error = callees_first(&bodies, &[vec![1], vec![0]]).unwrap_err();
    assert!(error.contains("Recursive"), "{error}");
    assert_eq!(callees_first(&bodies, &[vec![1], vec![]]).unwrap(), [1, 0]);
}

#[test]
fn the_host_glue_implements_every_math_import() {
    let glue = include_str!("host.mjs");
    let exact = parse!(
        "exp(x) + log(x) + sin(y) + cos(x*y) + sqrt(x+y) + abs(x-y) + conj(x) + x^y + x^(1/3) \
         + y^(-5/2) + exp(sin(x))^(1/7) + log(y)^x"
    )
    .evaluator(&[parse!("x"), parse!("y")])
    .build()
    .unwrap();
    let mut names = std::collections::BTreeSet::new();
    for direct in [false, true] {
        for level in [0, 3] {
            let settings = settings(direct).optimization_level(level);
            for module in [
                exact.export_wasm_module::<f64>(settings.clone()).unwrap(),
                exact.export_wasm_module::<Complex<f64>>(settings).unwrap(),
            ] {
                names.extend(
                    function_imports(module.wasm())
                        .into_iter()
                        .map(|(_, field)| field),
                );
            }
        }
    }
    assert!(!names.is_empty());
    for name in names {
        assert!(
            glue.contains(&format!(" {name}: ")) || glue.contains(&format!("\n        {name}: ")),
            "host.mjs does not implement the import {name}"
        );
    }
}
