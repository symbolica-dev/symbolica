use super::*;
use crate::parse;

fn generic_cpp_compile_options() -> CompileOptions {
    CompileOptions::default()
        .compiler(std::env::var("SYMBOLICA_TEST_CXX").unwrap_or_else(|_| "g++".into()))
        .fast_math(false)
        .unsafe_math(false)
        .arg("-std=c++17")
}

fn check_restrict_macro_scope<F: CompiledNumber>(source: &mut String, function_name: &str) {
    // Concatenating generated functions must not leave helper macros visible to
    // later exports or to the caller's source, even with include_header(false).
    let macro_name = format!("{}_RESTRICT", F::construct_function_name(function_name));
    *source += &format!(
        "\n#ifdef {macro_name}\n#error Exported restrict macro escaped its scope\n#endif\n"
    );
}

#[test]
fn generic_cpp_nonoverlapping_real_buffers() {
    let base = std::env::temp_dir().join(format!("symbolica_generic_real_{}", std::process::id()));
    let source = base.with_extension("cpp");
    let library = base.with_extension("so");
    let expressions = [
        parse!("(x+y)*(x-y)+x*y"),
        parse!("x*y+x+y"),
        parse!("x"),
        parse!("y"),
    ];
    let evaluator = Atom::evaluator_multiple(&expressions, &[parse!("x"), parse!("y")])
        .build()
        .unwrap()
        .map_coeff(&|c| c.re.to_f64());
    let code = evaluator
        .export_cpp::<f64>(
            &source,
            "generic_real",
            ExportSettings::new().inline_asm(InlineASM::None),
        )
        .unwrap();
    let mut text = std::fs::read_to_string(&source).unwrap();
    check_restrict_macro_scope::<f64>(&mut text, "generic_real");
    text += &evaluator
        .export_cpp_str::<f64>(
            "generic_real_headerless",
            ExportSettings::new()
                .inline_asm(InlineASM::None)
                .include_header(false),
        )
        .unwrap();
    check_restrict_macro_scope::<f64>(&mut text, "generic_real_headerless");
    std::fs::write(&source, text).unwrap();
    code.compile(&library, generic_cpp_compile_options())
        .unwrap();

    let mut loaded = CompiledRealEvaluator::load(&library, "generic_real").unwrap();
    let mut headerless = loaded.load_new_function("generic_real_headerless").unwrap();
    for args in [[1.25, -0.75], [-2.5, 3.0], [0.125, 1.875]] {
        let [x, y] = args;
        let expected = [(x + y) * (x - y) + x * y, x * y + x + y, x, y];
        for compiled in [&mut loaded, &mut headerless] {
            let mut output = [f64::NAN; 4];
            compiled.evaluate(&args, &mut output);
            for (actual, expected) in output.into_iter().zip(expected) {
                assert!((actual - expected).abs() < 1e-12);
            }
        }
    }
    std::fs::remove_file(source).unwrap();
    std::fs::remove_file(library).unwrap();
}

#[test]
fn generic_cpp_nonoverlapping_complex_buffers() {
    let base =
        std::env::temp_dir().join(format!("symbolica_generic_complex_{}", std::process::id()));
    let source = base.with_extension("cpp");
    let library = base.with_extension("so");
    let expressions = [
        parse!("(x+y)*(x-y)+x*y"),
        parse!("x*y+x+y"),
        parse!("x+y/3"),
        parse!("x"),
        parse!("y"),
    ];
    let evaluator = Atom::evaluator_multiple(&expressions, &[parse!("x"), parse!("y")])
        .build()
        .unwrap()
        .map_coeff(&|c| Complex::new(c.re.to_f64(), c.im.to_f64()));
    let code = evaluator
        .export_cpp::<Complex<f64>>(
            &source,
            "generic_complex",
            ExportSettings::new().inline_asm(InlineASM::None),
        )
        .unwrap();
    let mut text = std::fs::read_to_string(&source).unwrap();
    check_restrict_macro_scope::<Complex<f64>>(&mut text, "generic_complex");
    text += &evaluator
        .export_cpp_str::<Complex<f64>>(
            "generic_complex_headerless",
            ExportSettings::new()
                .inline_asm(InlineASM::None)
                .include_header(false),
        )
        .unwrap();
    check_restrict_macro_scope::<Complex<f64>>(&mut text, "generic_complex_headerless");
    std::fs::write(&source, text).unwrap();
    code.compile(&library, generic_cpp_compile_options())
        .unwrap();

    let mut loaded = CompiledComplexEvaluator::load(&library, "generic_complex").unwrap();
    let mut headerless = loaded
        .load_new_function("generic_complex_headerless")
        .unwrap();
    for args in [
        [Complex::new(1.25, 0.5), Complex::new(-0.75, 2.0)],
        [Complex::new(-2.5, 1.0), Complex::new(3.0, -0.125)],
    ] {
        let mut expected = [Complex::new(0., 0.); 5];
        evaluator.clone().evaluate(&args, &mut expected);
        for compiled in [&mut loaded, &mut headerless] {
            let mut output = [Complex::new(f64::NAN, f64::NAN); 5];
            compiled.evaluate(&args, &mut output);
            for (actual, expected) in output.into_iter().zip(expected) {
                assert!((actual.re - expected.re).abs() < 1e-12);
                assert!((actual.im - expected.im).abs() < 1e-12);
            }
        }
    }
    std::fs::remove_file(source).unwrap();
    std::fs::remove_file(library).unwrap();
}

#[test]
fn compiled_dimensions_survive_reload_and_function_switch() {
    let base = std::env::temp_dir().join(format!("symbolica_dimensions_{}", std::process::id()));
    let source = base.with_extension("cpp");
    let library = base.with_extension("so");
    let evaluator = parse!("x + y")
        .evaluator(&[parse!("x"), parse!("y")])
        .build()
        .unwrap()
        .map_coeff(&|c| c.re.to_f64());
    let code = evaluator
        .export_cpp::<f64>(&source, "sum", ExportSettings::default())
        .unwrap();
    let constant = parse!("7")
        .evaluator::<Atom>(&[])
        .build()
        .unwrap()
        .map_coeff(&|c| c.re.to_f64());
    let mut text = std::fs::read_to_string(&source).unwrap();
    text += &constant
        .export_cpp_str::<f64>("constant", ExportSettings::new().include_header(false))
        .unwrap();
    std::fs::write(&source, text).unwrap();
    code.compile(&library, CompileOptions::default()).unwrap();

    let mut loaded = CompiledRealEvaluator::load(&library, "sum").unwrap();
    assert_eq!((loaded.get_input_len(), loaded.get_output_len()), (2, 1));
    let mut output = [0.; 2];
    loaded
        .evaluate_batch(2, &[1., 2., 3., 4.], &mut output)
        .unwrap();
    assert_eq!(output, [3., 7.]);
    // Divisible batch lengths can still disagree with the compiled signature.
    assert!(loaded.evaluate_batch(2, &[1., 2.], &mut output).is_err());
    assert!(loaded.evaluate_batch(1, &[1., 2.], &mut []).is_err());
    assert!(loaded.evaluate_batch(usize::MAX, &[], &mut []).is_err());
    loaded.evaluate_batch(0, &[], &mut []).unwrap();
    for (input, output_len) in [(&[1.][..], 1), (&[1., 2.][..], 0)] {
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                loaded.evaluate(input, &mut output[..output_len]);
            }))
            .is_err()
        );
    }

    let mut constant = loaded.load_new_function("constant").unwrap().clone();
    assert_eq!(
        (constant.get_input_len(), constant.get_output_len()),
        (0, 1)
    );
    constant.evaluate_batch(2, &[], &mut output).unwrap();
    assert_eq!(output, [7., 7.]);
    std::fs::remove_file(source).unwrap();
    std::fs::remove_file(library).unwrap();
}

#[test]
fn compiled_evaluator_is_shared_between_threads_with_scratches() {
    let base = std::env::temp_dir().join(format!("symbolica_shared_real_{}", std::process::id()));
    let source = base.with_extension("cpp");
    let library = base.with_extension("so");
    let evaluator = Atom::evaluator_multiple(
        &[parse!("x^3*y + sin(x) + 1/3"), parse!("(x+y)^4")],
        &[parse!("x"), parse!("y")],
    )
    .build()
    .unwrap();
    let real = evaluator.clone().map_coeff(&|c| c.re.to_f64());
    real.export_cpp::<f64>(&source, "shared_real", ExportSettings::new())
        .unwrap()
        .compile(&library, generic_cpp_compile_options())
        .unwrap();
    let complex = evaluator.map_coeff(&|c| Complex::new(c.re.to_f64(), c.im.to_f64()));
    let complex_source = base.with_file_name(format!(
        "{}_complex.cpp",
        base.file_name().unwrap().to_string_lossy()
    ));
    let complex_library = complex_source.with_extension("so");
    complex
        .export_cpp::<Complex<f64>>(&complex_source, "shared_complex", ExportSettings::new())
        .unwrap()
        .compile(&complex_library, generic_cpp_compile_options())
        .unwrap();

    let compiled = CompiledRealEvaluator::load(&library, "shared_real").unwrap();
    let compiled_complex =
        CompiledComplexEvaluator::load(&complex_library, "shared_complex").unwrap();
    let expected = |x: f64, y: f64| [x.powi(3) * y + x.sin() + 1. / 3., (x + y).powi(4)];
    std::thread::scope(|s| {
        for thread in 0..8 {
            let (compiled, compiled_complex) = (&compiled, &compiled_complex);
            s.spawn(move || {
                // An empty scratch is sized on first use.
                let mut scratch = if thread % 2 == 0 {
                    compiled.new_scratch()
                } else {
                    CompiledEvaluatorScratch::new()
                };
                let mut complex_scratch = compiled_complex.new_scratch();
                for i in 0..500 {
                    let (x, y) = (thread as f64 * 0.1 - 0.4, i as f64 * 0.002);
                    let mut out = [0.; 2];
                    compiled.evaluate_with(&mut scratch, &[x, y], &mut out);
                    let mut complex_out = [Complex::new(0., 0.); 2];
                    compiled_complex.evaluate_with(
                        &mut complex_scratch,
                        &[Complex::new(x, 0.), Complex::new(y, 0.)],
                        &mut complex_out,
                    );
                    for ((actual, complex), expected) in
                        out.into_iter().zip(complex_out).zip(expected(x, y))
                    {
                        assert!((actual - expected).abs() < 1e-12);
                        assert!((complex.re - expected).abs() < 1e-12);
                        assert_eq!(complex.im, 0.);
                    }
                }
            });
        }
    });

    for file in [source, library, complex_source, complex_library] {
        std::fs::remove_file(file).unwrap();
    }
}

#[test]
fn symjit_sub_evaluators_share_single_flat_defuns_table() {
    use crate::domains::float::Complex;
    use crate::evaluate::{
        FunctionMap, FunctionRegistrationOptions, InliningPolicy, JITCompilationSettings,
    };
    use crate::symbol;

    let x_sym = symbol!("symjit_flat_defuns::x");
    let x = Atom::var(x_sym);
    let mut fn_map = FunctionMap::new();
    let opts = FunctionRegistrationOptions::new().inlining(InliningPolicy::Never);
    fn_map
        .add_function_with_options(
            symbol!("symjit_flat_defuns::f0"),
            vec![x_sym],
            parse!("symjit_flat_defuns::x + 1"),
            opts.clone(),
        )
        .unwrap();
    for i in 1..30usize {
        let name = symbol!(format!("symjit_flat_defuns::f{i}"));
        let body = parse!(format!(
            "symjit_flat_defuns::f{}(symjit_flat_defuns::x) + 1",
            i - 1
        ));
        fn_map
            .add_function_with_options(name, vec![x_sym], body, opts.clone())
            .unwrap();
    }
    let root = parse!("symjit_flat_defuns::f29(symjit_flat_defuns::x)");
    let evaluator = root
        .evaluator(&[x])
        .function_map(fn_map)
        .build()
        .unwrap()
        .map_coeff(&|c| Complex::new(c.re.to_f64(), c.im.to_f64()));

    let compiled = evaluator
        .jit_compile(
            JITCompilationSettings::new()
                .direct_translation(false)
                .optimization_level(2),
        )
        .unwrap();

    let defuns = compiled
        .code
        .config
        .df
        .as_ref()
        .expect("root applet owns the flat defuns table");
    assert_eq!(defuns.funcs.len(), 30);
    assert_eq!(std::sync::Arc::strong_count(defuns), 1);

    let cloned = compiled.clone();
    drop(compiled);
    let mut out = [Complex::new(0.0_f64, 0.0_f64)];
    cloned.evaluate(&[Complex::new(3.5_f64, -1.25_f64)], &mut out);
    assert!((out[0].re - 33.5_f64).abs() < 1e-12);
    assert!((out[0].im + 1.25_f64).abs() < 1e-12);
}
