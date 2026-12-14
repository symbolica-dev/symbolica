use super::*;
use crate::parse;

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

/// Calls with swapped arguments must not be merged: `y^x` is not `x^y` (SymJIT 2.29.4 and
/// earlier identified a call by a hash that is symmetric in some cases).
#[test]
fn calls_with_swapped_arguments_are_distinct() {
    use crate::atom::EvaluationInfo;
    use crate::evaluate::{
        FunctionMap, FunctionRegistrationOptions, InliningPolicy, JITCompilationSettings,
    };
    use crate::symbol;

    let _ = symbol!(
        "symjit_swapped::f",
        eval = EvaluationInfo::new().register(|args: &[f64]| args[0] - 3. * args[1])
    );
    let mut fn_map = FunctionMap::new();
    fn_map
        .add_function_with_options(
            symbol!("symjit_swapped::two"),
            vec![symbol!("symjit_swapped::a"), symbol!("symjit_swapped::b")],
            parse!("symjit_swapped::a/symjit_swapped::b + symjit_swapped::b"),
            FunctionRegistrationOptions::new().inlining(InliningPolicy::Never),
        )
        .unwrap();
    let params = [parse!("symjit_swapped::x"), parse!("symjit_swapped::y")];
    let exact = parse!(
        "symjit_swapped::x^symjit_swapped::y + 100*symjit_swapped::y^symjit_swapped::x \
         + symjit_swapped::f(3, symjit_swapped::x) + 7*symjit_swapped::f(symjit_swapped::x, 3) \
         + symjit_swapped::two(symjit_swapped::x, symjit_swapped::y) \
         + 11*symjit_swapped::two(symjit_swapped::y, symjit_swapped::x)"
    )
    .evaluator(&params)
    .function_map(fn_map)
    .build()
    .unwrap();
    let mut interpreter = exact.clone().map_coeff(&|c| c.re.to_f64());
    for direct in [false, true] {
        let jit = exact
            .clone()
            .map_coeff(&|c| c.re.to_f64())
            .jit_compile(JITCompilationSettings::new().direct_translation(direct))
            .unwrap();
        for point in [[1.5, 2.], [3., 0.5], [0.25, 4.]] {
            let (mut got, mut want) = ([0.], [0.]);
            jit.evaluate(&point, &mut got);
            interpreter.evaluate(&point, &mut want);
            assert!(
                (got[0] - want[0]).abs() <= 1e-12 * want[0].abs(),
                "direct={direct} at {point:?}: {} != {}",
                got[0],
                want[0]
            );
        }
    }
}
