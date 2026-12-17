#![cfg(feature = "python_export")]

use symbolica::{api::python::PythonExpressionEvaluator, atom::AtomCore, parse};

#[test]
fn construct_python_evaluator_from_rust() {
    let eval = parse!("x + 1/3").evaluator(&[parse!("x")]).build().unwrap();
    let constants = eval.get_constants().to_vec();
    let evaluator = PythonExpressionEvaluator::new(eval, false);

    assert_eq!(evaluator.rational_constants, constants);
    assert!(!evaluator.jit_compile);
}
