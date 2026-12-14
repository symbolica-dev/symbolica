//! JIT compilation of evaluators in the browser (feature `jit`).
//!
//! [jit_evaluate] JIT-compiles an expression to WebAssembly and evaluates it on a batch of
//! points. [jit_smoke] is a smoke test of the wasm-bindgen host, which `tests/jit.mjs` runs
//! in Node: it compares JIT-compiled evaluators with Symbolica's interpreter. The translation
//! itself is tested by Symbolica's unit tests and the JavaScript glue, which this host shares
//! with Pyodide, by `tools/smoke_pyodide_symbolica.mjs`.

use std::sync::atomic::{AtomicBool, Ordering};

use symbolica::{
    atom::{Atom, AtomCore, EvaluationInfo},
    domains::{float::Complex, rational::Rational},
    evaluate::{
        BatchEvaluator, ExpressionEvaluator, FunctionMap, FunctionRegistrationOptions,
        InliningPolicy, JITCompilationSettings,
    },
    symbol,
};
use wasm_bindgen::prelude::*;

/// JIT-compile `expression` in the comma-separated `parameters` and evaluate it at the
/// points in `points` (row-major, one row of parameter values per point).
#[wasm_bindgen]
pub fn jit_evaluate(
    expression: &str,
    parameters: &str,
    points: &[f64],
) -> Result<Vec<f64>, String> {
    let parameters = parameters
        .split(',')
        .map(|p| Atom::parse(p.trim(), "playground", Default::default()))
        .collect::<Result<Vec<_>, _>>()?;
    let mut jit = Atom::parse(expression, "playground", Default::default())?
        .evaluator(&parameters)
        .build()
        .map_err(|e| e.to_string())?
        .jit_compile::<f64>(JITCompilationSettings::default())?;
    if parameters.is_empty() || !points.len().is_multiple_of(parameters.len()) {
        return Err("The number of values is not a multiple of the number of parameters".into());
    }
    let rows = points.len() / parameters.len();
    let mut out = vec![0.; rows * jit.output_len()];
    jit.evaluate_batch(rows, points, &mut out)?;
    Ok(out)
}

type Exact = ExpressionEvaluator<Complex<Rational>>;

const POINTS: [[f64; 2]; 4] = [[0.5, -1.25], [2.0, 3.0], [1.0, 0.0], [3.5, 0.75]];

/// Compare the JIT-compiled evaluator of `$exact` for `$t` with the interpreter on a batch
/// of `$points` and return an error if they differ.
macro_rules! compare {
    ($exact:expr, $t:ty, $points:expr, $from_exact:expr, $parts:expr) => {{
        let exact: &Exact = $exact;
        let points: Vec<$t> = $points;
        let mut interpreter = exact.clone().map_coeff(&$from_exact);
        let mut jit = exact.jit_compile::<$t>(JITCompilationSettings::default())?;
        let (inputs, outputs) = (2, jit.output_len());
        let rows = points.len() / inputs;
        let mut want = vec![<$t>::default(); rows * outputs];
        for (point, want) in points.chunks(inputs).zip(want.chunks_mut(outputs)) {
            interpreter.evaluate(point, want);
        }
        let mut got = vec![<$t>::default(); want.len()];
        jit.evaluate_batch(rows, &points, &mut got)?;
        for (g, w) in got.iter().zip(&want) {
            for (g, w) in $parts(*g).into_iter().zip($parts(*w)) {
                if (g - w).abs() > 1e-12 * w.abs().max(1.) {
                    return Err(format!("{}: JIT {g}, interpreter {w}", stringify!($t)));
                }
            }
        }
    }};
}

/// Compare the real and the complex JIT-compiled evaluators of `exact` with the interpreter.
fn compare(exact: &Exact) -> Result<(), String> {
    compare!(
        exact,
        f64,
        POINTS.concat(),
        |c: &Complex<Rational>| c.re.to_f64(),
        |v: f64| [v]
    );
    compare!(
        exact,
        Complex<f64>,
        POINTS
            .iter()
            .flat_map(|[x, y]| [Complex::new(*x, 0.25), Complex::new(*y, -x)])
            .collect(),
        |c: &Complex<Rational>| Complex::new(c.re.to_f64(), c.im.to_f64()),
        |v: Complex<f64>| [v.re, v.im]
    );
    Ok(())
}

fn evaluator(expression: &str, functions: FunctionMap) -> Result<Exact, String> {
    let params = [
        Atom::parse("x", "jit_smoke", Default::default())?,
        Atom::parse("y", "jit_smoke", Default::default())?,
    ];
    Atom::parse(expression, "jit_smoke", Default::default())?
        .evaluator(&params)
        .function_map(functions)
        .build()
        .map_err(|e| e.to_string())
}

/// Register the callbacks `jit_smoke::f1` and `jit_smoke::f3`.
fn register_callbacks() {
    static REGISTER: std::sync::Once = std::sync::Once::new();
    REGISTER.call_once(|| {
        let _ = symbol!(
            "jit_smoke::f1",
            eval = EvaluationInfo::new()
                .register(|a: &[f64]| a[0] + 1.)
                .register(|a: &[Complex<f64>]| a[0] + Complex::new(1., 0.5))
        );
        let _ = symbol!(
            "jit_smoke::f3",
            eval = EvaluationInfo::new()
                .register(|a: &[f64]| a[0] * a[1] - a[2])
                .register(|a: &[Complex<f64>]| a[0] * a[1] - a[2])
        );
    });
}

/// Whether the next call of `jit_smoke::grow` grows the memory.
static GROW: AtomicBool = AtomicBool::new(false);

/// A callback grows the memory during a batch, which detaches the views of the glue.
fn memory_growth() -> Result<(), String> {
    let _ = symbol!(
        "jit_smoke::grow",
        eval = EvaluationInfo::new().register(|a: &[f64]| {
            if GROW.swap(false, Ordering::SeqCst) {
                // Allocate until the memory grows: the allocator may still have free memory.
                let pages = core::arch::wasm32::memory_size(0);
                let mut grown = vec![];
                while core::arch::wasm32::memory_size(0) == pages && grown.len() < 512 {
                    grown.push(vec![1u8; 4 << 20]);
                }
            }
            2. * a[0]
        })
    );
    let exact = evaluator("jit_smoke::grow(x) + y", FunctionMap::new())?;
    let mut jit = exact.jit_compile::<f64>(JITCompilationSettings::default())?;
    let mut out = [0.; POINTS.len()];
    let pages = core::arch::wasm32::memory_size(0);
    GROW.store(true, Ordering::SeqCst);
    jit.evaluate_batch(POINTS.len(), &POINTS.concat(), &mut out)?;
    if core::arch::wasm32::memory_size(0) == pages {
        return Err("the memory did not grow".into());
    }
    match POINTS.iter().zip(out).all(|([x, y], o)| o == 2. * x + y) {
        true => Ok(()),
        false => Err(format!("got {out:?}")),
    }
}

/// Non-inlined functions, which become applets of the module. `viaf` calls a callback.
fn functions() -> Result<FunctionMap, String> {
    let mut functions = FunctionMap::new();
    for (name, args, body) in [
        ("g", &["z"][..], "sin(z)*z"),
        ("k3", &["a", "b", "c"], "a^2*b - c + jit_smoke::g(c)"),
        (
            "viaf",
            &["a", "b"],
            "jit_smoke::f3(a, b, 2)*jit_smoke::f1(a) + b",
        ),
    ] {
        functions
            .add_function_with_options(
                symbol!(&format!("jit_smoke::{name}")),
                args.iter()
                    .map(|a| symbol!(&format!("jit_smoke::{a}")))
                    .collect(),
                Atom::parse(body, "jit_smoke", Default::default())?,
                FunctionRegistrationOptions::new().inlining(InliningPolicy::Never),
            )
            .map_err(|e| e.to_string())?;
    }
    Ok(functions)
}

fn is_shared(exact: &Exact) -> Result<bool, String> {
    Ok(exact
        .export_wasm_module::<f64>(JITCompilationSettings::default())?
        .is_shared())
}

type Check = fn() -> Result<(), String>;

const CHECKS: &[(&str, Check)] = &[
    ("math imports", || {
        compare(&evaluator(
            "sin(x)*exp(y) + log(x^2+1) + sqrt(abs(y)+1) + cos(x*y)^2 + (x^2+1)^y + if(x-1, 1/x, y)",
            FunctionMap::new(),
        )?)
    }),
    ("callbacks", || {
        register_callbacks();
        compare(&evaluator(
            "jit_smoke::f1(x)*jit_smoke::f3(x, y, x*y) + exp(jit_smoke::f1(y))",
            FunctionMap::new(),
        )?)
    }),
    ("applets", || {
        let exact = evaluator("jit_smoke::k3(x, y, x*y) + jit_smoke::g(y)", functions()?)?;
        if is_shared(&exact)? {
            return Err("a module without callbacks is shared".into());
        }
        compare(&exact)
    }),
    ("applets with callbacks", || {
        register_callbacks();
        let exact = evaluator(
            "jit_smoke::viaf(x, y) + 3*jit_smoke::viaf(y, x*y) + jit_smoke::k3(x, y, 1)",
            functions()?,
        )?;
        if !is_shared(&exact)? {
            return Err("a module calling callbacks is not shared".into());
        }
        compare(&exact)
    }),
    ("memory growth", memory_growth),
    ("clone and drop", || {
        // Released handles are reused; clones share the module.
        let exact = evaluator("x*y + sin(x)", FunctionMap::new())?;
        let first = exact.jit_compile::<f64>(JITCompilationSettings::default())?;
        let mut out = [0.];
        for _ in 0..20 {
            let other = exact.jit_compile::<f64>(JITCompilationSettings::default())?;
            let clone = other.clone();
            drop(other);
            clone.try_evaluate(&[2., 3.], &mut out)?;
        }
        let clone = first.clone();
        drop(first);
        clone.try_evaluate(&[2., 3.], &mut out)?;
        match out[0] == 6. + 2f64.sin() {
            true => Ok(()),
            false => Err(format!("got {}", out[0])),
        }
    }),
];

/// Run the smoke test of the wasm-bindgen host: one line per check, `ok <name>` or
/// `FAIL <name>: <error>`.
#[wasm_bindgen]
pub fn jit_smoke() -> String {
    CHECKS
        .iter()
        .map(|(name, check)| match check() {
            Ok(()) => format!("ok   {name}\n"),
            Err(e) => format!("FAIL {name}: {e}\n"),
        })
        .collect()
}
