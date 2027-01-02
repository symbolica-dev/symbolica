//! Tests of the bytecode evaluator against the scalar [`ExpressionEvaluator`]
//! and against multi-precision references.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use super::program::{CallSite, Op};
use super::*;
use crate::{
    atom::{Atom, AtomCore, EvaluationInfo},
    domains::float::{Complex, DoubleFloat, Float, RealScalar},
    evaluate::{
        ComplexEvaluatorSettings, ComplexPhase, EvaluationDomain, FunctionRegistrationOptions,
        InliningPolicy,
        instruction::{Instr, Label},
    },
    parse, symbol,
};

type C = Complex<DoubleFloat>;

const BATCH_SIZES: [usize; 10] = [0, 1, 3, 4, 5, 7, 8, 9, 16, 17];

fn kernels() -> Vec<BytecodeKernel> {
    [
        BytecodeKernel::Portable,
        BytecodeKernel::Avx2,
        BytecodeKernel::Avx2x2,
    ]
    .into_iter()
    .filter(|k| k.is_available())
    .collect()
}

/// A deterministic SplitMix64 generator.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 * f64::EPSILON / 2.
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// A double-double with a random low word, uniform in `[a, b)`.
    fn dd(&mut self, a: f64, b: f64) -> DoubleFloat {
        let hi = a + (b - a) * self.unit();
        let lo = hi * f64::EPSILON * (self.unit() - 0.5);
        DoubleFloat::from_compensated_sum(hi, lo)
    }

    fn c(&mut self, a: f64, b: f64) -> C {
        Complex::new(self.dd(a, b), self.dd(a, b))
    }
}

fn dd(x: f64) -> DoubleFloat {
    DoubleFloat::from(x)
}

fn c(re: f64, im: f64) -> C {
    Complex::new(dd(re), dd(im))
}

fn params(names: &[&str]) -> Vec<Atom> {
    names.iter().map(|p| parse!(*p)).collect()
}

fn real_ev(expr: &str, names: &[&str]) -> ExpressionEvaluator<DoubleFloat> {
    real_evs(&[expr], names)
}

fn real_evs(exprs: &[&str], names: &[&str]) -> ExpressionEvaluator<DoubleFloat> {
    let exprs: Vec<Atom> = exprs.iter().map(|e| parse!(*e)).collect();
    Atom::evaluator_multiple(&exprs, &params(names))
        .build()
        .unwrap()
        .map_coeff(&|c| DoubleFloat::from(&c.re))
}

fn complex_evs(exprs: &[&str], names: &[&str]) -> ExpressionEvaluator<C> {
    let exprs: Vec<Atom> = exprs.iter().map(|e| parse!(*e)).collect();
    Atom::evaluator_multiple(&exprs, &params(names))
        .build()
        .unwrap()
        .map_coeff(&|c| Complex::new(DoubleFloat::from(&c.re), DoubleFloat::from(&c.im)))
}

/// The components of a value, with all NaNs identified.
fn bits<T: Domain>(x: &T) -> [[u64; 2]; 2] {
    x.to_parts().map(|p| {
        p.map(|v| {
            if v.is_nan() {
                f64::NAN.to_bits()
            } else {
                v.to_bits()
            }
        })
    })
}

/// Equal component values; NaNs are equal and the sign of zero is ignored.
fn same_value<T: Domain>(a: &T, b: &T) -> bool {
    let (a, b) = (a.to_parts(), b.to_parts());
    a.iter().zip(&b).all(|(x, y)| {
        x.iter()
            .zip(y)
            .all(|(u, v)| u == v || (u.is_nan() && v.is_nan()))
    })
}

/// Bitwise equal components; NaNs are equal.
fn same_bits<T: Domain>(a: &T, b: &T) -> bool {
    bits(a) == bits(b)
}

/// Components whose high words are both zero have the same sign.
fn same_zero_signs<T: Domain>(a: &T, b: &T) -> bool {
    a.to_parts().iter().zip(&b.to_parts()).all(|(x, y)| {
        x[0] != 0. || y[0] != 0. || x[0].is_sign_negative() == y[0].is_sign_negative()
    })
}

/// [`close`] with the signs of zeros of [`same_zero_signs`].
fn close_signed<T: Domain>(tol: f64) -> impl Fn(&T, &T) -> bool {
    move |a, b| close(a, b, tol) && same_zero_signs(a, b)
}

/// Equal to `tol` relative to the magnitude of `b` (at least one).
fn close<T: Domain>(a: &T, b: &T, tol: f64) -> bool {
    let (a, b) = (a.to_parts(), b.to_parts());
    let scale = b
        .iter()
        .map(|p| p[0].abs())
        .fold(1f64, |m, v| if v.is_finite() { m.max(v) } else { m });
    a.iter().zip(&b).all(|(x, y)| {
        if x[0].is_nan() || y[0].is_nan() || x[0].is_infinite() || y[0].is_infinite() {
            return x[0].is_nan() && y[0].is_nan() || x[0] == y[0];
        }
        let d = DoubleFloat::from_compensated_sum(x[0], x[1])
            - DoubleFloat::from_compensated_sum(y[0], y[1]);
        d.into_inner().hi().abs() <= tol * scale
    })
}

/// Evaluate every batch size with every kernel and compare every point with
/// the scalar evaluator. The kernels must agree bitwise.
fn check<T>(ev: &ExpressionEvaluator<T>, points: &[Vec<T>], cmp: impl Fn(&T, &T) -> bool)
where
    T: BytecodeDomain
        + EvaluationDomain
        + crate::domains::float::ElementaryFunctions
        + std::fmt::Debug,
{
    check_with(ev, &BytecodeOptions::default(), points, cmp)
}

/// [`check`] for a bytecode evaluator lowered with `options`.
fn check_with<T>(
    ev: &ExpressionEvaluator<T>,
    options: &BytecodeOptions,
    points: &[Vec<T>],
    cmp: impl Fn(&T, &T) -> bool,
) where
    T: BytecodeDomain
        + EvaluationDomain
        + crate::domains::float::ElementaryFunctions
        + std::fmt::Debug,
{
    let n_params = ev.get_input_len();
    let n_out = ev.get_output_len();
    // A fresh scratch for every point, whose slots are zero before they are
    // written, as in the bytecode, see the section on unwritten slots of
    // `lower`. A reused scratch keeps the values of earlier points.
    let reference: Vec<Vec<T>> = points
        .iter()
        .map(|p| {
            assert_eq!(p.len(), n_params);
            let mut out = vec![T::from_parts([0., 0.], [0., 0.]); n_out];
            ev.evaluate_with(&mut ev.new_scratch(), p, &mut out);
            out
        })
        .collect();

    let mut bytecode = BytecodeEvaluator::with_options(ev, options).unwrap();
    assert_eq!(bytecode.get_input_len(), n_params);
    assert_eq!(bytecode.get_output_len(), n_out);
    let mut first: Option<Vec<[[u64; 2]; 2]>> = None;
    for kernel in kernels() {
        bytecode.set_kernel(kernel).unwrap();
        let mut scratch = bytecode.new_scratch();
        for batch in BATCH_SIZES.into_iter().chain([points.len()]) {
            let flat: Vec<T> = (0..batch)
                .flat_map(|b| points[b % points.len()].iter().cloned())
                .collect();
            let mut out = vec![T::from_parts([7., 0.], [7., 0.]); batch * n_out];
            bytecode
                .evaluate_batch_with(&mut scratch, batch, &flat, &mut out)
                .unwrap();
            for b in 0..batch {
                for o in 0..n_out {
                    let (got, want) = (&out[b * n_out + o], &reference[b % points.len()][o]);
                    assert!(
                        cmp(got, want),
                        "kernel {kernel:?}, batch {batch}, point {b}, output {o}: got {got:?}, want {want:?}, params {:?}",
                        points[b % points.len()]
                    );
                }
            }
            if batch == points.len() {
                let b: Vec<_> = out.iter().map(bits).collect();
                match &first {
                    None => first = Some(b),
                    Some(f) => assert_eq!(f, &b, "kernel {kernel:?} differs from the first kernel"),
                }
            }
        }
    }
}

fn real_points(rng: &mut Rng, n_params: usize, n: usize, a: f64, b: f64) -> Vec<Vec<DoubleFloat>> {
    (0..n)
        .map(|_| (0..n_params).map(|_| rng.dd(a, b)).collect())
        .collect()
}

fn complex_points(rng: &mut Rng, n_params: usize, n: usize, a: f64, b: f64) -> Vec<Vec<C>> {
    (0..n)
        .map(|_| (0..n_params).map(|_| rng.c(a, b)).collect())
        .collect()
}

/// Remove the imaginary parts of the parameters in `real`.
fn make_real(points: &mut [Vec<C>], real: &[usize]) {
    for p in points {
        for &i in real {
            p[i].im = dd(0.);
        }
    }
}

#[test]
fn real_arithmetic_is_bitwise_exact() {
    let ev = real_evs(
        &[
            "x*y + 3*x^2 - y/7 + 1/3 + z*x*y*w",
            "(x+y)^5 - x^-3 + (x*y*z)^17 + 2/7*w^-1",
            "x^100 + y^-25 + (x - 2*y + 3*z - 4*w)^2 * (x + y)",
            "1/(x + y*z) + 5",
            "x",
            "-y",
            "3/11",
        ],
        &["x", "y", "z", "w"],
    );
    let mut rng = Rng(1);
    let points = real_points(&mut rng, 4, 23, -2., 2.);
    check(&ev, &points, same_bits);
    let points = real_points(&mut rng, 4, 19, 0.5, 1.5);
    check(&ev, &points, same_bits);
}

#[test]
fn real_transcendental_functions_are_exact() {
    let ev = real_evs(
        &[
            "exp(x) + log(y) * sin(z) - cos(x*y)",
            "sqrt(y) + sqrt(x) + abs(x) * abs(z)",
            "x^y + y^(1/3)",
            "log(x)",
        ],
        &["x", "y", "z"],
    );
    let mut rng = Rng(2);
    // `x` changes sign, so that `sqrt(x)`, `log(x)` and `x^y` produce NaN.
    let points = real_points(&mut rng, 3, 21, -1., 3.)
        .into_iter()
        .map(|mut p| {
            p[1] = rng.dd(0.1, 4.);
            p
        })
        .collect::<Vec<_>>();
    check(&ev, &points, same_bits);
}

#[test]
fn real_edge_cases() {
    let ev = real_evs(
        &[
            "1/x",
            "sqrt(x)",
            "x^2 * y",
            "x^-2",
            "x^0 + 1",
            "x^3",
            "y * x^1000",
            "abs(x)",
        ],
        &["x", "y"],
    );
    let values = [
        0.,
        -0.,
        1.,
        -1.,
        -4.,
        1e300,
        -1e300,
        1e-300,
        5e-324,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::MAX,
        f64::MIN_POSITIVE,
    ];
    let points: Vec<_> = values
        .iter()
        .flat_map(|&x| values.iter().map(move |&y| vec![dd(x), dd(y)]))
        .collect();
    check(&ev, &points, same_bits);
}

#[test]
fn complex_matches_scalar() {
    let ev = complex_evs(
        &[
            "x*y + 3*𝑖*x^2 - y/7 + (1+2𝑖)/3 + z*x*y",
            "(x+𝑖*y)^5 - x^-3 + (x*y*z)^7 + 𝑖/z",
            "exp(x) + log(y) - sin(𝑖*z) * cos(x) + sqrt(x*y) + abs(z) + x^y",
            "conj(x) * y",
            "1/(x - 𝑖*y)",
            "𝑖",
            "-x",
        ],
        &["x", "y", "z"],
    );
    let mut rng = Rng(3);
    let points = complex_points(&mut rng, 3, 21, -2., 2.);
    check(&ev, &points, close_signed(1e-30));
}

#[test]
fn complex_with_real_params() {
    let exprs = [
        "x*y + 3*𝑖*x^2 - y/7 + (1+2𝑖)/3 + z*x*y",
        "(x+𝑖*y)^5 - x^-3 + (x*y*z)^7 + 𝑖/z + (𝑖*x)^3 + (𝑖*y)^-2",
        "exp(x) + log(y) - sin(𝑖*z) * cos(x) + sqrt(y) + abs(z) + abs(x) + y^x",
        "conj(z) * y + abs(𝑖*x)",
        "1/(x - 𝑖*y) + 1/x",
        "x*y*z*𝑖*𝑖*𝑖",
    ];
    let settings = [
        ComplexEvaluatorSettings::default(),
        ComplexEvaluatorSettings::default()
            .sqrt_real()
            .log_real()
            .powf_real(),
    ];
    for real in [&[0usize, 1][..], &[0, 1, 2], &[1]] {
        for s in &settings {
            let mut ev = complex_evs(&exprs, &["x", "y", "z"]);
            ev.set_real_params(real, s.clone()).unwrap();
            let mut rng = Rng(4);
            // Positive real parameters keep the promised real results real.
            let mut points = complex_points(&mut rng, 3, 21, 0.25, 2.);
            make_real(&mut points, real);
            check(&ev, &points, close_signed(1e-30));

            // Parameters declared real in the options take one slot.
            let options = BytecodeOptions::default().with_real_params(real.iter().copied());
            check_with(&ev, &options, &points, close_signed(1e-30));
            let bytecode = BytecodeEvaluator::with_options(&ev, &options).unwrap();
            assert_eq!(bytecode.statistics().parameter_slots, 6 - real.len());
            // Without the options, the imaginary slots of the real parameters
            // are only removed if no instruction reads them.
            let bytecode = BytecodeEvaluator::new(&ev).unwrap();
            let slots = bytecode.statistics().parameter_slots;
            assert!((6 - real.len()..=6).contains(&slots), "{slots}");
        }
    }
}

#[test]
fn real_params_avoid_complex_arithmetic() {
    let mut ev = complex_evs(&["x*y + x^3*z + 2*x"], &["x", "y", "z"]);
    ev.set_real_params(&[0, 1, 2], ComplexEvaluatorSettings::default())
        .unwrap();
    let options = BytecodeOptions::default().with_real_params([0, 1, 2]);
    for bytecode in [
        BytecodeEvaluator::new(&ev).unwrap(),
        BytecodeEvaluator::with_options(&ev, &options).unwrap(),
    ] {
        assert!(
            !bytecode
                .program
                .ops
                .iter()
                .any(|op| matches!(op, Op::CMul { .. } | Op::CPow { .. } | Op::CInv { .. })),
            "{:?}",
            bytecode.program.ops
        );
    }
    let mut rng = Rng(5);
    let mut points = complex_points(&mut rng, 3, 13, -2., 2.);
    make_real(&mut points, &[0, 1, 2]);
    // A real evaluator applies exactly the same operations.
    let cmp = |a: &C, b: &C| same_value(a, b) && same_zero_signs(a, b);
    check(&ev, &points, cmp);
    check_with(&ev, &options, &points, cmp);
}

#[test]
fn integer_powers() {
    let exprs = [
        "x^2", "x^3", "x^4", "x^7", "x^8", "x^31", "x^64", "x^255", "x^-1", "x^-2", "x^-7", "x^-64",
    ];
    let ev = real_evs(&exprs, &["x"]);
    let mut rng = Rng(6);
    check(&ev, &real_points(&mut rng, 1, 17, -1.5, 1.5), same_bits);

    let ev = complex_evs(&exprs, &["x"]);
    check(
        &ev,
        &complex_points(&mut rng, 1, 17, -1.2, 1.2),
        close_signed(1e-29),
    );

    // Purely imaginary and real bases in a complex evaluator.
    let exprs = [
        "(𝑖*x)^2",
        "(𝑖*x)^3",
        "(𝑖*x)^-3",
        "(𝑖*x)^-6",
        "(2*x)^5",
        "(3*x)^-5",
    ];
    let mut ev = complex_evs(&exprs, &["x"]);
    ev.set_real_params(&[0], ComplexEvaluatorSettings::default())
        .unwrap();
    let mut points = complex_points(&mut rng, 1, 17, -1.5, 1.5);
    make_real(&mut points, &[0]);
    check(&ev, &points, close_signed(1e-29));
    let options = BytecodeOptions::default().with_real_params([0]);
    check_with(&ev, &options, &points, close_signed(1e-29));
}

fn branch_exprs() -> [&'static str; 4] {
    [
        "if(c, 1/x, sqrt(x+2)) + x",
        "if(c, x*y + 3, if(d, x^5 - y, exp(y))) * y",
        "(if(c,1/x,sqrt(x+2))+x)*(if(c,1/x,sqrt(x+2))+y) + if(d, 2, x)",
        "if(c*d, x, y) + if(c + d, 1/y, 0)",
    ]
}

fn branch_points(
    rng: &mut Rng,
    n: usize,
    pattern: impl Fn(usize) -> (f64, f64),
) -> Vec<Vec<DoubleFloat>> {
    (0..n)
        .map(|i| {
            let (c, d) = pattern(i);
            vec![dd(c), dd(d), rng.dd(0.5, 2.), rng.dd(-2., 2.)]
        })
        .collect()
}

#[test]
fn branches_uniform_and_divergent_real() {
    let ev = real_evs(&branch_exprs(), &["c", "d", "x", "y"]);
    let mut rng = Rng(7);
    let patterns: [&dyn Fn(usize) -> (f64, f64); 6] = [
        &|_| (1., 1.),
        &|_| (0., 0.),
        &|_| (1., 0.),
        &|i| ((i % 2) as f64, (i / 2 % 2) as f64),
        &|i| ((i % 3 == 0) as u8 as f64, (i % 5 < 2) as u8 as f64),
        &|i| (if i == 6 { 0. } else { 2. }, if i == 9 { -0. } else { 1. }),
    ];
    for pattern in patterns {
        let points = branch_points(&mut rng, 19, pattern);
        check(&ev, &points, same_bits);
    }
    // Random patterns.
    for seed in 0..8 {
        let mut r = Rng(100 + seed);
        let flags: Vec<(f64, f64)> = (0..37)
            .map(|_| (r.below(2) as f64, r.below(2) as f64))
            .collect();
        let points = branch_points(&mut rng, 37, |i| flags[i]);
        check(&ev, &points, same_bits);
    }
}

#[test]
fn branches_uniform_and_divergent_complex() {
    let mut ev = complex_evs(&branch_exprs(), &["c", "d", "x", "y"]);
    let mut rng = Rng(8);
    let points_for = |rng: &mut Rng, real_cond: bool| -> Vec<Vec<C>> {
        (0..29)
            .map(|i| {
                let cond = match i % 4 {
                    0 => c(0., 0.),
                    1 => c(1., 0.),
                    2 if !real_cond => c(0., 1.),
                    _ => c(0., -0.),
                };
                let d = if i % 3 == 0 { c(0., 0.) } else { c(2., 0.) };
                vec![cond, d, rng.c(0.5, 2.), rng.c(-2., 2.)]
            })
            .collect()
    };
    let points = points_for(&mut rng, false);
    check(&ev, &points, close_signed(1e-30));

    ev.set_real_params(&[0, 1, 2], ComplexEvaluatorSettings::default().sqrt_real())
        .unwrap();
    let mut points = points_for(&mut rng, true);
    make_real(&mut points, &[0, 1, 2]);
    check(&ev, &points, close_signed(1e-30));
    let options = BytecodeOptions::default().with_real_params([0, 1, 2]);
    check_with(&ev, &options, &points, close_signed(1e-30));
}

#[test]
fn branches_in_function_bodies() {
    let build = |policy: InliningPolicy| {
        parse!("branch_body::f(c,x)+branch_body::f(c,x+1)*branch_body::f(d,y)")
            .evaluator(&params(&["c", "d", "x", "y"]))
            .add_function_with_options(
                symbol!("branch_body::f"),
                vec![symbol!("b"), symbol!("z")],
                parse!("(if(b,1/z,z+y)+z)*(if(b,1/z,z+y)+y)"),
                FunctionRegistrationOptions::new().inlining(policy),
            )
            .unwrap()
            .build()
            .unwrap()
            .map_coeff(&|c| DoubleFloat::from(&c.re))
    };
    let mut rng = Rng(9);
    for policy in [InliningPolicy::Never, InliningPolicy::Always] {
        let ev = build(policy);
        if policy == InliningPolicy::Never {
            assert!(ev.external_fns.iter().any(|f| f.body.is_some()));
        }
        let points = branch_points(&mut rng, 17, |i| {
            ((i % 2) as f64, (i % 3 == 0) as u8 as f64)
        });
        check(&ev, &points, same_bits);
    }
}

static REAL_CALLS: AtomicUsize = AtomicUsize::new(0);

#[test]
fn external_functions() {
    symbol!(
        "bytecode_test::ext",
        eval = EvaluationInfo::new()
            .register(|args: &[DoubleFloat]| {
                REAL_CALLS.fetch_add(1, Ordering::Relaxed);
                args[0] * args[1] + dd(1.)
            })
            .register(|args: &[C]| args[0] * args[1] + c(1., 0.5))
    );
    let exprs = [
        "bytecode_test::ext(x, y) + x",
        "if(c, bytecode_test::ext(x, 2*y), 3) + bytecode_test::ext(y, y)^2",
    ];
    let names = ["c", "x", "y"];
    let real = real_evs(&exprs, &names);
    let mut rng = Rng(10);
    let points = branch_points(&mut rng, 21, |i| ((i % 3 == 0) as u8 as f64, 0.))
        .into_iter()
        .map(|p| vec![p[0], p[2], p[3]])
        .collect::<Vec<_>>();
    check(&real, &points, same_bits);

    // Calls run only for the points that reach them.
    let bytecode = BytecodeEvaluator::new(&real).unwrap();
    let mut scratch = bytecode.new_scratch();
    let n = points.len();
    let flat: Vec<_> = points.iter().flatten().cloned().collect();
    let mut out = vec![dd(0.); 2 * n];
    let taken = points.iter().filter(|p| p[0] != dd(0.)).count();
    let before = REAL_CALLS.load(Ordering::Relaxed);
    bytecode
        .evaluate_batch_with(&mut scratch, n, &flat, &mut out)
        .unwrap();
    let calls = REAL_CALLS.load(Ordering::Relaxed) - before;
    assert_eq!(calls, 2 * n + taken);

    let complex = complex_evs(&exprs, &names);
    let points = complex_points(&mut rng, 3, 21, -2., 2.)
        .into_iter()
        .enumerate()
        .map(|(i, mut p)| {
            if i % 3 == 0 {
                p[0] = c(0., 0.);
            }
            p
        })
        .collect::<Vec<_>>();
    check(&complex, &points, close_signed(1e-30));

    let mut complex = complex;
    complex
        .set_real_params(
            &[0, 1, 2],
            ComplexEvaluatorSettings::default().real_if_args_real(),
        )
        .unwrap();
    let mut points = points;
    make_real(&mut points, &[0, 1, 2]);
    // The promise is broken: the function returns an imaginary part, which
    // the bytecode evaluator drops after every call annotated as real. The
    // first output only adds a real number to the call, so its real part is
    // unaffected; the second output squares a call.
    let mut bytecode = BytecodeEvaluator::new(&complex).unwrap();
    let flat: Vec<_> = points.iter().flatten().cloned().collect();
    let mut out = vec![c(0., 0.); 2 * points.len()];
    bytecode
        .evaluate_batch(points.len(), &flat, &mut out)
        .unwrap();
    let mut scratch = complex.new_scratch();
    for (b, p) in points.iter().enumerate() {
        let mut want = [c(0., 0.), c(0., 0.)];
        complex.evaluate_with(&mut scratch, p, &mut want);
        let got = &out[b * 2];
        assert!(close(&got.re, &want[0].re, 1e-30), "{got:?} {:?}", want[0]);
        assert_eq!(got.im, dd(0.));
        assert_eq!(out[b * 2 + 1].im, dd(0.));
    }
}

#[test]
fn missing_external_implementation_is_an_error() {
    symbol!(
        "bytecode_test::real_only",
        eval = EvaluationInfo::new().register(|args: &[DoubleFloat]| args[0])
    );
    let ev = complex_evs(&["bytecode_test::real_only(x) + 1"], &["x"]);
    assert!(BytecodeEvaluator::new(&ev).is_err());
}

/// The multi-precision value of a double-double.
fn mp(x: &DoubleFloat, prec: u32) -> Float {
    let mut f = Float::from(*x);
    f.set_prec(prec);
    f
}

#[test]
fn complex_matches_multiprecision() {
    const PREC: u32 = 256;
    let exprs = [
        "(x*y + 3*𝑖*x^2 - y/7 + (1+2𝑖)/3 + z*x*y)^3 + 1/(x+y+z+4)",
        "(x+𝑖*y)^5 + (x*y*z)^7 + 𝑖/(z+3) + sqrt(x+5) + exp(𝑖*y)",
    ];
    let names = ["x", "y", "z"];
    let exact: Vec<Atom> = exprs.iter().map(|e| parse!(*e)).collect();
    let exact = Atom::evaluator_multiple(&exact, &params(&names))
        .build()
        .unwrap();
    let mut mpfr = exact.clone().map_coeff(&|c| {
        Complex::new(
            c.re.to_multi_prec_float(PREC),
            c.im.to_multi_prec_float(PREC),
        )
    });
    for real in [&[][..], &[0, 1, 2]] {
        let mut ev = exact
            .clone()
            .map_coeff(&|c| Complex::new(DoubleFloat::from(&c.re), DoubleFloat::from(&c.im)));
        ev.set_real_params(real, ComplexEvaluatorSettings::default())
            .unwrap();
        let mut rng = Rng(11);
        let mut points = complex_points(&mut rng, 3, 64, 0.1, 1.);
        make_real(&mut points, real);
        let bytecode = BytecodeEvaluator::new(&ev).unwrap();
        let flat: Vec<_> = points.iter().flatten().cloned().collect();
        let mut out = vec![c(0., 0.); 2 * points.len()];
        let mut scratch = bytecode.new_scratch();
        bytecode
            .evaluate_batch_with(&mut scratch, points.len(), &flat, &mut out)
            .unwrap();
        let mut worst = 0f64;
        for (b, p) in points.iter().enumerate() {
            let p: Vec<_> = p
                .iter()
                .map(|x| Complex::new(mp(&x.re, PREC), mp(&x.im, PREC)))
                .collect();
            let mut want = vec![Complex::new(Float::new(PREC), Float::new(PREC)); 2];
            mpfr.evaluate(&p, &mut want);
            for o in 0..2 {
                let got = &out[b * 2 + o];
                let w = &want[o];
                let err_re = (mp(&got.re, PREC) - &w.re).to_f64().abs();
                let err_im = (mp(&got.im, PREC) - &w.im).to_f64().abs();
                let scale = w.re.to_f64().abs().max(w.im.to_f64().abs());
                // `f64::max` ignores NaN, which would hide a NaN result.
                let err = err_re.max(err_im) / scale;
                assert!(
                    err_re.is_finite() && err_im.is_finite() && err.is_finite(),
                    "point {b}, output {o}: got {got:?}, relative error {err:e}"
                );
                worst = worst.max(err);
            }
        }
        assert!(worst < 1e-29, "relative error {worst:e}");
    }
}

#[test]
fn real_matches_multiprecision() {
    const PREC: u32 = 256;
    let expr = parse!("(x*y + 3*x^2 + 1/3 + z*x*y)^3 + 1/(x+y+z+4) + sqrt(x + 2) * (x + 2/7)^9");
    let exact = expr.evaluator(&params(&["x", "y", "z"])).build().unwrap();
    let ev = exact.clone().map_coeff(&|c| DoubleFloat::from(&c.re));
    let mut mpfr = exact.map_coeff(&|c| c.re.to_multi_prec_float(PREC));
    let mut rng = Rng(12);
    let points = real_points(&mut rng, 3, 64, 0.1, 1.);
    let bytecode = BytecodeEvaluator::new(&ev).unwrap();
    let flat: Vec<_> = points.iter().flatten().cloned().collect();
    let mut out = vec![dd(0.); points.len()];
    bytecode
        .evaluate_batch_with(&mut bytecode.new_scratch(), points.len(), &flat, &mut out)
        .unwrap();
    for (b, p) in points.iter().enumerate() {
        let p: Vec<_> = p.iter().map(|x| mp(x, PREC)).collect();
        let want = mpfr.evaluate_single(&p);
        let err = ((mp(&out[b], PREC) - &want) / &want).to_f64().abs();
        assert!(err < 1e-30, "relative error {err:e}");
    }
}

/// A random expression over `names` with about `n` operations, without
/// cancellation-prone constructions.
fn random_expression(rng: &mut Rng, names: &[&str], n: usize, complex: bool) -> String {
    let mut terms: Vec<String> = names.iter().map(|s| s.to_string()).collect();
    for k in 0..n {
        let a = terms[rng.below(terms.len())].clone();
        let b = terms[rng.below(terms.len())].clone();
        let num = 1 + rng.below(9);
        let den = 1 + rng.below(7);
        let t = match rng.below(if complex { 8 } else { 7 }) {
            0 => format!("({a}+{b})"),
            1 => format!("({a}*{b})"),
            2 => format!("({num}/{den}*{a}+{b})"),
            3 => format!("({a}-{num}/{den}*{b})"),
            4 => format!("({a}*{b}*{num}/{den}+1)"),
            5 => format!("(1/({a}^2+{num}))"),
            6 => format!("({a}+{b})^{}", 2 + rng.below(3)),
            _ => format!("({a}*{num}/{den}*𝑖+{b})"),
        };
        if k % 7 == 6 {
            // Keep the sizes of the subexpressions bounded.
            terms.clear();
            terms.extend(names.iter().map(|s| s.to_string()));
        }
        terms.push(t);
    }
    terms[names.len()..].join("+")
}

#[test]
fn random_expressions_match_scalar() {
    let names = ["x", "y", "z", "w"];
    for seed in 0..6 {
        let mut rng = Rng(1000 + seed);
        let real_expr = random_expression(&mut rng, &names, 60, false);
        let ev = real_ev(&real_expr, &names);
        let points = real_points(&mut rng, 4, 17, -1., 1.);
        check(&ev, &points, same_bits);

        let complex_expr = random_expression(&mut rng, &names, 60, true);
        let exprs = [complex_expr.as_str(), real_expr.as_str()];
        let mut ev = complex_evs(&exprs, &names);
        let points = complex_points(&mut rng, 4, 17, -1., 1.);
        check(&ev, &points, close_signed(1e-28));

        let real = [0, 2];
        ev.set_real_params(&real, ComplexEvaluatorSettings::default())
            .unwrap();
        let mut points = points;
        make_real(&mut points, &real);
        check(&ev, &points, close_signed(1e-28));
        let options = BytecodeOptions::default().with_real_params(real);
        check_with(&ev, &options, &points, close_signed(1e-28));
    }
}

#[test]
fn scratch_is_reusable_and_thread_safe() {
    let ev = real_ev("x^3 + if(x, 1/x, 2)", &["x"]);
    let other = real_ev("x + y + z + w + v", &["x", "y", "z", "w", "v"]);
    let bytecode = BytecodeEvaluator::new(&ev).unwrap();
    let other = BytecodeEvaluator::new(&other).unwrap();

    // A scratch of another evaluator is reinitialized.
    let mut scratch = other.new_scratch();
    let mut out = [dd(0.); 3];
    bytecode
        .evaluate_batch_with(&mut scratch, 3, &[dd(1.), dd(0.), dd(2.)], &mut out)
        .unwrap();
    assert_eq!(out, [dd(2.), dd(2.), dd(8.5)]);
    let mut out5 = [dd(0.)];
    other
        .evaluate_batch_with(
            &mut scratch,
            1,
            &[dd(1.), dd(2.), dd(3.), dd(4.), dd(5.)],
            &mut out5,
        )
        .unwrap();
    assert_eq!(out5, [dd(15.)]);

    // Clones share the scratch.
    let clone = bytecode.clone();
    clone
        .evaluate_batch_with(&mut scratch, 3, &[dd(1.), dd(0.), dd(2.)], &mut out)
        .unwrap();
    assert_eq!(out, [dd(2.), dd(2.), dd(8.5)]);

    std::thread::scope(|s| {
        for t in 0..4 {
            let bytecode = &bytecode;
            s.spawn(move || {
                let mut scratch = bytecode.new_scratch();
                for k in 0..50 {
                    let n = 1 + (t * 7 + k) % 19;
                    let params: Vec<_> = (0..n).map(|i| dd((i % 3) as f64)).collect();
                    let mut out = vec![dd(0.); n];
                    bytecode
                        .evaluate_batch_with(&mut scratch, n, &params, &mut out)
                        .unwrap();
                    for (i, o) in out.iter().enumerate() {
                        let want = if i % 3 == 2 { 8.5 } else { 2. };
                        assert_eq!(*o, dd(want));
                    }
                }
            });
        }
    });
}

#[test]
fn invalid_lengths_are_errors() {
    let ev = real_ev("x*y", &["x", "y"]);
    let mut bytecode = BytecodeEvaluator::new(&ev).unwrap();
    let mut out = [dd(0.); 2];
    assert!(matches!(
        bytecode.evaluate_batch(2, &[dd(1.); 3], &mut out),
        Err(EvaluationError::InvalidParameterCount {
            expected: 4,
            actual: 3
        })
    ));
    assert!(matches!(
        bytecode.evaluate_batch(2, &[dd(1.); 4], &mut out[..1]),
        Err(EvaluationError::InvalidOutputCount {
            expected: 2,
            actual: 1
        })
    ));
    bytecode.evaluate_batch(0, &[], &mut []).unwrap();
}

#[test]
fn kernel_selection() {
    assert!(BytecodeKernel::Portable.is_available());
    assert!(BytecodeKernel::Auto.resolve().is_available());
    assert_ne!(BytecodeKernel::Auto.resolve(), BytecodeKernel::Auto);
    let ev = real_ev("x", &["x"]);
    let mut bytecode = BytecodeEvaluator::new(&ev).unwrap();
    for kernel in [BytecodeKernel::Avx2, BytecodeKernel::Avx2x2] {
        assert_eq!(bytecode.set_kernel(kernel).is_ok(), kernel.is_available());
    }
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        assert_eq!(BytecodeKernel::Auto.resolve(), BytecodeKernel::Avx2x2);
    }
}

#[test]
fn slots_are_reused() {
    // A long chain needs only a few temporaries.
    let mut expr = String::from("x");
    for k in 0..200 {
        expr = format!("({expr})*({expr}+{k})/(x+{k})");
        if k % 3 == 2 {
            expr = format!("sqrt({expr})");
        }
        if expr.len() > 2000 {
            break;
        }
    }
    let ev = real_ev(&expr, &["x"]);
    let bytecode = BytecodeEvaluator::new(&ev).unwrap();
    let stats = bytecode.statistics();
    assert!(stats.slots < stats.instructions, "{stats:?}");
    let mut rng = Rng(13);
    check(&ev, &real_points(&mut rng, 1, 9, 0.5, 1.5), same_bits);
}

/// Evaluate `points` with every kernel, check that the kernels agree bitwise
/// and return the outputs of the first kernel.
fn evaluate_points<T: BytecodeDomain + std::fmt::Debug>(
    bytecode: &mut BytecodeEvaluator<T>,
    points: &[Vec<T>],
) -> Vec<T> {
    let flat: Vec<T> = points.iter().flatten().cloned().collect();
    let mut first: Option<Vec<T>> = None;
    for kernel in kernels() {
        bytecode.set_kernel(kernel).unwrap();
        let mut out =
            vec![T::from_parts([7., 0.], [7., 0.]); points.len() * bytecode.get_output_len()];
        bytecode
            .evaluate_batch(points.len(), &flat, &mut out)
            .unwrap();
        match &first {
            None => first = Some(out),
            Some(f) => assert!(
                f.iter().zip(&out).all(|(a, b)| same_bits(a, b)),
                "kernel {kernel:?}: {out:?} != {f:?}"
            ),
        }
    }
    first.unwrap()
}

#[test]
fn real_params_are_explicit() {
    let settings = ComplexEvaluatorSettings::default();
    let real = BytecodeOptions::default().with_real_params([0]);

    // A parameter that is only a branch condition.
    let mut ev = complex_evs(&["if(c, 1, 2)"], &["c"]);
    ev.set_real_params(&[0], settings.clone()).unwrap();
    let points = vec![vec![c(0., 1.)], vec![c(0., 0.)], vec![c(3., 0.)]];
    // The annotations do not affect the condition, as in the scalar evaluator.
    check(&ev, &points, close_signed(1e-30));
    let out = evaluate_points(&mut BytecodeEvaluator::new(&ev).unwrap(), &points);
    assert_eq!(out, [c(1., 0.), c(2., 0.), c(1., 0.)]);
    // A parameter declared real ignores its imaginary part.
    let out = evaluate_points(
        &mut BytecodeEvaluator::with_options(&ev, &real).unwrap(),
        &points,
    );
    assert_eq!(out, [c(2., 0.), c(2., 0.), c(1., 0.)]);

    // A parameter that is only an output.
    let mut ev = complex_evs(&["x"], &["x"]);
    ev.set_real_params(&[0], settings.clone()).unwrap();
    let points = vec![vec![c(3., 4.)], vec![c(-0., -0.)]];
    check(&ev, &points, same_bits);
    let out = evaluate_points(
        &mut BytecodeEvaluator::with_options(&ev, &real).unwrap(),
        &points,
    );
    assert!(same_bits(&out[0], &c(3., 0.)) && same_bits(&out[1], &c(-0., 0.)));

    // A parameter that is only the argument of a function body.
    let build = |policy: InliningPolicy| {
        let mut ev = parse!("real_params::f(x)")
            .evaluator(&params(&["x"]))
            .add_function_with_options(
                symbol!("real_params::f"),
                vec![symbol!("z")],
                parse!("z"),
                FunctionRegistrationOptions::new().inlining(policy),
            )
            .unwrap()
            .build()
            .unwrap()
            .map_coeff(&|c| Complex::new(DoubleFloat::from(&c.re), DoubleFloat::from(&c.im)));
        ev.set_real_params(&[0], settings.clone()).unwrap();
        ev
    };
    for policy in [InliningPolicy::Never, InliningPolicy::Always] {
        let ev = build(policy);
        let points = vec![vec![c(3., 4.)]];
        check(&ev, &points, same_bits);
        let out = evaluate_points(
            &mut BytecodeEvaluator::with_options(&ev, &real).unwrap(),
            &points,
        );
        assert_eq!(out, [c(3., 0.)]);
    }
}

#[test]
fn real_results_of_external_functions_are_real() {
    // The function returns an imaginary part for real arguments, breaking
    // the promise of `real_if_args_real`.
    symbol!(
        "bytecode_test::complex_result",
        eval = EvaluationInfo::new()
            .register(|args: &[C]| Complex::new(args[0].re, args[0].im + dd(1.)))
    );
    let mut ev = complex_evs(&["bytecode_test::complex_result(x)"], &["x"]);
    ev.set_real_params(
        &[0],
        ComplexEvaluatorSettings::default().real_if_args_real(),
    )
    .unwrap();
    assert!(
        ev.instructions
            .iter()
            .any(|(i, p)| matches!(i, Instr::ExternalFun(..)) && *p == ComplexPhase::Real)
    );
    let points = vec![vec![c(2., 0.)], vec![c(2., 5.)], vec![c(-0., 0.)]];
    for options in [
        BytecodeOptions::default(),
        BytecodeOptions::default().with_real_params([0]),
    ] {
        let out = evaluate_points(
            &mut BytecodeEvaluator::with_options(&ev, &options).unwrap(),
            &points,
        );
        // The call receives the full argument, whose imaginary part is only
        // dropped for a parameter declared real in the options, and its
        // imaginary result is dropped.
        assert_eq!(out, [c(2., 0.), c(2., 0.), c(0., 0.)]);
        assert!(out.iter().all(|x| !x.to_parts()[1][0].is_sign_negative()));
        assert!(out[2].to_parts()[0][0].is_sign_negative());
    }

    // Without the promise, the call sees the full value.
    let ev = complex_evs(&["bytecode_test::complex_result(x)"], &["x"]);
    check(&ev, &points, same_bits);
}

/// Points with signed zero components on the branch cuts of `sqrt` and `log`.
fn signed_zero_points(n_params: usize) -> Vec<Vec<C>> {
    let values: Vec<C> = [-4., -0., 0., 2.5]
        .into_iter()
        .flat_map(|re| [0., -0., 1.5].into_iter().map(move |im| c(re, im)))
        .collect();
    let others = [c(-1., 0.), c(0.5, -0.), c(2., -3.), c(-0., -0.)];
    (0..values.len() * others.len())
        .map(|i| {
            (0..n_params)
                .map(|p| {
                    if p == 0 {
                        values[i % values.len()]
                    } else {
                        others[(i / values.len() + p) % others.len()]
                    }
                })
                .collect()
        })
        .collect()
}

#[test]
fn signed_zeros_match_scalar() {
    let exprs = [
        "sqrt(conj(x))",
        "log(conj(x))",
        "sqrt(-x)",
        "log(-x)",
        "sqrt(𝑖*x)",
        "sqrt(-𝑖*x)",
        "log(𝑖*𝑖*x)",
        "sqrt(𝑖*conj(𝑖*x))",
        "conj(-x)",
        "-x",
        "conj(x)",
        "𝑖*x",
        "sqrt(-(x+y))",
        "sqrt(-(x-y))",
        "sqrt(exp(x)*(-1))",
        "sqrt(-x^2)",
        "sqrt((𝑖*x)^2)",
        "sqrt(-x*y)",
        "log(conj(x)*y)",
        "sqrt(conj(x)+y)",
        "sqrt(-conj(x)*2)",
        "if(y, sqrt(-x), conj(x))",
        "bytecode_test::ident(-x) + bytecode_test::ident(conj(x))",
    ];
    symbol!(
        "bytecode_test::ident",
        eval = EvaluationInfo::new().register(|args: &[C]| args[0].sqrt())
    );
    let points = signed_zero_points(2);
    let ev = complex_evs(&exprs, &["x", "y"]);
    check(&ev, &points, close_signed(1e-30));

    // The scalar evaluator ignores the annotations; the bytecode evaluator
    // only uses them for annotated instructions, which receive real values.
    for real in [&[0usize][..], &[1], &[0, 1]] {
        let mut points = points.clone();
        make_real(&mut points, real);
        let mut ev = complex_evs(&exprs, &["x", "y"]);
        check(&ev, &points, close_signed(1e-30));
        let options = BytecodeOptions::default().with_real_params(real.iter().copied());
        check_with(&ev, &options, &points, close_signed(1e-30));
        ev.set_real_params(real, ComplexEvaluatorSettings::default())
            .unwrap();
        check(&ev, &points, close_signed(1e-30));
        check_with(&ev, &options, &points, close_signed(1e-30));
    }

    // `sqrt(conj(x))` at the branch cut takes the side of the scalar
    // evaluator.
    let ev = complex_evs(&["sqrt(conj(x))"], &["x"]);
    for options in [
        BytecodeOptions::default(),
        BytecodeOptions::default().with_real_params([0]),
    ] {
        let out = evaluate_points(
            &mut BytecodeEvaluator::with_options(&ev, &options).unwrap(),
            &[vec![c(-4., 0.)]],
        );
        let want = c(0., -2.);
        assert!(
            same_value(&out[0], &want) && same_zero_signs(&out[0], &want),
            "{out:?}"
        );
    }
}

/// A random expression with negations, conjugations and rotations by `i`.
fn random_signed_expression(rng: &mut Rng, names: &[&str], n: usize) -> String {
    let mut terms: Vec<String> = names.iter().map(|s| s.to_string()).collect();
    for k in 0..n {
        let a = terms[rng.below(terms.len())].clone();
        let b = terms[rng.below(terms.len())].clone();
        let t = match rng.below(12) {
            0 => format!("(-{a})"),
            1 => format!("conj({a})"),
            2 => format!("(𝑖*{a})"),
            3 => format!("(-𝑖*{a})"),
            4 => format!("({a}*{b})"),
            5 => format!("({a}+{b})"),
            6 => format!("({a}-{b})"),
            7 => format!("sqrt({a})"),
            8 => format!("exp({a})"),
            9 => format!("if({a}, {b}, -{a})"),
            10 => format!("({a}*(-2))"),
            _ => format!("({a}^2)"),
        };
        if k % 5 == 4 {
            terms.truncate(names.len());
        }
        terms.push(t);
    }
    terms[names.len()..].join(";")
}

#[test]
fn random_signed_zeros_match_scalar() {
    let names = ["x", "y"];
    let points = signed_zero_points(2);
    for seed in 0..24 {
        let mut rng = Rng(5000 + seed);
        let exprs = random_signed_expression(&mut rng, &names, 15);
        // Every subexpression is an output, so that its zero signs are
        // compared.
        let exprs: Vec<&str> = exprs.split(';').collect();
        let ev = complex_evs(&exprs, &names);
        check(&ev, &points, close_signed(1e-28));
        let mut points = points.clone();
        make_real(&mut points, &[0]);
        let options = BytecodeOptions::default().with_real_params([0]);
        check_with(&ev, &options, &points, close_signed(1e-28));
    }
}

/// An evaluator with the coefficient 7 replaced by zero, so that it
/// multiplies by a numerical zero that is not folded away symbolically.
fn with_zero_coefficient<T: EvaluationDomain>(
    expr: &str,
    f: impl Fn(f64) -> T,
) -> ExpressionEvaluator<T> {
    parse!(expr)
        .evaluator(&params(&["x"]))
        .build()
        .unwrap()
        .map_coeff(&|c| {
            let v = DoubleFloat::from(&c.re).into_inner().hi();
            f(if v == 7. { 0. } else { v })
        })
}

#[test]
fn zero_products_propagate_non_finite_values() {
    let exprs = ["7*x", "if(7*x, 1, 2)", "7*x + 1"];
    let values = [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 1., -0., -3.];
    for (k, expr) in exprs.iter().enumerate() {
        let ev = with_zero_coefficient(expr, dd);
        let points: Vec<_> = values.iter().map(|&x| vec![dd(x)]).collect();
        check(&ev, &points, same_bits);
        let out = evaluate_points(&mut BytecodeEvaluator::new(&ev).unwrap(), &points);
        match k {
            0 => assert!(
                out[..3].iter().all(|x| x.to_parts()[0][0].is_nan()),
                "{out:?}"
            ),
            1 => assert_eq!(&out[..3], &[dd(1.); 3]),
            _ => {}
        }

        let ev = with_zero_coefficient(expr, |v| c(v, 0.));
        let points: Vec<_> = values
            .iter()
            .flat_map(|&x| [vec![c(x, 0.)], vec![c(0., x)], vec![c(x, -0.)]])
            .collect();
        check(&ev, &points, |a, b| {
            same_value(a, b) && same_zero_signs(a, b)
        });
        let real: Vec<_> = values.iter().map(|&x| vec![c(x, 0.)]).collect();
        let options = BytecodeOptions::default().with_real_params([0]);
        check_with(&ev, &options, &real, |a, b| {
            same_value(a, b) && same_zero_signs(a, b)
        });
        if k == 0 {
            let out = evaluate_points(&mut BytecodeEvaluator::new(&ev).unwrap(), &real);
            assert!(
                out[..3]
                    .iter()
                    .all(|x| x.to_parts().iter().all(|p| p[0].is_nan())),
                "{out:?}"
            );
        }
    }
}

#[test]
fn unit_factors_are_free() {
    let exprs = ["𝑖*z", "-z", "-𝑖*z", "conj(𝑖*z)", "𝑖*z*w", "-z*w*𝑖"];
    let ev = complex_evs(&exprs, &["z", "w"]);
    let bytecode = BytecodeEvaluator::new(&ev).unwrap();
    let products = |b: &BytecodeEvaluator<C>| {
        b.program
            .ops
            .iter()
            .filter(|op| matches!(op, Op::Mul { .. } | Op::Prod { .. } | Op::CMul { .. }))
            .count()
    };
    // Only `z*w` is a product, a complex one, in both of the last two
    // outputs.
    assert!(products(&bytecode) <= 2, "{:?}", bytecode.program.ops);
    let ev1 = complex_evs(&["𝑖*z"], &["z"]);
    let b1 = BytecodeEvaluator::new(&ev1).unwrap();
    assert_eq!(products(&b1), 0, "{:?}", b1.program.ops);
    let b1 =
        BytecodeEvaluator::with_options(&ev1, &BytecodeOptions::default().with_real_params([0]))
            .unwrap();
    assert_eq!(products(&b1), 0, "{:?}", b1.program.ops);
    check(&ev, &signed_zero_points(2), close_signed(1e-30));

    // Call sites keep their arguments in the operand pool.
    fn is_copy<T: Copy>() {}
    is_copy::<CallSite>();
}

#[test]
fn scratch_is_reinitialized_between_programs() {
    let small = real_ev("x + 1", &["x"]);
    let mut rng = Rng(77);
    let large = real_ev(&random_expression(&mut rng, &["x"], 80, false), &["x"]);
    let mut small_bc = BytecodeEvaluator::new(&small).unwrap();
    let mut large_bc = BytecodeEvaluator::new(&large).unwrap();
    assert!(large_bc.statistics().slots > 4 * small_bc.statistics().slots);
    let points = real_points(&mut rng, 1, 13, -1., 1.);
    let flat: Vec<_> = points.iter().flatten().cloned().collect();
    let reference = |ev: &ExpressionEvaluator<DoubleFloat>| -> Vec<DoubleFloat> {
        let mut scratch = ev.new_scratch();
        points
            .iter()
            .map(|p| {
                let mut out = [dd(0.)];
                ev.evaluate_with(&mut scratch, p, &mut out);
                out[0]
            })
            .collect()
    };
    let (want_small, want_large) = (reference(&small), reference(&large));
    for kernel in kernels() {
        small_bc.set_kernel(kernel).unwrap();
        large_bc.set_kernel(kernel).unwrap();
        let mut scratch = small_bc.new_scratch();
        for step in 0..6 {
            let (bc, want) = if step % 2 == 0 {
                (&large_bc, &want_large)
            } else {
                (&small_bc, &want_small)
            };
            let mut out = vec![dd(0.); points.len()];
            bc.evaluate_batch_with(&mut scratch, points.len(), &flat, &mut out)
                .unwrap();
            assert!(
                out.iter().zip(want).all(|(a, b)| same_bits(a, b)),
                "kernel {kernel:?}, step {step}"
            );
        }
    }
}

#[test]
fn program_ids_are_not_reused() {
    let counter = AtomicU64::new(u64::MAX - 1);
    assert_eq!(next_program_id(&counter), Ok(u64::MAX - 1));
    assert!(next_program_id(&counter).is_err());
    assert!(next_program_id(&counter).is_err());
    assert_eq!(counter.load(Ordering::Relaxed), u64::MAX);
}

#[test]
fn overflowing_lengths_are_errors() {
    let huge = usize::MAX / 2 + 1;
    let ev = real_evs(&["x*y", "x+y"], &["x", "y"]);
    let mut bytecode = BytecodeEvaluator::new(&ev).unwrap();
    assert!(matches!(
        bytecode.evaluate_batch(huge, &[], &mut []),
        Err(EvaluationError::InvalidParameterCount {
            expected: usize::MAX,
            actual: 0
        })
    ));
    let ev = real_evs(&["3", "4"], &[]);
    let mut bytecode = BytecodeEvaluator::new(&ev).unwrap();
    assert_eq!(bytecode.get_input_len(), 0);
    assert!(matches!(
        bytecode.evaluate_batch(huge, &[], &mut []),
        Err(EvaluationError::InvalidOutputCount {
            expected: usize::MAX,
            actual: 0
        })
    ));
    let mut out = [dd(0.); 4];
    bytecode.evaluate_batch(2, &[], &mut out).unwrap();
    assert_eq!(out, [dd(3.), dd(4.), dd(3.), dd(4.)]);
}

/// An evaluator that calls the function body `nested::f{depth}`, where every
/// level calls the previous one twice and the first level has `width`
/// instructions.
fn nested_functions(depth: usize) -> ExpressionEvaluator<DoubleFloat> {
    let name = |k: usize| format!("nested_bytecode::f{k}");
    let root = parse!(&format!("{}(x)", name(depth)));
    let mut builder = root.evaluator(&params(&["x"]));
    builder = builder
        .add_function_with_options(
            symbol!(&name(0)),
            vec![symbol!("z")],
            parse!("z*z+1"),
            FunctionRegistrationOptions::new().inlining(InliningPolicy::Never),
        )
        .unwrap();
    for k in 1..=depth {
        builder = builder
            .add_function_with_options(
                symbol!(&name(k)),
                vec![symbol!("z")],
                parse!(&format!("{0}(z) + {0}(z+1)", name(k - 1))),
                FunctionRegistrationOptions::new().inlining(InliningPolicy::Never),
            )
            .unwrap();
    }
    builder
        .build()
        .unwrap()
        .map_coeff(&|c| DoubleFloat::from(&c.re))
}

#[test]
fn inlining_budget() {
    let ev = nested_functions(4);
    assert!(ev.external_fns.iter().filter(|f| f.body.is_some()).count() >= 5);
    let bytecode = BytecodeEvaluator::new(&ev).unwrap();
    let size = bytecode.statistics().source_instructions;
    assert!(size > 16, "{size}");
    let mut rng = Rng(14);
    check(&ev, &real_points(&mut rng, 1, 9, -1., 1.), same_bits);

    let options = BytecodeOptions::default().with_max_instructions(size);
    assert!(BytecodeEvaluator::with_options(&ev, &options).is_ok());
    let options = BytecodeOptions::default().with_max_instructions(size - 1);
    let err = BytecodeEvaluator::with_options(&ev, &options).unwrap_err();
    assert!(err.contains("limit"), "{err}");

    // More than 2^64 instructions: the size saturates and the lowering fails
    // without allocating.
    let ev = nested_functions(62);
    let err = BytecodeEvaluator::new(&ev).unwrap_err();
    assert!(err.contains("too many") && err.contains("limit"), "{err}");
}

#[test]
fn recursive_functions_are_errors() {
    let ev = nested_functions(1);
    let bodies: Vec<usize> = (0..ev.external_fns.len())
        .filter(|&f| ev.external_fns[f].body.is_some())
        .collect();
    assert_eq!(bodies.len(), 2);
    // A body that calls itself, and two bodies that call each other.
    for (from, to) in [(bodies[0], bodies[0]), (bodies[1], bodies[1])]
        .into_iter()
        .chain([(bodies[0], bodies[1])])
    {
        let mut ev = ev.clone();
        for (f, g) in [(from, to), (to, from)] {
            let mut body = (**ev.external_fns[f].body.as_ref().unwrap()).clone();
            let args = (0..ev.external_fns[g].body.as_ref().unwrap().param_count).collect();
            body.instructions.push((
                Instr::ExternalFun(body.result_index, g, args),
                ComplexPhase::Any,
            ));
            ev.external_fns[f].body = Some(std::sync::Arc::new(body));
        }
        let err = BytecodeEvaluator::new(&ev).unwrap_err();
        assert!(err.contains("recursively"), "{err}");
    }
}

#[test]
fn malformed_jumps_are_errors() {
    let ev = real_ev("if(c, x, y) + x", &["c", "x", "y"]);
    let pos = ev
        .instructions
        .iter()
        .position(|(i, _)| matches!(i, Instr::IfElse(..)))
        .unwrap();
    let Instr::IfElse(cond, label) = ev.instructions[pos].0.clone() else {
        unreachable!()
    };
    assert!(BytecodeEvaluator::new(&ev).is_ok());
    let len = ev.instructions.len();
    let non_label = (pos + 1..len)
        .find(|&i| !matches!(ev.instructions[i].0, Instr::Label(..)))
        .unwrap();
    // A missing label, a backward jump, a jump to another instruction and a
    // jump to the label at another index.
    for target in [len + 3, len, 0, pos, non_label] {
        let mut ev = ev.clone();
        ev.instructions[pos].0 = Instr::IfElse(cond, Label(target));
        let err = BytecodeEvaluator::new(&ev).unwrap_err();
        assert!(err.contains("not a later label"), "{target}: {err}");
    }
    let mut ev = ev.clone();
    let l = label.0;
    ev.instructions[l].0 = Instr::Label(Label(l + 1));
    let err = BytecodeEvaluator::new(&ev).unwrap_err();
    assert!(err.contains("not a later label"), "{err}");
}

#[test]
fn malformed_indices_are_errors() {
    let ev = real_ev("x*y + 1", &["x", "y"]);
    let n = ev.stack.len();
    let pos = ev
        .instructions
        .iter()
        .position(|(i, _)| matches!(i, Instr::Mul(..) | Instr::Add(..)))
        .unwrap();

    let mut bad = ev.clone();
    if let Instr::Mul(_, a) | Instr::Add(_, a) = &mut bad.instructions[pos].0 {
        a.push(n);
    }
    assert!(
        BytecodeEvaluator::new(&bad)
            .unwrap_err()
            .contains("stack index")
    );

    let mut bad = ev.clone();
    if let Instr::Mul(_, a) | Instr::Add(_, a) = &mut bad.instructions[pos].0 {
        a.clear();
    }
    assert!(
        BytecodeEvaluator::new(&bad)
            .unwrap_err()
            .contains("no operands")
    );

    let mut bad = ev.clone();
    bad.result_indices[0] = n;
    assert!(BytecodeEvaluator::new(&bad).is_err());

    let mut bad = ev.clone();
    bad.instructions.push((
        Instr::ExternalFun(0, bad.external_fns.len(), vec![0]),
        ComplexPhase::Any,
    ));
    assert!(
        BytecodeEvaluator::new(&bad)
            .unwrap_err()
            .contains("unknown function")
    );

    assert!(
        BytecodeEvaluator::with_options(
            &complex_evs(&["x"], &["x"]),
            &BytecodeOptions::default().with_real_params([1])
        )
        .is_err()
    );
}

#[test]
fn real_joins_keep_selected_zero_signs() {
    // `conj(x)` has the imaginary part `-0`, which the join selects at run
    // time and the outer conjugation turns into `+0`: the square root is on
    // the positive side of its branch cut.
    let expr = "sqrt(conj(if(c, conj(x), y)))";
    let names = ["c", "x", "y"];
    let points = vec![
        vec![c(1., 0.), c(-4., 0.), c(-9., 0.)],
        vec![c(0., 0.), c(-4., 0.), c(-9., 0.)],
    ];
    let want = [c(0., 2.), c(0., -3.)];
    let real = BytecodeOptions::default().with_real_params([1, 2]);
    for annotate in [false, true] {
        let mut ev = complex_evs(&[expr], &names);
        if annotate {
            ev.set_real_params(&[1, 2], ComplexEvaluatorSettings::default())
                .unwrap();
            assert!(
                ev.instructions
                    .iter()
                    .any(|(i, p)| matches!(i, Instr::Join(..)) && *p == ComplexPhase::Real)
            );
        }
        check(&ev, &points, close_signed(1e-30));
        check_with(&ev, &real, &points, close_signed(1e-30));
        for mut bytecode in [
            BytecodeEvaluator::new(&ev).unwrap(),
            BytecodeEvaluator::with_options(&ev, &real).unwrap(),
        ] {
            let out = evaluate_points(&mut bytecode, &points);
            for (got, want) in out.iter().zip(&want) {
                assert!(
                    same_value(got, want) && same_zero_signs(got, want),
                    "{got:?} != {want:?}"
                );
            }
        }
    }

    // Copies and the functions that propagate imaginary zeros keep them.
    let exprs = [
        "if(c, conj(x), y)",
        "conj(if(c, conj(x), y))",
        "exp(if(c, conj(x), y))",
        "sqrt(if(c, conj(x), y)^2)",
        "sqrt(conj(if(c, conj(x), y))^1)",
        "sqrt(conj(1*if(c, conj(x), y)))",
        "bytecode_test::zero_sign(if(c, conj(x), y))",
    ];
    // A real function that reveals the sign of an imaginary zero.
    symbol!(
        "bytecode_test::zero_sign",
        eval = EvaluationInfo::new().register(|args: &[C]| {
            let negative = args[0].im.to_parts()[0][0].is_sign_negative();
            Complex::new(dd(if negative { -1. } else { 1. }), dd(0.))
        })
    );
    let mut points = signed_zero_points(3);
    for p in &mut points {
        p.rotate_right(1);
        p[1].im = dd(0.);
        p[2].im = dd(0.);
    }
    for settings in [
        ComplexEvaluatorSettings::default(),
        ComplexEvaluatorSettings::default().real_if_args_real(),
    ] {
        let mut ev = complex_evs(&exprs, &names);
        ev.set_real_params(&[1, 2], settings).unwrap();
        check(&ev, &points, close_signed(1e-30));
        check_with(&ev, &real, &points, close_signed(1e-30));
    }
}

/// Import an evaluator of `DoubleFloat` or `Complex<DoubleFloat>` from
/// instructions with the parameters `p0, p1, ...`.
fn import<T: EvaluationDomain + crate::domains::float::Numeric + Clone>(
    input_count: usize,
    output_count: usize,
    temporary_count: usize,
    constants: Vec<T>,
    instructions: Vec<crate::evaluate::Instruction>,
) -> ExpressionEvaluator<T> {
    ExpressionEvaluator::from_instructions(&crate::evaluate::ExportedInstructions {
        input_count,
        output_count,
        temporary_count,
        constants,
        instructions,
        constant_functions: vec![],
        sub_evaluators: vec![],
    })
    .unwrap()
}

#[test]
fn conditional_overwrites_match_scalar() {
    use crate::evaluate::{Instruction as I, Slot as S};

    // `out = x; if c { out = y }`: the lanes with `c = 0` keep `x`.
    let program = vec![
        I::Assign(S::Out(0), S::Param(1)),
        I::IfElse(S::Param(0), 0),
        I::Assign(S::Out(0), S::Param(2)),
        I::Label(0),
    ];
    let ev = import::<DoubleFloat>(3, 1, 0, vec![], program.clone());
    let points: Vec<Vec<DoubleFloat>> = [0., 1., -0., 2.]
        .into_iter()
        .map(|c| vec![dd(c), dd(3.), dd(5.)])
        .collect();
    check(&ev, &points, same_bits);
    let out = evaluate_points(&mut BytecodeEvaluator::new(&ev).unwrap(), &points);
    assert_eq!(out, [dd(3.), dd(5.), dd(3.), dd(5.)]);
    let ev = import::<C>(3, 1, 0, vec![], program);
    let points: Vec<Vec<C>> = [c(0., 0.), c(1., 0.), c(0., 1.), c(-0., -0.)]
        .into_iter()
        .map(|cond| vec![cond, c(3., -0.), c(5., 1.)])
        .collect();
    check(&ev, &points, same_bits);
    let out = evaluate_points(&mut BytecodeEvaluator::new(&ev).unwrap(), &points);
    assert_eq!(out, [c(3., -0.), c(5., 1.), c(5., 1.), c(3., -0.)]);

    // Nested branches that update a slot in place, and an else branch that
    // reads the value from before the branch.
    let program = vec![
        I::Assign(S::Temp(0), S::Param(1)),
        I::IfElse(S::Param(0), 0),
        I::Mul(S::Temp(0), vec![S::Temp(0), S::Param(2)], 0),
        I::IfElse(S::Param(3), 1),
        I::Add(S::Temp(0), vec![S::Temp(0), S::Const(0)], 0),
        I::Label(1),
        I::Goto(2),
        I::Label(0),
        I::Add(S::Temp(0), vec![S::Temp(0), S::Param(2)], 0),
        I::Label(2),
        I::Assign(S::Out(0), S::Temp(0)),
        I::Mul(S::Out(1), vec![S::Temp(0), S::Param(1)], 0),
    ];
    let ev = import::<DoubleFloat>(4, 2, 1, vec![dd(2.)], program.clone());
    let mut rng = Rng(21);
    let mut points = real_points(&mut rng, 4, 16, -2., 2.);
    for (k, p) in points.iter_mut().enumerate() {
        p[0] = dd((k & 1) as f64);
        p[3] = dd((k >> 1 & 1) as f64);
    }
    check(&ev, &points, same_bits);
    let (x, y) = (points[0][1], points[0][2]);
    let out = evaluate_points(&mut BytecodeEvaluator::new(&ev).unwrap(), &points[..1]);
    assert_eq!(out[0], x + y);
    let ev = import::<C>(4, 2, 1, vec![c(2., 0.)], program);
    let mut points = complex_points(&mut rng, 4, 16, -2., 2.);
    for (k, p) in points.iter_mut().enumerate() {
        p[0] = c((k & 1) as f64, 0.);
        p[3] = c(0., (k >> 1 & 1) as f64);
    }
    check(&ev, &points, |a, b| close(a, b, 1e-30));

    // Without the first assignment, the lanes with `c = 0` read the slot
    // before it is written, which is zero.
    let program = vec![
        I::Assign(S::Out(0), S::Param(1)),
        I::IfElse(S::Param(0), 0),
        I::Assign(S::Out(0), S::Param(2)),
        I::Label(0),
    ];
    let mut ev = import::<DoubleFloat>(3, 1, 0, vec![], program.clone());
    ev.instructions[0] = (Instr::Label(Label(0)), ComplexPhase::Any);
    let points: Vec<Vec<DoubleFloat>> = [0., 1., -0., 2.]
        .into_iter()
        .map(|c| vec![dd(c), dd(3.), dd(5.)])
        .collect();
    check(&ev, &points, same_bits);
    let out = evaluate_points(&mut BytecodeEvaluator::new(&ev).unwrap(), &points);
    assert_eq!(out, [dd(0.), dd(5.), dd(0.), dd(5.)]);
    let mut ev = import::<C>(3, 1, 0, vec![], program);
    ev.instructions[0] = (Instr::Label(Label(0)), ComplexPhase::Any);
    let points: Vec<Vec<C>> = [c(0., 0.), c(1., 0.), c(0., 1.), c(-0., -0.)]
        .into_iter()
        .map(|cond| vec![cond, c(3., -0.), c(5., 1.)])
        .collect();
    check(&ev, &points, same_bits);
    let out = evaluate_points(&mut BytecodeEvaluator::new(&ev).unwrap(), &points);
    assert_eq!(out, [c(0., 0.), c(5., 1.), c(5., 1.), c(0., 0.)]);
}

#[test]
fn unwritten_slots_are_zero() {
    use crate::evaluate::{Instruction as I, Slot as S};

    // `out_0 = t * x`, `out_1 = t^-1`, `out_2 = t + y` and `out_3 =
    // t^y` with `t` never written, which is `+0` as in a newly built scalar
    // evaluator, also for non-finite `x`. The importer checks that `t` is
    // written, so the program writes it first and the write is then
    // removed.
    fn build<T: EvaluationDomain + crate::domains::float::Numeric + Clone>()
    -> ExpressionEvaluator<T> {
        let mut ev = import::<T>(
            2,
            4,
            1,
            vec![],
            vec![
                I::Assign(S::Temp(0), S::Param(0)),
                I::Mul(S::Out(0), vec![S::Temp(0), S::Param(0)], 0),
                I::Pow(S::Out(1), S::Temp(0), -1, false),
                I::Add(S::Out(2), vec![S::Temp(0), S::Param(1)], 0),
                I::Powf(S::Out(3), S::Temp(0), S::Param(1), false),
            ],
        );
        assert!(matches!(ev.instructions[0].0, Instr::Add(..)));
        ev.instructions[0] = (Instr::Label(Label(0)), ComplexPhase::Any);
        ev
    }
    let values = [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 2., -0., -3.];
    let ev = build::<DoubleFloat>();
    let points: Vec<Vec<DoubleFloat>> = values.iter().map(|&x| vec![dd(x), dd(-x)]).collect();
    check(&ev, &points, same_bits);
    let out = evaluate_points(&mut BytecodeEvaluator::new(&ev).unwrap(), &points);
    assert!(out[0].to_parts()[0][0].is_nan(), "{out:?}");
    assert_eq!(out[4 * 3], dd(0.));
    assert_eq!(out[4 * 3 + 2], dd(-2.));
    let ev = build::<C>();
    let points: Vec<Vec<C>> = values
        .iter()
        .flat_map(|&x| [vec![c(x, 0.), c(0.5, x)], vec![c(-0., x), c(x, -0.)]])
        .collect();
    check(&ev, &points, same_bits);
    let out = evaluate_points(&mut BytecodeEvaluator::new(&ev).unwrap(), &points);
    assert!(out[0].to_parts()[0][0].is_nan(), "{out:?}");
    assert!(same_bits(&out[4 * 6], &c(0., 0.)), "{out:?}");
}

#[test]
fn duplicate_labels_are_errors() {
    let mut ev = real_ev("x*y + 1", &["x", "y"]);
    let o = ev.stack.len() - 1;
    ev.instructions = vec![
        (Instr::Goto(Label(1)), ComplexPhase::Any),
        (Instr::Label(Label(1)), ComplexPhase::Any),
        (Instr::Add(o, vec![0, 1]), ComplexPhase::Any),
        (Instr::Label(Label(1)), ComplexPhase::Any),
    ];
    ev.result_indices = vec![o];
    let err = BytecodeEvaluator::new(&ev).unwrap_err();
    assert!(err.contains("label 1 more than once"), "{err}");
    ev.instructions[3].0 = Instr::Label(Label(3));
    let bytecode = BytecodeEvaluator::new(&ev).unwrap();
    check(&ev, &real_points(&mut Rng(3), 2, 5, -1., 1.), same_bits);
    drop(bytecode);
}

#[test]
fn real_first_powers_are_bitwise_exact() {
    use crate::evaluate::{Instruction as I, Slot as S};

    let exponents = [1, -1, 2, -2, 3, 0];
    let program: Vec<I> = exponents
        .iter()
        .enumerate()
        .map(|(k, &e)| I::Pow(S::Out(k), S::Param(0), e, false))
        .collect();
    let ev = import::<DoubleFloat>(1, exponents.len(), 0, vec![], program.clone());
    // `-0` with a negative and a positive zero low word.
    let points: Vec<Vec<DoubleFloat>> = [
        -dd(0.),
        dd(-0.),
        dd(0.),
        dd(2.5),
        dd(-3.),
        dd(f64::INFINITY),
        dd(f64::NEG_INFINITY),
        dd(f64::NAN),
    ]
    .into_iter()
    .map(|x| vec![x])
    .collect();
    assert_eq!(
        bits(&points[0][0])[0],
        [(-0f64).to_bits(), (-0f64).to_bits()]
    );
    check(&ev, &points, same_bits);
    let out = evaluate_points(&mut BytecodeEvaluator::new(&ev).unwrap(), &points[..1]);
    assert_eq!(bits(&out[0])[0], [(-0f64).to_bits(), 0f64.to_bits()]);

    // `Complex::pow` copies its base for the first power, also when it is
    // annotated as real.
    let exponents = [1, 2, 3];
    let program: Vec<I> = exponents
        .iter()
        .enumerate()
        .map(|(k, &e)| I::Pow(S::Out(k), S::Param(0), e, true))
        .collect();
    let ev = import::<C>(1, exponents.len(), 0, vec![], program);
    let points: Vec<Vec<C>> = [c(-0., -0.), c(2.5, -0.), c(-3., 0.)]
        .into_iter()
        .map(|x| vec![x])
        .collect();
    check(&ev, &points, close_signed(1e-30));
}

#[test]
fn overflowing_inlined_sizes_are_errors() {
    // More than 2^64 instructions: the size overflows, and the lowering
    // fails without allocating even without a limit.
    let ev = nested_functions(62);
    let options = BytecodeOptions::default().with_max_instructions(usize::MAX);
    let err = BytecodeEvaluator::with_options(&ev, &options).unwrap_err();
    assert!(err.contains("too many") && err.contains("limit"), "{err}");
}

/// An evaluator that calls a chain of `depth` function bodies, where every
/// body but the last calls the next one once. If `innermost_first` is set, the
/// evaluator first calls the last body directly.
fn chained_functions(depth: usize, innermost_first: bool) -> ExpressionEvaluator<DoubleFloat> {
    // Sums of powers of two are exact, and the bodies use no constants,
    // which would be passed as hidden arguments.
    let mut ev = parse!("chained_bytecode::f1(x)")
        .evaluator(&params(&["x"]))
        .add_function_with_options(
            symbol!("chained_bytecode::f0"),
            vec![symbol!("z")],
            parse!("z*z"),
            FunctionRegistrationOptions::new().inlining(InliningPolicy::Never),
        )
        .unwrap()
        .add_function_with_options(
            symbol!("chained_bytecode::f1"),
            vec![symbol!("z")],
            parse!("chained_bytecode::f0(z)+z"),
            FunctionRegistrationOptions::new().inlining(InliningPolicy::Never),
        )
        .unwrap()
        .build()
        .unwrap()
        .map_coeff(&|c| DoubleFloat::from(&c.re));
    let calls = |instructions: &[(Instr, ComplexPhase)]| -> Vec<usize> {
        instructions
            .iter()
            .filter_map(|(i, _)| match i {
                Instr::ExternalFun(_, f, _) => Some(*f),
                _ => None,
            })
            .collect()
    };
    // The bodies precede their callers.
    assert_eq!(ev.external_fns.len(), 2);
    assert_eq!(calls(&ev.instructions), [1]);
    assert_eq!(
        calls(&ev.external_fns[1].body.as_ref().unwrap().instructions),
        [0]
    );
    // Insert copies of `f1` that call the body before them.
    for _ in 2..depth {
        let mut f = ev.external_fns[1].clone();
        let mut body = (**f.body.as_ref().unwrap()).clone();
        for (i, _) in &mut body.instructions {
            if let Instr::ExternalFun(_, g, _) = i {
                *g = ev.external_fns.len() - 1;
            }
        }
        f.body = Some(std::sync::Arc::new(body));
        ev.external_fns.push(f);
    }
    for (i, _) in &mut ev.instructions {
        if let Instr::ExternalFun(_, g, _) = i {
            *g = ev.external_fns.len() - 1;
        }
    }
    if innermost_first {
        let slot = ev.stack.len();
        ev.stack.push(dd(0.));
        ev.instructions
            .insert(0, (Instr::ExternalFun(slot, 0, vec![0]), ComplexPhase::Any));
    }
    ev
}

#[test]
fn deep_calls_are_errors() {
    use lower::MAX_CALL_DEPTH;

    let mut rng = Rng(5);
    let ev = chained_functions(16, false);
    check(&ev, &real_points(&mut rng, 1, 5, -1., 1.), same_bits);

    // `MAX_CALL_DEPTH` nested bodies are lowered without exhausting the
    // native stack.
    for innermost_first in [false, true] {
        let ev = chained_functions(MAX_CALL_DEPTH, innermost_first);
        let mut bytecode = BytecodeEvaluator::new(&ev).unwrap();
        let x = dd(0.25);
        let out = evaluate_points(&mut bytecode, &[vec![x]]);
        let want = (1..MAX_CALL_DEPTH).fold(x * x, |y, _| y + x);
        assert!(same_bits(&out[0], &want), "{out:?} != {want:?}");
    }

    // One more is an error, also when the innermost body is visited first.
    for innermost_first in [false, true] {
        let ev = chained_functions(MAX_CALL_DEPTH + 1, innermost_first);
        let err = BytecodeEvaluator::new(&ev).unwrap_err();
        assert!(err.contains("nested function bodies"), "{err}");
    }
}

#[test]
fn real_powers_keep_selected_zero_signs() {
    // `Complex::powf` takes a square root for the exponent `1/2`, which keeps
    // the imaginary zero `-0` of `conj(x)` that the join selects at run time.
    symbol!(
        "bytecode_test::powf_zero_sign",
        eval = EvaluationInfo::new().register(|args: &[C]| {
            let negative = args[0].im.to_parts()[0][0].is_sign_negative();
            Complex::new(dd(if negative { -1. } else { 1. }), dd(0.))
        })
    );
    let exprs = [
        "if(c, conj(x), y)^p",
        "bytecode_test::powf_zero_sign(if(c, conj(x), y)^p)",
        "conj(x)^p",
        "x^p",
    ];
    let names = ["c", "x", "y", "p"];
    let points: Vec<Vec<C>> = [
        (1., 0.5),
        (0., 0.5),
        (1., 2.),
        (1., -0.5),
        (1., 1.5),
        (0., 0.25),
    ]
    .into_iter()
    .map(|(cond, p)| vec![c(cond, 0.), c(4., 0.), c(9., 0.), c(p, 0.)])
    .collect();
    let real = BytecodeOptions::default().with_real_params([1, 2, 3]);
    let mut ev = complex_evs(&exprs, &names);
    ev.set_real_params(&[1, 2, 3], ComplexEvaluatorSettings::default().powf_real())
        .unwrap();
    assert!(
        ev.instructions
            .iter()
            .any(|(i, p)| matches!(i, Instr::Powf(..)) && *p == ComplexPhase::Real)
    );
    check(&ev, &points, close_signed(1e-30));
    check_with(&ev, &real, &points, close_signed(1e-30));
    for options in [&BytecodeOptions::default(), &real] {
        let mut bytecode = BytecodeEvaluator::with_options(&ev, options).unwrap();
        let out = evaluate_points(&mut bytecode, &points[..1]);
        // `(4 - 0i)^(1/2) = 2 - 0i`, as in the scalar evaluator.
        let want = c(2., -0.);
        assert!(
            same_value(&out[0], &want) && same_zero_signs(&out[0], &want),
            "{:?}",
            out[0]
        );
        assert!(out[0].im.to_parts()[0][0].is_sign_negative());
        assert_eq!(out[1], c(-1., 0.));
        assert!(
            same_value(&out[2], &want) && same_zero_signs(&out[2], &want),
            "{:?}",
            out[2]
        );
    }
    // A base with the structural imaginary part `+0` keeps the real call.
    let mut ev = complex_evs(&["x^p"], &names);
    ev.set_real_params(&[1, 2, 3], ComplexEvaluatorSettings::default().powf_real())
        .unwrap();
    let bytecode = BytecodeEvaluator::with_options(&ev, &real).unwrap();
    assert!(
        bytecode
            .program
            .calls
            .iter()
            .all(|c| c.kind == CallKind::Powf && !c.complex)
    );
}

#[test]
fn conditional_overwrites_ignore_linear_realness() {
    use crate::evaluate::{Instruction as I, Slot as S};

    // `t = z; if c { t = x }; out = t^2` with only `x` real. The annotations
    // follow the program order and declare `t^2` real, because the last
    // write to `t` before it is `t = x`. The lanes with `c = 0` square `z`.
    let program = vec![
        I::Assign(S::Temp(0), S::Param(2)),
        I::Assign(S::Out(1), S::Param(1)),
        I::IfElse(S::Param(0), 0),
        I::Assign(S::Temp(0), S::Param(1)),
        I::Goto(1),
        I::Label(0),
        // The lanes that skip `t = x` square `z` here.
        I::Pow(S::Out(1), S::Temp(0), 2, false),
        I::Label(1),
        I::Pow(S::Out(0), S::Temp(0), 2, false),
        // A copy of the merged value is not real either.
        I::Assign(S::Temp(1), S::Temp(0)),
        I::Mul(S::Out(2), vec![S::Temp(1), S::Temp(1)], 0),
        I::Add(S::Out(3), vec![S::Temp(1), S::Param(1)], 0),
    ];
    let mut ev = import::<C>(3, 4, 2, vec![], program);
    ev.set_real_params(&[1], ComplexEvaluatorSettings::default())
        .unwrap();
    let real_tags = ev
        .instructions
        .iter()
        .filter(|(i, p)| {
            matches!(i, Instr::Pow(..) | Instr::Mul(..) | Instr::Add(_, _))
                && *p == ComplexPhase::Real
        })
        .count();
    assert!(real_tags >= 4, "{:?}", ev.instructions);
    let z = c(1., 1.);
    let points = vec![
        vec![c(0., 0.), c(3., 0.), z],
        vec![c(1., 0.), c(3., 0.), z],
        vec![c(0., 0.), c(-2., 0.), c(0.5, -2.)],
        vec![c(2., 0.), c(-2., 0.), c(0.5, -2.)],
    ];
    check(&ev, &points, close_signed(1e-30));
    for options in [
        BytecodeOptions::default(),
        BytecodeOptions::default().with_real_params([1]),
    ] {
        check_with(&ev, &options, &points, close_signed(1e-30));
        let mut bytecode = BytecodeEvaluator::with_options(&ev, &options).unwrap();
        let out = evaluate_points(&mut bytecode, &points[..2]);
        assert_eq!(out[..4], [c(0., 2.), c(0., 2.), c(0., 2.), c(4., 1.)]);
        assert_eq!(out[4..], [c(9., 0.), c(3., 0.), c(9., 0.), c(6., 0.)]);
    }
    // The annotations of a branch that does not merge are followed.
    let program = vec![
        I::IfElse(S::Param(0), 0),
        I::Mul(S::Temp(0), vec![S::Param(1), S::Param(1)], 2),
        I::Pow(S::Out(0), S::Temp(0), 2, true),
        I::Goto(1),
        I::Label(0),
        I::Assign(S::Out(0), S::Param(2)),
        I::Label(1),
    ];
    let ev = import::<C>(3, 1, 1, vec![], program);
    let points = vec![vec![c(1., 0.), c(2., 5.), z], vec![c(0., 0.), c(2., 5.), z]];
    let out = evaluate_points(&mut BytecodeEvaluator::new(&ev).unwrap(), &points);
    // `x * x` with `x` declared real uses its real part, as exported code.
    assert_eq!(out, [c(16., 0.), z]);
}

/// `out = x`, then `n` times `if a_i { if !b_i { goto end } }`, then
/// `out = y; end:` with the parameters `x, y, a_0, b_0, a_1, b_1, ...`.
fn shared_label_chain(n: usize) -> Vec<crate::evaluate::Instruction> {
    use crate::evaluate::{Instruction as I, Slot as S};

    let mut program = vec![I::Assign(S::Out(0), S::Param(0))];
    for i in 0..n {
        program.push(I::IfElse(S::Param(2 + 2 * i), i));
        program.push(I::IfElse(S::Param(3 + 2 * i), n));
        program.push(I::Label(i));
    }
    program.push(I::Assign(S::Out(0), S::Param(1)));
    program.push(I::Label(n));
    program
}

#[test]
fn shared_label_chains_are_linear() {
    let n = 30;
    let mut rng = Rng(31);
    // Mostly lanes that do not jump to the shared label, so that they reach
    // the deep edges and the end of the chain.
    let flags = |rng: &mut Rng| -> Vec<f64> {
        (0..n)
            .flat_map(|_| {
                let a = (rng.below(4) != 0) as u8 as f64;
                let b = if rng.below(40) == 0 { 0. } else { 2. };
                [a, b]
            })
            .collect()
    };
    let ev = import::<DoubleFloat>(2 + 2 * n, 1, 0, vec![], shared_label_chain(n));
    let points: Vec<Vec<DoubleFloat>> = (0..61)
        .map(|_| {
            let mut p = vec![rng.dd(-1., 1.), rng.dd(-1., 1.)];
            p.extend(flags(&mut rng).into_iter().map(dd));
            p
        })
        .collect();
    let stats = BytecodeEvaluator::new(&ev).unwrap().statistics();
    // A copy before every jump to the shared label and before the label.
    assert!(stats.instructions <= 4 * n + 4, "{stats:?}");
    check(&ev, &points, same_bits);

    let ev = import::<C>(2 + 2 * n, 1, 0, vec![], shared_label_chain(n));
    let points: Vec<Vec<C>> = (0..61)
        .map(|_| {
            let mut p = vec![rng.c(-1., 1.), rng.c(-1., 1.)];
            p.extend(flags(&mut rng).into_iter().map(|f| c(f, 0.)));
            p
        })
        .collect();
    check(&ev, &points, same_bits);

    // Long chains lower in linear time and space. The importer does not
    // scale to them, so the instructions are written directly.
    let n = 4000;
    let mut ev = import::<DoubleFloat>(
        2 + 2 * n,
        1,
        0,
        vec![],
        vec![crate::evaluate::Instruction::Assign(
            crate::evaluate::Slot::Out(0),
            crate::evaluate::Slot::Param(0),
        )],
    );
    let out = ev.result_indices[0];
    let end = 3 * n + 2;
    ev.instructions = vec![(Instr::Add(out, vec![0]), ComplexPhase::Any)];
    for i in 0..n {
        let label = ev.instructions.len() + 2;
        ev.instructions.extend([
            (Instr::IfElse(2 + 2 * i, Label(label)), ComplexPhase::Any),
            (Instr::IfElse(3 + 2 * i, Label(end)), ComplexPhase::Any),
            (Instr::Label(Label(label)), ComplexPhase::Any),
        ]);
    }
    ev.instructions.extend([
        (Instr::Add(out, vec![1]), ComplexPhase::Any),
        (Instr::Label(Label(end)), ComplexPhase::Any),
    ]);
    let mut bytecode = BytecodeEvaluator::new(&ev).unwrap();
    assert!(bytecode.statistics().instructions <= 4 * n + 4);
    // The last jump to the shared label keeps `x`, the end of the chain
    // writes `y`.
    let mut p = vec![dd(3.), dd(5.)];
    p.extend((0..2 * n).map(|k| dd(if k == 2 * n - 1 { 0. } else { 1. })));
    let mut q = p.clone();
    q[2 * n + 1] = dd(1.);
    let points = [p, q];
    check(&ev, &points, same_bits);
    assert_eq!(evaluate_points(&mut bytecode, &points), [dd(3.), dd(5.)]);
}

#[test]
fn deep_conditional_overwrites_are_joined() {
    use crate::evaluate::{Instruction as I, Slot as S};

    // `if c { t = x }`, then `n` independent `if c_i { t = v_i }`, then
    // `out = c ? t : y`, with the parameters `c, x, y, c_1, v_1, ...`.
    let program = |n: usize| {
        let mut program = vec![
            I::IfElse(S::Param(0), 0),
            I::Assign(S::Temp(0), S::Param(1)),
            I::Label(0),
        ];
        for i in 1..=n {
            program.push(I::IfElse(S::Param(1 + 2 * i), i));
            program.push(I::Assign(S::Temp(0), S::Param(2 + 2 * i)));
            program.push(I::Label(i));
        }
        program.push(I::Join(S::Out(0), S::Param(0), S::Temp(0), S::Param(2)));
        program
    };
    for n in [16, 17, 20, 300] {
        let params = 3 + 2 * n;
        let ev = import::<DoubleFloat>(params, 1, 1, vec![], program(n));
        let mut rng = Rng(n as u64);
        let points: Vec<Vec<DoubleFloat>> = (0..37)
            .map(|k| {
                (0..params)
                    .map(|i| match i {
                        0 => dd((k % 3 != 0) as u8 as f64),
                        _ if i >= 3 && i % 2 == 1 => dd((rng.below(n.min(40)) == 0) as u8 as f64),
                        _ => rng.dd(-1., 1.),
                    })
                    .collect()
            })
            .collect();
        check(&ev, &points, same_bits);
        let ev = import::<C>(params, 1, 1, vec![], program(n));
        let points: Vec<Vec<C>> = points
            .iter()
            .map(|p| p.iter().map(|&x| Complex::new(x, dd(0.5) * x)).collect())
            .collect();
        check(&ev, &points, same_bits);
    }
    // Without the join, the lanes with `c = 0` and no `c_i` read `t` before
    // it is written, which is zero.
    let n = 20;
    let mut ev = import::<DoubleFloat>(3 + 2 * n, 1, 1, vec![], program(n));
    let last = ev.instructions.len() - 1;
    let (Instr::Join(o, _, t, _), _) = ev.instructions[last] else {
        unreachable!()
    };
    ev.instructions[last] = (Instr::Add(o, vec![t]), ComplexPhase::Any);
    let mut rng = Rng(23);
    let points: Vec<Vec<DoubleFloat>> = (0..37)
        .map(|k| {
            (0..3 + 2 * n)
                .map(|i| match i {
                    0 => dd((k % 3 != 0) as u8 as f64),
                    _ if i >= 3 && i % 2 == 1 => dd((rng.below(2 * n) == 0) as u8 as f64),
                    _ => rng.dd(-1., 1.),
                })
                .collect()
        })
        .collect();
    check(&ev, &points, same_bits);
    let out = evaluate_points(&mut BytecodeEvaluator::new(&ev).unwrap(), &points);
    let mut unwritten = 0;
    for (p, out) in points.iter().zip(&out) {
        let last = (1..=n).rev().find(|i| p[1 + 2 * i] != dd(0.));
        let want = match last {
            Some(i) => p[2 + 2 * i],
            None if p[0] != dd(0.) => p[1],
            None => {
                unwritten += 1;
                dd(0.)
            }
        };
        assert_eq!(*out, want, "{p:?}");
    }
    assert!(unwritten > 0);
}

#[test]
fn joins_read_only_the_selected_operand() {
    use crate::evaluate::{Instruction as I, Slot as S};

    // `out = y; if c { out = c ? x : t }` with `t` never written: where the
    // join is executed, `c` is not zero, so it only reads `x`, as the scalar
    // evaluator does. The importer checks that `t` is written, so the
    // program writes it first and the write is then removed.
    fn build<T: EvaluationDomain + crate::domains::float::Numeric + Clone>()
    -> ExpressionEvaluator<T> {
        let mut ev = import::<T>(
            3,
            1,
            1,
            vec![],
            vec![
                I::Assign(S::Temp(0), S::Param(1)),
                I::Assign(S::Out(0), S::Param(2)),
                I::IfElse(S::Param(0), 3),
                I::Join(S::Out(0), S::Param(0), S::Param(1), S::Temp(0)),
                I::Label(3),
            ],
        );
        assert!(matches!(ev.instructions[0].0, Instr::Add(..)));
        ev.instructions[0] = (Instr::Label(Label(0)), ComplexPhase::Any);
        ev
    }
    let ev = build::<DoubleFloat>();
    let points: Vec<Vec<DoubleFloat>> = [0., 1., -0., 2.]
        .into_iter()
        .map(|c| vec![dd(c), dd(3.), dd(5.)])
        .collect();
    check(&ev, &points, same_bits);
    let mut bytecode = BytecodeEvaluator::new(&ev).unwrap();
    // The unwritten `t` is not read, so its zero is not set.
    assert!(
        !bytecode
            .program
            .ops
            .iter()
            .any(|op| matches!(op, Op::Copy { .. })),
        "{:?}",
        bytecode.program.ops
    );
    let out = evaluate_points(&mut bytecode, &points);
    assert_eq!(out, [dd(5.), dd(3.), dd(5.), dd(3.)]);
    let ev = build::<C>();
    let points: Vec<Vec<C>> = [c(0., 0.), c(1., 0.), c(0., 1.), c(-0., -0.)]
        .into_iter()
        .map(|cond| vec![cond, c(3., -0.), c(5., 1.)])
        .collect();
    check(&ev, &points, same_bits);
    let out = evaluate_points(&mut BytecodeEvaluator::new(&ev).unwrap(), &points);
    assert_eq!(out, [c(5., 1.), c(3., -0.), c(3., -0.), c(5., 1.)]);

    // A join that selects the unwritten operand reads zero.
    let swapped = |mut ev: ExpressionEvaluator<_>| {
        let (Instr::Join(o, c, x, t), _) = ev.instructions[3] else {
            unreachable!()
        };
        ev.instructions[3] = (Instr::Join(o, c, t, x), ComplexPhase::Any);
        ev
    };
    let ev = swapped(build::<DoubleFloat>());
    let points: Vec<Vec<DoubleFloat>> = [0., 1., -0., 2.]
        .into_iter()
        .map(|c| vec![dd(c), dd(3.), dd(5.)])
        .collect();
    check(&ev, &points, same_bits);
    let out = evaluate_points(&mut BytecodeEvaluator::new(&ev).unwrap(), &points);
    assert_eq!(out, [dd(5.), dd(0.), dd(5.), dd(0.)]);
}

#[test]
fn partially_written_slots_are_read_where_written() {
    use crate::evaluate::{Instruction as I, Slot as S};

    // `if a { if !b { goto l } }; t = x; l: out = a ? y : t` with the
    // parameters `a, b, x, y`: the only path to `l` that skips the write of
    // `t` has `a != 0`, where the join reads `y`.
    let program = vec![
        I::IfElse(S::Param(0), 0),
        I::IfElse(S::Param(1), 1),
        I::Label(0),
        I::Assign(S::Temp(0), S::Param(2)),
        I::Label(1),
        I::Join(S::Out(0), S::Param(0), S::Param(3), S::Temp(0)),
    ];
    let flags = [(0., 0.), (0., 1.), (1., 0.), (1., 1.), (0., 2.), (-0., 0.)];
    let ev = import::<DoubleFloat>(4, 1, 1, vec![], program.clone());
    let points: Vec<Vec<DoubleFloat>> = flags
        .iter()
        .map(|&(a, b)| vec![dd(a), dd(b), dd(3.), dd(5.)])
        .collect();
    check(&ev, &points, same_bits);
    let out = evaluate_points(&mut BytecodeEvaluator::new(&ev).unwrap(), &points);
    assert_eq!(out, [dd(3.), dd(3.), dd(5.), dd(5.), dd(3.), dd(3.)]);
    let ev = import::<C>(4, 1, 1, vec![], program);
    let points: Vec<Vec<C>> = flags
        .iter()
        .map(|&(a, b)| vec![c(a, 0.), c(0., b), c(3., -0.), c(5., 1.)])
        .collect();
    check(&ev, &points, same_bits);
    let out = evaluate_points(&mut BytecodeEvaluator::new(&ev).unwrap(), &points);
    let (x, y) = (c(3., -0.), c(5., 1.));
    assert!(
        out.iter()
            .zip([x, x, y, y, x, x])
            .all(|(a, b)| same_bits(a, &b)),
        "{out:?}"
    );

    // The value that the lanes without a write never read passes through a
    // later merge, which selects between it and `z`, and through the copies
    // of a later shared label, which `e != 0, f = 0` reaches without a
    // write: `if d { t = z }; if e { if !f { goto m } }; t = w; m:
    // out = a ? y : t` with the parameters `a, b, x, y, d, z, e, f, w`.
    let program = vec![
        I::IfElse(S::Param(0), 0),
        I::IfElse(S::Param(1), 1),
        I::Label(0),
        I::Assign(S::Temp(0), S::Param(2)),
        I::Label(1),
        I::IfElse(S::Param(4), 2),
        I::Assign(S::Temp(0), S::Param(5)),
        I::Label(2),
        I::IfElse(S::Param(6), 3),
        I::IfElse(S::Param(7), 4),
        I::Label(3),
        I::Assign(S::Temp(0), S::Param(8)),
        I::Label(4),
        I::Join(S::Out(0), S::Param(0), S::Param(3), S::Temp(0)),
    ];
    let ev = import::<DoubleFloat>(9, 1, 1, vec![], program.clone());
    let points: Vec<Vec<DoubleFloat>> = (0..64)
        .map(|k| {
            let flag = |i: usize| dd((k >> i & 1) as f64);
            vec![
                flag(0),
                flag(1),
                dd(3.),
                dd(5.),
                flag(2),
                dd(7.),
                flag(3),
                flag(4),
                dd(11.),
            ]
        })
        .collect();
    check(&ev, &points, same_bits);
    let out = evaluate_points(&mut BytecodeEvaluator::new(&ev).unwrap(), &points);
    for (k, out) in out.iter().enumerate() {
        let flag = |i: usize| k >> i & 1 == 1;
        let want = if flag(0) {
            5.
        } else if flag(3) && !flag(4) {
            if flag(2) { 7. } else { 3. }
        } else {
            11.
        };
        assert_eq!(*out, dd(want), "point {k}");
    }
    let ev = import::<C>(9, 1, 1, vec![], program.clone());
    let points: Vec<Vec<C>> = points
        .iter()
        .map(|p| p.iter().map(|&x| Complex::new(x, dd(-0.5) * x)).collect())
        .collect();
    check(&ev, &points, same_bits);

    // Paths to the label where `a = 0` and the slot is not written read
    // zero: `if a { if !b { goto l } }; if !c { goto l }`, which is taken for
    // `a = 0`, then `t = x; l: out = a ? y : t` with the parameters `a, b,
    // x, y, c`. The importer checks that `t` is written, so the program
    // writes it first and the write is then removed.
    fn unwritten<T: EvaluationDomain + crate::domains::float::Numeric + Clone>()
    -> ExpressionEvaluator<T> {
        let mut ev = import::<T>(
            5,
            1,
            1,
            vec![],
            vec![
                I::Assign(S::Temp(0), S::Param(2)),
                I::IfElse(S::Param(0), 0),
                I::IfElse(S::Param(1), 1),
                I::Label(0),
                I::IfElse(S::Param(4), 1),
                I::Assign(S::Temp(0), S::Param(2)),
                I::Label(1),
                I::Join(S::Out(0), S::Param(0), S::Param(3), S::Temp(0)),
            ],
        );
        assert!(matches!(ev.instructions[0].0, Instr::Add(..)));
        ev.instructions[0] = (Instr::Label(Label(0)), ComplexPhase::Any);
        ev
    }
    let ev = unwritten::<DoubleFloat>();
    let points: Vec<Vec<DoubleFloat>> = (0..8)
        .map(|k| {
            let flag = |i: usize| dd((k >> i & 1) as f64);
            vec![flag(0), flag(1), dd(3.), dd(5.), flag(2)]
        })
        .collect();
    check(&ev, &points, same_bits);
    let out = evaluate_points(&mut BytecodeEvaluator::new(&ev).unwrap(), &points);
    for (k, out) in out.iter().enumerate() {
        let flag = |i: usize| k >> i & 1 == 1;
        let want = match (flag(0), flag(2)) {
            (true, _) => 5.,
            (false, true) => 3.,
            (false, false) => 0.,
        };
        assert_eq!(*out, dd(want), "point {k}");
    }
    let ev = unwritten::<C>();
    let points: Vec<Vec<C>> = points
        .iter()
        .map(|p| p.iter().map(|&x| Complex::new(x, dd(0.5) * x)).collect())
        .collect();
    check(&ev, &points, same_bits);

    // So do reads without the join after the later merges, which the lanes
    // with `a != 0, b = 0, e != 0, f = 0` reach without a write.
    let mut ev = import::<DoubleFloat>(9, 1, 1, vec![], program.clone());
    let last = ev.instructions.len() - 1;
    let (Instr::Join(o, _, _, t), _) = ev.instructions[last] else {
        unreachable!()
    };
    ev.instructions[last] = (Instr::Add(o, vec![t]), ComplexPhase::Any);
    let points: Vec<Vec<DoubleFloat>> = (0..64)
        .map(|k| {
            let flag = |i: usize| dd((k >> i & 1) as f64);
            vec![
                flag(0),
                flag(1),
                dd(3.),
                dd(5.),
                flag(2),
                dd(7.),
                flag(3),
                flag(4),
                dd(11.),
            ]
        })
        .collect();
    check(&ev, &points, same_bits);
    let out = evaluate_points(&mut BytecodeEvaluator::new(&ev).unwrap(), &points);
    for (k, out) in out.iter().enumerate() {
        let flag = |i: usize| k >> i & 1 == 1;
        let want = if !(flag(3) && !flag(4)) {
            11.
        } else if flag(2) {
            7.
        } else if flag(0) && !flag(1) {
            0.
        } else {
            3.
        };
        assert_eq!(*out, dd(want), "point {k}");
    }

    // And reads without the join, and joins that read `t` where `a != 0`,
    // in the first program.
    fn rewrite<T>(ev: &mut ExpressionEvaluator<T>, swap: bool) {
        let last = ev.instructions.len() - 1;
        let (Instr::Join(o, c, y, t), _) = ev.instructions[last] else {
            unreachable!()
        };
        ev.instructions[last] = if swap {
            (Instr::Join(o, c, t, y), ComplexPhase::Any)
        } else {
            (Instr::Add(o, vec![t]), ComplexPhase::Any)
        };
    }
    for swap in [false, true] {
        let first = vec![
            I::IfElse(S::Param(0), 0),
            I::IfElse(S::Param(1), 1),
            I::Label(0),
            I::Assign(S::Temp(0), S::Param(2)),
            I::Label(1),
            I::Join(S::Out(0), S::Param(0), S::Param(3), S::Temp(0)),
        ];
        let mut ev = import::<DoubleFloat>(4, 1, 1, vec![], first.clone());
        rewrite(&mut ev, swap);
        let points: Vec<Vec<DoubleFloat>> = flags
            .iter()
            .map(|&(a, b)| vec![dd(a), dd(b), dd(3.), dd(5.)])
            .collect();
        check(&ev, &points, same_bits);
        let out = evaluate_points(&mut BytecodeEvaluator::new(&ev).unwrap(), &points);
        for (&(a, b), out) in flags.iter().zip(&out) {
            let t = if a != 0. && b == 0. { 0. } else { 3. };
            let want = if !swap || a != 0. { t } else { 5. };
            assert_eq!(*out, dd(want), "flags {:?}", (a, b));
        }
        let mut ev = import::<C>(4, 1, 1, vec![], first);
        rewrite(&mut ev, swap);
        let points: Vec<Vec<C>> = flags
            .iter()
            .map(|&(a, b)| vec![c(a, 0.), c(0., b), c(3., -0.), c(5., 1.)])
            .collect();
        check(&ev, &points, same_bits);
    }
}

#[test]
fn merges_before_shared_labels_are_selected_once() {
    use crate::evaluate::{Instruction as I, Slot as S};

    // `n` independent `if c_i { out = v_i }` after the first assignment of
    // `shared_label_chain(n)`, with the parameters `c_i, v_i` after those of
    // the chain. Every jump to the shared label reads the merged value.
    let n = 50;
    let mut program = shared_label_chain(n);
    let prefix: Vec<_> = (0..n)
        .flat_map(|i| {
            let label = n + 1 + i;
            [
                I::IfElse(S::Param(2 + 2 * n + 2 * i), label),
                I::Assign(S::Out(0), S::Param(3 + 2 * n + 2 * i)),
                I::Label(label),
            ]
        })
        .collect();
    program.splice(1..1, prefix);
    let params = 2 + 4 * n;
    let mut rng = Rng(53);
    let point = |rng: &mut Rng| -> Vec<f64> {
        let mut p = vec![rng.unit() * 2. - 1., rng.unit() * 2. - 1.];
        for _ in 0..n {
            p.push((rng.below(4) != 0) as u8 as f64);
            p.push(if rng.below(30) == 0 { 0. } else { 2. });
        }
        for _ in 0..n {
            p.push((rng.below(n) == 0) as u8 as f64);
            p.push(rng.unit() * 2. - 1.);
        }
        p
    };
    let ev = import::<DoubleFloat>(params, 1, 0, vec![], program.clone());
    let points: Vec<Vec<DoubleFloat>> = (0..61)
        .map(|_| point(&mut rng).into_iter().map(dd).collect())
        .collect();
    let stats = BytecodeEvaluator::new(&ev).unwrap().statistics();
    // A jump, a label and a selection for every overwrite, and the chain.
    assert!(stats.instructions <= 3 * n + 4 * n + 4, "{stats:?}");
    check(&ev, &points, same_bits);
    let ev = import::<C>(params, 1, 0, vec![], program);
    let points: Vec<Vec<C>> = (0..61)
        .map(|_| {
            point(&mut rng)
                .into_iter()
                .map(|x| c(x, 0.25 * x))
                .collect()
        })
        .collect();
    let stats = BytecodeEvaluator::new(&ev).unwrap().statistics();
    assert!(stats.instructions <= 2 * 3 * n + 4 * n + 4, "{stats:?}");
    check(&ev, &points, same_bits);

    // Long chains lower in linear time and space, with the instructions
    // written directly as in `shared_label_chains_are_linear`.
    let n = 3000;
    let mut ev = import::<DoubleFloat>(
        2 + 4 * n,
        1,
        0,
        vec![],
        vec![I::Assign(S::Out(0), S::Param(0))],
    );
    let out = ev.result_indices[0];
    ev.instructions = vec![(Instr::Add(out, vec![0]), ComplexPhase::Any)];
    for i in 0..n {
        let label = ev.instructions.len() + 2;
        ev.instructions.extend([
            (
                Instr::IfElse(2 + 2 * n + 2 * i, Label(label)),
                ComplexPhase::Any,
            ),
            (Instr::Add(out, vec![3 + 2 * n + 2 * i]), ComplexPhase::Any),
            (Instr::Label(Label(label)), ComplexPhase::Any),
        ]);
    }
    let end = ev.instructions.len() + 3 * n + 1;
    for i in 0..n {
        let label = ev.instructions.len() + 2;
        ev.instructions.extend([
            (Instr::IfElse(2 + 2 * i, Label(label)), ComplexPhase::Any),
            (Instr::IfElse(3 + 2 * i, Label(end)), ComplexPhase::Any),
            (Instr::Label(Label(label)), ComplexPhase::Any),
        ]);
    }
    ev.instructions.extend([
        (Instr::Add(out, vec![1]), ComplexPhase::Any),
        (Instr::Label(Label(end)), ComplexPhase::Any),
    ]);
    assert_eq!(ev.instructions.len(), end + 1);
    let mut bytecode = BytecodeEvaluator::new(&ev).unwrap();
    assert!(bytecode.statistics().instructions <= 7 * n + 4);
    // The last overwrite and the last jump to the shared label keep `v`, the
    // end of the chain writes `y`.
    let mut p = vec![dd(3.), dd(5.)];
    p.extend((0..2 * n).map(|k| dd(if k == 2 * n - 1 { 0. } else { 1. })));
    p.extend((0..2 * n).map(|k| dd(if k >= 2 * n - 2 { 7. } else { 0. })));
    let mut q = p.clone();
    q[2 * n + 1] = dd(1.);
    let points = [p, q];
    check(&ev, &points, same_bits);
    assert_eq!(evaluate_points(&mut bytecode, &points), [dd(7.), dd(5.)]);
}

/// `out = z; if a { if !b { goto p } }; t = x; p:`, then `if d { t = w }`
/// if `merged`, then `if !b { goto q }; if !c { goto l }; q: if !c { goto
/// e }; t = y; l: out = t; e:` with the parameters `a, b, c, x, y, z, d, w,
/// f`. If `reachable`, the first jump to `q` is on `f` instead of `b`. The
/// importer checks that `t` is written on every path, so the program writes
/// it first and the write is then removed.
fn edge_conditions<T: EvaluationDomain + crate::domains::float::Numeric + Clone>(
    merged: bool,
    reachable: bool,
) -> ExpressionEvaluator<T> {
    use crate::evaluate::{Instruction as I, Slot as S};

    let mut program = vec![
        I::Assign(S::Temp(0), S::Param(3)),
        I::Assign(S::Out(0), S::Param(5)),
        I::IfElse(S::Param(0), 0),
        I::IfElse(S::Param(1), 1),
        I::Label(0),
        I::Assign(S::Temp(0), S::Param(3)),
        I::Label(1),
    ];
    if merged {
        program.extend([
            I::IfElse(S::Param(6), 5),
            I::Assign(S::Temp(0), S::Param(7)),
            I::Label(5),
        ]);
    }
    program.extend([
        I::IfElse(S::Param(if reachable { 8 } else { 1 }), 2),
        I::IfElse(S::Param(2), 3),
        I::Label(2),
        I::IfElse(S::Param(2), 4),
        I::Assign(S::Temp(0), S::Param(4)),
        I::Label(3),
        I::Assign(S::Out(0), S::Temp(0)),
        I::Label(4),
    ]);
    let mut ev = import::<T>(9, 1, 1, vec![], program);
    assert!(matches!(ev.instructions[0].0, Instr::Add(..)));
    ev.instructions[0] = (Instr::Label(Label(0)), ComplexPhase::Any);
    ev
}

#[test]
fn partial_values_keep_the_conditions_of_their_edges() {
    // The lanes that reach `l` from `p` have `b != 0`, and those that skip
    // the write of `t` have `b = 0`, so `t` is written wherever `l` reads
    // it, also after the merge of `if d { t = w }`.
    for merged in [false, true] {
        let flags: Vec<[f64; 4]> = (0..16)
            .map(|k| [0, 1, 2, 3].map(|i| (k >> i & 1) as f64))
            .collect();
        // The index of the selected value in `x, y, z, w`.
        let want = |[_, fb, fc, fd]: [f64; 4]| -> usize {
            if fc != 0. {
                1
            } else if fb == 0. {
                2
            } else if merged && fd != 0. {
                3
            } else {
                0
            }
        };

        let ev = edge_conditions::<DoubleFloat>(merged, false);
        let values = [3., 5., 7., 11.];
        let points: Vec<Vec<DoubleFloat>> = flags
            .iter()
            .map(|&[fa, fb, fc, fd]| {
                [fa, fb, fc, 3., 5., 7., fd, 11., 1.]
                    .into_iter()
                    .map(dd)
                    .collect()
            })
            .collect();
        check(&ev, &points, same_bits);
        let out = evaluate_points(&mut BytecodeEvaluator::new(&ev).unwrap(), &points);
        for (f, out) in flags.iter().zip(&out) {
            assert_eq!(*out, dd(values[want(*f)]), "flags {f:?}");
        }

        let ev = edge_conditions::<C>(merged, false);
        let values = [c(3., -0.), c(5., 1.), c(7., -2.), c(11., 0.)];
        let points: Vec<Vec<C>> = flags
            .iter()
            .map(|&[fa, fb, fc, fd]| {
                vec![
                    c(fa, 0.),
                    c(0., fb),
                    c(fc, -0.),
                    values[0],
                    values[1],
                    values[2],
                    c(-0., fd),
                    values[3],
                    c(1., 0.),
                ]
            })
            .collect();
        check(&ev, &points, same_bits);
        let out = evaluate_points(&mut BytecodeEvaluator::new(&ev).unwrap(), &points);
        for (f, out) in flags.iter().zip(&out) {
            assert!(same_bits(out, &values[want(*f)]), "flags {f:?}: {out:?}");
        }
    }

    // If the lanes with `a != 0, b = 0` can reach `l` without a write of
    // `t`, they read zero.
    unwritten_edges(
        edge_conditions::<DoubleFloat>,
        edge_conditions::<C>,
        |[_, _, c, _, f]| {
            if c {
                Some(1)
            } else if !f {
                Some(2)
            } else {
                None
            }
        },
    );
}

/// Check the programs `real(merged, true)` and `complex(merged, true)` of
/// [`edge_conditions`] or [`equal_sides`] on all flags `a, b, c, d, f`,
/// where `out(flags)` is the index of the output in `x, y, z`, or `None`
/// for `t`.
fn unwritten_edges(
    real: fn(bool, bool) -> ExpressionEvaluator<DoubleFloat>,
    complex: fn(bool, bool) -> ExpressionEvaluator<C>,
    out: impl Fn([bool; 5]) -> Option<usize>,
) {
    for merged in [false, true] {
        let flags: Vec<[bool; 5]> = (0..32)
            .map(|k| [0, 1, 2, 3, 4].map(|i| k >> i & 1 == 1))
            .collect();
        let values = [3., 5., 7., 11.];
        let ev = real(merged, true);
        let points: Vec<Vec<DoubleFloat>> = flags
            .iter()
            .map(|f| {
                let flag = |i: usize| f64::from(u8::from(f[i]));
                [flag(0), flag(1), flag(2), 3., 5., 7., flag(3), 11., flag(4)]
                    .into_iter()
                    .map(dd)
                    .collect()
            })
            .collect();
        check(&ev, &points, same_bits);
        let got = evaluate_points(&mut BytecodeEvaluator::new(&ev).unwrap(), &points);
        let mut unwritten = 0;
        for (&f @ [a, b, _, d, _], got) in flags.iter().zip(&got) {
            let want = match out(f) {
                Some(i) => values[i],
                None if merged && d => values[3],
                None if a && !b => {
                    unwritten += 1;
                    0.
                }
                None => values[0],
            };
            assert_eq!(*got, dd(want), "merged {merged}, flags {f:?}");
        }
        assert!(unwritten > 0);
        let ev = complex(merged, true);
        let points: Vec<Vec<C>> = points
            .iter()
            .map(|p| p.iter().map(|&x| Complex::new(dd(-0.5) * x, x)).collect())
            .collect();
        check(&ev, &points, same_bits);
    }
}

/// `out = z; if a { if !b { goto p } }; t = x; p:`, then `if d { t = w }`
/// if `merged`, then `if !c { goto u }; t = y; goto l; u: if !a { goto l };
/// if !b { goto e }; l: out = t; e:` with the parameters `a, b, c, x, y, z,
/// d, w, f`. If `reachable`, the jump from `u` to `l` is on `f` instead of
/// `a`. The program writes `t` first and the write is then removed, as in
/// `edge_conditions`.
fn equal_sides<T: EvaluationDomain + crate::domains::float::Numeric + Clone>(
    merged: bool,
    reachable: bool,
) -> ExpressionEvaluator<T> {
    use crate::evaluate::{Instruction as I, Slot as S};

    let mut program = vec![
        I::Assign(S::Temp(0), S::Param(3)),
        I::Assign(S::Out(0), S::Param(5)),
        I::IfElse(S::Param(0), 0),
        I::IfElse(S::Param(1), 1),
        I::Label(0),
        I::Assign(S::Temp(0), S::Param(3)),
        I::Label(1),
    ];
    if merged {
        program.extend([
            I::IfElse(S::Param(6), 5),
            I::Assign(S::Temp(0), S::Param(7)),
            I::Label(5),
        ]);
    }
    program.extend([
        I::IfElse(S::Param(2), 2),
        I::Assign(S::Temp(0), S::Param(4)),
        I::Goto(3),
        I::Label(2),
        I::IfElse(S::Param(if reachable { 8 } else { 0 }), 3),
        I::IfElse(S::Param(1), 4),
        I::Label(3),
        I::Assign(S::Out(0), S::Temp(0)),
        I::Label(4),
    ]);
    let mut ev = import::<T>(9, 1, 1, vec![], program);
    assert!(matches!(ev.instructions[0].0, Instr::Add(..)));
    ev.instructions[0] = (Instr::Label(Label(0)), ComplexPhase::Any);
    ev
}

#[test]
fn equal_sides_keep_the_conditions_of_their_edges() {
    // The label `l` splits its edges on `c` and then on `a`, and both sides
    // of the split on `a` hold the same value of `t`. The lanes that skip
    // the write of `t` have `a != 0, b = 0`, while those that reach `l` from
    // `u` have `a = 0` or `b != 0`, so `t` is written wherever `l` reads it.
    // The split on `a` selects nothing.
    let selects = |ops: &[Op]| {
        ops.iter()
            .filter(|op| matches!(op, Op::Select { .. }))
            .count()
    };
    for merged in [false, true] {
        let flags: Vec<[f64; 4]> = (0..16)
            .map(|k| [0, 1, 2, 3].map(|i| (k >> i & 1) as f64))
            .collect();
        let flags = if merged { &flags[..] } else { &flags[..8] };
        // The index of the selected value in `x, y, z, w`.
        let want = |[fa, fb, fc, fd]: [f64; 4]| -> usize {
            if fc != 0. {
                1
            } else if fa != 0. && fb == 0. {
                2
            } else if merged && fd != 0. {
                3
            } else {
                0
            }
        };
        // A selection by `c`, and one by `d` if `merged`, per component.
        let joins = 1 + usize::from(merged);

        let ev = equal_sides::<DoubleFloat>(merged, false);
        let values = [3., 5., 7., 11.];
        let points: Vec<Vec<DoubleFloat>> = flags
            .iter()
            .map(|&[fa, fb, fc, fd]| {
                [fa, fb, fc, 3., 5., 7., fd, 11., 1.]
                    .into_iter()
                    .map(dd)
                    .collect()
            })
            .collect();
        check(&ev, &points, same_bits);
        let mut bytecode = BytecodeEvaluator::new(&ev).unwrap();
        assert_eq!(
            selects(&bytecode.program.ops),
            joins,
            "{:?}",
            bytecode.program.ops
        );
        let out = evaluate_points(&mut bytecode, &points);
        for (f, out) in flags.iter().zip(&out) {
            assert_eq!(*out, dd(values[want(*f)]), "flags {f:?}");
        }

        let ev = equal_sides::<C>(merged, false);
        let values = [c(3., -0.), c(5., 1.), c(7., -2.), c(11., 0.5)];
        let points: Vec<Vec<C>> = flags
            .iter()
            .map(|&[fa, fb, fc, fd]| {
                vec![
                    c(0., fa),
                    c(fb, -0.),
                    c(-0., fc),
                    values[0],
                    values[1],
                    values[2],
                    c(fd, 0.),
                    values[3],
                    c(1., 0.),
                ]
            })
            .collect();
        check(&ev, &points, same_bits);
        let mut bytecode = BytecodeEvaluator::new(&ev).unwrap();
        assert_eq!(
            selects(&bytecode.program.ops),
            2 * joins,
            "{:?}",
            bytecode.program.ops
        );
        let out = evaluate_points(&mut bytecode, &points);
        for (f, out) in flags.iter().zip(&out) {
            assert!(same_bits(out, &values[want(*f)]), "flags {f:?}: {out:?}");
        }
    }

    // If the lanes with `a != 0, b = 0` can reach `l` from `u` without a
    // write of `t`, they read zero.
    unwritten_edges(
        equal_sides::<DoubleFloat>,
        equal_sides::<C>,
        |[_, b, c, _, f]| {
            if c {
                Some(1)
            } else if f && !b {
                Some(2)
            } else {
                None
            }
        },
    );
}

/// `t = x`, then `n` independent `if c_i { t = v_i }`, then `if !g { goto
/// f }; if !h { goto z }`, `n` jumps `if !k_i { goto l }`, then `z: t = z;
/// goto l; f: if !h { goto l }; t = y; l: out = t`, with the parameters `x,
/// c_1, v_1, ..., g, h, k_1, ..., z, y`.
fn failed_decision(n: usize) -> Vec<crate::evaluate::Instruction> {
    use crate::evaluate::{Instruction as I, Slot as S};

    let (g, h, k, z, y) = (1 + 2 * n, 2 + 2 * n, 3 + 2 * n, 3 + 3 * n, 4 + 3 * n);
    let (f, zl, l) = (n, n + 1, n + 2);
    let mut program = vec![I::Assign(S::Temp(0), S::Param(0))];
    for i in 0..n {
        program.extend([
            I::IfElse(S::Param(1 + 2 * i), i),
            I::Assign(S::Temp(0), S::Param(2 + 2 * i)),
            I::Label(i),
        ]);
    }
    program.extend([I::IfElse(S::Param(g), f), I::IfElse(S::Param(h), zl)]);
    program.extend((0..n).map(|i| I::IfElse(S::Param(k + i), l)));
    program.extend([
        I::Label(zl),
        I::Assign(S::Temp(0), S::Param(z)),
        I::Goto(l),
        I::Label(f),
        I::IfElse(S::Param(h), l),
        I::Assign(S::Temp(0), S::Param(y)),
        I::Label(l),
        I::Assign(S::Out(0), S::Temp(0)),
    ]);
    program
}

#[test]
fn failed_decisions_leave_no_merges() {
    // The edges into `l` split on `g`, and then those with `g = 0` on `h`,
    // but the edges with `g != 0` disagree, so `t` is copied on every edge.
    // The merge on `h` that the split would create must not join the set of
    // the merges of `t`: every jump to `l` knows `h`, and still reuses the
    // selections of `t` at their labels.
    let n = 40;
    let params = 5 + 3 * n;
    let mut rng = Rng(71);
    let point = |rng: &mut Rng| -> Vec<f64> {
        let mut p = vec![rng.unit() * 2. - 1.];
        for _ in 0..n {
            p.push((rng.below(4) == 0) as u8 as f64);
            p.push(rng.unit() * 2. - 1.);
        }
        p.push((rng.below(3) != 0) as u8 as f64);
        p.push((rng.below(3) != 0) as u8 as f64);
        p.extend((0..n).map(|_| (rng.below(n) != 0) as u8 as f64));
        p.push(rng.unit() * 2. - 1.);
        p.push(rng.unit() * 2. - 1.);
        p
    };
    let ev = import::<DoubleFloat>(params, 1, 1, vec![], failed_decision(n));
    let points: Vec<Vec<DoubleFloat>> = (0..61)
        .map(|_| point(&mut rng).into_iter().map(dd).collect())
        .collect();
    let stats = BytecodeEvaluator::new(&ev).unwrap().statistics();
    // A jump, a label and a selection for every merge of `t`, and a jump and
    // a copy for every edge into `l`.
    assert!(stats.instructions <= 5 * n + 16, "{stats:?}");
    check(&ev, &points, same_bits);
    let ev = import::<C>(params, 1, 1, vec![], failed_decision(n));
    let points: Vec<Vec<C>> = (0..61)
        .map(|_| point(&mut rng).into_iter().map(|x| c(x, 0.5 * x)).collect())
        .collect();
    let stats = BytecodeEvaluator::new(&ev).unwrap().statistics();
    assert!(stats.instructions <= 8 * n + 16, "{stats:?}");
    check(&ev, &points, same_bits);
}

#[test]
fn copy_chains_keep_every_condition() {
    use crate::evaluate::{Instruction as I, Slot as S};

    // `if a { if !b { goto p } }; t = x; p:`, then `n` independent
    // `if d_i { if !e_i { goto l_i } }; t = w_i; l_i:`, then
    // `out = a ? y : t` and `out = d_n ? y : t`, with the parameters `a, b,
    // x, y, d_1, e_1, w_1, ...`. Every `l_i` copies `t`, and the join reads
    // it where it is written: the lanes that skip the write of `t` have
    // `a != 0`, and those that skip the write of `w_n` have `d_n != 0`.
    let n = 32;
    let params = 4 + 3 * n;
    for condition in [0, 4 + 3 * (n - 1)] {
        let mut program = vec![
            I::IfElse(S::Param(0), 0),
            I::IfElse(S::Param(1), 1),
            I::Label(0),
            I::Assign(S::Temp(0), S::Param(2)),
            I::Label(1),
        ];
        for i in 0..n {
            program.extend([
                I::IfElse(S::Param(4 + 3 * i), 2 + 2 * i),
                I::IfElse(S::Param(5 + 3 * i), 3 + 2 * i),
                I::Label(2 + 2 * i),
                I::Assign(S::Temp(0), S::Param(6 + 3 * i)),
                I::Label(3 + 2 * i),
            ]);
        }
        program.push(I::Join(
            S::Out(0),
            S::Param(condition),
            S::Param(3),
            S::Temp(0),
        ));
        let mut rng = Rng(73);
        let points: Vec<Vec<DoubleFloat>> = (0..41)
            .map(|k| {
                (0..params)
                    .map(|i| match i {
                        0 => dd((k % 3 == 0) as u8 as f64),
                        1 => dd((k % 5 < 2) as u8 as f64),
                        _ if i >= 4 && i % 3 != 0 => dd((rng.below(3) == 0) as u8 as f64),
                        _ => rng.dd(-1., 1.),
                    })
                    .collect()
            })
            .collect();
        let ev = import::<DoubleFloat>(params, 1, 1, vec![], program.clone());
        check(&ev, &points, same_bits);
        let ev = import::<C>(params, 1, 1, vec![], program);
        let points: Vec<Vec<C>> = points
            .iter()
            .map(|p| p.iter().map(|&x| Complex::new(x, dd(0.75) * x)).collect())
            .collect();
        check(&ev, &points, same_bits);
    }
}

#[test]
fn unrelated_merges_keep_selections_reusable() {
    use crate::evaluate::{Instruction as I, Slot as S};

    // `merges_before_shared_labels_are_selected_once` with an unrelated
    // `other = x; if g { other = v }` first and the shared label chain in
    // `if g { ... }`, with the parameters `g, v` after the others. The
    // condition of the merge of `other` is known on every jump to the
    // shared label, which still reuses the selections of `out`.
    let n = 50;
    let (g, v) = (2 + 4 * n, 3 + 4 * n);
    let (other, skip) = (2 * n + 1, 2 * n + 2);
    let mut program = shared_label_chain(n);
    let mut prefix = vec![
        I::Assign(S::Out(1), S::Param(0)),
        I::IfElse(S::Param(g), other),
        I::Assign(S::Out(1), S::Param(v)),
        I::Label(other),
    ];
    prefix.extend((0..n).flat_map(|i| {
        let label = n + 1 + i;
        [
            I::IfElse(S::Param(2 + 2 * n + 2 * i), label),
            I::Assign(S::Out(0), S::Param(3 + 2 * n + 2 * i)),
            I::Label(label),
        ]
    }));
    prefix.push(I::IfElse(S::Param(g), skip));
    program.splice(1..1, prefix);
    program.push(I::Label(skip));
    let params = 4 + 4 * n;
    let mut rng = Rng(59);
    let point = |rng: &mut Rng| -> Vec<f64> {
        let mut p = vec![rng.unit() * 2. - 1., rng.unit() * 2. - 1.];
        for _ in 0..n {
            p.push((rng.below(4) != 0) as u8 as f64);
            p.push(if rng.below(30) == 0 { 0. } else { 2. });
        }
        for _ in 0..n {
            p.push((rng.below(n) == 0) as u8 as f64);
            p.push(rng.unit() * 2. - 1.);
        }
        p.push((rng.below(5) != 0) as u8 as f64);
        p.push(rng.unit() * 2. - 1.);
        p
    };
    let ev = import::<DoubleFloat>(params, 2, 0, vec![], program.clone());
    let points: Vec<Vec<DoubleFloat>> = (0..61)
        .map(|_| point(&mut rng).into_iter().map(dd).collect())
        .collect();
    let stats = BytecodeEvaluator::new(&ev).unwrap().statistics();
    // As in `merges_before_shared_labels_are_selected_once`, and the
    // branches on `g`.
    assert!(stats.instructions <= 3 * n + 4 * n + 12, "{stats:?}");
    check(&ev, &points, same_bits);
    let ev = import::<C>(params, 2, 0, vec![], program);
    let points: Vec<Vec<C>> = (0..61)
        .map(|_| {
            point(&mut rng)
                .into_iter()
                .map(|x| c(x, -0.75 * x))
                .collect()
        })
        .collect();
    let stats = BytecodeEvaluator::new(&ev).unwrap().statistics();
    assert!(stats.instructions <= 2 * 3 * n + 4 * n + 16, "{stats:?}");
    check(&ev, &points, same_bits);
}

#[test]
fn long_merge_chains_lower_linearly() {
    use crate::evaluate::{Instruction as I, Slot as S};

    // `if a { if !b { goto p } }; t = x; p:`, then `n` independent
    // `if c_i { t = v_i }`, then `out = a ? y : t`, with the parameters
    // `a, b, x, y, c_1, v_1, ...`. The join reads `t` where it is written,
    // through a chain of merges whose length grows with `n`.
    let program = |n: usize| {
        let mut program = vec![
            I::IfElse(S::Param(0), 0),
            I::IfElse(S::Param(1), 1),
            I::Label(0),
            I::Assign(S::Temp(0), S::Param(2)),
            I::Label(1),
        ];
        for i in 1..=n {
            program.push(I::IfElse(S::Param(2 + 2 * i), 1 + i));
            program.push(I::Assign(S::Temp(0), S::Param(3 + 2 * i)));
            program.push(I::Label(1 + i));
        }
        program.push(I::Join(S::Out(0), S::Param(0), S::Param(3), S::Temp(0)));
        program
    };
    let n = 100;
    let params = 4 + 2 * n;
    let mut rng = Rng(67);
    let points: Vec<Vec<DoubleFloat>> = (0..41)
        .map(|k| {
            (0..params)
                .map(|i| match i {
                    0 => dd((k % 3 != 0) as u8 as f64),
                    1 => dd((k % 5 < 2) as u8 as f64),
                    _ if i >= 4 && i % 2 == 0 => dd((rng.below(40) == 0) as u8 as f64),
                    _ => rng.dd(-1., 1.),
                })
                .collect()
        })
        .collect();
    let ev = import::<DoubleFloat>(params, 1, 1, vec![], program(n));
    check(&ev, &points, same_bits);
    let ev = import::<C>(params, 1, 1, vec![], program(n));
    let points: Vec<Vec<C>> = points
        .iter()
        .map(|p| p.iter().map(|&x| Complex::new(x, dd(-0.25) * x)).collect())
        .collect();
    check(&ev, &points, same_bits);

    // Long chains lower in linear time and space. The importer does not
    // scale to them, so the instructions are written directly.
    let n = 5000;
    let mut ev = import::<DoubleFloat>(4 + 2 * n, 1, 1, vec![], program(1));
    let (Instr::Add(t, _), _) = ev.instructions[3] else {
        unreachable!()
    };
    let out = ev.result_indices[0];
    ev.instructions.truncate(5);
    for i in 1..=n {
        let label = ev.instructions.len() + 2;
        ev.instructions.extend([
            (Instr::IfElse(2 + 2 * i, Label(label)), ComplexPhase::Any),
            (Instr::Add(t, vec![3 + 2 * i]), ComplexPhase::Any),
            (Instr::Label(Label(label)), ComplexPhase::Any),
        ]);
    }
    ev.instructions
        .push((Instr::Join(out, 0, 3, t), ComplexPhase::Any));
    let mut bytecode = BytecodeEvaluator::new(&ev).unwrap();
    assert!(bytecode.statistics().instructions <= 4 * n + 16);
    let mut p: Vec<DoubleFloat> = [0., 1., 3., 5.].into_iter().map(dd).collect();
    p.extend((0..2 * n).map(|k| {
        dd(if k % 2 == 1 {
            7.
        } else if k == 2 * n - 4 {
            1.
        } else {
            0.
        })
    }));
    let mut q = p.clone();
    q[0] = dd(1.);
    let points = [p, q];
    check(&ev, &points, same_bits);
    assert_eq!(evaluate_points(&mut bytecode, &points), [dd(7.), dd(5.)]);
}

#[test]
fn skipped_writes_are_read_where_written() {
    use crate::evaluate::{Instruction as I, Slot as S};

    // `out = z; if a { if !b { goto p } }; t = x; p: if !a { goto l }; if !b
    // { goto e }; l: out = t; e:` with the parameters `a, b, x, z`: the
    // lanes that skip the write of `t` have `a != 0, b = 0` and jump to
    // `e`, so `l` only reads `t` where it is written. The importer accepts
    // the program.
    let program = vec![
        I::Assign(S::Out(0), S::Param(3)),
        I::IfElse(S::Param(0), 0),
        I::IfElse(S::Param(1), 1),
        I::Label(0),
        I::Assign(S::Temp(0), S::Param(2)),
        I::Label(1),
        I::IfElse(S::Param(0), 2),
        I::IfElse(S::Param(1), 3),
        I::Label(2),
        I::Assign(S::Out(0), S::Temp(0)),
        I::Label(3),
    ];
    let flags = [(0., 0.), (0., 1.), (1., 0.), (1., 1.), (-0., 2.), (2., -0.)];
    let ev = import::<DoubleFloat>(4, 1, 1, vec![], program.clone());
    let points: Vec<Vec<DoubleFloat>> = flags
        .iter()
        .map(|&(a, b)| vec![dd(a), dd(b), dd(3.), dd(7.)])
        .collect();
    check(&ev, &points, same_bits);
    let out = evaluate_points(&mut BytecodeEvaluator::new(&ev).unwrap(), &points);
    assert_eq!(out, [3., 3., 7., 3., 3., 7.].map(dd));
    let ev = import::<C>(4, 1, 1, vec![], program);
    let (x, z) = (c(3., -0.), c(-0., 7.));
    let points: Vec<Vec<C>> = flags
        .iter()
        .map(|&(a, b)| vec![c(a, -0.), c(-0., b), x, z])
        .collect();
    check(&ev, &points, same_bits);
    let out = evaluate_points(&mut BytecodeEvaluator::new(&ev).unwrap(), &points);
    assert!(
        out.iter()
            .zip([x, x, z, x, x, z])
            .all(|(a, b)| same_bits(a, &b)),
        "{out:?}"
    );
}

#[test]
fn equal_sides_create_no_merges() {
    use crate::evaluate::{Instruction as I, Slot as S};

    // `t = x`, then `n` independent `if c_i { t = v_i }`, then `if !g { goto
    // u }; t = y; goto l; u: if !h { goto l }; l:`, then `out_i = h ? t :
    // z_i` for every `i`, with the parameters `x, c_1, v_1, ..., g, y, h,
    // z_1, ...`. Both sides of the split of `l` on `h` hold the merge of
    // `t`, which needs no merge on `h`, so the joins on `h` reuse the
    // selections of `t` at their labels.
    let n = 200;
    let (g, y, h, z) = (1 + 2 * n, 2 + 2 * n, 3 + 2 * n, 4 + 2 * n);
    let (u, l) = (n, n + 1);
    let mut program = vec![I::Assign(S::Temp(0), S::Param(0))];
    for i in 0..n {
        program.extend([
            I::IfElse(S::Param(1 + 2 * i), i),
            I::Assign(S::Temp(0), S::Param(2 + 2 * i)),
            I::Label(i),
        ]);
    }
    program.extend([
        I::IfElse(S::Param(g), u),
        I::Assign(S::Temp(0), S::Param(y)),
        I::Goto(l),
        I::Label(u),
        I::IfElse(S::Param(h), l),
        I::Label(l),
    ]);
    program.extend((0..n).map(|i| I::Join(S::Out(i), S::Param(h), S::Temp(0), S::Param(z + i))));
    let params = z + n;
    let mut rng = Rng(79);
    let point = |rng: &mut Rng| -> Vec<f64> {
        let mut p = vec![rng.unit() * 2. - 1.];
        for _ in 0..n {
            p.push((rng.below(n / 4) == 0) as u8 as f64);
            p.push(rng.unit() * 2. - 1.);
        }
        p.push((rng.below(2) == 0) as u8 as f64);
        p.push(rng.unit() * 2. - 1.);
        p.push((rng.below(2) == 0) as u8 as f64);
        p.extend((0..n).map(|_| rng.unit() * 2. - 1.));
        p
    };
    let ev = import::<DoubleFloat>(params, n, 1, vec![], program.clone());
    let points: Vec<Vec<DoubleFloat>> = (0..41)
        .map(|_| point(&mut rng).into_iter().map(dd).collect())
        .collect();
    let stats = BytecodeEvaluator::new(&ev).unwrap().statistics();
    // A jump, a label and a selection for every overwrite, a selection for
    // every join, and the branches on `g` and `h`.
    assert!(stats.instructions <= 4 * n + 16, "{stats:?}");
    check(&ev, &points, same_bits);
    let ev = import::<C>(params, n, 1, vec![], program);
    let points: Vec<Vec<C>> = (0..41)
        .map(|_| point(&mut rng).into_iter().map(|x| c(x, 0.5 * x)).collect())
        .collect();
    let stats = BytecodeEvaluator::new(&ev).unwrap().statistics();
    assert!(stats.instructions <= 6 * n + 16, "{stats:?}");
    check(&ev, &points, same_bits);
}
