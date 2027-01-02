//! Compare the bytecode evaluator with the scalar evaluator in double-double
//! precision on large synthetic complex evaluators with real parameters.
//!
//! ```sh
//! cargo bench --bench bytecode_evaluator -- [WIDTH:LAYERS:BINARY ...]
//! ```
//!
//! Each `WIDTH:LAYERS:BINARY` triple builds a layered DAG of `LAYERS` layers
//! with `WIDTH` nodes each, where `BINARY` percent of the nodes combine two
//! nodes of the previous layer and the others combine one node with a
//! parameter. Pin the process to one core (for example with `taskset -c 2`)
//! for stable timings. The variants run interleaved and the median time per
//! batch is reported. `BYTECODE_BENCH_BATCH` sets the number of points per
//! batch (64) and `BYTECODE_BENCH_SECONDS` the time per variant (1.5).

use std::{
    hint::black_box,
    time::{Duration, Instant},
};

use symbolica::{
    atom::{Atom, AtomCore},
    domains::{
        float::{Complex, DoubleFloat},
        rational::Rational,
    },
    evaluate::{
        BytecodeEvaluator, BytecodeKernel, BytecodeOptions, ComplexEvaluatorSettings,
        ExpressionEvaluator,
    },
    parse, symbol,
};

type C = Complex<DoubleFloat>;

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

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 * f64::EPSILON / 2.
    }
}

/// A layered DAG over real parameters in `[0.5, 1]` with complex
/// coefficients of modulus at most one. Every operation maps the unit disk
/// into itself, so that magnitudes stay of order one. The outputs sum groups
/// of the last layer.
fn synthetic(n_params: usize, case: &Case, n_out: usize, seed: u64) -> Vec<Atom> {
    let mut rng = Rng(seed);
    let params: Vec<Atom> = (0..n_params)
        .map(|i| Atom::var(symbol!(&format!("p{i}"))))
        .collect();
    let coefficients: Vec<Atom> = ["(3+4𝑖)/5", "(5-12𝑖)/13", "(8+15𝑖)/17", "1/2", "2/3", "-3/4"]
        .iter()
        .map(|c| parse!(*c))
        .collect();
    let half = Atom::num(Rational::from((1, 2)));
    let two = Atom::num(2);

    let width = case.width;
    let mut previous: Vec<Atom> = (0..width).map(|i| params[i % n_params].clone()).collect();
    for _ in 0..case.layers {
        let mut layer = Vec::with_capacity(width);
        for a in &previous {
            let p = &params[rng.below(n_params)];
            let c = &coefficients[rng.below(coefficients.len())];
            let node = if rng.below(100) < case.binary {
                let b = &previous[rng.below(width)];
                match rng.below(4) {
                    0 => a * b * c,
                    1 => (a + b) * &half,
                    2 => (a * p + b * c) * &half,
                    _ => (a * a * c + b) * &half,
                }
            } else {
                match rng.below(10) {
                    0..=3 => a * p * c,
                    4..=6 => (a + p) * c * &half,
                    7..=8 => a * a * p * c * &half,
                    _ => (&two + a).pow(Atom::num(-1)),
                }
            };
            layer.push(node);
        }
        previous = layer;
    }

    let group = width.div_ceil(n_out);
    previous
        .chunks(group)
        .map(|chunk| chunk.iter().fold(Atom::num(0), |sum, node| sum + node))
        .collect()
}

struct Case {
    width: usize,
    layers: usize,
    binary: usize,
}

fn parse_cases() -> Vec<Case> {
    let args: Vec<String> = std::env::args()
        .skip(1)
        .filter(|a| a.contains(':') && !a.starts_with('-'))
        .collect();
    let specs: Vec<String> = if args.is_empty() {
        [
            "750:8:50",
            "1500:8:50",
            "2000:30:15",
            "2000:60:10",
            "3000:60:10",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect()
    } else {
        args
    };
    specs
        .iter()
        .map(|s| {
            let v: Vec<usize> = s.split(':').map(|x| x.parse().unwrap()).collect();
            Case {
                width: v[0],
                layers: v[1],
                binary: v.get(2).copied().unwrap_or(100),
            }
        })
        .collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn relative_difference(a: &C, b: &C) -> f64 {
    let d = (a.re - b.re).into_inner().hi().abs() + (a.im - b.im).into_inner().hi().abs();
    let s = b.re.into_inner().hi().abs() + b.im.into_inner().hi().abs();
    d / s.max(1e-300)
}

fn main() {
    const N_PARAMS: usize = 16;
    const N_OUT: usize = 32;
    let batch: usize = std::env::var("BYTECODE_BENCH_BATCH")
        .ok()
        .and_then(|b| b.parse().ok())
        .unwrap_or(64);
    let target = Duration::from_secs_f64(
        std::env::var("BYTECODE_BENCH_SECONDS")
            .ok()
            .and_then(|b| b.parse().ok())
            .unwrap_or(1.5),
    );

    let kernels: Vec<BytecodeKernel> = [
        BytecodeKernel::Portable,
        BytecodeKernel::Avx2,
        BytecodeKernel::Avx2x2,
    ]
    .into_iter()
    .filter(|k| k.is_available())
    .collect();
    println!(
        "batch {batch}, kernels {kernels:?}, {} parameters (real), up to {N_OUT} outputs",
        N_PARAMS
    );

    let mut rng = Rng(42);
    let points: Vec<C> = (0..batch * N_PARAMS)
        .map(|_| {
            Complex::new(
                DoubleFloat::from(0.5 + 0.5 * rng.unit()),
                DoubleFloat::from(0.),
            )
        })
        .collect();

    for case in parse_cases() {
        let t = Instant::now();
        let exprs = synthetic(N_PARAMS, &case, N_OUT, 7);
        let n_out = exprs.len();
        let params: Vec<Atom> = (0..N_PARAMS)
            .map(|i| Atom::var(symbol!(&format!("p{i}"))))
            .collect();
        let exact = Atom::evaluator_multiple(&exprs, &params)
            .horner_iterations(0)
            .build()
            .unwrap();
        let build_time = t.elapsed();
        let mut ev: ExpressionEvaluator<C> =
            exact.map_coeff(&|c| Complex::new(DoubleFloat::from(&c.re), DoubleFloat::from(&c.im)));
        let complex_ev = ev.clone();
        let all: Vec<usize> = (0..N_PARAMS).collect();
        ev.set_real_params(&all, ComplexEvaluatorSettings::default())
            .unwrap();

        let real_options = BytecodeOptions::default().with_real_params(all);
        let cases = [
            ("real params", &ev, real_options),
            ("complex params", &complex_ev, BytecodeOptions::default()),
        ];
        for (label, ev, options) in cases {
            let t = Instant::now();
            let mut bytecode = BytecodeEvaluator::with_options(ev, &options).unwrap();
            let lowering = t.elapsed();
            let stats = bytecode.statistics();
            let instructions = stats.source_instructions as f64;

            // Reference results and accuracy.
            let mut scalar_scratch = ev.new_scratch();
            let mut reference =
                vec![Complex::new(DoubleFloat::from(0.), DoubleFloat::from(0.)); batch * n_out];
            for b in 0..batch {
                ev.evaluate_with(
                    &mut scalar_scratch,
                    &points[b * N_PARAMS..(b + 1) * N_PARAMS],
                    &mut reference[b * n_out..(b + 1) * n_out],
                );
            }
            let mut out = reference.clone();
            let mut worst = 0f64;
            for &k in &kernels {
                bytecode.set_kernel(k).unwrap();
                bytecode.evaluate_batch(batch, &points, &mut out).unwrap();
                for (a, b) in out.iter().zip(&reference) {
                    // `f64::max` ignores NaN, which would hide a NaN result.
                    let d = relative_difference(a, b);
                    assert!(d.is_finite(), "{label}, {k:?}: {a:?} vs {b:?}");
                    worst = worst.max(d);
                }
            }

            // Interleaved timing.
            let mut scratches: Vec<_> = kernels
                .iter()
                .map(|&k| {
                    bytecode.set_kernel(k).unwrap();
                    (bytecode.clone(), bytecode.new_scratch())
                })
                .collect();
            let mut times: Vec<Vec<f64>> = vec![Vec::new(); kernels.len() + 1];
            let start = Instant::now();
            let mut rounds = 0;
            while rounds < 3
                || (start.elapsed() < target * (kernels.len() as u32 + 1) && rounds < 200)
            {
                let t = Instant::now();
                for b in 0..batch {
                    ev.evaluate_with(
                        &mut scalar_scratch,
                        black_box(&points[b * N_PARAMS..(b + 1) * N_PARAMS]),
                        &mut out[b * n_out..(b + 1) * n_out],
                    );
                }
                times[0].push(t.elapsed().as_secs_f64());
                black_box(&out);
                for (i, (bc, scratch)) in scratches.iter_mut().enumerate() {
                    let t = Instant::now();
                    bc.evaluate_batch_with(scratch, batch, black_box(&points), &mut out)
                        .unwrap();
                    times[i + 1].push(t.elapsed().as_secs_f64());
                    black_box(&out);
                }
                rounds += 1;
            }
            let ns: Vec<f64> = times
                .into_iter()
                .map(|t| median(t) * 1e9 / batch as f64 / instructions)
                .collect();

            println!(
                "\n{}x{}:{} ({label}): {} source instructions -> {} bytecode instructions, {} calls, {} slots, scratch {:.1} KiB per {}-point block; build {:.2?}, lowering {:.2?}; {} rounds; max relative difference {:.1e}",
                case.width,
                case.layers,
                case.binary,
                stats.source_instructions,
                stats.instructions,
                stats.calls,
                stats.slots,
                stats.scratch_bytes as f64 / 1024.,
                if kernels.contains(&BytecodeKernel::Avx2x2) {
                    8
                } else {
                    4
                },
                build_time,
                lowering,
                rounds,
                worst,
            );
            println!("  {:<10} {:>8.3} ns/instr/point", "scalar", ns[0]);
            for (k, t) in kernels.iter().zip(&ns[1..]) {
                println!(
                    "  {:<10} {:>8.3} ns/instr/point  {:>5.2}x",
                    format!("{k:?}"),
                    t,
                    ns[0] / t
                );
            }
        }
    }
}
