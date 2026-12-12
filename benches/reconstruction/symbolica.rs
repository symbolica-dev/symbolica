use std::{
    env, fs,
    sync::Arc,
    time::{Duration, Instant},
};
use symbolica::{
    domains::{
        finite_field::{ToFiniteField, Zp64LaneElement, Zp64Lanes},
        float::Complex,
    },
    evaluate::{EvaluationError, ExpressionEvaluator},
    poly::reconstruction::{BlackBox, Reconstructor},
    prelude::*,
};

const CHECK_PRIME: u64 = 2305843009213693951;
type Element = FiniteFieldElement<u64>;

fn probe<R: Ring>(
    ev: &mut ExpressionEvaluator<R::Element>,
    field: &R,
    point: &[R::Element],
) -> Option<R::Element> {
    let mut out = [field.zero()];
    match ev.try_evaluate_in_ring(point, &mut out, field) {
        Ok(()) => Some(out[0].clone()),
        Err(EvaluationError::EvaluationFailed { .. }) => None, // Non-invertible denominator.
        Err(error) => panic!("{error:?}"),
    }
}

fn time_lanes<const N: usize>(
    base: &ExpressionEvaluator<Complex<Rational>>,
    check: &Zp64,
    points: &[Vec<Element>],
    start: Instant,
    values: &mut Vec<u64>,
) -> (Duration, Duration) {
    let ring = Zp64Lanes::<N>::from_field(check.clone());
    let mut ev = base.clone().map_to_ring(&ring).unwrap();
    let mut args = vec![ring.zero(); base.get_input_len()];
    let setup = start.elapsed();
    let eval_start = Instant::now();
    for group in points.chunks(N) {
        for (v, arg) in args.iter_mut().enumerate() {
            *arg = Zp64LaneElement::from_lanes(std::array::from_fn(|i| {
                group[i.min(group.len() - 1)][v]
            }));
        }
        let result = probe(&mut ev, &ring, &args).expect("pole at check point");
        values.extend((0..group.len()).map(|i| check.from_element(&result.lane(i))));
    }
    let elapsed = eval_start.elapsed();
    eprintln!("{N}-lane backend {}", Zp64Lanes::<N>::BACKEND);
    (setup, elapsed)
}

fn reconstruct_lanes<const N: usize>(
    rec: &mut Reconstructor<RationalPolynomial<IntegerRing, u16>>,
    base: &ExpressionEvaluator<Complex<Rational>>,
) -> RationalPolynomial<IntegerRing, u16> {
    let mut last = None;
    let mut cached = None;
    rec.reconstruct(BlackBox::batched(|batch| {
        if last != Some(batch.prime()) {
            let ring = Zp64Lanes::<N>::from_field(batch.field().clone());
            cached = Some(base.clone().map_to_ring(&ring).unwrap());
            last = Some(batch.prime());
        }
        let ev = cached.as_mut().unwrap();
        batch.evaluate_lanes::<N>(|ring, args| probe(ev, ring, args))
    }))
    .expect("reconstruction")
}

fn main() {
    let args: Vec<_> = env::args().skip(1).collect();
    let [mode, input, points_file, names @ ..] = &args[..] else {
        panic!("mode input points vars...");
    };
    let check = Zp64::new(CHECK_PRIME);
    let points: Vec<Vec<_>> = fs::read_to_string(points_file)
        .unwrap()
        .lines()
        .map(|row| {
            let point: Vec<_> = row
                .split_whitespace()
                .map(|v| check.to_element(v.parse().unwrap()))
                .collect();
            assert_eq!(point.len(), names.len());
            point
        })
        .collect();
    assert!(!points.is_empty());

    let start = Instant::now();
    let symbols: Vec<_> = names.iter().map(|s| symbol!(s.as_str())).collect();
    let params: Vec<_> = symbols.iter().map(|s| s.to_atom()).collect();
    let src = fs::read_to_string(input).unwrap();
    let expr = parse!(src.trim().trim_end_matches(';'));
    let base = expr
        .evaluator(&params)
        .direct_translation(true)
        .build()
        .unwrap();
    let (setup, elapsed, probes, primes);
    let mut values = Vec::with_capacity(points.len());
    if mode == "eval4" || mode == "eval8" {
        (setup, elapsed) = if mode == "eval4" {
            time_lanes::<4>(&base, &check, &points, start, &mut values)
        } else {
            time_lanes::<8>(&base, &check, &points, start, &mut values)
        };
        probes = points.len();
        primes = 1;
    } else if mode == "eval" {
        let mut ev = base.map_to_ring(&check).unwrap();
        setup = start.elapsed();
        let eval_start = Instant::now();
        for point in &points {
            values.push(
                check.from_element(&probe(&mut ev, &check, point).expect("pole at check point")),
            );
        }
        elapsed = eval_start.elapsed();
        probes = points.len();
        primes = 1;
    } else {
        let vars: Arc<Vec<PolyVariable>> = Arc::new(symbols.into_iter().map(Into::into).collect());
        setup = start.elapsed();
        let rec_start = Instant::now();
        let mut rec = Reconstructor::new(&Z, vars).cores(1);
        let template = &base;
        let mut last = None;
        let mut cached = None;
        let result = match mode.as_str() {
            "automatic8" => reconstruct_lanes::<8>(&mut rec, template),
            "automatic4" => reconstruct_lanes::<4>(&mut rec, template),
            "automatic" => rec
                .reconstruct(move |f: &Zp64, x: &[Element]| {
                    if last != Some(f.get_prime()) {
                        cached = Some(template.clone().map_to_ring(f).unwrap());
                        last = Some(f.get_prime());
                    }
                    probe(cached.as_mut().unwrap(), f, x)
                })
                .expect("reconstruction"),
            _ => panic!("unknown Symbolica mode {mode}"),
        };
        elapsed = rec_start.elapsed();
        probes = rec.stats().probes;
        primes = rec.stats().primes;
        eprintln!("STATS {:?}", rec.stats());
        assert!(!rec.stats().used_primes.contains(&CHECK_PRIME));
        let num = result
            .numerator
            .map_coeff(|c| c.to_finite_field(&check), check.clone());
        let den = result
            .denominator
            .map_coeff(|c| c.to_finite_field(&check), check.clone());
        let mut ev = base.map_to_ring(&check).unwrap();
        for point in &points {
            let v = check.div(&num.replace_all(point), &den.replace_all(point));
            assert_eq!(
                Some(v),
                probe(&mut ev, &check, point),
                "wrong reconstruction"
            );
            values.push(check.from_element(&v));
        }
    }
    fs::write(
        "values.txt",
        values.iter().map(|v| format!("{v}\n")).collect::<String>(),
    )
    .unwrap();
    println!(
        "RESULT {} {} {probes} {primes}",
        setup.as_secs_f64(),
        elapsed.as_secs_f64()
    );
}
