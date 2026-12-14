//! Rational numbers from their values modulo primes: `Rational::reconstruct`
//! and `Reconstructor<Rational>`.
use crate::common::*;
use std::convert::Infallible;
use symbolica::{
    domains::integer::Integer,
    poly::reconstruction::{BlackBox, OracleValue},
};

/// `x` modulo the prime of `field`, `None` where its denominator vanishes.
fn modulo(x: &Rational, field: &Zp64) -> Option<Element> {
    let den = x.denominator_ref().to_finite_field(field);
    (!field.is_zero(&den)).then(|| field.div(&x.numerator_ref().to_finite_field(field), &den))
}

/// `-3^400 / 7^150`, which needs about 18 primes.
fn large() -> Rational {
    Rational::from((-Integer::from(3).pow(400), Integer::from(7).pow(150)))
}

/// The first `count` primes of the sequence of a number.
fn first_primes(count: usize) -> Vec<u64> {
    PrimeIteratorU64::new(1 << 61).take(count).collect()
}

#[test]
fn a_number_costs_one_call_per_image_and_one_check() {
    for x in [
        Rational::zero(),
        Rational::from(-1),
        Rational::from((59, 21)),
        Rational::from((-5, 4)),
        large(),
    ] {
        let mut reconstructor = Rational::reconstructor();
        let result = reconstructor.reconstruct(|field, p| {
            assert!(p.is_empty());
            modulo(&x, field)
        });
        assert_eq!(result, Ok(x.clone()));
        let stats = reconstructor.stats();
        assert_eq!(stats.probes, stats.successful_images + 1, "{x}");
        assert_eq!(stats.used_primes, first_primes(stats.probes));
        assert_eq!(stats.unused_probes, 0);
        assert_eq!(reconstructor.output_stats()[0].probes, stats.probes);
    }
    let mut reconstructor = Rational::reconstructor();
    reconstructor
        .reconstruct(|field, _| modulo(&large(), field))
        .unwrap();
    assert!(reconstructor.stats().probes > 15);
}

#[test]
fn numbers_share_their_primes() {
    let xs = [large(), Rational::zero(), Rational::from((-1, 3))];
    let mut reconstructor = Rational::reconstructor();
    let results = reconstructor
        .reconstruct_multiple(|field, _| xs.iter().map(|x| modulo(x, field)).collect::<Vec<_>>())
        .unwrap();
    for (result, x) in results.into_iter().zip(&xs) {
        assert_eq!(result.as_ref(), Ok(x));
    }
    // Each number does what it does alone; the call reads the primes of the
    // costliest one.
    for (x, stats) in xs.iter().zip(reconstructor.output_stats()) {
        let mut alone = Rational::reconstructor();
        alone.reconstruct(|field, _| modulo(x, field)).unwrap();
        assert_eq!(stats, &alone.output_stats()[0]);
    }
    assert_eq!(
        reconstructor.stats().probes,
        reconstructor.output_stats()[0].probes
    );
    assert_eq!(reconstructor.output_stats()[1].probes, 2);
    for cores in [1, 8] {
        let mut reconstructor = Rational::reconstructor().cores(cores);
        let none = reconstructor.reconstruct_multiple(|_, _| Vec::<Option<Element>>::new());
        assert_eq!(none, Ok(Vec::new()));
    }
}

#[test]
fn cores_and_lookahead_change_only_the_calls_ahead() {
    let xs = [large(), Rational::from((7, 9)), Rational::from(-12)];
    let values = |field: &Zp64| {
        // Uneven call times shuffle the order in which the threads answer.
        std::thread::sleep(Duration::from_micros(field.get_prime() % 7 * 30));
        xs.iter().map(|x| modulo(x, field)).collect::<Vec<_>>()
    };
    let run = |cores: usize, lookahead: Lookahead| {
        let calls = Calls::new();
        let mut reconstructor = Rational::reconstructor()
            .cores(cores)
            .lookahead(lookahead)
            .max_time(safety_net());
        let results = reconstructor.reconstruct_multiple(|field, _| {
            calls.add();
            values(field)
        });
        assert_eq!(calls.get(), reconstructor.stats().probes);
        (results, reconstructor)
    };
    let (expected, serial) = run(1, Lookahead::Certain);
    let read = serial.stats().probes;
    assert!(read > 15);
    for cores in [1, 2, 8] {
        for lookahead in [Lookahead::None, Lookahead::Certain, Lookahead::Speculative] {
            let (results, reconstructor) = run(cores, lookahead);
            assert_eq!(results, expected, "{cores} {lookahead:?}");
            assert_eq!(reconstructor.output_stats(), serial.output_stats());
            let stats = reconstructor.stats();
            let threads = if LicenseManager::max_threads(cores) > 1 {
                cores
            } else {
                1
            };
            let evaluated = match lookahead {
                _ if threads == 1 => read,
                Lookahead::None => read,
                Lookahead::Certain => read.div_ceil(threads) * threads,
                _ => read + threads - 1,
            };
            assert_eq!(stats.probes, evaluated, "{cores} {lookahead:?}");
            assert_eq!(stats.unused_probes, evaluated - read);
            assert_eq!(stats.used_primes, first_primes(evaluated));
        }
    }
}

#[test]
fn unusable_primes_and_missing_values_are_skipped() {
    let skipped = first_primes(3);
    for cores in [1, 4] {
        let mut reconstructor = Rational::reconstructor().cores(cores);
        let results = reconstructor
            .reconstruct_multiple(|field, _| {
                let prime = field.get_prime();
                if prime == skipped[0] {
                    return OracleValue::UnusablePrime;
                }
                // The second number has no value at the third prime.
                let second = (prime != skipped[2]).then(|| field.to_element(5));
                OracleValue::Value(vec![modulo(&Rational::from((2, 3)), field), second])
            })
            .unwrap();
        assert_eq!(results[0], Ok((2, 3).into()));
        assert_eq!(results[1], Ok(5.into()));
        assert_eq!(reconstructor.stats().unusable_primes, 1);
        let second = &reconstructor.output_stats()[1];
        assert_eq!((second.unusable_primes, second.poles), (1, 1));
        // An unusable prime, an image, a pole and the check.
        assert_eq!(second.probes, 4);
    }
}

#[test]
fn an_oracle_error_ends_the_call() {
    let fails_at = first_primes(2)[1];
    for cores in [1, 8] {
        let mut reconstructor = Rational::reconstructor().cores(cores);
        let result = reconstructor.reconstruct(|field, _| {
            if field.get_prime() == fails_at {
                return Err("cancelled");
            }
            Ok(modulo(&large(), field))
        });
        assert_eq!(result, Err(ReconstructionError::Oracle("cancelled")));
        assert_eq!(reconstructor.output_stats()[0].probes, 2);
    }
}

#[test]
fn max_primes_and_max_probes_bound_the_calls() {
    for cores in [1, 8] {
        let mut reconstructor = Rational::reconstructor().cores(cores).max_primes(5);
        let result = reconstructor.reconstruct(|field, _| modulo(&large(), field));
        assert_eq!(result, Err(ReconstructionError::PrimeLimit));
        assert_eq!(reconstructor.stats().primes, 5);
    }
    // The primes evaluated ahead stop at `max_probes` as well.
    for lookahead in [Lookahead::None, Lookahead::Certain, Lookahead::Speculative] {
        let calls = Calls::new();
        let mut reconstructor = Rational::reconstructor()
            .cores(8)
            .lookahead(lookahead)
            .max_probes(5);
        let result = reconstructor.reconstruct(|field, _| {
            calls.add();
            modulo(&large(), field)
        });
        assert_eq!(result, Err(ReconstructionError::ProbeLimit));
        assert_eq!((calls.get(), reconstructor.stats().probes), (5, 5));
    }
    let mut reconstructor = Rational::reconstructor().max_primes(1);
    let result = reconstructor.reconstruct(|field, _| modulo(&large(), field));
    assert!(matches!(
        result,
        Err(ReconstructionError::InvalidSettings(_))
    ));
}

#[test]
fn calls_running_at_the_time_limit_count() {
    // On 8 cores, a worker that finds the time limit passed before its next
    // call stops the call while other workers still run theirs: those
    // complete and count. Uneven call times and limits vary which worker
    // meets it first.
    for run in 0..40u64 {
        let calls = Calls::new();
        let mut reconstructor = Rational::reconstructor()
            .cores(8)
            .lookahead(Lookahead::Speculative)
            .max_time(Duration::from_micros(3000 + run * 7919 % 11000));
        let result = reconstructor.reconstruct(|field, _| {
            calls.add();
            let hash = (field.get_prime() ^ run.wrapping_mul(0x9e37_79b9_7f4a_7c15))
                .wrapping_mul(0x2545_f491_4f6c_dd1d)
                >> 40;
            std::thread::sleep(Duration::from_micros(500 + hash % 10_800));
            modulo(&large(), field)
        });
        assert_eq!(result, Err(ReconstructionError::TimeLimit));
        assert_eq!(calls.get(), reconstructor.stats().probes, "run {run}");
    }
}

#[test]
fn a_sample_point_is_reduced_modulo_each_prime() {
    // f(x, y) = x^2 - y at (1/p, 3), where p is the first prime of the
    // sequence, which is skipped.
    let p = first_primes(1)[0];
    let x = Rational::from((Integer::from(1), Integer::from(p)));
    let expected = &(&x * &x) - &Rational::from(3);
    let setups = Calls::new();
    let mut reconstructor = Rational::reconstructor()
        .sample_point(&[x, 3.into()])
        .cores(4);
    let result = reconstructor.reconstruct(
        BlackBox::with_state(|_: &Zp64| Some(setups.add()))
            .points(|_, field, point| Some(arith!(field, point[0] * point[0] - point[1]))),
    );
    assert_eq!(result, Ok(expected));
    let stats = reconstructor.stats();
    assert!(!stats.used_primes.contains(&p));
    // One setup per prime, one prime at a time.
    assert_eq!(setups.get(), stats.primes);
    assert_eq!(stats.unused_probes, 0);
}

#[test]
fn a_batched_number_gets_one_prime_per_batch() {
    let mut reconstructor = Rational::reconstructor().cores(4);
    let result = reconstructor.reconstruct(BlackBox::batched(|batch| {
        assert_eq!((batch.len(), batch.variables()), (1, 0));
        batch
            .points()
            .map(|point| {
                assert!(point.is_empty());
                Ok::<_, Infallible>(modulo(&large(), batch.field()))
            })
            .collect::<Vec<_>>()
    }));
    assert_eq!(result, Ok(large()));
    let stats = reconstructor.stats();
    assert_eq!(stats.batches, stats.probes);
}

#[test]
fn a_number_has_no_variables_or_hints() {
    let mut reconstructor = Reconstructor::<Rational>::new(&Q, symbol!("x"));
    let result = reconstructor.reconstruct(|field, _| Some(field.one()));
    assert!(matches!(
        result,
        Err(ReconstructionError::InvalidSettings(_))
    ));
    let hint = parse!("x+1").to_polynomial::<_, u16>(&Z, None);
    let mut reconstructor = Rational::reconstructor().denominator_hint(hint, 1);
    let result = reconstructor.reconstruct(|field, _| Some(field.one()));
    assert!(matches!(
        result,
        Err(ReconstructionError::InvalidSettings(_))
    ));
    assert_eq!(reconstructor.stats().probes, 0);
}

#[test]
fn verification_agreements_belong_to_one_number_candidate() {
    let primes = first_primes(10);
    let x = Rational::from(Integer::from(primes[0]) * Integer::from(primes[1]) + 7);
    let mut rec = Rational::reconstructor()
        .verification_primes(2)
        .max_primes(10);
    assert_eq!(rec.reconstruct(|f, _| modulo(&x, f)), Ok(x));
    // The spurious candidate 7 agrees at the second prime only. The
    // eventual correct candidate still needs two checks of its own.
    assert!(rec.stats().probes >= 5);
    assert_eq!(rec.stats().probes, rec.stats().successful_images + 3);
}
