//! Faulty images, fresh verification and cooperative cancellation.
use crate::common::*;
use symbolica::poly::reconstruction::{BlackBox, ReplaySample};

fn primes(n: usize) -> Vec<u64> {
    PrimeIteratorU64::new(1 << 61).take(n).collect()
}

#[test]
fn recovery_requires_fresh_checks_and_respects_the_budget() {
    let bad = primes(2);
    let vars = [symbol!("x")];
    for (errors, budget) in [(0, 1), (1, 0), (1, 1), (2, 1), (2, 2)] {
        let value = |f: &Zp64| {
            f.to_element(if bad[..errors].contains(&f.get_prime()) {
                11
            } else {
                7
            })
        };
        let mut function = QFraction::reconstructor(&Z, vars)
            .max_primes(16)
            .verification_primes(2)
            .max_bad_primes(budget);
        let result = function.reconstruct(|f, x| {
            let d = f.add(&x[0], &f.to_element(3));
            f.try_inv(&d).map(|i| f.mul(&i, &f.add(&x[0], &value(f))))
        });
        let mut number = Rational::reconstructor()
            .max_primes(16)
            .verification_primes(2)
            .max_bad_primes(budget);
        let n = number.reconstruct(|f, _| Some(value(f)));
        if budget >= errors {
            assert_eq!(
                result,
                Ok(parse!("(x+7)/(x+3)").to_rational_polynomial(&Q, &Z, vars))
            );
            assert_eq!(n, Ok(Rational::from(7)));
        } else {
            let error = if budget == 0 {
                ReconstructionError::PrimeLimit
            } else {
                ReconstructionError::BadPrimeLimit
            };
            assert_eq!(result, Err(error.clone()));
            assert_eq!(n, Err(error));
        }
        for stats in [function.stats(), number.stats()] {
            if budget > 0 {
                assert_eq!(stats.inconsistent_primes, bad[..errors]);
                assert!(stats.primes >= stats.successful_images + 2);
            } else {
                assert!(stats.inconsistent_primes.is_empty());
            }
        }
    }
}

#[test]
fn a_single_set_of_bad_primes_must_explain_all_coefficients() {
    let bad = primes(2);
    let vars = [symbol!("x"), symbol!("y")];
    for limit in [1, 2] {
        for reuse in [false, true] {
            let mut rec = QFraction::reconstructor(&Z, vars)
                .max_primes(15)
                .max_bad_primes(limit)
                .reuse_coefficients(reuse)
                .cores(2);
            let results = rec
                .reconstruct_multiple(|f, x| {
                    let a = f.to_element(if f.get_prime() == bad[0] { 13 } else { 3 });
                    let b = f.to_element(if f.get_prime() == bad[1] { 17 } else { 7 });
                    vec![
                        Some(f.add(&f.mul(&x[0], &a), &f.mul(&x[1], &b))),
                        Some(x[0]),
                    ]
                })
                .unwrap();
            assert_eq!(
                results[1],
                Ok(parse!("x").to_rational_polynomial(&Q, &Z, vars))
            );
            if limit == 1 {
                assert_eq!(results[0], Err(ReconstructionError::BadPrimeLimit));
            } else {
                assert_eq!(
                    results[0],
                    Ok(parse!("3*x+7*y").to_rational_polynomial(&Q, &Z, vars))
                );
            }
            assert_eq!(rec.output_stats()[0].inconsistent_primes, bad);
            assert!(rec.output_stats()[1].inconsistent_primes.is_empty());
        }
    }
}

#[test]
fn recover_a_bad_middle_image_including_zero_and_negative_rationals() {
    let bad = primes(2)[1];
    let large = Rational::from((-(Integer::from(3).pow(120)), Integer::from(17)));
    let mut rec = Rational::reconstructor()
        .max_primes(16)
        .max_bad_primes(1)
        .verification_primes(3);
    let result = rec
        .reconstruct_multiple(|f, _| {
            let v = large.to_finite_field(f);
            let error = if f.get_prime() == bad {
                f.one()
            } else {
                f.zero()
            };
            vec![Some(f.add(&v, &error)), Some(error)]
        })
        .unwrap();
    assert_eq!(result, [Ok(large), Ok(Rational::zero())]);
    assert_eq!(rec.stats().inconsistent_primes, [bad]);
    for s in rec.output_stats() {
        assert_eq!(s.inconsistent_primes, [bad]);
        assert!(s.primes >= s.successful_images + 3);
    }
}

#[test]
fn interrupts_stop_batched_oracles_and_prime_windows() {
    for cores in [1, 3] {
        let calls = Arc::new(AtomicUsize::new(0));
        let check = {
            let calls = calls.clone();
            move || calls.load(Relaxed) > 0
        };
        let mut rec = QFraction::reconstructor(&Z, [symbol!("x")])
            .cores(cores)
            .interrupt_check(check.clone());
        let result = rec.reconstruct_multiple(BlackBox::batched(|batch| {
            calls.fetch_add(1, Relaxed);
            batch
                .points()
                .map(|x| vec![Some(x[0]); 4])
                .collect::<Vec<_>>()
        }));
        assert_eq!(result, Err(ReconstructionError::Interrupted));
        assert_eq!(calls.swap(0, Relaxed), 1);

        let mut rec = Rational::reconstructor()
            .cores(cores)
            .interrupt_check(check)
            .verification_primes(5);
        let result = rec.reconstruct(|f, _| {
            calls.fetch_add(1, Relaxed);
            Some(f.one())
        });
        assert_eq!(result, Err(ReconstructionError::Interrupted));
        assert!((1..=cores).contains(&calls.load(Relaxed)));
    }
}

#[test]
fn interrupt_stops_all_lanes_and_a_fresh_call_can_run() {
    for cores in [1, 2] {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut r = QFraction::reconstructor(&Z, [symbol!("x")])
            .cores(cores)
            .interrupt_check({
                let calls = calls.clone();
                move || calls.load(Relaxed) >= 2
            });
        let result = r.reconstruct_multiple(|f, x| {
            calls.fetch_add(1, Relaxed);
            Some(vec![Some(x[0]), Some(f.one())])
        });
        assert_eq!(result, Err(ReconstructionError::Interrupted));
        let result = r.interrupt_check(|| false).reconstruct(|_, x| Some(x[0]));
        assert!(result.is_ok());
    }
}

#[test]
fn interrupted_probes_can_all_be_replayed() {
    let vars = symbol!("x", "y");
    let calls = Arc::new(AtomicUsize::new(0));
    let samples = Mutex::new(Vec::new());
    let mut r = QFraction::reconstructor(&Z, vars).interrupt_check({
        let calls = calls.clone();
        move || calls.load(Relaxed) >= 5
    });
    let value = |f: &Zp64, x: &[Element]| f.add(&x[0], &x[1]);
    let result = r.reconstruct(|f, x| {
        let y = value(f, x);
        samples.lock().unwrap().push(ReplaySample::value(
            f.get_prime(),
            x.iter().map(|v| f.from_element(v)).collect::<Vec<_>>(),
            Some(f.from_element(&y)),
        ));
        calls.fetch_add(1, Relaxed);
        Some(y)
    });
    assert_eq!(result, Err(ReconstructionError::Interrupted));
    assert_eq!(calls.load(Relaxed), 5);
    assert_eq!(r.stats().probes, 5);
    let mut resumed = QFraction::reconstructor(&Z, vars).replay(samples.into_inner().unwrap());
    let result = resumed.reconstruct(|f, x| Some(value(f, x))).unwrap();
    assert_eq!(result, parse!("x+y").to_rational_polynomial(&Q, &Z, vars));
    assert_eq!(resumed.stats().replayed_probes, 5);
    assert_eq!(resumed.stats().unused_replay_samples, 0);
}

#[test]
fn refuted_recovery_does_not_erase_the_original_images() {
    // The first three primes suggest 7 after excluding the first value.
    // A fresh prime refutes that suggestion. A subsequent recovery of 13
    // has to account for all three original images.
    let first = primes(3);
    for budget in [2, 3] {
        let mut rec = Rational::reconstructor()
            .max_bad_primes(budget)
            .max_primes(16)
            .verification_primes(2);
        let result = rec.reconstruct(|f, _| {
            Some(
                f.to_element(match first.iter().position(|&p| p == f.get_prime()) {
                    Some(0) => 11,
                    Some(_) => 7,
                    None => 13,
                }),
            )
        });
        if budget == 2 {
            assert_eq!(result, Err(ReconstructionError::BadPrimeLimit));
        } else {
            assert_eq!(result, Ok(Rational::from(13)));
        }
        assert_eq!(rec.stats().inconsistent_primes, first);
    }
}

#[test]
fn a_cancelled_field_call_never_starts_the_oracle() {
    let field = field();
    for cores in [1, 2] {
        let mut rec = Fraction::reconstructor(&field, [symbol!("x")])
            .cores(cores)
            .interrupt_check(|| true);
        let result = rec.reconstruct(|_, _| -> Option<Element> { panic!("cancelled") });
        assert_eq!(result, Err(ReconstructionError::Interrupted));
        assert_eq!(rec.stats().probes, 0);
    }
}

#[test]
fn worker_interrupt_is_local_to_one_session() {
    let caller = std::thread::current().id();
    let first = Arc::new(AtomicUsize::new(0));
    let mut rec = Rational::reconstructor().cores(3).interrupt_check({
        let first = first.clone();
        move || std::thread::current().id() != caller && first.fetch_add(1, Relaxed) == 0
    });
    assert_eq!(
        rec.reconstruct(|f, _| Some(f.one())),
        Err(ReconstructionError::Interrupted)
    );
    assert_eq!(rec.reconstruct(|f, _| Some(f.one())), Ok(Rational::one()));
}

#[test]
fn a_corrupt_denominator_is_recovered_after_a_failed_check() {
    let bad = primes(1)[0];
    let vars = [symbol!("x")];
    let mut rec = QFraction::reconstructor(&Z, vars)
        .max_bad_primes(1)
        .verification_primes(2)
        .max_primes(12);
    let got = rec.reconstruct(|f, x| {
        let c = if f.get_prime() == bad { 5 } else { 2 };
        f.try_inv(&f.add(&x[0], &f.to_element(c)))
    });
    assert_eq!(
        got,
        Ok(parse!("1/(x+2)").to_rational_polynomial(&Q, &Z, vars))
    );
    assert_eq!(rec.stats().inconsistent_primes, [bad]);
    assert!(rec.stats().candidate_refutations > 0);
}
