//! The progress callback of `Reconstructor::on_progress`: when it is called,
//! the results that it sees, stopping a call, and that a callback that never
//! stops changes nothing.
use crate::common::*;
use std::{ops::ControlFlow, panic::AssertUnwindSafe};
use symbolica::poly::reconstruction::{BlackBox, Progress};

/// What the callback saw in one call.
#[derive(Clone, Debug, PartialEq)]
struct Seen<T> {
    prime: Option<u64>,
    finished: Vec<(usize, Result<T, ReconstructionError>)>,
    done: usize,
    outputs: Option<usize>,
    stats: ReconstructionStats,
}

/// The calls of a callback.
type Log<T> = Arc<Mutex<Vec<Seen<T>>>>;

/// A callback that logs every call and stops when `stop` holds, and its log.
fn recorder<T: Clone + Send + 'static>(
    stop: impl Fn(&Progress<'_, T>) -> bool + Send + 'static,
) -> (
    Log<T>,
    impl FnMut(&Progress<'_, T>) -> ControlFlow<()> + Send + 'static,
) {
    let log = Log::default();
    let seen = log.clone();
    let callback = move |progress: &Progress<'_, T>| {
        assert_eq!(progress.finished().len(), progress.finished().count());
        seen.lock().unwrap().push(Seen {
            prime: progress.prime(),
            finished: progress
                .finished()
                .map(|(index, result)| (index, result.cloned()))
                .collect(),
            done: progress.done(),
            outputs: progress.outputs(),
            stats: progress.stats().clone(),
        });
        if stop(progress) {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    (log, callback)
}

/// The calls that `log` holds.
fn seen_in<T: Clone>(log: &Log<T>) -> Vec<Seen<T>> {
    log.lock().unwrap().clone()
}

/// The results in the order in which the callback saw them finish, which
/// must be the results of the call, each seen once.
fn assert_saw_results<T: Clone + PartialEq + std::fmt::Debug>(
    log: &Log<T>,
    results: &[Result<T, ReconstructionError>],
) {
    let mut seen: Vec<_> = seen_in(log).into_iter().flat_map(|s| s.finished).collect();
    seen.sort_by_key(|(index, _)| *index);
    let expected: Vec<_> = results.iter().cloned().enumerate().collect();
    assert_eq!(seen, expected);
}

/// `1 / (x + y + 1)`, which the first prime of Q gives.
const SMALL: (&str, &str) = ("1", "x+y+1");
/// A function with a coefficient of about 60 digits, which takes several
/// primes.
const LARGE: (&str, &str) = (
    "123456789012345678901234567890123456789012345678901234567890*x+y",
    "x+y+1",
);
/// A function with small coefficients and a larger degree.
const MIDDLE: (&str, &str) = ("x^3+3*y^2-x*y", "x*y+7");

fn q_functions(vars: &Arc<Vec<PolyVariable>>, functions: &[(&str, &str)]) -> Vec<QFraction> {
    functions
        .iter()
        .map(|(num, den)| q_fraction(vars, num, den))
        .collect()
}

/// The values of `functions` at `point` modulo the prime of `field`.
fn q_values(functions: &[QFraction], field: &Zp64, point: &[Element]) -> Vec<Option<Element>> {
    functions
        .iter()
        .map(|f| q_oracle(f)(field, point))
        .collect()
}

/// The values of `functions` over a prime field at `point`.
fn zp_values(functions: &[Fraction], field: &Zp64, point: &[Element]) -> Vec<Option<Element>> {
    functions
        .iter()
        .map(|f| ratio(&f.numerator, &f.denominator)(field, point))
        .collect()
}

/// `x` modulo the prime of `field`, `None` where its denominator vanishes.
fn modulo(x: &Rational, field: &Zp64) -> Option<Element> {
    let den = x.denominator_ref().to_finite_field(field);
    (!field.is_zero(&den)).then(|| field.div(&x.numerator_ref().to_finite_field(field), &den))
}

/// How the black box is called.
#[derive(Clone, Copy, Debug)]
enum Form {
    Points,
    Batched,
    State,
}

const FORMS: [Form; 3] = [Form::Points, Form::Batched, Form::State];

type Results<T> = Result<Vec<Result<T, ReconstructionError>>, ReconstructionError>;

/// `reconstruct_multiple` with the black box of `values` in `form`.
fn multiple<T: ReconstructionOutput>(
    reconstructor: &mut Reconstructor<T>,
    form: Form,
    values: impl Fn(&Zp64, &[Element]) -> Vec<Option<Element>> + Clone + Send + Sync,
) -> Results<T> {
    match form {
        Form::Points => reconstructor.reconstruct_multiple(values),
        Form::Batched => reconstructor.reconstruct_multiple(BlackBox::batched(|batch| {
            batch
                .points()
                .map(|point| values(batch.field(), point))
                .collect::<Vec<_>>()
        })),
        Form::State => reconstructor.reconstruct_multiple(
            BlackBox::with_state(|field: &Zp64| Some(field.get_prime())).points(
                move |prime, field, point| {
                    assert_eq!(*prime, field.get_prime());
                    values(field, point)
                },
            ),
        ),
    }
}

/// Run `call` with `reconstructor` without a callback and with one that
/// never stops, and check that the callback changes neither the results nor
/// the statistics, and that it saw every result once. Returns the calls of
/// the callback.
fn assert_unchanged<T>(
    reconstructor: Reconstructor<T>,
    call: impl Fn(&mut Reconstructor<T>) -> Results<T>,
) -> Vec<Seen<T>>
where
    T: ReconstructionOutput + Clone + PartialEq + std::fmt::Debug + Send + 'static,
{
    let mut plain = reconstructor.clone();
    let expected = call(&mut plain);
    let (log, callback) = recorder(|_| false);
    let mut watched = reconstructor.on_progress(callback);
    let results = call(&mut watched);
    assert_eq!(results, expected);
    assert_eq!(watched.stats(), plain.stats());
    assert_eq!(watched.output_stats(), plain.output_stats());
    assert_saw_results(&log, &results.expect("the call succeeds"));
    seen_in(&log)
}

#[test]
fn a_callback_that_never_stops_changes_nothing_over_q() {
    let vars = vars(&["x", "y"]);
    let functions = q_functions(&vars, &[LARGE, SMALL, MIDDLE]);
    for form in FORMS {
        for (cores, lookahead) in [
            (1, Lookahead::Certain),
            (4, Lookahead::None),
            (4, Lookahead::Certain),
        ] {
            let reconstructor = QFraction::reconstructor(&Z, &vars)
                .cores(cores)
                .lookahead(lookahead)
                .max_time(safety_net());
            let seen = assert_unchanged(reconstructor.clone(), |r| {
                multiple(r, form, |field, point| q_values(&functions, field, point))
            });
            // A call per phase, at the primes of the call, in order.
            let primes: Vec<_> = seen.iter().map(|s| s.prime.unwrap()).collect();
            let mut plain = reconstructor;
            multiple(&mut plain, form, |field, point| {
                q_values(&functions, field, point)
            })
            .unwrap();
            assert_eq!(primes, plain.stats().used_primes, "{form:?} {cores}");
            // The last call saw the work of the whole call.
            assert_eq!(seen.last().unwrap().stats, *plain.stats());
            assert!(
                seen.windows(2)
                    .all(|w| w[0].stats.probes <= w[1].stats.probes)
            );
            assert!(seen.iter().all(|s| s.outputs == Some(3)));
            assert_eq!(seen.last().unwrap().done, 3);
        }
    }
}

#[test]
fn a_callback_that_never_stops_changes_nothing_over_a_prime_field() {
    let field = field();
    let vars = vars(&["x", "y"]);
    let functions = [("x^2+3*y", "x*y+7"), ("1", "x+y+1"), ("x^5*y", "x-y+2")]
        .map(|(num, den)| fraction(&poly(&field, &vars, num), &poly(&field, &vars, den)));
    for form in FORMS {
        for cores in [1, 4] {
            let reconstructor = Fraction::reconstructor(&field, &vars)
                .cores(cores)
                .max_time(safety_net());
            let seen = assert_unchanged(reconstructor, |r| {
                multiple(r, form, |field, point| zp_values(&functions, field, point))
            });
            assert!(seen.iter().all(|s| s.prime == Some(field.get_prime())));
            let finished: Vec<Vec<usize>> = seen
                .iter()
                .map(|s| s.finished.iter().map(|(index, _)| *index).collect())
                .collect();
            let lanes = cores > 1 && symbolica::license::LicenseManager::max_threads(cores) > 1;
            if lanes {
                // The functions finish on other lanes: one call for all.
                assert_eq!(finished, [vec![0, 1, 2]], "{form:?}");
            } else {
                // In turn: a call per function, in order.
                assert_eq!(finished, [vec![0], vec![1], vec![2]], "{form:?}");
                assert_eq!(seen.iter().map(|s| s.done).collect::<Vec<_>>(), [1, 2, 3]);
            }
        }
    }
}

#[test]
fn a_callback_that_never_stops_changes_nothing_for_one_function() {
    let vars = vars(&["x", "y"]);
    let [f] = q_functions(&vars, &[LARGE]).try_into().unwrap();
    for cores in [1, 4] {
        let reconstructor = QFraction::reconstructor(&Z, &vars).cores(cores);
        let seen = assert_unchanged(reconstructor, |r| {
            r.reconstruct(q_oracle(&f)).map(|f| vec![Ok(f)])
        });
        assert_eq!(seen.last().unwrap().finished, [(0, Ok(f.clone()))]);
        assert!(seen.iter().all(|s| s.outputs == Some(1)));
        // Only the last call has a result.
        assert!(seen.iter().rev().skip(1).all(|s| s.finished.is_empty()));
    }

    let field = field();
    let g = fraction(
        &poly(&field, &vars, "x^3+y"),
        &poly(&field, &vars, "x+2*y+1"),
    );
    let seen = assert_unchanged(Fraction::reconstructor(&field, &vars), |r| {
        r.reconstruct(ratio(&g.numerator, &g.denominator))
            .map(|g| vec![Ok(g)])
    });
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].finished, [(0, Ok(g))]);
}

/// The calls of `log` without the statistics, which depend on the cores.
fn without_stats<T: Clone>(log: &[Seen<T>]) -> Vec<(Option<u64>, Vec<usize>, usize)> {
    log.iter()
        .map(|s| {
            let finished = s.finished.iter().map(|(index, _)| *index).collect();
            (s.prime, finished, s.done)
        })
        .collect()
}

#[test]
fn a_callback_that_never_stops_changes_nothing_for_numbers() {
    let xs = [
        Rational::from((-3, 7)),
        Rational::from((
            Integer::from(10).pow(80) + Integer::one(),
            Integer::from(3).pow(20),
        )),
        Rational::zero(),
    ];
    let values = |field: &Zp64, _: &[Element]| xs.iter().map(|x| modulo(x, field)).collect();
    let mut sequences = Vec::new();
    for form in FORMS {
        for cores in [1, 4] {
            let reconstructor = Rational::reconstructor().cores(cores).max_primes(100);
            let seen = assert_unchanged(reconstructor, |r| multiple(r, form, values));
            // A call per prime that was read.
            assert!(seen.iter().all(|s| s.prime.is_some()));
            sequences.push(without_stats(&seen));
        }
    }
    // The primes read, and when each number finished, do not depend on how
    // the oracle is evaluated.
    assert!(sequences.windows(2).all(|w| w[0] == w[1]));
    let finished: Vec<_> = sequences[0].iter().map(|(_, f, _)| f.clone()).collect();
    assert_eq!(finished[..2], [vec![], vec![0, 2]]);
    assert_eq!(finished.last().unwrap(), &[1]);
}

/// Over Q, with several functions on four cores, the callback changes
/// neither the points at which the oracle is called nor the statistics.
#[test]
fn a_callback_that_never_stops_evaluates_the_same_points() {
    let vars = vars(&["x", "y"]);
    let functions = q_functions(&vars, &[LARGE, SMALL, MIDDLE]);
    let points = |callback: bool| {
        let evaluated = Mutex::new(Vec::new());
        let mut reconstructor = QFraction::reconstructor(&Z, &vars).cores(4);
        if callback {
            reconstructor = reconstructor.on_progress(|_| ControlFlow::Continue(()));
        }
        let results = reconstructor
            .reconstruct_multiple(|field, point| {
                let residues = point
                    .iter()
                    .map(|c| field.from_element(c))
                    .collect::<Vec<_>>();
                evaluated
                    .lock()
                    .unwrap()
                    .push((field.get_prime(), residues));
                q_values(&functions, field, point)
            })
            .unwrap();
        let mut evaluated = evaluated.into_inner().unwrap();
        evaluated.sort_unstable();
        (results, evaluated, reconstructor.stats().clone())
    };
    let (results, evaluated, stats) = points(false);
    assert_eq!(points(true), (results, evaluated.clone(), stats.clone()));
    assert_eq!(evaluated.len(), stats.probes);
}

#[test]
fn a_stop_keeps_the_results_of_finished_functions() {
    let vars = vars(&["x", "y"]);
    let functions = q_functions(&vars, &[LARGE, SMALL, MIDDLE]);
    for form in FORMS {
        for cores in [1, 4] {
            let calls = Calls::new();
            let (log, callback) =
                recorder(|progress: &Progress<'_, QFraction>| progress.done() > 0);
            let mut reconstructor = QFraction::reconstructor(&Z, &vars)
                .cores(cores)
                .on_progress(callback);
            let results = multiple(&mut reconstructor, form, |field, point| {
                calls.add();
                q_values(&functions, field, point)
            })
            .unwrap();
            let seen = seen_in(&log);
            let last = seen.last().unwrap();
            // The small function finished first, at the first verification
            // prime, and the call stopped there.
            assert!(last.done > 0);
            assert_eq!(results[1], Ok(functions[1].clone()));
            assert_eq!(results[0], Err(ReconstructionError::Stopped));
            for (index, result) in last.finished.iter() {
                assert_eq!(&results[*index], result);
            }
            assert!(results.iter().enumerate().all(|(index, result)| {
                *result == Err(ReconstructionError::Stopped)
                    || last.finished.iter().any(|(i, _)| *i == index)
            }));
            // No oracle call after the stop.
            assert_eq!(reconstructor.stats().probes, last.stats.probes);
            assert_eq!(reconstructor.stats().probes, calls.get());
            assert_eq!(reconstructor.stats().primes, 2, "{form:?} {cores}");
            assert_eq!(reconstructor.output_stats().len(), 3);
        }
    }
}

#[test]
fn a_stop_over_a_prime_field_ends_the_round() {
    let field = field();
    let vars = vars(&["x", "y"]);
    let functions = [("x^2+3*y", "x*y+7"), ("1", "x+y+1"), ("x^5*y", "x-y+2")]
        .map(|(num, den)| fraction(&poly(&field, &vars, num), &poly(&field, &vars, den)));
    for form in FORMS {
        let calls = Calls::new();
        let (log, callback) = recorder(|_: &Progress<'_, Fraction>| true);
        let mut reconstructor = Fraction::reconstructor(&field, &vars).on_progress(callback);
        let results = multiple(&mut reconstructor, form, |field, point| {
            calls.add();
            zp_values(&functions, field, point)
        })
        .unwrap();
        assert_eq!(
            results,
            [
                Ok(functions[0].clone()),
                Err(ReconstructionError::Stopped),
                Err(ReconstructionError::Stopped)
            ]
        );
        let seen = seen_in(&log);
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].finished, [(0, Ok(functions[0].clone()))]);
        // The other functions evaluated nothing.
        assert_eq!(reconstructor.stats().probes, calls.get());
        assert_eq!(
            reconstructor.output_stats()[0].probes,
            reconstructor.stats().probes - reconstructor.stats().unused_probes,
            "{form:?}"
        );
        assert_eq!(reconstructor.output_stats()[1].probes, 0);
    }
}

#[test]
fn a_stop_ends_a_call_of_one_function() {
    let vars = vars(&["x", "y"]);
    let [f] = q_functions(&vars, &[LARGE]).try_into().unwrap();
    let mut reconstructor =
        QFraction::reconstructor(&Z, &vars).on_progress(|progress| match progress.stats().primes {
            1 => ControlFlow::Continue(()),
            _ => ControlFlow::Break(()),
        });
    assert_eq!(
        reconstructor.reconstruct(q_oracle(&f)),
        Err(ReconstructionError::Stopped)
    );
    assert_eq!(reconstructor.stats().primes, 2);
    assert!(reconstructor.output_stats()[0].probes > 0);

    // A stop once the function has finished changes nothing.
    let mut reconstructor =
        QFraction::reconstructor(&Z, &vars).on_progress(|progress| match progress.done() {
            0 => ControlFlow::Continue(()),
            _ => ControlFlow::Break(()),
        });
    assert_eq!(reconstructor.reconstruct(q_oracle(&f)), Ok(f));
}

#[test]
fn a_stop_before_the_first_value_vector_ends_the_call() {
    let vars = vars(&["x", "y"]);
    let (log, callback) = recorder(|_: &Progress<'_, QFraction>| true);
    let mut reconstructor = QFraction::reconstructor(&Z, &vars).on_progress(callback);
    let result = reconstructor.reconstruct_multiple(|_, _| None::<Vec<Option<Element>>>);
    assert_eq!(result, Err(ReconstructionError::Stopped));
    let seen = seen_in(&log);
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].outputs, None);
    assert_eq!(seen[0].done, 0);
}

#[test]
fn a_stop_keeps_the_numbers_that_have_finished() {
    let xs = [
        Rational::from((
            Integer::from(10).pow(80) + Integer::one(),
            Integer::from(3).pow(20),
        )),
        Rational::from((-3, 7)),
    ];
    for cores in [1, 4] {
        let mut reconstructor = Rational::reconstructor()
            .cores(cores)
            .on_progress(|progress| match progress.done() {
                0 => ControlFlow::Continue(()),
                _ => ControlFlow::Break(()),
            });
        let results = reconstructor
            .reconstruct_multiple(|field, _| {
                xs.iter().map(|x| modulo(x, field)).collect::<Vec<_>>()
            })
            .unwrap();
        assert_eq!(
            results,
            [Err(ReconstructionError::Stopped), Ok(xs[1].clone())]
        );
        // An image and a check.
        assert_eq!(reconstructor.output_stats()[1].probes, 2);
        assert_eq!(reconstructor.output_stats()[0].probes, 2);
    }
}

#[test]
fn the_clones_of_a_reconstructor_share_the_callback() {
    let vars = vars(&["x", "y"]);
    let [f] = q_functions(&vars, &[SMALL]).try_into().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = calls.clone();
    let mut first = QFraction::reconstructor(&Z, &vars).on_progress(move |_| {
        counter.fetch_add(1, Relaxed);
        ControlFlow::Continue(())
    });
    let mut second = first.clone();
    first.reconstruct(q_oracle(&f)).unwrap();
    let once = calls.load(Relaxed);
    assert!(once > 0);
    second.reconstruct(q_oracle(&f)).unwrap();
    assert_eq!(calls.load(Relaxed), 2 * once);
    // A new callback replaces it for this reconstructor only.
    let mut third = second.clone().on_progress(|_| ControlFlow::Continue(()));
    third.reconstruct(q_oracle(&f)).unwrap();
    assert_eq!(calls.load(Relaxed), 2 * once);
}

#[test]
fn a_panic_of_the_callback_is_raised_from_the_call() {
    let vars = vars(&["x", "y"]);
    let functions = q_functions(&vars, &[LARGE, SMALL]);
    for cores in [1, 4] {
        let mut reconstructor = QFraction::reconstructor(&Z, &vars)
            .cores(cores)
            .on_progress(|progress| {
                assert!(progress.stats().primes < 2, "the callback panics");
                ControlFlow::Continue(())
            });
        let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| {
            reconstructor.reconstruct_multiple(|field, point| q_values(&functions, field, point))
        }));
        let payload = outcome.expect_err("the panic is raised");
        let message = payload
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| payload.downcast_ref::<String>().map(String::as_str));
        assert_eq!(message, Some("the callback panics"));
    }
}

/// A callback that stops the call at its `k`-th call, and the number of
/// times it was called.
fn stop_at<T>(
    k: usize,
) -> (
    Arc<AtomicUsize>,
    impl FnMut(&Progress<'_, T>) -> ControlFlow<()> + Send + 'static,
) {
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = calls.clone();
    let callback = move |_: &Progress<'_, T>| {
        if counter.fetch_add(1, Relaxed) + 1 >= k {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    };
    (calls, callback)
}

#[test]
fn the_callback_is_not_called_after_it_stopped_the_call() {
    // Numbers: the stop ends the unfinished numbers, which are not
    // reported afterwards.
    let xs = [
        Rational::from((
            Integer::from(10).pow(80) + Integer::one(),
            Integer::from(3).pow(20),
        )),
        Rational::from((-3, 7)),
        Rational::zero(),
    ];
    let values = |field: &Zp64, _: &[Element]| xs.iter().map(|x| modulo(x, field)).collect();
    for form in FORMS {
        for cores in [1, 4] {
            for k in [1, 2, 3] {
                let context = format!("numbers, {form:?}, {cores} cores, stop at {k}");
                let (calls, callback) = stop_at(k);
                let mut reconstructor = Rational::reconstructor()
                    .cores(cores)
                    .max_primes(100)
                    .on_progress(callback);
                let results = multiple(&mut reconstructor, form, values).unwrap();
                assert!(
                    results.contains(&Err(ReconstructionError::Stopped)),
                    "{context}"
                );
                assert_eq!(calls.load(Relaxed), k, "{context}");
                // One number alone.
                let (calls, callback) = stop_at(k);
                let mut reconstructor =
                    Rational::reconstructor().cores(cores).on_progress(callback);
                let result = reconstructor.reconstruct(|field, _| modulo(&xs[0], field));
                assert_eq!(result, Err(ReconstructionError::Stopped), "{context}");
                assert_eq!(calls.load(Relaxed), k, "{context}");
            }
        }
    }

    // Functions over Q and over a prime field.
    let vars = vars(&["x", "y"]);
    let functions = q_functions(&vars, &[LARGE, SMALL, MIDDLE]);
    let field = field();
    let zp_functions = [("x^2+3*y", "x*y+7"), ("1", "x+y+1"), ("x^5*y", "x-y+2")]
        .map(|(num, den)| fraction(&poly(&field, &vars, num), &poly(&field, &vars, den)));
    for form in FORMS {
        for cores in [1, 4] {
            for k in [1, 2] {
                let context = format!("functions, {form:?}, {cores} cores, stop at {k}");
                let (calls, callback) = stop_at(k);
                let mut reconstructor = QFraction::reconstructor(&Z, &vars)
                    .cores(cores)
                    .on_progress(callback);
                let results = multiple(&mut reconstructor, form, |field, point| {
                    q_values(&functions, field, point)
                })
                .unwrap();
                assert!(
                    results.contains(&Err(ReconstructionError::Stopped)),
                    "{context}"
                );
                assert_eq!(calls.load(Relaxed), k, "{context}");
                let (calls, callback) = stop_at(k);
                let mut reconstructor = Fraction::reconstructor(&field, &vars)
                    .cores(cores)
                    .on_progress(callback);
                multiple(&mut reconstructor, form, |field, point| {
                    zp_values(&zp_functions, field, point)
                })
                .unwrap();
                // On several lanes the round reports once, possibly after
                // all functions are done, so a stop need not end any of them.
                let called = calls.load(Relaxed);
                assert!(1 <= called && called <= k, "{context}");
            }
        }
    }
}
