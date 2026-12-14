//! Replaying recorded answers of the black box (`Reconstructor::replay`): a
//! replay of a whole call calls nothing and changes neither the result nor
//! the work, a replay of part of a call calls the black box for the rest
//! only, a record of another call is used where its points agree, for every
//! output type, form of black box, number of cores and lookahead; samples
//! that cannot be right are rejected before the black box is called. The
//! progress callback sees the samples left unused at each prime that a call
//! has left, so it can reject a record of another call after one prime.
use crate::common::*;
use std::ops::ControlFlow;
use symbolica::{
    domains::{factorized_rational_polynomial::FactorizedRationalPolynomial, integer::Integer},
    poly::reconstruction::{BlackBox, OracleValue, Progress, ReplaySample},
};

type QFactorized = FactorizedRationalPolynomial<IntegerRing, u16>;

/// The ways to evaluate a black box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    /// A plain closure.
    Points,
    /// `BlackBox::with_state(..).points(..)`.
    StatePoints,
    /// `BlackBox::batched`.
    Batched,
    /// `BlackBox::with_state(..).batched(..)`.
    StateBatches,
}

const FORMS: [Form; 4] = [
    Form::Points,
    Form::StatePoints,
    Form::Batched,
    Form::StateBatches,
];

/// The answers that a black box gave, as samples, and its calls and setups.
#[derive(Default)]
struct Record {
    samples: Mutex<Vec<ReplaySample>>,
    calls: Calls,
    setups: Calls,
    /// The primes at which the black box, or the setup of a black box with a
    /// state, declares the prime unusable.
    unusable: HashSet<u64>,
    /// A prime and a point: the black box declares the prime unusable at
    /// that point, and gives values at the other points of the prime.
    unusable_points: Option<(u64, Vec<u64>)>,
    /// The values given at the prime of `unusable_points`.
    values_at_unusable: Calls,
}

impl Record {
    fn with_unusable(primes: impl IntoIterator<Item = u64>) -> Self {
        Self {
            unusable: primes.into_iter().collect(),
            ..Self::default()
        }
    }

    /// A record whose black box declares `prime` unusable at `point` only.
    fn unusable_at_point(prime: u64, point: Vec<u64>) -> Self {
        Self {
            unusable_points: Some((prime, point)),
            ..Self::default()
        }
    }

    /// Whether the black box declares the prime of `field` unusable at
    /// `point`.
    fn unusable_at(&self, field: &Zp64, point: &[Element]) -> bool {
        let prime = field.get_prime();
        if self.unusable.contains(&prime) {
            return true;
        }
        let Some((_, at_point)) = self.unusable_points.as_ref().filter(|(at, _)| *at == prime)
        else {
            return false;
        };
        let unusable = residues(field, point) == *at_point;
        if !unusable {
            self.values_at_unusable.add();
        }
        unusable
    }

    fn push(&self, sample: ReplaySample) {
        self.samples.lock().unwrap().push(sample);
    }

    fn take(&self) -> Vec<ReplaySample> {
        std::mem::take(&mut *self.samples.lock().unwrap())
    }

    /// The setup of a black box with a state, which records an unusable
    /// prime.
    fn setup(&self, field: &Zp64) -> Option<()> {
        self.setups.add();
        if self.unusable.contains(&field.get_prime()) {
            self.push(ReplaySample::unusable_prime(field.get_prime()));
            return None;
        }
        Some(())
    }

    /// The black box of one function at `point`, which `eval` evaluates.
    fn single(&self, field: &Zp64, point: &[Element], eval: Single<'_>) -> OracleValue<Element> {
        self.calls.add();
        let prime = field.get_prime();
        if self.unusable_at(field, point) {
            self.push(ReplaySample::unusable_prime(prime));
            return OracleValue::UnusablePrime;
        }
        let value = eval(field, point);
        let residue = value.map(|v| field.from_element(&v));
        self.push(ReplaySample::value(prime, residues(field, point), residue));
        value.map_or(OracleValue::Unusable, OracleValue::Value)
    }

    /// The black box of several functions at `point`, which `eval`
    /// evaluates.
    fn multiple(
        &self,
        field: &Zp64,
        point: &[Element],
        eval: Multiple<'_>,
    ) -> OracleValue<Vec<Option<Element>>> {
        self.calls.add();
        let prime = field.get_prime();
        if self.unusable_at(field, point) {
            self.push(ReplaySample::unusable_prime(prime));
            return OracleValue::UnusablePrime;
        }
        let values = eval(field, point);
        let residues_of_values = values.as_ref().map(|values| {
            values
                .iter()
                .map(|v| v.map(|v| field.from_element(&v)))
                .collect()
        });
        self.push(ReplaySample::values(
            prime,
            residues(field, point),
            residues_of_values,
        ));
        values.map_or(OracleValue::Unusable, OracleValue::Value)
    }
}

fn residues(field: &Zp64, point: &[Element]) -> Vec<u64> {
    point.iter().map(|c| field.from_element(c)).collect()
}

type Single<'a> = &'a (dyn Fn(&Zp64, &[Element]) -> Option<Element> + Sync);
type Multiple<'a> = &'a (dyn Fn(&Zp64, &[Element]) -> Option<Vec<Option<Element>>> + Sync);

/// Reconstruct one function with `reconstructor` from the black box `eval`
/// in `form`, recorded in `record`.
fn run_single<T: ReconstructionOutput>(
    reconstructor: &mut Reconstructor<T>,
    form: Form,
    record: &Record,
    eval: Single<'_>,
) -> Result<T, ReconstructionError> {
    match form {
        Form::Points => reconstructor.reconstruct(|f, p| record.single(f, p, eval)),
        Form::StatePoints => reconstructor.reconstruct(
            BlackBox::with_state(|f: &Zp64| record.setup(f))
                .points(|_, f, p| record.single(f, p, eval)),
        ),
        Form::Batched => reconstructor.reconstruct(BlackBox::batched(|batch| {
            let field = batch.field();
            let points = batch.points();
            points
                .map(|p| record.single(field, p, eval))
                .collect::<Vec<_>>()
        })),
        Form::StateBatches => reconstructor.reconstruct(
            BlackBox::with_state(|f: &Zp64| record.setup(f)).batched(|_, batch| {
                let field = batch.field();
                let points = batch.points();
                points
                    .map(|p| record.single(field, p, eval))
                    .collect::<Vec<_>>()
            }),
        ),
    }
}

/// The results of [`run_multiple`].
type Results<T> = Result<Vec<Result<T, ReconstructionError>>, ReconstructionError>;

/// Reconstruct several functions with `reconstructor` from the black box
/// `eval` in `form`, recorded in `record`.
fn run_multiple<T: ReconstructionOutput>(
    reconstructor: &mut Reconstructor<T>,
    form: Form,
    record: &Record,
    eval: Multiple<'_>,
) -> Results<T> {
    match form {
        Form::Points => reconstructor.reconstruct_multiple(|f, p| record.multiple(f, p, eval)),
        Form::StatePoints => reconstructor.reconstruct_multiple(
            BlackBox::with_state(|f: &Zp64| record.setup(f))
                .points(|_, f, p| record.multiple(f, p, eval)),
        ),
        Form::Batched => reconstructor.reconstruct_multiple(BlackBox::batched(|batch| {
            let field = batch.field();
            let points = batch.points();
            points
                .map(|p| record.multiple(field, p, eval))
                .collect::<Vec<_>>()
        })),
        Form::StateBatches => reconstructor.reconstruct_multiple(
            BlackBox::with_state(|f: &Zp64| record.setup(f)).batched(|_, batch| {
                let field = batch.field();
                let points = batch.points();
                points
                    .map(|p| record.multiple(field, p, eval))
                    .collect::<Vec<_>>()
            }),
        ),
    }
}

/// `stats` without the counters of a replay and of batches, which a replay
/// changes.
fn without_replay(stats: &ReconstructionStats) -> ReconstructionStats {
    let mut stats = stats.clone();
    stats.replayed_probes = 0;
    stats.unused_replay_samples = 0;
    stats.batches = 0;
    stats
}

/// What the progress callback of a call saw: `replayed_probes` and
/// `unused_replay_samples` at each report.
type Live = Arc<Mutex<Vec<(usize, usize)>>>;

/// `reconstructor` with a progress callback that never stops it and logs
/// the replay counters that it sees.
fn watched<T: ReconstructionOutput>(reconstructor: Reconstructor<T>) -> (Reconstructor<T>, Live) {
    let live = Live::default();
    let seen = live.clone();
    let reconstructor = reconstructor.on_progress(move |progress: &Progress<'_, T>| {
        let stats = progress.stats();
        seen.lock()
            .unwrap()
            .push((stats.replayed_probes, stats.unused_replay_samples));
        ControlFlow::Continue(())
    });
    (reconstructor, live)
}

/// The counters that `live` logged, which are taken out of it, checked
/// against those of the call when it returned, `stats`: they only grow, and
/// up to those.
#[track_caller]
fn live_counts(live: &Live, stats: &ReconstructionStats, context: &str) -> Vec<(usize, usize)> {
    let live = std::mem::take(&mut *live.lock().unwrap());
    assert!(
        live.windows(2)
            .all(|w| w[0].0 <= w[1].0 && w[0].1 <= w[1].1),
        "{context}: {live:?}"
    );
    assert!(
        live.iter().all(|&(replayed, unused)| {
            replayed <= stats.replayed_probes && unused <= stats.unused_replay_samples
        }),
        "{context}: {live:?} {stats:?}"
    );
    live
}

/// Whether the points that a call evaluates depend on the timing of its
/// threads: speculative points on several cores (see `Lookahead`).
fn timing_dependent(cores: usize, lookahead: Lookahead) -> bool {
    lookahead == Lookahead::Speculative && cores > 1
}

/// Record a call of `run` with the reconstructor of `make` and the black box
/// of `new_record`, then check that
/// replaying all of its samples, the first half of them, and the samples of
/// the call with `foreign` settings gives the same result and work, with
/// black-box calls only at the points without a sample. With `exact`, also
/// that the calls are exactly those at the points without a sample, as for
/// a call whose evaluated points do not depend on the timing. A progress
/// callback that never stops a replay changes none of this, and sees no
/// unused sample in a replay of the call's own record. Returns the samples
/// of the foreign call that the last replay did not use.
#[track_caller]
fn check_replays<T, R>(
    make: impl Fn() -> Reconstructor<T>,
    foreign: impl Fn() -> Reconstructor<T>,
    run: impl Fn(&mut Reconstructor<T>, &Record) -> R,
    new_record: impl Fn() -> Record,
    exact: bool,
    context: &str,
) -> usize
where
    T: ReconstructionOutput,
    R: PartialEq + std::fmt::Debug,
{
    // Each point counts as a call of the black box, except where the setup
    // of a black box with a state declared its prime unusable.
    let whole_primes = !new_record().unusable.is_empty();
    let calls_are_probes = |calls: usize, probes: usize| {
        if !whole_primes {
            assert_eq!(calls, probes, "{context}");
        } else {
            assert!(calls <= probes, "{context}");
        }
    };
    let record = new_record();
    let mut original = make();
    let expected = run(&mut original, &record);
    let samples = record.take();
    let stats = original.stats().clone();
    calls_are_probes(record.calls.get(), stats.probes);
    assert_eq!(stats.replayed_probes, 0, "{context}");

    // All of it: no call, no setup.
    let record = new_record();
    let (mut replayed, live) = watched(make().replay(samples.clone()));
    assert_eq!(run(&mut replayed, &record), expected, "{context}");
    assert_eq!(
        replayed.output_stats(),
        original.output_stats(),
        "{context}"
    );
    let again = replayed.stats();
    calls_are_probes(record.calls.get() + again.replayed_probes, again.probes);
    if exact {
        assert_eq!(record.calls.get(), 0, "{context}");
        assert_eq!(record.setups.get(), 0, "{context}");
        assert_eq!(without_replay(again), without_replay(&stats), "{context}");
        assert_eq!(again.replayed_probes, stats.probes, "{context}");
        assert_eq!(again.unused_replay_samples, 0, "{context}");
        live_counts(&live, again, context);
        // A second call uses the samples again.
        assert_eq!(run(&mut replayed, &record), expected, "{context}");
        assert_eq!(record.calls.get(), 0, "{context}");
        assert_eq!(replayed.stats().unused_replay_samples, 0, "{context}");
    }

    // The first half: calls for the rest only.
    let half = samples.len() / 2;
    let record = new_record();
    let (mut resumed, live) = watched(make().replay(samples[..half].to_vec()));
    assert_eq!(run(&mut resumed, &record), expected, "{context}");
    assert_eq!(resumed.output_stats(), original.output_stats(), "{context}");
    let again = resumed.stats();
    let seen = live_counts(&live, again, context);
    calls_are_probes(record.calls.get() + again.replayed_probes, again.probes);
    if exact {
        // A sample of a prime whose setup failed answers every point there.
        if !whole_primes {
            assert_eq!(again.replayed_probes, half, "{context}");
        } else {
            assert!(again.replayed_probes >= half, "{context}");
        }
        calls_are_probes(record.calls.get(), stats.probes - again.replayed_probes);
        assert_eq!(again.unused_replay_samples, 0, "{context}");
        // A record of the same call answers a point by the first report.
        if half > 0 {
            assert!(seen.iter().all(|&(replayed, _)| replayed > 0), "{context}");
        }
        assert!(record.setups.get() <= stats.primes, "{context}");
        assert_eq!(without_replay(again), without_replay(&stats), "{context}");
    }

    // The samples of a call with other settings: the result stands, and the
    // samples at points of this call save their calls.
    let record = new_record();
    let mut other = foreign();
    run(&mut other, &record);
    let foreign_samples = record.take();
    let record = new_record();
    let mut mixed = make().replay(foreign_samples.clone());
    assert_eq!(run(&mut mixed, &record), expected, "{context}");
    assert_eq!(mixed.output_stats(), original.output_stats(), "{context}");
    let again = mixed.stats().clone();
    calls_are_probes(record.calls.get() + again.replayed_probes, again.probes);
    if exact {
        assert_eq!(without_replay(&again), without_replay(&stats), "{context}");
    }
    // The callback changes nothing, also not the final counts of the replay.
    if exact {
        let record = new_record();
        let (mut watched_mixed, live) = watched(make().replay(foreign_samples.clone()));
        assert_eq!(run(&mut watched_mixed, &record), expected, "{context}");
        assert_eq!(watched_mixed.stats(), &again, "{context}");
        live_counts(&live, &again, context);
    }
    assert!(
        again.unused_replay_samples <= foreign_samples.len(),
        "{context}"
    );
    again.unused_replay_samples
}

/// The functions over Q of these tests, in `x` and `y`.
fn q_functions(vars: &Arc<Vec<PolyVariable>>) -> Vec<QFraction> {
    vec![
        q_fraction(vars, "x^2+3*y", "x-y+2"),
        q_fraction(vars, "100000000000000000000*x*y", "3*x+1"),
        q_fraction(vars, "0", "1"),
        q_fraction(vars, "x^3-y/7", "1"),
    ]
}

/// The values of `functions` modulo the prime of `field` at `point`.
fn q_values(
    functions: &[QFraction],
) -> impl Fn(&Zp64, &[Element]) -> Option<Vec<Option<Element>>> + Sync + '_ {
    move |field, point| {
        Some(
            functions
                .iter()
                .map(|f| {
                    let image = |p: &MultivariatePolynomial<IntegerRing, u16>| {
                        p.map_coeff(|c| c.to_finite_field(field), field.clone())
                    };
                    let (num, den) = (image(&f.numerator), image(&f.denominator));
                    ratio(&num, &den)(field, point)
                })
                .collect(),
        )
    }
}

#[test]
fn replays_of_functions_over_q_on_every_path() {
    let vars = vars(&["x", "y"]);
    let functions = q_functions(&vars);
    let values = q_values(&functions);
    let single = |field: &Zp64, point: &[Element]| values(field, point).unwrap()[0];
    for form in FORMS {
        for cores in [1, 4] {
            for lookahead in [Lookahead::None, Lookahead::Certain, Lookahead::Speculative] {
                let context = format!("{form:?}, {cores} cores, {lookahead:?}");
                let make = || {
                    settings()
                        .cores(cores)
                        .lookahead(lookahead)
                        .reconstructor::<QFraction>(&Z, vars.clone())
                };
                let foreign = || make().seed(7);
                let exact = !timing_dependent(cores, lookahead);
                // The points of another seed are others.
                let unused = check_replays(
                    make,
                    foreign,
                    |r, record| run_single(r, form, record, &single),
                    Record::default,
                    exact,
                    &context,
                );
                assert!(unused > 0, "{context}");
                let unused = check_replays(
                    make,
                    foreign,
                    |r, record| run_multiple(r, form, record, &values),
                    Record::default,
                    exact,
                    &context,
                );
                assert!(unused > 0, "{context}");
            }
        }
    }
}

#[test]
fn replays_of_every_output_type() {
    let vars = vars(&["x", "y"]);
    let functions = q_functions(&vars);
    let values = q_values(&functions);
    let field = field();
    let modular = |f: &QFraction| {
        let image = |p: &MultivariatePolynomial<IntegerRing, u16>| {
            p.map_coeff(|c| c.to_finite_field(&field), field.clone())
        };
        (image(&f.numerator), image(&f.denominator))
    };
    let (num, den) = modular(&functions[0]);
    let fraction_box = ratio(&num, &den);
    let (poly_num, one) = modular(&functions[3]);
    let poly_box = ratio(&poly_num, &one);
    let q_fraction = |f: &Zp64, p: &[Element]| values(f, p).unwrap()[0];
    let q_poly = |f: &Zp64, p: &[Element]| values(f, p).unwrap()[3];
    for (form, cores) in [(Form::Points, 1), (Form::StateBatches, 4)] {
        let context = format!("{form:?}, {cores} cores");
        let base = || settings().cores(cores);
        let _ = check_replays(
            || base().reconstructor::<Fraction>(&field, vars.clone()),
            || {
                base()
                    .seed(7)
                    .reconstructor::<Fraction>(&field, vars.clone())
            },
            |r, record| run_single(r, form, record, &fraction_box),
            Record::default,
            true,
            &context,
        );
        check_replays(
            || base().reconstructor::<Poly>(&field, vars.clone()),
            || base().seed(7).reconstructor::<Poly>(&field, vars.clone()),
            |r, record| run_single(r, form, record, &poly_box),
            Record::default,
            true,
            &context,
        );
        check_replays(
            || base().reconstructor::<QPoly>(&Q, vars.clone()),
            || base().seed(7).reconstructor::<QPoly>(&Q, vars.clone()),
            |r, record| run_single(r, form, record, &q_poly),
            Record::default,
            true,
            &context,
        );
        check_replays(
            || base().reconstructor::<QFactorized>(&Z, vars.clone()),
            || {
                base()
                    .seed(7)
                    .reconstructor::<QFactorized>(&Z, vars.clone())
            },
            |r, record| run_single(r, form, record, &q_fraction),
            Record::default,
            true,
            &context,
        );
        check_replays(
            || base().reconstructor::<Fraction>(&field, vars.clone()),
            || {
                base()
                    .seed(7)
                    .reconstructor::<Fraction>(&field, vars.clone())
            },
            |r, record| run_multiple(r, form, record, &|f, p| Some(vec![fraction_box(f, p)])),
            Record::default,
            true,
            &context,
        );
    }
}

/// `x` modulo the prime of `field`, `None` where its denominator vanishes.
fn modulo(x: &Rational, field: &Zp64) -> Option<Element> {
    let den = x.denominator_ref().to_finite_field(field);
    (!field.is_zero(&den)).then(|| field.div(&x.numerator_ref().to_finite_field(field), &den))
}

#[test]
fn replays_of_numbers() {
    let large = Rational::from((
        Integer::from(10).pow(60) + Integer::from(1),
        Integer::from(7).pow(20),
    ));
    let numbers = [large.clone(), Rational::from((-5, 4)), Rational::zero()];
    let single = |f: &Zp64, _: &[Element]| modulo(&large, f);
    let several = |f: &Zp64, _: &[Element]| Some(numbers.iter().map(|x| modulo(x, f)).collect());
    for form in FORMS {
        for cores in [1, 4] {
            for lookahead in [Lookahead::None, Lookahead::Certain, Lookahead::Speculative] {
                let context = format!("{form:?}, {cores} cores, {lookahead:?}");
                let make = || {
                    settings()
                        .cores(cores)
                        .lookahead(lookahead)
                        .reconstructor::<Rational>(&Q, Arc::new(vec![]))
                };
                // The primes of a number are fixed, and so are those that a
                // window evaluates ahead (see `Lookahead`): every lookahead
                // replays exactly, and the record of a call with a smaller
                // limit is used in full.
                let foreign = || make().max_primes(2);
                let unused = check_replays(
                    make,
                    foreign,
                    |r, record| run_single(r, form, record, &single),
                    Record::default,
                    true,
                    &context,
                );
                assert_eq!(unused, 0, "{context}");
                let unused = check_replays(
                    make,
                    foreign,
                    |r, record| run_multiple(r, form, record, &several),
                    Record::default,
                    true,
                    &context,
                );
                assert_eq!(unused, 0, "{context}");
            }
        }
    }
}

#[test]
fn a_number_at_a_sample_point_replays_its_coordinates() {
    let point: [Rational; 2] = [(1, 2).into(), 3.into()];
    // -(x^2 + y/3) at (1/2, 3): -5/4.
    let eval = |f: &Zp64, p: &[Element]| Some(arith!(f, -(p[0] * p[0] + &p[1] / &3)));
    let make = || Rational::reconstructor().sample_point(&point);
    check_replays(
        make,
        make,
        |r, record| run_single(r, Form::Points, record, &eval),
        Record::default,
        true,
        "sample point",
    );
    // Samples without the coordinates do not fit.
    let mut wrong = make().replay([ReplaySample::value(1 << 62, vec![], Some(1))]);
    let calls = Calls::new();
    let result = wrong.reconstruct(|f, p| {
        calls.add();
        eval(f, p)
    });
    assert!(matches!(
        result,
        Err(ReconstructionError::InvalidSettings(_))
    ));
    assert_eq!(calls.get(), 0);
}

#[test]
fn unusable_primes_are_replayed() {
    let vars = vars(&["x", "y"]);
    let functions = q_functions(&vars);
    let values = q_values(&functions);
    let single = |field: &Zp64, point: &[Element]| values(field, point).unwrap()[0];
    // The first image prime above 2^61 and the first verification prime
    // above 2^62.
    let image = first_image_prime();
    let check = PrimeIteratorU64::new(1 << 62).next().unwrap();
    for form in FORMS {
        for cores in [1, 4] {
            let context = format!("{form:?}, {cores} cores");
            let make = || {
                settings()
                    .cores(cores)
                    .reconstructor::<QFraction>(&Z, vars.clone())
            };
            let foreign = || make().seed(7);
            check_replays(
                make,
                foreign,
                |r, record| run_single(r, form, record, &single),
                || Record::with_unusable([image, check]),
                true,
                &context,
            );
            check_replays(
                make,
                foreign,
                |r, record| run_multiple(r, form, record, &values),
                || Record::with_unusable([image]),
                true,
                &context,
            );
        }
    }
    // Over a prime field the call fails as with the black box, without a
    // call.
    let field = field();
    let calls = Calls::new();
    let mut reconstructor = settings()
        .reconstructor::<Fraction>(&field, vars.clone())
        .replay([ReplaySample::unusable_prime(field.get_prime())]);
    let result = reconstructor.reconstruct(|_, _| {
        calls.add();
        Some(field.one())
    });
    assert_eq!(result, Err(ReconstructionError::UnusablePrime));
    assert_eq!(calls.get(), 0);
    assert_eq!(reconstructor.stats().replayed_probes, 1);
}

/// The first image prime above 2^61.
fn first_image_prime() -> u64 {
    PrimeIteratorU64::new(1 << 61).next().unwrap()
}

#[test]
fn a_prime_declared_unusable_after_values_is_replayed() {
    let vars = vars(&["x", "y"]);
    let functions = q_functions(&vars);
    let values = q_values(&functions);
    let single = |field: &Zp64, point: &[Element]| values(field, point).unwrap()[0];
    let image = first_image_prime();
    // The fourth point at the image prime, in the order of a call on one
    // core.
    let points = Mutex::new(Vec::new());
    settings()
        .reconstructor::<QFraction>(&Z, vars.clone())
        .reconstruct(|field, point| {
            if field.get_prime() == image {
                points.lock().unwrap().push(residues(field, point));
            }
            single(field, point)
        })
        .unwrap();
    let fourth = points.into_inner().unwrap().swap_remove(3);
    // The black box gives values at the image prime and then declares it
    // unusable: the samples at points of the prime keep their values, and
    // the sample of the unusable prime answers the other points there.
    let new_record = || Record::unusable_at_point(image, fourth.clone());
    for form in FORMS {
        for cores in [1, 4] {
            let context = format!("{form:?}, {cores} cores");
            let make = || {
                settings()
                    .cores(cores)
                    .reconstructor::<QFraction>(&Z, vars.clone())
            };
            let record = new_record();
            let mut reconstructor = make();
            run_single(&mut reconstructor, form, &record, &single).unwrap();
            assert!(record.values_at_unusable.get() >= 3, "{context}");
            assert_eq!(reconstructor.stats().unusable_primes, 1, "{context}");
            let foreign = || make().seed(7);
            check_replays(
                make,
                foreign,
                |r, record| run_single(r, form, record, &single),
                new_record,
                true,
                &context,
            );
            check_replays(
                make,
                foreign,
                |r, record| run_multiple(r, form, record, &values),
                new_record,
                true,
                &context,
            );
        }
    }
}

#[test]
fn a_record_of_another_form_of_black_box_is_used() {
    let vars = vars(&["x", "y"]);
    let functions = q_functions(&vars);
    let values = q_values(&functions);
    let make = |cores, lookahead| {
        settings()
            .cores(cores)
            .lookahead(lookahead)
            .reconstructor::<QFraction>(&Z, vars.clone())
    };
    for ((from, from_cores, from_lookahead), (to, to_cores, to_lookahead)) in [
        (
            (Form::StateBatches, 4, Lookahead::Certain),
            (Form::Points, 1, Lookahead::None),
        ),
        (
            (Form::Points, 1, Lookahead::None),
            (Form::Batched, 4, Lookahead::Certain),
        ),
        (
            (Form::Batched, 1, Lookahead::None),
            (Form::StatePoints, 4, Lookahead::Speculative),
        ),
    ] {
        let context = format!("{from:?} on {from_cores} -> {to:?} on {to_cores}");
        let record = Record::default();
        let mut original = make(from_cores, from_lookahead);
        let expected = run_multiple(&mut original, from, &record, &values);
        let samples = record.take();
        let record = Record::default();
        let mut replayed = make(to_cores, to_lookahead).replay(samples);
        assert_eq!(
            run_multiple(&mut replayed, to, &record, &values),
            expected,
            "{context}"
        );
        assert_eq!(
            replayed.output_stats(),
            original.output_stats(),
            "{context}"
        );
        let stats = replayed.stats();
        assert_eq!(
            record.calls.get(),
            stats.probes - stats.replayed_probes,
            "{context}"
        );
        // The points that the functions use are those of every form, so
        // only points evaluated ahead and not used can reach the black box.
        assert!(record.calls.get() <= stats.unused_probes, "{context}");
    }
}

#[test]
fn a_call_stopped_by_its_progress_callback_resumes() {
    let vars = vars(&["x", "y"]);
    let functions = q_functions(&vars);
    let values = q_values(&functions);
    for form in FORMS {
        for cores in [1, 4] {
            let context = format!("{form:?}, {cores} cores");
            let make = || {
                settings()
                    .cores(cores)
                    .reconstructor::<QFraction>(&Z, vars.clone())
            };
            let record = Record::default();
            let mut full = make();
            let expected = run_multiple(&mut full, form, &record, &values);
            let all_calls = record.calls.get();

            // Stop at the first report, after the first prime.
            let record = Record::default();
            let mut stopped = make().on_progress(|_| std::ops::ControlFlow::Break(()));
            let partial = run_multiple(&mut stopped, form, &record, &values);
            assert_ne!(partial, expected, "{context}");
            let calls = record.calls.get();
            assert!(0 < calls && calls < all_calls, "{context}");

            let samples = record.take();
            let record = Record::default();
            let mut resumed = make().replay(samples);
            assert_eq!(
                run_multiple(&mut resumed, form, &record, &values),
                expected,
                "{context}"
            );
            assert_eq!(record.calls.get(), all_calls - calls, "{context}");
            assert_eq!(resumed.stats().replayed_probes, calls, "{context}");
            assert_eq!(resumed.stats().unused_replay_samples, 0, "{context}");
            assert_eq!(resumed.output_stats(), full.output_stats(), "{context}");
        }
    }
}

#[test]
fn duplicate_samples_are_one_and_an_empty_replay_removes_them() {
    let vars = vars(&["x", "y"]);
    let functions = q_functions(&vars);
    let values = q_values(&functions);
    let record = Record::default();
    let mut original = settings().reconstructor::<QFraction>(&Z, vars.clone());
    let expected = run_multiple(&mut original, Form::Points, &record, &values);
    let samples = record.take();
    let probes = original.stats().probes;

    let doubled: Vec<_> = samples.iter().chain(&samples).cloned().collect();
    let record = Record::default();
    let mut replayed = settings()
        .reconstructor::<QFraction>(&Z, vars.clone())
        .replay(doubled);
    assert_eq!(
        run_multiple(&mut replayed, Form::Points, &record, &values),
        expected
    );
    assert_eq!(record.calls.get(), 0);
    assert_eq!(replayed.stats().unused_replay_samples, 0);

    let record = Record::default();
    let mut removed = settings()
        .reconstructor::<QFraction>(&Z, vars.clone())
        .replay(samples)
        .replay([]);
    assert_eq!(
        run_multiple(&mut removed, Form::Points, &record, &values),
        expected
    );
    assert_eq!(record.calls.get(), probes);
    assert_eq!(removed.stats().replayed_probes, 0);
}

#[test]
fn samples_that_cannot_be_right_are_rejected_before_any_call() {
    let vars = vars(&["x", "y"]);
    let field = field();
    let p = field.get_prime();
    let single = |samples: Vec<ReplaySample>| {
        let calls = Calls::new();
        let mut reconstructor = settings()
            .reconstructor::<Fraction>(&field, vars.clone())
            .replay(samples);
        let result = reconstructor.reconstruct(|f, point| {
            calls.add();
            Some(f.add(&point[0], &point[1]))
        });
        assert_eq!(calls.get(), 0, "{result:?}");
        assert_eq!(reconstructor.stats().probes, 0);
        match result {
            Err(ReconstructionError::InvalidSettings(message)) => message,
            result => panic!("{result:?}"),
        }
    };
    let multiple = |samples: Vec<ReplaySample>| {
        let calls = Calls::new();
        let mut reconstructor = settings()
            .reconstructor::<Fraction>(&field, vars.clone())
            .replay(samples);
        let result = reconstructor.reconstruct_multiple(|f, point| {
            calls.add();
            vec![Some(f.add(&point[0], &point[1]))]
        });
        assert_eq!(calls.get(), 0, "{result:?}");
        match result {
            Err(ReconstructionError::InvalidSettings(message)) => message,
            result => panic!("{result:?}"),
        }
    };
    let value = |point: Vec<u64>, value: Option<u64>| ReplaySample::value(p, point, value);
    let values = |point: Vec<u64>, values| ReplaySample::values(p, point, values);

    let message = single(vec![value(vec![1, 2], Some(3)), value(vec![1, 3], Some(p))]);
    assert!(
        message.contains("sample 1") && message.contains("value"),
        "{message}"
    );
    single(vec![value(vec![1, p], Some(3))]);
    single(vec![value(vec![1], Some(3))]);
    single(vec![
        value(vec![1, 2], Some(3)),
        value(vec![1, 2, 3], Some(3)),
    ]);
    single(vec![value(vec![1, 2], Some(3)), value(vec![1, 2], Some(4))]);
    single(vec![values(vec![1, 2], Some(vec![Some(3)]))]);
    multiple(vec![value(vec![1, 2], Some(3))]);
    multiple(vec![values(vec![1, 2], Some(vec![Some(p)]))]);
    multiple(vec![
        values(vec![1, 2], Some(vec![Some(3)])),
        values(vec![1, 3], Some(vec![Some(3), None])),
    ]);
    let message = multiple(vec![values(vec![1, 2], Some(vec![]))]);
    assert!(message.contains("no values"), "{message}");
    // No value and an unusable prime fit both.
    for samples in [
        vec![value(vec![1, 2], None)],
        vec![ReplaySample::unusable_prime(3)],
    ] {
        let mut reconstructor = settings()
            .reconstructor::<Fraction>(&field, vars.clone())
            .replay(samples.clone());
        assert!(
            reconstructor
                .reconstruct(|f, p| Some(f.add(&p[0], &p[1])))
                .is_ok()
        );
        assert_eq!(reconstructor.stats().unused_replay_samples, 1);
        let mut reconstructor = settings()
            .reconstructor::<Fraction>(&field, vars.clone())
            .replay(samples);
        let results = reconstructor
            .reconstruct_multiple(|f, p| vec![Some(f.add(&p[0], &p[1]))])
            .unwrap();
        assert!(results[0].is_ok());
    }
}

#[test]
fn a_value_vector_of_another_length_fails_the_call() {
    let vars = vars(&["x", "y"]);
    let functions = q_functions(&vars);
    let values = q_values(&functions);
    // A record of the first three functions only.
    let short = |f: &Zp64, p: &[Element]| {
        values(f, p).map(|mut v| {
            v.pop();
            v
        })
    };
    let record = Record::default();
    let mut reconstructor = settings().reconstructor::<QFraction>(&Z, vars.clone());
    run_multiple(&mut reconstructor, Form::Points, &record, &short).unwrap();
    let mut samples = record.take();
    samples.truncate(samples.len() / 2);
    // The replay sets the number of functions, the black box contradicts it.
    let record = Record::default();
    let mut replayed = settings()
        .reconstructor::<QFraction>(&Z, vars.clone())
        .replay(samples);
    let result = run_multiple(&mut replayed, Form::Points, &record, &values);
    assert_eq!(
        result,
        Err(ReconstructionError::OutputCount {
            expected: 3,
            found: 4
        })
    );
    assert_eq!(record.calls.get(), 1);
}

/// The progress callback of the recipe of `Reconstructor::replay`: stop the
/// call when a report shows a record of another call.
fn reject_foreign<T>(progress: &Progress<'_, T>) -> ControlFlow<()> {
    let stats = progress.stats();
    if stats.unused_replay_samples > 0 || stats.replayed_probes == 0 {
        ControlFlow::Break(())
    } else {
        ControlFlow::Continue(())
    }
}

#[test]
fn a_record_of_another_call_is_rejected_after_one_prime() {
    let vars = vars(&["x", "y"]);
    let functions = q_functions(&vars);
    let values = q_values(&functions);
    let stopped = |results: &Results<QFraction>| {
        let stopped = Err(ReconstructionError::Stopped);
        results
            .as_ref()
            .is_ok_and(|results| results.iter().all(|r| *r == stopped))
    };
    for form in FORMS {
        for cores in [1, 4] {
            for lookahead in [Lookahead::None, Lookahead::Certain] {
                let context = format!("{form:?}, {cores} cores, {lookahead:?}");
                let make = || {
                    settings()
                        .cores(cores)
                        .lookahead(lookahead)
                        .reconstructor::<QFraction>(&Z, vars.clone())
                };
                let record = Record::default();
                let mut full = make();
                let expected = run_multiple(&mut full, form, &record, &values);
                let own = record.take();
                let all_calls = full.stats().probes;

                // The record of another seed has samples at the same primes,
                // at other points: the first report already counts those of
                // the first prime, and the last report no more than the call.
                let record = Record::default();
                let _ = run_multiple(&mut make().seed(7), form, &record, &values);
                let foreign = record.take();
                let record = Record::default();
                let (mut replayed, live) = watched(make().replay(foreign.clone()));
                assert_eq!(
                    run_multiple(&mut replayed, form, &record, &values),
                    expected,
                    "{context}"
                );
                let seen = live_counts(&live, replayed.stats(), &context);
                assert!(seen[0].1 > 0, "{context}: {seen:?}");
                assert!(
                    seen.last().unwrap().1 <= replayed.stats().unused_replay_samples,
                    "{context}"
                );

                // The recipe stops such a call at its first report, after the
                // first prime, where the black box ran for a few points.
                let record = Record::default();
                let mut strict = make().replay(foreign).on_progress(reject_foreign);
                let results = run_multiple(&mut strict, form, &record, &values);
                assert!(stopped(&results), "{context}: {results:?}");
                assert_eq!(strict.stats().primes, 1, "{context}");
                assert!(record.calls.get() < all_calls, "{context}");

                // So does a record without a sample at the first prime, here
                // that of the call without the samples of its first prime,
                // which come first, as many as a call stopped there made.
                let record = Record::default();
                let mut first = make().on_progress(|_| ControlFlow::Break(()));
                let _ = run_multiple(&mut first, form, &record, &values);
                let later = own[record.calls.get()..].to_vec();
                assert!(!later.is_empty(), "{context}");
                let record = Record::default();
                let mut strict = make().replay(later).on_progress(reject_foreign);
                let results = run_multiple(&mut strict, form, &record, &values);
                assert!(stopped(&results), "{context}: {results:?}");
                assert_eq!(strict.stats().replayed_probes, 0, "{context}");

                // The record of the call itself, whole or of a call that
                // stopped halfway, is never rejected.
                for samples in [own.clone(), own[..own.len() / 2].to_vec()] {
                    let record = Record::default();
                    let mut strict = make().replay(samples).on_progress(reject_foreign);
                    assert_eq!(
                        run_multiple(&mut strict, form, &record, &values),
                        expected,
                        "{context}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_record_of_a_number_at_another_point_is_rejected_after_one_prime() {
    // x / (y + 1) at two points.
    let eval = |f: &Zp64, p: &[Element]| {
        let den = f.add(&p[1], &f.one());
        (!f.is_zero(&den)).then(|| f.div(&p[0], &den))
    };
    let here: [Rational; 2] = [(10i64.pow(15), 7).into(), (1, 3).into()];
    let there: [Rational; 2] = [(2, 9).into(), 5.into()];
    for cores in [1, 4] {
        let context = format!("{cores} cores");
        let make = |point: &[Rational]| {
            settings()
                .cores(cores)
                .reconstructor::<Rational>(&Q, Arc::new(vec![]))
                .sample_point(point)
        };
        let record = Record::default();
        let expected = run_single(&mut make(&there), Form::Points, &record, &eval);
        let foreign = record.take();

        let record = Record::default();
        let (mut replayed, live) = watched(make(&here).replay(foreign.clone()));
        let result = run_single(&mut replayed, Form::Points, &record, &eval);
        assert_ne!(result, expected, "{context}");
        let seen = live_counts(&live, replayed.stats(), &context);
        assert!(seen[0].1 > 0, "{context}: {seen:?}");
        assert_eq!(replayed.stats().unused_replay_samples, foreign.len());

        let record = Record::default();
        let mut strict = make(&here).replay(foreign).on_progress(reject_foreign);
        let result = run_single(&mut strict, Form::Points, &record, &eval);
        assert_eq!(result, Err(ReconstructionError::Stopped), "{context}");
        // On several cores, the black box ran at the window of primes of the
        // first one read.
        assert_eq!(strict.stats().primes, cores, "{context}");
    }
}

#[test]
fn over_a_prime_field_unused_samples_count_when_the_call_returns() {
    let vars = vars(&["x", "y"]);
    let field = field();
    let num = poly(&field, &vars, "x^2+3*y");
    let den = poly(&field, &vars, "x-y+2");
    let eval = ratio(&num, &den);
    let record = Record::default();
    let make = || settings().reconstructor::<Fraction>(&field, vars.clone());
    let _ = run_single(&mut make().seed(7), Form::Points, &record, &eval);
    let foreign = record.take();
    let record = Record::default();
    let (mut replayed, live) = watched(make().replay(foreign));
    run_single(&mut replayed, Form::Points, &record, &eval).unwrap();
    let seen = live_counts(&live, replayed.stats(), "prime field");
    assert!(!seen.is_empty());
    assert!(seen.iter().all(|&(_, unused)| unused == 0), "{seen:?}");
    assert!(replayed.stats().unused_replay_samples > 0);
}

#[test]
fn learned_univariate_denominators_replay_in_batches() {
    let vars = vars(&["x"]);
    let functions = [
        q_fraction(&vars, "(10^92+1)*x^2+(10^95+2)*x+10^96+3", "(3*x+7)^20"),
        q_fraction(&vars, "(10^85+7)*x+1", "(2*x+3)^8*((10^17+3)*x^2+7*x+11)^3"),
        q_fraction(
            &vars,
            "(x-4)^42+(10^110+13)*(x-4)^19+3",
            "(x-4)^18*(2*x-7)^15",
        ),
        q_fraction(
            &vars,
            "17+(x-3)^40*(x-5)^40+(10^90+7)*(x-3)^30*(x-5)^30",
            "(x-4)^20*(2*x-7)^12",
        ),
        q_fraction(
            &vars,
            "3/(2*x+3)^12+(3*x+7)/((10^95+7)*x^2+(10^70+9)*x+13)",
            "1",
        ),
    ];
    let values = q_values(&functions);
    let make = || {
        settings()
            .cores(2)
            .verification_primes(2)
            .reconstructor::<QFraction>(&Z, vars.clone())
    };
    check_replays(
        make,
        || make().seed(17),
        |r, record| {
            let results = run_multiple(r, Form::Batched, record, &values).unwrap();
            assert!(r.stats().factor_reductions >= 3);
            assert_eq!(
                results.into_iter().map(Result::unwrap).collect::<Vec<_>>(),
                functions
            );
        },
        Record::default,
        true,
        "univariate denominator reuse",
    );
}

#[test]
fn simultaneous_denominators_replay_in_batches_over_q() {
    let vars = vars(&["x"]);
    let functions = (0..4)
        .map(|i| q_fraction(&vars, &format!("(x+{})^32+{}", i + 3, i + 17), "(x-4)^32"))
        .collect::<Vec<_>>();
    let values = q_values(&functions);
    for form in [Form::Batched, Form::Points] {
        let make = || {
            settings()
                .cores(2)
                .verification_primes(2)
                .reconstructor::<QFraction>(&Z, vars.clone())
                .shared_denominator_group(0..4)
        };
        check_replays(
            make,
            || make().seed(17),
            |r, record| {
                let results = run_multiple(r, form, record, &values).unwrap();
                assert_eq!(
                    results.into_iter().map(Result::unwrap).collect::<Vec<_>>(),
                    functions
                );
                assert!(r.stats().probes < 70);
            },
            Record::default,
            true,
            "simultaneous denominators",
        );
    }
}

#[test]
fn later_outputs_supply_denominator_factors_during_replay() {
    let vars = vars(&["x"]);
    let functions = [
        q_fraction(&vars, "(x+2)^54+3", "(x-4)^43*(x-9)^9"),
        q_fraction(&vars, "x+2", "(x-4)^43*(x+7)"),
        q_fraction(&vars, "x+3", "(x-4)^43*(x+8)"),
    ];
    let values = q_values(&functions);
    for form in [Form::Batched, Form::Points] {
        let make = || {
            settings()
                .cores(1)
                .reconstructor::<QFraction>(&Z, vars.clone())
                .reuse_output_factors(true)
        };
        check_replays(
            make,
            || make().seed(17),
            |r, record| {
                let results = run_multiple(r, form, record, &values).unwrap();
                assert_eq!(
                    results.into_iter().map(Result::unwrap).collect::<Vec<_>>(),
                    functions
                );
            },
            Record::default,
            true,
            "factor discovery on cached values",
        );
    }
}

#[test]
fn verify_on_image_primes_replays_mixed_rounds() {
    let vars = vars(&["x"]);
    let functions = [
        q_fraction(&vars, "x+1", "x+2"),
        q_fraction(&vars, "(10^95+33)*x^2+5", "x+3"),
    ];
    let values = q_values(&functions);
    for form in FORMS {
        let make = || {
            QFraction::reconstructor(&Z, &vars)
                .cores(2)
                .verification_primes(2)
        };
        check_replays(
            make,
            || make().seed(17),
            |r, record| {
                let results = run_multiple(r, form, record, &values).unwrap();
                assert_eq!(
                    results.into_iter().map(Result::unwrap).collect::<Vec<_>>(),
                    functions
                );
                assert_eq!(r.output_stats()[0].used_primes, r.stats().used_primes[..3]);
            },
            Record::default,
            true,
            "verification alongside another image",
        );
    }
}
