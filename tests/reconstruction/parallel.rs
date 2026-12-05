//! Batched oracles (`BlackBox::batched`): batches that hold the points announced ahead,
//! one prime at a time, with the results, the work and the points used of the
//! per-point oracle on every path of the reconstruction; errors and limits at
//! the point at which the per-point oracle meets them; and the errors of a
//! batch. Per-point oracles on several cores: the points and work of the
//! batched oracle whatever the timing, one prime at a time, one clone per
//! thread, and errors, limits and panics that stop every thread.
use crate::common::*;
use std::{
    convert::Infallible,
    panic::{self, AssertUnwindSafe},
    sync::mpsc,
    thread::{self, ThreadId},
    time::Instant,
};
use symbolica::poly::reconstruction::{Batch, BlackBox, OracleValue, Priority};

/// The value of a per-point oracle, in the form that takes every answer.
type Value<E> = Result<OracleValue<Element>, E>;

/// A batch as the batched oracle received it.
#[derive(Clone, Debug)]
struct Record {
    prime: u64,
    points: Vec<Vec<Element>>,
    priorities: Vec<Priority>,
    blocking: usize,
    required: usize,
}

impl Record {
    fn of(batch: &Batch<'_>) -> Self {
        Self {
            prime: batch.prime(),
            points: batch.points().map(<[Element]>::to_vec).collect(),
            priorities: (0..batch.len()).map(|i| batch.priority(i)).collect(),
            blocking: batch.blocking(),
            required: batch.required(),
        }
    }
}

/// A call of `reconstruct` with an infallible oracle.
type Single<T> = Run<Result<T, ReconstructionError>>;

/// The outcome of a call and the points at which the oracle was evaluated.
struct Run<R> {
    result: R,
    stats: ReconstructionStats,
    output_stats: Vec<ReconstructionStats>,
    /// Every evaluated point with its prime, in the order of evaluation.
    points: Vec<(u64, Vec<Element>)>,
    /// The batches of a batched oracle.
    batches: Vec<Record>,
}

impl<R> Run<R> {
    fn new<T: ReconstructionOutput>(
        reconstructor: &Reconstructor<T>,
        result: R,
        batches: Vec<Record>,
    ) -> Self {
        let points = batches
            .iter()
            .flat_map(|b| b.points.iter().map(|p| (b.prime, p.clone())))
            .collect();
        Self {
            result,
            stats: reconstructor.stats().clone(),
            output_stats: reconstructor.output_stats().to_vec(),
            points,
            batches,
        }
    }

    /// The size of the largest batch at `prime`.
    fn largest_batch_at(&self, prime: u64) -> usize {
        let at = self.batches.iter().filter(|b| b.prime == prime);
        at.map(|b| b.points.len()).max().unwrap_or(0)
    }
}

/// `reconstructor.reconstruct` with the per-point oracle `value`; each call
/// is recorded as a batch of one point.
fn per_point<T: ReconstructionOutput, E: Send>(
    mut reconstructor: Reconstructor<T>,
    value: &(impl Fn(&Zp64, &[Element]) -> Value<E> + Sync),
) -> Run<Result<T, ReconstructionError<E>>> {
    let calls = Mutex::new(Vec::new());
    let result = reconstructor.reconstruct(|f, p| {
        calls.lock().unwrap().push(Record {
            prime: f.get_prime(),
            points: vec![p.to_vec()],
            priorities: vec![Priority::Blocking],
            blocking: 1,
            required: 1,
        });
        value(f, p)
    });
    Run::new(&reconstructor, result, calls.into_inner().unwrap())
}

/// `reconstructor.reconstruct` with `value` as a batched oracle, which
/// evaluates every point of a batch in order.
fn in_batches<T: ReconstructionOutput, E: Send>(
    mut reconstructor: Reconstructor<T>,
    value: &(impl Fn(&Zp64, &[Element]) -> Value<E> + Sync),
) -> Run<Result<T, ReconstructionError<E>>> {
    let mut batches = Vec::new();
    let result = reconstructor.reconstruct(BlackBox::batched(|batch| {
        batches.push(Record::of(batch));
        batch
            .points()
            .map(|p| value(batch.field(), p))
            .collect::<Vec<_>>()
    }));
    Run::new(&reconstructor, result, batches)
}

/// [`per_point`] for `reconstruct_multiple` with value vectors.
fn per_point_multiple<T: ReconstructionOutput>(
    mut reconstructor: Reconstructor<T>,
    values: &(impl Fn(&Zp64, &[Element]) -> Vec<Option<Element>> + Sync),
) -> Run<Result<Vec<Result<T, ReconstructionError>>, ReconstructionError>> {
    let calls = Mutex::new(Vec::new());
    let result = reconstructor.reconstruct_multiple(|f, p| {
        calls.lock().unwrap().push(Record {
            prime: f.get_prime(),
            points: vec![p.to_vec()],
            priorities: vec![Priority::Blocking],
            blocking: 1,
            required: 1,
        });
        values(f, p)
    });
    Run::new(&reconstructor, result, calls.into_inner().unwrap())
}

/// [`in_batches`] for `reconstruct_multiple` with value vectors.
fn in_batches_multiple<T: ReconstructionOutput>(
    mut reconstructor: Reconstructor<T>,
    values: &(impl Fn(&Zp64, &[Element]) -> Vec<Option<Element>> + Sync),
) -> Run<Result<Vec<Result<T, ReconstructionError>>, ReconstructionError>> {
    let mut batches = Vec::new();
    let result = reconstructor.reconstruct_multiple(BlackBox::batched(|batch| {
        batches.push(Record::of(batch));
        batch
            .points()
            .map(|p| values(batch.field(), p))
            .collect::<Vec<_>>()
    }));
    Run::new(&reconstructor, result, batches)
}

/// The oracle of `num / den` over its prime field.
fn zp_value<'a>(
    num: &'a Poly,
    den: &'a Poly,
) -> impl Fn(&Zp64, &[Element]) -> Value<Infallible> + Sync + 'a {
    move |f, p| Ok(ratio(num, den)(f, p).map_or(OracleValue::Unusable, OracleValue::Value))
}

/// The oracle of `f` over Q.
fn q_value(f: &QFraction) -> impl Fn(&Zp64, &[Element]) -> Value<Infallible> + Sync + '_ {
    move |field, p| Ok(q_oracle(f)(field, p).map_or(OracleValue::Unusable, OracleValue::Value))
}

/// Check that the batches came one prime at a time and in the documented
/// shape: the point waited for first, then the required points, and no
/// point waited for only in the last batch at a prime.
#[track_caller]
fn assert_well_formed(batches: &[Record]) {
    let mut primes = Vec::new();
    for (i, batch) in batches.iter().enumerate() {
        if primes.last() != Some(&batch.prime) {
            assert!(!primes.contains(&batch.prime), "back at {}", batch.prime);
            primes.push(batch.prime);
        }
        let count = |p: fn(&Priority) -> bool| batch.priorities.iter().filter(|q| p(q)).count();
        assert!(!batch.points.is_empty() && batch.priorities.is_sorted());
        assert_eq!(batch.blocking, count(|p| *p == Priority::Blocking));
        assert_eq!(batch.required, count(|p| *p <= Priority::Certain));
        assert!(batch.blocking <= 1, "{batch:?}");
        if batch.blocking == 0 {
            assert!(
                batches
                    .get(i + 1)
                    .is_none_or(|next| next.prime != batch.prime)
            );
        }
    }
}

/// Check that the batched call `batched` did what the per-point call
/// `serial` did: the same result and work, with every point that `serial`
/// used evaluated once, and `unused_probes` more points.
#[track_caller]
fn assert_same_work<R: PartialEq + std::fmt::Debug>(serial: &Run<R>, batched: &Run<R>) {
    assert_eq!(batched.result, serial.result);
    assert_eq!(batched.output_stats, serial.output_stats);
    let mut stats = batched.stats.clone();
    assert_eq!(stats.batches, batched.batches.len());
    assert_eq!(stats.probes, batched.points.len());
    stats.probes -= stats.unused_probes;
    (stats.unused_probes, stats.batches) = (0, 0);
    assert_eq!(stats, serial.stats);
    let evaluated: HashSet<_> = batched.points.iter().collect();
    assert_eq!(
        evaluated.len(),
        batched.points.len(),
        "a point evaluated twice"
    );
    assert!(serial.points.iter().all(|p| evaluated.contains(p)));
    assert_well_formed(&batched.batches);
}

/// [`assert_same_work`], and check that without lookahead every batch is
/// the one point of a per-point call, in the same order.
#[track_caller]
fn assert_same_work_in_batches<T: ReconstructionOutput + PartialEq + std::fmt::Debug>(
    settings: &Settings,
    ring: &T::Ring,
    vars: &Arc<Vec<PolyVariable>>,
    value: &(impl Fn(&Zp64, &[Element]) -> Value<Infallible> + Sync),
) -> (Single<T>, Single<T>) {
    let serial = per_point(settings.reconstructor::<T>(ring, vars.clone()), value);
    let batched = in_batches(settings.reconstructor::<T>(ring, vars.clone()), value);
    assert_same_work(&serial, &batched);
    let none = settings.clone().lookahead(Lookahead::None);
    let one_by_one = in_batches(none.reconstructor::<T>(ring, vars.clone()), value);
    assert_same_work(&serial, &one_by_one);
    assert_eq!(one_by_one.points, serial.points);
    assert_eq!(one_by_one.stats.unused_probes, 0);
    (serial, batched)
}

#[test]
fn batches_over_a_prime_field_hold_points_announced_ahead() {
    let field = field();
    let xyz = vars(&["x", "y", "z"]);
    let (n, d) = (
        poly(&field, &xyz, "x^3*y+3*y*z-1"),
        poly(&field, &xyz, "(x+y+1)^2*(x*z+5)"),
    );
    for method in [
        Automatic,
        HuMonagan,
        CuytLee,
        CuytLeePruned,
        BalancedZippel,
        BalancedZippelSeparated,
    ] {
        let settings = settings().method(method);
        let (serial, batched) =
            assert_same_work_in_batches::<Fraction>(&settings, &field, &xyz, &zp_value(&n, &d));
        assert!(serial.result.is_ok(), "{method:?}");
        assert!(
            batched.largest_batch_at(field.get_prime()) > 1,
            "{method:?}: {:?}",
            batched.stats
        );
        assert!(batched.stats.batches < serial.stats.probes, "{method:?}");
    }
    let p = poly(&field, &xyz, "x^20*y+3*z^7+x*y*z");
    let one = poly(&field, &xyz, "1");
    let settings = settings().method(PolynomialBma);
    assert_same_work_in_batches::<Poly>(&settings, &field, &xyz, &zp_value(&p, &one));
}

#[test]
fn every_phase_over_q_evaluates_points_ahead() {
    // The images after the first reuse its support, and every candidate is
    // checked at a prime of its own: each prime holds one kind of phase.
    let xy = vars(&["x", "y"]);
    let f = q_fraction(&xy, "123456789012345678901/7*x^3+y", "(x+y+3)*(2*x-5)");
    let (serial, batched) =
        assert_same_work_in_batches::<QFraction>(&settings(), &Z, &xy, &q_value(&f));
    assert_eq!(serial.result, Ok(f.clone()));
    let stats = &serial.stats;
    assert!(
        stats.support_reuses >= 1 && stats.support_fallbacks == 0,
        "{stats:?}"
    );
    for prime in &stats.used_primes {
        assert!(batched.largest_batch_at(*prime) > 1, "{prime}: {stats:?}");
    }
    // Without the reuse of the support.
    let settings = settings().reuse_coefficients(false);
    let (_, batched) = assert_same_work_in_batches::<QFraction>(&settings, &Z, &xy, &q_value(&f));
    for prime in &batched.stats.used_primes {
        assert!(batched.largest_batch_at(*prime) > 1, "{prime}");
    }
}

/// The points evaluated ahead and never used in a batched reconstruction of
/// `value` with `settings`, with their primes.
fn stranded<T: ReconstructionOutput>(
    settings: &Settings,
    ring: &T::Ring,
    vars: &Arc<Vec<PolyVariable>>,
    value: &(impl Fn(&Zp64, &[Element]) -> Value<Infallible> + Sync),
) -> Vec<(u64, Vec<Element>)> {
    let serial = per_point(settings.reconstructor::<T>(ring, vars.clone()), value);
    let batched = in_batches(settings.reconstructor::<T>(ring, vars.clone()), value);
    let used: HashSet<_> = serial.points.iter().collect();
    let stranded: Vec<_> = batched
        .points
        .iter()
        .filter(|p| !used.contains(p))
        .cloned()
        .collect();
    assert_eq!(stranded.len(), batched.stats.unused_probes);
    stranded
}

/// `value`, with the answer `answer` at the point `at` modulo its prime.
fn except<'a, E>(
    value: &'a (impl Fn(&Zp64, &[Element]) -> Value<Infallible> + Sync),
    at: &'a (u64, Vec<Element>),
    answer: impl Fn() -> Value<E> + Sync + 'a,
) -> impl Fn(&Zp64, &[Element]) -> Value<E> + Sync + 'a {
    move |f, p| {
        if f.get_prime() == at.0 && p == at.1 {
            answer()
        } else {
            value(f, p).map_err(|e| match e {})
        }
    }
}

#[test]
fn errors_count_only_at_points_that_are_used() {
    // Here an attempt ends before it reads all the points that it announced.
    let field = field();
    let xyz = vars(&["x", "y", "z"]);
    let (n, d) = (
        poly(&field, &xyz, "x^3*y+3*y*z-1"),
        poly(&field, &xyz, "(x+y+1)^2*(x*z+5)"),
    );
    let value = zp_value(&n, &d);
    let separated = settings().method(BalancedZippelSeparated);
    let stranded = stranded::<Fraction>(&separated, &field, &xyz, &value);
    assert!(!stranded.is_empty());
    for at in &stranded {
        let failing = except(&value, at, || Err(at.1.clone()));
        let run = in_batches(separated.reconstructor(&field, xyz.clone()), &failing);
        assert_eq!(run.result, Ok(fraction(&n, &d)));
    }

    // At a point that is used, the error is that of the per-point oracle,
    // with the same work.
    let settings = settings();
    let used = per_point::<Fraction, _>(settings.reconstructor(&field, xyz.clone()), &value).points;
    for at in [
        &used[0],
        &used[1],
        &used[used.len() / 2],
        used.last().unwrap(),
    ] {
        let failing = except(&value, at, || Err(at.1.clone()));
        let serial =
            per_point::<Fraction, _>(settings.reconstructor(&field, xyz.clone()), &failing);
        assert_eq!(
            serial.result,
            Err(ReconstructionError::Oracle(at.1.clone()))
        );
        let batched = in_batches(settings.reconstructor(&field, xyz.clone()), &failing);
        assert_same_work(&serial, &batched);
        // Likewise for an unusable prime, which ends a call over `Z_p`.
        let unusable = except(&value, at, || {
            Ok::<_, Infallible>(OracleValue::UnusablePrime)
        });
        let serial =
            per_point::<Fraction, _>(settings.reconstructor(&field, xyz.clone()), &unusable);
        assert_eq!(serial.result, Err(ReconstructionError::UnusablePrime));
        let batched = in_batches(settings.reconstructor(&field, xyz.clone()), &unusable);
        assert_same_work(&serial, &batched);
    }
}

#[test]
fn an_unusable_prime_over_q_is_skipped_as_with_the_per_point_oracle() {
    let xy = vars(&["x", "y"]);
    let f = q_fraction(&xy, "123456789012345678901/7*x^3+y", "(x+y+3)*(2*x-5)");
    let value = q_value(&f);
    let used_primes = per_point::<QFraction, _>(settings().reconstructor(&Z, xy.clone()), &value)
        .stats
        .used_primes;
    // An image prime and the verification prime of the first candidate.
    for unusable in [used_primes[1], used_primes[2]] {
        let rejecting = |field: &Zp64, p: &[Element]| {
            if field.get_prime() == unusable {
                Ok(OracleValue::UnusablePrime)
            } else {
                value(field, p)
            }
        };
        let (serial, _) =
            assert_same_work_in_batches::<QFraction>(&settings(), &Z, &xy, &rejecting);
        assert_eq!(serial.result, Ok(f.clone()));
        assert_eq!(serial.stats.unusable_primes, 1);
    }
}

#[test]
fn the_probe_limit_stops_at_the_point_of_the_per_point_oracle() {
    let field = field();
    let xyz = vars(&["x", "y", "z"]);
    let (n, d) = (
        poly(&field, &xyz, "x^3*y+3*y*z-1"),
        poly(&field, &xyz, "(x+y+1)^2*(x*z+5)"),
    );
    let value = zp_value(&n, &d);
    let probes = per_point::<Fraction, _>(settings().reconstructor(&field, xyz.clone()), &value)
        .stats
        .probes;
    for limit in [1, 2, 5, probes / 2, probes - 1] {
        let settings = settings().max_probes(limit);
        let serial = per_point::<Fraction, _>(settings.reconstructor(&field, xyz.clone()), &value);
        assert_eq!(serial.result, Err(ReconstructionError::ProbeLimit));
        let batched = in_batches(settings.reconstructor(&field, xyz.clone()), &value);
        assert_same_work(&serial, &batched);
        assert!(batched.stats.unused_probes <= limit, "{limit}");
    }
    // Over Q the limit holds for all primes together.
    let xy = vars(&["x", "y"]);
    let f = q_fraction(&xy, "123456789012345678901/7*x^3+y", "(x+y+3)*(2*x-5)");
    let value = q_value(&f);
    let probes = per_point::<QFraction, _>(settings().reconstructor(&Z, xy.clone()), &value)
        .stats
        .probes;
    for limit in [probes / 2, probes - 1] {
        let settings = settings().max_probes(limit);
        let serial = per_point::<QFraction, _>(settings.reconstructor(&Z, xy.clone()), &value);
        assert_eq!(serial.result, Err(ReconstructionError::ProbeLimit));
        let batched = in_batches(settings.reconstructor(&Z, xy.clone()), &value);
        assert_same_work(&serial, &batched);
        assert!(batched.stats.unused_probes <= limit, "{limit}");
    }
}

#[test]
fn value_vectors_are_checked_where_the_per_point_oracle_checks_them() {
    let field = field();
    let xy = vars(&["x", "y"]);
    let functions = [
        fraction(&poly(&field, &xy, "x+y"), &poly(&field, &xy, "x-y+3")),
        fraction(&poly(&field, &xy, "x*y^2"), &poly(&field, &xy, "x+2")),
    ];
    let values = |f: &Zp64, p: &[Element]| -> Vec<Option<Element>> {
        functions
            .iter()
            .map(|g| ratio(&g.numerator, &g.denominator)(f, p))
            .collect()
    };
    let serial =
        per_point_multiple::<Fraction>(settings().reconstructor(&field, xy.clone()), &values);
    let batched =
        in_batches_multiple::<Fraction>(settings().reconstructor(&field, xy.clone()), &values);
    assert_eq!(serial.result, Ok(functions.clone().map(Ok).to_vec()));
    assert_same_work(&serial, &batched);
    assert!(batched.batches.len() < serial.batches.len());

    // A vector of another length, at points that depend only on the point.
    let uneven = |f: &Zp64, p: &[Element]| {
        let mut v = values(f, p);
        if f.from_element(&p[0]) % 5 == 0 {
            v.push(None);
        }
        v
    };
    let serial =
        per_point_multiple::<Fraction>(settings().reconstructor(&field, xy.clone()), &uneven);
    assert!(
        matches!(serial.result, Err(ReconstructionError::OutputCount { .. })),
        "{:?}",
        serial.result
    );
    let batched =
        in_batches_multiple::<Fraction>(settings().reconstructor(&field, xy.clone()), &uneven);
    assert_same_work(&serial, &batched);

    // A hint for an output that the first vector does not have.
    let hinted = || {
        settings()
            .reconstructor::<Fraction>(&field, xy.clone())
            .output_denominator_hint(2, parse!("x+1").to_polynomial::<_, u16>(&Z, xy.clone()), 1)
    };
    let serial = per_point_multiple(hinted(), &values);
    assert!(
        matches!(&serial.result, Err(ReconstructionError::InvalidSettings(e)) if e.contains("output 2")),
        "{:?}",
        serial.result
    );
    assert_same_work(&serial, &in_batches_multiple(hinted(), &values));
}

#[test]
fn a_batch_must_answer_its_required_points() {
    let field = field();
    let xy = vars(&["x", "y"]);
    let (n, d) = (poly(&field, &xy, "x^2+y"), poly(&field, &xy, "x-3*y+1"));
    let value = zp_value(&n, &d);
    for extra in [false, true] {
        let mut reconstructor = settings().reconstructor::<Fraction>(&field, xy.clone());
        let mut batches = Vec::new();
        let result = reconstructor.reconstruct(BlackBox::batched(|batch| {
            batches.push(Record::of(batch));
            let mut values: Vec<_> = batch.points().map(|p| value(batch.field(), p)).collect();
            if batches.len() == 3 {
                if extra {
                    values.push(Ok(OracleValue::Unusable));
                } else {
                    values.truncate(batch.required() - 1);
                }
            }
            values
        }));
        let last = batches.last().unwrap();
        assert_eq!(
            result.unwrap_err(),
            ReconstructionError::BatchValues {
                points: last.points.len(),
                required: last.required,
                values: if extra {
                    last.points.len() + 1
                } else {
                    last.required - 1
                },
            }
        );
        let stats = reconstructor.stats();
        assert_eq!(batches.len(), 3);
        assert_eq!(stats.batches, 3);
        let points: usize = batches.iter().map(|b| b.points.len()).sum();
        assert_eq!(stats.probes, points);
    }

    // An error first fails the whole batch, and the vector may be shorter.
    let mut reconstructor = settings().reconstructor::<Fraction>(&field, xy.clone());
    let result = reconstructor.reconstruct(BlackBox::batched(|_| {
        vec![Err::<OracleValue<_>, _>("down")]
    }));
    assert_eq!(result.unwrap_err(), ReconstructionError::Oracle("down"));
    assert_eq!(reconstructor.stats().batches, 1);
}

#[test]
fn settings_of_threads_are_validated() {
    let field = field();
    let x = vars(&["x"]);
    let (result, stats) = try_reconstruct::<Fraction, _>(
        &settings().cores(0),
        &field,
        x.clone(),
        |_, _| -> Option<Element> { panic!("unexpected oracle call") },
    );
    assert!(matches!(
        result,
        Err(ReconstructionError::InvalidSettings(_))
    ));
    assert_eq!(stats.probes, 0);
    // Any positive number of cores gives the result of one, and here, where
    // no point is announced and then not used, also its work.
    let (n, d) = (poly(&field, &x, "x^2+1"), poly(&field, &x, "x-3"));
    let one = reconstruct(&field, &x, ratio(&n, &d), &settings());
    let many = reconstruct(&field, &x, ratio(&n, &d), &settings().cores(64));
    assert_eq!(one, many);
}

/// Whether `cores` threads evaluate a per-point oracle: without a license
/// for several threads, the call runs on the calling thread alone.
fn threads_allowed(cores: usize) -> bool {
    LicenseManager::max_threads(cores) > 1
}

/// What the clones of an oracle on threads share: the count of clones and
/// the calls.
#[derive(Default)]
struct Shared {
    clones: AtomicUsize,
    calls: Mutex<CallLog>,
}

/// The calls of an oracle on threads.
#[derive(Default)]
struct CallLog {
    /// Every evaluated point with its prime, in the order in which the calls
    /// started.
    points: Vec<(u64, Vec<Element>)>,
    /// The threads that called the oracle.
    threads: HashSet<ThreadId>,
    /// The calls that run, at `prime`.
    running: usize,
    prime: u64,
    /// A call started at another prime than a call that was running.
    mixed_primes: bool,
}

/// What the threads of a call did, besides the points they evaluated.
#[derive(Debug)]
struct Threads {
    clones: usize,
    threads: usize,
    /// The calling thread called the oracle.
    on_caller: bool,
    mixed_primes: bool,
}

/// The part of an oracle that each clone owns, as an evaluator with its
/// buffers would be: it must stay on the thread that first calls it. Its
/// clones are counted.
struct Own<'a> {
    shared: &'a Shared,
    thread: Option<ThreadId>,
}

impl Clone for Own<'_> {
    fn clone(&self) -> Self {
        self.shared.clones.fetch_add(1, Relaxed);
        Self {
            shared: self.shared,
            thread: None,
        }
    }
}

impl Own<'_> {
    /// Record a call at `point`, and return `value` of it. Points whose
    /// coordinates hash to some residues take longer, or yield the thread,
    /// so that the threads finish in varying order.
    fn call<V>(&mut self, field: &Zp64, point: &[Element], value: impl FnOnce() -> V) -> V {
        let id = thread::current().id();
        assert_eq!(
            *self.thread.get_or_insert(id),
            id,
            "a clone of the oracle moved to another thread"
        );
        let prime = field.get_prime();
        {
            let mut calls = self.shared.calls.lock().unwrap();
            calls.mixed_primes |= calls.running > 0 && calls.prime != prime;
            calls.running += 1;
            calls.prime = prime;
            calls.points.push((prime, point.to_vec()));
            calls.threads.insert(id);
        }
        let hash = point.iter().fold(prime, |h, x| {
            h.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ field.from_element(x)
        });
        match hash % 4 {
            0 => thread::sleep(Duration::from_micros(20)),
            1 => thread::yield_now(),
            _ => {}
        }
        let value = value();
        self.shared.calls.lock().unwrap().running -= 1;
        value
    }
}

impl Shared {
    /// The calls as a run of batches of one point, and what the threads did.
    fn finish<T: ReconstructionOutput, R>(
        self,
        reconstructor: &Reconstructor<T>,
        result: R,
    ) -> (Run<R>, Threads) {
        let calls = self.calls.into_inner().unwrap();
        assert_eq!(calls.running, 0, "a call runs after the reconstruction");
        let batches = calls
            .points
            .into_iter()
            .map(|(prime, point)| Record {
                prime,
                points: vec![point],
                priorities: vec![Priority::Blocking],
                blocking: 1,
                required: 1,
            })
            .collect();
        let threads = Threads {
            clones: self.clones.into_inner(),
            threads: calls.threads.len(),
            on_caller: calls.threads.contains(&thread::current().id()),
            mixed_primes: calls.mixed_primes,
        };
        (Run::new(reconstructor, result, batches), threads)
    }
}

/// `reconstructor.reconstruct` with the per-point oracle `value`, on the
/// threads of its `cores`.
fn on_threads<T: ReconstructionOutput, E: Send>(
    mut reconstructor: Reconstructor<T>,
    value: &(impl Fn(&Zp64, &[Element]) -> Value<E> + Sync),
) -> (Run<Result<T, ReconstructionError<E>>>, Threads) {
    let shared = Shared::default();
    let mut own = Own {
        shared: &shared,
        thread: None,
    };
    let result =
        reconstructor.reconstruct(move |f: &Zp64, p: &[Element]| own.call(f, p, || value(f, p)));
    shared.finish(&reconstructor, result)
}

/// A call of `reconstruct_multiple` with an infallible oracle.
type Multiple<T> = Run<Result<Vec<Result<T, ReconstructionError>>, ReconstructionError>>;

/// [`on_threads`] for `reconstruct_multiple` with value vectors.
fn on_threads_multiple<T: ReconstructionOutput>(
    mut reconstructor: Reconstructor<T>,
    values: &(impl Fn(&Zp64, &[Element]) -> Vec<Option<Element>> + Sync),
) -> (Multiple<T>, Threads) {
    let shared = Shared::default();
    let mut own = Own {
        shared: &shared,
        thread: None,
    };
    let result = reconstructor
        .reconstruct_multiple(move |f: &Zp64, p: &[Element]| own.call(f, p, || values(f, p)));
    shared.finish(&reconstructor, result)
}

/// Check that the call `pooled` on `cores` threads evaluated the points of
/// `expected`, each once, with its result and work (apart from batches), at
/// one prime at a time, and with at most one clone of the oracle and one
/// thread per core.
#[track_caller]
fn assert_same_evaluation<R: PartialEq + std::fmt::Debug>(
    expected: &Run<R>,
    pooled: &Run<R>,
    threads: &Threads,
    cores: usize,
) {
    assert_eq!(pooled.result, expected.result);
    assert_eq!(pooled.output_stats, expected.output_stats);
    let mut stats = expected.stats.clone();
    stats.batches = 0;
    assert_eq!(pooled.stats, stats);
    assert_eq!(pooled.stats.probes, pooled.points.len());
    let evaluated: HashSet<_> = pooled.points.iter().collect();
    assert_eq!(
        evaluated.len(),
        pooled.points.len(),
        "a point evaluated twice"
    );
    assert_eq!(evaluated, expected.points.iter().collect());
    assert_one_prime_at_a_time(pooled, threads);
    assert!(threads.clones <= cores, "{threads:?}");
    assert!(threads.threads <= cores, "{threads:?}");
}

/// Check that the calls of `pooled` came one prime at a time.
#[track_caller]
fn assert_one_prime_at_a_time<R>(pooled: &Run<R>, threads: &Threads) {
    assert!(!threads.mixed_primes, "calls at two primes ran together");
    let mut primes = Vec::new();
    for (prime, _) in &pooled.points {
        if primes.last() != Some(prime) {
            assert!(!primes.contains(prime), "back at {prime}");
            primes.push(*prime);
        }
    }
}

/// The run that a call on `cores` threads must match: that of the batched
/// oracle when the threads are allowed, otherwise that of the per-point
/// oracle on one thread.
fn expected_on<T: ReconstructionOutput>(
    cores: usize,
    settings: &Settings,
    ring: &T::Ring,
    vars: &Arc<Vec<PolyVariable>>,
    value: &(impl Fn(&Zp64, &[Element]) -> Value<Infallible> + Sync),
) -> Single<T> {
    if threads_allowed(cores) {
        in_batches(settings.reconstructor(ring, vars.clone()), value)
    } else {
        per_point(settings.reconstructor(ring, vars.clone()), value)
    }
}

/// Check that calls on 1, 2 and 8 threads evaluate what they must (see
/// [`expected_on`]), and one thread exactly the per-point calls, in order,
/// without a clone of the oracle.
#[track_caller]
fn assert_same_evaluation_on_threads<T: ReconstructionOutput + PartialEq + std::fmt::Debug>(
    settings: &Settings,
    ring: &T::Ring,
    vars: &Arc<Vec<PolyVariable>>,
    value: &(impl Fn(&Zp64, &[Element]) -> Value<Infallible> + Sync),
) -> Single<T> {
    let serial = per_point(settings.reconstructor::<T>(ring, vars.clone()), value);
    let (one, threads) = on_threads(
        settings.clone().cores(1).reconstructor(ring, vars.clone()),
        value,
    );
    assert_eq!(one.points, serial.points);
    assert_eq!(one.result, serial.result);
    assert_eq!(one.stats, serial.stats);
    assert_eq!((threads.clones, threads.threads), (0, 1));
    assert!(threads.on_caller);
    for cores in [2, 8] {
        let expected = expected_on(cores, settings, ring, vars, value);
        let pooled = settings.clone().cores(cores);
        let (pooled, threads) = on_threads(pooled.reconstructor::<T>(ring, vars.clone()), value);
        assert_same_evaluation(&expected, &pooled, &threads, cores);
        assert_eq!(pooled.output_stats, serial.output_stats);
        // Only the workers call the oracle, each with its own clone.
        if threads_allowed(cores) {
            assert!(!threads.on_caller && threads.clones == threads.threads);
        }
    }
    // Without lookahead the threads evaluate the points of the per-point
    // oracle, one at a time and in the same order.
    let none = settings.clone().lookahead(Lookahead::None).cores(8);
    let (pooled, threads) = on_threads(none.reconstructor::<T>(ring, vars.clone()), value);
    assert_same_evaluation(&serial, &pooled, &threads, 8);
    assert_eq!(pooled.points, serial.points);
    serial
}

#[test]
fn threads_evaluate_the_points_of_the_batched_oracle() {
    let field = field();
    let xyz = vars(&["x", "y", "z"]);
    let (n, d) = (
        poly(&field, &xyz, "x^3*y+3*y*z-1"),
        poly(&field, &xyz, "(x+y+1)^2*(x*z+5)"),
    );
    for method in [Automatic, HuMonagan, BalancedZippelSeparated] {
        let settings = settings().method(method);
        let serial = assert_same_evaluation_on_threads::<Fraction>(
            &settings,
            &field,
            &xyz,
            &zp_value(&n, &d),
        );
        assert_eq!(serial.result, Ok(fraction(&n, &d)), "{method:?}");
        // One output keeps the method that `Automatic` selects.
        assert!(!serial.stats.selected_methods.is_empty());
    }
    let p = poly(&field, &xyz, "x^20*y+3*z^7+x*y*z");
    let one = poly(&field, &xyz, "1");
    let bma = settings().method(PolynomialBma);
    assert_same_evaluation_on_threads::<Poly>(&bma, &field, &xyz, &zp_value(&p, &one));

    // Over Q, with the reuse of the support.
    let xy = vars(&["x", "y"]);
    let f = q_fraction(&xy, "123456789012345678901/7*x^3+y", "(x+y+3)*(2*x-5)");
    let serial = assert_same_evaluation_on_threads::<QFraction>(&settings(), &Z, &xy, &q_value(&f));
    assert_eq!(serial.result, Ok(f));
}

#[test]
fn value_vectors_on_threads_are_those_of_the_batched_oracle() {
    let field = field();
    let xy = vars(&["x", "y"]);
    let functions = [
        fraction(&poly(&field, &xy, "x+y"), &poly(&field, &xy, "x-y+3")),
        fraction(&poly(&field, &xy, "x*y^2"), &poly(&field, &xy, "x+2")),
        fraction(&poly(&field, &xy, "x^3+y^2+1"), &poly(&field, &xy, "1")),
    ];
    let values = |f: &Zp64, p: &[Element]| -> Vec<Option<Element>> {
        functions
            .iter()
            .map(|g| ratio(&g.numerator, &g.denominator)(f, p))
            .collect()
    };
    let cores = 4;
    let expected = if threads_allowed(cores) {
        in_batches_multiple::<Fraction>(settings().reconstructor(&field, xy.clone()), &values)
    } else {
        per_point_multiple::<Fraction>(settings().reconstructor(&field, xy.clone()), &values)
    };
    let pooled = settings().cores(cores).reconstructor(&field, xy.clone());
    let (pooled, threads) = on_threads_multiple::<Fraction>(pooled, &values);
    assert_eq!(pooled.result, Ok(functions.clone().map(Ok).to_vec()));
    assert_same_evaluation(&expected, &pooled, &threads, cores);

    // A vector of another length ends the call where the per-point oracle
    // meets it.
    let uneven = |f: &Zp64, p: &[Element]| {
        let mut v = values(f, p);
        if f.from_element(&p[0]) % 5 == 0 {
            v.push(None);
        }
        v
    };
    let serial =
        per_point_multiple::<Fraction>(settings().reconstructor(&field, xy.clone()), &uneven);
    let pooled = settings().cores(cores).reconstructor(&field, xy.clone());
    let (pooled, threads) = on_threads_multiple::<Fraction>(pooled, &uneven);
    assert_eq!(pooled.result, serial.result);
    assert_eq!(pooled.output_stats, serial.output_stats);
    assert_one_prime_at_a_time(&pooled, &threads);
}

/// Check that the call `pooled` on threads that ended with an error met it
/// where the per-point call `serial` did, with the same work of each output,
/// and evaluated every point that `serial` did, once.
#[track_caller]
fn assert_used_as_on_one_thread<R: PartialEq + std::fmt::Debug>(
    serial: &Run<R>,
    pooled: &Run<R>,
    threads: &Threads,
) {
    assert_eq!(pooled.result, serial.result);
    assert_eq!(pooled.output_stats, serial.output_stats);
    let evaluated: HashSet<_> = pooled.points.iter().collect();
    assert_eq!(
        evaluated.len(),
        pooled.points.len(),
        "a point evaluated twice"
    );
    assert_eq!(pooled.stats.probes, pooled.points.len());
    assert!(serial.points.iter().all(|p| evaluated.contains(p)));
    assert_one_prime_at_a_time(pooled, threads);
}

#[test]
fn errors_on_threads_count_only_at_points_that_are_used() {
    let field = field();
    let xyz = vars(&["x", "y", "z"]);
    let (n, d) = (
        poly(&field, &xyz, "x^3*y+3*y*z-1"),
        poly(&field, &xyz, "(x+y+1)^2*(x*z+5)"),
    );
    let value = zp_value(&n, &d);
    let cores = 4;
    let separated = settings().method(BalancedZippelSeparated);
    for at in &stranded::<Fraction>(&separated, &field, &xyz, &value) {
        let failing = except(&value, at, || Err(at.1.clone()));
        let reconstructor = separated
            .clone()
            .cores(cores)
            .reconstructor(&field, xyz.clone());
        let (run, _) = on_threads(reconstructor, &failing);
        assert_eq!(run.result, Ok(fraction(&n, &d)));
    }

    // At a point that is used, the error is that of the per-point oracle,
    // which each output met at the same point. The threads may have
    // evaluated other points meanwhile.
    let settings = settings();
    let used = per_point::<Fraction, _>(settings.reconstructor(&field, xyz.clone()), &value).points;
    for at in [
        &used[0],
        &used[1],
        &used[used.len() / 2],
        used.last().unwrap(),
    ] {
        let failing = except(&value, at, || Err(at.1.clone()));
        let serial =
            per_point::<Fraction, _>(settings.reconstructor(&field, xyz.clone()), &failing);
        assert_eq!(
            serial.result,
            Err(ReconstructionError::Oracle(at.1.clone()))
        );
        let reconstructor = settings
            .clone()
            .cores(cores)
            .reconstructor(&field, xyz.clone());
        let (pooled, threads) = on_threads(reconstructor, &failing);
        assert_used_as_on_one_thread(&serial, &pooled, &threads);
        // Likewise for an unusable prime, which ends a call over `Z_p`.
        let unusable = except(&value, at, || {
            Ok::<_, Infallible>(OracleValue::UnusablePrime)
        });
        let serial =
            per_point::<Fraction, _>(settings.reconstructor(&field, xyz.clone()), &unusable);
        assert_eq!(serial.result, Err(ReconstructionError::UnusablePrime));
        let reconstructor = settings
            .clone()
            .cores(cores)
            .reconstructor(&field, xyz.clone());
        let (pooled, threads) = on_threads(reconstructor, &unusable);
        assert_used_as_on_one_thread(&serial, &pooled, &threads);
    }
}

#[test]
fn an_unusable_prime_over_q_on_threads_is_skipped_as_in_batches() {
    let xy = vars(&["x", "y"]);
    let f = q_fraction(&xy, "123456789012345678901/7*x^3+y", "(x+y+3)*(2*x-5)");
    let value = q_value(&f);
    let used_primes = per_point::<QFraction, _>(settings().reconstructor(&Z, xy.clone()), &value)
        .stats
        .used_primes;
    let cores = 4;
    for unusable in [used_primes[1], used_primes[2]] {
        let rejecting = |field: &Zp64, p: &[Element]| {
            if field.get_prime() == unusable {
                Ok(OracleValue::UnusablePrime)
            } else {
                value(field, p)
            }
        };
        let expected = expected_on::<QFraction>(cores, &settings(), &Z, &xy, &rejecting);
        let reconstructor = settings().cores(cores).reconstructor(&Z, xy.clone());
        let (pooled, threads) = on_threads(reconstructor, &rejecting);
        assert_same_evaluation(&expected, &pooled, &threads, cores);
        assert_eq!(pooled.result, Ok(f.clone()));
        assert_eq!(pooled.stats.unusable_primes, 1);
    }
}

#[test]
fn the_probe_limit_on_threads_stops_at_the_point_of_the_per_point_oracle() {
    let field = field();
    let xyz = vars(&["x", "y", "z"]);
    let (n, d) = (
        poly(&field, &xyz, "x^3*y+3*y*z-1"),
        poly(&field, &xyz, "(x+y+1)^2*(x*z+5)"),
    );
    let value = zp_value(&n, &d);
    let probes = per_point::<Fraction, _>(settings().reconstructor(&field, xyz.clone()), &value)
        .stats
        .probes;
    let cores = 4;
    for limit in [1, 5, probes / 2, probes - 1] {
        let settings = settings().max_probes(limit);
        let expected = expected_on::<Fraction>(cores, &settings, &field, &xyz, &value);
        assert_eq!(expected.result, Err(ReconstructionError::ProbeLimit));
        let reconstructor = settings.cores(cores).reconstructor(&field, xyz.clone());
        let (pooled, threads) = on_threads(reconstructor, &value);
        assert_same_evaluation(&expected, &pooled, &threads, cores);
        assert!(pooled.stats.unused_probes <= limit, "{limit}");
    }
}

#[test]
fn a_time_limit_stops_every_thread() {
    let field = field();
    let xyz = vars(&["x", "y", "z"]);
    let (cores, limit) = (4, Duration::from_millis(100));
    let starts = Mutex::new(Vec::new());
    let settings = Settings::default()
        .cores(cores)
        .resource_limits(ResourceLimits {
            max_elapsed: Some(limit),
            ..Default::default()
        });
    let mut reconstructor = settings.reconstructor::<Fraction>(&field, xyz.clone());
    let begin = Instant::now();
    let result = reconstructor.reconstruct(|f: &Zp64, p: &[Element]| {
        starts
            .lock()
            .unwrap()
            .push((Instant::now(), thread::current().id()));
        thread::sleep(Duration::from_millis(1));
        // No function of a low degree takes these values.
        let hash = p.iter().fold(7u64, |h, x| {
            h.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ f.from_element(x)
        });
        Some(f.to_element(hash % f.get_prime()))
    });
    let elapsed = begin.elapsed();
    assert!(
        matches!(
            result,
            Err(ReconstructionError::ResourceLimit(
                ResourceLimitError::Elapsed { .. }
            ))
        ),
        "{result:?}"
    );
    // A call starts only after a check of the budget, so each thread starts
    // at most one call after the deadline, just after its last check.
    let starts = starts.into_inner().unwrap();
    let threads: HashSet<_> = starts.iter().map(|(_, thread)| thread).collect();
    let late: Vec<_> = starts
        .iter()
        .filter(|(start, _)| *start > begin + limit)
        .map(|(_, thread)| thread)
        .collect();
    let late_threads: HashSet<_> = late.iter().collect();
    assert!(threads.len() <= cores, "{threads:?}");
    assert_eq!(late.len(), late_threads.len(), "{late:?}");
    // The time of the last calls, with room for a loaded machine.
    assert!(elapsed < limit + Duration::from_secs(2), "{elapsed:?}");
    assert!(reconstructor.stats().probes <= starts.len());
}

/// Reconstruct on `cores` threads with an oracle that panics at its
/// `fatal`-th call, on a thread of its own, and return the message of the
/// panic that the call raised, if any. Fails if the call does not return
/// within 10 seconds.
fn panic_at_call(cores: usize, fatal: usize) -> Option<String> {
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        let field = field();
        let xyz = vars(&["x", "y", "z"]);
        let (n, d) = (
            poly(&field, &xyz, "x^3*y+3*y*z-1"),
            poly(&field, &xyz, "(x+y+1)^2*(x*z+5)"),
        );
        let calls = Calls::new();
        let mut reconstructor = settings()
            .cores(cores)
            .reconstructor::<Fraction>(&field, xyz.clone());
        let outcome = panic::catch_unwind(AssertUnwindSafe(|| {
            reconstructor.reconstruct(|f: &Zp64, p: &[Element]| {
                if calls.add() == fatal {
                    panic!("the oracle broke");
                }
                ratio(&n, &d)(f, p)
            })
        }));
        let message = outcome
            .err()
            .map(|payload| payload.downcast_ref::<&str>().map(|m| m.to_string()));
        sender.send(message.flatten()).unwrap();
    });
    receiver
        .recv_timeout(Duration::from_secs(10))
        .expect("the call hangs after a panic of the oracle")
}

#[test]
fn a_panic_of_the_oracle_is_raised_on_the_calling_thread() {
    // At the point that the reconstruction waits for first, and later, when
    // other threads may be running. A count of cores beyond the machine is
    // taken as it is, and the calling thread waits with its permit lent when
    // the session stops.
    for fatal in [1, 2, 30] {
        for cores in [1, 4, usize::MAX] {
            assert_eq!(
                panic_at_call(cores, fatal).as_deref(),
                Some("the oracle broke"),
                "{cores} cores, call {fatal}"
            );
        }
    }
}

/// A computation that needs `depth` frames of at least 16 KiB of stack.
#[inline(never)]
fn deep(depth: u32, seed: u64) -> u64 {
    let frame = std::hint::black_box([seed; 2048]);
    if depth == 0 {
        frame[7]
    } else {
        deep(depth - 1, frame[depth as usize % 2048].wrapping_add(1)) ^ frame[3]
    }
}

#[test]
fn a_worker_has_the_stack_of_a_main_thread() {
    // An oracle that needs some MiB of stack (about 5 in a debug build),
    // which the main thread of a program has but a spawned thread, with 2
    // MiB, has not; an overflow aborts the process. On one thread, the oracle
    // would run on the thread of this test, which has 2 MiB. `cargo test`
    // sets `RUST_MIN_STACK`, which gives every thread more: run the test
    // binary without it to check the stack of the workers themselves.
    let cores = 2;
    if !threads_allowed(cores) {
        return;
    }
    let field = field();
    let xy = vars(&["x", "y"]);
    let (n, d) = (poly(&field, &xy, "x+y"), poly(&field, &xy, "x-y+3"));
    let mut reconstructor = settings()
        .cores(cores)
        .reconstructor::<Fraction>(&field, xy);
    let result = reconstructor.reconstruct(|f: &Zp64, p: &[Element]| {
        std::hint::black_box(deep(160, 1));
        ratio(&n, &d)(f, p)
    });
    assert_eq!(result, Ok(fraction(&n, &d)));
}

#[test]
fn a_stop_on_more_cores_than_the_machine_has_ends_the_call() {
    // The count of cores is taken as it is, up to a thread for every point
    // that waits. The budget runs out while the calling thread waits for a
    // value, with its permit lent to the workers: it must not lend it again
    // while it waits for the last calls.
    let field = field();
    let xyz = vars(&["x", "y", "z"]);
    for limit in [5, 20] {
        let settings = Settings::default()
            .cores(usize::MAX)
            .resource_limits(ResourceLimits {
                max_elapsed: Some(Duration::from_millis(limit)),
                ..Default::default()
            });
        let mut reconstructor = settings.reconstructor::<Fraction>(&field, xyz.clone());
        let result = reconstructor.reconstruct(|f: &Zp64, p: &[Element]| {
            thread::sleep(Duration::from_millis(1));
            // No function of a low degree takes these values.
            let hash = p.iter().fold(7u64, |h, x| {
                h.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ f.from_element(x)
            });
            Some(f.to_element(hash % f.get_prime()))
        });
        assert!(
            matches!(result, Err(ReconstructionError::ResourceLimit(_))),
            "{limit} ms: {result:?}"
        );
    }
}

#[test]
fn a_panic_at_a_point_evaluated_ahead_is_raised() {
    // An oracle that panics at a point that the threads evaluate ahead and
    // that the function then does not use: the call on one thread never
    // reaches it, the call on several cores raises the panic.
    let cores = 4;
    let field = Zp64::new(2_305_843_009_213_693_951);
    let xyz = vars(&["x", "y", "z"]);
    let (n, d) = (
        poly(&field, &xyz, "x^3*y+3*y*z-1"),
        poly(&field, &xyz, "(x+y+1)^2*(x*z+5)"),
    );
    let settings = settings().method(BalancedZippelSeparated);
    let value = zp_value(&n, &d);
    let serial = per_point::<Fraction, _>(settings.reconstructor(&field, xyz.clone()), &value);
    let batched = in_batches::<Fraction, _>(settings.reconstructor(&field, xyz.clone()), &value);
    let used: HashSet<_> = serial.points.iter().collect();
    let (_, ahead) = batched
        .points
        .iter()
        .find(|point| !used.contains(point))
        .expect("a point evaluated ahead and not used");
    let partial = |f: &Zp64, p: &[Element]| {
        assert_ne!(p, ahead.as_slice(), "the oracle broke");
        ratio(&n, &d)(f, p)
    };
    let mut one = settings.reconstructor::<Fraction>(&field, xyz.clone());
    assert_eq!(one.reconstruct(partial), Ok(fraction(&n, &d)));
    if !threads_allowed(cores) {
        return;
    }
    let mut several = settings
        .clone()
        .cores(cores)
        .reconstructor::<Fraction>(&field, xyz);
    let outcome = panic::catch_unwind(AssertUnwindSafe(|| several.reconstruct(partial)));
    assert!(outcome.is_err(), "{outcome:?}");
}

/// The value vectors of a per-point oracle, in the form that takes every
/// answer.
type Vectors<E> = Result<OracleValue<Vec<Option<Element>>>, E>;

/// A call of `reconstruct_multiple` with an oracle that may fail with `E`.
type Joint<T, E> = Run<Result<Vec<Result<T, ReconstructionError>>, ReconstructionError<E>>>;

/// `reconstructor.reconstruct_multiple` with the value vectors `values`: as
/// a per-point oracle, on the threads of the cores of `reconstructor`, or
/// with `batches` as a batched oracle, whose functions run on a lane per
/// core. The per-point oracle takes longer at some points, so that the lanes
/// finish in varying order.
fn joint<T: ReconstructionOutput, E: Send>(
    mut reconstructor: Reconstructor<T>,
    values: &(impl Fn(&Zp64, &[Element]) -> Vectors<E> + Sync + ?Sized),
    batches: bool,
) -> Joint<T, E> {
    if batches {
        let mut records = Vec::new();
        let result = reconstructor.reconstruct_multiple(BlackBox::batched(|batch| {
            records.push(Record::of(batch));
            batch
                .points()
                .map(|p| values(batch.field(), p))
                .collect::<Vec<_>>()
        }));
        return Run::new(&reconstructor, result, records);
    }
    let calls = Mutex::new(Vec::new());
    let result = reconstructor.reconstruct_multiple(|f: &Zp64, p: &[Element]| {
        calls.lock().unwrap().push(Record {
            prime: f.get_prime(),
            points: vec![p.to_vec()],
            priorities: vec![Priority::Blocking],
            blocking: 1,
            required: 1,
        });
        let hash = p.iter().fold(f.get_prime(), |h, x| {
            h.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ f.from_element(x)
        });
        match hash % 4 {
            0 => thread::sleep(Duration::from_micros(30)),
            1 => thread::yield_now(),
            _ => {}
        }
        values(f, p)
    });
    Run::new(&reconstructor, result, calls.into_inner().unwrap())
}

/// The value vectors of `functions` over their prime field.
fn zp_vectors(
    functions: &[Fraction],
) -> impl Fn(&Zp64, &[Element]) -> Vectors<&'static str> + Sync {
    move |f, p| {
        Ok(OracleValue::Value(
            functions
                .iter()
                .map(|g| ratio(&g.numerator, &g.denominator)(f, p))
                .collect(),
        ))
    }
}

/// The value vectors of `functions` over Q.
fn q_vectors(
    functions: &[QFraction],
) -> impl Fn(&Zp64, &[Element]) -> Vectors<&'static str> + Sync {
    move |f, p| {
        Ok(OracleValue::Value(
            functions.iter().map(|g| q_oracle(g)(f, p)).collect(),
        ))
    }
}

/// Check that `run`, a call whose functions ran on lanes, has the results
/// and the work of each function of `serial`, the per-point call on one
/// thread, and evaluated the points of `one_lane`, the batched call on one
/// lane, each once, with the same statistics apart from the batches.
#[track_caller]
fn assert_as_on_one_lane<R: PartialEq + std::fmt::Debug>(
    serial: &Run<R>,
    one_lane: &Run<R>,
    run: &Run<R>,
) {
    assert_eq!(run.result, serial.result);
    assert_eq!(run.output_stats, serial.output_stats);
    let (mut stats, mut expected) = (run.stats.clone(), one_lane.stats.clone());
    (stats.batches, expected.batches) = (0, 0);
    assert_eq!(stats, expected);
    let evaluated: HashSet<_> = run.points.iter().collect();
    assert_eq!(evaluated.len(), run.points.len(), "a point evaluated twice");
    assert_eq!(evaluated, one_lane.points.iter().collect());
    assert_one_prime_at_a_time(run, &Threads::none());
}

impl Threads {
    /// What the threads of a call did, when only the points are known.
    fn none() -> Self {
        Self {
            clones: 0,
            threads: 0,
            on_caller: false,
            mixed_primes: false,
        }
    }
}

/// Four functions over the field of the tests in `x`, `y` and `z`, of
/// different sizes, which share some of their points.
fn four_functions(field: &Zp64, xyz: &Arc<Vec<PolyVariable>>) -> Vec<Fraction> {
    [
        ("x+y", "z+3"),
        ("x^3*y+3*y*z-1", "(x+y+1)^2*(x*z+5)"),
        ("x*y^2-z", "x+2"),
        ("x^4+y^3*z^2+7", "y*z-x+11"),
    ]
    .iter()
    .map(|(n, d)| fraction(&poly(field, xyz, n), &poly(field, xyz, d)))
    .collect()
}

#[test]
fn functions_on_lanes_do_the_work_of_one_lane() {
    let field = field();
    let xyz = vars(&["x", "y", "z"]);
    let functions = four_functions(&field, &xyz);
    let values = zp_vectors(&functions);
    let settings = settings();
    let serial = joint::<Fraction, _>(settings.reconstructor(&field, xyz.clone()), &values, false);
    assert_eq!(
        serial.result,
        Ok(functions.iter().cloned().map(Ok).collect())
    );
    let one_lane = joint::<Fraction, _>(settings.reconstructor(&field, xyz.clone()), &values, true);
    assert_as_on_one_lane(&serial, &one_lane, &one_lane);
    for cores in [2, 4, 16] {
        let on = settings.clone().cores(cores);
        let expected = if threads_allowed(cores) {
            &one_lane
        } else {
            &serial
        };
        let pooled = joint::<Fraction, _>(on.reconstructor(&field, xyz.clone()), &values, false);
        assert_as_on_one_lane(&serial, expected, &pooled);
        // On lanes, a batch holds the point that each waits for, and the
        // sequence of batches depends only on the number of lanes.
        let lanes = joint::<Fraction, _>(on.reconstructor(&field, xyz.clone()), &values, true);
        assert_as_on_one_lane(&serial, &one_lane, &lanes);
        for _ in 0..2 {
            let again = joint::<Fraction, _>(on.reconstructor(&field, xyz.clone()), &values, true);
            assert_eq!(again.points, lanes.points, "{cores} lanes");
            let shape = |run: &Joint<Fraction, &str>| -> Vec<_> {
                let batches = run.batches.iter();
                batches
                    .map(|b| (b.priorities.clone(), b.blocking))
                    .collect()
            };
            assert_eq!(shape(&again), shape(&lanes), "{cores} lanes");
        }
        if threads_allowed(cores) {
            assert!(lanes.batches.len() < one_lane.batches.len());
            assert!(lanes.batches.iter().any(|b| b.blocking > 1));
        }
    }

    // Over Q, where the functions take part in different phases.
    let xy = vars(&["x", "y"]);
    let functions = [
        q_fraction(&xy, "3*x^2+y/7", "x-2*y+5"),
        q_fraction(&xy, "123456789012345678901/7*x^3+y", "(x+y+3)*(2*x-5)"),
        q_fraction(&xy, "x+1", "1"),
    ];
    let values = q_vectors(&functions);
    let serial = joint::<QFraction, _>(settings.reconstructor(&Z, xy.clone()), &values, false);
    assert_eq!(serial.result, Ok(functions.clone().map(Ok).to_vec()));
    let one_lane = joint::<QFraction, _>(settings.reconstructor(&Z, xy.clone()), &values, true);
    let cores = 4;
    let on = settings.clone().cores(cores);
    let pooled = joint::<QFraction, _>(on.reconstructor(&Z, xy.clone()), &values, false);
    let lanes = joint::<QFraction, _>(on.reconstructor(&Z, xy.clone()), &values, true);
    let expected = if threads_allowed(cores) {
        &one_lane
    } else {
        &serial
    };
    assert_as_on_one_lane(&serial, expected, &pooled);
    assert_as_on_one_lane(&serial, &one_lane, &lanes);
}

/// The points that `f` uses alone with `settings`, in the order of use.
fn used_alone(
    settings: &Settings,
    field: &Zp64,
    vars: &Arc<Vec<PolyVariable>>,
    f: &Fraction,
) -> Vec<Vec<Element>> {
    let value = zp_value(&f.numerator, &f.denominator);
    let run = per_point::<Fraction, _>(settings.reconstructor(field, vars.clone()), &value);
    assert_eq!(run.result, Ok(f.clone()));
    run.points.into_iter().map(|(_, point)| point).collect()
}

#[test]
fn the_lowest_failing_function_ends_the_call_on_lanes() {
    let field = field();
    let xyz = vars(&["x", "y", "z"]);
    let functions = four_functions(&field, &xyz);
    let settings = settings().method(BalancedZippel);
    let used: Vec<_> = functions
        .iter()
        .map(|f| used_alone(&settings, &field, &xyz, f))
        .collect();
    let sets: Vec<HashSet<_>> = used.iter().map(|points| points.iter().collect()).collect();
    // A point that only the second function uses, as late as possible, and
    // one that only the last function uses, as early as possible: on lanes,
    // the last function tends to meet its point first.
    let late = used[1]
        .iter()
        .rev()
        .find(|p| !sets[0].contains(p) && !sets[2].contains(p) && !sets[3].contains(p))
        .expect("a point of the second function alone")
        .clone();
    let early = used[3]
        .iter()
        .find(|p| (0..3).all(|i| !sets[i].contains(p)))
        .expect("a point of the last function alone")
        .clone();
    let values = zp_vectors(&functions);
    let n = functions.len();
    // An error of the oracle, and a vector of another length.
    let failing = |f: &Zp64, p: &[Element]| -> Vectors<&'static str> {
        match () {
            _ if p == late.as_slice() => Err("late"),
            _ if p == early.as_slice() => Err("early"),
            _ => values(f, p),
        }
    };
    let uneven = |f: &Zp64, p: &[Element]| -> Vectors<&'static str> {
        let Ok(OracleValue::Value(mut v)) = values(f, p) else {
            unreachable!()
        };
        if p == late.as_slice() {
            v.push(None);
        } else if p == early.as_slice() {
            v.extend([None, None]);
        }
        Ok(OracleValue::Value(v))
    };
    let oracle_error = Err(ReconstructionError::Oracle("late"));
    let output_count = Err(ReconstructionError::OutputCount {
        expected: n,
        found: n + 1,
    });
    for (oracle, error) in [
        (
            &failing as &(dyn Fn(&Zp64, &[Element]) -> Vectors<&'static str> + Sync),
            oracle_error,
        ),
        (&uneven, output_count),
    ] {
        let serial =
            joint::<Fraction, _>(settings.reconstructor(&field, xyz.clone()), oracle, false);
        assert_eq!(serial.result, error);
        // The functions after the second did no work.
        assert_eq!(serial.output_stats.len(), n);
        assert!(serial.output_stats[2..].iter().all(|s| s.probes == 0));
        let cores = 4;
        let on = settings.clone().cores(cores);
        for batches in [false, true, false, true] {
            let run = joint::<Fraction, _>(on.reconstructor(&field, xyz.clone()), oracle, batches);
            assert_eq!(run.result, serial.result, "batches: {batches}");
            assert_eq!(run.output_stats, serial.output_stats, "batches: {batches}");
            let evaluated: HashSet<_> = run.points.iter().collect();
            assert!(serial.points.iter().all(|p| evaluated.contains(p)));
        }
    }
}

#[test]
fn value_vectors_on_lanes_are_checked_at_use() {
    let field = field();
    let xy = vars(&["x", "y"]);
    let functions = [
        fraction(&poly(&field, &xy, "x+y"), &poly(&field, &xy, "x-y+3")),
        fraction(&poly(&field, &xy, "x*y^2"), &poly(&field, &xy, "x+2")),
        fraction(&poly(&field, &xy, "x^3+y^2+1"), &poly(&field, &xy, "1")),
    ];
    let values = zp_vectors(&functions);
    let cores = 4;
    let check =
        |settings: &Settings,
         oracle: &(dyn Fn(&Zp64, &[Element]) -> Vectors<&'static str> + Sync)| {
            let serial =
                joint::<Fraction, _>(settings.reconstructor(&field, xy.clone()), oracle, false);
            let on = settings.clone().cores(cores);
            for batches in [false, true] {
                let run =
                    joint::<Fraction, _>(on.reconstructor(&field, xy.clone()), oracle, batches);
                assert_eq!(run.result, serial.result, "batches: {batches}");
                assert_eq!(run.output_stats, serial.output_stats, "batches: {batches}");
            }
            serial.result
        };
    // Vectors of another length, at points that depend only on the point.
    let uneven = |f: &Zp64, p: &[Element]| {
        let mut vectors = values(f, p);
        if let Ok(OracleValue::Value(v)) = &mut vectors
            && f.from_element(&p[0]) % 5 == 0
        {
            v.push(None);
        }
        vectors
    };
    let result = check(&settings(), &uneven);
    assert!(
        matches!(result, Err(ReconstructionError::OutputCount { .. })),
        "{result:?}"
    );
    // Empty vectors: nothing to reconstruct.
    let empty = |_: &Zp64, _: &[Element]| Ok(OracleValue::Value(Vec::new()));
    assert_eq!(check(&settings(), &empty), Ok(Vec::new()));
    // A hint for a function that the first vector does not have.
    let hinted =
        settings().denominator_hint(parse!("x+1").to_polynomial::<_, u16>(&Z, xy.clone()), 1);
    let result = check(&hinted, &values);
    assert_eq!(result, Ok(functions.clone().map(Ok).to_vec()));
    let mut reconstructor = settings()
        .cores(cores)
        .reconstructor::<Fraction>(&field, xy.clone())
        .output_denominator_hint(3, parse!("x+1").to_polynomial::<_, u16>(&Z, xy.clone()), 1);
    let result = reconstructor.reconstruct_multiple(BlackBox::batched(|batch| {
        batch
            .points()
            .map(|p| values(batch.field(), p))
            .collect::<Vec<_>>()
    }));
    assert!(
        matches!(&result, Err(ReconstructionError::InvalidSettings(e)) if e.contains("output 3")),
        "{result:?}"
    );
}

#[test]
fn an_oracle_that_rejects_some_points_of_a_prime_gives_one_outcome_on_lanes() {
    // Against the contract, the oracle declares the first prime unusable at
    // one point only, which only the third function uses: every function
    // that used a point there skips the prime, whatever the order in which
    // the lanes met the answers.
    let xy = vars(&["x", "y"]);
    let functions = [
        q_fraction(&xy, "3*x^2+y/7", "x-2*y+5"),
        q_fraction(&xy, "x+1", "y^2+3"),
        q_fraction(&xy, "123456789012345678901/7*x^3+y", "(x+y+3)*(2*x-5)"),
    ];
    let settings = settings().method(BalancedZippel);
    let alone = |f: &QFraction| {
        let run = per_point::<QFraction, _>(settings.reconstructor(&Z, xy.clone()), &q_value(f));
        assert_eq!(run.result.as_ref(), Ok(f));
        run.points
    };
    let used: Vec<_> = functions.iter().map(alone).collect();
    let prime = used[2][0].0;
    let others: HashSet<_> = used[..2].iter().flatten().collect();
    let rejected = used[2]
        .iter()
        .find(|at| at.0 == prime && !others.contains(at))
        .expect("a point of the third function alone")
        .clone();
    let values = q_vectors(&functions);
    let partial = |f: &Zp64, p: &[Element]| -> Vectors<&'static str> {
        if f.get_prime() == rejected.0 && p == rejected.1.as_slice() {
            return Ok(OracleValue::UnusablePrime);
        }
        values(f, p)
    };
    let one_lane = joint::<QFraction, _>(settings.reconstructor(&Z, xy.clone()), &partial, true);
    assert_eq!(one_lane.result, Ok(functions.clone().map(Ok).to_vec()));
    assert_eq!(one_lane.stats.unusable_primes, 1);
    for stats in &one_lane.output_stats {
        assert_eq!(stats.unusable_primes, 1, "{stats:?}");
    }
    // On one thread, the functions that run before the third keep their
    // images of the prime.
    let serial = joint::<QFraction, _>(settings.reconstructor(&Z, xy.clone()), &partial, false);
    assert_eq!(serial.result, one_lane.result);
    let unusable: Vec<_> = serial
        .output_stats
        .iter()
        .map(|s| s.unusable_primes)
        .collect();
    assert_eq!(unusable, [0, 0, 1]);
    let cores = 4;
    let on = settings.clone().cores(cores);
    for batches in [false, true, false, true, false] {
        let run = joint::<QFraction, _>(on.reconstructor(&Z, xy.clone()), &partial, batches);
        if !batches && !threads_allowed(cores) {
            continue;
        }
        assert_eq!(run.result, one_lane.result, "batches: {batches}");
        assert_eq!(
            run.output_stats, one_lane.output_stats,
            "batches: {batches}"
        );
        let (mut stats, mut expected) = (run.stats.clone(), one_lane.stats.clone());
        (stats.batches, expected.batches) = (0, 0);
        assert_eq!(stats, expected, "batches: {batches}");
    }
}

/// Run `call` on a thread of its own, and return the message of the panic
/// that it raised, if any. Fails if the call does not return within 10
/// seconds.
fn panic_message(call: impl FnOnce() + Send + 'static) -> Option<String> {
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        let outcome = panic::catch_unwind(AssertUnwindSafe(call));
        let message = outcome
            .err()
            .and_then(|payload| payload.downcast_ref::<&str>().map(|m| m.to_string()));
        sender.send(message).unwrap();
    });
    receiver
        .recv_timeout(Duration::from_secs(10))
        .expect("the call hangs after a panic")
}

#[test]
fn a_panic_with_functions_on_lanes_is_raised_without_a_hang() {
    for (fatal, batches) in [
        (1, false),
        (5, false),
        (40, false),
        (1, true),
        (2, true),
        (4, true),
    ] {
        {
            let message = panic_message(move || {
                let field = field();
                let xyz = vars(&["x", "y", "z"]);
                let functions = four_functions(&field, &xyz);
                let values = zp_vectors(&functions);
                let calls = Calls::new();
                let mut reconstructor = settings()
                    .cores(4)
                    .reconstructor::<Fraction>(&field, xyz.clone());
                let broken = |f: &Zp64, p: &[Element]| {
                    if calls.add() == fatal {
                        panic!("the oracle broke");
                    }
                    values(f, p)
                };
                if batches {
                    let _ = reconstructor.reconstruct_multiple(BlackBox::batched(|batch| {
                        if calls.add() == fatal {
                            panic!("the oracle broke");
                        }
                        batch
                            .points()
                            .map(|p| values(batch.field(), p))
                            .collect::<Vec<_>>()
                    }));
                } else {
                    let _ = reconstructor.reconstruct_multiple(broken);
                }
            });
            assert_eq!(
                message.as_deref(),
                Some("the oracle broke"),
                "call {fatal}, batches: {batches}"
            );
        }
    }
}

#[test]
fn a_time_limit_stops_every_lane() {
    let field = field();
    let xyz = vars(&["x", "y", "z"]);
    let limit = Duration::from_millis(50);
    let settings = Settings::default()
        .cores(4)
        .resource_limits(ResourceLimits {
            max_elapsed: Some(limit),
            ..Default::default()
        });
    // No functions of a low degree take these values.
    let noise = |f: &Zp64, p: &[Element]| -> Vectors<&'static str> {
        thread::sleep(Duration::from_millis(1));
        let hash = p.iter().fold(7u64, |h, x| {
            h.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ f.from_element(x)
        });
        Ok(OracleValue::Value(
            (0..4)
                .map(|i| Some(f.to_element((hash ^ i) % f.get_prime())))
                .collect(),
        ))
    };
    for batches in [false, true] {
        let begin = Instant::now();
        let run =
            joint::<Fraction, _>(settings.reconstructor(&field, xyz.clone()), &noise, batches);
        let elapsed = begin.elapsed();
        assert!(
            matches!(run.result, Err(ReconstructionError::ResourceLimit(_))),
            "{:?}",
            run.result
        );
        assert!(elapsed < limit + Duration::from_secs(2), "{elapsed:?}");
    }
}

/// Check that `settings` with [`Lookahead::Speculative`] gives the result and
/// does the work of the per-point oracle, with speculative points after the
/// required ones in fewer batches than with [`Lookahead::Certain`], also when
/// the batched oracle leaves them out, and on threads.
#[track_caller]
fn assert_same_work_with_speculation<T: ReconstructionOutput + PartialEq + std::fmt::Debug>(
    settings: &Settings,
    ring: &T::Ring,
    vars: &Arc<Vec<PolyVariable>>,
    value: &(impl Fn(&Zp64, &[Element]) -> Value<Infallible> + Sync),
) {
    let serial = per_point(settings.reconstructor::<T>(ring, vars.clone()), value);
    assert!(serial.result.is_ok());
    let certain = in_batches(settings.reconstructor::<T>(ring, vars.clone()), value);
    let speculative = settings.clone().lookahead(Lookahead::Speculative).cores(4);
    let ahead = in_batches(speculative.reconstructor::<T>(ring, vars.clone()), value);
    assert_same_work(&serial, &ahead);
    assert!(ahead.batches.iter().any(|b| b.required < b.points.len()));
    assert!(
        ahead.stats.batches < certain.stats.batches,
        "{:?}",
        ahead.stats
    );
    // The speculative points are optional: an oracle that leaves them out
    // does the same work.
    let mut answered = Vec::new();
    let mut reconstructor = speculative.reconstructor::<T>(ring, vars.clone());
    let result = reconstructor.reconstruct(BlackBox::batched(|batch| {
        let mut record = Record::of(batch);
        record.points.truncate(batch.required());
        record.priorities.truncate(batch.required());
        answered.push(record);
        batch
            .points()
            .take(batch.required())
            .map(|p| value(batch.field(), p))
            .collect::<Vec<_>>()
    }));
    assert_same_work(&serial, &Run::new(&reconstructor, result, answered));
    // Threads take a speculative point only when no other one waits; the
    // points used and the result stay those of a call on one thread.
    let (pooled, threads) = on_threads(speculative.reconstructor::<T>(ring, vars.clone()), value);
    assert_eq!(pooled.result, serial.result);
    assert_eq!(pooled.output_stats, serial.output_stats);
    let stats = &pooled.stats;
    assert_eq!(stats.probes - stats.unused_probes, serial.stats.probes);
    assert_eq!(stats.probes, pooled.points.len());
    assert_one_prime_at_a_time(&pooled, &threads);
}

#[test]
fn speculative_lookahead_evaluates_more_ahead_for_the_same_work() {
    // A slice of high degree reads its samples one after another, and only
    // speculation names more of them than the checks that it still needs;
    // a long BMA sequence likewise beyond its next possible recovery.
    let field = field();
    let x = vars(&["x"]);
    let (n, d) = (
        poly(&field, &x, "x^40+3*x^7+1"),
        poly(&field, &x, "x^9+2*x+5"),
    );
    assert_same_work_with_speculation::<Fraction>(&settings(), &field, &x, &zp_value(&n, &d));
    let xyz = vars(&["x", "y", "z"]);
    let p = poly(&field, &xyz, "x^20*y+3*z^7+x*y*z+y^9*z^4+2");
    let one = poly(&field, &xyz, "1");
    let bma = settings().method(PolynomialBma);
    assert_same_work_with_speculation::<Poly>(&bma, &field, &xyz, &zp_value(&p, &one));
}

/// The images of some functions modulo one prime: the state of a black box
/// of `BlackBox::with_state` in the tests below. Its drop counts it out of
/// the states alive.
struct Images<'a> {
    fractions: Vec<(Poly, Poly)>,
    setups: &'a Setups,
}

impl Drop for Images<'_> {
    fn drop(&mut self) {
        self.setups.live.fetch_sub(1, Relaxed);
    }
}

impl Images<'_> {
    /// The values of the functions at `point`.
    fn values(&self, field: &Zp64, point: &[Element]) -> Option<Vec<Option<Element>>> {
        let values = self
            .fractions
            .iter()
            .map(|(n, d)| ratio(n, d)(field, point));
        Some(values.collect())
    }
}

/// What the setups of one call did.
#[derive(Default)]
struct Setups {
    /// The prime of each setup, in order.
    primes: Mutex<Vec<u64>>,
    /// The states alive.
    live: AtomicUsize,
    /// The most states alive at a setup, its own included.
    most_live: AtomicUsize,
}

impl Setups {
    /// The images of `functions` modulo the prime of `field`.
    fn setup<'a>(&'a self, functions: &[QFraction], field: &Zp64) -> Images<'a> {
        self.primes.lock().unwrap().push(field.get_prime());
        let live = self.live.fetch_add(1, Relaxed) + 1;
        self.most_live.fetch_max(live, Relaxed);
        Images {
            fractions: functions.iter().map(|f| images_of(f, field)).collect(),
            setups: self,
        }
    }

    /// Check that a call that reported `stats` set up each of its primes
    /// once, one state at a time, and released every state.
    #[track_caller]
    fn assert_once_per_prime(&self, stats: &ReconstructionStats) {
        let primes = self.primes.lock().unwrap();
        assert_eq!(primes.len(), stats.primes, "{stats:?}");
        assert_eq!(*primes, stats.used_primes);
        assert_eq!(self.most_live.load(Relaxed), 1);
        assert_eq!(self.live.load(Relaxed), 0);
    }
}

/// The numerator and the denominator of `f` modulo the prime of `field`.
fn images_of(f: &QFraction, field: &Zp64) -> (Poly, Poly) {
    let image = |p: &MultivariatePolynomial<IntegerRing, u16>| {
        p.map_coeff(|c| c.to_finite_field(field), field.clone())
    };
    (image(&f.numerator), image(&f.denominator))
}

/// Two functions over Q whose coefficients need two image primes.
fn state_functions(xy: &Arc<Vec<PolyVariable>>) -> [QFraction; 2] {
    [
        q_fraction(xy, "x^2+12345678901234567890123*y", "3*x*y-7"),
        q_fraction(xy, "x+y", "x-2*y+1"),
    ]
}

#[test]
fn state_is_set_up_once_per_prime_with_the_work_of_a_plain_closure() {
    let xy = vars(&["x", "y"]);
    let functions = state_functions(&xy);
    // The plain closure that sets up the state at every call.
    let unused = Setups::default();
    let plain =
        |field: &Zp64, point: &[Element]| unused.setup(&functions, field).values(field, point);
    let multiple = |single: bool, results: Vec<Result<QFraction, ReconstructionError>>| {
        if single {
            results[..1].to_vec()
        } else {
            results
        }
    };
    for (cores, lookahead) in [
        (1, Lookahead::Certain),
        (8, Lookahead::None),
        (8, Lookahead::Certain),
        (8, Lookahead::Speculative),
    ] {
        let settings = settings().cores(cores).lookahead(lookahead);
        for (single, batched) in [(false, false), (false, true), (true, false), (true, true)] {
            let label = format!("{cores} {lookahead:?} single {single} batched {batched}");
            let mut reference = settings.reconstructor::<QFraction>(&Z, xy.clone());
            let mut stated = settings.reconstructor::<QFraction>(&Z, xy.clone());
            let setups = Setups::default();
            let setup = |field: &Zp64| Some(setups.setup(&functions, field));
            let (expected, results) = match (single, batched) {
                (false, false) => (
                    reference.reconstruct_multiple(plain),
                    stated.reconstruct_multiple(
                        BlackBox::with_state(setup)
                            .points(|images, field, p| images.values(field, p)),
                    ),
                ),
                (false, true) => (
                    reference.reconstruct_multiple(BlackBox::batched(|batch| {
                        batch
                            .points()
                            .map(|p| plain(batch.field(), p))
                            .collect::<Vec<_>>()
                    })),
                    stated.reconstruct_multiple(BlackBox::with_state(setup).batched(
                        |images, batch| {
                            let field = batch.field();
                            batch
                                .points()
                                .map(|p| images.values(field, p))
                                .collect::<Vec<_>>()
                        },
                    )),
                ),
                (true, false) => (
                    reference
                        .reconstruct(|field, p| plain(field, p)?[0])
                        .map(|r| vec![Ok(r)]),
                    stated
                        .reconstruct(
                            BlackBox::with_state(setup)
                                .points(|images, field, p| images.values(field, p)?[0]),
                        )
                        .map(|r| vec![Ok(r)]),
                ),
                (true, true) => (
                    reference
                        .reconstruct(BlackBox::batched(|batch| {
                            let field = batch.field();
                            batch
                                .points()
                                .map(|p| plain(field, p)?[0])
                                .collect::<Vec<_>>()
                        }))
                        .map(|r| vec![Ok(r)]),
                    stated
                        .reconstruct(BlackBox::with_state(setup).batched(|images, batch| {
                            let field = batch.field();
                            batch
                                .points()
                                .map(|p| images.values(field, p)?[0])
                                .collect::<Vec<_>>()
                        }))
                        .map(|r| vec![Ok(r)]),
                ),
            };
            let expected = multiple(single, expected.unwrap());
            assert_eq!(results.unwrap(), expected, "{label}");
            let wanted: Vec<_> = functions
                .iter()
                .take(expected.len())
                .cloned()
                .map(Ok)
                .collect();
            assert_eq!(expected, wanted, "{label}");
            assert_eq!(stated.output_stats(), reference.output_stats(), "{label}");
            if lookahead != Lookahead::Speculative {
                assert_eq!(stated.stats(), reference.stats(), "{label}");
            }
            setups.assert_once_per_prime(stated.stats());
            assert!(stated.stats().primes >= 3, "{label}: {:?}", stated.stats());
        }
    }
}

#[test]
fn setup_declares_primes_unusable() {
    let xy = vars(&["x", "y"]);
    let functions = state_functions(&xy);
    for (cores, batched) in [(1, false), (8, false), (8, true)] {
        // Over Q the first prime is skipped, without calls of the black box.
        let setups = Setups::default();
        let first = Mutex::new(None);
        let setup = |field: &Zp64| {
            let state = setups.setup(&functions, field);
            (*first.lock().unwrap().get_or_insert(field.get_prime()) != field.get_prime())
                .then_some(state)
        };
        let calls = AtomicUsize::new(0);
        let eval = |images: &Images, field: &Zp64, p: &[Element]| {
            assert_ne!(Some(field.get_prime()), *first.lock().unwrap());
            calls.fetch_add(1, Relaxed);
            images.values(field, p)
        };
        let mut reconstructor = settings()
            .cores(cores)
            .reconstructor::<QFraction>(&Z, xy.clone());
        let results = if batched {
            reconstructor.reconstruct_multiple(BlackBox::with_state(setup).batched(
                |images, batch| {
                    batch
                        .points()
                        .map(|p| eval(images, batch.field(), p))
                        .collect::<Vec<_>>()
                },
            ))
        } else {
            reconstructor.reconstruct_multiple(BlackBox::with_state(setup).points(eval))
        };
        let expected: Vec<_> = functions.iter().cloned().map(Ok).collect();
        assert_eq!(results.unwrap(), expected, "{cores} {batched}");
        let stats = reconstructor.stats();
        assert_eq!(stats.unusable_primes, 1);
        // The points of the unusable prime count, without calls.
        assert!(calls.load(Relaxed) < stats.probes, "{stats:?}");
        setups.assert_once_per_prime(stats);

        // Over `Z_p` the call fails, without calls of the black box.
        let field = field();
        let mut reconstructor = settings()
            .cores(cores)
            .reconstructor::<Fraction>(&field, xy.clone());
        let result = reconstructor.reconstruct(BlackBox::with_state(|_: &Zp64| None::<()>).points(
            |_, _, _| -> Option<Element> {
                panic!("the black box of an unusable prime was called")
            },
        ));
        assert_eq!(result, Err(ReconstructionError::UnusablePrime));
    }
}

#[test]
fn setup_errors_end_the_call() {
    let xy = vars(&["x", "y"]);
    let functions = state_functions(&xy);
    for (cores, batched) in [(1, false), (8, false), (1, true), (8, true)] {
        // The second prime fails; the first one gave a candidate.
        let setups = Setups::default();
        let setup = |field: &Zp64| {
            let state = setups.setup(&functions, field);
            if setups.primes.lock().unwrap().len() == 2 {
                return Err("down");
            }
            Ok(Some(state))
        };
        let mut reconstructor = settings()
            .cores(cores)
            .reconstructor::<QFraction>(&Z, xy.clone());
        let result = if batched {
            reconstructor.reconstruct_multiple(BlackBox::with_state(setup).batched(
                |images, batch| {
                    let field = batch.field();
                    batch
                        .points()
                        .map(|p| images.values(field, p))
                        .collect::<Vec<_>>()
                },
            ))
        } else {
            reconstructor.reconstruct_multiple(
                BlackBox::with_state(setup).points(|images, field, p| images.values(field, p)),
            )
        };
        assert_eq!(
            result,
            Err(ReconstructionError::Oracle("down")),
            "{cores} {batched}"
        );
        setups.assert_once_per_prime(reconstructor.stats());
        assert_eq!(reconstructor.stats().primes, 2);

        // With a fallible black box, the error of the setup converts into
        // its error.
        let mut reconstructor = settings()
            .cores(cores)
            .reconstructor::<QFraction>(&Z, xy.clone());
        let result = reconstructor.reconstruct(
            BlackBox::with_state(|_: &Zp64| Err::<Option<()>, _>("down"))
                .points(|_, _, _| Ok::<Option<Element>, String>(None)),
        );
        assert_eq!(result, Err(ReconstructionError::Oracle("down".to_string())));
    }
}

#[test]
fn panics_of_the_setup_are_raised() {
    let xy = vars(&["x", "y"]);
    for (cores, batched) in [(1, false), (8, false), (8, true)] {
        let mut reconstructor = settings()
            .cores(cores)
            .reconstructor::<QFraction>(&Z, xy.clone());
        let setup = |_: &Zp64| -> Option<()> { panic!("setup failed") };
        let payload = panic::catch_unwind(AssertUnwindSafe(|| {
            if batched {
                let _ = reconstructor.reconstruct(
                    BlackBox::with_state(setup)
                        .batched(|_, batch| -> Vec<Option<Element>> { vec![None; batch.len()] }),
                );
            } else {
                let _ = reconstructor.reconstruct(
                    BlackBox::with_state(setup).points(|_, _, _| -> Option<Element> { None }),
                );
            }
        }))
        .unwrap_err();
        assert_eq!(
            payload.downcast_ref::<&str>(),
            Some(&"setup failed"),
            "{cores}"
        );
    }
}

#[test]
fn calls_without_a_license_for_threads_run_as_on_one_core() {
    // Only a run without a license can check this (with `SYMBOLICA_LICENSE`
    // unset): `cores` is then capped to one, also where it sets how far
    // `Speculative` reads, so a batched call gets the batches of `cores(1)`.
    if threads_allowed(8) {
        return;
    }
    let field = field();
    let x = vars(&["x"]);
    let (n, d) = (
        poly(&field, &x, "x^40+3*x^7+1"),
        poly(&field, &x, "x^9+2*x+5"),
    );
    let speculative = settings().lookahead(Lookahead::Speculative);
    let value = zp_value(&n, &d);
    let one = in_batches(
        speculative
            .clone()
            .reconstructor::<Fraction>(&field, x.clone()),
        &value,
    );
    let eight = in_batches(
        speculative
            .cores(8)
            .reconstructor::<Fraction>(&field, x.clone()),
        &value,
    );
    assert_eq!(eight.result, one.result);
    assert_eq!(eight.stats, one.stats);
    assert_eq!(format!("{:?}", eight.batches), format!("{:?}", one.batches));
}
