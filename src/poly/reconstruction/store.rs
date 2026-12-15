//! The points of the current prime of a session that evaluates points ahead
//! of the requests: a [`Store`] of the points that outputs request and
//! announce and of the answers of the oracle at them, and
//! [`BatchedOracle`], the driver of the store for a [`BlackBox::batched`]
//! oracle, which runs the functions of a phase in turn on the calling thread,
//! or with several cores on lanes of their own while the calling thread evaluates
//! their batches. The pool of threads of `parallel.rs` is the driver for a
//! per-point oracle on several cores.
use super::parallel::Inherited;
use super::replay::Replay;
use super::session::{OracleLog, Values, check_row, decode_value, encode_row};
use super::*;
use crate::domains::finite_field::FiniteFieldCore;
use std::{
    any::Any,
    collections::{BTreeMap, hash_map::Entry as MapEntry},
    panic::{self, AssertUnwindSafe},
    sync::{Condvar, MutexGuard},
    thread::Scope,
};

/// An answer of the oracle at one point, kept in a [`Store`] until an output
/// uses it.
pub(super) enum Answer {
    /// The value of the only output of [`Reconstructor::reconstruct`].
    Value(Element),
    /// The values of all outputs of [`Reconstructor::reconstruct_multiple`],
    /// as stored values (see [`encode_row`]).
    Row(Box<[u64]>),
    /// No output has a value at the point.
    NoValue,
    /// The oracle declared the prime unusable.
    UnusablePrime,
    /// The oracle failed: entry `index` of the errors that the caller keeps.
    Failed(usize),
}

impl Answer {
    /// The answer of a value vector of several outputs.
    pub(super) fn row(values: &[Option<Element>]) -> Self {
        Self::Row(encode_row(values))
    }

    /// The answer of the value of one output at a point, or its error, which
    /// the caller keeps.
    pub(super) fn of_value<E>(
        value: std::result::Result<OracleValue<Element>, E>,
    ) -> std::result::Result<Self, E> {
        Ok(match value? {
            OracleValue::Value(value) => Self::Value(value),
            OracleValue::Unusable => Self::NoValue,
            OracleValue::UnusablePrime => Self::UnusablePrime,
        })
    }

    /// The answer of the values of several outputs at a point, or its error,
    /// which the caller keeps.
    pub(super) fn of_values<E>(
        values: std::result::Result<OracleValue<ValueVector>, E>,
    ) -> std::result::Result<Self, E> {
        Ok(match values? {
            OracleValue::Value(values) => Self::row(&values),
            OracleValue::Unusable => Self::NoValue,
            OracleValue::UnusablePrime => Self::UnusablePrime,
        })
    }
}

/// The state of a point in a [`Store`].
enum Slot {
    /// Waiting to be evaluated, as this key in the queue.
    Pending(QueueKey),
    /// Being evaluated.
    Claimed,
    /// Evaluated.
    Done(Answer),
}

/// A point of a [`Store`].
struct Entry {
    slot: Slot,
    /// An output has requested the point.
    requested: bool,
    /// An output has used the answer.
    used: bool,
    /// An output that requested the point waits for its answer.
    awaited: bool,
}

impl Entry {
    /// A point that enters the store with `answer`, from the replay, and
    /// that an output has `requested` or announced.
    fn done(answer: Answer, requested: bool) -> Self {
        Self {
            slot: Slot::Done(answer),
            requested,
            used: false,
            awaited: false,
        }
    }
}

/// The order in which waiting points are evaluated: by priority, then by
/// output, then in the order of that output's requests and announcements. A
/// point that several outputs ask for keeps the smallest of their keys. Each
/// output numbers every request and announcement of its own, so the key of a
/// point depends only on which outputs asked for it and on their own work,
/// not on the order in which outputs that run at the same time asked (see
/// `run_phase`).
type QueueKey = (Priority, usize, u64);

/// The points of the current prime of a session that evaluates points ahead
/// of the requests, which outputs request and announce, and the answers of
/// the oracle at them. A driver evaluates the waiting points: the batch
/// driver [`BatchedOracle`] calls a batched oracle on all of them at once,
/// and the pool of threads of `parallel.rs` hands them to its workers one at
/// a time, in the order of [`QueueKey`].
///
/// The oracle may fail at any point, but a failure is reported only to an
/// output that uses that point, as the oracle's answer there: the output that
/// gets it is the one that the per-point oracle would fail, at the same
/// point. An output checks the number of values and the hinted outputs of a
/// value vector when it uses one, as
/// [`MultipleOracle`](super::session::MultipleOracle) does when it calls
/// the oracle, which is the same moment in the order of the requests. When
/// the outputs of a phase run on several lanes, the error of the session is
/// that of the lowest output that fails, as when they run in turn (see
/// [`Self::fail_from`]).
///
/// An output learns that a prime is unusable only from the answer at a point
/// that it uses itself, unlike with `MultipleOracle`: on several lanes,
/// which outputs asked before another one met the answer would depend on the
/// timing. The phase decides for all its outputs instead (see
/// [`Values::unusable_at_points`]).
///
/// A point that the replay of the call has a sample of is answered from it
/// when it enters the store, requested or announced, and never waits (see
/// `replay.rs`).
///
/// Every announced point is evaluated before the phase ends, also when no
/// output will use it any more, and also at an unusable prime. A pool of
/// threads evaluates announced points whenever a thread is free, so which of
/// them it evaluates before an output uses a value would depend on timing.
/// Evaluating all of them makes the evaluated points, and `probes`, a
/// function of the settings and the values only, the same for every way of
/// evaluating the oracle. Only a session that ends with an error drops the
/// points that wait.
pub(super) struct Store {
    /// The session has one output, which answers with [`Answer::Value`].
    single: bool,
    /// Answers the points that it has samples of when they enter the store,
    /// in place of the oracle.
    replay: Option<Arc<Replay>>,
    /// As for [`MultipleOracle`](super::session::MultipleOracle).
    last_hinted_output: Option<usize>,
    /// The number of outputs: one, or the length of the first value vector
    /// that an output used.
    outputs: Option<usize>,
    /// The field of the stored points.
    field: Option<Zp64>,
    /// The points of the current prime, in the caller's variable order. With
    /// one output, a point leaves the store when the output uses it, since it
    /// never asks again.
    entries: PointMap<Entry>,
    /// The points that wait to be evaluated.
    pending: BTreeMap<QueueKey, Box<[Element]>>,
    /// The next sequence number of each output's requests and
    /// announcements.
    sequence: Vec<u64>,
    /// The lowest output that has failed with an error that ends the
    /// session while other outputs of its phase ran (see [`Self::fail_from`]).
    floor: Option<usize>,
    /// The error of the oracle that the lowest output to meet one used: the
    /// output, and the index of the error among those that the caller keeps.
    failure: Option<(usize, usize)>,
    log: OracleLog,
}

impl Store {
    /// The store of a session of [`Reconstructor::reconstruct`], of one
    /// output, with `replay`.
    pub(super) fn single(replay: Option<Arc<Replay>>) -> Self {
        Self::new(Some(1), None, replay)
    }

    /// The store of a session of [`Reconstructor::reconstruct_multiple`], of
    /// the number of outputs that the first value vector tells, which must
    /// include `last_hinted_output`, with `replay`.
    pub(super) fn multiple(last_hinted_output: Option<usize>, replay: Option<Arc<Replay>>) -> Self {
        Self::new(None, last_hinted_output, replay)
    }

    fn new(
        outputs: Option<usize>,
        last_hinted_output: Option<usize>,
        replay: Option<Arc<Replay>>,
    ) -> Self {
        Self {
            single: outputs == Some(1),
            replay,
            last_hinted_output,
            outputs,
            field: None,
            entries: PointMap::default(),
            pending: BTreeMap::new(),
            sequence: Vec::new(),
            floor: None,
            failure: None,
            log: OracleLog::default(),
        }
    }

    /// The number of outputs, once it is known.
    pub(super) fn outputs(&self) -> Option<usize> {
        self.outputs
    }

    /// The index of the error of the oracle that ended the session, if any.
    pub(super) fn failure(&self) -> Option<usize> {
        self.failure.map(|(_, error)| error)
    }

    /// The oracle calls so far.
    pub(super) fn log(&self) -> &OracleLog {
        &self.log
    }

    /// The field of the stored points, once a point has been requested.
    pub(super) fn field(&self) -> Option<&Zp64> {
        self.field.as_ref()
    }

    /// Whether the stored points are modulo the prime of `field`.
    pub(super) fn holds(&self, field: &Zp64) -> bool {
        self.field.as_ref().map(Zp64::get_prime) == Some(field.get_prime())
    }

    /// Store the points of `field` from now on: the previous prime has ended.
    pub(super) fn begin_prime(&mut self, field: &Zp64) {
        debug_assert!(self.pending.is_empty(), "the previous prime has ended");
        self.forget();
        self.field = Some(field.clone());
    }

    /// Whether points wait to be evaluated.
    pub(super) fn waiting(&self) -> bool {
        !self.pending.is_empty()
    }

    /// The number of points that wait to be evaluated.
    pub(super) fn waiting_points(&self) -> usize {
        self.pending.len()
    }

    /// Whether `output` is above an output that failed with an error that
    /// ends the session (see [`Self::fail_from`]): it stops.
    pub(super) fn stopped(&self, output: usize) -> bool {
        self.floor.is_some_and(|floor| output > floor)
    }

    /// Queue `point` to be evaluated with `priority`, for `output`, unless
    /// it is in the store already. A point that waits keeps the smaller of
    /// its key and this one.
    fn enqueue(&mut self, output: usize, point: Box<[Element]>, priority: Priority) {
        let key = self.next_key(output, priority);
        if let Some(answer) = self.replayed(&point) {
            self.entries.insert(point, Entry::done(answer, false));
            return;
        }
        match self.entries.entry(point) {
            MapEntry::Vacant(vacant) => {
                self.pending.insert(key, vacant.key().clone());
                vacant.insert(Entry {
                    slot: Slot::Pending(key),
                    requested: false,
                    used: false,
                    awaited: false,
                });
            }
            MapEntry::Occupied(mut occupied) => {
                if let Slot::Pending(waiting) = &mut occupied.get_mut().slot {
                    Self::raise(&mut self.pending, waiting, key);
                }
            }
        }
    }

    /// The key of the next request or announcement of `output`, with
    /// `priority`. The sequence advances at every one, whether the point is
    /// queued with this key or not, so that it counts the work of `output`
    /// alone (see [`QueueKey`]).
    fn next_key(&mut self, output: usize, priority: Priority) -> QueueKey {
        if self.sequence.len() <= output {
            self.sequence.resize(output + 1, 0);
        }
        let key = (priority, output, self.sequence[output]);
        self.sequence[output] += 1;
        key
    }

    /// Move the point that waits as `waiting` to `key`, if that comes first.
    fn raise(
        pending: &mut BTreeMap<QueueKey, Box<[Element]>>,
        waiting: &mut QueueKey,
        key: QueueKey,
    ) {
        if key < *waiting {
            let point = pending.remove(waiting).expect("a waiting point is queued");
            *waiting = key;
            pending.insert(key, point);
        }
    }

    /// The recorded answer at `point`, a point that is not in the store, if
    /// the replay has one (see `replay.rs`): logged as a call, at once.
    fn replayed(&mut self, point: &[Element]) -> Option<Answer> {
        let replay = self.replay.as_ref()?;
        if self.entries.contains_key(point) {
            return None;
        }
        let field = self.field.as_ref().expect("points enter only at a prime");
        let answer = replay.answer(field, point)?;
        self.log.replay(field.get_prime());
        Some(answer)
    }

    /// Take over the points in `ahead` that `output` announced, and record
    /// its request of `point` at the prime of the store. Returns whether the
    /// point has an answer; if not, it waits to be evaluated first. Fails
    /// with [`Error::Stopped`], and drops the points, when `output` has
    /// stopped (see [`Self::fail_from`]).
    pub(super) fn request(
        &mut self,
        output: usize,
        point: &[Element],
        ahead: &mut Vec<Announced>,
    ) -> Result<bool> {
        if self.stopped(output) {
            ahead.clear();
            return Err(Error::Stopped);
        }
        for Announced { point, priority } in ahead.drain(..) {
            self.enqueue(output, point, priority);
        }
        // A point that is not evaluated yet is now needed first.
        let key = self.next_key(output, Priority::Blocking);
        if let Some(answer) = self.replayed(point) {
            self.entries.insert(point.into(), Entry::done(answer, true));
            return Ok(true);
        }
        let Some(entry) = self.entries.get_mut(point) else {
            let point: Box<[Element]> = point.into();
            self.pending.insert(key, point.clone());
            self.entries.insert(
                point,
                Entry {
                    slot: Slot::Pending(key),
                    requested: true,
                    used: false,
                    awaited: false,
                },
            );
            return Ok(false);
        };
        if let Slot::Pending(waiting) = &mut entry.slot {
            Self::raise(&mut self.pending, waiting, key);
        }
        if entry.requested {
            self.log.store_hits += 1;
        }
        entry.requested = true;
        Ok(matches!(entry.slot, Slot::Done(_)))
    }

    /// Take over the points in `ahead` that `output` announced, without a
    /// request (see [`Values::post`]). The points of an output that has
    /// stopped are dropped.
    pub(super) fn post(&mut self, output: usize, ahead: &mut Vec<Announced>) {
        if self.stopped(output) {
            ahead.clear();
            return;
        }
        for Announced { point, priority } in ahead.drain(..) {
            self.enqueue(output, point, priority);
        }
    }

    /// Mark the requested `point` as awaited: [`Self::fill`] then tells.
    pub(super) fn await_point(&mut self, point: &[Element]) {
        self.entries
            .get_mut(point)
            .expect("a requested point is stored")
            .awaited = true;
    }

    /// Whether the requested `point` has an answer.
    pub(super) fn answered(&self, point: &[Element]) -> bool {
        matches!(
            self.entries.get(point),
            Some(Entry {
                slot: Slot::Done(_),
                ..
            })
        )
    }

    /// The waiting point that comes first in the order of [`QueueKey`], now
    /// claimed for evaluation.
    pub(super) fn claim_next(&mut self) -> Option<Box<[Element]>> {
        let (_, point) = self.pending.pop_first()?;
        self.entries
            .get_mut(&point)
            .expect("a queued point is stored")
            .slot = Slot::Claimed;
        Some(point)
    }

    /// Every waiting point with its priority, in the order of [`QueueKey`],
    /// now claimed for evaluation.
    fn claim_all(&mut self) -> (Vec<Box<[Element]>>, Vec<Priority>) {
        let pending = std::mem::take(&mut self.pending);
        let mut points = Vec::with_capacity(pending.len());
        let mut priorities = Vec::with_capacity(pending.len());
        for ((priority, ..), point) in pending {
            self.entries
                .get_mut(&point)
                .expect("a queued point is stored")
                .slot = Slot::Claimed;
            priorities.push(priority);
            points.push(point);
        }
        (points, priorities)
    }

    /// Store `answer`, the answer of an oracle call at the claimed `point`.
    /// Returns whether an output waits for it.
    pub(super) fn fill(&mut self, point: &[Element], answer: Answer) -> bool {
        let prime = self
            .field
            .as_ref()
            .expect("points are claimed only at a prime")
            .get_prime();
        self.log.call(prime);
        let entry = self
            .entries
            .get_mut(point)
            .expect("a claimed point is stored");
        debug_assert!(matches!(entry.slot, Slot::Claimed));
        entry.slot = Slot::Done(answer);
        std::mem::take(&mut entry.awaited)
    }

    pub(super) fn cached_output(&self, point: &[Element], output: usize) -> Option<Element> {
        let Slot::Done(Answer::Row(row)) = &self.entries.get(point)?.slot else {
            return None;
        };
        decode_value(*row.get(output)?)
    }

    /// Use the answer at `point`, which has one, for `output`.
    pub(super) fn take(&mut self, output: usize, point: &[Element]) -> Result<Option<Element>> {
        let entry = self
            .entries
            .get_mut(point)
            .expect("a requested point is stored");
        entry.used = true;
        let Slot::Done(answer) = &entry.slot else {
            unreachable!("a point is used once it is evaluated")
        };
        let value = match answer {
            Answer::Value(value) => Ok(Some(*value)),
            Answer::NoValue => Ok(None),
            Answer::UnusablePrime => Err(Error::UnusablePrime),
            Answer::Failed(error) => {
                // On several lanes a higher output may meet its error first;
                // the session reports that of the lowest one (see
                // `fail_from`).
                if self.failure.is_none_or(|(failed, _)| output < failed) {
                    self.failure = Some((output, *error));
                }
                Err(Error::Oracle)
            }
            Answer::Row(row) => {
                // As `MultipleOracle` checks a value vector at its call.
                check_row(&mut self.outputs, self.last_hinted_output, row.len())?;
                Ok(decode_value(row[output]))
            }
        };
        if self.single {
            self.entries.remove(point);
        }
        value
    }

    /// Output `output` failed with an error that ends the session while the
    /// other outputs of its phase run on lanes of their own. The session
    /// reports the error of the lowest output that fails, the one that would
    /// fail first if the outputs ran in turn: the lower outputs go on, and
    /// may still fail, while the higher ones stop (see `run_phase`). Their
    /// requests fail with [`Error::Stopped`] from now on, and their pending
    /// points are dropped.
    pub(super) fn fail_from(&mut self, output: usize) {
        if self.floor.is_some_and(|floor| floor <= output) {
            return;
        }
        self.floor = Some(output);
        // The key of a point names the output of its most urgent ask, which
        // need not be the lowest output that asked for it: a point that a
        // lower output announced and a higher one then waited for is dropped
        // too. The session ends with an error anyway, and the lower output
        // queues the point again if it asks for it, so nothing waits forever.
        let entries = &mut self.entries;
        self.pending.retain(|&(_, asked, _), point| {
            let keep = asked < output;
            if !keep {
                entries.remove(point);
            }
            keep
        });
    }

    /// Count a call of a batched oracle.
    fn count_batch(&mut self) {
        self.log.batches += 1;
    }

    /// Forget the claimed `point`, which the oracle left out of its answers:
    /// it is optional, and may be asked for again later.
    fn release(&mut self, point: &[Element]) {
        self.entries.remove(point);
    }

    /// Forget the claimed `points`, which the oracle was called at but did
    /// not answer, since the session ends with an error. They count as
    /// calls, and the `blocking` points among them as used, since an output
    /// requested them; the others are unused.
    fn fail_batch(&mut self, points: &[Box<[Element]>], blocking: usize) {
        let prime = self
            .field
            .as_ref()
            .expect("points are claimed only at a prime")
            .get_prime();
        for point in points {
            self.log.call(prime);
            self.entries.remove(point);
        }
        self.log.unused += points.len() - blocking;
    }

    /// Drop the waiting points of optional priority: only the points that
    /// outputs will certainly ask for are evaluated before a phase ends.
    pub(super) fn drop_speculative(&mut self) {
        let entries = &mut self.entries;
        self.pending.retain(|&(priority, ..), point| {
            let keep = priority <= Priority::Certain;
            if !keep {
                entries.remove(point);
            }
            keep
        });
    }

    /// Drop every waiting point: the session has ended with an error.
    pub(super) fn drop_waiting(&mut self) {
        for point in std::mem::take(&mut self.pending).into_values() {
            self.entries.remove(&point);
        }
    }

    /// Count the evaluated points that no output used, and empty the store.
    pub(super) fn forget(&mut self) {
        self.log.unused += self
            .entries
            .values()
            .filter(|entry| matches!(entry.slot, Slot::Done(_)) && !entry.used)
            .count();
        self.entries = PointMap::default();
        self.pending = BTreeMap::new();
    }
}

/// Evaluate every waiting point of `store` in one batch of `oracle`, in the
/// order of their keys, unless `deadline` has passed.
fn evaluate(
    store: &mut Store,
    oracle: &mut impl FnMut(&Batch<'_>) -> Vec<Answer>,
    deadline: &Deadline,
) -> Result<()> {
    deadline.check()?;
    let field = store.field().expect("points wait only at a prime").clone();
    let (points, priorities) = store.claim_all();
    let variables = points.first().map_or(0, |point| point.len());
    let coordinates: Vec<Element> = points.iter().flat_map(|p| p.iter().copied()).collect();
    let residues: Vec<u64> = coordinates.iter().map(|x| field.from_element(x)).collect();
    let blocking = priorities
        .iter()
        .filter(|&&p| p == Priority::Blocking)
        .count();
    let required = priorities
        .iter()
        .filter(|&&p| p <= Priority::Certain)
        .count();
    let answers = oracle(&Batch {
        field: &field,
        variables,
        points: &coordinates,
        residues: &residues,
        priorities: &priorities,
        blocking,
        required,
    });
    store.count_batch();
    // The answers at the points, `None` for an optional point left out.
    let mut answers: Vec<Option<Answer>> = if (required..=points.len()).contains(&answers.len()) {
        answers.into_iter().map(Some).collect()
    } else if let Some(&Answer::Failed(error)) = answers.first() {
        // The whole batch failed.
        (0..points.len())
            .map(|i| (i < required).then_some(Answer::Failed(error)))
            .collect()
    } else {
        // The points were handed to the oracle but have no answers; the
        // session ends here, with the requested points used.
        store.fail_batch(&points, blocking);
        return Err(Error::BatchValues {
            points: points.len(),
            required,
            values: answers.len(),
        });
    };
    answers.resize_with(points.len(), || None);
    for (point, answer) in points.into_iter().zip(answers) {
        match answer {
            Some(answer) => {
                store.fill(&point, answer);
            }
            // An optional point that the oracle left out may be asked for
            // again later.
            None => store.release(&point),
        }
    }
    Ok(())
}

/// The oracle of a call with a [`BlackBox::batched`] oracle, of one output or
/// several: a [`Store`] of the points of the current prime, whose waiting
/// points the batched oracle evaluates, always on the calling thread.
///
/// On one lane, the batch for a request holds the requested point, the only
/// [`Priority::Blocking`] one, and every announced point that waits, in the
/// order of [`QueueKey`]. With several lanes (see [`Values::run_lanes`]),
/// the functions of a phase run on threads of their own, and the calling
/// thread evaluates a batch whenever every lane that runs waits for a value:
/// the batch holds the point of each, and every announced point that waits.
/// The announced points that still wait when a phase ends are evaluated in a
/// last batch (see [`Store`] for why).
pub(super) struct BatchedOracle<F> {
    oracle: F,
    store: Store,
    /// The functions of a phase that may run at once: one, or the licensed
    /// cores of a call of several outputs.
    lanes: usize,
    /// Checked before each batch.
    deadline: Deadline,
}

impl<F> BatchedOracle<F>
where
    F: FnMut(&Batch<'_>) -> Vec<Answer>,
{
    /// `store` in front of `oracle`, which turns the values of the caller's
    /// batched oracle into [`Answer`]s, for phases on up to `lanes` lanes of
    /// a call that ends at `deadline`.
    pub(super) fn new(oracle: F, store: Store, lanes: usize, deadline: Deadline) -> Self {
        Self {
            oracle,
            store,
            lanes,
            deadline,
        }
    }

    /// The index of the error of the oracle that ended the session, if any.
    pub(super) fn failure(&self) -> Option<usize> {
        self.store.failure()
    }

    /// Evaluate the batches of the lanes of `lanes` until every lane has
    /// ended, and start the lanes that lane 0 asks for (see
    /// [`BatchLane::start_lanes`]), in `scope`, each running `body`.
    ///
    /// A batch is evaluated only once every lane that runs waits for a
    /// value. Between batches no answer changes, so the work of each lane
    /// up to its next request depends only on the answers so far, and so do
    /// the functions that the lanes have taken from the phase (see
    /// `run_phase`) and the points that they wait for: the sequence of
    /// batches depends only on the settings, the number of lanes and the
    /// values.
    fn coordinate<'scope, 'env>(
        &mut self,
        lanes: &'env Lanes,
        scope: &'scope Scope<'scope, 'env>,
        body: &'env (dyn Fn(&mut dyn Values) + Sync),
    ) {
        let mut state = lanes.lock();
        loop {
            if state.to_start > 0 {
                let count = std::mem::take(&mut state.to_start);
                drop(state);
                for _ in 0..count {
                    lanes.spawn(scope, body, false);
                }
                state = lanes.lock();
                continue;
            }
            if state.alive == 0 {
                return;
            }
            if state.running > 0 {
                state = lanes.wait(&lanes.quiet, state);
                continue;
            }
            if state.stop.is_none() {
                debug_assert!(state.store.waiting(), "a lane waits for a point");
                let oracle = &mut self.oracle;
                let deadline = &self.deadline;
                let evaluated = panic::catch_unwind(AssertUnwindSafe(|| {
                    evaluate(&mut state.store, oracle, deadline)
                }));
                match evaluated {
                    Ok(Ok(())) => {}
                    // The time limit before the batch, or a batch without
                    // its values: every lane that waits fails with it.
                    Ok(Err(error)) => state.stop = Some(error),
                    Err(payload) => {
                        state.panic = Some(payload);
                        state.stop = Some(Error::Stopped);
                    }
                }
            }
            state.running += state.waiting.len();
            state.waiting.clear();
            lanes.answered.notify_all();
        }
    }
}

impl<F> Values for BatchedOracle<F>
where
    F: FnMut(&Batch<'_>) -> Vec<Answer>,
{
    fn outputs(&self) -> Option<usize> {
        self.store.outputs()
    }

    fn cached_output(&self, point: &[Element], output: usize) -> Option<Element> {
        self.store.cached_output(point, output)
    }

    fn value(
        &mut self,
        output: usize,
        field: &Zp64,
        point: &[Element],
        ahead: &mut Vec<Announced>,
    ) -> Result<Option<Element>> {
        if !self.store.holds(field) {
            self.store.begin_prime(field);
        }
        if !self.store.request(output, point, ahead)? {
            // The time limit fails before the oracle sees the point.
            evaluate(&mut self.store, &mut self.oracle, &self.deadline)?;
        }
        self.store.take(output, point)
    }

    fn post(&mut self, output: usize, field: &Zp64, ahead: &mut Vec<Announced>) {
        if !self.store.holds(field) {
            self.store.begin_prime(field);
        }
        self.store.post(output, ahead);
    }

    fn log(&self) -> OracleLog {
        self.store.log().clone()
    }

    fn end_prime(&mut self) -> Result<()> {
        // Only the points that the oracle must answer are evaluated (see
        // `Store`).
        self.store.drop_speculative();
        let drained = if self.store.waiting() {
            evaluate(&mut self.store, &mut self.oracle, &self.deadline)
        } else {
            Ok(())
        };
        self.store.forget();
        drained
    }

    fn abandon_prime(&mut self) {
        self.store.forget();
    }

    /// One lane once the oracle has told that there is one output: a lane
    /// thread would form the same batches, so the phase runs on this thread
    /// and saves starting one. Before that, the first phase may still need
    /// all lanes.
    fn lanes(&self) -> usize {
        if self.store.outputs() == Some(1) {
            1
        } else {
            self.lanes
        }
    }

    /// The lanes are threads of their own, also lane 0, and this thread
    /// evaluates their batches (see [`BatchedOracle::coordinate`]): the
    /// batched oracle stays on the calling thread.
    fn run_lanes(&mut self, initial: usize, body: &(dyn Fn(&mut dyn Values) + Sync)) {
        let store = std::mem::replace(&mut self.store, Store::new(None, None, None));
        let lanes = Lanes {
            state: Mutex::new(LaneState {
                store,
                running: initial,
                alive: initial,
                to_start: 0,
                waiting: Vec::new(),
                stop: None,
                panic: None,
            }),
            quiet: Condvar::new(),
            answered: Condvar::new(),
            threads: Inherited::capture(),
        };
        std::thread::scope(|scope| {
            // Stops the lanes if this thread unwinds, so that the scope can
            // join them.
            let _halt = Halt(&lanes);
            for lane in 0..initial {
                lanes.spawn(scope, body, lane == 0);
            }
            self.coordinate(&lanes, scope, body);
        });
        lanes.threads.merge_stranded();
        let state = lanes
            .state
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner);
        self.store = state.store;
        if let Some(payload) = state.panic {
            panic::resume_unwind(payload);
        }
    }

    fn unusable_at_points(&self) -> bool {
        true
    }
}

/// The state that the lanes of a phase of a [`BatchedOracle`] share with the
/// calling thread, which evaluates their batches.
struct Lanes {
    state: Mutex<LaneState>,
    /// The calling thread waits here until every lane that runs waits for a
    /// value, or more lanes are to start.
    quiet: Condvar,
    /// The lanes wait here for the batch that answers their point.
    answered: Condvar,
    threads: Inherited,
}

/// The state of the lanes of a phase, behind their mutex.
struct LaneState {
    store: Store,
    /// The lanes that run: started, not ended, and not waiting for a value.
    running: usize,
    /// The lanes started and not ended.
    alive: usize,
    /// The lanes that lane 0 asked for and that the calling thread has not
    /// started yet; they count as running and alive already, so that no
    /// batch is evaluated before they wait too.
    to_start: usize,
    /// The outputs whose lanes wait for a value. A lane runs one output at a
    /// time, so each appears once.
    waiting: Vec<usize>,
    /// The error that stops every lane: the time limit, the error of a
    /// batch, or [`Error::Stopped`] after a panic.
    stop: Option<Error>,
    /// The panic of the first lane or batch that panicked, raised again on
    /// the calling thread once every lane has ended.
    panic: Option<Box<dyn Any + Send>>,
}

impl Lanes {
    /// The state. A lane that panicked while it held the lock has stopped
    /// the phase, and its panic is raised again; the state is only read to
    /// wind down.
    fn lock(&self) -> MutexGuard<'_, LaneState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Wait for `condvar`, as [`Self::lock`].
    fn wait<'a>(
        &self,
        condvar: &Condvar,
        state: MutexGuard<'a, LaneState>,
    ) -> MutexGuard<'a, LaneState> {
        condvar.wait(state).unwrap_or_else(PoisonError::into_inner)
    }

    /// Stop every lane with `error`, unless the lanes have stopped already:
    /// the lanes that wait fail with it, and so do later requests.
    fn stop(&self, state: &mut LaneState, error: Error) {
        state.stop.get_or_insert(error);
        state.running += state.waiting.len();
        state.waiting.clear();
        self.answered.notify_all();
        self.quiet.notify_one();
    }

    /// Start a lane in `scope` that runs `body`, which is lane 0 if `first`
    /// is set.
    fn spawn<'scope, 'env>(
        &'env self,
        scope: &'scope Scope<'scope, 'env>,
        body: &'env (dyn Fn(&mut dyn Values) + Sync),
        first: bool,
    ) {
        self.threads.spawn(scope, move || self.run(body, first));
    }

    /// The body of a lane thread: `body`, with a panic caught, which stops
    /// every lane.
    fn run(&self, body: &(dyn Fn(&mut dyn Values) + Sync), first: bool) {
        let outcome = self
            .threads
            .run(|| body(&mut BatchLane { lanes: self, first }));
        let mut state = self.lock();
        state.alive -= 1;
        state.running -= 1;
        if let Err(payload) = outcome {
            state.panic.get_or_insert(payload);
            self.stop(&mut state, Error::Stopped);
        }
        self.quiet.notify_one();
    }
}

/// Stops the lanes of a phase when the calling thread unwinds.
struct Halt<'a>(&'a Lanes);

impl Drop for Halt<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            let mut state = self.0.lock();
            self.0.stop(&mut state, Error::Stopped);
        }
    }
}

/// The oracle of one lane of a [`BatchedOracle`]: it waits for the batch
/// that the calling thread evaluates once every lane waits.
struct BatchLane<'a> {
    lanes: &'a Lanes,
    /// Lane 0, which may start the others (see [`Values::start_lanes`]).
    first: bool,
}

impl Values for BatchLane<'_> {
    fn outputs(&self) -> Option<usize> {
        self.lanes.lock().store.outputs()
    }

    fn cached_output(&self, point: &[Element], output: usize) -> Option<Element> {
        self.lanes.lock().store.cached_output(point, output)
    }

    fn value(
        &mut self,
        output: usize,
        field: &Zp64,
        point: &[Element],
        ahead: &mut Vec<Announced>,
    ) -> Result<Option<Element>> {
        let lanes = self.lanes;
        let mut state = lanes.lock();
        if let Some(error) = &state.stop {
            ahead.clear();
            return Err(error.clone());
        }
        if !state.store.holds(field) {
            state.store.begin_prime(field);
        }
        if !state.store.request(output, point, ahead)? {
            state.waiting.push(output);
            state.running -= 1;
            if state.running == 0 {
                lanes.quiet.notify_one();
            }
            while state.waiting.contains(&output) {
                state = lanes.wait(&lanes.answered, state);
            }
            if let Some(error) = &state.stop {
                return Err(error.clone());
            }
            if state.store.stopped(output) {
                return Err(Error::Stopped);
            }
            debug_assert!(state.store.answered(point), "a batch answers its point");
        }
        state.store.take(output, point)
    }

    fn post(&mut self, output: usize, field: &Zp64, ahead: &mut Vec<Announced>) {
        let mut state = self.lanes.lock();
        if state.stop.is_some() {
            ahead.clear();
            return;
        }
        if !state.store.holds(field) {
            state.store.begin_prime(field);
        }
        state.store.post(output, ahead);
    }

    fn log(&self) -> OracleLog {
        self.lanes.lock().store.log().clone()
    }

    fn start_lanes(&mut self, count: usize) {
        debug_assert!(self.first, "lane 0 starts the others");
        if count == 0 {
            return;
        }
        let mut state = self.lanes.lock();
        state.to_start += count;
        state.alive += count;
        state.running += count;
        self.lanes.quiet.notify_one();
    }

    fn failed(&mut self, output: usize, error: &Error) {
        let mut state = self.lanes.lock();
        if matches!(error, Error::TimeLimit | Error::Cancelled) {
            self.lanes.stop(&mut state, error.clone());
            return;
        }
        state.store.fail_from(output);
        // The lanes of the outputs above it stop waiting: their points are
        // dropped.
        let before = state.waiting.len();
        let LaneState { store, waiting, .. } = &mut *state;
        waiting.retain(|&waiting| !store.stopped(waiting));
        state.running += before - state.waiting.len();
        self.lanes.answered.notify_all();
    }

    fn unusable_at_points(&self) -> bool {
        true
    }
}
