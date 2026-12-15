//! The threads that evaluate a per-point oracle of rational numbers at
//! several primes at once, when [`Reconstructor::cores`] is above one.
//!
//! A number has one point per prime, so the pool of `parallel.rs`, which
//! evaluates the points of one prime at a time, would have nothing to do in
//! parallel. Here the session of numbers (`lifting/number.rs`) hands over
//! the primes that it will or may read next, with their points (see
//! [`Values::evaluate_ahead`]), at most `threads` of them beyond the last
//! one it has read, and up to `threads` worker threads call the oracle at
//! them, one prime per call, in the order of the sequence. The session reads
//! the primes in that order, and waits in [`Values::value`] for a prime that
//! has no answer yet. A prime that it reads without having handed it over is
//! evaluated then, as with [`Lookahead::None`].
//!
//! Every prime that has been handed over is evaluated, also when no output
//! reads it any more: the session waits for every call before it ends, also
//! after an error of the oracle. Since the session decides which primes it
//! hands over from the values it has read alone, the primes at which the
//! oracle is called, and with them every statistic, do not depend on the
//! number of threads or on the timing. The exceptions are the time limit,
//! which a worker checks before each call and which stops the session, so
//! that the primes that wait are dropped, and a panic of the oracle, which
//! is raised again on the calling thread once every worker has stopped.
//!
//! Each worker clones the oracle once, on its own thread, the first time it
//! evaluates a prime, and keeps the clone for the whole call. Workers are
//! started when primes wait and no idle worker can take them, and run with
//! the caller's library unlock, on the stack of the workers of `parallel.rs`
//! (see [`Inherited`]). The calling thread only
//! reads the answers, and sleeps while it waits.
//!
//! A prime that the replay of the call has a sample of is answered from it
//! when it is handed over, and no worker evaluates it (see `replay.rs`).
//!
//! The answers are those of a [`Store`](super::store::Store): an output
//! checks the length of a value vector when it reads it, and meets an error
//! of the oracle at a prime that it reads, as with
//! [`MultipleOracle`](super::session::MultipleOracle).
use super::parallel::{Finished, Inherited};
use super::replay::Replay;
use super::session::{OracleLog, Values, check_row, decode_value};
use super::store::Answer;
use super::*;
use std::{
    any::Any,
    collections::{HashMap, VecDeque},
    panic::{self, AssertUnwindSafe},
    sync::{Condvar, MutexGuard},
    thread::Scope,
};

/// The state of a prime that the session has handed over.
enum Slot {
    /// Waiting for a worker.
    Waiting,
    /// A worker calls the oracle.
    Running,
    /// Evaluated; the answer is dropped once the session has read the prime.
    Done(Option<Answer>),
}

/// A prime that the session has handed over.
struct Call {
    prime: u64,
    slot: Slot,
    /// The oracle has been called at the prime, or the replay answered it.
    called: bool,
    /// The replay answered the prime instead of the oracle.
    replayed: bool,
    /// An output has read the answer.
    used: bool,
}

/// What ends a session early, from a worker.
enum Stop {
    /// A worker detected a timeout or interrupt before a call.
    Limit(Error),
    /// The oracle panicked: the panic is raised again on the calling thread.
    Panic(Box<dyn Any + Send>),
}

/// The state of a window, behind its mutex.
struct State {
    /// The primes handed over, in the order of the sequence.
    calls: Vec<Call>,
    /// The index in `calls` of each prime.
    index: HashMap<u64, usize>,
    /// The primes that wait for a worker, as an index into `calls`, with the
    /// field and the point.
    queue: VecDeque<(usize, Zp64, Box<[Element]>)>,
    /// The calls that run.
    running: usize,
    /// The workers that sleep until a prime waits.
    idle: usize,
    /// The workers started so far.
    started: usize,
    stop: Option<Stop>,
    /// The session has ended: the workers exit.
    shutdown: bool,
}

impl State {
    /// The error of a request once the session has stopped.
    fn stopped(&self) -> Option<Error> {
        match self.stop.as_ref()? {
            Stop::Limit(error) => Some(error.clone()),
            Stop::Panic(_) => Some(Error::Stopped),
        }
    }
}

/// The workers of one session and what they share.
struct Window<F, V, E> {
    state: Mutex<State>,
    /// The workers wait here for a prime.
    work: Condvar,
    /// The calling thread waits here for an answer.
    done: Condvar,
    /// The oracle that each worker clones.
    oracle: Mutex<F>,
    /// Answers the primes that it has samples of when they are handed over,
    /// in place of the oracle.
    replay: Option<Arc<Replay>>,
    /// The answer of a value of the oracle, or its error.
    answer: fn(V) -> std::result::Result<Answer, E>,
    /// The errors of the oracle, by the index of [`Answer::Failed`].
    errors: Mutex<Vec<E>>,
    /// The most workers.
    threads: usize,
    /// Checked by the workers before each call.
    deadline: Deadline,
    inherited: Inherited,
}

/// Run `session`, a reconstruction of numbers on this thread, while up to
/// `threads` (at least two) worker threads evaluate the primes that it hands
/// over with clones of `oracle`, whose values `answer` turns into answers.
/// `outputs` is `Some(1)` for [`Reconstructor::reconstruct`], and `None` for
/// [`Reconstructor::reconstruct_multiple`], whose first value vector must
/// include `last_hinted_output`. The primes that `replay` has samples of are
/// answered from it. The workers check `deadline` before each call. Returns
/// the result of `session` and the work of the oracle.
///
/// # Panics
///
/// When the oracle panics on a worker, also at a prime that no output reads:
/// the panic is raised again here, after every thread has stopped. Also when
/// a thread cannot be started.
pub(super) fn run<F, V, E, R>(
    oracle: F,
    threads: usize,
    outputs: Option<usize>,
    last_hinted_output: Option<usize>,
    replay: Option<Arc<Replay>>,
    deadline: Deadline,
    answer: fn(V) -> std::result::Result<Answer, E>,
    session: impl FnOnce(&mut dyn Values) -> R,
) -> (R, Finished<E>)
where
    F: FnMut(&Zp64, &[Element]) -> V + Clone + Send,
    E: Send,
{
    debug_assert!(threads >= 2, "one thread calls the oracle itself");
    let window = Window {
        state: Mutex::new(State {
            calls: Vec::new(),
            index: HashMap::new(),
            queue: VecDeque::new(),
            running: 0,
            idle: 0,
            started: 0,
            stop: None,
            shutdown: false,
        }),
        work: Condvar::new(),
        done: Condvar::new(),
        oracle: Mutex::new(oracle),
        replay,
        answer,
        errors: Mutex::new(Vec::new()),
        threads,
        deadline,
        inherited: Inherited::capture(),
    };
    let (result, reader) = std::thread::scope(|scope| {
        let mut reader = Reader {
            window: &window,
            scope,
            outputs,
            last_hinted_output,
            current: None,
            store_hits: 0,
            failure: None,
        };
        // Stops the workers also when the reconstruction unwinds, so that
        // the scope can join them.
        let _shutdown = Shutdown(&window);
        let result = session(&mut reader);
        reader.finish();
        let reader = (
            reader.outputs,
            reader.store_hits,
            reader.failure.map(|(_, error)| error),
        );
        (result, reader)
    });
    window.inherited.merge_stranded();
    let Window { state, errors, .. } = window;
    let state = state.into_inner().unwrap_or_else(PoisonError::into_inner);
    if let Some(Stop::Panic(payload)) = state.stop {
        panic::resume_unwind(payload);
    }
    let (outputs, store_hits, failure) = reader;
    // Read once every worker has joined: after the time limit, the calls
    // that were running on other workers have completed and count.
    let log = log(&state.calls, store_hits);
    let mut errors = errors.into_inner().unwrap_or_else(PoisonError::into_inner);
    let finished = Finished {
        outputs,
        log,
        failure: failure.map(|index| errors.swap_remove(index)),
    };
    (result, finished)
}

impl<F, V, E> Window<F, V, E>
where
    F: FnMut(&Zp64, &[Element]) -> V + Clone + Send,
    E: Send,
{
    /// The state. A thread that panicked while it held the lock has stopped
    /// the session, so the state is only read to wind down.
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Wait for `condvar`, as [`Self::lock`].
    fn wait<'a>(&self, condvar: &Condvar, state: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        condvar.wait(state).unwrap_or_else(PoisonError::into_inner)
    }

    /// Stop the session with `stop`, unless a panic stopped it already, and
    /// wake every thread. The primes that wait are dropped.
    fn stop(&self, state: &mut State, stop: Stop) {
        if !matches!(state.stop, Some(Stop::Panic(_))) {
            state.stop = Some(stop);
        }
        state.queue.clear();
        self.work.notify_all();
        self.done.notify_all();
    }

    /// Queue the evaluation of `field` at `point`, unless the prime has
    /// been handed over already, and start or wake the workers for it.
    fn hand_over<'scope>(
        &'scope self,
        scope: &'scope Scope<'scope, '_>,
        primes: &[(Zp64, Box<[Element]>)],
    ) {
        let mut state = self.lock();
        if state.stop.is_some() {
            return;
        }
        for (field, point) in primes {
            let prime = field.get_prime();
            if state.index.contains_key(&prime) {
                continue;
            }
            let index = state.calls.len();
            state.index.insert(prime, index);
            // A prime of the replay is answered at once.
            if let Some(answer) = self.replay.as_ref().and_then(|r| r.answer(field, point)) {
                state.calls.push(Call {
                    prime,
                    slot: Slot::Done(Some(answer)),
                    called: true,
                    replayed: true,
                    used: false,
                });
                continue;
            }
            state.calls.push(Call {
                prime,
                slot: Slot::Waiting,
                called: false,
                replayed: false,
                used: false,
            });
            state.queue.push_back((index, field.clone(), point.clone()));
        }
        let needed = state.queue.len();
        let woken = needed.min(state.idle);
        let start = (needed - woken).min(self.threads - state.started);
        state.started += start;
        drop(state);
        for _ in 0..woken {
            self.work.notify_one();
        }
        for _ in 0..start {
            self.inherited.spawn(scope, || self.work());
        }
    }

    /// The body of a worker thread, in the caller's library unlock.
    fn work(&self) {
        // A panic of the oracle is caught at its call; this catches one of
        // this code.
        if let Err(payload) = self.inherited.run(|| self.evaluate()) {
            let mut state = self.lock();
            self.stop(&mut state, Stop::Panic(payload));
        }
    }

    /// Evaluate the primes that wait, first in the sequence first, until the
    /// session ends.
    fn evaluate(&self) {
        // The clone of the oracle, made once on this thread.
        let mut oracle: Option<F> = None;
        let mut state = self.lock();
        loop {
            while state.queue.is_empty() && !state.shutdown && state.stop.is_none() {
                state.idle += 1;
                state = self.wait(&self.work, state);
                state.idle -= 1;
            }
            if state.stop.is_some() {
                return;
            }
            let Some((index, field, point)) = state.queue.pop_front() else {
                // Shut down with nothing left to evaluate.
                return;
            };
            state.calls[index].slot = Slot::Running;
            state.running += 1;
            drop(state);

            // The deadline is checked before every call, as on one thread.
            let call = self.deadline.check().map(|()| {
                panic::catch_unwind(AssertUnwindSafe(|| {
                    let oracle = oracle.get_or_insert_with(|| {
                        self.oracle
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .clone()
                    });
                    (self.answer)(oracle(&field, &point))
                }))
            });

            state = self.lock();
            state.running -= 1;
            match call {
                Ok(Ok(answer)) => {
                    let answer = answer.unwrap_or_else(|error| Answer::Failed(self.keep(error)));
                    let call = &mut state.calls[index];
                    call.called = true;
                    call.slot = Slot::Done(Some(answer));
                    self.done.notify_all();
                }
                Ok(Err(payload)) => {
                    let call = &mut state.calls[index];
                    call.called = true;
                    call.slot = Slot::Done(None);
                    self.stop(&mut state, Stop::Panic(payload));
                    return;
                }
                Err(error) => {
                    state.calls[index].slot = Slot::Waiting;
                    self.stop(&mut state, Stop::Limit(error));
                    return;
                }
            }
        }
    }

    /// Keep `error` of the oracle, and return its index.
    fn keep(&self, error: E) -> usize {
        let mut errors = self.errors.lock().unwrap_or_else(PoisonError::into_inner);
        errors.push(error);
        errors.len() - 1
    }
}

/// The session's view of a window, on the calling thread.
struct Reader<'scope, 'env, F, V, E> {
    window: &'scope Window<F, V, E>,
    scope: &'scope Scope<'scope, 'env>,
    /// The number of outputs: one, or the length of the first value vector
    /// that an output read.
    outputs: Option<usize>,
    /// As for [`MultipleOracle`](super::session::MultipleOracle).
    last_hinted_output: Option<usize>,
    /// The prime that the outputs read, an index into the calls.
    current: Option<usize>,
    /// Reads of an answer that an output had read before.
    store_hits: usize,
    /// The error of the oracle that the lowest output to meet one read: the
    /// output, and the index of the error among those that the window keeps.
    failure: Option<(usize, usize)>,
}

impl<F, V, E> Reader<'_, '_, F, V, E>
where
    F: FnMut(&Zp64, &[Element]) -> V + Clone + Send,
    E: Send,
{
    /// End the session: wait until every call that was handed over has
    /// returned, unless the session was stopped, in which case the calls
    /// that run complete before the scope of the workers ends, and
    /// [`run`] counts them then.
    fn finish(&mut self) {
        let mut state = self.window.lock();
        while state.stop.is_none() && (state.running > 0 || !state.queue.is_empty()) {
            state = self.window.wait(&self.window.done, state);
        }
    }

    /// Forget the answer of the prime that the outputs read.
    fn forget(&mut self) {
        if let Some(index) = self.current.take() {
            let mut state = self.window.lock();
            if let Slot::Done(answer) = &mut state.calls[index].slot {
                *answer = None;
            }
        }
    }
}

impl<F, V, E> Values for Reader<'_, '_, F, V, E>
where
    F: FnMut(&Zp64, &[Element]) -> V + Clone + Send,
    E: Send,
{
    fn outputs(&self) -> Option<usize> {
        self.outputs
    }

    fn value(
        &mut self,
        output: usize,
        field: &Zp64,
        point: &[Element],
        ahead: &mut Vec<Announced>,
    ) -> Result<Option<Element>> {
        debug_assert!(ahead.is_empty(), "a number announces no points");
        let prime = field.get_prime();
        let index = {
            let state = self.window.lock();
            state.index.get(&prime).copied()
        };
        let index = match index {
            Some(index) => index,
            None => {
                // Read without having been handed over: evaluate it now.
                self.window
                    .hand_over(self.scope, &[(field.clone(), point.into())]);
                let state = self.window.lock();
                if let Some(error) = state.stopped() {
                    return Err(error);
                }
                state.index[&prime]
            }
        };
        if self.current == Some(index) {
            self.store_hits += 1;
        } else {
            debug_assert!(self.current.is_none(), "the previous prime has ended");
            self.current = Some(index);
        }
        let mut state = self.window.lock();
        loop {
            if let Some(error) = state.stopped() {
                return Err(error);
            }
            if matches!(state.calls[index].slot, Slot::Done(_)) {
                break;
            }
            state = self.window.wait(&self.window.done, state);
        }
        let call = &mut state.calls[index];
        call.used = true;
        let Slot::Done(Some(answer)) = &call.slot else {
            unreachable!("an answer is kept until its prime has ended")
        };
        match answer {
            Answer::Value(value) => Ok(Some(*value)),
            Answer::NoValue => Ok(None),
            Answer::UnusablePrime => Err(Error::UnusablePrime),
            Answer::Failed(error) => {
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
        }
    }

    fn evaluate_ahead(&mut self, primes: &[(Zp64, Box<[Element]>)]) {
        self.window.hand_over(self.scope, primes);
    }

    fn log(&self) -> OracleLog {
        log(&self.window.lock().calls, self.store_hits)
    }

    fn end_prime(&mut self) -> Result<()> {
        self.forget();
        Ok(())
    }

    fn abandon_prime(&mut self) {
        self.forget();
    }
}

/// The work of the oracle at `calls`, in the order of the sequence, with
/// `store_hits` reads of an answer that an output had read before.
fn log(calls: &[Call], store_hits: usize) -> OracleLog {
    let mut log = OracleLog::default();
    for call in calls.iter().filter(|call| call.called) {
        if call.replayed {
            log.replay(call.prime);
        } else {
            log.call(call.prime);
        }
        log.unused += usize::from(!call.used);
    }
    log.store_hits = store_hits;
    log
}

/// Stops the workers of a window when the session ends, also by unwinding.
struct Shutdown<'a, F, V, E>(&'a Window<F, V, E>);

impl<F, V, E> Drop for Shutdown<'_, F, V, E> {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.shutdown = true;
        if std::thread::panicking() {
            // The reconstruction panicked: nothing more is evaluated.
            state.queue.clear();
        }
        self.0.work.notify_all();
    }
}
