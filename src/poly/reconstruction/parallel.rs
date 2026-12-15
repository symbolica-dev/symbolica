//! The pool of threads that evaluates a per-point oracle when
//! [`Reconstructor::cores`] is above one.
//!
//! The reconstruction runs on lanes, which never call the oracle: the
//! calling thread (lane 0) and, with several outputs, a thread for each
//! further output of a phase that runs at the same time, up to `threads`
//! lanes in all (see `run_phase`). The outputs request and announce points
//! through a [`Store`], as with a batched oracle, and up to `threads` worker
//! threads evaluate the points that wait there, one point per call, most
//! urgent first: the points that outputs wait for ([`Priority::Blocking`]),
//! then the announced ones in the order of the store. There is no barrier:
//! an output continues as soon as its own point has an answer, while the
//! workers go on with the announced points. The store evaluates every
//! announced point before the phase ends, so the evaluated points, and with
//! them every statistic, are those of a batched oracle with the same
//! settings, whatever the number of threads and the timing. The exception is
//! a session that ends with an error: the calls that run then complete and
//! count, and which calls run at that moment depends on the timing.
//!
//! Each worker clones the oracle once, on its own thread, the first time it
//! evaluates a point, and keeps the clone for the whole call: per-thread
//! state, such as an evaluator and its buffers, lives in the clone. Workers
//! are started when points wait and no idle worker can take them, so a call
//! with few points starts few threads. The lanes of a phase start once the
//! number of outputs is known, and end with the phase. Every thread runs
//! with the caller's library unlock, which it inherits, on a stack of at
//! least [`WORKER_STACK`] (see [`Inherited`]). A worker checks the deadline
//! of the call before each call of the oracle; a lane checks it in the steps
//! of its reconstruction, through the settings.
//!
//! The threads share `threads` permits to compute: a worker holds one while
//! it calls the oracle, and a lane holds one while it reconstructs, except
//! while it waits for a value, when it lends it to the workers. So at most
//! `threads` threads compute at once, and none holds a permit while it
//! waits. When a worker evaluates a point that a lane waits for, it hands its
//! permit over to that lane, so that the reconstruction continues at once,
//! and a permit that a thread gives back goes to a lane that waits for one
//! before any worker takes it: the reconstruction is what hands the workers
//! new points. Waking a sleeping thread takes about as long as a fast oracle
//! call, so one lane at a time spins briefly for its point before it sleeps
//! (see [`SPIN_MIN`]), and one idle worker at a time watches for new points
//! before it sleeps (see [`WORKER_SPIN`]).
//!
//! An output hands over the points that it announces as soon as it knows
//! them, not only with its next request (see [`Values::post`]), so that the
//! workers evaluate them while the reconstruction computes.
//!
//! Points of one prime only are ever claimed: a phase ends only after every
//! call at its prime has returned (see [`Values::end_prime`]), so the oracle
//! never sees a point of the next prime before every call at the previous one
//! has returned.
//!
//! Errors stop the session promptly. An error of the oracle at a point that
//! an output uses ends the session there (see [`Store`]). On one lane the
//! points that wait are dropped, so no new call starts; on several lanes the
//! outputs above the failed one stop, and the points that only they asked
//! for are dropped (see [`Store::fail_from`]). A worker that finds the
//! deadline passed before a call, a lane whose output meets the time limit,
//! or a thread that panics stops the session: every request
//! fails from then on, the workers that are running finish their call and
//! exit, and a panic is raised again on the calling thread once every thread
//! has stopped. If the reconstruction itself panics on the calling thread
//! outside a phase on lanes, a drop guard stops the workers, so that the
//! thread scope can end.
use super::context::{self, StrandedCounts};
use super::session::{OracleLog, Values};
use super::store::{Answer, Store};
use super::*;
use crate::license::InheritedLibraryUnlock;
use std::{
    any::Any,
    cell::Cell,
    mem,
    panic::{self, AssertUnwindSafe},
    sync::{
        Condvar, MutexGuard,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::Scope,
    time::{Duration, Instant},
};

/// How long an idle worker watches for new points before it sleeps. The
/// reconstruction hands out points in rounds, between which it computes for
/// tens to hundreds of microseconds. Waking a sleeping thread takes some tens
/// of microseconds, as long as a fast oracle call, and longer once its core
/// has gone to sleep too; a worker that watches takes a new point at once.
/// One worker at a time watches: it takes the point that the reconstruction
/// waits for, which comes first, and wakes the others for the rest of the
/// round. More watchers save little and take processor time from the
/// reconstruction when a core runs two threads.
const WORKER_SPIN: Duration = Duration::from_micros(200);

/// The shortest and the longest time that a lane spins for the point that it
/// waits for before it sleeps: twice the recent duration of a call, within
/// these bounds (see [`WORKER_SPIN`] for why). One lane at a time spins, as
/// one worker does: a lane that spins holds no permit, and many of them
/// would take the cores of the workers.
const SPIN_MIN: Duration = Duration::from_micros(50);
const SPIN_MAX: Duration = Duration::from_millis(1);

/// The smallest stack of a thread of a session. The default of a spawned
/// thread, 2 MiB, is a quarter of the usual stack of a program's main
/// thread, on which the oracle runs on one core; an oracle that recurses
/// deeply there would overflow the stack of a worker, which aborts the
/// process. A larger `RUST_MIN_STACK` raises it (see [`worker_stack`]).
const WORKER_STACK: usize = 8 << 20;

/// The stack size of the threads of a session: [`WORKER_STACK`], or what
/// `RUST_MIN_STACK` asks for the threads of the program if that is larger.
fn worker_stack() -> usize {
    std::env::var_os("RUST_MIN_STACK")
        .and_then(|size| size.to_str()?.parse().ok())
        .map_or(WORKER_STACK, |size: usize| size.max(WORKER_STACK))
}

/// Spin until `done` holds or `limit` has passed, and return whether `done`
/// holds. The clock is read once every few checks.
fn spin_until(limit: Duration, mut done: impl FnMut() -> bool) -> bool {
    let start = Instant::now();
    loop {
        for _ in 0..16 {
            if done() {
                return true;
            }
            std::hint::spin_loop();
        }
        if start.elapsed() >= limit {
            return done();
        }
    }
}

/// What the threads of a session, workers and lanes, inherit from the
/// calling thread: its library unlock, a stack of at least
/// [`WORKER_STACK`], and the counts of points announced in vain of debug
/// builds (see the tests of `context.rs`), which they hand back.
pub(super) struct Inherited {
    unlock: InheritedLibraryUnlock,
    stack: usize,
    /// The counts that the threads that have ended hand back.
    stranded: Mutex<Option<StrandedCounts>>,
}

impl Inherited {
    /// What the threads inherit from the calling thread.
    pub(super) fn capture() -> Self {
        Self {
            unlock: InheritedLibraryUnlock::capture(),
            stack: worker_stack(),
            stranded: Mutex::new(None),
        }
    }

    /// Start a thread of the session in `scope`, which runs `work`.
    ///
    /// # Panics
    ///
    /// When the thread cannot be started.
    pub(super) fn spawn<'scope>(
        &self,
        scope: &'scope Scope<'scope, '_>,
        work: impl FnOnce() + Send + 'scope,
    ) {
        std::thread::Builder::new()
            .name("reconstruction".into())
            .stack_size(self.stack)
            .spawn_scoped(scope, work)
            .expect("cannot start a thread of the reconstruction");
    }

    /// Run `work` on a thread of the session, in the inherited unlock, and
    /// return its result or its panic, which the caller raises again on the
    /// calling thread once every thread has stopped.
    pub(super) fn run<R>(&self, work: impl FnOnce() -> R) -> std::thread::Result<R> {
        let _unlock = self.unlock.activate();
        let outcome = panic::catch_unwind(AssertUnwindSafe(work));
        let counts = context::take_stranded_counts();
        let mut stranded = self.stranded.lock().unwrap_or_else(PoisonError::into_inner);
        match stranded.as_mut() {
            Some(sum) => {
                for (sum, counts) in sum.iter_mut().zip(&counts) {
                    for (sum, count) in sum.iter_mut().zip(counts) {
                        *sum += count;
                    }
                }
            }
            None => *stranded = Some(counts),
        }
        outcome
    }

    /// Add the counts that the threads handed back to those of this thread,
    /// the calling one.
    pub(super) fn merge_stranded(&self) {
        let stranded = self
            .stranded
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(counts) = stranded {
            context::add_stranded(&counts);
        }
    }
}

/// What ends a session early, from a thread.
enum Stop {
    /// A worker detected a timeout or interrupt before a call, or a lane within
    /// its reconstruction.
    Limit(Error),
    /// A thread panicked: the panic is raised again on the calling thread.
    Panic(Box<dyn Any + Send>),
}

/// A lane of a pool, in its state.
#[derive(Default)]
struct LaneSlot {
    /// The lane holds a permit to compute.
    holds: bool,
    /// The lane waits for a permit: its point has an answer, or it has just
    /// started (see [`Pool::give_permit`]).
    wants: bool,
    /// The point whose answer the lane waits for.
    waits: Option<Box<[Element]>>,
}

/// The state of a pool, behind its mutex.
struct State {
    store: Store,
    /// The points that workers have claimed and not filled in yet.
    claimed: usize,
    /// The permits to compute that no thread holds (see the module
    /// documentation). Each of the `threads` permits is free, held by a
    /// worker that has claimed a point, or held by a lane: outside the lock,
    /// `free` plus the permits of the workers and of the lanes is `threads`.
    free: usize,
    /// The lanes, by index; lane 0 is the calling thread.
    lanes: Vec<LaneSlot>,
    /// The lanes that wait for a permit.
    wanting: usize,
    /// A lane spins for its point (see [`SPIN_MIN`]).
    lane_spinning: bool,
    /// The workers that sleep until a point waits.
    idle: usize,
    /// The workers that watch for a point before they sleep (see
    /// [`WORKER_SPIN`]): they take new points without being woken.
    spinning: usize,
    /// The workers started so far.
    started: usize,
    /// A lane waits until no point waits or is claimed.
    draining: bool,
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

    /// Whether every point of the current prime has been evaluated, or has
    /// been dropped, and no call runs.
    fn settled(&self) -> bool {
        self.claimed == 0 && !self.store.waiting()
    }

    /// Use the answer at `point`, which has one, for `output`, in a session
    /// whose phases run on `lanes` lanes. On one lane, an error that ends the
    /// session drops the points that wait, so that no new call starts; at an
    /// unusable prime they are still evaluated (see `Store`). On several,
    /// lower outputs may still need them (see [`Values::failed`]).
    fn take(&mut self, output: usize, point: &[Element], lanes: usize) -> Result<Option<Element>> {
        let value = self.store.take(output, point);
        if lanes == 1 && matches!(&value, Err(error) if *error != Error::UnusablePrime) {
            self.store.drop_waiting();
        }
        value
    }

    /// Whether lane `lane` holds a permit, after it takes a free one if it
    /// has none. If none is free, the lane waits for the next one that a
    /// thread gives back (see [`Pool::give_permit`]).
    fn acquire(&mut self, lane: usize) -> bool {
        let slot = &mut self.lanes[lane];
        if slot.holds {
            return true;
        }
        if self.free > 0 {
            self.free -= 1;
            slot.holds = true;
            if mem::take(&mut slot.wants) {
                self.wanting -= 1;
            }
            return true;
        }
        if !slot.wants {
            slot.wants = true;
            self.wanting += 1;
        }
        false
    }

    /// Lane `lane` stops waiting, for its point or for a permit: the session
    /// has stopped, or its output has.
    fn leave(&mut self, lane: usize) {
        let slot = &mut self.lanes[lane];
        slot.waits = None;
        if mem::take(&mut slot.wants) {
            self.wanting -= 1;
        }
    }
}

/// What a worker holds: a claimed point and a permit. A worker that panics
/// gives both up (see [`Pool::work`]).
#[derive(Default)]
struct Held {
    claim: bool,
    permit: bool,
}

/// The wakeup of a lane: set when the lane may go on, because its point has
/// an answer, it has a permit or the session has stopped. The lane spins on
/// the flag briefly before it waits for the condition variable.
#[derive(Default)]
struct Wakeup {
    signal: AtomicBool,
    condvar: Condvar,
}

/// The threads of one session and what they share: the state, the oracle
/// that each worker clones, and the errors of the oracle, kept until an
/// output uses the point at which they occurred.
struct Pool<F, V, E> {
    state: Mutex<State>,
    /// The workers wait here for a point and a permit.
    work: Condvar,
    /// A lane waits here for a drain to end.
    done: Condvar,
    /// The wakeup of each lane.
    wakeups: Box<[Wakeup]>,
    /// Changes when points may have become claimable, or the session has
    /// ended: the workers that spin watch it.
    posted: AtomicU64,
    /// About the recent duration of a call, in nanoseconds: a lane spins for
    /// twice as long (see [`SPIN_MIN`]).
    call_nanos: AtomicU64,
    /// The oracle that each worker clones.
    oracle: Mutex<F>,
    /// The answer of a value of the oracle at a point, or its error.
    answer: fn(V) -> std::result::Result<Answer, E>,
    /// The errors of the oracle, by the index of [`Answer::Failed`].
    errors: Mutex<Vec<E>>,
    /// The most workers, and the permits.
    threads: usize,
    /// The lanes of a phase: `threads`, or one for a session of one output.
    lanes: usize,
    /// Checked by the workers before each call.
    deadline: Deadline,
    inherited: Inherited,
}

/// The work of the oracle in a session that has ended: the number of outputs,
/// if the oracle told it, the log of the calls, and the error of the oracle
/// that an output used, if any.
pub(super) struct Finished<E> {
    pub(super) outputs: Option<usize>,
    pub(super) log: OracleLog,
    pub(super) failure: Option<E>,
}

/// Run `session`, a reconstruction on this thread with the points of
/// `store`, while up to `threads` (at least two) worker threads evaluate
/// them with clones of `oracle`, whose values `answer` turns into answers.
/// The outputs of each phase run on up to `lanes` lanes, this thread and
/// threads started for the phase (see `run_phase`). The workers check
/// `deadline` before each call. Returns the result of `session` and the work
/// of the oracle.
///
/// # Panics
///
/// When the oracle panics on a worker, also at a point that no output uses,
/// or the reconstruction on a lane: the panic is raised again here, after
/// every thread has stopped. Also when a thread cannot be started.
pub(super) fn run<F, V, E, R>(
    oracle: F,
    threads: usize,
    lanes: usize,
    store: Store,
    deadline: Deadline,
    answer: fn(V) -> std::result::Result<Answer, E>,
    session: impl FnOnce(&mut dyn Values) -> R,
) -> (R, Finished<E>)
where
    F: FnMut(&Zp64, &[Element]) -> V + Clone + Send,
    E: Send,
{
    debug_assert!(threads >= 2, "one thread calls the oracle itself");
    debug_assert!((1..=threads).contains(&lanes));
    let mut slots: Vec<LaneSlot> = (0..lanes).map(|_| LaneSlot::default()).collect();
    // The calling thread holds a permit while it reconstructs.
    slots[0].holds = true;
    let pool = Pool {
        state: Mutex::new(State {
            store,
            claimed: 0,
            free: threads - 1,
            lanes: slots,
            wanting: 0,
            lane_spinning: false,
            idle: 0,
            spinning: 0,
            started: 0,
            draining: false,
            stop: None,
            shutdown: false,
        }),
        work: Condvar::new(),
        done: Condvar::new(),
        wakeups: (0..lanes).map(|_| Wakeup::default()).collect(),
        posted: AtomicU64::new(0),
        call_nanos: AtomicU64::new(0),
        oracle: Mutex::new(oracle),
        answer,
        errors: Mutex::new(Vec::new()),
        threads,
        lanes,
        deadline,
        inherited: Inherited::capture(),
    };
    let result = std::thread::scope(|scope| {
        let mut values = Lane {
            pool: &pool,
            scope,
            index: 0,
            phase: false,
            starter: None,
        };
        // Stops the workers also when the reconstruction unwinds, so that
        // the scope can join them.
        let _shutdown = Shutdown(&pool);
        let result = session(&mut values);
        values.finish();
        result
    });
    let Pool { state, errors, .. } = pool;
    let state = state.into_inner().unwrap_or_else(PoisonError::into_inner);
    if let Some(Stop::Panic(payload)) = state.stop {
        panic::resume_unwind(payload);
    }
    let mut errors = errors.into_inner().unwrap_or_else(PoisonError::into_inner);
    let failure = state.store.failure().map(|index| errors.swap_remove(index));
    let finished = Finished {
        outputs: state.store.outputs(),
        log: state.store.log().clone(),
        failure,
    };
    (result, finished)
}

impl<F, V, E> Pool<F, V, E>
where
    F: FnMut(&Zp64, &[Element]) -> V + Clone + Send,
    E: Send,
{
    /// The state. A thread that panicked while it held the lock has stopped
    /// the session (see [`Self::work`]), so the state is only read to wind
    /// down; it is never left in the middle of an update that matters.
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Wait for `condvar`, as [`Self::lock`].
    fn wait<'a>(&self, condvar: &Condvar, state: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        condvar.wait(state).unwrap_or_else(PoisonError::into_inner)
    }

    /// Wake lane `lane`, whose condition may have changed. Called with the
    /// lock held, so that the lane, which checks its condition under the
    /// lock, cannot miss it.
    fn wake_lane(&self, lane: usize) {
        let wakeup = &self.wakeups[lane];
        wakeup.signal.store(true, Ordering::Release);
        wakeup.condvar.notify_one();
    }

    /// Stop the session with `stop`, unless it has stopped already, and wake
    /// every thread. A panic replaces the time limit: it is a bug, which
    /// must surface.
    fn stop(&self, state: &mut State, stop: Stop) {
        if !matches!(state.stop, Some(Stop::Panic(_))) {
            state.stop = Some(stop);
        }
        for lane in 0..self.lanes {
            self.wake_lane(lane);
        }
        self.posted.fetch_add(1, Ordering::Release);
        self.work.notify_all();
        self.done.notify_all();
    }

    /// A thread gives a permit back: to a lane that waits for one, which
    /// goes on reconstructing, or else to the free permits that the workers
    /// take.
    fn give_permit(&self, state: &mut State) {
        if state.wanting > 0
            && let Some(lane) = state.lanes.iter().position(|slot| slot.wants)
        {
            let slot = &mut state.lanes[lane];
            slot.wants = false;
            slot.holds = true;
            state.wanting -= 1;
            self.wake_lane(lane);
            return;
        }
        state.free += 1;
    }

    /// Lane `lane` lends its permit while it waits, if it holds one.
    fn lend(&self, state: &mut State, lane: usize) {
        if mem::take(&mut state.lanes[lane].holds) {
            self.give_permit(state);
        }
    }

    /// The workers to wake and to start for the points that wait, as far as
    /// there are permits for them and the workers that spin do not take
    /// them. Tells the workers that spin.
    fn wake(&self, state: &mut State) -> (usize, usize) {
        let runnable = state.store.waiting_points().min(state.free);
        if runnable == 0 {
            return (0, 0);
        }
        self.posted.fetch_add(1, Ordering::Release);
        let needed = runnable.saturating_sub(state.spinning);
        let woken = needed.min(state.idle);
        let start = (needed - woken).min(self.threads - state.started);
        state.started += start;
        (woken, start)
    }

    /// Update the recent duration of a call with one of `nanos`.
    fn timed(&self, nanos: u64) {
        let recent = self.call_nanos.load(Ordering::Relaxed);
        let updated = if recent == 0 {
            nanos
        } else {
            recent - recent / 8 + nanos / 8
        };
        self.call_nanos.store(updated, Ordering::Relaxed);
    }

    /// Keep `error` of the oracle, and return its index.
    fn keep(&self, error: E) -> usize {
        let mut errors = self.errors.lock().unwrap_or_else(PoisonError::into_inner);
        errors.push(error);
        errors.len() - 1
    }

    /// The body of a worker thread, in the caller's library unlock. A panic,
    /// of the oracle or of this code, stops the
    /// session; the worker gives up its claim, so that no lane waits for
    /// it, and its permit.
    fn work(&self) {
        let mut held = Held::default();
        let outcome = self.inherited.run(|| self.evaluate(&mut held));
        if let Err(payload) = outcome {
            let mut state = self.lock();
            state.claimed -= usize::from(held.claim);
            if held.permit {
                self.give_permit(&mut state);
            }
            self.stop(&mut state, Stop::Panic(payload));
        }
    }

    /// Evaluate the points that wait, most urgent first, until the session
    /// ends. `held` tells what the worker holds.
    fn evaluate(&self, held: &mut Held) {
        // The clone of the oracle, made once on this thread.
        let mut oracle: Option<F> = None;
        // Whether to spin before sleeping, the next time there is nothing to
        // do: after a spin that found nothing, the worker sleeps.
        let mut spin = true;
        let mut state = self.lock();
        loop {
            state = match self.wait_for_point(state, held, &mut spin) {
                Some(state) => state,
                None => return,
            };
            if !held.permit {
                state.free -= 1;
                held.permit = true;
            }
            let point = state.store.claim_next().expect("a point waits");
            let field = state
                .store
                .field()
                .expect("points wait only at a prime")
                .clone();
            state.claimed += 1;
            held.claim = true;
            // Pass on a wakeup that found more points than workers.
            let pass =
                state.store.waiting_points().min(state.free) > state.spinning && state.idle > 0;
            drop(state);
            if pass {
                self.work.notify_one();
            }

            // The deadline is checked before every call, as on one thread.
            let call = self
                .deadline
                .check()
                .map(|()| self.call(&mut oracle, &field, &point));

            state = self.lock();
            state.claimed -= 1;
            held.claim = false;
            let answer = match call {
                // A worker that cannot call stops the session; the point is
                // left claimed, since no output can use it any more.
                Err(error) => {
                    held.permit = false;
                    self.give_permit(&mut state);
                    self.stop(&mut state, Stop::Limit(error));
                    return;
                }
                Ok(answer) => answer,
            };
            // A call that returned counts, also once the session has stopped:
            // the store keeps the prime of the point until no call runs (see
            // `Lane::drain`).
            let awaited = state.store.fill(&point, answer);
            if state.stop.is_some() {
                held.permit = false;
                self.give_permit(&mut state);
                self.done.notify_all();
                return;
            }
            if awaited {
                self.answer_lanes(&mut state, &point, held);
            }
            if state.draining && state.settled() {
                self.done.notify_one();
            }
        }
    }

    /// Tell the lanes that wait for `point` that it has an answer. The first
    /// of them continues with the permit of this worker, which `held` holds;
    /// the others take a permit when they can.
    fn answer_lanes(&self, state: &mut State, point: &[Element], held: &mut Held) {
        for lane in 0..state.lanes.len() {
            let slot = &mut state.lanes[lane];
            if slot.waits.as_deref() != Some(point) {
                continue;
            }
            slot.waits = None;
            if held.permit && !slot.holds {
                held.permit = false;
                slot.holds = true;
            }
            self.wake_lane(lane);
        }
    }

    /// Wait until a point waits and this worker holds a permit or can take
    /// one, and return the lock then; `None` once the session has ended. A
    /// worker without a point gives its permit back, also when a lane waits
    /// for one, and watches for new points (see [`WORKER_SPIN`]) when `spin`
    /// is set and no other worker watches, or sleeps.
    fn wait_for_point<'a>(
        &'a self,
        mut state: MutexGuard<'a, State>,
        held: &mut Held,
        spin: &mut bool,
    ) -> Option<MutexGuard<'a, State>> {
        loop {
            if state.shutdown || state.stop.is_some() {
                if mem::take(&mut held.permit) {
                    self.give_permit(&mut state);
                }
                return None;
            }
            if held.permit && state.wanting > 0 {
                held.permit = false;
                self.give_permit(&mut state);
            }
            if state.store.waiting() && (held.permit || state.free > 0) {
                return Some(state);
            }
            if mem::take(&mut held.permit) {
                self.give_permit(&mut state);
            }
            if *spin && state.spinning == 0 {
                let seen = self.posted.load(Ordering::Acquire);
                state.spinning += 1;
                drop(state);
                *spin = spin_until(WORKER_SPIN, || self.posted.load(Ordering::Acquire) != seen);
                state = self.lock();
                state.spinning -= 1;
            } else {
                state.idle += 1;
                state = self.wait(&self.work, state);
                state.idle -= 1;
                *spin = true;
            }
        }
    }

    /// Call the oracle at `point` modulo the prime of `field` with the clone
    /// of this worker, made at its first call, and return the answer.
    fn call(&self, oracle: &mut Option<F>, field: &Zp64, point: &[Element]) -> Answer {
        let oracle = oracle.get_or_insert_with(|| {
            self.oracle
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone()
        });
        let start = Instant::now();
        let value = oracle(field, point);
        self.timed(start.elapsed().as_nanos().try_into().unwrap_or(u64::MAX));
        (self.answer)(value).unwrap_or_else(|error| Answer::Failed(self.keep(error)))
    }
}

/// Starts the lanes of a phase after lane 0 (see [`Values::start_lanes`]).
trait StartLanes {
    /// Start `count` more lanes.
    fn start(&self, count: usize);
}

/// The lanes of a phase on the threads of a pool: the scope of the phase,
/// which joins them before the phase ends, and what each lane runs.
struct PhaseLanes<'i, 'e, 'scope, 'env, F, V, E> {
    /// The scope of the lanes.
    lanes: &'i Scope<'i, 'e>,
    pool: &'env Pool<F, V, E>,
    /// The scope of the workers.
    workers: &'scope Scope<'scope, 'env>,
    body: &'e (dyn Fn(&mut dyn Values) + Sync),
    /// The index of the next lane.
    next: Cell<usize>,
}

impl<'i, 'e, 'scope, 'env, F, V, E> StartLanes for PhaseLanes<'i, 'e, 'scope, 'env, F, V, E>
where
    'scope: 'i,
    'env: 'i,
    F: FnMut(&Zp64, &[Element]) -> V + Clone + Send + 'env,
    V: 'env,
    E: Send + 'env,
{
    fn start(&self, count: usize) {
        for _ in 0..count {
            let index = self.next.get();
            self.next.set(index + 1);
            let (pool, workers, body) = (self.pool, self.workers, self.body);
            pool.inherited
                .spawn(self.lanes, move || run_lane(pool, workers, body, index));
        }
    }
}

/// The body of the thread of lane `index` of a phase: `body`, once the lane
/// has a permit, with the workers of the pool in `scope`. A panic stops the
/// session; the lane gives up its permit.
fn run_lane<'scope, 'env, F, V, E>(
    pool: &'env Pool<F, V, E>,
    scope: &'scope Scope<'scope, 'env>,
    body: &(dyn Fn(&mut dyn Values) + Sync),
    index: usize,
) where
    F: FnMut(&Zp64, &[Element]) -> V + Clone + Send + 'env,
    V: 'env,
    E: Send + 'env,
{
    let outcome = pool.inherited.run(|| {
        let mut lane = Lane {
            pool,
            scope,
            index,
            phase: true,
            starter: None,
        };
        lane.begin();
        body(&mut lane);
    });
    let mut state = pool.lock();
    state.leave(index);
    pool.lend(&mut state, index);
    if let Err(payload) = outcome {
        pool.stop(&mut state, Stop::Panic(payload));
    }
}

/// The values of one lane of a pool, which hand the points of its outputs to
/// the workers and wait for their answers: the calling thread outside the
/// phases on lanes, as lane 0, or one lane of such a phase.
struct Lane<'a, 'scope, 'env, F, V, E> {
    pool: &'env Pool<F, V, E>,
    /// The scope of the workers.
    scope: &'scope Scope<'scope, 'env>,
    index: usize,
    /// The lane runs within a phase on lanes (see [`Values::run_lanes`]).
    phase: bool,
    /// Lane 0 within a phase: starts the other lanes.
    starter: Option<&'a dyn StartLanes>,
}

impl<'a, 'scope, 'env, F, V, E> Lane<'a, 'scope, 'env, F, V, E>
where
    F: FnMut(&Zp64, &[Element]) -> V + Clone + Send + 'env,
    V: 'env,
    E: Send + 'env,
{
    /// Wait for a permit before the lane starts to reconstruct, unless the
    /// session has stopped.
    fn begin(&self) {
        let mut state = self.pool.lock();
        while !state.acquire(self.index) {
            if state.stop.is_some() {
                state.leave(self.index);
                return;
            }
            state = self
                .pool
                .wait(&self.pool.wakeups[self.index].condvar, state);
        }
    }

    /// Wake or start the workers for the points that wait (see
    /// [`Pool::wake`]), without the lock, so that a woken worker does not
    /// wait for it.
    fn wake(&self, mut state: MutexGuard<'env, State>) -> MutexGuard<'env, State> {
        let (woken, start) = self.pool.wake(&mut state);
        if woken + start == 0 {
            return state;
        }
        drop(state);
        for _ in 0..woken {
            self.pool.work.notify_one();
        }
        for _ in 0..start {
            let pool = self.pool;
            pool.inherited.spawn(self.scope, move || pool.work());
        }
        self.pool.lock()
    }

    /// Wait until every point that waits has been evaluated and no call
    /// runs. After an error that ends the session, the points that wait are
    /// dropped instead, and only the calls that run are waited for. The
    /// lane lends its permit to the workers meanwhile, and holds one again
    /// afterwards.
    fn drain(&self, mut state: MutexGuard<'env, State>) -> MutexGuard<'env, State> {
        let pool = self.pool;
        pool.lend(&mut state, self.index);
        loop {
            if state.stop.is_some() {
                state.store.drop_waiting();
            }
            if state.settled() {
                break;
            }
            state = self.wake(state);
            if state.settled() {
                break;
            }
            state.draining = true;
            state = pool.wait(&pool.done, state);
            state.draining = false;
        }
        while !state.acquire(self.index) {
            state = pool.wait(&pool.wakeups[self.index].condvar, state);
        }
        state
    }

    /// End the session normally: every call has returned, and the points
    /// that no output used are counted.
    fn finish(&mut self) {
        let mut state = self.pool.lock();
        state.store.drop_waiting();
        state = self.drain(state);
        // No call runs and no other lane exists, so no other thread holds a
        // permit.
        debug_assert_eq!(
            state.free + state.lanes.iter().filter(|slot| slot.holds).count(),
            self.pool.threads,
            "every permit is free or held by a lane"
        );
        debug_assert!(state.lanes[1..].iter().all(|slot| !slot.holds));
        state.store.forget();
    }
}

impl<'a, 'scope, 'env, F, V, E> Values for Lane<'a, 'scope, 'env, F, V, E>
where
    F: FnMut(&Zp64, &[Element]) -> V + Clone + Send + 'env,
    V: 'env,
    E: Send + 'env,
{
    fn outputs(&self) -> Option<usize> {
        self.pool.lock().store.outputs()
    }

    fn cached_output(&self, point: &[Element], output: usize) -> Option<Element> {
        self.pool.lock().store.cached_output(point, output)
    }

    fn value(
        &mut self,
        output: usize,
        field: &Zp64,
        point: &[Element],
        ahead: &mut Vec<Announced>,
    ) -> Result<Option<Element>> {
        let (pool, lane) = (self.pool, self.index);
        let mut state = pool.lock();
        if let Some(error) = state.stopped() {
            ahead.clear();
            return Err(error);
        }
        if !state.store.holds(field) {
            // Every phase ends its prime (see `end_prime`), so nothing waits
            // or runs here; draining keeps the prime order regardless. The
            // drain may release the lock, so another lane may have begun the
            // prime meanwhile, and beginning it again would forget its points.
            state = self.drain(state);
            if !state.store.holds(field) {
                state.store.begin_prime(field);
            }
        }
        match state.store.request(output, point, ahead) {
            Ok(false) => {}
            answered => {
                // The announced points go to the workers while this lane
                // goes on; at an unusable prime they are evaluated too (see
                // `Store`).
                let value = answered.and_then(|_| state.take(output, point, pool.lanes));
                drop(self.wake(state));
                return value;
            }
        }
        state.store.await_point(point);
        let wakeup = &pool.wakeups[lane];
        wakeup.signal.store(false, Ordering::Relaxed);
        state.lanes[lane].waits = Some(point.into());
        // The lane lends its permit to the workers while it waits. It gets
        // one back from the worker that evaluates its point, or takes one
        // once its point has an answer.
        pool.lend(&mut state, lane);
        state = self.wake(state);
        if state.stop.is_none() && state.lanes[lane].waits.is_some() && !state.lane_spinning {
            // A short spin, without the lock, before this lane sleeps (see
            // `SPIN_MIN`). The flag is set under the lock, after the point
            // has its answer, so the checks below see the answer.
            state.lane_spinning = true;
            drop(state);
            let recent = Duration::from_nanos(2 * pool.call_nanos.load(Ordering::Relaxed));
            spin_until(recent.clamp(SPIN_MIN, SPIN_MAX), || {
                wakeup.signal.load(Ordering::Acquire)
            });
            state = pool.lock();
            state.lane_spinning = false;
        }
        loop {
            if let Some(error) = state.stopped() {
                state.leave(lane);
                return Err(error);
            }
            if state.store.stopped(output) {
                state.leave(lane);
                return Err(Error::Stopped);
            }
            if state.lanes[lane].waits.is_none() && state.acquire(lane) {
                return state.take(output, point, pool.lanes);
            }
            state = pool.wait(&wakeup.condvar, state);
        }
    }

    fn post(&mut self, output: usize, field: &Zp64, ahead: &mut Vec<Announced>) {
        let mut state = self.pool.lock();
        if state.stop.is_some() {
            ahead.clear();
            return;
        }
        if !state.store.holds(field) {
            // As in `value`.
            state = self.drain(state);
            if !state.store.holds(field) {
                state.store.begin_prime(field);
            }
        }
        state.store.post(output, ahead);
        drop(self.wake(state));
    }

    fn log(&self) -> OracleLog {
        self.pool.lock().store.log().clone()
    }

    fn end_prime(&mut self) -> Result<()> {
        let mut state = self.pool.lock();
        state.store.drop_speculative();
        state = self.drain(state);
        let ended = state.stopped().map_or(Ok(()), Err);
        state.store.forget();
        ended
    }

    fn abandon_prime(&mut self) {
        let mut state = self.pool.lock();
        state.store.drop_waiting();
        state = self.drain(state);
        state.store.forget();
    }

    fn lanes(&self) -> usize {
        if self.phase { 1 } else { self.pool.lanes }
    }

    /// This thread is lane 0. The others are threads of their own, in a
    /// scope that joins them before this returns; lane 0 lends its permit
    /// while it waits for them, and the end of the phase takes it back (see
    /// [`Self::drain`]). A panic on a lane, this one included, stops the
    /// session, and is raised again when the session ends.
    fn run_lanes(&mut self, initial: usize, body: &(dyn Fn(&mut dyn Values) + Sync)) {
        debug_assert!(!self.phase && self.index == 0);
        let (pool, workers) = (self.pool, self.scope);
        std::thread::scope(|lanes| {
            let starter = PhaseLanes {
                lanes,
                pool,
                workers,
                body,
                next: Cell::new(1),
            };
            starter.start(initial - 1);
            let mut lane = Lane {
                pool,
                scope: workers,
                index: 0,
                phase: true,
                starter: Some(&starter),
            };
            let outcome = panic::catch_unwind(AssertUnwindSafe(|| body(&mut lane)));
            let mut state = pool.lock();
            state.leave(0);
            pool.lend(&mut state, 0);
            if let Err(payload) = outcome {
                pool.stop(&mut state, Stop::Panic(payload));
            }
        });
        pool.inherited.merge_stranded();
    }

    fn start_lanes(&mut self, count: usize) {
        if let Some(starter) = self.starter {
            starter.start(count);
        }
    }

    fn failed(&mut self, output: usize, error: &Error) {
        let mut state = self.pool.lock();
        if matches!(error, Error::TimeLimit | Error::Cancelled) {
            self.pool.stop(&mut state, Stop::Limit(error.clone()));
            return;
        }
        state.store.fail_from(output);
        // The lanes of the outputs above it see that they stop.
        for lane in 0..self.pool.lanes {
            self.pool.wake_lane(lane);
        }
    }

    fn unusable_at_points(&self) -> bool {
        true
    }
}

/// Stops the workers of a pool when the session ends, also by unwinding.
struct Shutdown<'a, F, V, E>(&'a Pool<F, V, E>);

impl<F, V, E> Drop for Shutdown<'_, F, V, E> {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.shutdown = true;
        self.0.posted.fetch_add(1, Ordering::Release);
        self.0.work.notify_all();
    }
}
