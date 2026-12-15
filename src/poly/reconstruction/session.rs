//! The oracle of a session as its outputs see it.
//!
//! A session is one call of [`Reconstructor::reconstruct`] (one output) or of
//! [`Reconstructor::reconstruct_multiple`] (any number of outputs, the length
//! of the first value vector of the oracle). Every output asks for its own
//! value at a point, through its own cache (see `Context::probe_raw`), so its
//! probe count and limits are tracked separately for each output. Behind those
//! caches, [`Values`] answers each request:
//!
//! - [`SingleOracle`] passes every request of the only output on to the oracle.
//!   The output's cache already holds every value it has read, so a store
//!   would only duplicate it.
//! - [`MultipleOracle`] keeps the raw value vectors of the current prime in a
//!   store, keyed by the point in the caller's variable order. A request for a
//!   point that another output has already evaluated is answered from there,
//!   so the oracle is called once per point and prime for all outputs. The
//!   store holds residues, not field elements with their transforms: each
//!   output applies its own hints, content factors and method transforms to
//!   the raw value it reads. Since the oracle is called for one prime at a
//!   time, the store holds a single prime; it is emptied when a phase ends and
//!   when a request comes with a new prime. The first value vector sets the
//!   number of outputs, which must include every output that has hints of
//!   its own. Once the oracle has declared the current prime unusable, every
//!   later request at that prime gets the same answer without a call, as it
//!   would from the oracle, whose answer holds for the whole prime.
//! - A [`Store`](super::store::Store) (`store.rs`) also holds the points that
//!   outputs have announced (see [`Announced`]) and not used yet, and
//!   evaluates every one of them before the phase ends. Two drivers evaluate
//!   its points: [`BatchedOracle`](super::store::BatchedOracle) serves a
//!   [`BlackBox::batched`] oracle, and evaluates a point without an answer in
//!   one batch with every announced point that waits; the pool of `parallel.rs`
//!   serves a per-point oracle with [`Reconstructor::cores`] above one, and
//!   evaluates the points on worker threads, each with a clone of the
//!   oracle, while the output that waits for one of them blocks. With
//!   several outputs and cores, both run the outputs of a phase on lanes of
//!   their own (see [`Values::run_lanes`]).
//!
//! All log the oracle calls and the primes at which they were made, for the
//! statistics of the session: a prime counts once the oracle has been called
//! at it. All ask the replay of the call, if any, first (see `replay.rs`):
//! a point that it answers is logged as a call, and the oracle is not called
//! there. All also check the deadline of the call (see
//! [`Reconstructor::max_time`]) before each oracle call or batch, on the
//! thread that makes it. A value that an output reads from its own cache or
//! from the store costs no check: with many outputs, most points are read
//! from the store.
//!
//! [`Values::value`] is the only place where an output waits for the oracle.
//! An open-loop session, which hands the points to the caller and takes the
//! values back, would suspend there.
//!
//! The rest of the reconstruction sees a session through [`Session`], and
//! answers with an [`Outcome`]: one result per output, or the error that ended
//! the whole session, and the work of every output.
use super::replay::Replay;
use super::store::Answer;
use super::*;
use crate::domains::finite_field::FiniteFieldCore;
use std::collections::HashMap;

/// The oracle of a session, as the outputs see it (see the module
/// documentation).
pub(super) trait Values {
    /// A sibling value at a point already read by this output. Never
    /// schedule work or change which points count as used.
    fn cached_output(&self, _point: &[Element], _output: usize) -> Option<Element> {
        None
    }

    /// The number of outputs, once the oracle has returned a value vector.
    /// One for the oracle of a single output.
    fn outputs(&self) -> Option<usize>;

    /// The raw value of output `output` at `point` modulo the prime of
    /// `field`: `None` where that output has no value, or where the oracle
    /// has no value at the point at all. Fails with the errors that end the
    /// session: [`Error::Oracle`], [`Error::UnusablePrime`],
    /// [`Error::OutputCount`], [`Error::NoOutputs`] and
    /// [`Error::HintedOutput`], all after an oracle call or, for
    /// `UnusablePrime`, an earlier one at this prime; and
    /// [`Error::TimeLimit`] or [`Error::Cancelled`] before an oracle call.
    /// In the latter two cases the output has not consumed the point.
    /// The same holds for [`Error::Stopped`] when
    /// a lower output of the phase has failed on another lane (see
    /// [`Self::failed`]) or another thread has panicked.
    ///
    /// `ahead` holds the points that the output has announced since its
    /// previous request (see [`Announced`]); the session takes them over and
    /// leaves `ahead` empty.
    fn value(
        &mut self,
        output: usize,
        field: &Zp64,
        point: &[Element],
        ahead: &mut Vec<Announced>,
    ) -> Result<Option<Element>>;

    /// Take over the points in `ahead` that `output` announced at the prime
    /// of `field`, without a request, and leave `ahead` empty. An output
    /// hands its points over as soon as it has announced a round of them, so
    /// that a session that evaluates on other threads starts on them while
    /// the output computes (see `Context::flush`). After an error that ends
    /// the session, the points are dropped; the next request fails with it.
    ///
    /// The per-point oracles evaluate nothing ahead, and their outputs
    /// announce nothing.
    fn post(&mut self, _output: usize, _field: &Zp64, ahead: &mut Vec<Announced>) {
        debug_assert!(
            ahead.is_empty(),
            "the serial oracle evaluates nothing ahead"
        );
    }

    /// Start evaluating the oracle at each of `primes`, a prime field with
    /// its point, before an output asks for the value there: the primes that
    /// a session of rational numbers will or may read next, in the order in
    /// which it reads them (see `lifting/number.rs`). Only the session that
    /// evaluates a number at several primes at once does so (see
    /// `prime_window.rs`); every other session evaluates the oracle when an
    /// output asks, and ignores this.
    fn evaluate_ahead(&mut self, _primes: &[(Zp64, Box<[Element]>)]) {}

    /// The oracle calls so far. A copy, since a session whose state is shared
    /// between threads cannot lend out a reference into it.
    fn log(&self) -> OracleLog;

    /// Forget the values of the current prime: the phase that needed them has
    /// ended, and the oracle never comes back to a prime. Fails only with an
    /// error that ends the session (see `Error::ends_session`), for a session
    /// that still has to evaluate points of the phase that were announced
    /// ahead; the per-point oracles never fail here.
    fn end_prime(&mut self) -> Result<()> {
        Ok(())
    }

    /// Forget the values of the current prime after an error that ends the
    /// session stopped the phase: nothing more is evaluated.
    fn abandon_prime(&mut self) {
        // The per-point oracles evaluate nothing at the end of a phase.
        let _ = self.end_prime();
    }

    /// The number of functions of a phase that may reconstruct at the same
    /// time, each on a lane of its own (see `run_phase`): one, unless the
    /// session evaluates the oracle for several functions on several cores.
    fn lanes(&self) -> usize {
        1
    }

    /// Run `body` on lanes, each with oracle values of its own: `initial`
    /// lanes, at least one, from the start, and those that lane 0 adds with
    /// [`Self::start_lanes`]. Returns once `body` has returned on every
    /// lane. Only for a session of more than one lane (see [`Self::lanes`]).
    ///
    /// # Panics
    ///
    /// When `body` panics on a lane: the panic is raised again once every
    /// lane has ended, here or when the session ends. Also when the session
    /// has one lane.
    fn run_lanes(&mut self, _initial: usize, _body: &(dyn Fn(&mut dyn Values) + Sync)) {
        unreachable!("a session of one lane runs the outputs of a phase in turn")
    }

    /// On lane 0 of [`Self::run_lanes`]: start `count` more lanes, once the
    /// number of outputs is known.
    fn start_lanes(&mut self, count: usize) {
        debug_assert_eq!(count, 0, "a session of one lane");
    }

    /// On a lane of [`Self::run_lanes`]: output `output` failed with
    /// `error`, which ends the session, while the other outputs of its phase
    /// run. The time limit stops every lane. After any other error, the
    /// lower outputs go on and the higher ones stop, as when the outputs run
    /// in turn (see [`Store::fail_from`](super::store::Store::fail_from)).
    fn failed(&mut self, _output: usize, _error: &Error) {}

    /// Whether an output learns that a prime is unusable only from the
    /// answer at a point that it uses itself, rather than at its first
    /// request after any output met it, as with [`MultipleOracle`]: then a
    /// phase over Q applies its rule for unusable primes to all its outputs
    /// at once (see `collect_phase`).
    fn unusable_at_points(&self) -> bool {
        false
    }
}

/// The values of one output of a session, as the black box of that output.
pub(super) struct OutputValues<'a> {
    values: &'a mut dyn Values,
    output: usize,
}

impl<'a> OutputValues<'a> {
    /// The values of output `output` of `values`.
    pub(super) fn new(values: &'a mut dyn Values, output: usize) -> Self {
        Self { values, output }
    }
}

impl OutputOracle for OutputValues<'_> {
    fn row_source(&self) -> Option<(usize, &dyn Values)> {
        Some((self.output, self.values))
    }

    fn value(
        &mut self,
        field: &Zp64,
        point: &[Element],
        ahead: &mut Vec<Announced>,
    ) -> Result<Option<Element>> {
        self.values.value(self.output, field, point, ahead)
    }

    fn post(&mut self, field: &Zp64, ahead: &mut Vec<Announced>) {
        self.values.post(self.output, field, ahead);
    }
}

/// The oracle calls of a session.
#[derive(Clone, Debug, Default)]
pub(super) struct OracleLog {
    /// The number of oracle calls.
    pub(super) calls: usize,
    /// The primes at which the oracle was called, in the order of their first
    /// call.
    pub(super) used_primes: Vec<u64>,
    /// Requests of an output answered from the store with the value of a point
    /// that another output had requested first.
    pub(super) store_hits: usize,
    /// Calls at points that were evaluated ahead and that no output used.
    pub(super) unused: usize,
    /// Calls of a batched oracle.
    pub(super) batches: usize,
    /// Calls answered by the replay (see `replay.rs`), included in `calls`.
    pub(super) replayed: usize,
}

impl OracleLog {
    /// Log one oracle call modulo `prime`.
    pub(super) fn call(&mut self, prime: u64) {
        self.calls += 1;
        if self.used_primes.last() != Some(&prime) {
            debug_assert!(
                !self.used_primes.contains(&prime),
                "the oracle came back to the prime {prime}"
            );
            self.used_primes.push(prime);
        }
    }

    /// Log one call modulo `prime` that the replay answered instead of the
    /// oracle.
    pub(super) fn replay(&mut self, prime: u64) {
        self.call(prime);
        self.replayed += 1;
    }
}

/// The oracle of [`Reconstructor::reconstruct`]: one value per call, with
/// session errors already mapped to [`Error`].
pub(super) struct SingleOracle<F> {
    oracle: F,
    /// Answers the points that it has samples of in place of the oracle.
    replay: Option<Arc<Replay>>,
    /// Checked before each call.
    deadline: Deadline,
    log: OracleLog,
}

impl<F> SingleOracle<F> {
    /// The oracle `oracle` of a call with `replay` that ends at `deadline`.
    pub(super) fn new(oracle: F, replay: Option<Arc<Replay>>, deadline: Deadline) -> Self {
        Self {
            oracle,
            replay,
            deadline,
            log: OracleLog::default(),
        }
    }
}

impl<F> Values for SingleOracle<F>
where
    F: FnMut(&Zp64, &[Element]) -> Result<OracleValue<Element>>,
{
    fn outputs(&self) -> Option<usize> {
        Some(1)
    }

    fn value(
        &mut self,
        output: usize,
        field: &Zp64,
        point: &[Element],
        ahead: &mut Vec<Announced>,
    ) -> Result<Option<Element>> {
        debug_assert_eq!(output, 0);
        debug_assert!(
            ahead.is_empty(),
            "the serial oracle evaluates nothing ahead"
        );
        let value = match replayed(&self.replay, &mut self.log, field, point) {
            Some(Answer::Value(value)) => OracleValue::Value(value),
            Some(Answer::NoValue) => OracleValue::Unusable,
            Some(Answer::UnusablePrime) => OracleValue::UnusablePrime,
            Some(_) => unreachable!("the replay of one output holds single values"),
            None => {
                self.deadline.check()?;
                self.log.call(field.get_prime());
                (self.oracle)(field, point)?
            }
        };
        match value {
            OracleValue::Value(value) => Ok(Some(value)),
            OracleValue::Unusable => Ok(None),
            // The strategies see only values and poles; an unusable prime
            // ends the work at this prime (see `Error::ends_session`).
            OracleValue::UnusablePrime => Err(Error::UnusablePrime),
        }
    }

    fn log(&self) -> OracleLog {
        self.log.clone()
    }
}

/// The answer of `replay`, if any, at `point` modulo the prime of `field`,
/// logged in `log` as a call that the replay answered.
fn replayed(
    replay: &Option<Arc<Replay>>,
    log: &mut OracleLog,
    field: &Zp64,
    point: &[Element],
) -> Option<Answer> {
    let answer = replay.as_ref()?.answer(field, point)?;
    log.replay(field.get_prime());
    Some(answer)
}

/// A stored value: the residue of an element (`FiniteFieldElement::inner`),
/// which is below the prime, or this for no value.
pub(super) const NO_VALUE: u64 = u64::MAX;

/// The stored values of a value vector, one per output (see [`NO_VALUE`]).
#[inline]
pub(super) fn encode_row(values: &[Option<Element>]) -> Box<[u64]> {
    values
        .iter()
        .map(|value| value.map_or(NO_VALUE, |value| *value.inner()))
        .collect()
}

/// The value of one output from its stored value (see [`encode_row`]).
#[inline]
pub(super) fn decode_value(value: u64) -> Option<Element> {
    (value != NO_VALUE).then(|| Element::from_inner(value))
}

/// Check a value vector of `len` values when an output uses it, as the
/// first one sets the number of outputs in `outputs`, which must include
/// `last_hinted_output`: fail with [`Error::HintedOutput`] when the first
/// vector does not, with [`Error::OutputCount`] when a later vector has
/// another length, and with [`Error::NoOutputs`] when the vectors are empty.
#[inline]
pub(super) fn check_row(
    outputs: &mut Option<usize>,
    last_hinted_output: Option<usize>,
    len: usize,
) -> Result<()> {
    let expected = match *outputs {
        Some(expected) => expected,
        None => {
            *outputs = Some(len);
            // The first moment at which hints for outputs that do not exist
            // can be told from hints for later ones. Before the check of an
            // empty vector: a hint for an output of an oracle without
            // outputs is an error.
            check_hinted_outputs(last_hinted_output, len)?;
            len
        }
    };
    if len != expected {
        return Err(Error::OutputCount {
            expected,
            found: len,
        });
    }
    if expected == 0 {
        return Err(Error::NoOutputs);
    }
    Ok(())
}
/// The row of a point at which the oracle had no value for any output. It is
/// not a row of [`NO_VALUE`], since such an answer may come before the
/// number of outputs is known.
const UNUSABLE_POINT: usize = usize::MAX;

/// The oracle of [`Reconstructor::reconstruct_multiple`]: one value vector per
/// call, with session errors already mapped to [`Error`], behind the store of
/// the current prime (see the module documentation).
pub(super) struct MultipleOracle<F> {
    oracle: F,
    /// Answers the points that it has samples of in place of the oracle.
    replay: Option<Arc<Replay>>,
    /// The largest output named by an output hint of the session (see
    /// `Settings::last_hinted_output`), which the first value vector must
    /// include.
    last_hinted_output: Option<usize>,
    /// The length of the first value vector.
    outputs: Option<usize>,
    /// The prime of the stored values.
    prime: u64,
    /// The oracle has declared `prime` unusable.
    unusable: bool,
    /// The row of each stored point, an index into `values`, or
    /// [`UNUSABLE_POINT`].
    rows: HashMap<Vec<Element>, usize>,
    /// The stored values: for each point, a row with one value per output.
    /// Each row is an allocation of its own. One contiguous vector would grow
    /// by doubling and hold the old and the new buffer while it is copied, up
    /// to three times the values; with thousands of outputs that is most of
    /// the memory of the call.
    values: Vec<Box<[u64]>>,
    /// Checked before each call.
    deadline: Deadline,
    log: OracleLog,
}

impl<F> MultipleOracle<F> {
    /// The store in front of `oracle`, for a session with `replay` whose
    /// output hints name outputs up to `last_hinted_output` and that ends at
    /// `deadline`.
    pub(super) fn new(
        oracle: F,
        replay: Option<Arc<Replay>>,
        last_hinted_output: Option<usize>,
        deadline: Deadline,
    ) -> Self {
        Self {
            oracle,
            replay,
            deadline,
            last_hinted_output,
            outputs: None,
            prime: 0,
            unusable: false,
            rows: HashMap::new(),
            values: Vec::new(),
            log: OracleLog::default(),
        }
    }

    /// The stored value of `output` in `row`.
    fn read(&self, row: usize, output: usize) -> Option<Element> {
        if row == UNUSABLE_POINT {
            return None;
        }
        decode_value(self.values[row][output])
    }

    /// Release the store, which holds the values of a finished prime.
    fn clear(&mut self) {
        self.unusable = false;
        self.rows = HashMap::new();
        self.values = Vec::new();
    }
}

impl<F> Values for MultipleOracle<F>
where
    F: FnMut(&Zp64, &[Element]) -> Result<OracleValue<ValueVector>>,
{
    fn outputs(&self) -> Option<usize> {
        self.outputs
    }

    fn cached_output(&self, point: &[Element], output: usize) -> Option<Element> {
        let row = self.values.get(*self.rows.get(point)?)?;
        decode_value(*row.get(output)?)
    }

    fn value(
        &mut self,
        output: usize,
        field: &Zp64,
        point: &[Element],
        ahead: &mut Vec<Announced>,
    ) -> Result<Option<Element>> {
        debug_assert!(
            ahead.is_empty(),
            "the serial oracle evaluates nothing ahead"
        );
        let prime = field.get_prime();
        if prime != self.prime {
            self.clear();
            self.prime = prime;
        }
        // Every output that asks for a value at an unusable prime learns that
        // it is unusable, as it would from an oracle call of its own; the
        // driver then discards the work of those outputs at this prime only.
        if self.unusable {
            self.log.store_hits += 1;
            return Err(Error::UnusablePrime);
        }
        if let Some(&row) = self.rows.get(point) {
            self.log.store_hits += 1;
            return Ok(self.read(row, output));
        }
        let answer = match replayed(&self.replay, &mut self.log, field, point) {
            Some(answer) => answer,
            None => {
                self.deadline.check()?;
                self.log.call(prime);
                match (self.oracle)(field, point)? {
                    OracleValue::Value(values) => Answer::row(&values),
                    OracleValue::Unusable => Answer::NoValue,
                    OracleValue::UnusablePrime => Answer::UnusablePrime,
                }
            }
        };
        let values = match answer {
            Answer::Row(values) => values,
            Answer::NoValue => {
                self.rows.insert(point.to_vec(), UNUSABLE_POINT);
                return Ok(None);
            }
            Answer::UnusablePrime => {
                self.unusable = true;
                return Err(Error::UnusablePrime);
            }
            Answer::Value(_) | Answer::Failed(_) => {
                unreachable!("the oracle of several outputs answers with value vectors")
            }
        };
        check_row(&mut self.outputs, self.last_hinted_output, values.len())?;
        let row = self.values.len();
        let value = decode_value(values[output]);
        self.values.push(values);
        self.rows.insert(point.to_vec(), row);
        Ok(value)
    }

    fn log(&self) -> OracleLog {
        self.log.clone()
    }

    fn end_prime(&mut self) -> Result<()> {
        self.clear();
        Ok(())
    }
}

/// Fail with [`Error::HintedOutput`] when a session of `outputs` outputs has
/// an output hint for `last_hinted_output` (see `Settings::last_hinted_output`),
/// an output that it does not have.
pub(super) fn check_hinted_outputs(
    last_hinted_output: Option<usize>,
    outputs: usize,
) -> Result<()> {
    match last_hinted_output {
        Some(output) if output >= outputs => Err(Error::HintedOutput { output, outputs }),
        _ => Ok(()),
    }
}

/// One session, as handed to the code of the output type `T` (see
/// [`ReconstructionOutput`]): the variables, the settings of the call, the
/// oracle and the callback of [`Reconstructor::on_progress`], if any (see
/// `progress.rs`).
pub struct Session<'a, T> {
    pub(super) variables: Arc<Vec<PolyVariable>>,
    pub(super) settings: &'a Settings,
    pub(super) values: &'a mut dyn Values,
    pub(super) progress: Option<&'a Mutex<super::progress::Callback<T>>>,
}

/// The end of a session: the result of every output, or the error that ended
/// the whole session, and the work of every output.
pub struct Outcome<T> {
    /// One result per output, in the order of the oracle's value vectors, or
    /// an error that ends the session (see `Error::ends_session`), invalid
    /// settings, or [`Error::NoOutputs`].
    pub(super) results: Result<Vec<Result<T>>>,
    /// The work of each output; `probes` counts the points it consumed, read
    /// from the store or not. Also filled in when the session failed, for the
    /// outputs that had started.
    pub(super) stats: Vec<ReconstructionStats>,
    /// The primes at which the oracle answered [`OracleValue::UnusablePrime`].
    pub(super) unusable_primes: usize,
}

impl<T> Outcome<T> {
    /// A session that failed before any output started.
    pub(super) fn failed(error: Error) -> Self {
        Self {
            results: Err(error),
            stats: Vec::new(),
            unusable_primes: 0,
        }
    }

    /// The outcome of a session that ended with `session`, and of its
    /// outputs, each with its result (`None` if the session ended before the
    /// output did) and its work. `outputs` is the number of outputs, if the
    /// oracle has told it.
    ///
    /// When the oracle never returned a value vector, the number of outputs
    /// is unknown. Then the first output, the only one that ran, cannot have
    /// succeeded, and its error ends the session: it is an error of the call,
    /// such as `NoValues`, not of one output.
    pub(super) fn collect(
        session: Result<()>,
        outputs: impl IntoIterator<Item = (Option<Result<T>>, ReconstructionStats)>,
        outputs_known: Option<usize>,
        unusable_primes: usize,
    ) -> Self {
        let (results, stats): (Vec<_>, Vec<_>) = outputs.into_iter().unzip();
        let results = session.and_then(|()| {
            let mut results = results.into_iter().map(|result| {
                result.expect("the session ends only when every output has finished")
            });
            if outputs_known.is_none() {
                return Err(match results.next() {
                    Some(Err(error)) => error,
                    _ => Error::NoValues,
                });
            }
            Ok(results.collect())
        });
        Self {
            results,
            stats,
            unusable_primes,
        }
    }

    /// Convert every successful result with `convert`, which also gets the
    /// index of the output. A conversion that fails with an error that ends
    /// the session, such as the time limit, ends it; any other failure is
    /// the result of that output.
    pub(super) fn map_indexed<U>(
        self,
        mut convert: impl FnMut(usize, T) -> Result<U>,
    ) -> Outcome<U> {
        let results = self.results.and_then(|results| {
            results
                .into_iter()
                .enumerate()
                .map(
                    |(index, result)| match result.and_then(|value| convert(index, value)) {
                        Err(error) if error.ends_session() => Err(error),
                        result => Ok(result),
                    },
                )
                .collect()
        });
        Outcome {
            results,
            stats: self.stats,
            unusable_primes: self.unusable_primes,
        }
    }
}
