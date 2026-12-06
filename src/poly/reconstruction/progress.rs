//! The reports of a call to the callback of [`Reconstructor::on_progress`].
//!
//! The drivers of a session report at their boundaries, on the calling
//! thread, through [`Report`]: the round over a prime field after each
//! output that ran in turn, and once the round has ended for the outputs
//! that ran on lanes (see `driver::field_round`); the lifting to Q after
//! each phase (see `lifting.rs`); the numbers after each prime (see
//! `lifting/number.rs`); and each of them once more at the end for outputs
//! that finished without a phase, such as at `max_primes`. The drivers work
//! with the results of the kernel, which the output type converts to its own
//! type only at the end (see `output.rs`). So [`Reporter`] converts the
//! result of each output when it reports it, with the conversion of the
//! output type, and keeps it: the output type then takes the kept result
//! instead of converting it again.
//!
//! A report changes nothing that the reconstruction does: it reads the
//! outputs, the log of the oracle calls, the number of outputs and the
//! samples of the replay that the call has left unused at the primes that it
//! has left (see `replay.rs`), and converts copies of the results. When the
//! callback stops the call, the report fails with [`Error::Interrupted`],
//! and the driver ends every output that has not finished with it (see
//! [`Reconstructor::on_progress`]). Every later report fails the same way
//! without calling the callback, so that the callback is never called after
//! it stopped the call, whatever the driver does next.
use super::replay::Replay;
use super::session::Values;
use super::*;

/// The callback of [`Reconstructor::on_progress`] for outputs of type `T`.
pub(super) type Callback<T> = dyn FnMut(&Progress<'_, T>) -> ControlFlow<()> + Send;

/// An output at a boundary of a session, as a driver reports it: its index,
/// its result if it has finished, and its work so far.
pub(super) type OutputState<'a, R> = (usize, Option<&'a Result<R>>, &'a ReconstructionStats);

/// The reports of a session whose outputs have results of type `R`.
pub(super) trait Report<R> {
    /// Report a boundary of the session: the end of the phase at `prime`, or
    /// of outputs, with `prime` the prime at which they finished or `None`
    /// when they finished without a phase. `outputs` lists the outputs
    /// in the order of their index: every output if `complete` is set, and
    /// otherwise those that ran since the previous report, while every other
    /// output has finished and been reported before or has not started.
    /// `values` tells the number of outputs and the oracle calls so far, and
    /// `unusable` counts the primes that the oracle declared unusable.
    ///
    /// The callback is called when outputs have finished since the previous
    /// report or a phase has ended (`prime` is set). Fails with
    /// [`Error::Interrupted`] when the callback returns
    /// [`ControlFlow::Break`], and so, without calling it, does every report
    /// after that; and with an error that ends the session when
    /// the conversion of a result meets one, such as the time limit.
    fn report(
        &mut self,
        prime: Option<u64>,
        outputs: &mut dyn Iterator<Item = OutputState<'_, R>>,
        complete: bool,
        values: &dyn Values,
        unusable: usize,
    ) -> Result<()>;
}

/// Report `outputs` to `report`, if the session has one (see
/// [`Report::report`]).
pub(super) fn report<'a, R: 'a>(
    report: &mut Option<&mut dyn Report<R>>,
    prime: Option<u64>,
    outputs: impl Iterator<Item = OutputState<'a, R>>,
    complete: bool,
    values: &dyn Values,
    unusable: usize,
) -> Result<()> {
    match report {
        Some(report) => report.report(prime, &mut { outputs }, complete, values, unusable),
        None => Ok(()),
    }
}

/// The reports of a session to `callback`, with `convert` the conversion of
/// the result of an output, by its index, to the output type `T`.
pub(super) struct Reporter<'a, T, C> {
    callback: &'a Mutex<Callback<T>>,
    convert: C,
    /// The replay of the call, if any, for `unused_replay_samples`.
    replay: Option<Arc<Replay>>,
    /// The callback has stopped the call.
    stopped: bool,
    /// The converted result of each output that has been reported, by index.
    results: Vec<Option<Result<T>>>,
    /// The outputs that the current report lists as finished.
    finished: Vec<usize>,
    /// The number of outputs reported.
    done: usize,
    /// The work of the outputs reported, summed in the order of the
    /// reports.
    done_stats: ReconstructionStats,
}

impl<'a, T, C> Reporter<'a, T, C> {
    /// The reports to `callback`, with the conversion `convert`, of a call
    /// with `replay`.
    pub(super) fn new(
        callback: &'a Mutex<Callback<T>>,
        convert: C,
        replay: Option<Arc<Replay>>,
    ) -> Self {
        Self {
            callback,
            convert,
            replay,
            stopped: false,
            results: Vec::new(),
            finished: Vec::new(),
            done: 0,
            done_stats: ReconstructionStats::default(),
        }
    }

    /// The converted result of output `index`, if it has been reported.
    pub(super) fn take(&mut self, index: usize) -> Option<Result<T>> {
        self.results.get_mut(index)?.take()
    }

    /// Whether output `index` has been reported.
    fn reported(&self, index: usize) -> bool {
        self.results.get(index).is_some_and(Option::is_some)
    }
}

impl<R, T, C> Report<R> for Reporter<'_, T, C>
where
    R: Clone,
    C: Fn(usize, R) -> Result<T>,
{
    fn report(
        &mut self,
        prime: Option<u64>,
        outputs: &mut dyn Iterator<Item = OutputState<'_, R>>,
        complete: bool,
        values: &dyn Values,
        unusable: usize,
    ) -> Result<()> {
        if self.stopped {
            return Err(Error::Interrupted);
        }
        self.finished.clear();
        let mut stats = if complete {
            ReconstructionStats::default()
        } else {
            self.done_stats.clone()
        };
        for (index, result, output_stats) in outputs {
            if self.reported(index) {
                if complete {
                    stats.add_output(output_stats);
                }
                continue;
            }
            stats.add_output(output_stats);
            let Some(result) = result else {
                continue;
            };
            let converted = match result {
                Ok(result) => match (self.convert)(index, result.clone()) {
                    Err(error) if error.ends_session() => return Err(error),
                    converted => converted,
                },
                Err(error) => Err(error.clone()),
            };
            if self.results.len() <= index {
                self.results.resize_with(index + 1, || None);
            }
            self.results[index] = Some(converted);
            self.done += 1;
            self.done_stats.add_output(output_stats);
            self.finished.push(index);
        }
        if prime.is_none() && self.finished.is_empty() {
            return Ok(());
        }
        stats.add_session(&values.log(), unusable);
        stats.unused_replay_samples = self.replay.as_ref().map_or(0, |r| r.closed_unused());
        let progress = Progress {
            stats: &stats,
            prime,
            finished: &self.finished,
            results: &self.results,
            done: self.done,
            outputs: values.outputs(),
        };
        // A callback that panicked before has left its state as it was then.
        let flow = (self.callback.lock().unwrap_or_else(PoisonError::into_inner))(&progress);
        match flow {
            ControlFlow::Continue(()) => Ok(()),
            ControlFlow::Break(()) => {
                self.stopped = true;
                Err(Error::Interrupted)
            }
        }
    }
}
