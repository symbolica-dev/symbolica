//! Rational numbers from their values modulo primes: the reconstruction of
//! a [`Rational`] output (see the module section
//! [Rational numbers](crate::poly::reconstruction#rational-numbers)).
//!
//! A number has no variables, so there is nothing to interpolate: the value
//! modulo a prime is the image. The round driver of `lifting.rs` does not fit
//! it. Its image phase verifies each image at fresh points, of which a number
//! has one per prime, and its checks use a separate prime per round, which a
//! number would spend a call on and throw away when the candidate is wrong.
//! So a number has a driver of its own over the same session:
//!
//! - The primes are one sequence `s_1, s_2, ...`: the consecutive primes
//!   above [`IMAGE_PRIME_START`] (and below [`VERIFICATION_PRIME_START`]),
//!   without those that divide the denominator of a coordinate of the
//!   sample point, which are skipped without an oracle call. The sequence
//!   is the same for every call; the seed plays no part.
//! - Each output reads its value at `s_1, s_2, ...` in turn, one prime per
//!   phase (see `run_phase`), until it has a result. A value checks the
//!   waiting candidate, if any: accept it after `verification_primes` agreements.
//!   Otherwise the value is combined with the earlier ones by Chinese
//!   remaindering, and maximal quotient rational reconstruction gives the
//!   next candidate. With no skipped primes or spurious agreements, a
//!   number that needs `k` images costs `k + verification_primes` calls.
//! - `None` (no value at this prime) leaves a waiting candidate undecided;
//!   after [`MAX_CONSECUTIVE_FAILED_IMAGES`] in a row the output fails with
//!   `PrimeLimit`. An unusable prime counts as for a function, up to
//!   [`MAX_CONSECUTIVE_UNUSABLE_PRIMES`] in a row.
//! - `max_primes` bounds the length of the sequence that is read, and so the
//!   primes at which the oracle is called; `max_probes` bounds the primes
//!   that each output reads.
//!
//! The result of an output and its statistics depend only on its own values
//! at the primes that it read, so they are those of the number alone.
//!
//! Before it reads a prime, the driver hands the primes that it will or may
//! read next to the session ([`Values::evaluate_ahead`]), which evaluates
//! them on several threads when [`Reconstructor::cores`] is above one (see
//! `prime_window.rs`); every other session ignores them. With `W` cores, the
//! default [`Lookahead::Certain`] hands over the primes in windows of `W`:
//! at a window start `s_{mW+1}`, the primes up to `s_{mW+W}`.
//! [`Lookahead::Speculative`] keeps a rolling window: before it reads `s_j`,
//! the primes up to `s_{j+W-1}`. [`Lookahead::None`] hands over nothing. The
//! windows end at `max_primes` and at `max_probes`. Which primes are handed
//! over depends only on the values read, so the calls are the same whatever
//! the timing.
use super::super::driver::{PhaseOutput, add_announced_outputs, run_phase};
use super::super::progress::{self, Report, Reporter};
use super::super::session::Session;
use super::functions::MAX_CONSECUTIVE_FAILED_IMAGES;
use super::*;
use crate::domains::{Field, finite_field::ToFiniteField, integer::Integer, rational::Rational};
use std::collections::VecDeque;

/// Reconstruct the numbers of `session`. The settings have not been
/// validated. With the callback of [`Reconstructor::on_progress`], the
/// outputs are reported after each prime, and at the end, without a prime,
/// if outputs finished after the last one; when the callback stops the
/// call, every output that has not finished ends with
/// [`Error::Interrupted`], and nothing more is reported.
pub(in super::super) fn reconstruct(session: Session<'_, Rational>) -> Outcome<Rational> {
    let Session {
        variables,
        settings,
        values,
        progress,
    } = session;
    let mut reporter = progress
        .map(|callback| Reporter::new(callback, |_, number| Ok(number), settings.replay.clone()));
    let mut report = |prime, outputs: &[Number], values: &dyn Values, unusable| {
        let states = outputs
            .iter()
            .enumerate()
            .map(|(index, output)| (index, output.result.as_ref(), &output.stats));
        let mut report = reporter.as_mut().map(|r| r as &mut dyn Report<Rational>);
        progress::report(&mut report, prime, states, true, values, unusable)
    };
    debug_assert!(variables.is_empty(), "a number has no variables");
    if let Err(error) = settings.validate_number() {
        return Outcome::failed(error);
    }
    let mut primes = Primes::new(settings.sample_point.as_deref());
    // How many primes may be evaluated at once.
    let width = if settings.lookahead == Lookahead::None {
        1
    } else {
        settings.cores.max(1)
    };
    let limit = settings.max_primes.unwrap_or(usize::MAX);
    // Every running output has read every prime so far (an output created
    // later starts from the history of output 0), so its probes equal `read`
    // and `max_probes` ends every output at the same prime: the primes handed
    // over stop there as well, so that the oracle is called at most
    // `max_probes` times.
    let window_limit = limit.min(settings.max_probes.unwrap_or(usize::MAX));
    let mut outputs = vec![Number::new(settings)];
    let mut history = outputs[0].clone();
    // The primes at which an output met `UnusablePrime`.
    let mut unusable = 0;
    // The primes read so far.
    let mut read = 0;
    // The callback stopped the call.
    let mut stopped = false;
    let session = loop {
        if !outputs.iter().any(Number::is_running) {
            break Ok(());
        }
        if let Err(error) = settings.deadline.check() {
            break Err(error);
        }
        // Until the oracle has told the number of outputs, the first one has
        // done what every output would have done.
        if values.outputs().is_none() {
            history = outputs[0].clone();
        }
        let create = |_| history.clone();
        if read >= limit {
            finish(&mut outputs, values, &create, Error::PrimeLimit);
            break Ok(());
        }
        if width > 1 {
            let end = match settings.lookahead {
                Lookahead::Certain if read % width == 0 => read + width,
                Lookahead::Speculative => read + width,
                _ => read + 1,
            };
            let ahead = primes.hand_over(end.min(window_limit).saturating_sub(read));
            if !ahead.is_empty() {
                values.evaluate_ahead(ahead);
            }
        }
        let Some((field, point)) = primes.next() else {
            // The sequence below the verification primes is exhausted, which
            // never happens in practice.
            finish(&mut outputs, values, &create, Error::PrimeLimit);
            break Ok(());
        };
        read += 1;
        let steps = run_phase(
            &mut outputs,
            values,
            &create,
            |index, output, values| output.step(index, &field, &point, values, settings),
            None,
        );
        match steps {
            Ok(steps) => unusable += usize::from(steps.contains(&Some(true))),
            Err(error) => break Err(error),
        }
        settings.leave_prime(field.get_prime());
        match report(Some(field.get_prime()), &outputs, values, unusable) {
            Ok(()) => {}
            Err(Error::Interrupted) => {
                finish(&mut outputs, values, &create, Error::Interrupted);
                stopped = true;
                break Ok(());
            }
            Err(error) => break Err(error),
        }
    };
    // The outputs that finished without a prime, at a limit; there is
    // nothing left to stop. After a stop, as over Q, there is no report: the
    // outputs that it ended are not results that the callback should see.
    let session = session.and_then(|()| {
        if stopped {
            return Ok(());
        }
        match report(None, &outputs, values, unusable) {
            Ok(()) | Err(Error::Interrupted) => Ok(()),
            Err(error) => Err(error),
        }
    });
    Outcome::collect(
        session,
        outputs.into_iter().map(Number::into_parts),
        values.outputs(),
        unusable,
    )
}

/// End every unfinished output with `error`, including the outputs that the
/// oracle has announced but that have not been created yet.
fn finish(
    outputs: &mut Vec<Number>,
    values: &dyn Values,
    new_output: &dyn Fn(usize) -> Number,
    error: Error,
) {
    add_announced_outputs(outputs, values, new_output);
    for output in outputs {
        output.finish(error.clone());
    }
}

/// The prime sequence of a session of numbers, with the point of each prime:
/// the sample point modulo the prime, or no coordinates.
struct Primes<'a> {
    source: Box<dyn Iterator<Item = u64>>,
    sample_point: &'a [Rational],
    /// The primes taken from `source` and not read yet, with their points.
    upcoming: VecDeque<(Zp64, Box<[Element]>)>,
    /// How many of `upcoming`, from the front, were handed over.
    handed_over: usize,
}

impl<'a> Primes<'a> {
    fn new(sample_point: Option<&'a [Rational]>) -> Self {
        Self {
            source: Box::new(
                PrimeIteratorU64::new(IMAGE_PRIME_START)
                    .take_while(|&prime| prime < VERIFICATION_PRIME_START),
            ),
            sample_point: sample_point.unwrap_or_default(),
            upcoming: VecDeque::new(),
            handed_over: 0,
        }
    }

    /// The next prime of the sequence after those in `upcoming`, with its
    /// point, or `None` when the sequence is exhausted.
    fn generate(&mut self) -> Option<(Zp64, Box<[Element]>)> {
        'primes: for prime in self.source.by_ref() {
            let field = Zp64::new(prime);
            let mut point = Vec::with_capacity(self.sample_point.len());
            for coordinate in self.sample_point {
                let denominator = coordinate.denominator_ref().to_finite_field(&field);
                if field.is_zero(&denominator) {
                    continue 'primes;
                }
                let numerator = coordinate.numerator_ref().to_finite_field(&field);
                point.push(field.div(&numerator, &denominator));
            }
            return Some((field, point.into()));
        }
        None
    }

    /// Hand over the next `count` primes, those not handed over yet: they
    /// are returned in order, as far as the sequence goes.
    fn hand_over(&mut self, count: usize) -> &[(Zp64, Box<[Element]>)] {
        while self.upcoming.len() < count {
            match self.generate() {
                Some(prime) => self.upcoming.push_back(prime),
                None => break,
            }
        }
        let start = self.handed_over.min(self.upcoming.len());
        self.handed_over = self.handed_over.max(self.upcoming.len().min(count));
        &self.upcoming.make_contiguous()[start..self.handed_over]
    }

    /// The next prime to read, with its point.
    fn next(&mut self) -> Option<(Zp64, Box<[Element]>)> {
        let next = self.upcoming.pop_front().or_else(|| self.generate())?;
        self.handed_over = self.handed_over.saturating_sub(1);
        Some(next)
    }
}

/// The reconstruction of one number between primes.
#[derive(Clone)]
struct Number {
    max_probes: Option<usize>,
    /// The values so far, combined by Chinese remaindering, modulo `modulus`;
    /// a modulus of one before the first value.
    residue: Integer,
    modulus: Integer,
    /// The candidate that the next value checks.
    candidate: Option<Rational>,
    // With recovery, also retain provisional agreements. If a later check
    // refutes the candidate, those values can themselves be corrupt.
    crt_primes: Vec<u64>,
    inconsistent: Vec<u64>,
    verification_primes: usize,
    agreements: usize,
    consecutive_unusable: usize,
    consecutive_poles: usize,
    result: Option<Result<Rational>>,
    stats: ReconstructionStats,
}

impl Number {
    fn new(settings: &Settings) -> Self {
        Self {
            max_probes: settings.max_probes,
            verification_primes: settings.verification_primes,
            agreements: 0,
            residue: Integer::zero(),
            modulus: Integer::one(),
            candidate: None,
            crt_primes: Vec::new(),
            inconsistent: Vec::new(),
            consecutive_unusable: 0,
            consecutive_poles: 0,
            result: None,
            stats: ReconstructionStats::default(),
        }
    }

    fn is_running(&self) -> bool {
        self.result.is_none()
    }

    fn finish(&mut self, error: Error) {
        if self.result.is_none() {
            self.result = Some(Err(error));
        }
    }

    /// The result, or `None` when the session ended before this output, and
    /// the work of this output.
    fn into_parts(self) -> (Option<Result<Rational>>, ReconstructionStats) {
        (self.result, self.stats)
    }

    /// Read the value of output `index` at the prime of `field` and `point`
    /// from `values`, if the output is still running: `Some(true)` when the
    /// prime is unusable, `Some(false)` when it read a value or none, and
    /// `None` when it read nothing. Fails only with an error that ends the
    /// session.
    fn step(
        &mut self,
        index: usize,
        field: &Zp64,
        point: &[Element],
        values: &mut dyn Values,
        settings: &Settings,
    ) -> Result<Option<bool>> {
        if !self.is_running() {
            return Ok(None);
        }
        if self.max_probes.is_some_and(|max| self.stats.probes >= max) {
            self.finish(Error::ProbeLimit);
            return Ok(None);
        }
        let value = values.value(index, field, point, &mut Vec::new());
        // As in `Context::probe_raw`: the time limit or a stop leaves the
        // prime unread; any other answer, errors included, reads it.
        if !matches!(
            value,
            Err(Error::TimeLimit | Error::Cancelled | Error::Stopped)
        ) {
            let probes = self.stats.probes;
            self.stats.probes += 1;
            self.stats.note_prime(field.get_prime(), probes);
        }
        match value {
            Ok(value) => {
                self.read(field, value, settings)?;
                Ok(Some(false))
            }
            Err(Error::UnusablePrime) => {
                self.stats.unusable_primes += 1;
                self.consecutive_unusable += 1;
                if self.consecutive_unusable >= MAX_CONSECUTIVE_UNUSABLE_PRIMES {
                    self.finish(Error::PrimeLimit);
                }
                Ok(Some(true))
            }
            Err(error) => Err(error),
        }
    }

    /// Use the value at the prime of `field`, `None` where the number has
    /// none (see the module documentation).
    fn read(&mut self, field: &Zp64, value: Option<Element>, settings: &Settings) -> Result<()> {
        self.consecutive_unusable = 0;
        let Some(value) = value else {
            self.stats.poles += 1;
            self.consecutive_poles += 1;
            if self.consecutive_poles >= MAX_CONSECUTIVE_FAILED_IMAGES {
                self.finish(Error::PrimeLimit);
            }
            return Ok(());
        };
        self.consecutive_poles = 0;
        if let Some(candidate) = self.candidate.take() {
            let denominator = candidate.denominator_ref().to_finite_field(field);
            if !field.is_zero(&denominator) {
                let numerator = candidate.numerator_ref().to_finite_field(field);
                if field.div(&numerator, &denominator) == value {
                    self.agreements += 1;
                    if self.agreements == self.verification_primes {
                        self.result = Some(
                            recovery::verified(
                                std::mem::take(&mut self.inconsistent),
                                settings.max_bad_primes,
                                &mut self.stats,
                            )
                            .map(|()| candidate),
                        );
                    } else {
                        if settings.max_bad_primes > 0 {
                            self.combine(field, value, true);
                        }
                        self.candidate = Some(candidate);
                    }
                    return Ok(());
                }
            }
        }
        self.agreements = 0;
        self.inconsistent.clear();
        // Refuted, or no candidate: the value is the next image.
        self.stats.successful_images += 1;
        self.combine(field, value, settings.max_bad_primes > 0);
        self.candidate =
            Rational::maximal_quotient_reconstruction(&self.residue, &self.modulus, None).ok();
        if settings.max_bad_primes > 0
            && self.candidate.is_none()
            && let Some(mut recovered) = recovery::recover(
                std::slice::from_ref(&self.residue),
                &self.modulus,
                &self.crt_primes,
                &settings.deadline,
            )?
        {
            self.candidate = recovered.coefficients.pop();
            self.inconsistent = recovered.inconsistent;
        }
        Ok(())
    }

    fn combine(&mut self, field: &Zp64, value: Element, retain_prime: bool) {
        let prime = Integer::from(field.get_prime());
        let residue = Integer::from(field.from_element(&value));
        if self.modulus.is_one() {
            self.residue = residue;
        } else {
            self.residue = Integer::chinese_remainder(
                residue,
                std::mem::replace(&mut self.residue, Integer::zero()),
                prime.clone(),
                self.modulus.clone(),
            );
        }
        self.modulus *= &prime;
        if retain_prime {
            self.crt_primes.push(field.get_prime());
        }
    }
}

impl PhaseOutput for Number {
    type Mark = Number;

    fn mark(&self) -> Number {
        self.clone()
    }

    fn restore(&mut self, mark: Number) {
        *self = mark;
    }
}
