//! How one reconstruction runs: validation of the settings and their
//! adjustment to the output type, the single round of a call over a prime
//! field, and the attempt loop in one prime field with degree-bound widening
//! and termination.
use super::context::{Context, Handover};
use super::hints::Hints;
use super::keys::{Key, Role};
use super::progress::{self, Report};
use super::session::{OracleLog, OutputValues, Values};
use super::*;
use crate::domains::{
    finite_field::FiniteFieldCore, rational_polynomial::FromNumeratorAndDenominator,
};

/// Failed attempts with independent random anchors at one degree bound before
/// the bound is doubled. More than one attempt keeps a single unlucky anchor
/// from widening the bound (tuned empirically). An interpolation that exceeds
/// the bound widens it at once (see [`Context::search`]).
const ATTEMPTS_PER_DEGREE_BOUND: usize = 4;
/// The largest degree bound: sums of two exponents must still fit in `u16`.
pub(super) const MAX_DEGREE_BOUND: u16 = u16::MAX / 2;
/// The largest accepted number of verification points.
const MAX_VERIFICATION_POINTS: usize = 1 << 16;
/// A degree bound `degree` needs a prime of at least
/// `FIELD_ELEMENTS_PER_SAMPLE * (degree + verification_points + 1)`. At the
/// largest bound the field then holds about as many elements as a Thiele
/// interpolation at that bound may draw (tuned empirically).
pub(super) const FIELD_ELEMENTS_PER_SAMPLE: u64 = 8;

impl Settings {
    /// The call has left `prime` for good, after its phase there: count the
    /// samples of the replay there that it did not use, as the progress
    /// callback sees them (see `replay.rs`).
    pub(super) fn leave_prime(&self, prime: u64) {
        if let Some(replay) = &self.replay {
            replay.close(prime);
        }
    }

    /// The degree bound of the first attempt: the initial bound within `max_degree`.
    pub(super) fn starting_degree_bound(&self) -> u16 {
        self.max_degree.map_or(self.initial_degree_bound, |cap| {
            cap.min(self.initial_degree_bound)
        })
    }

    /// Check everything that does not depend on the prime field.
    pub(super) fn validate(&self, variables: usize, over_q: bool) -> Result<()> {
        let invalid = |message: String| Err(Error::InvalidSettings(message));
        if variables == 0 {
            return invalid("at least one variable is required".into());
        }
        self.validate_ranges(over_q)?;
        if self.may_use_bma()
            && let Some(bounds) = &self.bma_degree_bounds
        {
            if bounds.len() != variables {
                return invalid(format!(
                    "bma_degree_bounds has {} entries for {variables} variables",
                    bounds.len()
                ));
            }
            if let Some(cap) = self.max_degree
                && bounds.iter().any(|&bound| bound > cap)
            {
                return invalid(format!("bma_degree_bounds exceed max_degree {cap}"));
            }
        }
        Ok(())
    }

    /// Check the settings of a call that reconstructs rational numbers (see
    /// `lifting/number.rs`). The settings that a number ignores are checked
    /// for their ranges all the same, so that a reconstructor is valid or
    /// not whatever it reconstructs; the denominator hints, which a number
    /// cannot use, are rejected.
    pub(super) fn validate_number(&self) -> Result<()> {
        if !self.denominator_hints.is_empty() || !self.output_denominator_hints.is_empty() {
            return Err(Error::InvalidSettings(
                "denominator hints need a rational function; a number has no variables".into(),
            ));
        }
        self.validate_ranges(true)
    }

    /// Check the ranges of the settings that do not depend on the variables.
    fn validate_ranges(&self, over_q: bool) -> Result<()> {
        let invalid = |message: String| Err(Error::InvalidSettings(message));
        if !(1..=MAX_VERIFICATION_POINTS).contains(&self.verification_points) {
            return invalid(format!(
                "verification_points must be between 1 and {MAX_VERIFICATION_POINTS}, not {}",
                self.verification_points
            ));
        }
        for (name, zero) in [
            ("verification_primes", self.verification_primes == 0),
            ("initial_degree_bound", self.initial_degree_bound == 0),
            ("max_degree", self.max_degree == Some(0)),
            ("max_probes", self.max_probes == Some(0)),
            ("max_attempts", self.max_attempts == Some(0)),
            ("cores", self.cores == 0),
        ] {
            if zero {
                return invalid(format!("{name} must be positive"));
            }
        }
        if over_q && self.max_primes.is_some_and(|primes| primes < 2) {
            return invalid("max_primes must be at least 2: one image and one check".into());
        }
        // The call has no deadline there (see `Deadline::start`).
        if cfg!(all(target_arch = "wasm32", target_os = "unknown")) && self.max_time.is_some() {
            return invalid(
                "max_time needs a clock, which wasm32-unknown-unknown does not have".into(),
            );
        }
        Ok(())
    }

    /// The largest output named by
    /// [`Reconstructor::output_denominator_hint`], if any: the session must
    /// have more outputs than this.
    pub(super) fn last_hinted_output(&self) -> Option<usize> {
        self.output_denominator_hints
            .last_key_value()
            .map(|(&output, _)| output)
    }

    /// Whether a BMA method may run: one was chosen, or `Automatic`
    /// reconstructs a polynomial or, with hints, probes for one.
    pub(super) fn may_use_bma(&self) -> bool {
        self.method.uses_bma()
            || ((self.polynomial || self.hinted) && self.method == ReconstructionMethod::Automatic)
    }

    /// The validated settings of one call, over Q when `field` is `None`.
    /// `hinted` is set when any output has hints, of
    /// [`Reconstructor::denominator_hint`] or
    /// [`Reconstructor::output_denominator_hint`]: it is a setting of the
    /// session, like the method, since it can change the image primes.
    ///
    /// With several outputs, a rational `Automatic` becomes
    /// [`MULTIPLE_OUTPUT_METHOD`]: it would choose a method per output from
    /// that output's slices, and outputs with different methods share few
    /// points. A polynomial `Automatic` stays, since its two methods draw
    /// their points from keyed streams in a box that is the same for every
    /// output.
    ///
    /// A rational output cannot use `PolynomialBma` unless the session has
    /// hints. For a `polynomial`
    /// output, `Automatic` chooses between `PolynomialBma` and
    /// `BalancedZippel` in every attempt (see `Context::attempt`). With
    /// `bma_degree_bounds` it becomes `PolynomialBma` with that box where the
    /// box fits (in `field`, or in a smooth image prime over Q), and
    /// `BalancedZippel` otherwise.
    ///
    /// The degree bound is capped at `exponent_cap`, the largest exponent of
    /// the output type, or for the total degree of Cuyt–Lee at that exponent
    /// times the number of variables.
    pub(super) fn for_output(
        &self,
        polynomial: bool,
        exponent_cap: Option<u16>,
        field: Option<&Zp64>,
        variables: usize,
    ) -> Result<Settings> {
        use ReconstructionMethod::*;
        let hinted =
            !self.denominator_hints.is_empty() || !self.output_denominator_hints.is_empty();
        let mut settings = Settings {
            polynomial,
            hinted,
            // Share the interpolation only within this call. A second
            // call can use the same seed and a different black box.
            denominator_groups: self
                .denominator_groups
                .iter()
                .map(|g| Arc::new(g.restart()))
                .collect(),
            output_factors: (self.output_factors.is_some()
                && self.multiple
                && self.cores == 1
                && variables == 1
                && !polynomial
                && !hinted
                && matches!(
                    self.method,
                    Automatic | BalancedZippel | BalancedZippelSeparated
                ))
            .then(Default::default),
            ..self.clone()
        };
        if settings.multiple && !polynomial && settings.method == Automatic {
            settings.method = MULTIPLE_OUTPUT_METHOD;
        }
        if polynomial && hinted {
            return Err(Error::InvalidSettings(
                "denominator hints need a rational output; a polynomial has no denominator".into(),
            ));
        }
        if !polynomial && settings.method == PolynomialBma && !hinted {
            return Err(Error::InvalidSettings(
                "PolynomialBma reconstructs polynomials only; use a MultivariatePolynomial \
                 output, or denominator hints that contain the whole denominator"
                    .into(),
            ));
        }
        settings.validate(variables, field.is_none())?;
        if let Some(cap) = exponent_cap {
            if settings.may_use_bma()
                && let Some(bounds) = &settings.bma_degree_bounds
                && bounds.iter().any(|&bound| bound > cap)
            {
                return Err(Error::InvalidSettings(format!(
                    "bma_degree_bounds exceed {cap}, the largest exponent of the output type"
                )));
            }
            let cap = if matches!(settings.method, CuytLee | CuytLeePruned) {
                u16::try_from(usize::from(cap).saturating_mul(variables))
                    .map_or(MAX_DEGREE_BOUND, |cap| cap.min(MAX_DEGREE_BOUND))
            } else {
                cap
            };
            settings.max_degree = Some(settings.max_degree.map_or(cap, |max| max.min(cap)));
        }
        if polynomial && settings.method == Automatic && settings.bma_degree_bounds.is_some() {
            let bma = Settings {
                method: PolynomialBma,
                ..settings.clone()
            };
            let fits = match field {
                Some(field) => bma::validate(field, variables, &bma).is_ok(),
                None => bma::image_primes(variables, &bma).is_ok(),
            };
            settings.method = if fits { PolynomialBma } else { BalancedZippel };
        }
        Ok(settings)
    }
}

impl Settings {
    /// The settings of one output in a call with these settings, which has
    /// hints or not (`has_hints`). They are the settings of the call, except
    /// for a rational output without hints in a `PolynomialBma` call whose
    /// other outputs have some: its function need not be a polynomial, so its
    /// BMA sequence takes turns with balanced Zippel, as for a polynomial
    /// `Automatic` (`bma_alternation`). Its BMA sequence has the points of
    /// the other outputs' sequences, so it shares them where its function is
    /// a polynomial with few terms; otherwise balanced Zippel reconstructs it
    /// after a turn or more of the BMA sequence, rather than the sequence
    /// sampling the whole Kronecker box.
    pub(super) fn for_hints(&self, has_hints: bool) -> Settings {
        Settings {
            bma_alternation: self.method == ReconstructionMethod::PolynomialBma
                && !self.polynomial
                && !has_hints,
            ..self.clone()
        }
    }
}

impl ReconstructionStats {
    /// Add the counters of the reconstruction of one prime image.
    pub(super) fn add_image(&mut self, image: &ReconstructionStats) {
        self.probes += image.probes;
        self.poles += image.poles;
        self.attempts += image.attempts;
        self.selection_probes += image.selection_probes;
        self.sparse_rows += image.sparse_rows;
        self.sparse_row_fallbacks += image.sparse_row_fallbacks;
        self.cache_hits += image.cache_hits;
        self.univariate_interpolations += image.univariate_interpolations;
        self.degree_interpolations += image.degree_interpolations;
        self.ben_or_tiwari_interpolations += image.ben_or_tiwari_interpolations;
        self.separation_fallbacks += image.separation_fallbacks;
        self.linear_solves += image.linear_solves;
        self.bma_sequences += image.bma_sequences;
    }

    /// Add the work of one output, `other`, and append its selected methods.
    /// The counters of the session (`primes`, `used_primes`,
    /// `unusable_primes`, `unused_probes`, `batches`, `replayed_probes` and
    /// `unused_replay_samples`) are left alone: the session sets them.
    pub(super) fn add_output(&mut self, other: &ReconstructionStats) {
        // Destructured so that a new counter cannot be forgotten here.
        let ReconstructionStats {
            selected_methods,
            probes: _,
            poles: _,
            attempts: _,
            primes: _,
            used_primes: _,
            unusable_primes: _,
            selection_probes: _,
            sparse_rows: _,
            sparse_row_fallbacks: _,
            cache_hits: _,
            univariate_interpolations: _,
            degree_interpolations: _,
            ben_or_tiwari_interpolations: _,
            separation_fallbacks: _,
            linear_solves: _,
            bma_sequences: _,
            successful_images,
            support_resets,
            support_reuses,
            support_fallbacks,
            factor_reductions,
            factor_hypotheses,
            denominator_fallbacks,
            candidate_refutations,
            inconsistent_primes,
            unused_probes: _,
            batches: _,
            replayed_probes: _,
            unused_replay_samples: _,
        } = other;
        // The counters ignored above, except those of the session, are those
        // of `add_image`.
        self.add_image(other);
        self.selected_methods.extend_from_slice(selected_methods);
        self.successful_images += successful_images;
        self.support_resets += support_resets;
        self.support_reuses += support_reuses;
        self.support_fallbacks += support_fallbacks;
        self.factor_reductions += factor_reductions;
        self.factor_hypotheses += factor_hypotheses;
        self.denominator_fallbacks += denominator_fallbacks;
        self.candidate_refutations += candidate_refutations;
        if !inconsistent_primes.is_empty() {
            self.inconsistent_primes
                .extend_from_slice(inconsistent_primes);
            self.inconsistent_primes.sort_unstable();
            self.inconsistent_primes.dedup();
        }
    }

    /// Set the counters of the session from `log`, the oracle calls of the
    /// session, and `unusable`, the primes that the oracle declared
    /// unusable, after the work of every output has been added.
    pub(super) fn add_session(&mut self, log: &OracleLog, unusable: usize) {
        self.probes = log.calls;
        self.cache_hits += log.store_hits;
        self.used_primes.clone_from(&log.used_primes);
        self.primes = self.used_primes.len();
        self.unusable_primes = unusable;
        self.unused_probes = log.unused;
        self.batches = log.batches;
        self.replayed_probes = log.replayed;
    }

    /// Record that this output used a point modulo `prime` if its probes grew
    /// from `probes_before`: the primes of one output are those at which it
    /// used a point.
    pub(super) fn note_prime(&mut self, prime: u64, probes_before: usize) {
        if self.probes > probes_before && self.used_primes.last() != Some(&prime) {
            self.used_primes.push(prime);
            self.primes = self.used_primes.len();
        }
    }
}

/// The largest degree bound allowed in a field with this prime: at least
/// `FIELD_ELEMENTS_PER_SAMPLE * (degree + verification_points + 1)` elements are
/// needed.
pub(super) fn field_degree_cap(prime: u64, verification_points: usize) -> u16 {
    let reserved = u64::try_from(verification_points)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    (prime / FIELD_ELEMENTS_PER_SAMPLE)
        .saturating_sub(reserved)
        .min(u64::from(MAX_DEGREE_BOUND)) as u16
}

/// The largest degree bound the adaptive search may reach in `field`. Fails
/// when the field is unusable with these settings.
pub(super) fn degree_ceiling(field: &Zp64, variables: usize, settings: &Settings) -> Result<u16> {
    let prime = field.get_prime();
    let cap = field_degree_cap(prime, settings.verification_points);
    if cap == 0 {
        return Err(Error::InvalidSettings(format!(
            "the prime {prime} is too small for {} verification points; use at least {}",
            settings.verification_points,
            u64::try_from(settings.verification_points)
                .unwrap_or(u64::MAX)
                .saturating_add(2)
                .saturating_mul(FIELD_ELEMENTS_PER_SAMPLE)
        )));
    }
    let mut ceiling = settings.max_degree.unwrap_or(MAX_DEGREE_BOUND).min(cap);
    if settings.method.uses_bma() {
        ceiling = ceiling.min(bma::validate(field, variables, settings)?);
    }
    Ok(ceiling)
}

/// Reconstruct in `field`. The field-independent
/// settings have been validated. `handover` holds the oracle values already
/// known in this field, which are read instead of calling the oracle again,
/// and the points announced earlier; the context leaves its own there (see
/// [`Handover`]). The work is added to `stats`, also on errors, and the
/// selected method on success.
pub(super) fn reconstruct_in_field(
    field: &Zp64,
    variables: Arc<Vec<PolyVariable>>,
    black_box: &mut dyn OutputOracle,
    settings: &Settings,
    handover: &mut Handover,
    stats: &mut ReconstructionStats,
) -> Result<Fraction> {
    let template = Polynomial::new(field, None, variables);
    let ceiling = degree_ceiling(field, template.nvars(), settings)?;
    let degree_bound = settings.starting_degree_bound().min(ceiling);
    let mut ctx = Context::new(field.clone(), template, black_box, settings, degree_bound);
    ctx.resume(handover);
    let result = ctx.search(ceiling);
    if let (Some(history), Ok(image)) = (&settings.output_factors, &result) {
        let prefix = ctx.cache.len().saturating_sub(settings.verification_points);
        history.lock().unwrap().record(&image.denominator, prefix);
    }
    ctx.handover(handover);
    stats.add_image(&ctx.stats);
    if result.is_ok() {
        stats.selected_methods.extend(ctx.selected_method);
    }
    result
}

/// One output of a call over a prime field. Such a call has a single round, at
/// the user's prime, in which every output reconstructs its function in turn
/// (see [`field_round`]); this is the shape of the rounds over Q without the
/// lifting.
pub(super) struct FieldOutput {
    settings: Settings,
    /// The hints of this output, by which its values are scaled.
    hints: Hints<Zp64>,
    /// The image, once the round has reached this output.
    result: Option<Result<Fraction>>,
    /// The work of this output.
    stats: ReconstructionStats,
}

impl FieldOutput {
    /// An output reconstructed with `settings`, which have been validated,
    /// whose values are scaled by `hints`.
    pub(super) fn new(settings: Settings, hints: Hints<Zp64>) -> Self {
        Self {
            settings,
            hints,
            result: None,
            stats: ReconstructionStats::default(),
        }
    }

    /// The image, or `None` when the session ended before this output, and
    /// the work of this output.
    pub(super) fn into_parts(self) -> (Option<Result<Fraction>>, ReconstructionStats) {
        (self.result, self.stats)
    }

    /// Reconstruct the image of output `index` in `field`, with its values
    /// from `values` scaled by its hints, and a cache of its own: its probes
    /// are the points it uses, whether another output requested them first
    /// or not. The output has a single context, so the points that it
    /// announces and does not use need not be carried anywhere (see
    /// [`Handover`]).
    fn reconstruct(
        &mut self,
        field: &Zp64,
        variables: &Arc<Vec<PolyVariable>>,
        index: usize,
        values: &mut dyn Values,
    ) -> Result<Fraction> {
        let hints = &self.hints;
        let mut black_box = Mapped::new(OutputValues::new(values, index), |f, point, value| {
            hints.scale_value(f, point, value)
        });
        let image = reconstruct_in_field(
            field,
            variables.clone(),
            &mut black_box,
            &self.settings,
            &mut Handover::default(),
            &mut self.stats,
        );
        self.stats.note_prime(field.get_prime(), 0);
        image
    }
}

impl PhaseOutput for FieldOutput {
    type Mark = ReconstructionStats;

    /// A field output takes part in the single round only, so its image is
    /// still to come.
    fn mark(&self) -> ReconstructionStats {
        debug_assert!(self.result.is_none(), "one round over a prime field");
        self.stats.clone()
    }

    fn restore(&mut self, stats: ReconstructionStats) {
        self.stats = stats;
        self.result = None;
    }
}

/// An output that a phase steps (see [`run_phase`]), which may run on a lane
/// of its own.
pub(super) trait PhaseOutput: Send {
    /// The part of the output that a phase changes.
    type Mark: Send;

    /// The part of the output that a phase changes, before the phase.
    fn mark(&self) -> Self::Mark;

    /// Undo the work of a phase that the output did on a lane, but would not
    /// have done had the outputs run in turn: a lower output ended the
    /// session first.
    fn restore(&mut self, mark: Self::Mark);
}

/// Create the outputs that the oracle has announced since the last call, each
/// with `new_output` and its index: the length of the first value vector is
/// the number of outputs (see [`Values::outputs`]). Points do not depend on
/// the number of outputs, so an output created during a phase does the same
/// work as if it had existed from the start.
pub(super) fn add_announced_outputs<O>(
    outputs: &mut Vec<O>,
    values: &dyn Values,
    new_output: &dyn Fn(usize) -> O,
) {
    if let Some(count) = values.outputs() {
        while outputs.len() < count {
            outputs.push(new_output(outputs.len()));
        }
    }
}

/// Run one phase at one prime: `step` gets the index of each output, the
/// output and the oracle, and returns the outcome of that output, `None`
/// when it takes no part in the phase, or an error that ends the session.
/// Outputs that the oracle announces during the phase are created with
/// `new_output` and take part in it. The values of the prime are forgotten
/// afterwards (see [`Values::end_prime`]); a phase that ended normally fails
/// when that fails, and one that an error stopped evaluates nothing more
/// (see [`Values::abandon_prime`]).
///
/// On one lane the outputs run in turn, and an error stops the phase: no
/// later output calls the oracle at that prime. After the step of each
/// output, `after_step`, if given, gets its index, the output and the
/// oracle, on the calling thread; an error that it returns stops the phase
/// as one of the step does. On several lanes (see [`Values::lanes`]) they
/// run as [`run_phase_on_lanes`] describes, with the same outcomes, and the
/// same error when the phase fails, and `after_step` is not called.
///
/// This is the only loop over the outputs of a phase, over a prime field and
/// over Q alike.
pub(super) fn run_phase<O, T>(
    outputs: &mut Vec<O>,
    values: &mut dyn Values,
    new_output: &(dyn Fn(usize) -> O + Sync),
    step: impl Fn(usize, &mut O, &mut dyn Values) -> Result<Option<T>> + Sync,
    mut after_step: Option<&mut dyn FnMut(usize, &O, &dyn Values) -> Result<()>>,
) -> Result<Vec<Option<T>>>
where
    O: PhaseOutput,
    T: Send,
{
    if values.lanes() > 1 {
        return run_phase_on_lanes(outputs, values, new_output, &step);
    }
    let mut outcomes = Vec::with_capacity(outputs.len());
    let mut index = 0;
    while index < outputs.len() {
        let stepped = step(index, &mut outputs[index], values).and_then(|outcome| {
            if let Some(after_step) = &mut after_step {
                after_step(index, &outputs[index], &*values)?;
            }
            Ok(outcome)
        });
        match stepped {
            Ok(outcome) => outcomes.push(outcome),
            Err(error) => {
                values.abandon_prime();
                return Err(error);
            }
        }
        add_announced_outputs(outputs, values, new_output);
        index += 1;
    }
    values.end_prime()?;
    Ok(outcomes)
}

/// The step of [`run_phase`], shared by the lanes of a phase.
type PhaseStep<'a, O, T> = dyn Fn(usize, &mut O, &mut dyn Values) -> Result<Option<T>> + Sync + 'a;

/// The outputs of a phase on lanes, handed out in the order of their index
/// (see [`run_phase_on_lanes`]).
struct PhaseQueue<O: PhaseOutput, T> {
    /// The outputs; an output is taken out while a lane runs it.
    outputs: Vec<Option<O>>,
    /// The part of each output handed out that the phase changes, from
    /// before the phase.
    marks: Vec<Option<O::Mark>>,
    outcomes: Vec<Option<T>>,
    /// The next output to hand out.
    next: usize,
    /// The lowest output that failed with an error that ends the session,
    /// and the error.
    failure: Option<(usize, Error)>,
}

impl<O: PhaseOutput, T> PhaseQueue<O, T> {
    fn new(outputs: Vec<O>) -> Self {
        let mut queue = Self {
            outputs: Vec::with_capacity(outputs.len()),
            marks: Vec::with_capacity(outputs.len()),
            outcomes: Vec::with_capacity(outputs.len()),
            next: 0,
            failure: None,
        };
        for output in outputs {
            queue.push(output);
        }
        queue
    }

    /// Add an output that the oracle has announced.
    fn push(&mut self, output: O) {
        self.outputs.push(Some(output));
        self.marks.push(None);
        self.outcomes.push(None);
    }

    /// The next output and its index, unless every output has been handed
    /// out or one has failed: the outputs after a failed one would not run
    /// if they ran in turn.
    fn take(&mut self) -> Option<(usize, O)> {
        if self.failure.is_some() || self.next == self.outputs.len() {
            return None;
        }
        let index = self.next;
        self.next += 1;
        let output = self.outputs[index]
            .take()
            .expect("an output is handed out once");
        self.marks[index] = Some(output.mark());
        Some((index, output))
    }

    /// Put output `index` back with `outcome`, the outcome of its step.
    /// Returns the error of the step when it is now the error of the phase:
    /// the error of the lowest output that failed. [`Error::Stopped`] comes
    /// only to outputs above a failed one, or after a panic, which is raised
    /// instead.
    fn put(&mut self, index: usize, output: O, outcome: Result<Option<T>>) -> Option<Error> {
        self.outputs[index] = Some(output);
        match outcome {
            Ok(outcome) => {
                self.outcomes[index] = outcome;
                None
            }
            Err(error) => {
                if self
                    .failure
                    .as_ref()
                    .is_some_and(|(failed, _)| *failed < index || error == Error::Stopped)
                {
                    return None;
                }
                self.failure = Some((index, error.clone()));
                Some(error)
            }
        }
    }
}

/// Lock `mutex`. A lane that panicked while it held the lock has stopped the
/// session, whose panic is raised again; the state is only read to wind
/// down.
fn lock<X>(mutex: &Mutex<X>) -> std::sync::MutexGuard<'_, X> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// [`run_phase`] on the lanes of `values`, each of which takes an output at
/// a time, in the order of their index, and runs its step with oracle values
/// of its own. The outputs depend only on their own values, so each output
/// does the work that it does when the outputs run in turn.
///
/// What depends on the order of the outputs is kept as it is in turn:
///
/// - Until the oracle has told the number of outputs, the first output runs
///   alone, as it would, and the outputs that the first value vector
///   announces are created then, with the history of the first output
///   before the phase.
/// - The error of the phase is that of the lowest output that fails, the one
///   that would fail first in turn. No output is handed out after it; the
///   lower outputs that run go on and may still fail, while the higher ones
///   stop (see [`Values::failed`]) and their work in the phase is undone, as
///   if they had not run.
fn run_phase_on_lanes<O, T>(
    outputs: &mut Vec<O>,
    values: &mut dyn Values,
    new_output: &(dyn Fn(usize) -> O + Sync),
    step: &PhaseStep<'_, O, T>,
) -> Result<Vec<Option<T>>>
where
    O: PhaseOutput,
    T: Send,
{
    let lanes = values.lanes();
    add_announced_outputs(outputs, values, new_output);
    let known = values.outputs().is_some();
    let before = outputs.len();
    let queue = Mutex::new(PhaseQueue::new(std::mem::take(outputs)));
    let initial = if known { lanes.min(before).max(1) } else { 1 };
    values.run_lanes(initial, &|values: &mut dyn Values| {
        loop {
            let next = lock(&queue).take();
            let Some((index, mut output)) = next else {
                return;
            };
            let outcome = if index == 0 && !known {
                let mut watch = Watch {
                    values: &mut *values,
                    queue: &queue,
                    new_output,
                    lanes,
                    known,
                };
                step(index, &mut output, &mut watch)
            } else {
                step(index, &mut output, values)
            };
            let failed = lock(&queue).put(index, output, outcome);
            if let Some(error) = failed {
                values.failed(index, &error);
            }
        }
    });
    let PhaseQueue {
        outputs: done,
        marks,
        outcomes,
        mut failure,
        ..
    } = queue.into_inner().unwrap_or_else(PoisonError::into_inner);
    // An output that a lane ran when it panicked is lost. The session stops,
    // and the panic is raised when it ends, so a new output stands in.
    *outputs = done
        .into_iter()
        .enumerate()
        .map(|(index, output)| {
            output.unwrap_or_else(|| {
                failure.get_or_insert((index, Error::Stopped));
                new_output(index)
            })
        })
        .collect();
    let Some((failed, error)) = failure else {
        values.end_prime()?;
        return Ok(outcomes);
    };
    for (output, mark) in outputs.iter_mut().zip(marks).skip(failed + 1) {
        if let Some(mark) = mark {
            output.restore(mark);
        }
    }
    // In turn, the outputs are created only after the first one has run.
    if !known && failed == 0 {
        outputs.truncate(before);
    }
    values.abandon_prime();
    Err(error)
}

/// The oracle values of the first output of a phase that starts before the
/// number of outputs is known: once the oracle has told it, the other
/// outputs are created and the other lanes start on them.
struct Watch<'a, O: PhaseOutput, T> {
    values: &'a mut dyn Values,
    queue: &'a Mutex<PhaseQueue<O, T>>,
    new_output: &'a (dyn Fn(usize) -> O + Sync),
    lanes: usize,
    /// The number of outputs is known.
    known: bool,
}

impl<O: PhaseOutput, T> Values for Watch<'_, O, T> {
    fn cached_output(&self, point: &[Element], output: usize) -> Option<Element> {
        self.values.cached_output(point, output)
    }

    fn outputs(&self) -> Option<usize> {
        self.values.outputs()
    }

    fn value(
        &mut self,
        output: usize,
        field: &Zp64,
        point: &[Element],
        ahead: &mut Vec<Announced>,
    ) -> Result<Option<Element>> {
        let value = self.values.value(output, field, point, ahead);
        if !self.known
            && let Some(count) = self.values.outputs()
        {
            self.known = true;
            let mut queue = lock(self.queue);
            while queue.outputs.len() < count {
                let index = queue.outputs.len();
                queue.push((self.new_output)(index));
            }
            drop(queue);
            self.values
                .start_lanes(self.lanes.min(count).saturating_sub(1));
        }
        value
    }

    fn post(&mut self, output: usize, field: &Zp64, ahead: &mut Vec<Announced>) {
        self.values.post(output, field, ahead);
    }

    fn log(&self) -> OracleLog {
        self.values.log()
    }

    fn unusable_at_points(&self) -> bool {
        self.values.unusable_at_points()
    }
}

/// The single round of a call over `field`: every output reconstructs its
/// function, each with a cache of its own, from the oracle `values`, in turn
/// or on the lanes of `values` (see [`run_phase`]). The first output starts
/// before the number of outputs is known; the others are created with
/// `new_output` and their index once the oracle has told it. Fails only with
/// an error that ends the whole session (see `Error::ends_session`), that of
/// the lowest output that meets one, after which the later outputs are not
/// reconstructed; the failure of one output is its result.
///
/// With `report`, each output is reported when it has finished, if the
/// outputs run in turn, and otherwise all of them when the round has ended,
/// on the calling thread. When the callback stops the call, every output
/// that has not finished ends with [`Error::Interrupted`], and the round
/// ends without evaluating anything more.
pub(super) fn field_round(
    field: &Zp64,
    variables: &Arc<Vec<PolyVariable>>,
    outputs: &mut Vec<FieldOutput>,
    values: &mut dyn Values,
    new_output: &(dyn Fn(usize) -> FieldOutput + Sync),
    mut report: Option<&mut dyn Report<Fraction>>,
) -> Result<()> {
    let prime = Some(field.get_prime());
    // `run_phase` decides the same way.
    let in_turn = values.lanes() == 1;
    let report_each = in_turn && report.is_some();
    let mut report_output = |index: usize, output: &FieldOutput, values: &dyn Values| {
        let state = (index, output.result.as_ref(), &output.stats);
        progress::report(&mut report, prime, std::iter::once(state), false, values, 0)
    };
    let after_step: Option<&mut dyn FnMut(usize, &FieldOutput, &dyn Values) -> Result<()>> =
        if report_each {
            Some(&mut report_output)
        } else {
            None
        };
    let round = run_phase(
        outputs,
        values,
        new_output,
        |index, output, values| match output.reconstruct(field, variables, index, values) {
            Err(error) if error.ends_session() => Err(error),
            image => {
                output.result = Some(image);
                Ok(Some(()))
            }
        },
        after_step,
    );
    match round {
        Ok(_) => {}
        Err(Error::Interrupted) => {
            add_announced_outputs(outputs, values, new_output);
            for output in outputs.iter_mut().filter(|output| output.result.is_none()) {
                output.result = Some(Err(Error::Interrupted));
            }
            return Ok(());
        }
        Err(error) => return Err(error),
    }
    if in_turn {
        return Ok(());
    }
    // The outputs finished on the lanes; there is nothing left to stop.
    let states = outputs
        .iter()
        .enumerate()
        .map(|(index, output)| (index, output.result.as_ref(), &output.stats));
    match progress::report(&mut report, prime, states, true, values, 0) {
        Ok(()) | Err(Error::Interrupted) => Ok(()),
        Err(error) => Err(error),
    }
}

impl Context<'_> {
    /// Run attempts in rounds of [`ATTEMPTS_PER_DEGREE_BOUND`] at the current
    /// degree bound, each in a new epoch with fresh anchors. After a failed
    /// round the bound is doubled up to `ceiling`; a failed round at the
    /// ceiling ends with [`Error::DegreeLimit`], and a round without any oracle
    /// value with [`Error::NoValues`].
    ///
    /// An attempt in which a slice of the function exceeded the bound (see
    /// `degree_overflow`) needs a larger bound, not new anchors. The bound is
    /// doubled at once and the attempt repeated in the same epoch, so its
    /// lines continue from the cached samples instead of starting again.
    fn search(&mut self, ceiling: u16) -> Result<Fraction> {
        let mut epoch = 0;
        loop {
            let finite_values = self.finite_values;
            let mut failures = 0;
            while failures < ATTEMPTS_PER_DEGREE_BOUND {
                self.epoch = epoch;
                self.degree_overflow = false;
                self.drop_queue();
                if let Some(result) = self.attempt(ceiling)? {
                    self.note_success();
                    return Ok(result);
                }
                self.note_failure();
                if self.must_widen(ceiling) {
                    break;
                }
                failures += 1;
                // The attempt may have moved on to a later epoch.
                epoch = self.epoch + 1;
            }
            if failures == ATTEMPTS_PER_DEGREE_BOUND {
                if self.finite_values == finite_values {
                    return Err(Error::NoValues);
                }
                if self.degree_bound >= ceiling {
                    return Err(Error::DegreeLimit);
                }
            }
            self.degree_bound = self.degree_bound.saturating_mul(2).min(ceiling);
        }
    }

    /// Run one attempt with the anchors of the current epoch at the current
    /// degree bound. Returns `None` when the attempt was unlucky, or as soon as
    /// a slice exceeded a bound that is below `ceiling`.
    ///
    /// For a rational output, `Automatic` first selects a method from a few
    /// slices. For a polynomial output, it alternates `PolynomialBma` with
    /// balanced Zippel when the box of the degree bound fits the field (see
    /// [`Context::automatic_polynomial`]), and uses balanced Zippel otherwise.
    /// A separated balanced attempt whose result does not verify continues as
    /// ordinary balanced Zippel within the same attempt, in a new epoch.
    fn attempt(&mut self, ceiling: u16) -> Result<Option<Fraction>> {
        use ReconstructionMethod::*;
        self.settings.deadline.check()?;
        if self
            .settings
            .max_attempts
            .is_some_and(|max| self.stats.attempts >= max)
        {
            return Err(Error::AttemptLimit);
        }
        self.stats.attempts = self.stats.attempts.saturating_add(1);
        self.swapped_variable = None;
        let method = self.settings.method;
        if let Some(r) = self.hinted_polynomial_probe()? {
            return Ok(Some(r));
        }
        let (selected, mut profile) = if method == Automatic && self.settings.polynomial {
            let fits = bma::fits(&self.field, self.degree_bound, self.template.nvars());
            (if fits { PolynomialBma } else { BalancedZippel }, None)
        } else if method == Automatic {
            let before = self.stats.probes;
            let choice = self.select_method();
            self.stats.selection_probes += self.stats.probes - before;
            match choice {
                Ok(choice) => choice,
                // Balanced rows at this bound would exceed it too.
                Err(error) if error.is_retryable() && self.must_widen(ceiling) => {
                    return Ok(None);
                }
                // A failed degree forecast need not prevent balanced
                // reconstruction. It starts at new anchors unless the forecast
                // left slices for it (see `balanced_initial`).
                Err(error) if error.is_retryable() => {
                    self.note_failure();
                    if self.balanced_initial.is_none() {
                        self.epoch += 1;
                    }
                    (BalancedZippel, None)
                }
                Err(error) => return Err(error),
            }
        } else {
            (method, None)
        };
        self.selected_method = Some(selected);
        let candidates: &[bool] = if selected == BalancedZippelSeparated {
            &[true, false]
        } else {
            &[false]
        };
        for &separate in candidates {
            let result = match selected {
                PolynomialBma => {
                    let fixed = self.epoch_point(Role::BmaFixed);
                    if method == Automatic || self.settings.bma_alternation {
                        self.automatic_polynomial(&fixed)
                    } else {
                        self.bma_polynomial(self.template.nvars(), &fixed, usize::MAX)
                            .and_then(|p| p.ok_or(Error::Unlucky))
                    }
                }
                HuMonagan => {
                    let fixed = self.epoch_point(Role::BmaFixed);
                    self.hu_monagan(self.template.nvars(), &fixed)
                }
                Automatic => unreachable!(),
                CuytLee => self.cuyt_lee(false),
                CuytLeePruned => {
                    if let Some(profile) = profile.take() {
                        self.cuyt_lee_or_factored(profile)
                    } else {
                        self.cuyt_lee(true)
                    }
                }
                BalancedZippel | BalancedZippelSeparated => self.balanced(separate),
            };
            match result {
                Ok(r) => {
                    if let Some(r) = self.accept(r)? {
                        return Ok(Some(r));
                    }
                }
                Err(error) if !error.is_retryable() => return Err(error),
                Err(_) => {}
            }
            // The candidate failed, or did not verify.
            self.note_failure();
            if self.must_widen(ceiling) {
                return Ok(None);
            }
            if separate {
                self.stats.separation_fallbacks += 1;
                self.selected_method = Some(BalancedZippel);
                // The rejected prediction may hide support on the slices at
                // these anchors; ordinary balanced Zippel starts at new ones.
                self.epoch += 1;
            }
        }
        Ok(None)
    }

    /// Whether this attempt should end because a slice exceeded the degree
    /// bound and the bound can still grow.
    fn must_widen(&self, ceiling: u16) -> bool {
        self.degree_overflow && self.degree_bound < ceiling
    }

    /// `r` in the caller's variable order and in normal form, if it agrees
    /// with the oracle at fresh points.
    fn accept(&mut self, r: Fraction) -> Result<Option<Fraction>> {
        self.accept_at(r, self.verification_key())
    }

    /// [`Self::accept`], checked at the points of the stream `key`.
    fn accept_at(&mut self, r: Fraction, key: Key) -> Result<Option<Fraction>> {
        if !self.verify_at(&r, key)? {
            return Ok(None);
        }
        let r = self.restore_variable_order(r);
        Ok(Some(Fraction::from_num_den(
            r.numerator,
            r.denominator,
            &self.field,
            true,
        )))
    }

    /// With denominator hints, the hinted function is a polynomial when the
    /// hints contain the whole denominator, and `PolynomialBma` reconstructs a
    /// sparse one from far fewer probes than the rational methods. So in the
    /// first attempt of a rational `Automatic` reconstruction with hints,
    /// sample one geometric sequence of at most `bma_polynomial_probe_limit`
    /// points, as the polynomial probe of `HuMonagan`, which recovers a
    /// polynomial of up to about `(limit - verification_points) / 2` terms. A
    /// recovered polynomial that agrees with the oracle at fresh points is the
    /// result. Otherwise the attempt selects a rational method as without
    /// hints, and the probe has cost at most `limit + verification_points`
    /// oracle calls, counted in `selection_probes`. Where the field is not in
    /// `SMOOTH_PRIMES` or the Kronecker box does not fit, the probe makes no
    /// oracle call. The probe has its own keyed points, so it does not move
    /// the anchors of the attempt.
    fn hinted_polynomial_probe(&mut self) -> Result<Option<Fraction>> {
        let limit = self.settings.bma_polynomial_probe_limit;
        if !self.settings.hinted
            || self.settings.polynomial
            || self.settings.method != ReconstructionMethod::Automatic
            || self.stats.attempts != 1
            || limit == 0
        {
            return Ok(None);
        }
        let before = self.stats.probes;
        let fixed = self.epoch_point(Role::HintProbe);
        let result = match self.bma_polynomial(self.template.nvars(), &fixed, limit) {
            Ok(Some(candidate)) => self.accept_at(candidate, self.epoch_key(Role::HintCheck))?,
            Ok(None) => None,
            Err(error) if error.is_retryable() || matches!(error, Error::UnsupportedField(_)) => {
                None
            }
            Err(error) => return Err(error),
        };
        if result.is_some() {
            self.selected_method = Some(ReconstructionMethod::PolynomialBma);
        } else {
            self.stats.selection_probes += self.stats.probes - before;
            self.note_failure();
        }
        Ok(result)
    }
}
