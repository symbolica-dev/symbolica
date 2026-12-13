//! Lifting finite-field reconstructions to Q: images modulo several primes are
//! combined by Chinese remaindering, and each coefficient is recovered by
//! maximal-quotient rational reconstruction (Monagan, ISSAC 2004).
//!
//! This is the lifting of functions. Rational numbers, which have no
//! variables and so nothing to interpolate, have a driver of their own in
//! [`number`], over the same sessions and primes.
//!
//! # Contract
//!
//! For every prime field the lifting hands it, the oracle returns the values
//! modulo `p` of fixed rational functions `f` in `Q(x_1..x_n)`, one per
//! output (a value vector, or a single value for `reconstruct`): `None` for an
//! output, or for the whole point, where there is no value; `UnusablePrime`
//! where no point of that prime can be evaluated, at the first call there;
//! `Err` to abort. The result of each output is `f = N/D` with `N` and `D` in
//! `Z[x]`, coprime, without a common integer content and with a positive
//! leading denominator coefficient: Symbolica's canonical
//! `RationalPolynomial<IntegerRing, u16>`, from `from_num_den` over Q with a
//! gcd.
//!
//! # Primes
//!
//! `PolynomialBma` and `HuMonagan` use the finite list of smooth primes below
//! 2^63, largest first, that hold their Kronecker box (see
//! `bma::image_primes`), and so does `Automatic` for a polynomial output when
//! the largest of them holds the box of the starting degree bound (see
//! `bma::automatic_image_primes`). The other methods use the consecutive
//! primes above [`IMAGE_PRIME_START`] (and below [`VERIFICATION_PRIME_START`],
//! which they never reach in practice). Candidates are verified at the primes
//! above [`VERIFICATION_PRIME_START`] that the session can never draw as an
//! image prime, so that the checks never consume smooth primes. Every prime at
//! which the oracle is called, verification primes included, counts towards
//! `max_primes`.
//!
//! # Rounds
//!
//! The lifting runs in rounds, and the oracle is called for one prime at a
//! time: once the lifting moves on to the next prime, it never comes back to
//! an earlier one, which users with per-prime setup rely on. Round `k`
//! (counting from 1) has two phases:
//!
//! 1. The image phase at `p_k`, the `k`-th prime of the session's prime
//!    source: every unfinished output without a candidate reconstructs its
//!    image modulo `p_k` ([`Lifting::image_phase`]), one after another, with
//!    the oracle values of the session's store (see [`super::session`]). The
//!    outcomes are committed to the lifting states after the phase
//!    ([`Lifting::commit_image`]).
//! 2. If an output has a candidate after the commit, the verification phase
//!    at `q_k`, the `k`-th verification prime: every output with a candidate
//!    checks it there ([`Lifting::verification_phase`], then
//!    [`Lifting::commit_check`]). With several required confirmations, an
//!    agreeing candidate waits for the next round without a new image.
//!    The check points are keyed by the prime, so
//!    the outputs share them. A round without a candidate leaves `q_k`
//!    unused. Tying `q_k` to the round rather than drawing it when needed
//!    makes the primes and points of every output a function of the round and
//!    of its own values only, not of the rounds in which other outputs had
//!    candidates. The price is that an output can need a verification prime
//!    that no other output uses: a zero or constant function has its
//!    candidate after `p_1`, and is checked at `q_1` even when every other
//!    output still needs `p_2`.
//!
//! The store is emptied after each phase. The first output starts before the
//! number of outputs is known; the others are created as soon as the oracle
//! has returned its first value vector, and take part in the same phase. Until
//! then the oracle has had no value for any output, so the first output has
//! done what every output would have done, and the others start from its work
//! before the phase ([`functions::History`]).
//!
//! A prime counts, towards `max_primes` and in the statistics, once the oracle
//! has been called at it; `max_primes` is checked before each prime is drawn.
//! When it is reached, every unfinished output fails with `PrimeLimit`. When
//! the image primes are exhausted, the outputs that need an image fail with
//! `PrimeLimit`, and a waiting candidate is still checked at the verification
//! prime of the round. The round driver ([`Rounds`]) chooses the primes and
//! steps the outputs through the phases; only the phases call the oracle.
//!
//! # Unusable primes
//!
//! When the oracle answers `UnusablePrime` during a phase, every later request
//! at that prime gets the same answer without an oracle call (see
//! [`super::session`]). A [`Store`](super::store::Store), which serves a
//! batched oracle or several cores, gives the answer only at the point where
//! the oracle gave it, since on several lanes which outputs asked after it
//! would depend on the timing; the phase then treats every output that used
//! a value at that prime as if it had met the answer (see `collect_phase`).
//! For an oracle that declares the whole prime unusable, as it must, both
//! give the same outcome. The phase goes on, and each output that asked for a
//! value there commits nothing of it: after an image phase it needs another
//! image, and after a verification phase its candidate stays undecided and is
//! checked at the verification prime of the next round, without a new image.
//! An output that asked for no value there, such as a candidate whose
//! coefficients cannot be reduced modulo the prime, commits its outcome as it
//! would alone. So each output meets the same primes and points as it would
//! alone, whatever the other outputs meet. After
//! [`MAX_CONSECUTIVE_UNUSABLE_PRIMES`] unusable primes in a row an output
//! fails with `PrimeLimit`; the count belongs to the output (see [`functions`]).
//!
//! # Errors
//!
//! An oracle error, an inconsistent number of outputs, an empty first value
//! vector, an output hint for an output beyond the first value vector, or the
//! time limit ends the whole session at once (see `Error::ends_session`):
//! the oracle is not called again. When the outputs of a phase run on several
//! lanes, the session reports the error of the lowest output that meets one,
//! as when they run in turn (see `run_phase`). Every other failure concerns one output,
//! which skips the prime or ends its lifting (see [`functions`]), and the other
//! outputs go on. With a single output, its failure is the error of the call.
//!
//! # Termination
//!
//! The lifting ends with the result, a fatal error, `ProbeLimit` (the budget
//! is shared by all primes and the checks), the time limit, or `PrimeLimit`:
//! `max_primes` reached, the smooth primes exhausted, or too many consecutive
//! failed images or undecided checks. An oracle whose images at different
//! primes are not reductions of one function over Q never gives a stable
//! candidate and is only stopped by these limits.
//!
//! # Heuristics
//!
//! The guess margin, the factor-search thresholds and the factor acceptance
//! threshold are tuned empirically; their constants are in [`functions`] and in
//! [`content_factors`]. A support mismatch always restarts from the newest
//! image, even after several agreeing ones.
use super::driver::{add_announced_outputs, run_phase};
use super::hints::OutputHints;
use super::progress::{self, Report};
use super::session::{Outcome, OutputValues, Values};
use super::*;
use crate::domains::{
    finite_field::PrimeIteratorU64,
    integer::{Integer, IntegerRing},
};
use functions::{History, Lifting};
use std::collections::HashSet;

mod content_factors;
mod functions;
pub(super) mod number;
mod support_reuse;

/// The methods other than the BMA ones reconstruct images modulo the
/// consecutive primes above this bound.
const IMAGE_PRIME_START: u64 = 1 << 61;
/// Candidates are verified modulo primes above this bound.
const VERIFICATION_PRIME_START: u64 = 1 << 62;

/// Try a common omission for all coefficients. Reducing the CRT residues
/// modulo M/p is equivalent to rebuilding the CRT without p. Never remove
/// the suspected prime from the running CRT: if a check refutes this guess,
/// the next image must be combined with the original evidence.
///
/// If no single omission works, a clean suffix may still give a candidate.
/// Use it to diagnose multiple inconsistent images, but only after the same
/// fresh checks as for any other candidate.
fn recover(
    residues: &[Integer],
    modulus: &Integer,
    primes: &[u64],
) -> Option<(Vec<Rational>, bool)> {
    if primes.len() < 3 {
        return None;
    }
    let reconstruct = |m: &Integer| {
        residues
            .iter()
            .map(|r| Rational::maximal_quotient_reconstruction(&r.quot_rem(m).1, m, None).ok())
            .collect::<Option<Vec<_>>>()
    };
    for &prime in primes {
        let reduced = modulus.quot_rem(&Integer::from(prime)).0;
        if let Some(coefficients) = reconstruct(&reduced) {
            return Some((coefficients, false));
        }
    }
    let suffix = primes[primes.len() / 2..]
        .iter()
        .fold(Integer::one(), |m, &p| m * Integer::from(p));
    let coefficients = reconstruct(&suffix)?;
    // The gcd contains exactly the primes at which every coefficient fits.
    let consistent = residues
        .iter()
        .zip(&coefficients)
        .fold(modulus.clone(), |m, (r, c)| {
            m.gcd(&(r * c.denominator_ref() - c.numerator_ref()))
        });
    let excluded = modulus.quot_rem(&consistent).0;
    let too_many = !excluded.is_one() && !primes.iter().any(|&p| excluded == Integer::from(p));
    Some((coefficients, too_many))
}

/// Lift the images of the outputs of the oracle `values` to functions over Q.
/// The settings have been validated; they choose the primes, every output has
/// them (see `Settings::for_hints`), and its own hints from `hints`, by which
/// its values are scaled. With `report`, the outputs are reported after each
/// phase (see [`Rounds::run`]).
pub(super) fn reconstruct(
    variables: Arc<Vec<PolyVariable>>,
    values: &mut dyn Values,
    settings: &Settings,
    hints: &OutputHints<IntegerRing>,
    report: Option<&mut dyn Report<RationalPolynomial<IntegerRing, u16>>>,
) -> Outcome<RationalPolynomial<IntegerRing, u16>> {
    let mut rounds = match Rounds::new(variables.len(), settings) {
        Ok(rounds) => rounds,
        Err(error) => return Outcome::failed(error),
    };
    let new_output = |index, history: &History| {
        let hints = hints.of(index);
        Lifting::new(
            variables.clone(),
            settings.for_hints(!hints.is_empty()),
            hints.clone(),
            history.clone(),
        )
    };
    let mut outputs = vec![new_output(0, &History::default())];
    let session = rounds.run(&mut outputs, values, &new_output, report);
    Outcome::collect(
        session,
        outputs.into_iter().map(Lifting::into_parts),
        values.outputs(),
        rounds.unusable,
    )
}

/// The primes of a session over Q: in round `k`, the image prime `p_k` and
/// the verification prime `q_k` (see the module documentation).
struct PrimeSchedule {
    /// The image primes, in order.
    images: Box<dyn Iterator<Item = u64>>,
    /// The verification primes, in order: the primes above
    /// [`VERIFICATION_PRIME_START`] that `images` never yields.
    verification: Box<dyn Iterator<Item = u64>>,
    /// The verification primes taken from `verification` so far, including
    /// the skipped ones of rounds without a candidate.
    verification_taken: usize,
    /// The current round, counting from 1; zero before the first.
    round: usize,
}

impl PrimeSchedule {
    /// The primes of a session with `settings` in `variables` variables. Fails
    /// when an explicitly chosen BMA method has no smooth prime that holds its
    /// Kronecker box.
    fn new(variables: usize, settings: &Settings) -> Result<Self> {
        let automatic = settings.method == ReconstructionMethod::Automatic;
        let smooth_primes = if settings.method.uses_bma() {
            Some(super::bma::image_primes(variables, settings)?)
        } else if automatic && (settings.polynomial || settings.hinted) {
            super::bma::automatic_image_primes(variables, settings)
        } else {
            None
        };
        // Stopping below the verification primes keeps the two sequences
        // apart by construction; the source never gets that far in practice.
        let consecutive = PrimeIteratorU64::new(IMAGE_PRIME_START)
            .take_while(|&prime| prime < VERIFICATION_PRIME_START);
        let smooth: HashSet<u64> = smooth_primes.iter().flatten().copied().collect();
        let images: Box<dyn Iterator<Item = u64>> = match smooth_primes {
            // A hinted rational function is reconstructed at the smooth primes,
            // where `Automatic` can probe for a polynomial, and then at the
            // primes of the rational methods, so that the primes do not run
            // out.
            Some(primes) if settings.hinted && !settings.method.uses_bma() => {
                let used = smooth.clone();
                Box::new(
                    primes
                        .into_iter()
                        .chain(consecutive.filter(move |prime| !used.contains(prime))),
                )
            }
            Some(primes) => Box::new(primes.into_iter()),
            None => Box::new(consecutive),
        };
        // Checks use large primes that are never image primes, so that they
        // never consume the smooth primes of the BMA methods, and so that the
        // `k`-th verification prime is the same in every session with the
        // same prime source.
        let verification = Box::new(
            PrimeIteratorU64::new(VERIFICATION_PRIME_START)
                .filter(move |prime| !smooth.contains(prime)),
        );
        Ok(Self {
            images,
            verification,
            verification_taken: 0,
            round: 0,
        })
    }

    /// Start the next round: its image prime, or `None` when the source is
    /// exhausted.
    fn next_round(&mut self) -> Option<u64> {
        self.round += 1;
        self.images.next()
    }

    /// The verification prime of the current round, skipping those of the
    /// earlier rounds that had no candidate. Called at most once per round.
    fn verification_prime(&mut self) -> Option<u64> {
        debug_assert!(self.verification_taken < self.round);
        let skipped = self.round - 1 - self.verification_taken;
        self.verification_taken = self.round;
        self.verification.nth(skipped)
    }
}

/// The round driver of a session over Q: it draws the primes, checks them
/// against `max_primes`, and steps every unfinished output through the phases
/// of each round (see the module documentation). It does not call the oracle;
/// the phases of the outputs do, with the oracle it hands them.
struct Rounds<'s> {
    settings: &'s Settings,
    schedule: PrimeSchedule,
    /// The primes at which the oracle answered `UnusablePrime`.
    unusable: usize,
}

/// The two phases of a round.
#[derive(Clone, Copy)]
enum Phase {
    Image,
    Verification,
}

impl Phase {
    /// Whether `output` takes part in this phase. An output whose candidate
    /// is still undecided after an unusable verification prime needs no new
    /// image: it waits for the next verification phase.
    fn includes(self, output: &Lifting) -> bool {
        match self {
            Self::Image => output.is_running() && !output.has_candidate(),
            Self::Verification => output.has_candidate(),
        }
    }
}

/// The part of one output in a phase (see [`collect_phase`]).
enum Step<T> {
    /// The outcome of the phase, to commit.
    Done(T),
    /// The oracle declared the prime unusable when the output asked for a
    /// value: nothing it learned there is kept.
    Unusable,
}

impl<'s> Rounds<'s> {
    /// The driver of a session with `settings` in `variables` variables.
    fn new(variables: usize, settings: &'s Settings) -> Result<Self> {
        Ok(Self {
            settings,
            schedule: PrimeSchedule::new(variables, settings)?,
            unusable: 0,
        })
    }

    /// Whether the session may not use another prime. A prime counts once the
    /// oracle has been called at it, so a prime that no output needed, such as
    /// a verification prime at which no candidate could be evaluated, does
    /// not.
    fn out_of_primes(&self, values: &dyn Values) -> bool {
        self.settings
            .max_primes
            .is_some_and(|max| values.log().used_primes.len() >= max)
    }

    /// Run rounds until every output has finished. The first output exists
    /// already; the others are created with `new_output` once the oracle has
    /// told their number, from the work of the first one before the current
    /// phase. Fails only with an error that ends the whole session; the
    /// outputs keep their own results.
    ///
    /// With `report`, the outputs are reported after each phase, with its
    /// prime, and at the end, without a prime, if outputs finished after
    /// the last phase. When the callback stops the call, every output that
    /// has not finished ends with [`Error::Interrupted`].
    fn run(
        &mut self,
        outputs: &mut Vec<Lifting>,
        values: &mut dyn Values,
        new_output: &(dyn Fn(usize, &History) -> Lifting + Sync),
        mut report: Option<&mut dyn Report<RationalPolynomial<IntegerRing, u16>>>,
    ) -> Result<()> {
        let mut history = History::default();
        let mut report = |prime, outputs: &[Lifting], values: &dyn Values, unusable| {
            let states = outputs
                .iter()
                .enumerate()
                .map(|(index, output)| (index, output.result(), output.stats()));
            progress::report(&mut report, prime, states, true, values, unusable)
        };
        while outputs.iter().any(Lifting::is_running) {
            self.settings.deadline.check()?;
            if values.outputs().is_none() {
                history = outputs[0].history();
            }
            let create = |index| new_output(index, &history);
            if self.out_of_primes(values) {
                finish(outputs, values, &create, Error::PrimeLimit);
                break;
            }
            if let Some(prime) = self.schedule.next_round() {
                let field = Zp64::new(prime);
                let images =
                    collect_phase(outputs, values, &create, Phase::Image, |output, raw| {
                        output.image_phase(&field, raw)
                    })?;
                self.commit(outputs, images, Lifting::commit_image)?;
                self.settings.leave_prime(prime);
                match report(Some(prime), outputs, values, self.unusable) {
                    Err(Error::Interrupted) => {
                        finish(outputs, values, &create, Error::Interrupted);
                        return Ok(());
                    }
                    reported => reported?,
                }
            } else {
                // The image primes are exhausted, but a candidate needs only
                // a verification prime: it is still checked in this round.
                add_announced_outputs(outputs, values, &create);
                for output in outputs.iter_mut() {
                    if Phase::Image.includes(output) {
                        output.finish(Error::PrimeLimit);
                    }
                }
            }
            if !outputs.iter().any(Lifting::has_candidate) {
                continue;
            }
            let prime = if self.out_of_primes(values) {
                None
            } else {
                self.schedule.verification_prime()
            };
            let Some(prime) = prime else {
                finish(outputs, values, &create, Error::PrimeLimit);
                break;
            };
            let field = Zp64::new(prime);
            let checks = collect_phase(
                outputs,
                values,
                &create,
                Phase::Verification,
                |output, raw| output.verification_phase(&field, raw),
            )?;
            self.commit(outputs, checks, Lifting::commit_check)?;
            self.settings.leave_prime(prime);
            match report(Some(prime), outputs, values, self.unusable) {
                Err(Error::Interrupted) => {
                    finish(outputs, values, &create, Error::Interrupted);
                    return Ok(());
                }
                reported => reported?,
            }
        }
        // The outputs that finished without a phase, at a limit; there is
        // nothing left to stop.
        match report(None, outputs, values, self.unusable) {
            Ok(()) | Err(Error::Interrupted) => Ok(()),
            Err(error) => Err(error),
        }
    }

    /// Commit the outcome of each output that took part in a phase with
    /// `commit`. An output that met an unusable prime there commits nothing
    /// (see [`Lifting::note_unusable_prime`]).
    fn commit<T>(
        &mut self,
        outputs: &mut [Lifting],
        steps: Vec<Option<Step<T>>>,
        commit: impl Fn(&mut Lifting, T),
    ) -> Result<()> {
        let mut unusable = false;
        for (output, step) in outputs.iter_mut().zip(steps) {
            match step {
                Some(Step::Done(outcome)) => {
                    self.settings.deadline.check()?;
                    commit(output, outcome);
                }
                Some(Step::Unusable) => {
                    unusable = true;
                    output.note_unusable_prime();
                }
                None => {}
            }
        }
        self.unusable += usize::from(unusable);
        Ok(())
    }
}

/// The part in `phase` of every output that takes part in it, from `step`:
/// its outcome, or [`Step::Unusable`] when the oracle declared the prime
/// unusable. Each output reads its raw values from `values`. Outputs
/// announced during the phase are created and take part in it. Fails with
/// the error that ends the session, as [`run_phase`] reports it, which stops
/// the phase.
///
/// When the outputs learn that the prime is unusable only from their own
/// points (see [`Values::unusable_at_points`]), every output that used a
/// point in a phase in which an output met an unusable prime commits nothing
/// of it either, as if it had asked after that answer. For an oracle that
/// declares a whole prime unusable, as it must, this changes nothing: each
/// output that asks for a value there meets the answer itself. For one that
/// declares only some points of a prime unusable, it keeps the outcome
/// independent of the order in which the outputs of the phase ran.
fn collect_phase<T: Send>(
    outputs: &mut Vec<Lifting>,
    values: &mut dyn Values,
    new_output: &(dyn Fn(usize) -> Lifting + Sync),
    phase: Phase,
    step: impl Fn(&mut Lifting, &mut dyn OutputOracle) -> Result<T> + Sync,
) -> Result<Vec<Option<Step<T>>>> {
    let at_points = values.unusable_at_points();
    // The part of each output, and whether it used a point.
    let steps = run_phase(
        outputs,
        values,
        new_output,
        |index, output, values| {
            if !phase.includes(output) {
                return Ok(None);
            }
            let probes = output.probes();
            match step(output, &mut OutputValues::new(values, index)) {
                Ok(outcome) => Ok(Some((Step::Done(outcome), output.probes() > probes))),
                Err(Error::UnusablePrime) => Ok(Some((Step::Unusable, true))),
                Err(error) => Err(error),
            }
        },
        None,
    )?;
    let unusable = at_points
        && steps
            .iter()
            .any(|step| matches!(step, Some((Step::Unusable, _))));
    Ok(steps
        .into_iter()
        .map(|step| {
            step.map(|(step, used)| match step {
                Step::Done(_) if unusable && used => Step::Unusable,
                step => step,
            })
        })
        .collect())
}

/// End every unfinished output with `error`, including the outputs that the
/// oracle has announced but that have not been created yet.
fn finish(
    outputs: &mut Vec<Lifting>,
    values: &dyn Values,
    new_output: &dyn Fn(usize) -> Lifting,
    error: Error,
) {
    add_announced_outputs(outputs, values, new_output);
    for output in outputs {
        output.finish(error.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        domains::{finite_field::ToFiniteField, integer::Z},
        prelude::*,
    };
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    type Function = RationalPolynomial<IntegerRing, u16>;

    #[test]
    fn confirmation_requires_distinct_primes_and_respects_the_limit() {
        for count in [1, 2, 3] {
            let mut r = Function::reconstructor(&Z, [symbol!("x")])
                .verification_primes(count)
                .max_primes(count + 1);
            r.reconstruct(|_, x| Some(x[0])).unwrap();
            assert_eq!(r.stats().successful_images, 1);
            assert_eq!(
                r.stats()
                    .used_primes
                    .iter()
                    .copied()
                    .collect::<HashSet<_>>()
                    .len(),
                count + 1
            );
            let mut number = Rational::reconstructor().verification_primes(count);
            assert_eq!(
                number.reconstruct(|f, _| Some(f.one())),
                Ok(Rational::one())
            );
            assert_eq!(number.stats().primes, count + 1);
        }
        let mut r = Rational::reconstructor().verification_primes(0);
        assert!(matches!(
            r.reconstruct(|f, _| Some(f.one())),
            Err(ReconstructionError::InvalidSettings(_))
        ));
        assert_eq!(r.stats().probes, 0);
        let mut r = Function::reconstructor(&Z, [symbol!("x")])
            .verification_primes(3)
            .max_primes(3);
        assert_eq!(
            r.reconstruct(|_, x| Some(x[0])),
            Err(ReconstructionError::PrimeLimit)
        );
    }

    #[test]
    fn a_second_check_refutes_a_coincidence_at_the_first_check_prime() {
        let p = PrimeIteratorU64::new(IMAGE_PRIME_START).next().unwrap();
        let q = PrimeIteratorU64::new(VERIFICATION_PRIME_START)
            .next()
            .unwrap();
        let coefficient = Integer::from(p) * Integer::from(q) + Integer::from(7);
        let vars = [symbol!("x")];
        let oracle = |f: &Zp64, x: &[Element]| Some(f.add(&x[0], &coefficient.to_finite_field(f)));
        let mut r = Function::reconstructor(&Z, vars).max_primes(12);
        let wrong = r.reconstruct(oracle).unwrap();
        assert_eq!(r.stats().used_primes, [p, q]);
        assert_eq!(wrong, parse!("x+7").to_rational_polynomial(&Q, &Z, vars));
        let mut r = r.verification_primes(2);
        let correct = r.reconstruct(oracle).unwrap();
        assert_eq!(
            correct.numerator.replace_all(&[Integer::zero()]),
            coefficient
        );
        assert!(correct.denominator.is_one());
        assert!(r.stats().primes >= r.stats().successful_images + 4);
    }

    #[test]
    fn one_bad_image_is_recoverable_but_two_are_reported() {
        let primes = PrimeIteratorU64::new(IMAGE_PRIME_START)
            .take(2)
            .collect::<Vec<_>>();
        let vars = [symbol!("x")];
        for bad in [1, 2] {
            let value = |f: &Zp64| {
                let a = if primes[..bad].contains(&f.get_prime()) {
                    11
                } else {
                    7
                };
                f.to_element(a)
            };
            let oracle = |f: &Zp64, x: &[Element]| {
                let d = f.add(&x[0], &f.to_element(3));
                f.try_inv(&d).map(|i| f.mul(&i, &f.add(&x[0], &value(f))))
            };
            let mut r = Function::reconstructor(&Z, vars)
                .max_primes(16)
                .verification_primes(2);
            assert_eq!(r.reconstruct(oracle), Err(ReconstructionError::PrimeLimit));
            let result = r.bad_prime_recovery(true).reconstruct(oracle);
            let number = Rational::reconstructor()
                .max_primes(16)
                .bad_prime_recovery(true)
                .verification_primes(2)
                .reconstruct(|f, _| Some(value(f)));
            if bad == 1 {
                assert_eq!(
                    result,
                    Ok(parse!("(x+7)/(x+3)").to_rational_polynomial(&Q, &Z, vars))
                );
                assert_eq!(number, Ok(Rational::from(7)));
            } else {
                assert_eq!(result, Err(ReconstructionError::BadPrimeLimit));
                assert_eq!(number, Err(ReconstructionError::BadPrimeLimit));
            }
        }
    }

    #[test]
    fn a_bad_middle_image_can_be_omitted_without_reusing_a_check_prime() {
        let first = PrimeIteratorU64::new(IMAGE_PRIME_START)
            .take(3)
            .collect::<Vec<_>>();
        let large = Integer::from(3).pow(120);
        let mut r = Rational::reconstructor()
            .max_primes(16)
            .bad_prime_recovery(true)
            .verification_primes(3);
        let result = r.reconstruct(|f, _| {
            let value = large.to_finite_field(f);
            Some(if f.get_prime() == first[1] {
                f.add(&value, &f.one())
            } else {
                value
            })
        });
        assert_eq!(result, Ok(Rational::from(&large)));
        assert!(r.stats().primes >= 7);
    }

    #[test]
    fn interrupt_stops_all_lanes_and_a_fresh_call_can_run() {
        for cores in [1, 2] {
            let calls = Arc::new(AtomicUsize::new(0));
            let mut r = Function::reconstructor(&Z, [symbol!("x")])
                .cores(cores)
                .interrupt_check({
                    let calls = calls.clone();
                    move || calls.load(Relaxed) >= 2
                });
            let result = r.reconstruct_multiple(|f, x| {
                calls.fetch_add(1, Relaxed);
                Some(vec![Some(x[0]), Some(f.one())])
            });
            assert_eq!(result, Err(ReconstructionError::Interrupted));
            let result = r.interrupt_check(|| false).reconstruct(|_, x| Some(x[0]));
            assert!(result.is_ok());
        }
    }

    #[test]
    fn interrupted_probes_can_all_be_replayed() {
        let vars = symbol!("x", "y");
        let calls = Arc::new(AtomicUsize::new(0));
        let samples = Mutex::new(Vec::new());
        let mut r = Function::reconstructor(&Z, vars).interrupt_check({
            let calls = calls.clone();
            move || calls.load(Relaxed) >= 5
        });
        let value = |f: &Zp64, x: &[Element]| f.add(&x[0], &x[1]);
        let result = r.reconstruct(|f, x| {
            let y = value(f, x);
            samples.lock().unwrap().push(ReplaySample::value(
                f.get_prime(),
                x.iter().map(|v| f.from_element(v)).collect::<Vec<_>>(),
                Some(f.from_element(&y)),
            ));
            calls.fetch_add(1, Relaxed);
            Some(y)
        });
        assert_eq!(result, Err(ReconstructionError::Interrupted));
        assert_eq!(calls.load(Relaxed), 5);
        assert_eq!(r.stats().probes, 5);
        let mut resumed = Function::reconstructor(&Z, vars).replay(samples.into_inner().unwrap());
        let result = resumed.reconstruct(|f, x| Some(value(f, x))).unwrap();
        assert_eq!(result, parse!("x+y").to_rational_polynomial(&Q, &Z, vars));
        assert_eq!(resumed.stats().replayed_probes, 5);
        assert_eq!(resumed.stats().unused_replay_samples, 0);
    }
}
