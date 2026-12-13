//! The lifting of one output to Q: the state it carries from prime to prime,
//! stepped one phase at a time by the round driver of [`super`]. Each phase
//! returns an outcome that is committed separately, so that the driver can
//! discard the outcomes of a whole prime for all outputs.
//!
//! # State between primes
//!
//! - `support`: the `(side, exponents)` of the terms of the current image,
//!   numerator (side 0) before denominator (side 1), in term order;
//! - `residues` and `modulus`: per term, the Chinese remainder combination
//!   (symmetric representative) of its coefficient over all primes since the
//!   last reset, and the product `M` of those primes;
//! - `previous_guesses`: the rational reconstruction of each coefficient at the
//!   most recent full pass;
//! - `frozen`: the coefficients assumed known, handed to support reuse at the
//!   next prime;
//! - `factors`, `pending_factors`, `factor_search_done`: a one-shot search for
//!   small univariate factors, which is untried, pending confirmation, then
//!   active or abandoned;
//! - the counters of consecutive failed images, undecided checks and unusable
//!   primes, and the work of this output.
//!
//! # The image phase at a prime `p`
//!
//! 1. Pass on the rest of the output's probe budget. The sample points of the
//!    image are keyed by the seed and the prime (see [`super::super::keys`]),
//!    so they do not depend on the earlier primes. The raw values of the
//!    oracle are scaled by the output's denominator hints (`None` where a hint
//!    vanishes), and with active factors also divided by them (`None` where a
//!    factor vanishes).
//! 2. With `reuse_coefficients`, try support reuse
//!    ([`support_reuse::reconstruct`]). It needs one homogeneous component (a
//!    side and a total degree) whose coefficients are all frozen and whose part
//!    is nonzero modulo `p`, and no frozen coefficient whose denominator
//!    vanishes modulo `p`. The component fixes the scale of each line; the other
//!    coefficients are solved from lines along powers of a random anchor. The
//!    image is verified at fresh points. Its anchor and its verification
//!    points have roles of their own, and the reconstruction that follows a
//!    refuted reuse at the same prime starts with its oracle values, so no
//!    point is probed twice.
//! 3. Otherwise, or when reuse is refuted, reconstruct the image as over `Z_p`
//!    with the settings' method.
//!
//! # Committing an image
//!
//! 1. `ProbeLimit`, `InvalidSettings` and `UnsupportedField` end the lifting
//!    of this output. `DegreeLimit`, `NoValues` and `AttemptLimit` skip the
//!    prime (it may be unusable, e.g. where a coefficient's denominator
//!    vanishes); after [`MAX_CONSECUTIVE_FAILED_IMAGES`] consecutive skips the
//!    lifting fails with `PrimeLimit`.
//! 2. Every image is coprime with a monic denominator, so the residues of one
//!    coefficient are images of the same rational number. For a polynomial
//!    output, an image with a non-constant denominator ends the lifting with
//!    `NotAPolynomial`.
//! 3. A pending factor hypothesis is confirmed by exact division of this
//!    image. Then the lifting switches to the quotient: the state is rebuilt
//!    from the quotients at all primes in the current CRT modulus, this
//!    image is replaced by its quotient, and later oracle values
//!    are divided by the factors.
//! 4. If the support of the image differs from the stored one, restart from
//!    this image (a support reset). Otherwise combine every coefficient by
//!    Chinese remaindering and multiply `M` by `p`.
//! 5. Reconstruct residues with maximal-quotient rational reconstruction.
//!    With adaptive lifting, two identical incomplete passes can lead to a
//!    partial pass (see [`Lifting::defer_guesses`]).
//! 6. Freeze a coefficient when its guess equals the previous one, or when
//!    `|num| * den < M / 2^GUESS_MARGIN_BITS`.
//! 7. If a coefficient has no guess yet, possibly start the factor search
//!    (once, after [`FACTOR_SEARCH_MIN_IMAGES`] successful images, with
//!    `reuse_coefficients` and `reuse_rational_factors`), and wait for the
//!    next prime. See [`content_factors::Factors::discover`] for the search.
//! 8. Otherwise the candidate over Q (with active factors multiplied back)
//!    waits for the verification phase of the round.
//!
//! # The verification phase at a prime `q`
//!
//! The candidate is checked at at most `DRAWS_PER_SAMPLE * verification_points`
//! verification points of `q` (keyed by the seed and `q`, as the final check
//! of an image, so that all outputs check at the same points); each distinct
//! point is one probe of the oracle scaled by the hints, without the factors,
//! and repeated points are skipped. A mismatch, including a pole of the
//! candidate where the oracle has a value, rejects it, and the lifting
//! continues with its state kept. `verification_points` matches accept it. A
//! prime at which a candidate coefficient's denominator vanishes, or the
//! oracle gives too few values to decide, is undecided; after
//! [`MAX_CONSECUTIVE_FAILED_IMAGES`] consecutive undecided primes (not reset
//! by successful images) the lifting fails with `PrimeLimit`.
//!
//! # Unusable primes
//!
//! When the oracle declares the prime of a phase unusable while this output
//! asks for a value, nothing of the phase is committed for it
//! ([`Lifting::note_unusable_prime`]). After an image phase it needs another
//! image; after a verification phase its candidate stays undecided and waits
//! for the next verification phase, skipping the image phase before it. After
//! [`MAX_CONSECUTIVE_UNUSABLE_PRIMES`] such primes in a row, without a
//! committed phase in between, the lifting fails with `PrimeLimit`. The
//! counter belongs to the output, so that whether it reaches the cap does not
//! depend on the primes that other outputs meet.
use super::super::{
    context::{Context, Handover, Verdict},
    driver::{PhaseOutput, reconstruct_in_field},
    hints::Hints,
};
use super::*;
use super::{content_factors::Factors, support_reuse};
use crate::arith;
use crate::domains::{
    Ring, RingOps,
    finite_field::{FiniteFieldCore, ToFiniteField},
    integer::{Integer, Z},
    rational::{Q, Rational, RationalField},
    rational_polynomial::FromNumeratorAndDenominator,
};

/// Consecutive failed prime images, or consecutive verification primes that
/// could not decide on a candidate, after which lifting stops with
/// [`Error::PrimeLimit`].
pub(super) const MAX_CONSECUTIVE_FAILED_IMAGES: usize = 4;
/// A coefficient guess with `|num| * den < M / 2^GUESS_MARGIN_BITS` is frozen
/// before it repeats; a wrong small guess is caught by the checks of the next
/// image (tuned empirically).
const GUESS_MARGIN_BITS: u32 = 32;
/// The factor search runs at most once, after this many successful images
/// (tuned empirically).
const FACTOR_SEARCH_MIN_IMAGES: usize = 3;

/// A candidate over Q, waiting for the verification phase of its round.
struct Candidate {
    confirmations: usize,
    too_many_bad_primes: bool,
    numerator: MultivariatePolynomial<RationalField, u16>,
    denominator: MultivariatePolynomial<RationalField, u16>,
}

/// The image of one output at one prime, found by [`Lifting::image_phase`]
/// and not yet committed: the image, or the failure of this output at the
/// prime.
pub(super) struct ImageOutcome(Result<Fraction>);

/// The check of one output's candidate at one verification prime, found by
/// [`Lifting::verification_phase`] and not yet committed.
pub(super) struct CheckOutcome(Result<Verdict>);

/// What every output learns before the oracle has returned its first value
/// vector, when the number of outputs is still unknown: then the oracle had no
/// value for any output, at any point, so every output would have done the
/// same work as the first one. An output created later starts from this (see
/// [`Lifting::history`]).
#[derive(Clone, Default)]
pub(super) struct History {
    stats: ReconstructionStats,
    failed_images: usize,
    consecutive_unusable: usize,
    unused: usize,
}

/// The lifting of one output to Q (see the module documentation).
pub(super) struct Lifting {
    variables: Arc<Vec<PolyVariable>>,
    /// The settings of this output; its `max_probes` is the budget of all its
    /// phases together.
    settings: Settings,
    /// The denominator hints of this output; its values are scaled by their
    /// image modulo each prime.
    hints: Hints<IntegerRing>,
    support: Vec<(usize, Vec<u16>)>,
    residues: Vec<Integer>,
    modulus: Integer,
    previous_guesses: Vec<Option<Rational>>,
    /// The last two full passes agreed and still lack coefficients.
    stalled: bool,
    frozen: Vec<Option<Rational>>,
    factors: Option<Factors>,
    pending_factors: Option<Factors>,
    /// Prime factors of the current CRT modulus, used to recover its images.
    crt_primes: Vec<u64>,
    factor_search_done: bool,
    failed_images: usize,
    /// Successful images do not reset this: an oracle without values at the
    /// verification primes would otherwise loop forever.
    undecided_checks: usize,
    /// The unusable primes since the last committed phase.
    consecutive_unusable: usize,
    /// The candidate of the current round, until its check is committed. An
    /// unusable verification prime leaves it in place for the next one.
    candidate: Option<Candidate>,
    /// The result, once the lifting has ended.
    result: Option<Result<RationalPolynomial<IntegerRing, u16>>>,
    /// The work of this output; its primes are those at which it used a
    /// point.
    stats: ReconstructionStats,
    /// The points that this output announced in earlier phases and never
    /// used (see [`Handover`]).
    unused: usize,
}

impl Lifting {
    /// The lifting of a function in `variables` with `settings`, whose values
    /// are scaled by `hints`, after the work of `history`: the default one
    /// before the first prime.
    pub(super) fn new(
        variables: Arc<Vec<PolyVariable>>,
        settings: Settings,
        hints: Hints<IntegerRing>,
        history: History,
    ) -> Self {
        let History {
            stats,
            failed_images,
            consecutive_unusable,
            unused,
        } = history;
        Self {
            variables,
            settings,
            hints,
            support: Vec::new(),
            residues: Vec::new(),
            modulus: Integer::one(),
            previous_guesses: Vec::new(),
            stalled: false,
            frozen: Vec::new(),
            factors: None,
            pending_factors: None,
            crt_primes: Vec::new(),
            factor_search_done: false,
            failed_images,
            undecided_checks: 0,
            consecutive_unusable,
            candidate: None,
            result: None,
            stats,
            unused,
        }
    }

    /// The work of this output so far, for an output created before the
    /// oracle has returned a value vector (see [`History`]). Such an output
    /// has seen no value, so the rest of its state is still that of a new
    /// one.
    pub(super) fn history(&self) -> History {
        debug_assert!(self.support.is_empty() && self.candidate.is_none());
        History {
            stats: self.stats.clone(),
            failed_images: self.failed_images,
            consecutive_unusable: self.consecutive_unusable,
            unused: self.unused,
        }
    }

    /// Whether the lifting still needs primes.
    pub(super) fn is_running(&self) -> bool {
        self.result.is_none()
    }

    /// Whether a candidate waits for a verification phase: the candidate of
    /// the image of this round, or one still undecided after an unusable
    /// verification prime.
    pub(super) fn has_candidate(&self) -> bool {
        self.candidate.is_some()
    }

    /// The points that this output has used so far.
    pub(super) fn probes(&self) -> usize {
        self.stats.probes
    }

    /// End the lifting with `error` unless it has already ended, for example
    /// when the session runs out of primes.
    pub(super) fn finish(&mut self, error: Error) {
        if self.result.is_none() {
            self.candidate = None;
            self.result = Some(Err(error));
        }
    }

    /// Record that the oracle declared the prime of a phase unusable when this
    /// output asked for a value there: the outcome of the phase is discarded,
    /// and after [`MAX_CONSECUTIVE_UNUSABLE_PRIMES`] such primes in a row the
    /// lifting fails with `PrimeLimit`.
    pub(super) fn note_unusable_prime(&mut self) {
        self.stats.unusable_primes += 1;
        self.consecutive_unusable += 1;
        if self.consecutive_unusable >= MAX_CONSECUTIVE_UNUSABLE_PRIMES {
            self.finish(Error::PrimeLimit);
        }
    }

    /// The result, once the lifting has ended.
    pub(super) fn result(&self) -> Option<&Result<RationalPolynomial<IntegerRing, u16>>> {
        self.result.as_ref()
    }

    /// The work of this output so far.
    pub(super) fn stats(&self) -> &ReconstructionStats {
        &self.stats
    }

    /// The result, or `None` when the session ended before this output, and
    /// the work of this output.
    pub(super) fn into_parts(
        self,
    ) -> (
        Option<Result<RationalPolynomial<IntegerRing, u16>>>,
        ReconstructionStats,
    ) {
        (self.result, self.stats)
    }

    /// The rest of the probe budget of this output.
    fn remaining_probes(&self) -> Option<usize> {
        self.settings
            .max_probes
            .map(|max| max.saturating_sub(self.stats.probes))
    }

    /// The image phase at the prime of `field` (see the module
    /// documentation), with the raw oracle values of this output at this
    /// prime from `black_box`. The work is added to the stats of this output.
    /// Fails only with an error that ends the whole session; a failure of
    /// this output is part of the outcome.
    pub(super) fn image_phase(
        &mut self,
        field: &Zp64,
        black_box: &mut dyn OutputOracle,
    ) -> Result<ImageOutcome> {
        debug_assert!(self.is_running() && !self.has_candidate());
        let probes = self.stats.probes;
        let image = self.image(field, black_box);
        self.stats.note_prime(field.get_prime(), probes);
        match image {
            Err(error) if error.ends_session() => Err(error),
            image => Ok(ImageOutcome(image)),
        }
    }

    fn image(&mut self, field: &Zp64, black_box: &mut dyn OutputOracle) -> Result<Fraction> {
        let mut settings = self.settings.clone();
        // The probe budget is shared by all primes.
        settings.max_probes = self.remaining_probes();
        if settings.max_probes == Some(0) {
            return Err(Error::ProbeLimit);
        }
        let hints = self.hints.image(field);
        let modular_factors = self.factors.as_ref().map(|factors| factors.modular(field));
        let mut oracle = Mapped::new(black_box, |f, p, value| {
            let raw = hints.scale_value(f, p, value)?;
            if let Some([numerator, denominator]) = &modular_factors {
                let n = numerator.replace_all(p);
                let d = denominator.replace_all(p);
                (!f.is_zero(&n) && !f.is_zero(&d)).then(|| arith!(f, &(&raw * &d) / &n))
            } else {
                Some(raw)
            }
        });
        // The oracle values at this prime and the points announced there.
        let mut handover = Handover::new(self.unused);
        let image = self.image_with(field, &mut settings, &mut oracle, &mut handover);
        self.unused = handover.unused();
        image
    }

    /// The rest of [`Self::image`], with the work at this prime left in
    /// `handover`.
    fn image_with(
        &mut self,
        field: &Zp64,
        settings: &mut Settings,
        oracle: &mut dyn OutputOracle,
        handover: &mut Handover,
    ) -> Result<Fraction> {
        let reused = settings
            .reuse_coefficients
            .then(|| {
                support_reuse::reconstruct(
                    Polynomial::new(field, None, self.variables.clone()),
                    oracle,
                    settings,
                    &self.support,
                    &self.frozen,
                    handover,
                    &mut self.stats,
                )
            })
            .flatten();
        match reused {
            Some(Ok(image)) => {
                self.stats.support_reuses += 1;
                Ok(image)
            }
            Some(Err(error)) if !error.is_retryable() => Err(error),
            attempt => {
                if attempt.is_some() {
                    self.stats.support_fallbacks += 1;
                }
                // The probes of a refuted reuse count.
                settings.max_probes = self.remaining_probes();
                if settings.max_probes == Some(0) {
                    return Err(Error::ProbeLimit);
                }
                reconstruct_in_field(
                    field,
                    self.variables.clone(),
                    oracle,
                    settings,
                    handover,
                    &mut self.stats,
                )
            }
        }
    }

    /// Commit the outcome of an image phase (see the module documentation):
    /// a failure ends the lifting or skips the prime, and an image updates the
    /// state and may give a candidate for the verification phase.
    pub(super) fn commit_image(&mut self, ImageOutcome(image): ImageOutcome) {
        self.consecutive_unusable = 0;
        let image = match image {
            Ok(image) => {
                self.failed_images = 0;
                image
            }
            // This prime may be unusable, e.g. where a coefficient's denominator
            // vanishes. Try another one, but not indefinitely.
            Err(Error::DegreeLimit | Error::NoValues | Error::AttemptLimit) => {
                self.failed_images += 1;
                if self.failed_images >= MAX_CONSECUTIVE_FAILED_IMAGES {
                    self.result = Some(Err(Error::PrimeLimit));
                }
                return;
            }
            Err(error) => {
                self.result = Some(Err(error));
                return;
            }
        };
        if let Err(error) = self.lift(image) {
            self.result = Some(Err(error));
        }
    }

    /// Recover the images already combined into the current CRT residues,
    /// then divide them by the proposed factors without probing the oracle.
    fn reduced_crt_images(&self, factors: &Factors) -> Option<Vec<Fraction>> {
        self.crt_primes
            .iter()
            .map(|&prime| {
                let field = Zp64::new(prime);
                let numerator = Polynomial::new(&field, None, self.variables.clone());
                let mut sides = [numerator.zero(), numerator];
                for ((side, exponents), residue) in self.support.iter().zip(&self.residues) {
                    sides[*side].append_monomial_back(residue.to_finite_field(&field), exponents);
                }
                let [numerator, denominator] = sides;
                factors.reduce(&Fraction {
                    numerator,
                    denominator,
                })
            })
            .collect()
    }

    /// Update the coefficient residues, restarting the CRT on a support change.
    fn combine_image(&mut self, image: &Fraction) {
        let prime = image.numerator.ring().get_prime();
        let image_support = support_of(image);
        let cs = residues_of(image);
        if image_support != self.support {
            self.stats.support_resets += usize::from(!self.support.is_empty());
            self.support = image_support;
            self.previous_guesses.clear();
            self.stalled = false;
            self.frozen.clear();
            self.residues = cs;
            self.modulus = prime.into();
            self.crt_primes.clear();
        } else {
            let p = Integer::from(prime);
            for (residue, c) in self.residues.iter_mut().zip(cs) {
                *residue =
                    Integer::chinese_remainder(c, residue.clone(), p.clone(), self.modulus.clone());
            }
            self.modulus *= &p;
        }
        self.crt_primes.push(prime);
    }

    /// A single failed reconstruction rules out a complete candidate at
    /// this modulus. Rotate through the unresolved coefficients so that a
    /// newly recoverable group can prompt a full pass even if other groups
    /// need many more primes. Every success resumes the full search.
    fn defer_guesses(&self, image: &Fraction) -> bool {
        // Eight bounds the delay in revisiting an individual coefficient
        // while avoiding most Euclidean algorithms during a long stall.
        const STRIDE: usize = 8;
        let offset = self.crt_primes.len() % STRIDE;
        let field = image.numerator.ring();
        let coefficients = image
            .numerator
            .coefficients
            .iter()
            .chain(&image.denominator.coefficients);
        let mut unknowns = 0;
        let mut tested = false;
        for ((known, residue), value) in self.frozen.iter().zip(&self.residues).zip(coefficients) {
            if let Some(c) = known {
                // A rejected reuse can yield a different coefficient on
                // the same support. Never carry a refuted guess forward.
                let den = c.denominator_ref().to_finite_field(field);
                if field.is_zero(&den)
                    || field.mul(value, &den) != c.numerator_ref().to_finite_field(field)
                {
                    return false;
                }
            } else {
                if unknowns % STRIDE == offset {
                    tested = true;
                    if Rational::maximal_quotient_reconstruction(residue, &self.modulus, None)
                        .is_ok()
                    {
                        return false;
                    }
                }
                unknowns += 1;
            }
        }
        tested
    }

    /// Combine a successful image with the earlier ones, and set the candidate
    /// when every coefficient has a guess.
    fn lift(&mut self, mut image: Fraction) -> Result<()> {
        self.stats.successful_images += 1;
        // A polynomial over Q reduces to a polynomial modulo every prime at
        // which the oracle has values.
        if self.settings.polynomial && !image.denominator.is_constant() {
            return Err(Error::NotAPolynomial);
        }
        if let Some(candidate) = self.pending_factors.take()
            && let Some(reduced) = candidate.reduce(&image)
            && let Some(previous) = self.reduced_crt_images(&candidate)
        {
            // Switch representations only after exact division succeeds at
            // every retained prime and at this independent confirmation prime.
            self.support.clear();
            for quotient in previous {
                self.combine_image(&quotient);
            }
            image = reduced;
            self.factors = Some(candidate);
            self.stats.factor_reductions += 1;
        }
        self.combine_image(&image);
        if self.stalled && !self.settings.bad_prime_recovery && self.defer_guesses(&image) {
            return Ok(());
        }
        let modulus = &self.modulus;
        let reconstruct =
            |r: &Integer| Rational::maximal_quotient_reconstruction(r, modulus, None).ok();
        let guesses: Vec<_> =
            if self.settings.reuse_coefficients || self.settings.bad_prime_recovery {
                self.residues.iter().map(reconstruct).collect()
            } else {
                // Without coefficient reuse, nothing is gained from partial
                // guesses; wait until every coefficient has one.
                let Some(cs) = self
                    .residues
                    .iter()
                    .map(reconstruct)
                    .collect::<Option<Vec<_>>>()
                else {
                    return Ok(());
                };
                cs.into_iter().map(Some).collect()
            };
        // A size margin lets small coefficients be reused before they repeat.
        // Every image built from them is checked at fresh points, and a refuted
        // reuse falls back to ordinary reconstruction.
        let guess_bound = self
            .modulus
            .quot_rem(&Integer::from(1u64 << GUESS_MARGIN_BITS))
            .0;
        self.frozen = guesses
            .iter()
            .enumerate()
            .map(|(i, c)| {
                if c.is_some()
                    && (self.previous_guesses.get(i) == Some(c)
                        || c.as_ref().is_some_and(|c| {
                            c.numerator_ref().abs() * c.denominator_ref() < guess_bound
                        }))
                {
                    c.clone()
                } else {
                    None
                }
            })
            .collect();
        // Only skip after the factor search has had its opportunity and
        // every previous guess has repeated (hence is frozen).
        self.stalled = self.settings.adaptive_lifting
            && self.settings.reuse_coefficients
            && self.crt_primes.len() >= FACTOR_SEARCH_MIN_IMAGES
            && guesses.iter().any(Option::is_none)
            && self.previous_guesses == guesses;
        self.previous_guesses = guesses.clone();
        let candidate = guesses
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .map(|cs| (cs, false))
            .or_else(|| {
                if self.settings.bad_prime_recovery {
                    recover(&self.residues, &self.modulus, &self.crt_primes)
                } else {
                    None
                }
            });
        let Some((coefficients, too_many_bad_primes)) = candidate else {
            if self.settings.reuse_coefficients
                && self.settings.reuse_rational_factors
                && !self.factor_search_done
                && self.stats.successful_images >= FACTOR_SEARCH_MIN_IMAGES
            {
                self.factor_search_done = true;
                self.pending_factors = Factors::discover(&image);
                self.stats.factor_hypotheses += usize::from(self.pending_factors.is_some());
            }
            return Ok(());
        };
        let mut numerator = MultivariatePolynomial::<_, u16>::new(&Q, None, self.variables.clone());
        let mut denominator = numerator.zero();
        for ((side, ex), c) in self.support.iter().zip(coefficients) {
            if *side == 0 {
                numerator.append_monomial(c, ex);
            } else {
                denominator.append_monomial(c, ex);
            }
        }
        if let Some(factors) = &self.factors {
            factors.restore(&mut numerator, &mut denominator);
        }
        self.candidate = Some(Candidate {
            confirmations: 0,
            too_many_bad_primes,
            numerator,
            denominator,
        });
        Ok(())
    }

    /// The verification phase of the candidate at the prime of `field` (see
    /// the module documentation), with the raw oracle values of this output
    /// at this prime from `black_box`. The work is added to the stats of this
    /// output. Fails only with an error that ends the whole session; a
    /// failure of this output is part of the outcome.
    pub(super) fn verification_phase(
        &mut self,
        field: &Zp64,
        black_box: &mut dyn OutputOracle,
    ) -> Result<CheckOutcome> {
        let probes = self.stats.probes;
        let verdict = self.check(field, black_box);
        self.stats.note_prime(field.get_prime(), probes);
        match verdict {
            Err(error) if error.ends_session() => Err(error),
            verdict => Ok(CheckOutcome(verdict)),
        }
    }

    fn check(&mut self, field: &Zp64, black_box: &mut dyn OutputOracle) -> Result<Verdict> {
        let candidate = self
            .candidate
            .as_ref()
            .expect("the verification phase needs a candidate");
        // Avoid attempting to invert coefficient denominators divisible by p.
        if candidate
            .numerator
            .coefficients
            .iter()
            .chain(&candidate.denominator.coefficients)
            .any(|c| field.is_zero(&c.denominator_ref().to_finite_field(field)))
        {
            return Ok(Verdict::Undecided);
        }
        let modular = Fraction {
            numerator: candidate
                .numerator
                .map_coeff(|c| c.to_finite_field(field), field.clone()),
            denominator: candidate
                .denominator
                .map_coeff(|c| c.to_finite_field(field), field.clone()),
        };
        // The check runs in a context of its own at this prime, with the rest
        // of the probe budget: it probes the raw oracle (without the factors)
        // at the verification points of the prime, which no image used, and
        // its probes and poles are added to the counters like those of an
        // image. A check has no degree bound; the context needs one anyway.
        let mut settings = self.settings.clone();
        settings.max_probes = self.remaining_probes();
        let template = Polynomial::new(field, None, self.variables.clone());
        let degree_bound = settings.starting_degree_bound();
        let hints = self.hints.image(field);
        let mut hinted = Mapped::new(black_box, |f, p, value| hints.scale_value(f, p, value));
        let mut ctx = Context::new(
            field.clone(),
            template,
            &mut hinted,
            &settings,
            degree_bound,
        );
        let mut handover = Handover::new(self.unused);
        ctx.resume(&mut handover);
        let verdict = ctx.check_at(&modular, ctx.verification_key());
        if matches!(verdict, Ok(Verdict::Agrees)) {
            ctx.note_success();
        }
        ctx.handover(&mut handover);
        self.unused = handover.unused();
        self.stats.add_image(&ctx.stats);
        verdict
    }

    /// Keep an agreeing candidate until it has enough confirmations.
    /// A refuted one is dropped and the lifting continues, and an
    /// undecided one counts towards the limit of undecided checks.
    pub(super) fn commit_check(&mut self, CheckOutcome(verdict): CheckOutcome) {
        self.consecutive_unusable = 0;
        let mut candidate = self
            .candidate
            .take()
            .expect("a check is committed for a candidate");
        match verdict {
            Ok(Verdict::Agrees) => {
                self.undecided_checks = 0;
                candidate.confirmations += 1;
                if candidate.confirmations < self.settings.verification_primes {
                    self.candidate = Some(candidate);
                    return;
                }
                if candidate.too_many_bad_primes {
                    self.finish(Error::BadPrimeLimit);
                    return;
                }
                self.result = Some(Ok(RationalPolynomial::from_num_den(
                    candidate.numerator,
                    candidate.denominator,
                    &Z,
                    true,
                )));
            }
            Ok(Verdict::Refuted) => self.undecided_checks = 0,
            Ok(Verdict::Undecided) => {
                self.undecided_checks += 1;
                if self.undecided_checks >= MAX_CONSECUTIVE_FAILED_IMAGES {
                    self.result = Some(Err(Error::PrimeLimit));
                }
            }
            Err(error) => self.result = Some(Err(error)),
        }
    }
}

impl PhaseOutput for Lifting {
    type Mark = (ReconstructionStats, usize);

    /// A phase changes only the work of a lifting, its statistics and its
    /// unused points; the rest changes when its outcome is committed, after
    /// the phase.
    fn mark(&self) -> Self::Mark {
        (self.stats.clone(), self.unused)
    }

    fn restore(&mut self, (stats, unused): Self::Mark) {
        self.stats = stats;
        self.unused = unused;
    }
}

/// The `(side, exponents)` of the terms of `image`, numerator (side 0) before
/// denominator (side 1), in term order.
fn support_of(image: &Fraction) -> Vec<(usize, Vec<u16>)> {
    [&image.numerator, &image.denominator]
        .into_iter()
        .enumerate()
        .flat_map(|(side, p)| p.into_iter().map(move |m| (side, m.exponents.to_vec())))
        .collect()
}

/// The coefficients of `image` as integers, in the order of [`support_of`].
fn residues_of(image: &Fraction) -> Vec<Integer> {
    let field = image.numerator.ring();
    image
        .numerator
        .coefficients
        .iter()
        .chain(&image.denominator.coefficients)
        .map(|c| Integer::from(field.from_element(c)))
        .collect()
}
