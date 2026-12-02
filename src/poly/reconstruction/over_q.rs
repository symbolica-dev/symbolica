//! Lifting finite-field reconstructions to Q: images modulo several primes are
//! combined by Chinese remaindering, and each coefficient is recovered by
//! maximal-quotient rational reconstruction (Monagan, ISSAC 2004).
//!
//! # Contract
//!
//! For every prime field the lifting hands it, the oracle returns the value
//! modulo `p` of one fixed rational function `f` in `Q(x_1..x_n)`; `Ok(None)`
//! where there is no value, `Err` to abort. The result is `f = N/D` with `N`
//! and `D` in `Z[x]`, coprime, without a common integer content and with a
//! positive leading denominator coefficient: Symbolica's canonical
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
//! primes above [`IMAGE_PRIME_START`]. Candidates are verified at primes above
//! [`VERIFICATION_PRIME_START`] that never served as an image, so that the
//! checks never consume smooth primes. Every prime, verification primes
//! included, counts towards `max_primes`.
//!
//! # State between primes
//!
//! - `support`: the `(side, exponents)` of the terms of the current image,
//!   numerator (side 0) before denominator (side 1), in term order;
//! - `residues` and `modulus`: per term, the Chinese remainder combination
//!   (symmetric representative) of its coefficient over all primes since the
//!   last reset, and the product `M` of those primes;
//! - `previous_guesses`: the rational reconstruction of each coefficient at the
//!   previous modulus;
//! - `frozen`: the coefficients assumed known, handed to support reuse at the
//!   next prime;
//! - `factors`, `pending_factors`, `factor_search_done`: a one-shot search for
//!   small univariate factors, which is untried, pending confirmation, then
//!   active or abandoned.
//!
//! # One prime
//!
//! 1. Draw the next prime; fail with `PrimeLimit` when `max_primes` is reached
//!    or the source is exhausted. Derive a fresh seed for the image and pass
//!    on the rest of the total probe budget. With active factors, the oracle
//!    is wrapped to divide them out (`None` where a factor vanishes).
//! 2. With `reuse_coefficients`, try support reuse
//!    ([`support_reuse::reconstruct`]). It needs one homogeneous component (a
//!    side and a total degree) whose coefficients are all frozen and whose part
//!    is nonzero modulo `p`, and no frozen coefficient whose denominator
//!    vanishes modulo `p`. The component fixes the scale of each line; the other
//!    coefficients are solved from lines along powers of a random anchor. The
//!    image is verified at fresh points.
//! 3. Otherwise, or when reuse is refuted, reconstruct the image as over `Z_p`
//!    with the settings' method. `Oracle`, `ResourceLimit`, `InvalidSettings`,
//!    `UnsupportedField` and `ProbeLimit` end the lifting. `DegreeLimit`,
//!    `NoValues` and `AttemptLimit` skip the prime (it may be unusable, e.g.
//!    where a coefficient's denominator vanishes); after
//!    [`MAX_CONSECUTIVE_FAILED_IMAGES`] consecutive skips the lifting fails
//!    with `PrimeLimit`.
//! 4. Every image is coprime with a monic denominator, so the residues of one
//!    coefficient are images of the same rational number. For a polynomial
//!    output, an image with a non-constant denominator ends the lifting with
//!    `NotAPolynomial`.
//! 5. A pending factor hypothesis is confirmed by exact division of this
//!    image. Then the lifting switches to the quotient: the state is rebuilt
//!    from the quotient of the discovery image alone (earlier CRT work is
//!    dropped), this image is replaced by its quotient, and later oracle values
//!    are divided by the factors.
//! 6. If the support of the image differs from the stored one, restart from
//!    this image (a support reset). Otherwise combine every coefficient by
//!    Chinese remaindering and multiply `M` by `p`.
//! 7. Reconstruct every residue with maximal-quotient rational reconstruction.
//! 8. Freeze a coefficient when its guess equals the previous one, or when
//!    `|num| * den < M / 2^GUESS_MARGIN_BITS`.
//! 9. If a coefficient has no guess yet, possibly start the factor search
//!    (once, after [`FACTOR_SEARCH_MIN_IMAGES`] successful images, with
//!    `reuse_coefficients` and `reuse_rational_factors`), and go to the next
//!    prime. See [`content_factors::Factors::discover`] for the search.
//! 10. Otherwise build the candidate over Q (with active factors multiplied
//!     back) and check it at a fresh verification prime: up to
//!     `DRAWS_PER_SAMPLE * verification_points` random draws; each distinct
//!     point is one probe of the raw oracle, and repeated points are skipped.
//!     A mismatch, including a pole of the candidate where the oracle has a
//!     value, rejects it, and the lifting continues with its state kept.
//!     `verification_points` matches accept it.
//!     A prime at which a candidate coefficient's denominator vanishes, or the
//!     oracle gives too few values to decide, is undecided; after
//!     [`MAX_CONSECUTIVE_FAILED_IMAGES`] consecutive undecided primes (not
//!     reset by successful images) the lifting fails with `PrimeLimit`.
//!
//! # Termination
//!
//! The lifting ends with the result, a fatal error, `ProbeLimit` (the budget
//! is shared by all primes and the checks), a resource limit, or `PrimeLimit`:
//! `max_primes` reached, the smooth primes exhausted, or too many consecutive
//! failed images or undecided checks. An oracle whose images at different
//! primes are not reductions of one function over Q never gives a stable
//! candidate and is only stopped by these limits.
//!
//! # Heuristics
//!
//! The guess margin, the factor-search thresholds and the factor acceptance
//! threshold are tuned empirically; their constants are in this module and in
//! [`content_factors`]. A support mismatch always restarts from the newest
//! image, even after several agreeing ones.
use super::*;
use super::{
    context::{DRAWS_PER_SAMPLE, evaluate},
    driver::reconstruct_in_field,
};
use crate::{
    domains::{
        Field, Ring, RingOps,
        finite_field::{FiniteFieldCore, PrimeIteratorU64, ToFiniteField},
        integer::{Integer, IntegerRing, Z},
        rational::{Q, Rational},
        rational_polynomial::FromNumeratorAndDenominator,
    },
    utils::resources,
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::collections::HashSet;

mod content_factors;
mod support_reuse;

/// Consecutive failed prime images, or consecutive verification primes that
/// could not decide on a candidate, after which lifting stops with
/// [`ReconstructionError::PrimeLimit`].
const MAX_CONSECUTIVE_FAILED_IMAGES: usize = 4;
/// The methods other than the BMA ones reconstruct images modulo the
/// consecutive primes above this bound.
const IMAGE_PRIME_START: u64 = 1 << 61;
/// Candidates are verified modulo primes above this bound.
const VERIFICATION_PRIME_START: u64 = 1 << 62;
/// A coefficient guess with `|num| * den < M / 2^GUESS_MARGIN_BITS` is frozen
/// before it repeats; a wrong small guess is caught by the checks of the next
/// image (tuned empirically).
const GUESS_MARGIN_BITS: u32 = 32;
/// The factor search runs at most once, after this many successful images
/// (tuned empirically).
const FACTOR_SEARCH_MIN_IMAGES: usize = 3;
/// Salt of the random stream of the lifting (ASCII "crt").
const CRT_SEED_SALT: u64 = 0x637274;

/// Lift the images of the oracle to a function over Q, within the resource scope
/// of the call. The settings have been validated. The work is added to `stats`,
/// also on errors.
pub(super) fn reconstruct(
    variables: Arc<Vec<PolyVariable>>,
    black_box: &mut BlackBox<'_>,
    settings: &Settings,
    stats: &mut ReconstructionStats,
) -> Result<RationalPolynomial<IntegerRing, u16>> {
    let automatic = settings.method == ReconstructionMethod::Automatic;
    let smooth_primes = if settings.method.uses_bma() {
        Some(super::bma::image_primes(variables.len(), settings)?)
    } else if automatic && (settings.polynomial || settings.hinted) {
        super::bma::automatic_image_primes(variables.len(), settings)
    } else {
        None
    };
    let mut primes: Box<dyn Iterator<Item = u64>> = match smooth_primes {
        // A hinted rational function is reconstructed at the smooth primes,
        // where `Automatic` can probe for a polynomial, and then at the primes
        // of the rational methods, so that the primes do not run out.
        Some(smooth) if settings.hinted && !settings.method.uses_bma() => {
            let rest = PrimeIteratorU64::new(IMAGE_PRIME_START);
            let used: HashSet<u64> = smooth.iter().copied().collect();
            Box::new(
                smooth
                    .into_iter()
                    .chain(rest.filter(move |p| !used.contains(p))),
            )
        }
        Some(primes) => Box::new(primes.into_iter()),
        None => Box::new(PrimeIteratorU64::new(IMAGE_PRIME_START)),
    };
    // Checks use large primes that never served as an image, so that they
    // never consume the smooth primes of the BMA methods.
    let mut verification_primes = PrimeIteratorU64::new(VERIFICATION_PRIME_START);
    let mut image_primes = HashSet::new();
    let mut failed_images = 0;
    // Successful images do not reset this: an oracle without values at the
    // verification primes would otherwise loop forever.
    let mut undecided_checks = 0;
    let mut support = Vec::new();
    let mut previous_guesses: Vec<Option<Rational>> = Vec::new();
    let mut frozen: Vec<Option<Rational>> = Vec::new();
    let mut residues: Vec<Integer> = Vec::new();
    let mut modulus = Integer::one();
    let mut factors: Option<content_factors::Factors> = None;
    let mut pending_factors: Option<(content_factors::Factors, Fraction)> = None;
    let mut factor_search_done = false;
    let mut rng = StdRng::seed_from_u64(settings.seed ^ CRT_SEED_SALT);
    loop {
        resources::checkpoint()?;
        if settings.max_primes.is_some_and(|max| stats.primes >= max) {
            return Err(Error::PrimeLimit);
        }
        let prime = primes.next().ok_or(Error::PrimeLimit)?;
        image_primes.insert(prime);
        stats.primes += 1;
        let field = Zp64::new(prime);
        let mut image_settings = settings.clone();
        image_settings.seed = rng.random();
        // The probe budget is shared by all primes.
        let remaining = |used: usize| settings.max_probes.map(|max| max.saturating_sub(used));
        image_settings.max_probes = remaining(stats.probes);
        if image_settings.max_probes == Some(0) {
            return Err(Error::ProbeLimit);
        }
        let modular_factors = factors.as_ref().map(|factors| factors.modular(&field));
        let mut oracle = |f: &Zp64, p: &[Element]| {
            let Some(raw) = black_box(f, p)? else {
                return Ok(None);
            };
            Ok(if let Some([numerator, denominator]) = &modular_factors {
                let n = numerator.replace_all(p);
                let d = denominator.replace_all(p);
                (!f.is_zero(&n) && !f.is_zero(&d)).then(|| f.div(&f.mul(&raw, &d), &n))
            } else {
                Some(raw)
            })
        };
        let reused = settings
            .reuse_coefficients
            .then(|| {
                support_reuse::reconstruct(
                    field.clone(),
                    variables.clone(),
                    &mut oracle,
                    &image_settings,
                    &support,
                    &frozen,
                    stats,
                )
            })
            .flatten();
        let image = match reused {
            Some(Ok(image)) => {
                stats.support_reuses += 1;
                Ok(image)
            }
            Some(Err(error)) if !error.is_retryable() => return Err(error),
            attempt => {
                if attempt.is_some() {
                    stats.support_fallbacks += 1;
                    image_settings.seed = rng.random();
                }
                // The probes of a refuted reuse count.
                image_settings.max_probes = remaining(stats.probes);
                if image_settings.max_probes == Some(0) {
                    return Err(Error::ProbeLimit);
                }
                reconstruct_in_field(
                    &field,
                    variables.clone(),
                    &mut oracle,
                    &image_settings,
                    stats,
                )
            }
        };
        let mut image = match image {
            Ok(image) => {
                failed_images = 0;
                image
            }
            // This prime may be unusable, e.g. where a coefficient's denominator
            // vanishes. Try another one, but not indefinitely.
            Err(Error::DegreeLimit | Error::NoValues | Error::AttemptLimit) => {
                failed_images += 1;
                if failed_images >= MAX_CONSECUTIVE_FAILED_IMAGES {
                    return Err(Error::PrimeLimit);
                }
                continue;
            }
            Err(error) => return Err(error),
        };
        stats.successful_images += 1;
        // A polynomial over Q reduces to a polynomial modulo every prime at
        // which the oracle has values.
        if settings.polynomial && !image.denominator.is_constant() {
            return Err(Error::NotAPolynomial);
        }
        if let Some((candidate, previous)) = pending_factors.take() {
            // A second independently reconstructed prime image must be
            // divisible by the same integer factors. Retain the previous
            // quotient image so confirmation does not discard its CRT work.
            if let Some(reduced) = candidate.reduce(&image) {
                let previous = candidate
                    .reduce(&previous)
                    .expect("candidate divided its discovery image");
                support = [&previous.numerator, &previous.denominator]
                    .into_iter()
                    .enumerate()
                    .flat_map(|(side, p)| p.into_iter().map(move |m| (side, m.exponents.to_vec())))
                    .collect();
                let previous_field = previous.numerator.ring();
                residues = previous
                    .numerator
                    .coefficients
                    .iter()
                    .chain(&previous.denominator.coefficients)
                    .map(|c| Integer::from(previous_field.from_element(c)))
                    .collect();
                modulus = previous_field.get_prime().into();
                previous_guesses.clear();
                frozen.clear();
                image = reduced;
                factors = Some(candidate);
                stats.factor_reductions += 1;
            }
        }
        let image_support: Vec<_> = [&image.numerator, &image.denominator]
            .into_iter()
            .enumerate()
            .flat_map(|(side, p)| p.into_iter().map(move |m| (side, m.exponents.to_vec())))
            .collect();
        let cs: Vec<_> = image
            .numerator
            .coefficients
            .iter()
            .chain(&image.denominator.coefficients)
            .map(|c| Integer::from(field.from_element(c)))
            .collect();
        if image_support != support {
            stats.support_resets += usize::from(!support.is_empty());
            support = image_support;
            previous_guesses.clear();
            frozen.clear();
            residues = cs;
            modulus = prime.into();
        } else {
            let p = Integer::from(prime);
            for (residue, c) in residues.iter_mut().zip(cs) {
                *residue =
                    Integer::chinese_remainder(c, residue.clone(), p.clone(), modulus.clone());
            }
            modulus *= &p;
        }
        let reconstruct =
            |r: &Integer| Rational::maximal_quotient_reconstruction(r, &modulus, None).ok();
        let guesses: Vec<_> = if settings.reuse_coefficients {
            residues.iter().map(reconstruct).collect()
        } else {
            // Without coefficient reuse, nothing is gained from partial
            // guesses; wait until every coefficient has one.
            let Some(cs) = residues.iter().map(reconstruct).collect::<Option<Vec<_>>>() else {
                continue;
            };
            cs.into_iter().map(Some).collect()
        };
        // A size margin lets small coefficients be reused before they repeat.
        // Every image built from them is checked at fresh points, and a refuted
        // reuse falls back to ordinary reconstruction.
        let guess_bound = modulus
            .quot_rem(&Integer::from(1u64 << GUESS_MARGIN_BITS))
            .0;
        frozen = guesses
            .iter()
            .enumerate()
            .map(|(i, c)| {
                if c.is_some()
                    && (previous_guesses.get(i) == Some(c)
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
        previous_guesses = guesses.clone();
        let Some(coefficients) = guesses.into_iter().collect::<Option<Vec<_>>>() else {
            if settings.reuse_coefficients
                && settings.reuse_rational_factors
                && !factor_search_done
                && stats.successful_images >= FACTOR_SEARCH_MIN_IMAGES
            {
                factor_search_done = true;
                pending_factors =
                    content_factors::Factors::discover(&image).map(|candidate| (candidate, image));
                stats.factor_hypotheses += usize::from(pending_factors.is_some());
            }
            continue;
        };
        if settings.max_primes.is_some_and(|max| stats.primes >= max) {
            return Err(Error::PrimeLimit);
        }
        let mut numerator = MultivariatePolynomial::<_, u16>::new(&Q, None, variables.clone());
        let mut denominator = numerator.zero();
        for ((side, ex), c) in support.iter().zip(coefficients) {
            if *side == 0 {
                numerator.append_monomial(c, ex);
            } else {
                denominator.append_monomial(c, ex);
            }
        }
        if let Some(factors) = &factors {
            factors.restore(&mut numerator, &mut denominator);
        }
        let prime = loop {
            let prime = verification_primes.next().ok_or(Error::PrimeLimit)?;
            if !image_primes.contains(&prime) {
                break prime;
            }
        };
        stats.primes += 1;
        let field = Zp64::new(prime);
        // Avoid attempting to invert coefficient denominators divisible by p.
        if numerator
            .coefficients
            .iter()
            .chain(&denominator.coefficients)
            .any(|c| field.is_zero(&c.denominator_ref().to_finite_field(&field)))
        {
            undecided_checks += 1;
            if undecided_checks >= MAX_CONSECUTIVE_FAILED_IMAGES {
                return Err(Error::PrimeLimit);
            }
            continue;
        }
        let modular = Fraction {
            numerator: numerator.map_coeff(|c| c.to_finite_field(&field), field.clone()),
            denominator: denominator.map_coeff(|c| c.to_finite_field(&field), field.clone()),
        };
        let mut checked = 0;
        let mut refuted = false;
        let mut seen = HashSet::new();
        for _ in 0..settings
            .verification_points
            .saturating_mul(DRAWS_PER_SAMPLE)
        {
            resources::checkpoint()?;
            let point: Vec<_> = (0..variables.len())
                .map(|_| field.to_element(rng.random_range(1..prime)))
                .collect();
            if !seen.insert(point.clone()) {
                continue;
            }
            if settings.max_probes.is_some_and(|max| stats.probes >= max) {
                return Err(Error::ProbeLimit);
            }
            stats.probes += 1;
            let raw = black_box(&field, &point)?;
            resources::checkpoint()?;
            stats.poles += usize::from(raw.is_none());
            if let Some(v) = raw {
                if evaluate(&modular, &point) != Some(v) {
                    refuted = true;
                    break;
                }
                checked += 1;
                if checked == settings.verification_points {
                    return Ok(RationalPolynomial::from_num_den(
                        numerator,
                        denominator,
                        &Z,
                        true,
                    ));
                }
            }
        }
        if refuted {
            undecided_checks = 0;
        } else {
            undecided_checks += 1;
            if undecided_checks >= MAX_CONSECUTIVE_FAILED_IMAGES {
                return Err(Error::PrimeLimit);
            }
        }
    }
}
