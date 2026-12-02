//! How one reconstruction runs: validation of the settings and their
//! adjustment to the output type, the resource scope and oracle-error
//! bookkeeping of the public entry points, and the attempt loop in one prime
//! field with degree-bound widening and termination.
use super::context::Context;
use super::*;
use crate::{
    domains::{finite_field::FiniteFieldCore, rational_polynomial::FromNumeratorAndDenominator},
    utils::resources::{self, ResourceBudget},
};

/// Attempts with independent random anchors at one degree bound before the
/// bound is doubled. More than one attempt keeps a single unlucky anchor from
/// widening the bound (tuned empirically).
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
        if !(1..=MAX_VERIFICATION_POINTS).contains(&self.verification_points) {
            return invalid(format!(
                "verification_points must be between 1 and {MAX_VERIFICATION_POINTS}, not {}",
                self.verification_points
            ));
        }
        for (name, zero) in [
            ("initial_degree_bound", self.initial_degree_bound == 0),
            ("max_degree", self.max_degree == Some(0)),
            ("max_probes", self.max_probes == Some(0)),
            ("max_attempts", self.max_attempts == Some(0)),
        ] {
            if zero {
                return invalid(format!("{name} must be positive"));
            }
        }
        if over_q && self.max_primes.is_some_and(|primes| primes < 2) {
            return invalid("max_primes must be at least 2: one image and one check".into());
        }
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

    /// Whether a BMA method may run: one was chosen, or `Automatic`
    /// reconstructs a polynomial or, with hints, probes for one.
    pub(super) fn may_use_bma(&self) -> bool {
        self.method.uses_bma()
            || ((self.polynomial || self.hinted) && self.method == ReconstructionMethod::Automatic)
    }

    /// The validated settings of one call, over Q when `field` is `None`.
    ///
    /// A rational output cannot use `PolynomialBma`. For a `polynomial` output,
    /// `Automatic` chooses between `PolynomialBma` and `BalancedZippel` in
    /// every attempt (see `Context::attempt`). With `bma_degree_bounds` it
    /// becomes `PolynomialBma` with that box where the box fits (in `field`, or
    /// in a smooth image prime over Q), and `BalancedZippel` otherwise.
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
        let hinted = !self.denominator_hints.is_empty();
        let mut settings = Settings {
            polynomial,
            hinted,
            ..self.clone()
        };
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
        self.separation_fallbacks += image.separation_fallbacks;
        self.linear_solves += image.linear_solves;
        self.bma_sequences += image.bma_sequences;
    }
}

/// Run `body` in the resource scope of `settings` with an oracle whose errors
/// are kept aside, and convert the result for the caller.
pub(super) fn run_with_oracle<T, E>(
    settings: &Settings,
    mut oracle: impl FnMut(&Zp64, &[Element]) -> std::result::Result<Option<Element>, E>,
    body: impl FnOnce(&mut BlackBox<'_>) -> Result<T>,
) -> std::result::Result<T, ReconstructionError<E>> {
    let mut oracle_error = None;
    let result = {
        let mut black_box = |field: &Zp64, point: &[Element]| {
            oracle(field, point).map_err(|error| {
                oracle_error = Some(error);
                Error::Oracle
            })
        };
        ResourceBudget::new(settings.resource_limits).run(|| -> Result<T> {
            resources::checkpoint()?;
            let result = body(&mut black_box)?;
            resources::checkpoint()?;
            Ok(result)
        })
    };
    result.map_err(|error| error.into_public(&mut oracle_error))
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

/// Reconstruct in `field` within the current resource scope. The field-independent
/// settings have been validated. The work is added to `stats`, also on errors,
/// and the selected method on success.
pub(super) fn reconstruct_in_field(
    field: &Zp64,
    variables: Arc<Vec<PolyVariable>>,
    black_box: &mut BlackBox<'_>,
    settings: &Settings,
    stats: &mut ReconstructionStats,
) -> Result<Fraction> {
    let template = Polynomial::new(field, None, variables);
    let ceiling = degree_ceiling(field, template.nvars(), settings)?;
    let degree_bound = settings.starting_degree_bound().min(ceiling);
    let mut ctx = Context::new(field.clone(), template, black_box, settings, degree_bound);
    let result = ctx.search(ceiling);
    stats.add_image(&ctx.stats);
    if result.is_ok() {
        stats.selected_methods.extend(ctx.selected_method);
    }
    result
}

impl Context<'_> {
    /// Run attempts in rounds of [`ATTEMPTS_PER_DEGREE_BOUND`] at the current
    /// degree bound. After a failed round the bound is doubled up to `ceiling`;
    /// a failed round at the ceiling ends with [`Error::DegreeLimit`], and a
    /// round without any oracle value with [`Error::NoValues`].
    fn search(&mut self, ceiling: u16) -> Result<Fraction> {
        loop {
            let finite_values = self.finite_values;
            for _ in 0..ATTEMPTS_PER_DEGREE_BOUND {
                if let Some(result) = self.attempt()? {
                    return Ok(result);
                }
            }
            if self.finite_values == finite_values {
                return Err(Error::NoValues);
            }
            if self.degree_bound >= ceiling {
                return Err(Error::DegreeLimit);
            }
            self.degree_bound = self.degree_bound.saturating_mul(2).min(ceiling);
        }
    }

    /// Run one attempt with fresh anchors at the current degree bound. Returns
    /// `None` when the attempt was unlucky.
    ///
    /// For a rational output, `Automatic` first selects a method from a few
    /// slices. For a polynomial output, it alternates `PolynomialBma` with
    /// balanced Zippel when the box of the degree bound fits the field (see
    /// [`Context::automatic_polynomial`]), and uses balanced Zippel otherwise.
    /// A separated balanced attempt whose result does not verify continues as
    /// ordinary balanced Zippel within the same attempt.
    fn attempt(&mut self) -> Result<Option<Fraction>> {
        use ReconstructionMethod::*;
        resources::checkpoint()?;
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
                // A failed degree forecast need not prevent balanced reconstruction.
                Err(error) if error.is_retryable() => (BalancedZippel, None),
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
                    let fixed = self.random_point();
                    if method == Automatic {
                        self.automatic_polynomial(&fixed)
                    } else {
                        self.bma_polynomial(self.template.nvars(), &fixed, usize::MAX)
                            .and_then(|p| p.ok_or(Error::Unlucky))
                    }
                }
                HuMonagan => {
                    let fixed = self.random_point();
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
            if separate {
                self.stats.separation_fallbacks += 1;
                self.selected_method = Some(BalancedZippel);
            }
        }
        Ok(None)
    }

    /// `r` in the caller's variable order and in normal form, if it agrees
    /// with the oracle at fresh points.
    fn accept(&mut self, r: Fraction) -> Result<Option<Fraction>> {
        if !self.verify(&r)? {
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
    /// oracle call.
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
        let fixed = self.random_point();
        let result = match self.bma_polynomial(self.template.nvars(), &fixed, limit) {
            Ok(Some(candidate)) => self.accept(candidate)?,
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
        }
        Ok(result)
    }
}
