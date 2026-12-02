//! The state of one reconstruction in a prime field: random sampling, the cache
//! of oracle values, the transforms that the methods apply to the oracle,
//! restoring the caller's variable order, and the final verification. Also the
//! small helpers that evaluate a reconstructed fraction.
use super::balanced::BalancedPilot;
use super::*;
use crate::{
    domains::{Field, Ring, RingOps, finite_field::FiniteFieldCore},
    poly::univariate::UnivariatePolynomial,
    utils::resources,
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::{borrow::Cow, collections::HashMap};

/// Random points drawn per needed sample before a sampling loop gives up;
/// repeated points and poles are skipped (tuned empirically).
pub(super) const DRAWS_PER_SAMPLE: usize = 16;

pub(super) struct Context<'a> {
    pub(super) field: Zp64,
    /// The zero polynomial in the variables of the reconstruction.
    pub(super) template: Polynomial,
    pub(super) black_box: &'a mut BlackBox<'a>,
    pub(super) settings: &'a Settings,
    /// The current bound of the adaptive degree search.
    pub(super) degree_bound: u16,
    /// The random stream of all anchors and samples, seeded from the settings.
    pub(super) rng: StdRng,
    /// Raw oracle values by point, in the caller's variable order.
    pub(super) cache: HashMap<Vec<Element>, Option<Element>>,
    /// The work of this reconstruction; `selected_methods` stays empty.
    pub(super) stats: ReconstructionStats,
    /// The method of the current attempt; for `Automatic`, the one selected.
    pub(super) selected_method: Option<ReconstructionMethod>,
    /// Oracle values other than `None`, including cached ones.
    pub(super) finite_values: usize,
    /// A cap on `stats.probes` during a turn of balanced Zippel in
    /// `automatic_polynomial`; a new probe beyond it fails with
    /// [`Error::TrialLimit`].
    pub(super) trial_probe_limit: Option<usize>,
    /// A variable that `Automatic` swapped with the last one for this attempt.
    /// Cache keys and the result use the caller's order.
    pub(super) swapped_variable: Option<usize>,

    // Transforms of the oracle that `probe` applies on top of the raw values.
    // Each is set around one reconstruction step and cleared afterwards, also
    // on errors. The cache and the final verification use the raw values.
    /// Monomial factors `[numerator, denominator]` divided out of the
    /// function, inside the pruned Cuyt–Lee reconstruction.
    pub(super) monomial_factors: Option<[Vec<u16>; 2]>,
    /// Univariate factors `[numerator, denominator]` per variable divided out
    /// of the function, during a factored reconstruction.
    pub(super) removed_factors: Vec<(usize, [UnivariatePolynomial<Zp64>; 2])>,
    /// A numerator factor in the last variable, hypothesized from two slices
    /// and divided out during a separated balanced reconstruction.
    pub(super) removed_numerator_factor: Option<UnivariatePolynomial<Zp64>>,
    /// Pins the last coordinate of every probe while the other variables of a
    /// separated function are reconstructed.
    pub(super) fixed_last_variable: Option<Element>,

    // Slices that `Automatic` reconstructed while selecting a method, handed to
    // balanced Zippel so that it does not probe them again. Each is consumed
    // once; selection clears them at the start of every attempt.
    /// A slice along the last variable.
    pub(super) balanced_pilot: Option<BalancedPilot>,
    /// The anchor and the slice along the first variable.
    pub(super) balanced_initial: Option<(Vec<Element>, Fraction)>,
    /// The slices along the other variables at the same anchor, by variable.
    pub(super) balanced_survey: Vec<Option<Fraction>>,
}

impl<'a> Context<'a> {
    pub(super) fn new(
        field: Zp64,
        template: Polynomial,
        black_box: &'a mut BlackBox<'a>,
        settings: &'a Settings,
        degree_bound: u16,
    ) -> Self {
        Self {
            field,
            template,
            black_box,
            settings,
            degree_bound,
            rng: StdRng::seed_from_u64(settings.seed),
            cache: HashMap::new(),
            stats: ReconstructionStats::default(),
            selected_method: None,
            finite_values: 0,
            trial_probe_limit: None,
            monomial_factors: None,
            balanced_pilot: None,
            balanced_initial: None,
            balanced_survey: Vec::new(),
            removed_factors: Vec::new(),
            swapped_variable: None,
            removed_numerator_factor: None,
            fixed_last_variable: None,
        }
    }
}

/// The coefficient of `variable^degree` in `p`, which must not depend on the
/// other variables.
pub(super) fn univariate_coefficient(p: &Polynomial, variable: usize, degree: u16) -> Element {
    p.into_iter()
        .find(|m| m.exponents[variable] == degree)
        .map_or_else(|| p.ring().zero(), |m| *m.coefficient)
}

/// The value of `r` at `point`, or `None` at a zero of its denominator.
pub(super) fn evaluate(r: &Fraction, point: &[Element]) -> Option<Element> {
    let f = r.numerator.ring();
    let d = r.denominator.replace_all(point);
    (!f.is_zero(&d)).then(|| f.div(&r.numerator.replace_all(point), &d))
}

impl Context<'_> {
    /// The number of random points tried to find `verification_points` usable ones.
    pub(super) fn verification_samples(&self) -> usize {
        self.settings
            .verification_points
            .saturating_mul(DRAWS_PER_SAMPLE)
    }

    /// A uniformly random nonzero field element.
    pub(super) fn random_nonzero(&mut self) -> Element {
        self.field
            .to_element(self.rng.random_range(1..self.field.get_prime()))
    }

    /// A point with uniformly random nonzero coordinates.
    pub(super) fn random_point(&mut self) -> Vec<Element> {
        (0..self.template.nvars())
            .map(|_| self.random_nonzero())
            .collect()
    }

    /// The value of the transformed oracle at `point`, or `None` where it has
    /// no value. See the transform fields of [`Context`].
    pub(super) fn probe(&mut self, point: &[Element]) -> Result<Option<Element>> {
        let fixed;
        let point = if let Some(anchor) = self.fixed_last_variable {
            fixed = {
                let mut p = point.to_vec();
                *p.last_mut().unwrap() = anchor;
                p
            };
            fixed.as_slice()
        } else {
            point
        };
        let Some(mut value) = self.probe_raw(point)? else {
            return Ok(None);
        };
        for (variable, factors) in &self.removed_factors {
            let numerator = factors[0].evaluate(&point[*variable]);
            let denominator = factors[1].evaluate(&point[*variable]);
            if self.field.is_zero(&numerator) || self.field.is_zero(&denominator) {
                return Ok(None);
            }
            value = self
                .field
                .div(&self.field.mul(&value, &denominator), &numerator);
        }
        if let Some(factor) = &self.removed_numerator_factor {
            let divisor = factor.evaluate(point.last().unwrap());
            if self.field.is_zero(&divisor) {
                return Ok(None);
            }
            value = self.field.div(&value, &divisor);
        }
        if let Some(powers) = &self.monomial_factors {
            let f = &self.field;
            for ((x, n), d) in point.iter().zip(&powers[0]).zip(&powers[1]) {
                if n != d && f.is_zero(x) {
                    // A removable zero or pole needs a limit, which a raw
                    // black-box value does not supply. Use another point.
                    return Ok(None);
                }
                if n > d {
                    value = f.div(&value, &f.pow(x, (n - d) as u64));
                } else if d > n {
                    value = f.mul(&value, &f.pow(x, (d - n) as u64));
                }
            }
        }
        Ok(Some(value))
    }

    /// `point` in the caller's variable order.
    pub(super) fn original_point<'b>(&self, point: &'b [Element]) -> Cow<'b, [Element]> {
        if let Some(variable) = self.swapped_variable {
            let mut original = point.to_vec();
            original.swap(variable, point.len() - 1);
            Cow::Owned(original)
        } else {
            Cow::Borrowed(point)
        }
    }

    pub(super) fn has_cached_probe(&self, point: &[Element]) -> bool {
        self.cache.contains_key(self.original_point(point).as_ref())
    }

    /// Undo the variable swap of this attempt in a reconstructed function.
    pub(super) fn restore_variable_order(&self, r: Fraction) -> Fraction {
        let Some(variable) = self.swapped_variable else {
            return r;
        };
        let restore = |p: Polynomial| {
            let mut restored = p.zero();
            for term in &p {
                let mut exponents = term.exponents.to_vec();
                exponents.swap(variable, p.nvars() - 1);
                restored.append_monomial(*term.coefficient, &exponents);
            }
            restored
        };
        Fraction {
            numerator: restore(r.numerator),
            denominator: restore(r.denominator),
        }
    }

    /// The raw oracle value at `point`, from the cache when possible. Every
    /// oracle call is counted and checked against `max_probes` and the
    /// `trial_probe_limit`.
    pub(super) fn probe_raw(&mut self, point: &[Element]) -> Result<Option<Element>> {
        resources::checkpoint()?;
        let point = self.original_point(point);
        if let Some(v) = self.cache.get(point.as_ref()) {
            self.stats.cache_hits = self.stats.cache_hits.saturating_add(1);
            self.finite_values += usize::from(v.is_some());
            return Ok(*v);
        }
        if self
            .settings
            .max_probes
            .is_some_and(|max| self.stats.probes >= max)
        {
            return Err(Error::ProbeLimit);
        }
        if self
            .trial_probe_limit
            .is_some_and(|max| self.stats.probes >= max)
        {
            return Err(Error::TrialLimit);
        }
        self.stats.probes = self.stats.probes.saturating_add(1);
        let v = (self.black_box)(&self.field, &point)?;
        resources::checkpoint()?;
        self.stats.poles += usize::from(v.is_none());
        self.finite_values += usize::from(v.is_some());
        self.cache.insert(point.into_owned(), v);
        Ok(v)
    }

    /// Whether `r` agrees with the raw oracle at `verification_points` fresh
    /// random points. Points already probed are skipped.
    pub(super) fn verify(&mut self, r: &Fraction) -> Result<bool> {
        let mut good = 0;
        for _ in 0..self.verification_samples() {
            let point = self.random_point();
            if self.has_cached_probe(&point) {
                continue;
            }
            if let Some(v) = self.probe_raw(&point)? {
                if evaluate(r, &point) != Some(v) {
                    return Ok(false);
                }
                good += 1;
                if good == self.settings.verification_points {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }
}
