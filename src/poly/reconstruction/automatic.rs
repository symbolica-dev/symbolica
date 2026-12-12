//! The `Automatic` method: in every attempt, select a method from a few
//! univariate slices, and the reconstruction after removing univariate factors
//! that the slices share.
//!
//! The selection estimates probe counts from the slices only:
//! - one variable: balanced Zippel;
//! - two variables: the separated variant when the slice denominator has small
//!   integer coefficients, otherwise balanced Zippel;
//! - more variables: two slices along the last variable. With five or more
//!   variables, a variable whose slices share their denominator may be swapped
//!   to the last position. Equal monic denominators select the separated
//!   variant. Otherwise slices along every variable give a degree profile, and
//!   a cost model compares balanced rows with the homogeneous parts of pruned
//!   Cuyt–Lee. Slices with large gaps select balanced Zippel directly.
//!
//! The slices are handed on to the selected method, so selection costs few
//! extra probes. Every prediction is a hypothesis: the final verification
//! decides, and a failed attempt selects again at new anchors.
//!
//! The anchors are keyed by their role and the epoch, in the caller's variable
//! order. After a swap, selection therefore runs again at the same anchors, and
//! the slices along the swapped variable come from the cache.
use super::*;
use super::{
    balanced::BalancedPilot,
    context::{Context, Hook, LineSamples, evaluate, univariate_coefficient},
    cuyt_lee::{homogeneous_sizes, line_point},
    keys::Role,
    univariate::along,
};
use crate::domains::{
    Ring, finite_field::FiniteFieldCore, rational_polynomial::FromNumeratorAndDenominator,
};

/// A slice denominator whose coefficients are all integers of at most this
/// size, up to sign, predicts a separated denominator (tuned empirically).
const SMALL_COEFFICIENT: u64 = 16;
/// The search for a variable to swap to the last position needs at least this
/// many variables (tuned empirically).
const SWAP_SEARCH_MIN_VARIABLES: usize = 5;

/// Per side (numerator, denominator) and variable, the lowest exponent of the
/// slices and the degree span above it.
pub(super) struct DegreeProfile {
    /// The degree minus the lowest exponent.
    pub(super) bounds: [Vec<u16>; 2],
    /// The lowest exponent, a monomial factor.
    pub(super) minimum: [Vec<u16>; 2],
    /// Univariate factors in the last variable shared by two slices.
    pub(super) factor_hint: Option<Fraction>,
}

impl Context<'_> {
    /// Select the method of this attempt, with the degree profile when it
    /// selects pruned Cuyt–Lee. The slices are left in the context.
    pub(super) fn select_method(
        &mut self,
    ) -> Result<(ReconstructionMethod, Option<DegreeProfile>)> {
        use ReconstructionMethod::*;
        self.balanced_pilot = None;
        self.balanced_initial = None;
        self.balanced_survey.clear();
        let nv = self.template.nvars();
        if nv == 1 {
            return Ok((BalancedZippel, None));
        }
        if nv == 2 {
            let anchor = self.epoch_point(Role::Anchor);
            let slice = self.thiele(0, |t| vec![t, anchor[1]])?;
            // A monic denominator with small integer coefficients after a
            // generic specialization predicts independence from the other
            // variable: mixed-variable coefficients normally become generic
            // field elements.
            let prime = self.field.get_prime();
            let simple = slice.denominator.coefficients.iter().all(|c| {
                let c = self.field.from_element(c);
                c <= SMALL_COEFFICIENT || c >= prime - SMALL_COEFFICIENT
            });
            self.balanced_initial = Some((anchor, slice));
            return Ok((
                if simple {
                    BalancedZippelSeparated
                } else {
                    BalancedZippel
                },
                None,
            ));
        }
        let anchor = self.epoch_point(Role::Anchor);
        let last = nv - 1;
        let other_anchor = self.epoch_point(Role::OtherAnchor);
        if self.announcing() {
            // Selection reads both slices along the last variable, unless the
            // first fails, so the first samples of the second one can go with
            // those of the first.
            let samples = self.min_thiele_samples(false);
            for point in [&anchor, &other_anchor] {
                let line = LineSamples::new(self, along(point, last));
                self.announce_line(&line, 0, samples, Hook::SelectionSlices);
            }
            // Unless the slices predict a separated function, the survey
            // below reads a slice along every other variable at the anchor.
            self.hoist_lines((0..last).map(|v| along(&anchor, v)), Hook::SelectionSlices);
        }
        let slice = self.thiele(last, |t| {
            let mut p = anchor.clone();
            p[last] = t;
            p
        })?;
        let other = self.thiele(last, |t| {
            let mut p = other_anchor.clone();
            p[last] = t;
            p
        })?;
        // Search for a variable to swap last only when the denominator slice is
        // dense and does not already expose a nonconstant separated factor.
        // Sparse, high-degree slices are expensive to survey and cheap for
        // sparse rows.
        let lowest = (&slice.denominator)
            .into_iter()
            .map(|m| m.exponents[last])
            .min()
            .unwrap_or(0);
        let span = usize::from(slice.denominator.degree(last) - lowest) + 1;
        if nv >= SWAP_SEARCH_MIN_VARIABLES
            && self.swapped_variable.is_none()
            && 2 * slice.denominator.nterms() > span
            && (slice.denominator.degree(last) == 0 || slice.denominator != other.denominator)
            && (slice.numerator != other.numerator || slice.denominator != other.denominator)
        {
            let known = evaluate(&slice, &anchor);
            let other_known = evaluate(&other, &other_anchor);
            for variable in 0..last {
                let row = self.thiele_seeded(
                    variable,
                    |t| {
                        let mut point = anchor.clone();
                        point[variable] = t;
                        point
                    },
                    known.map(|v| (anchor[variable], v)),
                )?;
                // A pure monomial is already inexpensive to remove in any
                // position; reserve reordering for nonmonomial factors.
                if row.denominator.nterms() < 2 {
                    continue;
                }
                let second = self.thiele_seeded(
                    variable,
                    |t| {
                        let mut point = other_anchor.clone();
                        point[variable] = t;
                        point
                    },
                    other_known.map(|v| (other_anchor[variable], v)),
                )?;
                if row.denominator == second.denominator {
                    self.swapped_variable = Some(variable);
                    return self.select_method();
                }
            }
        }
        // Monic denominators agree when the last-variable factor separates.
        if slice.denominator == other.denominator {
            let univariate = slice.numerator == other.numerator;
            // Proportional numerators predict separation of the whole
            // rational factor, including its numerator's variable dependence.
            let factorizes = !slice.numerator.is_zero()
                && !other.numerator.is_zero()
                && slice.numerator.clone().mul_coeff(univariate_coefficient(
                    &other.numerator,
                    last,
                    other.numerator.degree(last),
                )) == other.numerator.clone().mul_coeff(univariate_coefficient(
                    &slice.numerator,
                    last,
                    slice.numerator.degree(last),
                ));
            self.balanced_pilot = Some(BalancedPilot {
                numerator_factor: if !factorizes
                    && !slice.numerator.is_zero()
                    && !other.numerator.is_zero()
                {
                    let factor = slice.numerator.gcd(&other.numerator);
                    (factor.degree(last) > 0).then_some(factor)
                } else {
                    None
                },
                point: anchor,
                row: slice,
                factorizes,
                univariate,
            });
            return Ok((BalancedZippelSeparated, None));
        }
        let mut profile = DegreeProfile {
            bounds: [vec![0; nv], vec![0; nv]],
            minimum: [vec![0; nv], vec![0; nv]],
            factor_hint: {
                let common = common_factors(&slice, &other, last);
                (common.numerator.degree(last) > 0 || common.denominator.degree(last) > 0)
                    .then_some(common)
            },
        };
        let mut term_counts = [vec![0u64; nv], vec![0u64; nv]];
        let intersection = evaluate(&slice, &anchor);
        // If this survey selects balanced reconstruction, its slices are
        // already the first geometric rows at this anchor. Keep them even
        // when a sparse slice ends the survey early. Each is consumed once;
        // the next attempt clears them before selecting again.
        for variable in 0..nv {
            let row = if variable == last {
                slice.clone()
            } else {
                self.thiele_seeded(
                    variable,
                    |t| {
                        let mut p = anchor.clone();
                        p[variable] = t;
                        p
                    },
                    intersection.map(|v| (anchor[variable], v)),
                )?
            };
            if variable == 0 {
                self.balanced_initial = Some((anchor.clone(), row.clone()));
                self.balanced_survey = vec![None; nv];
                self.balanced_survey[last] = Some(slice.clone());
            } else {
                self.balanced_survey[variable] = Some(row.clone());
            }
            for (side, p) in [&row.numerator, &row.denominator].into_iter().enumerate() {
                let lo = p
                    .into_iter()
                    .map(|m| m.exponents[variable])
                    .min()
                    .unwrap_or(0);
                profile.minimum[side][variable] = lo;
                profile.bounds[side][variable] = p.degree(variable) - lo;
                term_counts[side][variable] = p.nterms() as u64;
            }
            // Both sides must be sparse: a sparse denominator alone can still
            // be cheap to prune underneath a large dense numerator.
            let sparse = |side: usize| {
                let span = u64::from(profile.bounds[side][variable]) + 1;
                span == 1 || span >= 2 * term_counts[side][variable].max(1)
            };
            let has_gap = (0..2).any(|side| {
                u64::from(profile.bounds[side][variable]) + 1
                    > 2 * term_counts[side][variable].max(1)
            });
            if has_gap && sparse(0) && sparse(1) {
                return Ok((BalancedZippel, None));
            }
        }
        let mut prefix = [1u64; 2];
        let mut balanced = 0u64;
        for (variable, &num_degree) in profile.bounds[0].iter().enumerate() {
            let row = u64::from(num_degree) + u64::from(profile.bounds[1][variable]) + 1;
            balanced = balanced.saturating_add(prefix[0].max(prefix[1]).saturating_mul(row));
            for (side, count) in prefix.iter_mut().enumerate() {
                *count = count.saturating_mul(term_counts[side][variable]);
            }
        }
        // If even the full degree box is cheaper, refining it with an affine
        // line cannot change the cost-model decision. Avoid those oracle calls.
        let box_bound = profile.bounds.iter().fold(0u64, |sum, bounds| {
            sum.saturating_add(
                bounds
                    .iter()
                    .fold(1u64, |n, d| n.saturating_mul(u64::from(*d) + 1)),
            )
        });
        let degrees_fit = (0..2).all(|side| {
            profile.bounds[side]
                .iter()
                .zip(&profile.minimum[side])
                .map(|(hi, lo)| u64::from(*hi) + u64::from(*lo))
                .sum::<u64>()
                <= u64::from(self.degree_bound)
        });
        if degrees_fit && box_bound < balanced {
            return Ok((CuytLeePruned, Some(profile)));
        }
        // A generic affine line avoids cancellation of a common power of t at
        // the origin. Remove learned monomials while estimating residual degree.
        let direction = self.epoch_point(Role::Direction);
        let field = self.field.clone();
        self.monomial_factors = Some(profile.minimum.clone());
        let line = self.thiele(0, |t| line_point(&field, &anchor, &direction, t));
        self.monomial_factors = None;
        let line = line?;
        let totals = [line.numerator.degree(0), line.denominator.degree(0)];
        if (0..2).any(|side| {
            u64::from(totals[side])
                + profile.minimum[side]
                    .iter()
                    .map(|d| u64::from(*d))
                    .sum::<u64>()
                > u64::from(self.degree_bound)
        }) {
            return Ok((BalancedZippel, None));
        }
        let homogeneous = (0..2).fold(0u64, |cost, side| {
            homogeneous_sizes(&profile.bounds[side], totals[side])
                .into_iter()
                .fold(cost, u64::saturating_add)
        });
        // These dense support bounds estimate work, not actual support, so the
        // ranking can be wrong on sparse inputs.
        if homogeneous < balanced {
            Ok((CuytLeePruned, Some(profile)))
        } else {
            Ok((BalancedZippel, None))
        }
    }
}

/// The common factors of two slices along `variable`, without monomial
/// factors.
fn common_factors(a: &Fraction, b: &Fraction, variable: usize) -> Fraction {
    let common = |a: &Polynomial, b: &Polynomial| {
        let factor = a.gcd(b);
        // Monomials are already handled by the ordinary degree survey.
        let minimum = (&factor)
            .into_iter()
            .map(|m| m.exponents[variable])
            .min()
            .unwrap_or(0);
        let mut result = factor.zero();
        for m in &factor {
            let mut exponents = m.exponents.to_vec();
            exponents[variable] -= minimum;
            result.append_monomial(*m.coefficient, &exponents);
        }
        result
    };
    Fraction {
        numerator: common(&a.numerator, &b.numerator),
        denominator: common(&a.denominator, &b.denominator),
    }
}

// Reconstruction after removing univariate factors that the slices share.

impl Context<'_> {
    /// Reconstruct with the profile of a `CuytLeePruned` selection: by pruned
    /// Cuyt–Lee, or, when two slices share a factor in the last variable, by
    /// dividing the univariate factors of every variable out of the oracle and
    /// reconstructing the quotient at its reduced degree bounds.
    pub(super) fn cuyt_lee_or_factored(&mut self, mut profile: DegreeProfile) -> Result<Fraction> {
        let Some(last_factor) = profile.factor_hint.take() else {
            return self.cuyt_lee_profile(true, profile.bounds, profile.minimum);
        };
        // The two last-variable slices of the selection exposed a nonmonomial
        // factor. Only now pay for a second slice along each other variable.
        let last = self.template.nvars() - 1;
        let anchor = self.epoch_point(Role::FactorAnchor);
        if self.announcing() {
            self.announce_factor_rows(&anchor, &profile.minimum);
        }
        let known = self.probe(&anchor)?.ok_or(Error::Unlucky)?;
        let mut factors = Vec::new();
        for variable in 0..=last {
            let factor = if variable == last {
                last_factor.clone()
            } else {
                let first = if variable == 0 {
                    self.balanced_initial.as_ref().map(|(_, r)| r.clone())
                } else {
                    self.balanced_survey.get(variable).cloned().flatten()
                }
                .ok_or(Error::Unlucky)?;
                // The first survey already supplies degree bounds. Share the
                // new intersection and interpolate at those bounds instead of
                // repeating Thiele degree discovery for every second slice.
                let powers = factor_row_powers(&first, variable);
                let other = self.degree_row(
                    variable,
                    &anchor,
                    known,
                    (
                        first.numerator.degree(variable),
                        first.denominator.degree(variable),
                    ),
                    (profile.minimum[0][variable], profile.minimum[1][variable]),
                    None,
                    false,
                    &powers,
                )?;
                common_factors(&first, &other, variable)
            };
            for (side, p) in [&factor.numerator, &factor.denominator]
                .into_iter()
                .enumerate()
            {
                profile.bounds[side][variable] = profile.bounds[side][variable]
                    .checked_sub(p.degree(variable))
                    .ok_or(Error::Unlucky)?;
            }
            if factor.numerator.degree(variable) > 0 || factor.denominator.degree(variable) > 0 {
                factors.push((variable, factor));
            }
        }
        // A factor solely in the last variable leaves every earlier balanced
        // prefix support unchanged. Keep the pruned strategy selected for
        // those prefixes and use the reduced bounds. Factors in the earlier
        // variables can shrink many stages; reuse their slices for balanced
        // reconstruction in that case.
        let pruned = factors.iter().all(|(variable, _)| *variable == last);
        if !pruned {
            let (initial_anchor, initial_row) =
                self.balanced_initial.as_ref().ok_or(Error::Unlucky)?;
            let transform = |mut row: Fraction, variable: usize| -> Result<Fraction> {
                for (factor_variable, factor) in &factors {
                    if *factor_variable == variable {
                        row.numerator = row
                            .numerator
                            .try_div(&factor.numerator)
                            .ok_or(Error::Unlucky)?;
                        row.denominator = row
                            .denominator
                            .try_div(&factor.denominator)
                            .ok_or(Error::Unlucky)?;
                    } else {
                        let n = factor.numerator.replace_all(initial_anchor);
                        let d = factor.denominator.replace_all(initial_anchor);
                        if self.field.is_zero(&n) || self.field.is_zero(&d) {
                            return Err(Error::Unlucky);
                        }
                        row.numerator = row.numerator.mul_coeff(d);
                        row.denominator = row.denominator.mul_coeff(n);
                    }
                }
                Ok(Fraction::from_num_den(
                    row.numerator,
                    row.denominator,
                    &self.field,
                    true,
                ))
            };
            let initial = transform(initial_row.clone(), 0)?;
            let survey: Vec<_> = self
                .balanced_survey
                .iter()
                .enumerate()
                .map(|(variable, row)| row.clone().map(|r| transform(r, variable)).transpose())
                .collect::<Result<_>>()?;
            self.balanced_initial = Some((initial_anchor.clone(), initial));
            self.balanced_survey = survey;
        }
        self.removed_factors = factors
            .iter()
            .map(|(variable, factor)| {
                (
                    *variable,
                    [
                        factor.numerator.to_univariate_from_univariate(*variable),
                        factor.denominator.to_univariate_from_univariate(*variable),
                    ],
                )
            })
            .collect();
        let result = if pruned {
            self.cuyt_lee_profile(true, profile.bounds, profile.minimum)
        } else {
            self.selected_method = Some(ReconstructionMethod::BalancedZippel);
            self.balanced(false)
        };
        // Cached values remain raw. Clear the transformation on errors too.
        self.removed_factors.clear();
        result.and_then(|mut result| {
            for (_, factor) in factors {
                result.numerator = result.numerator * &factor.numerator;
                result.denominator = result.denominator * &factor.denominator;
            }
            // The selection estimated Cuyt–Lee, whose degree bound limits the
            // total degree; keep that meaning for the factored result.
            if [&result.numerator, &result.denominator]
                .into_iter()
                .any(|p| {
                    p.into_iter().any(|m| {
                        m.exponents.iter().map(|e| u64::from(*e)).sum::<u64>()
                            > u64::from(self.degree_bound)
                    })
                })
            {
                return Err(Error::Unlucky);
            }
            Ok(result)
        })
    }

    /// Announce what the factored reconstruction reads before its balanced
    /// Zippel: the value at its `anchor` and the row through it along every
    /// variable but the last, at the degrees of the first slice along that
    /// variable and the lowest exponents `minimum`. It reads all of them
    /// unless one of them fails.
    fn announce_factor_rows(&mut self, anchor: &[Element], minimum: &[Vec<u16>; 2]) {
        self.announce(anchor, Priority::Certain, Hook::Factored);
        let checks = self.settings.verification_points;
        let lowest = minimum[0].iter().zip(&minimum[1]);
        for (variable, (&numerator, &denominator)) in lowest.enumerate().take(anchor.len() - 1) {
            let first = if variable == 0 {
                self.balanced_initial.as_ref().map(|(_, row)| row)
            } else {
                self.balanced_survey.get(variable).and_then(Option::as_ref)
            };
            // The reconstruction fails at a missing slice.
            let Some(first) = first else {
                break;
            };
            let degrees = (
                first.numerator.degree(variable),
                first.denominator.degree(variable),
            );
            let powers = factor_row_powers(first, variable);
            let min_degrees = (numerator, denominator);
            let samples = self
                .row_plan(degrees, min_degrees, false, false, &powers)
                .certain_samples(checks);
            let line = LineSamples::new(self, along(anchor, variable));
            self.announce_line(&line, 0, samples, Hook::Factored);
        }
    }
}

/// The exponents of `variable` in the numerator and the denominator of the
/// `first` slice along it, from which the factored reconstruction predicts
/// the shape of its second slice.
fn factor_row_powers(first: &Fraction, variable: usize) -> [Vec<u16>; 2] {
    [&first.numerator, &first.denominator]
        .map(|p| p.into_iter().map(|m| m.exponents[variable]).collect())
}
