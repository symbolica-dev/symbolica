//! Balanced Zippel reconstruction (Smirnov–Zeng, arXiv:2409.19099, Sect. 2.5).
//!
//! The function is reconstructed one variable at a time. A univariate row along
//! the first variable through a random anchor gives the start; for each further
//! variable `x_k`, rows along `x_k` at points whose earlier coordinates are
//! powers of the anchor's are scaled to the previous result and lifted by
//! a batched transposed Vandermonde solve for the powers of `x_k`. The degrees and
//! exponents of the first row of a stage predict the later rows (`degree_row`).
//!
//! Using the anchor as the base of the powers makes the first row of every
//! stage the line through the anchor along `x_k`: the slice that `Automatic`
//! already reconstructed there, and the same line for every reconstruction that
//! starts at this anchor.
//!
//! The separated variant assumes that the denominator is `g(x_1..x_{n-1}) h(x_n)`:
//! the rows along the last variable then share their denominator. When the
//! slices of `Automatic` suggest a dense denominator in the other variables, it
//! hands those variables to pruned Cuyt–Lee instead.
use super::*;
use super::{
    automatic::DegreeProfile,
    context::{Context, Hook, LineSamples, evaluate},
    keys::Role,
    univariate::along,
};
use crate::tensors::matrix::{Matrix, VandermondeMatrix};
use crate::{
    arith,
    domains::{Field, Ring},
};
use std::{collections::HashSet, ops::RangeInclusive};

/// The dense-denominator handoff to Cuyt–Lee needs at least this many
/// variables (tuned empirically).
const DENSE_HANDOFF_MIN_VARIABLES: usize = 4;
/// The dense-denominator handoff to Cuyt–Lee needs a denominator of at least
/// this degree in the first variable and in the last remaining one (tuned
/// empirically).
const DENSE_HANDOFF_MIN_DEGREE: u16 = 3;

/// A slice along the last variable that `Automatic` reconstructed at `point`
/// while selecting `BalancedZippelSeparated`.
pub(super) struct BalancedPilot {
    pub(super) point: Vec<Element>,
    pub(super) row: Fraction,
    /// A second slice predicts that the whole function separates into a factor
    /// in the last variable times one in the others.
    pub(super) factorizes: bool,
    /// A second slice predicts that the function depends on the last variable
    /// only.
    pub(super) univariate: bool,
    /// A common numerator factor of two slices in the last variable, divided
    /// out of the oracle during the reconstruction.
    pub(super) numerator_factor: Option<Polynomial>,
}

impl Context<'_> {
    /// Balanced Zippel, with the separated denominator if `separate`, reusing
    /// the slices that `Automatic` left in the context.
    pub(super) fn balanced(&mut self, separate: bool) -> Result<Fraction> {
        let mut pilot = self.balanced_pilot.take();
        let factor = if separate {
            pilot.as_mut().and_then(|p| p.numerator_factor.take())
        } else {
            None
        };
        if let Some(factor) = &factor {
            let row = &mut pilot.as_mut().unwrap().row;
            row.numerator = row.numerator.try_div(factor).ok_or(Error::Unlucky)?;
            self.removed_numerator_factor =
                Some(factor.to_univariate_from_univariate(self.template.nvars() - 1));
        }
        let result = self.balanced_with_pilot(separate, pilot);
        // Clear the transformed oracle even on error, before ordinary fallback.
        self.removed_numerator_factor = None;
        result.map(|mut result| {
            if let Some(factor) = factor {
                result.numerator = &result.numerator * &factor;
            }
            result
        })
    }

    fn balanced_with_pilot(
        &mut self,
        separate: bool,
        mut pilot: Option<BalancedPilot>,
    ) -> Result<Fraction> {
        if separate && pilot.as_ref().is_some_and(|p| p.univariate) {
            // Identical slices predict dependence on only the last variable.
            // The caller verifies this prediction.
            return Ok(pilot.take().unwrap().row);
        }
        // Intersect the first row with the pilot already paid for during
        // selection. The pilot row has the same numerator factor removed as the
        // oracle.
        let (anchors, mut result) = if let Some(initial) = self.balanced_initial.take() {
            // A rejected prediction may have hidden support on this slice.
            // Consume it; the ordinary fallback starts a new epoch with a
            // fresh anchor.
            initial
        } else {
            let anchors = pilot
                .as_ref()
                .map_or_else(|| self.epoch_point(Role::Anchor), |p| p.point.clone());
            let known = pilot
                .as_ref()
                .and_then(|p| evaluate(&p.row, &anchors))
                .map(|v| (anchors[0], v));
            let result = self.thiele_seeded(
                0,
                |t| {
                    let mut p = anchors.clone();
                    p[0] = t;
                    p
                },
                known,
            )?;
            (anchors, result)
        };
        let mut surveyed_rows = std::mem::take(&mut self.balanced_survey);
        // A dense denominator with a constant numerator predicts expensive
        // balanced rows for a reciprocal polynomial. Reconstruct the remaining
        // variables with the bounded homogeneous method instead.
        if separate
            && self.template.nvars() >= DENSE_HANDOFF_MIN_VARIABLES
            && pilot.as_ref().is_some_and(|p| p.factorizes)
            && result.numerator.degree(0) == 0
            && result.denominator.degree(0) >= DENSE_HANDOFF_MIN_DEGREE
            && result.denominator.nterms() == usize::from(result.denominator.degree(0)) + 1
        {
            let last = self.template.nvars() - 1;
            self.fixed_last_variable = Some(anchors[last]);
            let before = self.stats.probes;
            let survey = self.survey_remaining_variables(&result, &anchors);
            self.stats.selection_probes += self.stats.probes - before;
            self.fixed_last_variable = None;
            let (profile, rows) = survey?;
            if profile.bounds[1][last - 1] >= DENSE_HANDOFF_MIN_DEGREE {
                self.fixed_last_variable = Some(anchors[last]);
                let remaining = self.cuyt_lee_profile(true, profile.bounds, profile.minimum);
                self.fixed_last_variable = None;
                result = remaining?;
                let row = &pilot.as_ref().unwrap().row;
                let at_anchor = evaluate(row, &anchors)
                    .filter(|v| !self.field.is_zero(v))
                    .ok_or(Error::Unlucky)?;
                return Ok(Fraction {
                    numerator: &result.numerator * &row.numerator,
                    denominator: (&result.denominator * &row.denominator).mul_coeff(at_anchor),
                });
            }
            // Low degree in the final remaining variable favors balanced rows.
            // Reuse the survey itself as geometric row one at each stage.
            surveyed_rows = rows;
        }
        if self.speculating() {
            // Row one of every stage is the slice through the anchor along
            // its variable, read by a Thiele interpolation unless the survey
            // or the pilot supplies it; it is read after the rows of the
            // stages before, unless the attempt fails first.
            let nvars = self.template.nvars();
            let read = (1..nvars).filter(|&variable| {
                surveyed_rows.get(variable).is_none_or(Option::is_none)
                    && !(variable + 1 == nvars && pilot.is_some())
            });
            let lines: Vec<_> = read.map(|variable| along(&anchors, variable)).collect();
            self.hoist_lines(lines, Hook::BalancedRows);
        }
        let mut next_support: Option<[Vec<u16>; 2]> = None;
        'stages: for variable in 1..self.template.nvars() {
            let predicted = next_support.take();
            let last = variable + 1 == self.template.nvars();
            if last
                && separate
                && let Some(pilot) = &pilot
                && pilot.factorizes
            {
                // If f(x,t)=g(x)*h(t), the preceding result is g(x)*h(a).
                // Restore t by multiplying by h(t)/h(a). The two pilot slices
                // only predict this factorization; the caller verifies it and
                // falls back to ordinary balanced Zippel.
                let at_anchor = evaluate(&pilot.row, &anchors)
                    .filter(|v| !self.field.is_zero(v))
                    .ok_or(Error::Unlucky)?;
                return Ok(Fraction {
                    numerator: &result.numerator * &pilot.row.numerator,
                    denominator: (&result.denominator * &pilot.row.denominator)
                        .mul_coeff(at_anchor),
                });
            }
            // The anchor is the base of the geometric rows, so row one is the
            // line through the anchor: a surveyed or pilot slice is reused
            // without new probes (the pilot's point is the anchor).
            let base = &anchors;
            let polys = [&result.numerator, &result.denominator];
            let z = polys.iter().map(|p| p.nterms()).max().unwrap();
            let mut nodes = Vec::new();
            for p in polys {
                let x = monomial_nodes(p, base, variable);
                distinct_nonzero(&self.field, &x)?;
                nodes.push(x);
            }
            let mut rows: Vec<Fraction> = Vec::new();
            let mut degrees: Option<(u16, u16)> = None;
            let mut min_degrees = (0, 0);
            let mut row_powers = [Vec::new(), Vec::new()];
            let mut completed: [Option<Polynomial>; 2] = [None, None];
            for i in 1..=z {
                if i == 2
                    && self.announcing()
                    && let Some(degrees) = degrees
                {
                    self.announce_stage_rows(
                        StageRows {
                            variable,
                            base,
                            terms: [polys[0].nterms(), polys[1].nterms()],
                            separate_last: separate && last,
                            degrees,
                            min_degrees,
                            powers: &row_powers,
                        },
                        2..=z,
                    );
                }
                let mut point = anchors.clone();
                for j in 0..variable {
                    point[j] = self.field.pow(&base[j], i as u64);
                }
                let known = evaluate(&result, &point).ok_or(Error::Unlucky)?;
                let mut row = if i == 1 && surveyed_rows.get(variable).is_some_and(Option::is_some)
                {
                    surveyed_rows[variable].take().unwrap()
                } else if last && i == 1 && pilot.is_some() {
                    pilot.take().unwrap().row
                } else if last
                    && separate
                    && let Some(numerator) = &completed[0]
                {
                    // Both row shapes are now known: the completed numerator
                    // and the hypothesized separated denominator. The previous
                    // slice fixes the denominator's scale without another probe.
                    let mut numerator = numerator.clone();
                    for (j, x) in point.iter().enumerate().take(variable) {
                        numerator = numerator.replace(j, x);
                    }
                    let denominator = rows[0].denominator.clone();
                    let at_anchor = denominator.replace_all(&point);
                    if self.field.is_zero(&at_anchor) {
                        return Err(Error::Unlucky);
                    }
                    let scale = self
                        .field
                        .div(&result.denominator.replace_all(&point), &at_anchor);
                    Fraction {
                        numerator,
                        denominator: denominator.mul_coeff(scale),
                    }
                } else if let Some(degrees) = degrees {
                    // The first row predicts the last-variable denominator
                    // factor; the final verification checks this hypothesis.
                    let fixed = completed[1].as_ref().map(|p| (false, p)).or_else(|| {
                        completed[0]
                            .as_ref()
                            .filter(|p| !p.is_zero())
                            .map(|p| (true, p))
                    });
                    let specialized = fixed.map(|(inverse, p)| {
                        let mut p = p.clone();
                        for (j, x) in point.iter().enumerate().take(variable) {
                            p = p.replace(j, x);
                        }
                        (inverse, p)
                    });
                    let reciprocal = specialized.as_ref().is_some_and(|(inverse, _)| *inverse);
                    let denominator = if let Some((_, p)) = &specialized {
                        Some(p)
                    } else if separate && variable + 1 == self.template.nvars() {
                        Some(&rows[0].denominator)
                    } else {
                        None
                    };
                    let degrees = if reciprocal {
                        (degrees.1, degrees.0)
                    } else {
                        degrees
                    };
                    let min_degrees = if reciprocal {
                        (min_degrees.1, min_degrees.0)
                    } else {
                        min_degrees
                    };
                    let mut row = self.degree_row(
                        variable,
                        &point,
                        known,
                        degrees,
                        min_degrees,
                        denominator,
                        reciprocal,
                        &row_powers,
                    )?;
                    if reciprocal {
                        std::mem::swap(&mut row.numerator, &mut row.denominator);
                    }
                    row
                } else if let Some(powers) = &predicted
                    && let Some(row) = self.try_sparse_row(
                        variable,
                        &point,
                        known,
                        [&powers[0], &powers[1]],
                        None,
                        false,
                    )?
                {
                    row
                } else {
                    self.thiele_seeded(
                        variable,
                        along(&point, variable),
                        Some((point[variable], known)),
                    )?
                };
                if degrees.is_none() {
                    for (side, p) in [&row.numerator, &row.denominator].into_iter().enumerate() {
                        row_powers[side] = p.into_iter().map(|m| m.exponents[variable]).collect();
                        row_powers[side].sort_unstable();
                    }
                    let min = |p: &Polynomial| {
                        p.into_iter()
                            .map(|m| m.exponents[variable])
                            .min()
                            .unwrap_or(0)
                    };
                    min_degrees = (min(&row.numerator), min(&row.denominator));
                }
                let row_degrees = *degrees.get_or_insert((
                    row.numerator.degree(variable),
                    row.denominator.degree(variable),
                ));
                let den = row.denominator.replace_all(&point);
                let num = row.numerator.replace_all(&point);
                let scale = if !self.field.is_zero(&den) {
                    self.field
                        .div(&result.denominator.replace_all(&point), &den)
                } else if !self.field.is_zero(&num) {
                    self.field.div(&result.numerator.replace_all(&point), &num)
                } else {
                    return Err(Error::Unlucky);
                };
                if self.field.is_zero(&scale) {
                    return Err(Error::Unlucky);
                }
                row.numerator = row.numerator.mul_coeff(scale);
                row.denominator = row.denominator.mul_coeff(scale);
                // Sparse coordinate slices often come from sums of
                // single-variable terms. With both slices on the same scale,
                // inclusion-exclusion recovers each side if the new variable
                // has no mixed terms. Test before buying the remaining rows.
                if i == 1
                    && z >= 3
                    && min_degrees == (0, 0)
                    && self
                        .row_plan(row_degrees, min_degrees, false, false, &row_powers)
                        .sparse
                {
                    let extend = |previous: &Polynomial, slice: &Polynomial| {
                        previous + slice - slice.constant(slice.replace_all(&point))
                    };
                    let candidate = Fraction {
                        numerator: extend(&result.numerator, &row.numerator),
                        denominator: extend(&result.denominator, &row.denominator),
                    };
                    if self.verify_active(&candidate, variable + 1, base, Role::AdditiveCheck)? {
                        // Consecutive additive variables can also share their
                        // exponents. Check that support on the next fresh slice.
                        next_support = Some(row_powers);
                        result = candidate;
                        continue 'stages;
                    }
                }
                rows.push(row);
                for side in 0..2 {
                    if completed[side].is_none() && rows.len() >= polys[side].nterms() {
                        completed[side] = Some(lift_rows(
                            &self.template,
                            polys[side],
                            &rows,
                            &nodes[side],
                            variable,
                            side,
                        ));
                    }
                }
            }
            result = Fraction {
                numerator: completed[0].take().unwrap(),
                denominator: completed[1].take().unwrap(),
            };
        }
        Ok(result)
    }

    /// Announce the samples of the rows `rows` of a stage of balanced Zippel,
    /// which come after its first row. Each of them is a row at the degrees
    /// of the first one (see [`Self::degree_row`]), whose shape depends only
    /// on how many rows came before it, or needs no probes once the numerator
    /// of the separated last stage is complete. So the stage reads at least
    /// these samples unless a row fails.
    fn announce_stage_rows(&mut self, stage: StageRows<'_>, rows: RangeInclusive<usize>) {
        let checks = self.settings.verification_points;
        for i in rows {
            // The numerator and the denominator are complete once there are
            // as many rows before this one as they have terms.
            let complete = stage.terms.map(|terms| i > terms);
            if stage.separate_last && complete[0] {
                // Every later row is complete too.
                break;
            }
            // The rows of a complete denominator interpolate the numerator
            // only, and so, reciprocally, do those of a complete nonzero
            // numerator; the separated last stage knows its denominator.
            let reciprocal = !complete[1] && complete[0] && stage.terms[0] > 0;
            let known_denominator = complete[1] || reciprocal || stage.separate_last;
            let swap = |(a, b): (u16, u16)| if reciprocal { (b, a) } else { (a, b) };
            let samples = self
                .row_plan(
                    swap(stage.degrees),
                    swap(stage.min_degrees),
                    known_denominator,
                    reciprocal,
                    stage.powers,
                )
                .certain_samples(checks);
            let mut point = stage.base.to_vec();
            for (x, base) in point.iter_mut().zip(stage.base).take(stage.variable) {
                *x = self.field.pow(base, i as u64);
            }
            let line = LineSamples::new(self, along(&point, stage.variable));
            self.announce_line(&line, 0, samples, Hook::BalancedRows);
        }
    }

    /// The degree profile of the slices along every variable but the last
    /// through `anchors`, where `first` is the slice along the first variable.
    /// Returns the slices too, as first rows of the later stages.
    fn survey_remaining_variables(
        &mut self,
        first: &Fraction,
        anchors: &[Element],
    ) -> Result<(DegreeProfile, Vec<Option<Fraction>>)> {
        let nv = self.template.nvars();
        let mut bounds = [vec![0; nv], vec![0; nv]];
        let mut minimum = [vec![0; nv], vec![0; nv]];
        let mut rows = vec![None; nv];
        let known = evaluate(first, anchors).ok_or(Error::Unlucky)?;
        for variable in 0..nv - 1 {
            let row = if variable == 0 {
                first.clone()
            } else {
                self.thiele_seeded(
                    variable,
                    |t| {
                        let mut p = anchors.to_vec();
                        p[variable] = t;
                        p
                    },
                    Some((anchors[variable], known)),
                )?
            };
            for (side, p) in [&row.numerator, &row.denominator].into_iter().enumerate() {
                let lo = p
                    .into_iter()
                    .map(|m| m.exponents[variable])
                    .min()
                    .unwrap_or(0);
                minimum[side][variable] = lo;
                bounds[side][variable] = p.degree(variable) - lo;
            }
            rows[variable] = Some(row);
        }
        // The final variable is fixed in the oracle and has support bound zero.
        Ok((
            DegreeProfile {
                bounds,
                minimum,
                factor_hint: None,
            },
            rows,
        ))
    }
}

/// A stage of balanced Zippel after its first row, which gave the shape of
/// the later rows (see [`Context::announce_stage_rows`]).
struct StageRows<'a> {
    /// The variable of the stage.
    variable: usize,
    /// The anchor, whose powers are the earlier coordinates of the rows.
    base: &'a [Element],
    /// The terms of the numerator and the denominator of the previous stage.
    terms: [usize; 2],
    /// Whether this is the last stage of the separated variant.
    separate_last: bool,
    /// The degrees and the lowest degrees of the numerator and the
    /// denominator of the first row in the variable of the stage.
    degrees: (u16, u16),
    min_degrees: (u16, u16),
    /// The exponents of the first row in the variable of the stage.
    powers: &'a [Vec<u16>; 2],
}

/// Lift the `side` (0: numerator, 1: denominator) of the previous stage result
/// `old` to the current `variable`: each coefficient of `variable^d` in the rows
/// is a combination of the terms of `old` at the monomial `nodes`, solved by a
/// transposed Vandermonde system.
fn lift_rows(
    template: &Polynomial,
    old: &Polynomial,
    rows: &[Fraction],
    nodes: &[Element],
    variable: usize,
    side: usize,
) -> Polynomial {
    let mut p = template.zero();
    if old.is_zero() {
        return p;
    }
    let system = VandermondeMatrix::new(template.ring(), nodes).expect("distinct nonzero nodes");
    // A power can cancel in some rows. Collect the union of their supports
    // so gaps in the degrees cost no solves or storage.
    let parts = rows[..nodes.len()].iter().map(|r| {
        if side == 0 {
            &r.numerator
        } else {
            &r.denominator
        }
    });
    let mut columns = BTreeMap::new();
    for part in parts.clone() {
        for m in part {
            columns.insert(m.exponents[variable], 0);
        }
    }
    for (i, column) in columns.values_mut().enumerate() {
        *column = i as u32;
    }
    let powers: Vec<_> = columns.keys().copied().collect();
    let mut rhs = Matrix::new(
        nodes.len().try_into().unwrap(),
        powers.len() as u32,
        template.ring().clone(),
    );
    for (i, part) in parts.enumerate() {
        for m in part {
            rhs[(i as u32, columns[&m.exponents[variable]])] = *m.coefficient;
        }
    }
    let coefficients = system.transpose().shifted().solve_many(&rhs).unwrap();
    // All previous variables precede this one in lexicographic order.
    // Visiting their terms first lets us append the new powers in order.
    for (m, row) in old.into_iter().zip(coefficients.row_iter()) {
        let mut exponents = m.exponents.to_vec();
        for (&d, &c) in powers.iter().zip(row) {
            exponents[variable] = d;
            p.append_monomial_back(c, &exponents);
        }
    }
    p
}

/// The value of each monomial of `p` in the first `end` variables at `anchors`.
pub(super) fn monomial_nodes(p: &Polynomial, anchors: &[Element], end: usize) -> Vec<Element> {
    let f = p.ring();
    p.into_iter()
        .map(|m| {
            (0..end).fold(f.one(), |r, j| {
                arith!(f, r * &anchors[j] ^ (m.exponents[j] as u64))
            })
        })
        .collect()
}

/// Fail with [`Error::Unlucky`] unless the Vandermonde nodes `x` are distinct
/// and nonzero.
pub(super) fn distinct_nonzero(f: &Zp64, x: &[Element]) -> Result<()> {
    let mut seen = HashSet::new();
    if x.iter().any(|v| f.is_zero(v) || !seen.insert(*v)) {
        return Err(Error::Unlucky);
    }
    Ok(())
}

#[test]
fn lift_sparse_rows_with_cancellation() {
    use crate::domains::RingOps;
    let f = Zp64::new(101);
    let vars = vec![PolyVariable::Temporary(0), PolyVariable::Temporary(1)];
    let template = Polynomial::new(&f, None, vars.into());
    let nodes = [1, 2, 3, 4].map(|x| f.to_element(x));
    let mut old = template.zero();
    for i in 0..4 {
        old.append_monomial_back(f.one(), &[i, 0]);
    }
    // The constant term 2 - 2^k vanishes at k = 1. The other two
    // coefficients, 3^k and 4^k, are separated by a gap in the support.
    let rows: Vec<_> = (1..=4)
        .map(|k| {
            let mut numerator = template.zero();
            numerator.append_monomial_back(f.sub(&nodes[1], &f.pow(&nodes[1], k)), &[0, 0]);
            numerator.append_monomial_back(f.pow(&nodes[2], k), &[0, 7]);
            numerator.append_monomial_back(f.pow(&nodes[3], k), &[0, 1000]);
            Fraction {
                numerator,
                denominator: template.one(),
            }
        })
        .collect();
    let mut expected = template.zero();
    expected.append_monomial_back(nodes[1], &[0, 0]);
    expected.append_monomial_back(f.neg(&f.one()), &[1, 0]);
    expected.append_monomial_back(f.one(), &[2, 7]);
    expected.append_monomial_back(f.one(), &[3, 1000]);
    assert_eq!(lift_rows(&template, &old, &rows, &nodes, 1, 0), expected);
    assert_eq!(
        lift_rows(&template, &old, &rows, &nodes, 1, 1),
        template.one()
    );
}
