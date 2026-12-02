//! Balanced Zippel reconstruction (Smirnov–Zeng, arXiv:2409.19099, Sect. 2.5).
//!
//! The function is reconstructed one variable at a time. A univariate row along
//! the first variable gives the start; for each further variable `x_k`, rows
//! along `x_k` at points whose earlier coordinates are powers of a random base
//! are scaled to the previous result and lifted by transposed Vandermonde
//! solves, one per coefficient of `x_k`. The degrees and exponents of the first
//! row of a stage predict the later rows (`degree_row`).
//!
//! The separated variant assumes that the denominator is `g(x_1..x_{n-1}) h(x_n)`:
//! the rows along the last variable then share their denominator. When the
//! slices of `Automatic` suggest a dense denominator in the other variables, it
//! hands those variables to pruned Cuyt–Lee instead.
use super::*;
use super::{
    automatic::DegreeProfile,
    context::{Context, evaluate, univariate_coefficient},
};
use crate::domains::{Field, Ring, RingOps};
use std::collections::HashSet;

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
            // Consume it so ordinary fallback chooses a fresh anchor.
            initial
        } else {
            let anchors = pilot
                .as_ref()
                .map_or_else(|| self.random_point(), |p| p.point.clone());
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
        for variable in 1..self.template.nvars() {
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
            // At geometric power one, this base reproduces the pilot's fixed
            // coordinates. Its row can therefore be reused without new probes.
            let base = if surveyed_rows.get(variable).is_some_and(Option::is_some) {
                anchors.clone()
            } else if last && let Some(pilot) = &pilot {
                pilot.point.clone()
            } else {
                self.random_point()
            };
            let polys = [&result.numerator, &result.denominator];
            let z = polys.iter().map(|p| p.nterms()).max().unwrap();
            let mut nodes = Vec::new();
            for p in polys {
                let x = monomial_nodes(p, &base, variable);
                distinct_nonzero(&self.field, &x)?;
                nodes.push(x);
            }
            let mut rows: Vec<Fraction> = Vec::new();
            let mut degrees: Option<(u16, u16)> = None;
            let mut min_degrees = (0, 0);
            let mut row_powers = [Vec::new(), Vec::new()];
            let mut completed: [Option<Polynomial>; 2] = [None, None];
            for i in 1..=z {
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
                } else {
                    self.thiele_seeded(
                        variable,
                        |t| {
                            let mut p = point.clone();
                            p[variable] = t;
                            p
                        },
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
                degrees.get_or_insert((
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
    let parts: Vec<_> = rows
        .iter()
        .take(old.nterms())
        .map(|r| {
            if side == 0 {
                &r.numerator
            } else {
                &r.denominator
            }
        })
        .collect();
    let degree = parts.iter().map(|p| p.degree(variable)).max().unwrap_or(0);
    let mut p = template.zero();
    if old.is_zero() {
        return p;
    }
    for d in 0..=degree {
        let rhs: Vec<_> = parts
            .iter()
            .map(|r| univariate_coefficient(r, variable, d))
            .collect();
        let cs = template.solve_shifted_transposed_vandermonde(nodes, &rhs);
        for (c, m) in cs.into_iter().zip(old) {
            let mut ex = m.exponents.to_vec();
            ex[variable] = d;
            p.append_monomial(c, &ex);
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
                f.mul(&r, &f.pow(&anchors[j], m.exponents[j] as u64))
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
