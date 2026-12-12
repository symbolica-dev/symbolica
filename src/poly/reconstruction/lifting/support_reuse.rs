//! Reconstruction of a later prime image from the support and the frozen
//! rational coefficients of the earlier ones.
//!
//! The unknown coefficients are grouped into homogeneous components (a side and
//! a total degree). A component whose coefficients are all known fixes the
//! scale on every line through the origin, so each remaining component is
//! interpolated from line solves (as in Cuyt–Lee) along powers of one random
//! anchor and a transposed Vandermonde solve on the known support. The smallest
//! components are solved first and moved to the right-hand side of later lines.
//!
//! The anchor and the points of the final check have roles of their own, and
//! the samples of a line come from the stream keyed by the line (see
//! [`Context::line_key`]). A line's samples therefore do not depend on how many
//! points the previous lines needed, and different outputs with the same seed
//! share them. The reconstruction that follows a refuted reuse at the same
//! prime receives its oracle values: the only line of a univariate function
//! is the line of both.
use super::super::{
    balanced::distinct_nonzero,
    context::{Context, Handover, Hook, LineSamples, evaluate, univariate_coefficient},
    cuyt_lee::{LineProjections, homogeneous_part, line_point},
    keys::Role,
};
use super::*;
use crate::arith;
use crate::domains::{
    Ring, RingOps, finite_field::ToFiniteField, rational::Rational,
    rational_polynomial::FromNumeratorAndDenominator,
};
use std::collections::BTreeMap;

type Component = ((usize, u16), Vec<Vec<u16>>);

/// Reconstruct the image on `support`, with the coefficients in `frozen`
/// known, in the field and variables of `template`, a zero polynomial. Returns
/// `None` when no fully known component can fix the scale, or a frozen
/// coefficient cannot be reduced modulo the prime; fails with
/// [`Error::Unlucky`] when the image does not verify. The context resumes
/// from `handover` and leaves its oracle values and announced points there,
/// and the work is added to `stats`.
pub(super) fn reconstruct(
    template: Polynomial,
    black_box: &mut dyn OutputOracle,
    settings: &Settings,
    support: &[(usize, Vec<u16>)],
    frozen: &[Option<Rational>],
    handover: &mut Handover,
    stats: &mut ReconstructionStats,
) -> Option<Result<Fraction>> {
    let field = template.ring().clone();
    let mut known = [template.zero(), template.zero()];
    let mut groups = BTreeMap::<(usize, u16), Vec<Vec<u16>>>::new();
    for ((side, ex), c) in support.iter().zip(frozen) {
        let degree: u64 = ex.iter().map(|e| *e as u64).sum();
        let Ok(degree) = u16::try_from(degree) else {
            return None;
        };
        let group = groups.entry((*side, degree)).or_default();
        if let Some(c) = c {
            if field.is_zero(&c.denominator_ref().to_finite_field(&field)) {
                return None;
            }
            known[*side].append_monomial(c.to_finite_field(&field), ex);
        } else {
            group.push(ex.clone());
        }
    }
    // A partially known coefficient of t cannot normalize an individual line.
    // Wait until one whole homogeneous component is known and nonzero here.
    if !groups.iter().any(|(&(side, degree), ex)| {
        ex.is_empty() && !homogeneous_part(&known[side], degree).is_zero()
    }) {
        return None;
    }
    let mut components: Vec<_> = groups
        .into_iter()
        .filter(|(_, ex)| !ex.is_empty())
        .collect();
    components.sort_by_key(|((side, degree), ex)| (ex.len(), *degree, 1 - *side));
    // The known support fixes all degrees; the degree bound is unused here.
    let degree_bound = settings.starting_degree_bound();
    let mut ctx = Context::new(field, template, black_box, settings, degree_bound);
    ctx.resume(handover);
    // A rejected coefficient hypothesis is unlikely to improve with another
    // direction. Fall back immediately; ordinary reconstruction owns retries.
    ctx.stats.attempts = 1;
    let result = reconstruct_components(&mut ctx, &known, &components).and_then(|r| {
        if ctx.verify_at(&r, ctx.epoch_key(Role::ReuseCheck))? {
            Ok(Fraction::from_num_den(
                r.numerator,
                r.denominator,
                &ctx.field,
                true,
            ))
        } else {
            Err(Error::Unlucky)
        }
    });
    if result.is_ok() {
        ctx.note_success();
    } else {
        // The reconstruction that follows at this prime need not read what
        // the reuse announced.
        ctx.note_failure();
    }
    stats.add_image(&ctx.stats);
    ctx.handover(handover);
    Some(result)
}

/// Announce everything that [`reconstruct_components`] and the check after it
/// read unless something fails: the samples of every line that the
/// components solve, each where the first component that needs it solves it
/// with one unknown per remaining component, the check of the first line,
/// and the points of the final check. They depend only on the support, so
/// the whole plan goes with the first request.
fn announce_plan(
    ctx: &mut Context<'_>,
    components: &[Component],
    base: &[Element],
    check_first_line: bool,
) {
    let f = ctx.field.clone();
    let checks = ctx.settings.verification_points;
    let shift = vec![f.zero(); base.len()];
    let lines = components.iter().map(|(_, ex)| ex.len()).max().unwrap_or(0);
    // The components are sorted by their number of unknowns, so the first
    // one that needs line `i` only moves forward.
    let mut first = 0;
    for i in 0..lines {
        while components[first].1.len() <= i {
            first += 1;
        }
        let unknowns = components.len() - first;
        let samples = unknowns
            + if i == 0 && check_first_line {
                checks
            } else {
                0
            };
        let direction: Vec<_> = base.iter().map(|a| f.pow(a, i as u64 + 1)).collect();
        let line = LineSamples::new(ctx, |t| line_point(&f, &shift, &direction, t));
        ctx.announce_line(&line, 0, samples as u64, Hook::SupportReuse);
    }
    let key = ctx.epoch_key(Role::ReuseCheck);
    ctx.announce_check_points(
        0,
        checks,
        Hook::SupportReuse,
        Context::announce_raw,
        |ctx, j| ctx.keyed_point(key.with(j as u64)),
    );
}

fn reconstruct_components(
    ctx: &mut Context<'_>,
    initial: &[Polynomial; 2],
    components: &[Component],
) -> Result<Fraction> {
    let f = ctx.field.clone();
    let mut known = initial.clone();
    let mut projections = LineProjections::new(initial);
    let mut powers = [Vec::new(), Vec::new()];
    for ((side, degree), _) in components {
        powers[*side].push(*degree);
    }
    let mut base = ctx.epoch_point(Role::ReuseBase);
    base[0] = f.one();
    let shift = vec![f.zero(); base.len()];
    let mut lines = Vec::<Fraction>::new();
    // Check the first line early when substantial interpolation remains. This
    // rejects wrong fully known components before paying for every direction.
    let check_first_line = components.iter().map(|(_, ex)| ex.len()).sum::<usize>()
        > components.len() + ctx.settings.verification_points;
    if ctx.announcing() {
        announce_plan(ctx, components, &base, check_first_line);
    }
    for ((side, degree), exponents) in components {
        let nodes: Vec<_> = exponents
            .iter()
            .map(|ex| {
                ex.iter()
                    .zip(&base)
                    .fold(f.one(), |v, (e, a)| arith!(f, v * a ^ (*e as u64)))
            })
            .collect();
        distinct_nonzero(&f, &nodes)?;
        let correction = homogeneous_part(&known[*side], *degree);
        let mut values = Vec::with_capacity(exponents.len());
        for i in 0..exponents.len() {
            let direction: Vec<_> = base.iter().map(|a| f.pow(a, i as u64 + 1)).collect();
            if i == lines.len() {
                let fixed = projections.evaluate(&f, &direction);
                let mut samples = LineSamples::new(ctx, |t| line_point(&f, &shift, &direction, t));
                let line = ctx.line_solve(&mut samples, &powers[0], &powers[1], Some(&fixed))?;
                if lines.is_empty() && check_first_line {
                    verify_line(ctx, &mut samples, &line)?;
                }
                lines.push(line);
            }
            let line = &lines[i];
            let p = if *side == 0 {
                &line.numerator
            } else {
                &line.denominator
            };
            values.push(f.sub(
                &univariate_coefficient(p, 0, *degree),
                &correction.replace_all(&direction),
            ));
        }
        let coefficients = ctx
            .template
            .solve_shifted_transposed_vandermonde(&nodes, &values);
        for (ex, c) in exponents.iter().zip(coefficients) {
            projections.add_term(*side, *degree, ex, c);
            known[*side].append_monomial(c, ex);
        }
        powers[*side].retain(|d| *d != *degree);
    }
    let [numerator, denominator] = known;
    Ok(Fraction {
        numerator,
        denominator,
    })
}

/// Check a solved line at fresh points before the remaining lines are paid
/// for: the samples of the line after those that the solve read.
fn verify_line(
    ctx: &mut Context<'_>,
    samples: &mut LineSamples<impl Fn(Element) -> Vec<Element>>,
    line: &Fraction,
) -> Result<()> {
    let mut checked = 0;
    for _ in 0..ctx.verification_samples() {
        let t = samples.next_t();
        let point = samples.point(t);
        if ctx.has_cached_probe(&point) {
            continue;
        }
        if let Some(y) = ctx.probe(&point)? {
            // direction[0] = 1, and the line is stored as a polynomial in x_0.
            if evaluate(line, &point) != Some(y) {
                return Err(Error::Unlucky);
            }
            checked += 1;
            if checked == ctx.settings.verification_points {
                return Ok(());
            }
        }
    }
    Err(Error::Unlucky)
}
