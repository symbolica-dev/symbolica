//! Reconstruction of a later prime image from the support and the frozen
//! rational coefficients of the earlier ones.
//!
//! The unknown coefficients are grouped into homogeneous components (a side and
//! a total degree). A component whose coefficients are all known fixes the
//! scale on every line through the origin, so each remaining component is
//! interpolated from line solves (as in Cuyt–Lee) along powers of one random
//! anchor and a transposed Vandermonde solve on the known support. The smallest
//! components are solved first and moved to the right-hand side of later lines.
use super::super::{
    balanced::distinct_nonzero,
    context::{Context, evaluate, univariate_coefficient},
    cuyt_lee::{homogeneous_line, homogeneous_part},
};
use super::*;
use crate::domains::{
    Ring, RingOps, finite_field::ToFiniteField, rational::Rational,
    rational_polynomial::FromNumeratorAndDenominator,
};
use rand::{SeedableRng, rngs::StdRng};
use std::collections::BTreeMap;

/// Salt of the per-line sample streams (ASCII "lineruse").
const LINE_SEED_SALT: u64 = 0x6c696e6572657573;
/// The 64-bit golden ratio, which spreads the seeds of consecutive lines.
const LINE_SEED_STRIDE: u64 = 0x9e3779b97f4a7c15;

type Component = ((usize, u16), Vec<Vec<u16>>);

/// Reconstruct the image in `field` on `support`, with the coefficients in
/// `frozen` known. Returns `None` when no fully known component can fix the
/// scale, or a frozen coefficient cannot be reduced modulo the prime; fails
/// with [`Error::Unlucky`] when the image does not verify. The work is added to
/// `stats`.
pub(super) fn reconstruct(
    field: Zp64,
    variables: Arc<Vec<PolyVariable>>,
    black_box: &mut BlackBox<'_>,
    settings: &Settings,
    support: &[(usize, Vec<u16>)],
    frozen: &[Option<Rational>],
    stats: &mut ReconstructionStats,
) -> Option<Result<Fraction>> {
    let template = Polynomial::new(&field, None, variables);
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
    // A rejected coefficient hypothesis is unlikely to improve with another
    // direction. Fall back immediately; ordinary reconstruction owns retries.
    ctx.stats.attempts = 1;
    let result = reconstruct_components(&mut ctx, &known, &components).and_then(|r| {
        if ctx.verify(&r)? {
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
    stats.add_image(&ctx.stats);
    Some(result)
}

fn reconstruct_components(
    ctx: &mut Context<'_>,
    initial: &[Polynomial; 2],
    components: &[Component],
) -> Result<Fraction> {
    let f = ctx.field.clone();
    let mut known = initial.clone();
    let mut powers = [Vec::new(), Vec::new()];
    for ((side, degree), _) in components {
        powers[*side].push(*degree);
    }
    let mut anchors = ctx.random_point();
    anchors[0] = f.one();
    let shift = vec![f.zero(); anchors.len()];
    let mut lines = Vec::<Fraction>::new();
    // Check the first line early when substantial interpolation remains. This
    // rejects wrong fully known components before paying for every direction.
    let check_first_line = components.iter().map(|(_, ex)| ex.len()).sum::<usize>()
        > components.len() + ctx.settings.verification_points;
    for ((side, degree), exponents) in components {
        let nodes: Vec<_> = exponents
            .iter()
            .map(|ex| {
                ex.iter()
                    .zip(&anchors)
                    .fold(f.one(), |v, (e, a)| f.mul(&v, &f.pow(a, *e as u64)))
            })
            .collect();
        distinct_nonzero(&f, &nodes)?;
        let correction = homogeneous_part(&known[*side], *degree);
        let mut values = Vec::with_capacity(exponents.len());
        for i in 0..exponents.len() {
            let direction: Vec<_> = anchors.iter().map(|a| f.pow(a, i as u64 + 1)).collect();
            if i == lines.len() {
                let fixed = [
                    homogeneous_line(&known[0], &direction),
                    homogeneous_line(&known[1], &direction),
                ];
                // A line's sample sequence must not depend on how many points
                // previous lines required. Different outputs with the same
                // seed can then share prefixes of their vector oracle probes.
                let seed =
                    ctx.settings.seed ^ (i as u64).wrapping_mul(LINE_SEED_STRIDE) ^ LINE_SEED_SALT;
                let previous_rng = std::mem::replace(&mut ctx.rng, StdRng::seed_from_u64(seed));
                let line = ctx.line_solve(&shift, &direction, &powers[0], &powers[1], Some(&fixed));
                ctx.rng = previous_rng;
                let line = line?;
                if lines.is_empty() && check_first_line {
                    verify_line(ctx, &direction, &line)?;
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

/// Check a solved line at fresh points before the remaining lines are paid for.
fn verify_line(ctx: &mut Context<'_>, direction: &[Element], line: &Fraction) -> Result<()> {
    let f = ctx.field.clone();
    let mut checked = 0;
    for _ in 0..ctx.verification_samples() {
        let t = ctx.random_nonzero();
        let point: Vec<_> = direction.iter().map(|x| f.mul(x, &t)).collect();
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
