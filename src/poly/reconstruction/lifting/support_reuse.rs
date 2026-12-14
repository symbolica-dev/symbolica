//! Reconstruction of a later prime image from the support and the frozen
//! rational coefficients of the earlier ones.
//!
//! The unknown coefficients are grouped into homogeneous components (a side and
//! a total degree). A component whose coefficients are all known fixes the
//! scale on every line through the origin, so each remaining component is
//! interpolated from line solves (as in Cuyt–Lee) along powers of one random
//! anchor and a transposed Vandermonde solve on the known support. The smallest
//! components are solved first and moved to the right-hand side of later lines.
//! With one variable, solve the single line directly, using Newton or Cauchy
//! interpolation on dense supports and a linear solve otherwise.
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
    context::{
        Context, DRAWS_PER_SAMPLE, Handover, Hook, LineSamples, evaluate, univariate_coefficient,
    },
    cuyt_lee::{LineProjections, homogeneous_part, line_point},
    keys::Role,
    univariate::embed_times_power,
};
use super::*;
use crate::domains::{
    Field, Ring, RingOps, finite_field::ToFiniteField, rational::Rational,
    rational_polynomial::FromNumeratorAndDenominator,
};
use crate::{arith, interpolation::NewtonInterpolator, poly::univariate::UnivariatePolynomial};
use std::collections::BTreeMap;

type Component = ((usize, u16), Vec<Vec<u16>>);

/// What the lift predicts about the next image, in reduced coordinates.
pub(super) struct Prediction<'a> {
    pub support: &'a [(usize, Vec<u16>)],
    pub frozen: &'a [Option<Rational>],
    pub denominator_factor: Option<Polynomial>,
    pub partial: Option<&'a denominator::PartialFractions>,
    pub expansion: Option<&'a numerator::Expansion>,
}

/// Reconstruct the predicted image in the field and variables of `template`.
/// Restore any univariate denominator factor before verification. Returns
/// `None` when no fully known component can fix the scale, or a frozen
/// coefficient cannot be reduced modulo the prime; fails with
/// [`Error::Unlucky`] when the image does not verify. The context resumes
/// from `handover` and leaves its oracle values and announced points there,
/// and the work is added to `stats`.
pub(super) fn reconstruct(
    template: Polynomial,
    black_box: &mut dyn OutputOracle,
    settings: &Settings,
    prediction: Prediction<'_>,
    handover: &mut Handover,
    stats: &mut ReconstructionStats,
) -> Option<Result<Fraction>> {
    let Prediction {
        support,
        frozen,
        denominator_factor,
        partial,
        expansion,
    } = prediction;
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
    // Transform only the solve. The cache, verification and any fallback
    // at this prime use the original values, even if the factor is wrong.
    if let Some(factor) = &denominator_factor {
        if factor.is_zero() {
            ctx.handover(handover);
            return None;
        }
        let den = factor.to_univariate_from_univariate(0);
        ctx.removed_factors.push((0, [den.one(), den]));
    }
    // A rejected coefficient hypothesis is unlikely to improve with another
    // direction. Fall back immediately; ordinary reconstruction owns retries.
    ctx.stats.attempts = 1;
    let image = if let Some(expansion) = expansion
        && let Some(transform) = expansion.modular(&ctx.field)
    {
        let fixed = [ctx.template.zero(), ctx.template.one()];
        univariate(
            &mut ctx,
            &fixed,
            &[(0..expansion.unknowns).collect(), Vec::new()],
            Some(&transform),
        )
    } else if let Some(partial) = partial
        && let Some(k) = &denominator_factor
        && let Some(image) = interpolate_partial(&mut ctx, &known[1], &components, k, partial)
    {
        image
    } else {
        reconstruct_components(&mut ctx, &known, &components)
    };
    let result = image.and_then(|mut r| {
        if let Some(factor) = denominator_factor {
            r.denominator = &r.denominator * &factor;
        }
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
    announce_checks(ctx);
}

fn announce_checks(ctx: &mut Context<'_>) {
    let checks = ctx.settings.verification_points;
    let key = ctx.epoch_key(Role::ReuseCheck);
    ctx.announce_check_points(
        0,
        checks,
        Hook::SupportReuse,
        Context::announce_raw,
        |ctx, j| ctx.keyed_point(key.with(j as u64)),
    );
}

/// For f = N/(K R), subtract the known A/H from f. With K = H J
/// the transformed samples (K f - A J)/H are U/R with deg U < deg(J R).
/// Use Newton when all of R is known, otherwise budget a dense Cauchy
/// interpolation. Prefer ordinary coefficient reuse if it is cheaper.
fn interpolate_partial(
    ctx: &mut Context<'_>,
    known_den: &Polynomial,
    components: &[Component],
    k: &Polynomial,
    partial: &denominator::PartialFractions,
) -> Option<Result<Fraction>> {
    if partial.degree() == 0 || k.degree(0) < partial.degree() {
        return None;
    }
    let degree = known_den.degree(0);
    let num = k.degree(0) - partial.degree() + degree;
    let den = if components.iter().any(|((side, _), _)| *side == 1) {
        degree
    } else {
        0
    };
    if num == 0 || num as usize + den as usize >= components.len() {
        return None;
    }
    let fixed = if den == 0 {
        known_den.clone()
    } else {
        known_den.monomial(k.ring().one(), vec![degree])
    };
    Some(univariate(
        ctx,
        &[k.zero(), fixed],
        &[(0..num).collect(), (0..den).collect()],
        Some(&partial.modular(k)?),
    ))
}

/// With one variable there is just one line. When only a consecutive
/// interval of numerator powers is unknown, starting at m, interpolate
/// (y D - N_known)/t^m by Newton. When both sides are dense and only the
/// leading denominator coefficient is known, interpolate y and recover
/// the fraction by Cauchy reconstruction modulo the product of the nodes.
fn univariate(
    ctx: &mut Context<'_>,
    known: &[Polynomial; 2],
    powers: &[Vec<u16>; 2],
    transform_pair: Option<&[Polynomial; 2]>,
) -> Result<Fraction> {
    let [num, den] = powers;
    let mut line = LineSamples::new(ctx, |t| vec![t]);
    let n = num.len() + den.len();
    if ctx.announcing() {
        ctx.announce_line(&line, 0, n as u64, Hook::SupportReuse);
        announce_checks(ctx);
    }
    let consecutive = |p: &[u16]| p.windows(2).all(|w| w[1] == w[0] + 1);
    let dense_fraction = !den.is_empty()
        && den[0] == 0
        && consecutive(den)
        && known[1].nterms() == 1
        && known[1].degree(0) as usize == den.len()
        && known[0].is_zero()
        && num.first() == Some(&0);
    if (!den.is_empty() && !dense_fraction) || !consecutive(num) {
        let fixed = known
            .each_ref()
            .map(|p| p.to_univariate_from_univariate(0).coefficients);
        return ctx.line_solve(&mut line, num, den, Some(&fixed));
    }
    let f = ctx.field.clone();
    let [a, b] = known.each_ref().map(|p| p.to_univariate_from_univariate(0));
    let transform =
        transform_pair.map(|pair| pair.each_ref().map(|p| p.to_univariate_from_univariate(0)));
    let mut interpolant = NewtonInterpolator::with_capacity(&f, n);
    let draws = ((n + 1) * DRAWS_PER_SAMPLE) as u64;
    let mut announced = n as u64;
    for _ in 0..draws {
        let t = line.next_t();
        if let Some(mut y) = ctx.probe(&[t])? {
            if let Some([offset, factor]) = &transform {
                let d = factor.evaluate(&t);
                if f.is_zero(&d) {
                    return Err(Error::Unlucky);
                }
                y = f.div(&f.sub(&y, &offset.evaluate(&t)), &d);
            }
            if !dense_fraction {
                y = arith!(f, &y * &b.evaluate(&t) - a.evaluate(&t));
                if num[0] != 0 {
                    // LineSamples only draws nonzero nodes.
                    y = f.div(&y, &f.pow(&t, num[0] as u64));
                }
            }
            if interpolant.push(t, y).is_some() {
                if interpolant.len() == n {
                    break;
                }
                continue;
            }
        }
        announced = ctx.announce_one_more(&line, announced, draws, Hook::SupportReuse);
    }
    if interpolant.len() != n {
        return Err(Error::Unlucky);
    }
    let (coefficients, master) = interpolant.into_parts();
    let mut image = if dense_fraction {
        let row = UnivariatePolynomial::reconstruct_residue(
            &f,
            coefficients,
            master.into(),
            num.len() - 1,
            den.len(),
        )
        .ok_or(Error::Unlucky)?;
        Fraction {
            numerator: embed_times_power(&ctx.template, 0, row.numerator, 0),
            denominator: embed_times_power(&ctx.template, 0, row.denominator, 0),
        }
    } else {
        Fraction {
            numerator: &known[0] + &embed_times_power(&ctx.template, 0, coefficients, num[0]),
            denominator: known[1].clone(),
        }
    };
    if let Some([offset, factor]) = transform_pair {
        image.numerator = offset * &image.denominator + factor * &image.numerator;
    }
    Ok(image)
}

fn reconstruct_components(
    ctx: &mut Context<'_>,
    initial: &[Polynomial; 2],
    components: &[Component],
) -> Result<Fraction> {
    let f = ctx.field.clone();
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
    if base.len() == 1 && !components.is_empty() {
        return univariate(ctx, initial, &powers, None);
    }
    if ctx.announcing() {
        announce_plan(ctx, components, &base, check_first_line);
    }
    let mut known = initial.clone();
    let mut projections = LineProjections::new(initial);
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
        let coefficients = ctx.template.solve_shifted_power_sums(&nodes, &values);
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
