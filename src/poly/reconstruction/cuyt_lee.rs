//! Cuyt–Lee reconstruction with Zippel interpolation, as in FireFly
//! (arXiv:1904.00009, Sect. 2.2).
//!
//! The function is restricted to lines `shift + t * z` with `z_0 = 1`. Thiele
//! interpolation along one line gives the total degrees of numerator and
//! denominator; on every further line a linear solve (FireFly Eq. (27)) gives
//! the coefficients of the powers of `t`, normalized by the constant term of
//! the denominator. Once the contributions of the shift are removed, the
//! coefficient of `t^d` is the value at `z` of the homogeneous part of degree
//! `d`, so each part is interpolated in `z_1..z_{n-1}` by Zippel interpolation
//! with a total-degree bound (`zippel`).
//!
//! The pruned variant divides out monomial factors seen in univariate slices,
//! prefers a shift with zero coordinates, stops each Zippel interpolation early
//! and reconstructs the parts with the fewest possible terms first, so that
//! later line solves have fewer unknowns.
//!
//! The degree slices run through the anchor of the epoch, the shift and the
//! base of the directions are keyed points of the epoch, and the samples `t`
//! of a line come from the stream keyed by the line, that is by the shift and
//! the direction (see [`Context::line_key`]).
use super::*;
use super::{
    balanced::{distinct_nonzero, monomial_nodes},
    ben_or_tiwari::{OnlineBm, Ratio, recover},
    context::{Context, DRAWS_PER_SAMPLE, Hook, LineSamples, univariate_coefficient},
    keys::Role,
};
use crate::{
    arith,
    domains::{Field, Ring, RingOps},
    tensors::matrix::Matrix,
};
use std::{
    collections::{HashMap, HashSet},
    mem,
};

impl Context<'_> {
    /// Cuyt–Lee, pruned if `prune`, after degree slices along every variable.
    pub(super) fn cuyt_lee(&mut self, prune: bool) -> Result<Fraction> {
        if self.template.nvars() == 1 {
            return self.thiele(0, |t| vec![t]);
        }
        let degree_anchor = self.epoch_point(Role::Anchor);
        if self.announcing() {
            // Every slice reads its first samples, and the reconstruction
            // then starts at the origin (see `cuyt_lee_bounded`).
            let samples = self.min_thiele_samples(false);
            for variable in 0..self.template.nvars() {
                let line = LineSamples::new(self, |t| {
                    let mut p = degree_anchor.clone();
                    p[variable] = t;
                    p
                });
                self.announce_line(&line, 0, samples, Hook::CuytLeeSlices);
            }
            let origin = vec![self.field.zero(); self.template.nvars()];
            self.announce(&origin, Priority::Certain, Hook::Origin);
        }
        let mut bounds = [Vec::new(), Vec::new()];
        let mut minimum = [Vec::new(), Vec::new()];
        for variable in 0..self.template.nvars() {
            let slice = self.thiele(variable, |t| {
                let mut p = degree_anchor.clone();
                p[variable] = t;
                p
            })?;
            bounds[0].push(slice.numerator.degree(variable));
            bounds[1].push(slice.denominator.degree(variable));
            for (side, p) in [&slice.numerator, &slice.denominator]
                .into_iter()
                .enumerate()
            {
                let lo = if prune {
                    p.into_iter()
                        .map(|m| m.exponents[variable])
                        .min()
                        .unwrap_or(0)
                } else {
                    0
                };
                minimum[side].push(lo);
                bounds[side][variable] -= lo;
            }
        }
        self.cuyt_lee_profile(prune, bounds, minimum)
    }

    /// Cuyt–Lee with known per-variable degree `bounds` above the `minimum`
    /// exponents, which are divided out as monomial factors.
    pub(super) fn cuyt_lee_profile(
        &mut self,
        prune: bool,
        bounds: [Vec<u16>; 2],
        minimum: [Vec<u16>; 2],
    ) -> Result<Fraction> {
        let f = self.field.clone();
        // Generic slices expose factors shared by every term. Reduce the
        // degrees before homogenization, without additional discovery probes.
        self.monomial_factors = minimum.iter().flatten().any(|d| *d != 0).then_some(minimum);
        let result = self.cuyt_lee_bounded(prune, &bounds);
        // Clear the transformation on errors too, before another attempt can
        // reuse the original cached probes for degree discovery.
        let factors = self.monomial_factors.take();
        result.map(|mut r| {
            if let Some([n, d]) = factors {
                r.numerator = &r.numerator * &self.template.monomial(f.one(), n);
                r.denominator = &r.denominator * &self.template.monomial(f.one(), d);
            }
            r
        })
    }

    /// Find a shift with a value, the first line and its degrees, then
    /// reconstruct the homogeneous parts from the highest degree down, or,
    /// pruned, the smallest parts first (see [`Self::cuyt_lee_components`]).
    fn cuyt_lee_bounded(&mut self, prune: bool, bounds: &[Vec<u16>; 2]) -> Result<Fraction> {
        let f = self.field.clone();
        let mut shift = vec![f.zero(); self.template.nvars()];
        if self.probe(&shift)?.is_none() {
            if prune {
                let trial = self.epoch_point(Role::Shift);
                let mut found = false;
                for i in 0..shift.len() {
                    shift[i] = trial[i];
                    if self.probe(&shift)?.is_some() {
                        found = true;
                        break;
                    }
                    shift[i] = f.zero();
                }
                if !found {
                    for i in 0..shift.len() {
                        shift[i] = trial[i];
                        if self.probe(&shift)?.is_some() {
                            found = true;
                            break;
                        }
                    }
                }
                if !found {
                    return Err(Error::Unlucky);
                }
            } else {
                shift = self.epoch_point(Role::Shift);
            }
        }
        let mut base = self.epoch_point(Role::DirectionBase);
        base[0] = f.one();
        let first = self.thiele(0, |t| line_point(&f, &shift, &base, t))?;
        let nd = first.numerator.degree(0);
        let dd = first.denominator.degree(0);
        if let Some(factors) = &self.monomial_factors {
            for (degree, powers) in [nd, dd].into_iter().zip(factors) {
                if degree as u64 + powers.iter().map(|d| *d as u64).sum::<u64>()
                    > self.degree_bound as u64
                {
                    return Err(Error::Unlucky);
                }
            }
        }
        let first = normalize_constant(first)?;
        if prune {
            return self.cuyt_lee_components(&shift, &base, first, bounds);
        }
        let num_powers: Vec<_> = (&first.numerator)
            .into_iter()
            .map(|m| m.exponents[0])
            .collect();
        let den_powers: Vec<_> = (&first.denominator)
            .into_iter()
            .map(|m| m.exponents[0])
            .filter(|d| *d != 0)
            .collect();
        let mut lines = HashMap::from([(base.clone(), first)]);
        let mut reconstructed = Vec::new();
        let announcing = self.announcing();
        let race = self
            .settings
            .ben_or_tiwari_race
            .then_some(self.settings.verification_points);
        let mut wins = 0;
        // A line solve reads the first samples of its line, one per unknown.
        let unknowns = (num_powers.len() + den_powers.len()) as u64;
        for (side, degree) in [(0, nd), (1, dd)] {
            let mut output = self.template.zero();
            let mut corrections = self.template.zero();
            for d in (0..=degree).rev() {
                let template = self.template.clone();
                let correction = homogeneous_part(&corrections, d);
                let component = zippel(
                    &template,
                    &base,
                    d,
                    &bounds[side],
                    0,
                    announcing,
                    race,
                    &mut wins,
                    |direction, need| {
                        if !lines.contains_key(direction) {
                            let mut line =
                                LineSamples::new(self, |t| line_point(&f, &shift, direction, t));
                            if need == Need::Announce {
                                self.announce_line(&line, 0, unknowns, Hook::Zippel);
                                return Ok(f.zero());
                            }
                            let r = self.line_solve(&mut line, &num_powers, &den_powers, None)?;
                            lines.insert(direction.to_vec(), r);
                        }
                        if need == Need::Announce {
                            return Ok(f.zero());
                        }
                        let r = &lines[direction];
                        let p = if side == 0 {
                            &r.numerator
                        } else {
                            &r.denominator
                        };
                        Ok(f.sub(
                            &univariate_coefficient(p, 0, d),
                            &correction.replace_all(direction),
                        ))
                    },
                )?;
                self.stats.ben_or_tiwari_interpolations += mem::take(&mut wins);
                let mut homogeneous = self.template.zero();
                for m in &component {
                    let sum: u32 = m.exponents.iter().skip(1).map(|e| *e as u32).sum();
                    if sum > d as u32 {
                        return Err(Error::Unlucky);
                    }
                    let mut ex = m.exponents.to_vec();
                    ex[0] = d - sum as u16;
                    homogeneous.append_monomial(*m.coefficient, &ex);
                }
                // Undo the shift degree by degree: the translated lower-degree
                // terms are subtracted from the lines of the next parts.
                let translated = translate(&homogeneous, &shift);
                corrections = corrections + (&translated - &homogeneous);
                output = output + homogeneous;
            }
            reconstructed.push(output);
        }
        Ok(Fraction {
            numerator: reconstructed.remove(0),
            denominator: reconstructed.remove(0),
        })
    }

    /// The pruned reconstruction: the homogeneous parts with the fewest
    /// possible terms first, each removed from the later line solves. The
    /// directions are powers of `base`.
    fn cuyt_lee_components(
        &mut self,
        shift: &[Element],
        base: &[Element],
        first: Fraction,
        bounds: &[Vec<u16>; 2],
    ) -> Result<Fraction> {
        let f = self.field.clone();
        let mut powers: [Vec<u16>; 2] = [
            (&first.numerator)
                .into_iter()
                .map(|m| m.exponents[0])
                .collect(),
            (&first.denominator)
                .into_iter()
                .map(|m| m.exponents[0])
                .filter(|d| *d != 0)
                .collect(),
        ];
        for p in &mut powers {
            p.sort_unstable();
        }
        let mut lines = HashMap::from([(base.to_vec(), first)]);
        let mut known = [self.template.zero(), self.template.one()];
        // The degree bounds give an upper bound on each component's number of
        // terms. Small components on either side can finish before large ones
        // need new directions.
        let sizes = [
            homogeneous_sizes(&bounds[0], powers[0].iter().copied().max().unwrap_or(0)),
            homogeneous_sizes(&bounds[1], powers[1].iter().copied().max().unwrap_or(0)),
        ];
        let mut components: Vec<_> = powers
            .iter()
            .enumerate()
            .flat_map(|(s, ds)| ds.iter().map(move |d| (s, *d)))
            .collect();
        let denominator_work = powers[1]
            .iter()
            .fold(0u64, |n, &d| n.saturating_add(sizes[1][d as usize]));
        let largest_numerator = powers[0]
            .iter()
            .map(|&d| sizes[0][d as usize])
            .max()
            .unwrap_or(0);
        // Finishing an inexpensive denominator avoids carrying its unknowns
        // through a large numerator component. Otherwise interleave both sides.
        let denominator_first = denominator_work < largest_numerator;
        components.sort_by_key(|&(side, d)| {
            (
                usize::from(denominator_first && side == 0),
                sizes[side][d as usize],
                d,
                1 - side,
            )
        });
        let announcing = self.announcing();
        let race = self
            .settings
            .ben_or_tiwari_race
            .then_some(self.settings.verification_points);
        let mut wins = 0;
        for (side, d) in components {
            let template = self.template.clone();
            let component = zippel(
                &template,
                base,
                d,
                &bounds[side],
                self.settings.verification_points,
                announcing,
                race,
                &mut wins,
                |direction, need| {
                    if !lines.contains_key(direction) {
                        let mut line =
                            LineSamples::new(self, |t| line_point(&f, shift, direction, t));
                        if need == Need::Announce {
                            // The solve reads the first samples of the line,
                            // one per unknown.
                            let unknowns = (powers[0].len() + powers[1].len()) as u64;
                            self.announce_line(&line, 0, unknowns, Hook::Zippel);
                            return Ok(f.zero());
                        }
                        let fixed = [
                            homogeneous_line(&known[0], direction),
                            homogeneous_line(&known[1], direction),
                        ];
                        let r = self.line_solve(&mut line, &powers[0], &powers[1], Some(&fixed))?;
                        lines.insert(direction.to_vec(), r);
                    }
                    if need == Need::Announce {
                        return Ok(f.zero());
                    }
                    let r = &lines[direction];
                    Ok(univariate_coefficient(
                        if side == 0 {
                            &r.numerator
                        } else {
                            &r.denominator
                        },
                        0,
                        d,
                    ))
                },
            )?;
            self.stats.ben_or_tiwari_interpolations += mem::take(&mut wins);
            for m in &component {
                let sum: u32 = m.exponents.iter().skip(1).map(|e| *e as u32).sum();
                if sum > d as u32 {
                    return Err(Error::Unlucky);
                }
                let mut ex = m.exponents.to_vec();
                ex[0] = d - sum as u16;
                known[side].append_monomial(*m.coefficient, &ex);
            }
            powers[side].retain(|power| *power != d);
        }
        let inverse_shift: Vec<_> = shift.iter().map(|x| f.neg(x)).collect();
        Ok(Fraction {
            numerator: translate(&known[0], &inverse_shift),
            denominator: translate(&known[1], &inverse_shift),
        })
    }

    /// Solve for the coefficients of the powers `num_powers` and `den_powers`
    /// of `t` on the line `shift + t * direction` (FireFly Eq. (27)), whose
    /// samples are `line`. The constant denominator coefficient fixes the
    /// scale on every line. `known` holds the coefficients of the parts
    /// already reconstructed, which are moved to the right-hand side.
    ///
    /// The samples `t` are the next usable ones of `line`, which a check of
    /// the line can then continue at fresh points.
    pub(super) fn line_solve(
        &mut self,
        line: &mut LineSamples<impl Fn(Element) -> Vec<Element>>,
        num_powers: &[u16],
        den_powers: &[u16],
        known: Option<&[Vec<Element>; 2]>,
    ) -> Result<Fraction> {
        let f = self.field.clone();
        let n = num_powers.len() + den_powers.len();
        let degree = num_powers
            .iter()
            .chain(den_powers)
            .copied()
            .max()
            .unwrap_or(0) as usize;
        let degree = degree.max(known.map_or(0, |v| {
            v.iter().map(|p| p.len().saturating_sub(1)).max().unwrap()
        }));
        let mut data = Vec::new();
        let mut rhs = Vec::new();
        let mut seen = HashSet::new();
        let draws = n * DRAWS_PER_SAMPLE + DRAWS_PER_SAMPLE;
        // The solve reads the next `n` samples of the line, and one more for
        // each that it skips, within its draws.
        let end = line.position() + draws as u64;
        let mut announced = self.announce_line(
            line,
            line.position(),
            (line.position() + n as u64).min(end),
            Hook::LineSolve,
        );
        for _ in 0..draws {
            let t = line.next_t();
            if !seen.insert(t) {
                announced = self.announce_one_more(line, announced, end, Hook::LineSolve);
                continue;
            }
            let Some(y) = self.probe(&line.point(t))? else {
                announced = self.announce_one_more(line, announced, end, Hook::LineSolve);
                continue;
            };
            let mut powers = vec![f.one(); degree + 1];
            for j in 1..powers.len() {
                powers[j] = f.mul(&powers[j - 1], &t);
            }
            data.extend(num_powers.iter().map(|j| powers[*j as usize]));
            data.extend(
                den_powers
                    .iter()
                    .map(|j| arith!(f, -(&y * &powers[*j as usize]))),
            );
            rhs.push(if let Some(known) = known {
                let eval = |p: &[Element]| {
                    p.iter()
                        .zip(&powers)
                        .fold(f.zero(), |mut v, (c, t)| arith!(f, v += c * t, v))
                };
                arith!(f, &y * &eval(&known[1]) - eval(&known[0]))
            } else {
                y
            });
            if rhs.len() == n {
                break;
            }
        }
        if rhs.len() != n {
            return Err(Error::Unlucky);
        }
        self.stats.linear_solves += 1;
        let matrix = Matrix::from_linear(data, n as u32, n as u32, f.clone()).unwrap();
        let solution = matrix
            .solve(&Matrix::new_vec(rhs, f))
            .map_err(|_| Error::Unlucky)?;
        let mut num = self.template.zero();
        let mut den = self.template.zero();
        if let Some(known) = known {
            for (p, cs) in [&mut num, &mut den].into_iter().zip(known) {
                for (d, c) in cs.iter().enumerate() {
                    let mut ex = vec![0; self.template.nvars()];
                    ex[0] = d as u16;
                    p.append_monomial(*c, &ex);
                }
            }
        } else {
            den = self.template.one();
        }
        for i in 0..n {
            let mut ex = vec![0; self.template.nvars()];
            ex[0] = if i < num_powers.len() {
                num_powers[i]
            } else {
                den_powers[i - num_powers.len()]
            };
            if i < num_powers.len() {
                num.append_monomial(solution[(i as u32, 0)], &ex);
            } else {
                den.append_monomial(solution[(i as u32, 0)], &ex);
            }
        }
        Ok(Fraction {
            numerator: num,
            denominator: den,
        })
    }
}

/// Scale `r` so that the constant term of its denominator is one.
fn normalize_constant(mut r: Fraction) -> Result<Fraction> {
    let c = r.denominator.get_constant();
    if r.denominator.ring().is_zero(&c) {
        return Err(Error::Unlucky);
    }
    r.numerator = r.numerator.div_coeff(&c);
    r.denominator = r.denominator.div_coeff(&c);
    Ok(r)
}

/// The point `shift + t * direction`.
pub(super) fn line_point(
    f: &Zp64,
    shift: &[Element],
    direction: &[Element],
    t: Element,
) -> Vec<Element> {
    shift
        .iter()
        .zip(direction)
        .map(|(s, z)| arith!(f, s + &(&t * z)))
        .collect()
}

/// The terms of `p` of total degree `degree`.
pub(super) fn homogeneous_part(p: &Polynomial, degree: u16) -> Polynomial {
    let mut r = p.zero();
    for m in p {
        if m.exponents.iter().map(|e| *e as u32).sum::<u32>() == degree as u32 {
            r.append_monomial(*m.coefficient, m.exponents);
        }
    }
    r
}

/// The number of possible monomials of each total degree up to `degree`
/// within the per-variable `bounds`. Saturation affects scheduling only, never
/// an interpolation bound.
pub(super) fn homogeneous_sizes(bounds: &[u16], degree: u16) -> Vec<u64> {
    let mut counts = vec![0u64; degree as usize + 1];
    counts[0] = 1;
    for &bound in bounds {
        let mut next = vec![0u64; counts.len()];
        for (d, n) in next.iter_mut().enumerate() {
            for e in 0..=d.min(bound as usize) {
                *n = n.saturating_add(counts[d - e]);
            }
        }
        counts = next;
    }
    counts
}

/// The coefficients of `p(t * direction)` as a polynomial in `t`.
pub(super) fn homogeneous_line(p: &Polynomial, direction: &[Element]) -> Vec<Element> {
    let f = p.ring();
    let mut bounds = vec![0; p.nvars()];
    let mut degree = 0;
    for m in p {
        let mut total = 0;
        for (bound, &e) in bounds.iter_mut().zip(m.exponents) {
            *bound = (*bound).max(e as usize);
            total += e as usize;
        }
        degree = degree.max(total);
    }
    let powers: Vec<Vec<_>> = bounds
        .iter()
        .zip(direction)
        .map(|(&bound, x)| {
            let mut powers = vec![f.one(); bound + 1];
            for i in 1..powers.len() {
                powers[i] = f.mul(&powers[i - 1], x);
            }
            powers
        })
        .collect();
    let mut result = vec![f.zero(); degree + 1];
    for m in p {
        let mut c = *m.coefficient;
        let mut degree = 0;
        for (&e, powers) in m.exponents.iter().zip(&powers) {
            degree += e as usize;
            if e != 0 {
                f.mul_assign(&mut c, &powers[e as usize]);
            }
        }
        f.add_assign(&mut result[degree], &c);
    }
    result
}

/// `p(x + shift)`.
fn translate(p: &Polynomial, shift: &[Element]) -> Polynomial {
    let mut r = p.clone();
    for (i, s) in shift.iter().enumerate() {
        if p.ring().is_zero(s) {
            continue;
        }
        r = r.shift_var_cached(i, s);
    }
    r
}

/// What [`zippel`] asks of its oracle at a direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Need {
    /// The value at the direction.
    Value,
    /// Nothing yet: zippel will ask for the value later, so the oracle can
    /// announce the points that it will read for it (see
    /// [`Context::announce`]). The answer is ignored.
    Announce,
}

/// The direction of Zippel interpolation for the `i`-th row of the
/// transposed Vandermonde system of `step` when `variable` is added: powers
/// of the anchors before it, a power of its own anchor, and the anchors after
/// it.
fn zippel_direction(
    f: &Zp64,
    anchors: &[Element],
    variable: usize,
    i: usize,
    step: usize,
) -> Vec<Element> {
    let mut point = anchors.to_vec();
    for k in 1..variable {
        point[k] = f.pow(&anchors[k], i as u64);
    }
    point[variable] = f.pow(&anchors[variable], step as u64 + 1);
    point
}

/// Zippel interpolation of a homogeneous part of total degree `degree`,
/// dehomogenized with `x_0 = 1`, from its values `oracle(z, Need::Value)` at
/// points `z` with `z_0 = 1`. Variable `k` is added with Newton interpolation
/// at powers of `anchors[k]`; the support found so far gives the transposed
/// Vandermonde systems. `bounds` are per-variable degree bounds. With
/// `early_checks > 0` a coefficient finishes after that many consecutive
/// vanishing Newton differences.
///
/// When `announcing`, the directions that a step will certainly need are
/// handed to `oracle` with [`Need::Announce`] before the step (see
/// [`Context::announce`]).
///
/// With `race = Some(checks)`, Ben-Or–Tiwari interpolation with `checks`
/// checks runs next to every Newton interpolation on the same samples, which
/// are powers of the anchor (see [`super::ben_or_tiwari`]), and finishes a
/// coefficient when it is ready before Newton interpolation; `wins` counts
/// those coefficients.
#[allow(clippy::too_many_arguments)]
fn zippel(
    template: &Polynomial,
    anchors: &[Element],
    degree: u16,
    bounds: &[u16],
    early_checks: usize,
    announcing: bool,
    race: Option<usize>,
    wins: &mut usize,
    mut oracle: impl FnMut(&[Element], Need) -> Result<Element>,
) -> Result<Polynomial> {
    let f = template.ring();
    let mut p = template.constant(oracle(anchors, Need::Value)?);
    for variable in 1..template.nvars() {
        if p.is_zero() {
            return Ok(p);
        }
        let nodes = monomial_nodes(&p, anchors, variable);
        distinct_nonzero(f, &nodes)?;
        let exponents: Vec<_> = (&p).into_iter().map(|m| m.exponents.to_vec()).collect();
        // Homogeneity supplies both a lower and an upper bound. Factoring out
        // x_k^lower before Newton interpolation is particularly effective for
        // a high-total-degree coefficient with small individual degrees.
        let remaining: u32 = bounds[0] as u32
            + bounds[variable + 1..]
                .iter()
                .map(|d| *d as u32)
                .sum::<u32>();
        let mut lower = Vec::new();
        let mut widths = Vec::new();
        for ex in &exponents {
            let used: u32 = ex.iter().map(|d| *d as u32).sum();
            if used > degree as u32 {
                return Err(Error::Unlucky);
            }
            let hi = (bounds[variable] as u32).min(degree as u32 - used);
            let lo = (degree as u32).saturating_sub(used + remaining);
            if lo > hi {
                return Err(Error::Unlucky);
            }
            lower.push(lo as u16);
            widths.push((hi - lo) as usize);
        }
        let mut active: Vec<_> = (0..p.nterms()).collect();
        let mut values: Vec<Vec<Polynomial>> = vec![Vec::new(); p.nterms()];
        let mut differences: Vec<Vec<Element>> = vec![Vec::new(); p.nterms()];
        let mut zero_runs = vec![0; p.nterms()];
        let mut finished = vec![false; p.nterms()];
        let mut solved = template.zero();
        let mut xs = Vec::new();
        let max_width = widths.iter().copied().max().unwrap();
        // The Ben-Or–Tiwari race of each coefficient, dropped once it cannot
        // finish before Newton interpolation: after `n` samples at step
        // `n - 1`, with `2L + checks <= n`, so before step `widths[index]`.
        let mut ratio = race.map(|_| Ratio::new(f, anchors[variable]));
        let mut bms: Vec<Option<OnlineBm>> = match race {
            Some(checks) => widths
                .iter()
                .map(|&width| (checks <= width).then(|| OnlineBm::new(f)))
                .collect(),
            None => Vec::new(),
        };
        // The directions of each step announced so far: those of its rows
        // `1..=announced[step]`.
        let mut announced = if announcing {
            vec![0; max_width + 1]
        } else {
            Vec::new()
        };
        for j in 0..=max_width {
            if announcing && j > 0 {
                // A coefficient that is still active takes part in every step
                // up to the first at which it can finish: its last step, or
                // with early checks the step at which its run of vanishing
                // differences can first reach `early_checks`. Each step has
                // one row per active coefficient.
                // A race can first finish at the step of its recovery bound.
                let last_steps: Vec<usize> = active
                    .iter()
                    .map(|&index| {
                        let newton = if early_checks > 0 {
                            widths[index].min(j - 1 + early_checks - zero_runs[index])
                        } else {
                            widths[index]
                        };
                        match (race, bms.get(index)) {
                            (Some(checks), Some(Some(bm))) => {
                                newton.min(bm.len() + bm.needed(checks) - 1)
                            }
                            _ => newton,
                        }
                    })
                    .collect();
                for (step, announced) in announced.iter_mut().enumerate().skip(j) {
                    let rows = last_steps.iter().filter(|&&last| last >= step).count();
                    if rows == 0 {
                        break;
                    }
                    for i in *announced + 1..=rows {
                        oracle(
                            &zippel_direction(f, anchors, variable, i, step),
                            Need::Announce,
                        )?;
                    }
                    *announced = (*announced).max(rows);
                }
            }
            let x = f.pow(&anchors[variable], j as u64 + 1);
            if xs.contains(&x) {
                return Err(Error::Unlucky);
            }
            xs.push(x);
            let cs = if j == 0 {
                p.coefficients.clone()
            } else {
                let active_nodes: Vec<_> = active.iter().map(|i| nodes[*i]).collect();
                let mut rhs = Vec::new();
                for i in 1..=active.len() {
                    // `zippel_direction`, with the power of this step's
                    // anchor computed once.
                    let mut point = anchors.to_vec();
                    for k in 1..variable {
                        point[k] = f.pow(&anchors[k], i as u64);
                    }
                    point[variable] = x;
                    rhs.push(f.sub(&oracle(&point, Need::Value)?, &solved.replace_all(&point)));
                }
                template.solve_shifted_transposed_vandermonde(&active_nodes, &rhs)
            };
            let inverse_differences: Vec<_> = if early_checks > 0 {
                xs[..j].iter().map(|t| f.inv(&f.sub(&x, t))).collect()
            } else {
                Vec::new()
            };
            for (index, c) in active.iter().copied().zip(cs) {
                let c = arith!(f, &c / &(&x ^ (lower[index] as u64)));
                values[index].push(template.constant(c));
                if early_checks > 0 {
                    let mut delta = c;
                    for (old, inverse) in differences[index].iter().zip(&inverse_differences) {
                        arith!(f, delta -= old, delta *= inverse);
                    }
                    zero_runs[index] = if f.is_zero(&delta) {
                        zero_runs[index] + 1
                    } else {
                        0
                    };
                    differences[index].push(delta);
                }
                if j == widths[index] || (early_checks > 0 && zero_runs[index] >= early_checks) {
                    let coefficient =
                        Polynomial::newton_interpolation(&xs, &values[index], variable);
                    let mut ex = exponents[index].clone();
                    ex[variable] = lower[index];
                    solved = solved + coefficient * &template.monomial(f.one(), ex);
                    finished[index] = true;
                } else if let (Some(checks), Some(slot)) = (race, bms.get_mut(index))
                    && let Some(bm) = slot
                {
                    // The samples are `g(x_0 a^j)` with `x_0 = a`, the anchor.
                    bm.push(f, c);
                    if 2 * bm.terms() + checks > widths[index] {
                        *slot = None;
                    } else if bm.ready(checks) {
                        let ratio = ratio.as_mut().unwrap();
                        let terms = recover(
                            template,
                            bm,
                            ratio,
                            &anchors[variable],
                            widths[index] as u16,
                        );
                        if let Some(terms) = terms {
                            let mut ex = exponents[index].clone();
                            for (e, c) in terms {
                                ex[variable] = lower[index] + e;
                                solved.append_monomial(c, &ex);
                            }
                            finished[index] = true;
                            *wins += 1;
                        } else {
                            *slot = None;
                        }
                    }
                }
            }
            active.retain(|i| !finished[*i]);
            if active.is_empty() {
                break;
            }
        }
        p = solved;
    }
    Ok(p)
}
