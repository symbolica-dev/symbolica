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
use crate::tensors::matrix::VandermondeMatrix;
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
        let mut projections = LineProjections::new(&known);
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
                        let fixed = projections.evaluate(&f, direction);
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
                projections.add_term(side, d, &ex, *m.coefficient);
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

/// Project completed homogeneous parts onto each new line. Since the first
/// coordinate of every direction is one, terms differing only in its exponent
/// share a monomial value across degrees and across both sides. Record the
/// products once in prefix order, then evaluate each distinct product once
/// per direction.
pub(super) struct LineProjections {
    indices: HashMap<(usize, usize, u16), usize>,
    products: Vec<(usize, usize, u16)>,
    powers: Vec<Vec<Element>>,
    values: Vec<Element>,
    parts: [Vec<Vec<(usize, Element)>>; 2],
}

impl LineProjections {
    pub(super) fn new(known: &[Polynomial; 2]) -> Self {
        let field = known[0].ring();
        let mut projections = Self {
            indices: HashMap::new(),
            products: Vec::new(),
            powers: vec![vec![field.one()]; known[0].nvars()],
            values: vec![field.one()],
            parts: [vec![], vec![]],
        };
        // The normalized denominator starts with a constant. With support
        // reuse, the frozen coefficients are already known as well.
        for (side, polynomial) in known.iter().enumerate() {
            for term in polynomial {
                let degree = term.exponents.iter().sum();
                projections.add_term(side, degree, term.exponents, *term.coefficient);
            }
        }
        projections
    }

    pub(super) fn add_term(
        &mut self,
        side: usize,
        degree: u16,
        exponents: &[u16],
        coefficient: Element,
    ) {
        let parts = &mut self.parts[side];
        let degree = usize::from(degree);
        if degree >= parts.len() {
            parts.resize_with(degree + 1, Vec::new);
        }
        let mut prefix = 0;
        for (variable, &exponent) in exponents.iter().enumerate().skip(1) {
            if exponent == 0 {
                continue;
            }
            let product = (prefix, variable, exponent);
            prefix = *self.indices.entry(product).or_insert_with(|| {
                let powers = &mut self.powers[variable];
                if powers.len() <= usize::from(exponent) {
                    powers.resize(usize::from(exponent) + 1, self.values[0]);
                }
                self.products.push(product);
                self.products.len()
            });
        }
        parts[degree].push((prefix, coefficient));
    }

    pub(super) fn evaluate(&mut self, f: &Zp64, direction: &[Element]) -> [Vec<Element>; 2] {
        debug_assert!(f.is_one(&direction[0]));
        for (powers, x) in self.powers.iter_mut().zip(direction) {
            for i in 1..powers.len() {
                powers[i] = f.mul(&powers[i - 1], x);
            }
        }
        self.values.truncate(1);
        for &(prefix, variable, exponent) in &self.products {
            let power = &self.powers[variable][usize::from(exponent)];
            self.values.push(f.mul(&self.values[prefix], power));
        }
        self.parts.each_ref().map(|parts| {
            parts
                .iter()
                .map(|terms| {
                    let mut value = f.zero();
                    for &(index, coefficient) in terms {
                        f.add_mul_assign(&mut value, &coefficient, &self.values[index]);
                    }
                    value
                })
                .collect()
        })
    }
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
        // Once a coefficient is known, keep its sparse powers of the new
        // variable together, indexed by the corresponding Vandermonde node.
        let mut solved: Vec<Option<Vec<(u16, Element)>>> = vec![None; p.nterms()];
        let mut differences: Vec<Vec<Element>> = vec![Vec::new(); p.nterms()];
        let mut zero_runs = vec![0; p.nterms()];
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
        let mut active_nodes: Vec<Element>;
        let mut system = None;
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
                if system.is_none() {
                    active_nodes = active.iter().map(|i| nodes[*i]).collect();
                    system =
                        Some(VandermondeMatrix::new(f, &active_nodes).map_err(|_| Error::Unlucky)?);
                }
                // A solved coefficient g_k contributes g_k(x) * node_k^i
                // to row i. Evaluate it once at this step's x, then advance
                // all the rows by multiplication.
                let mut rhs = vec![f.zero(); active.len()];
                for (terms, node) in solved.iter().zip(&nodes) {
                    let Some(terms) = terms else { continue };
                    let mut value = f.zero();
                    for &(e, c) in terms {
                        f.add_mul_assign(&mut value, &c, &f.pow(&x, u64::from(e)));
                    }
                    for row in &mut rhs {
                        f.mul_assign(&mut value, node);
                        f.sub_assign(row, &value);
                    }
                }
                for (i, row) in rhs.iter_mut().enumerate() {
                    // `zippel_direction`, with the power of this step's
                    // anchor computed once.
                    let mut point = anchors.to_vec();
                    for k in 1..variable {
                        point[k] = f.pow(&anchors[k], i as u64 + 1);
                    }
                    point[variable] = x;
                    f.add_assign(row, &oracle(&point, Need::Value)?);
                }
                system
                    .as_ref()
                    .unwrap()
                    .transpose()
                    .shifted()
                    .solve(&rhs)
                    .unwrap()
            };
            let inverse_differences: Vec<_> =
                xs[..j].iter().map(|t| f.inv(&f.sub(&x, t))).collect();
            let mut finished = 0;
            for (index, c) in active.iter().copied().zip(cs) {
                let c = if lower[index] == 0 {
                    c
                } else {
                    arith!(f, &c / &(&x ^ (lower[index] as u64)))
                };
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
                if j == widths[index] || (early_checks > 0 && zero_runs[index] >= early_checks) {
                    // The divided differences already are the Newton
                    // coefficients. Expand the nested products in place.
                    let mut coefficients = mem::take(&mut differences[index]);
                    for k in (0..j).rev() {
                        for l in k..j {
                            let next = coefficients[l + 1];
                            f.sub_mul_assign(&mut coefficients[l], &xs[k], &next);
                        }
                    }
                    solved[index] = Some(
                        coefficients
                            .into_iter()
                            .enumerate()
                            .filter(|(_, c)| !f.is_zero(c))
                            .map(|(e, c)| (lower[index] + e as u16, c))
                            .collect(),
                    );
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
                        if let Some(mut terms) = terms {
                            for (e, _) in &mut terms {
                                *e += lower[index];
                            }
                            terms.sort_unstable_by_key(|(e, _)| *e);
                            solved[index] = Some(terms);
                            *wins += 1;
                        } else {
                            *slot = None;
                        }
                    }
                }
                finished += usize::from(solved[index].is_some());
            }
            if finished == 0 {
                continue;
            }
            if finished == active.len() {
                break;
            }
            // A geometric system can itself be rebuilt in linear time.
            // Limit incremental updates to a few deletions per step.
            if finished > 4 {
                system = None;
            } else if let Some(system) = &mut system {
                // Delete backwards so earlier positions remain valid.
                for (position, &index) in active.iter().enumerate().rev() {
                    if solved[index].is_some() {
                        system.remove(position).unwrap();
                    }
                }
            }
            active.retain(|i| solved[*i].is_none());
        }
        // Prefixes and the powers within each prefix are in lexicographic order.
        p = template.zero();
        for (mut ex, terms) in exponents.into_iter().zip(solved) {
            for (e, c) in terms.ok_or(Error::Unlucky)? {
                ex[variable] = e;
                p.append_monomial_back(c, &ex);
            }
        }
    }
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zippel_removes_finished_coefficients_in_node_order() {
        let f = Zp64::new(101);
        let vars = crate::symbol!("x", "y", "z")
            .into_var_map()
            .unwrap()
            .unwrap();
        let mut p = Polynomial::new(&f, None, vars);
        // In the last variable the degree bounds make the two ends of
        // the active set finish together, before the middle coefficients.
        for i in 0..=8 {
            p.append_monomial_back(f.to_element(u64::from(i) + 1), &[0, i, (8 - i).min(5)]);
        }
        let anchors = [1, 2, 3].map(|x| f.to_element(x));
        let result = zippel(
            &p,
            &anchors,
            8,
            &[4, 8, 5],
            0,
            false,
            None,
            &mut 0,
            |point, _| Ok(p.replace_all(point)),
        )
        .unwrap();
        assert_eq!(result, p);
    }

    #[test]
    fn incremental_projections_match_direct_substitution() {
        let f = Zp64::new(101);
        let vars = crate::symbol!("x", "y", "z")
            .into_var_map()
            .unwrap()
            .unwrap();
        let p = Polynomial::new(&f, None, vars);
        let mut known = [p.zero(), p.one()];
        known[1].append_monomial(f.to_element(5), &[0, 2, 1]);
        let mut projections = LineProjections::new(&known);
        // Share y²z across sides and degrees, then extend the cached powers.
        for (side, ex, c) in [(0, [3, 2, 1], 7), (1, [1, 2, 1], 2), (0, [0, 2, 4], 11)] {
            known[side].append_monomial(f.to_element(c), &ex);
            projections.add_term(side, ex.iter().sum(), &ex, f.to_element(c));
            for direction in [[1, 2, 3], [1, 7, 0], [1, 5, 11]] {
                let direction = direction.map(|x| f.to_element(x));
                let fixed = projections.evaluate(&f, &direction);
                for t in 0..=6 {
                    let t = f.to_element(t);
                    let point = line_point(&f, &[f.zero(); 3], &direction, t);
                    for (coeffs, p) in fixed.iter().zip(&known) {
                        let value = coeffs
                            .iter()
                            .rev()
                            .fold(f.zero(), |v, c| f.add(&f.mul(&v, &t), c));
                        assert_eq!(value, p.replace_all(&point));
                    }
                }
            }
        }
    }
}
