//! Simultaneous interpolation alongside scalar interpolation on the same
//! nodes. No degrees are required. For k independent numerators and a
//! common denominator all of degree d, each node imposes k constraints,
//! so d+1+ceil(d/k) samples can suffice instead of 2d+1.
//!
//! At each node t the column (D, N_1, ..., N_k) must be proportional to
//! y = (1, y_1, ..., y_k). Keep a degree-reduced polynomial basis B of
//! all columns satisfying the nodes so far, initially the identity. Solve
//! B(t)c = y. Replace column j by Bc / c_j, choosing a highest-degree
//! column with c_j nonzero. Multiply every other column by x-t. This
//! spans all solutions since their coordinates at t must be multiples
//! of c. The leading columns remain independent. Only column j has a
//! nonzero denominator at t, so try it when it survives fresh checks.
//!
//! We only store the denominator row of B and its scaled inverse
//! C = prod(x-t_i) B^-1. The latter makes c proportional to C(t)y,
//! avoiding a linear solve per node. The dual update subtracts c_i/c_j
//! times row j from each other row i, and multiplies row j by x-t.
//! The sum of the row degrees of C grows by just one per node. Once D
//! is known each output recovers its own numerator by interpolation.
use super::{
    ben_or_tiwari::OnlineBm,
    context::Context,
    univariate::{embed_times_power, evaluate_dense},
    *,
};
use crate::{
    domains::{Field, RingOps, rational_polynomial::FromNumeratorAndDenominator},
    interpolation::NewtonInterpolator,
    tensors::matrix::VandermondeMatrix,
};

#[derive(Debug)]
pub(super) struct Group {
    indices: Vec<usize>,
    state: Mutex<Option<Basis>>,
}

impl Group {
    pub(super) fn new(indices: impl IntoIterator<Item = usize>) -> Self {
        let mut indices: Vec<_> = indices.into_iter().collect();
        indices.sort_unstable();
        indices.dedup();
        Self {
            indices,
            state: Mutex::default(),
        }
    }

    pub(super) fn restart(&self) -> Self {
        Self {
            indices: self.indices.clone(),
            state: Mutex::default(),
        }
    }
}

/// A lane that starts later sees the predictions at exactly the same
/// prefixes as the first one. No lock is held across an oracle call.
#[derive(Debug, Clone)]
struct Step {
    node: Element,
    good: usize,
    denominator: Option<Arc<Vec<Element>>>,
}

#[derive(Debug)]
struct Basis {
    prime: u64,
    columns: Vec<Column>,
    previous: Option<usize>,
    steps: Vec<Step>,
}

#[derive(Debug)]
struct Column {
    /// First entry of a column of B, padded through the column degree.
    den: Vec<Element>,
    /// Matching row of C, in blocks of k+1 entries per power of x.
    dual: Vec<Element>,
}

impl Basis {
    fn new(f: &Zp64, n: usize) -> Self {
        let columns = (0..n)
            .map(|i| {
                let mut dual = vec![f.zero(); n];
                dual[i] = f.one();
                Column {
                    den: vec![dual[0]],
                    dual,
                }
            })
            .collect();
        Self {
            prime: f.get_prime(),
            columns,
            previous: None,
            steps: Vec::new(),
        }
    }

    fn push(&mut self, f: &Zp64, t: Element, values: &[Element]) {
        let n = values.len();
        let weights: Vec<_> = self
            .columns
            .iter()
            .map(|col| {
                let mut value = f.zero();
                for block in col.dual.rchunks_exact(n) {
                    f.mul_assign(&mut value, &t);
                    for (a, y) in block.iter().zip(values) {
                        f.add_mul_assign(&mut value, a, y);
                    }
                }
                value
            })
            .collect();
        // The nodes of a line are distinct, so C(t) is nonsingular.
        let j = (0..n)
            .filter(|&i| !f.is_zero(&weights[i]))
            .max_by_key(|&i| self.columns[i].den.len())
            .unwrap();
        let inverse = f.inv(&weights[j]);
        let (left, rest) = self.columns.split_at_mut(j);
        let (chosen, right) = rest.split_first_mut().unwrap();
        let mut unchanged = self.previous.replace(j) == Some(j);
        for (other, w) in left
            .iter_mut()
            .zip(&weights[..j])
            .chain(right.iter_mut().zip(&weights[j + 1..]))
        {
            if !f.is_zero(w) {
                unchanged = false;
                let weight = f.mul(w, &inverse);
                debug_assert!(chosen.den.len() >= other.den.len());
                debug_assert!(chosen.dual.len() <= other.dual.len());
                for (a, b) in chosen.den.iter_mut().zip(&other.den) {
                    f.add_mul_assign(a, b, &weight);
                }
                for (a, b) in other.dual.iter_mut().zip(&chosen.dual) {
                    f.sub_mul_assign(a, b, &weight);
                }
            }
            times_linear(f, &mut other.den, 1, t);
        }
        times_linear(f, &mut chosen.dual, n, t);
        let (good, denominator) = if unchanged {
            let last = self.steps.last().unwrap();
            let d = last
                .denominator
                .clone()
                .unwrap_or_else(|| Arc::new(chosen.den.clone()));
            (last.good + 1, Some(d))
        } else {
            (0, None)
        };
        self.steps.push(Step {
            node: t,
            good,
            denominator,
        });
    }
}

/// Multiply a polynomial with blocks of width w by x-t.
fn times_linear(f: &Zp64, p: &mut Vec<Element>, w: usize, t: Element) {
    let minus_t = f.neg(&t);
    p.resize(p.len() + w, f.zero());
    for i in (0..p.len() - w).rev() {
        let a = p[i];
        f.add_assign(&mut p[i + w], &a);
        p[i] = f.mul(&a, &minus_t);
    }
}

pub(super) struct Joint {
    group: Arc<Group>,
    samples: Vec<(Element, Element)>,
    good: usize,
}

impl Joint {
    pub(super) fn new(ctx: &Context<'_>) -> Option<Self> {
        if ctx.settings.denominator_groups.is_empty()
            || ctx.template.nvars() != 1
            || ctx.settings.polynomial
            || ctx.settings.hinted
            || ctx.epoch != 0
            || !ctx.untransformed()
            || !matches!(
                ctx.settings.method,
                ReconstructionMethod::BalancedZippel
                    | ReconstructionMethod::BalancedZippelSeparated
            )
        {
            return None;
        }
        let (index, _) = ctx.black_box.row_source()?;
        let group = ctx
            .settings
            .denominator_groups
            .iter()
            .rev()
            .find(|g| g.indices.binary_search(&index).is_ok())?;
        (group.indices.len() > 1).then(|| Self {
            group: group.clone(),
            samples: Vec::new(),
            good: 0,
        })
    }

    pub(super) fn needed(&self, checks: usize) -> usize {
        checks.saturating_sub(self.good).max(1)
    }

    fn step(&self, ctx: &Context<'_>, t: Element) -> Option<Step> {
        let f = &ctx.field;
        let (_, source) = ctx.black_box.row_source()?;
        let mut state = self.group.state.lock().unwrap();
        if let Some(basis) = state.as_ref().filter(|b| b.prime == f.get_prime())
            && let Some(step) = basis.steps.get(self.samples.len())
        {
            // When a peer had a pole here, its next usable node is later.
            return (step.node == t).then(|| step.clone());
        }
        let mut values = vec![f.one()];
        for &index in &self.group.indices {
            values.push(source.cached_output(&[t], index)?);
        }
        if state.as_ref().is_none_or(|b| b.prime != f.get_prime()) {
            *state = Some(Basis::new(f, values.len()));
        }
        let basis = state.as_mut()?;
        basis.push(f, t, &values);
        basis.steps.last().cloned()
    }

    pub(super) fn add(
        &mut self,
        ctx: &Context<'_>,
        t: Element,
        y: Element,
        checks: usize,
    ) -> Option<Fraction> {
        let step = self.step(ctx, t)?;
        self.samples.push((t, y));
        self.good = step.good;
        if self.good < checks {
            return None;
        }
        let d = step.denominator?;
        if d.len() > usize::from(ctx.degree_bound) + 1 {
            return None;
        }
        let f = &ctx.field;
        let mut num = NewtonInterpolator::with_capacity(f, d.len());
        // Exclude the fresh checks from the interpolation.
        debug_assert!(d.len() <= self.samples.len() - self.good);
        for (x, v) in self.samples.get(..d.len())? {
            num.push(*x, f.mul(v, &evaluate_dense(f, &d, x)))?;
        }
        let (num, _) = num.into_parts();
        let result = Fraction::from_num_den(
            embed_times_power(&ctx.template, 0, num, 0),
            embed_times_power(&ctx.template, 0, d.as_ref().clone(), 0),
            f,
            true,
        );
        // A common zero can hide a bad value in the homogeneous system.
        // Check again after cancellation. The driver also verifies the
        // result at independent points, like any scalar interpolation.
        matches_samples(ctx, &result).then_some(result)
    }
}

/// Check the reduced fraction without inversions, including at any
/// zeros of the predicted denominator that cancelled.
fn matches_samples(ctx: &Context<'_>, result: &Fraction) -> bool {
    let f = &ctx.field;
    let n = result.numerator.to_univariate_from_univariate(0);
    let d = result.denominator.to_univariate_from_univariate(0);
    ctx.cache.iter().all(|(x, v)| {
        v.is_none_or(|y| {
            let den = evaluate_dense(f, &d.coefficients, &x[0]);
            !f.is_zero(&den) && evaluate_dense(f, &n.coefficients, &x[0]) == f.mul(&den, &y)
        })
    })
}

/// Two completed images suffice to remove the parts unique to each.
/// Keep the history local to one call, one prime and a serial output order.
#[derive(Default, Debug)]
pub(super) struct History {
    last: Option<Polynomial>,
    previous: Option<Polynomial>,
    prefix: usize,
}

impl History {
    pub(super) fn record(&mut self, d: &Polynomial, prefix: usize) {
        if self.last.as_ref().is_some_and(|p| p.ring() != d.ring()) {
            *self = Self::default();
        }
        if d.degree(0) != 0 {
            self.previous = self.last.replace(d.clone());
            self.prefix = self.prefix.max(prefix);
        }
    }

    fn prediction(&self) -> Option<Polynomial> {
        let d = self.last.as_ref()?;
        Some(match &self.previous {
            Some(p) => p.univariate_gcd(d),
            None => d.clone(),
        })
    }
}

/// Discover easy siblings without advancing their oracles. For y = N/D
/// and M the product of x-x_i over m nodes, the moments
/// s_j = sum_i x_i^j / (y_i M'(x_i)) have a recurrence with characteristic
/// polynomial N. Indeed sum_k N_k s_{j+k} is the leading interpolation
/// coefficient of x^j D, zero for j + deg D < m-1. A short recurrence
/// therefore gives a cheap test for a small numerator even when D is large.
/// Only positive tests pay for a full interpolation of D.
fn discover(ctx: &Context<'_>, samples: &[(Element, Element)], m: usize) -> Option<Polynomial> {
    let (index, source) = ctx.black_box.row_source()?;
    let count = source.outputs()?;
    if index + 1 >= count {
        return None;
    }
    let f = &ctx.field;
    let nodes: Vec<_> = samples[..m].iter().map(|&(x, _)| x).collect();
    let system = VandermondeMatrix::new(f, &nodes).ok()?;
    let mut prediction: Option<Polynomial> = None;
    for peer in index + 1..count {
        let Some(d) = discover_one(ctx, source, peer, &system, &samples[m..]) else {
            continue;
        };
        if let Some(p) = &prediction {
            let common = p.univariate_gcd(&d);
            if common.degree(0) != 0 {
                return Some(common);
            }
        }
        prediction = Some(d);
    }
    prediction
}

fn discover_one(
    ctx: &Context<'_>,
    source: &dyn session::Values,
    peer: usize,
    system: &VandermondeMatrix<'_, Zp64>,
    checks: &[(Element, Element)],
) -> Option<Polynomial> {
    let f = &ctx.field;
    let xs = system.nodes();
    // Invert the sibling column with one inversion. Zeros and missing
    // values only exclude this peer from the prediction.
    let mut values = Vec::with_capacity(xs.len());
    let mut weights = Vec::with_capacity(xs.len());
    let mut product = f.one();
    for &x in xs {
        let y = source.cached_output(&[x], peer)?;
        if f.is_zero(&y) {
            return None;
        }
        values.push(y);
        weights.push(product);
        f.mul_assign(&mut product, &y);
    }
    let mut inverse = f.inv(&product);
    for (v, prefix) in values.iter_mut().zip(&weights).rev() {
        let y = *v;
        *v = f.mul(&inverse, prefix);
        f.mul_assign(&mut inverse, &y);
    }
    for ((w, v), b) in weights
        .iter_mut()
        .zip(&values)
        .zip(system.ordinary_weights())
    {
        *w = f.mul(v, &b);
    }
    let mut bm = OnlineBm::new(f);
    // Keep the screen subquadratic per peer. A single extra predicted
    // moment is enough to try interpolation, with fresh checks below.
    for _ in 0..(2 * xs.len().isqrt() + 1).min(xs.len() - 1) {
        let mut sum = f.zero();
        for (w, x) in weights.iter_mut().zip(xs) {
            f.add_assign(&mut sum, &*w);
            f.mul_assign(w, x);
        }
        bm.push(f, sum);
        if bm.ready(1) {
            let num = bm.characteristic(f);
            for (v, x) in values.iter_mut().zip(xs) {
                let n = evaluate_dense(f, &num, x);
                if f.is_zero(&n) {
                    return None;
                }
                f.mul_assign(v, &n);
            }
            let mut den = system.solve(&values).ok()?;
            while den.last().is_some_and(|a| f.is_zero(a)) {
                den.pop();
            }
            if den.len() < 2
                || den.len() + num.len() > xs.len()
                || den.len() > ctx.degree_bound as usize + 1
            {
                return None;
            }
            for &(x, _) in checks {
                let y = source.cached_output(&[x], peer)?;
                let d = evaluate_dense(f, &den, &x);
                if f.is_zero(&d) || f.mul(&d, &y) != evaluate_dense(f, &num, &x) {
                    return None;
                }
            }
            return Some(embed_times_power(&ctx.template, 0, den, 0));
        }
    }
    None
}

/// If H is the prediction, interpolate H*f on the scalar nodes. Its
/// degree sum falls by 2 deg gcd(H,D) - deg H. A missing power stays
/// in the residual denominator and an excess power cancels at the end.
pub(super) struct Reuse {
    factor: Option<(Polynomial, Vec<Element>)>,
    poly: NewtonInterpolator<Zp64>,
    holdout: std::collections::VecDeque<(Element, Element)>,
    next: usize,
    scouting: bool,
}

impl Reuse {
    pub(super) fn new(ctx: &Context<'_>) -> Option<Self> {
        let history = ctx.settings.output_factors.as_ref()?.lock().unwrap();
        if ctx.epoch != 0 || !ctx.untransformed() {
            return None;
        }
        let scouting = history.last.as_ref().is_none_or(|d| d.ring() != &ctx.field);
        if scouting && ctx.black_box.row_source().is_none() {
            return None;
        }
        // Wait for the scalar search to use the prefix already paid for
        // by a previous output. Only then compute the GCD and interpolate.
        Some(Self {
            factor: None,
            poly: NewtonInterpolator::with_capacity(&ctx.field, 0),
            holdout: Default::default(),
            scouting,
            next: if scouting {
                6
            } else {
                history
                    .prefix
                    .saturating_sub(ctx.settings.verification_points)
                    .max(1)
            },
        })
    }

    pub(super) fn needed(&self, checks: usize) -> usize {
        self.next
            .saturating_add(checks)
            .saturating_sub(self.poly.len() + self.holdout.len())
            .max(1)
    }

    pub(super) fn add(
        &mut self,
        ctx: &Context<'_>,
        t: Element,
        y: Element,
        checks: usize,
    ) -> Option<Fraction> {
        let f = &ctx.field;
        if self.next == usize::MAX {
            return None;
        }
        self.holdout.push_back((t, y));
        if self.poly.len() + self.holdout.len() < self.next + checks {
            return None;
        }
        if self.factor.is_none() {
            let h = if self.scouting {
                let m = self.holdout.len() - checks;
                let Some(h) = discover(ctx, self.holdout.make_contiguous(), m) else {
                    self.next = m + m.div_ceil(3);
                    return None;
                };
                h
            } else {
                ctx.settings
                    .output_factors
                    .as_ref()?
                    .lock()
                    .unwrap()
                    .prediction()?
            };
            if h.degree(0) == 0 || h.degree(0) > ctx.degree_bound {
                self.next = usize::MAX;
                return None;
            }
            let dense = h.to_univariate_from_univariate(0).coefficients;
            self.factor = Some((h, dense));
        }
        let (factor, dense) = self.factor.as_ref()?;
        while self.holdout.len() > checks {
            let (x, v) = self.holdout.pop_front()?;
            self.poly
                .push(x, f.mul(&v, &evaluate_dense(f, dense, &x)))?;
        }
        let m = self.poly.len();
        let checks: Vec<_> = self
            .holdout
            .iter()
            .map(|&(x, v)| (x, f.mul(&v, &evaluate_dense(f, dense, &x))))
            .collect();
        // Geometric spacing keeps the sum of the quadratic Euclidean
        // searches quadratic. Stop at the first verified convergent.
        self.next = m + m.div_ceil(8);
        let bound = usize::from(ctx.degree_bound);
        let mut result = None;
        crate::poly::univariate::visit_convergents(&self.poly, bound, |a, b| {
            if result.is_some()
                || a.len() > bound + 1
                || a.len() + b.len() > m + 1
                || !checks.iter().all(|(x, v)| {
                    let d = evaluate_dense(f, b, x);
                    !f.is_zero(&d) && evaluate_dense(f, a, x) == f.mul(v, &d)
                })
            {
                return;
            }
            let r = Fraction::from_num_den(
                embed_times_power(&ctx.template, 0, a.to_vec(), 0),
                &embed_times_power(&ctx.template, 0, b.to_vec(), 0) * factor,
                f,
                true,
            );
            if r.denominator.degree(0) <= ctx.degree_bound && matches_samples(ctx, &r) {
                result = Some(r);
            }
        });
        // Seed the following prediction with the part actually recovered.
        // The ordinary search verifies this image independently.
        if self.scouting
            && let Some(image) = &result
        {
            let common = image.denominator.univariate_gcd(factor);
            ctx.settings
                .output_factors
                .as_ref()?
                .lock()
                .unwrap()
                .record(&common, 0);
        }
        result
    }
}
