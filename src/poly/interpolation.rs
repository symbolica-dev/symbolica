//! Polynomial interpolation shared by GCD, factorization and reconstruction.
use super::{
    PolyVariable, PositiveExponent, polynomial::MultivariatePolynomial,
    univariate::UnivariatePolynomial,
};
use crate::{arith, domains::Field, tensors::matrix::VandermondeMatrix};
use std::{collections::HashSet, sync::Arc};

/// Outcome of adding one sample to a streaming interpolator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
pub enum InterpolationStep {
    /// The candidate still needs fresh samples.
    NeedMore,
    /// The requested number of fresh samples agreed. This is a heuristic
    /// stopping criterion, not a degree bound. Further samples may refute it.
    Done,
    /// A repeated node, pole or undefined difference. Try a different point.
    Unlucky,
}

/// The two consecutive convergents of the Thiele continued fraction.
/// Reconstruction batches the inversion of the difference with other inversions.
pub(super) struct Thiele<F: Field> {
    nodes: Vec<(F::Element, F::Element)>,
    p_prev: UnivariatePolynomial<F>,
    q_prev: UnivariatePolynomial<F>,
    p: UnivariatePolynomial<F>,
    q: UnivariatePolynomial<F>,
}

impl<F: Field> Thiele<F> {
    pub(super) fn new(template: &UnivariatePolynomial<F>) -> Self {
        Self {
            nodes: Vec::new(),
            p_prev: template.one(),
            q_prev: template.zero(),
            p: template.zero(),
            q: template.one(),
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub(super) fn degree(&self) -> usize {
        self.p.degree().max(self.q.degree())
    }

    pub(super) fn agrees(&self, x: &F::Element, y: &F::Element) -> bool {
        let f = &self.p.ring;
        let d = self.q.evaluate(x);
        !self.is_empty() && !f.is_zero(&d) && f.mul(y, &d) == self.p.evaluate(x)
    }

    // Division-free reciprocal differences (arXiv:2409.08757, Eqs. (6)-(7)).
    // Check every intermediate denominator, but invert only the last.
    pub(super) fn difference(
        &self,
        x: &F::Element,
        mut n: F::Element,
    ) -> Option<(F::Element, F::Element)> {
        let f = &self.p.ring;
        let mut d = f.one();
        for (node, a) in &self.nodes {
            let den = arith!(f, &n - &(a * &d));
            if f.is_zero(&den) {
                return None;
            }
            n = arith!(f, &(x - node) * &d);
            d = den;
        }
        Some((n, d))
    }

    pub(super) fn advance(&mut self, x: F::Element, b: F::Element) {
        if let Some((last, _)) = self.nodes.last() {
            let factor = &self.p.monomial(self.p.ring.one(), 1) - &self.p.constant(last.clone());
            let p = self.p.clone().mul_coeff(&b) + &factor * &self.p_prev;
            let q = self.q.clone().mul_coeff(&b) + &factor * &self.q_prev;
            self.p_prev = std::mem::replace(&mut self.p, p);
            self.q_prev = std::mem::replace(&mut self.q, q);
        } else {
            self.p = self.p.constant(b.clone());
        }
        self.nodes.push((x, b));
    }

    pub(super) fn into_parts(self) -> (UnivariatePolynomial<F>, UnivariatePolynomial<F>) {
        (self.p, self.q)
    }
}

/// Incremental rational interpolation by Thiele reciprocal differences.
/// Supply distinct points in any order, skipping poles of the sampled function.
/// Agreeing samples check the current convergent without adding a node.
pub struct ThieleInterpolator<F: Field> {
    fraction: Thiele<F>,
    seen: HashSet<F::Element>,
    confirmations: usize,
    checks: usize,
}

impl<F: Field> ThieleInterpolator<F> {
    /// Start an empty interpolator. Panics if `confirmations` is zero.
    pub fn new(field: &F, variable: Arc<PolyVariable>, confirmations: usize) -> Self {
        assert!(confirmations > 0);
        Self {
            fraction: Thiele::new(&UnivariatePolynomial::new(field, None, variable)),
            seen: HashSet::new(),
            confirmations,
            checks: 0,
        }
    }

    /// Add a sample `y = f(x)`. An unlucky point leaves the candidate unchanged.
    pub fn push(&mut self, x: F::Element, y: F::Element) -> InterpolationStep {
        if !self.seen.insert(x.clone()) {
            return InterpolationStep::Unlucky;
        }
        if self.fraction.agrees(&x, &y) {
            self.checks += 1;
            return if self.checks >= self.confirmations {
                InterpolationStep::Done
            } else {
                InterpolationStep::NeedMore
            };
        }
        self.checks = 0;
        let field = &self.fraction.p.ring;
        if field.is_zero(&self.fraction.q.evaluate(&x)) {
            return InterpolationStep::Unlucky;
        }
        let Some((n, d)) = self.fraction.difference(&x, y) else {
            return InterpolationStep::Unlucky;
        };
        self.fraction.advance(x, field.div(&n, &d));
        InterpolationStep::NeedMore
    }

    /// Evaluate the current candidate, or return `None` before the first
    /// sample or at a pole.
    pub fn evaluate(&self, x: &F::Element) -> Option<F::Element> {
        if self.fraction.is_empty() {
            return None;
        }
        let f = &self.fraction.p.ring;
        let inverse = f.try_inv(&self.fraction.q.evaluate(x))?;
        Some(f.mul(&self.fraction.p.evaluate(x), &inverse))
    }

    /// Take the current numerator and denominator, up to a common scale.
    /// Returns `None` before the first sample. No confirmations are required.
    pub fn into_rational_function(
        self,
    ) -> Option<(UnivariatePolynomial<F>, UnivariatePolynomial<F>)> {
        (!self.fraction.is_empty()).then(|| self.fraction.into_parts())
    }
}

/// Incremental polynomial interpolation using Newton differences.
pub struct NewtonInterpolator<F: Field> {
    field: F,
    variable: Arc<PolyVariable>,
    coefficients: Vec<F::Element>,
    modulus: Vec<F::Element>,
    confirmations: usize,
    checks: usize,
}

impl<F: Field> NewtonInterpolator<F> {
    /// Start an empty interpolator. Panics if `confirmations` is zero.
    pub fn new(field: &F, variable: Arc<PolyVariable>, confirmations: usize) -> Self {
        assert!(confirmations > 0);
        Self {
            field: field.clone(),
            variable,
            coefficients: Vec::new(),
            modulus: vec![field.one()],
            confirmations,
            checks: 0,
        }
    }

    /// Add a sample `y = f(x)`. A repeated node leaves the interpolant unchanged.
    pub fn push(&mut self, x: F::Element, y: F::Element) -> InterpolationStep {
        let f = &self.field;
        let Some(inverse) = f.try_inv(&evaluate_dense(f, &self.modulus, &x)) else {
            return InterpolationStep::Unlucky;
        };
        let residual = f.sub(&y, &evaluate_dense(f, &self.coefficients, &x));
        if self.modulus.len() > 1 && f.is_zero(&residual) {
            self.checks += 1;
        } else {
            self.checks = 0;
        }
        newton_step(
            f,
            &mut self.coefficients,
            &mut self.modulus,
            &f.mul(&residual, &inverse),
            &x,
        );
        if self.checks >= self.confirmations {
            InterpolationStep::Done
        } else {
            InterpolationStep::NeedMore
        }
    }

    /// Evaluate the current polynomial, or return `None` before the first sample.
    pub fn evaluate(&self, x: &F::Element) -> Option<F::Element> {
        (self.modulus.len() > 1).then(|| evaluate_dense(&self.field, &self.coefficients, x))
    }

    /// Take the interpolating polynomial, or return `None` before the first
    /// sample. No confirmations are required.
    pub fn into_polynomial(self) -> Option<UnivariatePolynomial<F>> {
        (self.modulus.len() > 1).then(|| {
            UnivariatePolynomial::from_coefficients(&self.field, self.coefficients, self.variable)
        })
    }
}

/// The dense polynomial `p` at `x`.
pub(super) fn evaluate_dense<F: Field>(f: &F, p: &[F::Element], x: &F::Element) -> F::Element {
    // `(move value * x) + c` is two in-place ring calls, which is faster here
    // than the general sum that `value * x + c` would be.
    p.iter().rev().fold(f.zero(), |mut value, c| {
        arith!(f, value *= x, value += c, value)
    })
}

/// Add the sample at `node` with Newton coefficient `c` to the dense
/// `interpolant` and `modulus`: `interpolant += c modulus`, then
/// `modulus *= x - node`.
pub(super) fn newton_step<F: Field>(
    f: &F,
    interpolant: &mut Vec<F::Element>,
    modulus: &mut Vec<F::Element>,
    c: &F::Element,
    node: &F::Element,
) {
    if !f.is_zero(c) {
        // The modulus is monic of a higher degree, so the sum has its degree.
        interpolant.resize(modulus.len(), f.zero());
        for (i, m) in interpolant.iter_mut().zip(modulus.iter()) {
            arith!(f, *i += c * m);
        }
    }
    modulus.push(f.zero());
    for k in (0..modulus.len()).rev() {
        let below = if k > 0 {
            modulus[k - 1].clone()
        } else {
            f.zero()
        };
        modulus[k] = arith!(f, &below - &(node * &modulus[k]));
    }
}

impl<F: Field, E: PositiveExponent> MultivariatePolynomial<F, E> {
    /// Solve `rhs[k] = sum_i c_i * x[i]^(k+1)` for distinct nonzero nodes.
    /// For several right-hand sides, reuse a [`VandermondeMatrix`] instead.
    pub(super) fn solve_shifted_transposed_vandermonde(
        &self,
        x: &[F::Element],
        rhs: &[F::Element],
    ) -> Vec<F::Element> {
        debug_assert_eq!(x.len(), rhs.len());
        match x.len() {
            0 => Vec::new(),
            1 => vec![self.ring().div(&rhs[0], &x[0])],
            _ => VandermondeMatrix::new(self.ring(), x)
                .and_then(|v| v.solve_shifted_transposed(rhs))
                .expect("distinct nonzero interpolation nodes"),
        }
    }

    /// Interpolate univariate images in a second variable using coefficient arrays.
    /// Decline sparse or oversized rectangles so they retain the general polynomial path.
    pub(super) fn dense_bivariate_newton_interpolation(
        points: &[F::Element],
        images: &[Self],
        main_var: usize,
        interpolation_var: usize,
    ) -> Option<Self> {
        let prototype = images.first()?;
        let count = points.len();
        if count != images.len()
            || main_var >= interpolation_var
            || interpolation_var >= prototype.nvars()
        {
            return None;
        }
        E::try_from(i32::try_from(count.checked_sub(1)?).ok()?).ok()?;
        let field = prototype.ring();
        let mut width = 1usize;
        let mut terms = 0usize;
        for image in images {
            if image.ring() != field || image.variables() != prototype.variables() {
                return None;
            }
            terms = terms.saturating_add(image.nterms());
            for term in image {
                if term
                    .exponents
                    .iter()
                    .enumerate()
                    .any(|(variable, exponent)| variable != main_var && !exponent.is_zero())
                {
                    return None;
                }
                width = width.max(term.exponents[main_var].to_u32() as usize + 1);
            }
        }
        if terms == 0 {
            return Some(prototype.zero());
        }
        let cells = count.checked_mul(width)?;
        if cells > 1 << 20 || cells > terms.saturating_mul(4) {
            return None;
        }

        let mut newton: Vec<Vec<F::Element>> = Vec::with_capacity(count);
        for (k, image) in images.iter().enumerate() {
            let mut row = vec![field.zero(); width];
            for term in image {
                row[term.exponents[main_var].to_u32() as usize] = term.coefficient.clone();
            }
            if k > 0 {
                let mut value = newton[k - 1].clone();
                let mut denominator = field.one();
                for point in &points[..k] {
                    field.mul_assign(&mut denominator, &field.sub(&points[k], point));
                }
                let inverse = field.try_inv(&denominator)?;
                for j in (0..k - 1).rev() {
                    let scale = field.sub(&points[k], &points[j]);
                    for (coefficient, previous) in value.iter_mut().zip(&newton[j]) {
                        field.mul_assign(coefficient, &scale);
                        field.add_assign(coefficient, previous);
                    }
                }
                for (coefficient, value) in row.iter_mut().zip(&value) {
                    field.sub_assign(coefficient, value);
                    field.mul_assign(coefficient, &inverse);
                }
            }
            newton.push(row);
        }

        // Convert the Newton basis to powers of the interpolation variable.
        // Each row contains all coefficients of the original main variable.
        let mut output = vec![field.zero(); cells];
        output[..width].clone_from_slice(&newton[count - 1]);
        for k in (0..count - 1).rev() {
            for power in (1..=count - 1 - k).rev() {
                for main_degree in 0..width {
                    let position = power * width + main_degree;
                    // The product is parenthesized so that this is a plain
                    // subtraction, which is faster than a sum in the macro.
                    output[position] = arith!(
                        field,
                        &output[position - width] - &(&points[k] * &output[position])
                    );
                }
            }
            for (coefficient, constant) in output[..width].iter_mut().zip(&newton[k]) {
                *coefficient = arith!(field, constant - &(&points[k] * &*coefficient));
            }
        }

        let mut result = prototype.zero_with_capacity(cells);
        let mut exponents = vec![E::zero(); prototype.nvars()];
        for main_degree in 0..width {
            exponents[main_var] = E::from_u32(main_degree as u32);
            for power in 0..count {
                exponents[interpolation_var] = E::from_u32(power as u32);
                let coefficient = &output[power * width + main_degree];
                if !field.is_zero(coefficient) {
                    result.append_monomial_back(coefficient.clone(), &exponents);
                }
            }
        }
        Some(result)
    }

    /// Perform Newton interpolation in the variable `x`, by providing
    /// a list of sample points `a` and their evaluations `u`.
    pub fn newton_interpolation(
        a: &[F::Element],
        u: &[MultivariatePolynomial<F, E>],
        x: usize, // the variable index to extend the polynomial by
    ) -> MultivariatePolynomial<F, E> {
        let field = u[0].ring();

        // compute inverses
        let mut gammas = Vec::with_capacity(a.len());
        for k in 1..a.len() {
            let mut pr = field.sub(&a[k], &a[0]);
            for i in 1..k {
                field.mul_assign(&mut pr, &field.sub(&a[k], &a[i]));
            }
            gammas.push(field.inv(&pr));
        }

        // compute Newton coefficients
        let mut v = vec![u[0].clone()];
        for k in 1..a.len() {
            let mut tmp = v[k - 1].clone();
            for j in (0..k - 1).rev() {
                tmp = tmp.mul_coeff(field.sub(&a[k], &a[j])) + v[j].clone();
            }

            let mut r = u[k].clone() - tmp;
            r = r.mul_coeff(gammas[k - 1].clone());
            v.push(r);
        }

        // convert to standard form
        let mut e = vec![E::zero(); u[0].nvars()];
        e[x] = E::one();
        let xp = u[0].monomial(field.one(), e);
        let mut result = v.pop().unwrap();
        for (point, coefficient) in a.iter().zip(v).rev() {
            result = result * &(&xp - &xp.constant(point.clone())) + coefficient;
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;

    #[test]
    fn streaming_newton_matches_interpolation_of_constant_images() {
        use InterpolationStep::*;
        let f = Zp64::new(101);
        let x = symbol!("x");
        let mut stream = NewtonInterpolator::new(&f, Arc::new(x.into()), 2);
        let expected: MultivariatePolynomial<_, u16> = parse!("x^3-3*x+2").to_polynomial(&f, [x]);
        let nodes = [1, 2, 3, 4, 5, 6].map(|n| f.to_element(n));
        let images = nodes.map(|t| expected.constant(expected.replace_all(&[t])));
        assert_eq!(stream.evaluate(&nodes[0]), None);
        for (i, (&t, image)) in nodes.iter().zip(&images).enumerate() {
            let y = image.replace_all(&[t]);
            assert_eq!(stream.push(t, y), if i == 5 { Done } else { NeedMore });
            assert_eq!(stream.push(t, y), Unlucky);
            assert_eq!(stream.evaluate(&t), Some(y));
        }
        let polynomial = stream.into_polynomial().unwrap();
        let reference = MultivariatePolynomial::newton_interpolation(&nodes, &images, 0);
        assert_eq!(polynomial.degree(), 3);
        for n in 0..101 {
            let t = f.to_element(n);
            assert_eq!(polynomial.evaluate(&t), reference.replace_all(&[t]));
        }
    }

    #[test]
    fn streaming_thiele_matches_reconstruction_and_detects_poles() {
        use InterpolationStep::*;
        let f = Zp64::new(2_305_843_009_213_693_951);
        let x = symbol!("x");
        let mut stream = ThieleInterpolator::new(&f, Arc::new(x.into()), 2);
        let oracle = |f: &Zp64, p: &[FiniteFieldElement<u64>]| {
            let d = f.sub(&p[0], &f.to_element(7));
            f.try_inv(&d).map(|i| f.mul(&i, &f.add(&p[0], &f.one())))
        };
        let reference: RationalPolynomial<_, u16> =
            RationalPolynomial::reconstruct(&f, [x], oracle).unwrap();
        assert_eq!(stream.evaluate(&f.one()), None);
        for n in 0..5 {
            let t = f.to_element(n);
            let y = oracle(&f, &[t]).unwrap();
            assert_eq!(stream.push(t, y), if n == 4 { Done } else { NeedMore });
            assert_eq!(stream.push(t, y), Unlucky);
            assert_eq!(stream.evaluate(&t), Some(y));
        }
        let pole = f.to_element(7);
        assert_eq!(stream.evaluate(&pole), None);
        assert_eq!(stream.push(pole, f.zero()), Unlucky);
        let (num, den) = stream.into_rational_function().unwrap();
        assert_eq!((num.degree(), den.degree()), (1, 1));
        for n in 0..20 {
            let t = f.to_element(n);
            assert_eq!(
                f.mul(&num.evaluate(&t), &reference.denominator.replace_all(&[t])),
                f.mul(&den.evaluate(&t), &reference.numerator.replace_all(&[t]))
            );
        }
    }

    #[test]
    fn constants_and_singular_reciprocal_differences() {
        use InterpolationStep::*;
        let f = Zp64::new(101);
        let x = Arc::new(PolyVariable::from(symbol!("x")));
        for c in [f.zero(), f.one()] {
            let mut thiele = ThieleInterpolator::new(&f, x.clone(), 1);
            let mut newton = NewtonInterpolator::new(&f, x.clone(), 1);
            assert_eq!(thiele.push(f.zero(), c), NeedMore);
            assert_eq!(newton.push(f.zero(), c), NeedMore);
            assert_eq!(thiele.push(f.one(), c), Done);
            assert_eq!(newton.push(f.one(), c), Done);
            assert_eq!(thiele.evaluate(&f.to_element(10)), Some(c));
            assert_eq!(newton.evaluate(&f.to_element(10)), Some(c));
        }
        let mut thiele = ThieleInterpolator::new(&f, x, 2);
        assert_eq!(thiele.push(f.zero(), f.zero()), NeedMore);
        assert_eq!(thiele.push(f.one(), f.one()), NeedMore);
        assert_eq!(thiele.push(f.to_element(2), f.zero()), Unlucky);
        assert_eq!(thiele.evaluate(&f.to_element(3)), Some(f.to_element(3)));
    }

    #[test]
    fn dense_bivariate_newton_restores_cancelling_rows_and_unused_coordinates() {
        use crate::symbol;
        use std::sync::Arc;

        let variables = Arc::new(vec![
            PolyVariable::Symbol(symbol!("x")),
            PolyVariable::Symbol(symbol!("unused")),
            PolyVariable::Symbol(symbol!("y")),
        ]);
        for prime in [17, 2_147_483_659] {
            let field = Zp::new(prime);
            let expected = parse!("x^5*(y-1)*(y-2)+x^3*(y^4-3*y+2)+x*y^2+7")
                .to_polynomial::<_, u32>(&field, variables.clone());
            let points = [0, 1, 2, 5, 7, 11].map(|value| field.to_element(value));
            let images = points
                .iter()
                .map(|point| expected.replace(2, point))
                .collect::<Vec<_>>();
            let actual = MultivariatePolynomial::dense_bivariate_newton_interpolation(
                &points, &images, 0, 2,
            )
            .unwrap();
            assert_eq!(actual, expected);
            assert_eq!(actual.variables(), expected.variables());
            assert_eq!(
                MultivariatePolynomial::newton_interpolation(&points, &images, 2),
                expected
            );

            let zeros = vec![expected.zero(); points.len()];
            assert_eq!(
                MultivariatePolynomial::dense_bivariate_newton_interpolation(&points, &zeros, 0, 2,),
                Some(expected.zero())
            );
            assert_eq!(
                MultivariatePolynomial::dense_bivariate_newton_interpolation(
                    &points[..1],
                    &images[..1],
                    0,
                    2,
                ),
                Some(images[0].clone())
            );

            let repeated_points = [points[0], points[0]];
            assert!(
                MultivariatePolynomial::dense_bivariate_newton_interpolation(
                    &repeated_points,
                    &images[..2],
                    0,
                    2,
                )
                .is_none()
            );
            let sparse = parse!("x^100000+1").to_polynomial::<_, u32>(&field, variables.clone());
            assert!(
                MultivariatePolynomial::dense_bivariate_newton_interpolation(
                    &points[..1],
                    &[sparse],
                    0,
                    2,
                )
                .is_none()
            );
            assert!(
                MultivariatePolynomial::dense_bivariate_newton_interpolation(
                    &points[..1],
                    &[expected],
                    0,
                    2,
                )
                .is_none()
            );

            let narrow = parse!("x+1").to_polynomial::<_, u8>(&field, variables.clone());
            assert!(
                MultivariatePolynomial::dense_bivariate_newton_interpolation(
                    &vec![field.one(); 257],
                    &vec![narrow; 257],
                    0,
                    2,
                )
                .is_none()
            );
        }
    }
}
