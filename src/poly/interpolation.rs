//! Polynomial interpolation shared by GCD, factorization and reconstruction.
use super::{PositiveExponent, polynomial::MultivariatePolynomial};
use crate::{arith, domains::Field, tensors::matrix::VandermondeMatrix};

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
