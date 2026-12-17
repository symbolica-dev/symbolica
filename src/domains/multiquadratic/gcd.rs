//! Determine the sparse GCD support in a quadratic finite field, then
//! interpolate in the original field and certify by exact division.

use super::{MultiquadraticField, indices};
use crate::{
    domains::{
        Ring, RingOps,
        algebraic::AlgebraicExtension,
        finite_field::{PrimeIteratorU64, ToFiniteField, Zp64},
        integer::SMALL_PRIMES,
        rational::Q,
    },
    poly::{
        INLINED_EXPONENTS, PositiveExponent,
        gcd::{PolynomialGCD, ZippelSampling},
        polynomial::MultivariatePolynomial,
    },
};
use ahash::HashMap;
use rand::seq::SliceRandom;
use smallvec::SmallVec;

type Poly<E> = MultivariatePolynomial<MultiquadraticField, E>;
type Image<E> = MultivariatePolynomial<AlgebraicExtension<Zp64>, E>;

impl ZippelSampling for MultiquadraticField {
    fn zippel_points(
        &self,
        vars: &[usize],
        rng: &mut impl rand::RngCore,
    ) -> SmallVec<[(usize, Self::Element); INLINED_EXPONENTS]> {
        // Unique factorization separates every pair of distinct monomials.
        // Shuffle a few spare primes in to vary even a one-variable sample.
        let count = vars.len() + 8;
        let mut primes: Vec<_> = SMALL_PRIMES
            .iter()
            .copied()
            .chain(PrimeIteratorU64::new(*SMALL_PRIMES.last().unwrap() as u64).map(|p| p as i64))
            .take(count)
            .collect();
        primes.shuffle(rng);
        vars.iter()
            .zip(primes)
            .map(|(&v, p)| (v, self.constant(p)))
            .collect()
    }
}

// For p = 3 mod 4, s = d^((p+1)/4) satisfies s² = d or s² = -d.
// Thus s or i*s is a root in F_p[i], irrespective of the number of
// generators. Choose the root once per generator, never per product.
fn images<E: PositiveExponent>(a: &Poly<E>, b: &Poly<E>, p: u64) -> Option<(Image<E>, Image<E>)> {
    let fp = Zp64::new(p);
    let field = AlgebraicExtension::complex(fp.clone());
    let i = field.generator();
    let basis = a.ring().basis.read().unwrap();
    let mut roots = HashMap::default();
    let mut project = |poly: &Poly<E>| {
        let mut coefficients = Vec::with_capacity(poly.nterms());
        for number in &poly.coefficients {
            a.ring().check(number);
            let mut value = field.zero();
            for (mask, c) in number.masked_terms() {
                let den = c.denominator_ref().to_finite_field(&fp);
                let mut t =
                    field.constant(fp.try_div(&c.numerator_ref().to_finite_field(&fp), &den)?);
                for index in indices(mask) {
                    let root = roots.entry(index).or_insert_with(|| {
                        let d = basis.generators[index].to_finite_field(&fp);
                        let s = fp.pow(&d, (p + 1) / 4);
                        if fp.mul(&s, &s) == d {
                            field.constant(s)
                        } else {
                            field.mul(&field.constant(s), &i)
                        }
                    });
                    if field.is_zero(root) {
                        return None;
                    }
                    field.mul_assign(&mut t, &*root);
                }
                field.add_assign(&mut value, t);
            }
            // Preserve all input monomials, in particular each leading face.
            if field.is_zero(&value) {
                return None;
            }
            coefficients.push(value);
        }
        Some(Image::from_parts(
            coefficients,
            poly.exponents.clone(),
            field.clone(),
            poly.variables().clone(),
        ))
    };
    Some((project(a)?, project(b)?))
}

fn primes() -> impl Iterator<Item = u64> {
    PrimeIteratorU64::new((1 << 31) - 2)
        .filter(|p| p % 4 == 3)
        .take(4)
}

fn sparse_gcd<E: PositiveExponent>(
    a: &Poly<E>,
    b: &Poly<E>,
    vars: &[usize],
) -> Option<(Poly<E>, Poly<E>, Poly<E>)> {
    for p in primes() {
        let Some((ap, bp)) = images(a, b, p) else {
            continue;
        };
        let gp = ap.gcd(&bp);
        // A primitive common factor has positive degree in the main variable.
        // A degree-preserving specialization gives an upper bound on it.
        if gp.is_constant() {
            if ap.sampled_gcd_bounds(&bp, vars)[vars[0]].is_zero() {
                return Some((a.one(), a.clone(), b.clone()));
            }
            continue;
        }
        let support = gp.map_coeff(|_| a.ring().one(), a.ring().clone());
        if let Some(g) = a.reconstruct_gcd_from_shape(b, vars, &support)
            && let Some(left) = a.try_div(&g)
            && let Some(right) = b.try_div(&g)
        {
            return Some((g, left, right));
        }
    }
    None
}

impl<E: PositiveExponent> PolynomialGCD<E> for MultiquadraticField {
    fn heuristic_gcd(a: &Poly<E>, b: &Poly<E>) -> Option<(Poly<E>, Poly<E>, Poly<E>)> {
        // Avoid extension arithmetic altogether for rational inputs.
        if a.coefficients
            .iter()
            .chain(&b.coefficients)
            .any(|c| c.as_rational().is_none())
        {
            return None;
        }
        let rational = |p: &Poly<E>| p.map_coeff(|c| c.as_rational().unwrap(), Q);
        let (g, l, r) = rational(a).gcd_with_cofactors(&rational(b));
        let lift = |p: MultivariatePolynomial<Q, E>| {
            p.map_coeff(|c| a.ring().constant(c.clone()), a.ring().clone())
        };
        Some((lift(g), lift(l), lift(r)))
    }

    fn gcd_multiple(f: Vec<Poly<E>>) -> Poly<E> {
        MultivariatePolynomial::repeated_gcd(f)
    }

    fn get_gcd_var_bounds(
        a: &Poly<E>,
        b: &Poly<E>,
        vars: &[usize],
    ) -> SmallVec<[E; INLINED_EXPONENTS]> {
        if vars.len() > 1
            && let Some((ap, bp)) = primes().find_map(|p| images(a, b, p))
        {
            return ap.sampled_gcd_bounds(&bp, vars);
        }
        (0..a.nvars())
            .map(|v| a.degree(v).min(b.degree(v)))
            .collect()
    }

    fn normalize(a: Poly<E>) -> Poly<E> {
        a.make_monic()
    }

    fn gcd(a: &Poly<E>, b: &Poly<E>, vars: &[usize], bounds: &mut [E]) -> Poly<E> {
        Self::gcd_with_cofactors(a, b, vars, bounds, &mut None)
    }

    fn gcd_with_cofactors(
        a: &Poly<E>,
        b: &Poly<E>,
        vars: &[usize],
        _: &mut [E],
        cofactors: &mut Option<(Poly<E>, Poly<E>)>,
    ) -> Poly<E> {
        *cofactors = None;
        if vars.len() == 1 {
            return a.univariate_gcd(b);
        }
        if let Some((g, left, right)) = sparse_gcd(a, b, vars) {
            *cofactors = Some((left, right));
            return g;
        }

        // The generic GCD driver already removed content in the main variable.
        // Fall back to a primitive remainder sequence after unlucky images.
        let (mut left, mut right) = (a.to_univariate(vars[0]), b.to_univariate(vars[0]));
        while !right.is_zero() {
            if right.degree() == 0 {
                return a.one();
            }
            let mut rem = left.pseudo_remainder(&right);
            if !rem.is_zero() {
                let content = rem.content();
                if !content.is_one() {
                    rem = rem.div_coeff(&content);
                }
            }
            left = right;
            right = rem;
        }
        left.flatten().make_monic()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{parse, prelude::*};

    #[test]
    fn reconstruct_sparse_gcd_and_both_cofactors() {
        let k = MultiquadraticField::new();
        let vars = symbol!("x", "y", "z", "u", "v", "w");
        let poly = |s: &str| parse!(s).to_polynomial::<_, u16>(&k, vars);
        let left = poly("x^2 + y^2 + z^2 + u^2 + v^2 + w^2 + 1");
        let right = poly("x^3 + y^3 + z^3 + u^3 + v^3 + w^3 + 1");
        for s in [
            "x^2 + sqrt(2)*y^2 + z^2 + u^2 + 1i*v^2 + w^2/3",
            "(y^2 + sqrt(2)*z)*x^2 + u^2 + 1i*v^2 + w^2/3",
        ] {
            let g = poly(s);
            let (a, b) = (&g * &left, &g * &right);
            // Exercise both scaling routines directly so a PRS fallback cannot hide a failure.
            let (d, l, r) = sparse_gcd(&a, &b, &[0, 1, 2, 3, 4, 5]).unwrap();
            assert_eq!(d, g.clone().make_monic());
            assert_eq!(&d * &l, a);
            assert_eq!(&d * &r, b);
            let (h, l, r) = a.gcd_with_cofactors(&b);
            assert_eq!(h, d);
            assert_eq!(&h * &l, a);
            assert_eq!(&h * &r, b);
        }
    }

    #[test]
    fn skip_bad_primes_and_preserve_wide_masks() {
        let k = MultiquadraticField::new();
        for p in PrimeIteratorU64::new(1).take(65) {
            k.sqrt(p as i64);
        }
        let vars = symbol!("x", "y");
        let poly = |s: &str| parse!(s).to_polynomial::<_, u16>(&k, vars);
        let d = poly("x^2 + sqrt(331)*y^2 + 1/2147483647");
        let a = &d * &poly("x^2+y+1");
        let b = &d * &poly("x^2+y+2");
        assert!(images(&a, &b, primes().next().unwrap()).is_none());
        assert_eq!(sparse_gcd(&a, &b, &[0, 1]).unwrap().0, d);
        assert_eq!(a.gcd(&b), d);
    }

    #[test]
    fn rational_inputs_and_exhausted_images() {
        let k = MultiquadraticField::new();
        let vars = symbol!("x", "y");
        let poly = |s: &str| parse!(s).to_polynomial::<_, u16>(&k, vars);
        let x = poly("x^2+y^2+x+1");
        let y = x.clone().add_constant(k.one());
        let g = poly("x^2 + y^2/3 + 2");
        let (a, b) = (&g * &x, &g * &y);
        assert_eq!(
            MultiquadraticField::heuristic_gcd(&a, &b),
            Some((g, x.clone(), y.clone()))
        );

        // Make all trial primes divide the denominator of a radical term.
        let den = primes().fold(Integer::one(), |d, p| d * Integer::from(p));
        let c = k.div(&k.sqrt(2), &k.constant(den));
        let g = poly("x^2 + y^2").add_constant(c);
        let (a, b) = (&g * &x, &g * &y);
        assert!(sparse_gcd(&a, &b, &[0, 1]).is_none());
        assert_eq!(a.gcd_with_cofactors(&b), (g, x, y));
    }
}
