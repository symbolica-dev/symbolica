//! Factorization over the current field, without building a primitive element.
//! Each relative norm eliminates one sign change. Only the rational leaves
//! use the integer polynomial factorizer.

use super::{Mask, MultiquadraticField, MultiquadraticNumber, Terms};
use crate::{
    domains::{
        Ring, RingOps,
        finite_field::{FiniteFieldCore, PrimeIteratorU64, ToFiniteField, Zp64},
        rational::{Q, Rational, RationalField},
    },
    poly::{PositiveExponent, factor::Factorize, polynomial::MultivariatePolynomial},
};
use rand::Rng;

type Poly = MultivariatePolynomial<MultiquadraticField, u32>;
type RationalPoly = MultivariatePolynomial<RationalField, u32>;

// A basis of the current subfield in the original generator coordinates.
// A pivot occurs only in its own row, so flipping it conjugates just that row.
#[derive(Clone)]
struct Generator {
    pivot: usize,
    mask: Mask,
}

fn contains(rows: &[Generator], c: &MultiquadraticNumber) -> bool {
    c.0.as_slice().iter().all(|term| {
        let mut mask = term.mask();
        for g in rows {
            if mask
                .0
                .get(g.pivot / 64)
                .is_some_and(|w| w & (1 << (g.pivot % 64)) != 0)
            {
                mask.xor(&g.mask.0);
            }
        }
        mask.0.as_slice() == [0]
    })
}

fn polynomial_sqrt(f: &Poly, rows: &[Generator]) -> Option<Poly> {
    let k = f.ring();
    let lc = k.try_sqrt_element(&f.lcoeff())?;
    if !contains(rows, &lc) {
        return None;
    }
    let mut root = f.constant(lc);
    if !f.is_constant() {
        for (factor, power) in f.square_free_factorization() {
            if factor.is_constant() {
                continue;
            }
            if power % 2 != 0 {
                return None;
            }
            root = root * &factor.pow(power / 2);
        }
    }
    Some(root)
}

// The input is primitive in x. By Gauss's lemma the discriminant of
// ax² + bx + c must be a square in the remaining polynomial ring.
fn quadratic(f: Poly, x: usize, rows: &[Generator]) -> Vec<Poly> {
    let [c, b, a]: [Poly; 3] = f.to_univariate(x).coefficients.try_into().ok().unwrap();
    let d = &b * &b - (&a * &c).mul_coeff(f.ring().constant(4));
    let Some(root) = polynomial_sqrt(&d, rows) else {
        return vec![f];
    };
    let mut exponent = vec![0; f.nvars()];
    exponent[x] = 1;
    let linear = a.mul_exp(&exponent).mul_coeff(f.ring().constant(2)) + b + root;
    // Taking the GCD strips any content of the reconstructed linear form.
    let (left, right, _) = f.into_gcd_with_cofactors(linear);
    debug_assert_eq!(left.degree(x), 1);
    vec![left, right]
}

// A simple root of a univariate specialization gives a smooth p-adic
// point by Hensel's lemma. Check for a linear factor using x^p - x.
fn has_simple_point(f: &RationalPoly, x: usize, p: u64) -> bool {
    let fp = Zp64::new(p);
    if f.coefficients
        .iter()
        .any(|c| fp.is_zero(&c.denominator_ref().to_finite_field(&fp)))
    {
        return false;
    }
    let image = f.map_coeff(|c| c.to_finite_field(&fp), fp.clone());
    let mut rng = rand::rng();
    let values: Vec<_> = (0..f.nvars())
        .filter(|&v| v != x)
        .map(|v| (v, fp.to_element(rng.random_range(0..p))))
        .collect();
    let mut g = image.replace_except(x, &values, &mut vec![vec![]; f.nvars()]);
    if g.is_constant() {
        return false;
    }
    let t = g.variable(&g.get_vars_ref()[x]).unwrap();
    let frobenius = t.exp_mod_univariate(p.into(), &mut g) - t;
    let linear = g.univariate_gcd(&frobenius);
    !linear.is_constant() && linear.univariate_gcd(&g.derivative(x)).degree(x) < linear.degree(x)
}

// The factors of a Q-irreducible polynomial form one orbit. At a smooth
// Q_p-point exactly one factor vanishes. Frobenius fixes that factor, hence
// every factor since the sign changes commute. Its fixed subfield is the
// kernel of the row of Legendre symbols. Insufficient probes only leave
// extra generators for exact norm descent.
fn restrict_field(f: &RationalPoly, x: usize, k: &MultiquadraticField, rows: &mut Vec<Generator>) {
    let mut radicands: Vec<_> = {
        let basis = k.basis.read().unwrap();
        rows.iter().map(|g| basis.product(&g.mask.0)).collect()
    };
    // Higher degrees can have fewer primes with simple roots. Start above
    // small primes that often divide one of the generator radicands.
    let budget = (rows.len() + 1) * (2 * f.degree(x) as usize).max(16);
    for p in PrimeIteratorU64::new(65536).take(budget) {
        if rows.is_empty() {
            break;
        }
        let fp = Zp64::new(p);
        let mut negative = Vec::new();
        for (i, d) in radicands.iter().enumerate() {
            let value = d.to_finite_field(&fp);
            if fp.is_zero(&value) {
                negative.clear();
                break;
            }
            if !fp.is_one(&fp.pow(&value, (p - 1) / 2)) {
                negative.push(i);
            }
        }
        let Some(last) = negative.pop() else { continue };
        if !has_simple_point(f, x, p) {
            continue;
        }
        let removed = rows.swap_remove(last);
        radicands.swap_remove(last);
        let basis = k.basis.read().unwrap();
        for i in negative {
            rows[i].mask.xor(&removed.mask.0);
            radicands[i] = basis.product(&rows[i].mask.0);
        }
    }
}

fn main_variable(f: &Poly) -> usize {
    (0..f.nvars())
        .filter(|&v| f.degree(v) != 0)
        .min_by_key(|&v| f.degree(v))
        .unwrap()
}

// Lift each irreducible norm factor by intersecting it with the selected
// conjugate. Coprimality of the two conjugates makes every lift irreducible.
fn lift(mut f: Poly, conjugate: Poly, smaller: &[Generator]) -> Vec<Poly> {
    let norm = &f * &conjugate;
    let mut factors = split(norm, smaller);
    factors.pop();
    for h in &mut factors {
        let (g, rest, _) = f.gcd_with_cofactors(h);
        debug_assert!(!g.is_constant());
        *h = g;
        f = rest;
    }
    factors.push(f);
    factors
}

fn split_rational(q: RationalPoly, k: &MultiquadraticField, rows: &[Generator]) -> Vec<Poly> {
    let f = q
        .map_coeff(|c| k.constant(c.clone()), k.clone())
        .make_monic();
    // All conjugates have the same multidegree. A nontrivial orbit has
    // even size, so an odd degree in any coordinate proves irreducibility.
    if rows.is_empty() || (0..f.nvars()).any(|v| f.degree(v) % 2 == 1) {
        return vec![f];
    }
    let x = main_variable(&f);
    if f.degree(x) == 2 {
        return quadratic(f, x, rows);
    }
    let mut smaller = rows.to_vec();
    restrict_field(&q, x, k, &mut smaller);
    let Some(generator) = smaller.pop() else {
        return vec![f];
    };
    // Rational coefficients are invariant under conjugation. Translate
    // x until the two copies are coprime (Trager's shift).
    let alpha = k.wrap_terms(Terms::monomial(generator.mask, Rational::one()));
    let mut shift = alpha.clone();
    loop {
        let back = k.neg(&shift);
        let a = f.shift_var(x, &shift);
        let b = f.shift_var(x, &back);
        if a.gcd(&b).is_constant() {
            return lift(a, b, &smaller)
                .into_iter()
                .map(|g| g.shift_var(x, &back))
                .collect();
        }
        k.add_assign(&mut shift, &alpha);
    }
}

// Square-free, monic, and every irreducible factor involves every active
// variable. These properties persist under conjugation and taking divisors.
fn split(f: Poly, rows: &[Generator]) -> Vec<Poly> {
    let x = main_variable(&f);
    match f.degree(x) {
        1 => return vec![f],
        2 => return quadratic(f, x, rows),
        _ => {}
    }
    let Some(bit) = f.coefficients.iter().filter_map(|c| c.highest_bit()).max() else {
        let q = f.map_coeff(|c| c.as_rational().unwrap(), Q);
        return q
            .factor()
            .into_iter()
            .filter(|(h, _)| !h.is_constant())
            .flat_map(|(h, _)| split_rational(h, f.ring(), rows))
            .collect();
    };
    // Only the rational branch combines generators, and its shifted
    // norm is rational again. Here all remaining rows are unit masks.
    let index = rows.iter().position(|g| g.pivot == bit).unwrap();
    let conjugate = f.map_coeff(|c| c.conjugate(bit), f.ring().clone());
    let (shared, remaining, other) = f.into_gcd_with_cofactors(conjugate);
    if !shared.is_constant() {
        // Separate the invariant part before taking a square-free norm.
        let mut factors = split(shared, rows);
        factors.extend(split(remaining, rows));
        return factors;
    }
    let mut smaller = rows.to_vec();
    smaller.swap_remove(index);
    lift(remaining, other, &smaller)
}

impl<E: PositiveExponent> Factorize for MultivariatePolynomial<MultiquadraticField, E> {
    fn square_free_factorization(&self) -> Vec<(Self, usize)> {
        self.square_free_over_number_field()
    }

    /// Factor over the current generators, without adjoining any roots.
    fn factor(&self) -> Vec<(Self, usize)> {
        if self.is_zero() {
            return vec![];
        }
        let rows: Vec<_> = (0..self.ring().generator_count())
            .map(|pivot| Generator {
                pivot,
                mask: Mask::unit(pivot),
            })
            .collect();
        let mut factors = Vec::new();
        for (h, power) in self.square_free_factorization() {
            if h.is_constant() {
                factors.push((h, power));
                continue;
            }
            // Norms and discriminants may temporarily exceed E.
            for part in split(h.map_exp(|e| e.to_u32()), &rows) {
                factors.push((part.map_exp(|e| E::from_u32(*e)), power));
            }
        }
        self.collect_monic_factorization(factors)
    }

    fn is_irreducible(&self) -> bool {
        if self.is_constant() {
            return false;
        }
        let mut nonconstant = self.factor().into_iter().filter(|(h, _)| !h.is_constant());
        matches!(nonconstant.next(), Some((_, 1))) && nonconstant.next().is_none()
    }
}
