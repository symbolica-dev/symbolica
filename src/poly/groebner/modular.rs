//! Multi-prime F4 for rational ideals.

use super::{Exponent, GroebnerBasis, MonomialOrder, MultivariatePolynomial};
use crate::domains::{
    Field, Ring, RingOps,
    finite_field::{FiniteFieldCore, ToFiniteField, Zp},
    integer::{Integer, IntegerRing, Z},
    rational::{Q, Rational, RationalField},
};
use rand::Rng;
use std::collections::BTreeSet;

type Poly<R, E, O> = MultivariatePolynomial<R, E, O>;

impl<E: Exponent, O: MonomialOrder> GroebnerBasis<RationalField, E, O> {
    pub(super) fn modular_f4(ideal: &[Poly<RationalField, E, O>], print_stats: bool) -> Self {
        // The specialized F4 elimination uses signed i64 for products and p^2.
        let mut rng = rand::rng();
        let primes = std::iter::repeat_with(|| rng.random_range(1_u32 << 30..1_u32 << 31) | 1)
            .filter(|&p| Integer::from(p).is_prime(0))
            .take(128);
        Self::try_modular(ideal, print_stats, primes).unwrap_or_else(|| {
            if print_stats {
                println!("Modular F4 did not converge, using direct rational F4");
            }
            Self::direct_f4(ideal, print_stats)
        })
    }

    fn try_modular(
        ideal: &[Poly<RationalField, E, O>],
        print_stats: bool,
        primes: impl Iterator<Item = u32>,
    ) -> Option<Self> {
        let mut input = ideal.to_vec();
        Poly::unify_variables_list(&mut input);
        input.retain(|p| !p.is_zero());
        if input.is_empty() || input.iter().any(|p| p.is_constant()) {
            return Some(Self::from_system(
                input.first().map(|p| p.one()).into_iter().collect(),
                print_stats,
            ));
        }

        let mut used = BTreeSet::new();
        let mut lift = Lift::default();
        let mut candidate: Option<Vec<Poly<RationalField, E, O>>> = None;
        let mut checks = 0;
        let mut votes = 0;
        for prime in primes {
            if !used.insert(prime) {
                continue;
            }
            let field = Zp::new(prime);
            let Some(image) = specialize(&input, &field) else {
                continue;
            };
            let basis = GroebnerBasis::direct_f4(&image, false).into_system();

            // Boyer-Moore majority vote on leading monomials. A bad first
            // prime must not determine the shape of every subsequent lift.
            if votes != 0 && !lift.same_heads(&basis) {
                votes -= 1;
                checks = 0;
                if votes == 0 {
                    lift = Lift::default();
                    candidate = None;
                }
                continue;
            }
            votes += 1;

            if let Some(system) = candidate.take()
                && specialize(&system, &field).is_some_and(|s| s == basis)
            {
                checks += 1;
                if checks == 2 {
                    if input.iter().all(|f| f.reduce(&system).is_zero()) {
                        if print_stats {
                            println!("Modular F4 verified after {} primes", used.len());
                        }
                        return Some(Self::from_system(system, print_stats));
                    }
                    break;
                }
                candidate = Some(system);
                continue;
            }
            checks = 0;
            lift.extend(basis, &field);
            if print_stats {
                println!(
                    "F4 modulo {prime}, CRT modulus {} bits",
                    lift.modulus.significant_bits()
                );
            }
            candidate = lift.reconstruct();
        }

        None
    }
}

// Reject primes at which a denominator vanishes or a leading term is lost.
// Interior terms may vanish, including in only one of the images.
fn specialize<E: Exponent, O: MonomialOrder>(
    polys: &[Poly<RationalField, E, O>],
    field: &Zp,
) -> Option<Vec<Poly<Zp, E, O>>> {
    polys
        .iter()
        .map(|p| {
            if p.coefficients
                .iter()
                .any(|c| field.is_zero(&c.denominator_ref().to_finite_field(field)))
            {
                return None;
            }
            let image = p.map_coeff(|c| c.to_finite_field(field), field.clone());
            (!image.is_zero() && image.max_exp() == p.max_exp()).then_some(image)
        })
        .collect()
}

struct Lift<E: Exponent, O: MonomialOrder> {
    modulus: Integer,
    residues: Vec<Poly<IntegerRing, E, O>>,
}

impl<E: Exponent, O: MonomialOrder> Default for Lift<E, O> {
    fn default() -> Self {
        Self {
            modulus: Integer::one(),
            residues: Vec::new(),
        }
    }
}

impl<E: Exponent, O: MonomialOrder> Lift<E, O> {
    fn same_heads(&self, basis: &[Poly<Zp, E, O>]) -> bool {
        self.residues
            .iter()
            .map(|p| p.max_exp())
            .eq(basis.iter().map(|p| p.max_exp()))
    }

    fn extend(&mut self, basis: Vec<Poly<Zp, E, O>>, field: &Zp) {
        // The reduced bases are sorted by leading monomial. Merge their
        // sparse tails by polynomial arithmetic, treating missing terms as
        // zero. One inverse of M mod p suffices for the entire basis.
        let m = &self.modulus;
        if self.residues.is_empty() {
            self.residues = basis
                .iter()
                .map(|p| p.map_coeff(|c| Integer::from(field.from_element(c)), Z))
                .collect();
        } else {
            let inv = field.inv(&m.to_finite_field(field));
            for (r, p) in self.residues.iter_mut().zip(basis) {
                let delta = p - r.map_coeff(|c| c.to_finite_field(field), field.clone());
                let correction = delta.map_coeff(
                    |c| m * &Integer::from(field.from_element(&field.mul(c, &inv))),
                    Z,
                );
                *r = &*r + &correction;
            }
        }
        self.modulus *= Integer::from(field.get_prime());
    }

    fn reconstruct(&self) -> Option<Vec<Poly<RationalField, E, O>>> {
        self.residues
            .iter()
            .map(|p| {
                let mut q = Poly::new(&Q, Some(p.nterms()), p.variables().clone());
                for term in p {
                    let c = Rational::maximal_quotient_reconstruction(
                        term.coefficient,
                        &self.modulus,
                        None,
                    )
                    .ok()?;
                    q.append_monomial_back(c, term.exponents);
                }
                Some(q)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        atom::AtomCore,
        domains::finite_field::PrimeIteratorU64,
        parse,
        poly::groebner::GroebnerBasisOptions,
        poly::{GrevLexOrder, LexOrder, PolyVariable},
        symbol,
    };
    use std::sync::Arc;

    fn polynomial(s: &str) -> Poly<RationalField, u16, LexOrder> {
        let vars = Arc::new(vec![
            PolyVariable::from(symbol!("x")),
            PolyVariable::from(symbol!("y")),
        ]);
        parse!(s).to_polynomial(&Q, Some(vars))
    }

    fn primes() -> impl Iterator<Item = u32> {
        PrimeIteratorU64::new(1 << 30).take(32).map(|p| p as u32)
    }

    #[test]
    fn multiple_images_and_both_orders() {
        let input = [
            polynomial("x^2 - y/3"),
            polynomial("x*y + 12345678901234567890123456789012345678901234567890/17"),
        ];
        let check = GroebnerBasis::try_modular(&input, false, primes()).unwrap();
        assert_eq!(
            check.system(),
            GroebnerBasisOptions::new()
                .modular(false)
                .compute(&input)
                .system()
        );
        let grev = input.map(|p| p.reorder::<GrevLexOrder>());
        let check = GroebnerBasis::try_modular(&grev, false, primes()).unwrap();
        assert_eq!(
            check.system(),
            GroebnerBasisOptions::new()
                .modular(false)
                .compute(&grev)
                .system()
        );
        assert!(GroebnerBasis::is_groebner_basis(check.system()));
    }

    #[test]
    fn missing_terms_and_unusable_primes() {
        // The first two primes destroy the leading term or denominator.
        // The next two each erase a different tail term.
        let input = [polynomial("3*x + 7*y/5 - 11")];
        let stream = [3, 5, 7, 11].into_iter().chain(primes());
        let check = GroebnerBasis::try_modular(&input, false, stream).unwrap();
        assert_eq!(check.system(), vec![polynomial("x+7*y/15-11/3")]);
    }

    #[test]
    fn unlucky_first_leading_ideal() {
        // The two generators coincide modulo 7.
        let input = [polynomial("x+y"), polynomial("x+8*y")];
        let check =
            GroebnerBasis::try_modular(&input, false, [7].into_iter().chain(primes())).unwrap();
        assert_eq!(check.system(), vec![polynomial("x"), polynomial("y")]);
    }

    #[test]
    fn checks_need_distinct_unused_primes() {
        let input = [polynomial("x + y")];
        let p = primes().next().unwrap();
        let stream = [p, p].into_iter().chain(primes().take(2));
        assert!(GroebnerBasis::try_modular(&input, false, stream).is_none());
        assert!(GroebnerBasis::try_modular(&input, false, primes().take(3)).is_some());
    }

    #[test]
    fn rejects_early_candidate_with_missing_coefficient() {
        let p = primes().next().unwrap();
        let input = [polynomial(&format!("x+{p}*y"))];
        let check = GroebnerBasis::try_modular(&input, false, primes()).unwrap();
        assert_eq!(check.system(), input);
    }

    #[test]
    fn handles_trivial_ideals_and_unifies_variables() {
        let zero = polynomial("0");
        assert!(
            GroebnerBasis::compute(std::slice::from_ref(&zero))
                .system()
                .is_empty()
        );
        let input = [
            parse!("x^2").to_polynomial::<_, u16>(&Q, None),
            zero,
            parse!("y-1").to_polynomial(&Q, None),
        ];
        assert_eq!(
            GroebnerBasis::compute(&input).system(),
            GroebnerBasisOptions::new()
                .modular(false)
                .compute(&input)
                .system()
        );
        assert_eq!(
            GroebnerBasis::compute(&[polynomial("x"), polynomial("3")]).system(),
            vec![polynomial("1")]
        );
    }
}
