//! Multi-prime F4 for rational ideals.

use super::{Exponent, GroebnerBasis, GroebnerBasisOptions, MonomialOrder, MultivariatePolynomial};
use crate::domains::{
    Field, Ring, RingOps,
    finite_field::{FiniteFieldCore, ToFiniteField, Zp},
    integer::{Integer, IntegerRing, Z},
    rational::{Q, Rational, RationalField},
};
use rand::Rng;
use std::collections::BTreeSet;

type Poly<R, E, O> = MultivariatePolynomial<R, E, O>;

// A shifted polynomial has the same coefficient vector as its source. Thus
// a learned batch needs only source indices, the column of each term, and
// the expected support of each row returned to the simplification cache.
struct Batch {
    sources: Vec<usize>,
    columns: Vec<usize>,
    skip: Vec<bool>,
    outputs: Vec<Vec<u32>>,
}

pub(super) struct Trace<E> {
    inputs: Vec<Vec<E>>,
    batches: Vec<Batch>,
    entries: usize,
    pub(super) result: Vec<(usize, Vec<E>)>,
}

impl<E: Exponent> Trace<E> {
    fn learn<O: MonomialOrder>(image: Vec<Poly<Zp, E, O>>) -> (Vec<Poly<Zp, E, O>>, Self) {
        let mut trace = Self {
            inputs: image.iter().map(|p| p.exponents.clone()).collect(),
            batches: vec![],
            entries: 0,
            result: vec![],
        };
        // Specialization already unified the variables and removed zero inputs.
        let mut basis = GroebnerBasis::from_system(image, false);
        basis.f4(GroebnerBasisOptions::new(), Some(&mut trace));
        (basis.reduce_basis().into_system(), trace)
    }

    pub(super) fn record<C>(
        &mut self,
        sources: &mut Vec<usize>,
        columns: &mut Vec<usize>,
        heads: &[usize],
        rows: &[Vec<(C, usize)>],
    ) -> bool {
        // Limit retained matrix indices. A large computation must not have
        // to keep all previous matrices resident in order to finish.
        self.entries +=
            sources.len() + columns.len() + heads.len() + rows.iter().map(Vec::len).sum::<usize>();
        if self.entries > (64 << 20) / size_of::<usize>() {
            self.batches.clear();
            return false;
        }
        self.batches.push(Batch {
            sources: std::mem::take(sources),
            columns: std::mem::take(columns),
            skip: heads.iter().map(|&n| n == 1).collect(),
            outputs: rows
                .iter()
                .map(|row| row.iter().map(|&(_, j)| j as u32).collect())
                .collect(),
        });
        true
    }

    fn replay<O: MonomialOrder>(&self, image: &[Poly<Zp, E, O>]) -> Option<Vec<Poly<Zp, E, O>>> {
        // A disappearing term, even in an intermediate row, invalidates
        // the learned column assignments. Never pad it or shift later terms.
        if !image.iter().map(|p| &p.exponents).eq(&self.inputs) {
            return None;
        }
        let field = image[0].ring();
        let mut coefficients: Vec<Vec<u32>> = image
            .iter()
            .map(|p| {
                let inverse = field.inv(p.max_coeff());
                p.coefficients
                    .iter()
                    .map(|c| field.from_element(&field.mul(c, &inverse)))
                    .collect()
            })
            .collect();
        let mut rows = vec![];
        let mut buffer = vec![];
        let mut pivots = vec![];
        for batch in &self.batches {
            rows.resize_with(batch.sources.len(), Vec::new);
            let mut columns = batch.columns.as_slice();
            for (row, &source) in rows.iter_mut().zip(&batch.sources) {
                let values = &coefficients[source];
                let (cols, rest) = columns.split_at(values.len());
                columns = rest;
                row.clear();
                row.extend(
                    values
                        .iter()
                        .copied()
                        .zip(cols.iter().map(|&j| j as u32))
                        .rev(),
                );
            }
            debug_assert!(columns.is_empty());
            super::eliminate_zp(
                &mut rows,
                batch.skip.len(),
                field.get_prime(),
                &mut buffer,
                &mut pivots,
                false,
            );
            let mut expected = batch.outputs.iter();
            for row in &rows {
                if row.is_empty() || batch.skip[row[0].1 as usize] {
                    continue;
                }
                if !row.iter().map(|(_, j)| j).eq(expected.next()?) {
                    return None;
                }
                coefficients.push(row.iter().rev().map(|&(c, _)| c).collect());
            }
            if expected.next().is_some() {
                return None;
            }
        }
        let system = self
            .result
            .iter()
            .map(|(source, exponents)| {
                let mut p = image[0].zero_with_capacity(coefficients[*source].len());
                p.exponents.clone_from(exponents);
                p.coefficients
                    .extend(coefficients[*source].iter().map(|&c| field.to_element(c)));
                p
            })
            .collect();
        Some(
            GroebnerBasis::from_system(system, false)
                .reduce_basis()
                .into_system(),
        )
    }
}

impl<E: Exponent, O: MonomialOrder> GroebnerBasis<RationalField, E, O> {
    pub(super) fn modular_f4(
        ideal: &[Poly<RationalField, E, O>],
        options: &GroebnerBasisOptions,
    ) -> Self {
        // Use 31-bit images so dense pivot tails can use the SIMD kernel.
        let mut rng = rand::rng();
        let primes = std::iter::repeat_with(|| rng.random_range(1_u32 << 30..1_u32 << 31) | 1)
            .filter(|&p| Integer::from(p).is_prime(0))
            // Keep the default budget of 128 draws and allow room for extra checks.
            .take(126usize.saturating_add(options.verification_primes));
        Self::try_modular(ideal, options, primes).unwrap_or_else(|| {
            if options.print_stats {
                println!("Modular F4 did not converge, using direct rational F4");
            }
            Self::direct_f4(ideal, options.print_stats)
        })
    }

    fn try_modular(
        ideal: &[Poly<RationalField, E, O>],
        options: &GroebnerBasisOptions,
        primes: impl Iterator<Item = u32>,
    ) -> Option<Self> {
        let print_stats = options.print_stats;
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
        let mut plan: Option<Trace<E>> = None;
        let mut attempts = 0;
        for prime in primes {
            if !used.insert(prime) {
                continue;
            }
            let field = Zp::new(prime);
            let Some(image) = specialize(&input, &field) else {
                continue;
            };
            let basis = if candidate.is_some() {
                // Compute every verification image independently of the learned run.
                GroebnerBasis::direct_f4(&image, false).into_system()
            } else if let Some(basis) = plan.as_ref().and_then(|t| t.replay(&image)) {
                if print_stats {
                    println!("Replayed F4 modulo {prime}");
                }
                basis
            } else if attempts < 2 {
                // Allow relearning once if the first image was unlucky.
                attempts += 1;
                let (basis, trace) = Trace::learn(image);
                plan = (!trace.result.is_empty()).then_some(trace);
                if plan.is_none() {
                    attempts = 2;
                }
                basis
            } else {
                plan = None;
                GroebnerBasis::direct_f4(&image, false).into_system()
            };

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
                if checks == options.verification_primes {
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
            (!image.is_zero() && image.last_exponents() == p.last_exponents()).then_some(image)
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
            .map(|p| p.last_exponents())
            .eq(basis.iter().map(|p| p.last_exponents()))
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
    fn replay_matches_fresh_images_and_detects_lost_terms() {
        let input = [polynomial("2*x^2-y/3+5"), polynomial("x*y+7*x-1")];
        let first = specialize(&input, &Zp::new(65521)).unwrap();
        let (_, trace) = Trace::learn(first);
        assert!(trace.batches.len() > 1);
        for prime in [101, 1009, 2013265921] {
            let image = specialize(&input, &Zp::new(prime)).unwrap();
            let actual = trace.replay(&image).unwrap();
            assert_eq!(actual, GroebnerBasis::compute(&image).system());
        }
        let missing = specialize(&input, &Zp::new(7)).unwrap();
        assert!(trace.replay(&missing).is_none());

        // Identical input supports, but the second row reduces to zero only
        // modulo 7. Both directions must fall back to a fresh computation.
        let input = [polynomial("x+y"), polynomial("x+8*y")];
        let good = specialize(&input, &Zp::new(101)).unwrap();
        let bad = specialize(&input, &Zp::new(7)).unwrap();
        assert!(Trace::learn(good.clone()).1.replay(&bad).is_none());
        assert!(Trace::learn(bad).1.replay(&good).is_none());
    }

    #[test]
    fn multiple_images_and_both_orders() {
        let input = [
            polynomial("x^2 - y/3"),
            polynomial("x*y + 12345678901234567890123456789012345678901234567890/17"),
        ];
        let check =
            GroebnerBasis::try_modular(&input, &GroebnerBasisOptions::new(), primes()).unwrap();
        assert_eq!(
            check.system(),
            GroebnerBasisOptions::new()
                .modular(false)
                .compute(&input)
                .system()
        );
        let grev = input.map(|p| p.reorder::<GrevLexOrder>());
        let check =
            GroebnerBasis::try_modular(&grev, &GroebnerBasisOptions::new(), primes()).unwrap();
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
        let check =
            GroebnerBasis::try_modular(&input, &GroebnerBasisOptions::new(), stream).unwrap();
        assert_eq!(check.system(), vec![polynomial("x+7*y/15-11/3")]);
    }

    #[test]
    fn unlucky_first_leading_ideal() {
        // The two generators coincide modulo 7.
        let input = [polynomial("x+y"), polynomial("x+8*y")];
        let check = GroebnerBasis::try_modular(
            &input,
            &GroebnerBasisOptions::new(),
            [7].into_iter().chain(primes()),
        )
        .unwrap();
        assert_eq!(check.system(), vec![polynomial("x"), polynomial("y")]);
    }

    #[test]
    fn verification_count_controls_acceptance() {
        let input = [polynomial("x + y")];
        let default = GroebnerBasisOptions::default();
        assert!(default.modular && !default.certified);
        for (options, count) in [
            (default, 2),
            (default.verification_primes(1), 1),
            (default.verification_primes(4), 4),
        ] {
            // The first prime reconstructs x + y. Only later primes count as checks.
            let mut stream = primes();
            let basis = GroebnerBasis::try_modular(&input, &options, &mut stream).unwrap();
            assert_eq!(basis.system(), input);
            assert_eq!(stream.next(), primes().nth(1 + count));
        }
    }

    #[test]
    #[should_panic(expected = "at least one verification prime is required")]
    fn rejects_zero_verification_primes() {
        let _ = GroebnerBasisOptions::new().verification_primes(0);
    }

    #[test]
    fn checks_need_distinct_unused_primes() {
        let input = [polynomial("x + y")];
        let p = primes().next().unwrap();
        let stream = [p, p].into_iter().chain(primes().take(2));
        assert!(GroebnerBasis::try_modular(&input, &GroebnerBasisOptions::new(), stream).is_none());
        assert!(
            GroebnerBasis::try_modular(&input, &GroebnerBasisOptions::new(), primes().take(3))
                .is_some()
        );
    }

    #[test]
    fn rejects_early_candidate_with_missing_coefficient() {
        let p = primes().next().unwrap();
        let input = [polynomial(&format!("x+{p}*y"))];
        let check =
            GroebnerBasis::try_modular(&input, &GroebnerBasisOptions::new(), primes()).unwrap();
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
