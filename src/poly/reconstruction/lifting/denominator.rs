//! Learn parts of a univariate denominator from the modular images. Only
//! the first image is factored into irreducibles. Modular factors need not
//! stay irreducible at the next prime, so across primes we match the monic
//! product of *all* remaining factors of each multiplicity instead.
use super::content_factors::{Factors, IntegerPolynomial, lift_small_factor};
use super::functions::{GUESS_MARGIN_BITS, extend_crt};
use super::*;
use crate::{
    domains::{
        Ring, RingOps,
        finite_field::{FiniteFieldCore, ToFiniteField},
        integer::{Integer, Z},
        rational::{Q, Rational, RationalField},
        rational_polynomial::FromNumeratorAndDenominator,
    },
    poly::{factor::Factorize, univariate::UnivariatePolynomial},
};
use std::collections::BTreeMap;

// Bound the extra work on large or sparse inputs.
const MAX_DEGREE: u16 = 512;
const MAX_RECOMBINED_DEGREE: u16 = 8;
// Count partial products as well as completed ones. Many small factors
// can be paired off cheaply even when there are hundreds of pieces.
const RECOMBINATION_BUDGET: usize = 32_768;
const DIRECT_FACTOR_DEGREE: u16 = 32;

/// Avoid a full distinct-degree factorization of a large, apparently
/// unstructured denominator. Repeated factors are already evidence that
/// splitting can help. Otherwise x^(p^2) - x isolates the linear and
/// quadratic factors in two Frobenius steps. If these account for fewer
/// than four degrees, leave the rest as one block for ordinary lifting.
fn first_factors(den: &Polynomial) -> Vec<(Polynomial, usize)> {
    if den.degree(0) <= DIRECT_FACTOR_DEGREE || !den.univariate_gcd(&den.derivative(0)).is_one() {
        return den.factor();
    }
    let x = den.monomial(den.ring().one(), vec![1]);
    let mut modulus = den.clone();
    let p = Integer::from(den.ring().get_prime());
    let xp = x.exp_mod_univariate(p.clone(), &mut modulus);
    let xp2 = xp.exp_mod_univariate(p, &mut modulus);
    let small = den.univariate_gcd(&(&xp2 - &x));
    if small.degree(0) >= 4 {
        return den.factor();
    }
    let mut factors = small.factor();
    factors.push((den.quot_rem_univariate_monic(&small).0, 1));
    factors
}

/// A small factor over Q can split into several large modular factors.
/// Screen products by their constant term before multiplying polynomials.
/// A successful small MQRR guess requires a large Euclidean quotient.
fn promising(field: &Zp64, constant: &Element) -> bool {
    let mut a = field.get_prime();
    let mut b = field.from_element(constant);
    let threshold = (a / super::content_factors::SMALL_FACTOR_COEFFICIENT).saturating_sub(2);
    while b != 0 {
        if a / b >= threshold {
            return true;
        }
        (a, b) = (b, a % b);
    }
    false
}

/// Extend a set of equal-multiplicity factors in decreasing index order.
/// Leave the indices of a successful product in `selected` for removal.
/// The degree budget bounds the recursion depth as well as the product.
fn match_product(
    pending: &[(Polynomial, usize)],
    selected: &mut Vec<usize>,
    left: usize,
    degree_left: u16,
    constant: Element,
    modulus: &Integer,
    budget: &mut usize,
) -> Option<IntegerPolynomial> {
    let last = *selected.last().unwrap();
    let (part, power) = &pending[last];
    let field = part.ring();
    for i in left - 1..last {
        if *budget == 0 {
            break;
        }
        *budget -= 1;
        let (next, k) = &pending[i];
        let degree = next.degree(0);
        if k != power || degree + (left - 1) as u16 > degree_left {
            continue;
        }
        let c = field.mul(&constant, &next.get_constant());
        selected.push(i);
        if left > 1 {
            if let Some(product) = match_product(
                pending,
                selected,
                left - 1,
                degree_left - degree,
                c,
                modulus,
                budget,
            ) {
                return Some(product);
            }
        } else if promising(field, &c) {
            let mut product = next.clone();
            for &j in &selected[..selected.len() - 1] {
                product = &product * &pending[j].0;
            }
            if let Some(product) = lift_small_factor(&product, modulus) {
                return Some(product);
            }
        }
        selected.pop();
    }
    None
}

/// Try pairs first, then larger subsets of the leftovers. Limiting the
/// work instead of the prefix lets a late factor match an early one.
fn recombine(
    pending: &mut Vec<(Polynomial, usize)>,
    pieces: &mut Vec<(IntegerPolynomial, usize)>,
    modulus: &Integer,
) {
    let mut budget = RECOMBINATION_BUDGET;
    let mut selected = Vec::with_capacity(MAX_RECOMBINED_DEGREE as usize);
    for size in 2..=MAX_RECOMBINED_DEGREE as usize {
        let mut remaining = pending.len();
        while remaining >= size && budget > 0 {
            remaining -= 1;
            let (part, power) = &pending[remaining];
            selected.clear();
            selected.push(remaining);
            if let Some(product) = match_product(
                pending,
                &mut selected,
                size - 1,
                MAX_RECOMBINED_DEGREE - part.degree(0),
                part.get_constant(),
                modulus,
                &mut budget,
            ) {
                pieces.push((product, *power));
                for &i in &selected {
                    pending.remove(i);
                }
                remaining -= size - 1;
            }
        }
    }
}

#[derive(Default)]
pub(super) struct DenominatorLift {
    parts: BTreeMap<usize, Part>,
}

/// Dense CRT coefficients. Include zero slots so that a coefficient
/// vanishing at one prime does not shift the remaining coefficients.
struct Part {
    residues: Vec<Integer>,
    modulus: Integer,
}

impl Part {
    fn new() -> Self {
        Self {
            residues: Vec::new(),
            modulus: Integer::one(),
        }
    }

    fn add_monic(&mut self, part: &Polynomial) {
        let field = part.ring();
        let mut coefficients = vec![field.zero(); part.degree(0) as usize];
        for term in part.into_iter().take(part.nterms() - 1) {
            coefficients[term.exponents[0] as usize] = *term.coefficient;
        }
        self.add(field, &coefficients);
    }

    fn add(&mut self, field: &Zp64, coefficients: &[Element]) {
        if coefficients.len() != self.residues.len() {
            self.residues = coefficients
                .iter()
                .map(|c| Integer::from(field.from_element(c)))
                .collect();
            self.modulus = field.get_prime().into();
        } else {
            extend_crt(
                &mut self.modulus,
                &mut self.residues,
                field,
                coefficients.iter(),
            );
        }
    }

    fn coefficients(&self) -> Option<Vec<Rational>> {
        let bound = &self.modulus >> GUESS_MARGIN_BITS;
        self.residues
            .iter()
            .map(|r| {
                let c = Rational::maximal_quotient_reconstruction(r, &self.modulus, None).ok()?;
                (c.numerator_ref().abs() * c.denominator_ref() < bound).then_some(c)
            })
            .collect()
    }

    fn guess(&self, template: &Polynomial) -> Option<IntegerPolynomial> {
        let mut lifted = MultivariatePolynomial::new(&Q, None, template.variables().clone());
        for (degree, c) in self.coefficients()?.into_iter().enumerate() {
            lifted.append_monomial_back(c, &[degree as u16]);
        }
        lifted.append_monomial_back(Rational::one(), &[self.residues.len() as u16]);
        let one = lifted.one();
        Some(RationalPolynomial::from_num_den(lifted, one, &Z, false).numerator)
    }
}

impl DenominatorLift {
    /// If the expanded monic coefficients already lift, ordinary freezing
    /// handles them. Clearing their denominators could needlessly multiply
    /// the numerator by a very large common denominator.
    pub(super) fn start(den: &Polynomial) -> Option<Box<Self>> {
        let degree = den.degree(0);
        if !(2..=MAX_DEGREE).contains(&degree) || den.nterms() * 4 < degree as usize {
            return None;
        }
        let field = den.ring();
        let modulus = Integer::from(field.get_prime());
        den.coefficients
            .iter()
            .any(|c| {
                let residue = Integer::from(field.from_element(c));
                Rational::maximal_quotient_reconstruction(&residue, &modulus, None).is_err()
            })
            .then(Box::default)
    }

    /// Propose a primitive integer factor of the current denominator. Its
    /// leading coefficient must be retained when scaling the numerator.
    pub(super) fn learn(
        &mut self,
        den: &Polynomial,
        first: bool,
        pieces: &mut Vec<(IntegerPolynomial, usize)>,
    ) -> Option<Factors> {
        if den.is_constant() || den.degree(0) > MAX_DEGREE {
            self.parts.clear();
            return None;
        }
        let mut product = IntegerPolynomial::new(&Z, None, den.variables().clone()).one();
        let mut groups = BTreeMap::new();
        if first {
            let modulus = Integer::from(den.ring().get_prime());
            let mut pending = Vec::new();
            for (factor, k) in first_factors(den) {
                if factor.is_constant() {
                    continue;
                }
                if let Some(small) = lift_small_factor(&factor, &modulus) {
                    pieces.push((small, k));
                } else if factor.degree(0) < MAX_RECOMBINED_DEGREE {
                    pending.push((factor, k));
                } else {
                    include(&mut groups, factor, k);
                }
            }
            recombine(&mut pending, pieces, &modulus);
            for (factor, k) in pending {
                include(&mut groups, factor, k);
            }
            for (piece, k) in pieces.iter() {
                product = &product * &piece.pow(*k);
            }
            // No factor came out and the ordinary CRT already lifts this
            // exact square-free group. Avoid duplicate coefficient work.
            if product.is_one() && groups.len() == 1 && groups.contains_key(&1) {
                return None;
            }
        } else if self.parts.len() == 1 && self.parts.contains_key(&1) {
            // The whole residual denominator is the sole remaining group.
            // It has a canonical monic image even at a prime where it splits
            // differently or acquires a repeated root.
            groups.insert(1, den.clone());
        } else {
            for (factor, k) in den.square_free_factorization() {
                if !factor.is_constant() {
                    include(&mut groups, factor, k);
                }
            }
        }

        self.parts.retain(|k, _| groups.contains_key(k));
        for (k, factor) in groups {
            let part = self.parts.entry(k).or_insert_with(Part::new);
            part.add_monic(&factor);
            if !first && let Some(lifted) = part.guess(den) {
                product = &product * &lifted.pow(k);
                pieces.push((lifted, k));
                self.parts.remove(&k);
            }
        }
        (!product.is_one()).then(|| Factors::denominator(product))
    }

    pub(super) fn finished(&self) -> bool {
        self.parts.is_empty()
    }
}

fn include(groups: &mut BTreeMap<usize, Polynomial>, factor: Polynomial, k: usize) {
    groups
        .entry(k)
        .and_modify(|g| *g = &*g * &factor)
        .or_insert(factor);
}

type QPolynomial = MultivariatePolynomial<RationalField, u16>;

/// A known primitive factor F and its multiplicity k. Lift the coefficients
/// of the k partial numerators separately, in ascending powers of F.
struct Residue {
    base: IntegerPolynomial,
    power: usize,
    digits: Part,
}

impl Residue {
    fn add(&mut self, num: &UnivariatePolynomial<Zp64>, den: &UnivariatePolynomial<Zp64>) {
        let field = &num.ring;
        let base = self
            .base
            .map_coeff(|c| c.to_finite_field(field), field.clone())
            .to_univariate_from_univariate(0);
        if base.degree() == self.base.degree(0) as usize
            && let Some(digits) = num.partial_fraction_coefficients(den, &base, self.power)
        {
            self.digits.add(field, &digits);
        }
    }

    fn guess(&self) -> Option<(QPolynomial, QPolynomial)> {
        if self.digits.residues.is_empty() {
            return None;
        }
        let coefficients = self.digits.coefficients()?;
        let base = self.base.map_coeff(|c| Rational::from(c.clone()), Q);
        let mut numerator = base.zero();
        for digit in coefficients.chunks_exact(base.degree(0) as usize).rev() {
            let mut part = base.zero();
            for (i, c) in digit.iter().enumerate() {
                part.append_monomial_back(c.clone(), &[i as u16]);
            }
            numerator = numerator * &base + part;
        }
        Some((numerator, base.pow(self.power)))
    }
}

/// The lifted partial fractions sum to A/H. The other blocks can continue
/// lifting even while the remaining denominator is unknown over Q.
pub(super) struct PartialFractions {
    numerator: QPolynomial,
    denominator: QPolynomial,
    pending: Vec<Residue>,
}

impl PartialFractions {
    pub(super) fn new(image: &Fraction) -> Self {
        let numerator = QPolynomial::new(&Q, None, image.numerator.variables().clone());
        Self {
            denominator: numerator.one(),
            numerator,
            pending: Vec::new(),
        }
    }

    pub(super) fn degree(&self) -> u16 {
        self.denominator.degree(0)
    }

    pub(super) fn into_numerator(self) -> QPolynomial {
        self.numerator
    }

    /// The ordinary CRT stores the reduced image N/R, where K is the
    /// learned product and f = N/(K R). Reuse earlier images only for
    /// newly learned blocks. The other blocks already saw those primes.
    pub(super) fn update(
        &mut self,
        factors: &Factors,
        pieces: Vec<(IntegerPolynomial, usize)>,
        previous: impl Iterator<Item = Fraction>,
        image: &Fraction,
        sample: Option<usize>,
    ) {
        let first = self.pending.len();
        self.pending
            .extend(pieces.into_iter().map(|(base, power)| Residue {
                base,
                power,
                digits: Part::new(),
            }));
        let project = |blocks: &mut [Residue], r: &Fraction| {
            let k = factors.modular_denominator(r.numerator.ring());
            let num = r.numerator.to_univariate_from_univariate(0);
            let den = (&k * &r.denominator).to_univariate_from_univariate(0);
            for block in blocks {
                block.add(&num, &den);
            }
        };
        if self.pending.len() > first {
            for r in previous {
                project(&mut self.pending[first..], &r);
            }
        }
        if self.pending.is_empty() {
            return;
        }
        project(&mut self.pending, image);
        // During an adaptive stall, keep updating every CRT but test a
        // rotating block first. If all blocks can lift we still detect it
        // at this prime. Always try newly learned factors immediately.
        if let Some(index) = sample
            && self.pending.len() == first
            && first > 1
            && self.pending[index % first].digits.coefficients().is_none()
        {
            return;
        }
        self.pending.retain(|block| {
            if let Some((n, d)) = block.guess() {
                self.numerator = &self.numerator * &d + &self.denominator * &n;
                self.denominator = &self.denominator * &d;
                false
            } else {
                true
            }
        });
    }

    /// For K = H J, return A J and H modulo the next prime. Subtracting
    /// A J from K f and dividing by H leaves the smaller fraction U/R.
    pub(super) fn modular(&self, k: &Polynomial) -> Option<[Polynomial; 2]> {
        let field = k.ring();
        if self
            .numerator
            .coefficients
            .iter()
            .any(|c| field.is_zero(&c.denominator_ref().to_finite_field(field)))
        {
            return None;
        }
        let [a, h] = [&self.numerator, &self.denominator]
            .map(|p| p.map_coeff(|c| c.to_finite_field(field), field.clone()));
        if h.degree(0) != self.degree() {
            return None;
        }
        let j = k.try_div(&h)?;
        Some([&a * &j, h])
    }
}
