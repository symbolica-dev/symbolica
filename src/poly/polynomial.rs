//! Multivariate polynomial structures and methods.

mod homogeneous;
mod rational_division;

#[cfg(test)]
mod batch_tests;
#[cfg(test)]
mod division_tests;
#[cfg(test)]
mod unify_tests;

use ahash::{HashMap, HashMapExt};
use std::cell::{Cell, RefCell, UnsafeCell};
use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap};
use std::fmt::Display;
use std::marker::PhantomData;
use std::mem;
use std::ops::{Add, Div, Mul, Neg, RangeInclusive, Sub};
use std::sync::Arc;

use rand::Rng;

use crate::domains::algebraic::AlgebraicExtension;
use crate::domains::finite_field::{
    FiniteField, FiniteFieldCore, FiniteFieldElement, FiniteFieldWorkspace,
};
use crate::domains::float::Numeric;
use crate::domains::integer::{Integer, IntegerRing, Z};
use crate::domains::rational::{Fraction, FractionField, FractionNormalization, Q, RationalField};
use crate::domains::{
    Derivable, EuclideanDomain, Field, InternalOrdering, RealEmbedding, Ring, RingOps,
    SampleableRing, SelfRing, Set,
};
use crate::kernels::{
    ChunkedDensePolynomialMulRequest, DensePolynomialExactDivisionRequest,
    DensePolynomialMulRequest, DivisionAttempt, PolynomialKernels, TotalDegreePolynomialMulRequest,
    UnivariatePolynomialDivisionRequest,
};
use crate::printer::{AtomPrinter, PrintOptions, PrintState};

use super::gcd::PolynomialGCD;
use super::univariate::UnivariatePolynomial;
use super::{Exponent, INLINED_EXPONENTS, LexOrder, MonomialOrder, PolyVariable, PositiveExponent};
use smallvec::{SmallVec, smallvec};

const MAX_DENSE_MUL_BUFFER_SIZE: usize = 1 << 24;
const MAX_DENSE_DIV_BUFFER_SIZE: usize = 1 << 20;
const MAX_MIXED_RADIX_DENSE_TO_PAIR_PRODUCT_RATIO: usize = 64;
const MIN_CHUNKED_DENSE_VARIABLES: usize = 5;
const MIN_MIXED_RADIX_TO_SIMPLEX_RATIO: usize = 64;
const MIN_UNCONDITIONAL_PREFERRED_TOTAL_DEGREE_DENSITY: usize = 8;
const MIN_PREFERRED_TOTAL_DEGREE_WORKSPACE_RATIO: usize = 8;
const MIN_TOTAL_DEGREE_PRODUCTS_PER_COEFFICIENT: usize = 32;
const MIN_CHUNKED_DENSE_OUTPUT_LEN: usize = 1 << 18;
const MAX_CHUNKED_DENSE_INNER_LEN: usize = 1 << 16;
const MIN_CHUNKED_DENSE_OUTER_LEN: usize = 8;
const MIN_CACHE_CHUNKED_DENSE_OUTPUT_LEN: usize = 1 << 10;
const MAX_CACHE_CHUNKED_DENSE_INNER_LEN: usize = 256;
const MAX_CACHE_CHUNKED_DENSE_OUTER_LEN: usize = 256;
const MIN_CACHE_CHUNKED_PAIR_PRODUCTS_PER_CELL: usize = 2;
const MAX_PACKED_ROW_MERGE_TERMS: usize = 64;
const MAX_PACKED_ROW_MERGE_PAIR_PRODUCTS: usize = 4096;
const MAX_PACKED_ROW_MERGE_FEW_ROWS: usize = 16;
const MAX_PACKED_ROW_MERGE_FEW_ROW_PAIR_PRODUCTS: usize = 16384;
thread_local! { static DENSE_MUL_BUFFER: Cell<Vec<u32>> = const { Cell::new(Vec::new()) }; }

/// Return whether scanning a full mixed-radix coefficient box is bounded relative to the
/// coefficient products. Multivariate multiplication uses this before allocating its dense
/// workspace so that highly lacunary boxes continue with heap multiplication.
#[inline]
fn mixed_radix_dense_work_is_bounded(
    output_len: usize,
    left_terms: usize,
    right_terms: usize,
) -> bool {
    let pair_products = left_terms.saturating_mul(right_terms);
    output_len <= pair_products.saturating_mul(MAX_MIXED_RADIX_DENSE_TO_PAIR_PRODUCT_RATIO)
}

/// Return whether mixed-radix multiplication benefits from a reusable inner chunk.
///
/// The complete coefficient box must be large and mostly empty outside a much smaller total-degree
/// simplex, while the carry-free inner chunk and outer convolution both remain bounded.
#[inline]
fn chunked_dense_mul_is_preferred(
    variable_count: usize,
    mixed_radix_len: usize,
    pair_products: usize,
    simplex_len: usize,
    inner_len: usize,
) -> bool {
    variable_count >= MIN_CHUNKED_DENSE_VARIABLES
        && mixed_radix_len >= MIN_CHUNKED_DENSE_OUTPUT_LEN
        && mixed_radix_len > pair_products
        && inner_len > 0
        && inner_len <= MAX_CHUNKED_DENSE_INNER_LEN
        && mixed_radix_len.is_multiple_of(inner_len)
        && mixed_radix_len / inner_len >= MIN_CHUNKED_DENSE_OUTER_LEN
        && simplex_len
            .checked_mul(MIN_MIXED_RADIX_TO_SIMPLEX_RATIO)
            .is_some_and(|minimum| mixed_radix_len >= minimum)
}

/// Return whether dense multiplication should reuse a small inner coefficient chunk.
///
/// This route applies when at least three active variables create several outer rows, the inner
/// accumulator fits in a few KiB, and the coefficient products are dense enough to amortize row
/// grouping. The coefficient kernel performs a second exact check on the number of cells scanned.
#[inline]
fn cache_sized_chunked_dense_mul_is_preferred(
    active_variable_count: usize,
    mixed_radix_len: usize,
    pair_products: usize,
    inner_len: usize,
) -> bool {
    let outer_len = mixed_radix_len.checked_div(inner_len).unwrap_or(0);
    let outer_pair_probes = outer_len
        .checked_mul(outer_len.saturating_add(1))
        .map(|product| product / 2);
    active_variable_count >= 3
        && mixed_radix_len >= MIN_CACHE_CHUNKED_DENSE_OUTPUT_LEN
        && inner_len > 0
        && inner_len <= MAX_CACHE_CHUNKED_DENSE_INNER_LEN
        && mixed_radix_len.is_multiple_of(inner_len)
        && (MIN_CHUNKED_DENSE_OUTER_LEN..=MAX_CACHE_CHUNKED_DENSE_OUTER_LEN).contains(&outer_len)
        && outer_pair_probes
            .and_then(|probes| probes.checked_mul(2))
            .is_some_and(|probes| probes <= mixed_radix_len)
        && mixed_radix_len
            .checked_mul(MIN_CACHE_CHUNKED_PAIR_PRODUCTS_PER_CELL)
            .is_some_and(|minimum| pair_products >= minimum)
}

/// Return whether a compact total-degree kernel saves enough workspace to precede mixed-radix
/// dense multiplication.
#[inline]
fn total_degree_kernel_precedes_mixed_radix(
    mixed_radix_len: usize,
    simplex_len: usize,
    minimum_workspace_ratio: usize,
) -> bool {
    if minimum_workspace_ratio == 0 {
        return false;
    }
    simplex_len
        .checked_mul(minimum_workspace_ratio)
        .is_some_and(|minimum| mixed_radix_len >= minimum)
}

/// Return whether a multivariate dense multiplication can use a bounded coefficient box.
/// Sparse product checks use the same condition to avoid replacing this path with hashing.
pub(super) fn mixed_radix_dense_mul_is_bounded(
    output_len: usize,
    left_terms: usize,
    right_terms: usize,
) -> bool {
    output_len <= MAX_DENSE_MUL_BUFFER_SIZE
        && mixed_radix_dense_work_is_bounded(output_len, left_terms, right_terms)
}

/// Return whether a packed sparse product is small enough to enumerate with a bounded row heap.
#[inline]
fn packed_row_merge_is_bounded(left_terms: usize, right_terms: usize) -> bool {
    let row_count = left_terms.min(right_terms);
    if row_count > MAX_PACKED_ROW_MERGE_TERMS {
        return false;
    }
    let Some(pair_products) = left_terms.checked_mul(right_terms) else {
        return false;
    };
    pair_products <= MAX_PACKED_ROW_MERGE_PAIR_PRODUCTS
        || packed_row_merge_few_rows_is_bounded(row_count, pair_products)
}

/// Extend the row merge to larger products whose small row heap bounds its bookkeeping state.
#[cold]
#[inline(never)]
fn packed_row_merge_few_rows_is_bounded(row_count: usize, pair_products: usize) -> bool {
    row_count <= MAX_PACKED_ROW_MERGE_FEW_ROWS
        && pair_products <= MAX_PACKED_ROW_MERGE_FEW_ROW_PAIR_PRODUCTS
}

struct TotalDegreeRankTable {
    variable_count: usize,
    total_degree: usize,
    binomial_size: usize,
    binomial: Vec<usize>,
    prefix_length: usize,
    suffix_length: usize,
    prefix_code_count: usize,
    suffix_code_count: usize,
    prefix_rank: Vec<u32>,
    prefix_remaining: Vec<u8>,
    suffix_rank: Vec<u32>,
}

/// Reconstruct exponent vectors from increasing compact total-degree ranks.
///
/// The first rank and every rank after a gap are unranked through the binomial table. Consecutive
/// ranks advance the existing weak composition directly, which is the common output pattern for
/// dense compact-simplex multiplication.
struct TotalDegreeExponentCursor<'a> {
    table: &'a TotalDegreeRankTable,
    previous_rank: Option<usize>,
    remaining_degree: usize,
    exponents: Vec<usize>,
}

impl<'a> TotalDegreeExponentCursor<'a> {
    fn new(table: &'a TotalDegreeRankTable) -> Self {
        Self {
            table,
            previous_rank: None,
            remaining_degree: 0,
            exponents: vec![0; table.variable_count],
        }
    }

    /// Decode one rank through the binomial counts and return the unused total degree.
    fn unrank(&mut self, mut rank: usize) -> Option<usize> {
        let total_degree = self.table.total_degree;
        let variable_count = self.exponents.len();
        if rank
            >= self
                .table
                .choose(variable_count + total_degree, variable_count)
        {
            return None;
        }

        let mut available_degree = total_degree;
        for (index, exponent) in self.exponents.iter_mut().enumerate() {
            let remaining_variables = variable_count - index - 1;
            let mut selected = false;
            for value in 0..=available_degree {
                let count = self.table.choose(
                    remaining_variables + available_degree - value,
                    remaining_variables,
                );
                if rank < count {
                    *exponent = value;
                    available_degree -= value;
                    selected = true;
                    break;
                }
                rank -= count;
            }
            if !selected {
                return None;
            }
        }
        (rank == 0).then_some(available_degree)
    }

    /// Advance to the next weak composition in the rank table's lexicographic order.
    fn advance(&mut self) -> Option<usize> {
        if self.remaining_degree > 0 {
            let last = self.exponents.last_mut()?;
            *last = last.checked_add(1)?;
            return Some(self.remaining_degree - 1);
        }

        let carry_index = (1..self.exponents.len())
            .rev()
            .find(|&index| self.exponents[index] != 0)?;
        let released_degree = self.exponents[carry_index];
        self.exponents[carry_index] = 0;
        self.exponents[carry_index - 1] = self.exponents[carry_index - 1].checked_add(1)?;
        Some(released_degree - 1)
    }

    /// Position the cursor at a strictly increasing rank and return its exponent vector.
    fn position(&mut self, rank: usize) -> Option<&[usize]> {
        if self
            .previous_rank
            .is_some_and(|previous_rank| rank <= previous_rank)
        {
            return None;
        }
        self.remaining_degree = if self
            .previous_rank
            .and_then(|previous_rank| previous_rank.checked_add(1))
            == Some(rank)
        {
            self.advance()?
        } else {
            self.unrank(rank)?
        };
        self.previous_rank = Some(rank);
        Some(&self.exponents)
    }
}

thread_local! {
    static TOTAL_DEGREE_RANK_TABLE: RefCell<Option<Arc<TotalDegreeRankTable>>> = const {
        RefCell::new(None)
    };
}

impl TotalDegreeRankTable {
    #[inline(always)]
    fn choose(&self, n: usize, k: usize) -> usize {
        self.binomial[n * self.binomial_size + k]
    }

    fn build(variable_count: usize, total_degree: usize) -> Option<Self> {
        #[inline]
        fn decode_code(mut code: usize, length: usize, radix: usize, digits: &mut [usize]) {
            for digit in digits[..length].iter_mut().rev() {
                *digit = code % radix;
                code /= radix;
            }
        }

        let radix = total_degree + 1;
        let prefix_length = variable_count / 2;
        let suffix_length = variable_count - prefix_length;
        let prefix_code_count = radix.checked_pow(prefix_length as u32)?;
        let suffix_code_count = radix.checked_pow(suffix_length as u32)?;
        let suffix_table_size = suffix_code_count.checked_mul(radix)?;
        if suffix_table_size > 1 << 22 {
            return None;
        }

        let binomial_size = total_degree.checked_add(variable_count)?.checked_add(2)?;
        let mut binomial = vec![0usize; binomial_size.checked_mul(binomial_size)?];
        for n in 0..binomial_size {
            binomial[n * binomial_size] = 1;
            binomial[n * binomial_size + n] = 1;
            for k in 1..n {
                binomial[n * binomial_size + k] = binomial[(n - 1) * binomial_size + k - 1]
                    .checked_add(binomial[(n - 1) * binomial_size + k])?;
            }
        }
        let choose = |n: usize, k: usize| binomial[n * binomial_size + k];

        let mut prefix_rank = vec![u32::MAX; prefix_code_count];
        let mut prefix_remaining = vec![u8::MAX; prefix_code_count];
        let mut digits = vec![0usize; variable_count];
        for code in 0..prefix_code_count {
            decode_code(code, prefix_length, radix, &mut digits);
            let degree = digits[..prefix_length].iter().sum::<usize>();
            if degree > total_degree {
                continue;
            }

            let mut rank = 0usize;
            let mut used_degree = 0usize;
            for (index, &exponent) in digits[..prefix_length].iter().enumerate() {
                let remaining_variables = variable_count - index - 1;
                let available_degree = total_degree - used_degree;
                rank += choose(
                    remaining_variables + available_degree + 1,
                    remaining_variables + 1,
                ) - choose(
                    remaining_variables + available_degree - exponent + 1,
                    remaining_variables + 1,
                );
                used_degree += exponent;
            }
            prefix_rank[code] = u32::try_from(rank).ok()?;
            prefix_remaining[code] = u8::try_from(total_degree - degree).ok()?;
        }

        let mut suffix_rank = vec![u32::MAX; suffix_table_size];
        for available_degree in 0..=total_degree {
            for code in 0..suffix_code_count {
                decode_code(code, suffix_length, radix, &mut digits);
                if digits[..suffix_length].iter().sum::<usize>() > available_degree {
                    continue;
                }

                let mut rank = 0usize;
                let mut used_degree = 0usize;
                for (index, &exponent) in digits[..suffix_length].iter().enumerate() {
                    let remaining_variables = suffix_length - index - 1;
                    let remaining_degree = available_degree - used_degree;
                    rank += choose(
                        remaining_variables + remaining_degree + 1,
                        remaining_variables + 1,
                    ) - choose(
                        remaining_variables + remaining_degree - exponent + 1,
                        remaining_variables + 1,
                    );
                    used_degree += exponent;
                }
                suffix_rank[available_degree * suffix_code_count + code] =
                    u32::try_from(rank).ok()?;
            }
        }

        Some(Self {
            variable_count,
            total_degree,
            binomial_size,
            binomial,
            prefix_length,
            suffix_length,
            prefix_code_count,
            suffix_code_count,
            prefix_rank,
            prefix_remaining,
            suffix_rank,
        })
    }
}

fn total_degree_rank_table(
    variable_count: usize,
    total_degree: usize,
) -> Option<Arc<TotalDegreeRankTable>> {
    TOTAL_DEGREE_RANK_TABLE.with(|cache| {
        if let Some(table) = cache.borrow().as_ref()
            && table.variable_count == variable_count
            && table.total_degree == total_degree
        {
            return Some(table.clone());
        }

        let table = Arc::new(TotalDegreeRankTable::build(variable_count, total_degree)?);
        *cache.borrow_mut() = Some(table.clone());
        Some(table)
    })
}

/// A ring for multivariate polynomials.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct PolynomialRing<R: Ring, E: Exponent = u16> {
    pub(crate) ring: R,
    _phantom_exp: PhantomData<E>,
}

/// Sampling policy for a multivariate polynomial ring.
///
/// Each requested term gets an independently sampled coefficient and one
/// exponent per variable. Zero coefficients and duplicate monomials can make
/// the resulting polynomial contain fewer terms than the sampled term count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PolynomialSamplingPolicy<P> {
    /// Variables of the sampled polynomial, in exponent-vector order.
    pub variables: Arc<Vec<PolyVariable>>,
    /// Inclusive exponent bounds for each variable.
    pub degree_bounds: Vec<RangeInclusive<u32>>,
    /// Inclusive range from which the number of attempted terms is sampled.
    pub term_count: RangeInclusive<usize>,
    /// Policy used to sample every coefficient.
    pub coefficient: P,
}

impl<R: Ring + FractionNormalization, E: Exponent> FractionNormalization for PolynomialRing<R, E> {
    fn get_normalization_factor(&self, a: &Self::Element) -> Self::Element {
        a.constant(a.ring().get_normalization_factor(&a.lcoeff()))
    }
}

impl<R: EuclideanDomain + FractionNormalization, E: Exponent> PolynomialRing<FractionField<R>, E> {
    /// Collect the fractional coefficients into a single rational polynomial.
    pub fn to_rational_polynomial(
        &self,
        e: &<Self as Set>::Element,
    ) -> Fraction<PolynomialRing<R, E>> {
        let ring = self.ring.ring();
        let mut lcm = ring.one();
        for x in &e.coefficients {
            let g = ring.gcd(&lcm, x.denominator_ref());
            lcm = ring.mul(&lcm, &ring.quot_rem(x.denominator_ref(), &g).0);
        }

        let e2 = e.map_coeff(
            |c| {
                ring.mul(
                    c.numerator_ref(),
                    &ring.quot_rem(&lcm, c.denominator_ref()).0,
                )
            },
            ring.clone(),
        );

        Fraction::from_unchecked(e2.constant(lcm), e2)
    }
}

impl<R: Ring, E: Exponent> PolynomialRing<R, E> {
    /// Create a polynomial ring over `coeff_ring` with exponent type `E`.
    pub fn new(coeff_ring: R) -> PolynomialRing<R, E> {
        PolynomialRing {
            ring: coeff_ring,
            _phantom_exp: PhantomData,
        }
    }

    /// Create a polynomial ring with the same coefficient ring as `poly`.
    pub fn from_poly(poly: &MultivariatePolynomial<R, E>) -> PolynomialRing<R, E> {
        PolynomialRing {
            ring: poly.ring().clone(),
            _phantom_exp: PhantomData,
        }
    }

    /// Get the coefficient ring.
    pub fn coefficient_ring(&self) -> &R {
        &self.ring
    }
}

impl<R: Ring, E: Exponent> std::fmt::Display for PolynomialRing<R, E> {
    fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        Ok(())
    }
}

impl<R: Ring, E: Exponent> Set for PolynomialRing<R, E> {
    type Element = MultivariatePolynomial<R, E>;

    fn size(&self) -> Option<Integer> {
        None
    }
}

impl<R: Ring, E: Exponent> RingOps<MultivariatePolynomial<R, E>> for PolynomialRing<R, E> {
    #[inline]
    fn add(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        a + b
    }

    #[inline]
    fn sub(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        a - b
    }

    #[inline]
    fn mul(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        a * &b
    }

    #[inline]
    fn add_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = std::mem::replace(a, b.zero()) + b;
    }

    #[inline]
    fn sub_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = std::mem::replace(a, b.zero()) - b;
    }

    #[inline]
    fn mul_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = &*a * &b;
    }

    #[inline]
    fn add_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        *a = std::mem::replace(a, b.zero()) + b * &c
    }

    #[inline]
    fn sub_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        *a = std::mem::replace(a, b.zero()) - b * &c
    }

    #[inline]
    fn neg(&self, a: Self::Element) -> Self::Element {
        a.neg()
    }
}

impl<R: Ring, E: Exponent> RingOps<&MultivariatePolynomial<R, E>> for PolynomialRing<R, E> {
    #[inline]
    fn add(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        a + b
    }

    #[inline]
    fn sub(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        a - b
    }

    #[inline]
    fn mul(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        a * b
    }

    #[inline]
    fn add_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = &*a + b;
    }

    #[inline]
    fn sub_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = &*a - b;
    }

    #[inline]
    fn mul_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = std::mem::replace(a, b.zero()) * b;
    }

    #[inline]
    fn add_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        *a = std::mem::replace(a, b.zero()) + b * c
    }

    #[inline]
    fn sub_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        *a = std::mem::replace(a, b.zero()) - b * c
    }

    #[inline]
    fn neg(&self, a: &Self::Element) -> Self::Element {
        a.clone().neg()
    }
}

impl<R: Ring, E: Exponent> Ring for PolynomialRing<R, E> {
    #[inline]
    fn zero(&self) -> Self::Element {
        MultivariatePolynomial::new(&self.ring, None, Arc::new(vec![]))
    }

    /// Add the polynomials at once using [`MultivariatePolynomial::sum`].
    fn sum<I>(&self, elements: I) -> Self::Element
    where
        I: IntoIterator<Item = Self::Element>,
    {
        MultivariatePolynomial::sum(elements).unwrap_or_else(|| self.zero())
    }

    #[inline]
    fn one(&self) -> Self::Element {
        self.zero().one()
    }

    #[inline]
    fn nth(&self, n: Integer) -> Self::Element {
        self.zero().constant(self.ring.nth(n))
    }

    #[inline]
    fn pow(&self, b: &Self::Element, e: u64) -> Self::Element {
        b.pow(e as usize)
    }

    #[inline]
    fn is_zero(&self, a: &Self::Element) -> bool {
        a.is_zero()
    }

    #[inline]
    fn is_one(&self, a: &Self::Element) -> bool {
        a.is_one()
    }

    fn one_is_gcd_unit() -> bool {
        false
    }

    fn characteristic(&self) -> Integer {
        self.ring.characteristic()
    }

    fn try_inv(&self, a: &Self::Element) -> Option<Self::Element> {
        if a.is_constant() {
            let inv = self.ring.try_inv(&a.get_constant())?;
            Some(a.constant(inv))
        } else {
            None
        }
    }

    fn try_div(&self, a: &Self::Element, b: &Self::Element) -> Option<Self::Element> {
        a.try_div(b)
    }

    #[inline]
    fn try_div_owned(&self, a: Self::Element, b: &Self::Element) -> Option<Self::Element> {
        a.try_div_owned(b)
    }

    #[inline]
    fn exact_div_owned(&self, a: Self::Element, b: &Self::Element) -> Self::Element {
        a.exact_div_owned(b)
    }

    fn format_mathml<W: std::fmt::Write>(
        &self,
        element: &Self::Element,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<bool, std::fmt::Error> {
        self.format(
            element,
            &opts.clone().mode(crate::printer::PrintMode::MathML),
            state,
            f,
        )
    }

    fn format<W: std::fmt::Write>(
        &self,
        element: &Self::Element,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<bool, std::fmt::Error> {
        element.format(opts, state, f)
    }

    fn has_independent_elements(&self) -> bool {
        // the coefficient ring is stored in the polynomial
        true
    }
}

impl<R: SampleableRing, E: Exponent> SampleableRing for PolynomialRing<R, E> {
    type SamplingPolicy = PolynomialSamplingPolicy<R::SamplingPolicy>;

    fn sample<G: rand::RngCore + ?Sized>(
        &self,
        rng: &mut G,
        policy: &Self::SamplingPolicy,
    ) -> Self::Element {
        assert_eq!(
            policy.variables.len(),
            policy.degree_bounds.len(),
            "a degree bound is required for every polynomial variable"
        );

        let term_count = rng.random_range(policy.term_count.clone());

        // the terms are random, so sort them once
        let mut coefficients = Vec::with_capacity(term_count);
        let mut all_exponents = Vec::with_capacity(term_count * policy.variables.len());
        for _ in 0..term_count {
            let coefficient = self.ring.sample(rng, &policy.coefficient);
            let exponents = policy
                .degree_bounds
                .iter()
                .map(|range| {
                    E::from_i32(
                        rng.random_range(range.clone())
                            .try_into()
                            .expect("polynomial degree exceeds i32::MAX"),
                    )
                })
                .collect::<Vec<_>>();
            coefficients.push(coefficient);
            all_exponents.extend(exponents);
        }

        MultivariatePolynomial::from_coefficient_list(
            coefficients,
            all_exponents,
            policy.variables.clone(),
            &self.ring,
        )
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> EuclideanDomain
    for PolynomialRing<R, E>
{
    fn rem(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        a.rem(b)
    }

    fn quot_rem(&self, a: &Self::Element, b: &Self::Element) -> (Self::Element, Self::Element) {
        a.quot_rem(b, false)
    }

    #[inline]
    fn quot_rem_owned(
        &self,
        a: Self::Element,
        b: &Self::Element,
    ) -> (Self::Element, Self::Element) {
        a.quot_rem_owned(b, false)
    }

    fn gcd(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        a.gcd(b)
    }
}

/// Multivariate polynomial with a sparse degree and dense variable representation.
/// Negative exponents are supported, if they are allowed by the exponent type.
#[derive(Clone)]
pub struct MultivariatePolynomial<F: Ring, E: Exponent = u16, O: MonomialOrder = LexOrder> {
    // Data format: the i-th monomial is stored as coefficients[i] and
    // exponents[i * nvars .. (i + 1) * nvars]. Terms are always expanded and sorted by the exponents via
    // cmp_exponents().
    /// Nonzero coefficients in ascending monomial order. Entry `i` corresponds
    /// to the exponent block `exponents[i * nvars()..(i + 1) * nvars()]`.
    ///
    /// Direct modifications must preserve the term ordering and nonzero-coefficient invariant.
    pub coefficients: Vec<F::Element>,
    /// Flattened exponent vectors, one block of `nvars()` entries per coefficient.
    /// Entries within each block follow the order of [`Self::variables`].
    pub exponents: Vec<E>,
    context: Arc<PolynomialContext<F>>,
    pub(crate) _phantom: PhantomData<O>,
}

/// An error encountered while counting the positive real roots of a
/// polynomial.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PositiveRealRootCountError<E> {
    /// The polynomial has more than one variable.
    NotUnivariate {
        /// The number of variables in the polynomial.
        variables: usize,
    },
    /// The zero polynomial has infinitely many roots.
    ZeroPolynomial,
    /// A coefficient could not be compared through its real embedding.
    Comparison(E),
    /// The sign variations obtained from the Sturm sequence were inconsistent.
    InvalidSturmSequence,
}

impl<E: Display> Display for PositiveRealRootCountError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotUnivariate { variables } => {
                write!(
                    f,
                    "expected a univariate polynomial, got {variables} variables"
                )
            }
            Self::ZeroPolynomial => f.write_str("cannot count the roots of the zero polynomial"),
            Self::Comparison(error) => write!(f, "could not determine a coefficient sign: {error}"),
            Self::InvalidSturmSequence => {
                f.write_str("invalid Sturm sequence while counting positive real roots")
            }
        }
    }
}

impl<E: std::fmt::Debug + Display> std::error::Error for PositiveRealRootCountError<E> {}

/// Shared coefficient ring and variable map of a multivariate polynomial.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
#[repr(C)]
struct PolynomialContext<F: Ring> {
    /// Keeps the fields that are read on every operation (`ring`, `nvars`, `variables`)
    /// off the cache line of the `Arc` reference counts, which every clone and drop of a
    /// polynomial writes.
    _pad: [u64; 14],
    ring: F,
    nvars: usize,
    variables: Arc<Vec<PolyVariable>>,
}

impl<F: Ring> PolynomialContext<F> {
    #[inline]
    fn new(ring: F, variables: Arc<Vec<PolyVariable>>) -> Self {
        PolynomialContext {
            _pad: [0; 14],
            ring,
            nvars: variables.len(),
            variables,
        }
    }
}

#[cfg(feature = "bincode")]
impl<F: Ring + bincode::Encode, E: Exponent + bincode::Encode, O: MonomialOrder> bincode::Encode
    for MultivariatePolynomial<F, E, O>
where
    F::Element: bincode::Encode,
{
    fn encode<EN: bincode::enc::Encoder>(
        &self,
        encoder: &mut EN,
    ) -> Result<(), bincode::error::EncodeError> {
        bincode::Encode::encode(self.ring(), encoder)?;
        bincode::Encode::encode(&self.coefficients, encoder)?;
        bincode::Encode::encode(&self.exponents, encoder)?;
        bincode::Encode::encode(self.variables(), encoder)
    }
}

#[cfg(feature = "bincode")]
impl<
    C: crate::state::HasStateMap,
    F: Ring + bincode::Decode<C>,
    E: Exponent + bincode::Decode<C>,
    O: MonomialOrder,
> bincode::Decode<C> for MultivariatePolynomial<F, E, O>
where
    F::Element: for<'a> bincode::Decode<&'a F>,
{
    fn decode<D: bincode::de::Decoder<Context = C>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        let ring = F::decode(decoder)?;

        let coefficients = Vec::<F::Element>::decode(&mut decoder.with_context(&ring))?;
        let exponents = Vec::<E>::decode(decoder)?;
        let variables = Arc::<Vec<PolyVariable>>::decode(decoder)?;
        Ok(MultivariatePolynomial {
            coefficients,
            exponents,
            context: Arc::new(PolynomialContext::new(ring, variables)),
            _phantom: PhantomData,
        })
    }
}

impl<F: Ring, E: Exponent, O: MonomialOrder> MultivariatePolynomial<F, E, O> {
    /// Returns the coefficient ring.
    #[inline]
    pub fn ring(&self) -> &F {
        &self.context.ring
    }

    /// Returns the shared variable map.
    #[inline]
    pub fn variables(&self) -> &Arc<Vec<PolyVariable>> {
        &self.context.variables
    }

    /// Returns the coefficient ring and mutable coefficient buffer as disjoint borrows.
    #[inline]
    pub(crate) fn ring_and_coefficients_mut(&mut self) -> (&F, &mut Vec<F::Element>) {
        (&self.context.ring, &mut self.coefficients)
    }

    /// Replaces the variable map without changing the coefficient ring.
    #[inline]
    pub(crate) fn set_variables(&mut self, variables: Arc<Vec<PolyVariable>>) {
        if Arc::ptr_eq(&self.context.variables, &variables) {
            return;
        }
        let context = Arc::make_mut(&mut self.context);
        context.nvars = variables.len();
        context.variables = variables;
    }

    /// Constructs a zero polynomial. Instead of using this constructor,
    /// prefer to create new polynomials from existing ones, so that the
    /// variable map and field are inherited.
    #[inline]
    pub fn new(ring: &F, cap: Option<usize>, variables: Arc<Vec<PolyVariable>>) -> Self {
        Self {
            coefficients: Vec::with_capacity(cap.unwrap_or(0)),
            exponents: Vec::with_capacity(cap.unwrap_or(0) * variables.len()),
            context: Arc::new(PolynomialContext::new(ring.clone(), variables)),
            _phantom: PhantomData,
        }
    }

    /// Constructs an empty polynomial with capacity, sharing `context`.
    #[inline]
    fn from_context(cap: Option<usize>, context: Arc<PolynomialContext<F>>) -> Self {
        let nvars = context.nvars;
        Self {
            coefficients: Vec::with_capacity(cap.unwrap_or(0)),
            exponents: Vec::with_capacity(cap.unwrap_or(0) * nvars),
            context,
            _phantom: PhantomData,
        }
    }

    /// Constructs a polynomial from its raw term buffers and metadata.
    #[inline]
    pub(crate) fn from_parts(
        coefficients: Vec<F::Element>,
        exponents: Vec<E>,
        ring: F,
        variables: Arc<Vec<PolyVariable>>,
    ) -> Self {
        debug_assert_eq!(exponents.len(), coefficients.len() * variables.len());
        Self {
            coefficients,
            exponents,
            context: Arc::new(PolynomialContext::new(ring, variables)),
            _phantom: PhantomData,
        }
    }

    /// Constructs a zero polynomial. Instead of using this constructor,
    /// prefer to create new polynomials from existing ones, so that the
    /// variable map is inherited.
    #[inline]
    pub fn new_zero(ring: &F) -> Self {
        Self {
            coefficients: vec![],
            exponents: vec![],
            context: Arc::new(PolynomialContext::new(ring.clone(), Arc::new(vec![]))),
            _phantom: PhantomData,
        }
    }

    /// Constructs a polynomial that is one. Instead of using this constructor,
    /// prefer to create new polynomials from existing ones, so that the
    /// variable map is inherited.
    #[inline]
    pub fn new_one(ring: &F) -> Self {
        Self {
            coefficients: vec![ring.one()],
            exponents: vec![],
            context: Arc::new(PolynomialContext::new(ring.clone(), Arc::new(vec![]))),
            _phantom: PhantomData,
        }
    }

    /// Constructs a zero polynomial, inheriting the field and variable map from `self`.
    #[inline]
    pub fn zero(&self) -> Self {
        Self::from_context(None, self.context.clone())
    }

    /// Constructs a zero polynomial with the given number of variables and capacity,
    /// inheriting the field and variable map from `self`.
    #[inline]
    pub fn zero_with_capacity(&self, cap: usize) -> Self {
        Self::from_context(Some(cap), self.context.clone())
    }

    /// Constructs a zero polynomial with an equal field and variable map held in a new
    /// context (and a new variable-map allocation) that no other polynomial shares.
    ///
    /// Every clone or drop of a polynomial updates the atomic reference count of its context.
    /// When many threads work on polynomials that share one context, these updates move the
    /// same cache line between cores. A thread can create one such template and use
    /// [`Self::clone_with_context_of`] to work on shared, read-only polynomials without
    /// touching their context.
    pub fn zero_with_new_context(&self) -> Self {
        Self::from_context(
            None,
            Arc::new(PolynomialContext::new(
                self.ring().clone(),
                Arc::new(self.variables().as_ref().clone()),
            )),
        )
    }

    /// Clones `self` onto the context of `other`, whose field and variable map must be equal
    /// to those of `self`. Unlike [`Clone::clone`], this does not update the reference count
    /// of `self`'s context; see [`Self::zero_with_new_context`].
    ///
    /// # Panics
    ///
    /// Panics if the fields or the variable maps differ.
    pub fn clone_with_context_of(&self, other: &Self) -> Self {
        assert!(
            self.ring() == other.ring() && self.variables() == other.variables(),
            "clone_with_context_of: the field and the variable map must be equal"
        );
        Self {
            coefficients: self.coefficients.clone(),
            exponents: self.exponents.clone(),
            context: other.context.clone(),
            _phantom: PhantomData,
        }
    }

    /// Constructs a constant polynomial,
    /// inheriting the field and variable map from `self`.
    #[inline]
    pub fn constant(&self, coeff: F::Element) -> Self {
        if self.ring().is_zero(&coeff) {
            return self.zero();
        }

        Self {
            coefficients: vec![coeff],
            exponents: vec![E::zero(); self.nvars()],
            context: self.context.clone(),
            _phantom: PhantomData,
        }
    }

    /// Constructs a polynomial that is one, inheriting the field and variable map from `self`.
    #[inline]
    pub fn one(&self) -> Self {
        Self {
            coefficients: vec![self.ring().one()],
            exponents: vec![E::zero(); self.nvars()],
            context: self.context.clone(),
            _phantom: PhantomData,
        }
    }

    /// Constructs a polynomial with a single term.
    #[inline]
    pub fn monomial(&self, coeff: F::Element, exponents: Vec<E>) -> Self {
        debug_assert!(self.nvars() == exponents.len());

        if self.ring().is_zero(&coeff) {
            return self.zero();
        }

        Self {
            coefficients: vec![coeff],
            exponents,
            context: self.context.clone(),
            _phantom: PhantomData,
        }
    }

    /// Constructs a polynomial with a single term that is a variable.
    #[inline]
    pub fn variable(&self, var: &PolyVariable) -> Result<Self, String> {
        if let Some(pos) = self.variables().iter().position(|v| v == var) {
            let mut exp = vec![E::zero(); self.nvars()];
            exp[pos] = E::one();
            Ok(self.monomial(self.ring().one(), exp))
        } else {
            Err(format!("Variable {} not found", var))
        }
    }

    /// Get the ith monomial
    pub fn to_monomial_view(&self, i: usize) -> MonomialView<'_, F, E> {
        assert!(i < self.nterms());

        MonomialView {
            coefficient: &self.coefficients[i],
            exponents: self.exponents(i),
        }
    }

    #[inline]
    /// Reserve space for at least `cap` additional terms without changing the polynomial.
    pub fn reserve(&mut self, cap: usize) -> &mut Self {
        self.coefficients.reserve(cap);
        self.exponents.reserve(cap * self.nvars());
        self
    }

    /// Shrinks the coefficient and exponent buffers to fit their current lengths.
    ///
    /// This is intended for polynomials that will be stored for a while. Calling it
    /// repeatedly on intermediate values can cause avoidable reallocations.
    #[inline]
    pub fn compact(&mut self) -> &mut Self {
        self.coefficients.shrink_to_fit();
        self.exponents.shrink_to_fit();
        self
    }

    #[inline]
    /// Return whether this is the zero polynomial.
    pub fn is_zero(&self) -> bool {
        self.nterms() == 0
    }

    #[inline]
    /// Return whether this is the constant polynomial one.
    pub fn is_one(&self) -> bool {
        self.nterms() == 1
            && self.ring().is_one(&self.coefficients[0])
            && self.exponents.iter().all(|x| x.is_zero())
    }

    /// Returns the number of terms in the polynomial.
    #[inline]
    pub fn nterms(&self) -> usize {
        self.coefficients.len()
    }

    /// Returns the number of variables in the polynomial.
    #[inline]
    pub fn nvars(&self) -> usize {
        self.context.nvars
    }

    /// Returns true if the polynomial is constant.
    #[inline]
    pub fn is_constant(&self) -> bool {
        if self.is_zero() {
            return true;
        }
        if self.nterms() >= 2 {
            return false;
        }
        debug_assert!(!self.ring().is_zero(self.coefficients.first().unwrap()));
        self.exponents.iter().all(|e| e.is_zero())
    }

    /// Get the constant term of the polynomial.
    #[inline]
    pub fn get_constant(&self) -> F::Element {
        if self.is_zero() || !self.exponents(0).iter().all(|e| e.is_zero()) {
            return self.ring().zero();
        }

        self.coefficients[0].clone()
    }

    /// Returns the `index`th monomial, starting from the back.
    #[inline]
    pub fn coefficient_back(&self, index: usize) -> &F::Element {
        &self.coefficients[self.nterms() - index - 1]
    }

    /// Returns the slice for the exponents of the specified monomial.
    #[inline]
    pub fn exponents(&self, index: usize) -> &[E] {
        //&self.exponents[index * self.nvars()..(index + 1) * self.nvars()]
        unsafe {
            self.exponents
                .get_unchecked(index * self.nvars()..(index + 1) * self.nvars())
        }
    }

    /// Returns the slice for the exponents of the specified monomial
    /// starting from the back.
    #[inline]
    pub fn exponents_back(&self, index: usize) -> &[E] {
        let index = self.nterms() - index - 1;
        &self.exponents[index * self.nvars()..(index + 1) * self.nvars()]
    }

    #[inline(always)]
    /// Borrow the exponent vector of the leading monomial.
    ///
    /// # Panics
    ///
    /// Panics if the polynomial is zero.
    pub fn last_exponents(&self) -> &[E] {
        //assert!(self.nterms() > 0);
        &self.exponents[(self.nterms() - 1) * self.nvars()..self.nterms() * self.nvars()]
    }

    /// Returns the mutable slice for the exponents of the specified monomial.
    #[inline]
    pub fn exponents_mut(&mut self, index: usize) -> &mut [E] {
        let nvars = self.nvars();
        &mut self.exponents[index * nvars..(index + 1) * nvars]
    }

    /// Returns an iterator over the exponents of every monomial.
    #[inline]
    pub fn exponents_iter(&self) -> std::slice::Chunks<'_, E> {
        self.exponents.chunks(self.nvars())
    }

    /// Returns an iterator over the mutable exponents of every monomial.
    #[inline]
    pub fn exponents_iter_mut(&mut self) -> std::slice::ChunksMut<'_, E> {
        let nvars = self.nvars();
        self.exponents.chunks_mut(nvars)
    }

    /// Reset the polynomial to 0.
    #[inline]
    pub fn clear(&mut self) {
        self.coefficients.clear();
        self.exponents.clear();
    }

    /// Get a copy of the variable list.
    pub fn get_vars(&self) -> Arc<Vec<PolyVariable>> {
        self.variables().clone()
    }

    /// Get a reference to the variables list.
    pub fn get_vars_ref(&self) -> &[PolyVariable] {
        self.variables().as_ref()
    }

    /// Rename a variable.
    pub fn rename_variable(&mut self, old: &PolyVariable, new: &PolyVariable) {
        if let Some(pos) = self.variables().iter().position(|v| v == old) {
            let mut new_vars = self.variables().as_ref().clone();
            new_vars[pos] = new.clone();
            self.set_variables(Arc::new(new_vars));
        }
    }

    /// Unify the variable maps of two polynomials, i.e.
    /// rewrite a polynomial in `x` and one in `y` to a
    /// two polynomial in `x` and `y`. Afterwards, both polynomials
    /// share the same variable map.
    ///
    /// The resulting variable map only depends on the two input maps and
    /// not on the order of the arguments:
    /// - if the maps are equal, nothing changes;
    /// - if the variables of one polynomial are a strict superset of the
    ///   variables of the other, the variable map of the former is used;
    /// - otherwise, the longest common prefix of both maps is kept and the
    ///   remaining variables are appended, sorted by [`PolyVariable`]'s ordering.
    ///
    /// Repeated unification of any number of polynomials therefore always
    /// stabilizes.
    ///
    /// As a consequence, the variable indices of both `self` and `other` may change.
    /// Look up variable indices after unification. To impose a specific
    /// variable order, create all polynomials with the same (full) variable map.
    #[inline(always)]
    pub fn unify_variables(&mut self, other: &mut Self) {
        if self.variables() == other.variables() {
            // Reduce the number of equal context copies as well as variable copies.
            if self.ring() == other.ring() && !Arc::ptr_eq(&self.context, &other.context) {
                if Arc::as_ptr(&self.context) < Arc::as_ptr(&other.context) {
                    other.context = self.context.clone();
                } else {
                    self.context = other.context.clone();
                }
            }
            return;
        }

        self.unify_variables_impl(other)
    }

    fn unify_variables_impl(&mut self, other: &mut Self) {
        if let Some(positions) = other.variable_positions(self.get_vars_ref()) {
            if other.nvars() < self.nvars() {
                other.embed_in_variables(self.variables().clone(), &positions);
                return;
            }
        } else if let Some(positions) = self.variable_positions(other.get_vars_ref()) {
            self.embed_in_variables(other.variables().clone(), &positions);
            return;
        }

        // the maps have to be merged or have the same variables in a different order
        let vars = Self::merge_variable_maps(&[self.get_vars_ref(), other.get_vars_ref()]);
        for p in [self, other] {
            let positions = p.variable_positions(&vars).unwrap();
            p.embed_in_variables(vars.clone(), &positions);
        }
    }

    /// Merge variable maps, none of which has a variable set that is a strict superset
    /// of another one. The longest common prefix of the maps is kept, followed by
    /// the remaining variables sorted by [`PolyVariable`]'s ordering. The result
    /// does not depend on the order of `maps`.
    fn merge_variable_maps(maps: &[&[PolyVariable]]) -> Arc<Vec<PolyVariable>> {
        let prefix_len = (0..)
            .take_while(|&i| {
                maps[0]
                    .get(i)
                    .is_some_and(|v| maps.iter().all(|m| m.get(i) == Some(v)))
            })
            .count();

        let mut rest = maps
            .iter()
            .flat_map(|m| &m[prefix_len..])
            .cloned()
            .collect::<Vec<_>>();
        rest.sort_unstable();
        rest.dedup();

        let mut vars = maps[0][..prefix_len].to_vec();
        vars.extend(rest);
        Arc::new(vars)
    }

    /// Get the positions of the variables of `self` in `vars` if all variables
    /// of `self` occur in `vars`.
    fn variable_positions(&self, vars: &[PolyVariable]) -> Option<Vec<usize>> {
        self.get_vars_ref()
            .iter()
            .map(|v| vars.iter().position(|x| x == v))
            .collect()
    }

    /// Rewrite `self` in the variables `vars`, where variable `i` of `self` is
    /// at position `positions[i]` in `vars`.
    fn embed_in_variables(&mut self, vars: Arc<Vec<PolyVariable>>, positions: &[usize]) {
        let identity = positions.iter().enumerate().all(|(i, p)| i == *p);
        if !identity || vars.len() != self.nvars() {
            self.exponents = self.remap_exponents(positions, vars.len());
        }
        self.set_variables(vars);

        // the term order may change if the variables are permuted
        if self.nterms() > 1 && !positions.is_sorted() {
            self.sort_terms(false);
        }
    }

    /// Create an exponent list with `nvars` variables per term, where
    /// variable `i` of `self` is moved to position `positions[i]`.
    fn remap_exponents(&self, positions: &[usize], nvars: usize) -> Vec<E> {
        debug_assert_eq!(positions.len(), self.nvars());
        let mut newexp = vec![E::zero(); nvars * self.nterms()];
        if self.nvars() > 0 {
            for (d, t) in newexp.chunks_mut(nvars).zip(self.exponents_iter()) {
                for (p, e) in positions.iter().zip(t) {
                    d[*p] = *e;
                }
            }
        }
        newexp
    }

    /// Sort the terms of a polynomial whose exponents and coefficients are valid,
    /// except that the terms may be out of order. If `merge` is `true`, equal monomials
    /// are added and zero coefficients are removed afterwards.
    fn sort_terms(&mut self, merge: bool) {
        let nvars = self.nvars();
        let nterms = self.coefficients.len();
        assert_eq!(self.exponents.len(), nterms * nvars);

        let exp = |i: usize| &self.exponents[i * nvars..(i + 1) * nvars];
        if (1..nterms).all(|i| O::cmp(exp(i - 1), exp(i)).is_le()) {
            if merge {
                self.merge_sorted_terms();
            }
            return;
        }

        if nterms <= 16 {
            // insertion sort in place, which avoids the allocations below for small inputs
            for i in 1..nterms {
                let mut j = i;
                while j > 0
                    && O::cmp(
                        &self.exponents[(j - 1) * nvars..j * nvars],
                        &self.exponents[j * nvars..(j + 1) * nvars],
                    )
                    .is_gt()
                {
                    self.coefficients.swap(j - 1, j);
                    let (left, right) = self.exponents.split_at_mut(j * nvars);
                    left[(j - 1) * nvars..].swap_with_slice(&mut right[..nvars]);
                    j -= 1;
                }
            }

            if merge {
                self.merge_sorted_terms();
            }
            return;
        }

        let mut perm = (0..nterms).collect::<Vec<_>>();
        perm.sort_unstable_by(|&i, &j| O::cmp(exp(i), exp(j)));

        // Move the coefficients out in sorted order and merge equal monomials in the same pass.
        let ring = &self.context.ring;
        let mut coefficients = std::mem::take(&mut self.coefficients);
        let mut new_coefficients: Vec<F::Element> = Vec::with_capacity(nterms);
        let mut new_exponents = Vec::with_capacity(self.exponents.len());
        // SAFETY: `perm` is a permutation of `0..nterms`, so every coefficient is
        // moved out exactly once. The length of `coefficients` is set to zero first,
        // so that its elements are never dropped twice, even if a ring operation panics.
        unsafe {
            coefficients.set_len(0);
            let src = coefficients.as_ptr();
            for &i in &perm {
                let c = std::ptr::read(src.add(i));
                let e = exp(i);

                if merge {
                    if let Some(last) = new_coefficients.last_mut()
                        && new_exponents[new_exponents.len() - nvars..] == *e
                    {
                        ring.add_assign(last, &c);
                        if ring.is_zero(last) {
                            new_coefficients.pop();
                            new_exponents.truncate(new_exponents.len() - nvars);
                        }
                        continue;
                    }

                    if ring.is_zero(&c) {
                        continue;
                    }
                }

                new_coefficients.push(c);
                new_exponents.extend_from_slice(e);
            }
        }

        self.coefficients = new_coefficients;
        self.exponents = new_exponents;

        debug_assert!(
            (1..self.nterms()).all(|i| O::cmp(self.exponents(i - 1), self.exponents(i)).is_lt())
        );
    }

    /// Add equal adjacent monomials and remove zero coefficients in-place.
    fn merge_sorted_terms(&mut self) {
        let nvars = self.nvars();
        let nterms = self.coefficients.len();
        let ring = &self.context.ring;
        let coefficients = &mut self.coefficients;
        let exponents = &mut self.exponents;

        let mut w = 0;
        for r in 0..nterms {
            if w > 0
                && exponents[(w - 1) * nvars..w * nvars] == exponents[r * nvars..(r + 1) * nvars]
            {
                let (head, tail) = coefficients.split_at_mut(r);
                ring.add_assign(&mut head[w - 1], &tail[0]);
                continue;
            }

            if w > 0 && ring.is_zero(&coefficients[w - 1]) {
                w -= 1;
            }

            if w != r {
                coefficients.swap(w, r);
                exponents.copy_within(r * nvars..(r + 1) * nvars, w * nvars);
            }
            w += 1;
        }

        if w > 0 && ring.is_zero(&coefficients[w - 1]) {
            w -= 1;
        }

        coefficients.truncate(w);
        exponents.truncate(w * nvars);
    }

    /// Unify the variable maps of all polynomials in the slice, such that
    /// they all share the same variable map.
    ///
    /// The resulting variable map does not depend on the order of the polynomials.
    /// Consider the maps whose variables are not a strict subset of the variables of another map.
    /// If there is only one such map, it is used. Otherwise, their longest common prefix is kept
    /// and the remaining variables are appended, sorted by [`PolyVariable`]'s ordering.
    ///
    /// For two polynomials, this yields the same map as [`Self::unify_variables`].
    pub fn unify_variables_list(polys: &mut [Self]) {
        let Some(vars) = Self::unified_variable_map(polys.iter().map(|p| p.variables())) else {
            return;
        };

        for p in &mut *polys {
            p.embed_in_variable_map(&vars);
        }

        // share the contexts
        let (first, rest) = polys.split_first_mut().unwrap();
        for p in rest {
            first.unify_variables(p);
        }
    }

    /// Unify the variable maps of all referenced polynomials, in the same way as
    /// [`Self::unify_variables_list`].
    pub(crate) fn unify_variables_mut(polys: &mut [&mut Self]) {
        let Some(vars) = Self::unified_variable_map(polys.iter().map(|p| p.variables())) else {
            return;
        };

        for p in polys {
            p.embed_in_variable_map(&vars);
        }
    }

    /// Sort the variable map by [`PolyVariable`]'s ordering.
    pub(crate) fn sort_variables(&mut self) {
        if let Some(vars) = Self::sorted_variable_map(self.variables()) {
            self.embed_in_variable_map(&vars);
        }
    }

    /// Get the sorted variable map if `vars` is not sorted.
    pub(crate) fn sorted_variable_map(
        vars: &Arc<Vec<PolyVariable>>,
    ) -> Option<Arc<Vec<PolyVariable>>> {
        if vars.is_sorted() {
            None
        } else {
            let mut vars = vars.as_ref().clone();
            vars.sort_unstable();
            Some(Arc::new(vars))
        }
    }

    /// Get the variable map that [`Self::unify_variables_list`] yields for polynomials
    /// with the variable maps `maps`. Returns `None` if `maps` is empty.
    pub(crate) fn unified_variable_map<'a>(
        maps: impl IntoIterator<Item = &'a Arc<Vec<PolyVariable>>>,
    ) -> Option<Arc<Vec<PolyVariable>>> {
        let mut maps = maps.into_iter();
        let mut distinct = vec![maps.next()?];
        for m in maps {
            if !distinct.contains(&m) {
                distinct.push(m);
            }
        }

        if distinct.len() == 1 {
            return Some(distinct[0].clone());
        }

        let is_strict_subset = |a: &[PolyVariable], b: &[PolyVariable]| {
            a.len() < b.len() && a.iter().all(|v| b.contains(v))
        };
        let maximal = distinct
            .iter()
            .filter(|a| !distinct.iter().any(|b| is_strict_subset(a, b)))
            .collect::<Vec<_>>();

        if maximal.len() == 1 {
            Some((*maximal[0]).clone())
        } else {
            let maximal = maximal.iter().map(|m| m.as_slice()).collect::<Vec<_>>();
            Some(Self::merge_variable_maps(&maximal))
        }
    }

    /// Rewrite `self` in the variable map `vars`, which must contain all variables of `self`.
    pub(crate) fn embed_in_variable_map(&mut self, vars: &Arc<Vec<PolyVariable>>) {
        if self.variables() != vars {
            let positions = self
                .variable_positions(vars)
                .expect("The variable map does not contain all variables");
            self.embed_in_variables(vars.clone(), &positions);
        } else {
            self.set_variables(vars.clone());
        }
    }

    /// Unify the variable maps of all polynomials in the slice, such that they
    /// all share a variable map that starts with `prefix`. Variables that do not occur
    /// in `prefix` are appended, sorted by [`PolyVariable`]'s ordering.
    ///
    /// Use this function instead of [`Self::unify_variables_list`] when the variable
    /// order matters, for example because it determines the monomial order.
    pub fn unify_variables_list_with_prefix(polys: &mut [Self], prefix: &Arc<Vec<PolyVariable>>) {
        let mut extra = vec![];
        for p in &*polys {
            for v in p.get_vars_ref() {
                if !prefix.contains(v) && !extra.contains(v) {
                    extra.push(v.clone());
                }
            }
        }

        let vars = if extra.is_empty() {
            prefix.clone()
        } else {
            extra.sort_unstable();
            let mut vars = prefix.as_ref().clone();
            vars.extend(extra);
            Arc::new(vars)
        };

        for p in &mut *polys {
            p.embed_in_variable_map(&vars);
        }

        // share the contexts
        if let Some((first, rest)) = polys.split_first_mut() {
            for p in rest {
                first.unify_variables(p);
            }
        }
    }

    /// Reverse the coefficients: `1+2x+3x^3` becomes `3+2x^2+x^3`.
    pub fn reverse(&mut self) {
        self.coefficients.reverse();
        let nterms = self.nterms();
        let nvars = self.nvars();
        let degs = (0..nvars).map(|i| self.degree(i)).collect::<Vec<_>>();

        for e in self.exponents.chunks_mut(nvars) {
            for (ee, d) in e.iter_mut().zip(&degs) {
                *ee = *d - *ee;
            }
        }

        let midu = if nterms.is_multiple_of(2) {
            self.nvars() * (nterms / 2)
        } else {
            self.nvars() * (nterms / 2 + 1)
        };

        let (l, r) = self.exponents.split_at_mut(midu);

        let rend = r.len();
        for i in 0..nterms / 2 {
            l[i * nvars..(i + 1) * nvars]
                .swap_with_slice(&mut r[rend - (i + 1) * nvars..rend - i * nvars]);
        }
    }

    /// Reverse the monomial ordering in-place.
    fn reverse_monomials(&mut self) {
        let nterms = self.nterms();
        let nvars = self.nvars();
        if nterms < 2 {
            return;
        }

        self.coefficients.reverse();

        let midu = if nterms.is_multiple_of(2) {
            self.nvars() * (nterms / 2)
        } else {
            self.nvars() * (nterms / 2 + 1)
        };

        let (l, r) = self.exponents.split_at_mut(midu);

        let rend = r.len();
        for i in 0..nterms / 2 {
            l[i * nvars..(i + 1) * nvars]
                .swap_with_slice(&mut r[rend - (i + 1) * nvars..rend - i * nvars]);
        }
    }

    /// Add a variable to the polynomial if it is not already present.
    pub fn add_variable(&mut self, var: &PolyVariable) {
        if self.variables().iter().any(|v| v == var) {
            return;
        }

        let l = self.variables().len();

        let mut new_exp = vec![E::zero(); (l + 1) * self.nterms()];

        if l > 0 {
            for (en, e) in new_exp.chunks_mut(l + 1).zip(self.exponents.chunks(l)) {
                en[..l].copy_from_slice(e);
            }
        }

        let mut new_vars = self.variables().as_ref().clone();
        new_vars.push(var.clone());
        self.set_variables(Arc::new(new_vars));
        self.exponents = new_exp;
    }

    /// Add several variables to the polynomial if they are not already present.
    pub fn add_variables(&mut self, vars: &[PolyVariable]) {
        // collect only genuinely new variables
        let new_vars: Vec<_> = vars
            .iter()
            .filter(|var| !self.variables().iter().any(|v| v == *var))
            .cloned()
            .collect();

        if new_vars.is_empty() {
            return;
        }

        let l_old = self.variables().len();
        let n_new = new_vars.len();
        let l_new = l_old + n_new;

        let mut new_exp = vec![E::zero(); l_new * self.nterms()];

        if l_old > 0 {
            for (en, e) in new_exp.chunks_mut(l_new).zip(self.exponents.chunks(l_old)) {
                en[..l_old].copy_from_slice(e);
            }
        }

        let mut variables = self.variables().as_ref().clone();
        variables.extend(new_vars);

        self.set_variables(Arc::new(variables));
        self.exponents = new_exp;
    }

    /// Check if the polynomial is sorted and has only non-zero coefficients
    pub fn check_consistency(&self) {
        assert_eq!(self.coefficients.len(), self.nterms());
        assert_eq!(self.exponents.len(), self.nterms() * self.nvars());

        for c in &self.coefficients {
            if self.ring().is_zero(c) {
                panic!("Inconsistent polynomial (0 coefficient): {self}");
            }
        }

        for t in 1..self.nterms() {
            match O::cmp(self.exponents(t), self.exponents(t - 1)) {
                Ordering::Equal => panic!("Inconsistent polynomial (equal monomials): {self}"),
                Ordering::Less => {
                    panic!("Inconsistent polynomial (wrong monomial ordering): {self}")
                }
                Ordering::Greater => {}
            }
        }
    }

    /// Append a monomial to the back. It merges with the last monomial if the
    /// exponents are equal.
    #[inline]
    pub fn append_monomial_back(&mut self, coefficient: F::Element, exponents: &[E]) {
        if self.ring().is_zero(&coefficient) {
            return;
        }

        self.append_monomial_back_nonzero(coefficient, exponents);
    }

    /// Append a coefficient copied from a valid polynomial or already tested for zero.
    /// A merge can still cancel, so its result must be checked.
    #[inline]
    fn append_monomial_back_nonzero(&mut self, coefficient: F::Element, exponents: &[E]) {
        let nterms = self.nterms();
        if nterms > 0 && exponents == self.last_exponents() {
            self.context
                .ring
                .add_assign(&mut self.coefficients[nterms - 1], &coefficient);

            if self.context.ring.is_zero(&self.coefficients[nterms - 1]) {
                self.coefficients.pop();
                self.exponents.truncate((nterms - 1) * self.nvars());
            }
        } else {
            self.coefficients.push(coefficient);
            self.exponents.extend_from_slice(exponents);
        }
    }

    /// Appends a monomial to the polynomial.
    pub fn append_monomial(&mut self, coefficient: F::Element, exponents: &[E]) {
        if self.ring().is_zero(&coefficient) {
            return;
        }
        self.append_monomial_nonzero(coefficient, exponents);
    }

    /// Insert a coefficient copied from a valid polynomial or already tested for zero.
    /// The existing-coefficient invariant avoids retesting unchanged expressions;
    /// sums formed while merging monomials still require a zero check.
    fn append_monomial_nonzero(&mut self, coefficient: F::Element, exponents: &[E]) {
        if self.nvars() != exponents.len() {
            panic!(
                "nvars mismatched: got {}, expected {}",
                exponents.len(),
                self.nvars()
            );
        }

        // should we append to the back?
        if self.nterms() == 0 || O::cmp(self.last_exponents(), exponents).is_lt() {
            self.coefficients.push(coefficient);
            self.exponents.extend_from_slice(exponents);
            return;
        }

        if O::cmp(self.exponents(0), exponents).is_gt() {
            self.coefficients.insert(0, coefficient);
            self.exponents.splice(0..0, exponents.iter().cloned());
            return;
        }

        // Binary search to find the insert-point.
        let mut l = 0;
        let mut r = self.nterms();

        while l <= r {
            let m = (l + r) / 2;
            let c = O::cmp(exponents, self.exponents(m)); // note the reversal

            match c {
                Ordering::Equal => {
                    // Add the two coefficients.
                    self.context
                        .ring
                        .add_assign(&mut self.coefficients[m], &coefficient);
                    if self.context.ring.is_zero(&self.coefficients[m]) {
                        // The coefficient becomes zero. Remove this monomial.
                        self.coefficients.remove(m);
                        let i = m * self.nvars();
                        self.exponents.splice(i..i + self.nvars(), Vec::new());
                    }
                    return;
                }
                Ordering::Greater => {
                    l = m + 1;

                    if l == self.nterms() {
                        self.coefficients.push(coefficient);
                        self.exponents.extend_from_slice(exponents);
                        return;
                    }
                }
                Ordering::Less => {
                    if m == 0 {
                        self.coefficients.insert(0, coefficient);
                        self.exponents.splice(0..0, exponents.iter().cloned());
                        return;
                    }

                    r = m - 1;
                }
            }
        }

        self.coefficients.insert(l, coefficient);
        let i = l * self.nvars();
        self.exponents.splice(i..i, exponents.iter().cloned());
    }
}

impl<F: Ring, E: Exponent, O: MonomialOrder> SelfRing for MultivariatePolynomial<F, E, O> {
    #[inline]
    fn is_zero(&self) -> bool {
        self.is_zero()
    }

    #[inline]
    fn is_one(&self) -> bool {
        self.is_one()
    }

    fn format<W: std::fmt::Write>(
        &self,
        opts: &PrintOptions,
        mut state: PrintState,
        f: &mut W,
    ) -> Result<bool, std::fmt::Error> {
        if opts.mode.is_mathml() {
            return crate::printer::mathml::polynomial(self, opts, state, f);
        }

        let print_ring = opts.print_ring && !self.ring().has_independent_elements();

        if self.is_constant() {
            if self.is_zero() {
                if state.in_sum {
                    f.write_str("+")?;
                }
                f.write_char('0')?;
                return Ok(false);
            } else if !print_ring || state.level > 0 {
                return self.ring().format(&self.coefficients[0], opts, state, f);
            }
        }

        let add_paren = (self.nterms() > 1 || print_ring) && state.in_product
            || ((state.in_exp || state.in_exp_base)
                && (self.nterms() > 1
                    || print_ring
                    || self.exponents(0).iter().filter(|e| **e > E::zero()).count() > 1
                    || !self.ring().is_one(&self.coefficients[0])));

        if add_paren {
            if state.in_sum {
                f.write_str("+")?;
                state.in_sum = false;
            }

            state.in_product = false;
            state.in_exp = false;
            state.in_exp_base = false;
            f.write_str("(")?;
        }
        let in_product = state.in_product;

        // Cache both forms: only variables raised to a further power need
        // the grouping required for a power base.
        let var_map: Vec<(String, String)> = self
            .variables()
            .as_ref()
            .iter()
            .map(|v| {
                (
                    v.format_string(
                        opts,
                        PrintState {
                            in_exp: false,
                            in_exp_base: false,
                            ..state
                        },
                    ),
                    v.format_string(
                        opts,
                        PrintState {
                            in_exp: false,
                            in_exp_base: true,
                            ..state
                        },
                    ),
                )
            })
            .collect();

        state.level += 1;
        for monomial in self {
            let has_var = monomial.exponents.iter().any(|e| !e.is_zero());
            state.in_product = in_product || has_var;
            state.suppress_one = has_var; // any products before should not be considered
            state.in_exp |= print_ring; // make sure to add parentheses

            let mut suppressed_one = self.ring().format(monomial.coefficient, opts, state, f)?;

            for (var_id, e) in var_map.iter().zip(monomial.exponents) {
                if e.is_zero() {
                    continue;
                }
                if suppressed_one {
                    suppressed_one = false;
                } else if !opts.mode.is_latex() {
                    f.write_char(opts.multiplication_operator)?;
                }

                let powered = e.to_i32() != 1;
                f.write_str(if powered { &var_id.1 } else { &var_id.0 })?;

                if powered {
                    if opts.mode.is_latex() {
                        write!(f, "^{{{e}}}")?;
                    } else if opts.double_star_for_exponentiation {
                        write!(f, "**{e}")?;
                    } else if opts.mode.is_symbolica() && opts.num_exp_as_superscript {
                        state.superscript = true;
                        AtomPrinter::format_digits(e.to_string(), opts, &state, f)?;
                        state.superscript = false;
                    } else {
                        write!(f, "^{e}")?;
                    }
                }
            }

            state.in_sum = true;
        }
        state.level -= 1;

        if self.is_zero() {
            f.write_char('0')?;
        }

        if print_ring && state.level == 0 {
            self.ring().format_ring(opts, state, f)?;
        }

        if add_paren {
            f.write_str(")")?;
        }

        Ok(false)
    }
}

impl<F: Ring + std::fmt::Debug, E: Exponent + std::fmt::Debug, O: MonomialOrder> std::fmt::Debug
    for MultivariatePolynomial<F, E, O>
{
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        if self.is_zero() {
            return write!(f, "[]");
        }
        let mut first = true;
        write!(f, "[ ")?;
        for monomial in self {
            if first {
                first = false;
            } else {
                write!(f, ", ")?;
            }
            write!(
                f,
                "{{ {:?}, {:?} }}",
                monomial.coefficient, monomial.exponents
            )?;
        }
        write!(f, " ]")
    }
}

impl<F: Ring + Display, E: Exponent, O: MonomialOrder> Display for MultivariatePolynomial<F, E, O> {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        self.format(&PrintOptions::from_fmt(f), PrintState::from_fmt(f), f)
            .map(|_| ())
    }
}

impl<F: Ring, E: Exponent, O: MonomialOrder> PartialEq for MultivariatePolynomial<F, E, O> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        if self.variables() != other.variables() {
            if self.is_constant() != other.is_constant() {
                return false;
            }

            if self.is_zero() != other.is_zero() {
                return false;
            }

            if self.is_zero() {
                return true;
            }

            if self.is_constant() {
                return self.coefficients[0] == other.coefficients[0];
            }

            return false;
        }
        if self.nterms() != other.nterms() {
            return false;
        }
        self.exponents.eq(&other.exponents) && self.coefficients.eq(&other.coefficients)
    }
}

impl<F: Ring, E: Exponent, O: MonomialOrder> std::hash::Hash for MultivariatePolynomial<F, E, O> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.coefficients.hash(state);
        self.exponents.hash(state);

        if !self.is_constant() {
            self.variables().hash(state);
        }
    }
}

impl<F: Ring, E: Exponent, O: MonomialOrder> Eq for MultivariatePolynomial<F, E, O> {}

impl<R: Ring, E: Exponent, O: MonomialOrder> InternalOrdering for MultivariatePolynomial<R, E, O> {
    /// An ordering of polynomials that has no intuitive meaning.
    fn internal_cmp(&self, other: &Self) -> Ordering {
        // TODO: what about different variables?
        Ord::cmp(&self.exponents, &other.exponents)
            .then_with(|| self.coefficients.internal_cmp(&other.coefficients))
    }
}

impl<F: Ring, E: Exponent, O: MonomialOrder> Add for MultivariatePolynomial<F, E, O> {
    type Output = Self;

    fn add(mut self, mut other: Self) -> Self::Output {
        assert_eq!(self.ring(), other.ring());

        self.unify_variables(&mut other);

        if self.is_zero() {
            return other;
        }
        if other.is_zero() {
            return self;
        }

        // Merge the two polynomials, which are assumed to be already sorted.
        let nvars = self.nvars();
        let (n, m) = (self.nterms(), other.nterms());
        let mut new_coefficients = Vec::with_capacity(n + m);
        let mut new_exponents: Vec<E> = Vec::with_capacity(nvars * (n + m));
        // Write the exponents into uninitialized memory, which avoids the capacity check
        // of `extend_from_slice` for every term.
        let out = new_exponents.spare_capacity_mut().as_mut_ptr() as *mut E;
        let mut len = 0;
        let mut push_exponents = |e: &[E]| {
            debug_assert!(len + e.len() <= nvars * (n + m));
            // SAFETY: at most `n + m` slices of length `nvars` are written in total,
            // as all slices are taken from the first `n * nvars` and `m * nvars`
            // exponents of `self` and `other`.
            unsafe { std::ptr::copy_nonoverlapping(e.as_ptr(), out.add(len), e.len()) };
            len += e.len();
        };
        // Write the coefficients into uninitialized memory as well, since pushing
        // reloads and stores the length around every (non-inlined) ring operation.
        // If a ring operation panics, the written coefficients are leaked.
        let coefficients_out: *mut F::Element = new_coefficients.as_mut_ptr();
        let mut coefficients_len = 0;
        let mut push_coefficient = |c: F::Element| {
            debug_assert!(coefficients_len < n + m);
            // SAFETY: at most `n + m` coefficients are written in total.
            unsafe { std::ptr::write(coefficients_out.add(coefficients_len), c) };
            coefficients_len += 1;
        };

        let mut coeffs_self = mem::take(&mut self.coefficients).into_iter();
        let mut coeffs_other = mem::take(&mut other.coefficients).into_iter();
        let ring = &self.context.ring;

        let mut i = 0;
        let mut j = 0;
        while i < n && j < m {
            let e1 = &self.exponents[i * nvars..(i + 1) * nvars];
            let e2 = &other.exponents[j * nvars..(j + 1) * nvars];
            match O::cmp(e1, e2) {
                Ordering::Less => {
                    push_coefficient(coeffs_self.next().unwrap());
                    push_exponents(e1);
                    i += 1;
                }
                Ordering::Greater => {
                    push_coefficient(coeffs_other.next().unwrap());
                    push_exponents(e2);
                    j += 1;
                }
                Ordering::Equal => {
                    let mut c = coeffs_self.next().unwrap();
                    ring.add_assign(&mut c, &coeffs_other.next().unwrap());
                    if !ring.is_zero(&c) {
                        push_coefficient(c);
                        push_exponents(e1);
                    }
                    i += 1;
                    j += 1;
                }
            }
        }

        // SAFETY: the first `coefficients_len` coefficients are initialized.
        unsafe { new_coefficients.set_len(coefficients_len) };

        // at most one of the polynomials has terms left
        new_coefficients.extend(coeffs_self);
        push_exponents(&self.exponents[i * nvars..n * nvars]);
        new_coefficients.extend(coeffs_other);
        push_exponents(&other.exponents[j * nvars..m * nvars]);

        // SAFETY: the first `len` exponents are initialized and `E` is `Copy`.
        unsafe { new_exponents.set_len(len) };
        Self {
            coefficients: new_coefficients,
            exponents: new_exponents,
            context: self.context,
            _phantom: PhantomData,
        }
    }
}

impl<F: Ring, E: Exponent, O: MonomialOrder> Add<&MultivariatePolynomial<F, E, O>>
    for &MultivariatePolynomial<F, E, O>
{
    type Output = MultivariatePolynomial<F, E, O>;

    fn add(self, other: &MultivariatePolynomial<F, E, O>) -> Self::Output {
        assert_eq!(self.ring(), other.ring());

        if self.is_zero() {
            return other.clone();
        }
        if other.is_zero() {
            return self.clone();
        }

        if self.variables() != other.variables() {
            let mut c1 = self.clone();
            let mut c2 = other.clone();
            c1.unify_variables(&mut c2);
            return c1 + c2;
        }

        // Merge the two polynomials, which are assumed to be already sorted.
        let nvars = self.nvars();
        let (n, m) = (self.nterms(), other.nterms());
        let mut new_coefficients = Vec::with_capacity(n + m);
        let mut new_exponents: Vec<E> = Vec::with_capacity(nvars * (n + m));
        // Write the exponents into uninitialized memory, which avoids the capacity check
        // of `extend_from_slice` for every term.
        let out = new_exponents.spare_capacity_mut().as_mut_ptr() as *mut E;
        let mut len = 0;
        let mut push_exponents = |e: &[E]| {
            debug_assert!(len + e.len() <= nvars * (n + m));
            // SAFETY: at most `n + m` slices of length `nvars` are written in total,
            // as all slices are taken from the first `n * nvars` and `m * nvars`
            // exponents of `self` and `other`.
            unsafe { std::ptr::copy_nonoverlapping(e.as_ptr(), out.add(len), e.len()) };
            len += e.len();
        };
        // Write the coefficients into uninitialized memory as well, since pushing
        // reloads and stores the length around every (non-inlined) ring operation.
        // If a ring operation panics, the written coefficients are leaked.
        let coefficients_out: *mut F::Element = new_coefficients.as_mut_ptr();
        let mut coefficients_len = 0;
        let mut push_coefficient = |c: F::Element| {
            debug_assert!(coefficients_len < n + m);
            // SAFETY: at most `n + m` coefficients are written in total.
            unsafe { std::ptr::write(coefficients_out.add(coefficients_len), c) };
            coefficients_len += 1;
        };
        let ring = self.ring();

        let mut i = 0;
        let mut j = 0;
        while i < n && j < m {
            let e1 = &self.exponents[i * nvars..(i + 1) * nvars];
            let e2 = &other.exponents[j * nvars..(j + 1) * nvars];
            match O::cmp(e1, e2) {
                Ordering::Less => {
                    push_coefficient(self.coefficients[i].clone());
                    push_exponents(e1);
                    i += 1;
                }
                Ordering::Greater => {
                    push_coefficient(other.coefficients[j].clone());
                    push_exponents(e2);
                    j += 1;
                }
                Ordering::Equal => {
                    let c = ring.add(&self.coefficients[i], &other.coefficients[j]);
                    if !ring.is_zero(&c) {
                        push_coefficient(c);
                        push_exponents(e1);
                    }
                    i += 1;
                    j += 1;
                }
            }
        }

        // SAFETY: the first `coefficients_len` coefficients are initialized.
        unsafe { new_coefficients.set_len(coefficients_len) };

        // at most one of the polynomials has terms left
        new_coefficients.extend_from_slice(&self.coefficients[i..]);
        push_exponents(&self.exponents[i * nvars..n * nvars]);
        new_coefficients.extend_from_slice(&other.coefficients[j..]);
        push_exponents(&other.exponents[j * nvars..m * nvars]);

        // SAFETY: the first `len` exponents are initialized and `E` is `Copy`.
        unsafe { new_exponents.set_len(len) };
        MultivariatePolynomial {
            coefficients: new_coefficients,
            exponents: new_exponents,
            context: self.context.clone(),
            _phantom: PhantomData,
        }
    }
}

impl<F: Ring, E: Exponent, O: MonomialOrder> std::iter::Sum for MultivariatePolynomial<F, E, O> {
    /// Add the polynomials at once using [`MultivariatePolynomial::sum`].
    ///
    /// # Panics
    ///
    /// Panics if the iterator is empty, as the coefficient ring of the sum is unknown.
    /// Use [`Ring::sum`] of the polynomial ring to obtain zero for an empty sum.
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        MultivariatePolynomial::sum(iter).expect("cannot add an empty iterator of polynomials")
    }
}

impl<'a, F: Ring, E: Exponent, O: MonomialOrder> std::iter::Sum<&'a Self>
    for MultivariatePolynomial<F, E, O>
{
    /// Add the polynomials at once using [`MultivariatePolynomial::sum`].
    ///
    /// # Panics
    ///
    /// Panics if the iterator is empty, as the coefficient ring of the sum is unknown.
    /// Use [`Ring::sum`] of the polynomial ring to obtain zero for an empty sum.
    fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.cloned().sum()
    }
}

impl<F: Ring, E: Exponent, O: MonomialOrder> Sub for MultivariatePolynomial<F, E, O> {
    type Output = Self;

    fn sub(self, other: Self) -> Self::Output {
        self.add(other.neg())
    }
}

impl<'a, F: Ring, E: Exponent, O: MonomialOrder> Sub<&'a MultivariatePolynomial<F, E, O>>
    for &MultivariatePolynomial<F, E, O>
{
    type Output = MultivariatePolynomial<F, E, O>;

    fn sub(self, other: &'a MultivariatePolynomial<F, E, O>) -> Self::Output {
        self + &other.clone().neg() // TODO: improve
    }
}

impl<F: Ring, E: Exponent, O: MonomialOrder> Neg for MultivariatePolynomial<F, E, O> {
    type Output = Self;
    fn neg(mut self) -> Self::Output {
        // Negate coefficients of all terms.
        let ring = &self.context.ring;
        for c in &mut self.coefficients {
            *c = ring.neg(&*c);
        }
        self
    }
}

impl<'a, F: Ring, E: Exponent> Mul<&'a MultivariatePolynomial<F, E, LexOrder>>
    for &MultivariatePolynomial<F, E, LexOrder>
{
    type Output = MultivariatePolynomial<F, E, LexOrder>;

    #[inline]
    fn mul(self, rhs: &'a MultivariatePolynomial<F, E, LexOrder>) -> Self::Output {
        #[cfg(feature = "polynomial_benchmark_capture")]
        let _capture = super::benchmark_capture::Capture::start("mul", self, rhs);
        assert_eq!(self.ring(), rhs.ring());

        if self.nterms() == 0 || rhs.nterms() == 0 {
            return self.zero();
        }

        if self.is_constant() {
            return rhs.clone().mul_coeff(self.coefficients[0].clone());
        }
        if rhs.is_constant() {
            return self.clone().mul_coeff(rhs.coefficients[0].clone());
        }

        if self.variables() != rhs.variables() {
            // Unify with the larger polynomial as base, so that its term order is
            // preserved, and reuse the unified copy for the monomial case.
            let (mut c1, mut c2) = if self.nterms() >= rhs.nterms() {
                (self.clone(), rhs.clone())
            } else {
                (rhs.clone(), self.clone())
            };
            c1.unify_variables(&mut c2);

            if c2.nterms() == 1 {
                return c1.mul_monomial(&c2.coefficients[0], &c2.exponents);
            }
            return c1.mul(&c2);
        }

        if self.nterms() == 1 {
            return rhs
                .clone()
                .mul_monomial(&self.coefficients[0], &self.exponents);
        }

        if rhs.nterms() == 1 {
            return self
                .clone()
                .mul_monomial(&rhs.coefficients[0], &rhs.exponents);
        }

        if let Some(r) = self.try_preferred_total_degree_mul_before_mixed_radix(rhs) {
            r
        } else if let Some(r) = self.try_homogeneous_dense_mul(rhs) {
            r
        } else if let Some(r) = self.mul_dense(rhs) {
            r
        } else {
            self.heap_mul(rhs)
        }
    }
}

impl<'a, F: Ring, E: Exponent> Mul<&'a MultivariatePolynomial<F, E, LexOrder>>
    for MultivariatePolynomial<F, E, LexOrder>
{
    type Output = MultivariatePolynomial<F, E, LexOrder>;

    /// Multiply two polynomials, using either use dense multiplication or heap multiplication.
    #[inline]
    fn mul(self, rhs: &'a MultivariatePolynomial<F, E, LexOrder>) -> Self::Output {
        (&self) * rhs
    }
}

impl<'a, F: EuclideanDomain, E: PositiveExponent> Div<&'a MultivariatePolynomial<F, E, LexOrder>>
    for &MultivariatePolynomial<F, E, LexOrder>
{
    type Output = MultivariatePolynomial<F, E, LexOrder>;

    fn div(self, other: &'a MultivariatePolynomial<F, E, LexOrder>) -> Self::Output {
        self.try_div(other)
            .unwrap_or_else(|| panic!("No clean division of {self} by {other}"))
    }
}

impl<'a, F: EuclideanDomain, E: PositiveExponent> Div<&'a MultivariatePolynomial<F, E, LexOrder>>
    for MultivariatePolynomial<F, E, LexOrder>
{
    type Output = MultivariatePolynomial<F, E, LexOrder>;

    fn div(
        self: MultivariatePolynomial<F, E, LexOrder>,
        other: &'a MultivariatePolynomial<F, E, LexOrder>,
    ) -> Self::Output {
        (&self).div(other)
    }
}

impl<F: Ring, E: Exponent, O: MonomialOrder> MultivariatePolynomial<F, E, O> {
    /// Change the monomial order of the polynomial from `O` to `ON`.
    pub fn reorder<ON: MonomialOrder>(&self) -> MultivariatePolynomial<F, E, ON> {
        let mut sorted_index: Vec<_> = (0..self.nterms()).collect();
        sorted_index.sort_by(|a, b| ON::cmp(self.exponents(*a), self.exponents(*b)));

        let coefficients: Vec<_> = sorted_index
            .iter()
            .map(|i| self.coefficients[*i].clone())
            .collect();
        let exponents: Vec<_> = sorted_index
            .iter()
            .flat_map(|i| self.exponents(*i))
            .cloned()
            .collect();

        MultivariatePolynomial {
            coefficients,
            exponents,
            context: self.context.clone(),
            _phantom: PhantomData,
        }
    }

    /// Multiply every coefficient with `other`.
    pub fn mul_coeff(mut self, other: F::Element) -> Self {
        // A numerical unit may carry precision that multiplication must preserve.
        if self.ring().is_one(&other) && other == self.ring().one() {
            return self;
        }

        let ring = &self.context.ring;
        for c in &mut self.coefficients {
            ring.mul_assign(c, &other);
        }

        for i in (0..self.nterms()).rev() {
            if self.ring().is_zero(&self.coefficients[i]) {
                self.coefficients.remove(i);
                self.exponents
                    .drain(i * self.nvars()..(i + 1) * self.nvars());
            }
        }

        self
    }

    /// Map a coefficient using the function `f`.
    pub fn map_coeff<U: Ring, T: Fn(&F::Element) -> U::Element>(
        &self,
        f: T,
        field: U,
    ) -> MultivariatePolynomial<U, E, O> {
        let mut coefficients = Vec::with_capacity(self.coefficients.len());
        let mut exponents = Vec::with_capacity(self.exponents.len());

        for m in self.into_iter() {
            let nc = f(m.coefficient);
            if !field.is_zero(&nc) {
                coefficients.push(nc);
                exponents.extend(m.exponents);
            }
        }

        MultivariatePolynomial {
            coefficients,
            exponents,
            context: Arc::new(PolynomialContext::new(field, self.variables().clone())),
            _phantom: PhantomData,
        }
    }

    /// Add `exponents` to every exponent.
    pub fn mul_exp(mut self, exponents: &[E]) -> Self {
        debug_assert_eq!(self.nvars(), exponents.len());

        if self.nvars() == 0 {
            return self;
        }

        for e in self.exponents_iter_mut() {
            for (e1, e2) in e.iter_mut().zip(exponents) {
                *e1 = e1.checked_add(e2).expect("overflow in adding exponents");
            }
        }

        self
    }

    #[inline]
    /// Borrow the coefficient of the leading monomial in the monomial ordering.
    ///
    /// # Panics
    ///
    /// Panics if the polynomial is zero.
    pub fn max_coeff(&self) -> &F::Element {
        self.coefficients.last().unwrap()
    }

    #[inline]
    /// Borrow the exponent vector of the leading monomial in the monomial ordering.
    ///
    /// # Panics
    ///
    /// Panics if the polynomial is zero.
    pub fn max_exp(&self) -> &[E] {
        if self.coefficients.is_empty() {
            panic!("Cannot get max exponent of empty polynomial");
        }

        &self.exponents[(self.nterms() - 1) * self.nvars()..self.nterms() * self.nvars()]
    }

    /// Add a new monomial with coefficient `other` and exponent one.
    pub fn add_constant(mut self, other: F::Element) -> Self {
        let nvars = self.nvars();
        self.append_monomial(other, &vec![E::zero(); nvars]);
        self
    }

    #[inline]
    /// Multiply by a monomial with the given coefficient and exponent vector.
    /// The exponent vector must have one entry per variable, in the same order
    /// as [`Self::variables`].
    pub fn mul_monomial(self, coefficient: &F::Element, exponents: &[E]) -> Self {
        self.mul_coeff(coefficient.clone()).mul_exp(exponents)
    }

    /// Check if the polynomial contains a variable `x`.
    pub fn contains(&self, x: usize) -> bool {
        if self.nvars() == 0 {
            return false;
        }

        for e in self.exponents.iter().skip(x).step_by(self.nvars()) {
            if *e != E::zero() {
                return true;
            }
        }
        false
    }

    /// Get the degree of the variable `x`.
    /// This operation is O(n).
    pub fn degree(&self, x: usize) -> E {
        if self.nvars() == 0 || self.is_zero() {
            return E::zero();
        }

        let mut max = self.exponents[x];
        for t in 1..self.nterms() {
            let e = self.exponents[x + t * self.nvars()];
            if max < e {
                max = e;
            }
        }
        max
    }

    /// Get the lowest and highest exponent of the variable `x`.
    /// This operation is O(n).
    pub fn degree_bounds(&self, x: usize) -> (E, E) {
        if self.nvars() == 0 || self.is_zero() {
            return (E::zero(), E::zero());
        }

        let mut min = None;
        let mut max = None;
        for e in self.exponents.iter().skip(x).step_by(self.nvars()) {
            if max.map(|max| max < *e).unwrap_or(true) {
                max = Some(*e);
            }
            if min.map(|min| min > *e).unwrap_or(true) {
                min = Some(*e);
            }
        }
        (min.unwrap_or(E::zero()), max.unwrap_or(E::zero()))
    }

    // Get the highest degree of a variable in the leading monomial.
    /// Return the exponent of variable `v` in the leading monomial, or zero
    /// for the zero polynomial. `v` is an index into [`Self::variables`].
    pub fn ldegree(&self, v: usize) -> E {
        if self.is_zero() {
            return E::zero();
        }
        self.last_exponents()[v]
    }

    /// Get the highest degree of the leading monomial.
    pub fn ldegree_max(&self) -> E {
        if self.is_zero() {
            return E::zero();
        }
        *self.last_exponents().iter().max().unwrap_or(&E::zero())
    }

    /// Get the leading coefficient.
    pub fn lcoeff(&self) -> F::Element {
        if self.is_zero() {
            return self.ring().zero();
        }
        self.coefficients.last().unwrap().clone()
    }

    /// Perform self % var^pow.
    pub fn mod_var(&self, var: usize, pow: E) -> Self {
        let mut m = self.zero();
        for t in self.into_iter() {
            if t.exponents[var] < pow {
                m.append_monomial_back_nonzero(t.coefficient.clone(), t.exponents);
            }
        }
        m
    }

    /// Take the derivative of the polynomial w.r.t the variable `var`.
    pub fn derivative(&self, var: usize) -> Self {
        debug_assert!(var < self.nvars());

        let mut res = self.zero_with_capacity(self.nterms());

        let mut exp = vec![E::zero(); self.nvars()];
        for x in self {
            if x.exponents[var] > E::zero() {
                exp.copy_from_slice(x.exponents);
                let pow = exp[var].to_i32() as u64;
                exp[var] = exp[var] - E::one();
                res.append_monomial(
                    self.ring().mul(x.coefficient, &self.ring().nth(pow.into())),
                    &exp,
                );
            }
        }

        res
    }

    /// Get the coefficient of the monomial with the given exponents if it is present.
    pub fn coefficient(&self, exponents: &[E]) -> Option<F::Element> {
        if self.is_zero() {
            if exponents.iter().all(|e| *e == E::zero()) {
                return Some(self.ring().zero());
            }
            return None;
        }

        let mut low = 0;
        let mut high = self.coefficients.len();

        while low < high {
            let mid = low + (high - low) / 2;

            match O::cmp(
                &self.exponents[mid * self.nvars()..(mid + 1) * self.nvars()],
                exponents,
            ) {
                Ordering::Equal => return Some(self.coefficients[mid].clone()),
                Ordering::Less => {
                    low = mid + 1;
                }
                Ordering::Greater => {
                    high = mid;
                }
            }
        }

        None
    }

    /// Map each stored exponent to another exponent type, retaining coefficients
    /// and variable order. The mapping must preserve distinct monomials and their
    /// ordering; terms are not sorted or combined afterward.
    pub fn map_exp<E2: Exponent>(&self, f: impl Fn(&E) -> E2) -> MultivariatePolynomial<F, E2, O> {
        MultivariatePolynomial {
            coefficients: self.coefficients.clone(),
            exponents: self.exponents.iter().map(f).collect::<Vec<_>>(),
            context: self.context.clone(),
            _phantom: PhantomData,
        }
    }

    /// Kronecker map all variables starting from `start_index` using the powers given in `powers`:
    /// `x_i -> x_{start_index}^powers[i - start_index]` for `i > start_index`.
    pub fn kronecker_map(&self, powers: &[E], start_index: usize) -> Self {
        // the later variables become the most significant digits, so the terms are out of order
        let mut coefficients = Vec::with_capacity(self.nterms());
        let mut exponents = Vec::with_capacity(self.exponents.len());
        let mut new_exponents = vec![E::zero(); self.nvars()];
        for a in self {
            new_exponents[..(start_index + 1)].copy_from_slice(&a.exponents[..(start_index + 1)]);

            for (i, e) in a.exponents.iter().skip(start_index + 1).enumerate() {
                new_exponents[start_index] += powers[i] * *e;
            }
            coefficients.push(a.coefficient.clone());
            exponents.extend_from_slice(&new_exponents);
        }
        Self::fill_coefficient_list(self.zero(), coefficients, exponents)
    }

    /// Invert a Kronecker map.
    pub fn kronecker_inv_map(&self, powers: &[E], start_index: usize) -> Self {
        // decoding gives the variables after `start_index` in colexicographic order
        let mut coefficients = Vec::with_capacity(self.nterms());
        let mut exponents = Vec::with_capacity(self.exponents.len());
        let mut new_exponents = vec![E::zero(); self.nvars()];
        for a in self {
            new_exponents[..start_index].copy_from_slice(&a.exponents[..start_index]);

            let mut total = a.exponents[start_index];
            new_exponents[start_index] = total % powers[0];
            for i in (start_index + 1)..self.nvars() {
                let previous_power = if i == start_index + 1 {
                    E::one()
                } else {
                    powers[i - start_index - 2]
                };
                total = total - new_exponents[i - 1] * previous_power;
                new_exponents[i] = total % powers[i - start_index];
                new_exponents[i] = new_exponents[i] / powers[i - start_index - 1];
            }
            coefficients.push(a.coefficient.clone());
            exponents.extend_from_slice(&new_exponents);
        }
        Self::fill_coefficient_list(self.zero(), coefficients, exponents)
    }

    /// Create a polynomial from an unordered list of coefficients and flattened exponents.
    pub fn from_coefficient_list(
        coefficients: Vec<F::Element>,
        exponents: Vec<E>,
        vars: Arc<Vec<PolyVariable>>,
        ring: &F,
    ) -> Self {
        let poly = Self::new(ring, None, vars);
        Self::fill_coefficient_list(poly, coefficients, exponents)
    }

    /// Add all polynomials at once with an n-way merge of their sorted terms,
    /// instead of merging every summand into a growing sum.
    ///
    /// Each term is compared `O(log k)` times for `k` summands, and the
    /// coefficients are moved, not cloned. Runs of equal monomials that occur
    /// in many summands are combined in one linear scan, and summands that
    /// share all their monomials are added coefficient-wise. A summand with
    /// more than half of all terms is added last with a single two-way merge,
    /// and many summands with at most two terms are sorted together first.
    /// The variable maps are unified as in [`Self::unify_variables_list`].
    /// Returns `None` if there are no summands.
    pub fn sum(polys: impl IntoIterator<Item = Self>) -> Option<Self> {
        let mut polys = polys.into_iter().collect::<Vec<_>>();
        if polys.len() <= 2 {
            let last = polys.pop()?;
            return Some(match polys.pop() {
                Some(first) => first + last,
                None => last,
            });
        }

        for p in &polys[1..] {
            assert_eq!(polys[0].ring(), p.ring());
        }

        if polys[1..]
            .iter()
            .any(|p| p.variables() != polys[0].variables())
        {
            Self::unify_variables_list(&mut polys);
        }
        Some(Self::sum_unified(polys))
    }

    /// Add at least one polynomial with the same variable map. See [`Self::sum`].
    fn sum_unified(mut polys: Vec<Self>) -> Self {
        if polys.iter().any(|p| p.is_zero()) {
            let zero = polys.swap_remove(polys.iter().position(|p| p.is_zero()).unwrap());
            polys.retain(|p| !p.is_zero());
            if polys.is_empty() {
                return zero;
            }
        }
        if polys.len() <= 2 {
            let last = polys.pop().unwrap();
            return match polys.pop() {
                Some(first) => first + last,
                None => last,
            };
        }

        let nterms = polys.iter().map(|p| p.nterms()).sum::<usize>();
        if let Some(i) = polys.iter().position(|p| 2 * p.nterms() > nterms) {
            let large = polys.swap_remove(i);
            return Self::sum_unified(polys) + large;
        }

        if polys[1..]
            .iter()
            .all(|p| p.nterms() == polys[0].nterms() && p.exponents == polys[0].exponents)
        {
            return Self::sum_same_support(polys);
        }

        // A merge cursor per summand of one or two terms costs more than
        // sorting their terms together, once there are many of them. The
        // other summands are sorted along if they have few terms in total.
        const SMALL_TERMS: usize = 2;
        const MIN_SMALL_SUMMANDS: usize = 256;
        let is_small = |p: &Self| p.nterms() <= SMALL_TERMS;
        if polys.iter().filter(|p| is_small(p)).count() >= MIN_SMALL_SUMMANDS {
            let small_terms = polys
                .iter()
                .filter(|p| is_small(p))
                .map(|p| p.nterms())
                .sum::<usize>();
            let sort_all = 4 * (nterms - small_terms) <= small_terms;
            let mut sorted = polys.swap_remove(polys.iter().position(is_small).unwrap());
            let extra = if sort_all { nterms } else { small_terms } - sorted.nterms();
            sorted.coefficients.reserve(extra);
            sorted.exponents.reserve(extra * sorted.nvars());
            polys.retain_mut(|p| {
                if sort_all || is_small(p) {
                    sorted.coefficients.append(&mut p.coefficients);
                    sorted.exponents.append(&mut p.exponents);
                    false
                } else {
                    true
                }
            });
            sorted.sort_terms(true);
            if polys.is_empty() {
                return sorted;
            }
            polys.push(sorted);
            return Self::sum_unified(polys);
        }

        Self::merge_many(polys)
    }

    /// Add polynomials that all have the same monomials, coefficient by coefficient.
    fn sum_same_support(polys: Vec<Self>) -> Self {
        let mut polys = polys.into_iter();
        let mut sum = polys.next().unwrap();
        let mut rest = polys
            .map(|p| p.coefficients.into_iter())
            .collect::<Vec<_>>();
        let ring = &sum.context.ring;
        for c in &mut sum.coefficients {
            for r in &mut rest {
                ring.add_assign(c, r.next().unwrap());
            }
        }

        if sum.coefficients.iter().any(|c| ring.is_zero(c)) {
            let nvars = sum.nvars();
            let mut w = 0;
            for r in 0..sum.coefficients.len() {
                if !ring.is_zero(&sum.coefficients[r]) {
                    sum.coefficients.swap(w, r);
                    sum.exponents
                        .copy_within(r * nvars..(r + 1) * nvars, w * nvars);
                    w += 1;
                }
            }
            sum.coefficients.truncate(w);
            sum.exponents.truncate(w * nvars);
        }
        sum
    }

    /// Merge at least three nonzero polynomials with the same variable map and
    /// at least one variable, using a tree of losers over the summands.
    fn merge_many(mut polys: Vec<Self>) -> Self {
        let nvars = polys[0].nvars();
        debug_assert!(nvars > 0 && polys.iter().all(|p| !p.is_zero()));
        let k = polys.len();
        let nterms = polys.iter().map(|p| p.nterms()).sum::<usize>();
        let mut coefficients = polys
            .iter_mut()
            .map(|p| mem::take(&mut p.coefficients).into_iter())
            .collect::<Vec<_>>();
        let mut tree = LoserTree::<E, O>::new(polys.iter().map(|p| p.exponents.as_slice()), nvars);

        let ring = &polys[0].context.ring;
        let mut new_coefficients = Vec::with_capacity(nterms);
        let mut new_exponents = Vec::with_capacity(nterms * nvars);
        // A scan of all heads costs `k` comparisons, while a group of `m` equal
        // monomials costs `m * log2(k)` in the tree. Scans are used after a group
        // that makes them cheaper, and the tree is rebuilt in `O(k)` once groups
        // become small again, which is charged to the preceding group.
        let dense_threshold = (k / (usize::BITS - k.leading_zeros()) as usize).max(2);
        let mut dense = false;
        let mut w = tree.build();
        while let Some(&head) = tree.heads.get(w).filter(|h| !h.is_empty()) {
            let (exponents, rest) = head.split_at(nvars);
            tree.heads[w] = rest;
            let mut c = coefficients[w].next().unwrap();
            let mut count = 1;
            let mut done = false;
            if dense {
                let mut next = None;
                for i in 0..k {
                    let mut h = tree.heads[i];
                    if h.is_empty() {
                        continue;
                    }
                    if same_exponents(&h[..nvars], exponents) {
                        ring.add_assign(&mut c, coefficients[i].next().unwrap());
                        count += 1;
                        h = &h[nvars..];
                        tree.heads[i] = h;
                        if h.is_empty() {
                            continue;
                        }
                    }
                    if next.is_none_or(|n: usize| {
                        O::cmp(&h[..nvars], &tree.heads[n][..nvars]) == Ordering::Less
                    }) {
                        next = Some(i);
                    }
                }
                dense = count >= dense_threshold;
                match next {
                    None => done = true,
                    Some(next) if dense => w = next,
                    Some(_) => w = tree.build(),
                }
            } else {
                w = tree.replay(w);
                while let Some(h) = tree.heads[w].get(..nvars)
                    && same_exponents(h, exponents)
                {
                    ring.add_assign(&mut c, coefficients[w].next().unwrap());
                    count += 1;
                    tree.heads[w] = &tree.heads[w][nvars..];
                    w = tree.replay(w);
                }
                dense = count >= dense_threshold;
            }

            if !ring.is_zero(&c) {
                new_coefficients.push(c);
                new_exponents.extend_from_slice(exponents);
            }
            if done {
                break;
            }
        }

        drop(tree);
        // Equal monomials were combined: do not keep the capacity of all input terms.
        if 2 * new_coefficients.len() < nterms {
            new_coefficients.shrink_to_fit();
            new_exponents.shrink_to_fit();
        }
        let mut sum = polys.swap_remove(0);
        sum.coefficients = new_coefficients;
        sum.exponents = new_exponents;
        sum
    }

    /// Fill an empty polynomial with an unordered list of coefficients and flattened exponents,
    /// preserving its context. Equal monomials are added and zero coefficients are removed.
    pub(crate) fn fill_coefficient_list(
        mut poly: Self,
        coefficients: Vec<F::Element>,
        exponents: Vec<E>,
    ) -> Self {
        debug_assert!(poly.coefficients.is_empty() && poly.exponents.is_empty());
        assert_eq!(exponents.len(), coefficients.len() * poly.nvars());
        poly.coefficients = coefficients;
        poly.exponents = exponents;
        poly.sort_terms(true);
        poly
    }
}

/// Compare two exponent vectors of the same length for equality. Unlike `==`
/// on slices, this is inlined instead of calling `memcmp` for every term.
#[inline(always)]
fn same_exponents<E: Exponent>(a: &[E], b: &[E]) -> bool {
    a.iter().zip(b).all(|(x, y)| x == y)
}

/// A tree of losers over sorted streams of flattened exponent vectors, used to
/// merge the terms of many polynomials. Every internal node stores the stream
/// that lost the comparison there, so that replacing the head of the winning
/// stream takes one comparison per level.
struct LoserTree<'a, E, O> {
    /// The remaining exponents of every stream, `nvars` per term. Streams
    /// beyond the number of summands are empty.
    heads: Vec<&'a [E]>,
    /// The losers at the internal nodes `1..leaves`.
    nodes: Vec<usize>,
    leaves: usize,
    nvars: usize,
    _phantom: PhantomData<O>,
}

impl<'a, E: Exponent, O: MonomialOrder> LoserTree<'a, E, O> {
    fn new(streams: impl Iterator<Item = &'a [E]>, nvars: usize) -> Self {
        let mut heads = streams.collect::<Vec<_>>();
        let leaves = heads.len().next_power_of_two();
        heads.resize(leaves, &[]);
        LoserTree {
            heads,
            nodes: vec![0; leaves],
            leaves,
            nvars,
            _phantom: PhantomData,
        }
    }

    /// Whether the head `a` of stream `ia` comes before the head `b` of stream `ib`.
    /// Exhausted streams come last, and equal heads are ordered by stream.
    #[inline(always)]
    fn before(&self, a: &[E], ia: usize, b: &[E], ib: usize) -> bool {
        if a.is_empty() {
            return false;
        }
        if b.is_empty() {
            return true;
        }
        // SAFETY: a stream that is not exhausted holds a multiple of `nvars` exponents.
        let (a, b) = unsafe { (a.get_unchecked(..self.nvars), b.get_unchecked(..self.nvars)) };
        match O::cmp(a, b) {
            Ordering::Less => true,
            Ordering::Greater => false,
            Ordering::Equal => ia < ib,
        }
    }

    /// Fill the tree from the current heads and return the winning stream.
    fn build(&mut self) -> usize {
        fn play<E: Exponent, O: MonomialOrder>(
            tree: &mut LoserTree<'_, E, O>,
            node: usize,
        ) -> usize {
            if node >= tree.leaves {
                return node - tree.leaves;
            }
            let a = play(tree, 2 * node);
            let b = play(tree, 2 * node + 1);
            let (winner, loser) = if tree.before(tree.heads[a], a, tree.heads[b], b) {
                (a, b)
            } else {
                (b, a)
            };
            tree.nodes[node] = loser;
            winner
        }
        play(self, 1)
    }

    /// Update the path of stream `i`, which was the winner, after its head
    /// changed, and return the new winner.
    #[inline]
    fn replay(&mut self, i: usize) -> usize {
        let mut winner = i;
        // SAFETY: streams and nodes are indexed below `leaves`, and `heads` and
        // `nodes` have `leaves` entries.
        let mut head = unsafe { *self.heads.get_unchecked(winner) };
        let mut node = (i + self.leaves) / 2;
        while node > 0 {
            unsafe {
                let loser = *self.nodes.get_unchecked(node);
                let loser_head = *self.heads.get_unchecked(loser);
                if self.before(loser_head, loser, head, winner) {
                    *self.nodes.get_unchecked_mut(node) = winner;
                    winner = loser;
                    head = loser_head;
                }
            }
            node /= 2;
        }
        winner
    }
}

const MAX_LAST_VARIABLE_POWER_CACHE: usize = 100_000;

/// Stores powers of one substitution value for repeated last-variable evaluations.
///
/// Generation stamps distinguish values that have not been computed for the current substitution,
/// including powers whose value is zero.
pub(crate) struct LastVariablePowerWorkspace<F: Ring> {
    ring: F,
    value: F::Element,
    powers: Vec<F::Element>,
    generations: Vec<u32>,
    generation: u32,
    prefix_length: usize,
}

impl<F: Ring> LastVariablePowerWorkspace<F> {
    pub(crate) fn new(ring: &F, maximum_degree: usize) -> Self {
        let cache_size = maximum_degree
            .saturating_add(1)
            .min(MAX_LAST_VARIABLE_POWER_CACHE);
        Self {
            ring: ring.clone(),
            value: ring.zero(),
            powers: vec![ring.zero(); cache_size],
            generations: vec![0; cache_size],
            generation: 0,
            prefix_length: 0,
        }
    }

    /// Start evaluating at `value` while retaining the allocated power buffers.
    pub(crate) fn start_value(&mut self, value: &F::Element) {
        self.value.clone_from(value);
        self.prefix_length = 0;
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.generations.fill(0);
            self.generation = 1;
        }
    }

    /// Return `value^exponent` when the exponent fits in the bounded power cache.
    fn power(&mut self, exponent: usize) -> Option<&F::Element> {
        if exponent >= self.powers.len() {
            return None;
        }
        if self.generations[exponent] != self.generation {
            self.powers[exponent] = self.ring.pow(&self.value, exponent as u64);
            self.generations[exponent] = self.generation;
        }
        Some(&self.powers[exponent])
    }

    /// Prepare consecutive powers without exceeding the allocated cache. Stamps
    /// remain valid for sparse evaluations sharing this substitution value.
    fn prepare_prefix(&mut self, maximum_degree: usize) -> bool {
        if maximum_degree >= self.powers.len() {
            return false;
        }
        while self.prefix_length <= maximum_degree {
            let exponent = self.prefix_length;
            if self.generations[exponent] != self.generation {
                self.powers[exponent] = if exponent == 0 {
                    self.ring.one()
                } else {
                    self.ring.mul(&self.powers[exponent - 1], &self.value)
                };
                self.generations[exponent] = self.generation;
            }
            self.prefix_length += 1;
        }
        true
    }

    fn value(&self) -> &F::Element {
        &self.value
    }
}

/// Evaluates one fixed polynomial repeatedly in its last active variable.
///
/// Lexicographic row boundaries are recorded once. Each evaluation reuses the output allocation
/// and emits one term for every row whose evaluated coefficient is nonzero.
pub(crate) struct LastVariableEvaluationContext<'a, F: Ring, E: PositiveExponent> {
    source: &'a MultivariatePolynomial<F, E, LexOrder>,
    variable: usize,
    rows: Vec<(usize, usize)>,
    maximum_degree: usize,
    use_power_prefix: bool,
    output: MultivariatePolynomial<F, E, LexOrder>,
}

impl<'a, F: Ring, E: PositiveExponent> LastVariableEvaluationContext<'a, F, E> {
    pub(crate) fn new(source: &'a MultivariatePolynomial<F, E, LexOrder>, variable: usize) -> Self {
        assert!(variable < source.nvars());
        debug_assert!((variable + 1..source.nvars()).all(|index| source.degree(index).is_zero()));

        let mut rows = Vec::new();
        let mut maximum_degree = 0;
        let mut maximum_row_length = 0usize;
        let mut row_start = 0;
        while row_start < source.nterms() {
            let row_exponents = source.exponents(row_start);
            maximum_degree = maximum_degree.max(row_exponents[variable].to_u32() as usize);
            let mut row_end = row_start + 1;
            while row_end < source.nterms()
                && source.exponents(row_end)[..variable] == row_exponents[..variable]
            {
                maximum_degree =
                    maximum_degree.max(source.exponents(row_end)[variable].to_u32() as usize);
                row_end += 1;
            }
            rows.push((row_start, row_end));
            maximum_row_length = maximum_row_length.max(row_end - row_start);
            row_start = row_end;
        }

        let output = source.zero_with_capacity(rows.len());
        Self {
            source,
            variable,
            rows,
            maximum_degree,
            // A row has distinct exponents, so this admits at most twice as
            // many prefix powers as there are powers used by that row alone.
            use_power_prefix: maximum_degree < MAX_LAST_VARIABLE_POWER_CACHE
                && maximum_degree + 1 <= maximum_row_length.saturating_mul(2),
            output,
        }
    }

    pub(crate) fn maximum_degree(&self) -> usize {
        self.maximum_degree
    }

    /// Evaluate the source at the value most recently installed in `powers`.
    pub(crate) fn evaluate(
        &mut self,
        powers: &mut LastVariablePowerWorkspace<F>,
    ) -> &MultivariatePolynomial<F, E, LexOrder> {
        debug_assert_eq!(self.source.ring(), &powers.ring);
        debug_assert!(
            powers.generation != 0,
            "a substitution value must be installed before evaluation"
        );
        let source = self.source;
        let ring = source.ring();
        let variable = self.variable;
        if self.use_power_prefix && powers.prepare_prefix(self.maximum_degree) {
            let powers = &powers.powers;
            self.evaluate_with(|mut row_start, row_end| {
                let mut coefficient = ring.zero();
                if source.exponents(row_start)[variable].is_zero() {
                    coefficient = source.coefficients[row_start].clone();
                    row_start += 1;
                }
                ring.add_mul_assign_many(
                    &mut coefficient,
                    (row_start..row_end).map(|term_index| {
                        (
                            &source.coefficients[term_index],
                            &powers[source.exponents(term_index)[variable].to_u32() as usize],
                        )
                    }),
                );
                coefficient
            })
        } else {
            self.evaluate_with(|row_start, row_end| {
                let mut coefficient = ring.zero();
                for term_index in row_start..row_end {
                    let exponent = source.exponents(term_index)[variable].to_u32() as usize;
                    let term = &source.coefficients[term_index];
                    if exponent == 0 {
                        ring.add_assign(&mut coefficient, term);
                    } else if let Some(power) = powers.power(exponent) {
                        ring.add_mul_assign(&mut coefficient, term, power);
                    } else {
                        let power = ring.pow(powers.value(), exponent as u64);
                        ring.add_mul_assign(&mut coefficient, term, &power);
                    }
                }
                coefficient
            })
        }
    }

    #[inline]
    fn evaluate_with(
        &mut self,
        mut evaluate_row: impl FnMut(usize, usize) -> F::Element,
    ) -> &MultivariatePolynomial<F, E, LexOrder> {
        self.output.clear();
        let ring = self.source.ring();
        let nvars = self.source.nvars();
        for &(row_start, row_end) in &self.rows {
            let coefficient = evaluate_row(row_start, row_end);

            if !ring.is_zero(&coefficient) {
                self.output.coefficients.push(coefficient);
                self.output
                    .exponents
                    .extend_from_slice(self.source.exponents(row_start));
                let output_exponent = self.output.exponents.len() - nvars + self.variable;
                self.output.exponents[output_exponent] = E::zero();
            }
        }

        &self.output
    }
}

impl<F: Ring, E: PositiveExponent> MultivariatePolynomial<F, E, LexOrder> {
    /// Evaluate a polynomial whose only active variable is `variable` with Horner's method.
    pub(crate) fn evaluate_univariate_horner(
        &self,
        variable: usize,
        value: &F::Element,
    ) -> F::Element {
        debug_assert!(variable < self.nvars());
        debug_assert!(self.exponents_iter().all(|exponents| {
            exponents
                .iter()
                .enumerate()
                .all(|(index, exponent)| index == variable || exponent.is_zero())
        }));

        let Some(last_term) = self.nterms().checked_sub(1) else {
            return self.ring().zero();
        };

        let ring = self.ring();
        let mut result = self.coefficients[last_term].clone();
        let mut previous_exponent = self.exponents(last_term)[variable];
        for term in (0..last_term).rev() {
            let exponent = self.exponents(term)[variable];
            let gap = (previous_exponent - exponent).to_u32() as u64;
            if gap == 1 {
                ring.mul_assign(&mut result, value);
            } else if gap > 1 {
                ring.mul_assign(&mut result, &ring.pow(value, gap));
            }
            ring.add_assign(&mut result, &self.coefficients[term]);
            previous_exponent = exponent;
        }

        let trailing_exponent = previous_exponent.to_u32() as u64;
        if trailing_exponent == 1 {
            ring.mul_assign(&mut result, value);
        } else if trailing_exponent > 1 {
            ring.mul_assign(&mut result, &ring.pow(value, trailing_exponent));
        }

        result
    }

    /// Remove all non-occurring variables from the polynomial.
    pub fn condense(&mut self) {
        if self.nvars() == 0 {
            return;
        }

        let degrees: Vec<_> = (0..self.nvars())
            .filter(|i| self.degree(*i) > E::zero())
            .collect();

        let mut new_exponents = vec![E::zero(); self.nterms() * degrees.len()];

        if degrees.is_empty() {
            self.exponents = new_exponents;
            self.set_variables(Arc::new(vec![]));
            return;
        }

        for (d, e) in new_exponents
            .chunks_mut(degrees.len())
            .zip(self.exponents_iter())
        {
            for (dr, s) in d.iter_mut().zip(&degrees) {
                *dr = e[*s];
            }
        }

        self.exponents = new_exponents;
        self.set_variables(Arc::new(
            degrees
                .into_iter()
                .map(|x| self.variables()[x].clone())
                .collect(),
        ));
    }

    /// Replace a variable `n` in the polynomial by an element from
    /// the ring `v`.
    pub fn replace(&self, n: usize, v: &F::Element) -> MultivariatePolynomial<F, E, LexOrder> {
        if (n + 1..self.nvars()).all(|i| self.degree(i) == E::zero()) {
            return self.replace_last(n, v);
        }

        let mut coefficients = self.coefficients.clone();
        let mut exponents = self.exponents.clone();

        // TODO: cache power taking?
        for (coefficient, exponent) in coefficients
            .iter_mut()
            .zip(exponents.chunks_mut(self.nvars()))
        {
            if exponent[n] == E::zero() {
                continue;
            }

            self.ring().mul_assign(
                coefficient,
                &self.ring().pow(v, exponent[n].to_i32() as u64),
            );
            exponent[n] = E::zero();
        }

        Self::fill_coefficient_list(self.zero(), coefficients, exponents)
    }

    /// Replace several variables by elements of the coefficient ring.
    ///
    /// Each `(variable, value)` pair refers to an index in [`Self::get_vars`].
    /// Replacements are simultaneous, so all indices refer to the original variable list.
    /// If `erase_variables` is `true`, only the replaced variables are removed from that
    /// list. Otherwise, the variable list is preserved and their exponents become zero.
    /// An empty replacement list leaves the polynomial unchanged.
    ///
    /// # Panics
    ///
    /// Panics if a variable index is out of bounds or appears more than once.
    ///
    /// # Example
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// let f = parse!("x*y + z")
    ///     .to_polynomial::<_, u8>(&Q, [symbol!("x"), symbol!("y"), symbol!("z")]);
    /// let g = f.replace_multiple(&[(0, &5.into()), (2, &7.into())], true);
    /// assert_eq!(g.to_expression(), parse!("5*y + 7"));
    /// assert_eq!(g.nvars(), 1);
    /// ```
    pub fn replace_multiple(
        &self,
        replacements: &[(usize, &F::Element)],
        erase_variables: bool,
    ) -> Self {
        if replacements.is_empty() {
            return self.clone();
        }

        let mut replaced = vec![false; self.nvars()];
        for &(variable, _) in replacements {
            assert!(variable < self.nvars(), "Variable index out of bounds");
            assert!(!replaced[variable], "Variable index appears more than once");
            replaced[variable] = true;
        }

        let retained: Vec<_> = (0..self.nvars()).filter(|&i| !replaced[i]).collect();
        let result = if erase_variables {
            let variables = Arc::new(
                retained
                    .iter()
                    .map(|&i| self.variables()[i].clone())
                    .collect(),
            );
            Self::new(self.ring(), None, variables)
        } else {
            self.zero()
        };
        let mut coefficients = Vec::with_capacity(self.nterms());
        let mut exponents = Vec::with_capacity(self.nterms() * result.nvars());
        let mut exponent = vec![E::zero(); result.nvars()];
        let ring = self.ring();

        for term in self {
            let mut coefficient = term.coefficient.clone();
            for &(variable, value) in replacements {
                let power = term.exponents[variable].to_u32();
                if power != 0 {
                    ring.mul_assign(&mut coefficient, &ring.pow(value, u64::from(power)));
                    if ring.is_zero(&coefficient) {
                        break;
                    }
                }
            }
            if ring.is_zero(&coefficient) {
                continue;
            }

            for (new_index, &old_index) in retained.iter().enumerate() {
                exponent[if erase_variables {
                    new_index
                } else {
                    old_index
                }] = term.exponents[old_index];
            }
            coefficients.push(coefficient);
            exponents.extend_from_slice(&exponent);
        }

        // Substitution can merge monomials and change their ordering.
        Self::fill_coefficient_list(result, coefficients, exponents)
    }

    /// Replace the last active variable `n` in the polynomial by the ring element `v`.
    /// Variables after `n` must be absent from the polynomial.
    pub fn replace_last(&self, n: usize, v: &F::Element) -> MultivariatePolynomial<F, E, LexOrder> {
        if self.nvars() == 1 {
            debug_assert_eq!(n, 0);
            return self.constant(self.evaluate_univariate_horner(0, v));
        }

        const MAX_EXP_BUF: usize = 100000;
        debug_assert!((n + 1..self.nvars()).all(|variable| self.degree(variable).is_zero()));
        let mut res = self.zero_with_capacity(self.nterms());
        let nvars = self.nvars();
        let cache_size = (self.degree(n).to_u32() as usize + 1).min(MAX_EXP_BUF);
        let mut power_cache = vec![self.ring().zero(); cache_size];

        // Lexicographic order makes terms with the same exponents before `n` contiguous when all
        // later variables are absent. Evaluate each row into one output coefficient.
        let mut row_start = 0;
        while row_start < self.nterms() {
            let row_exponents = self.exponents(row_start);
            let mut row_end = row_start + 1;
            while row_end < self.nterms() && self.exponents(row_end)[..n] == row_exponents[..n] {
                row_end += 1;
            }

            let mut coefficient = self.ring().zero();
            for term_index in row_start..row_end {
                let exponent = self.exponents(term_index)[n].to_u32() as usize;
                if exponent == 0 {
                    self.ring()
                        .add_assign(&mut coefficient, &self.coefficients[term_index]);
                } else if exponent < cache_size {
                    if self.ring().is_zero(&power_cache[exponent]) {
                        power_cache[exponent] = self.ring().pow(v, exponent as u64);
                    }
                    self.ring().add_mul_assign(
                        &mut coefficient,
                        &self.coefficients[term_index],
                        &power_cache[exponent],
                    );
                } else {
                    let power = self.ring().pow(v, exponent as u64);
                    self.ring().add_mul_assign(
                        &mut coefficient,
                        &self.coefficients[term_index],
                        &power,
                    );
                }
            }

            if !self.ring().is_zero(&coefficient) {
                res.coefficients.push(coefficient);
                res.exponents.extend_from_slice(row_exponents);
                let output_exponent = res.exponents.len() - nvars + n;
                res.exponents[output_exponent] = E::zero();
            }

            row_start = row_end;
        }

        res
    }

    /// Evaluate numerically at `point`, using `map_coeff` to convert coefficients.
    /// Supply one value per variable in the order of [`Self::variables`].
    /// Exponents must be nonnegative and fit in `u32`.
    pub fn evaluate<T: Numeric, M: Fn(&F::Element) -> T>(&self, map_coeff: M, point: &[T]) -> T {
        let mut res = map_coeff(&self.ring().zero());

        for t in self {
            let mut c = map_coeff(t.coefficient);

            for (i, v) in point.iter().zip(t.exponents) {
                if v != &E::zero() {
                    c *= i.pow(v.to_u32() as u64);
                }
            }

            res += c;
        }

        res
    }

    /// Evaluate the polynomial at the given point, mapping coefficients to the ring `U`.
    pub fn evaluate_with_coeff_map<U: Ring, T: Fn(&F::Element) -> U::Element>(
        &self,
        map_coeff: T,
        point: &[U::Element],
        ring: &U,
    ) -> U::Element {
        let mut res = map_coeff(&self.ring().zero());
        assert_eq!(point.len(), self.nvars());

        for t in self {
            let mut c = map_coeff(t.coefficient);

            for (i, v) in point.iter().zip(t.exponents) {
                if v != &E::zero() {
                    ring.mul_assign(&mut c, &ring.pow(i, v.to_u32() as u64));
                }
            }

            ring.add_assign(&mut res, &c);
        }

        res
    }

    /// Replace all variables in the polynomial by an element from
    /// the ring `v`.
    pub fn replace_all(&self, r: &[F::Element]) -> F::Element {
        let mut res = self.ring().zero();

        // TODO: cache power taking?
        for t in self {
            let mut c = t.coefficient.clone();

            for (i, v) in r.iter().zip(t.exponents) {
                if v != &E::zero() {
                    self.ring()
                        .mul_assign(&mut c, &self.ring().pow(i, v.to_u32() as u64));
                }
            }

            self.ring().add_assign(&mut res, &c);
        }

        res
    }

    /// Replace a variable `n` in the polynomial by a polynomial `v`.
    pub fn replace_with_poly(&self, n: usize, v: &Self) -> Self {
        assert_eq!(self.variables(), v.variables());

        if v.is_constant() {
            return self.replace(n, &v.lcoeff());
        }

        // write self = sum_d c_d * x_n^d and compute sum_d c_d * v^d, multiplying each
        // c_d by a cached power of v and sorting the terms of all products once
        let mut parts: Vec<(usize, Self)> = vec![];

        // index the parts by degree directly, unless the degrees are sparse
        let max_degree = self.degree(n).to_u32() as usize;
        let mut dense_index = if max_degree <= 4 * self.nterms() + 16 {
            vec![usize::MAX; max_degree + 1]
        } else {
            vec![]
        };
        let mut sparse_index: HashMap<usize, usize> = HashMap::default();

        let mut exp = vec![E::zero(); self.nvars()];
        for t in self {
            let d = t.exponents[n].to_u32() as usize;
            let index = if dense_index.is_empty() {
                *sparse_index.entry(d).or_insert(parts.len())
            } else {
                if dense_index[d] == usize::MAX {
                    dense_index[d] = parts.len();
                }
                dense_index[d]
            };
            if index == parts.len() {
                parts.push((d, self.zero()));
            }

            // the terms with the same power of x_n are in lex order, so every part stays sorted
            exp.copy_from_slice(t.exponents);
            exp[n] = E::zero();
            let part = &mut parts[index].1;
            part.coefficients.push(t.coefficient.clone());
            part.exponents.extend_from_slice(&exp);
        }

        parts.sort_unstable_by_key(|(d, _)| *d);

        let mut coefficients = vec![];
        let mut exponents = vec![];
        let mut power = self.one();
        let mut power_degree = 0;
        for (d, part) in parts {
            if d > power_degree {
                power = &power * &v.pow(d - power_degree);
                power_degree = d;
            }

            let product = if d == 0 { part } else { &part * &power };
            coefficients.extend(product.coefficients);
            exponents.extend(product.exponents);
        }

        Self::fill_coefficient_list(self.zero(), coefficients, exponents)
    }

    /// Replace all variables except `v` in the polynomial by elements from
    /// the ring.
    pub fn replace_except(
        &self,
        v: usize,
        r: &[(usize, F::Element)],
        cache: &mut [Vec<F::Element>],
    ) -> MultivariatePolynomial<F, E, LexOrder> {
        let mut tm: HashMap<E, F::Element> = HashMap::new();

        for t in self {
            let mut c = t.coefficient.clone();
            for (n, vv) in r {
                let p = t.exponents[*n].to_i32() as usize;
                if p > 0 {
                    if p < cache[*n].len() {
                        if self.ring().is_zero(&cache[*n][p]) {
                            cache[*n][p] = self.ring().pow(vv, p as u64);
                        }

                        self.ring().mul_assign(&mut c, &cache[*n][p]);
                    } else {
                        self.ring()
                            .mul_assign(&mut c, &self.ring().pow(vv, p as u64));
                    }
                }
            }

            tm.entry(t.exponents[v])
                .and_modify(|e| self.ring().add_assign(e, &c))
                .or_insert(c);
        }

        // the terms come from a hash map, so sort them once
        let mut coefficients = Vec::with_capacity(tm.len());
        let mut exponents = Vec::with_capacity(tm.len() * self.nvars());
        let mut e = vec![E::zero(); self.nvars()];
        for (k, c) in tm {
            e[v] = k;
            coefficients.push(c);
            exponents.extend_from_slice(&e);
        }
        Self::fill_coefficient_list(self.zero(), coefficients, exponents)
    }

    /// Shift a variable `var` to `var+shift`.
    pub fn shift_var(&self, var: usize, shift: &F::Element) -> Self {
        let d = self.degree(var).to_i32() as usize;

        let y_poly = self.to_univariate_polynomial_list(var);

        let mut v = vec![self.zero(); d + 1];
        for (x_poly, p) in y_poly {
            v[p.to_i32() as usize] = x_poly;
        }

        for k in 0..d {
            for j in (k..d).rev() {
                v[j] = &v[j] + &v[j + 1].clone().mul_coeff(shift.clone());
            }
        }

        let mut shifted_coefficients = Vec::with_capacity(v.len());
        for (i, mut v) in v.into_iter().enumerate() {
            for x in v.exponents.chunks_mut(self.nvars()) {
                x[var] = E::from_i32(i as i32);
            }
            shifted_coefficients.push(v);
        }

        self.merge_shifted_univariate_coefficients(shifted_coefficients)
    }

    /// Shift several variables by elements of the coefficient ring.
    ///
    /// Each `(variable, shift)` pair replaces `x_variable` by `x_variable + shift`.
    /// Variable indices refer to the order returned by [`Self::get_vars`].
    /// The variable list is preserved. Empty or zero shifts leave the polynomial unchanged.
    ///
    /// Expands each monomial with the binomial theorem, caches powers of each shift,
    /// and merges equal monomials before sorting the result.
    ///
    /// # Panics
    ///
    /// Panics if an index is out of bounds or occurs more than once, including for
    /// zero polynomials and zero shifts.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use symbolica::prelude::*;
    /// let f = parse!("x*y")
    ///     .to_polynomial::<_, u8>(&Q, [symbol!("x"), symbol!("y")]);
    /// let shifted = f.shift_vars(&[(0, &1.into()), (1, &2.into())]);
    /// assert_eq!(shifted, f.shift_var(0, &1.into()).shift_var(1, &2.into()));
    /// ```
    pub fn shift_vars(&self, shifts: &[(usize, &F::Element)]) -> Self {
        let mut seen = vec![false; self.nvars()];
        for &(variable, _) in shifts {
            assert!(variable < self.nvars(), "Variable index out of bounds");
            assert!(!seen[variable], "Variable index appears more than once");
            seen[variable] = true;
        }

        if self.is_zero() || shifts.is_empty() {
            return self.clone();
        }

        let ring = self.ring();
        let mut shift_powers = Vec::with_capacity(shifts.len());
        for &(variable, shift) in shifts {
            if ring.is_zero(shift) {
                continue;
            }
            let degree = self.degree(variable).to_u32() as usize;
            if degree == 0 {
                continue;
            }

            let mut powers = Vec::with_capacity(degree + 1);
            powers.push(ring.one());
            for exponent in 0..degree {
                powers.push(ring.mul(&powers[exponent], shift));
            }
            shift_powers.push((variable, powers));
        }
        if shift_powers.is_empty() {
            return self.clone();
        }

        let mut terms: HashMap<Vec<E>, F::Element> = HashMap::with_capacity(self.nterms());
        for term in self {
            let mut expanded = vec![(term.exponents.to_vec(), term.coefficient.clone())];
            for (variable, powers) in &shift_powers {
                let exponent = term.exponents[*variable].to_u32() as usize;
                if exponent == 0 {
                    continue;
                }

                // Compute each binomial factor once for this expansion. Integer division
                // keeps this valid in rings of any characteristic.
                let mut factors = Vec::with_capacity(exponent + 1);
                let mut binomial = Integer::from(1);
                for j in 0..=exponent {
                    let factor = ring.mul(&ring.nth(binomial.clone()), &powers[exponent - j]);
                    if !ring.is_zero(&factor) {
                        factors.push((E::from_u32(j as u32), factor));
                    }
                    if j < exponent {
                        binomial *= (exponent - j) as i64;
                        binomial /= (j + 1) as i64;
                    }
                }

                let mut next = Vec::new();
                for (exponents, coefficient) in expanded {
                    for (exponent, factor) in &factors {
                        let coefficient = ring.mul(&coefficient, factor);
                        if ring.is_zero(&coefficient) {
                            continue;
                        }
                        let mut exponents = exponents.clone();
                        exponents[*variable] = *exponent;
                        next.push((exponents, coefficient));
                    }
                }
                expanded = next;
            }

            for (exponents, coefficient) in expanded {
                terms
                    .entry(exponents)
                    .and_modify(|sum| ring.add_assign(sum, &coefficient))
                    .or_insert(coefficient);
            }
        }

        let mut coefficients = Vec::with_capacity(terms.len());
        let mut exponents = Vec::with_capacity(terms.len() * self.nvars());
        for (term_exponents, coefficient) in terms {
            if !ring.is_zero(&coefficient) {
                coefficients.push(coefficient);
                exponents.extend_from_slice(&term_exponents);
            }
        }
        Self::fill_coefficient_list(self.zero(), coefficients, exponents)
    }

    /// Merge sorted coefficient polynomials after assigning each one a distinct
    /// exponent in the shifted variable.
    ///
    /// The distinct exponent makes their monomial supports disjoint. A heap tracks
    /// the next monomial of each coefficient polynomial so every term is appended
    /// once without repeatedly scanning all coefficient degrees.
    fn merge_shifted_univariate_coefficients(&self, mut coefficients: Vec<Self>) -> Self {
        let capacity = coefficients.iter().map(|p| p.nterms()).sum();
        let mut poly = self.zero_with_capacity(capacity);
        let mut indices = vec![0usize; coefficients.len()];
        let mut heap: SmallVec<[usize; 32]> = SmallVec::with_capacity(coefficients.len());

        for (coefficient_index, coefficient) in coefficients.iter().enumerate() {
            if coefficient.is_zero() {
                continue;
            }

            heap.push(coefficient_index);
            let mut child = heap.len() - 1;
            while child > 0 {
                let parent = (child - 1) / 2;
                let child_poly = heap[child];
                let parent_poly = heap[parent];
                if !LexOrder::cmp(
                    coefficients[child_poly].exponents(indices[child_poly]),
                    coefficients[parent_poly].exponents(indices[parent_poly]),
                )
                .is_lt()
                {
                    break;
                }
                heap.swap(child, parent);
                child = parent;
            }
        }

        while let Some(&next_poly) = heap.first() {
            let next_term = indices[next_poly];
            let coefficient = std::mem::replace(
                &mut coefficients[next_poly].coefficients[next_term],
                self.ring().zero(),
            );
            let exponents = coefficients[next_poly].exponents(next_term);
            debug_assert!(
                poly.is_zero() || LexOrder::cmp(poly.last_exponents(), exponents).is_lt(),
                "shifted coefficient streams must have disjoint sorted supports"
            );
            poly.coefficients.push(coefficient);
            poly.exponents.extend_from_slice(exponents);
            indices[next_poly] += 1;

            if indices[next_poly] == coefficients[next_poly].nterms() {
                heap.swap_remove(0);
            }

            if heap.is_empty() {
                continue;
            }

            let mut parent = 0;
            loop {
                let left = 2 * parent + 1;
                if left >= heap.len() {
                    break;
                }
                let right = left + 1;
                let mut child = left;
                if right < heap.len() {
                    let left_poly = heap[left];
                    let right_poly = heap[right];
                    if LexOrder::cmp(
                        coefficients[right_poly].exponents(indices[right_poly]),
                        coefficients[left_poly].exponents(indices[left_poly]),
                    )
                    .is_lt()
                    {
                        child = right;
                    }
                }

                let parent_poly = heap[parent];
                let child_poly = heap[child];
                if !LexOrder::cmp(
                    coefficients[child_poly].exponents(indices[child_poly]),
                    coefficients[parent_poly].exponents(indices[parent_poly]),
                )
                .is_lt()
                {
                    break;
                }
                heap.swap(parent, child);
                parent = child;
            }
        }

        poly
    }

    /// Compute the inverse of the univariate polynomial in `var` up until `pow` using Newton's method.
    pub fn inverse_univariate(&self, var: usize, pow: E) -> Self {
        let mut g = self.constant(
            self.ring()
                .try_div(&self.ring().one(), &self.get_constant())
                .unwrap(),
        );
        let mut exp = E::one();
        while exp < pow {
            exp = exp * E::from_u32(2);
            let h = g.clone().mul_coeff(self.ring().nth(2.into()))
                - self * &(&g * &g).mod_var(var, exp);
            g = h.mod_var(var, exp);
        }
        g
    }
}

impl<F: Ring, E: Exponent> MultivariatePolynomial<F, E, LexOrder> {
    /// Check if all exponents are positive.
    pub fn is_polynomial(&self) -> bool {
        self.is_zero() || self.exponents.iter().all(|e| *e >= E::zero())
    }

    /// Get the leading coefficient under a given variable ordering.
    /// This operation is O(n) if the variables are out of order.
    pub fn lcoeff_varorder(&self, vars: &[usize]) -> F::Element {
        if vars.windows(2).all(|s| s[0] < s[1]) {
            return self.lcoeff();
        }

        let mut highest = vec![E::zero(); self.nvars()];
        let mut highestc = &self.ring().zero();

        'nextmon: for m in self.into_iter() {
            let mut more = false;
            for &v in vars {
                if more {
                    highest[v] = m.exponents[v];
                } else {
                    match m.exponents[v].cmp(&highest[v]) {
                        Ordering::Less => {
                            continue 'nextmon;
                        }
                        Ordering::Greater => {
                            highest[v] = m.exponents[v];
                            more = true;
                        }
                        Ordering::Equal => {}
                    }
                }
            }
            highestc = m.coefficient;
        }
        debug_assert!(!self.ring().is_zero(highestc));
        highestc.clone()
    }

    /// Get the leading coefficient of a multivariate polynomial viewed as a
    /// univariate polynomial in `x`.
    pub fn univariate_lcoeff(&self, x: usize) -> MultivariatePolynomial<F, E, LexOrder> {
        let d = self.degree(x);
        let mut lcoeff = self.zero();

        if self.coefficients.is_empty() {
            return lcoeff;
        }

        if d == E::zero() {
            return self.clone();
        }

        let mut e = vec![E::zero(); self.nvars()];
        for t in self {
            if t.exponents[x] == d {
                e.copy_from_slice(t.exponents);
                e[x] = E::zero();
                lcoeff.append_monomial_back_nonzero(t.coefficient.clone(), &e);
            }
        }

        lcoeff
    }

    /// Count the number of terms that have the maximum degree in the given variable.
    pub fn terms_with_max_degree(&self, x: usize) -> usize {
        let mut max_degree = self.exponents[x];
        let mut count = 0;
        for t in 1..self.nterms() {
            let e = self.exponents[t * self.nvars() + x];
            if e == max_degree {
                count += 1;
            } else if e > max_degree {
                max_degree = e;
                count = 1;
            }
        }
        count
    }

    /// Get the bivariate degree of a multivariate polynomial viewed as a bivariate polynomial in the first two variables.
    pub fn bivariate_deg(&self) -> (E, E) {
        if self.is_zero() {
            return (E::zero(), E::zero());
        }

        let mut d = self.exponents[0];
        let mut d1 = self.exponents[1];
        let nvars = self.nvars();
        assert!(self.exponents.len() == self.nterms() * nvars);
        for e in 0..self.nterms() {
            if self.exponents[e * nvars] > d {
                d = self.exponents[e * nvars];
                d1 = self.exponents[e * nvars + 1];
            } else if self.exponents[e * nvars] == d && self.exponents[e * nvars + 1] > d1 {
                d1 = self.exponents[e * nvars + 1];
            }
        }
        (d, d1)
    }

    /// Get the leading coefficient of a multivariate polynomial viewed as a bivariate polynomial in the first two variables.
    pub fn bivariate_lcoeff(&self) -> MultivariatePolynomial<F, E, LexOrder> {
        let mut lcoeff = self.zero();

        if self.coefficients.is_empty() {
            return lcoeff;
        }

        let (d, d1) = self.bivariate_deg();

        let mut e = vec![E::zero(); self.nvars()];
        for t in self {
            if t.exponents[0] == d && t.exponents[1] == d1 {
                e.copy_from_slice(t.exponents);
                e[0] = E::zero();
                e[1] = E::zero();
                lcoeff.append_monomial_back_nonzero(t.coefficient.clone(), &e);
            }
        }

        lcoeff
    }

    /// Get the leading coefficient viewed as a polynomial
    /// in all variables except the last variable `n`.
    pub fn lcoeff_last(&self, n: usize) -> MultivariatePolynomial<F, E, LexOrder> {
        if self.is_zero() {
            return self.clone();
        }
        // the last variable should have the least sorting priority,
        // so the last term should still be the lcoeff
        let last = self.last_exponents();

        let mut res = self.zero();
        let mut e: SmallVec<[E; INLINED_EXPONENTS]> = smallvec![E::zero(); self.nvars()];

        for t in (0..self.nterms()).rev() {
            if (0..self.nvars() - 1).all(|i| self.exponents(t)[i] == last[i] || i == n) {
                e[n] = self.exponents(t)[n];
                res.append_monomial_nonzero(self.coefficients[t].clone(), &e);
                e[n] = E::zero();
            } else {
                break;
            }
        }

        res
    }

    /// Get the leading coefficient viewed as a polynomial
    /// in all variables with order as described in `vars` except the last variable in `vars`.
    /// This operation is O(n) if the variables are out of order.
    pub fn lcoeff_last_varorder(&self, vars: &[usize]) -> MultivariatePolynomial<F, E, LexOrder> {
        if self.is_zero() {
            return self.clone();
        }

        if vars.windows(2).all(|s| s[0] < s[1]) {
            return self.lcoeff_last(*vars.last().unwrap());
        }

        let (vars, lastvar) = vars.split_at(vars.len() - 1);

        let mut highest = vec![E::zero(); self.nvars()];
        let mut indices = Vec::with_capacity(10);

        'nextmon: for (i, m) in self.into_iter().enumerate() {
            let mut more = false;
            for &v in vars {
                if more {
                    highest[v] = m.exponents[v];
                } else {
                    match m.exponents[v].cmp(&highest[v]) {
                        Ordering::Less => {
                            continue 'nextmon;
                        }
                        Ordering::Greater => {
                            highest[v] = m.exponents[v];
                            indices.clear();
                            more = true;
                        }
                        Ordering::Equal => {}
                    }
                }
            }
            indices.push(i);
        }

        let mut res = self.zero();
        let mut e = vec![E::zero(); self.nvars()];
        for i in indices {
            e[lastvar[0]] = self.exponents(i)[lastvar[0]];
            res.append_monomial_nonzero(self.coefficients[i].clone(), &e);
            e[lastvar[0]] = E::zero();
        }
        res
    }

    /// Change the order of the variables in the polynomial, using `order`.
    /// The map can also be reversed, by setting `inverse` to `true`.
    pub(crate) fn rearrange_impl(
        &self,
        order: &[usize],
        inverse: bool,
        update_variables: bool,
    ) -> MultivariatePolynomial<F, E, LexOrder> {
        let mut new_exp = vec![E::zero(); self.nterms() * self.nvars()];
        for (e, er) in new_exp.chunks_mut(self.nvars()).zip(self.exponents_iter()) {
            for x in 0..order.len() {
                if !inverse {
                    e[x] = er[order[x]];
                } else {
                    e[order[x]] = er[x];
                }
            }
        }

        let mut indices: Vec<usize> = (0..self.nterms()).collect();
        indices.sort_unstable_by_key(|&i| &new_exp[i * self.nvars()..(i + 1) * self.nvars()]);

        let mut res = self.zero_with_capacity(self.nterms());

        for i in indices {
            res.append_monomial_back_nonzero(
                self.coefficients[i].clone(),
                &new_exp[i * self.nvars()..(i + 1) * self.nvars()],
            );
        }

        if update_variables {
            let mut vm = self.variables().as_ref().clone();
            for x in 0..order.len() {
                if !inverse {
                    vm[x] = self.variables()[order[x]].clone();
                } else {
                    vm[order[x]] = self.variables()[x].clone();
                }
            }

            res.set_variables(Arc::new(vm));
        }

        res
    }

    /// Change the order of the variables in the polynomial, using `order`.
    /// The map can also be reversed, by setting `inverse` to `true`.
    pub fn rearrange(
        &self,
        order: &[usize],
        inverse: bool,
    ) -> MultivariatePolynomial<F, E, LexOrder> {
        self.rearrange_impl(order, inverse, true)
    }

    /// Change the order of the variables in the polynomial, using `order`.
    /// The order may contain `None`, to signal unmapped indices. This operation
    /// allows the polynomial to grow in size.
    pub fn rearrange_with_growth(
        &self,
        order: &[PolyVariable],
    ) -> Result<MultivariatePolynomial<F, E, LexOrder>, String> {
        let new_order: Vec<_> = order
            .iter()
            .map(|x| self.variables().iter().position(|e| e == x))
            .collect();

        for (i, v) in self.variables().iter().enumerate() {
            if !new_order.contains(&Some(i)) && self.contains(i) {
                return Err(format!("Variable {v} is not in the new order"));
            }
        }

        if self.is_constant() {
            return Ok(MultivariatePolynomial::new(
                self.ring(),
                self.nterms().into(),
                Arc::new(order.to_vec()),
            )
            .constant(self.get_constant()));
        }

        let mut new_exp = vec![E::zero(); self.nterms() * order.len()];
        for (e, er) in new_exp.chunks_mut(order.len()).zip(self.exponents_iter()) {
            for x in 0..new_order.len() {
                if let Some(v) = new_order[x] {
                    e[x] = er[v];
                }
            }
        }

        let mut indices: Vec<usize> = (0..self.nterms()).collect();
        indices.sort_unstable_by_key(|&i| &new_exp[i * order.len()..(i + 1) * order.len()]);

        let mut res = MultivariatePolynomial::new(
            self.ring(),
            self.nterms().into(),
            Arc::new(order.to_vec()),
        );

        for i in indices {
            res.append_monomial_back_nonzero(
                self.coefficients[i].clone(),
                &new_exp[i * order.len()..(i + 1) * order.len()],
            );
        }

        Ok(res)
    }

    /// Compute `self^pow`.
    pub fn pow(&self, pow: usize) -> Self {
        if pow == 0 {
            return self.one();
        }
        if pow == 1 {
            return self.clone();
        }

        if self.is_constant() {
            return self.constant(self.ring().pow(&self.lcoeff(), pow as u64));
        }

        if self.coefficients.len() == 1 {
            return self.monomial(
                self.ring().pow(&self.coefficients[0], pow as u64),
                self.exponents
                    .iter()
                    .map(|x| *x * E::from_i32(pow as i32))
                    .collect(),
            );
        }

        // heuristic for when to use heap_pow
        if pow > 10 || (0..self.nvars()).all(|x| self.degree(x) <= E::from_i32(2)) {
            // the heap_pow recurrence divides by integers up to the degree of the result,
            // which may be a division by 0 if the characteristic is non-zero
            if self.ring().characteristic() == 0
                || self.nvars() == 1
                    && Integer::from(self.degree(0).to_i32() as u64) * Integer::from(pow as u64)
                        < self.ring().characteristic()
            {
                return self.heap_pow(pow);
            }
        }

        // perform repeated multiplication instead of binary exponentiation, as
        // the latter is often much slower for sparse polynomials
        let mut res = self * self;
        for _ in 2..pow {
            res = &res * self;
        }
        res
    }

    /// View the polynomial as a polynomial in the given variables, with all
    /// remaining variables in the coefficient ring.
    pub fn to_polynomial_in(
        &self,
        vars: &[usize],
    ) -> MultivariatePolynomial<PolynomialRing<F, E>, E, LexOrder> {
        let split = self.to_multivariate_polynomial_list(vars, true);

        let mut exponents = vec![];
        let mut coefficients = vec![];

        for (e, c) in split {
            coefficients.push(c);
            exponents.extend(vars.iter().map(|i| e[*i]));
        }

        let vars = Arc::new(
            vars.iter()
                .map(|i| self.variables()[*i].clone())
                .collect::<Vec<_>>(),
        );

        let ring = PolynomialRing::new(self.ring().clone());

        MultivariatePolynomial::from_coefficient_list(coefficients, exponents, vars, &ring)
    }

    /// View this polynomial as a dense univariate polynomial in variable `var`,
    /// with polynomial coefficients in the remaining variables. `var` indexes
    /// [`Self::variables`]; its exponents must be nonnegative.
    pub fn to_univariate(&self, var: usize) -> UnivariatePolynomial<PolynomialRing<F, E>> {
        let c = self.to_univariate_polynomial_list(var);

        let mut p = UnivariatePolynomial::new(
            &PolynomialRing::from_poly(self),
            None,
            Arc::new(self.variables()[var].clone()),
        );

        if c.is_empty() {
            return p;
        }

        p.coefficients = vec![self.zero(); c.last().unwrap().1.to_i32() as usize + 1];
        for (q, e) in c {
            if e < E::zero() {
                panic!("Negative exponent in univariate conversion");
            }

            p.coefficients[e.to_i32() as usize] = q;
        }

        p
    }

    /// Convert a polynomial that depends only on variable `var` to a dense
    /// univariate polynomial over the same coefficient ring.
    ///
    /// `var` indexes [`Self::variables`]. The caller must ensure all other
    /// variable exponents are zero and the exponents of `var` are nonnegative.
    pub fn to_univariate_from_univariate(&self, var: usize) -> UnivariatePolynomial<F> {
        let mut p =
            UnivariatePolynomial::new(self.ring(), None, Arc::new(self.variables()[var].clone()));

        if self.is_zero() {
            return p;
        }

        p.coefficients = vec![p.ring.zero(); self.degree(var).to_i32() as usize + 1];
        for (q, e) in self.coefficients.iter().zip(self.exponents_iter()) {
            if e[var] < E::zero() {
                panic!("Negative exponent in univariate conversion");
            }

            p.coefficients[e[var].to_i32() as usize] = q.clone();
        }

        p
    }

    /// Create a univariate polynomial coefficient list out of a multivariate polynomial.
    /// The output is sorted in the degree.
    pub fn to_univariate_polynomial_list(
        &self,
        x: usize,
    ) -> Vec<(MultivariatePolynomial<F, E, LexOrder>, E)> {
        if self.coefficients.is_empty() {
            return vec![];
        }

        let first_degree = self.exponents(0)[x].to_i32();
        let (mut min_degree, mut max_degree) = (first_degree, first_degree);
        for exponents in self.exponents_iter().skip(1) {
            let degree = exponents[x].to_i32();
            min_degree = min_degree.min(degree);
            max_degree = max_degree.max(degree);
        }

        let degree_span = (i64::from(max_degree) - i64::from(min_degree) + 1)
            .try_into()
            .expect("polynomial degree range does not fit in memory");
        let mut coefficients: Vec<Option<Self>> =
            std::iter::repeat_with(|| None).take(degree_span).collect();
        let mut coefficient_exponents: SmallVec<[E; INLINED_EXPONENTS]> =
            smallvec![E::zero(); self.nvars()];

        for (coefficient, exponents) in self.coefficients.iter().zip(self.exponents_iter()) {
            let index = usize::try_from(i64::from(exponents[x].to_i32()) - i64::from(min_degree))
                .expect("coefficient degree must be in the polynomial degree range");
            coefficient_exponents.copy_from_slice(exponents);
            coefficient_exponents[x] = E::zero();

            // Terms in one degree bucket form a sorted subsequence of the input.
            // Clearing their equal x coordinate therefore preserves strict Lex order.
            coefficients[index]
                .get_or_insert_with(|| self.zero())
                .append_monomial_back_nonzero(coefficient.clone(), &coefficient_exponents);
        }

        coefficients
            .into_iter()
            .enumerate()
            .filter_map(|(offset, coefficient)| {
                coefficient.map(|coefficient| {
                    let degree = i64::from(min_degree) + offset as i64;
                    let degree = i32::try_from(degree)
                        .expect("coefficient degree must remain in the exponent range");
                    (coefficient, E::from_i32(degree))
                })
            })
            .collect()
    }

    /// Split the polynomial as a polynomial in `xs` if include is true,
    /// else excluding `xs`.
    pub fn to_multivariate_polynomial_list(
        &self,
        xs: &[usize],
        include: bool,
    ) -> HashMap<SmallVec<[E; INLINED_EXPONENTS]>, MultivariatePolynomial<F, E, LexOrder>> {
        let hasher = crate::utils::thread_local_hash_state();
        if self.coefficients.is_empty() {
            return HashMap::with_hasher(hasher);
        }

        // All outputs share one context created for this call, instead of each output cloning
        // (and later dropping) `self`'s context, which may be shared by many threads.
        let template = Self::from_context(
            None,
            Arc::new(PolynomialContext::new(
                self.ring().clone(),
                self.variables().clone(),
            )),
        );
        let nvars = self.nvars();
        let mut tm: HashMap<
            SmallVec<[E; INLINED_EXPONENTS]>,
            MultivariatePolynomial<F, E, LexOrder>,
        > = HashMap::with_hasher(hasher);
        let mut e_not_in_xs = smallvec![E::zero(); nvars];
        let mut e_in_xs = smallvec![E::zero(); nvars];
        for (term, coefficient) in self.coefficients.iter().enumerate() {
            let exponents = &self.exponents[term * nvars..(term + 1) * nvars];
            for (i, ee) in exponents.iter().enumerate() {
                e_not_in_xs[i] = *ee;
                e_in_xs[i] = E::zero();
            }

            for x in xs {
                e_in_xs[*x] = e_not_in_xs[*x];
                e_not_in_xs[*x] = E::zero();
            }

            if include {
                tm.entry(e_in_xs.clone())
                    .and_modify(|x| x.append_monomial(coefficient.clone(), &e_not_in_xs))
                    .or_insert_with(|| {
                        template.monomial(coefficient.clone(), e_not_in_xs.to_vec())
                    });
            } else {
                tm.entry(e_not_in_xs.clone())
                    .and_modify(|x| x.append_monomial(coefficient.clone(), &e_in_xs))
                    .or_insert_with(|| template.monomial(coefficient.clone(), e_in_xs.to_vec()));
            }
        }

        tm
    }

    pub(crate) fn mul_univariate_dense(&self, rhs: &Self, max_pow: Option<usize>) -> Self {
        if self.is_constant() {
            if let Some(m) = max_pow
                && let Some(var) = rhs.last_exponents().iter().position(|e| *e != E::zero())
                && rhs.degree(var).to_i32() > m as i32
            {
                return rhs
                    .mod_var(var, E::from_i32(m as i32 + 1))
                    .mul_coeff(self.lcoeff());
            }
            return rhs.clone().mul_coeff(self.lcoeff());
        }

        if rhs.is_constant() {
            if let Some(m) = max_pow
                && let Some(var) = self.last_exponents().iter().position(|e| *e != E::zero())
                && self.degree(var).to_i32() > m as i32
            {
                return self
                    .mod_var(var, E::from_i32(m as i32 + 1))
                    .mul_coeff(rhs.lcoeff());
            }
            return self.clone().mul_coeff(rhs.lcoeff());
        }

        let var = self
            .last_exponents()
            .iter()
            .position(|e| *e != E::zero())
            .unwrap();

        let d1 = self.degree(var);
        let d2 = rhs.degree(var);
        let mut max = (d1.to_i32() + d2.to_i32()) as usize;
        if let Some(m) = max_pow {
            max = max.min(m);
        }

        let mut coeffs = vec![self.ring().zero(); max + 1];

        for x in self {
            for y in rhs {
                let pos = x.exponents[var].to_i32() + y.exponents[var].to_i32();
                if pos as usize > max {
                    continue;
                }

                self.ring()
                    .add_mul_assign(&mut coeffs[pos as usize], x.coefficient, y.coefficient);
            }
        }

        let mut exp = vec![E::zero(); self.nvars()];
        let mut res = self.zero_with_capacity(coeffs.len());
        for (p, c) in coeffs.into_iter().enumerate() {
            if !self.ring().is_zero(&c) {
                exp[var] = E::from_i32(p as i32);
                res.append_monomial_back_nonzero(c, &exp);
            }
        }
        res
    }

    /// Synthetic division for univariate polynomials, where `div` is monic.
    pub(crate) fn quot_rem_univariate_monic(
        &self,
        div: &MultivariatePolynomial<F, E, LexOrder>,
    ) -> (
        MultivariatePolynomial<F, E, LexOrder>,
        MultivariatePolynomial<F, E, LexOrder>,
    ) {
        debug_assert_eq!(div.lcoeff(), self.ring().one());
        if self.is_zero() {
            return (self.clone(), self.clone());
        }

        let Some(var) = div
            .last_exponents()
            .iter()
            .position(|exponent| !exponent.is_zero())
        else {
            // The only monic constant polynomial is one.
            return (self.clone(), self.zero());
        };

        debug_assert_eq!(self.get_vars_ref(), div.get_vars_ref());
        debug_assert!(self.is_polynomial() && div.is_polynomial());
        debug_assert!(
            self.exponents_iter()
                .chain(div.exponents_iter())
                .all(|exponents| exponents
                    .iter()
                    .enumerate()
                    .all(|(index, exponent)| index == var || exponent.is_zero()))
        );

        let div_degree = div.degree(var).to_i32() as usize;
        let dividend_degree = self.degree(var).to_i32() as usize;
        if dividend_degree < div_degree {
            return (self.zero(), self.clone());
        }

        let mut coefficients = vec![self.ring().zero(); dividend_degree + 1];
        for term in self {
            coefficients[term.exponents[var].to_i32() as usize] = term.coefficient.clone();
        }

        let quotient_degree = dividend_degree - div_degree;
        let mut quotient_coefficients = vec![self.ring().zero(); quotient_degree + 1];
        // The degrees are processed from the top and only lower degrees are updated,
        // so the coefficients can be popped instead of being replaced by a zero.
        for degree in (div_degree..=dividend_degree).rev() {
            let coefficient = coefficients.pop().unwrap();
            debug_assert_eq!(coefficients.len(), degree);
            if self.ring().is_zero(&coefficient) {
                continue;
            }

            for term in div {
                let term_degree = term.exponents[var].to_i32() as usize;
                if term_degree == div_degree {
                    continue;
                }

                self.ring().sub_mul_assign(
                    &mut coefficients[degree - div_degree + term_degree],
                    term.coefficient,
                    &coefficient,
                );
            }
            quotient_coefficients[degree - div_degree] = coefficient;
        }

        let mut exponent = vec![E::zero(); self.nvars()];
        let mut q = self.zero_with_capacity(quotient_coefficients.len());
        for (degree, coefficient) in quotient_coefficients.into_iter().enumerate() {
            if !self.ring().is_zero(&coefficient) {
                exponent[var] = E::from_i32(degree as i32);
                q.append_monomial_back_nonzero(coefficient, &exponent);
            }
        }

        let mut r = self.zero_with_capacity(div_degree);
        for (degree, coefficient) in coefficients.into_iter().take(div_degree).enumerate() {
            if !self.ring().is_zero(&coefficient) {
                exponent[var] = E::from_i32(degree as i32);
                r.append_monomial_back_nonzero(coefficient, &exponent);
            }
        }

        #[cfg(test)]
        {
            if !(&q * div + r.clone() - self.clone()).is_zero() {
                panic!("Division failed: ({self})/({div}): q={q}, r={r}");
            }
        }

        (q, r)
    }

    fn mul_dense(
        &self,
        rhs: &MultivariatePolynomial<F, E, LexOrder>,
    ) -> Option<MultivariatePolynomial<F, E, LexOrder>> {
        if !self.is_polynomial() || !rhs.is_polynomial() {
            return None;
        }

        let max_degs_rev = (0..self.nvars())
            .rev()
            .map(|i| 1 + self.degree(i).to_i32() as usize + rhs.degree(i).to_i32() as usize)
            .collect::<Vec<_>>();

        let active_variable_count = max_degs_rev.iter().filter(|radix| **radix > 1).count();
        let univariate = active_variable_count == 1;
        let use_generic_univariate_dense = max_degs_rev.iter().sum::<usize>() < 10000;

        let mut total: usize = 1;
        for x in &max_degs_rev {
            if *x > MAX_DENSE_MUL_BUFFER_SIZE {
                return None;
            }

            if let Some(r) = total.checked_mul(*x) {
                total = r;
            } else {
                return None;
            }
        }

        if total > MAX_DENSE_MUL_BUFFER_SIZE {
            return None;
        }

        if !univariate && !mixed_radix_dense_work_is_bounded(total, self.nterms(), rhs.nterms()) {
            return None;
        }

        let pair_products = self.nterms().saturating_mul(rhs.nterms());
        let last_active_radix = max_degs_rev.iter().rposition(|radix| *radix > 1);
        let cache_sized_chunked_inner_len = last_active_radix.and_then(|last_active| {
            let mut inner_len = 1usize;
            let mut preferred = None;
            for radix in &max_degs_rev[..last_active] {
                inner_len = inner_len.checked_mul(*radix)?;
                if cache_sized_chunked_dense_mul_is_preferred(
                    active_variable_count,
                    total,
                    pair_products,
                    inner_len,
                ) {
                    preferred = Some(inner_len);
                }
            }
            preferred
        });
        let sparse_large_chunked_inner_len = if self.nvars() >= MIN_CHUNKED_DENSE_VARIABLES
            && total > pair_products
            && let Some(last_active) = last_active_radix
            && let Some(inner_len) = max_degs_rev[..last_active]
                .iter()
                .try_fold(1usize, |product, radix| product.checked_mul(*radix))
            && let Some(shape) = self.total_degree_dense_mul_shape(rhs)
            && chunked_dense_mul_is_preferred(
                self.nvars(),
                total,
                pair_products,
                shape.1,
                inner_len,
            ) {
            Some(inner_len)
        } else {
            None
        };
        let chunked_inner_len = cache_sized_chunked_inner_len.or(sparse_large_chunked_inner_len);

        #[inline(always)]
        fn to_uni_var<E: Exponent>(s: &[E], max_degs_rev: &[usize]) -> u32 {
            let mut shift = 1;
            let mut res = s.last().unwrap().to_i32() as u32;
            for (ee, &x) in s.iter().rev().skip(1).zip(max_degs_rev) {
                shift *= x as u32;
                res += ee.to_i32() as u32 * shift;
            }
            res
        }

        #[inline(always)]
        fn from_uni_var<E: Exponent>(mut p: u32, max_degs_rev: &[usize], exp: &mut [E]) {
            for (ee, &x) in exp.iter_mut().rev().zip(max_degs_rev) {
                *ee = E::from_i32((p % x as u32) as i32);
                p /= x as u32;
            }
        }

        #[inline(always)]
        fn advance_uni_var<E: Exponent>(mut delta: u32, max_degs_rev: &[usize], exp: &mut [E]) {
            for (ee, &radix) in exp.iter_mut().rev().zip(max_degs_rev) {
                if delta == 0 {
                    break;
                }

                let value = ee.to_i32() as u32 + delta;
                if value < radix as u32 {
                    *ee = E::from_i32(value as i32);
                    delta = 0;
                    break;
                }

                *ee = E::from_i32((value % radix as u32) as i32);
                delta = value / radix as u32;
            }
            debug_assert_eq!(delta, 0);
        }

        let mut uni_exp_self = vec![0; self.coefficients.len()];
        for (es, s) in &mut uni_exp_self.iter_mut().zip(self.exponents_iter()) {
            *es = to_uni_var(s, &max_degs_rev);
        }

        let mut uni_exp_rhs = vec![0; rhs.coefficients.len()];
        for (es, s) in &mut uni_exp_rhs.iter_mut().zip(rhs.exponents_iter()) {
            *es = to_uni_var(s, &max_degs_rev);
        }

        if let Some(coefficients) = self.ring().kernels().polynomial().and_then(|kernels| {
            chunked_inner_len
                .and_then(|inner_len| {
                    kernels.try_chunked_dense_mul(ChunkedDensePolynomialMulRequest {
                        dense: DensePolynomialMulRequest {
                            output_len: total,
                            left_coefficients: &self.coefficients,
                            left_indices: &uni_exp_self,
                            right_coefficients: &rhs.coefficients,
                            right_indices: &uni_exp_rhs,
                        },
                        inner_len,
                    })
                })
                .or_else(|| {
                    kernels.try_dense_mul(DensePolynomialMulRequest {
                        output_len: total,
                        left_coefficients: &self.coefficients,
                        left_indices: &uni_exp_self,
                        right_coefficients: &rhs.coefficients,
                        right_indices: &uni_exp_rhs,
                    })
                })
        }) {
            let mut exp = vec![E::zero(); self.nvars()];
            let mut result = self.zero_with_capacity(coefficients.len());
            let mut previous_position = 0;
            for (position, coefficient) in coefficients {
                debug_assert!(!self.ring().is_zero(&coefficient));
                debug_assert!(result.coefficients.is_empty() || position > previous_position);
                advance_uni_var(position - previous_position, &max_degs_rev, &mut exp);
                previous_position = position;
                result.coefficients.push(coefficient);
                result.exponents.extend_from_slice(&exp);
            }
            return Some(result);
        }

        if univariate {
            return use_generic_univariate_dense.then(|| self.mul_univariate_dense(rhs, None));
        }

        let mut exp = vec![E::zero(); self.nvars()];
        let mut r = self.zero_with_capacity(self.nterms().max(rhs.nterms()));

        // check if we need to use a dense indexing array to save memory
        if total < 1000 {
            let mut coeffs = vec![self.ring().zero(); total];

            for (c1, e1) in self.coefficients.iter().zip(&uni_exp_self) {
                for (c2, e2) in rhs.coefficients.iter().zip(&uni_exp_rhs) {
                    let pos = *e1 as usize + *e2 as usize;
                    self.ring().add_mul_assign(&mut coeffs[pos], c1, c2);
                }
            }

            for (p, c) in coeffs.into_iter().enumerate() {
                if !self.ring().is_zero(&c) {
                    from_uni_var(p as u32, &max_degs_rev, &mut exp);
                    r.append_monomial_back_nonzero(c, &exp);
                }
            }

            Some(r)
        } else {
            let mut coeffs = Vec::with_capacity(self.nterms().max(rhs.nterms()));

            let mut coeff_index = DENSE_MUL_BUFFER.take();

            if coeff_index.len() < total {
                coeff_index.resize(total, 0u32);
            }

            for (c1, e1) in self.coefficients.iter().zip(&uni_exp_self) {
                for (c2, e2) in rhs.coefficients.iter().zip(&uni_exp_rhs) {
                    let pos = *e1 as usize + *e2 as usize;
                    if coeff_index[pos] == 0 {
                        coeffs.push(self.ring().mul(c1, c2));
                        coeff_index[pos] = coeffs.len() as u32;
                    } else {
                        self.ring().add_mul_assign(
                            &mut coeffs[coeff_index[pos] as usize - 1],
                            c1,
                            c2,
                        );
                    }
                }
            }

            for (p, c) in coeff_index[..total].iter_mut().enumerate() {
                if *c != 0 {
                    from_uni_var(p as u32, &max_degs_rev, &mut exp);
                    r.append_monomial(
                        std::mem::replace(&mut coeffs[*c as usize - 1], self.ring().zero()),
                        &exp,
                    );
                    *c = 0;
                }
            }

            DENSE_MUL_BUFFER.set(coeff_index);

            Some(r)
        }
    }

    #[inline(never)]
    fn heap_mul(
        &self,
        rhs: &MultivariatePolynomial<F, E, LexOrder>,
    ) -> MultivariatePolynomial<F, E, LexOrder> {
        // The first operand determines the number of heap rows. Swapping only
        // unequal sizes bounds the heap and makes the recursive call terminate.
        if self.nterms() > rhs.nterms() {
            return rhs.heap_mul(self);
        }

        let degree_sum: Vec<_> = (0..self.nvars())
            .map(|i| self.degree(i).to_i32() as i64 + rhs.degree(i).to_i32() as i64)
            .collect();

        // use a special routine if the exponents can be packed into a u64
        let mut pack_u8 = true;
        let packed_u64_degrees = self.nvars() <= 8
            && degree_sum.iter().all(|deg| {
                if *deg > 255 {
                    pack_u8 = false;
                }

                *deg <= 255 || self.nvars() <= 4 && *deg <= 65535
            });
        if packed_u64_degrees && self.is_polynomial() && rhs.is_polynomial() {
            return self.heap_mul_packed_exp(rhs, pack_u8);
        }

        if let Some(result) = self.try_packed_u16_wide_row_merge_mul(rhs, &degree_sum) {
            return result;
        }

        let mut monomials = Vec::with_capacity(self.nterms() * self.nvars());
        monomials.extend(
            self.exponents(0)
                .iter()
                .zip(rhs.exponents(0))
                .map(|(e1, e2)| *e1 + *e2),
        );

        let monomials = UnsafeCell::new((self.nvars(), monomials));

        // A slot remains immutable while its key is in the heap/cache, or while
        // the popped monomial is still needed for output. Duplicate candidates
        // and fully consumed monomials release their slots for the next product.
        let mut free_monomials = Vec::new();

        /// Exponents live in a slot arena indexed by heap/cache keys. Mutation
        /// through the unsafe cell is restricted to unreferenced slots and
        /// appending storage; comparisons never overlap a mutation.
        #[derive(Clone, Copy)]
        struct Key<'a, E: Exponent> {
            index: usize,
            monomials: &'a UnsafeCell<(usize, Vec<E>)>,
        }

        impl<E: Exponent> PartialEq for Key<'_, E> {
            #[inline(always)]
            fn eq(&self, other: &Self) -> bool {
                unsafe {
                    let b1 = &*self.monomials.get();
                    b1.1.get_unchecked(self.index..self.index + b1.0)
                        == b1.1.get_unchecked(other.index..other.index + b1.0)
                }
            }
        }

        impl<E: Exponent> Eq for Key<'_, E> {}

        impl<E: Exponent> PartialOrd for Key<'_, E> {
            #[inline(always)]
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }

        impl<E: Exponent> Ord for Key<'_, E> {
            #[inline(always)]
            fn cmp(&self, other: &Self) -> Ordering {
                unsafe {
                    let b1 = &*self.monomials.get();
                    b1.1.get_unchecked(self.index..self.index + b1.0)
                        .cmp(b1.1.get_unchecked(other.index..other.index + b1.0))
                }
            }
        }

        impl<E: Exponent> std::hash::Hash for Key<'_, E> {
            #[inline(always)]
            fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
                unsafe {
                    let b = &*self.monomials.get();
                    b.1.get_unchecked(self.index..self.index + b.0).hash(state);
                }
            }
        }

        let mut res = self.zero_with_capacity(self.heap_mul_result_capacity(rhs));

        let mut cache: HashMap<_, Vec<(usize, usize)>> = HashMap::new();
        let mut q_cache: Vec<Vec<(usize, usize)>> = vec![];

        // create a min-heap since our polynomials are sorted smallest to largest
        let mut h: BinaryHeap<Reverse<_>> = BinaryHeap::with_capacity(self.nterms());

        cache.insert(
            Key {
                index: 0,
                monomials: &monomials,
            },
            vec![(0, 0)],
        );
        h.push(Reverse(Key {
            index: 0,
            monomials: &monomials,
        }));

        // i=merged_index[j] signifies that self[i]*other[j] has been merged
        let mut merged_index = vec![0; rhs.nterms()];
        // in_heap[j] signifies that other[j] is in the heap
        let mut in_heap = vec![false; rhs.nterms()];
        in_heap[0] = true;

        while !h.is_empty() {
            let cur_mon = h.pop().unwrap();

            let mut coefficient = self.ring().zero();

            let mut q = cache.remove(&cur_mon.0).unwrap();

            for (i, j) in q.drain(..) {
                self.ring().add_mul_assign(
                    &mut coefficient,
                    &self.coefficients[i],
                    &rhs.coefficients[j],
                );

                merged_index[j] = i + 1;

                if i + 1 < self.nterms() && (j == 0 || merged_index[j - 1] > i + 1) {
                    let m = unsafe {
                        let b = &mut *monomials.get();
                        let index = if let Some(index) = free_monomials.pop() {
                            for (target, (e1, e2)) in b.1[index..index + b.0]
                                .iter_mut()
                                .zip(self.exponents(i + 1).iter().zip(rhs.exponents(j)))
                            {
                                *target = *e1 + *e2;
                            }
                            index
                        } else {
                            let index = b.1.len();
                            b.1.extend(
                                self.exponents(i + 1)
                                    .iter()
                                    .zip(rhs.exponents(j))
                                    .map(|(e1, e2)| *e1 + *e2),
                            );
                            index
                        };

                        Key {
                            index,
                            monomials: &monomials,
                        }
                    };

                    if let Some(e) = cache.get_mut(&m) {
                        e.push((i + 1, j));
                        // The existing key owns its slot; this candidate was
                        // never inserted and can be overwritten immediately.
                        free_monomials.push(m.index);
                    } else {
                        h.push(Reverse(m)); // only add when new
                        if let Some(mut qq) = q_cache.pop() {
                            qq.push((i + 1, j));
                            cache.insert(m, qq);
                        } else {
                            cache.insert(m, vec![(i + 1, j)]);
                        }
                    }
                } else {
                    in_heap[j] = false;
                }

                if j + 1 < rhs.nterms() && !in_heap[j + 1] {
                    let m = unsafe {
                        let b = &mut *monomials.get();
                        let index = if let Some(index) = free_monomials.pop() {
                            for (target, (e1, e2)) in b.1[index..index + b.0]
                                .iter_mut()
                                .zip(self.exponents(i).iter().zip(rhs.exponents(j + 1)))
                            {
                                *target = *e1 + *e2;
                            }
                            index
                        } else {
                            let index = b.1.len();
                            b.1.extend(
                                self.exponents(i)
                                    .iter()
                                    .zip(rhs.exponents(j + 1))
                                    .map(|(e1, e2)| *e1 + *e2),
                            );
                            index
                        };

                        Key {
                            index,
                            monomials: &monomials,
                        }
                    };

                    if let Some(e) = cache.get_mut(&m) {
                        e.push((i, j + 1));
                        // The existing key owns its slot; this candidate was
                        // never inserted and can be overwritten immediately.
                        free_monomials.push(m.index);
                    } else {
                        h.push(Reverse(m)); // only add when new

                        if let Some(mut qq) = q_cache.pop() {
                            qq.push((i, j + 1));
                            cache.insert(m, qq);
                        } else {
                            cache.insert(m, vec![(i, j + 1)]);
                        }
                    }

                    in_heap[j + 1] = true;
                }
            }

            q_cache.push(q);

            if !self.ring().is_zero(&coefficient) {
                res.coefficients.push(coefficient);

                unsafe {
                    let b = &*monomials.get();
                    res.exponents
                        .extend_from_slice(&b.1[cur_mon.0.index..cur_mon.0.index + b.0]);
                }
            }
            // cur_mon has left both collections, and its output exponents
            // have now been copied (or its coefficient canceled to zero).
            free_monomials.push(cur_mon.0.index);
        }

        res
    }

    /// Estimate a bounded result capacity for heap multiplication.
    ///
    /// Every coefficient pair contributes to at most one output term. Reserve that upper bound
    /// when the coefficient and exponent buffers together fit in one mebibyte; larger products
    /// retain the input-sized reservation and grow according to the number of terms encountered.
    fn heap_mul_result_capacity(&self, other: &MultivariatePolynomial<F, E, LexOrder>) -> usize {
        const MAX_PREALLOCATED_BYTES: usize = 1 << 20;

        let input_capacity = self.nterms().max(other.nterms());
        let bytes_per_term = mem::size_of::<F::Element>()
            .saturating_add(self.nvars().saturating_mul(mem::size_of::<E>()))
            .max(1);
        let maximum_terms = MAX_PREALLOCATED_BYTES / bytes_per_term;
        self.nterms()
            .checked_mul(other.nterms())
            .filter(|pair_products| *pair_products <= maximum_terms)
            .unwrap_or(input_capacity)
    }

    /// Heap multiplication, but with the exponents packed into a `u64`.
    /// Each exponent is limited to 65535 if there are four or fewer variables,
    /// or 255 if there are 8 or fewer variables.
    fn heap_mul_packed_exp(
        &self,
        other: &MultivariatePolynomial<F, E, LexOrder>,
        pack_u8: bool,
    ) -> MultivariatePolynomial<F, E, LexOrder> {
        if pack_u8 && let Some(result) = self.try_total_degree_dense_mul(other) {
            return result;
        }

        if pack_u8 && let Some(result) = self.try_packed_u8_row_merge_mul(other) {
            return result;
        }

        let mut res = self.zero_with_capacity(self.heap_mul_result_capacity(other));

        let pack_a: Vec<_> = if pack_u8 {
            self.exponents_iter().map(|c| E::pack(c)).collect()
        } else {
            self.exponents_iter().map(|c| E::pack_u16(c)).collect()
        };
        let pack_b: Vec<_> = if pack_u8 {
            other.exponents_iter().map(|c| E::pack(c)).collect()
        } else {
            other.exponents_iter().map(|c| E::pack_u16(c)).collect()
        };

        let mut cache: BTreeMap<u64, Vec<(usize, usize)>> = BTreeMap::new();
        let mut q_cache: Vec<Vec<(usize, usize)>> = vec![];

        // create a min-heap since our polynomials are sorted smallest to largest
        let mut h: BinaryHeap<Reverse<u64>> = BinaryHeap::with_capacity(self.nterms());

        let monom: u64 = pack_a[0] + pack_b[0];
        cache.insert(monom, vec![(0, 0)]);
        h.push(Reverse(monom));

        // i=merged_index[j] signifies that self[i]*other[j] has been merged
        let mut merged_index = vec![0; other.nterms()];
        // in_heap[j] signifies that other[j] is in the heap
        let mut in_heap = vec![false; other.nterms()];
        in_heap[0] = true;

        while let Some(cur_mon) = h.pop() {
            let mut coefficient = self.ring().zero();

            let mut q = cache.remove(&cur_mon.0).unwrap();

            for (i, j) in q.drain(..) {
                self.ring().add_mul_assign(
                    &mut coefficient,
                    &self.coefficients[i],
                    &other.coefficients[j],
                );

                merged_index[j] = i + 1;

                if i + 1 < self.nterms() && (j == 0 || merged_index[j - 1] > i + 1) {
                    let m = pack_a[i + 1] + pack_b[j];
                    match cache.entry(m) {
                        std::collections::btree_map::Entry::Occupied(mut entry) => {
                            entry.get_mut().push((i + 1, j));
                        }
                        std::collections::btree_map::Entry::Vacant(entry) => {
                            h.push(Reverse(m)); // only add when new
                            if let Some(mut qq) = q_cache.pop() {
                                qq.push((i + 1, j));
                                entry.insert(qq);
                            } else {
                                entry.insert(vec![(i + 1, j)]);
                            }
                        }
                    }
                } else {
                    in_heap[j] = false;
                }

                if j + 1 < other.nterms() && !in_heap[j + 1] {
                    let m = pack_a[i] + pack_b[j + 1];
                    match cache.entry(m) {
                        std::collections::btree_map::Entry::Occupied(mut entry) => {
                            entry.get_mut().push((i, j + 1));
                        }
                        std::collections::btree_map::Entry::Vacant(entry) => {
                            h.push(Reverse(m)); // only add when new
                            if let Some(mut qq) = q_cache.pop() {
                                qq.push((i, j + 1));
                                entry.insert(qq);
                            } else {
                                entry.insert(vec![(i, j + 1)]);
                            }
                        }
                    }

                    in_heap[j + 1] = true;
                }
            }

            q_cache.push(q);

            if !self.ring().is_zero(&coefficient) {
                res.coefficients.push(coefficient);
                let len = res.exponents.len();

                res.exponents.resize(len + self.nvars(), E::zero());

                if pack_u8 {
                    E::unpack(cur_mon.0, &mut res.exponents[len..len + self.nvars()]);
                } else {
                    E::unpack_u16(cur_mon.0, &mut res.exponents[len..len + self.nvars()]);
                }
            }
        }
        res
    }

    /// Multiply a small packed-`u8` sparse product by merging its sorted coefficient-product rows.
    ///
    /// A row fixes one term of the smaller polynomial and advances through the ordered terms of the
    /// larger polynomial. The heap exposes the next monomial from every row, so equal monomials can
    /// be accumulated before the next result term is emitted.
    #[inline(always)]
    fn try_packed_u8_row_merge_mul(
        &self,
        other: &MultivariatePolynomial<F, E, LexOrder>,
    ) -> Option<MultivariatePolynomial<F, E, LexOrder>> {
        if !packed_row_merge_is_bounded(self.nterms(), other.nterms()) {
            return None;
        }

        Some(self.packed_u8_row_merge_mul_bounded(other))
    }

    /// Multiply a validated packed-`u8` product by merging its coefficient-product rows.
    #[inline(never)]
    fn packed_u8_row_merge_mul_bounded(
        &self,
        other: &MultivariatePolynomial<F, E, LexOrder>,
    ) -> MultivariatePolynomial<F, E, LexOrder> {
        debug_assert!(packed_row_merge_is_bounded(self.nterms(), other.nterms()));

        debug_assert_eq!(self.nvars(), other.nvars());
        debug_assert!(self.is_polynomial() && other.is_polynomial());
        debug_assert!((0..self.nvars()).all(|variable| {
            self.degree(variable).to_i32() as i64 + other.degree(variable).to_i32() as i64
                <= u8::MAX as i64
        }));

        let packed_self: Vec<_> = self.exponents_iter().map(E::pack).collect();
        let packed_other: Vec<_> = other.exponents_iter().map(E::pack).collect();
        let (rows, row_monomials, columns, column_monomials) = if self.nterms() <= other.nterms() {
            (self, packed_self, other, packed_other)
        } else {
            (other, packed_other, self, packed_self)
        };

        // Each entry is the next coefficient product in one sorted row.
        let mut heap = BinaryHeap::with_capacity(rows.nterms());
        for row in 0..rows.nterms() {
            heap.push(Reverse((row_monomials[row] + column_monomials[0], row, 0)));
        }

        #[inline(always)]
        fn take_head_and_advance(
            heap: &mut BinaryHeap<Reverse<(u64, usize, usize)>>,
            row_monomials: &[u64],
            column_monomials: &[u64],
        ) -> Option<(u64, usize, usize)> {
            let mut head = heap.peek_mut()?;
            let Reverse((monomial, row, column)) = *head;
            let next_column = column + 1;
            if next_column == column_monomials.len() {
                std::collections::binary_heap::PeekMut::pop(head);
                return Some((monomial, row, column));
            }

            let next_monomial = row_monomials[row] + column_monomials[next_column];
            debug_assert!(next_monomial > monomial);
            *head = Reverse((next_monomial, row, next_column));
            Some((monomial, row, column))
        }

        let mut result = self.zero_with_capacity(self.heap_mul_result_capacity(other));
        while let Some((monomial, row, column)) =
            take_head_and_advance(&mut heap, &row_monomials, &column_monomials)
        {
            let mut coefficient = self
                .ring()
                .mul(&rows.coefficients[row], &columns.coefficients[column]);

            while heap
                .peek()
                .is_some_and(|Reverse((next_monomial, _, _))| *next_monomial == monomial)
            {
                let (_, row, column) =
                    take_head_and_advance(&mut heap, &row_monomials, &column_monomials).unwrap();
                self.ring().add_mul_assign(
                    &mut coefficient,
                    &rows.coefficients[row],
                    &columns.coefficients[column],
                );
            }

            if !self.ring().is_zero(&coefficient) {
                result.coefficients.push(coefficient);
                let exponent_start = result.exponents.len();
                result
                    .exponents
                    .resize(exponent_start + self.nvars(), E::zero());
                E::unpack(
                    monomial,
                    &mut result.exponents[exponent_start..exponent_start + self.nvars()],
                );
            }
        }

        result
    }

    /// Multiply a small five-to-eight-variable product with two packed `u16` exponent words.
    ///
    /// Each term is represented by a `u128` whose high and low halves contain four exponents.
    /// The row heap then merges the sorted products without allocating or hashing exponent
    /// vectors for every coefficient pair.
    #[inline(always)]
    fn try_packed_u16_wide_row_merge_mul(
        &self,
        other: &MultivariatePolynomial<F, E, LexOrder>,
        degree_sum: &[i64],
    ) -> Option<MultivariatePolynomial<F, E, LexOrder>> {
        if self.nvars() != other.nvars()
            || !(5..=8).contains(&self.nvars())
            || degree_sum.len() != self.nvars()
            || degree_sum.iter().any(|degree| {
                !(0..=u16::MAX as i64).contains(degree) || E::try_from(*degree as i32).is_err()
            })
            || !packed_row_merge_is_bounded(self.nterms(), other.nterms())
            || !self.is_polynomial()
            || !other.is_polynomial()
        {
            return None;
        }

        Some(self.packed_u16_wide_row_merge_mul_bounded(other))
    }

    /// Merge a validated five-to-eight-variable product using packed `u16` exponent rows.
    #[inline(never)]
    fn packed_u16_wide_row_merge_mul_bounded(
        &self,
        other: &MultivariatePolynomial<F, E, LexOrder>,
    ) -> MultivariatePolynomial<F, E, LexOrder> {
        debug_assert_eq!(self.nvars(), other.nvars());
        debug_assert!((5..=8).contains(&self.nvars()));
        debug_assert!(self.is_polynomial() && other.is_polynomial());
        debug_assert!(packed_row_merge_is_bounded(self.nterms(), other.nterms()));
        debug_assert!((0..self.nvars()).all(|variable| {
            self.degree(variable).to_i32() as i64 + other.degree(variable).to_i32() as i64
                <= u16::MAX as i64
        }));

        #[inline(always)]
        fn pack<E: Exponent>(exponents: &[E]) -> u128 {
            debug_assert!((5..=8).contains(&exponents.len()));
            ((E::pack_u16(&exponents[..4]) as u128) << 64) | E::pack_u16(&exponents[4..]) as u128
        }

        #[inline(always)]
        fn add(left: u128, right: u128) -> u128 {
            let high = (left >> 64) as u64 + (right >> 64) as u64;
            let low = left as u64 + right as u64;
            ((high as u128) << 64) | low as u128
        }

        #[inline(always)]
        fn unpack<E: Exponent>(packed: u128, exponents: &mut [E]) {
            debug_assert!((5..=8).contains(&exponents.len()));
            E::unpack_u16((packed >> 64) as u64, &mut exponents[..4]);
            E::unpack_u16(packed as u64, &mut exponents[4..]);
        }

        let packed_self: Vec<_> = self.exponents_iter().map(pack).collect();
        let packed_other: Vec<_> = other.exponents_iter().map(pack).collect();
        let (rows, row_monomials, columns, column_monomials) = if self.nterms() <= other.nterms() {
            (self, packed_self, other, packed_other)
        } else {
            (other, packed_other, self, packed_self)
        };

        // Each entry is the next coefficient product in one sorted row.
        let mut heap = BinaryHeap::with_capacity(rows.nterms());
        for row in 0..rows.nterms() {
            heap.push(Reverse((
                add(row_monomials[row], column_monomials[0]),
                row,
                0,
            )));
        }

        #[inline(always)]
        fn take_head_and_advance(
            heap: &mut BinaryHeap<Reverse<(u128, usize, usize)>>,
            row_monomials: &[u128],
            column_monomials: &[u128],
        ) -> Option<(u128, usize, usize)> {
            let mut head = heap.peek_mut()?;
            let Reverse((monomial, row, column)) = *head;
            let next_column = column + 1;
            if next_column == column_monomials.len() {
                std::collections::binary_heap::PeekMut::pop(head);
                return Some((monomial, row, column));
            }

            let next_monomial = add(row_monomials[row], column_monomials[next_column]);
            debug_assert!(next_monomial > monomial);
            *head = Reverse((next_monomial, row, next_column));
            Some((monomial, row, column))
        }

        let mut result = self.zero_with_capacity(self.heap_mul_result_capacity(other));
        while let Some((monomial, row, column)) =
            take_head_and_advance(&mut heap, &row_monomials, &column_monomials)
        {
            let mut coefficient = self
                .ring()
                .mul(&rows.coefficients[row], &columns.coefficients[column]);

            while heap
                .peek()
                .is_some_and(|Reverse((next_monomial, _, _))| *next_monomial == monomial)
            {
                let (_, row, column) =
                    take_head_and_advance(&mut heap, &row_monomials, &column_monomials).unwrap();
                self.ring().add_mul_assign(
                    &mut coefficient,
                    &rows.coefficients[row],
                    &columns.coefficients[column],
                );
            }

            if !self.ring().is_zero(&coefficient) {
                result.coefficients.push(coefficient);
                let exponent_start = result.exponents.len();
                result
                    .exponents
                    .resize(exponent_start + self.nvars(), E::zero());
                unpack(
                    monomial,
                    &mut result.exponents[exponent_start..exponent_start + self.nvars()],
                );
            }
        }

        result
    }

    /// Return the total degree and coefficient count for a bounded dense total-degree
    /// multiplication at the requested minimum product density.
    fn total_degree_dense_mul_shape_with_density(
        &self,
        other: &MultivariatePolynomial<F, E, LexOrder>,
        minimum_products_per_coefficient: usize,
    ) -> Option<(usize, usize)> {
        if minimum_products_per_coefficient == 0 {
            return None;
        }

        if self.nterms().min(other.nterms()) < minimum_products_per_coefficient {
            return None;
        }

        let variable_count = self.nvars();
        if variable_count != other.nvars()
            || !(2..=8).contains(&variable_count)
            || !self.is_polynomial()
            || !other.is_polynomial()
            || (0..variable_count).any(|variable| {
                self.degree(variable).to_i32() as i64 + other.degree(variable).to_i32() as i64
                    > u8::MAX as i64
            })
        {
            return None;
        }

        let maximum_total_degree = |polynomial: &Self| {
            polynomial
                .exponents_iter()
                .map(|exponents| {
                    exponents
                        .iter()
                        .map(|exponent| exponent.to_i32() as usize)
                        .sum::<usize>()
                })
                .max()
                .unwrap_or(0)
        };
        let left_total_degree = maximum_total_degree(self);
        let right_total_degree = maximum_total_degree(other);
        let total_degree = left_total_degree.checked_add(right_total_degree)?;
        if total_degree >= 255 {
            return None;
        }

        fn checked_binomial(n: usize, k: usize) -> Option<usize> {
            let k = k.min(n - k);
            let mut result = 1usize;
            for index in 0..k {
                result = result.checked_mul(n - index)?.checked_div(index + 1)?;
            }
            Some(result)
        }

        let coefficient_count = checked_binomial(total_degree + variable_count, variable_count)?;
        let product_count = self.nterms().checked_mul(other.nterms())?;
        if coefficient_count > MAX_DENSE_DIV_BUFFER_SIZE
            || product_count < coefficient_count.saturating_mul(minimum_products_per_coefficient)
        {
            return None;
        }

        Some((total_degree, coefficient_count))
    }

    /// Return the shape selected by the ordinary compact total-degree multiplication heuristic.
    fn total_degree_dense_mul_shape(
        &self,
        other: &MultivariatePolynomial<F, E, LexOrder>,
    ) -> Option<(usize, usize)> {
        self.total_degree_dense_mul_shape_with_density(
            other,
            MIN_TOTAL_DEGREE_PRODUCTS_PER_COEFFICIENT,
        )
    }

    /// Try a compact coefficient-domain kernel before mixed-radix dense multiplication when the
    /// ordinary total-degree density threshold is not reached but the compact workspace is much
    /// smaller than the full coefficient box.
    #[inline(always)]
    fn try_preferred_total_degree_mul_before_mixed_radix(
        &self,
        other: &MultivariatePolynomial<F, E, LexOrder>,
    ) -> Option<MultivariatePolynomial<F, E, LexOrder>> {
        // With fewer than four variables, the mixed-radix box cannot be eight times larger than
        // its containing total-degree simplex, so this route cannot meet its workspace bound.
        if !(4..=8).contains(&self.nvars()) {
            return None;
        }
        let kernels = self.ring().kernels();
        let minimum_density = kernels.preferred_total_degree_mul_density()?;
        let polynomial_kernel = kernels.polynomial()?;
        let (total_degree, simplex_len) =
            self.total_degree_dense_mul_shape_with_density(other, minimum_density)?;
        let product_count = self.nterms().checked_mul(other.nterms())?;
        if product_count >= simplex_len.saturating_mul(MIN_TOTAL_DEGREE_PRODUCTS_PER_COEFFICIENT) {
            return None;
        }

        // Every coordinate radix is at most one plus the combined total degree. If even that
        // upper-bound box is too small relative to the simplex, the exact mixed-radix shape cannot
        // justify building compact rank tables. This avoids a second pass over all terms for
        // balanced low-dimensional products.
        let mixed_radix_upper_bound = total_degree
            .checked_add(1)?
            .checked_pow(u32::try_from(self.nvars()).ok()?)?;
        if !total_degree_kernel_precedes_mixed_radix(
            mixed_radix_upper_bound,
            simplex_len,
            MIN_PREFERRED_TOTAL_DEGREE_WORKSPACE_RATIO,
        ) {
            return None;
        }

        let mixed_radix_len = (0..self.nvars()).try_fold(1usize, |product, variable| {
            let radix = 1usize
                .checked_add(self.degree(variable).to_i32() as usize)?
                .checked_add(other.degree(variable).to_i32() as usize)?;
            product.checked_mul(radix)
        })?;
        if !total_degree_kernel_precedes_mixed_radix(
            mixed_radix_len,
            simplex_len,
            MIN_PREFERRED_TOTAL_DEGREE_WORKSPACE_RATIO,
        ) {
            return None;
        }
        let minimum_workspace_ratio = if product_count
            >= simplex_len.saturating_mul(MIN_UNCONDITIONAL_PREFERRED_TOTAL_DEGREE_DENSITY)
        {
            MIN_PREFERRED_TOTAL_DEGREE_WORKSPACE_RATIO
        } else {
            polynomial_kernel.preferred_total_degree_mul_workspace_ratio(
                &self.coefficients,
                &other.coefficients,
                simplex_len,
            )?
        };
        if !total_degree_kernel_precedes_mixed_radix(
            mixed_radix_len,
            simplex_len,
            minimum_workspace_ratio,
        ) {
            return None;
        }

        self.try_total_degree_dense_mul_with_density_and_kernel(
            other,
            minimum_density,
            true,
            Some(polynomial_kernel),
        )
    }

    /// Return whether multiplication can use the bounded total-degree simplex workspace.
    pub(super) fn total_degree_dense_mul_is_bounded(
        &self,
        other: &MultivariatePolynomial<F, E, LexOrder>,
    ) -> bool {
        self.total_degree_dense_mul_shape(other).is_some()
    }

    /// Multiply polynomials that densely occupy a bounded total-degree simplex.
    ///
    /// A full mixed-radix box is prohibitively large for many variables, even when the
    /// number of total-degree monomials is modest. Split the exponent vector and use a
    /// compact perfect-rank table for the simplex instead of maintaining a monomial heap.
    fn try_total_degree_dense_mul(
        &self,
        other: &MultivariatePolynomial<F, E, LexOrder>,
    ) -> Option<MultivariatePolynomial<F, E, LexOrder>> {
        self.try_total_degree_dense_mul_with_density(
            other,
            MIN_TOTAL_DEGREE_PRODUCTS_PER_COEFFICIENT,
            false,
        )
    }

    /// Multiply on a compact total-degree simplex at a specified product density.
    ///
    /// When `specialized_only` is true, this builds a result only when a coefficient-domain kernel
    /// accepts the request. Otherwise it performs the generic ring-operation fallback as well.
    fn try_total_degree_dense_mul_with_density(
        &self,
        other: &MultivariatePolynomial<F, E, LexOrder>,
        minimum_products_per_coefficient: usize,
        specialized_only: bool,
    ) -> Option<MultivariatePolynomial<F, E, LexOrder>> {
        let kernels = self.ring().kernels();
        self.try_total_degree_dense_mul_with_density_and_kernel(
            other,
            minimum_products_per_coefficient,
            specialized_only,
            kernels.polynomial(),
        )
    }

    /// Multiply on a compact total-degree simplex using the supplied coefficient-domain kernel.
    fn try_total_degree_dense_mul_with_density_and_kernel(
        &self,
        other: &MultivariatePolynomial<F, E, LexOrder>,
        minimum_products_per_coefficient: usize,
        specialized_only: bool,
        polynomial_kernel: Option<&dyn PolynomialKernels<F::Element>>,
    ) -> Option<MultivariatePolynomial<F, E, LexOrder>> {
        let variable_count = self.nvars();
        let (total_degree, coefficient_count) = self
            .total_degree_dense_mul_shape_with_density(other, minimum_products_per_coefficient)?;

        let rank_table = total_degree_rank_table(variable_count, total_degree)?;
        let radix = total_degree + 1;
        let prefix_length = rank_table.prefix_length;
        let suffix_code_count = rank_table.suffix_code_count;
        debug_assert_eq!(rank_table.suffix_length, variable_count - prefix_length);
        debug_assert_eq!(
            rank_table.prefix_code_count,
            radix.pow(prefix_length as u32)
        );

        let encode_terms = |polynomial: &Self| {
            polynomial
                .exponents_iter()
                .map(|exponents| {
                    let mut prefix = 0usize;
                    for exponent in &exponents[..prefix_length] {
                        prefix = prefix * radix + exponent.to_i32() as usize;
                    }
                    let mut suffix = 0usize;
                    for exponent in &exponents[prefix_length..] {
                        suffix = suffix * radix + exponent.to_i32() as usize;
                    }
                    (prefix, suffix)
                })
                .collect::<Vec<_>>()
        };
        let left_codes = encode_terms(self);
        let right_codes = encode_terms(other);

        let specialized = polynomial_kernel.and_then(|kernels| {
            kernels.try_total_degree_mul(TotalDegreePolynomialMulRequest {
                output_len: coefficient_count,
                left_coefficients: &self.coefficients,
                left_codes: &left_codes,
                right_coefficients: &other.coefficients,
                right_codes: &right_codes,
                prefix_rank: &rank_table.prefix_rank,
                prefix_remaining: &rank_table.prefix_remaining,
                suffix_rank: &rank_table.suffix_rank,
                suffix_code_count,
            })
        });

        let mut exponent_cursor = TotalDegreeExponentCursor::new(&rank_table);

        if let Some(specialized) = specialized {
            let mut result = self.zero_with_capacity(specialized.len());
            for (rank, coefficient) in specialized {
                let rank = rank as usize;
                if rank >= coefficient_count || self.ring().is_zero(&coefficient) {
                    return None;
                }
                let exponents = exponent_cursor.position(rank)?;
                result.coefficients.push(coefficient);
                result.exponents.extend(
                    exponents
                        .iter()
                        .map(|&exponent| E::from_i32(exponent as i32)),
                );
            }
            return Some(result);
        }
        if specialized_only {
            return None;
        }

        let mut coefficients = vec![self.ring().zero(); coefficient_count];
        for (left_coefficient, &(left_prefix, left_suffix)) in
            self.coefficients.iter().zip(&left_codes)
        {
            for (right_coefficient, &(right_prefix, right_suffix)) in
                other.coefficients.iter().zip(&right_codes)
            {
                let prefix = left_prefix + right_prefix;
                let suffix = left_suffix + right_suffix;
                let remaining_degree =
                    unsafe { *rank_table.prefix_remaining.get_unchecked(prefix) } as usize;
                debug_assert_ne!(remaining_degree, u8::MAX as usize);
                let rank = unsafe { *rank_table.prefix_rank.get_unchecked(prefix) } as usize
                    + unsafe {
                        *rank_table
                            .suffix_rank
                            .get_unchecked(remaining_degree * suffix_code_count + suffix)
                    } as usize;
                debug_assert!(rank < coefficient_count);
                self.ring().add_mul_assign(
                    unsafe { coefficients.get_unchecked_mut(rank) },
                    left_coefficient,
                    right_coefficient,
                );
            }
        }

        let mut result = self.zero_with_capacity(coefficient_count);
        for (rank, coefficient) in coefficients.into_iter().enumerate() {
            if self.ring().is_zero(&coefficient) {
                continue;
            }
            let exponents = exponent_cursor.position(rank)?;
            result.coefficients.push(coefficient);
            result.exponents.extend(
                exponents
                    .iter()
                    .map(|&exponent| E::from_i32(exponent as i32)),
            );
        }
        Some(result)
    }

    /// Compute `self^pow` using a heap-based algorithm of "Sparse Polynomial Powering Using Heaps"
    /// by Michael Monagan and Roman Pearce.
    ///
    /// The caller must assure that the ring's cardinality is large enough to contain the exponents
    /// after Kronecker mapping.
    pub fn heap_pow(&self, pow: usize) -> Self {
        if self.is_constant() {
            return self.constant(self.ring().pow(&self.lcoeff(), pow as u64));
        }

        if self.coefficients.len() == 1 {
            return self.monomial(
                self.ring().pow(&self.coefficients[0], pow as u64),
                self.exponents
                    .iter()
                    .map(|x| *x * E::from_i32(pow as i32))
                    .collect(),
            );
        }

        #[inline]
        fn to_uni_var<E: Exponent>(exponents: &[E], radices_rev: &[usize]) -> Integer {
            debug_assert_eq!(exponents.len(), radices_rev.len());
            let mut encoded = Integer::zero();
            for (exponent, &radix) in exponents.iter().zip(radices_rev.iter().rev()) {
                encoded *= Integer::from(radix);
                encoded += Integer::from(exponent.to_i32());
            }
            encoded
        }

        #[inline]
        fn from_uni_var<E: Exponent>(
            mut encoded: Integer,
            radices_rev: &[usize],
            exponents: &mut [E],
        ) {
            debug_assert_eq!(exponents.len(), radices_rev.len());
            for (exponent, &radix) in exponents.iter_mut().rev().zip(radices_rev) {
                let (quotient, remainder) = encoded.quot_rem(&Integer::from(radix));
                *exponent = E::from_i32(
                    i32::try_from(remainder.to_i64().expect("heap power digit exceeds i64"))
                        .expect("heap power digit exceeds the supported exponent range"),
                );
                encoded = quotient;
            }
            assert!(
                encoded.is_zero(),
                "heap power exponent exceeds its radix bounds"
            );
        }

        let degree_bounds = (0..self.nvars())
            .map(|v| self.degree_bounds(v))
            .collect::<Vec<_>>();

        let max_degs_rev = degree_bounds
            .iter()
            .rev()
            .map(|v| {
                v.1.to_i32()
                    .checked_sub(v.0.to_i32())
                    .and_then(|width| usize::try_from(width).ok())
                    .and_then(|width| width.checked_mul(pow))
                    .and_then(|width| width.checked_add(1))
                    .expect("heap power radix exceeds the supported size")
            })
            .collect::<Vec<_>>();

        let mut exp = vec![E::zero(); self.nvars()];
        let mut f_exp: Vec<_> = self
            .exponents_iter()
            .map(|c| {
                for ((ee, x), d) in exp.iter_mut().zip(c.iter()).zip(&degree_bounds) {
                    *ee = *x - d.0;
                }

                to_uni_var(&exp, &max_degs_rev)
            })
            .collect();
        f_exp.reverse(); // descending order

        let mut g_coeff = vec![
            self.ring()
                .pow(self.coefficients.last().unwrap(), pow as u64),
        ];
        let mut g_exp = vec![f_exp[0].clone() * pow as u64];

        let mut cache: BTreeMap<Integer, Vec<(usize, usize)>> = BTreeMap::new();
        let mut q_cache: Vec<Vec<(usize, usize)>> = vec![];

        // create a min-heap since our polynomials are sorted smallest to largest
        let mut h: BinaryHeap<Integer> = BinaryHeap::with_capacity(self.nterms());

        let monom = f_exp[1].clone() + &g_exp[0];
        cache.insert(monom.clone(), vec![(1, 0)]);
        h.push(monom);

        // i=merged_index[j] signifies that self[i]*g[j] has been merged
        let mut merged_index = vec![0; self.nterms()];
        // in_heap[j] signifies that g[j] is in the heap
        let mut in_heap = vec![false; self.nterms()];
        in_heap[0] = true;

        while let Some(cur_mon) = h.pop() {
            let mut coefficient = self.ring().zero();

            let mut q = cache.remove(&cur_mon).unwrap();

            for (i, j) in q.drain(..) {
                self.ring().add_mul_assign(
                    &mut coefficient,
                    &g_coeff[j],
                    &self.ring().mul(
                        self.coefficient_back(i),
                        &self
                            .ring()
                            .nth(g_exp[j].clone() - f_exp[i].clone() * pow as u64),
                    ),
                );

                if j + 1 >= merged_index.len() {
                    merged_index.resize(j + 2, 0);
                    in_heap.resize(j + 2, false);
                }

                merged_index[j] = i + 1;

                if i + 1 < self.nterms() && (j == 0 || merged_index[j - 1] > i + 1) {
                    let m = f_exp[i + 1].clone() + &g_exp[j];
                    if let Some(e) = cache.get_mut(&m) {
                        e.push((i + 1, j));
                    } else {
                        h.push(m.clone()); // only add when new
                        if let Some(mut qq) = q_cache.pop() {
                            qq.push((i + 1, j));
                            cache.insert(m, qq);
                        } else {
                            cache.insert(m, vec![(i + 1, j)]);
                        }
                    }
                } else {
                    in_heap[j] = false;
                }

                if j + 1 < g_exp.len() && !in_heap[j + 1] {
                    let m = f_exp[i].clone() + &g_exp[j + 1];
                    if let Some(e) = cache.get_mut(&m) {
                        e.push((i, j + 1));
                    } else {
                        h.push(m.clone()); // only add when new

                        if let Some(mut qq) = q_cache.pop() {
                            qq.push((i, j + 1));
                            cache.insert(m, qq);
                        } else {
                            cache.insert(m, vec![(i, j + 1)]);
                        }
                    }

                    in_heap[j + 1] = true;
                }
            }

            q_cache.push(q);

            if !self.ring().is_zero(&coefficient) {
                g_exp.push(&cur_mon - &f_exp[0]);

                let q = self
                    .ring()
                    .try_div(
                        &coefficient,
                        &self.ring().mul(
                            self.coefficient_back(0),
                            &self.ring().nth(g_exp[0].clone() + &f_exp[0] - cur_mon),
                        ),
                    )
                    .unwrap();
                g_coeff.push(q);

                if g_exp.len() >= in_heap.len() {
                    merged_index.resize(g_exp.len(), 0);
                    in_heap.resize(g_exp.len(), false);
                }

                if !in_heap[g_exp.len() - 1] {
                    let m = f_exp[1].clone() + &g_exp[g_exp.len() - 1];
                    if let Some(e) = cache.get_mut(&m) {
                        e.push((1, g_exp.len() - 1));
                    } else {
                        h.push(m.clone());
                        if let Some(mut qq) = q_cache.pop() {
                            qq.push((1, g_exp.len() - 1));
                            cache.insert(m, qq);
                        } else {
                            cache.insert(m, vec![(1, g_exp.len() - 1)]);
                        }
                    }

                    in_heap[g_exp.len() - 1] = true;
                }
            }
        }

        let mut res = self.zero();
        for (c, e) in g_coeff.into_iter().zip(g_exp).rev() {
            from_uni_var(e, &max_degs_rev, &mut exp);

            for (ee, d) in exp.iter_mut().zip(&degree_bounds) {
                *ee += d.0 * E::from_i32(pow as i32);
            }

            res.append_monomial(c, &exp);
        }
        res
    }
}

impl<F: EuclideanDomain, E: PositiveExponent> MultivariatePolynomial<F, E, LexOrder> {
    /// Convert the polynomial to one in a number field, where the variable
    /// of the number field is moved into the coefficient.
    pub fn to_number_field(
        &self,
        field: &AlgebraicExtension<F>,
    ) -> MultivariatePolynomial<AlgebraicExtension<F>, E> {
        let var = &field.poly().get_vars_ref()[0];
        let Some(var_index) = self.get_vars_ref().iter().position(|x| x == var) else {
            return self.map_coeff(
                |c| field.element_from_polynomial(field.poly().constant(c.clone())),
                field.clone(),
            );
        };

        let polys = self.to_multivariate_polynomial_list(&[var_index], false);

        // TODO: remove the variable from the variable map?
        let mut coefficients = Vec::with_capacity(polys.len());
        let mut exponents = Vec::with_capacity(polys.len() * self.nvars());
        for (e, c) in polys {
            let mut c2 = MultivariatePolynomial::new(
                self.ring(),
                c.nterms().into(),
                Arc::new(vec![self.variables().as_ref()[var_index].clone()]),
            );

            c2.exponents = c
                .exponents_iter()
                .map(|x| x[var_index].to_i32() as u16)
                .collect();
            c2.coefficients = c.coefficients;

            coefficients.push(field.element_from_polynomial(c2));
            exponents.extend_from_slice(&e);
        }

        // the terms come from a hash map, so sort them once
        MultivariatePolynomial::from_coefficient_list(
            coefficients,
            exponents,
            self.variables().clone(),
            field,
        )
    }
}

impl<F: EuclideanDomain, E: Exponent> MultivariatePolynomial<F, E, LexOrder> {
    /// Get the content from the coefficients.
    pub fn content(&self) -> F::Element {
        if self.coefficients.is_empty() {
            return self.ring().zero();
        }
        let mut c = self.coefficients.first().unwrap().clone();
        for cc in self.coefficients.iter().skip(1) {
            // early return if possible (not possible for rationals)
            if F::one_is_gcd_unit() && self.ring().is_one(&c) {
                break;
            }

            c = self.ring().gcd(&c, cc);
        }
        c
    }

    /// Divide every coefficient with `other`.
    pub fn div_coeff(mut self, other: &F::Element) -> Self {
        let ring = &self.context.ring;
        for c in &mut self.coefficients {
            let (quot, rem) = ring.quot_rem(c, other);
            debug_assert!(ring.is_zero(&rem));
            *c = quot;
        }
        self
    }

    /// Make the polynomial primitive by removing the content.
    pub fn make_primitive(self) -> Self {
        let c = self.content();
        self.div_coeff(&c)
    }
}

impl<F: EuclideanDomain, E: PositiveExponent> MultivariatePolynomial<F, E, LexOrder> {
    /// Compute the remainder `self % div`.
    pub fn rem(&self, div: &MultivariatePolynomial<F, E, LexOrder>) -> Self {
        self.quot_rem(div, false).1
    }

    /// Divide two multivariate polynomials and return the quotient and remainder.
    ///
    /// # Panics
    ///
    /// Panics if the coefficient rings differ.
    pub fn quot_rem(
        &self,
        div: &MultivariatePolynomial<F, E, LexOrder>,
        abort_on_remainder: bool,
    ) -> (
        MultivariatePolynomial<F, E, LexOrder>,
        MultivariatePolynomial<F, E, LexOrder>,
    ) {
        assert_eq!(self.ring(), div.ring(), "Polynomials have different rings");
        self.clone().quot_rem_impl(div, abort_on_remainder, false)
    }

    /// Divide an owned polynomial, reusing its coefficient storage where possible.
    ///
    /// # Panics
    ///
    /// Panics if the coefficient rings differ.
    pub fn quot_rem_owned(
        self,
        div: &MultivariatePolynomial<F, E, LexOrder>,
        abort_on_remainder: bool,
    ) -> (
        MultivariatePolynomial<F, E, LexOrder>,
        MultivariatePolynomial<F, E, LexOrder>,
    ) {
        assert_eq!(self.ring(), div.ring(), "Polynomials have different rings");
        self.quot_rem_impl(div, abort_on_remainder, false)
    }

    /// Compute the p-adic expansion of the polynomial.
    /// It returns `[a0, a1, a2, ...]` such that `a0 + a1 * p^1 + a2 * p^2 + ... = self`.
    pub fn p_adic_expansion(&self, p: &Self) -> Vec<Self> {
        if self.variables() != p.variables() {
            let mut c1 = self.clone();
            let mut c2 = p.clone();
            c1.unify_variables(&mut c2);
            return c1.p_adic_expansion(&c2);
        }

        let mut res = vec![];
        let mut r = self.clone();
        while !r.is_zero() {
            let (q, rem) = r.quot_rem(p, false);
            res.push(rem);
            r = q;
        }
        res
    }
}

impl<F: Ring, E: Exponent> MultivariatePolynomial<F, E, LexOrder> {
    /// Find blocks of terms with the same exponent of the first variable.
    /// Binary search avoids scanning the (potentially much larger) blocks.
    fn first_variable_blocks(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let mut start = 0;
        std::iter::from_fn(move || {
            if start == self.nterms() {
                return None;
            }
            let degree = self.exponents(start)[0];
            let mut low = start + 1;
            let mut high = self.nterms();
            while low < high {
                let middle = low + (high - low) / 2;
                if self.exponents(middle)[0] == degree {
                    low = middle + 1;
                } else {
                    high = middle;
                }
            }
            let block = (start, low);
            start = low;
            Some(block)
        })
    }

    /// Extract a coefficient polynomial in variable 0. With no specified
    /// monomial in variables 1..n, select the lexicographically largest one.
    fn coefficient_in_first_variable(&self, monomial: Option<&[E]>) -> Self {
        let mut coefficient = self.zero();
        let mut largest = None;
        let mut exponents: SmallVec<[E; INLINED_EXPONENTS]> = smallvec![E::zero(); self.nvars()];
        for (start, end) in self.first_variable_blocks() {
            let index = if let Some(monomial) = monomial {
                let mut low = start;
                let mut high = end;
                while low < high {
                    let middle = low + (high - low) / 2;
                    if &self.exponents(middle)[1..] < monomial {
                        low = middle + 1;
                    } else {
                        high = middle;
                    }
                }
                if low == end || &self.exponents(low)[1..] != monomial {
                    continue;
                }
                low
            } else {
                // Only the last term of each sorted block can be largest.
                let index = end - 1;
                let tail = &self.exponents(index)[1..];
                if largest.is_none_or(|i| tail > &self.exponents(i)[1..]) {
                    largest = Some(index);
                    coefficient.coefficients.clear();
                    coefficient.exponents.clear();
                }
                if tail != &self.exponents(largest.unwrap())[1..] {
                    continue;
                }
                index
            };
            exponents[0] = self.exponents(index)[0];
            coefficient.append_monomial_nonzero(self.coefficients[index].clone(), &exponents);
        }
        coefficient
    }

    /// Necessary divisibility checks that do not scan the full operands.
    fn division_coefficient_precheck(&self, div: &Self) -> bool {
        if self
            .last_exponents()
            .iter()
            .zip(div.last_exponents())
            .any(|(a, b)| a < b)
            || self
                .exponents(0)
                .iter()
                .zip(div.exponents(0))
                .any(|(a, b)| a < b)
            || self
                .ring()
                .try_div(&self.coefficients[0], &div.coefficients[0])
                .is_none()
        {
            return false;
        }

        // A = B Q implies lc(A) = lc(B) lc(Q) when the other variables
        // are ordered first. This often rejects speculative divisions using
        // only a small univariate coefficient, before degree scans and heaps.
        // Bound both extraction and division work; sparse, high-degree inputs
        // should continue through the ordinary checks.
        if self.nvars() > 1 && !div.is_constant() {
            let degree = self.last_exponents()[0].to_i32();
            if (1..=64).contains(&degree)
                && div.last_exponents()[0].to_i32() <= 64
                && self.nterms() >= 256.max(4 * (degree as usize + 1))
            {
                // For a divisor in variable 0 alone, every coefficient in the
                // remaining variables must divide. Interior coefficients avoid
                // extra factors often shared by structured boundary terms.
                if div
                    .exponents_iter()
                    .all(|e| e[1..].iter().all(|e| e.is_zero()))
                {
                    for index in [self.nterms() / 2, self.nterms() / 4] {
                        let coefficient =
                            self.coefficient_in_first_variable(Some(&self.exponents(index)[1..]));
                        if !coefficient.quot_rem_impl(div, true, false).1.is_zero() {
                            return false;
                        }
                    }
                    return true;
                }
                let divisor_coefficient = div.coefficient_in_first_variable(None);
                if !divisor_coefficient.is_constant()
                    || self
                        .ring()
                        .try_inv(&divisor_coefficient.coefficients[0])
                        .is_none()
                {
                    let coefficient = self.coefficient_in_first_variable(None);
                    // Bypass try_div to avoid recursively applying this precheck.
                    if !coefficient
                        .quot_rem_impl(&divisor_coefficient, true, false)
                        .1
                        .is_zero()
                    {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Compute all nonnegative degree bounds together for division dispatch.
    /// Reuse these bounds after the divisibility prechecks instead of scanning
    /// each variable again in quotient/remainder dispatch and exponent packing.
    fn division_degrees(&self) -> SmallVec<[E; INLINED_EXPONENTS]> {
        let mut degrees: SmallVec<[E; INLINED_EXPONENTS]> = smallvec![E::zero(); self.nvars()];
        if self.nvars() != 0 {
            for exponents in self.exponents_iter() {
                for (maximum, exponent) in degrees.iter_mut().zip(exponents) {
                    *maximum = (*maximum).max(*exponent);
                }
            }
        }
        degrees
    }

    /// Query checked division kernels before starting generic coefficient division.
    fn try_div_kernel(&self, div: &Self) -> DivisionAttempt<Self> {
        let kernels = self.ring().kernels();
        if let Some(conversion) = kernels.rational_conversion()
            && self.nterms() >= rational_division::MIN_DIVIDEND_TERMS
            && div.nterms() >= rational_division::MIN_DIVISOR_TERMS
            && self.is_polynomial()
            && div.is_polynomial()
            // Clearing denominators pays off for compact divisors. Lacunary
            // divisors can be cheaper to divide directly over the rationals.
            && div
                .exponents
                .iter()
                .all(|exponent| exponent.to_i32() as usize <= div.nterms())
        {
            let dividend = self.map_coeff(conversion.to_rational, Q);
            let divisor = div.map_coeff(conversion.to_rational, Q);
            match dividend.try_div_via_integers(&divisor) {
                DivisionAttempt::Quotient(quotient) => {
                    return DivisionAttempt::Quotient(quotient.map_coeff(
                        |coefficient| (conversion.from_rational)(coefficient.clone()),
                        self.ring().clone(),
                    ));
                }
                DivisionAttempt::NotDivisible => return DivisionAttempt::NotDivisible,
                DivisionAttempt::Unsupported => {}
            }
        }
        let Some(kernel) = kernels.checked_polynomial_division() else {
            return DivisionAttempt::Unsupported;
        };
        if self.nvars() == 0 {
            return DivisionAttempt::Unsupported;
        }
        // A single active coordinate gives a sparse univariate view, including
        // when the variable map also contains unused coordinates.
        let mut variable = None;
        for exponents in self.exponents_iter().chain(div.exponents_iter()) {
            for (index, exponent) in exponents.iter().enumerate() {
                if exponent.to_i32() < 0 {
                    return DivisionAttempt::Unsupported;
                }
                if !exponent.is_zero() {
                    if variable.is_some_and(|variable| variable != index) {
                        return DivisionAttempt::Unsupported;
                    }
                    variable = Some(index);
                }
            }
        }
        let Some(variable) = variable else {
            return DivisionAttempt::Unsupported;
        };
        let dividend_exponents: Vec<_> = self
            .exponents_iter()
            .map(|exponents| exponents[variable].to_i32() as u32)
            .collect();
        let divisor_exponents: Vec<_> = div
            .exponents_iter()
            .map(|exponents| exponents[variable].to_i32() as u32)
            .collect();
        match kernel.try_univariate_division(UnivariatePolynomialDivisionRequest {
            dividend_coefficients: &self.coefficients,
            dividend_exponents: &dividend_exponents,
            divisor_coefficients: &div.coefficients,
            divisor_exponents: &divisor_exponents,
        }) {
            DivisionAttempt::Unsupported => DivisionAttempt::Unsupported,
            DivisionAttempt::NotDivisible => DivisionAttempt::NotDivisible,
            DivisionAttempt::Quotient(terms) => {
                let mut quotient = self.zero_with_capacity(terms.len());
                let mut exponents = vec![E::zero(); self.nvars()];
                for (degree, coefficient) in terms {
                    exponents[variable] = E::from_i32(degree as i32);
                    quotient.append_monomial_back(coefficient, &exponents);
                }
                DivisionAttempt::Quotient(quotient)
            }
        }
    }

    /// Return the quotient if `div` divides `self`, or `None` if there is a
    /// nonzero remainder or `div` is zero. Variable maps are unified as needed.
    ///
    /// # Panics
    ///
    /// Panics if the coefficient rings differ.
    pub fn try_div(
        &self,
        div: &MultivariatePolynomial<F, E, LexOrder>,
    ) -> Option<MultivariatePolynomial<F, E, LexOrder>> {
        assert_eq!(self.ring(), div.ring(), "Polynomials have different rings");
        #[cfg(feature = "polynomial_benchmark_capture")]
        let _capture = super::benchmark_capture::Capture::start("try_div", self, div);
        if div.is_zero() {
            return None;
        }

        if self.variables() != div.variables() {
            let mut c1 = self.clone();
            let mut c2 = div.clone();
            c1.unify_variables(&mut c2);
            return c1.try_div(&c2);
        }

        if self.is_zero() || div.is_one() {
            return Some(self.clone());
        }

        match self.try_div_kernel(div) {
            DivisionAttempt::Quotient(quotient) => return Some(quotient),
            DivisionAttempt::NotDivisible => return None,
            DivisionAttempt::Unsupported => {}
        }

        // check if the leading coefficients divide
        self.ring().try_div(&self.lcoeff(), &div.lcoeff())?;

        if !self.is_polynomial() || !div.is_polynomial() {
            // remove all negative exponents
            let mut c1 = self.clone();
            let mut c2 = div.clone();
            let degrees = (0..self.nvars())
                .map(|v| E::zero() - div.degree_bounds(v).0.min(E::zero()))
                .collect::<Vec<_>>();

            c1 = c1.mul_exp(&degrees);
            c2 = c2.mul_exp(&degrees);

            let mut degrees = (0..self.nvars())
                .map(|v| E::zero() - self.degree_bounds(v).0.min(E::zero()))
                .collect::<Vec<_>>();

            c1 = c1.mul_exp(&degrees);

            let r = c1.try_div(&c2)?;

            for d in &mut degrees {
                *d = E::zero() - *d;
            }

            return Some(r.mul_exp(&degrees));
        }

        if !self.division_coefficient_precheck(div) {
            return None;
        }

        let degrees = self.division_degrees();
        let divisor_degrees = div.division_degrees();
        if degrees.iter().zip(&divisor_degrees).any(|(a, b)| a < b) {
            return None;
        }

        if self.ring().characteristic().is_zero() {
            // test division at x_i = 1
            let mut den = self.ring().zero();
            for c in &div.coefficients {
                self.ring().add_assign(&mut den, c);
            }
            // A zero value or a unit cannot reject division. In particular,
            // many kinematic denominator factors vanish at the all-ones point.
            if !self.ring().is_zero(&den) && self.ring().try_inv(&den).is_none() {
                let mut num = self.ring().zero();
                for c in &self.coefficients {
                    self.ring().add_assign(&mut num, c);
                }
                if self.ring().try_div(&num, &den).is_none() {
                    return None;
                }
            }
        }

        let (a, b) = self.clone().quot_rem_impl_with_degrees(
            div,
            true,
            false,
            Some((&degrees, &divisor_degrees)),
        );
        if b.nterms() == 0 { Some(a) } else { None }
    }

    /// Apply [`Self::try_div`] to an owned polynomial, reusing coefficient storage
    /// where possible. Returns `None` for a nonzero remainder or a zero divisor.
    ///
    /// # Panics
    ///
    /// Panics if the coefficient rings differ.
    pub fn try_div_owned(
        mut self,
        div: &MultivariatePolynomial<F, E, LexOrder>,
    ) -> Option<MultivariatePolynomial<F, E, LexOrder>> {
        assert_eq!(self.ring(), div.ring(), "Polynomials have different rings");
        if div.is_zero() {
            return None;
        }

        if self.variables() != div.variables() {
            let mut div = div.clone();
            self.unify_variables(&mut div);
            return self.try_div_owned(&div);
        }

        if self.is_zero() || div.is_one() {
            return Some(self);
        }

        match self.try_div_kernel(div) {
            DivisionAttempt::Quotient(quotient) => return Some(quotient),
            DivisionAttempt::NotDivisible => return None,
            DivisionAttempt::Unsupported => {}
        }

        // Check the leading coefficients before starting polynomial division.
        self.ring().try_div(&self.lcoeff(), &div.lcoeff())?;

        if !self.is_polynomial() || !div.is_polynomial() {
            // Remove all negative exponents.
            let mut divisor = div.clone();
            let divisor_shift = (0..self.nvars())
                .map(|variable| E::zero() - div.degree_bounds(variable).0.min(E::zero()))
                .collect::<Vec<_>>();
            let mut quotient_shift = (0..self.nvars())
                .map(|variable| E::zero() - self.degree_bounds(variable).0.min(E::zero()))
                .collect::<Vec<_>>();

            self = self.mul_exp(&divisor_shift).mul_exp(&quotient_shift);
            divisor = divisor.mul_exp(&divisor_shift);

            let quotient = self.try_div_owned(&divisor)?;
            for degree in &mut quotient_shift {
                *degree = E::zero() - *degree;
            }
            return Some(quotient.mul_exp(&quotient_shift));
        }

        if !self.division_coefficient_precheck(div) {
            return None;
        }

        let degrees = self.division_degrees();
        let divisor_degrees = div.division_degrees();
        if degrees.iter().zip(&divisor_degrees).any(|(a, b)| a < b) {
            return None;
        }

        if self.ring().characteristic().is_zero() {
            // Test division after evaluating every variable at one.
            let mut divisor_value = self.ring().zero();
            for coefficient in &div.coefficients {
                self.ring().add_assign(&mut divisor_value, coefficient);
            }
            if !self.ring().is_zero(&divisor_value) && self.ring().try_inv(&divisor_value).is_none()
            {
                let mut numerator_value = self.ring().zero();
                for coefficient in &self.coefficients {
                    self.ring().add_assign(&mut numerator_value, coefficient);
                }
                if self
                    .ring()
                    .try_div(&numerator_value, &divisor_value)
                    .is_none()
                {
                    return None;
                }
            }
        }

        let (quotient, remainder) =
            self.quot_rem_impl_with_degrees(div, true, false, Some((&degrees, &divisor_degrees)));
        remainder.is_zero().then_some(quotient)
    }

    /// Divide an owned polynomial under an exact-divisibility invariant.
    fn exact_div_owned(self, div: &MultivariatePolynomial<F, E, LexOrder>) -> Self {
        let (quotient, remainder) = self.quot_rem_impl(div, true, true);
        debug_assert!(remainder.is_zero());
        quotient
    }

    /// Divide two multivariate polynomials and return the quotient and remainder.
    ///
    /// The input must not have negative exponents.
    fn quot_rem_impl(
        self,
        div: &MultivariatePolynomial<F, E, LexOrder>,
        abort_on_remainder: bool,
        assume_exact: bool,
    ) -> (Self, Self) {
        self.quot_rem_impl_with_degrees(div, abort_on_remainder, assume_exact, None)
    }

    fn quot_rem_impl_with_degrees(
        mut self,
        div: &MultivariatePolynomial<F, E, LexOrder>,
        abort_on_remainder: bool,
        assume_exact: bool,
        degrees: Option<(&[E], &[E])>,
    ) -> (
        MultivariatePolynomial<F, E, LexOrder>,
        MultivariatePolynomial<F, E, LexOrder>,
    ) {
        if div.is_zero() {
            panic!("Cannot divide by 0 polynomial");
        }

        if self.is_zero() {
            let remainder = self.zero();
            return (self, remainder);
        }

        if div.is_one() {
            let remainder = self.zero();
            return (self, remainder);
        }

        if self.variables() != div.variables() {
            let mut c2 = div.clone();
            self.unify_variables(&mut c2);
            return self.quot_rem_impl(&c2, abort_on_remainder, assume_exact);
        }

        if self.nterms() == div.nterms() {
            if &self == div {
                return (self.one(), self.zero());
            }

            // check if one is a multiple of the other
            if let Some(q) = self.ring().try_div(&self.lcoeff(), &div.lcoeff())
                && self
                    .into_iter()
                    .zip(div)
                    .all(|(t1, t2)| t1.exponents == t2.exponents)
                && self
                    .into_iter()
                    .zip(div)
                    .all(|(t1, t2)| &self.ring().mul(t2.coefficient, &q) == t1.coefficient)
            {
                return (self.constant(q), self.zero());
            }
        }

        if div.is_constant() {
            let original = (!abort_on_remainder).then(|| self.clone());
            let mut q = self;
            let dive = div.to_monomial_view(0);

            if let Some(i) = div.ring().try_inv(dive.coefficient) {
                let remainder = q.zero();
                return (q.mul_coeff(i), remainder);
            }

            let ring = q.context.ring.clone();
            for c in &mut q.coefficients {
                if assume_exact {
                    let numerator = std::mem::replace(c, ring.zero());
                    *c = ring.exact_div_owned(numerator, dive.coefficient);
                } else if let Some(quotient) = ring.try_div(c, dive.coefficient) {
                    *c = quotient;
                } else if abort_on_remainder {
                    return (q.zero(), q.one());
                } else {
                    return (q.zero(), original.unwrap());
                }
            }

            let remainder = q.zero();
            return (q, remainder);
        }

        let computed_degrees;
        let (degrees, divisor_degrees) = if let Some(degrees) = degrees {
            degrees
        } else {
            computed_degrees = (self.division_degrees(), div.division_degrees());
            (computed_degrees.0.as_slice(), computed_degrees.1.as_slice())
        };
        if div.ring().is_one(&div.lcoeff()) {
            if degrees
                .iter()
                .zip(divisor_degrees)
                .filter(|(a, b)| !a.is_zero() || !b.is_zero())
                .count()
                == 1
            {
                return self.quot_rem_univariate_monic(div);
            }
        }

        // Checked division is frequently speculative, notably when cancelling factors in a
        // factorized rational polynomial. Building and scanning a dense coefficient box before
        // discovering that the divisor does not divide is substantially more expensive than the
        // packed heap's early exit. Keep the dense path for divisions whose caller guarantees
        // exactness; try_div and try_div_owned use the packed heap below.
        if assume_exact && let Some((bases, total)) = self.dense_division_layout() {
            return self.dense_division(div, &bases, total, assume_exact);
        }

        // An exact quotient cannot exceed these coordinate-wise degrees.
        // Reject impossible quotient terms before producing their heap products.
        // General quotient/remainder division must not use this bound: its
        // remainder can cancel terms above the dividend's coordinate degrees.
        let quotient_bounds: Option<SmallVec<[E; INLINED_EXPONENTS]>> =
            if abort_on_remainder && !assume_exact {
                let Some(bounds) = degrees
                    .iter()
                    .zip(divisor_degrees)
                    .map(|(a, b)| (*a >= *b).then(|| *a - *b))
                    .collect::<Option<_>>()
                else {
                    return (self.zero(), self.one());
                };
                Some(bounds)
            } else {
                None
            };
        let mut pack_u8 = true;
        if self.nvars() <= 8
            && degrees.iter().all(|degree| {
                let deg = degree.to_i32() as u32;
                if deg > 127 {
                    pack_u8 = false;
                }

                deg <= 127 || self.nvars() <= 4 && deg <= 32767
            })
        {
            self.heap_division_packed_exp(
                div,
                abort_on_remainder,
                pack_u8,
                assume_exact,
                quotient_bounds.as_deref(),
            )
        } else {
            // Unused coordinates need not consume packed exponent lanes. In particular,
            // bivariate inputs embedded in a larger variable map can still use u16 lanes.
            let active: SmallVec<[usize; INLINED_EXPONENTS]> = degrees
                .iter()
                .zip(divisor_degrees)
                .enumerate()
                .filter_map(|(i, (a, b))| (!a.is_zero() || !b.is_zero()).then_some(i))
                .collect();
            if active.len() < self.nvars()
                && active.len() <= 4
                && degrees
                    .iter()
                    .all(|d| d.to_i32() >= 0 && d.to_i32() <= 32767)
                && divisor_degrees
                    .iter()
                    .all(|d| d.to_i32() >= 0 && d.to_i32() <= 32767)
            {
                let original_variables = self.variables().clone();
                let variables: Arc<Vec<PolyVariable>> = Arc::new(
                    active
                        .iter()
                        .map(|&i| original_variables[i].clone())
                        .collect(),
                );
                let compress = |p: &Self| {
                    p.exponents_iter()
                        .flat_map(|e| active.iter().map(move |&i| e[i]))
                        .collect()
                };
                let exponents = compress(&self);
                let divisor = Self::from_parts(
                    div.coefficients.clone(),
                    compress(div),
                    div.ring().clone(),
                    variables.clone(),
                );
                let dividend =
                    Self::from_parts(self.coefficients, exponents, div.ring().clone(), variables);
                let bounds: Option<Vec<_>> = quotient_bounds
                    .as_ref()
                    .map(|bounds| active.iter().map(|&i| bounds[i]).collect());
                let (q, r) = dividend.heap_division_packed_exp(
                    &divisor,
                    abort_on_remainder,
                    false,
                    assume_exact,
                    bounds.as_deref(),
                );
                let restore = |p: Self| {
                    let mut exponents = vec![E::zero(); p.nterms() * original_variables.len()];
                    for (out, input) in exponents
                        .chunks_mut(original_variables.len())
                        .zip(p.exponents_iter())
                    {
                        for (&i, &e) in active.iter().zip(input) {
                            out[i] = e;
                        }
                    }
                    Self::from_parts(
                        p.coefficients,
                        exponents,
                        div.ring().clone(),
                        original_variables.clone(),
                    )
                };
                return (restore(q), restore(r));
            }
            self.heap_division(
                div,
                abort_on_remainder,
                assume_exact,
                quotient_bounds.as_deref(),
            )
        }
    }

    /// Select a fixed coefficient array when the dividend occupies a reasonably dense
    /// multivariate box. This avoids maintaining a monomial heap and map for every intermediate
    /// product in divisions that are known to be exact.
    fn dense_division_layout(&self) -> Option<(Vec<usize>, usize)> {
        let mut bases = Vec::with_capacity(self.nvars());
        let mut total = 1usize;
        for variable in 0..self.nvars() {
            let base = self.degree(variable).to_i32().checked_add(1)? as usize;
            total = total.checked_mul(base)?;
            if total > MAX_DENSE_DIV_BUFFER_SIZE {
                return None;
            }
            bases.push(base);
        }

        // Avoid scanning a very large mostly-empty exponent box. The floor keeps small exact
        // divisions on this path, where setting up the heap costs more than the array scan.
        if total > self.nterms().saturating_mul(64).max(1024) {
            return None;
        }

        Some((bases, total))
    }

    /// Check a reconstructed GCD candidate in a dense workspace when the inputs
    /// justify it. Generic speculative division keeps its cheap heap early exits.
    pub(crate) fn try_div_gcd_candidate(&self, divisor: &Self) -> Option<Self> {
        if self.nterms() >= 64
            && divisor.nterms() >= 2
            && self.variables() == divisor.variables()
            && self.is_polynomial()
            && divisor.is_polynomial()
            && let Some((bases, total)) = self.dense_division_layout()
            && total <= self.nterms().saturating_mul(4)
        {
            self.ring().try_div(&self.lcoeff(), &divisor.lcoeff())?;
            let (quotient, remainder) = self.clone().dense_division(divisor, &bases, total, false);
            return remainder.is_zero().then_some(quotient);
        }
        self.try_div(divisor)
    }

    fn dense_division(
        mut self,
        div: &MultivariatePolynomial<F, E, LexOrder>,
        bases: &[usize],
        total: usize,
        assume_exact: bool,
    ) -> (
        MultivariatePolynomial<F, E, LexOrder>,
        MultivariatePolynomial<F, E, LexOrder>,
    ) {
        #[inline(always)]
        fn dense_index<E: Exponent>(exponents: &[E], bases: &[usize]) -> Option<usize> {
            let mut index = 0usize;
            for (exponent, &base) in exponents.iter().zip(bases) {
                let exponent = exponent.to_i32() as usize;
                if exponent >= base {
                    return None;
                }
                index = index.checked_mul(base)?.checked_add(exponent)?;
            }
            Some(index)
        }

        #[inline(always)]
        fn position_is_divisible<E: Exponent>(
            mut position: usize,
            divisor_exponents: &[E],
            bases: &[usize],
        ) -> bool {
            for (divisor_exponent, &base) in divisor_exponents.iter().rev().zip(bases.iter().rev())
            {
                if position % base < divisor_exponent.to_i32() as usize {
                    return false;
                }
                position /= base;
            }
            true
        }

        #[inline(always)]
        fn decode_index<E: Exponent>(mut position: usize, bases: &[usize], exponents: &mut [E]) {
            for (exponent, &base) in exponents.iter_mut().rev().zip(bases.iter().rev()) {
                *exponent = E::from_i32((position % base) as i32);
                position /= base;
            }
            debug_assert_eq!(position, 0);
        }

        #[cfg(test)]
        let verification_input = self.clone();
        let ring = self.context.ring.clone();
        let mut quotient = self.zero_with_capacity(self.nterms());
        let zero_remainder = self.zero();
        let nonzero_remainder = self.one();

        // Prevent mixed-radix carries from turning an out-of-box product into
        // another monomial. A genuine exact quotient obeys these degree bounds.
        let quotient_bounds = if !assume_exact {
            let Some(bounds) = bases
                .iter()
                .enumerate()
                .map(|(variable, base)| {
                    (base - 1).checked_sub(div.degree(variable).to_i32() as usize)
                })
                .collect::<Option<Vec<_>>>()
            else {
                return (quotient, nonzero_remainder);
            };
            Some(bounds)
        } else {
            None
        };

        let divisor_indices = div
            .exponents_iter()
            .map(|exponents| dense_index(exponents, bases))
            .collect::<Option<Vec<_>>>();
        let Some(divisor_indices) = divisor_indices else {
            return (quotient, nonzero_remainder);
        };
        let divisor_leading_index = *divisor_indices.last().unwrap();

        let dividend_indices = self
            .exponents_iter()
            .map(|exponents| dense_index(exponents, bases).map(|index| index as u32))
            .collect::<Option<Vec<_>>>()
            .unwrap();
        let divisor_indices_u32 = divisor_indices
            .iter()
            .map(|&index| index as u32)
            .collect::<Vec<_>>();
        if assume_exact
            && let Some(quotient_terms) = ring.kernels().polynomial().and_then(|kernels| {
                kernels.try_dense_exact_division(DensePolynomialExactDivisionRequest {
                    total,
                    dividend_coefficients: &mut self.coefficients,
                    dividend_indices: &dividend_indices,
                    divisor_coefficients: &div.coefficients,
                    divisor_indices: &divisor_indices_u32,
                })
            })
        {
            let mut exponents = vec![E::zero(); self.nvars()];
            for (position, coefficient) in quotient_terms {
                decode_index(position as usize, bases, &mut exponents);
                quotient.coefficients.push(coefficient);
                quotient.exponents.extend_from_slice(&exponents);
            }

            #[cfg(test)]
            {
                if !(&quotient * div - verification_input).is_zero() {
                    panic!("Specialized dense exact division failed");
                }
            }

            return (quotient, zero_remainder);
        }

        let mut quotient_terms = Vec::with_capacity(self.nterms());

        let mut coefficients = (0..total).map(|_| ring.zero()).collect::<Vec<_>>();
        for (coefficient, &index) in std::mem::take(&mut self.coefficients)
            .into_iter()
            .zip(&dividend_indices)
        {
            coefficients[index as usize] = coefficient;
        }

        // The positions are processed from the top and only lower positions are updated,
        // so the coefficients can be popped instead of being replaced by a zero.
        for position in (0..total).rev() {
            let coefficient = coefficients.pop().unwrap();
            debug_assert_eq!(coefficients.len(), position);
            if ring.is_zero(&coefficient) {
                continue;
            }

            if !position_is_divisible(position, div.last_exponents(), bases) {
                return (quotient, nonzero_remainder);
            }
            let quotient_position = position - divisor_leading_index;
            if let Some(bounds) = &quotient_bounds {
                let mut index = quotient_position;
                for (&base, &bound) in bases.iter().zip(bounds).rev() {
                    if index % base > bound {
                        return (quotient, nonzero_remainder);
                    }
                    index /= base;
                }
            }
            let quotient_coefficient = if assume_exact {
                ring.exact_div_owned(coefficient, div.coefficients.last().unwrap())
            } else {
                let Some(quotient) =
                    ring.try_div_owned(coefficient, div.coefficients.last().unwrap())
                else {
                    return (quotient, nonzero_remainder);
                };
                quotient
            };

            for (&divisor_position, divisor_coefficient) in divisor_indices[..div.nterms() - 1]
                .iter()
                .zip(&div.coefficients[..div.nterms() - 1])
            {
                let target = quotient_position + divisor_position;
                if target >= position {
                    return (quotient, nonzero_remainder);
                }
                ring.sub_mul_assign(
                    unsafe { coefficients.get_unchecked_mut(target) },
                    &quotient_coefficient,
                    divisor_coefficient,
                );
            }
            quotient_terms.push((quotient_position, quotient_coefficient));
        }

        quotient_terms.reverse();
        let mut exponents = vec![E::zero(); self.nvars()];
        for (position, coefficient) in quotient_terms {
            decode_index(position, bases, &mut exponents);
            quotient.coefficients.push(coefficient);
            quotient.exponents.extend_from_slice(&exponents);
        }

        #[cfg(test)]
        {
            if !(&quotient * div - verification_input).is_zero() {
                panic!("Dense division failed");
            }
        }

        (quotient, zero_remainder)
    }

    /// Heap division for multivariate polynomials, using a cache so that only unique
    /// monomial exponents appear in the heap. Initially each quotient term has a
    /// product stream through the divisor. Once the quotient reaches the divisor's
    /// term count, new quotient terms use streams through the quotient, one per
    /// nonleading divisor term, with insertion delayed until both predecessors
    /// have been extracted.
    /// Reference: "Sparse polynomial division using a heap" by Monagan, Pearce (2011)
    ///
    /// The input must not have negative exponents.
    #[inline(never)]
    fn heap_division(
        mut self,
        div: &MultivariatePolynomial<F, E, LexOrder>,
        abort_on_remainder: bool,
        assume_exact: bool,
        quotient_bounds: Option<&[E]>,
    ) -> (
        MultivariatePolynomial<F, E, LexOrder>,
        MultivariatePolynomial<F, E, LexOrder>,
    ) {
        let original = (!abort_on_remainder).then(|| self.clone());
        #[cfg(test)]
        let verification_input = self.clone();
        let mut q = self.zero_with_capacity(self.nterms());
        let mut r = self.zero();

        let mut div_monomial_in_heap = vec![false; div.nterms()];
        let mut next_quotient_index = vec![0; div.nterms()];

        let mut cache: BTreeMap<Vec<E>, Vec<(usize, usize, bool)>> = BTreeMap::new();

        let mut h: BinaryHeap<Vec<E>> = BinaryHeap::with_capacity(self.nterms());
        let mut q_cache: Vec<Vec<(usize, usize, bool)>> = vec![];

        let mut m = vec![E::zero(); div.nvars()];
        let mut m_cache = vec![E::zero(); div.nvars()];
        let mut c;

        // The terms are consumed from the back, so the coefficients can be popped
        // instead of being replaced by a zero placeholder.
        let nterms = self.nterms();
        let nvars = self.nvars();
        let mut coefficients = std::mem::take(&mut self.coefficients);
        let exponents_back = |k: usize| {
            let index = nterms - k - 1;
            &self.exponents[index * nvars..(index + 1) * nvars]
        };

        let mut k = 0;
        while !h.is_empty() || k < nterms {
            if k < nterms && (h.is_empty() || exponents_back(k) >= h.peek().unwrap()) {
                for (s, e) in m.iter_mut().zip(exponents_back(k)) {
                    *s = *e;
                }

                c = coefficients.pop().unwrap();
                k += 1;
            } else {
                for (s, e) in m.iter_mut().zip(h.peek().unwrap().as_slice()) {
                    *s = *e;
                }
                c = self.ring().zero();
            }

            if let Some(monomial) = h.peek()
                && &m == monomial
            {
                h.pop().unwrap();

                let mut qs = cache.remove(&m).unwrap();
                self.ring().sub_mul_assign_many(
                    &mut c,
                    qs.iter()
                        .map(|(i, j, _)| (&q.coefficients[*i], div.coefficient_back(*j))),
                );
                for (i, j, next_in_divisor) in qs.drain(..) {
                    if next_in_divisor && j + 1 < div.nterms() {
                        // quotient heap product
                        for ((m, e1), e2) in m_cache
                            .iter_mut()
                            .zip(q.exponents(i))
                            .zip(div.exponents_back(j + 1))
                        {
                            *m = *e1 + *e2;
                        }

                        // TODO: make macro
                        if let Some(e) = cache.get_mut(&m_cache) {
                            e.push((i, j + 1, true));
                        } else {
                            h.push(m_cache.clone()); // only add when new
                            if let Some(mut qq) = q_cache.pop() {
                                qq.push((i, j + 1, true));
                                cache.insert(m_cache.clone(), qq);
                            } else {
                                cache.insert(m_cache.clone(), vec![(i, j + 1, true)]);
                            }
                        }
                    } else if !next_in_divisor {
                        next_quotient_index[j] = i + 1;

                        if i + 1 < q.nterms()
                            && (j == 1 // the divisor starts with the sub-leading term in the heap
                                    || next_quotient_index[j - 1] > i + 1)
                        {
                            for ((m, e1), e2) in m_cache
                                .iter_mut()
                                .zip(q.exponents(i + 1))
                                .zip(div.exponents_back(j))
                            {
                                *m = *e1 + *e2;
                            }

                            if let Some(e) = cache.get_mut(&m_cache) {
                                e.push((i + 1, j, false));
                            } else {
                                h.push(m_cache.clone()); // only add when new
                                if let Some(mut qq) = q_cache.pop() {
                                    qq.push((i + 1, j, false));
                                    cache.insert(m_cache.clone(), qq);
                                } else {
                                    cache.insert(m_cache.clone(), vec![(i + 1, j, false)]);
                                }
                            }
                        } else {
                            div_monomial_in_heap[j] = false;
                        }

                        if j + 1 < div.nterms() && !div_monomial_in_heap[j + 1] {
                            for ((m, e1), e2) in m_cache
                                .iter_mut()
                                .zip(q.exponents(i))
                                .zip(div.exponents_back(j + 1))
                            {
                                *m = *e1 + *e2;
                            }

                            if let Some(e) = cache.get_mut(&m_cache) {
                                e.push((i, j + 1, false));
                            } else {
                                h.push(m_cache.clone()); // only add when new

                                if let Some(mut qq) = q_cache.pop() {
                                    qq.push((i, j + 1, false));
                                    cache.insert(m_cache.clone(), qq);
                                } else {
                                    cache.insert(m_cache.clone(), vec![(i, j + 1, false)]);
                                }
                            }

                            div_monomial_in_heap[j + 1] = true;
                        }
                    }
                }

                q_cache.push(qs);
            }

            if self.ring().is_zero(&c) {
                continue;
            }

            if div.last_exponents().iter().zip(&m).all(|(ge, me)| me >= ge) {
                if quotient_bounds.is_some_and(|bounds| {
                    m.iter()
                        .zip(div.last_exponents())
                        .zip(bounds)
                        .any(|((m, d), bound)| *m - *d > *bound)
                }) {
                    return (q, self.one());
                }
                let quotient_coefficient = if assume_exact {
                    self.ring()
                        .exact_div_owned(c, div.coefficients.last().unwrap())
                } else {
                    let Some(quotient) = self.ring().try_div(&c, div.coefficients.last().unwrap())
                    else {
                        if abort_on_remainder {
                            r = self.one();
                            return (q, r);
                        }
                        return (self.zero(), original.unwrap());
                    };
                    quotient
                };
                q.coefficients.push(quotient_coefficient);

                q.exponents.extend(
                    div.last_exponents()
                        .iter()
                        .zip(&m)
                        .map(|(ge, me)| *me - *ge),
                );

                if div.nterms() == 1 {
                    continue;
                }

                for ((m, e1), e2) in m_cache
                    .iter_mut()
                    .zip(q.last_exponents())
                    .zip(div.exponents_back(1))
                {
                    *m = *e1 + *e2;
                }

                if q.nterms() < div.nterms() {
                    // using quotient heap

                    if let Some(e) = cache.get_mut(&m_cache) {
                        e.push((q.nterms() - 1, 1, true));
                    } else {
                        h.push(m_cache.clone()); // only add when new
                        if let Some(mut qq) = q_cache.pop() {
                            qq.push((q.nterms() - 1, 1, true));
                            cache.insert(m_cache.clone(), qq);
                        } else {
                            cache.insert(m_cache.clone(), vec![(q.nterms() - 1, 1, true)]);
                        }
                    }
                } else {
                    // using divisor heap
                    if !div_monomial_in_heap[1] {
                        div_monomial_in_heap[1] = true;

                        if let Some(e) = cache.get_mut(&m_cache) {
                            e.push((q.nterms() - 1, 1, false));
                        } else {
                            h.push(m_cache.clone()); // only add when new
                            if let Some(mut qq) = q_cache.pop() {
                                qq.push((q.nterms() - 1, 1, false));
                                cache.insert(m_cache.clone(), qq);
                            } else {
                                cache.insert(m_cache.clone(), vec![(q.nterms() - 1, 1, false)]);
                            }
                        }
                    }
                }
            } else if abort_on_remainder {
                r = self.one();
                return (q, r);
            } else {
                r.coefficients.push(c);
                r.exponents.extend(&m);
            }
        }

        // q and r have the highest monomials first
        q.reverse_monomials();
        r.reverse_monomials();

        #[cfg(test)]
        {
            if !(&q * div + r.clone() - verification_input.clone()).is_zero() {
                panic!("Division failed: ({verification_input})/({div}): q={q}, r={r}");
            }
        }

        (q, r)
    }

    /// Heap division, but with the exponents packed into a `u64`.
    /// Each exponent is limited to 32767 if there are 5 or fewer variables,
    /// or 127 if there are 8 or fewer variables, such that the last bit per byte can
    /// be used to check for subtraction overflow, serving as a division test.
    ///
    /// The input must not have negative exponents.
    #[inline(never)]
    fn heap_division_packed_exp(
        mut self,
        div: &MultivariatePolynomial<F, E, LexOrder>,
        abort_on_remainder: bool,
        pack_u8: bool,
        assume_exact: bool,
        quotient_bounds: Option<&[E]>,
    ) -> (
        MultivariatePolynomial<F, E, LexOrder>,
        MultivariatePolynomial<F, E, LexOrder>,
    ) {
        let original = (!abort_on_remainder).then(|| self.clone());
        #[cfg(test)]
        let verification_input = self.clone();
        let mut q = self.zero_with_capacity(self.nterms());
        let mut r = self.zero();

        let pack_a: Vec<_> = if pack_u8 {
            self.exponents_iter().map(|c| E::pack(c)).collect()
        } else {
            self.exponents_iter().map(|c| E::pack_u16(c)).collect()
        };
        let pack_div: Vec<_> = if pack_u8 {
            div.exponents_iter().map(|c| E::pack(c)).collect()
        } else {
            div.exponents_iter().map(|c| E::pack_u16(c)).collect()
        };

        let packed_quotient_bounds = quotient_bounds.map(|bounds| {
            if pack_u8 {
                E::pack(bounds)
            } else {
                E::pack_u16(bounds)
            }
        });

        let mut div_monomial_in_heap = vec![false; div.nterms()];
        let mut next_quotient_index = vec![0; div.nterms()];

        let mut cache: BTreeMap<u64, Vec<(usize, usize, bool)>> = BTreeMap::new();

        #[inline(always)]
        fn divides(a: u64, b: u64, pack_u8: bool) -> Option<u64> {
            let d = a.overflowing_sub(b).0;
            if pack_u8 && (d & 9259542123273814144u64 == 0)
                || !pack_u8 && (d & 9223512776490647552u64 == 0)
            {
                Some(d)
            } else {
                None
            }
        }

        let mut h: BinaryHeap<u64> = BinaryHeap::with_capacity(self.nterms());
        let mut q_cache: Vec<Vec<(usize, usize, bool)>> = Vec::with_capacity(self.nterms());

        let mut m;
        let mut m_cache;
        let mut c;

        let mut q_exp = Vec::with_capacity(self.nterms());

        // The terms are consumed from the back, so the coefficients can be popped
        // instead of being replaced by a zero placeholder.
        let nterms = self.nterms();
        let mut coefficients = std::mem::take(&mut self.coefficients);

        let mut k = 0;
        while !h.is_empty() || k < nterms {
            if k < nterms && (h.is_empty() || pack_a[nterms - k - 1] >= *h.peek().unwrap()) {
                m = pack_a[nterms - k - 1];
                c = coefficients.pop().unwrap();

                k += 1;
            } else {
                m = *h.peek().unwrap();
                c = self.ring().zero();
            }

            if let Some(monomial) = h.peek()
                && &m == monomial
            {
                h.pop().unwrap();

                let mut qs = cache.remove(&m).unwrap();
                self.ring().sub_mul_assign_many(
                    &mut c,
                    qs.iter()
                        .map(|(i, j, _)| (&q.coefficients[*i], div.coefficient_back(*j))),
                );
                for (i, j, next_in_divisor) in qs.drain(..) {
                    if next_in_divisor && j + 1 < div.nterms() {
                        // quotient heap product
                        m_cache = q_exp[i] + pack_div[div.nterms() - (j + 1) - 1];

                        // TODO: make macro
                        if let Some(e) = cache.get_mut(&m_cache) {
                            e.push((i, j + 1, true));
                        } else {
                            h.push(m_cache); // only add when new
                            if let Some(mut qq) = q_cache.pop() {
                                qq.push((i, j + 1, true));
                                cache.insert(m_cache, qq);
                            } else {
                                cache.insert(m_cache, vec![(i, j + 1, true)]);
                            }
                        }
                    } else if !next_in_divisor {
                        next_quotient_index[j] = i + 1;

                        if i + 1 < q.nterms()
                            && (j == 1 // the divisor starts with the sub-leading term in the heap
                                    || next_quotient_index[j - 1] > i + 1)
                        {
                            m_cache = q_exp[i + 1] + pack_div[div.nterms() - j - 1];

                            if let Some(e) = cache.get_mut(&m_cache) {
                                e.push((i + 1, j, false));
                            } else {
                                h.push(m_cache); // only add when new
                                if let Some(mut qq) = q_cache.pop() {
                                    qq.push((i + 1, j, false));
                                    cache.insert(m_cache, qq);
                                } else {
                                    cache.insert(m_cache, vec![(i + 1, j, false)]);
                                }
                            }
                        } else {
                            div_monomial_in_heap[j] = false;
                        }

                        if j + 1 < div.nterms() && !div_monomial_in_heap[j + 1] {
                            m_cache = q_exp[i] + pack_div[div.nterms() - (j + 1) - 1];

                            if let Some(e) = cache.get_mut(&m_cache) {
                                e.push((i, j + 1, false));
                            } else {
                                h.push(m_cache); // only add when new

                                if let Some(mut qq) = q_cache.pop() {
                                    qq.push((i, j + 1, false));
                                    cache.insert(m_cache, qq);
                                } else {
                                    cache.insert(m_cache, vec![(i, j + 1, false)]);
                                }
                            }

                            div_monomial_in_heap[j + 1] = true;
                        }
                    }
                }

                q_cache.push(qs);
            }

            if self.ring().is_zero(&c) {
                continue;
            }

            let q_e = divides(m, pack_div[pack_div.len() - 1], pack_u8);
            if let Some(q_e) = q_e {
                if packed_quotient_bounds
                    .is_some_and(|bounds| divides(bounds, q_e, pack_u8).is_none())
                {
                    return (q, self.one());
                }
                let quotient_coefficient = if assume_exact {
                    self.ring()
                        .exact_div_owned(c, div.coefficients.last().unwrap())
                } else {
                    let Some(quotient) = self.ring().try_div(&c, div.coefficients.last().unwrap())
                    else {
                        if abort_on_remainder {
                            r = self.one();
                            return (q, r);
                        }
                        return (self.zero(), original.unwrap());
                    };
                    quotient
                };
                q.coefficients.push(quotient_coefficient);

                let len = q.exponents.len();
                q.exponents.resize(len + self.nvars(), E::zero());

                if pack_u8 {
                    E::unpack(q_e, &mut q.exponents[len..len + self.nvars()]);
                } else {
                    E::unpack_u16(q_e, &mut q.exponents[len..len + self.nvars()]);
                }
                q_exp.push(q_e);

                if div.nterms() == 1 {
                    continue;
                }

                m_cache = q_exp.last().unwrap() + pack_div[pack_div.len() - 2];

                if q.nterms() < div.nterms() {
                    // using quotient heap

                    if let Some(e) = cache.get_mut(&m_cache) {
                        e.push((q.nterms() - 1, 1, true));
                    } else {
                        h.push(m_cache); // only add when new
                        if let Some(mut qq) = q_cache.pop() {
                            qq.push((q.nterms() - 1, 1, true));
                            cache.insert(m_cache, qq);
                        } else {
                            cache.insert(m_cache, vec![(q.nterms() - 1, 1, true)]);
                        }
                    }
                } else {
                    // using divisor heap
                    if !div_monomial_in_heap[1] {
                        div_monomial_in_heap[1] = true;

                        if let Some(e) = cache.get_mut(&m_cache) {
                            e.push((q.nterms() - 1, 1, false));
                        } else {
                            h.push(m_cache); // only add when new
                            if let Some(mut qq) = q_cache.pop() {
                                qq.push((q.nterms() - 1, 1, false));
                                cache.insert(m_cache, qq);
                            } else {
                                cache.insert(m_cache, vec![(q.nterms() - 1, 1, false)]);
                            }
                        }
                    }
                }
            } else if abort_on_remainder {
                r = self.one();
                return (q, r);
            } else {
                r.coefficients.push(c);
                let len = r.exponents.len();
                r.exponents.resize(len + self.nvars(), E::zero());

                if pack_u8 {
                    E::unpack(m, &mut r.exponents[len..len + self.nvars()]);
                } else {
                    E::unpack_u16(m, &mut r.exponents[len..len + self.nvars()]);
                }
            }
        }

        // q and r have the highest monomials first
        q.reverse_monomials();
        r.reverse_monomials();

        #[cfg(test)]
        {
            if !(&q * div + r.clone() - verification_input.clone()).is_zero() {
                panic!("Division failed: ({verification_input})/({div}): q={q}, r={r}");
            }
        }

        (q, r)
    }
}

impl<F: Field, E: Exponent, O: MonomialOrder> MultivariatePolynomial<F, E, O> {
    /// Make the polynomial monic, i.e., make the leading coefficient `1` by
    /// multiplying all monomials with `1/lcoeff`.
    pub fn make_monic(self) -> Self {
        if self.lcoeff() != self.ring().one() {
            let ci = self.ring().inv(&self.lcoeff());
            self.mul_coeff(ci)
        } else {
            self
        }
    }
}

impl<R: Field + RealEmbedding, E: PositiveExponent> MultivariatePolynomial<R, E, LexOrder> {
    /// Count the distinct roots of this polynomial in the open interval
    /// `(0, +infinity)` using a Sturm sequence.
    ///
    /// The coefficient ring supplies the real embedding used to determine
    /// coefficient signs. The polynomial must be univariate. A constant
    /// nonzero polynomial has no roots, while the zero polynomial is rejected.
    pub fn count_positive_real_roots(&self) -> Result<usize, PositiveRealRootCountError<R::Error>> {
        if self.is_zero() {
            return Err(PositiveRealRootCountError::ZeroPolynomial);
        }
        if self.nvars() == 0 {
            return Ok(0);
        }
        if self.nvars() != 1 {
            return Err(PositiveRealRootCountError::NotUnivariate {
                variables: self.nvars(),
            });
        }

        let mut previous = self.to_univariate_from_univariate(0);
        let mut current = previous.derivative();
        let mut sturm_sequence = vec![previous.clone()];

        if !current.is_zero() {
            sturm_sequence.push(current.clone());
        }

        while !current.is_zero() {
            let remainder = -previous.rem(&current);
            previous = current;
            current = remainder;
            if !current.is_zero() {
                sturm_sequence.push(current.clone());
            }
        }

        let sign_variations = |at_positive_infinity: bool| {
            let mut previous_sign = Ordering::Equal;
            let mut variations = 0usize;

            for polynomial in &sturm_sequence {
                let value = if at_positive_infinity {
                    polynomial.lcoeff()
                } else {
                    polynomial.get_constant()
                };
                let sign = self
                    .ring()
                    .try_sign(&value)
                    .map_err(PositiveRealRootCountError::Comparison)?;
                if sign == Ordering::Equal {
                    continue;
                }
                if previous_sign != Ordering::Equal && sign != previous_sign {
                    variations += 1;
                }
                previous_sign = sign;
            }

            Ok::<_, PositiveRealRootCountError<R::Error>>(variations)
        };

        let at_zero = sign_variations(false)?;
        let at_positive_infinity = sign_variations(true)?;
        at_zero
            .checked_sub(at_positive_infinity)
            .ok_or(PositiveRealRootCountError::InvalidSturmSequence)
    }
}

impl<F: Field, E: PositiveExponent, O: MonomialOrder> MultivariatePolynomial<F, E, O> {
    /// Integrate the polynomial w.r.t the variable `var`,
    /// producing the antiderivative with zero constant.
    pub fn integrate(&self, var: usize) -> Self {
        debug_assert!(var < self.nvars());
        if self.is_zero() {
            return self.zero();
        }

        let mut res = self.zero_with_capacity(self.nterms());

        let mut exp = vec![E::zero(); self.nvars()];
        for x in self {
            exp.copy_from_slice(x.exponents);
            let pow = exp[var].to_u32() as u64;
            exp[var] += E::one();
            res.append_monomial(
                self.ring()
                    .div(x.coefficient, &self.ring().nth(Integer::from(pow) + 1)),
                &exp,
            );
        }

        res
    }
}

impl<F: Field, E: PositiveExponent> MultivariatePolynomial<F, E, LexOrder> {
    /// Optimized division routine for univariate polynomials over a field, which
    /// makes the divisor monic first.
    pub fn quot_rem_univariate(
        &self,
        div: &mut MultivariatePolynomial<F, E, LexOrder>,
    ) -> (
        MultivariatePolynomial<F, E, LexOrder>,
        MultivariatePolynomial<F, E, LexOrder>,
    ) {
        if self.is_zero() {
            return (self.clone(), self.clone());
        }

        if div.nterms() == 1 {
            // calculate inverse once
            let inv = self.ring().inv(&div.coefficients[0]);

            if div.is_constant() {
                let mut q = self.clone();
                for c in &mut q.coefficients {
                    self.ring().mul_assign(c, &inv);
                }

                return (q, self.zero());
            }

            let mut q = self.zero_with_capacity(self.nterms());
            let mut r = self.zero();
            let dive = div.exponents(0);

            for m in self.into_iter() {
                if m.exponents.iter().zip(dive).all(|(a, b)| a >= b) {
                    q.coefficients.push(self.ring().mul(m.coefficient, &inv));

                    for (ee, ed) in m.exponents.iter().zip(dive) {
                        q.exponents.push(*ee - *ed);
                    }
                } else {
                    r.coefficients.push(m.coefficient.clone());
                    r.exponents.extend(m.exponents);
                }
            }
            return (q, r);
        }

        // normalize the lcoeff to 1 to prevent a costly inversion
        if !self.ring().is_one(&div.lcoeff()) {
            let o = div.lcoeff();
            let inv = self.ring().inv(&div.lcoeff());

            for c in &mut div.coefficients {
                self.ring().mul_assign(c, &inv);
            }

            let mut res = self.quot_rem_univariate_monic(div);

            for c in &mut res.0.coefficients {
                self.ring().mul_assign(c, &inv);
            }

            for c in &mut div.coefficients {
                self.ring().mul_assign(c, &o);
            }

            return res;
        }

        self.quot_rem_univariate_monic(div)
    }

    /// Compute self^n % m where m is a polynomial
    pub fn exp_mod_univariate(&self, mut n: Integer, m: &mut Self) -> Self {
        if n.is_zero() {
            return self.one();
        }

        // use binary exponentiation and mod at every stage
        let mut x = self.quot_rem_univariate(m).1;
        let mut y = self.one();
        while !n.is_one() {
            if (&n % &Integer::Single(2)).is_one() {
                y = (&y * &x).quot_rem_univariate(m).1;
                n -= &Integer::one();
            }

            x = (&x * &x).quot_rem_univariate(m).1;
            n /= 2;
        }

        (x * &y).quot_rem_univariate(m).1
    }

    /// Perform a fast univariate division of `self` by `div`, using a precomputed inverse of `div` reversed.
    pub fn quot_rem_univariate_fast(&self, div: &Self, var: usize, inv_div: &Self) -> (Self, Self) {
        if div.is_zero() {
            panic!("Cannot divide by 0 polynomial");
        }

        if self.is_zero() {
            return (self.clone(), self.clone());
        }

        let deg_a = *self.last_exponents().iter().max().unwrap();
        let deg_b = *div.last_exponents().iter().max().unwrap();
        if deg_a < deg_b {
            return (self.zero(), self.clone());
        }

        let m = deg_a - deg_b;

        let mut self_i = self.clone();
        self_i.reverse();
        let mut q = (&self_i * &inv_div.mod_var(var, m + E::one())).mod_var(var, m + E::one());

        q.reverse();

        if q.degree(var) < m {
            let mut exp = vec![E::zero(); self.nvars()];
            exp[var] = m - q.degree(var);
            q = q.mul_exp(&exp);
        }

        let r = self - &(div * &q);

        (q, r)
    }

    /// Compute `self^n % m` where `m` is a polynomial, using a precomputed inverse of `m` reversed.
    pub fn exp_mod_univariate_fast(
        &mut self,
        var: usize,
        mut n: Integer,
        m: &Self,
        m_inv: &Self,
    ) -> Self {
        if n.is_zero() {
            return self.one();
        }

        // use binary exponentiation and mod at every stage
        let mut x = self.quot_rem_univariate_fast(m, var, m_inv).1;
        let mut y = self.one();
        while !n.is_one() {
            if (&n % &Integer::Single(2)).is_one() {
                y = (&y * &x).quot_rem_univariate_fast(m, var, m_inv).1;
                n -= &Integer::one();
            }

            x = (&x * &x).quot_rem_univariate_fast(m, var, m_inv).1;
            n /= 2;
        }

        (x * &y).quot_rem_univariate_fast(m, var, m_inv).1
    }

    /// Compute `(g, s, t)` where `self * s + other * t = g`
    /// by means of the extended Euclidean algorithm.
    pub fn eea_univariate(&self, other: &Self) -> (Self, Self, Self) {
        let mut r0 = self.clone().make_monic();
        let mut r1 = other.clone().make_monic();
        let mut s0 = self.constant(self.ring().inv(&self.lcoeff()));
        let mut s1 = self.zero();
        let mut t0 = self.zero();
        let mut t1 = self.constant(self.ring().inv(&other.lcoeff()));

        while !r1.is_zero() {
            let (q, r) = r0.quot_rem_univariate(&mut r1);
            if self.ring().is_zero(&r.lcoeff()) {
                return (r1, s1, t1);
            }

            let a = self.ring().inv(&r.lcoeff());
            (r1, r0) = (r.mul_coeff(a.clone()), r1);
            (s1, s0) = ((s0 - &q * &s1).mul_coeff(a.clone()), s1);
            (t1, t0) = ((t0 - q * &t1).mul_coeff(a), t1);
        }

        (r0, s0, t0)
    }

    /// Compute `(s1,...,n2)` where `A0 * s0 + ... + An * sn = g`
    /// where `Ai = prod(polys[j], j != i)`
    /// by means of the extended Euclidean algorithm.
    ///
    /// The `polys` must be pairwise co-prime.
    pub fn diophantine_univariate(polys: &mut [Self], b: &Self) -> Vec<Self> {
        let mut cur = polys.last().unwrap().clone();
        let mut a = vec![cur.clone()];
        for x in polys[1..].iter().rev().skip(1) {
            cur = cur * x;
            a.push(cur.clone());
        }
        a.reverse();

        let mut ss = vec![];
        let mut cur_s = b.clone();
        for (p, aa) in polys.iter_mut().zip(&mut a) {
            let (g, s, t) = p.eea_univariate(aa);
            debug_assert!(g.is_one());
            let new_s = (t * &cur_s).quot_rem_univariate(p).1;
            ss.push(new_s);
            cur_s = (s * &cur_s).quot_rem_univariate(aa).1;
        }

        ss.push(cur_s);
        ss
    }

    /// Compute the Padé approximant of a univariate polynomial modulo
    /// `x^(deg_n + deg_d + 1)` with the given numerator and denominator degree
    /// bounds. The denominator has constant term one. Returns `None` if no
    /// such pair exists or the required modulus exponent cannot be represented.
    pub fn rational_approximant_univariate(&self, deg_n: u32, deg_d: u32) -> Option<(Self, Self)> {
        if self.is_constant() {
            return Some((self.clone(), self.one()));
        }
        let var = self.last_exponents().iter().position(|x| !x.is_zero())?;
        if self.degree(var).to_u32() <= deg_n {
            return Some((self.clone(), self.one()));
        }

        let order = deg_n.checked_add(deg_d)?.checked_add(1)?;
        let power = E::try_from(i32::try_from(order).ok()?).ok()?;
        let mut exp = vec![E::zero(); self.nvars()];
        exp[var] = power;
        let mut v0 = self.monomial(self.ring().one(), exp);
        let mut v1 = self.zero();
        let mut w0 = self.mod_var(var, power);
        let mut w1 = self.one();

        while w0.degree(var).to_u32() > deg_n {
            let (q, r) = v0.quot_rem_univariate(&mut w0);
            (w1, v1) = (v1 - q * &w1, w1);
            (v0, w0) = (w0, r);
        }

        let constant = w1.get_constant();
        if self.ring().is_zero(&constant) {
            return None;
        }
        let inv = self.ring().inv(&constant);
        Some((w0.mul_coeff(inv.clone()), w1.mul_coeff(inv)))
    }

    /// Shift a variable `var` to `var+shift`, using an optimized routine that
    /// uses a power cache. If working in a finite field, the characteristic
    /// should be larger than the degree of the polynomial.
    pub fn shift_var_cached(&self, var: usize, shift: &F::Element) -> Self {
        let d = self.degree(var).to_u32() as usize;

        let y_poly = self.to_univariate_polynomial_list(var);
        let mut sample_powers = Vec::with_capacity(d + 1);
        let mut accum = self.ring().one();

        sample_powers.push(self.ring().one());
        for _ in 0..d {
            self.ring().mul_assign(&mut accum, shift);
            sample_powers.push(accum.clone());
        }
        let mut v = vec![self.zero(); d + 1];
        for (x_poly, p) in y_poly {
            let i = p.to_u32() as usize;
            v[i] = x_poly.mul_coeff(sample_powers[i].clone());
        }

        for k in 0..d {
            for j in (k..d).rev() {
                v[j] = &v[j] + &v[j + 1];
            }
        }

        let mut accum_inv = self.ring().one();
        let sample_point_inv = self.ring().inv(shift);
        let mut shifted_coefficients = Vec::with_capacity(v.len());
        for (i, mut v) in v.into_iter().enumerate() {
            v = v.mul_coeff(accum_inv.clone());

            for x in v.exponents.chunks_mut(self.nvars()) {
                x[var] = E::from_u32(i as u32);
            }

            shifted_coefficients.push(v);

            self.ring().mul_assign(&mut accum_inv, &sample_point_inv);
        }

        self.merge_shifted_univariate_coefficients(shifted_coefficients)
    }
}

impl<R: Ring, E: Exponent> Derivable for PolynomialRing<R, E> {
    type Variable = PolyVariable;

    fn derivative(
        &self,
        p: &MultivariatePolynomial<R, E>,
        x: &PolyVariable,
    ) -> MultivariatePolynomial<R, E> {
        if let Some(pos) = p.get_vars_ref().iter().position(|v| v == x) {
            p.derivative(pos)
        } else {
            self.zero()
        }
    }
}

impl<R: EuclideanDomain, E: Exponent> MultivariatePolynomial<AlgebraicExtension<R>, E> {
    /// Convert the polynomial to a multivariate polynomial that contains the
    /// variable in the number field.
    pub fn from_number_field(&self) -> MultivariatePolynomial<R, E> {
        let var = &self.ring().poly().get_vars_ref()[0];

        let (var_map, var_index) = if let Some(p) =
            self.get_vars_ref().iter().position(|v| v == var)
        {
            if self.degree(p) > E::zero() {
                panic!(
                    "The variable of the minimal polynomial of the coefficient field also appears in the polynomial"
                );
            }
            (self.variables().clone(), p)
        } else {
            let p = self.get_vars_ref().len();
            let mut v = self.get_vars_ref().to_vec();
            v.push(var.clone());
            (Arc::new(v), p)
        };

        // the terms are out of order when the variable of the minimal polynomial is not the last one
        let nvars = var_map.len();
        let mut coefficients = Vec::with_capacity(self.nterms());
        let mut exponents = Vec::with_capacity(self.nterms() * nvars);
        let mut exp = vec![E::zero(); nvars];
        for t in self {
            exp[..self.nvars()].copy_from_slice(t.exponents);
            for t2 in &t.coefficient.poly {
                exp[var_index] = E::from_i32(t2.exponents[0].to_i32());
                coefficients.push(t2.coefficient.clone());
                exponents.extend_from_slice(&exp);
            }
        }

        MultivariatePolynomial::from_coefficient_list(
            coefficients,
            exponents,
            var_map,
            self.ring().poly().ring(),
        )
    }
}

/// Word operations used by one incremental integer-polynomial CRT merge.
pub(super) trait WordCrt: FiniteFieldWorkspace + Copy {
    type IntegerReducer;

    fn integer_reducer(modulus: Self, max_bits: u64) -> Self::IntegerReducer;
    fn reduce_precomputed(value: &Integer, reducer: &Self::IntegerReducer) -> Self;

    /// Reduce an integer to the standard representative in `[0, modulus)`.
    fn reduce_integer(value: &Integer, modulus: Self) -> Self;

    /// Compute the symmetric word `t` satisfying
    /// `t * accumulated_modulus = image - accumulated_coefficient (mod p)`.
    fn correction(
        field: &FiniteField<Self>,
        image: &FiniteFieldElement<Self>,
        accumulated_mod_p: Self,
        modulus_inverse: &FiniteFieldElement<Self>,
    ) -> i64
    where
        FiniteField<Self>: FiniteFieldCore<Self> + Set<Element = FiniteFieldElement<Self>> + Ring;
}

impl WordCrt for u32 {
    type IntegerReducer = crate::domains::integer::IntegerModU32Context;

    fn integer_reducer(modulus: Self, max_bits: u64) -> Self::IntegerReducer {
        Self::IntegerReducer::new(modulus, max_bits)
    }

    #[inline]
    fn reduce_precomputed(value: &Integer, reducer: &Self::IntegerReducer) -> Self {
        reducer.reduce(value)
    }

    #[inline(always)]
    fn reduce_integer(value: &Integer, modulus: Self) -> Self {
        match value {
            Integer::Single(value) => value.rem_euclid(i64::from(modulus)) as u32,
            Integer::Double(value) => value.get().rem_euclid(i128::from(modulus)) as u32,
            Integer::Large(value) => value.mod_u(modulus),
        }
    }

    #[inline(always)]
    fn correction(
        field: &FiniteField<Self>,
        image: &FiniteFieldElement<Self>,
        accumulated_mod_p: Self,
        modulus_inverse: &FiniteFieldElement<Self>,
    ) -> i64 {
        let image = field.from_element(image);
        let delta = if image >= accumulated_mod_p {
            image - accumulated_mod_p
        } else {
            field.get_prime() - (accumulated_mod_p - image)
        };

        // `modulus_inverse` is in Montgomery form. Multiplying it by a standard residue performs
        // exactly one Montgomery reduction and leaves the standard correction in the inner word.
        let correction = *field
            .mul(&FiniteFieldElement::from_inner(delta), modulus_inverse)
            .inner();
        if correction <= field.get_prime() / 2 {
            i64::from(correction)
        } else {
            -i64::from(field.get_prime() - correction)
        }
    }
}

impl WordCrt for u64 {
    type IntegerReducer = u64;

    fn integer_reducer(modulus: Self, _max_bits: u64) -> Self::IntegerReducer {
        modulus
    }

    #[inline]
    fn reduce_precomputed(value: &Integer, reducer: &Self::IntegerReducer) -> Self {
        Self::reduce_integer(value, *reducer)
    }

    #[inline(always)]
    fn reduce_integer(value: &Integer, modulus: Self) -> Self {
        match value {
            &Integer::Single(value) => (i128::from(value)).rem_euclid(i128::from(modulus)) as u64,
            &Integer::Double(value) => value.get().rem_euclid(i128::from(modulus)) as u64,
            Integer::Large(value) => value.mod_u64(modulus),
        }
    }

    #[inline(always)]
    fn correction(
        field: &FiniteField<Self>,
        image: &FiniteFieldElement<Self>,
        accumulated_mod_p: Self,
        modulus_inverse: &FiniteFieldElement<Self>,
    ) -> i64 {
        let image = field.from_element(image);
        let delta = if image >= accumulated_mod_p {
            image - accumulated_mod_p
        } else {
            field.get_prime() - (accumulated_mod_p - image)
        };

        let correction = *field
            .mul(&FiniteFieldElement::from_inner(delta), modulus_inverse)
            .inner();
        if correction <= field.get_prime() / 2 {
            correction as i64
        } else {
            -((field.get_prime() - correction) as i64)
        }
    }
}

/// Precomputed data for merging one word-prime image into an integer polynomial.
///
/// For an accumulated modulus `M` and a new prime `p`, construction computes
/// `(M mod p)^-1` once. Each coefficient then needs one word reduction and one fused update
/// `a += M*t`, where `t` is chosen symmetrically modulo `p`.
pub(super) struct IntegerPolynomialCrtContext<'a, UField>
where
    UField: WordCrt,
    FiniteField<UField>: FiniteFieldCore<UField> + Set<Element = FiniteFieldElement<UField>> + Ring,
{
    modulus: &'a Integer,
    field: &'a FiniteField<UField>,
    modulus_inverse: FiniteFieldElement<UField>,
}

impl<'a, UField> IntegerPolynomialCrtContext<'a, UField>
where
    UField: WordCrt,
    FiniteField<UField>: FiniteFieldCore<UField> + Set<Element = FiniteFieldElement<UField>> + Ring,
{
    /// Precompute the inverse needed by every coefficient in this CRT image.
    pub(super) fn new(modulus: &'a Integer, field: &'a FiniteField<UField>) -> Option<Self> {
        assert!(
            !modulus.is_zero() && !modulus.is_negative(),
            "the accumulated CRT modulus must be positive"
        );
        let reduced_modulus = UField::reduce_integer(modulus, field.get_prime());
        let modulus_inverse = field.try_inv(&field.to_element(reduced_modulus))?;
        Some(Self {
            modulus,
            field,
            modulus_inverse,
        })
    }

    #[inline(always)]
    fn merge_coefficient(
        &self,
        accumulated: &mut Integer,
        image: &FiniteFieldElement<UField>,
        reducer: &UField::IntegerReducer,
    ) {
        let accumulated_mod_p = UField::reduce_precomputed(accumulated, reducer);
        let correction =
            UField::correction(self.field, image, accumulated_mod_p, &self.modulus_inverse);
        if correction != 0 {
            Z.add_mul_assign(accumulated, self.modulus, &Integer::Single(correction));
        }
    }

    /// Merge `image` into `accumulator` while keeping every coefficient symmetric modulo `M*p`.
    ///
    /// The coefficients in `accumulator` must initially be symmetric modulo `M`. Equal supports
    /// are updated in place. If a term vanished in one modular image, the sorted fallback merges
    /// both supports and supplies a zero coefficient on the missing side.
    pub(super) fn merge_assign<E: Exponent, O: MonomialOrder>(
        &self,
        accumulator: &mut MultivariatePolynomial<IntegerRing, E, O>,
        image: &MultivariatePolynomial<FiniteField<UField>, E, O>,
    ) {
        assert_eq!(accumulator.variables(), image.variables());
        assert!(
            image.ring().get_prime() == self.field.get_prime(),
            "the modular image must use the CRT context's prime"
        );
        debug_assert!(
            accumulator
                .coefficients
                .iter()
                .all(|coefficient| coefficient.abs() * Integer::from(2) <= *self.modulus)
        );

        // Amortize radix-power preparation across a sufficiently large coefficient batch.
        let reduction_bits = if accumulator.nterms() >= 32 {
            self.modulus.significant_bits()
        } else {
            0
        };
        let reducer = UField::integer_reducer(self.field.get_prime(), reduction_bits);
        if accumulator.exponents == image.exponents {
            for (accumulated, image) in accumulator.coefficients.iter_mut().zip(&image.coefficients)
            {
                self.merge_coefficient(accumulated, image, &reducer);
                debug_assert!(!accumulated.is_zero());
            }
            return;
        }

        let mut result = accumulator.zero_with_capacity(accumulator.nterms() + image.nterms());
        let zero_image = self.field.zero();
        let mut accumulator_index = 0;
        let mut image_index = 0;

        while accumulator_index < accumulator.nterms() || image_index < image.nterms() {
            let (exponents, mut coefficient, image_coefficient) =
                if accumulator_index < accumulator.nterms() && image_index < image.nterms() {
                    match O::cmp(
                        accumulator.exponents(accumulator_index),
                        image.exponents(image_index),
                    ) {
                        Ordering::Equal => {
                            accumulator_index += 1;
                            image_index += 1;
                            (
                                accumulator.exponents(accumulator_index - 1),
                                accumulator.coefficients[accumulator_index - 1].clone(),
                                &image.coefficients[image_index - 1],
                            )
                        }
                        Ordering::Less => {
                            accumulator_index += 1;
                            (
                                accumulator.exponents(accumulator_index - 1),
                                accumulator.coefficients[accumulator_index - 1].clone(),
                                &zero_image,
                            )
                        }
                        Ordering::Greater => {
                            image_index += 1;
                            (
                                image.exponents(image_index - 1),
                                Integer::zero(),
                                &image.coefficients[image_index - 1],
                            )
                        }
                    }
                } else if accumulator_index < accumulator.nterms() {
                    accumulator_index += 1;
                    (
                        accumulator.exponents(accumulator_index - 1),
                        accumulator.coefficients[accumulator_index - 1].clone(),
                        &zero_image,
                    )
                } else {
                    image_index += 1;
                    (
                        image.exponents(image_index - 1),
                        Integer::zero(),
                        &image.coefficients[image_index - 1],
                    )
                };

            self.merge_coefficient(&mut coefficient, image_coefficient, &reducer);
            result.append_monomial(coefficient, exponents);
        }

        *accumulator = result;
    }
}

impl<E: Exponent> MultivariatePolynomial<IntegerRing, E> {
    /// Compute the polynomial that is congruent to `self` modulo `m` and `other` modulo `p` using the Chinese Remainder Theorem.
    pub fn chinese_remainder(&self, other: &Self, m: &Integer, p: &Integer) -> Self {
        let mut i = 0;
        let mut j = 0;

        let mut res = self.zero();

        while i < self.nterms() || j < other.nterms() {
            let (exp, mut c1, mut c2) = if i < self.nterms() && j < other.nterms() {
                match self.exponents(i).cmp(other.exponents(j)) {
                    std::cmp::Ordering::Equal => {
                        i += 1;
                        j += 1;
                        (
                            self.exponents(i - 1),
                            self.coefficients[i - 1].clone(),
                            other.coefficients[j - 1].clone(),
                        )
                    }
                    std::cmp::Ordering::Less => {
                        i += 1;
                        (
                            self.exponents(i - 1),
                            self.coefficients[i - 1].clone(),
                            0.into(),
                        )
                    }
                    std::cmp::Ordering::Greater => {
                        j += 1;
                        (
                            other.exponents(j - 1),
                            0.into(),
                            other.coefficients[j - 1].clone(),
                        )
                    }
                }
            } else if i < self.nterms() {
                i += 1;
                (
                    self.exponents(i - 1),
                    self.coefficients[i - 1].clone(),
                    0.into(),
                )
            } else {
                j += 1;
                (
                    other.exponents(j - 1),
                    0.into(),
                    other.coefficients[j - 1].clone(),
                )
            };

            if c1.is_negative() {
                c1 += m;
            }
            if c2.is_negative() {
                c2 += p;
            }

            let coeff = Integer::chinese_remainder(c1, c2, m.clone(), p.clone());
            res.append_monomial(coeff, exp);
        }

        res
    }
}

impl<E: Exponent> From<&MultivariatePolynomial<IntegerRing, E>>
    for MultivariatePolynomial<RationalField, E>
{
    fn from(val: &MultivariatePolynomial<IntegerRing, E>) -> Self {
        MultivariatePolynomial::from_parts(
            val.coefficients.iter().map(|x| x.into()).collect(),
            val.exponents.clone(),
            Q,
            val.variables().clone(),
        )
    }
}

/// View object for a term in a multivariate polynomial.
#[derive(Copy, Clone, Debug)]
pub struct MonomialView<'a, F: 'a + Ring, E: 'a + Exponent> {
    /// The coefficient of this monomial.
    pub coefficient: &'a F::Element,
    /// The exponents of this monomial, in the parent polynomial's variable order.
    pub exponents: &'a [E],
}

/// Iterator over terms in a multivariate polynomial.
pub struct MonomialViewIterator<'a, F: Ring, E: Exponent, O: MonomialOrder> {
    poly: &'a MultivariatePolynomial<F, E, O>,
    index: usize,
}

impl<'a, F: Ring, E: Exponent, O: MonomialOrder> Iterator for MonomialViewIterator<'a, F, E, O> {
    type Item = MonomialView<'a, F, E>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.index == self.poly.nterms() {
            None
        } else {
            let view = MonomialView {
                coefficient: &self.poly.coefficients[self.index],
                exponents: self.poly.exponents(self.index),
            };
            self.index += 1;
            Some(view)
        }
    }
}

impl<'a, F: Ring, E: Exponent, O: MonomialOrder> IntoIterator
    for &'a MultivariatePolynomial<F, E, O>
{
    type Item = MonomialView<'a, F, E>;
    type IntoIter = MonomialViewIterator<'a, F, E, O>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        Self::IntoIter {
            poly: self,
            index: 0,
        }
    }
}

// General implementation for F::Element blocked on https://github.com/rust-lang/rust/issues/20400
impl<E: Exponent, O: MonomialOrder> PartialEq<Integer>
    for MultivariatePolynomial<IntegerRing, E, O>
{
    #[inline]
    fn eq(&self, other: &Integer) -> bool {
        self.is_constant() && self.get_constant() == *other
    }
}

impl<R: Ring + FractionNormalization + EuclideanDomain, E: Exponent, O: MonomialOrder>
    PartialEq<Fraction<R>> for MultivariatePolynomial<FractionField<R>, E, O>
{
    #[inline]
    fn eq(&self, other: &Fraction<R>) -> bool {
        self.is_constant() && self.get_constant() == *other
    }
}

#[cfg(test)]
mod test {
    use std::{collections::BTreeMap, mem::size_of, sync::Arc};

    use rand::{SeedableRng, rngs::StdRng};

    #[cfg(feature = "integer-gmp")]
    use crate::domains::integer::MultiPrecisionInteger;
    use crate::{
        atom::AtomCore,
        domains::{
            Ring, SampleableRing,
            algebraic::AlgebraicExtension,
            finite_field::{FiniteFieldCore, PrimeIteratorU64, Zp, Zp64},
            integer::{Integer, IntegerRing, Z},
            rational::{Q, RationalField},
        },
        parse,
        poly::Exponent,
        symbol,
    };

    use super::{
        IntegerPolynomialCrtContext, LastVariableEvaluationContext, LastVariablePowerWorkspace,
        MultivariatePolynomial, PolynomialRing, PolynomialSamplingPolicy,
        TotalDegreeExponentCursor, cache_sized_chunked_dense_mul_is_preferred,
        chunked_dense_mul_is_preferred, mixed_radix_dense_mul_is_bounded,
        mixed_radix_dense_work_is_bounded, packed_row_merge_is_bounded,
        total_degree_kernel_precedes_mixed_radix, total_degree_rank_table,
    };

    #[test]
    fn packed_u16_exponents_round_trip_all_lengths() {
        let narrow = [0u16, 1, 127, 128, 254, 255, 42, 17];
        let wide = [0u16, 255, 256, u16::MAX];
        for len in 0..=narrow.len() {
            let mut output = [u16::MAX; 8];
            u16::unpack(u16::pack(&narrow[..len]), &mut output[..len]);
            assert_eq!(&output[..len], &narrow[..len]);
            assert!(output[len..].iter().all(|&e| e == u16::MAX));
        }
        for len in 0..=wide.len() {
            let mut output = [42u16; 4];
            u16::unpack_u16(u16::pack_u16(&wide[..len]), &mut output[..len]);
            assert_eq!(&output[..len], &wide[..len]);
            assert!(output[len..].iter().all(|&e| e == 42));
        }
    }

    #[test]
    fn pow_in_small_characteristic_matches_multiplication() {
        let field = AlgebraicExtension::galois_field(
            Zp::new(3),
            2,
            crate::poly::PolyVariable::Temporary(0),
        );
        let x = parse!("x").to_polynomial::<_, u8>(&field, None);
        let p = &x + &x.constant(field.generator());
        assert_eq!(p.pow(3), &(&p * &p) * &p);

        for (input, pow) in [("x+1", 3), ("x^2+x+1", 2), ("x+2", 4), ("2*x^2+1", 5)] {
            let p = parse!(input).to_polynomial::<_, u8>(&Zp::new(3), None);
            let mut expected = p.clone();
            for _ in 1..pow {
                expected = &expected * &p;
            }
            assert_eq!(p.pow(pow), expected, "({input})^{pow} mod 3");
        }
    }

    #[test]
    fn heap_pow_many_variable_square_matches_native_multiplication() {
        let variables = Arc::new((0..22).map(super::PolyVariable::Temporary).collect());
        let mut affine = MultivariatePolynomial::<_, u32>::new(&Q, None, variables);
        for axis in 0..22 {
            let mut exponents = vec![0; 22];
            exponents[axis] = 1;
            affine.append_monomial(crate::domains::rational::Rational::one(), &exponents);
        }
        let expected = &affine * &affine;
        assert_eq!(expected.nterms(), 253);
        assert_eq!(affine.pow(2), expected);
    }

    #[test]
    fn heap_pow_wide_nonuniform_exponents_matches_multiplication() {
        for exponents in [
            vec![7_u32, 0, 5, 1],
            vec![1, 0, 32767, 32768],
            vec![7, 0, 1 << 29],
            vec![65535; 12],
        ] {
            let variables = Arc::new(
                (0..exponents.len())
                    .map(super::PolyVariable::Temporary)
                    .collect(),
            );
            let mut polynomial = MultivariatePolynomial::<_, u32>::new(&Z, None, variables);
            polynomial.append_monomial(Integer::one(), &vec![0; exponents.len()]);
            polynomial.append_monomial(Integer::one(), &exponents);
            let expected = &polynomial * &polynomial;
            assert_eq!(expected.nterms(), 3);
            assert_eq!(polynomial.heap_pow(2), expected);
        }
    }

    #[test]
    fn constants_can_grow_and_shrink_variable_maps() {
        let variables = Arc::new(vec![crate::poly::PolyVariable::from(symbol!("x"))]);
        for (source, target) in [
            (None, variables.as_ref().clone()),
            (Some(variables), Vec::new()),
            (None, Vec::new()),
        ] {
            for expression in ["0", "7", "-7/3"] {
                let p = parse!(expression).to_polynomial::<_, u16>(&Q, source.clone());
                let result = p.rearrange_with_growth(&target).unwrap();
                assert_eq!(result.variables().as_ref(), &target);
                assert_eq!(result.get_constant(), p.get_constant());
            }
        }
        assert!(
            parse!("x+1")
                .to_polynomial::<_, u16>(&Q, None)
                .rearrange_with_growth(&[])
                .is_err()
        );
    }

    #[test]
    fn total_degree_exponent_cursor_matches_fresh_unranking() {
        for variable_count in 1..=8 {
            for total_degree in 0..=6 {
                let table = total_degree_rank_table(variable_count, total_degree).unwrap();
                let coefficient_count = table.choose(variable_count + total_degree, variable_count);
                let mut cursor = TotalDegreeExponentCursor::new(&table);
                for rank in 0..coefficient_count {
                    let actual = cursor.position(rank).unwrap().to_vec();
                    let mut fresh = TotalDegreeExponentCursor::new(&table);
                    assert_eq!(actual, fresh.position(rank).unwrap());
                }
                assert!(cursor.position(coefficient_count).is_none());
            }
        }

        let table = total_degree_rank_table(5, 6).unwrap();
        let coefficient_count = table.choose(11, 5);
        let ranks = [
            0,
            1,
            7,
            8,
            41,
            42,
            coefficient_count - 2,
            coefficient_count - 1,
        ];
        let mut cursor = TotalDegreeExponentCursor::new(&table);
        for rank in ranks {
            let actual = cursor.position(rank).unwrap().to_vec();
            let mut fresh = TotalDegreeExponentCursor::new(&table);
            assert_eq!(actual, fresh.position(rank).unwrap());
        }
        assert!(cursor.position(coefficient_count - 1).is_none());
    }

    #[test]
    fn replace_univariate_horner_matches_dense_evaluation() {
        let polynomial = parse!("2-3*x+5*x^4-7*x^9").to_polynomial::<_, u16>(&Z, None);
        let univariate = polynomial.to_univariate_from_univariate(0);

        for value in [-3, 0, 1, 5].map(Integer::from) {
            assert_eq!(
                polynomial.replace(0, &value),
                polynomial.constant(univariate.evaluate(&value))
            );
        }

        let cancellation = parse!("x-1").to_polynomial::<_, u16>(&Z, None);
        assert!(cancellation.replace(0, &Integer::from(1)).is_zero());
    }

    #[test]
    fn integer_polynomial_crt_context_matches_generic_crt() {
        let modulus = (Integer::from(1) << 200usize) + 123;
        let half_modulus: Integer = &modulus / 2;

        let mut accumulated = parse!("1+x+y").to_polynomial::<_, u16>(&Z, None);
        accumulated.coefficients = vec![
            half_modulus.clone() - 17,
            -half_modulus.clone() + 29,
            Integer::from(41),
        ];
        let image_integer =
            parse!("5+7*x+11*y").to_polynomial::<_, u16>(&Z, accumulated.variables().clone());

        let field32 = Zp::new(2_147_483_659);
        let image32 = image_integer.map_coeff(|value| field32.nth(value.clone()), field32.clone());
        let image32_integer = image32.map_coeff(|value| field32.to_symmetric_integer(value), Z);
        let expected32 = accumulated.chinese_remainder(
            &image32_integer,
            &modulus,
            &Integer::from(field32.get_prime()),
        );
        let mut actual32 = accumulated.clone();
        IntegerPolynomialCrtContext::new(&modulus, &field32)
            .unwrap()
            .merge_assign(&mut actual32, &image32);
        assert_eq!(actual32, expected32);

        let field64 = Zp64::new(18_346_744_073_709_552_031);
        let image64 = image_integer.map_coeff(|value| field64.nth(value.clone()), field64.clone());
        let image64_integer = image64.map_coeff(|value| field64.to_symmetric_integer(value), Z);
        let expected64 = accumulated.chinese_remainder(
            &image64_integer,
            &modulus,
            &Integer::from(field64.get_prime()),
        );
        let mut actual64 = accumulated;
        IntegerPolynomialCrtContext::new(&modulus, &field64)
            .unwrap()
            .merge_assign(&mut actual64, &image64);
        assert_eq!(actual64, expected64);

        let combined_modulus = &modulus * Integer::from(field64.get_prime());
        assert!(
            actual64
                .coefficients
                .iter()
                .all(|coefficient| { coefficient.abs() * Integer::from(2) <= combined_modulus })
        );
    }

    #[test]
    fn integer_polynomial_crt_context_large_batch_matches_generic_crt() {
        let modulus = (Integer::from(1) << 400usize) + 123;
        let template = parse!("x").to_polynomial::<_, u16>(&Z, None);
        let mut accumulated = template.zero();
        let mut image_integer = template.zero();
        for index in 0..64u16 {
            let coefficient = &modulus / Integer::from(index as i64 + 3);
            accumulated.append_monomial_back(
                if index % 2 == 0 {
                    coefficient
                } else {
                    -coefficient
                },
                &[index],
            );
            image_integer.append_monomial_back(Integer::from(index as i64 - 31), &[index]);
        }
        let field = Zp::new(2_147_483_659);
        let image = image_integer.map_coeff(|value| field.nth(value.clone()), field.clone());
        let expected = accumulated.chinese_remainder(
            &image_integer,
            &modulus,
            &Integer::from(field.get_prime()),
        );
        IntegerPolynomialCrtContext::new(&modulus, &field)
            .unwrap()
            .merge_assign(&mut accumulated, &image);
        assert_eq!(accumulated, expected);
    }

    #[test]
    fn integer_polynomial_crt_context_repeated_merges() {
        let mut target = parse!("1+x+y").to_polynomial::<_, u16>(&Z, None);
        target.coefficients = vec![
            Integer::from(7),
            (Integer::from(1) << 70usize) + 19,
            (Integer::from(1) << 200usize) + 23,
        ];

        let first_prime = 2_147_483_659u32;
        let first_field = Zp::new(first_prime);
        let first_image = target.map_coeff(
            |coefficient| first_field.nth(coefficient.clone()),
            first_field.clone(),
        );
        let mut actual = first_image.map_coeff(
            |coefficient| first_field.to_symmetric_integer(coefficient),
            Z,
        );
        let mut modulus = Integer::from(first_prime);

        for prime in PrimeIteratorU64::new(u64::from(first_prime)).take(8) {
            let prime = u32::try_from(prime).unwrap();
            let field = Zp::new(prime);
            let image =
                target.map_coeff(|coefficient| field.nth(coefficient.clone()), field.clone());
            let image_as_integer =
                image.map_coeff(|coefficient| field.to_symmetric_integer(coefficient), Z);
            let expected =
                actual.chinese_remainder(&image_as_integer, &modulus, &Integer::from(prime));

            IntegerPolynomialCrtContext::new(&modulus, &field)
                .unwrap()
                .merge_assign(&mut actual, &image);
            assert_eq!(actual, expected);

            modulus *= prime;
            assert!(
                actual
                    .coefficients
                    .iter()
                    .all(|coefficient| coefficient.abs() * Integer::from(2) <= modulus)
            );
        }

        assert_eq!(actual, target);
        assert!(
            IntegerPolynomialCrtContext::new(&Integer::from(first_prime), &first_field).is_none()
        );
    }

    #[test]
    fn integer_polynomial_crt_context_merges_different_supports() {
        let modulus = (Integer::from(1) << 130usize) + 51;
        let variables = parse!("1+x+y")
            .to_polynomial::<_, u16>(&Z, None)
            .variables()
            .clone();
        let accumulated = parse!("1+x").to_polynomial::<_, u16>(&Z, variables.clone());
        let image_integer = parse!("2+y").to_polynomial::<_, u16>(&Z, variables);
        let field = Zp::new(2_147_483_659);
        let image = image_integer.map_coeff(|value| field.nth(value.clone()), field.clone());
        let image_as_integer = image.map_coeff(|value| field.to_symmetric_integer(value), Z);
        let expected = accumulated.chinese_remainder(
            &image_as_integer,
            &modulus,
            &Integer::from(field.get_prime()),
        );

        let mut actual = accumulated.clone();
        IntegerPolynomialCrtContext::new(&modulus, &field)
            .unwrap()
            .merge_assign(&mut actual, &image);
        assert_eq!(actual, expected);

        let field64 = Zp64::new(18_346_744_073_709_552_031);
        let image64 = image_integer.map_coeff(|value| field64.nth(value.clone()), field64.clone());
        let image64_as_integer = image64.map_coeff(|value| field64.to_symmetric_integer(value), Z);
        let expected64 = accumulated.chinese_remainder(
            &image64_as_integer,
            &modulus,
            &Integer::from(field64.get_prime()),
        );
        let mut actual64 = accumulated;
        IntegerPolynomialCrtContext::new(&modulus, &field64)
            .unwrap()
            .merge_assign(&mut actual64, &image64);
        assert_eq!(actual64, expected64);
    }

    #[cfg(feature = "bincode")]
    use crate::domains::float::{F64, FloatField};

    fn assert_univariate_list_roundtrip<E: Exponent>(
        polynomial: &MultivariatePolynomial<IntegerRing, E>,
        variable: usize,
    ) -> Vec<E> {
        let coefficients = polynomial.to_univariate_polynomial_list(variable);
        let mut reconstructed = polynomial.zero();
        let mut degrees = Vec::with_capacity(coefficients.len());

        for (coefficient, degree) in coefficients {
            coefficient.check_consistency();
            assert!(
                coefficient
                    .exponents_iter()
                    .all(|exponents| exponents[variable] == E::zero())
            );
            assert!(degrees.last().is_none_or(|previous| previous < &degree));

            for term in &coefficient {
                let mut exponents = term.exponents.to_vec();
                exponents[variable] = degree;
                reconstructed.append_monomial(term.coefficient.clone(), &exponents);
            }
            degrees.push(degree);
        }

        reconstructed.check_consistency();
        assert_eq!(&reconstructed, polynomial);
        degrees
    }

    #[test]
    fn univariate_polynomial_list_roundtrips_each_variable() {
        let variables = Arc::new(vec![
            symbol!("a").into(),
            symbol!("b").into(),
            symbol!("c").into(),
        ]);
        let polynomial = parse!("5+2*a*c^4+3*a*b^2*c+a^3*b^2+7*a^3*b^5*c^2+11*b^5")
            .to_polynomial::<_, u8>(&Z, Some(variables));

        assert_eq!(
            assert_univariate_list_roundtrip(&polynomial, 0),
            vec![0u8, 1, 3]
        );
        assert_eq!(
            assert_univariate_list_roundtrip(&polynomial, 1),
            vec![0u8, 2, 5]
        );
        assert_eq!(
            assert_univariate_list_roundtrip(&polynomial, 2),
            vec![0u8, 1, 2, 4]
        );
    }

    #[test]
    fn univariate_polynomial_list_supports_signed_exponents() {
        let variables = Arc::new(vec![
            symbol!("x").into(),
            symbol!("y").into(),
            symbol!("z").into(),
        ]);
        let mut polynomial = MultivariatePolynomial::<_, i8>::new(&Z, Some(5), variables);
        for (coefficient, exponents) in [
            (2, [0, -2, 2]),
            (3, [1, -2, 0]),
            (5, [2, 0, 1]),
            (7, [0, 3, 4]),
            (11, [2, 3, 0]),
        ] {
            polynomial.append_monomial(coefficient.into(), &exponents);
        }
        polynomial.check_consistency();

        assert_eq!(
            assert_univariate_list_roundtrip(&polynomial, 1),
            vec![-2i8, 0, 3]
        );
    }

    #[test]
    fn samples_with_term_and_degree_policies() {
        let variables = Arc::new(vec![symbol!("x").into(), symbol!("y").into()]);
        let ring = PolynomialRing::<_, u8>::new(Z);
        let policy = PolynomialSamplingPolicy {
            variables: variables.clone(),
            degree_bounds: vec![0..=2, 1..=3],
            term_count: 5..=5,
            coefficient: 1.into()..=1.into(),
        };
        let mut rng = StdRng::seed_from_u64(1);

        let sample = ring.sample(&mut rng, &policy);

        assert_eq!(sample.variables(), &variables);
        assert!(sample.nterms() <= 5);
        assert!(
            sample
                .into_iter()
                .all(|term| { term.exponents[0] <= 2 && (1..=3).contains(&term.exponents[1]) })
        );
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn polynomial_header_layout() {
        assert_eq!(size_of::<MultivariatePolynomial<IntegerRing>>(), 56);
        assert_eq!(size_of::<MultivariatePolynomial<RationalField>>(), 56);
        assert_eq!(size_of::<MultivariatePolynomial<Zp>>(), 56);
        assert_eq!(size_of::<MultivariatePolynomial<Zp64>>(), 56);
        assert_eq!(
            size_of::<MultivariatePolynomial<AlgebraicExtension<RationalField>>>(),
            56
        );
    }

    #[test]
    fn polynomial_context_is_shared_and_copy_on_write() {
        let variables = Arc::new(vec![symbol!("x").into(), symbol!("y").into()]);
        let p = parse!("x+y").to_polynomial::<_, u8>(&Zp64::new(17), variables);
        let mut zero = p.zero();
        assert!(Arc::ptr_eq(&p.context, &zero.context));

        zero.rename_variable(&symbol!("x").into(), &symbol!("z").into());
        assert!(!Arc::ptr_eq(&p.context, &zero.context));
        assert_eq!(p.get_vars_ref(), &[symbol!("x"), symbol!("y")]);
        assert_eq!(zero.get_vars_ref(), &[symbol!("z"), symbol!("y")]);
        assert_eq!(p.ring(), zero.ring());
    }

    #[test]
    fn cached_shift_merges_interleaved_coefficient_streams() {
        let field = Zp::new(2_147_483_659);
        let polynomial = parse!("3+a^7*b^2+2*a^3*c^4-5*a*b^5*c+7*b^6*c^2+11*a^4*b*c^5-13*a^2*c^7")
            .to_polynomial::<_, u8>(&field, None);

        for variable in 0..3 {
            for value in [-1, 1, 7] {
                let shift = field.nth(value.into());
                let direct = polynomial.shift_var(variable, &shift);
                let cached = polynomial.shift_var_cached(variable, &shift);
                direct.check_consistency();
                cached.check_consistency();
                assert_eq!(cached, direct);
            }
        }
    }

    #[test]
    fn compact_preserves_polynomial_and_releases_spare_capacity() {
        let variables = Arc::new(vec![symbol!("x").into()]);
        let mut p = MultivariatePolynomial::<_, u8>::new(&Z, Some(128), variables);
        p.append_monomial(1.into(), &[1]);
        let expected = p.clone();
        let old_coefficient_capacity = p.coefficients.capacity();
        let old_exponent_capacity = p.exponents.capacity();

        p.compact();
        assert_eq!(p, expected);
        assert!(p.coefficients.capacity() <= old_coefficient_capacity);
        assert!(p.exponents.capacity() <= old_exponent_capacity);
    }

    #[test]
    #[cfg(feature = "bincode")]
    fn polynomial_bincode_roundtrip() {
        use bincode::{Decode, de::DecoderImpl, de::read::SliceReader};

        use crate::{poly::PolyVariable, state::StateMap};

        let variables = Arc::new(vec![PolyVariable::Temporary(7)]);
        let mut p =
            MultivariatePolynomial::<_, u8>::new(&FloatField::<F64>::new(), Some(2), variables);
        p.append_monomial(F64(3.), &[0]);
        p.append_monomial(F64(5.), &[2]);

        let encoded = bincode::encode_to_vec(&p, bincode::config::standard()).unwrap();
        let reader = SliceReader::new(&encoded);
        let mut decoder =
            DecoderImpl::new(reader, bincode::config::standard(), StateMap::default());
        let decoded = MultivariatePolynomial::<FloatField<F64>, u8>::decode(&mut decoder).unwrap();

        assert_eq!(decoded, p);
    }

    use super::PositiveRealRootCountError;

    #[test]
    fn count_positive_real_roots() {
        let two_positive = parse!("(x-1)*(x-2)*(x+3)").to_polynomial::<_, u16>(&Q, None);
        assert_eq!(two_positive.count_positive_real_roots(), Ok(2));

        let no_real_roots = parse!("x^2+1").to_polynomial::<_, u16>(&Q, None);
        assert_eq!(no_real_roots.count_positive_real_roots(), Ok(0));

        let zero_is_excluded = parse!("x*(x-1)").to_polynomial::<_, u16>(&Q, None);
        assert_eq!(zero_is_excluded.count_positive_real_roots(), Ok(1));

        let repeated_root = parse!("(x-1)^2*(x+1)").to_polynomial::<_, u16>(&Q, None);
        assert_eq!(repeated_root.count_positive_real_roots(), Ok(1));

        let multivariate = parse!("x+y").to_polynomial::<_, u16>(&Q, None);
        assert_eq!(
            multivariate.count_positive_real_roots(),
            Err(PositiveRealRootCountError::NotUnivariate { variables: 2 })
        );

        let zero = parse!("0").to_polynomial::<_, u16>(&Q, None);
        assert_eq!(
            zero.count_positive_real_roots(),
            Err(PositiveRealRootCountError::ZeroPolynomial)
        );
    }

    #[test]
    fn mul_packed() {
        let p1 = parse!("v1^2+v2^3*v3*+3*v1^4+4*v2*v3").to_polynomial::<_, u8>(&Z, None);
        let b = &p1 * &p1;
        let r = parse!(
            "16*v2^2*v3^2+8*v1^2*v2*v3+v1^4+24*v1^4*v2^4*v3^2+6*v1^6*v2^3*v3+9*v1^8*v2^6*v3^2"
        );
        assert_eq!(b.to_expression(), r)
    }

    fn diagonal_integer_polynomial(
        terms: &[(i64, u8)],
        variables: Arc<Vec<crate::poly::PolyVariable>>,
    ) -> MultivariatePolynomial<IntegerRing, u8> {
        let mut polynomial = MultivariatePolynomial::new(&Z, Some(terms.len()), variables);
        for (coefficient, degree) in terms {
            polynomial.append_monomial((*coefficient).into(), &[*degree; 8]);
        }
        polynomial
    }

    fn reference_integer_product<E: Exponent>(
        left: &MultivariatePolynomial<IntegerRing, E>,
        right: &MultivariatePolynomial<IntegerRing, E>,
    ) -> MultivariatePolynomial<IntegerRing, E> {
        let mut terms = BTreeMap::<Vec<E>, Integer>::new();
        for left_term in left {
            for right_term in right {
                let exponents = left_term
                    .exponents
                    .iter()
                    .zip(right_term.exponents)
                    .map(|(left, right)| *left + *right)
                    .collect::<Vec<_>>();
                let coefficient = left_term.coefficient * right_term.coefficient;
                terms
                    .entry(exponents)
                    .and_modify(|current| *current += &coefficient)
                    .or_insert(coefficient);
            }
        }

        let mut result = left.zero_with_capacity(terms.len());
        for (exponents, coefficient) in terms {
            if !coefficient.is_zero() {
                result.append_monomial(coefficient, &exponents);
            }
        }
        result
    }

    fn multiplication_degree_sums<F: Ring, E: Exponent>(
        left: &MultivariatePolynomial<F, E>,
        right: &MultivariatePolynomial<F, E>,
    ) -> Vec<i64> {
        (0..left.nvars())
            .map(|variable| {
                left.degree(variable).to_i32() as i64 + right.degree(variable).to_i32() as i64
            })
            .collect()
    }

    fn packed_row_merge_variables() -> Arc<Vec<crate::poly::PolyVariable>> {
        Arc::new(vec![
            symbol!("x1").into(),
            symbol!("x2").into(),
            symbol!("x3").into(),
            symbol!("x4").into(),
            symbol!("x5").into(),
            symbol!("x6").into(),
            symbol!("x7").into(),
            symbol!("x8").into(),
        ])
    }

    #[test]
    fn packed_row_merge_combines_and_cancels_equal_monomials() {
        let variables = packed_row_merge_variables();
        let left = diagonal_integer_polynomial(&[(1, 0), (1, 100)], variables.clone());
        let right = diagonal_integer_polynomial(&[(1, 0), (-1, 100)], variables);
        let expected = reference_integer_product(&left, &right);

        let direct = left.try_packed_u8_row_merge_mul(&right).unwrap();
        let dispatched = &left * &right;
        direct.check_consistency();
        dispatched.check_consistency();
        assert_eq!(direct, expected);
        assert_eq!(dispatched, expected);
        assert_eq!(direct.nterms(), 2);
    }

    #[test]
    fn packed_row_merge_uses_the_smaller_asymmetric_support_for_rows() {
        let variables = packed_row_merge_variables();
        let left = diagonal_integer_polynomial(
            &[(2, 0), (-3, 7), (5, 29), (11, 61), (-13, 100)],
            variables.clone(),
        );
        let right = diagonal_integer_polynomial(&[(17, 0), (19, 13), (-23, 55)], variables);
        let expected = reference_integer_product(&left, &right);

        assert_eq!(left.try_packed_u8_row_merge_mul(&right).unwrap(), expected);
        assert_eq!(right.try_packed_u8_row_merge_mul(&left).unwrap(), expected);
        assert_eq!(&left * &right, expected);
        assert_eq!(&right * &left, expected);
    }

    #[test]
    fn packed_row_merge_accepts_the_u8_exponent_boundary() {
        let variables = packed_row_merge_variables();
        let left = diagonal_integer_polynomial(&[(2, 0), (3, 200)], variables.clone());
        let right = diagonal_integer_polynomial(&[(5, 0), (7, 55)], variables);
        let expected = reference_integer_product(&left, &right);

        let actual = &left * &right;
        assert_eq!(actual, expected);
        assert_eq!(actual.nterms(), 4);
        assert!(
            actual
                .last_exponents()
                .iter()
                .all(|exponent| *exponent == 255)
        );
    }

    #[test]
    fn packed_row_merge_matches_irregular_u16_polynomials() {
        let variables = packed_row_merge_variables();
        let left = parse!("2*x1^130*x3^7+3*x2^125*x8^4-5*x4^80*x6^55+7*x5^64*x7^70")
            .to_polynomial::<_, u16>(&Z, Some(variables.clone()));
        let right = parse!("11*x1^100*x2^20-13*x3^120*x4^5+17*x5^90*x8^40-19*x6^110*x7^10+23")
            .to_polynomial::<_, u16>(&Z, Some(variables));

        assert!(packed_row_merge_is_bounded(left.nterms(), right.nterms()));
        assert_eq!(&left * &right, reference_integer_product(&left, &right));
    }

    #[test]
    fn packed_row_merge_matches_a_collision_heavy_dense_box() {
        let variables = packed_row_merge_variables();
        let left = parse!("(1+x1+x2)^5")
            .expand()
            .to_polynomial::<_, u8>(&Z, Some(variables.clone()));
        let right = parse!("(1-x1+2*x2)^5")
            .expand()
            .to_polynomial::<_, u8>(&Z, Some(variables));

        assert_eq!(
            left.try_packed_u8_row_merge_mul(&right).unwrap(),
            reference_integer_product(&left, &right)
        );
    }

    #[test]
    fn packed_row_merge_guard_preserves_the_existing_large_product_path() {
        assert!(packed_row_merge_is_bounded(9, 1287));
        assert!(packed_row_merge_is_bounded(16, 1024));
        assert!(!packed_row_merge_is_bounded(16, 1025));
        assert!(!packed_row_merge_is_bounded(17, 241));
        assert!(packed_row_merge_is_bounded(64, 64));
        assert!(!packed_row_merge_is_bounded(64, 65));

        let variables = packed_row_merge_variables();
        let left_terms = (0..65)
            .map(|degree| (i64::from(degree % 7) + 1, degree as u8))
            .collect::<Vec<_>>();
        let right_terms = (0..65)
            .map(|degree| (-(i64::from(degree % 11) + 1), degree as u8))
            .collect::<Vec<_>>();
        let left = diagonal_integer_polynomial(&left_terms, variables.clone());
        let right = diagonal_integer_polynomial(&right_terms, variables);
        let expected = reference_integer_product(&left, &right);

        assert!(left.try_packed_u8_row_merge_mul(&right).is_none());
        let actual = &left * &right;
        actual.check_consistency();
        assert_eq!(actual, expected);
    }

    #[test]
    fn packed_row_merge_handles_a_large_product_with_few_rows() {
        let variables = packed_row_merge_variables();
        let dense = parse!("(1+x1+x2+x3+x4+x5+x6+x7+x8)^5")
            .expand()
            .to_polynomial::<_, u8>(&Z, Some(variables.clone()));
        let sparse = parse!("1+x1^5+2*x2^5+3*x3^5+5*x4^5+7*x5^5+11*x6^5+13*x7^5+17*x8^5")
            .to_polynomial::<_, u8>(&Z, Some(variables));
        assert_eq!(dense.nterms(), 1287);
        assert_eq!(sparse.nterms(), 9);
        assert!(packed_row_merge_is_bounded(dense.nterms(), sparse.nterms()));
        assert!(!dense.total_degree_dense_mul_is_bounded(&sparse));
        assert!(!mixed_radix_dense_mul_is_bounded(
            11usize.pow(8),
            dense.nterms(),
            sparse.nterms()
        ));

        let expected = reference_integer_product(&dense, &sparse);
        assert_eq!(
            dense.try_packed_u8_row_merge_mul(&sparse).unwrap(),
            expected
        );
        assert_eq!(
            sparse.try_packed_u8_row_merge_mul(&dense).unwrap(),
            expected
        );
        assert_eq!(&dense * &sparse, expected);
        assert_eq!(&sparse * &dense, expected);
    }

    #[test]
    fn packed_u16_wide_row_merge_matches_the_high_gap_eight_variable_product() {
        let variables = packed_row_merge_variables();
        let dense = parse!("(1+3*x1+5*x2+7*x3+9*x4+11*x5+13*x6+15*x7+17*x8)^4-1")
            .expand()
            .to_polynomial::<_, u16>(&Z, Some(variables.clone()));
        let sparse =
            parse!("1+x1^256+2*x2^256+3*x3^256+5*x4^256+7*x5^256+11*x6^256+13*x7^256+17*x8^256")
                .to_polynomial::<_, u16>(&Z, Some(variables));
        assert_eq!(dense.nterms(), 494);
        assert_eq!(sparse.nterms(), 9);
        let degree_sum = multiplication_degree_sums(&dense, &sparse);
        assert_eq!(degree_sum, vec![260; 8]);

        let expected = reference_integer_product(&dense, &sparse);
        assert_eq!(expected.nterms(), 4446);
        assert_eq!(
            dense
                .try_packed_u16_wide_row_merge_mul(&sparse, &degree_sum)
                .unwrap(),
            expected
        );
        assert_eq!(
            sparse
                .try_packed_u16_wide_row_merge_mul(&dense, &degree_sum)
                .unwrap(),
            expected
        );
        assert_eq!(&dense * &sparse, expected);
        assert_eq!(&sparse * &dense, expected);
    }

    #[test]
    fn packed_u16_wide_row_merge_handles_boundaries_and_cancellation() {
        let variables = Arc::new(
            packed_row_merge_variables()
                .iter()
                .take(5)
                .cloned()
                .collect::<Vec<_>>(),
        );
        let left = parse!("1+2*x1^40000*x4^123*x5^40001")
            .to_polynomial::<_, u16>(&Z, Some(variables.clone()));
        let right = parse!("1+3*x1^25535*x4^65412*x5^25534")
            .to_polynomial::<_, u16>(&Z, Some(variables.clone()));
        let degree_sum = multiplication_degree_sums(&left, &right);
        assert_eq!(degree_sum, vec![65535, 0, 0, 65535, 65535]);
        let expected = reference_integer_product(&left, &right);
        assert_eq!(
            left.try_packed_u16_wide_row_merge_mul(&right, &degree_sum)
                .unwrap(),
            expected
        );
        assert_eq!(&left * &right, expected);

        let over_bound_left =
            parse!("1+x1^40000").to_polynomial::<_, u32>(&Z, Some(variables.clone()));
        let over_bound_right =
            parse!("1+x1^25536").to_polynomial::<_, u32>(&Z, Some(variables.clone()));
        let over_bound_degree_sum = multiplication_degree_sums(&over_bound_left, &over_bound_right);
        assert_eq!(over_bound_degree_sum[0], 65536);
        assert!(
            over_bound_left
                .try_packed_u16_wide_row_merge_mul(&over_bound_right, &over_bound_degree_sum)
                .is_none()
        );
        assert_eq!(
            &over_bound_left * &over_bound_right,
            reference_integer_product(&over_bound_left, &over_bound_right)
        );

        let u8_left = parse!("1+x1^128").to_polynomial::<_, u8>(&Z, Some(variables.clone()));
        let u8_right = parse!("1+x1^128").to_polynomial::<_, u8>(&Z, Some(variables.clone()));
        let u8_degree_sum = multiplication_degree_sums(&u8_left, &u8_right);
        assert_eq!(u8_degree_sum[0], 256);
        assert!(
            u8_left
                .try_packed_u16_wide_row_merge_mul(&u8_right, &u8_degree_sum)
                .is_none()
        );

        let i16_left = parse!("1+x1^20000").to_polynomial::<_, i16>(&Z, Some(variables.clone()));
        let i16_right = parse!("1+x1^12768").to_polynomial::<_, i16>(&Z, Some(variables));
        let i16_degree_sum = multiplication_degree_sums(&i16_left, &i16_right);
        assert_eq!(i16_degree_sum[0], 32768);
        assert!(
            i16_left
                .try_packed_u16_wide_row_merge_mul(&i16_right, &i16_degree_sum)
                .is_none()
        );

        let variables = packed_row_merge_variables();
        let low_half_left = parse!("1+2*x5^40000*x6^40000*x7^40000*x8^40000")
            .to_polynomial::<_, u16>(&Z, Some(variables.clone()));
        let low_half_right = parse!("1+3*x5^25535*x6^25535*x7^25535*x8^25535")
            .to_polynomial::<_, u16>(&Z, Some(variables.clone()));
        let low_half_degree_sum = multiplication_degree_sums(&low_half_left, &low_half_right);
        assert_eq!(
            low_half_degree_sum,
            vec![0, 0, 0, 0, 65535, 65535, 65535, 65535]
        );
        let low_half_expected = reference_integer_product(&low_half_left, &low_half_right);
        assert_eq!(
            low_half_left
                .try_packed_u16_wide_row_merge_mul(&low_half_right, &low_half_degree_sum)
                .unwrap(),
            low_half_expected
        );
        assert_eq!(&low_half_left * &low_half_right, low_half_expected);

        let cancel_left = parse!("1+x1^300*x2^300*x3^300*x4^300*x5^300*x6^300*x7^300*x8^300")
            .to_polynomial::<_, u16>(&Z, Some(variables.clone()));
        let cancel_right = parse!("1-x1^300*x2^300*x3^300*x4^300*x5^300*x6^300*x7^300*x8^300")
            .to_polynomial::<_, u16>(&Z, Some(variables));
        let cancel_degree_sum = multiplication_degree_sums(&cancel_left, &cancel_right);
        let cancel_expected = reference_integer_product(&cancel_left, &cancel_right);
        let cancel_actual = cancel_left
            .try_packed_u16_wide_row_merge_mul(&cancel_right, &cancel_degree_sum)
            .unwrap();
        assert_eq!(cancel_actual, cancel_expected);
        assert_eq!(cancel_actual.nterms(), 2);

        let field = Zp::new(17);
        let finite_left =
            cancel_left.map_coeff(|coefficient| field.nth(coefficient.clone()), field.clone());
        let finite_right =
            cancel_right.map_coeff(|coefficient| field.nth(coefficient.clone()), field.clone());
        let finite_expected =
            cancel_expected.map_coeff(|coefficient| field.nth(coefficient.clone()), field.clone());
        assert_eq!(
            finite_left
                .try_packed_u16_wide_row_merge_mul(&finite_right, &cancel_degree_sum)
                .unwrap(),
            finite_expected
        );
        assert_eq!(&finite_left * &finite_right, finite_expected);
    }

    #[test]
    fn heap_result_preallocation_is_bounded() {
        let left = parse!("1+x^3").to_polynomial::<_, u16>(&Z, None);
        let right = parse!("1-x^5").to_polynomial::<_, u16>(&Z, left.variables().clone());
        assert_eq!(left.heap_mul_result_capacity(&right), 4);

        let mut large = left.zero_with_capacity(512);
        for degree in 0..512 {
            large.append_monomial(1.into(), &[degree]);
        }
        assert_eq!(large.heap_mul_result_capacity(&large), large.nterms());
    }

    #[test]
    fn mixed_radix_dense_dispatch_rejects_polybench_sparse_boxes() {
        assert!(!mixed_radix_dense_work_is_bounded(5_025_500, 47, 48));
        assert!(!mixed_radix_dense_work_is_bounded(4_809_024, 48, 48));
    }

    #[test]
    fn mixed_radix_dense_dispatch_preserves_dense_products() {
        // The existing three-variable dense-small benchmark has 24 slots per variable and
        // 455-by-364 input terms.
        assert!(mixed_radix_dense_work_is_bounded(24usize.pow(3), 455, 364));
    }

    #[test]
    fn chunked_dense_dispatch_selects_only_bounded_dominant_chunks() {
        assert!(chunked_dense_mul_is_preferred(
            5, 759_375, 627_264, 11_628, 50_625,
        ));
        assert!(!chunked_dense_mul_is_preferred(
            4, 759_375, 627_264, 11_628, 50_625,
        ));
        assert!(!chunked_dense_mul_is_preferred(
            5, 11_881_376, 53_004_029, 142_506, 456_976,
        ));
        assert!(chunked_dense_mul_is_preferred(
            5, 262_144, 262_143, 4_096, 32_768,
        ));
        assert!(!chunked_dense_mul_is_preferred(
            5, 262_144, 262_143, 4_097, 32_768,
        ));

        assert!(cache_sized_chunked_dense_mul_is_preferred(
            3, 1_728, 4_648, 144,
        ));
        assert!(!cache_sized_chunked_dense_mul_is_preferred(
            2, 1_728, 4_648, 144,
        ));
        assert!(!cache_sized_chunked_dense_mul_is_preferred(
            3, 1_728, 3_455, 144,
        ));
        assert!(!cache_sized_chunked_dense_mul_is_preferred(
            3, 1_728, 4_648, 288,
        ));
        assert!(cache_sized_chunked_dense_mul_is_preferred(
            8, 6_561, 20_000, 243,
        ));
        assert!(!cache_sized_chunked_dense_mul_is_preferred(
            3, 1_024, 2_048, 4,
        ));
    }

    #[test]
    fn cache_sized_chunked_dense_multiplication_matches_heap_product() {
        let left = parse!("(1+3*x+5*y+7*z)^6-1").to_polynomial::<_, u8>(&Z, None);
        let right =
            parse!("(1-3*x+5*y-7*z)^5+1").to_polynomial::<_, u8>(&Z, left.variables().clone());
        assert_eq!(left.nterms(), 83);
        assert_eq!(right.nterms(), 56);

        let expected = left.heap_mul(&right);
        let actual = &left * &right;
        assert_eq!(actual, expected);
        assert_eq!(actual.nterms(), 360);
    }

    #[test]
    fn preferred_total_degree_kernel_requires_a_smaller_workspace() {
        assert!(total_degree_kernel_precedes_mixed_radix(
            9usize.pow(5),
            1_287,
            8,
        ));
        assert!(!total_degree_kernel_precedes_mixed_radix(
            13usize.pow(2),
            91,
            8,
        ));
        assert!(!total_degree_kernel_precedes_mixed_radix(
            usize::MAX,
            usize::MAX,
            8,
        ));
    }

    #[test]
    fn mul_full() {
        let p1 = parse!("v1^2+v2^3*v3*+3*v1^4+4*v2*v3+v4+v5+v6*v1*v2+v7*v5+v8+v9*v8")
            .to_polynomial::<_, u8>(&Z, None);
        let b = &p1 * &p1;

        let r = parse!(
            "16*v2^2*v3^2+8*v1*v2^2*v3*v6+8*v1^2*v2*v3+v1^2*v2^2*v6^2+2*v1^3*v2*v6+v1^4+24*v1^4*v2^4*v3^2+6*v1^5*v2^4*v3*v6+6*v1^6*v2^3*v3+9*v1^8*v2^6*v3^2+8*v8*v2*v3+8*v8*v2*v3*v9+2*v8*v1*v2*v6+2*v8*v1*v2*v9*v6+2*v8*v1^2+2*v8*v1^2*v9+6*v8*v1^4*v2^3*v3+6*v8*v1^4*v2^3*v3*v9+v8^2+2*v8^2*v9+v8^2*v9^2+8*v5*v2*v3+8*v5*v2*v3*v7+2*v5*v1*v2*v6+2*v5*v1*v2*v7*v6+2*v5*v1^2+2*v5*v1^2*v7+6*v5*v1^4*v2^3*v3+6*v5*v1^4*v2^3*v3*v7+2*v5*v8+2*v5*v8*v9+2*v5*v8*v7+2*v5*v8*v7*v9+v5^2+2*v5^2*v7+v5^2*v7^2+8*v4*v2*v3+2*v4*v1*v2*v6+2*v4*v1^2+6*v4*v1^4*v2^3*v3+2*v4*v8+2*v4*v8*v9+2*v4*v5+2*v4*v5*v7+v4^2"
        );
        assert_eq!(b.to_expression(), r)
    }

    #[test]
    fn total_degree_dense_multiplication() {
        fn assert_product(
            left: &MultivariatePolynomial<IntegerRing, u8>,
            right: &MultivariatePolynomial<IntegerRing, u8>,
        ) {
            let actual = left.try_total_degree_dense_mul(right).unwrap();

            let mut expected_terms = BTreeMap::<Vec<u8>, Integer>::new();
            for left_term in left {
                for right_term in right {
                    let exponents = left_term
                        .exponents
                        .iter()
                        .zip(right_term.exponents)
                        .map(|(left, right)| left + right)
                        .collect::<Vec<_>>();
                    let product = left_term.coefficient * right_term.coefficient;
                    expected_terms
                        .entry(exponents)
                        .and_modify(|coefficient| *coefficient += &product)
                        .or_insert(product);
                }
            }
            let mut expected = left.zero_with_capacity(expected_terms.len());
            for (exponents, coefficient) in expected_terms {
                if !coefficient.is_zero() {
                    expected.append_monomial(coefficient, &exponents);
                }
            }

            assert_eq!(actual, expected);
        }

        let left = parse!(
            "(1+123456789012345678901*a-123456789012345678927*b+123456789012345678951*c-123456789012345678977*d)^8-1"
        )
        .to_polynomial::<_, u8>(&Z, None);
        let right = parse!(
            "(1-123456789012345678903*a+123456789012345678929*b+123456789012345678953*c-123456789012345678979*d)^8+1"
        )
        .to_polynomial::<_, u8>(&Z, left.variables().clone());
        assert_product(&left, &right);

        let left = parse!("(1+a-b+c-d+e-f+g-h)^5-1").to_polynomial::<_, u8>(&Z, None);
        let right =
            parse!("(1-a+b+c-d-e+f+g-h)^5+1").to_polynomial::<_, u8>(&Z, left.variables().clone());
        assert_product(&left, &right);

        let left = parse!("1000000000*(1+a+b+c+d+e)^8").to_polynomial::<_, u8>(&Z, None);
        let right = parse!("1000000000*(1-a+2*b-c+2*d-e)^8")
            .to_polynomial::<_, u8>(&Z, left.variables().clone());
        let actual = left.try_total_degree_dense_mul(&right).unwrap();
        let expected = reference_integer_product(&left, &right);
        assert_eq!(actual, expected);
        assert!(
            actual
                .coefficients
                .iter()
                .any(|coefficient| matches!(coefficient, Integer::Double(_)))
        );

        let left = parse!("(1+3*a+5*b+7*c+9*d+11*e)^7-1").to_polynomial::<_, u8>(&Z, None);
        let right = parse!("(1+3*a+5*b+7*c+9*d-11*e)^7+3")
            .to_polynomial::<_, u8>(&Z, left.variables().clone());
        assert!(
            left.try_preferred_total_degree_mul_before_mixed_radix(&right)
                .is_none()
        );
        let chunked = &left * &right;
        let compact = left.try_total_degree_dense_mul(&right).unwrap();
        assert_eq!(chunked, compact);
        assert_eq!(chunked.nterms(), 6_967);
    }

    #[cfg(feature = "integer-gmp")]
    #[test]
    fn total_degree_limb_multiplication_precedes_sparse_mixed_radix_workspace() {
        let left = parse!(
            "(1+100000000000000000000000000000000000000*a+100000000000000000000000000000000000003*b+100000000000000000000000000000000000007*c+100000000000000000000000000000000000009*d+100000000000000000000000000000000000021*e)^4-1"
        )
        .to_polynomial::<_, u8>(&Z, None);
        let right = parse!(
            "(1-100000000000000000000000000000000000033*a+100000000000000000000000000000000000037*b-100000000000000000000000000000000000039*c+100000000000000000000000000000000000051*d-100000000000000000000000000000000000063*e)^4+1"
        )
        .to_polynomial::<_, u8>(&Z, left.variables().clone());

        assert!(
            left.total_degree_dense_mul_shape_with_density(&right, 32)
                .is_none()
        );
        assert!(
            left.total_degree_dense_mul_shape_with_density(&right, 8)
                .is_some()
        );
        assert!(
            left.try_preferred_total_degree_mul_before_mixed_radix(&right)
                .is_some()
        );
        let compact = left
            .try_total_degree_dense_mul_with_density(&right, 8, true)
            .unwrap();
        let expected = reference_integer_product(&left, &right);
        assert_eq!(compact, expected);
        assert_eq!(&left * &right, expected);
    }

    #[cfg(feature = "integer-gmp")]
    #[test]
    fn preferred_total_degree_density_handles_an_asymmetric_simplex_product() {
        let variables = packed_row_merge_variables();
        let cofactor = parse!("(1+2*x1+3*x2+5*x3+7*x4+11*x5+13*x6+17*x7+19*x8)^2")
            .to_polynomial::<_, u8>(&Z, Some(variables.clone()));
        let common = parse!("(1-x1+2*x2-3*x3+5*x4-7*x5+11*x6-13*x7+17*x8)^3")
            .to_polynomial::<_, u8>(&Z, Some(variables));
        assert_eq!(cofactor.nterms(), 45);
        assert_eq!(common.nterms(), 165);
        assert!(
            cofactor
                .total_degree_dense_mul_shape_with_density(&common, 8)
                .is_none()
        );
        assert!(
            cofactor
                .total_degree_dense_mul_shape_with_density(&common, 5)
                .is_some()
        );
        assert!(!mixed_radix_dense_mul_is_bounded(
            6usize.pow(8),
            cofactor.nterms(),
            common.nterms()
        ));
        assert!(cofactor.mul_dense(&common).is_none());
        assert!(
            cofactor
                .try_preferred_total_degree_mul_before_mixed_radix(&common)
                .is_some()
        );

        let expected = reference_integer_product(&cofactor, &common);
        let compact = cofactor
            .try_total_degree_dense_mul_with_density(&common, 5, true)
            .unwrap();
        compact.check_consistency();
        assert_eq!(compact, expected);
        assert_eq!(&cofactor * &common, expected);
        assert_eq!(&common * &cofactor, expected);
    }

    #[cfg(feature = "integer-gmp")]
    #[test]
    fn higher_workspace_ratio_preserves_balanced_mixed_radix_products() {
        let variables = Arc::new(
            packed_row_merge_variables()
                .iter()
                .take(4)
                .cloned()
                .collect::<Vec<_>>(),
        );
        let left = parse!("(1+x1+x2+x3+x4)^3").to_polynomial::<_, u8>(&Z, Some(variables.clone()));
        let right = parse!("(1+2*x1-3*x2+5*x3-7*x4)^3").to_polynomial::<_, u8>(&Z, Some(variables));
        assert_eq!(left.nterms(), 35);
        assert_eq!(right.nterms(), 35);
        assert!(
            left.total_degree_dense_mul_shape_with_density(&right, 8)
                .is_none()
        );
        assert!(
            left.total_degree_dense_mul_shape_with_density(&right, 5)
                .is_some()
        );
        assert!(mixed_radix_dense_mul_is_bounded(
            7usize.pow(4),
            left.nterms(),
            right.nterms()
        ));
        assert!(
            left.try_preferred_total_degree_mul_before_mixed_radix(&right)
                .is_none()
        );

        let expected = reference_integer_product(&left, &right);
        assert_eq!(left.mul_dense(&right).unwrap(), expected);
        assert_eq!(&left * &right, expected);
    }

    #[cfg(feature = "integer-gmp")]
    #[test]
    fn limb_total_degree_kernel_uses_a_smaller_workspace_ratio() {
        let variables = Arc::new(
            packed_row_merge_variables()
                .iter()
                .take(4)
                .cloned()
                .collect::<Vec<_>>(),
        );
        let established_left =
            parse!("(1+x1+x2+x3+x4)^4").to_polynomial::<_, u8>(&Z, Some(variables.clone()));
        let established_right =
            parse!("(1+2*x1-3*x2+5*x3-7*x4)^4").to_polynomial::<_, u8>(&Z, Some(variables.clone()));
        assert!(
            established_left
                .try_preferred_total_degree_mul_before_mixed_radix(&established_right)
                .is_some()
        );

        let small_left =
            parse!("(1+x1+x2+x3+x4)^3").to_polynomial::<_, u8>(&Z, Some(variables.clone()));
        let small_right =
            parse!("(1+2*x1-3*x2+5*x3-7*x4)^3").to_polynomial::<_, u8>(&Z, Some(variables.clone()));
        assert_eq!(small_left.nterms(), 35);
        assert_eq!(small_right.nterms(), 35);
        assert!(
            small_left
                .try_preferred_total_degree_mul_before_mixed_radix(&small_right)
                .is_none()
        );

        let left = parse!("10000000000000000000000000000000000000000*(1+x1+x2+x3+x4)^3")
            .to_polynomial::<_, u8>(&Z, Some(variables.clone()));
        let right = parse!("10000000000000000000000000000000000000003*(1+2*x1-3*x2+5*x3-7*x4)^3")
            .to_polynomial::<_, u8>(&Z, Some(variables));
        assert!(
            left.coefficients
                .iter()
                .chain(&right.coefficients)
                .all(|coefficient| matches!(coefficient, Integer::Large(_)))
        );
        assert!(mixed_radix_dense_mul_is_bounded(
            7usize.pow(4),
            left.nterms(),
            right.nterms()
        ));
        assert!(
            left.try_preferred_total_degree_mul_before_mixed_radix(&right)
                .is_some()
        );

        let expected = reference_integer_product(&left, &right);
        assert_eq!(&left * &right, expected);
    }

    #[cfg(feature = "integer-gmp")]
    #[test]
    fn total_degree_limb_kernel_multiplies_wide_coefficients() {
        let variables = Arc::new(
            packed_row_merge_variables()
                .iter()
                .take(4)
                .cloned()
                .collect::<Vec<_>>(),
        );
        let left_scale = Integer::from(MultiPrecisionInteger::from(1u32) << 4096u32);
        let right_scale = Integer::from(
            (MultiPrecisionInteger::from(1u32) << 4095u32) + MultiPrecisionInteger::from(37u32),
        );
        let left = parse!("(1+x1+x2+x3+x4)^4")
            .to_polynomial::<_, u8>(&Z, Some(variables.clone()))
            .mul_coeff(left_scale);
        let right = parse!("(1+2*x1-3*x2+5*x3-7*x4)^4")
            .to_polynomial::<_, u8>(&Z, Some(variables))
            .mul_coeff(right_scale);

        assert!(
            left.try_preferred_total_degree_mul_before_mixed_radix(&right)
                .is_some()
        );
        let expected = reference_integer_product(&left, &right);
        assert_eq!(&left * &right, expected);
    }

    #[test]
    fn finite_field_dense_large_product_matches_integer_image() {
        let left_integer = parse!("(1+x+y+z)^24").to_polynomial::<_, u16>(&Z, None);
        let right_integer = parse!("(1+2*x-y+3*z)^23")
            .to_polynomial::<_, u16>(&Z, left_integer.variables().clone());
        let field = Zp::new(17);
        let left =
            left_integer.map_coeff(|coefficient| field.nth(coefficient.clone()), field.clone());
        let right =
            right_integer.map_coeff(|coefficient| field.nth(coefficient.clone()), field.clone());
        let left_direct = parse!("1+x+y+z")
            .to_polynomial::<_, u16>(&field, left.variables().clone())
            .pow(24);
        let right_direct = parse!("1+2*x-y+3*z")
            .to_polynomial::<_, u16>(&field, left.variables().clone())
            .pow(23);
        let expected = (&left_integer * &right_integer)
            .map_coeff(|coefficient| field.nth(coefficient.clone()), field.clone());
        let actual = &left * &right;

        assert_eq!(left_direct, left);
        assert_eq!(right_direct, right);
        assert_eq!(
            [left.nterms(), right.nterms(), actual.nterms()],
            [480, 336, 4_752]
        );
        assert_eq!(actual, expected);
    }

    #[test]
    fn div_packed() {
        let p1 = parse!("(v1+v2*5+v3*v2+v1*v2*v3)(v1+v2+v3)").to_polynomial::<_, u8>(&Z, None);

        let p2 = parse!("v1+v2+v3+1").to_polynomial::<_, u8>(&Z, p1.variables().clone());

        let (q, r) = p1.quot_rem(&p2, false);
        assert_eq!(q.to_expression(), parse!("-1+5*v2+v1+v1*v2*v3"));
        assert_eq!(r.to_expression(), parse!("1+v3-4*v2+v2*v3^2+v2^2*v3"));
    }

    #[test]
    fn division_preserves_unused_coordinates_above_byte_packing_limit() {
        use crate::poly::PolyVariable;
        let variables: Arc<Vec<PolyVariable>> = Arc::new(
            [
                "pad0", "x", "pad2", "pad3", "y", "pad5", "pad6", "z", "pad8",
            ]
            .iter()
            .map(|name| PolyVariable::Symbol(symbol!(*name)))
            .collect(),
        );
        for degree in [128, 255, 32766] {
            let divisor = parse!(&format!("3*x^{degree}+2*y+z+1"))
                .to_polynomial::<_, u32>(&Z, Some(variables.clone()));
            let quotient =
                parse!("2*x+y^2-z+3").to_polynomial::<_, u32>(&Z, Some(variables.clone()));
            let product = &divisor * &quotient;
            let remainder = parse!("y-z+1").to_polynomial::<_, u32>(&Z, Some(variables.clone()));
            assert_eq!(product.try_div(&divisor), Some(quotient.clone()));
            assert_eq!(
                product.clone().try_div_owned(&divisor),
                Some(quotient.clone())
            );
            let inexact = &product + &remainder;
            assert!(inexact.try_div(&divisor).is_none());
            let (q, r) = inexact.quot_rem(&divisor, false);
            assert_eq!(q, quotient);
            assert_eq!(r, remainder);
            assert_eq!(q.variables(), &variables);
            assert_eq!(r.variables(), &variables);
        }
    }

    #[test]
    fn checked_dense_division_rejects_mixed_radix_carries() {
        let dividend = parse!("x*y+x").to_polynomial::<_, u32>(&Z, None);
        let divisor = parse!("x+y").to_polynomial::<_, u32>(&Z, dividend.variables().clone());
        let (bases, total) = dividend.dense_division_layout().unwrap();
        // With y's radix equal to two, a univariate encoding would accept y:
        // x*y+y^2 aliases x*y+x. It is not a multivariate quotient.
        let (_, remainder) = dividend
            .clone()
            .dense_division(&divisor, &bases, total, false);
        assert!(!remainder.is_zero());

        for (divisor_degree, quotient_degree) in [(1, 11), (2, 10), (3, 9), (5, 6), (24, 10)] {
            let divisor =
                parse!(&format!("(1+x+y)^{divisor_degree}")).to_polynomial::<_, u32>(&Z, None);
            let quotient = parse!(&format!("(1+2*x-y)^{quotient_degree}*(2^70+3)"))
                .to_polynomial::<_, u32>(&Z, divisor.variables().clone());
            let product = &divisor * &quotient;
            assert_eq!(product.try_div_gcd_candidate(&divisor), Some(quotient));
            assert!(
                (&product + &product.one())
                    .try_div_gcd_candidate(&divisor)
                    .is_none()
            );
        }

        for expression in ["x+y", "1+x"] {
            let divisor = parse!(expression).to_polynomial::<_, u32>(&Z, None);
            let quotient = parse!("(1+2*x-y)^12*(2^70+3)")
                .to_polynomial::<_, u32>(&Z, divisor.variables().clone());
            let product = &divisor * &quotient;
            assert_eq!(product.try_div_gcd_candidate(&divisor), Some(quotient));
            assert!(
                (&product + &product.one())
                    .try_div_gcd_candidate(&divisor)
                    .is_none()
            );
        }
    }

    #[test]
    fn div_full() {
        let p1 = parse!("(v1+v2*5+v3*v2+v1*v2*v3+v4+v5+v6+v7+v8+v9*v8)(v1+v2+v3)")
            .to_polynomial::<_, u8>(&Z, None);

        let p2 = parse!("v1+v2+v3+1").to_polynomial::<_, u8>(&Z, p1.variables().clone());

        let (q, r) = p1.quot_rem(&p2, false);
        assert_eq!(
            q.to_expression(),
            parse!("-1+v8+v8*v9+v7+v6+v5+v4+5*v2+v1+v1*v2*v3")
        );
        assert_eq!(
            r.to_expression(),
            parse!("1-v8-v8*v9-v7-v6-v5-v4+v3-4*v2+v2*v3^2+v2^2*v3")
        );
    }

    #[test]
    fn replace_last_evaluates_contiguous_rows_and_removes_cancellations() {
        let variables = Arc::new(vec![
            symbol!("x").into(),
            symbol!("y").into(),
            symbol!("z").into(),
            symbol!("w").into(),
        ]);
        let polynomial = parse!("x^2*z^4+3*x^2*z^2-4*x^2+y*z^3-y*z+5+x*z-2*x")
            .to_polynomial::<_, u16>(&Z, variables);

        let at_two = polynomial.replace_last(2, &Integer::from(2));
        let expected_at_two =
            parse!("24*x^2+6*y+5").to_polynomial::<_, u16>(&Z, polynomial.variables().clone());
        assert_eq!(at_two, expected_at_two);

        let at_zero = polynomial.replace_last(2, &Integer::from(0));
        let expected_at_zero =
            parse!("-4*x^2-2*x+5").to_polynomial::<_, u16>(&Z, polynomial.variables().clone());
        assert_eq!(at_zero, expected_at_zero);
    }

    #[test]
    fn replace_last_matches_independent_term_evaluation() {
        let variables = Arc::new(vec![
            symbol!("x").into(),
            symbol!("y").into(),
            symbol!("z").into(),
            symbol!("w").into(),
        ]);
        let mut polynomial = MultivariatePolynomial::<IntegerRing, u16>::new(&Z, None, variables);
        for x in 0..=4u16 {
            for y in 0..=3u16 {
                for z in 0..=6u16 {
                    let coefficient = i64::from((3 * x + 5 * y + 7 * z) % 11) - 5;
                    if coefficient != 0 && (x + 2 * y + 3 * z) % 4 != 0 {
                        polynomial.append_monomial(Integer::from(coefficient), &[x, y, z, 0]);
                    }
                }
            }
        }

        for value in -3..=3 {
            let value = Integer::from(value);
            let mut expected = polynomial.zero_with_capacity(polynomial.nterms());
            for term in &polynomial {
                let mut exponents = term.exponents.to_vec();
                let exponent = exponents[2];
                exponents[2] = 0;
                let power = Z.pow(&value, u64::from(exponent));
                let coefficient = term.coefficient * &power;
                expected.append_monomial(coefficient, &exponents);
            }

            assert_eq!(polynomial.replace_last(2, &value), expected);
        }
    }

    #[test]
    fn repeated_last_variable_evaluation_matches_replace_last() {
        let field = Zp::new(2_147_483_659);
        let variables = Arc::new(vec![
            symbol!("x").into(),
            symbol!("y").into(),
            symbol!("z").into(),
            symbol!("w").into(),
        ]);
        let mut polynomials = [
            parse!("x*z^100001+3*x*z^4-4*x+y*z^3-y*z+5")
                .to_polynomial::<_, u32>(&field, Some(variables.clone())),
            parse!("2*x^2*z^17-7*x^2*z+11*y*z^9+13")
                .to_polynomial::<_, u32>(&field, Some(variables.clone())),
            parse!("(x+z+1)^6").to_polynomial::<_, u32>(&field, Some(variables.clone())),
            parse!("(x+2*z-3)^9+y*(1+z+z^2+z^3+z^4)")
                .to_polynomial::<_, u32>(&field, Some(variables)),
        ];
        MultivariatePolynomial::unify_variables_list(&mut polynomials);
        let mut contexts = polynomials
            .iter()
            .map(|p| LastVariableEvaluationContext::new(p, 2))
            .collect::<Vec<_>>();
        assert!(!contexts[0].use_power_prefix);
        assert!(!contexts[1].use_power_prefix);
        assert!(contexts[2].use_power_prefix);
        assert!(contexts[3].use_power_prefix);
        let maximum_degree = contexts.iter().map(|c| c.maximum_degree()).max().unwrap();
        let mut powers = LastVariablePowerWorkspace::new(&field, maximum_degree);

        for value in [0, 2, 7, 2] {
            let value = field.to_element(value);
            powers.start_value(&value);
            for (p, context) in polynomials.iter().zip(&mut contexts) {
                assert_eq!(context.evaluate(&mut powers), &p.replace_last(2, &value));
            }
        }
        powers.generation = u32::MAX;
        let value = field.to_element(3);
        powers.start_value(&value);
        assert_eq!(powers.generation, 1);
        for (p, context) in polynomials.iter().zip(&mut contexts).rev() {
            assert_eq!(context.evaluate(&mut powers), &p.replace_last(2, &value));
        }
        // A smaller shared cache must decline the prefix and use direct powers
        // for exponents that no longer fit, including at the zero point.
        powers.powers.truncate(2);
        powers.generations.truncate(2);
        let value = field.zero();
        powers.start_value(&value);
        for (p, context) in polynomials.iter().zip(&mut contexts) {
            assert_eq!(context.evaluate(&mut powers), &p.replace_last(2, &value));
        }
    }

    #[test]
    fn dense_last_variable_powers_over_integer_and_rational_coefficients() {
        fn check<F: Ring>(p: MultivariatePolynomial<F, u32>, values: &[F::Element]) {
            let mut context = LastVariableEvaluationContext::new(&p, 2);
            assert!(context.use_power_prefix);
            let mut powers = LastVariablePowerWorkspace::new(p.ring(), context.maximum_degree());
            for value in values {
                powers.start_value(value);
                assert_eq!(context.evaluate(&mut powers), &p.replace_last(2, value));
            }
        }
        let variables = Arc::new(vec![
            symbol!("x").into(),
            symbol!("unused").into(),
            symbol!("z").into(),
            symbol!("tail").into(),
        ]);
        check(
            parse!("(x+z+1)^6").to_polynomial::<_, u32>(&Z, variables.clone()),
            &[-2, 0, 1, 3].map(Integer::from),
        );
        check(
            parse!("(x+z+1)^6/35").to_polynomial::<_, u32>(&Q, variables),
            &[(-2, 3), (0, 1), (1, 1), (3, 7)].map(crate::domains::rational::Rational::from),
        );
    }

    #[test]
    fn checked_division_accepts_exact_and_rejects_inexact_inputs() {
        let quotient = parse!("(1+x+y+z)^8").to_polynomial::<_, u8>(&Z, None);
        let divisor =
            parse!("(1+2*x-y+3*z)^5").to_polynomial::<_, u8>(&Z, quotient.variables().clone());
        let dividend = &quotient * &divisor;
        assert_eq!(dividend.clone().exact_div_owned(&divisor), quotient.clone());
        assert_eq!(
            dividend.clone().try_div_owned(&divisor),
            Some(quotient.clone())
        );

        // This perturbation is zero both at the origin and at (1, 1, 1), so it passes the cheap
        // evaluation filters and exercises the checked polynomial-division path.
        let perturbation = parse!("x-y").to_polynomial::<_, u8>(&Z, dividend.variables().clone());
        assert!((dividend + perturbation).try_div_owned(&divisor).is_none());
    }

    #[test]
    fn division_coefficient_extraction_matches_full_scan() {
        let variables = Arc::new(vec![
            symbol!("d").into(),
            symbol!("x").into(),
            symbol!("y").into(),
        ]);
        for text in [
            "d^20*x+d^7*y^2+3*d^2*y^2+x^3",
            "(d^4+2*d+1)*x^2*y+(d^7+3)*x^4+d^9*y^7",
            "d^200*x+d^3*y+2*y",
            "x+y",
            "1",
        ] {
            let p = parse!(text).to_polynomial::<_, u16>(&Z, variables.clone());
            let largest = p.exponents_iter().map(|e| &e[1..]).max().unwrap();
            let mut expected = p.zero();
            for term in &p {
                if &term.exponents[1..] == largest {
                    expected.append_monomial(term.coefficient.clone(), &[term.exponents[0], 0, 0]);
                }
            }
            assert_eq!(p.coefficient_in_first_variable(None), expected, "{text}");
            for monomial in [
                &p.exponents(0)[1..],
                &p.exponents(p.nterms() / 2)[1..],
                &p.last_exponents()[1..],
                &[17, 23],
            ] {
                let mut expected = p.zero();
                for term in &p {
                    if &term.exponents[1..] == monomial {
                        expected
                            .append_monomial(term.coefficient.clone(), &[term.exponents[0], 0, 0]);
                    }
                }
                assert_eq!(
                    p.coefficient_in_first_variable(Some(monomial)),
                    expected,
                    "{text} at {monomial:?}"
                );
            }
        }
    }

    #[test]
    fn division_boundary_checks_agree_with_full_division() {
        let variables = Arc::new(vec![
            symbol!("d").into(),
            symbol!("x").into(),
            symbol!("y").into(),
        ]);
        let quotient = parse!("(d+x+y+1)^10").to_polynomial::<_, u16>(&Z, variables.clone());
        let perturbation = parse!("(d-1)*(x+y+1)^5").to_polynomial::<_, u16>(&Z, variables.clone());
        for text in [
            "d-4",
            "2*d+3",
            "d^2+d+1",
            "d+x",
            "(d+2)*x+y",
            "x+y",
            "x-1",
            "3",
        ] {
            let divisor = parse!(text).to_polynomial::<_, u16>(&Z, variables.clone());
            let exact = &quotient * &divisor;
            assert!(exact.division_coefficient_precheck(&divisor), "{text}");
            assert_eq!(exact.try_div(&divisor), Some(quotient.clone()), "{text}");
            assert_eq!(
                exact.clone().try_div_owned(&divisor),
                Some(quotient.clone())
            );
            for dividend in [
                exact.clone().add_constant(Integer::one()),
                &exact + &perturbation,
            ] {
                let (q, r) = dividend.clone().quot_rem_impl(&divisor, true, false);
                let expected = r.is_zero().then_some(q);
                assert_eq!(dividend.try_div(&divisor), expected, "{text}");
                assert_eq!(dividend.try_div_owned(&divisor), expected, "{text}");
            }
        }
    }

    #[test]
    fn division_coefficient_check_rejects_when_scalar_checks_pass() {
        let variables = Arc::new(vec![
            symbol!("d").into(),
            symbol!("x").into(),
            symbol!("y").into(),
        ]);
        let a = parse!("(d-8)*(d+x+y+1)^10+d*(d-1)*(d+1)*(x+y+1)^10")
            .to_polynomial::<_, u16>(&Z, variables.clone());
        let b = parse!("d-8").to_polynomial::<_, u16>(&Z, variables.clone());
        assert!(Z.try_div(&a.lcoeff(), &b.lcoeff()).is_some());
        assert!(Z.try_div(&a.coefficients[0], &b.coefficients[0]).is_some());
        assert!(Z.try_div(&a.get_constant(), &b.get_constant()).is_some());
        let sum = a.coefficients.iter().fold(Integer::zero(), |s, c| s + c);
        assert!(Z.try_div(&sum, &Integer::from(-7)).is_some());
        assert!(!a.division_coefficient_precheck(&b));
        assert!(a.try_div(&b).is_none());
        assert!(a.try_div_owned(&b).is_none());

        // The coefficient argument also holds over fields, where scalar
        // divisibility alone cannot reject any nonzero divisor.
        let field = Zp::new(101);
        let q = parse!("(d+x+y+1)^10").to_polynomial::<_, u16>(&field, variables.clone());
        let b = parse!("d-8").to_polynomial::<_, u16>(&field, variables.clone());
        let exact = &q * &b;
        assert_eq!(exact.try_div(&b), Some(q.clone()));
        assert_eq!(exact.try_div_owned(&b), Some(q));
        let a = parse!("(d-8)*(d+x+y+1)^10+d*(d-1)*(d+1)*(x+y+1)^10")
            .to_polynomial::<_, u16>(&field, variables);
        assert!(!a.division_coefficient_precheck(&b));
        assert!(a.try_div(&b).is_none());
        assert!(a.try_div_owned(&b).is_none());
    }

    #[test]
    fn division_boundary_checks_reject_without_constant_terms() {
        let variables = Arc::new(vec![symbol!("x").into(), symbol!("y").into()]);
        for (a, b) in [
            ("x^2+y", "x+y^2"),
            ("x^2+y^3", "x*y+y^2"),
            ("x^2+3*y", "x+2*y"),
        ] {
            let a = parse!(a).to_polynomial::<_, u16>(&Z, variables.clone());
            let b = parse!(b).to_polynomial::<_, u16>(&Z, variables.clone());
            assert!(!a.division_coefficient_precheck(&b));
            assert!(a.try_div(&b).is_none());
            assert!(a.try_div_owned(&b).is_none());
        }
    }

    #[test]
    fn checked_division_bounds_do_not_restrict_general_remainders() {
        for (power, variables) in [(40, 2), (200, 2), (200, 5)] {
            let vars = Arc::new(
                (0..variables)
                    .map(|i| symbol!(&format!("bound_{i}")).into())
                    .collect(),
            );
            let mut dividend = MultivariatePolynomial::<IntegerRing, u16>::new(&Z, None, vars);
            let mut exponent = vec![0; variables];
            exponent[1] = 1;
            dividend.append_monomial(Integer::one(), &exponent);
            exponent[1] = 0;
            exponent[0] = power;
            dividend.append_monomial(Integer::one(), &exponent);
            let mut divisor = dividend.zero();
            exponent[0] = 0;
            exponent[1] = 1;
            divisor.append_monomial(Integer::from(-1), &exponent);
            exponent[1] = 0;
            exponent[0] = 1;
            divisor.append_monomial(Integer::one(), &exponent);

            // Exact division must fail as soon as a quotient term contains y.
            assert!(dividend.try_div(&divisor).is_none());
            assert!(dividend.clone().try_div_owned(&divisor).is_none());
            // Ordinary division is allowed to generate y^(power-1) in the
            // quotient, cancelled by y^power+y in the remainder.
            let (q, r) = dividend.quot_rem(&divisor, false);
            assert_eq!(q.degree(1), power - 1);
            assert_eq!(r.degree(1), power);
            assert_eq!(&q * &divisor + r, dividend);
        }
    }

    #[test]
    fn checked_division_preserves_zero_and_unit_evaluation_cases() {
        let quotient = parse!("(x+2*y+3*z+1)^4").to_polynomial::<_, u16>(&Z, None);
        for text in ["x-y", "x-y+1", "x-y-1", "2*x-y+1", "2*x+2*y"] {
            let divisor = parse!(text).to_polynomial::<_, u16>(&Z, quotient.variables().clone());
            let dividend = &quotient * &divisor;
            assert_eq!(dividend.try_div(&divisor), Some(quotient.clone()), "{text}");
            assert_eq!(
                dividend.clone().try_div_owned(&divisor),
                Some(quotient.clone()),
                "{text}"
            );
            let inexact = dividend.add_constant(Integer::one());
            assert!(inexact.try_div(&divisor).is_none(), "{text}");
            assert!(inexact.try_div_owned(&divisor).is_none(), "{text}");
        }
        assert_eq!(quotient.try_div(&quotient.one()), Some(quotient.clone()));
        assert_eq!(
            quotient.clone().try_div_owned(&quotient.one()),
            Some(quotient)
        );
    }

    #[test]
    fn checked_division_reuses_degrees_with_unused_variables_and_wide_exponents() {
        let variables = Arc::new(vec![
            symbol!("unused").into(),
            symbol!("x").into(),
            symbol!("y").into(),
        ]);
        let quotient = parse!("x^180+y^200+x*y+1").to_polynomial::<_, u16>(&Z, variables);
        let divisor = parse!("2*x+3*y+1").to_polynomial::<_, u16>(&Z, quotient.variables().clone());
        let dividend = &quotient * &divisor;
        assert_eq!(dividend.try_div(&divisor), Some(quotient.clone()));
        assert_eq!(dividend.try_div_owned(&divisor), Some(quotient));
    }

    #[test]
    fn quot_rem_univariate_monic_dense() {
        let variables = Arc::new(vec![symbol!("x").into(), symbol!("y").into()]);
        let dividend = parse!("y^12-3*y^7+2*y^2-5").to_polynomial::<_, u16>(&Q, variables);
        let divisor = parse!("y^4+2*y+1").to_polynomial::<_, u16>(&Q, dividend.variables().clone());
        let (quotient, remainder) = dividend.quot_rem_univariate_monic(&divisor);

        assert_eq!(
            quotient.to_expression(),
            parse!("7+4*y+4*y^2-3*y^3-y^4-2*y^5+y^8")
        );
        assert_eq!(remainder.to_expression(), parse!("-12-18*y-10*y^2-5*y^3"));
    }

    #[test]
    fn quot_rem_univariate_monic_edge_cases() {
        let dividend = parse!("y^2+1").to_polynomial::<_, u16>(&Q, None);
        let larger = parse!("y^3+y+1").to_polynomial::<_, u16>(&Q, dividend.variables().clone());
        let one = parse!("1").to_polynomial::<_, u16>(&Q, dividend.variables().clone());

        assert_eq!(
            dividend.quot_rem_univariate_monic(&larger),
            (dividend.zero(), dividend.clone())
        );
        assert_eq!(
            dividend.quot_rem_univariate_monic(&one),
            (dividend.clone(), dividend.zero())
        );
    }

    #[test]
    fn fuse_variables() {
        let p1 = parse!("v1+v2").to_polynomial::<_, u8>(&Z, None);
        let p2 = parse!("v4").to_polynomial::<_, u8>(&Z, None);

        let p3 = parse!("v3").to_polynomial::<_, u8>(&Z, p1.variables().clone());

        let r = p1 * &p2 + p3;

        // the common prefix is kept and the other variables are sorted
        let mut rest = [symbol!("v3"), symbol!("v4")];
        rest.sort();
        let mut expected = vec![symbol!("v1"), symbol!("v2")];
        expected.extend(rest);
        assert_eq!(r.get_vars_ref(), &expected);
    }

    #[test]
    fn fast_exp_mod() {
        let mut a = parse!("x^3 + 2*x + 3").to_polynomial::<_, u8>(&Q, None);
        let b = parse!("x^2 + x + 2").to_polynomial::<_, u8>(&Q, None);
        let mut b_rev = b.clone();
        b_rev.reverse();
        let c = b_rev.inverse_univariate(0, 2.into());
        let d = a.exp_mod_univariate_fast(0, 4.into(), &b, &c);
        assert_eq!(d.to_expression(), parse!("367+333*x"));
    }

    /// Check that the terms are in strictly increasing order and have nonzero coefficients.
    fn assert_valid<F: Ring, E: Exponent>(p: &MultivariatePolynomial<F, E>) {
        for i in 1..p.nterms() {
            assert!(
                p.exponents(i - 1) < p.exponents(i),
                "terms out of order: {p}"
            );
        }
        assert!(
            p.coefficients.iter().all(|c| !p.ring().is_zero(c)),
            "zero term: {p}"
        );
    }

    #[test]
    fn replace_with_poly_matches_term_by_term_substitution() {
        let vars = Arc::new(vec![
            symbol!("x").into(),
            symbol!("y").into(),
            symbol!("z").into(),
        ]);
        let f = parse!("x^3*y^2+3*x*y^5-y+7+x^2*z*y^3-2*z^4*y^2+x*z+y^5*z^2-3*x*y^3+y^9")
            .to_polynomial::<_, u16>(&Z, vars.clone());

        for v in ["x+2*z-1", "y^2-x*y+3", "x*y*z", "-z"] {
            let v = parse!(v).to_polynomial::<_, u16>(&Z, vars.clone());
            for n in 0..3 {
                let mut expected = f.zero();
                for t in &f {
                    let mut e = t.exponents.to_vec();
                    let d = e[n] as usize;
                    e[n] = 0;
                    expected = expected + &f.monomial(t.coefficient.clone(), e) * &v.pow(d);
                }

                let r = f.replace_with_poly(n, &v);
                assert_valid(&r);
                assert_eq!(r, expected, "replacing variable {n} by {v}");
            }
        }

        let c = f.constant(Integer::from(5));
        assert_eq!(f.replace_with_poly(1, &c), f.replace(1, &Integer::from(5)));
        assert!(f.zero().replace_with_poly(1, &f).is_zero());
    }

    #[test]
    fn number_field_conversion_sorts_terms() {
        // the variable of the minimal polynomial comes first, so the terms are not
        // produced in order
        let vars = Arc::new(vec![
            symbol!("a").into(),
            symbol!("x").into(),
            symbol!("y").into(),
        ]);
        let field = AlgebraicExtension::new(parse!("a^2-2").to_polynomial::<_, u16>(&Q, None));
        let f = parse!("a*x^2*y+3*x*y^2-a*y^3+x^5+7*a+a*x*y-1/2*x^2*y^2")
            .to_polynomial::<_, u16>(&Q, vars.clone());

        let g = f.to_number_field(&field);
        assert_valid(&g);
        let h = g.from_number_field();
        assert_valid(&h);
        assert_eq!(h, f);
    }

    #[test]
    fn flatten_sorts_terms() {
        let vars = Arc::new(vec![
            symbol!("x").into(),
            symbol!("y").into(),
            symbol!("z").into(),
        ]);
        let f = parse!("x^2*y^3*z+3*x*y*z^2-y^2+5+x^4*z^3-2*x*y^4+y*z+x^3*y")
            .to_polynomial::<_, u16>(&Z, vars.clone());

        for v in 0..3 {
            let u = f.to_univariate(v);
            let g = u.clone().flatten();
            assert_valid(&g);
            assert_eq!(g, f, "variable {v}");

            // univariate arithmetic leaves zero coefficients without variables in the gaps
            let g = (&u * &u).flatten();
            assert_valid(&g);
            assert_eq!(g, &f * &f, "variable {v}");

            let g = (&u + &u.mul_exp(5)).flatten();
            assert_valid(&g);
            let mut x5 = vec![0; 3];
            x5[v] = 5;
            assert_eq!(
                g,
                &f + &(&f * &f.monomial(Integer::from(1), x5)),
                "variable {v}"
            );
        }
    }

    #[test]
    fn rational_polynomial_to_polynomial_sorts_terms() {
        use crate::domains::rational_polynomial::RationalPolynomial;

        let vars = Arc::new(vec![symbol!("x").into(), symbol!("y").into()]);
        let mut sum = String::new();
        for i in 0..40 {
            sum.push_str(&format!("+{}*x^{}*y^{}+x*y^{i}", i + 1, i % 7, i));
        }
        let r: RationalPolynomial<_, u16> =
            parse!(format!("({sum})/(1+x)")).to_rational_polynomial(&Z, &Z, Some(vars.clone()));

        let p = r.to_polynomial(&vars[1..], false).unwrap();
        assert_valid(&p);
        assert_eq!(p.nterms(), 40);

        // check the coefficient of y^i
        for t in &p {
            let i = t.exponents[0] as usize;
            let expected = parse!(format!("({}*x^{}+x)/(1+x)", i + 1, i % 7));
            assert_eq!(t.coefficient.to_expression(), expected, "y^{i}");
        }
    }

    #[test]
    fn token_to_polynomial_sorts_terms() {
        use crate::parser::{ParseSettings, Token};

        let names = ["x".into(), "y".into()];
        let vars = Arc::new(vec![symbol!("x").into(), symbol!("y").into()]);
        let input = "y^3+x^2*y-5+3*x*y+x^4+y-x^2*y+2*x";
        let p = Token::parse(input, ParseSettings::default())
            .unwrap()
            .to_polynomial::<_, u16>(&Z, &vars, &names)
            .unwrap();
        assert_valid(&p);
        assert_eq!(p, parse!(input).to_polynomial(&Z, vars.clone()));
    }

    #[test]
    fn kronecker_map_sorts_terms() {
        let vars = Arc::new(vec![
            symbol!("x").into(),
            symbol!("y").into(),
            symbol!("z").into(),
        ]);
        let f = parse!("x^2*y^3*z+3*x*y*z^2-y^2+5+x^4*z^3-2*x*y^4+y*z+x^3*y-x*z")
            .to_polynomial::<_, u16>(&Z, vars.clone());

        for start in 0..2 {
            // the cumulative powers for the variables from `start` on
            let powers: &[u16] = &[5, 25, 125][..3 - start];
            let g = f.kronecker_map(powers, start);
            assert_valid(&g);
            let h = g.kronecker_inv_map(powers, start);
            assert_valid(&h);
            assert_eq!(h, f, "start {start}");
        }
    }

    #[test]
    fn coefficient_list_sorts_small_and_large_inputs() {
        let vars = Arc::new(vec![symbol!("x").into(), symbol!("y").into()]);
        for n in [0usize, 1, 2, 5, 16, 17, 40] {
            // descending exponents with repeats and cancellations
            let mut coefficients = vec![];
            let mut exponents = vec![];
            for i in (0..n).rev() {
                coefficients.push(Integer::from(i as i64 + 1));
                exponents.extend([(i % 4) as u16, (i / 2) as u16]);
                coefficients.push(Integer::from(-(i as i64) - 1));
                exponents.extend([(i % 4) as u16, (i / 2) as u16]);
                coefficients.push(Integer::from(2));
                exponents.extend([(i % 3) as u16, 1]);
            }

            let mut expected = MultivariatePolynomial::<_, u16>::new(&Z, None, vars.clone());
            for (c, e) in coefficients.iter().zip(exponents.chunks(2)) {
                expected.append_monomial(c.clone(), e);
            }

            let p = MultivariatePolynomial::from_coefficient_list(
                coefficients,
                exponents,
                vars.clone(),
                &Z,
            );
            assert_valid(&p);
            assert_eq!(p, expected, "n = {n}");
        }
    }

    #[test]
    #[should_panic]
    fn sum_rejects_different_coefficient_rings() {
        // Like `+`, the sum of more than two summands checks that the rings agree.
        let a = parse!("x").to_polynomial::<_, u16>(&Zp::new(5), None);
        let b = parse!("x").to_polynomial::<_, u16>(&Zp::new(7), None);
        MultivariatePolynomial::sum([a.clone(), a, b]);
    }

    /// Check `MultivariatePolynomial::sum` against a sequential fold of `+`:
    /// the same polynomial, the variable map of `unify_variables_list`, terms
    /// strictly sorted and no zero coefficients.
    fn check_sum<F: Ring, E: Exponent, O: super::MonomialOrder>(
        polys: &[MultivariatePolynomial<F, E, O>],
    ) -> MultivariatePolynomial<F, E, O> {
        let sum = MultivariatePolynomial::sum(polys.to_vec()).unwrap();
        let mut fold = polys[0].clone();
        for p in &polys[1..] {
            fold = fold + p.clone();
        }
        assert!((sum.clone() - fold).is_zero());

        let mut unified = polys.to_vec();
        if unified.len() > 2 {
            MultivariatePolynomial::unify_variables_list(&mut unified);
            assert_eq!(sum.variables(), unified[0].variables());
        }
        assert_eq!(sum.exponents.len(), sum.nterms() * sum.nvars());
        assert!(sum.coefficients.iter().all(|c| !sum.ring().is_zero(c)));
        assert!((1..sum.nterms()).all(|i| O::cmp(sum.exponents(i - 1), sum.exponents(i)).is_lt()));
        sum
    }

    /// Random polynomials in `x, y, z` with `terms` terms of degree at most
    /// `degree` in every variable, and coefficients in `-2..=2`.
    fn random_summands(
        rng: &mut StdRng,
        k: usize,
        terms: impl Fn(&mut StdRng) -> usize,
        degree: u8,
    ) -> Vec<MultivariatePolynomial<IntegerRing, u8>> {
        use rand::Rng;
        let vars = Arc::new(vec![
            symbol!("x").into(),
            symbol!("y").into(),
            symbol!("z").into(),
        ]);
        let zero = MultivariatePolynomial::<_, u8>::new(&Z, None, vars);
        (0..k)
            .map(|_| {
                let n = terms(rng);
                let mut coefficients = vec![];
                let mut exponents = vec![];
                for _ in 0..n {
                    coefficients.push(Integer::from(rng.random_range(-2i64..=2)));
                    exponents.extend((0..3).map(|_| rng.random_range(0..=degree)));
                }
                MultivariatePolynomial::fill_coefficient_list(zero.zero(), coefficients, exponents)
            })
            .collect()
    }

    #[test]
    fn sum_merges_overlapping_summands() {
        use rand::Rng;
        let mut rng = StdRng::seed_from_u64(7);
        for k in [1, 2, 3, 4, 5, 9, 17, 64, 100, 300] {
            for (max_terms, degree) in [(1, 1), (3, 1), (4, 2), (12, 2), (40, 3), (40, 9)] {
                let polys = random_summands(&mut rng, k, |r| r.random_range(0..=max_terms), degree);
                check_sum(&polys);
            }
        }
    }

    #[test]
    fn sum_merges_cancelling_summands() {
        use rand::Rng;
        let mut rng = StdRng::seed_from_u64(8);
        for k in [3, 6, 20, 90] {
            let polys = random_summands(&mut rng, k, |r| r.random_range(1..=20), 2);
            // every summand cancels
            let mut all = polys.clone();
            all.extend(polys.iter().map(|p| -p.clone()));
            let sum = check_sum(&all);
            assert!(sum.is_zero());
            assert_eq!(sum.nvars(), 3);

            // half of the summands cancel
            let mut half = polys.clone();
            half.extend(polys[..k / 2].iter().map(|p| -p.clone()));
            check_sum(&half);
        }

        // all summands are zero
        let zero = random_summands(&mut rng, 1, |_| 0, 1).pop().unwrap();
        let sum = check_sum(&vec![zero; 5]);
        assert!(sum.is_zero());
    }

    #[test]
    fn sum_merges_disjoint_and_identical_summands() {
        let mut rng = StdRng::seed_from_u64(9);
        let vars = Arc::new(vec![symbol!("x").into(), symbol!("y").into()]);
        let p = |s: &str| parse!(s).to_polynomial::<_, u8>(&Z, Some(vars.clone()));

        // disjoint ranges, in and out of order
        let disjoint: Vec<_> = (0..20)
            .map(|i| p(&format!("x^{}*y + {i}*x^{}", 2 * i, 2 * i + 1)))
            .collect();
        check_sum(&disjoint);
        check_sum(&disjoint.iter().rev().cloned().collect::<Vec<_>>());

        // identical supports, where some coefficients cancel
        let identical = vec![p("x+2*y+3"), p("x-y+1"), p("-2*x-y+5"), p("7*x+y")];
        assert_eq!(check_sum(&identical), p("7*x+y+9"));
        let constants = vec![p("2"), p("-1"), p("-1")];
        assert!(check_sum(&constants).is_zero());
        assert_eq!(check_sum(&[p("2"), p("3"), p("0"), p("4")]), p("9"));

        // the same monomials in many summands, but not all
        let groups = random_summands(&mut rng, 200, |_| 6, 1);
        check_sum(&groups);
    }

    #[test]
    fn sum_merges_dominant_and_small_summands() {
        use rand::Rng;
        let mut rng = StdRng::seed_from_u64(10);
        for k in [3, 4, 16, 40, 257, 600] {
            let mut polys = random_summands(&mut rng, k - 1, |r| r.random_range(0..=3), 4);
            let large = random_summands(&mut rng, 1, |_| 2000, 9).pop().unwrap();
            polys.insert(k / 2, large.clone());
            check_sum(&polys);

            // a few medium summands between many monomials
            let mut mixed = random_summands(
                &mut rng,
                k,
                |r| if r.random_range(0..8) == 0 { 30 } else { 1 },
                3,
            );
            mixed.push(-large);
            check_sum(&mixed);
        }

        // many monomials and a few summands with more terms, all sorted together
        let mut few = random_summands(&mut rng, 300, |_| 1, 3);
        few.extend(random_summands(&mut rng, 3, |_| 8, 3));
        few.rotate_right(2);
        check_sum(&few);
    }

    #[test]
    fn sum_unifies_variable_maps() {
        let map =
            |names: &[&str]| Arc::new(names.iter().map(|n| symbol!(n).into()).collect::<Vec<_>>());
        let p = |s: &str, names: &[&str]| parse!(s).to_polynomial::<_, u16>(&Z, Some(map(names)));
        let polys = vec![
            p("x^2+3*x", &["x"]),
            p("y*x-x^2", &["y", "x"]),
            p("z+x+1", &["x", "y", "z"]),
            p("5", &[]),
            p("w*z-z", &["w", "z"]),
            p("-x*y", &["x", "y"]),
        ];
        let sum = check_sum(&polys);
        // The order of the appended variables depends on the symbol order.
        assert_eq!(sum.nvars(), 4);
        assert!((sum - p("4*x+6+w*z", &["x", "y", "z", "w"])).is_zero());
        for k in 3..polys.len() {
            check_sum(&polys[..k]);
        }
    }

    #[test]
    fn sum_respects_monomial_order() {
        use rand::Rng;
        let mut rng = StdRng::seed_from_u64(11);
        for k in [3, 10, 80] {
            let polys = random_summands(&mut rng, k, |r| r.random_range(0..=15), 3);
            let grevlex: Vec<_> = polys
                .iter()
                .map(|p| p.reorder::<super::super::GrevLexOrder>())
                .collect();
            let sum = check_sum(&grevlex);
            assert_eq!(sum.reorder::<super::super::LexOrder>(), check_sum(&polys));
        }

        // finite field coefficients that cancel modulo p
        let field = Zp::new(5);
        let vars = Arc::new(vec![symbol!("x").into(), symbol!("y").into()]);
        let p = |s: &str| parse!(s).to_polynomial::<_, u16>(&field, Some(vars.clone()));
        let polys = vec![p("2*x+y"), p("3*x+y^2"), p("x*y"), p("4*y+x")];
        assert_eq!(check_sum(&polys), p("x+y^2+x*y"));
    }
}
