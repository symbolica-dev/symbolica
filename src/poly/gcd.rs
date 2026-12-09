//! Compute the greatest common divisor (GCD) of multivariate polynomials with coefficients that implement [PolynomialGCD].

use ahash::{HashMap, HashSet, HashSetExt};
use rand;
use smallvec::{SmallVec, smallvec};
use std::borrow::Cow;
use std::cmp::{Ordering, max, min};
use std::mem;
use std::ops::Add;
use tracing::{debug, instrument};

use crate::domains::algebraic::{AlgebraicExtension, GaloisField};
use crate::domains::finite_field::{
    FiniteField, FiniteFieldCore, FiniteFieldElement, FiniteFieldWorkspace, PrimeIteratorU64,
    SMOOTH_PRIME_BASE, SMOOTH_PRIMES, ToFiniteField, Zp, Zp64, Zp64DiscreteLogContext,
    ZpDiscreteLogContext,
};
use crate::domains::float::{FloatField, Scalar};
use crate::domains::integer::{
    FromFiniteField, Integer, IntegerRing, MultiPrecisionInteger, SMALL_PRIMES, Z,
};
use crate::domains::rational::{Q, Rational, RationalField};
use crate::domains::{
    EuclideanDomain, Field, InternalOrdering, Ring, RingOps, Set, UniformlySampleableRing,
};
use crate::kernels::{DensePolynomialMulRequest, GeometricSequenceStepRequest};
use crate::poly::INLINED_EXPONENTS;
use crate::tensors::matrix::{Matrix, MatrixError};
use crate::{GLOBAL_SETTINGS, warn};

use super::PositiveExponent;
use super::polynomial::{
    IntegerPolynomialCrtContext, LastVariableEvaluationContext, LastVariablePowerWorkspace,
    MultivariatePolynomial, WordCrt,
};
use super::univariate::{DenseFiniteFieldRootContext, DenseRootPrimeField};

#[cfg(feature = "binary_size")]
type ModularGcdFieldWorkspace = u64;
#[cfg(not(feature = "binary_size"))]
type ModularGcdFieldWorkspace = u32;
type ModularGcdField = FiniteField<ModularGcdFieldWorkspace>;

/// The maximum power of a variable that is cached
pub(crate) const POW_CACHE_SIZE: usize = 1000;
pub(crate) const INITIAL_POW_MAP_SIZE: usize = 1000;

/// Largest univariate image degree for which all GCD variable bounds are sampled together.
/// Larger images use the sparse per-variable sampler to avoid allocating dense coefficient rows.
const FUSED_GCD_BOUND_MAX_DEGREE: usize = 9999;

/// Finite fields with fewer elements than this check a multivariate GCD by exact division.
///
/// The sparse modular GCD only tests its result at one random point. Over a small field, the
/// points used to interpolate the result are a large part of the field, so a wrong result
/// often passes that test. Larger fields keep the cheaper probabilistic test.
const SMALL_FIELD_GCD_EXACT_CHECK_SIZE: u64 = 1 << 24;

/// Return how often a loop that draws random points from the field of `ring` may restart.
///
/// Over a small field there may be no usable point at all, so such a loop must give up
/// eventually. Over a large field a random point is almost always usable, so many failures
/// mean that no point is (e.g. `y` and `y^p` take the same value at every point of `F_p`).
/// Infinite rings have no limit.
fn sample_restart_limit<R: Ring>(ring: &R) -> usize {
    ring.size()
        .and_then(|size| usize::try_from(size).ok())
        .map_or(usize::MAX, |size| size.saturating_mul(4).min(1024))
}

/// Largest dense coefficient buffer used for a sampled univariate GCD.
const DENSE_UNIVARIATE_GCD_MAX_COEFFICIENTS: usize = 4096;

/// Maximum coefficient-buffer length relative to the number of stored input terms.
const DENSE_UNIVARIATE_GCD_MAX_SPARSITY_RATIO: usize = 8;

/// Minimum divisor length for recovering a balanced checked quotient from both endpoints.
const DENSE_UNIVARIATE_CHECKED_TWO_ENDED_MIN_COEFFICIENTS: usize = 64;

/// Minimum stored-term density admitted for a balanced two-ended checked dividend.
const DENSE_UNIVARIATE_CHECKED_TWO_ENDED_MIN_DENSITY_NUMERATOR: usize = 3;
const DENSE_UNIVARIATE_CHECKED_TWO_ENDED_MIN_DENSITY_DENOMINATOR: usize = 4;

/// Largest direct degree-to-shape table used during Zippel interpolation.
const ZIPPEL_SHAPE_INDEX_MAX_DEGREE_SPAN: usize = 4096;

/// Maximum direct-table length relative to the number of GCD shape coefficients.
const ZIPPEL_SHAPE_INDEX_MAX_SPARSITY_RATIO: usize = 32;

/// Maximum estimated coefficient size produced during recursive integer-heuristic substitution.
const HEURISTIC_GCD_MAX_EVALUATED_COEFFICIENT_BITS: u64 = 32 * 1024;

/// Estimated scalar images above this size use word-prime univariate GCDs. The estimate combines
/// coefficient height and degree, which are the two main costs of the Horner/GMP path.
const UNIVARIATE_MODULAR_GCD_MIN_EVALUATION_BITS: u64 = 8 * 1024;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum UnivariateIntegerGcdAlgorithm {
    Scalar,
    Modular,
}

/// Chooses between one large scalar image and a sequence of word-prime images.
fn select_univariate_integer_gcd(
    scalar_heuristic_allowed: bool,
    estimated_evaluation_bits: u64,
) -> UnivariateIntegerGcdAlgorithm {
    if !scalar_heuristic_allowed
        || estimated_evaluation_bits >= UNIVARIATE_MODULAR_GCD_MIN_EVALUATION_BITS
    {
        UnivariateIntegerGcdAlgorithm::Modular
    } else {
        UnivariateIntegerGcdAlgorithm::Scalar
    }
}

/// Reuses evaluation points, power tables, and dense univariate images while sampling every
/// active variable bound of a polynomial pair.
struct GcdBoundSamplingContext<F: Field> {
    ring: F,
    sampled_variables: SmallVec<[usize; INLINED_EXPONENTS]>,
    retained_variables: SmallVec<[usize; INLINED_EXPONENTS]>,
    points: Vec<F::Element>,
    inverse_points: Vec<F::Element>,
    powers: Vec<Vec<F::Element>>,
    inverse_powers: Vec<Vec<F::Element>>,
    left_images: Vec<Vec<F::Element>>,
    right_images: Vec<Vec<F::Element>>,
}

impl<F: Field> GcdBoundSamplingContext<F> {
    /// Creates dense images for variables that occur in both input polynomials.
    fn new<E: PositiveExponent>(
        left: &MultivariatePolynomial<F, E>,
        right: &MultivariatePolynomial<F, E>,
        variables: &[usize],
    ) -> Option<Self> {
        let retained_variables = variables
            .iter()
            .copied()
            .filter(|variable| {
                left.degree(*variable) > E::zero() && right.degree(*variable) > E::zero()
            })
            .collect::<SmallVec<[_; INLINED_EXPONENTS]>>();

        if retained_variables.len() < 2 || (retained_variables.len() == 2 && variables.len() != 2) {
            return None;
        }

        let mut maximum_degrees = vec![0usize; left.nvars()];
        for variable in variables {
            let left_degree = left.degree(*variable).to_u32() as usize;
            let right_degree = right.degree(*variable).to_u32() as usize;
            let maximum_degree = left_degree.max(right_degree);
            if maximum_degree > FUSED_GCD_BOUND_MAX_DEGREE {
                return None;
            }
            // Keep very lacunary bivariate inputs on the sparse sampler.
            if retained_variables.len() == 2
                && (left_degree + 1 > left.nterms().saturating_mul(8)
                    || right_degree + 1 > right.nterms().saturating_mul(8))
            {
                return None;
            }
            maximum_degrees[*variable] = maximum_degree;
        }

        let ring = left.ring().clone();
        let points = vec![ring.one(); left.nvars()];
        let inverse_points = points.clone();
        let mut powers = (0..left.nvars()).map(|_| Vec::new()).collect::<Vec<_>>();
        let mut inverse_powers = powers.clone();
        for variable in variables {
            let cache_length = (maximum_degrees[*variable] + 1).min(POW_CACHE_SIZE);
            powers[*variable] = vec![ring.one(); cache_length];
            if retained_variables.len() > 2 {
                inverse_powers[*variable] = vec![ring.one(); cache_length];
            }
        }

        let left_images = retained_variables
            .iter()
            .map(|variable| vec![ring.zero(); left.degree(*variable).to_u32() as usize + 1])
            .collect();
        let right_images = retained_variables
            .iter()
            .map(|variable| vec![ring.zero(); right.degree(*variable).to_u32() as usize + 1])
            .collect();

        Some(Self {
            ring,
            sampled_variables: variables.iter().copied().collect(),
            retained_variables,
            points,
            inverse_points,
            powers,
            inverse_powers,
            left_images,
            right_images,
        })
    }

    /// Sets a nonzero evaluation point and fills its required power tables.
    fn set_point(&mut self, variable: usize, point: F::Element) {
        debug_assert!(!self.ring.is_zero(&point));
        self.points[variable] = point.clone();

        let mut power = self.ring.one();
        for cached_power in &mut self.powers[variable] {
            *cached_power = power.clone();
            self.ring.mul_assign(&mut power, &point);
        }

        if !self.inverse_powers[variable].is_empty() {
            let inverse_point = self.ring.inv(&point);
            self.inverse_points[variable] = inverse_point.clone();
            let mut inverse_power = self.ring.one();
            for cached_power in &mut self.inverse_powers[variable] {
                *cached_power = inverse_power.clone();
                self.ring.mul_assign(&mut inverse_power, &inverse_point);
            }
        }
    }

    /// Samples one nonzero point per variable and prepares its power tables.
    fn sample_points(&mut self, rng: &mut impl rand::RngCore)
    where
        F: UniformlySampleableRing,
    {
        for index in 0..self.sampled_variables.len() {
            let variable = self.sampled_variables[index];
            let point = self.ring.sample_uniform_nonzero(rng);
            self.set_point(variable, point);
        }
    }

    /// Builds every univariate image in one pass over each input polynomial.
    fn fill_images<E: PositiveExponent>(
        &mut self,
        polynomial: &MultivariatePolynomial<F, E>,
        left: bool,
    ) {
        let images = if left {
            &mut self.left_images
        } else {
            &mut self.right_images
        };
        for image in &mut *images {
            image.fill(self.ring.zero());
        }

        if self.sampled_variables.len() == 2 && self.retained_variables.len() == 2 {
            let x = self.retained_variables[0];
            let y = self.retained_variables[1];
            for term in polynomial {
                let ex = term.exponents[x].to_u32() as usize;
                let ey = term.exponents[y].to_u32() as usize;
                if let Some(power) = self.powers[y].get(ey) {
                    self.ring
                        .add_mul_assign(&mut images[0][ex], term.coefficient, power);
                } else {
                    let power = self.ring.pow(&self.points[y], ey as u64);
                    self.ring
                        .add_mul_assign(&mut images[0][ex], term.coefficient, &power);
                }
                if let Some(power) = self.powers[x].get(ex) {
                    self.ring
                        .add_mul_assign(&mut images[1][ey], term.coefficient, power);
                } else {
                    let power = self.ring.pow(&self.points[x], ex as u64);
                    self.ring
                        .add_mul_assign(&mut images[1][ey], term.coefficient, &power);
                }
            }
            return;
        }

        for term in polynomial {
            let mut full_evaluation = term.coefficient.clone();
            for variable in &self.sampled_variables {
                let exponent = term.exponents[*variable].to_u32() as usize;
                if exponent == 0 {
                    continue;
                }
                if let Some(power) = self.powers[*variable].get(exponent) {
                    self.ring.mul_assign(&mut full_evaluation, power);
                } else {
                    self.ring.mul_assign(
                        &mut full_evaluation,
                        &self.ring.pow(&self.points[*variable], exponent as u64),
                    );
                }
            }

            for (image, variable) in images.iter_mut().zip(&self.retained_variables) {
                let exponent = term.exponents[*variable].to_u32() as usize;
                let mut coefficient = full_evaluation.clone();
                if exponent > 0 {
                    if let Some(inverse_power) = self.inverse_powers[*variable].get(exponent) {
                        self.ring.mul_assign(&mut coefficient, inverse_power);
                    } else {
                        self.ring.mul_assign(
                            &mut coefficient,
                            &self
                                .ring
                                .pow(&self.inverse_points[*variable], exponent as u64),
                        );
                    }
                }
                self.ring.add_assign(&mut image[exponent], &coefficient);
            }
        }
    }

    /// Returns whether every sampled image retains the input degree of its free variable.
    fn degrees_are_preserved(&self) -> bool {
        self.left_images
            .iter()
            .chain(&self.right_images)
            .all(|image| {
                image
                    .last()
                    .is_some_and(|coefficient| !self.ring.is_zero(coefficient))
            })
    }

    /// Converts an ascending dense coefficient row into a univariate multivariate polynomial.
    fn image_polynomial<E: PositiveExponent>(
        ring: &F,
        template: &MultivariatePolynomial<F, E>,
        variable: usize,
        coefficients: Vec<F::Element>,
    ) -> MultivariatePolynomial<F, E> {
        let mut image = template.zero_with_capacity(coefficients.len());
        let mut exponents = vec![E::zero(); template.nvars()];
        for (degree, coefficient) in coefficients.into_iter().enumerate() {
            if !ring.is_zero(&coefficient) {
                exponents[variable] = E::from_u32(degree as u32);
                image.append_monomial_back(coefficient, &exponents);
            }
        }
        image
    }

    /// Computes the GCD degree of each pair of currently filled univariate images.
    fn bounds_from_images<E: PositiveExponent>(
        self,
        left: &MultivariatePolynomial<F, E>,
        right: &MultivariatePolynomial<F, E>,
    ) -> SmallVec<[E; INLINED_EXPONENTS]> {
        let mut bounds = (0..left.nvars())
            .map(|_| E::zero())
            .collect::<SmallVec<[_; INLINED_EXPONENTS]>>();
        for ((variable, left_coefficients), right_coefficients) in self
            .retained_variables
            .into_iter()
            .zip(self.left_images)
            .zip(self.right_images)
        {
            let left_image = Self::image_polynomial(&self.ring, left, variable, left_coefficients);
            let right_image =
                Self::image_polynomial(&self.ring, right, variable, right_coefficients);
            bounds[variable] = left_image.univariate_gcd(&right_image).ldegree_max();
        }
        bounds
    }

    /// Computes all sampled GCD degree bounds, or returns `None` when a shared good sample point
    /// cannot be found quickly enough for the coefficient field.
    fn sample_bounds<E: PositiveExponent>(
        mut self,
        left: &MultivariatePolynomial<F, E>,
        right: &MultivariatePolynomial<F, E>,
    ) -> Option<SmallVec<[E; INLINED_EXPONENTS]>>
    where
        F: UniformlySampleableRing,
    {
        let mut rng = rand::rng();
        let mut fail_count = 0;
        loop {
            self.sample_points(&mut rng);
            self.fill_images(left, true);
            self.fill_images(right, false);
            if self.degrees_are_preserved() {
                return Some(self.bounds_from_images(left, right));
            }

            if let Some(size) = self.ring.size()
                && fail_count * 2 > size
            {
                return None;
            }
            fail_count += 1;
        }
    }
}

#[derive(Debug, PartialEq, Eq, Copy, Clone)]
enum GCDError {
    BadOriginalImage,
    BadCurrentImage,
}

/// Per-variable exponent bounds for one input to a multivariate GCD operation.
///
/// The bounds identify the monomial shift of the input, its degree after that
/// shift is removed, and which variables remain in the shifted polynomial.
#[derive(Debug, Clone, PartialEq, Eq)]
struct GcdInputMetadata<E: PositiveExponent> {
    variables: SmallVec<[GcdVariableMetadata<E>; INLINED_EXPONENTS]>,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
struct GcdVariableMetadata<E: PositiveExponent> {
    min_degree: E,
    max_degree: E,
}

impl<E: PositiveExponent> GcdInputMetadata<E> {
    fn scan<R: Ring>(polynomial: &MultivariatePolynomial<R, E>) -> Self {
        debug_assert!(!polynomial.is_zero());

        let mut variables: SmallVec<[GcdVariableMetadata<E>; INLINED_EXPONENTS]> = polynomial
            .exponents(0)
            .iter()
            .map(|exponent| GcdVariableMetadata {
                min_degree: *exponent,
                max_degree: *exponent,
            })
            .collect();
        for exponents in polynomial.exponents_iter().skip(1) {
            for (metadata, exponent) in variables.iter_mut().zip(exponents) {
                metadata.min_degree = metadata.min_degree.min(*exponent);
                metadata.max_degree = metadata.max_degree.max(*exponent);
            }
        }

        Self { variables }
    }

    #[inline]
    fn shifted_degree(&self, variable: usize) -> E {
        self.variables[variable].max_degree - self.variables[variable].min_degree
    }

    #[inline]
    fn occurs_after_shift(&self, variable: usize) -> bool {
        self.variables[variable].min_degree != self.variables[variable].max_degree
    }

    /// Removes the input's monomial factor from all of its terms.
    fn remove_monomial_shift<R: Ring>(
        &self,
        polynomial: &mut Cow<'_, MultivariatePolynomial<R, E>>,
    ) {
        if self
            .variables
            .iter()
            .all(|metadata| metadata.min_degree == E::zero())
        {
            return;
        }

        for exponents in polynomial.to_mut().exponents_iter_mut() {
            for (exponent, metadata) in exponents.iter_mut().zip(&self.variables) {
                *exponent = *exponent - metadata.min_degree;
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum HuMonaganAnchor {
    Left,
    Right,
}

#[derive(Debug, PartialEq, Eq, Copy, Clone)]
enum HuMonaganBivariateImageKind {
    GcdMultiple,
    CofactorMultiple,
}

enum HuMonaganBivariatePrimeResult<P> {
    Accepted {
        previous_reconstruction: P,
        samples_used: usize,
    },
    RetryWithNewImage,
    RetryWithNewKroneckerMap,
}

impl HuMonaganAnchor {
    /// Selects the smaller input whose cofactor is interpolated alongside the GCD.
    fn from_inputs<E: PositiveExponent>(
        left: &MultivariatePolynomial<IntegerRing, E>,
        right: &MultivariatePolynomial<IntegerRing, E>,
    ) -> Self {
        if left.nterms() <= right.nterms() {
            Self::Left
        } else {
            Self::Right
        }
    }

    /// Returns the anchored input first and the other GCD input second.
    fn order_inputs<'a, E: PositiveExponent>(
        self,
        left: &'a MultivariatePolynomial<IntegerRing, E>,
        right: &'a MultivariatePolynomial<IntegerRing, E>,
    ) -> (
        &'a MultivariatePolynomial<IntegerRing, E>,
        &'a MultivariatePolynomial<IntegerRing, E>,
    ) {
        match self {
            Self::Left => (left, right),
            Self::Right => (right, left),
        }
    }
}

/// Checks that Hu-Monagan has a main variable and at least two interpolation variables.
fn hu_monagan_has_minimum_geometry<E: PositiveExponent>(vars: &[usize], bounds: &[E]) -> bool {
    vars.len() >= 3
        && vars
            .first()
            .and_then(|variable| bounds.get(*variable))
            .is_some_and(|bound| *bound > E::zero())
        && bounds.get(vars[1]).is_some_and(|bound| *bound > E::zero())
        && bounds.get(vars[2]).is_some_and(|bound| *bound > E::zero())
}

/// Tests whether a variable order has sufficiently sparse interpolation geometry for Hu-Monagan.
fn hu_monagan_plan_is_applicable<E: PositiveExponent>(
    a: &MultivariatePolynomial<IntegerRing, E>,
    b: &MultivariatePolynomial<IntegerRing, E>,
    vars: &[usize],
    bounds: &[E],
    anchor: HuMonaganAnchor,
) -> bool {
    let (anchored_input, _) = anchor.order_inputs(a, b);
    hu_monagan_plan_is_applicable_with_degree(a, b, vars, bounds, |variable| {
        anchored_input.degree(variable)
    })
}

/// Tests Hu-Monagan interpolation geometry using degrees already known by GCD planning.
fn hu_monagan_plan_is_applicable_with_degrees<E: PositiveExponent>(
    a: &MultivariatePolynomial<IntegerRing, E>,
    b: &MultivariatePolynomial<IntegerRing, E>,
    vars: &[usize],
    bounds: &[E],
    anchored_degrees: &[E],
) -> bool {
    debug_assert_eq!(anchored_degrees.len(), a.nvars());
    debug_assert_eq!(a.nvars(), b.nvars());
    hu_monagan_plan_is_applicable_with_degree(a, b, vars, bounds, |variable| {
        anchored_degrees[variable]
    })
}

/// Tests Hu-Monagan interpolation geometry with a supplied anchored-input degree lookup.
fn hu_monagan_plan_is_applicable_with_degree<E, F>(
    a: &MultivariatePolynomial<IntegerRing, E>,
    b: &MultivariatePolynomial<IntegerRing, E>,
    vars: &[usize],
    bounds: &[E],
    mut anchored_degree: F,
) -> bool
where
    E: PositiveExponent,
    F: FnMut(usize) -> E,
{
    if !hu_monagan_has_minimum_geometry(vars, bounds) {
        return false;
    }

    let nterms = a.nterms() + b.nterms();
    const SPARSITY_MARGIN: u32 = 8;

    let mut box_size_u128 = Some(1u128);
    let mut cofactor_box_size_u128 = Some(1u128);
    for variable in vars.iter().copied().skip(1) {
        let bound = bounds[variable].to_u32();
        box_size_u128 = box_size_u128.and_then(|size| size.checked_mul(u128::from(bound) + 1));
        let cofactor_degree = anchored_degree(variable).to_u32().checked_sub(bound);
        cofactor_box_size_u128 = cofactor_box_size_u128
            .zip(cofactor_degree)
            .and_then(|(size, degree)| size.checked_mul(u128::from(degree) + 1));
    }
    if let (Some(box_size), Some(cofactor_box_size)) = (box_size_u128, cofactor_box_size_u128) {
        let largest_sparse_size = (box_size - 1) / u128::from(SPARSITY_MARGIN);
        return cofactor_box_size <= largest_sparse_size || nterms as u128 <= largest_sparse_size;
    }

    let mut box_size = Integer::from(1);
    let mut cofactor_box_size = Integer::from(1);
    for v in vars.iter().skip(1) {
        let bound = bounds[*v].to_u32();
        box_size *= bound + 1;
        cofactor_box_size *= Integer::from(anchored_degree(*v).to_u32()) - bound + 1;
    }

    cofactor_box_size * SPARSITY_MARGIN < box_size
        || Integer::from(nterms) * SPARSITY_MARGIN < box_size
}

fn should_use_hu_monagan_with_anchor<E: PositiveExponent>(
    a: &MultivariatePolynomial<IntegerRing, E>,
    b: &MultivariatePolynomial<IntegerRing, E>,
    vars: &[usize],
    bounds: &[E],
    anchor: HuMonaganAnchor,
) -> bool {
    vars.first() == Some(&0) && hu_monagan_plan_is_applicable(a, b, vars, bounds, anchor)
}

fn should_use_hu_monagan<E: PositiveExponent>(
    a: &MultivariatePolynomial<IntegerRing, E>,
    b: &MultivariatePolynomial<IntegerRing, E>,
    vars: &[usize],
    bounds: &[E],
) -> bool {
    should_use_hu_monagan_with_anchor(a, b, vars, bounds, HuMonaganAnchor::from_inputs(a, b))
}

/// Minimum row reduction that removes two levels from Hu's geometric sample schedule.
const HU_MONAGAN_MAIN_VARIABLE_ROW_REDUCTION: usize = 4;

/// Safety factor applied to the full input-box density admitted by bivariate Hu-Monagan.
const HU_MONAGAN_BIVARIATE_SPARSITY_MARGIN: u128 = 8;

/// Number of bivariate images computed before the first sparse reconstruction attempt.
const HU_MONAGAN_BIVARIATE_INITIAL_SAMPLES: usize = 4;

/// Number of modular images targeted when Hu-Monagan chooses a reconstruction prime size.
const HU_MONAGAN_TARGET_CRT_IMAGES: u64 = 8;

/// Additional equal reconstruction needed to certify that CRT coefficients have stabilized.
const HU_MONAGAN_CRT_STABILIZATION_IMAGES: u64 = 1;

/// Maximum projected support density admitted for the reconstructed GCD or cofactor.
const HU_MONAGAN_BIVARIATE_PROJECTION_MARGIN: u128 = 4;

/// Minimum projected interpolation work relative to the retained bivariate input box.
const HU_MONAGAN_BIVARIATE_IMAGE_AMORTIZATION_MARGIN: u128 = 2;

/// Maximum input-support ratio for evaluating both operands in every automatic bivariate image.
const HU_MONAGAN_BIVARIATE_INPUT_BALANCE_MARGIN: u128 = 2;

/// Scale used by FLINT's two-main-variable score to make large leading rows affect degree ties.
const HU_MONAGAN_BIVARIATE_LEADING_ROW_SCALE: u128 = 256;

/// Work limits used when bivariate Hu-Monagan is selected automatically.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct HuMonaganBivariateAutomaticBudget {
    sample_limit: usize,
    prime_attempt_limit: usize,
}

/// Selects the two main variables from their input degrees and leading-row sizes.
fn hu_monagan_bivariate_main_variables<E: PositiveExponent>(
    variables: &[usize],
    left_degrees: &[E],
    right_degrees: &[E],
    left_leading_rows: &[usize],
    right_leading_rows: &[usize],
) -> Option<[usize; 2]> {
    let mut candidates: SmallVec<[_; INLINED_EXPONENTS]> = variables
        .iter()
        .copied()
        .filter(|variable| {
            *variable < left_degrees.len()
                && *variable < right_degrees.len()
                && *variable < left_leading_rows.len()
                && *variable < right_leading_rows.len()
        })
        .collect();
    if candidates.len() != variables.len() || candidates.len() < 2 {
        return None;
    }

    candidates.sort_unstable_by_key(|variable| {
        let degree = left_degrees[*variable]
            .max(right_degrees[*variable])
            .to_u32();
        let leading_row = left_leading_rows[*variable].min(right_leading_rows[*variable]);
        (
            u128::from(degree) + leading_row as u128 / HU_MONAGAN_BIVARIATE_LEADING_ROW_SCALE,
            *variable,
        )
    });
    Some([candidates[0], candidates[1]])
}

/// Counts terms on the maximum exponent row of every requested variable.
fn hu_monagan_leading_row_counts<E: PositiveExponent>(
    polynomial: &MultivariatePolynomial<IntegerRing, E>,
    variables: &[usize],
    degrees: &[E],
) -> Option<SmallVec<[usize; INLINED_EXPONENTS]>> {
    if degrees.len() != polynomial.nvars()
        || variables
            .iter()
            .any(|variable| *variable >= polynomial.nvars())
    {
        return None;
    }

    let mut counts = smallvec![0usize; polynomial.nvars()];
    for exponents in polynomial.exponents_iter() {
        for variable in variables.iter().copied() {
            if exponents[variable] == degrees[variable] {
                counts[variable] += 1;
            }
        }
    }
    Some(counts)
}

/// Plans a bivariate Hu-Monagan GCD from normalized input geometry.
struct HuMonaganBivariatePlanningContext<'a, E: PositiveExponent> {
    left: &'a MultivariatePolynomial<IntegerRing, E>,
    right: &'a MultivariatePolynomial<IntegerRing, E>,
    variables: &'a [usize],
    bounds: &'a [E],
    left_degrees: &'a [E],
    right_degrees: &'a [E],
}

impl<'a, E: PositiveExponent> HuMonaganBivariatePlanningContext<'a, E> {
    /// Uses degrees already computed by generic GCD preprocessing.
    fn new_with_degrees(
        left: &'a MultivariatePolynomial<IntegerRing, E>,
        right: &'a MultivariatePolynomial<IntegerRing, E>,
        variables: &'a [usize],
        bounds: &'a [E],
        left_degrees: &'a [E],
        right_degrees: &'a [E],
    ) -> Self {
        Self {
            left,
            right,
            variables,
            bounds,
            left_degrees,
            right_degrees,
        }
    }

    /// Chooses the two main variables using exact leading-row counts.
    fn main_variables(&self) -> Option<[usize; 2]> {
        let left_leading_rows =
            hu_monagan_leading_row_counts(self.left, self.variables, self.left_degrees)?;
        let right_leading_rows =
            hu_monagan_leading_row_counts(self.right, self.variables, self.right_degrees)?;
        hu_monagan_bivariate_main_variables(
            self.variables,
            self.left_degrees,
            self.right_degrees,
            &left_leading_rows,
            &right_leading_rows,
        )
    }

    /// Checks the bivariate interpolation geometry and derives automatic work limits.
    fn automatic_budget(
        &self,
        main_variables: [usize; 2],
    ) -> Option<HuMonaganBivariateAutomaticBudget> {
        if self.variables.len() < 3
            || self.bounds.len() != self.left.nvars()
            || self.left_degrees.len() != self.left.nvars()
            || self.right_degrees.len() != self.right.nvars()
            || self.left.nvars() != self.right.nvars()
            || main_variables[0] == main_variables[1]
            || main_variables
                .iter()
                .any(|variable| !self.variables.contains(variable))
            || main_variables
                .iter()
                .any(|variable| self.bounds[*variable] == E::zero())
        {
            return None;
        }

        let checked_box = |degrees: &[E]| {
            self.variables
                .iter()
                .copied()
                .try_fold(1u128, |size, variable| {
                    size.checked_mul(u128::from(degrees[variable].to_u32()) + 1)
                })
        };
        let left_box = checked_box(self.left_degrees)?;
        let right_box = checked_box(self.right_degrees)?;
        let density_sum = (self.left.nterms() as u128)
            .checked_mul(right_box)
            .and_then(|left| {
                (self.right.nterms() as u128)
                    .checked_mul(left_box)
                    .and_then(|right| left.checked_add(right))
            })?;
        let density_lhs = density_sum
            .checked_mul(self.variables.len() as u128)
            .and_then(|value| value.checked_mul(HU_MONAGAN_BIVARIATE_SPARSITY_MARGIN))?;
        let density_rhs = left_box.checked_mul(right_box)?;
        if density_lhs > density_rhs {
            return None;
        }

        let pair_area = main_variables
            .iter()
            .copied()
            .try_fold(1u128, |size, variable| {
                let degree = self.left_degrees[variable]
                    .max(self.right_degrees[variable])
                    .to_u32();
                size.checked_mul(u128::from(degree) + 1)
            })?;
        let minimum_image_work =
            pair_area.checked_mul(HU_MONAGAN_BIVARIATE_INITIAL_SAMPLES as u128)?;
        let input_terms = (self.left.nterms() as u128).checked_add(self.right.nterms() as u128)?;
        if minimum_image_work > input_terms {
            return None;
        }
        let smaller_input_terms = self.left.nterms().min(self.right.nterms()) as u128;
        let larger_input_terms = self.left.nterms().max(self.right.nterms()) as u128;
        // A much smaller operand gives one-main-variable Hu a cheap cofactor target; bivariate Hu
        // would still evaluate the larger operand and compute a bivariate GCD at every sample.
        if larger_input_terms
            > smaller_input_terms.checked_mul(HU_MONAGAN_BIVARIATE_INPUT_BALANCE_MARGIN)?
        {
            return None;
        }

        let mut kronecker_range = 1u64;
        let mut gcd_projection = 1u128;
        let mut left_cofactor_projection = 1u128;
        let mut right_cofactor_projection = 1u128;
        for variable in self.variables.iter().copied() {
            if main_variables.contains(&variable) {
                continue;
            }

            let bound = self.bounds[variable].to_u32();
            let left_degree = self.left_degrees[variable].to_u32();
            let right_degree = self.right_degrees[variable].to_u32();
            let left_cofactor_degree = left_degree.checked_sub(bound)?;
            let right_cofactor_degree = right_degree.checked_sub(bound)?;
            let radix = left_degree.max(right_degree).max(bound).checked_add(1)?;
            kronecker_range = kronecker_range.checked_mul(u64::from(radix))?;
            gcd_projection = gcd_projection.checked_mul(u128::from(bound) + 1)?;
            left_cofactor_projection =
                left_cofactor_projection.checked_mul(u128::from(left_cofactor_degree) + 1)?;
            right_cofactor_projection =
                right_cofactor_projection.checked_mul(u128::from(right_cofactor_degree) + 1)?;
        }

        let interpolation_bound = kronecker_range.checked_mul(2)?;
        if SMOOTH_PRIMES
            .last()
            .is_none_or(|prime| interpolation_bound > prime.0)
        {
            return None;
        }

        let left_target = gcd_projection.min(left_cofactor_projection);
        let right_target = gcd_projection.min(right_cofactor_projection);
        let projected_target = match self.left.nterms().cmp(&self.right.nterms()) {
            Ordering::Less => left_target,
            Ordering::Greater => right_target,
            Ordering::Equal => left_target.max(right_target),
        };
        // A bivariate GCD is paid for at every sample. When its retained degree box is much larger
        // than the complete projected interpolation target, ordinary sparse Zippel has too little
        // interpolation work for that per-image cost to be amortized.
        if projected_target.checked_mul(HU_MONAGAN_BIVARIATE_IMAGE_AMORTIZATION_MARGIN)? < pair_area
        {
            return None;
        }
        let projected_work =
            projected_target.checked_mul(HU_MONAGAN_BIVARIATE_PROJECTION_MARGIN)?;
        if projected_work > u128::from(kronecker_range) {
            return None;
        }

        let sample_limit = projected_target
            .checked_add(1)?
            .checked_mul(2)?
            .max(HU_MONAGAN_BIVARIATE_INITIAL_SAMPLES as u128);
        // Cap the projected number of sampled images by the combined input support. The support
        // learned from the first accepted image normally lowers this limit for later primes.
        if sample_limit > input_terms {
            return None;
        }
        let sample_limit = usize::try_from(sample_limit).ok()?;

        let failed_image_allowance = (input_terms / minimum_image_work).max(1);
        let prime_attempt_limit = failed_image_allowance
            .checked_add(u128::from(HU_MONAGAN_TARGET_CRT_IMAGES))?
            .checked_add(u128::from(HU_MONAGAN_CRT_STABILIZATION_IMAGES))?;
        let prime_attempt_limit = usize::try_from(prime_attempt_limit).ok()?;

        Some(HuMonaganBivariateAutomaticBudget {
            sample_limit,
            prime_attempt_limit,
        })
    }

    /// Reports whether the selector admits this main-variable pair.
    #[cfg(test)]
    fn is_applicable(&self, main_variables: [usize; 2]) -> bool {
        self.automatic_budget(main_variables).is_some()
    }

    /// Permutes an admitted pair into the first two coordinates.
    fn prepare(&self) -> Option<PreparedHuMonaganBivariateGcd<E>> {
        let main_variables = self.main_variables()?;
        let budget = self.automatic_budget(main_variables)?;

        let mut order: SmallVec<[_; INLINED_EXPONENTS]> =
            SmallVec::with_capacity(self.left.nvars());
        order.extend(main_variables);
        order.extend(
            self.variables
                .iter()
                .copied()
                .filter(|variable| !main_variables.contains(variable)),
        );
        for variable in 0..self.left.nvars() {
            if !order.contains(&variable) {
                order.push(variable);
            }
        }
        if order.len() != self.left.nvars() {
            return None;
        }

        let left = self.left.rearrange_impl(&order, false, false);
        let right = self.right.rearrange_impl(&order, false, false);
        let mut bounds: SmallVec<[_; INLINED_EXPONENTS]> = smallvec![E::zero(); self.bounds.len()];
        for (new_variable, old_variable) in order.iter().copied().enumerate() {
            bounds[new_variable] = self.bounds[old_variable];
        }

        Some(PreparedHuMonaganBivariateGcd {
            left,
            right,
            bounds,
            order,
            budget,
        })
    }
}

/// Plans the main-variable change for one Hu-Monagan GCD operation.
struct HuMonaganPlanningContext<'a, E: PositiveExponent> {
    left: &'a MultivariatePolynomial<IntegerRing, E>,
    right: &'a MultivariatePolynomial<IntegerRing, E>,
    variables: &'a [usize],
    bounds: &'a [E],
    anchor: HuMonaganAnchor,
    anchored_degrees: SmallVec<[E; INLINED_EXPONENTS]>,
    other_degrees: SmallVec<[E; INLINED_EXPONENTS]>,
    maximum_row_supports: SmallVec<[usize; INLINED_EXPONENTS]>,
}

impl<'a, E: PositiveExponent> HuMonaganPlanningContext<'a, E> {
    /// Computes the input degrees and coefficient-row supports used by the plan.
    #[cfg(test)]
    fn new(
        left: &'a MultivariatePolynomial<IntegerRing, E>,
        right: &'a MultivariatePolynomial<IntegerRing, E>,
        variables: &'a [usize],
        bounds: &'a [E],
        anchor: HuMonaganAnchor,
    ) -> Self {
        let left_degrees = polynomial_degrees(left);
        let right_degrees = polynomial_degrees(right);
        Self::new_with_degrees(
            left,
            right,
            variables,
            bounds,
            anchor,
            &left_degrees,
            &right_degrees,
        )
    }

    /// Computes coefficient-row supports using degrees from the generic GCD input scan.
    fn new_with_degrees(
        left: &'a MultivariatePolynomial<IntegerRing, E>,
        right: &'a MultivariatePolynomial<IntegerRing, E>,
        variables: &'a [usize],
        bounds: &'a [E],
        anchor: HuMonaganAnchor,
        left_degrees: &[E],
        right_degrees: &[E],
    ) -> Self {
        debug_assert_eq!(left_degrees.len(), left.nvars());
        debug_assert_eq!(right_degrees.len(), right.nvars());
        let (anchored_input, _) = anchor.order_inputs(left, right);
        let (anchored_degrees, other_degrees) = match anchor {
            HuMonaganAnchor::Left => (left_degrees, right_degrees),
            HuMonaganAnchor::Right => (right_degrees, left_degrees),
        };
        let anchored_degrees: SmallVec<[E; INLINED_EXPONENTS]> =
            anchored_degrees.iter().copied().collect();
        let other_degrees: SmallVec<[E; INLINED_EXPONENTS]> =
            other_degrees.iter().copied().collect();

        // `usize::MAX` marks variables whose row support is already proven too large.
        let mut maximum_row_supports: SmallVec<[usize; INLINED_EXPONENTS]> =
            smallvec![usize::MAX; anchored_input.nvars()];
        if let Some(current_variable) = variables.first().copied() {
            let current_support = maximum_coefficient_row_support_bounded(
                anchored_input,
                current_variable,
                usize::MAX,
            )
            .unwrap();
            maximum_row_supports[current_variable] = current_support;
            let maximum_candidate_support =
                current_support / HU_MONAGAN_MAIN_VARIABLE_ROW_REDUCTION;

            if maximum_candidate_support > 0 {
                let current_image_work = hu_monagan_main_image_work(
                    &anchored_degrees,
                    &other_degrees,
                    current_variable,
                    current_support,
                );
                let current_range = hu_monagan_kronecker_range(
                    variables,
                    bounds,
                    &anchored_degrees,
                    &other_degrees,
                    current_variable,
                );
                let maximum_modulus = SMOOTH_PRIMES.last().map(|prime| prime.0);

                for variable in variables.iter().copied().skip(1) {
                    if bounds[variable] == E::zero() {
                        continue;
                    }

                    // With degree d, N terms occupy at most d + 1 exponent rows, so the
                    // pigeonhole principle gives a lower bound on the largest row.
                    let row_count = u128::from(anchored_degrees[variable].to_u32()) + 1;
                    let minimum_support = (anchored_input.nterms() as u128).div_ceil(row_count);
                    if minimum_support > maximum_candidate_support as u128
                        || hu_monagan_main_image_work(
                            &anchored_degrees,
                            &other_degrees,
                            variable,
                            minimum_support as usize,
                        ) > current_image_work
                    {
                        continue;
                    }

                    let range_is_feasible = hu_monagan_kronecker_range(
                        variables,
                        bounds,
                        &anchored_degrees,
                        &other_degrees,
                        variable,
                    )
                    .is_some_and(|candidate_range| {
                        current_range.is_none_or(|range| candidate_range <= range)
                            && candidate_range.checked_mul(2).is_some_and(|bound| {
                                maximum_modulus.is_some_and(|modulus| bound <= modulus)
                            })
                    });
                    if !range_is_feasible {
                        continue;
                    }

                    if let Some(support) = maximum_coefficient_row_support_bounded(
                        anchored_input,
                        variable,
                        maximum_candidate_support,
                    ) {
                        maximum_row_supports[variable] = support;
                    }
                }
            }
        }

        Self {
            left,
            right,
            variables,
            bounds,
            anchor,
            anchored_degrees,
            other_degrees,
            maximum_row_supports,
        }
    }

    /// Orders the active variables with `main_variable` first and the interpolation variables by
    /// descending GCD degree bound.
    fn variable_order(&self, main_variable: usize) -> SmallVec<[usize; INLINED_EXPONENTS]> {
        let mut order: SmallVec<[_; INLINED_EXPONENTS]> = self.variables.iter().copied().collect();
        let main_index = order
            .iter()
            .position(|variable| *variable == main_variable)
            .expect("Hu main variable is active");
        order.swap(0, main_index);
        order[1..].sort_by(|left, right| self.bounds[*right].cmp(&self.bounds[*left]));
        order
    }

    /// Estimates the univariate image work for one main variable.
    fn main_image_work(&self, variable: usize) -> u128 {
        hu_monagan_main_image_work(
            &self.anchored_degrees,
            &self.other_degrees,
            variable,
            self.maximum_row_supports[variable],
        )
    }

    /// Returns the mixed-radix range used to encode all variables except the main variable.
    fn kronecker_range(&self, main_variable: usize) -> Option<u64> {
        hu_monagan_kronecker_range(
            self.variables,
            self.bounds,
            &self.anchored_degrees,
            &self.other_degrees,
            main_variable,
        )
    }

    /// Selects a main variable with a substantially smaller row and a strictly smaller
    /// mixed-radix interpolation range.
    fn alternative_main_variable(&self) -> Option<usize> {
        let current_variable = *self.variables.first()?;
        let current_support = self.maximum_row_supports[current_variable];
        let maximum_candidate_support = current_support / HU_MONAGAN_MAIN_VARIABLE_ROW_REDUCTION;
        let current_image_work = self.main_image_work(current_variable);
        let current_range = self.kronecker_range(current_variable);
        let maximum_modulus = SMOOTH_PRIMES.last()?.0;

        self.variables
            .iter()
            .copied()
            .filter(|variable| {
                *variable != current_variable
                    && self.bounds[*variable] > E::zero()
                    && self.maximum_row_supports[*variable] <= maximum_candidate_support
                    && self.main_image_work(*variable) <= current_image_work
            })
            .filter(|variable| {
                self.kronecker_range(*variable)
                    .is_some_and(|candidate_range| {
                        current_range.is_none_or(|range| candidate_range < range)
                            && candidate_range
                                .checked_mul(2)
                                .is_some_and(|bound| bound <= maximum_modulus)
                    })
            })
            .min_by_key(|variable| self.maximum_row_supports[*variable])
    }

    /// Extracts content in the selected main variable and prepares the permuted Hu inputs.
    fn prepare(&self, main_variable: usize) -> Option<PreparedHuMonaganGcd<E>> {
        let left_content = self.left.univariate_content(main_variable);
        let right_content = self.right.univariate_content(main_variable);
        let content = left_content.gcd(&right_content);

        let left_primitive = if left_content.is_one() {
            Cow::Borrowed(self.left)
        } else {
            Cow::Owned(self.left / &left_content)
        };
        let right_primitive = if right_content.is_one() {
            Cow::Borrowed(self.right)
        } else {
            Cow::Owned(self.right / &right_content)
        };

        let order = self.variable_order(main_variable);
        let left = left_primitive.rearrange_impl(&order, false, false);
        let right = right_primitive.rearrange_impl(&order, false, false);
        let mut bounds: SmallVec<[_; INLINED_EXPONENTS]> = smallvec![E::zero(); self.bounds.len()];
        for (new_variable, old_variable) in order.iter().copied().enumerate() {
            bounds[new_variable] = self.bounds[old_variable];
        }
        let variables = bounds
            .iter()
            .enumerate()
            .filter_map(|(variable, bound)| (*bound > E::zero()).then_some(variable))
            .collect::<SmallVec<[_; INLINED_EXPONENTS]>>();
        if variables.len() < 3 || variables.first() != Some(&0) {
            return None;
        }

        let (anchored_input, _) = self.anchor.order_inputs(&left, &right);
        let selected_support = maximum_coefficient_row_support(anchored_input, 0);
        // Candidate content can change its row geometry. Retain the plan only if the selected
        // primitive input still has the required advantage over the original current row.
        if selected_support
            > self.maximum_row_supports[self.variables[0]] / HU_MONAGAN_MAIN_VARIABLE_ROW_REDUCTION
        {
            return None;
        }

        Some(PreparedHuMonaganGcd {
            left,
            right,
            bounds,
            order,
            content,
            anchor: self.anchor,
        })
    }
}

/// Estimates the cost of the univariate images for one main variable.
fn hu_monagan_main_image_work<E: PositiveExponent>(
    anchored_degrees: &[E],
    other_degrees: &[E],
    variable: usize,
    row_support: usize,
) -> u128 {
    let degree_span = u128::from(anchored_degrees[variable].to_u32())
        + u128::from(other_degrees[variable].to_u32())
        + 2;
    degree_span * row_support as u128
}

/// Returns the mixed-radix range for every active variable except `main_variable`.
fn hu_monagan_kronecker_range<E: PositiveExponent>(
    variables: &[usize],
    bounds: &[E],
    anchored_degrees: &[E],
    other_degrees: &[E],
    main_variable: usize,
) -> Option<u64> {
    let mut range = 1u64;
    for variable in variables.iter().copied() {
        if variable == main_variable {
            continue;
        }

        let radix = anchored_degrees[variable]
            .max(other_degrees[variable])
            .max(bounds[variable])
            .to_u32()
            .checked_add(1)?;
        range = range.checked_mul(u64::from(radix))?;
    }
    Some(range)
}

/// Returns the largest number of terms that share one exponent in `variable`.
fn maximum_coefficient_row_support<E: PositiveExponent>(
    polynomial: &MultivariatePolynomial<IntegerRing, E>,
    variable: usize,
) -> usize {
    maximum_coefficient_row_support_bounded(polynomial, variable, usize::MAX).unwrap()
}

/// Returns the largest row, or `None` as soon as one exponent row exceeds `maximum` terms.
fn maximum_coefficient_row_support_bounded<E: PositiveExponent>(
    polynomial: &MultivariatePolynomial<IntegerRing, E>,
    variable: usize,
    maximum: usize,
) -> Option<usize> {
    let mut rows = CoefficientRowCounter::default();
    for exponents in polynomial.exponents_iter() {
        if rows.increment(exponents[variable].to_u32(), polynomial.nterms()) > maximum {
            return None;
        }
    }
    Some(rows.largest)
}

/// Counts low exponent indices densely and switches to a map when the dense span would exceed the
/// polynomial's term count.
#[derive(Default)]
struct CoefficientRowCounter {
    dense: Vec<usize>,
    sparse: Option<HashMap<u32, usize>>,
    largest: usize,
}

impl CoefficientRowCounter {
    /// Increments one exponent row while keeping the number of stored counters O(term count).
    fn increment(&mut self, exponent: u32, term_count: usize) -> usize {
        let count = if let Some(sparse) = &mut self.sparse {
            sparse.entry(exponent).or_insert(0)
        } else if let Ok(index) = usize::try_from(exponent)
            && index < term_count
        {
            if self.dense.len() <= index {
                self.dense.resize(index + 1, 0);
            }
            &mut self.dense[index]
        } else {
            let mut sparse = HashMap::<u32, usize>::default();
            for (index, count) in std::mem::take(&mut self.dense).into_iter().enumerate() {
                if count != 0 {
                    sparse.insert(index as u32, count);
                }
            }
            self.sparse = Some(sparse);
            self.sparse.as_mut().unwrap().entry(exponent).or_insert(0)
        };
        *count += 1;
        self.largest = self.largest.max(*count);
        *count
    }
}

/// Computes every variable degree in one traversal of the exponent matrix.
#[cfg(test)]
fn polynomial_degrees<E: PositiveExponent>(
    polynomial: &MultivariatePolynomial<IntegerRing, E>,
) -> SmallVec<[E; INLINED_EXPONENTS]> {
    let mut degrees: SmallVec<[E; INLINED_EXPONENTS]> = smallvec![E::zero(); polynomial.nvars()];
    for exponents in polynomial.exponents_iter() {
        for (degree, exponent) in degrees.iter_mut().zip(exponents) {
            *degree = (*degree).max(*exponent);
        }
    }
    degrees
}

/// Primitive, permuted inputs for one Hu-Monagan main-variable plan.
struct PreparedHuMonaganGcd<E: PositiveExponent> {
    left: MultivariatePolynomial<IntegerRing, E>,
    right: MultivariatePolynomial<IntegerRing, E>,
    bounds: SmallVec<[E; INLINED_EXPONENTS]>,
    order: SmallVec<[usize; INLINED_EXPONENTS]>,
    content: MultivariatePolynomial<IntegerRing, E>,
    anchor: HuMonaganAnchor,
}

impl<E: PositiveExponent> PreparedHuMonaganGcd<E> {
    /// Runs Hu in the selected coordinates, restores the original variables, and restores content.
    fn run(self) -> Option<MultivariatePolynomial<IntegerRing, E>> {
        let mut gcd = self.left.gcd_hu_monagan_with_preapproved_plan(
            &self.right,
            &self.bounds,
            self.anchor,
        )?;
        gcd = gcd.rearrange_impl(&self.order, true, false);
        if !self.content.is_one() {
            gcd = gcd * &self.content;
        }
        Some(<IntegerRing as PolynomialGCD<E>>::normalize(gcd))
    }
}

/// Inputs and coordinate map for an admitted bivariate Hu-Monagan GCD.
struct PreparedHuMonaganBivariateGcd<E: PositiveExponent> {
    left: MultivariatePolynomial<IntegerRing, E>,
    right: MultivariatePolynomial<IntegerRing, E>,
    bounds: SmallVec<[E; INLINED_EXPONENTS]>,
    order: SmallVec<[usize; INLINED_EXPONENTS]>,
    budget: HuMonaganBivariateAutomaticBudget,
}

impl<E: PositiveExponent> PreparedHuMonaganBivariateGcd<E> {
    /// Runs bivariate Hu-Monagan and restores the original coordinate order.
    fn run(self) -> Option<MultivariatePolynomial<IntegerRing, E>> {
        let mut gcd = self.left.gcd_hu_monagan_bivariate_with_budget(
            &self.right,
            &self.bounds,
            Some(self.budget),
        )?;
        gcd = gcd.rearrange_impl(&self.order, true, false);
        Some(<IntegerRing as PolynomialGCD<E>>::normalize(gcd))
    }
}

/// Returns the minimum modulus for a Hu-Monagan interpolation image.
///
/// The Kronecker range bound keeps the encoded exponents distinct in the
/// multiplicative group. When twice the largest input coefficient fits below
/// `2^32`, the same modulus also preserves its symmetric integer
/// representative. Larger coefficients are reconstructed by CRT; the
/// coefficient-height bound chooses word primes large enough to target at
/// most eight images without exceeding the usable `u64` field range.
fn hu_monagan_prime_lower_bound(
    kronecker_range: u64,
    delta: u32,
    twice_largest_coefficient: &Integer,
) -> u64 {
    let interpolation_bound = kronecker_range.saturating_mul(2u64.saturating_pow(delta));
    if twice_largest_coefficient < &(1i64 << 32) {
        interpolation_bound.max(twice_largest_coefficient.to_u64().unwrap())
    } else {
        const MAX_TARGET_PRIME_BITS: u64 = 63;
        let target_prime_bits = twice_largest_coefficient
            .significant_bits()
            .div_ceil(HU_MONAGAN_TARGET_CRT_IMAGES)
            .min(MAX_TARGET_PRIME_BITS);
        let coefficient_height_bound = 1u64 << target_prime_bits;
        interpolation_bound.max(coefficient_height_bound)
    }
}

/// Mixed-radix Kronecker map used to encode the variables sampled by Hu-Monagan interpolation.
///
/// If the active radices are `r_s, ..., r_n`, the evaluation powers are
/// `r_s, r_s r_(s+1), ...`, and an exponent vector is encoded as
/// `e_s + r_s e_(s+1) + ...`. Interpolation recovers that encoded exponent as a `u64`; `decode`
/// expands it directly into the polynomial's exponent type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HuMonaganKroneckerMap {
    start_index: usize,
    radices: Vec<u32>,
    powers: Vec<u64>,
    range: u64,
}

impl HuMonaganKroneckerMap {
    pub(crate) fn new(radices: &[u32], start_index: usize) -> Option<Self> {
        let radices = radices.get(start_index..)?;
        let mut product = 1u64;
        let mut powers = Vec::with_capacity(radices.len());
        for radix in radices {
            if *radix == 0 {
                return None;
            }
            product = product.checked_mul(*radix as u64)?;
            powers.push(product);
        }

        Some(Self {
            start_index,
            radices: radices.to_vec(),
            powers,
            range: product,
        })
    }

    pub(crate) fn powers(&self) -> &[u64] {
        &self.powers
    }

    pub(crate) fn range(&self) -> u64 {
        self.range
    }

    pub(crate) fn decode<E: PositiveExponent>(
        &self,
        mut encoded: u64,
        exponents: &mut [E],
    ) -> Option<()> {
        if encoded >= self.range {
            return None;
        }

        let decoded = exponents.get_mut(self.start_index..)?;
        if decoded.len() != self.radices.len() {
            return None;
        }

        for (exponent, radix) in decoded.iter_mut().zip(&self.radices) {
            *exponent = E::from_u32((encoded % *radix as u64) as u32);
            encoded /= *radix as u64;
        }

        (encoded == 0).then_some(())
    }
}

trait ModularGcdWorkspace: FiniteFieldWorkspace + WordCrt {
    fn first_prime() -> u64;
}

/// Use 64-bit modular images once the reconstruction scale or input coefficient height is large
/// enough that halving the number of CRT images outweighs the slower arithmetic in each image.
#[cfg(not(feature = "binary_size"))]
const U64_ZIPPEL_HEIGHT_BITS: u64 = 512;

/// Returns whether any coefficient reaches the given significant-bit threshold.
#[cfg(not(feature = "binary_size"))]
#[inline]
fn has_coefficient_with_bits<E: PositiveExponent>(
    polynomial: &MultivariatePolynomial<IntegerRing, E>,
    bits: u64,
) -> bool {
    polynomial
        .coefficients
        .iter()
        .any(|coefficient| coefficient.significant_bits() >= bits)
}

/// Selects 64-bit modular images when the GCD scale or both input coefficient heights predict a
/// long CRT reconstruction.
#[cfg(not(feature = "binary_size"))]
#[inline]
fn should_use_u64_zippel<E: PositiveExponent>(
    a: &MultivariatePolynomial<IntegerRing, E>,
    b: &MultivariatePolynomial<IntegerRing, E>,
    gamma: &Integer,
) -> bool {
    gamma.significant_bits() >= U64_ZIPPEL_HEIGHT_BITS
        || (has_coefficient_with_bits(a, U64_ZIPPEL_HEIGHT_BITS)
            && has_coefficient_with_bits(b, U64_ZIPPEL_HEIGHT_BITS))
}

impl ModularGcdWorkspace for u32 {
    fn first_prime() -> u64 {
        u32::get_large_prime() as u64
    }
}

/// Consecutive 64-bit primes used for univariate modular reconstruction before searching for
/// further primes.
const UNIVARIATE_U64_MODULAR_GCD_PRIMES: &[u64] = &[
    18_346_744_073_709_552_031,
    18_346_744_073_709_552_043,
    18_346_744_073_709_552_047,
    18_346_744_073_709_552_049,
    18_346_744_073_709_552_353,
    18_346_744_073_709_552_491,
    18_346_744_073_709_552_521,
    18_346_744_073_709_552_601,
    18_346_744_073_709_552_673,
    18_346_744_073_709_552_691,
    18_346_744_073_709_552_701,
    18_346_744_073_709_552_811,
    18_346_744_073_709_552_829,
    18_346_744_073_709_552_841,
    18_346_744_073_709_552_857,
    18_346_744_073_709_552_863,
    18_346_744_073_709_552_923,
    18_346_744_073_709_552_929,
    18_346_744_073_709_552_973,
    18_346_744_073_709_552_989,
    18_346_744_073_709_553_009,
    18_346_744_073_709_553_133,
    18_346_744_073_709_553_169,
    18_346_744_073_709_553_171,
    18_346_744_073_709_553_199,
    18_346_744_073_709_553_253,
    18_346_744_073_709_553_309,
    18_346_744_073_709_553_321,
    18_346_744_073_709_553_331,
    18_346_744_073_709_553_417,
    18_346_744_073_709_553_451,
    18_346_744_073_709_553_459,
];

impl ModularGcdWorkspace for u64 {
    fn first_prime() -> u64 {
        UNIVARIATE_U64_MODULAR_GCD_PRIMES[0]
    }
}

/// Discrete logarithms used to decode Hu-Monagan's Kronecker exponents.
trait HuMonaganDiscreteLog<UField: FiniteFieldWorkspace> {
    fn discrete_log(&self, value: &FiniteFieldElement<UField>) -> u64;
}

impl HuMonaganDiscreteLog<u32> for ZpDiscreteLogContext<'_> {
    fn discrete_log(&self, value: &FiniteFieldElement<u32>) -> u64 {
        self.discrete_log(value)
    }
}

impl HuMonaganDiscreteLog<u64> for Zp64DiscreteLogContext<'_> {
    fn discrete_log(&self, value: &FiniteFieldElement<u64>) -> u64 {
        self.discrete_log(value)
    }
}

/// Fixed-width prime words supported by bivariate Hu-Monagan interpolation.
trait HuMonaganWorkspace: ModularGcdWorkspace {
    type DiscreteLogContext<'a>: HuMonaganDiscreteLog<Self>
    where
        Self: 'a;

    fn discrete_log_context<'a>(
        field: &'a FiniteField<Self>,
        base: &FiniteFieldElement<Self>,
        totient: u64,
        totient_primes: &[(u64, u32)],
    ) -> Self::DiscreteLogContext<'a>
    where
        FiniteField<Self>: FiniteFieldCore<Self> + Set<Element = FiniteFieldElement<Self>>;
}

impl HuMonaganWorkspace for u32 {
    type DiscreteLogContext<'a> = ZpDiscreteLogContext<'a>;

    fn discrete_log_context<'a>(
        field: &'a Zp,
        base: &FiniteFieldElement<u32>,
        totient: u64,
        totient_primes: &[(u64, u32)],
    ) -> Self::DiscreteLogContext<'a> {
        ZpDiscreteLogContext::new(field, base, totient, totient_primes)
    }
}

impl HuMonaganWorkspace for u64 {
    type DiscreteLogContext<'a> = Zp64DiscreteLogContext<'a>;

    fn discrete_log_context<'a>(
        field: &'a Zp64,
        base: &FiniteFieldElement<u64>,
        totient: u64,
        totient_primes: &[(u64, u32)],
    ) -> Self::DiscreteLogContext<'a> {
        Zp64DiscreteLogContext::new(field, base, totient, totient_primes)
    }
}

/// Yields prevalidated primes for univariate modular reconstruction, discovering further primes
/// after the fixed sequence is exhausted.
fn univariate_modular_gcd_prime_iterator() -> impl Iterator<Item = u64> {
    let last = *UNIVARIATE_U64_MODULAR_GCD_PRIMES
        .last()
        .expect("univariate modular GCD prime table must not be empty");
    UNIVARIATE_U64_MODULAR_GCD_PRIMES
        .iter()
        .copied()
        .chain(PrimeIteratorU64::new(last))
}

/// Yields a known modular GCD prime first, followed by its consecutive successors.
struct ModularGcdPrimeIterator {
    first: Option<u64>,
    successors: PrimeIteratorU64,
}

impl ModularGcdPrimeIterator {
    fn for_workspace<UField: ModularGcdWorkspace>() -> Self {
        let first = UField::first_prime();
        Self {
            first: Some(first),
            successors: PrimeIteratorU64::new(first),
        }
    }
}

impl Iterator for ModularGcdPrimeIterator {
    type Item = u64;

    fn next(&mut self) -> Option<Self::Item> {
        self.first.take().or_else(|| self.successors.next())
    }
}

fn modular_gcd_prime_iterator() -> ModularGcdPrimeIterator {
    ModularGcdPrimeIterator::for_workspace::<ModularGcdFieldWorkspace>()
}

fn next_modular_gcd_prime(
    primes: &mut ModularGcdPrimeIterator,
    context: &str,
) -> ModularGcdFieldWorkspace {
    let Some(p) = primes.next().and_then(|p| {
        <ModularGcdFieldWorkspace as FiniteFieldWorkspace>::try_from_integer(p.into())
    }) else {
        panic!("Ran out of primes for {context}");
    };
    p
}

impl<R: Ring, E: PositiveExponent> MultivariatePolynomial<R, E> {
    /// Evaluation of the exponents by filling in the variables
    #[inline(always)]
    pub(crate) fn evaluate_exponents(
        &self,
        r: &[(usize, R::Element)],
        cache: &mut [Vec<R::Element>],
    ) -> Vec<R::Element> {
        let mut eval = vec![self.ring().one(); self.nterms()];
        for (c, t) in eval.iter_mut().zip(self) {
            // evaluate each exponent
            for (n, v) in r {
                let exp = t.exponents[*n].to_u32() as usize;
                if exp > 0 {
                    if exp < cache[*n].len() {
                        if self.ring().is_zero(&cache[*n][exp]) {
                            cache[*n][exp] = self.ring().pow(v, exp as u64);
                        }

                        self.ring().mul_assign(c, &cache[*n][exp]);
                    } else {
                        self.ring().mul_assign(c, &self.ring().pow(v, exp as u64));
                    }
                }
            }
        }
        eval
    }

    /// Build a univariate polynomial from coefficient-weighted monomial evaluations and advance
    /// every geometric sequence by one step.
    ///
    /// `current_evals[i]` already includes the coefficient of term `i`, while
    /// `term_evals[i]` is its geometric ratio. This lets the bulk kernel update each term with one
    /// multiplication per sample instead of multiplying by both the ratio and the coefficient.
    #[inline(always)]
    pub(crate) fn evaluate_and_advance_weighted_terms(
        &self,
        current_evals: &mut [R::Element],
        term_evals: &[R::Element],
        main_var: usize,
        rows: &[(E, usize, usize)],
        out: &mut MultivariatePolynomial<R, E>,
    ) {
        out.clear();
        let mut new_exp = vec![E::zero(); self.nvars()];
        let geometric_sequence_kernels = self.ring().kernels().geometric_sequences();
        for (exponent, start, end) in rows {
            let current_row = &mut current_evals[*start..*end];
            let term_row = &term_evals[*start..*end];
            let coefficient = geometric_sequence_kernels
                .and_then(|kernels| {
                    kernels.try_sum_and_advance_geometric_sequences(GeometricSequenceStepRequest {
                        current: &mut *current_row,
                        ratios: term_row,
                    })
                })
                .unwrap_or_else(|| {
                    let mut coefficient = self.ring().zero();
                    for (current, term_eval) in current_row.iter_mut().zip(term_row) {
                        self.ring().add_assign(&mut coefficient, &*current);
                        self.ring().mul_assign(current, term_eval);
                    }
                    coefficient
                });

            if !self.ring().is_zero(&coefficient) {
                new_exp[main_var] = *exponent;
                out.coefficients.push(coefficient);
                out.exponents.extend_from_slice(&new_exp);
            }
        }
    }

    /// Find the contiguous ranges belonging to each exponent of `main_var`.
    fn univariate_row_ranges(&self, main_var: usize) -> Vec<(E, usize, usize)> {
        let mut rows = Vec::new();
        let mut exponents = self.exponents.chunks(self.nvars());
        let Some(first) = exponents.next() else {
            return rows;
        };

        let mut row_exponent = first[main_var];
        let mut row_start = 0;
        for (index, exponents) in exponents.enumerate() {
            let term_index = index + 1;
            if exponents[main_var] != row_exponent {
                rows.push((row_exponent, row_start, term_index));
                row_exponent = exponents[main_var];
                row_start = term_index;
            }
        }
        rows.push((row_exponent, row_start, self.nterms()));
        rows
    }
}

/// Dense coefficient storage for the Euclidean GCDs used by modular images.
///
/// Each input is converted once. Remainders reuse the two coefficient buffers, and only the final
/// monic GCD is converted back to a multivariate polynomial.
struct DenseUnivariateGcdContext<'a, F: Field, E: PositiveExponent> {
    prototype: &'a MultivariatePolynomial<F, E>,
    variable: Option<usize>,
}

/// Supplies repeated evaluations of a polynomial pair in their last active variable.
///
/// Calls that require several images cache row boundaries, powers, and output buffers. A single
/// image is evaluated directly because it cannot amortize the metadata scan.
struct RepeatedLastVariableEvaluationContext<'a, F: Field, E: PositiveExponent> {
    left: &'a MultivariatePolynomial<F, E>,
    right: &'a MultivariatePolynomial<F, E>,
    variable: usize,
    cached: Option<(
        LastVariableEvaluationContext<'a, F, E>,
        LastVariableEvaluationContext<'a, F, E>,
        LastVariablePowerWorkspace<F>,
    )>,
}

impl<'a, F: Field, E: PositiveExponent> RepeatedLastVariableEvaluationContext<'a, F, E> {
    fn new(
        left: &'a MultivariatePolynomial<F, E>,
        right: &'a MultivariatePolynomial<F, E>,
        variable: usize,
        expected_evaluations: usize,
    ) -> Self {
        let mut context = Self {
            left,
            right,
            variable,
            cached: None,
        };
        if expected_evaluations > 1 {
            context.enable_reuse();
        }
        context
    }

    /// Prepare cached row metadata and buffers before an interpolation needs multiple images.
    fn enable_reuse(&mut self) {
        if self.cached.is_some() {
            return;
        }

        let left_context = LastVariableEvaluationContext::new(self.left, self.variable);
        let right_context = LastVariableEvaluationContext::new(self.right, self.variable);
        let maximum_degree = left_context
            .maximum_degree()
            .max(right_context.maximum_degree());
        let powers = LastVariablePowerWorkspace::new(self.left.ring(), maximum_degree);
        self.cached = Some((left_context, right_context, powers));
    }

    /// Evaluate both inputs at `value` and pass the results to `operation`.
    fn with_evaluations<T>(
        &mut self,
        value: &F::Element,
        operation: impl FnOnce(&MultivariatePolynomial<F, E>, &MultivariatePolynomial<F, E>) -> T,
    ) -> T {
        if let Some((left, right, powers)) = &mut self.cached {
            powers.start_value(value);
            let left = left.evaluate(powers);
            let right = right.evaluate(powers);
            operation(left, right)
        } else {
            let left = self.left.replace_last(self.variable, value);
            let right = self.right.replace_last(self.variable, value);
            operation(&left, &right)
        }
    }
}

/// Maps a sampled univariate degree to its coefficient in the known GCD shape.
enum ZippelShapeIndex<E: PositiveExponent> {
    Dense {
        minimum_degree: usize,
        indices: Vec<Option<usize>>,
    },
    Sparse(Vec<E>),
}

impl<E: PositiveExponent> ZippelShapeIndex<E> {
    fn new(degrees: impl IntoIterator<Item = E>) -> Self {
        let degrees = degrees.into_iter().collect::<Vec<_>>();
        let minimum_degree = degrees
            .iter()
            .map(|degree| degree.to_u32() as usize)
            .min()
            .expect("a GCD image must have at least one term");
        let maximum_degree = degrees
            .iter()
            .map(|degree| degree.to_u32() as usize)
            .max()
            .unwrap();
        let degree_span = maximum_degree - minimum_degree + 1;
        if degree_span > ZIPPEL_SHAPE_INDEX_MAX_DEGREE_SPAN
            || degree_span
                > degrees
                    .len()
                    .saturating_mul(ZIPPEL_SHAPE_INDEX_MAX_SPARSITY_RATIO)
        {
            return Self::Sparse(degrees);
        }

        let mut indices = vec![None; degree_span];
        for (index, degree) in degrees.into_iter().enumerate() {
            let slot = &mut indices[degree.to_u32() as usize - minimum_degree];
            debug_assert!(slot.is_none());
            *slot = Some(index);
        }
        Self::Dense {
            minimum_degree,
            indices,
        }
    }

    fn get(&self, degree: E) -> Option<usize> {
        match self {
            Self::Dense {
                minimum_degree,
                indices,
            } => (degree.to_u32() as usize)
                .checked_sub(*minimum_degree)
                .and_then(|degree| indices.get(degree))
                .and_then(|index| *index),
            Self::Sparse(degrees) => degrees
                .iter()
                .position(|shape_degree| *shape_degree == degree),
        }
    }
}

impl<'a, F: Field, E: PositiveExponent> DenseUnivariateGcdContext<'a, F, E> {
    fn new(left: &'a MultivariatePolynomial<F, E>, right: &MultivariatePolynomial<F, E>) -> Self {
        let variable = left
            .last_exponents()
            .iter()
            .position(|exponent| !exponent.is_zero())
            .or_else(|| {
                right
                    .last_exponents()
                    .iter()
                    .position(|exponent| !exponent.is_zero())
            });

        debug_assert!(
            left.exponents_iter()
                .chain(right.exponents_iter())
                .all(
                    |exponents| exponents.iter().enumerate().all(|(index, exponent)| {
                        exponent.is_zero() || variable.is_some_and(|variable| index == variable)
                    })
                )
        );

        Self {
            prototype: left,
            variable,
        }
    }

    /// Return whether dense storage remains bounded for this polynomial pair.
    fn storage_is_bounded(
        &self,
        left: &MultivariatePolynomial<F, E>,
        right: &MultivariatePolynomial<F, E>,
    ) -> bool {
        let Some(variable) = self.variable else {
            return true;
        };
        let coefficient_count = left.last_exponents()[variable]
            .max(right.last_exponents()[variable])
            .to_u32() as usize
            + 1;
        coefficient_count <= DENSE_UNIVARIATE_GCD_MAX_COEFFICIENTS
            && coefficient_count
                <= (left.nterms() + right.nterms())
                    .saturating_mul(DENSE_UNIVARIATE_GCD_MAX_SPARSITY_RATIO)
    }

    /// Compute the monic GCD when at least one input consists of one monomial.
    fn gcd_with_monomial(
        &self,
        left: &MultivariatePolynomial<F, E>,
        right: &MultivariatePolynomial<F, E>,
    ) -> MultivariatePolynomial<F, E> {
        let Some(variable) = self.variable else {
            return self.prototype.one();
        };
        let degree = left.exponents(0)[variable].min(right.exponents(0)[variable]);
        if degree.is_zero() {
            return self.prototype.one();
        }
        let mut exponents = vec![E::zero(); self.prototype.nvars()];
        exponents[variable] = degree;
        self.prototype
            .monomial(self.prototype.ring().one(), exponents)
    }

    /// Copy a sparse univariate polynomial into a degree-indexed coefficient buffer.
    fn coefficients(&self, polynomial: &MultivariatePolynomial<F, E>) -> Vec<F::Element> {
        let Some(variable) = self.variable else {
            return vec![polynomial.coefficients[0].clone()];
        };
        let degree = polynomial.last_exponents()[variable].to_u32() as usize;
        let mut coefficients = vec![polynomial.ring().zero(); degree + 1];
        for term in polynomial {
            coefficients[term.exponents[variable].to_u32() as usize] = term.coefficient.clone();
        }
        coefficients
    }

    /// Scale a nonzero dense polynomial so its leading coefficient is one.
    fn make_monic(&self, polynomial: &mut [F::Element]) {
        let Some(leading_coefficient) = polynomial.last() else {
            return;
        };
        if self.prototype.ring().is_one(leading_coefficient) {
            return;
        }
        let inverse = self.prototype.ring().inv(leading_coefficient);
        for coefficient in polynomial {
            self.prototype.ring().mul_assign(coefficient, &inverse);
        }
    }

    /// Replace `dividend` by its remainder modulo `divisor`.
    fn rem(&self, dividend: &mut Vec<F::Element>, divisor: &[F::Element]) {
        debug_assert!(!divisor.is_empty());
        if dividend.len() < divisor.len() {
            return;
        }
        if divisor.len() == 1 {
            dividend.clear();
            return;
        }

        if self
            .prototype
            .ring()
            .kernels()
            .polynomial()
            .is_some_and(|kernel| kernel.try_dense_univariate_remainder(dividend, divisor))
        {
            return;
        }

        let divisor_degree = divisor.len() - 1;
        let leading_inverse = (!self.prototype.ring().is_one(&divisor[divisor_degree]))
            .then(|| self.prototype.ring().inv(&divisor[divisor_degree]));
        for degree in (divisor_degree..dividend.len()).rev() {
            let mut leading_coefficient =
                std::mem::replace(&mut dividend[degree], self.prototype.ring().zero());
            if self.prototype.ring().is_zero(&leading_coefficient) {
                continue;
            }
            if let Some(inverse) = &leading_inverse {
                self.prototype
                    .ring()
                    .mul_assign(&mut leading_coefficient, inverse);
            }

            let shift = degree - divisor_degree;
            for (coefficient, divisor_coefficient) in dividend[shift..degree]
                .iter_mut()
                .zip(&divisor[..divisor_degree])
            {
                self.prototype.ring().sub_mul_assign(
                    coefficient,
                    divisor_coefficient,
                    &leading_coefficient,
                );
            }
        }

        dividend.truncate(divisor_degree);
        while dividend
            .last()
            .is_some_and(|coefficient| self.prototype.ring().is_zero(coefficient))
        {
            dividend.pop();
        }
    }

    /// Convert a dense coefficient buffer back to the original polynomial representation.
    fn polynomial(&self, coefficients: Vec<F::Element>) -> MultivariatePolynomial<F, E> {
        let mut result = self.prototype.zero_with_capacity(coefficients.len());
        let Some(variable) = self.variable else {
            return result.add_constant(coefficients.into_iter().next().unwrap());
        };
        let mut exponents = vec![E::zero(); self.prototype.nvars()];
        for (degree, coefficient) in coefficients.into_iter().enumerate() {
            if !self.prototype.ring().is_zero(&coefficient) {
                exponents[variable] = E::from_u32(degree as u32);
                result.append_monomial_back(coefficient, &exponents);
            }
        }
        result
    }

    /// Compute a monic GCD while retaining all intermediate remainders in dense storage.
    fn gcd(
        &self,
        left: &MultivariatePolynomial<F, E>,
        right: &MultivariatePolynomial<F, E>,
    ) -> MultivariatePolynomial<F, E> {
        let mut left = self.coefficients(left);
        let mut right = self.coefficients(right);
        if left.len() < right.len() {
            mem::swap(&mut left, &mut right);
        }
        // In finite characteristic, normalizing only the quotient terms avoids
        // rescaling every coefficient of each intermediate remainder. Keep
        // monic intermediates in characteristic zero to control coefficient growth.
        let monic_intermediates = self.prototype.ring().characteristic().is_zero();
        if monic_intermediates {
            self.make_monic(&mut right);
        }

        while !right.is_empty() {
            if right.len() == 1 {
                return self.prototype.one();
            }
            self.rem(&mut left, &right);
            mem::swap(&mut left, &mut right);
            if monic_intermediates {
                self.make_monic(&mut right);
            }
        }

        if !monic_intermediates {
            self.make_monic(&mut left);
        }
        self.polynomial(left)
    }
}

impl<F: Field, E: PositiveExponent> MultivariatePolynomial<F, E> {
    /// Compute the univariate GCD using Euclid's algorithm. A nonzero result is monic.
    pub fn univariate_gcd(&self, b: &Self) -> Self {
        if self.is_zero() && b.is_zero() {
            return self.clone();
        }
        if self.is_zero() {
            return b.clone().make_monic();
        }
        if b.is_zero() {
            return self.clone().make_monic();
        }

        let dense = DenseUnivariateGcdContext::new(self, b);
        if self.nterms() == 1 || b.nterms() == 1 {
            return dense.gcd_with_monomial(self, b);
        }
        if dense.storage_is_bounded(self, b) {
            return dense.gcd(self, b);
        }

        // Use the existing polynomial-buffer division path when exponent gaps would make the
        // dedicated dense workspace disproportionately large.
        let mut left = self.clone();
        let mut right = b.clone();
        if self.ldegree_max() < b.ldegree_max() {
            mem::swap(&mut left, &mut right);
        }
        let mut remainder = left.quot_rem_univariate(&mut right).1;
        while !remainder.is_zero() {
            left = right;
            right = remainder;
            remainder = left.quot_rem_univariate(&mut right).1;
        }

        if let Some(leading_coefficient) = right.coefficients.last()
            && !right.ring().is_one(leading_coefficient)
        {
            let inverse = right.ring().inv(leading_coefficient);
            let (ring, coefficients) = right.ring_and_coefficients_mut();
            for coefficient in coefficients {
                ring.mul_assign(coefficient, &inverse);
            }
        }
        right
    }

    /// Replace all variables except `v` in the polynomial by elements from
    /// a finite field of size `p`.
    pub fn sample_polynomial(
        &self,
        v: usize,
        r: &[(usize, F::Element)],
        cache: &mut [Vec<F::Element>],
        tm: &mut HashMap<E, F::Element>,
    ) -> Self {
        for mv in self.into_iter() {
            let mut c = mv.coefficient.clone();
            for (n, vv) in r {
                let exp = mv.exponents[*n].to_u32() as usize;
                if exp > 0 {
                    if exp < cache[*n].len() {
                        if self.ring().is_zero(&cache[*n][exp]) {
                            cache[*n][exp] = self.ring().pow(vv, exp as u64);
                        }

                        self.ring().mul_assign(&mut c, &cache[*n][exp]);
                    } else {
                        self.ring()
                            .mul_assign(&mut c, &self.ring().pow(vv, exp as u64));
                    }
                }
            }

            tm.entry(mv.exponents[v])
                .and_modify(|e| self.ring().add_assign(e, &c))
                .or_insert(c);
        }

        let mut res = self.zero();
        let mut e = vec![E::zero(); self.nvars()];
        for (k, c) in tm.drain() {
            if !self.ring().is_zero(&c) {
                e[v] = k;
                res.append_monomial(c, &e);
                e[v] = E::zero();
            }
        }

        res
    }

    /// Find the upper bound of a variable `var` in the gcd.
    /// This is done by computing the univariate gcd by
    /// substituting all variables except `var`. This
    /// upper bound could be too tight due to an unfortunate
    /// sample point, but this is rare.
    fn get_gcd_var_bound(ap: &Self, bp: &Self, vars: &[usize], var: usize) -> E
    where
        F: UniformlySampleableRing,
    {
        let mut rng = rand::rng();

        // store a table for variables raised to a certain power
        let mut cache = (0..ap.nvars())
            .map(|i| {
                vec![
                    ap.ring().zero();
                    min(
                        max(ap.degree(i), bp.degree(i)).to_u32() as usize + 1,
                        POW_CACHE_SIZE
                    )
                ]
            })
            .collect::<Vec<_>>();

        // store a power map for the univariate polynomials that will be sampled
        // the sampling_polynomial routine will set the power to 0 after use
        let mut tm = HashMap::with_capacity_and_hasher(INITIAL_POW_MAP_SIZE, Default::default());

        // generate random numbers for all non-leading variables
        // TODO: apply a Horner scheme to speed up the substitution?

        let mut fail_count = 0;
        let (_, a1, b1) = loop {
            for v in &mut cache {
                for vi in v {
                    *vi = ap.ring().zero();
                }
            }

            let r: Vec<_> = vars
                .iter()
                .map(|i| (*i, ap.ring().sample_uniform_nonzero(&mut rng)))
                .collect();

            let a1 = ap.sample_polynomial(var, &r, &mut cache, &mut tm);
            let b1 = bp.sample_polynomial(var, &r, &mut cache, &mut tm);

            if a1.ldegree(var) == ap.degree(var) && b1.ldegree(var) == bp.degree(var) {
                break (r, a1, b1);
            }

            if let Some(size) = ap.ring().size()
                && fail_count * 2 > size
            {
                debug!("Field is too small to find a good sample point");
                // TODO: upgrade to larger field?
                return ap.degree(var).min(bp.degree(var));
            }

            debug!(
                "Degree error during sampling: trying again: a={}, a1={}, bp={}, b1={}",
                ap, a1, bp, b1
            );
            fail_count += 1;
        };

        let g1 = a1.univariate_gcd(&b1);
        g1.ldegree_max()
    }

    /// Samples each variable bound independently. This is used for coefficient fields or degree
    /// ranges for which the fused dense sampler is not suitable.
    fn get_gcd_var_bounds_separately(
        ap: &Self,
        bp: &Self,
        vars: &[usize],
    ) -> SmallVec<[E; INLINED_EXPONENTS]>
    where
        F: UniformlySampleableRing,
    {
        let mut bounds = (0..ap.nvars())
            .map(|_| E::zero())
            .collect::<SmallVec<[_; INLINED_EXPONENTS]>>();
        for var in vars {
            if ap.degree(*var) == E::zero() || bp.degree(*var) == E::zero() {
                continue;
            }

            let sampled_variables = vars
                .iter()
                .filter(|variable| *variable != var)
                .copied()
                .collect::<SmallVec<[usize; INLINED_EXPONENTS]>>();
            bounds[*var] = Self::get_gcd_var_bound(ap, bp, &sampled_variables, *var);
        }
        bounds
    }

    fn solve_vandermonde(
        &self,
        main_var: usize,
        shape: &[(MultivariatePolynomial<F, E>, E)],
        row_sample_values: Vec<Vec<F::Element>>,
        samples: Vec<Vec<F::Element>>,
    ) -> MultivariatePolynomial<F, E> {
        // the terms are out of order unless `main_var` is the first variable, so sort them once
        let mut coefficients = vec![];
        let mut exponents = vec![];
        for (((shape_part, ex), sample_powers), rhs) in
            shape.iter().zip(&row_sample_values).zip(&samples)
        {
            let coeffs = self.solve_shifted_transposed_vandermonde(sample_powers, rhs);

            for (coeff, term) in coeffs.into_iter().zip(shape_part) {
                let start = exponents.len();
                exponents.extend_from_slice(term.exponents);
                exponents[start + main_var] = *ex;
                coefficients.push(coeff);
            }
        }

        MultivariatePolynomial::fill_coefficient_list(self.zero(), coefficients, exponents)
    }

    /// Build the master polynomial and shifted Vandermonde denominators for
    /// distinct geometric nodes x_i = a*r^i using q-factorials.
    fn geometric_vandermonde_factors(
        &self,
        x: &[F::Element],
    ) -> Option<(Vec<F::Element>, Vec<F::Element>)> {
        let len = x.len();
        let ring = self.ring();
        if len < 32 || ring.size().is_none() || ring.is_zero(&x[0]) {
            return None;
        }
        let ratio = ring.div(&x[1], &x[0]);
        if ring.is_zero(&ratio)
            || x.windows(2)
                .any(|pair| ring.mul(&pair[0], &ratio) != pair[1])
        {
            return None;
        }
        let mut powers = Vec::with_capacity(len + 1);
        powers.push(ring.one());
        for index in 0..len {
            powers.push(ring.mul(&powers[index], &ratio));
        }
        // F_k = product_{j=1}^k (r^j-1). These factors also check that
        // the nodes are distinct; r^len=1 is allowed.
        let mut factorials = Vec::with_capacity(len);
        factorials.push(ring.one());
        for index in 1..len {
            let difference = ring.sub(&powers[index], &ring.one());
            if ring.is_zero(&difference) {
                return None;
            }
            factorials.push(ring.mul(&factorials[index - 1], &difference));
        }
        let mut inverse_factorials = vec![ring.zero(); len];
        inverse_factorials[len - 1] = ring.inv(&factorials[len - 1]);
        for index in (1..len).rev() {
            inverse_factorials[index - 1] = ring.mul(
                &inverse_factorials[index],
                &ring.sub(&powers[index], &ring.one()),
            );
        }
        // Elementary symmetric coefficients satisfy
        // e_(k+1)/e_k = a*r^k*(r^(n-k)-1)/(r^(k+1)-1).
        let mut master = vec![ring.zero(); len + 1];
        master[len] = ring.one();
        for k in 0..len - 1 {
            let mut coefficient = ring.neg(&master[len - k]);
            ring.mul_assign(&mut coefficient, &x[0]);
            ring.mul_assign(&mut coefficient, &powers[k]);
            ring.mul_assign(&mut coefficient, &ring.sub(&powers[len - k], &ring.one()));
            ring.mul_assign(&mut coefficient, &factorials[k]);
            ring.mul_assign(&mut coefficient, &inverse_factorials[k + 1]);
            master[len - k - 1] = coefficient;
        }
        // Compute the constant directly, avoiding division by r^len-1
        // when the points comprise a full multiplicative orbit.
        master[0] = ring.one();
        for point in x {
            ring.mul_assign(&mut master[0], &ring.neg(point));
        }
        let mut denominators = Vec::with_capacity(len);
        let mut weight = ring.pow(&x[0], len as u64);
        for index in 0..len {
            // x_i * product_{j!=i}(x_i-x_j) =
            // (-1)^(n-1-i) a^n r^(i*(2*n-i-1)/2) F_i F_(n-1-i).
            let mut norm = ring.mul(&weight, &factorials[index]);
            ring.mul_assign(&mut norm, &factorials[len - 1 - index]);
            if (len - 1 - index) % 2 == 1 {
                norm = ring.neg(&norm);
            }
            denominators.push(norm);
            ring.mul_assign(&mut weight, &powers[len - 1 - index]);
        }
        Some((master, denominators))
    }

    /// Evaluate all interpolation numerators through the ring's multiplication
    /// kernels. The caller has checked that the nodes form a nonzero geometric
    /// sequence. Declining a kernel or workspace bound retains direct evaluation.
    fn geometric_vandermonde_numerators(
        &self,
        x: &[F::Element],
        rhs: &[F::Element],
        master: &[F::Element],
    ) -> Option<Vec<F::Element>> {
        let len = x.len();
        debug_assert!(len >= 2);
        debug_assert_eq!(rhs.len(), len);
        debug_assert_eq!(master.len(), len + 1);
        let workspace = len.checked_mul(3)?.checked_sub(2)?;
        if workspace > 1 << 20 {
            return None;
        }
        let ring = self.ring();
        let kernels = ring.kernels().polynomial()?;
        let indices = (0..2 * len - 1)
            .map(|index| index as u32)
            .collect::<Vec<_>>();
        let multiply = |left: &[F::Element], right: &[F::Element]| {
            let output_len = left.len() + right.len() - 1;
            let coefficients = kernels.try_dense_mul(DensePolynomialMulRequest {
                output_len,
                left_coefficients: left,
                left_indices: &indices[..left.len()],
                right_coefficients: right,
                right_indices: &indices[..right.len()],
            })?;
            let mut output = vec![ring.zero(); output_len];
            for (index, coefficient) in coefficients {
                output[index as usize] = coefficient;
            }
            Some(output)
        };
        // If M(T) is the master polynomial, the numerator at x_i is N(x_i),
        // where N_k = sum_j M_(j+k+1) rhs_j. Reversing M forms these
        // coefficients with one convolution.
        let reversed_master = master[1..].iter().rev().cloned().collect::<Vec<_>>();
        let product = multiply(&reversed_master, rhs)?;
        let ratio = ring.div(&x[1], &x[0]);
        let inverse_ratio = ring.inv(&ratio);
        // At x_i = a*r^i, use i*k = C(i+k,2)-C(i,2)-C(k,2).
        // A second convolution evaluates N at every node without requiring
        // a square root of r (including in characteristic two).
        let mut weights = Vec::with_capacity(len);
        let mut weight = ring.one();
        let mut step = x[0].clone();
        for index in 0..len {
            weights.push(ring.mul(&product[len - 1 - index], &weight));
            ring.mul_assign(&mut weight, &step);
            ring.mul_assign(&mut step, &inverse_ratio);
        }
        weights.reverse();
        let mut chirp = Vec::with_capacity(2 * len - 1);
        let mut value = ring.one();
        let mut step = ring.one();
        for _ in 0..2 * len - 1 {
            chirp.push(value.clone());
            ring.mul_assign(&mut value, &step);
            ring.mul_assign(&mut step, &ratio);
        }
        let product = multiply(&weights, &chirp)?;
        let mut values = Vec::with_capacity(len);
        let mut weight = ring.one();
        let mut step = ring.one();
        for index in 0..len {
            values.push(ring.mul(&product[len - 1 + index], &weight));
            ring.mul_assign(&mut weight, &step);
            ring.mul_assign(&mut step, &inverse_ratio);
        }
        Some(values)
    }

    /// Solve `rhs[k] = sum_i c_i * x[i]^(k+1)`.
    pub(crate) fn solve_shifted_transposed_vandermonde(
        &self,
        x: &[F::Element],
        rhs: &[F::Element],
    ) -> Vec<F::Element> {
        debug_assert_eq!(x.len(), rhs.len());

        match x.len() {
            0 => vec![],
            1 => vec![self.ring().div(&rhs[0], &x[0])],
            len => {
                let (master, geometric_denominators) =
                    if let Some((master, denominators)) = self.geometric_vandermonde_factors(x) {
                        (master, Some(denominators))
                    } else {
                        let mut master = vec![self.ring().zero(); len + 1];
                        master[0] = self.ring().one();

                        for (i, x) in x.iter().enumerate() {
                            let first = &mut master[0];
                            let mut old_last = first.clone();
                            self.ring().mul_assign(first, &self.ring().neg(x));
                            for m in &mut master[1..=i] {
                                let ov = m.clone();
                                self.ring().mul_assign(m, &self.ring().neg(x));
                                self.ring().add_assign(m, &old_last);
                                old_last = ov;
                            }
                            master[i + 1] = self.ring().one();
                        }

                        (master, None)
                    };

                let fast_numerators = geometric_denominators
                    .as_ref()
                    .and_then(|_| self.geometric_vandermonde_numerators(x, rhs, &master));
                let mut sol = Vec::with_capacity(len);
                let mut denominators = Vec::with_capacity(len);
                for (i, s) in x.iter().enumerate() {
                    let norm = if let Some(denominators) = &geometric_denominators {
                        denominators[i].clone()
                    } else {
                        // Evaluate the derivative of the master polynomial at s_i.
                        let mut norm = self.ring().one();
                        for (j, l) in x.iter().enumerate() {
                            if j != i {
                                let diff = self.ring().sub(s, l);
                                if self.ring().is_zero(&diff) {
                                    panic!("Vandermonde matrix has duplicate entries");
                                }
                                self.ring().mul_assign(&mut norm, &diff);
                            }
                        }

                        // Shift from powers k to powers k+1.
                        self.ring().mul_assign(&mut norm, &x[i]);
                        norm
                    };

                    let coeff = if let Some(numerators) = &fast_numerators {
                        numerators[i].clone()
                    } else {
                        // Divide the master polynomial by T-s_i.
                        let mut coeff = self.ring().zero();
                        let mut last_q = self.ring().zero();
                        for (m, rhs) in master.iter().skip(1).zip(rhs).rev() {
                            last_q = self.ring().add(m, &self.ring().mul(s, &last_q));
                            self.ring().add_mul_assign(&mut coeff, &last_q, rhs);
                        }
                        coeff
                    };

                    denominators.push(norm);
                    sol.push(coeff);
                }

                if self.ring().size().is_some() {
                    // In a finite field, recover every reciprocal from one inversion and a pair
                    // of prefix/suffix multiplication passes.
                    let mut prefixes = Vec::with_capacity(len);
                    prefixes.push(self.ring().one());
                    let mut product = denominators[0].clone();
                    for denominator in &denominators[1..] {
                        prefixes.push(product.clone());
                        self.ring().mul_assign(&mut product, denominator);
                    }

                    let mut inverse_suffix = self.ring().inv(&product);
                    for index in (1..len).rev() {
                        let inverse_denominator =
                            self.ring().mul(&prefixes[index], &inverse_suffix);
                        self.ring()
                            .mul_assign(&mut sol[index], &inverse_denominator);
                        self.ring()
                            .mul_assign(&mut inverse_suffix, &denominators[index]);
                    }
                    self.ring().mul_assign(&mut sol[0], &inverse_suffix);
                } else {
                    for (coefficient, denominator) in sol.iter_mut().zip(&denominators) {
                        self.ring().div_assign(coefficient, denominator);
                    }
                }

                sol
            }
        }
    }

    /// Interpolate univariate images in a second variable using coefficient arrays.
    /// Decline sparse or oversized rectangles so they retain the general polynomial path.
    fn dense_bivariate_newton_interpolation(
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
                    output[position] = field.sub(
                        &output[position - width],
                        &field.mul(&points[k], &output[position]),
                    );
                }
            }
            for (coefficient, constant) in output[..width].iter_mut().zip(&newton[k]) {
                *coefficient = field.sub(constant, &field.mul(&points[k], coefficient));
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
        let field = &u[0].ring();

        // compute inverses
        let mut gammas = Vec::with_capacity(a.len());
        for k in 1..a.len() {
            let mut pr = field.sub(&a[k], &a[0]);
            for i in 1..k {
                u[0].ring().mul_assign(&mut pr, &field.sub(&a[k], &a[i]));
            }
            gammas.push(u[0].ring().inv(&pr));
        }

        // compute Newton coefficients
        let mut v = vec![u[0].clone()];
        for k in 1..a.len() {
            let mut tmp = v[k - 1].clone();
            for j in (0..k - 1).rev() {
                tmp = tmp.mul_coeff(field.sub(&a[k], &a[j])).add(v[j].clone());
            }

            let mut r = u[k].clone() - tmp;
            r = r.mul_coeff(gammas[k - 1].clone());
            v.push(r);
        }

        // convert to standard form
        let mut e = vec![E::zero(); u[0].nvars()];
        e[x] = E::one();
        let xp = u[0].monomial(field.one(), e);
        let mut u = v[v.len() - 1].clone();
        for k in (0..v.len() - 1).rev() {
            // TODO: prevent cloning
            u = u * &(xp.clone() - v[0].constant(a[k].clone())) + v[k].clone();
        }
        u
    }

    #[instrument(level = "trace", fields(%a, %b))]
    #[inline(never)]
    fn construct_new_image_single_scale(
        a: &MultivariatePolynomial<F, E>,
        b: &MultivariatePolynomial<F, E>,
        a_ldegree: E,
        b_ldegree: E,
        bounds: &mut [E],
        single_scale: usize,
        vars: &[usize],
        main_var: usize,
        shape: &[(MultivariatePolynomial<F, E>, E)],
        reconstruct_cofactor: bool,
    ) -> Result<MultivariatePolynomial<F, E>, GCDError>
    where
        F: UniformlySampleableRing,
    {
        if vars.is_empty() {
            // return gcd divided by the single scale factor
            let mut g = a.univariate_gcd(b);

            if g.ldegree(main_var) < bounds[main_var] {
                // original image and form and degree bounds are unlucky
                // change the bound and try a new prime
                debug!("Unlucky degree bound: {} vs {}", g, bounds[main_var]);
                bounds[main_var] = g.ldegree(main_var);
                return Err(GCDError::BadOriginalImage);
            }

            if g.ldegree(main_var) > bounds[main_var] {
                return Err(GCDError::BadCurrentImage);
            }

            if reconstruct_cofactor {
                g = a.try_div(&g).ok_or(GCDError::BadCurrentImage)?;
            }

            // check if all the monomials of the image appear in the shape
            // if not, the original shape is bad
            for m in g.into_iter() {
                if shape.iter().all(|(_, pow)| *pow != m.exponents[main_var]) {
                    debug!("Bad shape: terms missing");
                    return Err(GCDError::BadOriginalImage);
                }
            }

            // construct the scaling coefficient
            let (_, d) = &shape[single_scale];
            for t in &g {
                if t.exponents[main_var] == *d {
                    let scale_factor = a.ring().neg(&a.ring().inv(t.coefficient)); // TODO: why -1?
                    return Ok(g.mul_coeff(scale_factor));
                }
            }

            // the scaling term is missing, so the assumed form is wrong
            debug!("Bad original image");
            return Err(GCDError::BadOriginalImage);
        }

        let mut rng = rand::rng();

        let mut failure_count = 0;

        let shape_index_by_degree =
            ZippelShapeIndex::new(shape.iter().map(|(_, exponent)| *exponent));

        // Store powers only for the variables evaluated at this recursion level. Scan both
        // exponent arrays once to find their required cache sizes.
        let mut evaluated_degrees = vec![E::zero(); a.nvars()];
        for polynomial in [a, b] {
            for exponents in polynomial.exponents_iter() {
                for &variable in vars {
                    evaluated_degrees[variable] =
                        evaluated_degrees[variable].max(exponents[variable]);
                }
            }
        }
        let mut cache = evaluated_degrees
            .into_iter()
            .map(|degree| {
                if degree == E::zero() {
                    Vec::new()
                } else {
                    vec![a.ring().zero(); (degree.to_u32() as usize + 1).min(POW_CACHE_SIZE)]
                }
            })
            .collect::<Vec<_>>();

        // find a set of sample points that yield unique coefficients for every coefficient of a term in the shape
        let max_restarts = sample_restart_limit(a.ring());
        let mut restarts = 0;
        let (row_sample_values, samples) = 'find_root_sample: loop {
            restarts += 1;
            if restarts > max_restarts {
                // Usually no point can separate the monomials of the shape, so other current
                // images would fail in the same way. Start from a new original image, so that
                // the total number of attempts stays linear in the size of the field.
                debug!("No usable sample point found: field is likely too small");
                return Err(GCDError::BadOriginalImage);
            }

            for v in &mut cache {
                for vi in v {
                    *vi = a.ring().zero();
                }
            }

            let r_orig: SmallVec<[_; INLINED_EXPONENTS]> = vars
                .iter()
                .map(|i| (*i, a.ring().sample_uniform_nonzero(&mut rng)))
                .collect();

            let mut row_sample_values = Vec::with_capacity(shape.len()); // coefficients for the linear system
            let mut samples_needed = 0;
            for (c, _) in shape.iter() {
                samples_needed = samples_needed.max(c.nterms());
                let mut row = Vec::with_capacity(c.nterms());
                let mut seen = HashSet::new();

                for t in c {
                    // evaluate each exponent
                    let mut c = a.ring().one();
                    for (n, v) in &r_orig {
                        let exp = t.exponents[*n].to_u32() as usize;
                        if exp > 0 {
                            if exp < cache[*n].len() {
                                if a.ring().is_zero(&cache[*n][exp]) {
                                    cache[*n][exp] = a.ring().pow(v, exp as u64);
                                }

                                a.ring().mul_assign(&mut c, &cache[*n][exp]);
                            } else {
                                a.ring().mul_assign(&mut c, &a.ring().pow(v, exp as u64));
                            }
                        }
                    }
                    row.push(c.clone());

                    // check if each element is unique
                    if !seen.insert(c.clone()) {
                        debug!("Duplicate element: restarting");
                        continue 'find_root_sample;
                    }
                }

                row_sample_values.push(row);
            }

            debug_assert_eq!(row_sample_values[single_scale].len(), 1);
            let scale_ratio = row_sample_values[single_scale][0].clone();
            let mut scale_value = scale_ratio.clone();

            let mut samples = vec![Vec::with_capacity(samples_needed); shape.len()];
            let mut r = r_orig.clone();

            let a_eval = a.evaluate_exponents(&r_orig, &mut cache);
            let b_eval = b.evaluate_exponents(&r_orig, &mut cache);

            let mut a_current = a
                .coefficients
                .iter()
                .zip(&a_eval)
                .map(|(coefficient, eval)| a.ring().mul(coefficient, eval))
                .collect::<Vec<_>>();
            let mut b_current = b
                .coefficients
                .iter()
                .zip(&b_eval)
                .map(|(coefficient, eval)| b.ring().mul(coefficient, eval))
                .collect::<Vec<_>>();
            let a_rows = a.univariate_row_ranges(main_var);
            let b_rows = b.univariate_row_ranges(main_var);

            let mut a_poly = a.zero_with_capacity(a_ldegree.to_u32() as usize + 1);
            let mut b_poly = b.zero_with_capacity(b_ldegree.to_u32() as usize + 1);
            let mut sampled_term_by_shape = vec![None; shape.len()];

            for sample_index in 0..samples_needed {
                // sample at r^i
                if sample_index > 0 {
                    for (c, rr) in r.iter_mut().zip(&r_orig) {
                        *c = (c.0, a.ring().mul(&c.1, &rr.1));
                    }
                }

                // now construct the univariate polynomials from the current evaluated monomials
                a.evaluate_and_advance_weighted_terms(
                    &mut a_current,
                    &a_eval,
                    main_var,
                    &a_rows,
                    &mut a_poly,
                );
                b.evaluate_and_advance_weighted_terms(
                    &mut b_current,
                    &b_eval,
                    main_var,
                    &b_rows,
                    &mut b_poly,
                );

                if a_poly.ldegree(main_var) != a_ldegree || b_poly.ldegree(main_var) != b_ldegree {
                    continue 'find_root_sample;
                }

                let mut g = a_poly.univariate_gcd(&b_poly);
                debug!(
                    "GCD of sample at point {:?} in main var {}: {}",
                    r, main_var, g
                );

                if g.ldegree(main_var) < bounds[main_var] {
                    // original image and form and degree bounds are unlucky
                    // change the bound and try a new prime

                    debug!("Unlucky degree bound: {} vs {}", g, bounds[main_var]);
                    bounds[main_var] = g.ldegree(main_var);
                    return Err(GCDError::BadOriginalImage);
                }

                if g.ldegree(main_var) > bounds[main_var] {
                    failure_count += 1;
                    if failure_count > 2 {
                        // p is likely unlucky
                        debug!(
                            "Bad current image: gcd({},{}) mod {} under {:?} = {}",
                            a,
                            b,
                            a.ring(),
                            r,
                            g
                        );
                        return Err(GCDError::BadCurrentImage);
                    }
                    debug!("Degree too high");
                    continue 'find_root_sample;
                }

                if reconstruct_cofactor {
                    g = a_poly.try_div(&g).ok_or(GCDError::BadCurrentImage)?;
                }
                sampled_term_by_shape.fill(None);
                for (term_index, term) in (&g).into_iter().enumerate() {
                    let Some(shape_index) = shape_index_by_degree.get(term.exponents[main_var])
                    else {
                        debug!("Bad shape: terms missing");
                        return Err(GCDError::BadOriginalImage);
                    };
                    sampled_term_by_shape[shape_index] = Some(term_index);
                }

                // Normalize the sampled image by the monomial coefficient chosen in the first
                // image. Its value follows the same geometric sequence as the sample points.
                let Some(scale_term) = sampled_term_by_shape[single_scale] else {
                    debug!("Bad original image");
                    return Err(GCDError::BadOriginalImage);
                };
                let coefficient = scale_value.clone();
                a.ring().mul_assign(&mut scale_value, &scale_ratio);
                let scale_factor = g.ring().div(&coefficient, &g.coefficients[scale_term]);

                // construct the right-hand side
                for (i, (rhs, (shape_part, _))) in samples.iter_mut().zip(shape).enumerate() {
                    // we may not need all terms
                    if rhs.len() == shape_part.nterms() {
                        continue;
                    }

                    if let Some(term_index) = sampled_term_by_shape[i] {
                        rhs.push(
                            a.ring()
                                .neg(&a.ring().mul(&g.coefficients[term_index], &scale_factor)),
                        );
                    } else {
                        rhs.push(a.ring().zero());
                    }
                }
            }

            break (row_sample_values, samples);
        };

        Ok(a.solve_vandermonde(main_var, shape, row_sample_values, samples))
    }

    /// Construct an image in the case where no monomial in the main variable is a single term.
    /// Using Javadi's method to solve the normalization problem, we first determine the coefficients of a single monomial using
    /// Gaussian elimination. Then, we are back in the single term case and we use a Vandermonde
    /// matrix to solve for every coefficient.
    #[instrument(level = "trace", fields(%a, %b))]
    #[inline(never)]
    fn construct_new_image_multiple_scales(
        a: &MultivariatePolynomial<F, E>,
        b: &MultivariatePolynomial<F, E>,
        a_ldegree: E,
        b_ldegree: E,
        bounds: &mut [E],
        vars: &[usize],
        main_var: usize,
        shape: &[(MultivariatePolynomial<F, E>, E)],
        reconstruct_cofactor: bool,
    ) -> Result<MultivariatePolynomial<F, E>, GCDError>
    where
        F: UniformlySampleableRing,
    {
        let mut rng = rand::rng();

        let mut failure_count = 0;

        // store a table for variables raised to a certain power
        let mut cache = (0..a.nvars())
            .map(|i| {
                vec![
                    a.ring().zero();
                    min(
                        max(a.degree(i), b.degree(i)).to_u32() as usize + 1,
                        POW_CACHE_SIZE
                    )
                ]
            })
            .collect::<Vec<_>>();

        // sort the shape based on the number of terms in the coefficient
        let mut shape_map: Vec<_> = (0..shape.len()).collect();
        shape_map.sort_unstable_by_key(|i| shape[*i].0.nterms());
        let shape_index_by_degree =
            ZippelShapeIndex::new(shape.iter().map(|(_, exponent)| *exponent));

        let mut scaling_var_relations: Vec<Vec<F::Element>> = vec![];

        let max_terms = shape[*shape_map.last().unwrap()].0.nterms();

        // find a set of sample points that yield unique coefficients for every coefficient of a term in the shape
        let max_restarts = sample_restart_limit(a.ring());
        let mut restarts = 0;
        let (row_sample_values, samples) = 'find_root_sample: loop {
            restarts += 1;
            if restarts > max_restarts {
                // Usually no point can separate the monomials of the shape, so other current
                // images would fail in the same way. Start from a new original image, so that
                // the total number of attempts stays linear in the size of the field.
                debug!("No usable sample point found: field is likely too small");
                return Err(GCDError::BadOriginalImage);
            }

            for v in &mut cache {
                for vi in v {
                    *vi = a.ring().zero();
                }
            }

            let r_orig: SmallVec<[_; INLINED_EXPONENTS]> = vars
                .iter()
                .map(|i| (*i, a.ring().sample_uniform_nonzero(&mut rng)))
                .collect();

            let mut row_sample_values = Vec::with_capacity(shape.len()); // coefficients for the linear system

            let max_samples_needed = 2 * max_terms - 1;
            for (c, _) in shape.iter() {
                let mut row = Vec::with_capacity(c.nterms());
                let mut seen = HashSet::new();

                for t in c {
                    // evaluate each exponent
                    let mut c = a.ring().one();
                    for (n, v) in &r_orig {
                        let exp = t.exponents[*n].to_u32() as usize;
                        if exp > 0 {
                            if exp < cache[*n].len() {
                                if a.ring().is_zero(&cache[*n][exp]) {
                                    cache[*n][exp] = a.ring().pow(v, exp as u64);
                                }

                                a.ring().mul_assign(&mut c, &cache[*n][exp]);
                            } else {
                                a.ring().mul_assign(&mut c, &a.ring().pow(v, exp as u64));
                            }
                        }
                    }
                    row.push(c.clone());

                    // check if each element is unique
                    if !seen.insert(c) {
                        debug!("Duplicate element: restarting");
                        continue 'find_root_sample;
                    }
                }

                row_sample_values.push(row);
            }

            let mut samples = vec![Vec::with_capacity(max_samples_needed); shape.len()];
            let mut r = r_orig.clone();

            let a_eval = a.evaluate_exponents(&r_orig, &mut cache);
            let b_eval = b.evaluate_exponents(&r_orig, &mut cache);

            let mut a_current = a
                .coefficients
                .iter()
                .zip(&a_eval)
                .map(|(coefficient, eval)| a.ring().mul(coefficient, eval))
                .collect::<Vec<_>>();
            let mut b_current = b
                .coefficients
                .iter()
                .zip(&b_eval)
                .map(|(coefficient, eval)| b.ring().mul(coefficient, eval))
                .collect::<Vec<_>>();
            let a_rows = a.univariate_row_ranges(main_var);
            let b_rows = b.univariate_row_ranges(main_var);

            let mut a_poly = a.zero_with_capacity(a.degree(main_var).to_u32() as usize + 1);
            let mut b_poly = b.zero_with_capacity(b.degree(main_var).to_u32() as usize + 1);

            let mut second_index = 1;
            let mut solved_coeff = None;
            let mut sampled_term_by_shape = vec![None; shape.len()];
            for sample_index in 0..max_samples_needed {
                if solved_coeff.is_some() && sample_index >= max_terms {
                    // we have enough samples
                    break;
                }

                // sample at r^i
                if sample_index > 0 {
                    for (c, rr) in r.iter_mut().zip(&r_orig) {
                        *c = (c.0, a.ring().mul(&c.1, &rr.1));
                    }
                }

                // now construct the univariate polynomials from the current evaluated monomials
                a.evaluate_and_advance_weighted_terms(
                    &mut a_current,
                    &a_eval,
                    main_var,
                    &a_rows,
                    &mut a_poly,
                );
                b.evaluate_and_advance_weighted_terms(
                    &mut b_current,
                    &b_eval,
                    main_var,
                    &b_rows,
                    &mut b_poly,
                );

                if a_poly.ldegree(main_var) != a_ldegree || b_poly.ldegree(main_var) != b_ldegree {
                    continue 'find_root_sample;
                }

                let mut g = a_poly.univariate_gcd(&b_poly);
                debug!(
                    "GCD of sample at point {:?} in main var {}: {}",
                    r, main_var, g
                );

                if g.ldegree(main_var) < bounds[main_var] {
                    // original image and form and degree bounds are unlucky
                    // change the bound and try a new prime

                    debug!("Unlucky degree bound: {} vs {}", g, bounds[main_var]);
                    bounds[main_var] = g.ldegree(main_var);
                    return Err(GCDError::BadOriginalImage);
                }

                if g.ldegree(main_var) > bounds[main_var] {
                    failure_count += 1;
                    if failure_count > 2 {
                        // p is likely unlucky
                        debug!(
                            "Bad current image: gcd({},{}) mod {} under {:?} = {}",
                            a,
                            b,
                            a.ring(),
                            r,
                            g
                        );
                        return Err(GCDError::BadCurrentImage);
                    }
                    debug!("Degree too high");
                    continue 'find_root_sample;
                }

                if reconstruct_cofactor {
                    g = a_poly.try_div(&g).ok_or(GCDError::BadCurrentImage)?;
                }

                sampled_term_by_shape.fill(None);
                for (term_index, term) in (&g).into_iter().enumerate() {
                    let Some(shape_index) = shape_index_by_degree.get(term.exponents[main_var])
                    else {
                        debug!("Bad shape: terms missing");
                        return Err(GCDError::BadOriginalImage);
                    };
                    sampled_term_by_shape[shape_index] = Some(term_index);
                }

                // set the coefficient of the scaling term in the gcd to 1
                let Some(scale_term) = sampled_term_by_shape[shape_map[0]] else {
                    // the scaling term is missing, so the sample point is bad
                    debug!("Bad sample point: scaling term missing");
                    // TODO: check if this happen a number of times in a row
                    // as the prime may be too small to generate n samples that
                    // all contain the scaling term
                    continue 'find_root_sample;
                };
                let scale_factor = g.ring().inv(&g.coefficients[scale_term]);

                // construct the right-hand side
                for (i, (rhs, (shape_part, _))) in samples.iter_mut().zip(shape).enumerate() {
                    // we may not need all terms
                    if solved_coeff.is_some() && rhs.len() == shape_part.nterms() {
                        continue;
                    }

                    if let Some(term_index) = sampled_term_by_shape[i] {
                        rhs.push(a.ring().mul(&g.coefficients[term_index], &scale_factor));
                    } else {
                        rhs.push(a.ring().zero());
                    }
                }

                // see if we have collected enough samples to solve for the scaling factor
                while solved_coeff.is_none() {
                    // try to solve the system!
                    let vars_scale = shape[shape_map[0]].0.nterms() - 1;
                    let vars_second = shape[shape_map[second_index]].0.nterms();
                    let samples_needed = vars_scale + vars_second;
                    let rows = samples_needed + scaling_var_relations.len();

                    if sample_index + 1 < samples_needed {
                        break; // obtain more samples
                    }

                    let mut gfm = Vec::with_capacity(rows * samples_needed);
                    let mut new_rhs = Vec::with_capacity(rows);

                    for sample_index in 0..samples_needed {
                        let rhs_sec = &samples[shape_map[second_index]][sample_index];
                        let row_eval_sec = &row_sample_values[shape_map[second_index]];
                        let row_eval_first = &row_sample_values[shape_map[0]];

                        // assume first constant is 1, which will form the rhs of our equation
                        let actual_rhs = a.ring().mul(
                            rhs_sec,
                            &a.ring().pow(&row_eval_first[0], sample_index as u64 + 1),
                        );

                        for aa in row_eval_sec {
                            gfm.push(a.ring().pow(aa, sample_index as u64 + 1));
                        }

                        // place the scaling term variables at the end
                        for aa in &row_eval_first[1..] {
                            gfm.push(
                                a.ring().neg(
                                    &a.ring()
                                        .mul(rhs_sec, &a.ring().pow(aa, sample_index as u64 + 1)),
                                ),
                            );
                        }

                        new_rhs.push(actual_rhs);
                    }

                    // add extra relations between the scaling term variables coming from previous tries
                    // that yielded underdetermined systems
                    for extra_relations in &scaling_var_relations {
                        for _ in 0..vars_second {
                            gfm.push(a.ring().zero());
                        }

                        for v in &extra_relations[..vars_scale] {
                            gfm.push(v.clone());
                        }
                        new_rhs.push(extra_relations.last().unwrap().clone());
                    }

                    let m = Matrix::from_linear(
                        gfm,
                        rows as u32,
                        samples_needed as u32,
                        a.ring().clone(),
                    )
                    .unwrap();
                    let rhs = Matrix::new_vec(new_rhs, a.ring().clone());

                    match m.solve(&rhs) {
                        Ok(r) => {
                            debug!("Solved {}x{} system", rows, samples_needed);
                            debug!(
                                "Solved with {} and {} term",
                                shape[shape_map[0]].0, shape[shape_map[second_index]].0
                            );

                            let mut r = r.into_vec();
                            r.drain(0..vars_second);
                            solved_coeff = Some(r);
                        }
                        Err(MatrixError::Underdetermined {
                            row_reduced_augmented_matrix,
                            ..
                        }) => {
                            // extract relations between the variables in the scaling term from the row reduced augmented matrix

                            debug!(
                                "Underdetermined system {} and {} term; row reduction={}, rhs={}",
                                shape[shape_map[0]].0,
                                shape[shape_map[second_index]].0,
                                row_reduced_augmented_matrix,
                                rhs
                            );

                            for x in row_reduced_augmented_matrix.row_iter() {
                                if x[..vars_second].iter().all(|x| a.ring().is_zero(x))
                                    && x.iter().any(|y| !a.ring().is_zero(y))
                                {
                                    scaling_var_relations.push(x[vars_second..].to_vec());
                                }
                            }

                            second_index += 1;
                            if second_index == shape.len() {
                                // the system remains underdetermined, that means the shape is bad
                                debug!(
                                    "Could not determine monomial scaling due to a bad shape\na={}\nb={}\na_ldegree={}, b_ldegree={}\nbounds={:?}, vars={:?}, main_var={},\nmat={}\nrhs={},\nshape=",
                                    a,
                                    b,
                                    a_ldegree,
                                    b_ldegree,
                                    bounds,
                                    vars,
                                    main_var,
                                    row_reduced_augmented_matrix,
                                    rhs
                                );
                                for s in shape {
                                    debug!("\t({}, {})", s.0, s.1);
                                }

                                return Err(GCDError::BadOriginalImage);
                            }
                        }
                        Err(MatrixError::Inconsistent) => {
                            debug!("Inconsistent system: bad shape");
                            return Err(GCDError::BadOriginalImage);
                        }
                        Err(
                            MatrixError::NotSquare
                            | MatrixError::FieldMismatch
                            | MatrixError::ShapeMismatch
                            | MatrixError::RightHandSideIsNotVector
                            | MatrixError::Singular
                            | MatrixError::ResultNotInDomain,
                        ) => {
                            unreachable!()
                        }
                    }
                }
            }

            if let Some(r) = solved_coeff {
                // evaluate the scaling term for every sample
                let mut lcoeff_cache = Vec::with_capacity(max_terms);
                for sample_index in 0..max_terms {
                    let row_eval_first = &row_sample_values[shape_map[0]];
                    let mut scaling_factor =
                        a.ring().pow(&row_eval_first[0], sample_index as u64 + 1); // coeff eval is 1
                    for (exp_eval, coeff_eval) in
                        row_sample_values[shape_map[0]][1..].iter().zip(&r)
                    {
                        a.ring().add_mul_assign(
                            &mut scaling_factor,
                            coeff_eval,
                            &a.ring().pow(exp_eval, sample_index as u64 + 1),
                        );
                    }

                    debug!(
                        "Scaling fac {}: {}",
                        sample_index,
                        a.ring().printer(&scaling_factor)
                    );
                    lcoeff_cache.push(scaling_factor);
                }

                for ((c, _), rhs) in shape.iter().zip(&mut samples) {
                    rhs.truncate(c.nterms()); // drop unneeded samples
                    for (r, scale) in rhs.iter_mut().zip(&lcoeff_cache) {
                        a.ring().mul_assign(r, scale);
                    }
                }
            } else {
                debug!(
                    "Could not solve the system with just 2 terms: a={}, b={}",
                    a, b
                );
            }

            break (row_sample_values, samples);
        };

        debug!("VDM with {} samples", samples.len());
        Ok(a.solve_vandermonde(main_var, shape, row_sample_values, samples))
    }
}

/// Tests at points for all variables except the main variable `vars[0]` whether the image
/// of a GCD candidate `g` divides the images of `a` and `b`.
///
/// When the images are short enough, they are evaluated directly into dense coefficient
/// lists in the main variable, at all test points in one pass over the terms, and divided
/// there. This avoids building and dividing sparse polynomials at every test point.
struct DivisionTest<'a, F: Field, E: PositiveExponent> {
    polynomials: [&'a MultivariatePolynomial<F, E>; 3],
    vars: &'a [usize],
    /// Degrees in the main variable of `a`, `b` and `g`.
    main_degrees: [usize; 3],
    /// Total degrees of `a`, `b` and `g` in the variables other than the main variable.
    other_degrees: [u64; 3],
    dense: bool,
    /// The number of cached powers of each variable in `vars[1..]`.
    power_counts: Vec<usize>,
    /// For each variable in `vars[1..]`, its powers at all test points: power `e` at point
    /// `j` of `k` points is entry `e * k + j`.
    powers: Vec<Vec<F::Element>>,
    /// The images of `a`, `b` and `g`: coefficient `i` at point `j` is entry
    /// `j * (main_degree + 1) + i`.
    images: [Vec<F::Element>; 3],
    terms: Vec<F::Element>,
}

impl<'a, F: Field, E: PositiveExponent> DivisionTest<'a, F, E> {
    fn new(
        a: &'a MultivariatePolynomial<F, E>,
        b: &'a MultivariatePolynomial<F, E>,
        g: &'a MultivariatePolynomial<F, E>,
        vars: &'a [usize],
    ) -> Self {
        let polynomials = [a, b, g];
        let mut main_degrees = [0; 3];
        let mut other_degrees = [0; 3];
        let mut max_degrees = vec![0; vars.len() - 1];
        for ((p, main_degree), other_degree) in polynomials
            .iter()
            .zip(&mut main_degrees)
            .zip(&mut other_degrees)
        {
            for e in p.exponents_iter() {
                *main_degree = (*main_degree).max(e[vars[0]].to_u32() as usize);
                let mut total = 0;
                for (v, max_degree) in vars[1..].iter().zip(&mut max_degrees) {
                    let d = e[*v].to_u32() as usize;
                    *max_degree = (*max_degree).max(d);
                    total += d as u64;
                }
                *other_degree = (*other_degree).max(total);
            }
        }

        let coefficient_count = main_degrees[0].max(main_degrees[1]) + 1;
        let dense = coefficient_count <= DENSE_UNIVARIATE_GCD_MAX_COEFFICIENTS
            && coefficient_count
                <= (a.nterms() + b.nterms())
                    .saturating_mul(DENSE_UNIVARIATE_GCD_MAX_SPARSITY_RATIO);

        DivisionTest {
            polynomials,
            vars,
            main_degrees,
            other_degrees,
            dense,
            power_counts: max_degrees
                .iter()
                .map(|d| (d + 1).min(POW_CACHE_SIZE))
                .collect(),
            powers: vec![vec![]; vars.len() - 1],
            images: [vec![], vec![], vec![]],
            terms: vec![],
        }
    }

    /// Test at each of `points`, which assign a value to each variable in `vars[1..]`,
    /// whether the image of `g` divides the images of `a` and `b`. Points at which the
    /// image of `g` has a lower degree in the main variable than `g` are skipped.
    ///
    /// Returns the number of points at which the test passed, or `None` if it failed at
    /// one of them.
    fn test(&mut self, points: &[Vec<F::Element>]) -> Option<usize> {
        if !self.dense {
            let mut passed = 0;
            for point in points {
                match self.test_sparse(point) {
                    Some(false) => return None,
                    Some(true) => passed += 1,
                    None => {}
                }
            }
            return Some(passed);
        }

        let field = self.polynomials[0].ring();
        let k = points.len();
        for (i, (powers, count)) in self.powers.iter_mut().zip(&self.power_counts).enumerate() {
            powers.clear();
            powers.resize(count * k, field.zero());
            for (j, point) in points.iter().enumerate() {
                let mut acc = field.one();
                for e in 0..*count {
                    powers[e * k + j] = acc.clone();
                    field.mul_assign(&mut acc, &point[i]);
                }
            }
        }

        for i in 0..3 {
            self.evaluate(i, points);
        }

        let [a_images, b_images, g_images] = &mut self.images;
        let g_len = self.main_degrees[2] + 1;
        let a_len = self.main_degrees[0] + 1;
        let b_len = self.main_degrees[1] + 1;
        let mut passed = 0;
        for j in 0..k {
            let g_image = &g_images[j * g_len..(j + 1) * g_len];
            if field.is_zero(&g_image[g_len - 1]) {
                continue;
            }
            if g_len > 1 {
                let inverse = field.inv(&g_image[g_len - 1]);
                if !Self::dense_divides(
                    field,
                    &mut a_images[j * a_len..(j + 1) * a_len],
                    g_image,
                    &inverse,
                ) || !Self::dense_divides(
                    field,
                    &mut b_images[j * b_len..(j + 1) * b_len],
                    g_image,
                    &inverse,
                ) {
                    return None;
                }
            }
            passed += 1;
        }
        Some(passed)
    }

    /// Evaluate polynomial `index` at all `points` into `self.images[index]`.
    fn evaluate(&mut self, index: usize, points: &[Vec<F::Element>]) {
        let p = self.polynomials[index];
        let field = p.ring();
        let nvars = p.nvars();
        let main = self.vars[0];
        let k = points.len();
        let len = self.main_degrees[index] + 1;
        let image = &mut self.images[index];
        image.clear();
        image.resize(k * len, field.zero());
        self.terms.resize(k, field.zero());
        for (coefficient, exponents) in p.coefficients.iter().zip(p.exponents.chunks_exact(nvars)) {
            for t in &mut self.terms {
                *t = coefficient.clone();
            }
            for (i, v) in self.vars[1..].iter().enumerate() {
                let e = exponents[*v].to_u32() as usize;
                if e == 0 {
                    continue;
                }
                if e < self.power_counts[i] {
                    for (t, x) in self
                        .terms
                        .iter_mut()
                        .zip(&self.powers[i][e * k..(e + 1) * k])
                    {
                        field.mul_assign(t, x);
                    }
                } else {
                    for (t, point) in self.terms.iter_mut().zip(points) {
                        field.mul_assign(t, &field.pow(&point[i], e as u64));
                    }
                }
            }
            let e = exponents[main].to_u32() as usize;
            for (j, t) in self.terms.iter().enumerate() {
                field.add_assign(&mut image[j * len + e], t);
            }
        }
    }

    /// Test whether the dense polynomial `divisor`, whose leading coefficient has the inverse
    /// `inverse`, divides `dividend`. The dividend is overwritten by intermediate results.
    fn dense_divides(
        field: &F,
        dividend: &mut [F::Element],
        divisor: &[F::Element],
        inverse: &F::Element,
    ) -> bool {
        let shift = divisor.len() - 1;
        for i in (shift..dividend.len()).rev() {
            if field.is_zero(&dividend[i]) {
                continue;
            }
            let q = field.mul(&dividend[i], inverse);
            let (low, high) = dividend.split_at_mut(i);
            high[0] = field.zero();
            for (d, c) in low[i - shift..].iter_mut().zip(divisor) {
                field.sub_mul_assign(d, &q, c);
            }
        }
        dividend[..shift.min(dividend.len())]
            .iter()
            .all(|c| field.is_zero(c))
    }

    /// Test at one point with sparse images. Returns `None` if the image of `g` has a lower
    /// degree in the main variable than `g`.
    fn test_sparse(&mut self, point: &[F::Element]) -> Option<bool> {
        let [a, b, g] = self.polynomials;
        let main = self.vars[0];
        let mut cache = (0..a.nvars())
            .map(|v| {
                let d = self.vars[1..]
                    .iter()
                    .position(|w| *w == v)
                    .map_or(0, |i| self.power_counts[i]);
                vec![a.ring().zero(); d]
            })
            .collect::<Vec<_>>();
        let r: Vec<_> = self.vars[1..]
            .iter()
            .cloned()
            .zip(point.iter().cloned())
            .collect();

        let g1 = g.replace_except(main, &r, &mut cache);
        if g1.is_zero() || g1.ldegree(main) != g.degree(main) {
            return None;
        }
        let a1 = a.replace_except(main, &r, &mut cache);
        let b1 = b.replace_except(main, &r, &mut cache);
        Some(g1.is_one() || (a1.try_div(&g1).is_some() && b1.try_div(&g1).is_some()))
    }
}

impl<F: Field + PolynomialGCD<E> + UniformlySampleableRing, E: PositiveExponent>
    MultivariatePolynomial<F, E>
{
    /// Test at random points whether `g` divides `a` and `b` in their main variable `vars[0]`.
    ///
    /// Let `deg` be the total degree in the other variables. If `g` does not divide `a`, the
    /// pseudo-remainder of `a` by `g` in `vars[0]` has a nonzero coefficient of degree at most
    /// `D = deg(a) + (deg_0(a) - deg_0(g) + 1) deg(g)`. At a point where the leading coefficient
    /// of `g` does not vanish, `g` passes the test only if this coefficient vanishes, which
    /// happens at no more than a fraction `D/(size-1)` of the nonzero points. Together with
    /// the point that [`Self::gcd_shape_modular`] already tested, enough points are tested to
    /// bring the probability that a wrong `g` passes all of them below `2^-24`.
    ///
    /// Returns `None` if the field is too small compared to `D` for such a test, or if no test
    /// points are found at which `g` keeps its degree.
    fn probabilistic_division_test(
        a: &Self,
        b: &Self,
        g: &Self,
        vars: &[usize],
        size: u64,
    ) -> Option<bool> {
        let mut test = DivisionTest::new(a, b, g, vars);
        let g_main_degree = test.main_degrees[2] as u64;
        let g_degree = test.other_degrees[2];
        let degree = (0..2)
            .map(|i| {
                let quotient_degree =
                    (test.main_degrees[i] as u64 + 1).saturating_sub(g_main_degree);
                test.other_degrees[i] + quotient_degree * g_degree
            })
            .max()
            .unwrap()
            .max(1);
        let ratio = (size - 1) as f64 / degree as f64;
        if ratio < 16. {
            return None;
        }
        let tests = (24. / ratio.log2()).ceil() as usize - 1;
        if tests == 0 {
            return Some(true);
        }

        // test all points at once, and retry those at which g loses its degree
        let mut rng = rand::rng();
        let mut passed = 0;
        for _ in 0..4 {
            let points: Vec<_> = (passed..tests)
                .map(|_| {
                    vars[1..]
                        .iter()
                        .map(|_| a.ring().sample_uniform_nonzero(&mut rng))
                        .collect::<Vec<_>>()
                })
                .collect();
            match test.test(&points) {
                None => return Some(false),
                Some(n) => passed += n,
            }
            if passed == tests {
                return Some(true);
            }
        }

        None
    }

    /// Compute the gcd shape of two polynomials in a finite field by filling in random
    /// numbers.
    #[instrument(level = "debug", skip_all)]
    #[inline(never)]
    fn gcd_shape_modular(
        a: &Self,
        b: &Self,
        vars: &[usize],         // variables
        bounds: &mut [E],       // degree bounds
        tight_bounds: &mut [E], // tighter degree bounds
    ) -> Option<Self> {
        let lastvar = *vars.last().unwrap();
        debug!("GCD shape modular: vars={vars:?} bounds={bounds:?}");
        debug_assert!(
            (lastvar + 1..a.nvars())
                .all(|variable| a.degree(variable).is_zero() && b.degree(variable).is_zero())
        );

        // if we are in the univariate case, return the univariate gcd
        // TODO: this is a modification of the algorithm!
        if vars.len() == 1 {
            let gg = a.univariate_gcd(b);
            if gg.degree(vars[0]) > bounds[vars[0]] {
                debug!(
                    "Unexpectedly high GCD bound: {} vs {}",
                    gg.degree(vars[0]),
                    bounds[vars[0]]
                );
                return None;
            }
            bounds[vars[0]] = gg.degree(vars[0]); // update degree bound
            return Some(gg);
        }

        // the gcd of the content in the last variable should be 1
        let c = a.multivariate_content_gcd(b, lastvar);
        if !c.is_one() {
            debug!("Content in last variable is not 1, but {}", c);
            // TODO: we assume that a content of -1 is also allowed
            // like in the special case gcd_(-x0*x1,-x0-x0*x1)
            if c.nterms() != 1 || c.coefficients[0] != a.ring().neg(&a.ring().one()) {
                return None;
            }
        }

        let gamma = a
            .lcoeff_last_varorder(vars)
            .univariate_gcd(&b.lcoeff_last_varorder(vars));
        let expected_evaluations = (tight_bounds[lastvar].to_u32() as usize)
            .saturating_add(gamma.ldegree_max().to_u32() as usize)
            .saturating_add(1);
        let mut evaluation_context =
            RepeatedLastVariableEvaluationContext::new(a, b, lastvar, expected_evaluations);

        let mut rng = rand::rng();

        let mut failure_count = 0;

        'newfirstnum: loop {
            // if we had two failures, it may be that the tight degree bound
            // was too tight due to an unfortunate prime/evaluation, so we relax it
            if failure_count == 2 {
                debug!(
                    "Changing tight bound for x{} from {} to {}",
                    lastvar, tight_bounds[lastvar], bounds[lastvar]
                );
                tight_bounds[lastvar] = bounds[lastvar];
                let relaxed_evaluations = (tight_bounds[lastvar].to_u32() as usize)
                    .saturating_add(gamma.ldegree_max().to_u32() as usize)
                    .saturating_add(1);
                if relaxed_evaluations > 1 {
                    evaluation_context.enable_reuse();
                }
            }
            failure_count += 1;

            if let Some(size) = a.ring().size()
                && failure_count * 2 > size
            {
                debug!("Cannot find unique sampling points: prime field is likely too small");
                return None;
            }

            let mut sample_fail_count = 0i64;
            let (v, gamma_value) = loop {
                let r = a.ring().sample_uniform_nonzero(&mut rng);
                let gamma_value = gamma.evaluate_univariate_horner(lastvar, &r);
                if !gamma.ring().is_zero(&gamma_value) {
                    break (r, gamma_value);
                }

                sample_fail_count += 1;
                if let Some(size) = a.ring().size()
                    && sample_fail_count * 2 > size
                {
                    debug!("Cannot find unique sampling points: prime field is likely too small");
                    continue 'newfirstnum;
                }
            };

            debug!("Chosen variable: {}", a.ring().printer(&v));

            // performance dense reconstruction
            let mut gv = evaluation_context.with_evaluations(&v, |av, bv| {
                if vars.len() > 2 {
                    MultivariatePolynomial::gcd_shape_modular(
                        av,
                        bv,
                        &vars[..vars.len() - 1],
                        bounds,
                        tight_bounds,
                    )
                } else {
                    let gg = av.univariate_gcd(bv);
                    if gg.degree(vars[0]) > bounds[vars[0]] {
                        debug!(
                            "Unexpectedly high GCD bound: {} vs {}",
                            gg.degree(vars[0]),
                            bounds[vars[0]]
                        );
                        return None;
                    }
                    bounds[vars[0]] = gg.degree(vars[0]); // update degree bound
                    Some(gg)
                }
            })?;

            debug!(
                "GCD shape suggestion for sample point {} and gamma {}: {}",
                a.ring().printer(&v),
                gamma,
                gv
            );

            // construct a new assumed form
            let gfu = gv.to_univariate_polynomial_list(vars[0]);

            // find a coefficient of x1 in gg that is a monomial (single scaling)
            let mut single_scale = None;
            let mut nx = 0; // count the minimal number of samples needed
            for (i, (c, _e)) in gfu.iter().enumerate() {
                if c.nterms() > nx {
                    nx = c.nterms();
                }
                if c.nterms() == 1 {
                    single_scale = Some(i);
                }
            }

            // In the case of multiple scaling, each sample adds an
            // additional unknown, except for the first
            if single_scale.is_none() {
                let mut nx1 = (gv.nterms() - 1) / (gfu.len() - 1);
                if (gv.nterms() - 1) % (gfu.len() - 1) != 0 {
                    nx1 += 1;
                }
                if nx < nx1 {
                    nx = nx1;
                }
                debug!("Multiple scaling case: sample {} times", nx);
            }

            let mut lc = gv.lcoeff_varorder(vars);

            let mut gseq = vec![gv.clone().mul_coeff(gamma.ring().div(&gamma_value, &lc))];
            let mut vseq = vec![v];

            // sparse reconstruction
            debug!(
                "Sparse reconstruction to bound {} + {}",
                tight_bounds[lastvar],
                gamma.ldegree_max()
            );
            'newnum: loop {
                if gseq.len()
                    == (tight_bounds[lastvar].to_u32() + gamma.ldegree_max().to_u32() + 1) as usize
                {
                    break;
                }

                let (v, gamma_value) = loop {
                    let v = a.ring().sample_uniform_nonzero(&mut rng);
                    let gamma_value = gamma.evaluate_univariate_horner(lastvar, &v);
                    if !gamma.ring().is_zero(&gamma_value) {
                        // we need unique sampling points
                        if !vseq.contains(&v) {
                            break (v, gamma_value);
                        }
                    }

                    sample_fail_count += 1;
                    if let Some(size) = a.ring().size()
                        && sample_fail_count * 2 > size
                    {
                        debug!(
                            "Cannot find unique sampling points: prime field is likely too small"
                        );
                        continue 'newfirstnum;
                    }
                };

                let rec = evaluation_context.with_evaluations(&v, |av, bv| {
                    if let Some(single_scale) = single_scale {
                        Self::construct_new_image_single_scale(
                            av,
                            bv,
                            av.degree(vars[0]),
                            bv.degree(vars[0]),
                            bounds,
                            single_scale,
                            &vars[1..vars.len() - 1],
                            vars[0],
                            &gfu,
                            false,
                        )
                    } else {
                        Self::construct_new_image_multiple_scales(
                            av,
                            bv,
                            // NOTE: different from paper where they use a.degree(..)
                            // it could be that the degree in av is lower than that of a
                            // which means the sampling will never terminate
                            av.degree(vars[0]),
                            bv.degree(vars[0]),
                            bounds,
                            &vars[1..vars.len() - 1],
                            vars[0],
                            &gfu,
                            false,
                        )
                    }
                });

                match rec {
                    Ok(r) => {
                        gv = r;
                    }
                    Err(GCDError::BadOriginalImage) => {
                        debug!("Bad original image");
                        continue 'newfirstnum;
                    }
                    Err(GCDError::BadCurrentImage) => {
                        debug!("Bad current image");
                        sample_fail_count += 1;

                        if let Some(size) = a.ring().size()
                            && sample_fail_count * 2 > size
                        {
                            debug!("Too many bad current images: prime field is likely too small");
                            continue 'newfirstnum;
                        }

                        continue 'newnum;
                    }
                }

                lc = gv.lcoeff_varorder(vars);

                gseq.push(gv.clone().mul_coeff(gamma.ring().div(&gamma_value, &lc)));
                vseq.push(v);
            }

            // use interpolation to construct x_n dependence
            let mut gc = if vars.len() == 2 {
                Self::dense_bivariate_newton_interpolation(&vseq, &gseq, vars[0], lastvar)
            } else {
                None
            }
            .unwrap_or_else(|| Self::newton_interpolation(&vseq, &gseq, lastvar));
            // remove content in x_n (wrt all other variables)
            let cont = gc.multivariate_content(lastvar);
            if !cont.is_one() {
                debug!("Removing content in x{}: {}", lastvar, cont);
                gc = gc.try_div(&cont).unwrap();
            }

            // do a probabilistic division test
            let max_restarts = sample_restart_limit(a.ring());
            let mut restarts = 0;
            let mut test = DivisionTest::new(a, b, &gc, vars);
            let passed = loop {
                restarts += 1;
                if restarts > max_restarts {
                    debug!("No test point keeps the degree: field is likely too small");
                    return None;
                }

                let point: Vec<_> = vars[1..]
                    .iter()
                    .map(|_| a.ring().sample_uniform_nonzero(&mut rng))
                    .collect();
                match test.test(&[point]) {
                    Some(0) => {}
                    Some(_) => break true,
                    None => break false,
                }
            };

            if passed {
                return Some(gc);
            }

            // if the gcd is bad, we had a bad number
            debug!(
                "Division test failed: gcd may be bad or probabilistic division test is unlucky: g {}",
                gc
            );
        }
    }
}

impl<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent> MultivariatePolynomial<R, E> {
    /// Necessary exponent conditions for dividing inputs after monomial shifts
    /// and common exponent scales have been removed by `gcd_impl`.
    fn gcd_trial_division_shape_allows(
        &self,
        divisor: &Self,
        dividend_metadata: &GcdInputMetadata<E>,
        divisor_metadata: &GcdInputMetadata<E>,
        base_degrees: &[Option<E>],
        variables: &[usize],
    ) -> bool {
        let degree = |metadata: &GcdInputMetadata<E>, v: usize| {
            let d = metadata.shifted_degree(v);
            base_degrees[v].map_or(d, |base| d / base)
        };
        let mut constant_quotient = true;
        for v in 0..self.nvars() {
            let a_degree = degree(dividend_metadata, v);
            let b_degree = degree(divisor_metadata, v);
            if a_degree < b_degree {
                return false;
            }
            let quotient_degree = a_degree - b_degree;
            constant_quotient &= quotient_degree.is_zero();
            // Both extreme lexicographic monomials multiply without cancellation.
            // Their quotient exponents must fit the quotient's coordinate degrees.
            for (a, b) in [
                (self.exponents(0)[v], divisor.exponents(0)[v]),
                (
                    self.exponents(self.nterms() - 1)[v],
                    divisor.exponents(divisor.nterms() - 1)[v],
                ),
            ] {
                if a < b || a - b > quotient_degree {
                    return false;
                }
            }
        }
        if constant_quotient {
            return self.exponents == divisor.exponents;
        }

        let Some(&first_variable) = variables.first() else {
            return true;
        };
        if self.nvars() > 8
            || degree(dividend_metadata, first_variable) != degree(divisor_metadata, first_variable)
        {
            return true;
        }
        // The quotient is independent of the first active variable. Therefore
        // the leading coefficient polynomials in that variable multiply by the
        // same quotient, and must reproduce its full coordinate degree bounds.
        // These leading faces are contiguous in lexicographic order.
        let face_bounds = |p: &Self| {
            let last = p.exponents(p.nterms() - 1);
            let mut minimum = [E::zero(); 8];
            let mut maximum = [E::zero(); 8];
            minimum[..p.nvars()].copy_from_slice(last);
            maximum[..p.nvars()].copy_from_slice(last);
            for row in (0..p.nterms() - 1).rev() {
                let exponents = p.exponents(row);
                if exponents[first_variable] != last[first_variable] {
                    break;
                }
                for v in 0..p.nvars() {
                    minimum[v] = minimum[v].min(exponents[v]);
                    maximum[v] = maximum[v].max(exponents[v]);
                }
            }
            (minimum, maximum)
        };
        let (a_min, a_max) = face_bounds(self);
        let (b_min, b_max) = face_bounds(divisor);
        (0..self.nvars()).all(|v| {
            // The normalized inputs both have minimum degree zero in each variable,
            // so any exact quotient must also have minimum degree zero.
            a_min[v] == b_min[v]
                && a_max[v] >= b_max[v]
                && a_max[v] - b_max[v] == degree(dividend_metadata, v) - degree(divisor_metadata, v)
        })
    }

    /// Returns the scalar GCD of two polynomials when degree-preserving images prove that no
    /// polynomial variable occurs in their common divisor.
    fn try_constant_gcd_from_bounds(
        left: &Self,
        right: &Self,
        variables: &[usize],
    ) -> Option<Self> {
        let bounds = R::get_gcd_var_bounds(left, right, variables);
        if variables
            .iter()
            .any(|variable| !bounds[*variable].is_zero())
        {
            return None;
        }

        Some(R::gcd_of_contents(left, right))
    }

    /// Estimates whether testing the full polynomial GCD for constantness is cheaper than
    /// recursively computing the two coefficient layers of a linear input.
    fn should_screen_before_linear_content(
        left: &Self,
        right: &Self,
        left_metadata: &GcdInputMetadata<E>,
        right_metadata: &GcdInputMetadata<E>,
        base_degrees: &[Option<E>],
        variables: &[usize],
    ) -> bool {
        if variables.len() < 3 {
            return false;
        }

        let normalized_degree = |metadata: &GcdInputMetadata<E>, variable: usize| {
            let degree = metadata.shifted_degree(variable);
            base_degrees[variable].map_or(degree, |base| degree / base)
        };
        if variables.iter().any(|variable| {
            normalized_degree(left_metadata, *variable).to_u32() as usize
                > FUSED_GCD_BOUND_MAX_DEGREE
                || normalized_degree(right_metadata, *variable).to_u32() as usize
                    > FUSED_GCD_BOUND_MAX_DEGREE
        }) {
            return false;
        }

        let mut coefficient_gcd_work = None;
        for (polynomial, metadata) in [(left, left_metadata), (right, right_metadata)] {
            if let Some(variable) =
                (0..polynomial.nvars()).find(|v| normalized_degree(metadata, *v) == E::one())
            {
                let leading_terms = polynomial.terms_with_max_degree(variable);
                let trailing_terms = polynomial.nterms().saturating_sub(leading_terms);
                coefficient_gcd_work =
                    Some((leading_terms as u128).saturating_mul(trailing_terms as u128));
                break;
            }
        }
        let Some(coefficient_gcd_work) = coefficient_gcd_work.filter(|work| *work > 0) else {
            return false;
        };

        let scan_width = variables.len().saturating_mul(2).saturating_add(1) as u128;
        let scan_work =
            (left.nterms().saturating_add(right.nterms()) as u128).saturating_mul(scan_width);
        let dense_image_work = variables.iter().fold(0u128, |work, variable| {
            let left_degree = normalized_degree(left_metadata, *variable).to_u32() as u128 + 1;
            let right_degree = normalized_degree(right_metadata, *variable).to_u32() as u128 + 1;
            work.saturating_add(left_degree.saturating_mul(right_degree))
        });
        let bound_work = scan_work.saturating_add(dense_image_work);
        coefficient_gcd_work >= bound_work
    }

    /// Get the content of a multivariate polynomial viewed as a
    /// univariate polynomial in `x`.
    #[instrument(level = "trace", skip_all)]
    pub fn univariate_content(&self, x: usize) -> MultivariatePolynomial<R, E> {
        // A scalar leading coefficient rules out content in the other variables.
        // Avoid constructing all coefficient polynomials just to discover that
        // their GCD is the normalized scalar content. Keep the single-coefficient
        // case on the existing path, which returns that coefficient unchanged.
        if self.nterms() > 1 {
            let mut degree = E::zero();
            let mut scalar_leading_coefficient = false;
            for exponents in self.exponents_iter() {
                if exponents[x] > degree {
                    degree = exponents[x];
                    scalar_leading_coefficient = exponents
                        .iter()
                        .enumerate()
                        .all(|(variable, exponent)| variable == x || exponent.is_zero());
                } else if exponents[x] == degree {
                    scalar_leading_coefficient = false;
                }
            }
            if scalar_leading_coefficient {
                return R::gcd_of_contents(self, self);
            }
        }
        let a = self.to_univariate_polynomial_list(x);

        let mut f = Vec::with_capacity(a.len());
        for (c, _) in a {
            f.push(c);
        }

        PolynomialGCD::gcd_multiple(f)
    }

    /// Get the content of a multivariate polynomial viewed as a
    /// univariate polynomial in `x` and `y`.
    pub fn bivariate_content(&self, x: usize, y: usize) -> MultivariatePolynomial<R, E> {
        let af = self.to_multivariate_polynomial_list(&[x, y], true);
        PolynomialGCD::gcd_multiple(af.into_values().collect())
    }

    /// Get the content of a multivariate polynomial viewed as a
    /// multivariate polynomial in all variables except `x`.
    pub fn multivariate_content(&self, x: usize) -> MultivariatePolynomial<R, E> {
        let af = self.to_multivariate_polynomial_list(&[x], false);
        PolynomialGCD::gcd_multiple(af.into_values().collect())
    }

    /// Compute the gcd of the univariate content in `x`.
    pub fn univariate_content_gcd(
        &self,
        b: &MultivariatePolynomial<R, E>,
        x: usize,
    ) -> MultivariatePolynomial<R, E> {
        let af = self.to_univariate_polynomial_list(x);
        let bf = b.to_univariate_polynomial_list(x);

        let mut f = Vec::with_capacity(af.len() + bf.len());
        for (c, _) in af.into_iter().chain(bf.into_iter()) {
            f.push(c);
        }

        PolynomialGCD::gcd_multiple(f)
    }

    /// Get the GCD of the contents of a polynomial and another one,
    /// viewed as a multivariate polynomial in all variables except `x`.
    pub fn multivariate_content_gcd(
        &self,
        b: &MultivariatePolynomial<R, E>,
        x: usize,
    ) -> MultivariatePolynomial<R, E> {
        // If the lexicographic leading term omits x, no other term can have
        // the same exponents outside x: a positive x exponent would sort later.
        // Thus one coefficient polynomial in x is a nonzero scalar, which
        // confines the common content to the coefficient ring. Two nonzero
        // inputs also ensure that the collection GCD uses normalized output.
        if !self.is_zero()
            && !b.is_zero()
            && self.variables() == b.variables()
            && self.ring() == b.ring()
            && (self.last_exponents()[x].is_zero() || b.last_exponents()[x].is_zero())
        {
            return R::gcd_of_contents(self, b);
        }
        let af = self.to_multivariate_polynomial_list(&[x], false);
        let bf = b.to_multivariate_polynomial_list(&[x], false);

        let f = af.into_values().chain(bf.into_values()).collect();

        PolynomialGCD::gcd_multiple(f)
    }

    /// Apply a GCD repeatedly to a list of polynomials.
    #[inline(always)]
    pub fn repeated_gcd(mut f: Vec<MultivariatePolynomial<R, E>>) -> MultivariatePolynomial<R, E> {
        if f.len() == 1 {
            return f.swap_remove(0);
        }

        if f.len() == 2 {
            return f[0].gcd(&f[1]);
        }

        f.sort_unstable_by_key(|p| p.nterms());

        let mut gcd = f.pop().unwrap();
        for p in f {
            if R::one_is_gcd_unit() && gcd.is_one() {
                return gcd;
            }

            gcd = gcd.gcd(&p);
        }
        gcd
    }

    /// Compute a standard GCD-free basis. The input should not
    /// contain 0 or units.
    pub fn gcd_free_basis(mut polys: Vec<Self>) -> Vec<Self> {
        let mut i = 0;
        while i + 1 < polys.len() {
            if polys[i].is_one() {
                i += 1;
                continue;
            }

            let mut j = i + 1;
            while j < polys.len() {
                if polys[j].is_one() {
                    j += 1;
                    continue;
                }

                let (g, left, right) = polys[i].gcd_with_cofactors_cow(&polys[j]);
                if !g.is_one() {
                    let (left, right) = (left.into_owned(), right.into_owned());
                    polys[i] = left;
                    polys[j] = right;
                    polys.push(g);
                }

                j += 1;
            }

            i += 1;
        }

        polys.retain(|p| !p.is_one());
        polys
    }

    /// Compute the GCD for simple cases.
    #[inline(always)]
    fn simple_gcd(&self, b: &MultivariatePolynomial<R, E>) -> Option<MultivariatePolynomial<R, E>> {
        if self == b {
            return Some(self.clone());
        }

        if self.is_zero() {
            return Some(b.clone());
        }
        if b.is_zero() {
            return Some(self.clone());
        }

        if self.is_one() {
            return Some(self.clone());
        }

        if b.is_one() {
            return Some(b.clone());
        }

        if self.is_constant() {
            let mut gcd = self.coefficients[0].clone();
            for c in &b.coefficients {
                gcd = self.ring().gcd(&gcd, c);
                if R::one_is_gcd_unit() && self.ring().is_one(&gcd) {
                    break;
                }
            }
            return Some(self.constant(gcd));
        }

        if b.is_constant() {
            let mut gcd = b.coefficients[0].clone();
            for c in &self.coefficients {
                gcd = self.ring().gcd(&gcd, c);
                if R::one_is_gcd_unit() && self.ring().is_one(&gcd) {
                    break;
                }
            }
            return Some(self.constant(gcd));
        }

        None
    }

    /// Compute the gcd of two multivariate polynomials.
    #[instrument(skip_all)]
    #[inline]
    pub fn gcd(&self, b: &MultivariatePolynomial<R, E>) -> MultivariatePolynomial<R, E> {
        self.gcd_impl(b, None)
    }

    /// Compute the normalized gcd `g` of `self` and `b` together with the exact
    /// cofactors `self/g` and `b/g`.
    ///
    /// The cofactors are taken from the GCD algorithm whenever it already computed them
    /// (for example during certification) and are otherwise obtained by exact division.
    /// They satisfy `self == g * (self/g)` and `b == g * (b/g)` exactly, so they are not
    /// normalized themselves. When the variable maps of the inputs differ, the gcd and
    /// the cofactors are expressed in the unified map. If both inputs are zero, the gcd
    /// and the cofactors are zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::{atom::AtomCore, domains::integer::Z, parse, symbol};
    ///
    /// let (x, y) = symbol!("x", "y");
    /// let a = parse!("(x+y)*(x-2)").to_polynomial::<_, u8>(&Z, [x, y]);
    /// let b = parse!("(x+y)*(x+3)").to_polynomial::<_, u8>(&Z, [x, y]);
    /// let (g, a_g, b_g) = a.gcd_with_cofactors(&b);
    /// assert_eq!(&g * &a_g, a);
    /// assert_eq!(&g * &b_g, b);
    /// ```
    pub fn gcd_with_cofactors(&self, b: &Self) -> (Self, Self, Self) {
        let (g, left, right) = self.gcd_with_cofactors_cow(b);
        (g, left.into_owned(), right.into_owned())
    }

    /// Compute the gcd `g` of `self` and `b` together with the exact cofactors `self/g`
    /// and `b/g`, borrowing an input as its own cofactor when `g` is one.
    ///
    /// See [`Self::gcd_with_cofactors`] for the guarantees on the cofactors.
    pub fn gcd_with_cofactors_cow<'a>(
        &'a self,
        b: &'a Self,
    ) -> (Self, Cow<'a, Self>, Cow<'a, Self>) {
        if self.variables() != b.variables() {
            // compute everything in the unified variable map
            let (g, left, right) = self.clone().into_gcd_with_cofactors(b.clone());
            return (g, Cow::Owned(left), Cow::Owned(right));
        }

        let mut cofactors = None;
        let gcd = self.gcd_impl(b, Some(&mut cofactors));

        if gcd.is_one() {
            // checked first, since a gcd normalized to one need not be a scalar multiple
            // of the polynomial from which the cofactors were computed (e.g. for floats)
            return (gcd, Cow::Borrowed(self), Cow::Borrowed(b));
        }

        if let Some((left, right)) = cofactors {
            return (gcd, Cow::Owned(left), Cow::Owned(right));
        }

        let left = Self::cofactor_by_division(Cow::Borrowed(self), &gcd);
        let right = Self::cofactor_by_division(Cow::Borrowed(b), &gcd);
        (gcd, left, right)
    }

    /// Compute the gcd of `self` and `b` together with the exact cofactors, consuming the
    /// inputs so that they can be returned unchanged when the gcd is one.
    ///
    /// See [`Self::gcd_with_cofactors`] for the guarantees on the cofactors.
    pub fn into_gcd_with_cofactors(mut self, mut b: Self) -> (Self, Self, Self) {
        if self.variables() != b.variables() {
            self.unify_variables(&mut b);
        }

        let mut cofactors = None;
        let gcd = self.gcd_impl(&b, Some(&mut cofactors));

        if gcd.is_one() {
            return (gcd, self, b);
        }

        if let Some((left, right)) = cofactors {
            return (gcd, left, right);
        }

        let left = Self::cofactor_by_division(Cow::Owned(self), &gcd).into_owned();
        let right = Self::cofactor_by_division(Cow::Owned(b), &gcd).into_owned();
        (gcd, left, right)
    }

    /// Compute a normalized gcd together with the cofactors only if the GCD algorithm
    /// produced them itself, without falling back to division.
    #[cfg(test)]
    pub(crate) fn gcd_with_retained_cofactors(&self, b: &Self) -> (Self, Option<(Self, Self)>) {
        let mut cofactors = None;
        let gcd = self.gcd_impl(b, Some(&mut cofactors));
        (gcd, cofactors)
    }

    /// Compute `p / g` for a gcd `g` of `p` with the same variable map, avoiding a
    /// polynomial division when `g` is one, a constant, or an associate of `p`.
    fn cofactor_by_division<'a>(p: Cow<'a, Self>, g: &Self) -> Cow<'a, Self> {
        if g.is_one() {
            return p;
        }
        if p.is_zero() || g.is_zero() {
            // gcd(0, 0) = 0; any cofactor works, choose zero
            return Cow::Owned(p.zero());
        }
        if g.is_constant() {
            return Cow::Owned(p.into_owned().div_coeff(&g.lcoeff()));
        }
        if p.nterms() == g.nterms() && p.exponents == g.exponents {
            // `p` is an associate of `g` exactly when it is a scalar multiple of it
            let (unit, rem) = g.ring().quot_rem(&p.lcoeff(), &g.lcoeff());
            if g.ring().is_zero(&rem)
                && p.coefficients
                    .iter()
                    .zip(&g.coefficients)
                    .all(|(pc, gc)| g.ring().mul(gc, &unit) == *pc)
            {
                return Cow::Owned(p.constant(unit));
            }
        }
        Cow::Owned(R::divide_by_gcd(&p, g))
    }

    #[inline]
    fn gcd_impl(&self, b: &Self, cofactors: Option<&mut Option<(Self, Self)>>) -> Self {
        debug!("gcd of {} and {}", self, b);

        if let Some(g) = self.simple_gcd(b) {
            debug!("Simple {} ", g);
            if g.is_zero() {
                // gcd(0, 0) = 0 cannot be normalized
                return g;
            }
            return PolynomialGCD::normalize(g);
        }

        self.gcd_nontrivial(b, cofactors)
    }

    // Keep the simple-GCD path inlineable; share the full multivariate algorithm.
    #[inline(never)]
    fn gcd_nontrivial(&self, b: &Self, cofactors: Option<&mut Option<(Self, Self)>>) -> Self {
        // a and b are only copied when needed
        let mut a = Cow::Borrowed(self);
        let mut b = Cow::Borrowed(b);

        if self.variables() != b.variables() {
            a.to_mut().unify_variables(b.to_mut());
        }

        let a_metadata = GcdInputMetadata::scan(&a);
        let b_metadata = GcdInputMetadata::scan(&b);

        // Retain the common part of the two monomial factors for the result,
        // then remove each input's complete monomial factor before computing
        // the polynomial part of the GCD.
        let shared_degree: SmallVec<[E; INLINED_EXPONENTS]> = a_metadata
            .variables
            .iter()
            .zip(&b_metadata.variables)
            .map(|(left, right)| left.min_degree.min(right.min_degree))
            .collect();
        a_metadata.remove_monomial_shift(&mut a);
        b_metadata.remove_monomial_shift(&mut b);

        let mut base_degree: SmallVec<[Option<E>; INLINED_EXPONENTS]> = smallvec![None; a.nvars()];

        if let Some(g) = MultivariatePolynomial::simple_gcd(&a, &b) {
            return rescale_gcd(g, &shared_degree, &base_degree, &a.constant(a.ring().one()));
        }

        // check if the polynomials are functions of x^n, n > 1
        let mut unresolved_base_degrees = a.nvars();
        'base_degrees: for p in [&a, &b] {
            for t in p.into_iter() {
                for (md, v) in base_degree.iter_mut().zip(t.exponents) {
                    if !v.is_zero() {
                        if let Some(mm) = md.as_mut() {
                            if *mm != E::one() {
                                *mm = mm.gcd(v);
                                if *mm == E::one() {
                                    unresolved_base_degrees -= 1;
                                }
                            }
                        } else {
                            *md = Some(*v);
                            if *v == E::one() {
                                unresolved_base_degrees -= 1;
                            }
                        }
                    }
                }

                if unresolved_base_degrees == 0 {
                    break 'base_degrees;
                }
            }
        }

        // rename x^base_deg to x
        if base_degree
            .iter()
            .any(|d| d.is_some() && d.unwrap() > E::one())
        {
            let aa = a.to_mut();
            for e in aa.exponents_iter_mut() {
                for (v, d) in e.iter_mut().zip(&base_degree) {
                    if let Some(d) = d {
                        *v = *v / *d;
                    }
                }
            }

            let bb = b.to_mut();
            for e in bb.exponents_iter_mut() {
                for (v, d) in e.iter_mut().zip(&base_degree) {
                    if let Some(d) = d {
                        *v = *v / *d;
                    }
                }
            }
        }

        /// Undo simplifications made to the input polynomials and normalize the gcd.
        #[inline(always)]
        fn rescale_gcd<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent>(
            mut g: MultivariatePolynomial<R, E>,
            shared_degree: &[E],
            base_degree: &[Option<E>],
            content: &MultivariatePolynomial<R, E>,
        ) -> MultivariatePolynomial<R, E> {
            if !content.is_one() {
                g = g * content;
            }

            if shared_degree.iter().any(|d| *d > E::from_u32(0))
                || base_degree
                    .iter()
                    .any(|d| d.map(|bd| bd > E::one()).unwrap_or(false))
            {
                for e in g.exponents_iter_mut() {
                    for ((v, d), s) in e.iter_mut().zip(base_degree).zip(shared_degree) {
                        if let Some(d) = d {
                            *v = *v * *d;
                        }

                        *v += *s;
                    }
                }
            }

            PolynomialGCD::normalize(g)
        }

        // Restore each quotient's independent monomial shift and exponent scale,
        // accounting for the unit chosen when normalizing the GCD.
        let restore_cofactor =
            |mut quotient: Self, metadata: &GcdInputMetadata<E>, unit: &R::Element| {
                for exponents in quotient.exponents_iter_mut() {
                    for (((exponent, base), shared), variable) in exponents
                        .iter_mut()
                        .zip(&base_degree)
                        .zip(&shared_degree)
                        .zip(&metadata.variables)
                    {
                        if let Some(base) = base {
                            *exponent = *exponent * *base;
                        }
                        *exponent += variable.min_degree - *shared;
                    }
                }
                if !quotient.ring().is_one(unit) {
                    quotient = quotient.mul_coeff(unit.clone());
                }
                quotient
            };

        if let Some((g, left, right)) = PolynomialGCD::heuristic_gcd(&a, &b) {
            debug!("Heuristic gcd succeeded: {}", g);
            let leading = cofactors.as_ref().map(|_| g.lcoeff().clone());
            let gcd = rescale_gcd(g, &shared_degree, &base_degree, &a.constant(a.ring().one()));
            if let Some(output) = cofactors
                && !gcd.is_one()
            {
                // The heuristic already certified both quotients.
                let unit = gcd.ring().quot_rem(&leading.unwrap(), &gcd.lcoeff()).0;
                *output = Some((
                    restore_cofactor(left, &a_metadata, &unit),
                    restore_cofactor(right, &b_metadata, &unit),
                ));
            }
            return gcd;
        }

        // store which variables appear in which expression
        let scratch: SmallVec<[i32; INLINED_EXPONENTS]> = (0..a.nvars())
            .map(|variable| {
                i32::from(a_metadata.occurs_after_shift(variable))
                    | i32::from(b_metadata.occurs_after_shift(variable)) << 1
            })
            .collect();

        if a == b {
            debug!("Equal {} ", a);
            return rescale_gcd(a.into_owned(), &shared_degree, &base_degree, &b.one());
        }

        // compute the gcd efficiently if some variables do not occur in both
        // polynomials
        if scratch.iter().any(|x| *x > 0 && *x < 3) {
            let inca: SmallVec<[_; INLINED_EXPONENTS]> = scratch
                .iter()
                .enumerate()
                .filter_map(|(i, v)| if *v == 1 || *v == 3 { Some(i) } else { None })
                .collect();

            let incb: SmallVec<[_; INLINED_EXPONENTS]> = scratch
                .iter()
                .enumerate()
                .filter_map(|(i, v)| if *v == 2 || *v == 3 { Some(i) } else { None })
                .collect();

            // extract the variables of b in the coefficient of a and vice versa
            let a1 = a.to_multivariate_polynomial_list(&incb, false);
            let b1 = b.to_multivariate_polynomial_list(&inca, false);

            let f = a1.into_values().chain(b1.into_values()).collect();

            return rescale_gcd(
                PolynomialGCD::gcd_multiple(f),
                &shared_degree,
                &base_degree,
                &a.one(),
            );
        }

        let mut vars: SmallVec<[_; INLINED_EXPONENTS]> = scratch
            .iter()
            .enumerate()
            .filter_map(|(i, v)| if *v == 3 { Some(i) } else { None })
            .collect();

        if Self::should_screen_before_linear_content(
            &a,
            &b,
            &a_metadata,
            &b_metadata,
            &base_degree,
            &vars,
        ) && let Some(gcd) = Self::try_constant_gcd_from_bounds(&a, &b, &vars)
        {
            return rescale_gcd(gcd, &shared_degree, &base_degree, &a.one());
        }

        // try if b divides a or vice versa, doing a heuristical length check first
        if a.nterms() >= b.nterms()
            && a.gcd_trial_division_shape_allows(&b, &a_metadata, &b_metadata, &base_degree, &vars)
            && let Some(quotient) = a.try_div(&b)
        {
            let leading = b.lcoeff();
            let one = a.one();
            let gcd = rescale_gcd(b.into_owned(), &shared_degree, &base_degree, &one);
            if let Some(output) = cofactors {
                let unit = gcd.ring().quot_rem(&leading, &gcd.lcoeff()).0;
                *output = Some((
                    restore_cofactor(quotient, &a_metadata, &unit),
                    restore_cofactor(one, &b_metadata, &unit),
                ));
            }
            return gcd;
        }
        if a.nterms() <= b.nterms()
            && b.gcd_trial_division_shape_allows(&a, &b_metadata, &a_metadata, &base_degree, &vars)
            && let Some(quotient) = b.try_div(&a)
        {
            let leading = a.lcoeff();
            let one = b.one();
            let gcd = rescale_gcd(a.into_owned(), &shared_degree, &base_degree, &one);
            if let Some(output) = cofactors {
                let unit = gcd.ring().quot_rem(&leading, &gcd.lcoeff()).0;
                *output = Some((
                    restore_cofactor(one, &a_metadata, &unit),
                    restore_cofactor(quotient, &b_metadata, &unit),
                ));
            }
            return gcd;
        }

        // check if the polynomial is linear in a variable and compute the gcd using the univariate content
        for (p1_is_a, p1, p2, metadata) in [
            (true, &a, &b, &a_metadata),
            (false, &b, &a, &b_metadata),
        ] {
            if let Some(var) = (0..p1.nvars()).find(|v| {
                let degree = metadata.shifted_degree(*v);
                base_degree[*v].is_some_and(|base| degree / base == E::one())
            }) {
                let mut cont = p1.univariate_content(var);

                let p1_prim = p1.as_ref() / &cont;

                // p1 = p1_content * p1_prim, retained only for the cofactors
                let p1_content = cofactors.as_ref().map(|_| cont.clone());

                if !cont.is_one() || !R::one_is_gcd_unit() {
                    if cont.is_constant() {
                        let scalar_content = p2.ring().gcd(&cont.get_constant(), &p2.content());
                        cont = cont.constant(scalar_content);
                    } else {
                        let cont_p2 = p2.univariate_content(var);
                        cont = cont.gcd(&cont_p2);
                    }
                }

                if let Some(p2_quotient) = p2.try_div(&p1_prim) {
                    let Some(output) = cofactors else {
                        return rescale_gcd(p1_prim, &shared_degree, &base_degree, &cont);
                    };

                    // with g = p1_prim * cont: p1 / g = p1_content / cont and p2 / g = p2_quotient / cont
                    let leading = p1.ring().mul(&p1_prim.lcoeff(), &cont.lcoeff());
                    let p1_content = p1_content.unwrap();
                    let (p1_quotient, p2_quotient) = if cont.is_one() {
                        (p1_content, p2_quotient)
                    } else if cont.is_constant() {
                        let c = cont.lcoeff();
                        (p1_content.div_coeff(&c), p2_quotient.div_coeff(&c))
                    } else {
                        (&p1_content / &cont, &p2_quotient / &cont)
                    };
                    let gcd = rescale_gcd(p1_prim, &shared_degree, &base_degree, &cont);
                    let unit = gcd.ring().quot_rem(&leading, &gcd.lcoeff()).0;
                    let (left, right) = if p1_is_a {
                        (p1_quotient, p2_quotient)
                    } else {
                        (p2_quotient, p1_quotient)
                    };
                    *output = Some((
                        restore_cofactor(left, &a_metadata, &unit),
                        restore_cofactor(right, &b_metadata, &unit),
                    ));
                    return gcd;
                } else {
                    return rescale_gcd(
                        cont,
                        &shared_degree,
                        &base_degree,
                        &p1.constant(p1.ring().one()),
                    );
                }
            }
        }

        // find upper bounds for all variables
        let mut bounds = R::get_gcd_var_bounds(&a, &b, &vars);

        // if all bounds are 0, the gcd is a constant
        if bounds.iter().all(|x| x.is_zero()) {
            return rescale_gcd(
                R::gcd_of_contents(&a, &b),
                &shared_degree,
                &base_degree,
                &a.one(),
            );
        }

        // if some variables do not appear in the gcd, split the polynomials in these variables
        if bounds.iter().any(|x| x.is_zero()) {
            let zero_bound: SmallVec<[_; INLINED_EXPONENTS]> = bounds
                .iter()
                .enumerate()
                .filter_map(|(i, v)| {
                    if *v == E::zero() && a_metadata.occurs_after_shift(i) {
                        Some(i)
                    } else {
                        None
                    }
                })
                .collect();

            if !zero_bound.is_empty() {
                let a1 = a.to_multivariate_polynomial_list(&zero_bound, true);
                let b1 = b.to_multivariate_polynomial_list(&zero_bound, true);

                let f = a1.into_values().chain(b1.into_values()).collect();

                return rescale_gcd(
                    PolynomialGCD::gcd_multiple(f),
                    &shared_degree,
                    &base_degree,
                    &a.one(),
                );
            }
        }

        // Determine a good variable ordering
        let first_variable_index = (0..vars.len())
            .min_by_key(|i| {
                let var = vars[*i];
                let max_terms = a
                    .terms_with_max_degree(var)
                    .min(b.terms_with_max_degree(var));
                debug!("{var}: bounds: {}, max terms {}", bounds[var], max_terms);
                bounds[var].to_u32() as usize + max_terms
            })
            .unwrap();
        vars.swap(0, first_variable_index);
        vars[1..].sort_by(|&i, &j| bounds[j].cmp(&bounds[i])); // sort descending
        debug!("Order: {:?}", vars);

        let normalized_degrees = |metadata: &GcdInputMetadata<E>| {
            metadata
                .variables
                .iter()
                .zip(&base_degree)
                .map(|(variable, base)| {
                    base.map_or(variable.max_degree - variable.min_degree, |base| {
                        (variable.max_degree - variable.min_degree) / base
                    })
                })
                .collect::<SmallVec<[E; INLINED_EXPONENTS]>>()
        };
        let a_degrees = normalized_degrees(&a_metadata);
        let b_degrees = normalized_degrees(&b_metadata);
        if let Some(g) = PolynomialGCD::gcd_with_precontent_plan(
            a.as_ref(),
            b.as_ref(),
            &vars,
            &bounds,
            &a_degrees,
            &b_degrees,
        ) {
            return rescale_gcd(g, &shared_degree, &base_degree, &a.one());
        }

        // Retain the removed content only when the caller also needs cofactors.
        let mut cofactor_contents = None;
        // strip the gcd of the univariate contents wrt the new first variable
        let content = if vars.len() > 1 {
            let c_a = a.univariate_content(vars[0]);
            let c_b = b.univariate_content(vars[0]);
            let c_g = c_a.gcd(&c_b);
            debug!("GCD of content: {}", c_g);

            if !c_a.is_one() {
                a = Cow::Owned(a.as_ref() / &c_a);
            }

            if !c_b.is_one() {
                b = Cow::Owned(b.as_ref() / &c_b);
            }

            // TODO: lower bounds?
            // for (bound, content_degree) in bounds.iter_mut().zip(0..content.nvars()) {
            //     let content_degree = content.degree(content_degree);
            //     *bound = if *bound > content_degree {
            //         *bound - content_degree
            //     } else {
            //         E::zero()
            //     };
            // }

            // even if variables got removed, benchmarks show that it is not
            // worth it do restart the gcd computation
            if cofactors.is_some() {
                cofactor_contents = Some((c_a, c_b));
            }
            c_g
        } else {
            // get the integer content for univariate polynomials
            let uca = a.content();
            let ucb = b.content();
            let content = a.ring().gcd(&uca, &ucb);
            let p = a.zero_with_capacity(1);
            if cofactors.is_some() {
                cofactor_contents = Some((a.constant(uca.clone()), b.constant(ucb.clone())));
            }

            if !a.ring().is_one(&uca) {
                a = Cow::Owned(a.into_owned().div_coeff(&uca));
            }
            if !a.ring().is_one(&ucb) {
                b = Cow::Owned(b.into_owned().div_coeff(&ucb));
            }

            p.add_constant(content)
        };

        let rearrange = vars.len() > 1 && vars.windows(2).any(|s| s[0] > s[1]);
        if rearrange {
            debug!("Rearranging variables with map: {:?}", vars);
            a = Cow::Owned(a.rearrange_impl(&vars, false, false));
            b = Cow::Owned(b.rearrange_impl(&vars, false, false));

            let mut newbounds: SmallVec<[_; INLINED_EXPONENTS]> =
                smallvec![E::zero(); bounds.len()];
            for x in 0..vars.len() {
                newbounds[x] = bounds[vars[x]];
            }
            bounds = newbounds;
        }

        let reordered_vars;
        let gcd_vars = if rearrange {
            reordered_vars = (0..vars.len()).collect::<SmallVec<[usize; INLINED_EXPONENTS]>>();
            reordered_vars.as_slice()
        } else {
            &vars
        };
        let mut primitive_cofactors = None;
        let mut g = if cofactors.is_some() {
            R::gcd_with_cofactors(&a, &b, gcd_vars, &mut bounds, &mut primitive_cofactors)
        } else {
            PolynomialGCD::gcd(&a, &b, gcd_vars, &mut bounds)
        };

        if rearrange {
            g = g.rearrange_impl(&vars, true, false);
        }

        let leading = if primitive_cofactors.is_some() {
            Some(g.ring().mul(&g.lcoeff(), &content.lcoeff()))
        } else {
            None
        };
        let gcd = rescale_gcd(g, &shared_degree, &base_degree, &content);
        if let (Some(output), Some((left, right)), Some((left_content, right_content))) =
            (cofactors, primitive_cofactors, cofactor_contents)
        {
            // Normalization may change the unit after restoring the variable order.
            let unit = gcd.ring().quot_rem(&leading.unwrap(), &gcd.lcoeff()).0;
            let restore =
                |mut quotient: Self, input_content: Self, metadata: &GcdInputMetadata<E>| {
                    // Delay content division until the primitive GCD actually retained quotients.
                    let cofactor_content = if content.is_one() {
                        input_content
                    } else {
                        input_content / &content
                    };
                    if rearrange {
                        quotient = quotient.rearrange_impl(&vars, true, false);
                    }
                    if !cofactor_content.is_one() {
                        quotient = quotient * &cofactor_content;
                    }
                    restore_cofactor(quotient, metadata, &unit)
                };
            *output = Some((
                restore(left, left_content, &a_metadata),
                restore(right, right_content, &b_metadata),
            ));
        }
        gcd
    }
}

/// Geometry and coefficient bounds shared by integer-evaluation division certificates.
#[cfg(feature = "integer-gmp")]
struct IntegerGcdEncoding {
    bases: Vec<usize>,
    bounds: Vec<usize>,
    total: usize,
    input_bits: u64,
    divisor_bits: u64,
}

#[cfg(feature = "integer-gmp")]
impl IntegerGcdEncoding {
    fn new<E: PositiveExponent>(
        dividend: &MultivariatePolynomial<IntegerRing, E>,
        divisor: &MultivariatePolynomial<IntegerRing, E>,
    ) -> Result<Self, crate::kernels::DivisionAttempt<MultivariatePolynomial<IntegerRing, E>>> {
        use crate::kernels::DivisionAttempt::{NotDivisible, Unsupported};
        if dividend.is_zero() || divisor.is_zero() || dividend.variables() != divisor.variables() {
            return Err(Unsupported);
        }
        let mut bases = Vec::with_capacity(dividend.nvars());
        let mut bounds = Vec::with_capacity(dividend.nvars());
        let mut total = 1usize;
        for variable in 0..dividend.nvars() {
            let degree = dividend.degree(variable).to_u32() as usize;
            bounds.push(
                degree
                    .checked_sub(divisor.degree(variable).to_u32() as usize)
                    .ok_or(NotDivisible)?,
            );
            let base = degree.checked_add(1).ok_or(Unsupported)?;
            total = total.checked_mul(base).ok_or(Unsupported)?;
            bases.push(base);
        }
        if total > dividend.nterms().saturating_mul(4) {
            return Err(Unsupported);
        }
        Ok(Self {
            bases,
            bounds,
            total,
            input_bits: dividend
                .coefficients
                .iter()
                .map(Integer::significant_bits)
                .max()
                .unwrap_or(0),
            divisor_bits: divisor
                .coefficients
                .iter()
                .map(Integer::significant_bits)
                .max()
                .unwrap_or(0),
        })
    }

    fn index<E: PositiveExponent>(&self, exponents: &[E]) -> usize {
        exponents
            .iter()
            .zip(&self.bases)
            .fold(0usize, |index, (exponent, base)| {
                index * base + exponent.to_u32() as usize
            })
    }
}

/// A cheap necessary divisibility check before certifying a large reconstructed GCD.
/// Substituting powers of two needs only coefficient shifts and additions.
struct IntegerGcdEvaluation {
    weights: Vec<u64>,
    values: [Integer; 2],
}

impl IntegerGcdEvaluation {
    const MAX_SHIFT: u64 = 4096;

    /// Combine equal powers before shifting, keeping the bucket array smaller
    /// than the term list. Sparse or widely separated powers use the direct path.
    fn grouped_value<E: PositiveExponent>(
        polynomial: &MultivariatePolynomial<IntegerRing, E>,
        weights: &[u64],
    ) -> Option<Integer> {
        let limit = (polynomial.nterms() / 2).min(Self::MAX_SHIFT as usize + 1);
        let mut coefficients = Vec::<Integer>::new();
        for term in polynomial {
            let shift =
                term.exponents
                    .iter()
                    .zip(weights)
                    .try_fold(0u64, |sum, (exponent, weight)| {
                        sum.checked_add(u64::from(exponent.to_u32()).checked_mul(*weight)?)
                    })?;
            if shift >= limit as u64 {
                return None;
            }
            let shift = shift as usize;
            if coefficients.len() <= shift {
                coefficients.resize_with(shift + 1, Integer::zero);
            }
            coefficients[shift] += term.coefficient;
        }

        let mut nonzero = coefficients
            .into_iter()
            .enumerate()
            .rev()
            .filter(|(_, coefficient)| !coefficient.is_zero());
        let Some((mut previous, coefficient)) = nonzero.next() else {
            return Some(Integer::zero());
        };
        // Use the backend shift to permit growth beyond fixed-width integers.
        let mut value = coefficient.to_multi_prec();
        for (shift, coefficient) in nonzero {
            value = value << (previous - shift);
            match coefficient {
                Integer::Single(coefficient) => value += coefficient,
                Integer::Double(coefficient) => value += coefficient.get(),
                Integer::Large(coefficient) => value += coefficient,
            }
            previous = shift;
        }
        Some(Integer::from(value << previous))
    }

    fn value<E: PositiveExponent>(
        polynomial: &MultivariatePolynomial<IntegerRing, E>,
        weights: &[u64],
    ) -> Option<Integer> {
        if polynomial.nterms() >= 64
            && let Some(value) = Self::grouped_value(polynomial, weights)
        {
            return Some(value);
        }
        let mut value = Integer::zero();
        for term in polynomial {
            let shift =
                term.exponents
                    .iter()
                    .zip(weights)
                    .try_fold(0u64, |sum, (exponent, weight)| {
                        sum.checked_add(u64::from(exponent.to_u32()).checked_mul(*weight)?)
                    })?;
            if shift > Self::MAX_SHIFT {
                return None;
            }
            // Shift at arbitrary precision: coefficients stored in a machine
            // word can otherwise overflow while forming the evaluation.
            value += Integer::from(term.coefficient.clone().to_multi_prec() << shift as usize);
        }
        Some(value)
    }

    fn new<E: PositiveExponent>(
        left: &MultivariatePolynomial<IntegerRing, E>,
        right: &MultivariatePolynomial<IntegerRing, E>,
        variables: &[usize],
    ) -> Option<Self> {
        if left.nterms().max(right.nterms()) < 512
            || left
                .coefficients
                .iter()
                .chain(&right.coefficients)
                .any(|coefficient| coefficient.significant_bits() > Self::MAX_SHIFT)
        {
            return None;
        }
        // A second point avoids common specializations such as y - x^2.
        for stride in [1, 2] {
            let mut weights = vec![0; left.nvars()];
            for (index, &variable) in variables.iter().enumerate() {
                weights[variable] = (1 + index * stride) as u64;
            }
            let values = [Self::value(left, &weights)?, Self::value(right, &weights)?];
            if values.iter().any(|value| !value.is_zero()) {
                return Some(Self { weights, values });
            }
        }
        None
    }

    fn passes<E: PositiveExponent>(
        &self,
        candidate: &MultivariatePolynomial<IntegerRing, E>,
        both_inputs: bool,
    ) -> bool {
        let Some(value) = Self::value(candidate, &self.weights) else {
            return true;
        };
        self.values[..if both_inputs { 2 } else { 1 }]
            .iter()
            .all(|input| {
                if value.is_zero() {
                    input.is_zero()
                } else {
                    (input % &value).is_zero()
                }
            })
    }
}

/// An error that can occur during the heuristic GCD algorithm.
#[derive(Debug)]
pub enum HeuristicGCDError {
    /// The heuristic evaluation would exceed its permitted integer size.
    MaxSizeExceeded,
    /// The reconstructed candidate could not be certified as a GCD.
    BadReconstruction,
}

#[inline]
fn ceil_log2_usize(value: usize) -> u64 {
    if value <= 1 {
        0
    } else {
        (usize::BITS - (value - 1).leading_zeros()) as u64
    }
}

/// Bounds the largest coefficient produced by recursively substituting every shared variable.
fn estimated_heuristic_gcd_evaluation_bits<E: PositiveExponent>(
    a: &MultivariatePolynomial<IntegerRing, E>,
    b: &MultivariatePolynomial<IntegerRing, E>,
) -> u64 {
    let statistics = |polynomial: &MultivariatePolynomial<IntegerRing, E>| {
        let mut coefficient_bits = 0u64;
        let mut degrees = vec![0u64; polynomial.nvars()];
        for term in polynomial {
            coefficient_bits = coefficient_bits.max(term.coefficient.significant_bits());
            for (degree, exponent) in degrees.iter_mut().zip(term.exponents) {
                *degree = (*degree).max(exponent.to_u32() as u64);
            }
        }
        (
            coefficient_bits,
            degrees,
            ceil_log2_usize(polynomial.nterms()),
        )
    };
    let (mut a_bits, a_degrees, a_sum_bits) = statistics(a);
    let (mut b_bits, b_degrees, b_sum_bits) = statistics(b);

    for (a_degree, b_degree) in a_degrees.into_iter().zip(b_degrees) {
        if a_degree == 0 || b_degree == 0 {
            continue;
        }

        // `xi = 2*min(max_coeff(a), max_coeff(b)) + 29`; two extra bits bound the
        // addition, including the small-coefficient case.
        let xi_bits = a_bits.min(b_bits).saturating_add(2).max(6);
        a_bits = a_bits
            .saturating_add(xi_bits.saturating_mul(a_degree))
            .saturating_add(a_sum_bits);
        b_bits = b_bits
            .saturating_add(xi_bits.saturating_mul(b_degree))
            .saturating_add(b_sum_bits);
    }

    a_bits.max(b_bits)
}

/// Computes a normalized univariate GCD image in a dense `Zp64` coefficient workspace.
struct DenseZp64UnivariateGcdImage<'a, E: PositiveExponent> {
    field: &'a Zp64,
    prototype: &'a MultivariatePolynomial<IntegerRing, E>,
    variable: usize,
    left: Vec<FiniteFieldElement<u64>>,
    right: Vec<FiniteFieldElement<u64>>,
}

impl<'a, E: PositiveExponent> DenseZp64UnivariateGcdImage<'a, E> {
    /// Converts both integer polynomials directly to bounded degree-indexed field coefficients.
    fn new(
        left: &'a MultivariatePolynomial<IntegerRing, E>,
        right: &MultivariatePolynomial<IntegerRing, E>,
        variable: usize,
        field: &'a Zp64,
    ) -> Option<Self> {
        if left.is_zero()
            || right.is_zero()
            || left.nvars() != right.nvars()
            || variable >= left.nvars()
            || left
                .exponents_iter()
                .chain(right.exponents_iter())
                .any(|exponents| {
                    exponents
                        .iter()
                        .enumerate()
                        .any(|(index, exponent)| index != variable && !exponent.is_zero())
                })
        {
            return None;
        }

        let coefficient_count =
            left.degree(variable).max(right.degree(variable)).to_u32() as usize + 1;
        if coefficient_count > DENSE_UNIVARIATE_GCD_MAX_COEFFICIENTS
            || coefficient_count
                > left
                    .nterms()
                    .saturating_add(right.nterms())
                    .saturating_mul(DENSE_UNIVARIATE_GCD_MAX_SPARSITY_RATIO)
        {
            return None;
        }

        let coefficients = |polynomial: &MultivariatePolynomial<IntegerRing, E>| {
            let degree = polynomial.degree(variable).to_u32() as usize;
            let mut coefficients = vec![field.zero(); degree + 1];
            for term in polynomial {
                coefficients[term.exponents[variable].to_u32() as usize] =
                    term.coefficient.to_finite_field(field);
            }
            coefficients
        };
        let left_coefficients = coefficients(left);
        let right_coefficients = coefficients(right);
        if left_coefficients
            .last()
            .is_none_or(|coefficient| field.is_zero(coefficient))
            || right_coefficients
                .last()
                .is_none_or(|coefficient| field.is_zero(coefficient))
        {
            return None;
        }

        Some(Self {
            field,
            prototype: left,
            variable,
            left: left_coefficients,
            right: right_coefficients,
        })
    }

    /// Computes the Montgomery inverse used for the leading coefficient in dense division.
    #[inline]
    fn inverse_leading(
        field: &Zp64,
        coefficient: &FiniteFieldElement<u64>,
    ) -> FiniteFieldElement<u64> {
        debug_assert!(!field.is_zero(coefficient));

        let raw_one = FiniteFieldElement::from_inner(1);
        let residue = *field
            .mul(&field.mul(coefficient, &raw_one), &raw_one)
            .inner();
        let modulus = field.get_prime();

        // These are the Euclidean state after the known initial zero-quotient step for
        // `residue < modulus`. The coefficient magnitudes alternate signs at every step.
        let mut u1 = 0u64;
        let mut v1 = 1u64;
        let mut u3 = modulus;
        let mut v3 = residue;
        let mut u1_is_positive = false;

        while v3 != 0 {
            debug_assert!(u3 > v3);
            let first_remainder = u3 - v3;
            let (next_coefficient, remainder) = if first_remainder < v3 {
                (u1 + v1, first_remainder)
            } else {
                let second_remainder = first_remainder - v3;
                if second_remainder < v3 {
                    (u1 + 2 * v1, second_remainder)
                } else {
                    let third_remainder = second_remainder - v3;
                    if third_remainder < v3 {
                        (u1 + 3 * v1, third_remainder)
                    } else {
                        let quotient = u3 / v3;
                        (u1 + quotient * v1, u3 - quotient * v3)
                    }
                }
            };

            u1 = v1;
            v1 = next_coefficient;
            u3 = v3;
            v3 = remainder;
            u1_is_positive = !u1_is_positive;
        }

        debug_assert_eq!(u3, 1);
        FiniteFieldElement::from_inner(if u1_is_positive { u1 } else { modulus - u1 })
    }

    /// Replaces `dividend` by its remainder and returns the inverse of the divisor leading term.
    fn remainder(
        field: &Zp64,
        dividend: &mut Vec<FiniteFieldElement<u64>>,
        divisor: &[FiniteFieldElement<u64>],
    ) -> FiniteFieldElement<u64> {
        debug_assert!(!divisor.is_empty());
        debug_assert!(dividend.len() >= divisor.len());
        let divisor_degree = divisor.len() - 1;
        let inverse_leading = Self::inverse_leading(field, divisor.last().unwrap());

        for degree in (divisor_degree..dividend.len()).rev() {
            let leading = std::mem::replace(&mut dividend[degree], field.zero());
            if field.is_zero(&leading) {
                continue;
            }

            let quotient = field.mul(&leading, &inverse_leading);
            let shift = degree - divisor_degree;
            for (coefficient, divisor_coefficient) in dividend[shift..degree]
                .iter_mut()
                .zip(&divisor[..divisor_degree])
            {
                field.sub_mul_assign(coefficient, divisor_coefficient, &quotient);
            }
        }

        dividend.truncate(divisor_degree);
        while dividend
            .last()
            .is_some_and(|coefficient| field.is_zero(coefficient))
        {
            dividend.pop();
        }
        inverse_leading
    }

    /// Encodes dense coefficients as a polynomial in the retained input variable.
    fn polynomial(
        &self,
        coefficients: Vec<FiniteFieldElement<u64>>,
    ) -> MultivariatePolynomial<Zp64, E> {
        let capacity = coefficients
            .iter()
            .filter(|coefficient| !self.field.is_zero(coefficient))
            .count();
        let mut result = MultivariatePolynomial::new(
            self.field,
            Some(capacity),
            self.prototype.variables().clone(),
        );
        let mut exponents = vec![E::zero(); self.prototype.nvars()];
        for (degree, coefficient) in coefficients.into_iter().enumerate() {
            if !self.field.is_zero(&coefficient) {
                exponents[self.variable] = E::from_u32(degree as u32);
                result.append_monomial_back(coefficient, &exponents);
            }
        }
        result
    }

    /// Runs Euclid's algorithm and gives the result the requested leading coefficient.
    fn run(
        mut self,
        leading_coefficient: FiniteFieldElement<u64>,
    ) -> MultivariatePolynomial<Zp64, E> {
        debug_assert!(!self.field.is_zero(&leading_coefficient));
        if self.left.len() < self.right.len() {
            mem::swap(&mut self.left, &mut self.right);
        }

        loop {
            if self.right.len() == 1 {
                return self.polynomial(vec![leading_coefficient]);
            }

            let inverse_leading = Self::remainder(self.field, &mut self.left, &self.right);
            if self.left.is_empty() {
                let scale = self.field.mul(&leading_coefficient, &inverse_leading);
                for coefficient in &mut self.right {
                    self.field.mul_assign(coefficient, &scale);
                }
                let coefficients = mem::take(&mut self.right);
                return self.polynomial(coefficients);
            }
            mem::swap(&mut self.left, &mut self.right);
        }
    }
}

/// Outcome of an optional checked dense-division strategy.
enum DenseUnivariateCheckedDivision<T> {
    Unavailable,
    Inexact,
    Exact(T),
}

/// Dense integer long division used to certify a reconstructed univariate GCD.
struct DenseUnivariateIntegerDivisionContext<'a> {
    variable: usize,
    coefficients: Vec<MultiPrecisionInteger>,
    degrees: Vec<usize>,
    dense_coefficients: Option<&'a [Integer]>,
    dense_indices: Vec<u32>,
    degree: usize,
    division_remainder: MultiPrecisionInteger,
}

impl<'a> DenseUnivariateIntegerDivisionContext<'a> {
    /// Returns the quotient length when both endpoint solves fit inside the divisor.
    ///
    /// The two-ended certificate splits the quotient into low and high parts. Each part must be no
    /// longer than the divisor slice that determines its endpoint equations. The admitted shapes
    /// have equal divisor and quotient lengths, or differ by one coefficient after a monomial
    /// shift. These near-balanced products replace classical long division by two triangular
    /// solves and one packed product.
    fn two_ended_quotient_len(divisor_len: usize, dividend_len: usize) -> Option<usize> {
        let quotient_len = dividend_len.checked_sub(divisor_len)?.checked_add(1)?;
        (quotient_len <= divisor_len && divisor_len.saturating_sub(quotient_len) <= 1)
            .then_some(quotient_len)
    }

    /// Construct a dense division workspace for a divisor and the two inputs it must divide.
    fn new<E: PositiveExponent>(
        divisor: &'a MultivariatePolynomial<IntegerRing, E>,
        left: &MultivariatePolynomial<IntegerRing, E>,
        right: &MultivariatePolynomial<IntegerRing, E>,
        variable: usize,
    ) -> Option<Self> {
        if variable >= divisor.nvars()
            || divisor.variables() != left.variables()
            || divisor.variables() != right.variables()
        {
            return None;
        }

        fn dense_coefficient_count<E: PositiveExponent>(
            polynomial: &MultivariatePolynomial<IntegerRing, E>,
            variable: usize,
        ) -> Option<usize> {
            if polynomial.is_zero()
                || polynomial.exponents_iter().any(|exponents| {
                    exponents
                        .iter()
                        .enumerate()
                        .any(|(index, exponent)| index != variable && !exponent.is_zero())
                })
            {
                return None;
            }

            let coefficient_count = polynomial.degree(variable).to_u32() as usize + 1;
            if coefficient_count > DENSE_UNIVARIATE_GCD_MAX_COEFFICIENTS
                || coefficient_count
                    > polynomial
                        .nterms()
                        .saturating_mul(DENSE_UNIVARIATE_GCD_MAX_SPARSITY_RATIO)
            {
                return None;
            }
            Some(coefficient_count)
        }

        let divisor_coefficient_count = dense_coefficient_count(divisor, variable)?;
        let left_coefficient_count = dense_coefficient_count(left, variable)?;
        let right_coefficient_count = dense_coefficient_count(right, variable)?;

        let degrees = divisor
            .exponents_iter()
            .map(|exponents| exponents[variable].to_u32() as usize)
            .collect::<Vec<_>>();
        let degree = *degrees.last()?;
        let coefficients = divisor
            .coefficients
            .iter()
            .cloned()
            .map(Integer::to_multi_prec)
            .collect();
        let balanced_dense_input = |polynomial: &MultivariatePolynomial<IntegerRing, E>,
                                    coefficient_count: usize| {
            Self::two_ended_quotient_len(divisor_coefficient_count, coefficient_count).is_some()
                && coefficient_count
                    .saturating_mul(DENSE_UNIVARIATE_CHECKED_TWO_ENDED_MIN_DENSITY_NUMERATOR)
                    <= polynomial
                        .nterms()
                        .saturating_mul(DENSE_UNIVARIATE_CHECKED_TWO_ENDED_MIN_DENSITY_DENOMINATOR)
        };
        let use_two_ended = cfg!(feature = "integer-gmp")
            && divisor_coefficient_count >= DENSE_UNIVARIATE_CHECKED_TWO_ENDED_MIN_COEFFICIENTS
            && divisor.nterms() == divisor_coefficient_count
            && (balanced_dense_input(left, left_coefficient_count)
                || balanced_dense_input(right, right_coefficient_count));
        let dense_coefficients = use_two_ended.then_some(divisor.coefficients.as_slice());
        let dense_indices = if use_two_ended {
            (0..divisor_coefficient_count)
                .map(|index| index as u32)
                .collect()
        } else {
            Vec::new()
        };
        Some(Self {
            variable,
            coefficients,
            degrees,
            dense_coefficients,
            dense_indices,
            degree,
            division_remainder: MultiPrecisionInteger::default(),
        })
    }

    /// Recover a quotient from the leading half of a balanced division problem.
    ///
    /// `high_dividend` contains the `n` leading coefficient equations of a conceptual dividend of
    /// length `2n - 1`, and `divisor` has length `n`. Only products that can affect those retained
    /// equations are subtracted. A non-exact pivot division proves that the complete polynomial
    /// division is inexact; the omitted low coefficients are checked later by full product
    /// comparison.
    fn triangular_quotient(
        high_dividend: &[Integer],
        divisor: &[MultiPrecisionInteger],
        division_remainder: &mut MultiPrecisionInteger,
    ) -> Option<Vec<Integer>> {
        debug_assert_eq!(high_dividend.len(), divisor.len());
        debug_assert!(!divisor.is_empty());
        debug_assert!(!divisor.last().unwrap().is_zero());

        let mut high_remainder = high_dividend
            .iter()
            .cloned()
            .map(Integer::to_multi_prec)
            .collect::<Vec<_>>();
        let mut quotient = (0..divisor.len())
            .map(|_| Integer::zero())
            .collect::<Vec<_>>();
        let divisor_degree = divisor.len() - 1;

        for shift in (0..divisor.len()).rev() {
            let leading_remainder = mem::take(&mut high_remainder[shift]);
            if leading_remainder.is_zero() {
                continue;
            }

            let quotient_coefficient = leading_remainder
                .div_rem_owned_ref_assign(&divisor[divisor_degree], division_remainder);
            if !division_remainder.is_zero() {
                return None;
            }

            let first_retained_divisor_degree = divisor_degree - shift;
            for divisor_coefficient_degree in first_retained_divisor_degree..divisor_degree {
                let target = shift + divisor_coefficient_degree - divisor_degree;
                high_remainder[target]
                    .sub_mul_assign(&quotient_coefficient, &divisor[divisor_coefficient_degree]);
            }
            quotient[shift] = Integer::from(quotient_coefficient);
        }

        Some(quotient)
    }

    /// Recover the low quotient coefficients from the same number of low dividend equations.
    ///
    /// Coefficient `k` of a product depends only on divisor and quotient coefficients through
    /// degree `k`. Solving these equations from the constant term therefore recovers a low
    /// quotient prefix without multiplying it by the unused high divisor coefficients.
    fn low_triangular_quotient(
        low_dividend: &[Integer],
        divisor: &[MultiPrecisionInteger],
        division_remainder: &mut MultiPrecisionInteger,
    ) -> Option<Vec<Integer>> {
        debug_assert!(!low_dividend.is_empty());
        debug_assert!(low_dividend.len() <= divisor.len());
        debug_assert!(!divisor.first().unwrap().is_zero());

        let mut low_remainder = low_dividend
            .iter()
            .cloned()
            .map(Integer::to_multi_prec)
            .collect::<Vec<_>>();
        let mut quotient = Vec::with_capacity(low_dividend.len());

        for shift in 0..low_dividend.len() {
            let constant_remainder = mem::take(&mut low_remainder[shift]);
            if constant_remainder.is_zero() {
                quotient.push(Integer::zero());
                continue;
            }

            let quotient_coefficient =
                constant_remainder.div_rem_owned_ref_assign(&divisor[0], division_remainder);
            if !division_remainder.is_zero() {
                return None;
            }

            let retained_divisor_len = low_dividend.len() - shift;
            for divisor_degree in 1..retained_divisor_len {
                low_remainder[shift + divisor_degree]
                    .sub_mul_assign(&quotient_coefficient, &divisor[divisor_degree]);
            }
            quotient.push(Integer::from(quotient_coefficient));
        }

        Some(quotient)
    }

    /// Multiply two contiguous dense integer coefficient vectors.
    ///
    /// The integer-domain kernel handles bounded and packed products. The fused generic loop is
    /// used when the kernel declines the size or coefficient representation.
    fn multiply_dense(dense_indices: &[u32], left: &[Integer], right: &[Integer]) -> Vec<Integer> {
        if left.is_empty() || right.is_empty() {
            return Vec::new();
        }
        let output_len = left.len() + right.len() - 1;
        debug_assert!(left.len() <= dense_indices.len());
        debug_assert!(right.len() <= dense_indices.len());

        if let Some(coefficients) = Z.kernels().polynomial().and_then(|kernels| {
            kernels.try_dense_mul(DensePolynomialMulRequest {
                output_len,
                left_coefficients: left,
                left_indices: &dense_indices[..left.len()],
                right_coefficients: right,
                right_indices: &dense_indices[..right.len()],
            })
        }) {
            let mut product = vec![Integer::zero(); output_len];
            for (degree, coefficient) in coefficients {
                product[degree as usize] = coefficient;
            }
            return product;
        }

        let mut product = vec![Integer::zero(); output_len];
        for (left_degree, left_coefficient) in left.iter().enumerate() {
            if left_coefficient.is_zero() {
                continue;
            }
            for (right_degree, right_coefficient) in right.iter().enumerate() {
                if right_coefficient.is_zero() {
                    continue;
                }
                Z.add_mul_assign(
                    &mut product[left_degree + right_degree],
                    left_coefficient,
                    right_coefficient,
                );
            }
        }
        product
    }

    /// Certify a near-balanced dense division by recovering the quotient from both endpoints.
    ///
    /// The low product equations determine the low quotient half without using high divisor
    /// coefficients, and the high equations independently determine the high half. One complete
    /// dense product then verifies every coefficient, including the middle equations omitted by
    /// both triangular solves.
    fn try_div_balanced_two_ended<E: PositiveExponent>(
        &mut self,
        dividend: &MultivariatePolynomial<IntegerRing, E>,
    ) -> DenseUnivariateCheckedDivision<MultivariatePolynomial<IntegerRing, E>> {
        let divisor_len = self.degree + 1;
        let dividend_len = dividend.degree(self.variable).to_u32() as usize + 1;
        let Some(dense_divisor) = self.dense_coefficients else {
            return DenseUnivariateCheckedDivision::Unavailable;
        };
        let Some(quotient_len) = Self::two_ended_quotient_len(divisor_len, dividend_len) else {
            return DenseUnivariateCheckedDivision::Unavailable;
        };
        if dividend_len.saturating_mul(DENSE_UNIVARIATE_CHECKED_TWO_ENDED_MIN_DENSITY_NUMERATOR)
            > dividend
                .nterms()
                .saturating_mul(DENSE_UNIVARIATE_CHECKED_TWO_ENDED_MIN_DENSITY_DENOMINATOR)
        {
            return DenseUnivariateCheckedDivision::Unavailable;
        }

        let mut dense_dividend = vec![Integer::zero(); dividend_len];
        for (coefficient, exponents) in dividend.coefficients.iter().zip(dividend.exponents_iter())
        {
            debug_assert!(
                exponents
                    .iter()
                    .enumerate()
                    .all(|(index, exponent)| index == self.variable || exponent.is_zero())
            );
            dense_dividend[exponents[self.variable].to_u32() as usize] = coefficient.clone();
        }

        let low_len = quotient_len / 2;
        let high_len = quotient_len - low_len;
        let mut quotient = match Self::low_triangular_quotient(
            &dense_dividend[..low_len],
            &self.coefficients,
            &mut self.division_remainder,
        ) {
            Some(quotient) => quotient,
            None => return DenseUnivariateCheckedDivision::Inexact,
        };
        let high_dividend_start = dividend_len - high_len;
        let high_divisor_start = divisor_len - high_len;
        let high_quotient = match Self::triangular_quotient(
            &dense_dividend[high_dividend_start..],
            &self.coefficients[high_divisor_start..],
            &mut self.division_remainder,
        ) {
            Some(quotient) => quotient,
            None => return DenseUnivariateCheckedDivision::Inexact,
        };
        quotient.extend(high_quotient);

        let product = Self::multiply_dense(&self.dense_indices, dense_divisor, &quotient);
        if product != dense_dividend {
            return DenseUnivariateCheckedDivision::Inexact;
        }

        let capacity = quotient
            .iter()
            .filter(|coefficient| !coefficient.is_zero())
            .count();
        let mut result = dividend.zero_with_capacity(capacity);
        let mut exponents = vec![E::zero(); dividend.nvars()];
        for (degree, coefficient) in quotient.into_iter().enumerate() {
            if coefficient.is_zero() {
                continue;
            }
            exponents[self.variable] = E::from_u32(degree as u32);
            result.append_monomial_back(coefficient, &exponents);
        }
        DenseUnivariateCheckedDivision::Exact(result)
    }

    /// Divide one input and return its quotient only when every coefficient division is exact.
    fn try_div<E: PositiveExponent>(
        &mut self,
        dividend: &MultivariatePolynomial<IntegerRing, E>,
    ) -> Option<MultivariatePolynomial<IntegerRing, E>> {
        let dividend_degree = dividend.degree(self.variable).to_u32() as usize;
        let divisor_degree = self.degree;
        if dividend_degree < divisor_degree {
            return None;
        }

        match self.try_div_balanced_two_ended(dividend) {
            DenseUnivariateCheckedDivision::Exact(quotient) => return Some(quotient),
            DenseUnivariateCheckedDivision::Inexact => return None,
            DenseUnivariateCheckedDivision::Unavailable => {}
        }

        let mut remainder = (0..=dividend_degree)
            .map(|_| MultiPrecisionInteger::default())
            .collect::<Vec<_>>();
        for (coefficient, exponents) in dividend.coefficients.iter().zip(dividend.exponents_iter())
        {
            remainder[exponents[self.variable].to_u32() as usize] =
                coefficient.clone().to_multi_prec();
        }

        let leading_divisor = self.coefficients.last().unwrap();
        let mut quotient = Vec::with_capacity(dividend_degree - divisor_degree + 1);
        for degree in (divisor_degree..=dividend_degree).rev() {
            let leading_remainder = mem::take(&mut remainder[degree]);
            if leading_remainder.is_zero() {
                continue;
            }

            let coefficient = leading_remainder
                .div_rem_owned_ref_assign(leading_divisor, &mut self.division_remainder);
            if !self.division_remainder.is_zero() {
                return None;
            }

            let shift = degree - divisor_degree;
            for (&divisor_degree, divisor_coefficient) in self.degrees[..self.degrees.len() - 1]
                .iter()
                .zip(&self.coefficients[..self.coefficients.len() - 1])
            {
                let target = shift + divisor_degree;
                debug_assert!(target < degree);
                remainder[target].sub_mul_assign(&coefficient, divisor_coefficient);
            }
            quotient.push((shift, coefficient));
        }
        if remainder[..divisor_degree]
            .iter()
            .any(|coefficient| !coefficient.is_zero())
        {
            return None;
        }

        let mut result = dividend.zero_with_capacity(quotient.len());
        let mut exponents = vec![E::zero(); dividend.nvars()];
        for (degree, coefficient) in quotient.into_iter().rev() {
            exponents[self.variable] = E::from_u32(degree as u32);
            result.append_monomial_back(Integer::from(coefficient), &exponents);
        }
        Some(result)
    }
}

/// Selects an integer coefficient that fixes the scale of every modular GCD image.
enum UnivariateGcdProjectiveNormalization {
    Leading(Integer),
    Constant { constant: Integer, leading: Integer },
}

impl UnivariateGcdProjectiveNormalization {
    /// Return the integer value assigned to the selected coefficient in every modular image.
    fn coefficient(&self) -> &Integer {
        match self {
            Self::Leading(coefficient) => coefficient,
            Self::Constant { constant, .. } => constant,
        }
    }

    /// Return the leading projective-coordinate value used by the fallback reconstruction.
    fn leading_coefficient(&self) -> &Integer {
        match self {
            Self::Leading(leading) | Self::Constant { leading, .. } => leading,
        }
    }

    /// Return whether modular images are normalized by their constant coefficient.
    fn uses_constant(&self) -> bool {
        matches!(self, Self::Constant { .. })
    }
}

/// Reconstructs a primitive univariate integer GCD from normalized 64-bit modular images.
struct UnivariateModularGcdContext<'a, E: PositiveExponent> {
    left: &'a MultivariatePolynomial<IntegerRing, E>,
    right: &'a MultivariatePolynomial<IntegerRing, E>,
    primitive_left: Cow<'a, MultivariatePolynomial<IntegerRing, E>>,
    primitive_right: Cow<'a, MultivariatePolynomial<IntegerRing, E>>,
    variable: usize,
    content_gcd: Integer,
    normalization: UnivariateGcdProjectiveNormalization,
    reconstruction_start_bits: u64,
    input_values_at_one: [Integer; 2],
}

impl<'a, E: PositiveExponent> UnivariateModularGcdContext<'a, E> {
    /// Evaluates every polynomial variable at one by summing the coefficients.
    fn value_at_one(polynomial: &MultivariatePolynomial<IntegerRing, E>) -> Integer {
        let mut value = Integer::zero();
        for coefficient in &polynomial.coefficients {
            value += coefficient;
        }
        value
    }

    /// Tests the necessary integer divisibility condition induced by evaluation at one.
    fn passes_one_evaluation(&self, candidate: &MultivariatePolynomial<IntegerRing, E>) -> bool {
        let candidate_value = Self::value_at_one(candidate);
        if candidate_value.is_zero() {
            return self.input_values_at_one.iter().all(Integer::is_zero);
        }

        self.input_values_at_one
            .iter()
            .all(|input_value| (input_value % &candidate_value).is_zero())
    }

    /// Removes the input contents and determines when coefficient reconstruction should start.
    fn new(
        left: &'a MultivariatePolynomial<IntegerRing, E>,
        right: &'a MultivariatePolynomial<IntegerRing, E>,
        variable: usize,
    ) -> Self {
        let left_content = left.content();
        let right_content = right.content();
        let content_gcd = Z.gcd(&left_content, &right_content);
        let primitive_left = if Z.is_one(&left_content) {
            Cow::Borrowed(left)
        } else {
            Cow::Owned(left.clone().div_coeff(&left_content))
        };
        let primitive_right = if Z.is_one(&right_content) {
            Cow::Borrowed(right)
        } else {
            Cow::Owned(right.clone().div_coeff(&right_content))
        };

        let leading_gcd = Z.gcd(&primitive_left.lcoeff(), &primitive_right.lcoeff());
        let probe_images = |coefficient: &Integer| {
            coefficient
                .significant_bits()
                .saturating_add(2)
                .saturating_add(u64::BITS as u64 - 1)
                / u64::BITS as u64
        };
        let leading_probe_images = probe_images(&leading_gcd);
        let constant_gcd = if leading_probe_images > 1 {
            Z.gcd(
                &primitive_left.get_constant(),
                &primitive_right.get_constant(),
            )
        } else {
            Integer::zero()
        };
        let normalization =
            if !constant_gcd.is_zero() && probe_images(&constant_gcd) < leading_probe_images {
                UnivariateGcdProjectiveNormalization::Constant {
                    constant: constant_gcd,
                    leading: leading_gcd,
                }
            } else {
                UnivariateGcdProjectiveNormalization::Leading(leading_gcd)
            };
        let reconstruction_start_bits = normalization
            .coefficient()
            .significant_bits()
            .saturating_add(2);
        let input_values_at_one = [Self::value_at_one(left), Self::value_at_one(right)];

        Self {
            left,
            right,
            primitive_left,
            primitive_right,
            variable,
            content_gcd,
            normalization,
            reconstruction_start_bits,
            input_values_at_one,
        }
    }

    /// Removes the projective integer scale and restores the common input content.
    fn reconstructed_candidate(
        &self,
        reconstruction: &MultivariatePolynomial<IntegerRing, E>,
        degree: E,
    ) -> Option<MultivariatePolynomial<IntegerRing, E>> {
        if reconstruction.is_zero() || reconstruction.degree(self.variable) != degree {
            return None;
        }

        let content = reconstruction.content();
        if content.is_zero() {
            return None;
        }

        let mut candidate = reconstruction.clone().div_coeff(&content);
        if candidate.lcoeff().is_negative() {
            candidate = -candidate;
        }
        Some(candidate.mul_coeff(self.content_gcd.clone()))
    }

    /// Certify a reconstructed GCD by exact division into both original inputs.
    fn certified_reconstruction(
        &self,
        reconstruction: &MultivariatePolynomial<IntegerRing, E>,
        degree: E,
    ) -> Option<(
        MultivariatePolynomial<IntegerRing, E>,
        MultivariatePolynomial<IntegerRing, E>,
        MultivariatePolynomial<IntegerRing, E>,
    )> {
        let candidate = self.reconstructed_candidate(reconstruction, degree)?;
        if !self.passes_one_evaluation(&candidate) {
            return None;
        }
        let exact_cofactors = match DenseUnivariateIntegerDivisionContext::new(
            &candidate,
            self.left,
            self.right,
            self.variable,
        ) {
            Some(mut division) => match division.try_div(self.left) {
                Some(left_cofactor) => division
                    .try_div(self.right)
                    .map(|right_cofactor| (left_cofactor, right_cofactor)),
                None => None,
            },
            None => self.left.try_div(&candidate).and_then(|left_cofactor| {
                self.right
                    .try_div(&candidate)
                    .map(|right_cofactor| (left_cofactor, right_cofactor))
            }),
        }?;
        Some((candidate, exact_cofactors.0, exact_cofactors.1))
    }

    /// Rescale a constant-normalized CRT polynomial to the leading-coordinate representative.
    fn leading_reconstruction(
        &self,
        reconstruction: &MultivariatePolynomial<IntegerRing, E>,
        modulus: &Integer,
    ) -> MultivariatePolynomial<IntegerRing, E> {
        let leading = reconstruction.lcoeff();
        debug_assert!(Z.is_one(&Z.gcd(&leading, modulus)));
        let scale = (self
            .normalization
            .leading_coefficient()
            .clone()
            .symmetric_mod(modulus)
            * leading.mod_inverse(modulus))
        .symmetric_mod(modulus);
        reconstruction.map_coeff(
            |coefficient| (coefficient * &scale).symmetric_mod(modulus),
            Z,
        )
    }

    /// Merges modular GCD images until the reconstructed polynomial divides both inputs.
    fn run(
        self,
    ) -> Option<(
        MultivariatePolynomial<IntegerRing, E>,
        MultivariatePolynomial<IntegerRing, E>,
        MultivariatePolynomial<IntegerRing, E>,
    )> {
        let mut primes = univariate_modular_gcd_prime_iterator();
        let mut gcd_degree = None;
        let mut reconstruction = self.left.zero();
        let mut modulus = Integer::one();
        let mut next_reconstruction_bits = self.reconstruction_start_bits;
        let mut failed_probe_image_gap = 1u64;
        let leading_reconstruction_start_bits = self
            .normalization
            .leading_coefficient()
            .significant_bits()
            .saturating_add(2);
        let mut next_leading_reconstruction_bits = self
            .normalization
            .uses_constant()
            .then_some(leading_reconstruction_start_bits);
        let mut failed_leading_probe_image_gap = 1u64;

        loop {
            let prime = primes.next()?;
            let field = Zp64::new(prime);
            let normalization_image = self.normalization.coefficient().to_finite_field(&field);
            if field.is_zero(&normalization_image) {
                continue;
            }

            let left_leading_image = self.primitive_left.lcoeff().to_finite_field(&field);
            let right_leading_image = self.primitive_right.lcoeff().to_finite_field(&field);
            if field.is_zero(&left_leading_image) || field.is_zero(&right_leading_image) {
                continue;
            }

            let normalize_constant = self.normalization.uses_constant();
            let requested_leading = if normalize_constant {
                field.one()
            } else {
                normalization_image
            };
            let mut image = if let Some(dense_image) = DenseZp64UnivariateGcdImage::new(
                self.primitive_left.as_ref(),
                self.primitive_right.as_ref(),
                self.variable,
                &field,
            ) {
                dense_image.run(requested_leading)
            } else {
                let left_image = self.primitive_left.map_coeff(
                    |coefficient| coefficient.to_finite_field(&field),
                    field.clone(),
                );
                let right_image = self.primitive_right.map_coeff(
                    |coefficient| coefficient.to_finite_field(&field),
                    field.clone(),
                );
                debug_assert_eq!(
                    left_image.degree(self.variable),
                    self.primitive_left.degree(self.variable)
                );
                debug_assert_eq!(
                    right_image.degree(self.variable),
                    self.primitive_right.degree(self.variable)
                );
                left_image
                    .univariate_gcd(&right_image)
                    .mul_coeff(requested_leading)
            };
            if normalize_constant {
                let constant_image = image.get_constant();
                if field.is_zero(&constant_image) {
                    continue;
                }
                let constant_inverse =
                    DenseZp64UnivariateGcdImage::<E>::inverse_leading(&field, &constant_image);
                image = image.mul_coeff(field.mul(&normalization_image, &constant_inverse));
            }
            let image_degree = image.degree(self.variable);
            if image_degree.is_zero() {
                let candidate = self.left.constant(self.content_gcd.clone());
                let left_cofactor = self.left.clone().div_coeff(&self.content_gcd);
                let right_cofactor = self.right.clone().div_coeff(&self.content_gcd);
                return Some((candidate, left_cofactor, right_cofactor));
            }

            match gcd_degree {
                Some(degree) if image_degree > degree => continue,
                Some(degree) if image_degree == degree => {
                    IntegerPolynomialCrtContext::new(&modulus, &field)
                        .expect("univariate modular GCD prime repeated during CRT")
                        .merge_assign(&mut reconstruction, &image);
                    modulus *= prime;
                }
                _ => {
                    debug!(
                        "Starting univariate modular GCD reconstruction at degree {} modulo {}",
                        image_degree, prime
                    );
                    gcd_degree = Some(image_degree);
                    reconstruction =
                        image.map_coeff(|coefficient| field.to_symmetric_integer(coefficient), Z);
                    modulus = Integer::from(prime);
                    next_reconstruction_bits = self.reconstruction_start_bits;
                    failed_probe_image_gap = 1;
                    next_leading_reconstruction_bits = self
                        .normalization
                        .uses_constant()
                        .then_some(leading_reconstruction_start_bits);
                    failed_leading_probe_image_gap = 1;
                }
            }

            let modulus_bits = modulus.significant_bits();
            let selected_reconstruction_due = modulus_bits >= next_reconstruction_bits;
            let leading_reconstruction_due =
                next_leading_reconstruction_bits.is_some_and(|next_bits| modulus_bits >= next_bits);
            if !selected_reconstruction_due && !leading_reconstruction_due {
                continue;
            }

            let degree = gcd_degree.unwrap();
            let image_bits = Integer::from(prime).significant_bits();
            if selected_reconstruction_due {
                if let Some(result) = self.certified_reconstruction(&reconstruction, degree) {
                    // Nonzero input leading terms preserve the characteristic-zero GCD degree.
                    // Exact divisibility at that degree certifies the complete GCD.
                    return Some(result);
                }

                // The selected projective coordinate provides a cheap first probe point, not a
                // coefficient bound. Geometric backoff limits exact divisions of incomplete CRT
                // reconstructions.
                next_reconstruction_bits =
                    modulus_bits.saturating_add(image_bits.saturating_mul(failed_probe_image_gap));
                failed_probe_image_gap = failed_probe_image_gap.saturating_mul(2);
            }

            if leading_reconstruction_due {
                let leading_reconstruction = self.leading_reconstruction(&reconstruction, &modulus);
                if (!selected_reconstruction_due || leading_reconstruction != reconstruction)
                    && let Some(result) =
                        self.certified_reconstruction(&leading_reconstruction, degree)
                {
                    return Some(result);
                }

                next_leading_reconstruction_bits = Some(
                    modulus_bits
                        .saturating_add(image_bits.saturating_mul(failed_leading_probe_image_gap)),
                );
                failed_leading_probe_image_gap = failed_leading_probe_image_gap.saturating_mul(2);
            }
        }
    }
}

fn square_derivative_degree_candidate<E: PositiveExponent>(
    terms: usize,
    nvars: usize,
    a_degrees: &[E],
    b_degrees: &[E],
) -> bool {
    (64..=2048).contains(&terms)
        && nvars <= 8
        && a_degrees.len() == nvars
        && b_degrees.len() == nvars
        && a_degrees
            .iter()
            .all(|d| d.to_u32() <= 255 && d.to_u32() % 2 == 0)
        && a_degrees.iter().zip(b_degrees).all(|(a, b)| b <= a)
        && a_degrees
            .iter()
            .zip(b_degrees)
            .any(|(a, b)| a.to_u32() == b.to_u32() + 1)
}

impl<E: PositiveExponent> MultivariatePolynomial<IntegerRing, E> {
    /// For a primitive square A=S² and a scalar multiple B of A', the primitive
    /// GCD is S*gcd(S,S'). Check the derivative relation and the square exactly;
    /// bounded reconstruction and cheap nonsquare screens keep failures inexpensive.
    fn try_square_derivative_gcd(
        a: &Self,
        b: &Self,
        a_degrees: &[E],
        b_degrees: &[E],
    ) -> Option<Self> {
        for (a, b, a_degrees, b_degrees) in
            [(a, b, a_degrees, b_degrees), (b, a, b_degrees, a_degrees)]
        {
            if !square_derivative_degree_candidate(a.nterms(), a.nvars(), a_degrees, b_degrees)
                || a.coefficients.iter().any(|c| c.significant_bits() > 256)
            {
                continue;
            }
            let variable = (0..a.nvars()).find(|&variable| {
                if a_degrees[variable].to_u32() != b_degrees[variable].to_u32() + 1 {
                    return false;
                }
                let derivative = a.derivative(variable);
                if derivative.exponents != b.exponents || derivative.nterms() != b.nterms() {
                    return false;
                }
                let left_scale = b.lcoeff();
                let right_scale = derivative.lcoeff();
                derivative
                    .coefficients
                    .iter()
                    .zip(&b.coefficients)
                    .all(|(d, b)| d * &left_scale == b * &right_scale)
            });
            let Some(variable) = variable else { continue };
            let content_a = a.content();
            let mut primitive = a.clone().div_coeff(&content_a);
            if primitive.lcoeff().is_negative() {
                primitive = -primitive;
            }
            let is_square = |value: &Integer| {
                if value.is_negative() {
                    return false;
                }
                let root = value.root(2);
                &root * &root == *value
            };
            if !is_square(&primitive.lcoeff()) {
                continue;
            }
            let at_one = primitive
                .coefficients
                .iter()
                .fold(Integer::zero(), |sum, c| sum + c);
            if !is_square(&at_one) {
                continue;
            }
            let weights = (1..=a.nvars() as u64).collect::<Vec<_>>();
            let Some(value) = IntegerGcdEvaluation::value(&primitive, &weights) else {
                continue;
            };
            if !is_square(&value) {
                continue;
            }
            if let Some(root) = primitive.try_sparse_square_root_with_limit(1 << 16) {
                let gcd = root.gcd(&root.derivative(variable));
                return Some((&root * &gcd).mul_coeff(Z.gcd(&content_a, &b.content())));
            }
        }
        None
    }

    /// Reconstruct an integer polynomial from the symmetric digits of `value` in base `xi`.
    fn interpolate_univariate_integer(
        &self,
        mut value: Integer,
        variable: usize,
        xi: &Integer,
    ) -> Self {
        let xi_half = xi / &Integer::Single(2);
        let mut result = self.zero();
        let mut exponents = vec![E::zero(); self.nvars()];
        let mut exponent = 0u32;

        while !value.is_zero() {
            let (mut quotient, mut digit) = value.quot_rem(xi);
            if digit > xi_half {
                digit -= xi;
                quotient += 1i64;
            }

            if !digit.is_zero() {
                exponents[variable] = E::from_u32(exponent);
                result.append_monomial_back(digit, &exponents);
            }

            value = quotient;
            exponent += 1;
        }

        result
    }

    /// Run the integer heuristic directly when both inputs depend on one variable.
    fn heuristic_gcd_univariate(
        &self,
        b: &Self,
        variable: usize,
    ) -> Result<(Self, Self, Self), HeuristicGCDError> {
        let content_gcd = self.ring().gcd(&self.content(), &b.content());
        let mut a = Cow::Borrowed(self);
        let mut b = Cow::Borrowed(b);
        if !a.ring().is_one(&content_gcd) {
            a = Cow::Owned(a.into_owned().div_coeff(&content_gcd));
            b = Cow::Owned(b.into_owned().div_coeff(&content_gcd));
        }

        let max_a = a
            .coefficients
            .iter()
            .max_by(|left, right| left.abs_cmp(right))
            .unwrap_or(&Integer::Single(0));
        let max_b = b
            .coefficients
            .iter()
            .max_by(|left, right| left.abs_cmp(right))
            .unwrap_or(&Integer::Single(0));
        let minimum_maximum = if max_a.abs_cmp(max_b) == Ordering::Greater {
            max_b.abs()
        } else {
            max_a.abs()
        };
        let mut xi = &(&minimum_maximum * &Integer::Single(2)) + &Integer::Single(29);

        for retry in 0..6 {
            debug!("univariate round {}, xi={}", retry, xi);
            let evaluation_bits = |polynomial: &Self, maximum_coefficient: &Integer| {
                maximum_coefficient
                    .significant_bits()
                    .saturating_add(
                        xi.significant_bits()
                            .saturating_mul(polynomial.degree(variable).to_u32() as u64),
                    )
                    .saturating_add(ceil_log2_usize(polynomial.nterms()))
            };
            let estimated_bits = evaluation_bits(&a, max_a).max(evaluation_bits(&b, max_b));
            if estimated_bits > HEURISTIC_GCD_MAX_EVALUATED_COEFFICIENT_BITS {
                return Err(HeuristicGCDError::MaxSizeExceeded);
            }

            let evaluated_a = a.evaluate_univariate_horner(variable, &xi);
            let evaluated_b = b.evaluate_univariate_horner(variable, &xi);
            let evaluated_gcd = Z.gcd(&evaluated_a, &evaluated_b);

            let candidate = a.interpolate_univariate_integer(evaluated_gcd, variable, &xi);
            let candidate_content = candidate.content();
            let primitive_candidate = candidate.div_coeff(&candidate_content);
            if let Some(a_cofactor) = a.try_div(&primitive_candidate)
                && let Some(b_cofactor) = b.try_div(&primitive_candidate)
            {
                return Ok((
                    primitive_candidate.mul_coeff(content_gcd),
                    a_cofactor,
                    b_cofactor,
                ));
            }

            let evaluated_gcd = Z.gcd(&evaluated_a, &evaluated_b);
            let evaluated_a_cofactor = Z.exact_div_owned(evaluated_a, &evaluated_gcd);
            let a_cofactor = a.interpolate_univariate_integer(evaluated_a_cofactor, variable, &xi);
            if let Some(candidate) = a.try_div(&a_cofactor)
                && let Some(b_cofactor) = b.try_div(&candidate)
            {
                return Ok((candidate.mul_coeff(content_gcd), a_cofactor, b_cofactor));
            }

            let evaluated_b_cofactor = Z.exact_div_owned(evaluated_b, &evaluated_gcd);
            let b_cofactor = b.interpolate_univariate_integer(evaluated_b_cofactor, variable, &xi);
            if let Some(candidate) = b.try_div(&b_cofactor)
                && let Some(a_cofactor) = a.try_div(&candidate)
            {
                return Ok((candidate.mul_coeff(content_gcd), a_cofactor, b_cofactor));
            }

            xi = Z
                .quot_rem(&(&xi * &Integer::Single(73794)), &Integer::Single(27011))
                .0;
        }

        Err(HeuristicGCDError::BadReconstruction)
    }

    /// Perform a heuristic GCD algorithm.
    #[instrument(level = "debug", skip_all)]
    pub fn heuristic_gcd(&self, b: &Self) -> Result<(Self, Self, Self), HeuristicGCDError> {
        fn interpolate<E: PositiveExponent>(
            gamma: MultivariatePolynomial<IntegerRing, E>,
            var: usize,
            xi: &Integer,
        ) -> MultivariatePolynomial<IntegerRing, E> {
            let xi_half = xi / &Integer::Single(2);
            let mut coefficients = Vec::with_capacity(gamma.nterms());
            let mut exponents = Vec::with_capacity(gamma.exponents.len());

            // Each coefficient is an independent symmetric xi-adic integer. Decode it directly
            // instead of constructing and subtracting a polynomial for every radix digit.
            for term in &gamma {
                debug_assert!(term.exponents[var].is_zero());
                let mut coefficient = term.coefficient.clone();
                let mut exponent = 0u32;
                while !coefficient.is_zero() {
                    let (mut quotient, mut digit) = coefficient.quot_rem(xi);
                    if digit > xi_half {
                        digit -= xi;
                        quotient += 1i64;
                    }

                    if !digit.is_zero() {
                        coefficients.push(digit);
                        exponents.extend_from_slice(term.exponents);
                        let exponent_index = exponents.len() - gamma.nvars() + var;
                        exponents[exponent_index] = E::from_u32(exponent);
                    }

                    coefficient = quotient;
                    exponent += 1;
                }
            }

            if coefficients.is_empty() {
                return gamma.zero();
            }

            MultivariatePolynomial::from_coefficient_list(
                coefficients,
                exponents,
                gamma.variables().clone(),
                gamma.ring(),
            )
        }

        debug!("a={}; b={}", self, b);

        // do integer GCD
        let content_gcd = self.ring().gcd(&self.content(), &b.content());

        debug!("content={}", content_gcd);

        let mut a = Cow::Borrowed(self);
        let mut b = Cow::Borrowed(b);

        if !a.ring().is_one(&content_gcd) {
            a = Cow::Owned(a.into_owned().div_coeff(&content_gcd));
            b = Cow::Owned(b.into_owned().div_coeff(&content_gcd));
        }

        debug!("a_red={}; b_red={}", a, b);

        let estimated_bits = estimated_heuristic_gcd_evaluation_bits(&a, &b);
        if estimated_bits > HEURISTIC_GCD_MAX_EVALUATED_COEFFICIENT_BITS {
            debug!(
                "Estimated recursive heuristic evaluation coefficient is {} bits",
                estimated_bits
            );
            return Err(HeuristicGCDError::MaxSizeExceeded);
        }

        if let Some(var) =
            (0..a.nvars()).find(|x| a.degree(*x) > E::zero() && b.degree(*x) > E::zero())
        {
            let max_a = a
                .coefficients
                .iter()
                .max_by(|x1, x2| x1.abs_cmp(x2))
                .unwrap_or(&Integer::Single(0));

            let max_b = b
                .coefficients
                .iter()
                .max_by(|x1, x2| x1.abs_cmp(x2))
                .unwrap_or(&Integer::Single(0));

            let min = if max_a.abs_cmp(max_b) == Ordering::Greater {
                max_b.abs()
            } else {
                max_a.abs()
            };

            let mut xi = &(&min * &Integer::Single(2)) + &Integer::Single(29);

            for retry in 0..6 {
                debug!("round {}, xi={}", retry, xi);
                let evaluation_bits = |polynomial: &Self, max_coefficient: &Integer| {
                    max_coefficient
                        .significant_bits()
                        .saturating_add(
                            xi.significant_bits()
                                .saturating_mul(polynomial.degree(var).to_u32() as u64),
                        )
                        .saturating_add(ceil_log2_usize(polynomial.nterms()))
                };
                let estimated_bits = evaluation_bits(&a, max_a).max(evaluation_bits(&b, max_b));
                if estimated_bits > HEURISTIC_GCD_MAX_EVALUATED_COEFFICIENT_BITS {
                    debug!(
                        "Estimated heuristic evaluation coefficient is {} bits",
                        estimated_bits
                    );
                    return Err(HeuristicGCDError::MaxSizeExceeded);
                }

                let aa = a.replace(var, &xi);
                let bb = b.replace(var, &xi);

                // Substitution often leaves a univariate image in a larger
                // variable map. Use its scalar Horner path instead of building
                // constant polynomials through another multivariate recursion.
                let mut remaining_variables = (0..aa.nvars()).filter(|&variable| {
                    aa.degree(variable) > E::zero() || bb.degree(variable) > E::zero()
                });
                let remaining_variable = remaining_variables.next().filter(|&variable| {
                    remaining_variables.next().is_none()
                        && aa.degree(variable) > E::zero()
                        && bb.degree(variable) > E::zero()
                });
                let image_gcd = if let Some(variable) = remaining_variable {
                    aa.heuristic_gcd_univariate(&bb, variable)
                } else {
                    aa.heuristic_gcd(&bb)
                };
                let (gamma, co_fac_p, co_fac_q) = match image_gcd {
                    Ok(x) => x,
                    Err(HeuristicGCDError::MaxSizeExceeded) => {
                        return Err(HeuristicGCDError::MaxSizeExceeded);
                    }
                    Err(HeuristicGCDError::BadReconstruction) => {
                        xi = Z
                            .quot_rem(&(&xi * &Integer::Single(73794)), &Integer::Single(27011))
                            .0;
                        continue;
                    }
                };

                debug!("gamma={}", gamma);

                let g = interpolate(gamma, var, &xi);
                let g_cont = g.content();

                let gc = g.div_coeff(&g_cont);

                // These reconstructed candidates still require exact division
                // checks. Reuse the bounded dense workspace for well-supported
                // inputs, with the ordinary checked division as its fallback.
                if let Some(q) = a.try_div_gcd_candidate(&gc)
                    && let Some(q1) = b.try_div_gcd_candidate(&gc)
                {
                    debug!("match {} {}", q, q1);
                    return Ok((gc.mul_coeff(content_gcd), q, q1));
                }

                debug!("co_fac_p {}", co_fac_p);

                if !co_fac_p.is_zero() {
                    let a_co_fac = interpolate(co_fac_p, var, &xi);

                    if let Some(q) = a.try_div_gcd_candidate(&a_co_fac)
                        && let Some(q1) = b.try_div_gcd_candidate(&q)
                    {
                        return Ok((q.mul_coeff(content_gcd), a_co_fac, q1));
                    }
                }

                if !co_fac_q.is_zero() {
                    let b_co_fac = interpolate(co_fac_q, var, &xi);
                    debug!("cofac b {}", b_co_fac);

                    if let Some(q) = b.try_div_gcd_candidate(&b_co_fac)
                        && let Some(q1) = a.try_div_gcd_candidate(&q)
                    {
                        return Ok((q.mul_coeff(content_gcd), q1, b_co_fac));
                    }
                }

                xi = Z
                    .quot_rem(&(&xi * &Integer::Single(73794)), &Integer::Single(27011))
                    .0;
            }

            Err(HeuristicGCDError::BadReconstruction)
        } else {
            Ok((self.constant(content_gcd), a.into_owned(), b.into_owned()))
        }
    }

    /// Returns the exact GCD of a polynomial collection when a partial collection GCD is a
    /// monomial.
    ///
    /// Every common divisor of the collection divides the partial GCD. When that candidate has one
    /// term, only its coefficient content and monomial exponents can remain common. Intersecting
    /// those values with the other entries therefore determines the complete collection GCD.
    fn try_gcd_multiple_from_monomial_candidate(
        candidate: &Self,
        remaining: &[Self],
    ) -> Option<Self> {
        if remaining
            .iter()
            .any(|polynomial| polynomial.variables() != candidate.variables())
        {
            return None;
        }
        if candidate.is_one() {
            return Some(candidate.one());
        }
        if candidate.nterms() != 1 {
            return None;
        }

        let mut content = candidate.content();
        let mut exponents = candidate.exponents(0).to_vec();
        for polynomial in remaining {
            content = polynomial.ring().gcd(&content, &polynomial.content());
            let metadata = GcdInputMetadata::scan(polynomial);
            for (exponent, variable) in exponents.iter_mut().zip(metadata.variables) {
                *exponent = (*exponent).min(variable.min_degree);
            }

            if polynomial.ring().is_one(&content)
                && exponents.iter().all(|exponent| exponent.is_zero())
            {
                break;
            }
        }

        Some(PolynomialGCD::normalize(
            candidate.monomial(content, exponents),
        ))
    }

    /// Computes the GCD of a nonempty collection of polynomials.
    ///
    /// When the sparsest entries are much smaller than the sampled aggregate, a bounded sequence
    /// of exact GCDs is used to detect whether the collection GCD is a monomial. Otherwise, the
    /// first candidate is obtained from `gcd(f0, f1 + k2*f2 + k3*f3 + ...)`. Every nontrivial
    /// candidate is checked against the remaining entries, and the process is repeated until it
    /// divides the full collection.
    pub fn gcd_multiple(
        mut f: Vec<MultivariatePolynomial<IntegerRing, E>>,
    ) -> MultivariatePolynomial<IntegerRing, E> {
        assert!(!f.is_empty());
        let zero = f[0].zero();
        let had_zero = f.iter().any(MultivariatePolynomial::is_zero);
        f.retain(|polynomial| !polynomial.is_zero());
        if f.is_empty() {
            return zero;
        }
        if had_zero && f.len() == 1 {
            return PolynomialGCD::normalize(f.swap_remove(0));
        }

        let mut prime_index = 1; // skip prime 2
        let mut loop_counter = 0;
        loop {
            if f.len() == 1 {
                return f.swap_remove(0);
            }

            if f.len() == 2 {
                return f[0].gcd(&f[1]);
            }

            // check if any entry is a number, as the gcd is then the gcd of the contents
            if let Some(n) = f.iter().find(|x| x.is_constant()) {
                let mut gcd = n.content();
                for x in f.iter() {
                    if x.ring().is_one(&gcd) {
                        break;
                    }

                    gcd = x.ring().gcd(&gcd, &x.content());
                }
                return n.constant(gcd);
            }

            f.sort_unstable_by(|a, b| b.nterms().cmp(&a.nterms())); // sort in decreasing order

            let a = f.pop().unwrap();
            let sampled_term_bound = f.iter().rev().take(20).map(|x| x.nterms()).sum::<usize>();
            let largest_sampled_entry = f.iter().rev().take(20).map(|x| x.nterms()).max().unwrap();

            // Repeatedly intersect the sparsest entry with a prefix whose input support is at most
            // one quarter of the sampled aggregate. A monomial candidate confines the collection
            // GCD to that monomial, so intersecting its exponents and content with the other
            // entries completes the GCD. Stop if the intermediate GCD itself becomes too large;
            // if the bounded prefix stays multi-term, use the aggregate candidate below.
            if f.last()
                .is_some_and(|b| b.nterms().saturating_mul(4) <= largest_sampled_entry)
            {
                let mut probed_terms = 0usize;
                let mut candidate: Option<Self> = None;
                for (probe_index, polynomial) in f.iter().rev().take(20).enumerate() {
                    let next_probed_terms = probed_terms.saturating_add(polynomial.nterms());
                    if next_probed_terms.saturating_mul(4) > sampled_term_bound {
                        break;
                    }
                    probed_terms = next_probed_terms;

                    let next_candidate = match candidate.take() {
                        Some(candidate) => candidate.gcd(polynomial),
                        None => a.gcd(polynomial),
                    };
                    let candidate_ref = candidate.insert(next_candidate);

                    if let Some(gcd) = Self::try_gcd_multiple_from_monomial_candidate(
                        candidate_ref,
                        &f[..f.len() - probe_index - 1],
                    ) {
                        return gcd;
                    }
                    if candidate_ref.nterms().saturating_mul(4) > sampled_term_bound {
                        break;
                    }
                }
            }

            let mut b = a.zero_with_capacity(sampled_term_bound);

            // Prevent sampling f[i] and f[i+prime_len] with the same prefactor every iteration.
            let num_primes = if f.len().is_multiple_of(SMALL_PRIMES.len()) {
                SMALL_PRIMES.len() - 1
            } else {
                SMALL_PRIMES.len()
            };

            // Try the 20 smallest chunks.
            for p in f.iter().rev().take(20) {
                let k = Integer::Single(SMALL_PRIMES[prime_index % num_primes]);
                prime_index += 1;
                b = b + p.clone().mul_coeff(k);
            }

            let mut gcd = a.gcd(&b);
            if gcd.is_one() {
                return gcd;
            }

            // remove the content from the gcd before the division test as the odds
            // of an unlucky content are high
            let content = gcd.content();
            gcd = gcd.div_coeff(&content);
            let mut content_gcd = content;

            let old_length = f.len();

            f.retain(|x| {
                if x.try_div(&gcd).is_some() {
                    content_gcd = gcd.ring().gcd(&content_gcd, &x.content());
                    false
                } else {
                    true
                }
            });

            gcd = gcd.mul_coeff(content_gcd);

            if f.is_empty() {
                return gcd;
            }

            debug!(
                "Multiply GCD not found in one try, current estimate: {}",
                gcd
            );

            f.push(gcd);

            if f.len() == old_length + 1 && loop_counter > 5 {
                debug!("Multiple GCD failed");
                return MultivariatePolynomial::repeated_gcd(f);
            }

            loop_counter += 1;
        }
    }

    /// Check dense reconstructed candidates through an integer evaluation. The
    /// decoded quotient is accepted only with an injectivity bound for the
    /// complete product, so this is an exact certificate, not a spot check.
    fn try_div_gcd_candidate_integer(&self, divisor: &Self) -> Option<Self> {
        #[cfg(feature = "integer-gmp")]
        if self.nterms() >= 512 && divisor.nterms() >= 256 {
            use crate::kernels::DivisionAttempt;
            match self.try_div_gcd_candidate_encoded(divisor) {
                DivisionAttempt::Quotient(q) => return Some(q),
                DivisionAttempt::NotDivisible => return None,
                DivisionAttempt::Unsupported => {}
            }
        }
        self.try_div_gcd_candidate(divisor)
    }

    #[cfg(feature = "integer-gmp")]
    #[instrument(level = "trace", skip_all)]
    fn try_div_gcd_candidate_encoded(
        &self,
        divisor: &Self,
    ) -> crate::kernels::DivisionAttempt<Self> {
        self.divide_gcd_encoded(divisor, false)
    }

    /// `assume_exact` is reserved for divisions by a previously proved GCD.
    #[cfg(feature = "integer-gmp")]
    fn divide_gcd_encoded(
        &self,
        divisor: &Self,
        assume_exact: bool,
    ) -> crate::kernels::DivisionAttempt<Self> {
        use crate::kernels::DivisionAttempt::*;
        let encoding = match IntegerGcdEncoding::new(self, divisor) {
            Ok(encoding) => encoding,
            Err(result) => return result,
        };
        let log_terms = u64::from(usize::BITS - self.nterms().leading_zeros());
        let padded_bits = encoding.input_bits.max(encoding.divisor_bits) + log_terms + 8;
        let digit_words = padded_bits.div_ceil(32) as usize;
        let Some(words) = encoding.total.checked_mul(digit_words) else {
            return Unsupported;
        };
        if words > 16 * 1024 * 1024 / 4 {
            return Unsupported;
        }
        let narrow_words = padded_bits
            .div_ceil(2)
            .max(encoding.input_bits.saturating_sub(encoding.divisor_bits) + 8)
            .div_ceil(32) as usize;
        // The second evaluation pays off only for large encodings with a
        // substantial reduction in the integer division size.
        if words >= 1 << 16 && narrow_words * 7 <= digit_words * 4 {
            match self.divide_gcd_encoded_at_width(
                divisor,
                &encoding,
                narrow_words,
                true,
                assume_exact,
            ) {
                Unsupported => {}
                result => return result,
            }
        }
        self.divide_gcd_encoded_at_width(divisor, &encoding, digit_words, false, assume_exact)
    }

    /// Pack both signs of the radix. Coefficients may overlap the next slot;
    /// signed word accumulators handle that overlap without large integer shifts.
    #[cfg(feature = "integer-gmp")]
    fn pack_gcd_integer_pair(
        &self,
        encoding: &IntegerGcdEncoding,
        digit_words: usize,
        coefficient_bits: u64,
    ) -> Option<(Integer, Integer)> {
        use numerica::domains::backend::integer::MultiPrecisionInteger;
        use rug::integer::Order;
        let coefficient_words = usize::try_from(coefficient_bits.div_ceil(32)).ok()?;
        // Each word receives at most two coefficient words, so i64 cannot overflow.
        if digit_words == 0 || coefficient_words > digit_words.checked_mul(2)? {
            return None;
        }
        if self.is_zero() {
            return Some((Integer::zero(), Integer::zero()));
        }
        let words = encoding
            .index(self.last_exponents())
            .checked_mul(digit_words)?
            .checked_add(coefficient_words)?
            .checked_add(2)?;
        if words > 16 * 1024 * 1024 / 4 {
            return None;
        }
        let mut positive_radix = vec![0i64; words];
        let mut negative_radix = vec![0i64; words];
        let mut scratch = vec![0u32; coefficient_words];
        for term in self {
            let index = encoding.index(term.exponents);
            let offset = index * digit_words;
            let magnitude = match term.coefficient {
                Integer::Large(value) => Cow::Borrowed(value),
                value => Cow::Owned(value.clone().to_multi_prec()),
            };
            let count = term.coefficient.significant_bits().div_ceil(32) as usize;
            magnitude
                .as_raw()
                .write_digits(&mut scratch[..count], Order::Lsf);
            let sign = if term.coefficient.is_negative() {
                -1i64
            } else {
                1
            };
            let other_sign = if index % 2 == 0 { sign } else { -sign };
            for (j, &word) in scratch[..count].iter().enumerate() {
                positive_radix[offset + j] += sign * i64::from(word);
                negative_radix[offset + j] += other_sign * i64::from(word);
            }
        }
        let normalize = |accumulator: Vec<i64>| {
            let mut carry = 0i64;
            let mut digits = Vec::with_capacity(accumulator.len());
            for word in accumulator {
                let value = word + carry;
                digits.push(value as u32);
                carry = value >> 32;
            }
            debug_assert!(carry == 0 || carry == -1);
            let negative = carry == -1;
            if negative {
                let mut carry = true;
                for word in &mut digits {
                    let (value, overflow) = (!*word).overflowing_add(u32::from(carry));
                    *word = value;
                    carry = overflow;
                }
            }
            let mut value =
                MultiPrecisionInteger::from_raw(rug::Integer::from_digits(&digits, Order::Lsf));
            if negative {
                value = -value;
            }
            Integer::from(value)
        };
        Some((normalize(positive_radix), normalize(negative_radix)))
    }

    #[cfg(feature = "integer-gmp")]
    fn divide_gcd_encoded_at_width(
        &self,
        divisor: &Self,
        encoding: &IntegerGcdEncoding,
        digit_words: usize,
        symmetric: bool,
        assume_exact: bool,
    ) -> crate::kernels::DivisionAttempt<Self> {
        use crate::kernels::DivisionAttempt::{self, *};
        use numerica::domains::backend::integer::MultiPrecisionInteger;
        use rug::integer::Order;
        let IntegerGcdEncoding {
            bases,
            bounds,
            total,
            input_bits,
            divisor_bits,
        } = encoding;
        let from_words = |words: &[u32]| {
            Integer::from(MultiPrecisionInteger::from_raw(rug::Integer::from_digits(
                words,
                Order::Lsf,
            )))
        };
        let pack = |p: &Self| {
            let words = (encoding.index(p.last_exponents()) + 1) * digit_words;
            let mut positive = vec![0u32; words];
            let mut negative = vec![0u32; words];
            for t in p {
                let index = encoding.index(t.exponents);
                let target = if t.coefficient.is_negative() {
                    &mut negative
                } else {
                    &mut positive
                };
                let magnitude = match t.coefficient {
                    Integer::Large(value) => Cow::Borrowed(value),
                    value => Cow::Owned(value.clone().to_multi_prec()),
                };
                magnitude.as_raw().write_digits(
                    &mut target[index * digit_words..(index + 1) * digit_words],
                    Order::Lsf,
                );
            }
            from_words(&positive) - from_words(&negative)
        };
        let (numerator, denominator, negative_images) = if symmetric {
            let Some((numerator, negative_numerator)) =
                self.pack_gcd_integer_pair(encoding, digit_words, *input_bits)
            else {
                return Unsupported;
            };
            let Some((denominator, negative_denominator)) =
                divisor.pack_gcd_integer_pair(encoding, digit_words, *divisor_bits)
            else {
                return Unsupported;
            };
            (
                numerator,
                denominator,
                Some((negative_numerator, negative_denominator)),
            )
        } else {
            (pack(self), pack(divisor), None)
        };
        if denominator.is_zero() {
            return Unsupported;
        }
        let encoded = if assume_exact {
            Z.exact_div_owned(numerator, &denominator).to_multi_prec()
        } else {
            let (quotient, remainder) = numerator
                .to_multi_prec()
                .div_rem_euc(denominator.to_multi_prec());
            if !remainder.is_zero() {
                return NotDivisible;
            }
            quotient
        };
        let encoded = Integer::from(encoded);
        let mut quotient = self.zero();
        let mut max_bits = 0;
        let mut exponents = vec![E::zero(); self.nvars()];
        let mut append_coefficient = |index: usize, coefficient: Integer| {
            if coefficient.is_zero() {
                return true;
            }
            if index >= *total {
                return false;
            }
            max_bits = max_bits.max(coefficient.significant_bits());
            let mut position = index;
            for ((e, &base), &bound) in exponents.iter_mut().zip(bases).zip(bounds).rev() {
                let degree = position % base;
                if degree > bound {
                    return false;
                }
                *e = E::from_u32(degree as u32);
                position /= base;
            }
            quotient.append_monomial_back(coefficient, &exponents);
            true
        };
        if let Some(coefficients) = encoded.try_decode_balanced_radix(digit_words * 32) {
            for (index, coefficient) in coefficients {
                if !append_coefficient(index as usize, coefficient) {
                    return Unsupported;
                }
            }
        } else {
            let negative = encoded.is_negative();
            let digits = encoded
                .to_multi_prec()
                .as_raw()
                .to_digits::<u32>(Order::Lsf);
            let radix = Integer::from(2).pow((digit_words * 32) as u64);
            let half = &radix / &Integer::from(2);
            let mut carry = false;
            for (index, chunk) in digits
                .chunks(digit_words)
                .chain(std::iter::once(&[][..]))
                .enumerate()
            {
                let mut coefficient = from_words(chunk) + Integer::from(u8::from(carry));
                carry = coefficient >= half;
                if carry {
                    coefficient -= &radix;
                }
                if negative {
                    coefficient = -coefficient;
                }
                if !append_coefficient(index, coefficient) {
                    return Unsupported;
                }
            }
        }
        // Each product coefficient has at most min(#quotient, #divisor)
        // summands. Degree bounds exclude collisions in the mixed-radix map.
        // With evaluations at both B and -B, the even and odd residual parts
        // each vanish at B^2. Coefficients below B^2/2 prove both parts zero.
        // The single-evaluation path instead requires coefficients below B/2.
        let terms = quotient.nterms().min(divisor.nterms());
        let product_bits = max_bits + divisor_bits + u64::from(usize::BITS - terms.leading_zeros());
        let certificate_bits = (digit_words * 32 * if symmetric { 2 } else { 1 }) as u64;
        if certificate_bits <= (*input_bits).max(product_bits) + 2 {
            return Unsupported;
        }
        if let Some((negative_numerator, negative_denominator)) = negative_images {
            let Some((_, negative_quotient)) =
                quotient.pack_gcd_integer_pair(encoding, digit_words, max_bits)
            else {
                return Unsupported;
            };
            if negative_quotient * negative_denominator != negative_numerator {
                // Narrow digits may have carried even for a true quotient.
                return Unsupported;
            }
        }
        DivisionAttempt::Quotient(quotient)
    }

    /// Lift projectively normalized CRT coefficients with a reconstructed common denominator.
    ///
    /// If the modular coefficients represent `g_i / g_pivot`, multiplying them by the common
    /// denominator makes every coefficient integral. A symmetric lift followed by removal of the
    /// integer content then recovers the primitive GCD candidate. The caller verifies the result
    /// by exact division because one reconstructed coefficient can expose only a proper divisor of
    /// the full common denominator.
    fn lift_projective_gcd(
        modular_gcd: &Self,
        modulus: &Integer,
        denominator: &Integer,
    ) -> Option<Self> {
        let mut candidate = modular_gcd.clone();
        for coefficient in &mut candidate.coefficients {
            let lifted = (coefficient.clone() * denominator).symmetric_mod(modulus);
            if lifted.is_zero() {
                return None;
            }
            *coefficient = lifted;
        }

        let content = candidate.content();
        if content.is_zero() {
            return None;
        }
        candidate = candidate.div_coeff(&content);
        if candidate.lcoeff().is_negative() {
            candidate = candidate.mul_coeff(Integer::from(-1));
        }
        Some(candidate)
    }

    fn gcd_primitive_with_cofactors(
        a: &Self,
        b: &Self,
        vars: &[usize],
        bounds: &mut [E],
        cofactors: Option<&mut Option<(Self, Self)>>,
    ) -> Self {
        let force_hu = GLOBAL_SETTINGS
            .force_hu_monagan_poly_gcd
            .load(std::sync::atomic::Ordering::Relaxed);
        if force_hu
            || (GLOBAL_SETTINGS
                .use_hu_monagan_poly_gcd
                .load(std::sync::atomic::Ordering::Relaxed)
                && should_use_hu_monagan(a, b, vars, bounds))
        {
            let anchor = HuMonaganAnchor::from_inputs(a, b);
            if let Some(g) = a.gcd_hu_monagan_with_anchor(b, bounds, anchor) {
                return g;
            }
        }

        let mut tight_bounds: SmallVec<[E; INLINED_EXPONENTS]> = bounds.iter().cloned().collect();
        MultivariatePolynomial::gcd_zippel_auto(a, b, vars, bounds, &mut tight_bounds, cofactors)
    }

    /// Compute the gcd of two multivariate polynomials using Zippel's algorithm with a selected
    /// modular word size.
    fn gcd_zippel_auto(
        &self,
        b: &Self,
        vars: &[usize],
        bounds: &mut [E],
        tight_bounds: &mut [E],
        cofactors: Option<&mut Option<(Self, Self)>>,
    ) -> Self {
        let gamma = self
            .ring()
            .gcd(&self.lcoeff_varorder(vars), &b.lcoeff_varorder(vars));
        debug!(
            "gamma {} ({} significant bits)",
            gamma,
            gamma.significant_bits()
        );

        #[cfg(feature = "binary_size")]
        {
            Self::gcd_zippel::<u64>(self, b, vars, bounds, tight_bounds, &gamma, cofactors)
        }

        #[cfg(not(feature = "binary_size"))]
        {
            if should_use_u64_zippel(self, b, &gamma) {
                debug!("Using 64-bit modular images for Zippel GCD");
                Self::gcd_zippel::<u64>(self, b, vars, bounds, tight_bounds, &gamma, cofactors)
            } else {
                debug!("Using 32-bit modular images for Zippel GCD");
                Self::gcd_zippel::<u32>(self, b, vars, bounds, tight_bounds, &gamma, cofactors)
            }
        }
    }

    /// Compute the gcd using Zippel's algorithm and the supplied modular workspace.
    /// TODO: provide a parallel implementation?
    #[instrument(level = "debug", skip_all)]
    #[inline(never)]
    fn gcd_zippel<UField: ModularGcdWorkspace>(
        &self,
        b: &Self,
        vars: &[usize], // variables
        bounds: &mut [E],
        tight_bounds: &mut [E],
        gamma: &Integer,
        mut cofactors: Option<&mut Option<(Self, Self)>>,
    ) -> Self
    where
        FiniteField<UField>: FiniteFieldCore<UField> + Set<Element = FiniteFieldElement<UField>>,
        <FiniteField<UField> as Set>::Element: Copy,
        Integer: ToFiniteField<UField> + FromFiniteField<UField>,
    {
        debug!("Zippel gcd of {} and {}", self, b);
        #[cfg(debug_assertions)]
        {
            self.check_consistency();
            b.check_consistency();
        }

        let evaluation = IntegerGcdEvaluation::new(self, b, vars);
        let mut primes = ModularGcdPrimeIterator::for_workspace::<UField>();
        let reduction_bits = if self.nterms() + b.nterms() >= 32 {
            self.coefficients
                .iter()
                .chain(&b.coefficients)
                .map(Integer::significant_bits)
                .max()
                .unwrap_or(0)
        } else {
            0
        };
        let modular_inputs = |field: &FiniteField<UField>| {
            let reducer = UField::integer_reducer(field.get_prime(), reduction_bits);
            let reduce = |coefficient: &Integer| {
                field.to_element(UField::reduce_precomputed(coefficient, &reducer))
            };
            (
                self.map_coeff(reduce, field.clone()),
                b.map_coeff(reduce, field.clone()),
            )
        };

        'newfirstprime: loop {
            let Some(p) = primes.next() else {
                panic!("Ran out of primes for gcd reconstruction.\ngcd({self},{b})");
            };
            let Some(p) = UField::try_from_integer(p.into()) else {
                panic!("Ran out of primes for gcd reconstruction.\ngcd({self},{b})");
            };

            let mut finite_field = FiniteField::<UField>::new(p.clone());
            let mut gammap = gamma.to_finite_field(&finite_field);

            if finite_field.is_zero(&gammap) {
                continue 'newfirstprime;
            }

            let (ap, bp) = modular_inputs(&finite_field);

            debug!("New first image: gcd({},{}) mod {}", ap, bp, p);

            // calculate modular gcd image
            let mut gp = match MultivariatePolynomial::gcd_shape_modular(
                &ap,
                &bp,
                vars,
                bounds,
                tight_bounds,
            ) {
                Some(x) => x,
                None => {
                    debug!("Modular GCD failed: getting new prime");
                    continue 'newfirstprime;
                }
            };

            debug!("GCD suggestion: {}", gp);

            bounds[vars[0]] = gp.degree(vars[0]);

            // Interpolate the smaller cofactor when a dense bivariate GCD
            // contains most of the input. Its degree and height can be much
            // smaller than those of the GCD itself.
            let mut reconstruct_cofactor = false;
            if vars.len() == 2
                && self.nterms() >= 512
                && gp.nterms() > self.nterms() / 2
                && let Some(cofactor) = ap.try_div(&gp)
                && cofactor.degree(vars[0]) > E::zero()
                && cofactor.nterms().saturating_mul(2) < gp.nterms()
            {
                gp = cofactor;
                reconstruct_cofactor = true;
            }
            let mut certify = |candidate: Self, degree: E| {
                if evaluation
                    .as_ref()
                    .is_some_and(|evaluation| !evaluation.passes(&candidate, !reconstruct_cofactor))
                {
                    return None;
                }
                if candidate.is_one() && !reconstruct_cofactor {
                    return Some(candidate);
                }
                let (gcd, left) = if reconstruct_cofactor {
                    let gcd = self.try_div_gcd_candidate_integer(&candidate)?;
                    if gcd.degree(vars[0]) != degree {
                        return None;
                    }
                    (gcd, candidate)
                } else {
                    let left = self.try_div_gcd_candidate_integer(&candidate)?;
                    (candidate, left)
                };
                let right = b.try_div_gcd_candidate_integer(&gcd)?;
                if let Some(output) = cofactors.as_deref_mut() {
                    *output = Some((left, right));
                }
                Some(gcd)
            };

            // construct a new assumed form
            // we have to find the proper normalization
            let gfu = gp.to_univariate_polynomial_list(vars[0]);

            // find a coefficient of x1 in gf that is a monomial (single scaling)
            let mut single_scale = None;
            let mut nx = 0; // count the minimal number of samples needed
            for (i, (c, _e)) in gfu.iter().enumerate() {
                if c.nterms() > nx {
                    nx = c.nterms();
                }
                if c.nterms() == 1 {
                    single_scale = Some(i);
                }
            }

            // In the case of multiple scaling, each sample adds an
            // additional unknown, except for the first
            if single_scale.is_none() {
                let mut nx1 = (gp.nterms() - 1) / (gfu.len() - 1);
                if (gp.nterms() - 1) % (gfu.len() - 1) != 0 {
                    nx1 += 1;
                }
                if nx < nx1 {
                    nx = nx1;
                }
                debug!("Multiple scaling case: sample {} times", nx);
            }

            // Reconstruct the gcd projectively. Scaling every modular image by a coefficient of
            // the gcd itself avoids the potentially much larger `gamma / lc(g)` multiplier used
            // by classical integer CRT. Prefer the constant term: it is often small, and then
            // rational reconstruction needs roughly the height of the gcd instead of the height
            // of the input leading coefficients.
            let pivot_index = gp
                .exponents_iter()
                .position(|exponents| exponents.iter().all(|exponent| *exponent == E::zero()))
                .unwrap_or_else(|| {
                    gp.exponents_iter()
                        .enumerate()
                        .min_by_key(|(_, exponents)| {
                            exponents
                                .iter()
                                .map(|exponent| exponent.to_u32() as u64)
                                .sum::<u64>()
                        })
                        .map(|(index, _)| index)
                        .unwrap_or(0)
                });
            let pivot_exponents = gp.exponents(pivot_index).to_vec();
            // Boundary coefficients often have much smaller numerators than
            // interior coefficients. They can reveal the common denominator
            // before a full rational reconstruction becomes possible.
            let mut denominator_probes = Vec::new();
            if vars.len() == 2 && gp.nterms() >= 512 {
                // Nearby coefficients can expose prime-power factors that a
                // corner coefficient cancels against the normalization pivot.
                denominator_probes.extend((0..9).chain(gp.nterms() - 9..gp.nterms()));
                denominator_probes.retain(|&index| index != pivot_index);
                for &variable in vars {
                    let index = gp
                        .exponents_iter()
                        .enumerate()
                        .max_by_key(|(_, exponents)| exponents[variable])
                        .map(|(index, _)| index)
                        .unwrap();
                    if index != pivot_index && !denominator_probes.contains(&index) {
                        denominator_probes.push(index);
                    }
                }
            }
            let pivot_inverse = gp.ring().inv(&gp.coefficients[pivot_index]);
            gp = gp.mul_coeff(pivot_inverse);

            // construct the gcd suggestion in Z
            let mut gm = self.zero_with_capacity(gp.nterms());
            gm.exponents.clone_from(&gp.exponents);
            gm.coefficients = gp
                .coefficients
                .iter()
                .map(|coefficient| gp.ring().to_symmetric_integer(coefficient))
                .collect();

            let mut m = Integer::from_prime(&finite_field); // size of finite field

            debug!("Projective GCD suggestion: {} mod {} ", gm, p);
            let mut reconstruction_probe = (pivot_index != 0)
                .then_some(0)
                .unwrap_or_else(|| if gp.nterms() > 1 { 1 } else { 0 });
            let mut accepted_images = 1usize;
            let mut next_reconstruction_image = 1usize;
            let mut consecutive_probe_failures = 0usize;
            let mut failed_full_reconstruction_probe = None;

            // add new primes until we can reconstruct the full gcd
            'newprime: loop {
                let mut boundary_denominator = Integer::one();
                let mut reconstructed_boundary = false;
                for &index in &denominator_probes {
                    if let Ok(coefficient) =
                        Rational::maximal_quotient_reconstruction(&gm.coefficients[index], &m, None)
                        && !Q.is_zero(&coefficient)
                    {
                        let denominator = coefficient.denominator_ref();
                        let common = Z.gcd(&boundary_denominator, denominator);
                        boundary_denominator *= denominator / &common;
                        reconstructed_boundary = true;
                    }
                }
                if reconstructed_boundary
                    && !boundary_denominator.is_one()
                    && let Some(candidate) =
                        Self::lift_projective_gcd(&gm, &m, &boundary_denominator)
                    && let Some(gcd) = certify(candidate, bounds[vars[0]])
                {
                    return gcd;
                }
                // A prime dividing `gamma` was rejected above, so reduction preserves the true
                // GCD's leading multidegree. The lifted candidate retains every nonzero term of
                // the modular GCD. If it divides both integer inputs, its multidegree is therefore
                // both at least and at most that of the true GCD, which certifies the full GCD.
                // Probe one coefficient first so that insufficient moduli do not trigger a full
                // reconstruction attempt.
                'reconstruction_attempt: {
                    if accepted_images < next_reconstruction_image {
                        break 'reconstruction_attempt;
                    }

                    let reconstructed_probe = Rational::maximal_quotient_reconstruction(
                        &gm.coefficients[reconstruction_probe],
                        &m,
                        None,
                    );

                    let reconstructed_probe = match reconstructed_probe {
                        Ok(coefficient) if !Q.is_zero(&coefficient) => coefficient,
                        _ => {
                            consecutive_probe_failures += 1;
                            failed_full_reconstruction_probe = None;
                            next_reconstruction_image = accepted_images
                                + if consecutive_probe_failures >= 2 {
                                    2
                                } else {
                                    1
                                };
                            break 'reconstruction_attempt;
                        }
                    };

                    consecutive_probe_failures = 0;

                    // The reduced projective coefficient denominators all divide the primitive
                    // pivot coefficient. When the probe exposes that common denominator, it can
                    // lift the entire candidate without reconstructing every coefficient.
                    // Do not repeat a common-denominator lift already rejected
                    // by the boundary probes in this image.
                    if (!reconstructed_boundary
                        || boundary_denominator.is_one()
                        || reconstructed_probe.denominator_ref() != &boundary_denominator)
                        && let Some(gc) = Self::lift_projective_gcd(
                            &gm,
                            &m,
                            reconstructed_probe.denominator_ref(),
                        )
                    {
                        debug!("Common-denominator GCD suggestion: {}", gc);
                        if let Some(gcd) = certify(gc, bounds[vars[0]]) {
                            return gcd;
                        }
                    }

                    let stable_after_failed_full_reconstruction = failed_full_reconstruction_probe
                        .as_ref()
                        .is_none_or(|previous| previous == &reconstructed_probe);
                    if !stable_after_failed_full_reconstruction {
                        failed_full_reconstruction_probe = Some(reconstructed_probe);
                        next_reconstruction_image = accepted_images + 1;
                    } else {
                        failed_full_reconstruction_probe = None;
                        let mut rational_coefficients = Vec::with_capacity(gm.nterms());
                        let mut failed_coefficient = None;

                        for (coefficient_index, coefficient) in gm.coefficients.iter().enumerate() {
                            let reconstructed = if coefficient_index == reconstruction_probe {
                                Ok(reconstructed_probe.clone())
                            } else {
                                Rational::maximal_quotient_reconstruction(coefficient, &m, None)
                            };
                            let Ok(coefficient) = reconstructed else {
                                failed_coefficient = Some(coefficient_index);
                                break;
                            };
                            if Q.is_zero(&coefficient) {
                                failed_coefficient = Some(coefficient_index);
                                break;
                            }
                            rational_coefficients.push(coefficient);
                        }

                        if let Some(coefficient_index) = failed_coefficient {
                            // Probe the first coefficient that blocked the full sweep after the
                            // next modular image has been accumulated.
                            reconstruction_probe = coefficient_index;
                            next_reconstruction_image = accepted_images + 1;
                        } else {
                            let hardest_coefficient = rational_coefficients
                                .iter()
                                .enumerate()
                                .max_by_key(|(_, coefficient)| {
                                    coefficient.numerator_ref().significant_bits()
                                        + coefficient.denominator_ref().significant_bits()
                                })
                                .map(|(index, _)| index)
                                .unwrap_or(reconstruction_probe);

                            let rational_gcd = MultivariatePolynomial::from_parts(
                                rational_coefficients,
                                gm.exponents.clone(),
                                Q,
                                gm.variables().clone(),
                            );
                            let content = rational_gcd.content();
                            let mut gc = rational_gcd.map_coeff(
                                |coefficient| Q.div(coefficient, &content).numerator(),
                                Z,
                            );
                            if gc.lcoeff().is_negative() {
                                gc = gc.mul_coeff(Integer::from(-1));
                            }

                            debug!("Final projective GCD suggestion: {}", gc);
                            if let Some(gcd) = certify(gc, bounds[vars[0]]) {
                                return gcd;
                            }

                            reconstruction_probe = hardest_coefficient;
                            failed_full_reconstruction_probe =
                                Some(rational_gcd.coefficients[hardest_coefficient].clone());
                            next_reconstruction_image = accepted_images + 1;
                            debug!("Projective reconstruction does not divide: more primes needed");
                        }
                    }
                }

                loop {
                    let Some(p) = primes.next() else {
                        panic!(
                            "Ran out of primes for gcd images.\ngcd({self},{b})\nAttempt: {gm}\n vars: {vars:?}, bounds: {bounds:?}; {tight_bounds:?}"
                        );
                    };
                    let Some(p) = UField::try_from_integer(p.into()) else {
                        panic!(
                            "Ran out of primes for gcd images.\ngcd({self},{b})\nAttempt: {gm}\n vars: {vars:?}, bounds: {bounds:?}; {tight_bounds:?}"
                        );
                    };

                    finite_field = FiniteField::<UField>::new(p.clone());

                    gammap = gamma.to_finite_field(&finite_field);

                    if !finite_field.is_zero(&gammap) {
                        break;
                    }
                }

                let (ap, bp) = modular_inputs(&finite_field);
                debug!("New image: gcd({},{})", ap, bp);

                // for the univariate case, we don't need to construct an image
                if vars.len() == 1 {
                    gp = ap.univariate_gcd(&bp);
                    if gp.degree(vars[0]) < bounds[vars[0]] {
                        // original image and variable bound unlucky: restart
                        debug!("Unlucky original image: restart");
                        continue 'newfirstprime;
                    }

                    if gp.degree(vars[0]) > bounds[vars[0]] {
                        // prime is probably unlucky
                        debug!("Unlucky current image: try new one");
                        continue 'newprime;
                    }

                    for m in gp.into_iter() {
                        if gfu.iter().all(|(_, pow)| *pow != m.exponents[vars[0]]) {
                            debug!("Bad shape: terms missing");
                            continue 'newfirstprime;
                        }
                    }
                } else {
                    let rec = if let Some(single_scale) = single_scale {
                        MultivariatePolynomial::construct_new_image_single_scale(
                            &ap,
                            &bp,
                            ap.degree(vars[0]),
                            bp.degree(vars[0]),
                            bounds,
                            single_scale,
                            &vars[1..],
                            vars[0],
                            &gfu,
                            reconstruct_cofactor,
                        )
                    } else {
                        MultivariatePolynomial::construct_new_image_multiple_scales(
                            &ap,
                            &bp,
                            // NOTE: different from paper where they use a.degree(..)
                            // it could be that the degree in ap is lower than that of a
                            // which means the sampling will never terminate
                            ap.degree(vars[0]),
                            bp.degree(vars[0]),
                            bounds,
                            &vars[1..],
                            vars[0],
                            &gfu,
                            reconstruct_cofactor,
                        )
                    };

                    match rec {
                        Ok(r) => {
                            gp = r;
                        }
                        Err(GCDError::BadOriginalImage) => continue 'newfirstprime,
                        Err(GCDError::BadCurrentImage) => continue 'newprime,
                    }
                }

                // Use the same projective normalization as the first image. A missing pivot means
                // this prime is unlucky for the assumed support.
                let Some(pivot_coefficient) = gp
                    .into_iter()
                    .find(|term| term.exponents == pivot_exponents)
                    .map(|term| *term.coefficient)
                else {
                    continue 'newprime;
                };
                gp = gp.mul_coeff(ap.ring().inv(&pivot_coefficient));
                debug!("gp: {} mod {}", gp, gp.ring().get_prime());

                let crt = IntegerPolynomialCrtContext::new(&m, gp.ring())
                    .expect("modular GCD prime repeated during CRT reconstruction");
                crt.merge_assign(&mut gm, &gp);

                self.ring()
                    .mul_assign(&mut m, &Integer::from_prime(&gp.ring()));
                accepted_images += 1;

                debug!("gm: {} from ring {}", gm, m);
            }
        }
    }

    /// Prepare the coefficient-free ratios and coefficient-weighted starting values for geometric
    /// evaluation of `poly`.
    fn evaluate_terms<PE: PositiveExponent>(
        p: &Zp64,
        poly: &MultivariatePolynomial<Zp64, PE>,
        term_bases: &[FiniteFieldElement<u64>],
        shifted_bases: &[FiniteFieldElement<u64>],
        term_powers: &[Vec<FiniteFieldElement<u64>>],
        shifted_powers: &[Vec<FiniteFieldElement<u64>>],
    ) -> (
        Vec<(PE, usize, usize)>,
        Vec<FiniteFieldElement<u64>>,
        Vec<FiniteFieldElement<u64>>,
    ) {
        debug_assert_eq!(term_bases.len(), poly.nvars() - 1);
        debug_assert_eq!(shifted_bases.len(), poly.nvars() - 1);
        debug_assert_eq!(term_powers.len(), term_bases.len());
        debug_assert_eq!(shifted_powers.len(), shifted_bases.len());
        let rows = poly.univariate_row_ranges(0);
        let mut term_evals = Vec::with_capacity(poly.nterms());
        let mut current_evals = Vec::with_capacity(poly.nterms());
        for (coefficient, exponents) in poly
            .coefficients
            .iter()
            .zip(poly.exponents.chunks(poly.nvars()))
        {
            let mut term_eval = p.one();
            let mut current_eval = *coefficient;
            for (variable, exponent) in exponents.iter().skip(1).enumerate() {
                let exponent = exponent.to_u32() as usize;
                if exponent > 0 {
                    let term_power = term_powers[variable]
                        .get(exponent)
                        .copied()
                        .unwrap_or_else(|| p.pow(&term_bases[variable], exponent as u64));
                    let shifted_power = shifted_powers[variable]
                        .get(exponent)
                        .copied()
                        .unwrap_or_else(|| p.pow(&shifted_bases[variable], exponent as u64));
                    p.mul_assign(&mut term_eval, &term_power);
                    p.mul_assign(&mut current_eval, &shifted_power);
                }
            }
            term_evals.push(term_eval);
            current_evals.push(current_eval);
        }
        (rows, term_evals, current_evals)
    }

    /// Evaluate the geometric image of the polynomial at the given beta points and return the result as a polynomial.
    fn eval_geometric_image<PE: PositiveExponent>(
        poly: &MultivariatePolynomial<Zp64, PE>,
        rows: &[(PE, usize, usize)],
        term_evals: &[FiniteFieldElement<u64>],
        current_evals: &mut [FiniteFieldElement<u64>],
    ) -> MultivariatePolynomial<Zp64, PE> {
        let mut image = poly.zero_with_capacity(rows.len());
        poly.evaluate_and_advance_weighted_terms(current_evals, term_evals, 0, rows, &mut image);
        image
    }

    fn evaluate_terms_bivariate<UField: FiniteFieldWorkspace, PE: PositiveExponent>(
        p: &FiniteField<UField>,
        poly: &MultivariatePolynomial<FiniteField<UField>, PE>,
        betas: &[FiniteFieldElement<UField>],
    ) -> (Vec<(PE, PE)>, Vec<(usize, FiniteFieldElement<UField>)>)
    where
        FiniteField<UField>: FiniteFieldCore<UField> + Set<Element = FiniteFieldElement<UField>>,
        FiniteFieldElement<UField>: Copy,
    {
        let mut unique_indices = vec![];
        let mut index_map = HashMap::default();
        for p in poly.exponents_iter() {
            let row = (p[0], p[1]);
            index_map.entry(row).or_insert_with(|| {
                unique_indices.push(row);
                0
            });
        }
        unique_indices.sort();
        for (index, e) in unique_indices.iter().enumerate() {
            index_map.insert(*e, index);
        }

        (
            unique_indices,
            poly.exponents
                .chunks(poly.nvars())
                .map(|ee| {
                    let mut eval = p.one();
                    for (e, beta) in ee.iter().skip(2).zip(betas) {
                        if *e > PE::zero() {
                            p.mul_assign(&mut eval, &p.pow(beta, e.to_u32() as u64));
                        }
                    }
                    (index_map[&(ee[0], ee[1])], eval)
                })
                .collect(),
        )
    }

    fn evaluate_geometric_image_bivariate<UField: FiniteFieldWorkspace, PE: PositiveExponent>(
        p: &FiniteField<UField>,
        poly: &MultivariatePolynomial<FiniteField<UField>, PE>,
        row_exponents: &[(PE, PE)],
        term_evals: &[(usize, FiniteFieldElement<UField>)],
        current_evals: &mut [FiniteFieldElement<UField>],
    ) -> MultivariatePolynomial<FiniteField<UField>, u32>
    where
        FiniteField<UField>: FiniteFieldCore<UField> + Set<Element = FiniteFieldElement<UField>>,
        FiniteFieldElement<UField>: Copy,
    {
        let mut coefficients = vec![p.zero(); row_exponents.len()];
        let mut exp = vec![0; poly.nvars() * row_exponents.len()];
        for (index, (exponent0, exponent1)) in row_exponents.iter().enumerate() {
            let exp_offset = index * poly.nvars();
            exp[exp_offset] = exponent0.to_u32();
            exp[exp_offset + 1] = exponent1.to_u32();
        }

        for ((index, term_eval), current_eval) in term_evals.iter().zip(current_evals) {
            p.add_assign(&mut coefficients[*index], &*current_eval);
            p.mul_assign(current_eval, term_eval);
        }

        // remove zeros
        let mut current_index = 0;
        for i in 0..coefficients.len() {
            if current_index != i {
                coefficients[current_index] = coefficients[i];
                exp.copy_within(
                    (i * poly.nvars())..(i + 1) * poly.nvars(),
                    current_index * poly.nvars(),
                );
            }

            if !p.is_zero(&coefficients[i]) {
                current_index += 1;
            }
        }
        coefficients.truncate(current_index);
        exp.truncate(current_index * poly.nvars());

        MultivariatePolynomial::from_parts(coefficients, exp, p.clone(), poly.variables().clone())
    }

    /// Recover the distinct nonzero roots of a Hu recurrence polynomial.
    fn hu_monagan_recurrence_roots<F: DenseRootPrimeField>(
        p: &F,
        coefficients: &[F::Element],
    ) -> Option<Vec<F::Element>>
    where
        F::Element: Copy + PartialEq,
    {
        DenseFiniteFieldRootContext::new(p).find_distinct_nonzero_roots(coefficients)
    }

    /// Recover roots with 32-bit arithmetic when a surrounding 64-bit field uses a small prime.
    fn hu_monagan_recurrence_roots_wide(
        p: &Zp64,
        coefficients: &[FiniteFieldElement<u64>],
    ) -> Option<Vec<FiniteFieldElement<u64>>> {
        if let Ok(prime) = u32::try_from(p.get_prime()) {
            let small_field = Zp::new(prime);
            let small_coefficients = coefficients
                .iter()
                .map(|coefficient| small_field.to_element(p.from_element(coefficient) as u32))
                .collect::<Vec<_>>();
            return Self::hu_monagan_recurrence_roots(&small_field, &small_coefficients).map(
                |roots| {
                    roots
                        .iter()
                        .map(|root| p.to_element(small_field.from_element(root) as u64))
                        .collect()
                },
            );
        }

        Self::hu_monagan_recurrence_roots(p, coefficients)
    }

    fn hu_monagan_sparse_interpolate<PE: PositiveExponent>(
        p: &Zp64,
        images: &[MultivariatePolynomial<Zp64, PE>],
        sample_points: &[FiniteFieldElement<u64>],
        alpha: &FiniteFieldElement<u64>,
        discrete_log_context: &Zp64DiscreteLogContext<'_>,
        kronecker: &HuMonaganKroneckerMap,
        d_0: PE,
    ) -> Option<MultivariatePolynomial<Zp64, PE>> {
        if images.len() < 4 || !images.len().is_multiple_of(2) {
            return None;
        }

        let l = images.len() / 2;
        let mut res = images[0].zero();
        let mut image_exp = vec![PE::zero(); images[0].nvars()];
        let mut result_exp = vec![PE::zero(); images[0].nvars()];
        for i in 0..=d_0.to_u32() {
            image_exp[0] = PE::from_u32(i);
            let row = images
                .iter()
                .map(|x| x.coefficient(&image_exp).unwrap_or(p.zero()))
                .collect::<Vec<_>>();

            if row.iter().all(|x| p.is_zero(x)) {
                continue;
            }

            let (recurrence, stable_count) = p.find_linear_recurrence_relation(&row);
            let t = recurrence.len();
            if t == 0 || t >= l || stable_count < 2 || p.is_zero(&recurrence[t - 1]) {
                debug!(
                    "Failed to find recurrence relation for row at x^{}: stable={}",
                    i, stable_count
                );
                return None;
            }

            // The recurrence roots are the distinct monomial evaluations alpha^e. The prime
            // and Kronecker range checks above guarantee that these are distinct, so the
            // polynomial is already square-free and completely split into linear factors.
            let mut bma_coefficients = recurrence
                .iter()
                .rev()
                .map(|coefficient| p.neg(coefficient))
                .collect::<Vec<_>>();
            bma_coefficients.push(p.one());
            let Some(roots) = Self::hu_monagan_recurrence_roots_wide(p, &bma_coefficients) else {
                debug!("Failed to recover BMA roots at x^{}", i);
                return None;
            };

            let mut monomials = Vec::with_capacity(t);
            for m in roots {
                let ee = discrete_log_context.discrete_log(&m);
                if ee >= kronecker.range() {
                    debug!("Factor too large: {}", ee);
                    return None;
                }

                monomials.push(ee);
            }
            monomials.sort_unstable();

            let sample_generators = monomials
                .iter()
                .map(|e| p.pow(alpha, *e))
                .collect::<Vec<_>>();
            let mut sol =
                images[0].solve_shifted_transposed_vandermonde(&sample_generators, &row[..t]);
            for ((coeff, sample_generator), e) in
                sol.iter_mut().zip(&sample_generators).zip(&monomials)
            {
                p.mul_assign(coeff, sample_generator);
                let initial_power = p.pow(&sample_points[0], *e);
                p.div_assign(coeff, &initial_power);
            }

            for (sample_point, expected) in sample_points.iter().zip(&row).skip(t) {
                // Evaluate the encoded exponent directly so values above the signed exponent
                // range are not truncated by a polynomial substitution.
                let mut evaluated = p.zero();
                for (coefficient, exponent) in sol.iter().zip(&monomials) {
                    p.add_assign(
                        &mut evaluated,
                        &p.mul(coefficient, &p.pow(sample_point, *exponent)),
                    );
                }
                if evaluated != *expected {
                    debug!("Sparse interpolation row at x^{} failed sample check", i);
                    return None;
                }
            }

            let mut row_poly = res.zero();
            for (coeff, e) in sol.into_iter().zip(&monomials) {
                result_exp[0] = PE::from_u32(i);
                kronecker.decode(*e, &mut result_exp)?;
                row_poly.append_monomial(coeff, &result_exp);
            }

            res = res + row_poly;
        }

        Some(res)
    }

    fn hu_monagan_sparse_interpolate_bivariate<UField: HuMonaganWorkspace, PE: PositiveExponent>(
        p: &FiniteField<UField>,
        images: &[MultivariatePolynomial<FiniteField<UField>, u32>],
        sample_points: &[FiniteFieldElement<UField>],
        alpha: &FiniteFieldElement<UField>,
        discrete_log_context: &UField::DiscreteLogContext<'_>,
        kronecker: &HuMonaganKroneckerMap,
        d_0_1: (u32, u32),
    ) -> Option<MultivariatePolynomial<FiniteField<UField>, PE>>
    where
        FiniteField<UField>: FiniteFieldCore<UField>
            + DenseRootPrimeField<Element = FiniteFieldElement<UField>>
            + Set<Element = FiniteFieldElement<UField>>,
        FiniteFieldElement<UField>: Copy + PartialEq,
    {
        if images.len() < HU_MONAGAN_BIVARIATE_INITIAL_SAMPLES || !images.len().is_multiple_of(2) {
            return None;
        }

        let l = images.len() / 2;
        let mut rows = HashSet::default();
        for image in images {
            for m in image {
                if m.exponents[0] > d_0_1.0 || m.exponents[1] > d_0_1.1 {
                    return None;
                }

                rows.insert((m.exponents[0], m.exponents[1]));
            }
        }

        let mut rows = rows.into_iter().collect::<Vec<_>>();
        rows.sort_unstable();

        let mut res = MultivariatePolynomial::<FiniteField<UField>, PE>::new(
            p,
            None,
            images[0].variables().clone(),
        );
        let mut image_exp = vec![0; images[0].nvars()];
        let mut result_exp = vec![PE::zero(); images[0].nvars()];
        for (e0, e1) in rows {
            image_exp[0] = e0;
            image_exp[1] = e1;
            let row = images
                .iter()
                .map(|x| x.coefficient(&image_exp).unwrap_or(p.zero()))
                .collect::<Vec<_>>();

            let (recurrence, stable_count) = p.find_linear_recurrence_relation(&row);
            let t = recurrence.len();
            if t == 0 || t >= l || stable_count < 2 || p.is_zero(&recurrence[t - 1]) {
                debug!(
                    "Failed to find recurrence relation for bivariate row x^{} y^{}: stable={}",
                    e0, e1, stable_count
                );
                return None;
            }

            let mut bma_coefficients = recurrence
                .iter()
                .rev()
                .map(|coefficient| p.neg(coefficient))
                .collect::<Vec<_>>();
            bma_coefficients.push(p.one());
            let Some(roots) = Self::hu_monagan_recurrence_roots(p, &bma_coefficients) else {
                debug!(
                    "Failed to recover BMA roots at bivariate row x^{} y^{}",
                    e0, e1
                );
                return None;
            };

            let mut monomials = Vec::with_capacity(t);
            for m in roots {
                let ee = discrete_log_context.discrete_log(&m);
                if ee >= kronecker.range() {
                    debug!("Factor too large: {}", ee);
                    return None;
                }

                monomials.push(ee);
            }
            monomials.sort_unstable();

            let sample_generators = monomials
                .iter()
                .map(|e| p.pow(alpha, *e))
                .collect::<Vec<_>>();
            let mut sol =
                images[0].solve_shifted_transposed_vandermonde(&sample_generators, &row[..t]);
            for ((coeff, sample_generator), e) in
                sol.iter_mut().zip(&sample_generators).zip(&monomials)
            {
                p.mul_assign(coeff, sample_generator);
                let initial_power = p.pow(&sample_points[0], *e);
                p.div_assign(coeff, &initial_power);
            }

            for (sample_point, expected) in sample_points.iter().zip(&row).skip(t) {
                // Evaluate the encoded exponent directly so values above the signed exponent
                // range are not truncated by a polynomial substitution.
                let mut evaluated = p.zero();
                for (coefficient, exponent) in sol.iter().zip(&monomials) {
                    p.add_assign(
                        &mut evaluated,
                        &p.mul(coefficient, &p.pow(sample_point, *exponent)),
                    );
                }
                if evaluated != *expected {
                    debug!(
                        "Sparse interpolation bivariate row x^{} y^{} failed sample check",
                        e0, e1
                    );
                    return None;
                }
            }

            let mut row_poly = res.zero();
            for (coeff, e) in sol.into_iter().zip(&monomials) {
                result_exp[0] = PE::from_u32(e0);
                result_exp[1] = PE::from_u32(e1);
                kronecker.decode(*e, &mut result_exp)?;
                row_poly.append_monomial(coeff, &result_exp);
            }

            res = res + row_poly;
        }

        Some(res)
    }

    /// Compute the gcd using the Hu-Monagan algorithm that interpolates the gcd and a cofactor at
    /// the same time. Dense supports are handed to the known-shape Zippel kernel, since recovering
    /// thousands of Hu recurrence roots is substantially more expensive than reusing their shape.
    ///
    /// The polynomials must be primitive in the main variable.
    ///
    /// References:
    /// - "Speeding up polynomial GCD, a crucial operation in Maple" by Michael Monagan
    /// - "A fast parallel sparse polynomial GCD algorithm" by Jiaxiong Hu and Michael Monagan
    #[instrument(level = "debug", skip_all)]
    pub fn gcd_hu_monagan(&self, b: &Self, bounds: &[E]) -> Option<Self> {
        self.gcd_hu_monagan_with_anchor(b, bounds, HuMonaganAnchor::from_inputs(self, b))
    }

    /// Runs Hu-Monagan while interpolating the cofactor of the selected input.
    fn gcd_hu_monagan_with_anchor(
        &self,
        b: &Self,
        bounds: &[E],
        anchor: HuMonaganAnchor,
    ) -> Option<Self> {
        self.gcd_hu_monagan_with_plan(b, bounds, anchor, false)
    }

    /// Runs a main-variable plan whose coefficient-row reduction was checked after content removal.
    fn gcd_hu_monagan_with_preapproved_plan(
        &self,
        b: &Self,
        bounds: &[E],
        anchor: HuMonaganAnchor,
    ) -> Option<Self> {
        self.gcd_hu_monagan_with_plan(b, bounds, anchor, true)
    }

    /// Executes Hu-Monagan with an explicit anchor and an optional preapproved sparse-row plan.
    fn gcd_hu_monagan_with_plan(
        &self,
        b: &Self,
        bounds: &[E],
        anchor: HuMonaganAnchor,
        plan_is_preapproved: bool,
    ) -> Option<Self> {
        debug!(
            "Hu-Monagan gcd of {} and {} with bounds {:?}",
            self, b, bounds
        );
        assert!(bounds[0] > E::zero());
        assert!(self.nvars() > 1);

        let vars = (0..self.nvars())
            .filter(|&variable| bounds[variable] > E::zero())
            .collect::<SmallVec<[_; INLINED_EXPONENTS]>>();
        if !plan_is_preapproved
            && !should_use_hu_monagan_with_anchor(self, b, &vars, bounds, anchor)
        {
            let mut bounds = bounds.to_vec();
            let mut tight_bounds: SmallVec<[E; INLINED_EXPONENTS]> =
                bounds.iter().copied().collect();

            return Some(MultivariatePolynomial::gcd_zippel_auto(
                self,
                b,
                &vars,
                &mut bounds,
                &mut tight_bounds,
                None,
            ));
        }

        #[derive(Debug, PartialEq, Eq, Copy, Clone)]
        enum ImageKind {
            GcdMultiple,
            CofactorMultiple,
        }

        let (a, b) = anchor.order_inputs(self, b);
        let h_zero = MultivariatePolynomial::<_, E>::new(&IntegerRing, None, a.variables().clone());

        let largest_coeff = a
            .coefficients
            .iter()
            .chain(&b.coefficients)
            .max_by(|a, b| a.abs_cmp(b))
            .unwrap()
            .abs()
            * 2i64;

        let mut r: Vec<_> = (0..a.nvars())
            .map(|i| a.degree(i).max(b.degree(i)).max(bounds[i]).to_u32())
            .collect();

        let delta = 1u32;
        let mut d_0 = bounds[0];
        let mut smooth_prime_index = 0;
        let mut rng = rand::rng();

        'kronecker_prime: loop {
            for rr in &mut r {
                *rr += 1;
            }

            let Some(kronecker) = HuMonaganKroneckerMap::new(&r, 1) else {
                debug!("Hu-Monagan Kronecker range does not fit in u64; using Zippel");
                return None;
            };

            let mut h = h_zero.clone();
            let mut m = Integer::one();
            let mut image_kind = None;

            'new_image: loop {
                let prime_bound =
                    hu_monagan_prime_lower_bound(kronecker.range(), delta, &largest_coeff);

                let (p, totient_primes, alpha, a_p, b_p) = 'new_prime: loop {
                    let Some((p, alpha, fs)) = SMOOTH_PRIMES.get(smooth_prime_index) else {
                        warn!(
                            "Ran out of smooth primes for Hu-Monagan2 GCD.\ngcd({},{})",
                            self, b
                        );
                        return None;
                    };

                    smooth_prime_index += 1;

                    if *p < prime_bound {
                        continue;
                    }

                    let field = Zp64::new(*p);
                    let a_p = a.map_coeff(|c| c.to_finite_field(&field), field.clone());
                    let b_p = b.map_coeff(|c| c.to_finite_field(&field), field.clone());

                    if a_p.degree(0) < a.degree(0) || b_p.degree(0) < b.degree(0) {
                        debug!("Bad prime {}", p);
                        continue 'new_prime;
                    }

                    let mut totient_primes = vec![];
                    for (f, prime) in fs.iter().zip(&SMOOTH_PRIME_BASE) {
                        if *f > 0 {
                            totient_primes.push((*prime, *f as u32));
                        }
                    }

                    let alpha = field.to_element(*alpha as u64);
                    break (field, totient_primes, alpha, a_p, b_p);
                };
                let discrete_log_context =
                    Zp64DiscreteLogContext::new(&p, &alpha, p.get_prime() - 1, &totient_primes);

                let mut betas = Vec::with_capacity(a.nvars() - 1);
                betas.push(alpha);
                for power in kronecker.powers().iter().take(a.nvars().saturating_sub(2)) {
                    betas.push(p.pow(&alpha, *power));
                }

                let shift = p.from_element(&p.sample_small_integer(&mut rng, 0..=i64::MAX - 1));
                let shifted_betas = betas
                    .iter()
                    .map(|beta| p.pow(beta, shift))
                    .collect::<Vec<_>>();
                let mut term_powers = Vec::with_capacity(betas.len());
                let mut shifted_powers = Vec::with_capacity(betas.len());
                for ((beta, shifted_beta), radix) in betas.iter().zip(&shifted_betas).zip(&r[1..]) {
                    let mut term_power = p.one();
                    let mut shifted_power = p.one();
                    let cache_len = (*radix as usize).min(POW_CACHE_SIZE);
                    let mut variable_term_powers = Vec::with_capacity(cache_len);
                    let mut variable_shifted_powers = Vec::with_capacity(cache_len);
                    for _ in 0..cache_len {
                        variable_term_powers.push(term_power);
                        variable_shifted_powers.push(shifted_power);
                        p.mul_assign(&mut term_power, beta);
                        p.mul_assign(&mut shifted_power, shifted_beta);
                    }
                    term_powers.push(variable_term_powers);
                    shifted_powers.push(variable_shifted_powers);
                }

                let (a_rows, a_term_evals, mut a_current_evals) = Self::evaluate_terms(
                    &p,
                    &a_p,
                    &betas,
                    &shifted_betas,
                    &term_powers,
                    &shifted_powers,
                );
                let (b_rows, b_term_evals, mut b_current_evals) = Self::evaluate_terms(
                    &p,
                    &b_p,
                    &betas,
                    &shifted_betas,
                    &term_powers,
                    &shifted_powers,
                );

                let mut gcd_images = Vec::new();
                let mut cofactor_images = Vec::new();
                let mut sample_points = Vec::new();
                let mut next_num_samples = 4usize;
                let mut sample_point = p.pow(&alpha, shift);

                let selected_image = 'new_sample: loop {
                    for _ in 0..2 {
                        let current_sample_point = sample_point;
                        p.mul_assign(&mut sample_point, &alpha);

                        let a_j = Self::eval_geometric_image(
                            &a_p,
                            &a_rows,
                            &a_term_evals,
                            &mut a_current_evals,
                        );
                        let b_j = Self::eval_geometric_image(
                            &b_p,
                            &b_rows,
                            &b_term_evals,
                            &mut b_current_evals,
                        );

                        if a_j.degree(0) < a_p.degree(0) || b_j.degree(0) < b_p.degree(0) {
                            debug!("Bad Kronecker image, trying new prime");
                            continue 'new_image;
                        }

                        let g_j = a_j.univariate_gcd(&b_j);
                        let g_degree = g_j.degree(0);
                        if g_degree < d_0 {
                            debug!("Unlucky degree bound: {} vs {}", g_degree, d_0);
                            d_0 = g_degree;
                            continue 'kronecker_prime;
                        }
                        if g_degree > d_0 {
                            debug!("Unlucky evaluation point, trying new prime");
                            continue 'new_image;
                        }

                        let lc_a_j = a_j.univariate_lcoeff(0);
                        let Some(a_cofactor_j) = a_j.try_div(&g_j) else {
                            debug!("Univariate image division failed for a, trying new prime");
                            continue 'new_image;
                        };

                        gcd_images.push(g_j * &lc_a_j);
                        cofactor_images.push(a_cofactor_j);

                        sample_points.push(current_sample_point);
                    }

                    if gcd_images.len() < next_num_samples {
                        continue 'new_sample;
                    }

                    // Doubling is useful while the recurrence is small, but it can oversample
                    // substantially after a failed 64-point reconstruction. Continue in
                    // quarter-size increments so moderately sparse images do not pay for the
                    // next full power of two.
                    next_num_samples += if next_num_samples < 64 {
                        next_num_samples
                    } else {
                        next_num_samples / 4
                    };

                    if image_kind.is_none() || image_kind == Some(ImageKind::GcdMultiple) {
                        let gcd_image = Self::hu_monagan_sparse_interpolate(
                            &p,
                            &gcd_images,
                            &sample_points,
                            &alpha,
                            &discrete_log_context,
                            &kronecker,
                            d_0,
                        );

                        if let Some(gcd_image) = gcd_image {
                            image_kind = Some(ImageKind::GcdMultiple);
                            break 'new_sample gcd_image;
                        }
                    }

                    if image_kind.is_none() || image_kind == Some(ImageKind::CofactorMultiple) {
                        let cofactor_image = Self::hu_monagan_sparse_interpolate(
                            &p,
                            &cofactor_images,
                            &sample_points,
                            &alpha,
                            &discrete_log_context,
                            &kronecker,
                            a_p.degree(0) - d_0,
                        );

                        if let Some(cofactor_image) = cofactor_image {
                            image_kind = Some(ImageKind::CofactorMultiple);
                            break 'new_sample cofactor_image;
                        }
                    }
                };

                let old_h = h.clone();

                if m == 1 {
                    h = selected_image.map_coeff(|c| p.to_symmetric_integer(c), Z);
                    m = p.get_prime().into();
                } else {
                    let crt = IntegerPolynomialCrtContext::new(&m, &p)
                        .expect("Hu-Monagan prime repeated during CRT reconstruction");
                    crt.merge_assign(&mut h, &selected_image);
                    m *= p.get_prime();
                }

                if h != old_h && !old_h.is_zero() {
                    continue 'new_image;
                }

                let hm = h.clone();
                let content = hm.univariate_content(0);
                let primitive = hm / &content;

                let gcd_candidate = match image_kind.unwrap() {
                    ImageKind::GcdMultiple => PolynomialGCD::normalize(primitive),
                    ImageKind::CofactorMultiple => {
                        if let Some(q) = a.try_div(&primitive) {
                            PolynomialGCD::normalize(q)
                        } else {
                            debug!("Cofactor image does not divide");

                            if old_h.is_zero() {
                                continue 'new_image;
                            } else {
                                continue 'kronecker_prime;
                            }
                        }
                    }
                };

                if a.try_div(&gcd_candidate).is_some() && b.try_div(&gcd_candidate).is_some() {
                    debug!("Found GCD: {}", gcd_candidate);
                    return Some(PolynomialGCD::normalize(gcd_candidate));
                }

                debug!("Non-division of {}, trying new image", gcd_candidate);

                if !old_h.is_zero() {
                    continue 'kronecker_prime;
                }
            }
        }
    }

    /// Computes a sampled bivariate GCD using supplied characteristic-zero degree bounds.
    ///
    /// Hu produces many polynomials in only the first two variables. The finite-field shape
    /// routine avoids repeating the public GCD entry point's variable scans, bound sampling, and
    /// coordinate planning for every sample while retaining its unlucky-image checks.
    fn hu_monagan_bivariate_image_gcd<UField: HuMonaganWorkspace>(
        left: &MultivariatePolynomial<FiniteField<UField>, u32>,
        right: &MultivariatePolynomial<FiniteField<UField>, u32>,
        degree_bound: (u32, u32),
    ) -> Option<MultivariatePolynomial<FiniteField<UField>, u32>>
    where
        FiniteField<UField>: FiniteFieldCore<UField> + Set<Element = FiniteFieldElement<UField>>,
        FiniteFieldElement<UField>: Copy + PartialEq,
    {
        let left_content = left.univariate_content(0);
        let right_content = right.univariate_content(0);
        let content_gcd = left_content.univariate_gcd(&right_content);
        let left_primitive = if left_content.is_one() {
            Cow::Borrowed(left)
        } else {
            Cow::Owned(left / &left_content)
        };
        let right_primitive = if right_content.is_one() {
            Cow::Borrowed(right)
        } else {
            Cow::Owned(right / &right_content)
        };

        let primitive_second_degree_bound = degree_bound.1.checked_sub(content_gcd.degree(1))?;
        let mut bounds: SmallVec<[u32; INLINED_EXPONENTS]> = smallvec![0u32; left.nvars()];
        bounds[0] = degree_bound.0;
        bounds[1] = primitive_second_degree_bound;
        let mut tight_bounds = bounds.clone();
        let primitive_gcd = MultivariatePolynomial::gcd_shape_modular(
            &left_primitive,
            &right_primitive,
            &[0, 1],
            &mut bounds,
            &mut tight_bounds,
        )?;
        Some((primitive_gcd * &content_gcd).make_monic())
    }

    /// Computes and merges one bivariate Hu-Monagan image over a fixed-width prime field.
    fn hu_monagan_bivariate_prime_image<UField: HuMonaganWorkspace>(
        a: &Self,
        b: &Self,
        p: FiniteField<UField>,
        alpha: FiniteFieldElement<UField>,
        totient_primes: &[(u64, u32)],
        kronecker: &HuMonaganKroneckerMap,
        start_exp: usize,
        d_0_1: &mut (u32, u32),
        sample_limit: Option<usize>,
        rng: &mut impl rand::RngCore,
        image_kind: &mut Option<HuMonaganBivariateImageKind>,
        h: &mut Self,
        m: &mut Integer,
    ) -> HuMonaganBivariatePrimeResult<Self>
    where
        FiniteField<UField>: FiniteFieldCore<UField>
            + DenseRootPrimeField<Element = FiniteFieldElement<UField>>
            + Set<Element = FiniteFieldElement<UField>>,
        FiniteFieldElement<UField>: Copy + PartialEq,
        Integer: ToFiniteField<UField>,
    {
        let a_p = a.map_coeff(|c| c.to_finite_field(&p), p.clone());
        let b_p = b.map_coeff(|c| c.to_finite_field(&p), p.clone());

        let a_degrees = (a.degree(0), a.degree(1));
        let b_degrees = (b.degree(0), b.degree(1));
        if a_p.is_zero()
            || b_p.is_zero()
            || a_p.degree(0) < a_degrees.0
            || a_p.degree(1) < a_degrees.1
            || b_p.degree(0) < b_degrees.0
            || b_p.degree(1) < b_degrees.1
        {
            debug!("Bad prime {}", p.get_prime());
            return HuMonaganBivariatePrimeResult::RetryWithNewImage;
        }
        let a_p_degrees = (a_p.degree(0).to_u32(), a_p.degree(1).to_u32());
        let b_p_degrees = (b_p.degree(0).to_u32(), b_p.degree(1).to_u32());

        let discrete_log_context = UField::discrete_log_context(
            &p,
            &alpha,
            p.get_prime().to_u64().expect("word prime fits in u64") - 1,
            totient_primes,
        );

        let mut betas = Vec::with_capacity(a.nvars() - start_exp);
        betas.push(alpha);
        for power in kronecker
            .powers()
            .iter()
            .take(a.nvars().saturating_sub(start_exp + 1))
        {
            betas.push(p.pow(&alpha, *power));
        }

        let (a_row_exponents, a_term_evals) = Self::evaluate_terms_bivariate(&p, &a_p, &betas);
        let (b_row_exponents, b_term_evals) = Self::evaluate_terms_bivariate(&p, &b_p, &betas);

        let shift = p
            .from_element(&p.sample_small_integer(rng, 0..=i64::MAX - 1))
            .to_u64()
            .expect("word field representative fits in u64");
        let mut a_current_evals = a_term_evals
            .iter()
            .zip(&a_p.coefficients)
            .map(|((_, x), coefficient)| p.mul(coefficient, &p.pow(x, shift)))
            .collect::<Vec<_>>();
        let mut b_current_evals = b_term_evals
            .iter()
            .zip(&b_p.coefficients)
            .map(|((_, x), coefficient)| p.mul(coefficient, &p.pow(x, shift)))
            .collect::<Vec<_>>();

        let mut gcd_images = Vec::new();
        let mut cofactor_images = Vec::new();
        let mut sample_points = Vec::new();
        let mut next_num_samples = HU_MONAGAN_BIVARIATE_INITIAL_SAMPLES;

        let selected_image = 'new_sample: loop {
            for _ in 0..2 {
                let sample_point = p.pow(&alpha, shift + gcd_images.len() as u64);

                let a_j = Self::evaluate_geometric_image_bivariate(
                    &p,
                    &a_p,
                    &a_row_exponents,
                    &a_term_evals,
                    &mut a_current_evals,
                );
                let b_j = Self::evaluate_geometric_image_bivariate(
                    &p,
                    &b_p,
                    &b_row_exponents,
                    &b_term_evals,
                    &mut b_current_evals,
                );

                if a_j.is_zero()
                    || b_j.is_zero()
                    || a_j.degree(0) < a_p_degrees.0
                    || a_j.degree(1) < a_p_degrees.1
                    || b_j.degree(0) < b_p_degrees.0
                    || b_j.degree(1) < b_p_degrees.1
                {
                    debug!("Bad bivariate Kronecker image, trying new prime");
                    return HuMonaganBivariatePrimeResult::RetryWithNewImage;
                }

                let Some(g_j) = Self::hu_monagan_bivariate_image_gcd(&a_j, &b_j, *d_0_1) else {
                    debug!("Failed to compute a bounded bivariate GCD image");
                    return HuMonaganBivariatePrimeResult::RetryWithNewImage;
                };
                let g_degree = (g_j.degree(0), g_j.degree(1));
                if g_degree.0 < d_0_1.0 || g_degree.1 < d_0_1.1 {
                    debug!(
                        "Unlucky bivariate degree bound: {:?} vs {:?}",
                        g_degree, d_0_1
                    );
                    *d_0_1 = (g_degree.0.min(d_0_1.0), g_degree.1.min(d_0_1.1));
                    return HuMonaganBivariatePrimeResult::RetryWithNewKroneckerMap;
                }
                if g_degree.0 > d_0_1.0 || g_degree.1 > d_0_1.1 {
                    debug!("Unlucky bivariate evaluation point, trying new prime");
                    return HuMonaganBivariatePrimeResult::RetryWithNewImage;
                }

                let lc_a_j = a_j.bivariate_lcoeff();
                let Some(a_cofactor_j) = a_j.try_div(&g_j) else {
                    debug!("Bivariate image division failed for a, trying new prime");
                    return HuMonaganBivariatePrimeResult::RetryWithNewImage;
                };

                gcd_images.push(g_j * &lc_a_j);
                cofactor_images.push(a_cofactor_j);
                sample_points.push(sample_point);
            }

            if gcd_images.len() < next_num_samples {
                continue 'new_sample;
            }

            if image_kind.is_none()
                || *image_kind == Some(HuMonaganBivariateImageKind::CofactorMultiple)
            {
                let a_deg = (a_p.degree(0), a_p.degree(1));
                let cofactor_image = Self::hu_monagan_sparse_interpolate_bivariate(
                    &p,
                    &cofactor_images,
                    &sample_points,
                    &alpha,
                    &discrete_log_context,
                    kronecker,
                    (
                        a_deg.0.to_u32().saturating_sub(d_0_1.0),
                        a_deg.1.to_u32().saturating_sub(d_0_1.1),
                    ),
                );

                if let Some(cofactor_image) = cofactor_image {
                    *image_kind = Some(HuMonaganBivariateImageKind::CofactorMultiple);
                    break 'new_sample cofactor_image;
                }
            }

            if image_kind.is_none() || *image_kind == Some(HuMonaganBivariateImageKind::GcdMultiple)
            {
                let gcd_image = Self::hu_monagan_sparse_interpolate_bivariate(
                    &p,
                    &gcd_images,
                    &sample_points,
                    &alpha,
                    &discrete_log_context,
                    kronecker,
                    *d_0_1,
                );

                if let Some(gcd_image) = gcd_image {
                    *image_kind = Some(HuMonaganBivariateImageKind::GcdMultiple);
                    break 'new_sample gcd_image;
                }
            }

            if sample_limit.is_some_and(|limit| gcd_images.len() >= limit) {
                debug!("Bivariate sparse interpolation exceeded the automatic sample budget");
                return HuMonaganBivariatePrimeResult::RetryWithNewImage;
            }
            let Some(doubled_samples) = next_num_samples.checked_mul(2) else {
                return HuMonaganBivariatePrimeResult::RetryWithNewImage;
            };
            next_num_samples =
                sample_limit.map_or(doubled_samples, |limit| doubled_samples.min(limit));
        };

        let samples_used = gcd_images.len();

        let previous_reconstruction = h.clone();
        if *m == 1 {
            *h = selected_image.map_coeff(|c| p.to_symmetric_integer(c), Z);
            *m = p.get_prime().to_integer();
        } else {
            let crt = IntegerPolynomialCrtContext::new(m, &p)
                .expect("Hu-Monagan prime repeated during CRT reconstruction");
            crt.merge_assign(h, &selected_image);
            *m *= p.get_prime().to_integer();
        }

        HuMonaganBivariatePrimeResult::Accepted {
            previous_reconstruction,
            samples_used,
        }
    }

    /// Computes a GCD with bivariate Hu-Monagan interpolation.
    ///
    /// Every sampled image retains the first two variables and evaluates the remaining variables
    /// on a geometric sequence. The method reconstructs whichever of the GCD and an input
    /// cofactor has the smaller sampled support, then certifies the result by exact division.
    ///
    /// Both operands must be nonzero, use the same variable layout, and contain more than two
    /// variables. `bounds` must contain one characteristic-zero GCD-degree bound per variable,
    /// with positive bounds for the first two variables. The method returns `None` when an image
    /// is unlucky or sparse reconstruction cannot be certified.
    pub fn gcd_hu_monagan_bivariate(&self, b: &Self, bounds: &[E]) -> Option<Self> {
        self.gcd_hu_monagan_bivariate_with_budget(b, bounds, None)
    }

    /// Runs bivariate Hu-Monagan with optional limits for an automatically selected plan.
    #[instrument(level = "debug", skip_all)]
    fn gcd_hu_monagan_bivariate_with_budget(
        &self,
        b: &Self,
        bounds: &[E],
        automatic_budget: Option<HuMonaganBivariateAutomaticBudget>,
    ) -> Option<Self> {
        debug!(
            "Bivariate Hu-Monagan2 gcd of {} and {} with bounds {:?}",
            self, b, bounds
        );
        assert!(!self.is_zero() && !b.is_zero());
        assert_eq!(self.variables(), b.variables());
        assert_eq!(bounds.len(), self.nvars());
        assert!(bounds[0] > E::zero());
        assert!(bounds[1] > E::zero());
        assert!(self.nvars() > 2);

        let a_content = self.bivariate_content(0, 1);
        let b_content = b.bivariate_content(0, 1);
        if !a_content.is_one() || !b_content.is_one() {
            if let Some(g) = (self / &a_content).gcd_hu_monagan_bivariate_with_budget(
                &(b / &b_content),
                bounds,
                automatic_budget,
            ) {
                let content = a_content.gcd(&b_content);
                return Some(content * &g);
            } else {
                return None;
            }
        }

        let (a, b) = if self.nterms() <= b.nterms() {
            (self, b)
        } else {
            (b, self)
        };
        let h_zero = MultivariatePolynomial::<_, E>::new(&IntegerRing, None, a.variables().clone());

        let largest_coeff = a
            .coefficients
            .iter()
            .chain(&b.coefficients)
            .max_by(|a, b| a.abs_cmp(b))
            .unwrap()
            .abs()
            * 2i64;

        let start_exp = 2;
        let mut r: Vec<_> = (0..a.nvars())
            .map(|i| a.degree(i).max(b.degree(i)).max(bounds[i]).to_u32())
            .collect();

        let delta = 1u32;
        let mut d_0_1 = (bounds[0].to_u32(), bounds[1].to_u32());
        let mut smooth_prime_index = 0;
        let mut rng = rand::rng();
        let mut remaining_prime_attempts =
            automatic_budget.map(|budget| budget.prime_attempt_limit);

        'kronecker_prime: loop {
            for rr in &mut r {
                *rr += 1;
            }

            let Some(kronecker) = HuMonaganKroneckerMap::new(&r, start_exp) else {
                debug!("Bivariate Hu-Monagan Kronecker range does not fit in u64; using Zippel");
                return None;
            };

            let mut h = h_zero.clone();
            let mut m = Integer::one();
            let mut image_kind = None;
            let mut learned_sample_limit = None;

            'new_image: loop {
                let prime_bound =
                    hu_monagan_prime_lower_bound(kronecker.range(), delta, &largest_coeff);

                let (prime, alpha, factors) = loop {
                    let Some((p, alpha, fs)) = SMOOTH_PRIMES.get(smooth_prime_index) else {
                        warn!(
                            "Ran out of smooth primes for bivariate Hu-Monagan2 GCD.\ngcd({},{})",
                            self, b
                        );
                        return None;
                    };

                    smooth_prime_index += 1;

                    if *p < prime_bound {
                        continue;
                    }

                    break (*p, *alpha, *fs);
                };
                let totient_primes = factors
                    .iter()
                    .zip(&SMOOTH_PRIME_BASE)
                    .filter_map(|(exponent, factor)| {
                        (*exponent > 0).then_some((*factor, *exponent as u32))
                    })
                    .collect::<Vec<_>>();

                if let Some(remaining) = &mut remaining_prime_attempts {
                    if *remaining == 0 {
                        debug!("Bivariate Hu-Monagan exhausted its automatic prime-image budget");
                        return None;
                    }
                    *remaining -= 1;
                }

                #[cfg(not(feature = "binary_size"))]
                let prime_result = if let Ok(prime) = u32::try_from(prime) {
                    let field = Zp::new(prime);
                    let alpha = field.to_element(u32::from(alpha));
                    Self::hu_monagan_bivariate_prime_image(
                        a,
                        b,
                        field,
                        alpha,
                        &totient_primes,
                        &kronecker,
                        start_exp,
                        &mut d_0_1,
                        learned_sample_limit.or(automatic_budget.map(|budget| budget.sample_limit)),
                        &mut rng,
                        &mut image_kind,
                        &mut h,
                        &mut m,
                    )
                } else {
                    let field = Zp64::new(prime);
                    let alpha = field.to_element(u64::from(alpha));
                    Self::hu_monagan_bivariate_prime_image(
                        a,
                        b,
                        field,
                        alpha,
                        &totient_primes,
                        &kronecker,
                        start_exp,
                        &mut d_0_1,
                        learned_sample_limit.or(automatic_budget.map(|budget| budget.sample_limit)),
                        &mut rng,
                        &mut image_kind,
                        &mut h,
                        &mut m,
                    )
                };

                #[cfg(feature = "binary_size")]
                let prime_result = {
                    let field = Zp64::new(prime);
                    let alpha = field.to_element(u64::from(alpha));
                    Self::hu_monagan_bivariate_prime_image(
                        a,
                        b,
                        field,
                        alpha,
                        &totient_primes,
                        &kronecker,
                        start_exp,
                        &mut d_0_1,
                        learned_sample_limit.or(automatic_budget.map(|budget| budget.sample_limit)),
                        &mut rng,
                        &mut image_kind,
                        &mut h,
                        &mut m,
                    )
                };

                let old_h = match prime_result {
                    HuMonaganBivariatePrimeResult::Accepted {
                        previous_reconstruction,
                        samples_used,
                    } => {
                        if automatic_budget.is_some() && learned_sample_limit.is_none() {
                            learned_sample_limit = Some(samples_used);
                        }
                        previous_reconstruction
                    }
                    HuMonaganBivariatePrimeResult::RetryWithNewImage => continue 'new_image,
                    HuMonaganBivariatePrimeResult::RetryWithNewKroneckerMap => {
                        continue 'kronecker_prime;
                    }
                };

                if h != old_h && !old_h.is_zero() {
                    continue 'new_image;
                }

                let image_poly = h.clone();
                let content = image_poly.bivariate_content(0, 1);
                let primitive = image_poly / &content;

                let (gcd_candidate, a_already_certified) = match image_kind.unwrap() {
                    HuMonaganBivariateImageKind::GcdMultiple => {
                        (PolynomialGCD::normalize(primitive), false)
                    }
                    HuMonaganBivariateImageKind::CofactorMultiple => {
                        let cofactor_candidate = PolynomialGCD::normalize(primitive);
                        if let Some(q) = a.try_div(&cofactor_candidate) {
                            (PolynomialGCD::normalize(q), true)
                        } else if old_h.is_zero() {
                            debug!("Cofactor image does not divide a yet");
                            continue 'new_image;
                        } else {
                            debug!("Stable cofactor image does not divide a");
                            if automatic_budget.is_some() {
                                return None;
                            }
                            continue 'kronecker_prime;
                        }
                    }
                };

                if (a_already_certified || a.try_div(&gcd_candidate).is_some())
                    && b.try_div(&gcd_candidate).is_some()
                {
                    debug!("Found bivariate GCD: {}", gcd_candidate);
                    return Some(PolynomialGCD::normalize(gcd_candidate));
                }

                debug!("Non-division of {}, trying new image", gcd_candidate);

                if !old_h.is_zero() {
                    if automatic_budget.is_some() {
                        return None;
                    }
                    continue 'kronecker_prime;
                }
            }
        }
    }
}

/// Polynomial GCD functions for a certain coefficient type `Self`.
pub trait PolynomialGCD<E: PositiveExponent>: Ring {
    /// Return the normalized polynomial GCD of the inputs' scalar contents.
    /// This supplies the result when degree bounds rule out nonconstant factors.
    fn gcd_of_contents(
        a: &MultivariatePolynomial<Self, E>,
        b: &MultivariatePolynomial<Self, E>,
    ) -> MultivariatePolynomial<Self, E>
    where
        Self: EuclideanDomain,
    {
        Self::normalize(a.constant(a.ring().gcd(&a.content(), &b.content())))
    }

    /// Divide by a known polynomial GCD, computing its exact cofactor.
    /// Domains can specialize the exact division.
    fn divide_by_gcd(
        dividend: &MultivariatePolynomial<Self, E>,
        divisor: &MultivariatePolynomial<Self, E>,
    ) -> MultivariatePolynomial<Self, E>
    where
        Self: EuclideanDomain,
    {
        dividend / divisor
    }

    /// Test exact divisibility. Coefficient domains can override this to avoid
    /// constructing the quotient.
    fn divides_exact(
        dividend: &MultivariatePolynomial<Self, E>,
        divisor: &MultivariatePolynomial<Self, E>,
    ) -> bool {
        dividend.try_div(divisor).is_some()
    }

    /// Tries a coefficient-domain GCD plan before generic univariate content removal.
    ///
    /// `vars` gives the active input coordinates with the generic main variable first, and
    /// `bounds` gives the GCD degree bound in every input coordinate. A returned polynomial must
    /// be the complete GCD of `a` and `b`, including coefficient content, in their coordinate
    /// order. `a_degrees` and `b_degrees` describe the inputs after monomial shifts and common
    /// exponent scales have been removed. Each degree slice has one entry per input coordinate in
    /// the same coordinate order as its polynomial.
    fn gcd_with_precontent_plan(
        _a: &MultivariatePolynomial<Self, E>,
        _b: &MultivariatePolynomial<Self, E>,
        _vars: &[usize],
        _bounds: &[E],
        _a_degrees: &[E],
        _b_degrees: &[E],
    ) -> Option<MultivariatePolynomial<Self, E>> {
        None
    }

    /// Try a heuristic GCD, returning the GCD and the two exact cofactors
    /// `(g, a/g, b/g)`. Return `None` when the heuristic is unavailable or fails.
    fn heuristic_gcd(
        a: &MultivariatePolynomial<Self, E>,
        b: &MultivariatePolynomial<Self, E>,
    ) -> Option<(
        MultivariatePolynomial<Self, E>,
        MultivariatePolynomial<Self, E>,
        MultivariatePolynomial<Self, E>,
    )>;
    /// Compute the GCD of a nonempty collection of polynomials over this ring.
    fn gcd_multiple(f: Vec<MultivariatePolynomial<Self, E>>) -> MultivariatePolynomial<Self, E>;
    /// Compute the polynomial GCD in the selected variable indices. `bounds`
    /// contains degree bounds in input coordinate order and may be tightened
    /// during computation. Inputs must have compatible variable maps.
    fn gcd(
        a: &MultivariatePolynomial<Self, E>,
        b: &MultivariatePolynomial<Self, E>,
        vars: &[usize],
        bounds: &mut [E],
    ) -> MultivariatePolynomial<Self, E>;
    /// Compute the primitive GCD, retaining any exact cofactors obtained during certification.
    /// Leaving `cofactors` empty asks the caller to perform the two divisions afterward.
    fn gcd_with_cofactors(
        a: &MultivariatePolynomial<Self, E>,
        b: &MultivariatePolynomial<Self, E>,
        vars: &[usize],
        bounds: &mut [E],
        cofactors: &mut Option<(
            MultivariatePolynomial<Self, E>,
            MultivariatePolynomial<Self, E>,
        )>,
    ) -> MultivariatePolynomial<Self, E> {
        *cofactors = None;
        Self::gcd(a, b, vars, bounds)
    }

    /// Compute degree bounds for the GCD of `a` and `b`, using `vars` as
    /// the selected variable indices.
    fn get_gcd_var_bounds(
        a: &MultivariatePolynomial<Self, E>,
        b: &MultivariatePolynomial<Self, E>,
        vars: &[usize],
    ) -> SmallVec<[E; INLINED_EXPONENTS]>;
    /// Normalize a polynomial GCD to the coefficient ring's preferred associate,
    /// such as a monic polynomial over a field or positive leading coefficient
    /// over the integers.
    fn normalize(a: MultivariatePolynomial<Self, E>) -> MultivariatePolynomial<Self, E>;
}

impl<E: PositiveExponent> PolynomialGCD<E> for IntegerRing {
    fn divide_by_gcd(
        dividend: &MultivariatePolynomial<Self, E>,
        divisor: &MultivariatePolynomial<Self, E>,
    ) -> MultivariatePolynomial<Self, E> {
        #[cfg(feature = "integer-gmp")]
        if dividend.nterms() >= 512
            && divisor.nterms() >= 256
            && dividend.variables() == divisor.variables()
        {
            if let crate::kernels::DivisionAttempt::Quotient(quotient) =
                dividend.divide_gcd_encoded(divisor, true)
            {
                return quotient;
            }
        }
        dividend / divisor
    }

    #[inline(never)]
    fn gcd_with_precontent_plan(
        a: &MultivariatePolynomial<Self, E>,
        b: &MultivariatePolynomial<Self, E>,
        vars: &[usize],
        bounds: &[E],
        a_degrees: &[E],
        b_degrees: &[E],
    ) -> Option<MultivariatePolynomial<Self, E>> {
        if let Some(gcd) = MultivariatePolynomial::try_square_derivative_gcd(a, b, a_degrees, b_degrees) {
            return Some(gcd);
        }
        let force_hu = GLOBAL_SETTINGS
            .force_hu_monagan_poly_gcd
            .load(std::sync::atomic::Ordering::Relaxed);
        let hu_enabled = force_hu
            || GLOBAL_SETTINGS
                .use_hu_monagan_poly_gcd
                .load(std::sync::atomic::Ordering::Relaxed);
        if !hu_enabled {
            return None;
        }
        if a_degrees.len() != a.nvars() || b_degrees.len() != b.nvars() || a.nvars() != b.nvars() {
            return None;
        }
        if !hu_monagan_has_minimum_geometry(vars, bounds) {
            return None;
        }

        if !force_hu {
            let bivariate_planning = HuMonaganBivariatePlanningContext::new_with_degrees(
                a, b, vars, bounds, a_degrees, b_degrees,
            );
            if let Some(prepared) = bivariate_planning.prepare()
                && let Some(gcd) = prepared.run()
            {
                return Some(gcd);
            }
        }

        let anchor = HuMonaganAnchor::from_inputs(a, b);
        let (anchored_degrees, other_degrees) = match anchor {
            HuMonaganAnchor::Left => (a_degrees, b_degrees),
            HuMonaganAnchor::Right => (b_degrees, a_degrees),
        };
        if !hu_monagan_plan_is_applicable_with_degrees(a, b, vars, bounds, anchored_degrees) {
            return None;
        }
        let current_variable = *vars.first()?;
        let current_range = hu_monagan_kronecker_range(
            vars,
            bounds,
            anchored_degrees,
            other_degrees,
            current_variable,
        );
        let maximum_modulus = SMOOTH_PRIMES.last()?.0;
        // Making a different variable main must remove a larger radix than it adds. This reduces
        // the interpolation exponent lattice independently of the later coefficient-row test.
        let has_smaller_range = vars.iter().copied().skip(1).any(|variable| {
            bounds[variable] > E::zero()
                && hu_monagan_kronecker_range(
                    vars,
                    bounds,
                    anchored_degrees,
                    other_degrees,
                    variable,
                )
                .is_some_and(|candidate_range| {
                    current_range.is_none_or(|range| candidate_range < range)
                        && candidate_range
                            .checked_mul(2)
                            .is_some_and(|bound| bound <= maximum_modulus)
                })
        });
        if !has_smaller_range {
            return None;
        }
        let planning = HuMonaganPlanningContext::new_with_degrees(
            a, b, vars, bounds, anchor, a_degrees, b_degrees,
        );
        let main_variable = planning.alternative_main_variable()?;
        let prepared = planning.prepare(main_variable)?;
        debug!(
            "Hu main variable {} with maximum coefficient row {} replaces {} with row {}",
            main_variable,
            planning.maximum_row_supports[main_variable],
            vars[0],
            planning.maximum_row_supports[vars[0]],
        );
        prepared.run()
    }

    fn heuristic_gcd(
        a: &MultivariatePolynomial<Self, E>,
        b: &MultivariatePolynomial<Self, E>,
    ) -> Option<(
        MultivariatePolynomial<Self, E>,
        MultivariatePolynomial<Self, E>,
        MultivariatePolynomial<Self, E>,
    )> {
        // estimate if the heuristic gcd will overflow
        let mut max_deg_a = 0;
        let mut contains_a: SmallVec<[bool; INLINED_EXPONENTS]> = smallvec![false; a.nvars()];
        for t in a {
            let mut deg = 1;
            for (var, e) in t.exponents.iter().enumerate() {
                let v = e.to_u32() as usize;
                if v > 0 {
                    contains_a[var] = true;
                    deg *= v + 1;
                }
            }

            if deg > max_deg_a {
                max_deg_a = deg;
            }
        }

        let mut max_deg_b = 0;
        let mut contains_b: SmallVec<[bool; INLINED_EXPONENTS]> = smallvec![false; b.nvars()];
        for t in b {
            let mut deg = 1;
            for (var, e) in t.exponents.iter().enumerate() {
                let v = e.to_u32() as usize;
                if v > 0 {
                    contains_b[var] = true;
                    deg *= v + 1;
                }
            }

            if deg > max_deg_b {
                max_deg_b = deg;
            }
        }

        let num_shared_vars = contains_a
            .iter()
            .zip(&contains_b)
            .filter(|(a, b)| **a && **b)
            .count();

        let heuristic_allowed = max_deg_a < 20
            || max_deg_b < 20
            || num_shared_vars < 3 && max_deg_a.min(max_deg_b) < 150;

        let mut active_variables = contains_a
            .iter()
            .zip(&contains_b)
            .enumerate()
            .filter_map(|(variable, (in_a, in_b))| (*in_a || *in_b).then_some(variable));
        if let Some(variable) = active_variables.next()
            && active_variables.next().is_none()
            && contains_a[variable]
            && contains_b[variable]
        {
            let evaluation_bits = estimated_heuristic_gcd_evaluation_bits(a, b);
            match select_univariate_integer_gcd(heuristic_allowed, evaluation_bits) {
                UnivariateIntegerGcdAlgorithm::Scalar => {
                    return a.heuristic_gcd_univariate(b, variable).ok();
                }
                UnivariateIntegerGcdAlgorithm::Modular => {
                    debug!(
                        "Using modular univariate integer GCD for an estimated {}-bit scalar image",
                        evaluation_bits
                    );
                    return UnivariateModularGcdContext::new(a, b, variable).run();
                }
            }
        }

        if !heuristic_allowed {
            return None;
        }

        a.heuristic_gcd(b).ok()
    }

    fn gcd_multiple(f: Vec<MultivariatePolynomial<Self, E>>) -> MultivariatePolynomial<Self, E> {
        MultivariatePolynomial::gcd_multiple(f)
    }

    /// Compute the gcd of two multivariate polynomials using a combination of heuristics and Zippel's algorithm.
    /// Assumes a and b are primitive in the main variable.
    fn gcd(
        a: &MultivariatePolynomial<Self, E>,
        b: &MultivariatePolynomial<Self, E>,
        vars: &[usize],
        bounds: &mut [E],
    ) -> MultivariatePolynomial<Self, E> {
        MultivariatePolynomial::gcd_primitive_with_cofactors(a, b, vars, bounds, None)
    }

    fn gcd_with_cofactors(
        a: &MultivariatePolynomial<Self, E>,
        b: &MultivariatePolynomial<Self, E>,
        vars: &[usize],
        bounds: &mut [E],
        cofactors: &mut Option<(
            MultivariatePolynomial<Self, E>,
            MultivariatePolynomial<Self, E>,
        )>,
    ) -> MultivariatePolynomial<Self, E> {
        *cofactors = None;
        MultivariatePolynomial::gcd_primitive_with_cofactors(a, b, vars, bounds, Some(cofactors))
    }

    fn get_gcd_var_bounds(
        a: &MultivariatePolynomial<Self, E>,
        b: &MultivariatePolynomial<Self, E>,
        vars: &[usize],
    ) -> SmallVec<[E; INLINED_EXPONENTS]> {
        let mut primes = modular_gcd_prime_iterator();

        let mut f = ModularGcdField::new(next_modular_gcd_prime(
            &mut primes,
            "gcd var bound detection",
        ));
        let mut ap = a.map_coeff(|c| c.to_finite_field(&f), f.clone());
        let mut bp = b.map_coeff(|c| c.to_finite_field(&f), f.clone());

        while vars.iter().any(|variable| {
            a.degree(*variable) > E::zero()
                && b.degree(*variable) > E::zero()
                && (ap.degree(*variable) != a.degree(*variable)
                    || bp.degree(*variable) != b.degree(*variable))
        }) {
            debug!("Variable bounds failed due to bad prime");

            let p = next_modular_gcd_prime(&mut primes, "gcd var bound detection");
            f = ModularGcdField::new(p);
            ap = a.map_coeff(|c| c.to_finite_field(&f), f.clone());
            bp = b.map_coeff(|c| c.to_finite_field(&f), f.clone());
        }

        GcdBoundSamplingContext::new(&ap, &bp, vars)
            .and_then(|context| context.sample_bounds(&ap, &bp))
            .unwrap_or_else(|| {
                MultivariatePolynomial::get_gcd_var_bounds_separately(&ap, &bp, vars)
            })
    }

    fn normalize(a: MultivariatePolynomial<Self, E>) -> MultivariatePolynomial<Self, E> {
        if a.lcoeff().is_negative() { -a } else { a }
    }
}

impl<E: PositiveExponent> PolynomialGCD<E> for RationalField {
    fn gcd_of_contents(
        a: &MultivariatePolynomial<Self, E>,
        b: &MultivariatePolynomial<Self, E>,
    ) -> MultivariatePolynomial<Self, E> {
        // Every nonzero rational is a unit; normalization makes a scalar GCD one.
        if a.is_zero() && b.is_zero() {
            a.zero()
        } else {
            a.one()
        }
    }

    fn gcd_with_precontent_plan(
        a: &MultivariatePolynomial<Self, E>,
        b: &MultivariatePolynomial<Self, E>,
        _vars: &[usize],
        _bounds: &[E],
        a_degrees: &[E],
        b_degrees: &[E],
    ) -> Option<MultivariatePolynomial<Self, E>> {
        let square_candidate =
            if square_derivative_degree_candidate(a.nterms(), a.nvars(), a_degrees, b_degrees) {
                a
            } else if square_derivative_degree_candidate(
                b.nterms(),
                b.nvars(),
                b_degrees,
                a_degrees,
            ) {
                b
            } else {
                return None;
            };
        // If P=c*S², then lc(P)*P(1,...,1) is a rational square, regardless of c.
        // This rejects nonsquares before clearing denominators or computing contents.
        let mut at_one = Rational::zero();
        for coefficient in &square_candidate.coefficients {
            Q.add_assign(&mut at_one, coefficient);
        }
        let square_value = Q.mul(&at_one, &square_candidate.lcoeff());
        let numerator = square_value.numerator_ref();
        if numerator.is_negative() {
            return None;
        }
        let numerator_root = numerator.root(2);
        let denominator = square_value.denominator_ref();
        let denominator_root = denominator.root(2);
        if &numerator_root * &numerator_root != *numerator
            || &denominator_root * &denominator_root != *denominator
        {
            return None;
        }
        let a_content = a.content();
        let a_int = a.map_coeff(|c| Q.div(c, &a_content).numerator(), Z);
        let b_content = b.content();
        let b_int = b.map_coeff(|c| Q.div(c, &b_content).numerator(), Z);
        MultivariatePolynomial::try_square_derivative_gcd(&a_int, &b_int, a_degrees, b_degrees)
            .map(|g| g.map_coeff(|c| c.to_rational(), Q).make_monic())
    }

    fn heuristic_gcd(
        _a: &MultivariatePolynomial<Self, E>,
        _b: &MultivariatePolynomial<Self, E>,
    ) -> Option<(
        MultivariatePolynomial<Self, E>,
        MultivariatePolynomial<Self, E>,
        MultivariatePolynomial<Self, E>,
    )> {
        // TODO: restructure
        None
    }

    fn gcd_multiple(f: Vec<MultivariatePolynomial<Self, E>>) -> MultivariatePolynomial<Self, E> {
        MultivariatePolynomial::repeated_gcd(f)
    }

    fn gcd(
        a: &MultivariatePolynomial<Self, E>,
        b: &MultivariatePolynomial<Self, E>,
        vars: &[usize],
        bounds: &mut [E],
    ) -> MultivariatePolynomial<Self, E> {
        // remove the content so that the polynomials have integer coefficients
        let a_c = a.content();
        let a_int = a.map_coeff(|c| a.ring().div(c, &a_c).numerator(), Z);
        let b_c = b.content();
        let b_int = b.map_coeff(|c| b.ring().div(c, &b_c).numerator(), Z);

        PolynomialGCD::gcd(&a_int, &b_int, vars, bounds)
            .map_coeff(|c| c.to_rational(), Q)
            .make_monic()
    }

    fn gcd_with_cofactors(
        a: &MultivariatePolynomial<Self, E>,
        b: &MultivariatePolynomial<Self, E>,
        vars: &[usize],
        bounds: &mut [E],
        cofactors: &mut Option<(
            MultivariatePolynomial<Self, E>,
            MultivariatePolynomial<Self, E>,
        )>,
    ) -> MultivariatePolynomial<Self, E> {
        *cofactors = None;

        // a = a_c * a_int and b = b_c * b_int with primitive integer polynomials
        let a_c = a.content();
        let a_int = a.map_coeff(|c| a.ring().div(c, &a_c).numerator(), Z);
        let b_c = b.content();
        let b_int = b.map_coeff(|c| b.ring().div(c, &b_c).numerator(), Z);

        let mut int_cofactors = None;
        let g_int =
            PolynomialGCD::gcd_with_cofactors(&a_int, &b_int, vars, bounds, &mut int_cofactors);

        // the monic gcd is g_int / lc(g_int), so a / g = a_c * lc(g_int) * (a_int / g_int)
        let lc = g_int.lcoeff().to_rational();
        if let Some((left, right)) = int_cofactors {
            let a_scale = Q.mul(&a_c, &lc);
            let b_scale = Q.mul(&b_c, &lc);
            *cofactors = Some((
                left.map_coeff(|c| Q.mul(&c.to_rational(), &a_scale), Q),
                right.map_coeff(|c| Q.mul(&c.to_rational(), &b_scale), Q),
            ));
        }

        g_int.map_coeff(|c| c.to_rational(), Q).make_monic()
    }

    fn get_gcd_var_bounds(
        a: &MultivariatePolynomial<Self, E>,
        b: &MultivariatePolynomial<Self, E>,
        vars: &[usize],
    ) -> SmallVec<[E; INLINED_EXPONENTS]> {
        // Degree bounds need only good modular images, not primitive integer inputs.
        // Reject primes dividing a denominator or lowering an input degree: otherwise
        // reduction and specialization can only increase the GCD degree bounds.
        let degrees: SmallVec<[_; INLINED_EXPONENTS]> = vars
            .iter()
            .map(|&variable| (variable, a.degree(variable), b.degree(variable)))
            .collect();
        let mut primes = modular_gcd_prime_iterator();
        loop {
            let field = ModularGcdField::new(next_modular_gcd_prime(
                &mut primes,
                "rational gcd var bound detection",
            ));
            let good_denominators = std::cell::Cell::new(true);
            let reduce = |coefficient: &Rational| {
                let numerator = coefficient.numerator_ref().to_finite_field(&field);
                if coefficient.denominator_ref().is_one() {
                    return numerator;
                }
                let denominator = coefficient.denominator_ref().to_finite_field(&field);
                if field.is_zero(&denominator) {
                    good_denominators.set(false);
                    return field.zero();
                }
                field.div(&numerator, &denominator)
            };
            let ap = a.map_coeff(reduce, field.clone());
            let bp = b.map_coeff(reduce, field.clone());
            if !good_denominators.get()
                || degrees.iter().any(|&(variable, ad, bd)| {
                    ad > E::zero()
                        && bd > E::zero()
                        && (ap.degree(variable) != ad || bp.degree(variable) != bd)
                })
            {
                continue;
            }
            return GcdBoundSamplingContext::new(&ap, &bp, vars)
                .and_then(|context| context.sample_bounds(&ap, &bp))
                .unwrap_or_else(|| {
                    MultivariatePolynomial::get_gcd_var_bounds_separately(&ap, &bp, vars)
                });
        }
    }

    fn normalize(a: MultivariatePolynomial<Self, E>) -> MultivariatePolynomial<Self, E> {
        a.make_monic()
    }
}

/// Compute the GCD over a Galois field and, if `cofactors` is set, the cofactors.
///
/// The sparse modular GCD tests its result at one random point. Over a field with fewer than
/// [`SMALL_FIELD_GCD_EXACT_CHECK_SIZE`] elements, this function checks the result further:
/// - If the cofactors are requested, the result must divide both inputs. The quotients are
///   returned as cofactors, so the check costs nothing extra.
/// - Otherwise the division is tested at more random points, enough to make an undetected
///   wrong result about as unlikely as over a large field. If the field is so small compared
///   to the degrees that random points cannot give that confidence (e.g. a factor `x^p-x` of
///   the resultant vanishes on the whole field), the result must divide both inputs.
///
/// A result that fails the check is recomputed in an extension field.
fn galois_field_gcd<UField: FiniteFieldWorkspace, F, E: PositiveExponent>(
    a: &MultivariatePolynomial<F, E>,
    b: &MultivariatePolynomial<F, E>,
    vars: &[usize],
    bounds: &mut [E],
    mut cofactors: Option<
        &mut Option<(MultivariatePolynomial<F, E>, MultivariatePolynomial<F, E>)>,
    >,
) -> MultivariatePolynomial<F, E>
where
    F: GaloisField<Base = FiniteField<UField>> + PolynomialGCD<E>,
    FiniteField<UField>: FiniteFieldCore<UField> + PolynomialGCD<u16>,
    <FiniteField<UField> as Set>::Element: Copy,
    AlgebraicExtension<FiniteField<UField>>: PolynomialGCD<E>,
{
    assert!(!a.is_zero() || !b.is_zero());
    if let Some(c) = cofactors.as_deref_mut() {
        *c = None;
    }
    let gcd = MultivariatePolynomial::gcd_shape_modular(
        a,
        b,
        vars,
        bounds,
        &mut bounds
            .iter()
            .cloned()
            .collect::<SmallVec<[E; INLINED_EXPONENTS]>>(),
    );

    let gcd = gcd.filter(|g| {
        let size = a.ring().size().unwrap();
        if size >= Integer::from(SMALL_FIELD_GCD_EXACT_CHECK_SIZE) || g.is_constant() {
            return true;
        }

        if cofactors.is_none() {
            let size = size.to_i64().unwrap() as u64;
            if let Some(passed) =
                MultivariatePolynomial::probabilistic_division_test(a, b, g, vars, size)
            {
                if !passed {
                    debug!("GCD candidate {} fails the probabilistic division test", g);
                }
                return passed;
            }
        }

        if let (Some(qa), Some(qb)) = (a.try_div(g), b.try_div(g)) {
            if let Some(c) = cofactors.as_deref_mut() {
                *c = Some((qa, qb));
            }
            true
        } else {
            debug!("GCD candidate {} does not divide the inputs", g);
            false
        }
    });

    match gcd {
        Some(x) => x,
        None => {
            // upgrade to a Galois field that is large enough and that contains this field
            // TODO: start at a better bound?
            // TODO: run with Zp[var]/m_i instead and use CRT
            let field = a.ring().upgrade(2 * a.ring().extension_degree() as usize);
            let embedding = a.ring().embedding_into(&field);
            let ag = a.map_coeff(|c| a.ring().upgrade_element(c, &embedding), field.clone());
            let bg = b.map_coeff(|c| a.ring().upgrade_element(c, &embedding), field.clone());
            let g = PolynomialGCD::gcd(&ag, &bg, vars, bounds);

            // workaround for ICE https://github.com/rust-lang/rust/issues/146965
            // inline the following call: g.map_coeff(|c| a.ring.downgrade_element(c), a.ring.clone())
            let mut coefficients = Vec::with_capacity(g.coefficients.len());
            let mut exponents = Vec::with_capacity(g.exponents.len());

            for m in g.into_iter() {
                let nc = a.ring().downgrade_element(m.coefficient, &embedding);
                if !a.ring().is_zero(&nc) {
                    coefficients.push(nc);
                    exponents.extend(m.exponents);
                }
            }

            MultivariatePolynomial::from_parts(
                coefficients,
                exponents,
                a.ring().clone(),
                g.variables().clone(),
            )
        }
    }
}

impl<UField: FiniteFieldWorkspace, F: GaloisField<Base = FiniteField<UField>>, E: PositiveExponent>
    PolynomialGCD<E> for F
where
    FiniteField<UField>: FiniteFieldCore<UField>,
    <FiniteField<UField> as Set>::Element: Copy,
{
    fn heuristic_gcd(
        _a: &MultivariatePolynomial<Self, E>,
        _b: &MultivariatePolynomial<Self, E>,
    ) -> Option<(
        MultivariatePolynomial<Self, E>,
        MultivariatePolynomial<Self, E>,
        MultivariatePolynomial<Self, E>,
    )> {
        None
    }

    fn gcd(
        a: &MultivariatePolynomial<Self, E>,
        b: &MultivariatePolynomial<Self, E>,
        vars: &[usize],
        bounds: &mut [E],
    ) -> MultivariatePolynomial<Self, E> {
        galois_field_gcd(a, b, vars, bounds, None)
    }

    fn gcd_with_cofactors(
        a: &MultivariatePolynomial<Self, E>,
        b: &MultivariatePolynomial<Self, E>,
        vars: &[usize],
        bounds: &mut [E],
        cofactors: &mut Option<(
            MultivariatePolynomial<Self, E>,
            MultivariatePolynomial<Self, E>,
        )>,
    ) -> MultivariatePolynomial<Self, E> {
        galois_field_gcd(a, b, vars, bounds, Some(cofactors))
    }

    fn get_gcd_var_bounds(
        a: &MultivariatePolynomial<Self, E>,
        b: &MultivariatePolynomial<Self, E>,
        vars: &[usize],
    ) -> SmallVec<[E; INLINED_EXPONENTS]> {
        let mut tight_bounds: SmallVec<[_; INLINED_EXPONENTS]> =
            (0..a.nvars()).map(|_| E::zero()).collect();
        for var in vars {
            let vvars: SmallVec<[usize; INLINED_EXPONENTS]> =
                vars.iter().filter(|i| *i != var).cloned().collect();
            tight_bounds[*var] = MultivariatePolynomial::get_gcd_var_bound(a, b, &vvars, *var);
        }
        tight_bounds
    }

    fn gcd_multiple(f: Vec<MultivariatePolynomial<Self, E>>) -> MultivariatePolynomial<Self, E> {
        MultivariatePolynomial::repeated_gcd(f)
    }

    fn normalize(a: MultivariatePolynomial<Self, E>) -> MultivariatePolynomial<Self, E> {
        a.make_monic()
    }
}

impl<E: PositiveExponent> PolynomialGCD<E> for AlgebraicExtension<RationalField> {
    fn divides_exact(
        dividend: &MultivariatePolynomial<Self, E>,
        divisor: &MultivariatePolynomial<Self, E>,
    ) -> bool {
        assert_eq!(dividend.ring(), divisor.ring());
        assert_eq!(dividend.variables(), divisor.variables());

        if divisor.is_zero() {
            return false;
        }
        if dividend.is_zero() || divisor.is_constant() {
            return true;
        }

        let mut active_variables = (0..dividend.nvars()).filter(|&candidate| {
            dividend.degree(candidate) != E::zero() || divisor.degree(candidate) != E::zero()
        });
        let variable = active_variables
            .next()
            .expect("a nonconstant polynomial must have an active variable");
        if active_variables.next().is_some() {
            return dividend.try_div(divisor).is_some();
        }
        if dividend.degree(variable) < divisor.degree(variable) {
            return false;
        }

        let defining_polynomial = dividend.ring().poly();
        let algebraic_variable = &defining_polynomial.variables()[0];
        assert!(
            dividend
                .variables()
                .iter()
                .position(|candidate| candidate == algebraic_variable)
                .is_none_or(|position| {
                    dividend.degree(position) == E::zero() && divisor.degree(position) == E::zero()
                }),
            "the number-field generator cannot also be an active polynomial variable"
        );

        // Flatten Q(alpha)[x] to Q[alpha, x] and clear all coefficient
        // denominators at once, as in the ordinary rational polynomial GCD.
        let to_integer_associate = |polynomial: &MultivariatePolynomial<RationalField, E>| {
            let content = polynomial.content();
            polynomial.map_coeff(
                |coefficient| polynomial.ring().div(coefficient, &content).numerator(),
                Z,
            )
        };
        let dividend_integer = to_integer_associate(&dividend.from_number_field());
        let divisor_integer = to_integer_associate(&divisor.from_number_field());
        let defining_polynomial_content = defining_polynomial.content();
        let defining_polynomial_integer = defining_polynomial.map_coeff(
            |coefficient| {
                defining_polynomial
                    .ring()
                    .div(coefficient, &defining_polynomial_content)
                    .numerator()
            },
            Z,
        );

        if defining_polynomial_integer
            .ring()
            .is_one(&defining_polynomial_integer.lcoeff())
        {
            // The existing integer algebraic extension reduces every product
            // modulo the defining polynomial and prevents degree growth in
            // alpha during pseudo-division.
            let integer_extension = AlgebraicExtension::new(defining_polynomial_integer);
            let dividend_integer = dividend_integer.to_number_field(&integer_extension);
            let divisor_integer = divisor_integer.to_number_field(&integer_extension);
            return dividend_integer
                .to_univariate_from_univariate(variable)
                .pseudo_remainder(&divisor_integer.to_univariate_from_univariate(variable))
                .is_zero();
        }

        // If denominator clearing makes the defining polynomial non-monic,
        // remain in Z[alpha, x] and reduce the outer pseudo-remainder modulo it.
        let algebraic_variable_position = dividend_integer
            .variables()
            .iter()
            .position(|candidate| candidate == algebraic_variable)
            .expect("flattening must add the number-field generator");
        let remainder = dividend_integer
            .to_univariate(variable)
            .pseudo_remainder(&divisor_integer.to_univariate(variable));
        if remainder.is_zero() {
            return true;
        }

        let defining_polynomial_univariate =
            defining_polynomial_integer.to_univariate_from_univariate(0);
        remainder.coefficients().iter().all(|coefficient| {
            coefficient
                .to_univariate_from_univariate(algebraic_variable_position)
                .pseudo_remainder(&defining_polynomial_univariate)
                .is_zero()
        })
    }

    fn heuristic_gcd(
        _a: &MultivariatePolynomial<Self, E>,
        _b: &MultivariatePolynomial<Self, E>,
    ) -> Option<(
        MultivariatePolynomial<Self, E>,
        MultivariatePolynomial<Self, E>,
        MultivariatePolynomial<Self, E>,
    )> {
        None
    }

    fn gcd_multiple(f: Vec<MultivariatePolynomial<Self, E>>) -> MultivariatePolynomial<Self, E> {
        MultivariatePolynomial::repeated_gcd(f)
    }

    #[inline(never)]
    fn gcd(
        a: &MultivariatePolynomial<Self, E>,
        b: &MultivariatePolynomial<Self, E>,
        vars: &[usize],
        bounds: &mut [E],
    ) -> MultivariatePolynomial<Self, E> {
        let content = a.ring().poly().content().inv();
        let a_integer =
            AlgebraicExtension::new(a.ring().poly().map_coeff(|c| (c * &content).numerator(), Z));
        let a_lcoeff = a_integer.poly().lcoeff();

        debug!("Zippel gcd of {} and {} % {}", a, b, a_integer);
        #[cfg(debug_assertions)]
        {
            a.check_consistency();
            b.check_consistency();
        }

        let mut primes = modular_gcd_prime_iterator();

        let mut tight_bounds: SmallVec<[E; INLINED_EXPONENTS]> = bounds.iter().cloned().collect();

        'newfirstprime: loop {
            let p = next_modular_gcd_prime(&mut primes, "gcd reconstruction");
            let mut finite_field = ModularGcdField::new(p);
            let mut algebraic_field_ff = a.ring().to_finite_field(&finite_field);

            let a_lcoeff_p = a_lcoeff.to_finite_field(&finite_field);

            if finite_field.is_zero(&a_lcoeff_p) {
                continue 'newfirstprime;
            }

            let ap = a.map_coeff(
                |c| c.to_finite_field(&finite_field),
                algebraic_field_ff.clone(),
            );
            let bp = b.map_coeff(
                |c| c.to_finite_field(&finite_field),
                algebraic_field_ff.clone(),
            );

            debug!("New first image: gcd({},{}) mod {}", ap, bp, p);

            // calculate modular gcd image
            let mut gp = match MultivariatePolynomial::gcd_shape_modular(
                &ap,
                &bp,
                vars,
                bounds,
                &mut tight_bounds,
            ) {
                Some(x) => x,
                None => {
                    debug!("Modular GCD failed: getting new prime");
                    continue 'newfirstprime;
                }
            };

            debug!("GCD suggestion: {}", gp);

            bounds[vars[0]] = gp.degree(vars[0]);

            // construct a new assumed form
            // we have to find the proper normalization
            let gfu = gp.to_univariate_polynomial_list(vars[0]);

            // find a coefficient of x1 in gf that is a monomial (single scaling)
            let mut single_scale = None;
            let mut nx = 0; // count the minimal number of samples needed
            for (i, (c, _e)) in gfu.iter().enumerate() {
                if c.nterms() > nx {
                    nx = c.nterms();
                }
                if c.nterms() == 1 {
                    single_scale = Some(i);
                }
            }

            // In the case of multiple scaling, each sample adds an
            // additional unknown, except for the first
            if single_scale.is_none() {
                let mut nx1 = (gp.nterms() - 1) / (gfu.len() - 1);
                if (gp.nterms() - 1) % (gfu.len() - 1) != 0 {
                    nx1 += 1;
                }
                if nx < nx1 {
                    nx = nx1;
                }
                debug!("Multiple scaling case: sample {} times", nx);
            }

            let gpc = gp.lcoeff_varorder(vars);
            let lcoeff_factor = gp.ring().inv(&gpc);

            // construct the gcd suggestion in Z
            // contrary to the integer case, we do not know the leading coefficient in Z
            // as it cannot easily be predicted from the two input polynomials
            // we use rational reconstruction to recover it
            let mut gm: MultivariatePolynomial<AlgebraicExtension<IntegerRing>, E> =
                MultivariatePolynomial::new(&a_integer, gp.nterms().into(), a.variables().clone());
            gm.exponents.clone_from(&gp.exponents);
            gm.coefficients = gp
                .coefficients
                .iter()
                .map(|x| {
                    a_integer.element_from_polynomial(
                        gp.ring()
                            .mul(x, &lcoeff_factor)
                            .poly
                            .map_coeff(|c| finite_field.to_symmetric_integer(c), Z),
                    )
                })
                .collect();

            let mut m = Integer::from_prime(&finite_field); // size of finite field

            debug!("GCD suggestion with gamma: {} mod {} ", gm, p);

            // add new primes until we can reconstruct the full gcd
            'newprime: loop {
                loop {
                    let p = next_modular_gcd_prime(&mut primes, "gcd images");
                    finite_field = ModularGcdField::new(p);
                    algebraic_field_ff = a.ring().to_finite_field(&finite_field);

                    let a_lcoeff_p = a_lcoeff.to_finite_field(&finite_field);

                    if !finite_field.is_zero(&a_lcoeff_p) {
                        break;
                    }
                }

                let ap = a.map_coeff(
                    |c| c.to_finite_field(&finite_field),
                    algebraic_field_ff.clone(),
                );
                let bp = b.map_coeff(
                    |c| c.to_finite_field(&finite_field),
                    algebraic_field_ff.clone(),
                );
                debug!("New image: gcd({},{})", ap, bp);

                // for the univariate case, we don't need to construct an image
                if vars.len() == 1 {
                    gp = ap.univariate_gcd(&bp);
                    if gp.degree(vars[0]) < bounds[vars[0]] {
                        // original image and variable bound unlucky: restart
                        debug!("Unlucky original image: restart");
                        continue 'newfirstprime;
                    }

                    if gp.degree(vars[0]) > bounds[vars[0]] {
                        // prime is probably unlucky
                        debug!("Unlucky current image: try new one");
                        continue 'newprime;
                    }

                    for m in gp.into_iter() {
                        if gfu.iter().all(|(_, pow)| *pow != m.exponents[vars[0]]) {
                            debug!("Bad shape: terms missing");
                            continue 'newfirstprime;
                        }
                    }
                } else {
                    let rec = if let Some(single_scale) = single_scale {
                        MultivariatePolynomial::construct_new_image_single_scale(
                            &ap,
                            &bp,
                            ap.degree(vars[0]),
                            bp.degree(vars[0]),
                            bounds,
                            single_scale,
                            &vars[1..],
                            vars[0],
                            &gfu,
                            false,
                        )
                    } else {
                        MultivariatePolynomial::construct_new_image_multiple_scales(
                            &ap,
                            &bp,
                            // NOTE: different from paper where they use a.degree(..)
                            // it could be that the degree in ap is lower than that of a
                            // which means the sampling will never terminate
                            ap.degree(vars[0]),
                            bp.degree(vars[0]),
                            bounds,
                            &vars[1..],
                            vars[0],
                            &gfu,
                            false,
                        )
                    };

                    match rec {
                        Ok(r) => {
                            gp = r;
                        }
                        Err(GCDError::BadOriginalImage) => continue 'newfirstprime,
                        Err(GCDError::BadCurrentImage) => continue 'newprime,
                    }
                }

                // scale the new image
                let gpc = gp.lcoeff_varorder(vars);
                gp = gp.mul_coeff(ap.ring().inv(&gpc));
                debug!("gp: {} mod {}", gp, gp.ring());

                // use chinese remainder theorem to merge coefficients and map back to Z
                // terms could be missing in gp, but not in gm (TODO: check this?)
                let mut gpi = 0;
                for t in 0..gm.nterms() {
                    let gpc = if gm.exponents(t) == gp.exponents(gpi) {
                        gpi += 1;
                        gp.coefficients[gpi - 1].clone()
                    } else {
                        ap.ring().zero()
                    };

                    let gmc_a = &mut gm.coefficients[t];

                    // apply CRT to each integer coefficient in the algebraic number ring
                    let mut gpc_pos = 0;
                    let mut gmc_pos = 0;
                    for i in 0..a.ring().poly().degree(0) {
                        let gpc =
                            if gpc_pos < gpc.poly.nterms() && i == gpc.poly.exponents(gpc_pos)[0] {
                                gpc_pos += 1;
                                Integer::from_finite_field(
                                    &finite_field,
                                    gpc.poly.coefficients[gpc_pos - 1],
                                )
                            } else {
                                Integer::zero()
                            };

                        let gpm = if gmc_pos < gmc_a.poly.nterms()
                            && i == gmc_a.poly.exponents(gmc_pos)[0]
                        {
                            gmc_pos += 1;
                            let r = &gmc_a.poly.coefficients[gmc_pos - 1];
                            if r.is_negative() { r + &m } else { r.clone() }
                        } else {
                            Integer::zero()
                        };

                        let absent = gpm.is_zero();

                        let res = Integer::chinese_remainder(
                            gpm,
                            gpc,
                            m.clone(),
                            Integer::from_prime(&finite_field),
                        );

                        if absent {
                            if !res.is_zero() {
                                gmc_a.poly.append_monomial(res, &[i]);
                                gmc_pos += 1;
                            }
                        } else {
                            assert!(!res.is_zero());
                            gmc_a.poly.coefficients[gmc_pos - 1] = res;
                        }
                    }
                }

                m *= &Integer::from_prime(&finite_field);

                debug!("gm: {} from ring {}", gm, m);

                // do rational reconstruction
                // TODO: don't try every iteration?
                let mut gc = a.zero();

                for c in &gm.coefficients {
                    let mut nc = a.ring().poly().zero();

                    for aa in &c.poly.coefficients {
                        match Rational::maximal_quotient_reconstruction(aa, &m, None) {
                            Ok(x) => nc.coefficients.push(x),
                            Err(e) => {
                                debug!("Bad rational reconstruction: {}", e);
                                // more samples!
                                continue 'newprime;
                            }
                        }
                    }

                    nc.exponents.clone_from(&c.poly.exponents);
                    gc.coefficients.push(a.ring().element_from_polynomial(nc));
                }

                gc.exponents.clone_from(&gm.exponents);

                debug!("Final suggested gcd: {}", gc);
                if gc.is_one() || (Self::divides_exact(a, &gc) && Self::divides_exact(b, &gc)) {
                    return gc;
                }

                // if it does not divide, we need more primes
                debug!("Does not divide: more primes needed");
            }
        }
    }

    fn get_gcd_var_bounds(
        a: &MultivariatePolynomial<Self, E>,
        b: &MultivariatePolynomial<Self, E>,
        vars: &[usize],
    ) -> SmallVec<[E; INLINED_EXPONENTS]> {
        let mut bounds: SmallVec<[_; INLINED_EXPONENTS]> =
            (0..a.nvars()).map(|_| E::zero()).collect();
        let mut primes = modular_gcd_prime_iterator();

        let mut f = ModularGcdField::new(next_modular_gcd_prime(
            &mut primes,
            "gcd var bound detection",
        ));
        let mut algebraic_field_ff = a.ring().to_finite_field(&f);
        let mut ap = a.map_coeff(|c| c.to_finite_field(&f), algebraic_field_ff.clone());
        let mut bp = b.map_coeff(|c| c.to_finite_field(&f), algebraic_field_ff.clone());

        for var in vars.iter() {
            if a.degree(*var) == E::zero() || b.degree(*var) == E::zero() {
                continue;
            }

            while ap.degree(*var) != a.degree(*var) || bp.degree(*var) != b.degree(*var) {
                debug!("Variable bounds failed due to bad prime");

                let p = next_modular_gcd_prime(&mut primes, "gcd var bound detection");
                f = ModularGcdField::new(p);
                algebraic_field_ff = a.ring().to_finite_field(&f);
                ap = a.map_coeff(|c| c.to_finite_field(&f), algebraic_field_ff.clone());
                bp = b.map_coeff(|c| c.to_finite_field(&f), algebraic_field_ff.clone());
            }

            let vvars: SmallVec<[usize; INLINED_EXPONENTS]> =
                vars.iter().filter(|i| *i != var).cloned().collect();
            bounds[*var] = MultivariatePolynomial::get_gcd_var_bound(&ap, &bp, &vvars, *var);
        }

        bounds
    }

    fn normalize(a: MultivariatePolynomial<Self, E>) -> MultivariatePolynomial<Self, E> {
        a.make_monic()
    }
}

/// Polynomial GCD functions for floating point coefficient return 1 (for now).
impl<T: Scalar + std::hash::Hash + Eq + InternalOrdering, E: PositiveExponent> PolynomialGCD<E>
    for FloatField<T>
{
    fn heuristic_gcd(
        _a: &MultivariatePolynomial<Self, E>,
        _b: &MultivariatePolynomial<Self, E>,
    ) -> Option<(
        MultivariatePolynomial<Self, E>,
        MultivariatePolynomial<Self, E>,
        MultivariatePolynomial<Self, E>,
    )> {
        None
    }

    fn gcd_multiple(f: Vec<MultivariatePolynomial<Self, E>>) -> MultivariatePolynomial<Self, E> {
        f[0].one()
    }

    /// Returns 1 (for now).
    fn gcd(
        a: &MultivariatePolynomial<Self, E>,
        _b: &MultivariatePolynomial<Self, E>,
        _vars: &[usize],
        _bounds: &mut [E],
    ) -> MultivariatePolynomial<Self, E> {
        a.one()
    }

    fn get_gcd_var_bounds(
        a: &MultivariatePolynomial<Self, E>,
        _b: &MultivariatePolynomial<Self, E>,
        _vars: &[usize],
    ) -> SmallVec<[E; INLINED_EXPONENTS]> {
        (0..a.nvars()).map(|_| E::zero()).collect()
    }

    fn normalize(a: MultivariatePolynomial<Self, E>) -> MultivariatePolynomial<Self, E> {
        a.one()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atom::AtomCore;
    use crate::domains::finite_field::{Z2, Zp};
    use crate::parse;
    use crate::poly::PolyVariable;

    #[test]
    fn univariate_content_with_scalar_leading_coefficient() {
        let variables = std::sync::Arc::new(vec![
            PolyVariable::Symbol(crate::symbol!("z")),
            PolyVariable::Symbol(crate::symbol!("x")),
            PolyVariable::Symbol(crate::symbol!("unused")),
            PolyVariable::Symbol(crate::symbol!("y")),
        ]);
        for (input, expected) in [
            ("6*x^3+12*z*x*y+18*y^2", "6"),
            ("-6*x^3-12*z*x*y-18*y^2", "6"),
            ("6*x^3*(y+1)+12*x*(y+1)", "6*(y+1)"),
        ] {
            let p = parse!(input).to_polynomial::<_, u32>(&Z, variables.clone());
            let expected = parse!(expected).to_polynomial::<_, u32>(&Z, variables.clone());
            assert_eq!(p.univariate_content(1), expected);
            let rational = p.map_coeff(|c| c.to_rational() / Rational::from(35), Q);
            assert_eq!(
                rational.univariate_content(1),
                expected.map_coeff(|c| c.to_rational(), Q).make_monic()
            );
            let field = Zp::new(101);
            let modular = p.map_coeff(|c| c.to_finite_field(&field), field.clone());
            assert_eq!(
                modular.univariate_content(1),
                expected
                    .map_coeff(|c| c.to_finite_field(&field), field.clone())
                    .make_monic()
            );
        }
        // A single coefficient polynomial is returned without normalization.
        for input in ["-6/35*x^3", "(6*z+12*y)/35"] {
            let p = parse!(input).to_polynomial::<_, u32>(&Q, variables.clone());
            let expected = if p.degree(1) == 0 {
                p.clone()
            } else {
                p.constant(p.coefficients[0].clone())
            };
            assert_eq!(p.univariate_content(1), expected);
        }
    }

    #[test]
    fn multivariate_content_gcd_with_scalar_coefficient() {
        let variables = std::sync::Arc::new(vec![
            PolyVariable::Symbol(crate::symbol!("z")),
            PolyVariable::Symbol(crate::symbol!("x")),
            PolyVariable::Symbol(crate::symbol!("unused")),
            PolyVariable::Symbol(crate::symbol!("y")),
        ]);
        for (left, right, variable, expected) in [
            ("6*x^3+12*x*y+18*y^2", "(y+1)*(10*x^2+20)", 3, "2"),
            ("(y+1)*(6*x^3+12)", "(y+1)*(10*x^2+20)", 3, "2*(y+1)"),
            ("6*z^2*y+12*x*y+18*x^2", "(x+1)*(10*z+20*y)", 1, "2"),
            ("(x+1)*(6*z^2*y+12*y)", "(x+1)*(10*z+20*y)", 1, "2*(x+1)"),
        ] {
            let a = parse!(left).to_polynomial::<_, u32>(&Z, variables.clone());
            let b = parse!(right).to_polynomial::<_, u32>(&Z, variables.clone());
            let expected = parse!(expected).to_polynomial::<_, u32>(&Z, variables.clone());
            assert_eq!(a.multivariate_content_gcd(&b, variable), expected);
            assert_eq!(b.multivariate_content_gcd(&a, variable), expected);
            let field = Zp::new(101);
            let af = a.map_coeff(|c| c.to_finite_field(&field), field.clone());
            let bf = b.map_coeff(|c| c.to_finite_field(&field), field.clone());
            let expected_f = expected
                .map_coeff(|c| c.to_finite_field(&field), field.clone())
                .make_monic();
            assert_eq!(af.multivariate_content_gcd(&bf, variable), expected_f);
            assert_eq!(bf.multivariate_content_gcd(&af, variable), expected_f);
            let a = a.map_coeff(|c| c.to_rational() / Rational::from(35), Q);
            let b = b.map_coeff(|c| c.to_rational() / Rational::from(17), Q);
            let expected = expected.map_coeff(|c| c.to_rational(), Q).make_monic();
            assert_eq!(a.multivariate_content_gcd(&b, variable), expected);
            assert_eq!(b.multivariate_content_gcd(&a, variable), expected);
        }
        // With only one nonzero coefficient polynomial, preserve its original
        // normalization, including when the other input is zero.
        let a = parse!("-6/35*z^2").to_polynomial::<_, u32>(&Q, variables);
        let expected = a.constant(a.coefficients[0].clone());
        assert_eq!(a.multivariate_content_gcd(&a.zero(), 1), expected);
        assert_eq!(a.zero().multivariate_content_gcd(&a, 1), expected);
    }

    #[test]
    fn gcd_trial_division_shape_checks_endpoints_and_leading_faces() {
        let variables = std::sync::Arc::new(vec![
            PolyVariable::Symbol(crate::symbol!("x")),
            PolyVariable::Symbol(crate::symbol!("y")),
            PolyVariable::Symbol(crate::symbol!("z")),
        ]);
        let a = parse!("x^2*y^2+z^2").to_polynomial::<_, u32>(&Q, variables.clone());
        let b = parse!("x^2*y+z^2+z").to_polynomial::<_, u32>(&Q, a.variables().clone());
        let c = parse!("x^2*y^2+x^2*y+y^3+y+1").to_polynomial::<_, u32>(&Q, variables.clone());
        let d = parse!("2*x^2*y+x^2+3*y^2+1").to_polynomial::<_, u32>(&Q, c.variables().clone());
        let allowed = |a: &MultivariatePolynomial<RationalField, u32>,
                       b: &MultivariatePolynomial<RationalField, u32>| {
            let am = GcdInputMetadata::scan(a);
            let bm = GcdInputMetadata::scan(b);
            let vars: Vec<_> = (0..a.nvars())
                .filter(|&v| am.occurs_after_shift(v))
                .collect();
            a.gcd_trial_division_shape_allows(b, &am, &bm, &vec![None; a.nvars()], &vars)
        };
        // The endpoint quotient violates a coordinate bound in the first pair;
        // only the leading face rules out divisibility in the second pair.
        for (a, b) in [(&a, &b), (&c, &d)] {
            assert!(!allowed(a, b));
            assert!(a.try_div(b).is_none());
            assert!(a.gcd(b).is_one());
        }
        let common = parse!("(1+x+y+z)^4").to_polynomial::<_, u32>(&Q, variables);
        for quotient in ["y+1", "y*z+2*y+3*z+1", "x+y+1", "7/13"] {
            let q = parse!(quotient).to_polynomial::<_, u32>(&Q, common.variables().clone());
            let product = &common * &q;
            assert!(allowed(&product, &common));
            assert_eq!(product.try_div(&common), Some(q));
            assert_eq!(product.gcd(&common), common);
        }
    }

    #[test]
    fn gcd_trial_division_screen_preserves_scaled_coordinates() {
        let base = parse!("(1+x^2+y^2+z^2)^5").to_polynomial::<_, u32>(&Q, None);
        assert!(base.nterms() >= 32);
        let parse = |text: &str| parse!(text).to_polynomial::<_, u32>(&Q, base.variables().clone());
        let left_shift = parse("x^4*y^2");
        let right_shift = parse("x^2*y^4");
        let common_shift = parse("x^2*y^2");
        for (left, right, expected) in [
            (&base * &parse("1+x^2"), base.clone(), base.clone()),
            (
                base.clone(),
                base.clone().mul_coeff(Rational::from(2)),
                base.clone(),
            ),
            (
                &base * &parse("1+x^2"),
                &base * &parse("2+y^2"),
                base.clone(),
            ),
            (
                base.clone().add_constant(Rational::one()),
                base.clone().add_constant(Rational::from(2)),
                base.one(),
            ),
        ] {
            let left = (&left * &left_shift).mul_coeff(Rational::from((3, 7)));
            let right = (&right * &right_shift).mul_coeff(Rational::from((-5, 11)));
            let expected = (&expected * &common_shift).make_monic();
            for (a, b) in [(&left, &right), (&right, &left)] {
                let gcd = a.gcd(b);
                assert_eq!(gcd, expected);
                assert_eq!(&gcd * &a.try_div(&gcd).unwrap(), *a);
                assert_eq!(&gcd * &b.try_div(&gcd).unwrap(), *b);
            }
        }
    }

    #[test]
    fn constant_gcd_bounds_preserve_monomial_and_integer_content() {
        let a = parse!("7/13*x^6*y^4*(1+x^2+y^2)")
            .to_polynomial::<_, u32>(&Q, None);
        let b = parse!("-11/17*x^4*y^6*(2+x^2+y^2)")
            .to_polynomial::<_, u32>(&Q, a.variables().clone());
        let expected = parse!("x^4*y^4")
            .to_polynomial::<_, u32>(&Q, a.variables().clone());
        assert_eq!(a.gcd(&b), expected);
        assert_eq!(b.gcd(&a), expected);

        let a = parse!("12*x^6*y^4*(1+x^2+y^2)")
            .to_polynomial::<_, u32>(&Z, None);
        let b = parse!("-18*x^4*y^6*(2+x^2+y^2)")
            .to_polynomial::<_, u32>(&Z, a.variables().clone());
        let expected = parse!("6*x^4*y^4")
            .to_polynomial::<_, u32>(&Z, a.variables().clone());
        assert_eq!(a.gcd(&b), expected);
        assert_eq!(b.gcd(&a), expected);
    }

    #[test]
    fn rational_gcd_bounds_reject_bad_primes_and_preserve_factors() {
        let mut primes = modular_gcd_prime_iterator();
        let prime = Rational::from(Integer::from(next_modular_gcd_prime(
            &mut primes,
            "rational bound test",
        )));
        let common = parse!("x+y+z+1").to_polynomial::<_, u32>(&Q, None);
        let x = parse!("x").to_polynomial::<_, u32>(&Q, common.variables().clone());
        let tail = parse!("y+z+1").to_polynomial::<_, u32>(&Q, common.variables().clone());
        let cofactor = parse!("y+2*z+2")
            .to_polynomial::<_, u32>(&Q, common.variables().clone());
        let other_cofactor = cofactor.clone().add_constant(Rational::one());
        let inverse_prime = Q.inv(&prime);
        // Reject both denominator poles and loss of a variable's leading degree.
        for factor in [
            common.clone(),
            &x.clone().mul_coeff(prime.clone()) + &tail,
            &x.mul_coeff(inverse_prime.clone()) + &tail,
        ] {
            for scale in [Rational::one(), prime.clone(), -inverse_prime.clone()] {
                let a = (&factor * &cofactor).mul_coeff(scale);
                let b = (&factor * &other_cofactor).mul_coeff(Rational::from((3, 7)));
                let vars: Vec<_> = (0..a.nvars()).collect();
                for (a, b) in [(&a, &b), (&b, &a)] {
                    let bounds = <RationalField as PolynomialGCD<u32>>::get_gcd_var_bounds(
                        a, b, &vars,
                    );
                    for &v in &vars {
                        assert!(bounds[v] >= factor.degree(v));
                        assert!(bounds[v] <= a.degree(v).min(b.degree(v)));
                    }
                    let gcd = a.gcd(b);
                    assert_eq!(gcd, factor.clone().make_monic());
                    assert_eq!(&gcd * &a.try_div(&gcd).unwrap(), *a);
                    assert_eq!(&gcd * &b.try_div(&gcd).unwrap(), *b);
                }
            }
        }
        let vars: Vec<_> = (0..common.nvars()).collect();
        let other = common.clone().add_constant(Rational::one());
        let bounds = <RationalField as PolynomialGCD<u32>>::get_gcd_var_bounds(
            &common, &other, &vars,
        );
        assert!(bounds.iter().all(|&d| d == 0));
        assert!(common.gcd(&other).is_one());
    }

    #[test]
    fn grouped_integer_gcd_evaluation_matches_substitution() {
        let variables = vec![
            crate::symbol!("unused"),
            crate::symbol!("x"),
            crate::symbol!("y"),
        ]
        .into_iter()
        .map(Into::into)
        .collect::<Vec<_>>();
        let polynomial = parse!("(1-2*x+3*y)^12*(2^130+7)+(x-y^2)*(1+x+y)^10")
            .to_polynomial::<_, u32>(&Z, Some(variables.into()));
        for weights in [[0, 1, 2], [0, 2, 1], [0, 0, 1], [0, 0, 0]] {
            let mut expected = Integer::zero();
            for term in &polynomial {
                let shift: u64 = term
                    .exponents
                    .iter()
                    .zip(weights)
                    .map(|(&exponent, weight)| u64::from(exponent) * weight)
                    .sum();
                expected += Integer::from(term.coefficient.clone().to_multi_prec() << shift);
            }
            assert_eq!(
                IntegerGcdEvaluation::grouped_value(&polynomial, &weights),
                Some(expected.clone())
            );
            assert_eq!(
                IntegerGcdEvaluation::value(&polynomial, &weights),
                Some(expected)
            );
        }
        let vanishing = parse!("(y-x^2)*(1+x+y)^12")
            .to_polynomial::<_, u32>(&Z, polynomial.variables().clone());
        assert_eq!(
            IntegerGcdEvaluation::grouped_value(&vanishing, &[0, 1, 2]),
            Some(Integer::zero())
        );
        // The bounded workspace declines large gaps; direct evaluation still
        // handles valid shifts, and rejects shifts beyond the shared limit.
        assert!(IntegerGcdEvaluation::grouped_value(&polynomial, &[0, 100, 200]).is_none());
        assert!(IntegerGcdEvaluation::value(&polynomial, &[0, 100, 200]).is_some());
        assert!(IntegerGcdEvaluation::value(&polynomial, &[0, 4096, 4096]).is_none());
        assert!(IntegerGcdEvaluation::value(&polynomial, &[0, u64::MAX, 2]).is_none());
    }

    #[test]
    fn reconstructed_gcd_evaluation_screen_handles_cofactors_and_zero_images() {
        let common = parse!("(1+x+y)^32").to_polynomial::<_, u32>(&Z, None);
        let cofactor = parse!("x-y^2").to_polynomial::<_, u32>(&Z, common.variables().clone());
        let left = &common * &cofactor;
        let right = &common * &(&cofactor + &cofactor.one());
        let screen = IntegerGcdEvaluation::new(&left, &right, &[0, 1]).unwrap();
        assert!(screen.passes(&common, true));
        assert!(screen.passes(&cofactor, false));
        assert!(!screen.passes(&cofactor, true));
        assert!(!screen.passes(&(&common + &common.one()), true));
        assert!(!screen.passes(&common.zero(), true));

        let vanishing = parse!("y-x^2").to_polynomial::<_, u32>(&Z, common.variables().clone());
        let left = &left * &vanishing;
        let right = &right * &vanishing;
        assert!(
            IntegerGcdEvaluation::value(&left, &[1, 2])
                .unwrap()
                .is_zero()
        );
        let screen = IntegerGcdEvaluation::new(&left, &right, &[0, 1]).unwrap();
        assert!(screen.values.iter().any(|value| !value.is_zero()));
        assert!(screen.passes(&(&common * &vanishing), true));
    }

    #[test]
    fn bivariate_gcd_reconstructs_small_cofactors_with_projective_scaling() {
        let common = parse!("(1+x+2*y)^32").to_polynomial::<_, u32>(&Z, None);
        for expression in ["x+2*y+2^90", "x*(1+y)+y+2^90"] {
            let cofactor =
                parse!(expression).to_polynomial::<_, u32>(&Z, common.variables().clone());
            // The two cofactors differ by one and are therefore coprime.
            let left = (&common * &cofactor).mul_coeff(Integer::from(-3));
            let right = (&common * &(&cofactor + &cofactor.one())).mul_coeff(Integer::from(5));
            assert_eq!(left.gcd(&right), common);
            assert_eq!(right.gcd(&left), common);
            for (a, b) in [(&left, &right), (&right, &left)] {
                let (gcd, cofactors) = a.gcd_with_retained_cofactors(b);
                assert_eq!(gcd, common);
                let (a_cofactor, b_cofactor) = cofactors.expect("retain interpolated cofactor");
                assert_eq!(&gcd * &a_cofactor, *a);
                assert_eq!(&gcd * &b_cofactor, *b);
            }
        }
    }

    #[test]
    fn square_derivative_gcd_preserves_content_sign_and_cofactors() {
        let root = parse!("(1+x+y+z)^3*(2+x+2*y+3*z)").to_polynomial::<_, u32>(&Z, None);
        let square = &root * &root;
        let primitive_gcd = parse!("(1+x+y+z)^5*(2+x+2*y+3*z)")
            .to_polynomial::<_, u32>(&Z, root.variables().clone());
        assert!(square.nterms() >= 64);
        assert_eq!(
            square.try_sparse_square_root_with_limit(1 << 16),
            Some(root.clone())
        );
        assert!(square.try_sparse_square_root_with_limit(0).is_none());
        for variable in 0..root.nvars() {
            let a_q = square.map_coeff(|c| Q.div(&c.to_rational(), &Rational::from(7)), Q);
            let b_q = square
                .derivative(variable)
                .map_coeff(|c| Q.div(&c.to_rational(), &Rational::from(-11)), Q);
            let expected_q = primitive_gcd.map_coeff(|c| c.to_rational(), Q).make_monic();
            let negative_a_q = -a_q.clone();
            for (a, b) in [(&a_q, &b_q), (&b_q, &a_q), (&negative_a_q, &b_q)] {
                assert_eq!(
                    <RationalField as PolynomialGCD<u32>>::gcd_with_precontent_plan(
                        a,
                        b,
                        &[],
                        &[],
                        &(0..a.nvars()).map(|v| a.degree(v)).collect::<Vec<_>>(),
                        &(0..b.nvars()).map(|v| b.degree(v)).collect::<Vec<_>>(),
                    ),
                    Some(expected_q.clone())
                );
                assert_eq!(a.gcd(b), expected_q);
            }
            for scale in [-12, 12] {
                let a = square.clone().mul_coeff(Integer::from(scale));
                let b = square.derivative(variable).mul_coeff(Integer::from(-10));
                let expected = primitive_gcd
                    .clone()
                    .mul_coeff(Z.gcd(&a.content(), &b.content()));
                for (a, b) in [(&a, &b), (&b, &a)] {
                    assert_eq!(
                        MultivariatePolynomial::try_square_derivative_gcd(
                            a,
                            b,
                            &polynomial_degrees(a),
                            &polynomial_degrees(b),
                        ),
                        Some(expected.clone())
                    );
                    let (g, cofactors) = a.gcd_with_retained_cofactors(b);
                    assert_eq!(g, expected);
                    let (qa, qb) = cofactors
                        .unwrap_or_else(|| (a.try_div(&g).unwrap(), b.try_div(&g).unwrap()));
                    assert_eq!(&g * &qa, *a);
                    assert_eq!(&g * &qb, *b);
                }
            }
        }
        let not_square = &square + &square.one();
        let derivative = not_square.derivative(0);
        assert!(
            MultivariatePolynomial::try_square_derivative_gcd(
                &not_square,
                &derivative,
                &polynomial_degrees(&not_square),
                &polynomial_degrees(&derivative),
            )
            .is_none()
        );
        assert!(not_square.gcd(&derivative).is_one());
        let unrelated = square.derivative(0) + square.one();
        assert!(
            MultivariatePolynomial::try_square_derivative_gcd(
                &square,
                &unrelated,
                &polynomial_degrees(&square),
                &polynomial_degrees(&unrelated),
            )
            .is_none()
        );
        assert!(square.gcd(&unrelated).is_one());
    }

    #[cfg(feature = "integer-gmp")]
    #[test]
    fn integer_encoded_gcd_division_certifies_signed_quotients() {
        use crate::kernels::DivisionAttempt;
        let divisor = parse!("(1+x-y)^24").to_polynomial::<_, u32>(&Z, None);
        let quotient = parse!("(1-2*x+y)^10*(2^70+3)")
            .to_polynomial::<_, u32>(&Z, divisor.variables().clone());
        for negative_divisor in [false, true] {
            for negative_quotient in [false, true] {
                let divisor = if negative_divisor {
                    -divisor.clone()
                } else {
                    divisor.clone()
                };
                let quotient = if negative_quotient {
                    -quotient.clone()
                } else {
                    quotient.clone()
                };
                let product = &divisor * &quotient;
                match product.try_div_gcd_candidate_encoded(&divisor) {
                    DivisionAttempt::Quotient(q) => assert_eq!(q, quotient),
                    _ => panic!("expected an exact integer-evaluation certificate"),
                }
                match product.divide_gcd_encoded(&divisor, true) {
                    DivisionAttempt::Quotient(q) => assert_eq!(q, quotient),
                    _ => panic!("expected the cofactor of a known exact divisor"),
                }
                assert!(
                    (&product + &product.one())
                        .try_div_gcd_candidate_integer(&divisor)
                        .is_none()
                );
            }
        }
        // fix the variable order, which otherwise depends on which test created x and y first
        let variables = std::sync::Arc::new(vec![
            PolyVariable::Symbol(crate::symbol!("x")),
            PolyVariable::Symbol(crate::symbol!("y")),
        ]);
        let dividend = parse!("x*y+x").to_polynomial::<_, u32>(&Z, variables.clone());
        let divisor = parse!("x+y").to_polynomial::<_, u32>(&Z, variables);
        assert!(matches!(
            dividend.try_div_gcd_candidate_encoded(&divisor),
            DivisionAttempt::Unsupported
        ));
    }

    #[cfg(feature = "integer-gmp")]
    #[test]
    fn symmetric_integer_encoding_checks_overlapping_signed_coefficients() {
        use crate::kernels::DivisionAttempt::*;
        let divisor =
            parse!("(2^40*x^2-(2^39+7)*x+2^38+3)*(y+1)").to_polynomial::<_, u32>(&Z, None);
        let quotient = parse!("12345*x^3-23456*x^2+34567*x-45678+y")
            .to_polynomial::<_, u32>(&Z, divisor.variables().clone());
        for divisor_sign in [-1, 1] {
            for quotient_sign in [-1, 1] {
                let divisor = divisor.clone().mul_coeff(Integer::from(divisor_sign));
                let quotient = quotient.clone().mul_coeff(Integer::from(quotient_sign));
                let product = &divisor * &quotient;
                let encoding = IntegerGcdEncoding::new(&product, &divisor).unwrap();
                for polynomial in [&product, &divisor] {
                    let bits = polynomial
                        .coefficients
                        .iter()
                        .map(Integer::significant_bits)
                        .max()
                        .unwrap();
                    let images = polynomial
                        .pack_gcd_integer_pair(&encoding, 1, bits)
                        .unwrap();
                    for (negative, image) in [(false, images.0), (true, images.1)] {
                        let mut expected = Integer::zero();
                        for term in polynomial {
                            let index = encoding.index(term.exponents);
                            let mut value = Integer::from(
                                term.coefficient.clone().to_multi_prec() << (32 * index),
                            );
                            if negative && index % 2 == 1 {
                                value = -value;
                            }
                            expected += value;
                        }
                        assert_eq!(image, expected);
                    }
                }
                for assume_exact in [false, true] {
                    assert_eq!(
                        product.divide_gcd_encoded_at_width(
                            &divisor,
                            &encoding,
                            1,
                            true,
                            assume_exact
                        ),
                        Quotient(quotient.clone())
                    );
                }
            }
        }
        let polynomial = |expression| {
            parse!(expression).to_polynomial::<_, u32>(&Z, divisor.variables().clone())
        };
        // Integer divisibility at +B alone is insufficient: the decoded
        // quotient carries into x and fails the -B evaluation.
        let carried = polynomial("x+2^32+1");
        let one = carried.one();
        let encoding = IntegerGcdEncoding::new(&carried, &one).unwrap();
        assert_eq!(
            carried.divide_gcd_encoded_at_width(&one, &encoding, 1, true, false),
            Unsupported
        );
        assert_eq!(
            carried.divide_gcd_encoded(&one, false),
            Quotient(carried.clone())
        );
        // Vanishing at both points is insufficient without the coefficient
        // bound: its difference from the divisor vanishes at +/-2^32.
        let collision = polynomial("x^2+x+1-2^64");
        let collision_divisor = polynomial("x+1");
        let encoding = IntegerGcdEncoding::new(&collision, &collision_divisor).unwrap();
        assert_eq!(
            collision.divide_gcd_encoded_at_width(&collision_divisor, &encoding, 1, true, false),
            Unsupported
        );
        let odd = polynomial("x+1");
        let two = polynomial("2");
        let encoding = IntegerGcdEncoding::new(&odd, &two).unwrap();
        assert_eq!(
            odd.divide_gcd_encoded_at_width(&two, &encoding, 1, true, false),
            NotDivisible
        );
    }

    #[test]
    fn gcd_with_zero_is_monic_over_extensions() {
        let field = crate::domains::algebraic::AlgebraicExtension::new(
            parse!("a^3+a+1").to_polynomial::<_, u16>(&Z2, None),
        );
        let monic = parse!("x^2+x+1").to_polynomial::<_, u16>(&field, None);
        let scaled = monic.clone().mul_coeff(field.generator());
        assert_eq!(scaled.univariate_gcd(&scaled.zero()), monic);
        assert_eq!(scaled.zero().univariate_gcd(&scaled), monic);
        assert!(scaled.zero().univariate_gcd(&scaled.zero()).is_zero());
    }

    fn hu_planning_fixture(expression: &str) -> MultivariatePolynomial<IntegerRing, u8> {
        let variables = ["x", "y", "z"]
            .map(|variable| {
                parse!(variable)
                    .to_polynomial::<IntegerRing, u8>(&Z, None)
                    .variables()[0]
                    .clone()
            })
            .to_vec();
        parse!(expression).to_polynomial::<_, u8>(&Z, Some(std::sync::Arc::new(variables)))
    }

    fn hu_bivariate_planning_fixture(expression: &str) -> MultivariatePolynomial<IntegerRing, u8> {
        let variables = ["x", "y", "z", "u", "v"]
            .map(|variable| {
                parse!(variable)
                    .to_polynomial::<IntegerRing, u8>(&Z, None)
                    .variables()[0]
                    .clone()
            })
            .to_vec();
        parse!(expression).to_polynomial::<_, u8>(&Z, Some(std::sync::Arc::new(variables)))
    }

    #[test]
    fn coefficient_row_counter_migrates_without_losing_counts() {
        let mut rows = CoefficientRowCounter::default();
        assert_eq!(rows.increment(0, 4), 1);
        assert_eq!(rows.increment(2, 4), 1);
        assert_eq!(rows.increment(0, 4), 2);
        assert!(rows.sparse.is_none());

        assert_eq!(rows.increment(100, 4), 1);
        assert_eq!(rows.increment(2, 4), 2);
        assert_eq!(rows.increment(100, 4), 2);
        assert_eq!(rows.largest, 2);
        assert!(rows.dense.is_empty());
        assert_eq!(rows.sparse.as_ref().unwrap().len(), 3);
    }

    #[test]
    fn bivariate_hu_pair_selection_prefers_two_low_cost_variables() {
        let variables = [0, 1, 2, 3, 4];
        let cases = [
            (
                [18u8, 17, 20, 18, 15],
                [18u8, 17, 19, 18, 17],
                [1usize, 1, 1, 4, 4],
                [1usize, 1, 1, 2, 1],
                [1, 4],
            ),
            (
                [18u8, 16, 21, 15, 19],
                [17u8, 15, 20, 17, 17],
                [1usize, 2, 3, 2, 2],
                [1usize, 6, 1, 2, 1],
                [1, 3],
            ),
            (
                [18u8, 16, 16, 17, 19],
                [18u8, 14, 16, 17, 19],
                [1usize, 1, 2, 4, 3],
                [1usize, 1, 1, 3, 3],
                [1, 2],
            ),
        ];

        for (left_degrees, right_degrees, left_rows, right_rows, expected) in cases {
            assert_eq!(
                hu_monagan_bivariate_main_variables(
                    &variables,
                    &left_degrees,
                    &right_degrees,
                    &left_rows,
                    &right_rows,
                ),
                Some(expected),
            );
        }
    }

    #[test]
    fn bivariate_hu_planning_rejects_dense_input_boxes() {
        let left = hu_planning_fixture("(1+x+x^2)*(1+y+y^2)*(1+z+z^2)");
        let right = hu_planning_fixture("(1+2*x+3*x^2)*(1+5*y+7*y^2)*(1+11*z+13*z^2)");
        let variables = [0, 1, 2];
        let bounds = [1u8, 1, 1];
        let left_degrees = polynomial_degrees(&left);
        let right_degrees = polynomial_degrees(&right);
        let planning = HuMonaganBivariatePlanningContext::new_with_degrees(
            &left,
            &right,
            &variables,
            &bounds,
            &left_degrees,
            &right_degrees,
        );

        let main_variables = planning.main_variables().unwrap();
        assert_eq!(main_variables, [0, 1]);
        assert!(!planning.is_applicable(main_variables));
        assert!(planning.prepare().is_none());
    }

    #[test]
    fn bivariate_hu_planning_rejects_unbounded_sample_schedule() {
        let left = hu_bivariate_planning_fixture("1+x+y+x*y+z^10+u^10+v^10+z^10*u^10*v^10");
        let right = hu_bivariate_planning_fixture(
            "2+3*x+5*y+7*x*y+11*z^10+13*u^10+17*v^10+19*z^10*u^10*v^10",
        );
        let variables = [0, 1, 2, 3, 4];
        let bounds = [1u8; 5];
        let left_degrees = polynomial_degrees(&left);
        let right_degrees = polynomial_degrees(&right);
        let planning = HuMonaganBivariatePlanningContext::new_with_degrees(
            &left,
            &right,
            &variables,
            &bounds,
            &left_degrees,
            &right_degrees,
        );

        assert_eq!(planning.main_variables(), Some([0, 1]));
        assert!(!planning.is_applicable([0, 1]));
    }

    #[test]
    fn bivariate_hu_planning_rejects_unbalanced_input_supports() {
        let left = hu_bivariate_planning_fixture("1+x+y+x*y+z^10+u^10+v^10+z^10*u^10*v^10+x*z^9");
        let right = hu_bivariate_planning_fixture(
            "2+3*x+5*y+7*x*y+11*z^10+13*u^10+17*v^10+19*z^10*u^10*v^10+23*x*z^9+29*x*u^9+31*y*v^9+37*x*z^8+41*y*u^8+43*x*v^8+47*y*z^7+53*x*u^7+59*y*v^7+61*x*z^6+67*y*u^6",
        );
        let variables = [0, 1, 2, 3, 4];
        let bounds = [1u8; 5];
        let left_degrees = polynomial_degrees(&left);
        let right_degrees = polynomial_degrees(&right);
        let forward = HuMonaganBivariatePlanningContext::new_with_degrees(
            &left,
            &right,
            &variables,
            &bounds,
            &left_degrees,
            &right_degrees,
        );
        let reverse = HuMonaganBivariatePlanningContext::new_with_degrees(
            &right,
            &left,
            &variables,
            &bounds,
            &right_degrees,
            &left_degrees,
        );

        assert_eq!(forward.main_variables(), Some([0, 1]));
        assert_eq!(reverse.main_variables(), Some([0, 1]));
        assert!(!forward.is_applicable([0, 1]));
        assert!(!reverse.is_applicable([0, 1]));
    }

    #[test]
    fn bivariate_hu_planning_rejects_unamortized_image_boxes() {
        let left = hu_bivariate_planning_fixture(
            "(1+x+x^2+x^3+x^4+x^5+x^6+x^7+x^8+x^9)*(1+y+y^2+y^3+y^4+y^5+y^6+y^7+y^8+y^9)*(1+z^20)*(1+u^20)*(1+v^20)",
        );
        let right = hu_bivariate_planning_fixture(
            "(1+2*x+3*x^2+5*x^3+7*x^4+11*x^5+13*x^6+17*x^7+19*x^8+23*x^9)*(1+29*y+31*y^2+37*y^3+41*y^4+43*y^5+47*y^6+53*y^7+59*y^8+61*y^9)*(1+67*z^20)*(1+71*u^20)*(1+73*v^20)",
        );
        let variables = [0, 1, 2, 3, 4];
        let bounds = [1u8; 5];
        let left_degrees = polynomial_degrees(&left);
        let right_degrees = polynomial_degrees(&right);
        let planning = HuMonaganBivariatePlanningContext::new_with_degrees(
            &left,
            &right,
            &variables,
            &bounds,
            &left_degrees,
            &right_degrees,
        );

        assert_eq!(planning.main_variables(), Some([0, 1]));
        assert!(!planning.is_applicable([0, 1]));
    }

    #[test]
    fn bivariate_hu_planning_is_symmetric_for_equal_length_inputs() {
        let left = hu_bivariate_planning_fixture("1+x+y+x*y+z^10+u^10+v^10+z^10*u^10*v^10+x*z^9");
        let right = hu_bivariate_planning_fixture(
            "2+3*x+5*y+7*x*y+11*z^10+13*u^10+17*v^10+19*z^10*u^10*v^10+23*x*z^9",
        );
        let variables = [0, 1, 2, 3, 4];
        let bounds = [1u8, 1, 1, 1, 1];
        let left_degrees = polynomial_degrees(&left);
        let right_degrees = polynomial_degrees(&right);
        let forward = HuMonaganBivariatePlanningContext::new_with_degrees(
            &left,
            &right,
            &variables,
            &bounds,
            &left_degrees,
            &right_degrees,
        );
        let reverse = HuMonaganBivariatePlanningContext::new_with_degrees(
            &right,
            &left,
            &variables,
            &bounds,
            &right_degrees,
            &left_degrees,
        );

        assert_eq!(forward.main_variables(), Some([0, 1]));
        assert_eq!(reverse.main_variables(), Some([0, 1]));
        assert!(forward.is_applicable([0, 1]));
        assert!(reverse.is_applicable([0, 1]));
        assert!(forward.prepare().is_some());
        assert!(reverse.prepare().is_some());
    }

    #[test]
    fn bivariate_hu_planning_is_symmetric_for_unequal_length_inputs() {
        let left = hu_bivariate_planning_fixture("1+x+y+x*y+z^10+u^10+v^10+z^10*u^10*v^10+x*z^9");
        let right = hu_bivariate_planning_fixture(
            "2+3*x+5*y+7*x*y+11*z^6+13*u^6+17*v^6+19*z^6*u^6*v^6+23*z^5*u^4+29*y*u^5",
        );
        let variables = [0, 1, 2, 3, 4];
        let bounds = [1u8; 5];
        let left_degrees = polynomial_degrees(&left);
        let right_degrees = polynomial_degrees(&right);
        let forward = HuMonaganBivariatePlanningContext::new_with_degrees(
            &left,
            &right,
            &variables,
            &bounds,
            &left_degrees,
            &right_degrees,
        )
        .prepare()
        .unwrap();
        let reverse = HuMonaganBivariatePlanningContext::new_with_degrees(
            &right,
            &left,
            &variables,
            &bounds,
            &right_degrees,
            &left_degrees,
        )
        .prepare()
        .unwrap();

        assert_eq!(forward.order, reverse.order);
        assert_eq!(forward.bounds, reverse.bounds);
        assert_eq!(forward.budget, reverse.budget);
        assert_eq!(forward.budget.sample_limit, 18);
        assert_eq!(forward.budget.prime_attempt_limit, 10);
    }

    #[test]
    fn prepared_bivariate_hu_restores_original_coordinates() {
        let mut polynomials = [
            hu_planning_fixture("1+x^2+2*y^2+3*z^2"),
            hu_planning_fixture("1+5*x^3+7*y^3+11*z^3"),
            hu_planning_fixture("1+13*x+17*y+19*z"),
        ];
        MultivariatePolynomial::unify_variables_list(&mut polynomials);
        let [left_cofactor, right_cofactor, common_factor] = polynomials;
        let left = &left_cofactor * &common_factor;
        let right = &right_cofactor * &common_factor;
        let order = smallvec![1usize, 0, 2];
        let prepared = PreparedHuMonaganBivariateGcd {
            left: left.rearrange_impl(&order, false, false),
            right: right.rearrange_impl(&order, false, false),
            bounds: smallvec![1u8, 1, 1],
            order,
            budget: HuMonaganBivariateAutomaticBudget {
                sample_limit: 8,
                prime_attempt_limit: 10,
            },
        };

        assert_eq!(prepared.run(), Some(common_factor));
    }

    #[test]
    fn bounded_bivariate_hu_image_restores_second_variable_content() {
        let mut polynomials = [
            parse!("(x+1)*(y+1)").to_polynomial::<IntegerRing, u32>(&Z, None),
            parse!("x+2*y+3").to_polynomial::<IntegerRing, u32>(&Z, None),
            parse!("2*x+3*y+5").to_polynomial::<IntegerRing, u32>(&Z, None),
        ];
        MultivariatePolynomial::unify_variables_list(&mut polynomials);
        let [common_factor, left_cofactor, right_cofactor] = polynomials;
        let field = Zp::new(577);
        let common_factor = common_factor.map_coeff(
            |coefficient| coefficient.to_finite_field(&field),
            field.clone(),
        );
        let left = (&common_factor
            * &left_cofactor.map_coeff(
                |coefficient| coefficient.to_finite_field(&field),
                field.clone(),
            ))
            .make_monic();
        let right = (&common_factor
            * &right_cofactor.map_coeff(
                |coefficient| coefficient.to_finite_field(&field),
                field.clone(),
            ))
            .make_monic();

        // an unlucky random evaluation point gives no image, and the caller then tries again
        let image = (0..10).find_map(|_| {
            MultivariatePolynomial::<IntegerRing, u8>::hu_monagan_bivariate_image_gcd(
                &left,
                &right,
                (1, 1),
            )
        });
        assert_eq!(image, Some(common_factor.make_monic()));
    }

    #[test]
    fn bivariate_hu_runs_word_width_dispatch_and_crt_images() {
        fn sparse_fixture(
            exponent: u32,
            factor_coefficient: Integer,
            left_coefficient: Integer,
            right_coefficient: Integer,
        ) -> (
            MultivariatePolynomial<IntegerRing, u32>,
            MultivariatePolynomial<IntegerRing, u32>,
            MultivariatePolynomial<IntegerRing, u32>,
        ) {
            let template = parse!("x+y+z+w").to_polynomial::<IntegerRing, u32>(&Z, None);
            let monomial = |coefficient, exponents: [u32; 4]| {
                template.monomial(coefficient, exponents.to_vec())
            };
            let common_factor = template.one()
                + monomial(Integer::one(), [1, 0, 0, 0])
                + monomial(Integer::one(), [0, 1, 0, 0])
                + monomial(factor_coefficient, [0, 0, exponent, exponent]);
            let left_cofactor = template.one() + monomial(left_coefficient, [1, 0, 0, 0]);
            let right_cofactor = template.one() + monomial(right_coefficient, [0, 1, 0, 0]);
            (
                &common_factor * &left_cofactor,
                &common_factor * &right_cofactor,
                common_factor,
            )
        }

        let first_prime_for_radix = |radix: u64| {
            let lower_bound = radix.checked_mul(radix).unwrap().checked_mul(2).unwrap();
            SMOOTH_PRIMES
                .iter()
                .find(|prime| prime.0 >= lower_bound)
                .unwrap()
                .0
        };
        assert!(u32::try_from(first_prime_for_radix(45_000)).is_ok());
        assert!(u32::try_from(first_prime_for_radix(47_000)).is_err());

        for (case_index, (exponent, factor_coefficient, left_coefficient, right_coefficient)) in [
            (44_999, Integer::one(), Integer::from(2), Integer::from(3)),
            (46_999, Integer::one(), Integer::from(2), Integer::from(3)),
            (
                44_999,
                (Integer::one() << 100usize) + Integer::one(),
                (Integer::one() << 100usize) + Integer::from(3),
                (Integer::one() << 100usize) + Integer::from(5),
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let (left, right, expected) = sparse_fixture(
                exponent,
                factor_coefficient,
                left_coefficient,
                right_coefficient,
            );
            let bounds = [1, 1, exponent, exponent];
            assert_eq!(
                left.gcd_hu_monagan_bivariate(&right, &bounds),
                Some(expected)
            );
            if case_index == 0 {
                assert_eq!(
                    left.gcd_hu_monagan_bivariate_with_budget(
                        &right,
                        &bounds,
                        Some(HuMonaganBivariateAutomaticBudget {
                            sample_limit: HU_MONAGAN_BIVARIATE_INITIAL_SAMPLES,
                            prime_attempt_limit: 0,
                        }),
                    ),
                    None
                );
            }
        }
    }

    #[test]
    fn hu_planning_requires_two_sampling_doublings() {
        let left = hu_planning_fixture("1+z+y+y*z^2+y^2*z+y^2*z^3+y^3*z^2+y^3*z^4+x*y^4*z^3");
        let right =
            hu_planning_fixture("1+z+y+y*z^2+y^2*z+y^2*z^3+y^3*z^2+y^3*z^4+x*y^4*z^3+x*z^4");
        let variables = [0, 1, 2];
        let bounds = [1, 4, 4];
        let anchor = HuMonaganAnchor::from_inputs(&left, &right);
        let planning = HuMonaganPlanningContext::new(&left, &right, &variables, &bounds, anchor);

        assert_eq!(anchor, HuMonaganAnchor::Left);
        assert_eq!(planning.maximum_row_supports.as_slice(), [8, 2, 2]);
        assert_eq!(planning.alternative_main_variable(), Some(1));

        let below_threshold = hu_planning_fixture("1+z+y+y*z^2+y^2*z+y^2*z^3+y^3*z^2+x*y^4*z^3");
        let larger = hu_planning_fixture("1+z+y+y*z^2+y^2*z+y^2*z^3+y^3*z^2+x*y^4*z^3+x*z^4");
        let planning = HuMonaganPlanningContext::new(
            &below_threshold,
            &larger,
            &variables,
            &bounds,
            HuMonaganAnchor::Left,
        );
        assert_eq!(planning.maximum_row_supports[0], 7);
        assert_eq!(planning.maximum_row_supports[1], usize::MAX);
        assert_eq!(planning.alternative_main_variable(), None);

        let uniform = hu_planning_fixture("(1+x+x^2)*(1+y+y^2)*(1+z+z^2)");
        let larger = hu_planning_fixture("(1+x+x^2)*(1+y+y^2)*(1+z+z^2)+x^3*y^3*z^3");
        let planning = HuMonaganPlanningContext::new(
            &uniform,
            &larger,
            &variables,
            &bounds,
            HuMonaganAnchor::Left,
        );
        assert_eq!(planning.maximum_row_supports[0], 9);
        assert_eq!(planning.maximum_row_supports[1], usize::MAX);
        assert_eq!(planning.maximum_row_supports[2], usize::MAX);
        assert_eq!(planning.alternative_main_variable(), None);
    }

    #[test]
    fn hu_planning_accounts_for_image_degree_and_kronecker_range() {
        let variables = [0, 1, 2];
        let bounds = [1, 1, 1];

        let high_image_degree = hu_planning_fixture("1+y^30+y^60+y^90+y^120+y^150+y^180+y^210+x*z");
        let larger = hu_planning_fixture("1+y^30+y^60+y^90+y^120+y^150+y^180+y^210+x*z+x*z^2");
        let planning = HuMonaganPlanningContext::new(
            &high_image_degree,
            &larger,
            &variables,
            &bounds,
            HuMonaganAnchor::Left,
        );
        assert_eq!(planning.maximum_row_supports[0], 8);
        assert_eq!(planning.maximum_row_supports[1], usize::MAX);
        assert!(
            hu_monagan_main_image_work(&planning.anchored_degrees, &planning.other_degrees, 1, 2,)
                > planning.main_image_work(0)
        );
        assert!(planning.kronecker_range(1) < planning.kronecker_range(0));
        assert_eq!(planning.alternative_main_variable(), None);

        let larger_kronecker_range = hu_planning_fixture("1+y+y^2+y^3+y^4+y^5+y^6+y^7+x^100*z");
        let larger = hu_planning_fixture("1+y+y^2+y^3+y^4+y^5+y^6+y^7+x^100*z+x^100*z^2");
        let planning = HuMonaganPlanningContext::new(
            &larger_kronecker_range,
            &larger,
            &variables,
            &bounds,
            HuMonaganAnchor::Left,
        );
        assert_eq!(planning.maximum_row_supports[0], 8);
        assert_eq!(planning.maximum_row_supports[1], usize::MAX);
        assert!(
            hu_monagan_main_image_work(&planning.anchored_degrees, &planning.other_degrees, 1, 2,)
                < planning.main_image_work(0)
        );
        assert!(planning.kronecker_range(1) > planning.kronecker_range(0));
        assert_eq!(planning.alternative_main_variable(), None);
    }

    #[test]
    fn hu_planning_preserves_anchor_and_restores_new_main_content() {
        let mut polynomials = [
            hu_planning_fixture("1+z"),
            hu_planning_fixture("1+z+z^2"),
            hu_planning_fixture(
                "(1+z^8)*(1+z+y+y*z^2+y^2*z+y^2*z^3+y^3*z^2+y^3*z^4+x^2*y^4*z^3+x^3*y^4*z^4)",
            ),
        ];
        MultivariatePolynomial::unify_variables_list(&mut polynomials);
        let [left_cofactor, right_cofactor, common_factor] = polynomials;
        let left = &left_cofactor * &common_factor;
        let right = &right_cofactor * &common_factor;
        let variables = [0, 1, 2];
        let bounds = [3, 4, 12];
        let anchor = HuMonaganAnchor::from_inputs(&left, &right);
        assert!(
            variables
                .iter()
                .all(|variable| left.degree(*variable) > 1 && right.degree(*variable) > 1)
        );
        assert!(<IntegerRing as PolynomialGCD<u8>>::heuristic_gcd(&left, &right).is_none());
        assert_eq!(
            HuMonaganAnchor::from_inputs(&right, &left),
            HuMonaganAnchor::Right
        );
        assert_eq!(
            HuMonaganAnchor::from_inputs(&left, &left),
            HuMonaganAnchor::Left
        );
        let planning = HuMonaganPlanningContext::new(&left, &right, &variables, &bounds, anchor);
        let prepared = planning.prepare(1).unwrap();

        assert_eq!(prepared.anchor, anchor);
        assert!(prepared.left.univariate_content(0).is_one());
        assert!(prepared.right.univariate_content(0).is_one());
        assert_eq!(prepared.run(), Some(common_factor.clone()));

        let optimized = <IntegerRing as PolynomialGCD<u8>>::gcd_with_precontent_plan(
            &left,
            &right,
            &variables,
            &bounds,
            &polynomial_degrees(&left),
            &polynomial_degrees(&right),
        );
        assert_eq!(optimized, Some(common_factor.clone()));

        let transform = |mut polynomial: MultivariatePolynomial<IntegerRing, u8>,
                         shift: [u8; 3]| {
            for exponents in polynomial.exponents_iter_mut() {
                for ((exponent, scale), offset) in exponents.iter_mut().zip([2, 3, 2]).zip(shift) {
                    *exponent = *exponent * scale + offset;
                }
            }
            polynomial
        };
        let shifted_left = transform(left, [3, 2, 1]);
        let shifted_right = transform(right, [1, 4, 2]);
        let expected = transform(common_factor, [1, 2, 1]);
        assert_eq!(shifted_left.gcd(&shifted_right), expected);
        assert_eq!(shifted_right.gcd(&shifted_left), expected);
    }

    #[test]
    fn hu_precontent_plan_requires_sparse_interpolation_geometry() {
        let left = hu_planning_fixture("1+z+y+y*z^2+y^2*z+y^2*z^3+y^3*z^2+y^3*z^4+x*y^4*z^3");
        let right =
            hu_planning_fixture("1+z+y+y*z^2+y^2*z+y^2*z^3+y^3*z^2+y^3*z^4+x*y^4*z^3+x*z^4");
        let variables = [0, 1, 2];
        let bounds = [1, 1, 1];
        let anchor = HuMonaganAnchor::from_inputs(&left, &right);
        let left_degrees = polynomial_degrees(&left);
        let right_degrees = polynomial_degrees(&right);
        let planning = HuMonaganPlanningContext::new(&left, &right, &variables, &bounds, anchor);

        assert_eq!(planning.alternative_main_variable(), Some(1));
        assert!(!hu_monagan_plan_is_applicable_with_degrees(
            &left,
            &right,
            &variables,
            &bounds,
            &left_degrees,
        ));
        assert_eq!(
            <IntegerRing as PolynomialGCD<u8>>::gcd_with_precontent_plan(
                &left,
                &right,
                &variables,
                &bounds,
                &left_degrees,
                &right_degrees,
            ),
            None,
        );
    }

    #[test]
    fn dense_univariate_gcd_handles_sparse_images_and_constants() {
        let field = Zp::new(2_147_483_659);
        let factor = parse!("x^7+3*x^4+5*x+2").to_polynomial::<_, u8>(&field, None);
        let left_cofactor =
            parse!("x^5+7*x^2+11").to_polynomial::<_, u8>(&field, factor.variables().clone());
        let right_cofactor =
            parse!("x^4+13*x^3+17").to_polynomial::<_, u8>(&field, factor.variables().clone());
        let left = &factor * &left_cofactor;
        let right = &factor * &right_cofactor;

        assert_eq!(left.univariate_gcd(&right), factor);
        assert_eq!(
            left.univariate_gcd(&left.constant(field.nth(Integer::from(3)))),
            left.one()
        );
        assert_eq!(
            left.constant(field.nth(Integer::from(3)))
                .univariate_gcd(&left.constant(field.nth(Integer::from(5)))),
            left.one()
        );
        assert_eq!(left.zero().univariate_gcd(&left), left);

        let large_gap = parse!("x^100000+x^50000").to_polynomial::<_, u32>(&field, None);
        let monomial =
            parse!("x^75000").to_polynomial::<_, u32>(&field, large_gap.variables().clone());
        let expected =
            parse!("x^50000").to_polynomial::<_, u32>(&field, large_gap.variables().clone());
        assert_eq!(large_gap.univariate_gcd(&monomial), expected);

        let sparse_left =
            parse!("x^100000+1").to_polynomial::<_, u32>(&field, large_gap.variables().clone());
        let sparse_right =
            parse!("x^99999+2").to_polynomial::<_, u32>(&field, large_gap.variables().clone());
        assert!(
            !DenseUnivariateGcdContext::new(&sparse_left, &sparse_right)
                .storage_is_bounded(&sparse_left, &sparse_right)
        );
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

    #[test]
    fn dense_univariate_gcd_is_invariant_under_input_scaling() {
        for prime in [3, 17, 2_147_483_659, 4_294_967_291] {
            let field = Zp::new(prime);
            let common = parse!("2*x^9+3*x^4+5").to_polynomial::<_, u32>(&field, None);
            let cofactor =
                parse!("x^7+2*x^3+x+1").to_polynomial::<_, u32>(&field, common.variables().clone());
            let left = (&common * &cofactor).mul_coeff(field.to_element(prime - 1));
            let right = (&common * &(&cofactor + &cofactor.one())).mul_coeff(field.to_element(2));
            let expected = common.make_monic();
            assert_eq!(left.univariate_gcd(&right), expected);
            assert_eq!(right.univariate_gcd(&left), expected);
        }
    }

    #[test]
    fn shifted_transposed_vandermonde_recovers_coefficients() {
        let field = Zp::new(2_147_483_659);
        let polynomial = parse!("x").to_polynomial::<_, u8>(&field, None);
        assert!(
            polynomial
                .solve_shifted_transposed_vandermonde(&[], &[])
                .is_empty()
        );

        for len in 1..=12 {
            let points = (0..len)
                .map(|index| field.to_element(index as u32 + 2))
                .collect::<Vec<_>>();
            let expected = (0..len)
                .map(|index| field.to_element(if index % 4 == 0 { 0 } else { index as u32 + 11 }))
                .collect::<Vec<_>>();
            let rhs = (0..len)
                .map(|power| {
                    points.iter().zip(&expected).fold(
                        field.zero(),
                        |mut value, (point, coefficient)| {
                            field.add_mul_assign(
                                &mut value,
                                coefficient,
                                &field.pow(point, power as u64 + 1),
                            );
                            value
                        },
                    )
                })
                .collect::<Vec<_>>();

            assert_eq!(
                polynomial.solve_shifted_transposed_vandermonde(&points, &rhs),
                expected
            );
        }
    }

    #[test]
    fn geometric_vandermonde_recovers_full_orbits_and_shifted_nodes() {
        for prime in [101, 2_147_483_659] {
            let field = Zp::new(prime);
            let polynomial = parse!("x").to_polynomial::<_, u8>(&field, None);
            for len in [32, 64, 100, 192]
                .into_iter()
                .filter(|&len| len < prime as usize)
            {
                for offset in [1, 7] {
                    let points = (0..len)
                        .map(|index| {
                            field.mul(
                                &field.to_element(offset),
                                &field.pow(&field.to_element(2), index as u64),
                            )
                        })
                        .collect::<Vec<_>>();
                    let (master, denominators) =
                        polynomial.geometric_vandermonde_factors(&points).unwrap();
                    assert_eq!(master.len(), len + 1);
                    assert!(field.is_one(&master[len]));
                    for (index, point) in points.iter().enumerate() {
                        let value = master
                            .iter()
                            .rev()
                            .fold(field.zero(), |value, coefficient| {
                                field.add(&field.mul(&value, point), coefficient)
                            });
                        assert!(field.is_zero(&value));
                        let mut denominator = point.clone();
                        for (other_index, other) in points.iter().enumerate() {
                            if index != other_index {
                                field.mul_assign(&mut denominator, &field.sub(point, other));
                            }
                        }
                        assert_eq!(denominators[index], denominator);
                    }
                    let expected = (0..len)
                        .map(|index| {
                            field.to_element(if index % 4 == 0 { 0 } else { index as u32 + 11 })
                        })
                        .collect::<Vec<_>>();
                    let rhs = (1..=len)
                        .map(|power| {
                            points.iter().zip(&expected).fold(
                                field.zero(),
                                |mut value, (point, coefficient)| {
                                    field.add_mul_assign(
                                        &mut value,
                                        coefficient,
                                        &field.pow(point, power as u64),
                                    );
                                    value
                                },
                            )
                        })
                        .collect::<Vec<_>>();
                    let numerators = polynomial
                        .geometric_vandermonde_numerators(&points, &rhs, &master)
                        .unwrap();
                    assert_eq!(
                        numerators,
                        expected
                            .iter()
                            .zip(&denominators)
                            .map(|(coefficient, denominator)| field.mul(coefficient, denominator))
                            .collect::<Vec<_>>()
                    );
                    assert_eq!(
                        polynomial.solve_shifted_transposed_vandermonde(&points, &rhs),
                        expected
                    );
                }
            }
            // A nongeometric row and repeated nodes retain the general path.
            let points = (1..=32)
                .map(|index| field.to_element(index))
                .collect::<Vec<_>>();
            assert!(polynomial.geometric_vandermonde_factors(&points).is_none());
            assert!(
                polynomial
                    .geometric_vandermonde_factors(&vec![field.one(); 32])
                    .is_none()
            );
            assert!(
                polynomial
                    .geometric_vandermonde_factors(&vec![field.zero(); 32])
                    .is_none()
            );
        }
    }

    #[test]
    fn geometric_vandermonde_convolution_recovers_word64_coefficients() {
        let prime = ModularGcdPrimeIterator::for_workspace::<u64>()
            .next()
            .unwrap();
        let field = Zp64::new(prime);
        let polynomial = parse!("x").to_polynomial::<_, u16>(&field, None);
        let len = 128;
        let points = (0..len)
            .map(|index| {
                field.mul(
                    &field.to_element(7),
                    &field.pow(&field.to_element(29), index as u64),
                )
            })
            .collect::<Vec<_>>();
        let (master, denominators) = polynomial.geometric_vandermonde_factors(&points).unwrap();
        for zero_rhs in [false, true] {
            let expected = (0..len)
                .map(|index| {
                    field.to_element(if zero_rhs || index % 5 == 0 {
                        0
                    } else {
                        prime - index as u64 - 1
                    })
                })
                .collect::<Vec<_>>();
            let rhs = (1..=len)
                .map(|power| {
                    points.iter().zip(&expected).fold(
                        field.zero(),
                        |mut value, (point, coefficient)| {
                            field.add_mul_assign(
                                &mut value,
                                coefficient,
                                &field.pow(point, power as u64),
                            );
                            value
                        },
                    )
                })
                .collect::<Vec<_>>();
            let numerators = polynomial
                .geometric_vandermonde_numerators(&points, &rhs, &master)
                .unwrap();
            assert_eq!(
                numerators,
                expected
                    .iter()
                    .zip(&denominators)
                    .map(|(coefficient, denominator)| field.mul(coefficient, denominator))
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                polynomial.solve_shifted_transposed_vandermonde(&points, &rhs),
                expected
            );
        }
    }

    #[test]
    fn multiple_scale_interpolation_preserves_sparse_rows_and_cofactors() {
        use crate::symbol;
        use std::sync::Arc;

        let field = Zp::new(101);
        let variables = Arc::new(vec![
            PolyVariable::Symbol(symbol!("x")),
            PolyVariable::Symbol(symbol!("y")),
        ]);
        let common =
            parse!("(y+1)*x^7+(y^2+2)*x^3+y+3").to_polynomial::<_, u32>(&field, variables.clone());
        let cofactor = parse!("(y+1)*x^4+(y+2)*x+y^2+3").to_polynomial::<_, u32>(&field, variables);
        let left = &common * &cofactor;
        let right = &common * &(&cofactor + &cofactor.one());
        for (expected, reconstruct_cofactor) in [(&common, false), (&cofactor, true)] {
            let shape = expected.to_univariate_polynomial_list(0);
            assert!(shape.iter().all(|(row, _)| row.nterms() > 1));
            let mut bounds = [common.degree(0), common.degree(1)];
            let image = MultivariatePolynomial::construct_new_image_multiple_scales(
                &left,
                &right,
                left.degree(0),
                right.degree(0),
                &mut bounds,
                &[1],
                0,
                &shape,
                reconstruct_cofactor,
            )
            .unwrap();
            assert_eq!(image.make_monic(), expected.clone().make_monic());
        }
    }

    #[test]
    fn zippel_shape_index_keeps_large_degree_gaps_sparse() {
        let sparse = ZippelShapeIndex::new([3u32, 1_000_003]);
        assert!(matches!(&sparse, ZippelShapeIndex::Sparse(_)));
        assert_eq!(sparse.get(3), Some(0));
        assert_eq!(sparse.get(1_000_003), Some(1));
        assert_eq!(sparse.get(4), None);

        let dense = ZippelShapeIndex::new([3u32, 5, 6]);
        assert!(matches!(&dense, ZippelShapeIndex::Dense { .. }));
        assert_eq!(dense.get(5), Some(1));
    }

    #[test]
    fn dense_univariate_gcd_selector_rejects_sparse_gap_images() {
        let field = Zp::new(2_147_483_659);
        let sparse_left = parse!("x^260+x^256+1").to_polynomial::<_, u16>(&field, None);
        let sparse_right = parse!("x^259+2*x^128+3")
            .to_polynomial::<_, u16>(&field, sparse_left.variables().clone());
        assert!(
            !DenseUnivariateGcdContext::new(&sparse_left, &sparse_right)
                .storage_is_bounded(&sparse_left, &sparse_right)
        );

        let dense_left =
            parse!("(1+x)^20").to_polynomial::<_, u16>(&field, sparse_left.variables().clone());
        let dense_right =
            parse!("(1+2*x)^18").to_polynomial::<_, u16>(&field, sparse_left.variables().clone());
        assert!(
            DenseUnivariateGcdContext::new(&dense_left, &dense_right)
                .storage_is_bounded(&dense_left, &dense_right)
        );
    }

    #[test]
    fn modular_gcd_primes_start_with_the_workspace_prime() {
        let known_prime = u32::get_large_prime() as u64;
        assert!(Integer::from(known_prime).is_prime(0));
        let mut primes = ModularGcdPrimeIterator::for_workspace::<u32>();
        assert_eq!(primes.next(), Some(known_prime));

        let successor = primes.next().unwrap();
        assert!(successor > known_prime);
        assert!(Integer::from(successor).is_prime(0));

        let u64_lower_bound = u64::get_large_prime();
        let mut u64_primes = ModularGcdPrimeIterator::for_workspace::<u64>();
        let first_u64_prime = u64_primes.next().unwrap();
        assert!(first_u64_prime > u64_lower_bound);
        assert!(Integer::from(first_u64_prime).is_prime(0));
        let successor = u64_primes.next().unwrap();
        assert!(successor > first_u64_prime);
        assert!(Integer::from(successor).is_prime(0));
    }

    #[test]
    fn univariate_modular_gcd_primes_match_dynamic_iterator() {
        assert_eq!(UNIVARIATE_U64_MODULAR_GCD_PRIMES.len(), 32);

        let mut actual = univariate_modular_gcd_prime_iterator();
        let mut expected = PrimeIteratorU64::new(u64::get_large_prime());

        // Compare every fixed prime and the first dynamically discovered fallback.
        for _ in 0..=UNIVARIATE_U64_MODULAR_GCD_PRIMES.len() {
            assert_eq!(actual.next(), expected.next());
        }
    }

    #[cfg(not(feature = "binary_size"))]
    #[test]
    fn zippel_word_selector_uses_high_gamma() {
        let polynomial = parse!("x+1").to_polynomial::<_, u16>(&Z, None);
        let gamma = Integer::from(1) << (U64_ZIPPEL_HEIGHT_BITS as usize - 1);
        assert!(should_use_u64_zippel(&polynomial, &polynomial, &gamma));
    }

    #[cfg(not(feature = "binary_size"))]
    #[test]
    fn zippel_word_selector_uses_two_high_inputs() {
        let coefficient = Integer::from(1) << (U64_ZIPPEL_HEIGHT_BITS as usize - 1);
        let polynomial = parse!(&format!("{coefficient}*x+1")).to_polynomial::<_, u16>(&Z, None);
        assert!(should_use_u64_zippel(
            &polynomial,
            &polynomial,
            &Integer::from(1)
        ));
    }

    #[cfg(not(feature = "binary_size"))]
    #[test]
    fn zippel_word_selector_keeps_one_high_input_on_u32() {
        let coefficient = Integer::from(1) << (U64_ZIPPEL_HEIGHT_BITS as usize - 1);
        let high = parse!(&format!("{coefficient}*x+1")).to_polynomial::<_, u16>(&Z, None);
        let low = parse!("x+1").to_polynomial::<_, u16>(&Z, None);
        assert!(!should_use_u64_zippel(&high, &low, &Integer::from(1)));
        assert!(!should_use_u64_zippel(&low, &high, &Integer::from(1)));
    }

    #[test]
    fn bivariate_gcd_bound_images_preserve_degrees_and_unused_coordinates() {
        let variables = std::sync::Arc::new(vec![
            PolyVariable::Symbol(crate::symbol!("x")),
            PolyVariable::Temporary(0),
            PolyVariable::Symbol(crate::symbol!("y")),
            PolyVariable::Temporary(1),
        ]);
        let field = Zp::new(17);
        let left =
            parse!("(x-1)*y^3+(y-1)*x^2+x+2").to_polynomial::<_, u32>(&field, variables.clone());
        let right =
            parse!("(x-1)*y^2+(y-1)*x^3+3").to_polynomial::<_, u32>(&field, variables.clone());
        for order in [[0, 2], [2, 0]] {
            let mut context = GcdBoundSamplingContext::new(&left, &right, &order).unwrap();
            for v in order {
                context.set_point(v, field.one());
            }
            context.fill_images(&left, true);
            context.fill_images(&right, false);
            assert!(!context.degrees_are_preserved());

            for (v, point) in [(0, 3), (2, 5)] {
                // Exercise powers beyond the cached range without a large fixture.
                context.powers[v].truncate(2);
                context.set_point(v, field.to_element(point));
            }
            context.fill_images(&left, true);
            context.fill_images(&right, false);
            assert!(context.degrees_are_preserved());
            for (image, &v) in order.iter().enumerate() {
                let other = if v == 0 { 2 } else { 0 };
                for (p, rows) in [
                    (&left, &context.left_images),
                    (&right, &context.right_images),
                ] {
                    let mut cache = vec![vec![field.zero(); 4]; p.nvars()];
                    let mut terms = HashMap::default();
                    let reference = p.sample_polynomial(
                        v,
                        &[(other, context.points[other])],
                        &mut cache,
                        &mut terms,
                    );
                    let actual = GcdBoundSamplingContext::image_polynomial(
                        &field,
                        p,
                        v,
                        rows[image].clone(),
                    );
                    assert_eq!(actual, reference);
                }
            }
        }
        let sparse = parse!("x^200+y+1").to_polynomial::<_, u32>(&field, variables);
        assert!(GcdBoundSamplingContext::new(&sparse, &right, &[0, 2]).is_none());
    }

    #[test]
    fn fused_gcd_bound_images_match_per_variable_sampling() {
        fn check_case(
            left_cofactor: &str,
            right_cofactor: &str,
            common_factor: &str,
            variable_order: &[usize],
        ) {
            let mut polynomials = [
                parse!(left_cofactor).to_polynomial::<_, u8>(&Z, None),
                parse!(right_cofactor).to_polynomial::<_, u8>(&Z, None),
                parse!(common_factor).to_polynomial::<_, u8>(&Z, None),
            ];
            MultivariatePolynomial::unify_variables_list(&mut polynomials);
            let [left_cofactor, right_cofactor, common_factor] = polynomials;
            let left = &left_cofactor * &common_factor;
            let right = &right_cofactor * &common_factor;

            let mut primes = modular_gcd_prime_iterator();
            let field =
                ModularGcdField::new(next_modular_gcd_prime(&mut primes, "fused GCD bound test"));
            let left_mod = left.map_coeff(
                |coefficient| coefficient.to_finite_field(&field),
                field.clone(),
            );
            let right_mod = right.map_coeff(
                |coefficient| coefficient.to_finite_field(&field),
                field.clone(),
            );

            let mut context =
                GcdBoundSamplingContext::new(&left_mod, &right_mod, variable_order).unwrap();
            let mut points = vec![field.one(); left_mod.nvars()];
            for (index, variable) in variable_order.iter().enumerate() {
                let point = field.to_element((index as u64 + 101) as ModularGcdFieldWorkspace);
                points[*variable] = point;
                context.set_point(*variable, point);
            }
            context.fill_images(&left_mod, true);
            context.fill_images(&right_mod, false);
            assert!(context.degrees_are_preserved());

            for (image_index, variable) in context.retained_variables.iter().enumerate() {
                let sampled_variables = variable_order
                    .iter()
                    .filter(|sampled_variable| *sampled_variable != variable)
                    .map(|sampled_variable| (*sampled_variable, points[*sampled_variable]))
                    .collect::<Vec<_>>();
                let mut cache = (0..left_mod.nvars())
                    .map(|sampled_variable| {
                        vec![
                            field.zero();
                            min(
                                max(
                                    left_mod.degree(sampled_variable),
                                    right_mod.degree(sampled_variable)
                                )
                                .to_u32() as usize
                                    + 1,
                                POW_CACHE_SIZE
                            )
                        ]
                    })
                    .collect::<Vec<_>>();
                let mut terms =
                    HashMap::with_capacity_and_hasher(INITIAL_POW_MAP_SIZE, Default::default());
                let reference_left = left_mod.sample_polynomial(
                    *variable,
                    &sampled_variables,
                    &mut cache,
                    &mut terms,
                );
                let reference_right = right_mod.sample_polynomial(
                    *variable,
                    &sampled_variables,
                    &mut cache,
                    &mut terms,
                );
                let fused_left = GcdBoundSamplingContext::image_polynomial(
                    &field,
                    &left_mod,
                    *variable,
                    context.left_images[image_index].clone(),
                );
                let fused_right = GcdBoundSamplingContext::image_polynomial(
                    &field,
                    &right_mod,
                    *variable,
                    context.right_images[image_index].clone(),
                );
                assert_eq!(fused_left, reference_left);
                assert_eq!(fused_right, reference_right);
            }

            let fused = context.bounds_from_images(&left_mod, &right_mod);
            for variable in variable_order {
                assert_eq!(fused[*variable], common_factor.degree(*variable));
            }
        }

        check_case("1+x", "2+y", "1+x+y", &[1, 0]);
        check_case(
            "1+2*x1+3*x2^2+5*x3*x4+7*x5^2",
            "2+3*x1^2+5*x2+7*x3^2+11*x4*x5",
            "3+x1+x2*x3+x4^2+x5^3",
            &[4, 0, 3, 1, 2],
        );
        check_case(
            "1+x1+2*x2^2+3*x3*x4+5*x5*x6+7*x7^2+11*x8",
            "2+3*x1*x2+5*x3^2+7*x4+11*x5*x7+13*x6^2+17*x8^2",
            "5+x1*x8+x2*x7+x3*x6+x4*x5",
            &[7, 2, 5, 0, 6, 1, 4, 3],
        );
    }

    #[test]
    fn linear_content_bound_screen_preserves_scalar_and_polynomial_content() {
        let mut polynomials = [
            parse!("y*(1+x+z+w)^9+(1+2*x+3*z+5*w)^9").to_polynomial::<_, u8>(&Z, None),
            parse!("y").to_polynomial::<_, u8>(&Z, None),
            parse!("1+x+z+w").to_polynomial::<_, u8>(&Z, None),
        ];
        MultivariatePolynomial::unify_variables_list(&mut polynomials);
        let [linear, y, common_factor] = polynomials;
        let linear_variable = (0..y.nvars())
            .find(|variable| y.degree(*variable) > 0)
            .unwrap();
        let right = (&y * &linear)
            .add_constant(Integer::one())
            .mul_coeff(Integer::from(15));
        let left = linear.mul_coeff(Integer::from(6));
        let left_metadata = GcdInputMetadata::scan(&left);
        let right_metadata = GcdInputMetadata::scan(&right);
        let base_degrees: SmallVec<[Option<u8>; INLINED_EXPONENTS]> =
            smallvec![Some(1u8); left.nvars()];
        let variables = (0..left.nvars()).collect::<SmallVec<[_; INLINED_EXPONENTS]>>();
        assert_eq!(left_metadata.shifted_degree(linear_variable), 1u8);
        assert!(MultivariatePolynomial::should_screen_before_linear_content(
            &left,
            &right,
            &left_metadata,
            &right_metadata,
            &base_degrees,
            &variables,
        ));
        assert_eq!(left.gcd(&right), left.constant(Integer::from(3)));

        let left_with_factor = &left * &common_factor;
        let right_with_factor = &right * &common_factor;
        assert_eq!(
            left_with_factor.gcd(&right_with_factor),
            common_factor.mul_coeff(Integer::from(3))
        );
    }

    #[test]
    fn constant_linear_content_uses_the_other_scalar_content() {
        let mut polynomials = [
            parse!("6*(y*(1+x)^75+(1+2*x)^75)").to_polynomial::<_, u8>(&Z, None),
            parse!("15*(y*(1+3*x)^75+(1+5*x)^75)").to_polynomial::<_, u8>(&Z, None),
            parse!("y").to_polynomial::<_, u8>(&Z, None),
        ];
        MultivariatePolynomial::unify_variables_list(&mut polynomials);
        let [left, right, y] = polynomials;
        let linear_variable = (0..y.nvars())
            .find(|variable| y.degree(*variable) > 0)
            .unwrap();
        let left_metadata = GcdInputMetadata::scan(&left);
        let right_metadata = GcdInputMetadata::scan(&right);
        let base_degrees: SmallVec<[Option<u8>; INLINED_EXPONENTS]> =
            smallvec![Some(1u8); left.nvars()];
        let variables = (0..left.nvars()).collect::<SmallVec<[_; INLINED_EXPONENTS]>>();

        assert_eq!(variables.len(), 2);
        assert_eq!(left_metadata.shifted_degree(linear_variable), 1u8);
        assert!(
            !MultivariatePolynomial::should_screen_before_linear_content(
                &left,
                &right,
                &left_metadata,
                &right_metadata,
                &base_degrees,
                &variables,
            )
        );
        assert!(<IntegerRing as PolynomialGCD<u8>>::heuristic_gcd(&left, &right).is_none());

        let content = left.univariate_content(linear_variable);
        assert!(content.is_constant());
        assert_eq!(content.get_constant(), Integer::from(6));
        assert_eq!(right.content(), Integer::from(15));
        assert_eq!(left.gcd(&right), left.constant(Integer::from(3)));
    }

    #[test]
    fn integer_gcd_multiple_ignores_zero_entries() {
        let mut polynomials = [
            parse!("0").to_polynomial::<_, u8>(&Z, None),
            parse!("6*(x+1)*(y+1)").to_polynomial::<_, u8>(&Z, None),
            parse!("10*(x+1)*(z+1)").to_polynomial::<_, u8>(&Z, None),
            parse!("2*(x+1)").to_polynomial::<_, u8>(&Z, None),
            parse!("-2*(x+1)").to_polynomial::<_, u8>(&Z, None),
        ];
        MultivariatePolynomial::unify_variables_list(&mut polynomials);
        let [zero, left, right, expected, negative] = polynomials;
        assert_eq!(
            MultivariatePolynomial::gcd_multiple(vec![zero.clone(), left, right]),
            expected.clone()
        );
        assert_eq!(
            MultivariatePolynomial::gcd_multiple(vec![zero.clone(), zero.clone(), zero.clone()]),
            zero.clone()
        );
        assert_eq!(
            MultivariatePolynomial::gcd_multiple(vec![zero, negative]),
            expected
        );

        let zero_with_q_layout = parse!("q").to_polynomial::<_, u8>(&Z, None).zero();
        let negative_with_x_layout = parse!("-6*(x+1)").to_polynomial::<_, u8>(&Z, None);
        let expected_with_x_layout = parse!("6*(x+1)").to_polynomial::<_, u8>(&Z, None);
        let actual =
            MultivariatePolynomial::gcd_multiple(vec![zero_with_q_layout, negative_with_x_layout]);
        assert_eq!(actual.variables(), expected_with_x_layout.variables());
        assert_eq!(actual, expected_with_x_layout);
    }

    #[test]
    fn integer_gcd_multiple_uses_scalar_sparse_pair_certificate() {
        let mut polynomials = [
            parse!("6*(x+1)").to_polynomial::<_, u8>(&Z, None),
            parse!("10*(x+2)").to_polynomial::<_, u8>(&Z, None),
            parse!("14*(1+z+z^2+z^3+z^4+z^5+z^6+z^7+z^8+z^9)").to_polynomial::<_, u8>(&Z, None),
            parse!("15*(1+z+z^2+z^3+z^4+z^5+z^6+z^7+z^8+z^9)").to_polynomial::<_, u8>(&Z, None),
            parse!("2").to_polynomial::<_, u8>(&Z, None),
            parse!("1").to_polynomial::<_, u8>(&Z, None),
        ];
        MultivariatePolynomial::unify_variables_list(&mut polynomials);
        let [
            sparse_left,
            sparse_right,
            dense_even,
            dense_odd,
            expected_even,
            expected_odd,
        ] = polynomials;

        let pair_gcd = sparse_left.gcd(&sparse_right);
        assert!(pair_gcd.is_constant());
        assert_eq!(pair_gcd, sparse_left.constant(Integer::from(2)));
        assert_eq!(
            MultivariatePolynomial::gcd_multiple(vec![
                dense_even,
                sparse_left.clone(),
                sparse_right.clone()
            ]),
            expected_even
        );
        assert_eq!(
            MultivariatePolynomial::gcd_multiple(vec![dense_odd, sparse_left, sparse_right]),
            expected_odd
        );
    }

    #[test]
    fn integer_gcd_multiple_intersects_a_monomial_sparse_pair() {
        let mut polynomials = [
            parse!("6*x*y").to_polynomial::<_, u8>(&Z, None),
            parse!("10*x*(y+1)").to_polynomial::<_, u8>(&Z, None),
            parse!("14*(1+z+z^2+z^3+z^4+z^5+z^6+z^7+z^8+z^9)").to_polynomial::<_, u8>(&Z, None),
            parse!("14*x*(1+z+z^2+z^3+z^4+z^5+z^6+z^7+z^8+z^9)").to_polynomial::<_, u8>(&Z, None),
            parse!("2").to_polynomial::<_, u8>(&Z, None),
            parse!("2*x").to_polynomial::<_, u8>(&Z, None),
        ];
        MultivariatePolynomial::unify_variables_list(&mut polynomials);
        let [
            sparse_left,
            sparse_right,
            dense_scalar,
            dense_monomial,
            expected_scalar,
            expected_monomial,
        ] = polynomials;

        assert_eq!(sparse_left.gcd(&sparse_right), expected_monomial.clone());
        assert_eq!(
            MultivariatePolynomial::gcd_multiple(vec![
                dense_scalar,
                sparse_left.clone(),
                sparse_right.clone()
            ]),
            expected_scalar
        );
        assert_eq!(
            MultivariatePolynomial::gcd_multiple(vec![dense_monomial, sparse_left, sparse_right]),
            expected_monomial
        );
    }

    #[test]
    fn integer_gcd_multiple_probes_a_bounded_sparse_prefix() {
        let mut polynomials = [
            parse!("6*x*(y+1)").to_polynomial::<_, u8>(&Z, None),
            parse!("10*x*(y+1)").to_polynomial::<_, u8>(&Z, None),
            parse!("14*x*(z+1+z^2+z^3)").to_polynomial::<_, u8>(&Z, None),
            parse!("22*(1+w)^31").to_polynomial::<_, u8>(&Z, None),
            parse!("2*x*(y+1)").to_polynomial::<_, u8>(&Z, None),
            parse!("2*x").to_polynomial::<_, u8>(&Z, None),
            parse!("2").to_polynomial::<_, u8>(&Z, None),
        ];
        MultivariatePolynomial::unify_variables_list(&mut polynomials);
        let [
            sparse_left,
            sparse_right,
            next_sparse,
            dense,
            pair_gcd,
            prefix_gcd,
            expected,
        ] = polynomials;

        assert_eq!(sparse_left.gcd(&sparse_right), pair_gcd);
        assert_eq!(pair_gcd.gcd(&next_sparse), prefix_gcd);
        assert_eq!(
            MultivariatePolynomial::gcd_multiple(vec![
                dense,
                next_sparse,
                sparse_left,
                sparse_right
            ]),
            expected
        );
    }

    #[test]
    fn integer_gcd_multiple_rejects_an_accidental_sparse_pair_factor() {
        let mut polynomials = [
            parse!("6*(x+1)*(y+1)").to_polynomial::<_, u8>(&Z, None),
            parse!("10*(x+1)*(y+1)").to_polynomial::<_, u8>(&Z, None),
            parse!("15*(x+1)*(1+z+z^2+z^3+z^4+z^5+z^6+z^7+z^8+z^9)")
                .to_polynomial::<_, u8>(&Z, None),
            parse!("x+1").to_polynomial::<_, u8>(&Z, None),
            parse!("2*(x+1)*(y+1)").to_polynomial::<_, u8>(&Z, None),
        ];
        MultivariatePolynomial::unify_variables_list(&mut polynomials);
        let [sparse_left, sparse_right, dense, expected, accidental] = polynomials;

        let mut supports = [sparse_left.nterms(), sparse_right.nterms(), dense.nterms()];
        supports.sort_unstable_by(|left, right| right.cmp(left));
        assert_eq!(supports, [20, 4, 4]);
        assert!(supports[1].saturating_mul(4) <= supports[0]);
        assert_eq!(sparse_left.gcd(&sparse_right), accidental);

        let accidental_content = accidental.content();
        let primitive_accidental = accidental.div_coeff(&accidental_content);
        assert!(dense.try_div(&primitive_accidental).is_none());
        assert_eq!(
            MultivariatePolynomial::gcd_multiple(vec![dense, sparse_left, sparse_right]),
            expected
        );
    }

    #[test]
    fn integer_gcd_multiple_preserves_an_untouched_variable_layout() {
        let sparse_left = parse!("x+1").to_polynomial::<_, u8>(&Z, None);
        let sparse_right = parse!("x+2").to_polynomial::<_, u8>(&Z, None);
        let dense = parse!("1+z+z^2+z^3+z^4+z^5+z^6+z^7+z^8+z^9").to_polynomial::<_, u8>(&Z, None);
        let expected = sparse_left.gcd(&dense).gcd(&sparse_right);

        assert!(sparse_left.gcd(&sparse_right).is_one());
        assert_eq!([dense.nterms(), sparse_left.nterms()], [10, 2]);
        assert!(sparse_left.nterms().saturating_mul(4) <= dense.nterms());

        let actual = MultivariatePolynomial::gcd_multiple(vec![dense, sparse_left, sparse_right]);
        assert!(actual.is_one());
        assert_eq!(actual.variables(), expected.variables());
        assert_eq!(actual, expected);
    }

    #[test]
    fn gcd_base_degree_scan_handles_mixed_degrees_and_absent_variables() {
        let mut polynomials = [
            parse!("1+x^2*y^3").to_polynomial::<_, u8>(&Z, None),
            parse!("1+x^4+z^5").to_polynomial::<_, u8>(&Z, None),
            parse!("1+y^6+w^7").to_polynomial::<_, u8>(&Z, None),
            parse!("q").to_polynomial::<_, u8>(&Z, None),
        ];
        MultivariatePolynomial::unify_variables_list(&mut polynomials);
        let [common, left_cofactor, right_cofactor, _absent_variable] = polynomials;
        let left = &common * &left_cofactor;
        let right = &common * &right_cofactor;
        assert_eq!(left.gcd(&right), common);

        let mut polynomials = [
            parse!("1+x*y+y*z+z*x").to_polynomial::<_, u8>(&Z, None),
            parse!("1+x^2+y^2+z^2").to_polynomial::<_, u8>(&Z, None),
            parse!("2+x^3+y^3+z^3").to_polynomial::<_, u8>(&Z, None),
        ];
        MultivariatePolynomial::unify_variables_list(&mut polynomials);
        let [common, left_cofactor, right_cofactor] = polynomials;
        let left = &common * &left_cofactor;
        let right = &common * &right_cofactor;
        assert_eq!(left.gcd(&right), common);
    }

    #[test]
    fn gcd_input_metadata_tracks_monomial_shifts() {
        let polynomial = parse!("x^3*y^5*z^2*w^6 + 2*x^7*y^5*w^6 + 3*x^5*y^9*z*w^6")
            .to_polynomial::<_, u16>(&Z, None);
        let metadata = GcdInputMetadata::scan(&polynomial);

        for variable in 0..polynomial.nvars() {
            let (minimum, maximum) = polynomial.degree_bounds(variable);
            assert_eq!(metadata.variables[variable].min_degree, minimum);
            assert_eq!(metadata.variables[variable].max_degree, maximum);
            assert_eq!(metadata.shifted_degree(variable), maximum - minimum);
            assert_eq!(metadata.occurs_after_shift(variable), minimum != maximum);
        }

        let mut shifted = Cow::Owned(polynomial);
        metadata.remove_monomial_shift(&mut shifted);
        for variable in 0..shifted.nvars() {
            assert_eq!(
                shifted.degree_bounds(variable),
                (0, metadata.shifted_degree(variable))
            );
        }
    }

    #[test]
    fn gcd_metadata_preserves_shifts_powers_and_unified_variables() {
        let left = parse!("x^3*y^5*(x^4+y^2+1)*(z+1)").to_polynomial::<_, u16>(&Z, None);
        let right = parse!("x^2*y^7*(x^4+y^2+1)*(w+1)").to_polynomial::<_, u16>(&Z, None);
        let mut expected = parse!("x^2*y^5*(x^4+y^2+1)").to_polynomial::<_, u16>(&Z, None);
        let mut actual = left.gcd(&right);
        actual.unify_variables(&mut expected);

        assert_eq!(actual, expected);
    }

    #[test]
    fn galois_gcd_upgrade_samples_outside_the_prime_subfield() {
        let field = AlgebraicExtension::galois_field(Z2, 2, PolyVariable::Temporary(0));
        let mut factors = [
            parse!("x+y^2+y+1").to_polynomial::<_, u8>(&field, None),
            parse!("x+y+1").to_polynomial::<_, u8>(&field, None),
            parse!("x^2+x+y+1").to_polynomial::<_, u8>(&field, None),
        ];
        MultivariatePolynomial::unify_variables_list(&mut factors);
        let [common, left_cofactor, right_cofactor] = factors;
        let left = &common * &left_cofactor;
        let right = &common * &right_cofactor;

        assert_eq!(left.gcd(&right), common.make_monic());
    }

    #[test]
    fn integer_heuristic_reconstructs_dense_bivariate_gcd() {
        let mut polynomials = [
            parse!("(1+3*x+5*y)^5-1").to_polynomial::<_, u16>(&Z, None),
            parse!("(1-3*x-5*y)^5+1").to_polynomial::<_, u16>(&Z, None),
            parse!("(1+3*x-5*y)^5+3").to_polynomial::<_, u16>(&Z, None),
        ];
        MultivariatePolynomial::unify_variables_list(&mut polynomials);
        let [left_cofactor, right_cofactor, common_factor] = polynomials;
        let left = &left_cofactor * &common_factor;
        let right = &right_cofactor * &common_factor;

        let (actual, actual_left_cofactor, actual_right_cofactor) =
            left.heuristic_gcd(&right).unwrap();
        assert!(actual == common_factor || actual == -common_factor);
        assert_eq!(&actual * &actual_left_cofactor, left);
        assert_eq!(&actual * &actual_right_cofactor, right);
    }

    #[test]
    fn integer_heuristic_uses_univariate_horner_path() {
        let [left_cofactor, right_cofactor, common_factor] = [
            parse!("(1+3*x)^32-1").to_polynomial::<_, u16>(&Z, None),
            parse!("(1-3*x)^32+1").to_polynomial::<_, u16>(&Z, None),
            parse!("(1-3*x)^32+3").to_polynomial::<_, u16>(&Z, None),
        ];
        let left = &left_cofactor * &common_factor;
        let right = &right_cofactor * &common_factor;

        let (actual, actual_left_cofactor, actual_right_cofactor) =
            <IntegerRing as PolynomialGCD<u16>>::heuristic_gcd(&left, &right).unwrap();
        assert!(actual == common_factor || actual == -common_factor.clone());
        assert_eq!(&actual * &actual_left_cofactor, left);
        assert_eq!(&actual * &actual_right_cofactor, right);
        assert_eq!(left.gcd(&right), common_factor);

        let mut inactive_left = left.clone();
        let mut inactive_right = right.clone();
        let mut inactive_expected = common_factor.clone();
        // the inactive variable `y` follows the active variable
        let mut variable_template = parse!("y+1").to_polynomial::<IntegerRing, u16>(
            &Z,
            Some(std::sync::Arc::new(vec![
                common_factor.variables()[0].clone(),
                crate::symbol!("y").into(),
            ])),
        );
        inactive_left.unify_variables(&mut variable_template);
        inactive_right.unify_variables(&mut variable_template);
        inactive_expected.unify_variables(&mut variable_template);
        assert_eq!(inactive_left.nvars(), 2);
        let (inactive_gcd, inactive_left_cofactor, inactive_right_cofactor) =
            <IntegerRing as PolynomialGCD<u16>>::heuristic_gcd(&inactive_left, &inactive_right)
                .unwrap();
        assert_eq!(inactive_gcd, inactive_expected);
        assert_eq!(&inactive_gcd * &inactive_left_cofactor, inactive_left);
        assert_eq!(&inactive_gcd * &inactive_right_cofactor, inactive_right);

        let variables_before_active = std::sync::Arc::new(vec![
            PolyVariable::Temporary(0),
            common_factor.variables()[0].clone(),
        ]);
        let [
            preceding_left_cofactor,
            preceding_right_cofactor,
            preceding_common_factor,
        ] = [
            parse!("(1+3*x)^32-1")
                .to_polynomial::<_, u16>(&Z, Some(variables_before_active.clone())),
            parse!("(1-3*x)^32+1")
                .to_polynomial::<_, u16>(&Z, Some(variables_before_active.clone())),
            parse!("(1-3*x)^32+3").to_polynomial::<_, u16>(&Z, Some(variables_before_active)),
        ];
        let preceding_left = &preceding_left_cofactor * &preceding_common_factor;
        let preceding_right = &preceding_right_cofactor * &preceding_common_factor;
        assert_eq!(preceding_left.degree(0), 0);
        assert_ne!(preceding_left.degree(1), 0);
        let (preceding_gcd, preceding_left_result, preceding_right_result) =
            <IntegerRing as PolynomialGCD<u16>>::heuristic_gcd(&preceding_left, &preceding_right)
                .unwrap();
        assert!(
            preceding_gcd == preceding_common_factor || preceding_gcd == -preceding_common_factor
        );
        assert_eq!(&preceding_gcd * &preceding_left_result, preceding_left);
        assert_eq!(&preceding_gcd * &preceding_right_result, preceding_right);

        let scaled_left = left.mul_coeff(Integer::from(6));
        let scaled_right = right.mul_coeff(Integer::from(10));
        let (scaled_gcd, scaled_left_cofactor, scaled_right_cofactor) =
            <IntegerRing as PolynomialGCD<u16>>::heuristic_gcd(&scaled_left, &scaled_right)
                .unwrap();
        assert_eq!(scaled_gcd, common_factor.mul_coeff(Integer::from(2)));
        assert_eq!(&scaled_gcd * &scaled_left_cofactor, scaled_left);
        assert_eq!(&scaled_gcd * &scaled_right_cofactor, scaled_right);
    }

    #[test]
    fn univariate_integer_gcd_selector_separates_scalar_and_modular_images() {
        let [left_cofactor_32, right_cofactor_32, common_factor_32] = [
            parse!("(1+3*x)^32-1").to_polynomial::<_, u16>(&Z, None),
            parse!("(1-3*x)^32+1").to_polynomial::<_, u16>(&Z, None),
            parse!("(1-3*x)^32+3").to_polynomial::<_, u16>(&Z, None),
        ];
        let left_32 = &left_cofactor_32 * &common_factor_32;
        let right_32 = &right_cofactor_32 * &common_factor_32;
        assert_eq!(
            select_univariate_integer_gcd(
                true,
                estimated_heuristic_gcd_evaluation_bits(&left_32, &right_32),
            ),
            UnivariateIntegerGcdAlgorithm::Scalar,
        );

        let [left_cofactor_48, right_cofactor_48, common_factor_48] = [
            parse!("(1+3*x)^48-1").to_polynomial::<_, u16>(&Z, None),
            parse!("(1-3*x)^48+1").to_polynomial::<_, u16>(&Z, None),
            parse!("(1-3*x)^48+3").to_polynomial::<_, u16>(&Z, None),
        ];
        let left_48 = &left_cofactor_48 * &common_factor_48;
        let right_48 = &right_cofactor_48 * &common_factor_48;
        assert_eq!(
            select_univariate_integer_gcd(
                true,
                estimated_heuristic_gcd_evaluation_bits(&left_48, &right_48),
            ),
            UnivariateIntegerGcdAlgorithm::Modular,
        );
        let (actual_48, left_result_48, right_result_48) =
            <IntegerRing as PolynomialGCD<u16>>::heuristic_gcd(&left_48, &right_48).unwrap();
        assert_eq!(actual_48, common_factor_48);
        assert_eq!(&actual_48 * &left_result_48, left_48);
        assert_eq!(&actual_48 * &right_result_48, right_48);

        // Generated degree-80 factors produce degree-160 inputs, which the scalar heuristic's
        // existing degree gate rejects before considering the evaluation-size estimate.
        let max_deg_left_80 = 2usize * 80 + 1;
        let max_deg_right_80 = max_deg_left_80;
        let num_shared_variables_80 = 1usize;
        let scalar_heuristic_allowed_80 = max_deg_left_80 < 20
            || max_deg_right_80 < 20
            || num_shared_variables_80 < 3 && max_deg_left_80.min(max_deg_right_80) < 150;
        assert_eq!(
            select_univariate_integer_gcd(scalar_heuristic_allowed_80, 0),
            UnivariateIntegerGcdAlgorithm::Modular,
        );
    }

    #[test]
    fn dense_zp64_leading_inverse_matches_field_inverse() {
        for prime in univariate_modular_gcd_prime_iterator()
            .take(UNIVARIATE_U64_MODULAR_GCD_PRIMES.len() + 4)
        {
            let field = Zp64::new(prime);
            let mut residues = vec![1, 2, prime / 2, prime - 2, prime - 1];
            let mut state = prime ^ 0xd1b5_4a32_d192_ed03;
            for _ in 0..512 {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let residue = if state >= prime { state - prime } else { state };
                residues.push(residue.max(1));
            }

            for residue in residues {
                let coefficient = field.to_element(residue);
                let inverse =
                    DenseZp64UnivariateGcdImage::<u16>::inverse_leading(&field, &coefficient);
                assert_eq!(
                    inverse,
                    field.inv(&coefficient),
                    "inverse of {residue} modulo {prime}",
                );
                assert_eq!(
                    field.mul(&coefficient, &inverse),
                    field.one(),
                    "inverse product of {residue} modulo {prime}",
                );
            }
        }
    }

    #[test]
    fn dense_zp64_univariate_gcd_image_matches_monic_field_gcd() {
        let field = Zp64::new(
            ModularGcdPrimeIterator::for_workspace::<u64>()
                .next()
                .unwrap(),
        );
        let [left_cofactor, right_cofactor, common_factor] = [
            parse!("(1-3*x)^11+5").to_polynomial::<_, u16>(&Z, None),
            parse!("(1+5*x)^10+7").to_polynomial::<_, u16>(&Z, None),
            parse!("(1+2*x)^12+3").to_polynomial::<_, u16>(&Z, None),
        ];
        let left = &left_cofactor * &common_factor;
        let right = &right_cofactor * &common_factor;
        let leading = Integer::from(37).to_finite_field(&field);

        let actual = DenseZp64UnivariateGcdImage::new(&right, &left, 0, &field)
            .unwrap()
            .run(leading);
        let left_image = left.map_coeff(
            |coefficient| coefficient.to_finite_field(&field),
            field.clone(),
        );
        let right_image = right.map_coeff(
            |coefficient| coefficient.to_finite_field(&field),
            field.clone(),
        );
        let expected = left_image.univariate_gcd(&right_image).mul_coeff(leading);
        assert_eq!(actual, expected);
        assert_eq!(actual.lcoeff(), leading);
    }

    #[test]
    fn dense_zp64_univariate_gcd_image_handles_inactive_and_sparse_variables() {
        let field = Zp64::new(
            ModularGcdPrimeIterator::for_workspace::<u64>()
                .next()
                .unwrap(),
        );
        let variable_template = parse!("x").to_polynomial::<IntegerRing, u16>(&Z, None);
        let variables = std::sync::Arc::new(vec![
            PolyVariable::Temporary(0),
            variable_template.variables()[0].clone(),
        ]);
        let left = parse!("(x+1)^15*(x+2)^8").to_polynomial::<_, u16>(&Z, Some(variables.clone()));
        let right = parse!("(x+1)^15*(x+3)^7").to_polynomial::<_, u16>(&Z, Some(variables));
        let leading = Integer::from(11).to_finite_field(&field);
        let actual = DenseZp64UnivariateGcdImage::new(&left, &right, 1, &field)
            .unwrap()
            .run(leading);
        let expected = parse!("(x+1)^15")
            .to_polynomial::<_, u16>(&Z, Some(actual.variables().clone()))
            .map_coeff(
                |coefficient| coefficient.to_finite_field(&field),
                field.clone(),
            )
            .mul_coeff(leading);
        assert_eq!(actual, expected);
        assert_eq!(actual.lcoeff(), leading);

        let dropped_leading = parse!("x")
            .to_polynomial::<IntegerRing, u16>(&Z, Some(actual.variables().clone()))
            .mul_coeff(Integer::from(field.get_prime()))
            .add_constant(Integer::one());
        assert!(DenseZp64UnivariateGcdImage::new(&dropped_leading, &left, 1, &field).is_none());

        let sparse_left = parse!("x^100000+1").to_polynomial::<IntegerRing, u32>(&Z, None);
        let sparse_right = parse!("x^99999+2")
            .to_polynomial::<IntegerRing, u32>(&Z, sparse_left.variables().clone());
        assert!(DenseZp64UnivariateGcdImage::new(&sparse_left, &sparse_right, 0, &field).is_none());
    }

    #[test]
    fn modular_univariate_integer_gcd_resets_an_unlucky_first_degree() {
        let first_prime = ModularGcdPrimeIterator::for_workspace::<u64>()
            .next()
            .unwrap();
        let common_factor = parse!("x")
            .to_polynomial::<_, u16>(&Z, None)
            .mul_coeff(Integer::one() << 80usize)
            .add_constant(Integer::from(-1));
        let left_cofactor =
            parse!("5*x+1").to_polynomial::<_, u16>(&Z, common_factor.variables().clone());
        let right_cofactor = left_cofactor
            .clone()
            .add_constant(Integer::from(first_prime));
        let left = &common_factor * &left_cofactor;
        let right = &common_factor * &right_cofactor;

        let context = UnivariateModularGcdContext::new(&left, &right, 0);
        assert!(matches!(
            &context.normalization,
            UnivariateGcdProjectiveNormalization::Constant { .. }
        ));
        let (actual, left_result, right_result) = context.run().unwrap();
        assert_eq!(actual, common_factor);
        assert_eq!(&actual * &left_result, left);
        assert_eq!(&actual * &right_result, right);

        let coprime_right = left_cofactor.clone().add_constant(Integer::from(1));
        let (unit, unit_left_result, unit_right_result) =
            UnivariateModularGcdContext::new(&left_cofactor, &coprime_right, 0)
                .run()
                .unwrap();
        assert_eq!(unit, left_cofactor.one());
        assert_eq!(&unit * &unit_left_result, left_cofactor);
        assert_eq!(&unit * &unit_right_result, coprime_right);
    }

    #[test]
    fn modular_univariate_integer_gcd_uses_leading_coordinate_for_zero_constants() {
        let common_factor = parse!("x").to_polynomial::<_, u16>(&Z, None);
        let left_cofactor =
            parse!("6*x+1").to_polynomial::<_, u16>(&Z, common_factor.variables().clone());
        let right_cofactor =
            parse!("10*x+1").to_polynomial::<_, u16>(&Z, common_factor.variables().clone());
        let left = &common_factor * &left_cofactor;
        let right = &common_factor * &right_cofactor;

        let context = UnivariateModularGcdContext::new(&left, &right, 0);
        assert!(matches!(
            &context.normalization,
            UnivariateGcdProjectiveNormalization::Leading(_)
        ));
        let (actual, left_result, right_result) = context.run().unwrap();
        assert_eq!(actual, common_factor);
        assert_eq!(&actual * &left_result, left);
        assert_eq!(&actual * &right_result, right);
    }

    #[test]
    fn modular_univariate_integer_gcd_screens_reconstructions_at_one() {
        let common_factor = parse!("x+1").to_polynomial::<_, u16>(&Z, None);
        let left_cofactor =
            parse!("x+2").to_polynomial::<_, u16>(&Z, common_factor.variables().clone());
        let right_cofactor =
            parse!("x+3").to_polynomial::<_, u16>(&Z, common_factor.variables().clone());
        let left = &common_factor * &left_cofactor;
        let right = &common_factor * &right_cofactor;
        let context = UnivariateModularGcdContext::new(&left, &right, 0);

        assert!(context.passes_one_evaluation(&common_factor));
        assert!(!context.passes_one_evaluation(&left_cofactor));
        let scalar_only =
            parse!("2*x").to_polynomial::<_, u16>(&Z, common_factor.variables().clone());
        assert!(context.passes_one_evaluation(&scalar_only));
        assert!(left.try_div(&scalar_only).is_none());
        let unit_at_one =
            parse!("x-2").to_polynomial::<_, u16>(&Z, common_factor.variables().clone());
        assert!(context.passes_one_evaluation(&unit_at_one));
        let zero_at_one =
            parse!("x-1").to_polynomial::<_, u16>(&Z, common_factor.variables().clone());
        assert!(!context.passes_one_evaluation(&zero_at_one));

        let zero_input = &zero_at_one * &left_cofactor;
        let zero_context = UnivariateModularGcdContext::new(&zero_input, &zero_input, 0);
        assert!(zero_context.passes_one_evaluation(&zero_at_one));

        let large = Integer::one() << 200usize;
        let large_factor = parse!("x")
            .to_polynomial::<_, u16>(&Z, common_factor.variables().clone())
            .add_constant(large);
        let large_left = &large_factor * &left_cofactor;
        let large_right = &large_factor * &right_cofactor;
        let large_context = UnivariateModularGcdContext::new(&large_left, &large_right, 0);
        assert!(large_context.passes_one_evaluation(&large_factor));
        assert!(!large_context.passes_one_evaluation(&left_cofactor));
    }

    #[test]
    fn modular_univariate_integer_gcd_retains_leading_coordinate_fallback() {
        let leading = Integer::one() << 384usize;
        let constant = Integer::one() << 192usize;
        let common_factor = parse!("x")
            .to_polynomial::<_, u16>(&Z, None)
            .mul_coeff(leading)
            .add_constant(Integer::one());
        let left_cofactor = parse!("x^2+x")
            .to_polynomial::<_, u16>(&Z, common_factor.variables().clone())
            .add_constant(constant.clone());
        let right_cofactor = parse!("x^2+2*x")
            .to_polynomial::<_, u16>(&Z, common_factor.variables().clone())
            .add_constant(constant.clone());
        let left = &common_factor * &left_cofactor;
        let right = &common_factor * &right_cofactor;

        let context = UnivariateModularGcdContext::new(&left, &right, 0);
        assert!(matches!(
            &context.normalization,
            UnivariateGcdProjectiveNormalization::Constant { .. }
        ));

        let mut modulus = Integer::one();
        for prime in univariate_modular_gcd_prime_iterator().take(7) {
            modulus *= prime;
        }
        let constant_reconstruction = common_factor
            .clone()
            .mul_coeff(constant)
            .map_coeff(|coefficient| coefficient.clone().symmetric_mod(&modulus), Z);
        assert!(
            context
                .certified_reconstruction(&constant_reconstruction, 1u16)
                .is_none()
        );
        let leading_reconstruction =
            context.leading_reconstruction(&constant_reconstruction, &modulus);
        assert_eq!(leading_reconstruction, common_factor);
        assert_eq!(
            context
                .certified_reconstruction(&leading_reconstruction, 1u16)
                .unwrap()
                .0,
            common_factor
        );

        let (actual, left_result, right_result) =
            UnivariateModularGcdContext::new(&left, &right, 0)
                .run()
                .unwrap();
        assert_eq!(actual, common_factor);
        assert_eq!(&actual * &left_result, left);
        assert_eq!(&actual * &right_result, right);
    }

    #[test]
    fn modular_univariate_integer_gcd_restores_content_with_an_inactive_variable() {
        let variable_template = parse!("x").to_polynomial::<IntegerRing, u16>(&Z, None);
        let variables = std::sync::Arc::new(vec![
            PolyVariable::Temporary(0),
            variable_template.variables()[0].clone(),
        ]);
        let [left_cofactor, right_cofactor, common_factor] = [
            parse!("(1+3*x)^24-1").to_polynomial::<_, u16>(&Z, Some(variables.clone())),
            parse!("(1-3*x)^24+1").to_polynomial::<_, u16>(&Z, Some(variables.clone())),
            parse!("(1-3*x)^24+3").to_polynomial::<_, u16>(&Z, Some(variables)),
        ];
        let left = (&left_cofactor * &common_factor).mul_coeff(Integer::from(6));
        let right = (&right_cofactor * &common_factor).mul_coeff(Integer::from(10));
        assert_eq!(left.degree(0), 0);
        assert_ne!(left.degree(1), 0);

        let context = UnivariateModularGcdContext::new(&left, &right, 1);
        assert!(matches!(
            &context.normalization,
            UnivariateGcdProjectiveNormalization::Constant { .. }
        ));
        let (actual, left_result, right_result) = context.run().unwrap();
        assert_eq!(actual, common_factor.mul_coeff(Integer::from(2)));
        assert_eq!(&actual * &left_result, left);
        assert_eq!(&actual * &right_result, right);
    }

    #[test]
    fn dense_univariate_integer_division_certificate_matches_generic_division() {
        let variable_template = parse!("x").to_polynomial::<IntegerRing, u16>(&Z, None);
        let variables = std::sync::Arc::new(vec![
            PolyVariable::Temporary(0),
            variable_template.variables()[0].clone(),
        ]);
        let scale = Integer::from(1) << 200usize;
        let divisor = parse!("-2*x^5+3*x^2-7")
            .to_polynomial::<_, u16>(&Z, Some(variables.clone()))
            .mul_coeff(scale);
        let quotient =
            parse!("-5*x^7+11*x^3-13").to_polynomial::<_, u16>(&Z, Some(variables.clone()));
        let dividend = &divisor * &quotient;
        let mut division =
            DenseUnivariateIntegerDivisionContext::new(&divisor, &dividend, &dividend, 1).unwrap();
        let actual = division.try_div(&dividend).unwrap();
        actual.check_consistency();
        assert_eq!(actual, quotient);
        assert_eq!(Some(actual), dividend.try_div(&divisor));

        let leading_inexact_divisor =
            parse!("2*x+1").to_polynomial::<_, u16>(&Z, Some(variables.clone()));
        let leading_inexact_dividend =
            parse!("x^2").to_polynomial::<_, u16>(&Z, Some(variables.clone()));
        let mut leading_inexact = DenseUnivariateIntegerDivisionContext::new(
            &leading_inexact_divisor,
            &leading_inexact_dividend,
            &leading_inexact_dividend,
            1,
        )
        .unwrap();
        assert!(leading_inexact.try_div(&leading_inexact_dividend).is_none());

        let final_remainder_divisor =
            parse!("x+1").to_polynomial::<_, u16>(&Z, Some(variables.clone()));
        let final_remainder_dividend =
            parse!("x^2+1").to_polynomial::<_, u16>(&Z, Some(variables.clone()));
        let mut final_remainder = DenseUnivariateIntegerDivisionContext::new(
            &final_remainder_divisor,
            &final_remainder_dividend,
            &final_remainder_dividend,
            1,
        )
        .unwrap();
        assert!(final_remainder.try_div(&final_remainder_dividend).is_none());

        let sparse_divisor =
            parse!("x^1000+1").to_polynomial::<_, u16>(&Z, Some(variables.clone()));
        let sparse_dividend = &sparse_divisor * &quotient;
        assert!(
            DenseUnivariateIntegerDivisionContext::new(
                &sparse_divisor,
                &sparse_dividend,
                &sparse_dividend,
                1,
            )
            .is_none()
        );

        let off_variable = parse!("y+x+1").to_polynomial::<_, u16>(&Z, None);
        assert!(
            DenseUnivariateIntegerDivisionContext::new(
                &off_variable,
                &off_variable,
                &off_variable,
                0,
            )
            .is_none()
        );
    }

    #[cfg(feature = "integer-gmp")]
    #[test]
    fn balanced_two_ended_integer_division_certificate_checks_full_product() {
        let template = parse!("x").to_polynomial::<IntegerRing, u16>(&Z, None);
        let dense_polynomial = |degree: usize, salt: usize| {
            let mut polynomial = template.zero_with_capacity(degree + 1);
            let mut exponents = vec![0u16];
            for term_degree in 0..=degree {
                exponents[0] = term_degree as u16;
                let magnitude = 1 + (term_degree * (salt + 2) + salt) % 17;
                let coefficient = if salt % 2 == 0 {
                    magnitude as i64
                } else {
                    -(magnitude as i64)
                };
                polynomial.append_monomial_back(Integer::from(coefficient), &exponents);
            }
            polynomial
        };

        for divisor_degree in [63, 64] {
            let divisor = dense_polynomial(divisor_degree, 1);
            let mut quotient = dense_polynomial(divisor_degree, 4);
            if divisor_degree == 64 {
                let constant = quotient.get_constant();
                quotient = quotient.add_constant(-constant);
            }
            let dividend = &divisor * &quotient;
            let mut division =
                DenseUnivariateIntegerDivisionContext::new(&divisor, &dividend, &dividend, 0)
                    .unwrap();

            match division.try_div_balanced_two_ended(&dividend) {
                DenseUnivariateCheckedDivision::Exact(actual) => assert_eq!(actual, quotient),
                DenseUnivariateCheckedDivision::Unavailable => {
                    panic!("the dense balanced division must use the checked split")
                }
                DenseUnivariateCheckedDivision::Inexact => {
                    panic!("an exact dense balanced division was rejected")
                }
            }

            let inexact_dividend = dividend.clone().add_constant(Integer::one());
            let mut inexact = DenseUnivariateIntegerDivisionContext::new(
                &divisor,
                &inexact_dividend,
                &inexact_dividend,
                0,
            )
            .unwrap();
            assert!(matches!(
                inexact.try_div_balanced_two_ended(&inexact_dividend),
                DenseUnivariateCheckedDivision::Inexact
            ));
            assert!(inexact.try_div(&inexact_dividend).is_none());

            if divisor_degree == 63 {
                let mut middle_inexact_dividend = dividend.clone();
                *middle_inexact_dividend
                    .coefficients
                    .get_mut(divisor_degree)
                    .unwrap() += 1;
                let mut middle_inexact = DenseUnivariateIntegerDivisionContext::new(
                    &divisor,
                    &middle_inexact_dividend,
                    &middle_inexact_dividend,
                    0,
                )
                .unwrap();
                assert!(matches!(
                    middle_inexact.try_div_balanced_two_ended(&middle_inexact_dividend),
                    DenseUnivariateCheckedDivision::Inexact
                ));

                let mut leading_inexact_dividend = dividend.clone();
                *leading_inexact_dividend.coefficients.last_mut().unwrap() += 1;
                let mut leading_inexact = DenseUnivariateIntegerDivisionContext::new(
                    &divisor,
                    &leading_inexact_dividend,
                    &leading_inexact_dividend,
                    0,
                )
                .unwrap();
                assert!(matches!(
                    leading_inexact.try_div_balanced_two_ended(&leading_inexact_dividend),
                    DenseUnivariateCheckedDivision::Inexact
                ));
            }
        }

        let near_balanced_divisor = dense_polynomial(64, 3);
        let near_balanced_quotient = dense_polynomial(63, 6);
        let near_balanced_dividend = &near_balanced_divisor * &near_balanced_quotient;
        let mut near_balanced = DenseUnivariateIntegerDivisionContext::new(
            &near_balanced_divisor,
            &near_balanced_dividend,
            &near_balanced_dividend,
            0,
        )
        .unwrap();
        match near_balanced.try_div_balanced_two_ended(&near_balanced_dividend) {
            DenseUnivariateCheckedDivision::Exact(actual) => {
                assert_eq!(actual, near_balanced_quotient)
            }
            DenseUnivariateCheckedDivision::Unavailable => {
                panic!("the near-balanced division must use the two-ended certificate")
            }
            DenseUnivariateCheckedDivision::Inexact => {
                panic!("an exact near-balanced division was rejected")
            }
        }

        let mut near_balanced_inexact_dividend = near_balanced_dividend.clone();
        *near_balanced_inexact_dividend
            .coefficients
            .get_mut(near_balanced_divisor.degree(0).to_u32() as usize)
            .unwrap() += 1;
        let mut near_balanced_inexact = DenseUnivariateIntegerDivisionContext::new(
            &near_balanced_divisor,
            &near_balanced_inexact_dividend,
            &near_balanced_inexact_dividend,
            0,
        )
        .unwrap();
        assert!(matches!(
            near_balanced_inexact.try_div_balanced_two_ended(&near_balanced_inexact_dividend),
            DenseUnivariateCheckedDivision::Inexact
        ));
        assert!(
            near_balanced_inexact
                .try_div(&near_balanced_inexact_dividend)
                .is_none()
        );

        let narrower_quotient = dense_polynomial(62, 7);
        let narrower_dividend = &near_balanced_divisor * &narrower_quotient;
        let mut narrower = DenseUnivariateIntegerDivisionContext::new(
            &near_balanced_divisor,
            &narrower_dividend,
            &narrower_dividend,
            0,
        )
        .unwrap();
        assert!(matches!(
            narrower.try_div_balanced_two_ended(&narrower_dividend),
            DenseUnivariateCheckedDivision::Unavailable
        ));
        assert_eq!(
            narrower.try_div(&narrower_dividend),
            Some(narrower_quotient)
        );

        let short_divisor = dense_polynomial(62, 2);
        let short_quotient = dense_polynomial(62, 5);
        let short_dividend = &short_divisor * &short_quotient;
        let mut short = DenseUnivariateIntegerDivisionContext::new(
            &short_divisor,
            &short_dividend,
            &short_dividend,
            0,
        )
        .unwrap();
        assert!(matches!(
            short.try_div_balanced_two_ended(&short_dividend),
            DenseUnivariateCheckedDivision::Unavailable
        ));
        assert_eq!(short.try_div(&short_dividend).unwrap(), short_quotient);

        let sparse_divisor = dense_polynomial(63, 1);
        let mut sparse_quotient = template.zero_with_capacity(1);
        sparse_quotient.append_monomial_back(Integer::from(7), &[63u16]);
        let sparse_dividend = &sparse_divisor * &sparse_quotient;
        let mut sparse = DenseUnivariateIntegerDivisionContext::new(
            &sparse_divisor,
            &sparse_dividend,
            &sparse_dividend,
            0,
        )
        .unwrap();
        assert!(matches!(
            sparse.try_div_balanced_two_ended(&sparse_dividend),
            DenseUnivariateCheckedDivision::Unavailable
        ));
        assert_eq!(sparse.try_div(&sparse_dividend).unwrap(), sparse_quotient);

        let large_scale = (Integer::one() << 200usize) + Integer::from(37);
        let large_divisor = dense_polynomial(63, 3).mul_coeff(large_scale);
        let large_quotient = dense_polynomial(63, 2);
        let large_dividend = &large_divisor * &large_quotient;
        let mut large = DenseUnivariateIntegerDivisionContext::new(
            &large_divisor,
            &large_dividend,
            &large_dividend,
            0,
        )
        .unwrap();
        match large.try_div_balanced_two_ended(&large_dividend) {
            DenseUnivariateCheckedDivision::Exact(actual) => assert_eq!(actual, large_quotient),
            DenseUnivariateCheckedDivision::Unavailable => {
                panic!("the GMP-backed balanced division must use the two-ended certificate")
            }
            DenseUnivariateCheckedDivision::Inexact => {
                panic!("an exact GMP-backed balanced division was rejected")
            }
        }
    }

    #[test]
    fn hu_monagan_prime_bound_combines_interpolation_and_coefficient_bounds() {
        assert_eq!(
            hu_monagan_prime_lower_bound(100, 1, &Integer::from(500)),
            500
        );
        assert_eq!(
            hu_monagan_prime_lower_bound(1_000, 1, &Integer::from(500)),
            2_000
        );

        // This height still needs no larger prime than the interpolation
        // lattice because eight small images already cover its bits.
        assert_eq!(
            hu_monagan_prime_lower_bound(1_000, 1, &Integer::from(1u64 << 32)),
            2_000
        );
        assert_eq!(
            hu_monagan_prime_lower_bound(1_000, 1, &(Integer::one() << 255usize)),
            1u64 << 32
        );
        assert_eq!(
            hu_monagan_prime_lower_bound(1_000, 1, &(Integer::one() << 1023usize)),
            1u64 << 63
        );
        assert_eq!(
            hu_monagan_prime_lower_bound(u64::MAX, 1, &Integer::from(1)),
            u64::MAX
        );
    }

    #[test]
    fn hu_geometric_term_setup_falls_back_beyond_the_power_cache() {
        let field = Zp64::new(1_088_391_169);
        // fix the variable order, which otherwise depends on which test created x and y first
        let variables = std::sync::Arc::new(vec![
            PolyVariable::Symbol(crate::symbol!("x")),
            PolyVariable::Symbol(crate::symbol!("y")),
        ]);
        let integer_polynomial =
            parse!("3*x+5*x*y^1001+7*x^2*y^17").to_polynomial::<_, u16>(&Z, variables);
        assert_eq!(integer_polynomial.degree(1), 1001);
        let polynomial = integer_polynomial.map_coeff(
            |coefficient| coefficient.to_finite_field(&field),
            field.clone(),
        );
        let term_base = field.to_element(7);
        let shifted_base = field.pow(&term_base, 19);

        // A one-element table contains only x^0 and forces every positive exponent through the
        // same direct-power fallback used beyond POW_CACHE_SIZE.
        let (_, ratios, current) = MultivariatePolynomial::<IntegerRing, u16>::evaluate_terms(
            &field,
            &polynomial,
            &[term_base],
            &[shifted_base],
            &[vec![field.one()]],
            &[vec![field.one()]],
        );

        for (((exponents, coefficient), ratio), current) in polynomial
            .exponents
            .chunks(polynomial.nvars())
            .zip(&polynomial.coefficients)
            .zip(&ratios)
            .zip(&current)
        {
            let exponent = exponents[1].to_u32() as u64;
            assert_eq!(*ratio, field.pow(&term_base, exponent));
            assert_eq!(
                *current,
                field.mul(coefficient, &field.pow(&shifted_base, exponent))
            );
        }
    }

    #[test]
    fn hu_monagan_kronecker_map_decodes_u64_exponents() {
        let map = HuMonaganKroneckerMap::new(&[0, 24, 24, 24, 24, 24, 24, 24], 1).unwrap();
        assert_eq!(map.powers().last(), Some(&4_586_471_424));
        assert_eq!(map.range(), 4_586_471_424);
        assert!(map.range() > u32::MAX as u64);

        let expected = [0u16, 23, 7, 0, 19, 3, 11, 5];
        let encoded = expected
            .iter()
            .skip(1)
            .zip(std::iter::once(1u64).chain(map.powers().iter().copied()))
            .map(|(exponent, power)| *exponent as u64 * power)
            .sum();
        let mut decoded = [0u16; 8];
        map.decode(encoded, &mut decoded).unwrap();
        assert_eq!(decoded, expected);
        assert!(map.decode(map.range(), &mut decoded).is_none());
    }

    #[test]
    fn hu_monagan_kronecker_map_rejects_invalid_ranges() {
        assert!(HuMonaganKroneckerMap::new(&[0, u32::MAX, u32::MAX, 2], 1).is_none());
        assert!(HuMonaganKroneckerMap::new(&[0, 2, 0, 3], 1).is_none());
        assert!(HuMonaganKroneckerMap::new(&[2, 3], 3).is_none());
    }

    #[test]
    fn hu_monagan_interpolation_accepts_roots_that_sum_to_zero() {
        // With p = 577 and generator 5, 5^0 + 5^12 + 5^20 = 0 (mod p), so the row
        // of y^0, y^12 and y^20 has a recurrence whose first coefficient vanishes.
        let (prime, generator, totient_exponents) = SMOOTH_PRIMES[0];
        assert_eq!((prime, generator), (577, 5));
        let field = Zp64::new(prime);
        let alpha = field.to_element(generator as u64);
        let totient_primes = SMOOTH_PRIME_BASE
            .iter()
            .zip(totient_exponents)
            .filter(|(_, e)| *e > 0)
            .map(|(p, e)| (*p, e as u32))
            .collect::<Vec<_>>();
        let discrete_log_context =
            Zp64DiscreteLogContext::new(&field, &alpha, prime - 1, &totient_primes);
        let kronecker = HuMonaganKroneckerMap::new(&[0, 21], 1).unwrap();

        let variables = std::sync::Arc::new(vec![
            PolyVariable::Symbol(crate::symbol!("x")),
            PolyVariable::Symbol(crate::symbol!("y")),
        ]);
        let expected = parse!("3+5*y^12+7*y^20").to_polynomial::<_, u16>(&field, variables.clone());
        let sample_points = (1..=10).map(|k| field.pow(&alpha, k)).collect::<Vec<_>>();
        let images = sample_points
            .iter()
            .map(|s| expected.constant(expected.replace_all(&[field.one(), *s])))
            .collect::<Vec<_>>();

        let interpolated =
            MultivariatePolynomial::<IntegerRing, u16>::hu_monagan_sparse_interpolate(
                &field,
                &images,
                &sample_points,
                &alpha,
                &discrete_log_context,
                &kronecker,
                0,
            );
        assert_eq!(interpolated, Some(expected));
    }

    #[test]
    fn hu_monagan_large_kronecker_exponents() {
        let map = HuMonaganKroneckerMap::new(&[0, 261, 261, 261, 261, 261, 261, 261], 1).unwrap();
        assert_eq!(map.range(), 82_505_623_639_781_421);

        let mut polynomials = [
            parse!("1+x1+2*x2+3*x3+4*x4+5*x5+6*x6+7*x7+8*x8").to_polynomial::<_, u16>(&Z, None),
            parse!("1-x1+2*x2-3*x3+4*x4-5*x5+6*x6-7*x7+8*x8").to_polynomial::<_, u16>(&Z, None),
            parse!("1+x1^256+2*x2^256+3*x3^256+5*x4^256+7*x5^256+11*x6^256+13*x7^256+17*x8^256")
                .to_polynomial::<_, u16>(&Z, None),
        ];
        MultivariatePolynomial::unify_variables_list(&mut polynomials);
        let [a, b, gcd] = polynomials;
        let ag = &a * &gcd;
        let bg = &b * &gcd;
        let bounds = (0..gcd.nvars())
            .map(|variable| gcd.degree(variable))
            .collect::<Vec<_>>();

        assert_eq!(ag.gcd_hu_monagan(&bg, &bounds), Some(gcd));
    }

    #[test]
    fn projective_integer_gcd_reconstruction_with_large_coefficients() {
        use crate::symbol;
        use std::sync::Arc;
        // The private reconstruction entry point requires lexicographic order
        // with primitive inputs in the first variable. Fix the map explicitly
        // so concurrent symbol registration cannot put z first.
        let variables = Arc::new(vec![
            PolyVariable::Symbol(symbol!("x")),
            PolyVariable::Symbol(symbol!("y")),
            PolyVariable::Symbol(symbol!("z")),
        ]);
        let cofactors = [
            parse!("(1+x+y+z)^3-1").to_polynomial::<_, u16>(&Z, Some(variables.clone())),
            parse!("(2+x-y+2*z)^3+1").to_polynomial::<_, u16>(&Z, Some(variables.clone())),
        ];
        let gcds = [
            // A small constant pivot lets projective reconstruction stop after roughly the
            // coefficient height instead of twice that height.
            parse!(
                "3+100000000000000000000000000000000000000000000000000000000007*x^2\
                 -100000000000000000000000000000000000000000000000000000000009*x*y\
                 +100000000000000000000000000000000000000000000000000000000033*y^2+5*z^2"
            )
            .to_polynomial::<_, u16>(&Z, Some(variables.clone())),
            // Exercise the minimum-total-degree fallback when no constant term is present.
            parse!(
                "100000000000000000000000000000000000000000000000000000000007*x^2\
                 -100000000000000000000000000000000000000000000000000000000009*x*y\
                 +100000000000000000000000000000000000000000000000000000000033*y^2+5*z^2"
            )
            .to_polynomial::<_, u16>(&Z, Some(variables.clone())),
            // The selected probe reconstructs 3/6 = 1/2, while another coefficient needs the
            // denominator 3. The common-denominator lift must fail safely before full MQR returns
            // the primitive polynomial.
            parse!("2*x^2+3*y+6").to_polynomial::<_, u16>(&Z, Some(variables.clone())),
        ];

        for gcd in gcds {
            let mut polynomials = [cofactors[0].clone(), cofactors[1].clone(), gcd];
            MultivariatePolynomial::unify_variables_list(&mut polynomials);
            let [a, b, gcd] = polynomials;
            let ag = &a * &gcd;
            let bg = &b * &gcd;
            let vars = (0..gcd.nvars()).collect::<Vec<_>>();
            let mut bounds = (0..gcd.nvars())
                .map(|variable| gcd.degree(variable))
                .collect::<Vec<_>>();
            let mut tight_bounds = bounds.clone();
            let gamma = Z.gcd(&ag.lcoeff_varorder(&vars), &bg.lcoeff_varorder(&vars));

            let reconstructed = MultivariatePolynomial::gcd_zippel::<u32>(
                &ag,
                &bg,
                &vars,
                &mut bounds,
                &mut tight_bounds,
                &gamma,
                None,
            );
            assert_eq!(reconstructed, gcd);
        }
    }

    #[test]
    fn heuristic_gcd_cofactors_restore_shifts_deflation_and_normalization() {
        use crate::symbol;
        use std::sync::Arc;

        let variables = Arc::new(vec![
            PolyVariable::Symbol(symbol!("x")),
            PolyVariable::Symbol(symbol!("unused")),
            PolyVariable::Symbol(symbol!("y")),
        ]);
        let common = parse!("3*(y^3-x^4+3)^3").to_polynomial::<_, u32>(&Z, variables.clone());
        let left_factor =
            parse!("-2*x^6*y^9*(1+x^2+y^3)^2").to_polynomial::<_, u32>(&Z, variables.clone());
        let right_factor =
            parse!("5*x^10*y^3*(2+x^2+y^3)^2").to_polynomial::<_, u32>(&Z, variables.clone());
        let expected = parse!("-x^6*y^3").to_polynomial::<_, u32>(&Z, variables) * &common;
        let left = left_factor * &common;
        let right = right_factor * &common;
        for (a, b) in [(&left, &right), (&right, &left)] {
            let (gcd, cofactors) = a.gcd_with_retained_cofactors(b);
            assert_eq!(gcd, expected);
            let (a_cofactor, b_cofactor) = cofactors.expect("heuristic retains its cofactors");
            assert_eq!(&gcd * &a_cofactor, *a);
            assert_eq!(&gcd * &b_cofactor, *b);
            assert_eq!(a_cofactor.variables(), a.variables());
            assert_eq!(b_cofactor.variables(), b.variables());
        }
    }

    #[test]
    fn gcd_cofactors_restore_content_shifts_deflation_and_variable_order() {
        use crate::symbol;
        use std::sync::Arc;

        let variables = Arc::new(vec![
            PolyVariable::Symbol(symbol!("x")),
            PolyVariable::Symbol(symbol!("unused")),
            PolyVariable::Symbol(symbol!("y")),
        ]);
        let common = parse!("(y^3-x^4+3)^17+2^50").to_polynomial::<_, u32>(&Z, variables.clone());
        let left_factor = parse!("-6*x^6*y^9*(x^2-1)*(x^2+2)*(1+x^2+y^3)^5")
            .to_polynomial::<_, u32>(&Z, variables.clone());
        let right_factor = parse!("15*x^10*y^3*(x^2-1)*(x^2+3)*(2+x^2+y^3)^6")
            .to_polynomial::<_, u32>(&Z, variables.clone());
        let expected =
            parse!("-3*x^6*y^3*(x^2-1)").to_polynomial::<_, u32>(&Z, variables.clone()) * &common;
        let left = left_factor * &common;
        let right = right_factor * &common;
        for (a, b) in [(&left, &right), (&right, &left)] {
            let (gcd, cofactors) = a.gcd_with_retained_cofactors(b);
            assert_eq!(gcd, expected);
            let (a_cofactor, b_cofactor) = cofactors.expect("modular GCD retains its cofactors");
            assert_eq!(&gcd * &a_cofactor, *a);
            assert_eq!(&gcd * &b_cofactor, *b);
        }
    }

    #[test]
    fn dense_projective_gcd_with_large_constant_and_small_boundary_coefficients() {
        let mut inputs = [
            parse!("(3+2*x+5*y)^32+2^70").to_polynomial::<_, u16>(&Z, None),
            parse!("(1+x+y)^24").to_polynomial::<_, u16>(&Z, None),
            parse!("(2+x+y)^24").to_polynomial::<_, u16>(&Z, None),
        ];
        MultivariatePolynomial::unify_variables_list(&mut inputs);
        let [gcd, a, b] = inputs;
        let left = &gcd * &a;
        let right = &gcd * &b;
        assert_eq!(left.gcd(&right), gcd);
        assert_eq!((-right).gcd(&left), gcd);
    }

    /// Check that `gcd_with_cofactors` and its variants agree with `gcd` and return
    /// exact cofactors.
    fn assert_gcd_with_cofactors<R: EuclideanDomain + PolynomialGCD<E>, E: PositiveExponent>(
        a: &MultivariatePolynomial<R, E>,
        b: &MultivariatePolynomial<R, E>,
    ) -> MultivariatePolynomial<R, E> {
        let expected = a.gcd(b);
        let (g, qa, qb) = a.gcd_with_cofactors(b);
        assert_eq!(g, expected);
        assert_eq!(&g * &qa, *a);
        assert_eq!(&g * &qb, *b);

        let (g_cow, qa_cow, qb_cow) = a.gcd_with_cofactors_cow(b);
        assert_eq!(g_cow, expected);
        assert_eq!(*qa_cow, qa);
        assert_eq!(*qb_cow, qb);
        if g.is_one() {
            assert!(matches!(qa_cow, Cow::Borrowed(_)));
            assert!(matches!(qb_cow, Cow::Borrowed(_)));
        }

        let (g_owned, qa_owned, qb_owned) = a.clone().into_gcd_with_cofactors(b.clone());
        assert_eq!(g_owned, expected);
        assert_eq!(qa_owned, qa);
        assert_eq!(qb_owned, qb);
        g
    }

    #[test]
    fn gcd_with_cofactors_trivial_inputs() {
        let variables = parse!("x+y").to_polynomial::<_, u32>(&Z, None).variables().clone();
        let poly = |s: &str| parse!(s).to_polynomial::<_, u32>(&Z, variables.clone());
        for (a, b) in [
            ("0", "0"),
            ("0", "-6*x+4*y"),
            ("-6*x+4*y", "0"),
            ("-6*x+4*y", "-6*x+4*y"),
            ("-6*x+4*y", "6*x-4*y"),
            ("-6*x+4*y", "9*x-6*y"),
            ("-6*x+4*y", "10"),
            ("4", "-6"),
            ("1", "-6*x+4*y"),
            ("-6*x+4*y", "x^2+y"),
        ] {
            let (a, b) = (poly(a), poly(b));
            let g = assert_gcd_with_cofactors(&a, &b);
            if a.is_zero() && b.is_zero() {
                assert!(g.is_zero());
            }
            let field = Zp::new(101);
            let a = a.map_coeff(|c| c.to_finite_field(&field), field.clone());
            let b = b.map_coeff(|c| c.to_finite_field(&field), field.clone());
            assert_gcd_with_cofactors(&a, &b);
        }
    }

    #[test]
    fn gcd_with_cofactors_unifies_variables() {
        let a = parse!("(x+y)*(x-2)").to_polynomial::<_, u32>(&Z, None);
        let b = parse!("(x+y)*(z+3)").to_polynomial::<_, u32>(&Z, None);
        assert_ne!(a.variables(), b.variables());
        let (g, qa, qb) = a.gcd_with_cofactors(&b);
        assert_eq!(g.variables(), qa.variables());
        assert_eq!(g.variables(), qb.variables());
        assert_eq!(&g * &qa, parse!("(x+y)*(x-2)").to_polynomial::<_, u32>(&Z, g.variables().clone()));
        assert_eq!(&g * &qb, parse!("(x+y)*(z+3)").to_polynomial::<_, u32>(&Z, g.variables().clone()));

        let (g2, qa2, qb2) = a.clone().into_gcd_with_cofactors(b.clone());
        assert_eq!((g2, qa2, qb2), (g, qa, qb));

        let c = parse!("3*z+5").to_polynomial::<_, u32>(&Z, None);
        let (g, qa, qc) = a.gcd_with_cofactors_cow(&c);
        assert!(g.is_one());
        assert_eq!(qa.variables(), qc.variables());
        assert!(matches!(qa, Cow::Owned(_)));
    }

    #[test]
    fn gcd_with_cofactors_zero_input_with_permuted_variables() {
        use crate::symbol;
        use std::sync::Arc;

        let (x, y) = symbol!("x", "y");
        let xy = Arc::new(vec![PolyVariable::Symbol(x), PolyVariable::Symbol(y)]);
        let yx = Arc::new(vec![PolyVariable::Symbol(y), PolyVariable::Symbol(x)]);
        let zero = parse!("0").to_polynomial::<_, u32>(&Z, xy.clone());
        let b = parse!("x-y").to_polynomial::<_, u32>(&Z, yx.clone());
        for (a, b) in [(&zero, &b), (&b, &zero)] {
            let (g, qa, qb) = a.gcd_with_cofactors(b);
            assert_eq!(g.variables(), qa.variables());
            assert_eq!(g.variables(), qb.variables());
            let a_u = (*a).clone().into_gcd_with_cofactors((*b).clone());
            assert_eq!(a_u, (g.clone(), qa.clone(), qb.clone()));
            let unify = |p: &MultivariatePolynomial<_, u32>| {
                let mut p = p.clone();
                let mut g = g.clone();
                p.unify_variables(&mut g);
                p
            };
            assert_eq!(&g * &qa, unify(a));
            assert_eq!(&g * &qb, unify(b));
        }
    }

    #[test]
    fn gcd_with_cofactors_over_floats() {
        use crate::domains::float::F64;

        // the gcd over a float field is normalized to one, so the cofactors are the inputs
        let field = FloatField::from_rep(F64::from(1.0));
        let to_float = |s: &str, vars| {
            parse!(s)
                .to_polynomial::<_, u32>(&Z, vars)
                .map_coeff(|c| F64::from(c.to_i64().unwrap() as f64), field.clone())
        };
        let a = to_float("x^3-x", None);
        let b = to_float("x^2-x", Some(a.variables().clone()));
        let (g, qa, qb) = a.gcd_with_cofactors(&b);
        assert!(g.is_one());
        assert_eq!(qa, a);
        assert_eq!(qb, b);
        assert_eq!(a.clone().into_gcd_with_cofactors(b.clone()), (g, a, b));
    }

    #[test]
    fn gcd_with_cofactors_trial_division_retains_quotient() {
        let field = Zp::new(1009);
        let common = parse!("3*x^3*y^2+2*x*y+y^5+7").to_polynomial::<_, u32>(&field, None);
        let variables = common.variables().clone();
        let quotient = parse!("5*x^4*y+x+3*y^2+1").to_polynomial::<_, u32>(&field, variables.clone());
        // shifts and deflation exercise the restoration of the cofactors
        let shift = parse!("x^2*y").to_polynomial::<_, u32>(&field, variables.clone());
        let divisor = &common.mul_coeff(field.to_element(4)) * &shift;
        let dividend = &(&divisor * &quotient) * &parse!("y^3").to_polynomial::<_, u32>(&field, variables.clone());
        for (a, b) in [(&dividend, &divisor), (&divisor, &dividend)] {
            let (g, cofactors) = a.gcd_with_retained_cofactors(b);
            assert_eq!(g, divisor.clone().make_monic());
            let (qa, qb) = cofactors.expect("trial division retains its quotient");
            assert_eq!(&g * &qa, *a);
            assert_eq!(&g * &qb, *b);
            assert_gcd_with_cofactors(a, b);
        }

        let common = parse!("x^3*y^2+2*x*y+y^5+7").to_polynomial::<_, u32>(&Q, None);
        let variables = common.variables().clone();
        let divisor = common.clone().mul_coeff(Rational::from((3, 7)));
        let dividend = &divisor
            * &parse!("5/3*x^4*y+x+3*y^2+1").to_polynomial::<_, u32>(&Q, variables.clone());
        for (a, b) in [(&dividend, &divisor), (&divisor, &dividend)] {
            let (g, cofactors) = a.gcd_with_retained_cofactors(b);
            assert_eq!(g, common);
            let (qa, qb) = cofactors.expect("trial division retains its quotient");
            assert_eq!(&g * &qa, *a);
            assert_eq!(&g * &qb, *b);
        }
    }

    #[test]
    fn gcd_with_cofactors_linear_content_retains_quotients() {
        let field = Zp::new(1009);
        let linear = parse!("x*(y+2)+y^3+1").to_polynomial::<_, u32>(&field, None);
        let variables = linear.variables().clone();
        let poly = |s: &str| parse!(s).to_polynomial::<_, u32>(&field, variables.clone());
        for (a_extra, b_extra, expected_extra) in [
            // nonconstant content shared by both inputs
            ("3*(y+1)^2", "5*(x^2+y+5)*(y+1)*(y+7)", "y+1"),
            // constant content
            ("3", "5*(x^2+y+5)*(y^2+3)", "1"),
            // shifted inputs
            ("3*y^2*(y+1)", "5*x*y*(x^2+y+5)*(y+1)*(y+7)", "y*(y+1)"),
        ] {
            let a = &linear * &poly(a_extra);
            let b = &linear * &poly(b_extra);
            let expected = (&linear * &poly(expected_extra)).make_monic();
            for (a, b) in [(&a, &b), (&b, &a)] {
                let (g, cofactors) = a.gcd_with_retained_cofactors(b);
                assert_eq!(g, expected);
                let (qa, qb) = cofactors.expect("linear content retains the quotients");
                assert_eq!(&g * &qa, *a);
                assert_eq!(&g * &qb, *b);
                assert_gcd_with_cofactors(a, b);
            }
        }

        // the same over the rationals and the integers, with nontrivial content
        let linear = parse!("x*(y+2)+y^3+1").to_polynomial::<_, u32>(&Z, None);
        let variables = linear.variables().clone();
        let poly = |s: &str| parse!(s).to_polynomial::<_, u32>(&Z, variables.clone());
        let a = &linear * &poly("6*(y+1)^2");
        let b = &linear * &poly("-4*(x^2+y+5)*(y+1)*(y+7)");
        for (a, b) in [(&a, &b), (&b, &a)] {
            let g = assert_gcd_with_cofactors(a, b);
            assert_eq!(g, &linear * &poly("2*(y+1)"));
            let a_q = a.map_coeff(|c| c.to_rational() / Rational::from(5), Q);
            let b_q = b.map_coeff(|c| c.to_rational() / Rational::from(3), Q);
            let (g_q, cofactors) = a_q.gcd_with_retained_cofactors(&b_q);
            let (qa, qb) = cofactors.expect("linear content retains the quotients");
            assert_eq!(&g_q * &qa, a_q);
            assert_eq!(&g_q * &qb, b_q);
            assert_gcd_with_cofactors(&a_q, &b_q);
        }
    }

    #[test]
    fn rational_gcd_with_cofactors_rescales_integer_cofactors() {
        use crate::symbol;
        use std::sync::Arc;

        // the same inputs as `gcd_cofactors_restore_content_shifts_deflation_and_variable_order`,
        // whose integer GCD retains its cofactors
        let variables = Arc::new(vec![
            PolyVariable::Symbol(symbol!("x")),
            PolyVariable::Symbol(symbol!("unused")),
            PolyVariable::Symbol(symbol!("y")),
        ]);
        let common = parse!("(y^3-x^4+3)^17+2^50").to_polynomial::<_, u32>(&Z, variables.clone());
        let left_factor = parse!("-6*x^6*y^9*(x^2-1)*(x^2+2)*(1+x^2+y^3)^5")
            .to_polynomial::<_, u32>(&Z, variables.clone());
        let right_factor = parse!("15*x^10*y^3*(x^2-1)*(x^2+3)*(2+x^2+y^3)^6")
            .to_polynomial::<_, u32>(&Z, variables.clone());
        let left = (left_factor * &common).map_coeff(|c| c.to_rational() / Rational::from(7), Q);
        let right = (right_factor * &common).map_coeff(|c| c.to_rational() / Rational::from(-11), Q);
        for (a, b) in [(&left, &right), (&right, &left)] {
            let (g, cofactors) = a.gcd_with_retained_cofactors(b);
            assert!(g.lcoeff().is_one());
            let (qa, qb) = cofactors.expect("rational GCD retains the integer cofactors");
            assert_eq!(&g * &qa, *a);
            assert_eq!(&g * &qb, *b);
            assert_gcd_with_cofactors(a, b);
        }
    }

    #[test]
    fn gcd_with_cofactors_over_small_field() {
        // over a small field the GCD is checked by exact division, whose quotients are reused
        let field = Zp::new(1009);
        let common = parse!("(1+x+y^2+z)^3+x*y*z").to_polynomial::<_, u32>(&field, None);
        let variables = common.variables().clone();
        let a = &common * &parse!("x^2*z+y^3+2").to_polynomial::<_, u32>(&field, variables.clone());
        let b = &common * &parse!("y^2*x+z^3+5").to_polynomial::<_, u32>(&field, variables.clone());
        assert_eq!(assert_gcd_with_cofactors(&a, &b), common.clone().make_monic());
        assert_eq!(assert_gcd_with_cofactors(&b, &a), common.make_monic());
    }

    fn small_field_polynomial(
        input: &str,
        field: &Zp,
        variables: &std::sync::Arc<Vec<PolyVariable>>,
    ) -> MultivariatePolynomial<Zp, u16> {
        parse!(input).to_polynomial(field, variables.clone())
    }

    #[test]
    fn small_field_gcd_rejects_spurious_factors() {
        // Mod 7, the resultant of these inputs in y vanishes at four of the six nonzero values
        // of x, so the sampled degree bounds and images often agree on a wrong common factor.
        let field = Zp::new(7);
        let variables = std::sync::Arc::new(vec![
            PolyVariable::Symbol(crate::symbol!("x")),
            PolyVariable::Symbol(crate::symbol!("y")),
        ]);
        let n = small_field_polynomial("6*y^2+2*x*y+x^2*y+5*x^3", &field, &variables);
        let d = small_field_polynomial("1+2*y+x+x*y+2*x*y^2+x^2*y", &field, &variables);
        let common = small_field_polynomial("x^2-y", &field, &variables);
        let (a, b) = (&n * &common, &d * &common);
        for _ in 0..100 {
            assert!(n.gcd(&d).is_one());
            assert_eq!(
                assert_gcd_with_cofactors(&a, &b),
                common.clone().make_monic()
            );
        }
    }

    #[test]
    fn small_field_gcd_with_unlucky_field() {
        // For every x in F_7, x^7-x vanishes and both inputs share the root y = x, so every
        // evaluation point in F_7 is unlucky and the GCD has to move to an extension field.
        let field = Zp::new(7);
        let variables = std::sync::Arc::new(vec![
            PolyVariable::Symbol(crate::symbol!("x")),
            PolyVariable::Symbol(crate::symbol!("y")),
        ]);
        let a = small_field_polynomial("(y-x)*(y+1)+x^7-x", &field, &variables);
        let b = small_field_polynomial("(y-x)*(y+2)+(x^7-x)*y", &field, &variables);
        let common = small_field_polynomial("x+y+1", &field, &variables);
        for _ in 0..20 {
            assert!(a.gcd(&b).is_one());
            assert_eq!(
                assert_gcd_with_cofactors(&(&a * &common), &(&b * &common)),
                common
            );
        }
    }

    #[test]
    fn dense_division_test_matches_sparse_division_test() {
        // Compare the dense images with the sparse ones at every point of F_7, for a divisor,
        // a non-divisor, a candidate whose leading coefficient vanishes at some points and a
        // candidate whose degree in the main variable exceeds that of the inputs.
        let field = Zp::new(7);
        let variables = std::sync::Arc::new(vec![
            PolyVariable::Symbol(crate::symbol!("x")),
            PolyVariable::Symbol(crate::symbol!("y")),
            PolyVariable::Symbol(crate::symbol!("z")),
        ]);
        let common = small_field_polynomial("x^2*y+x*z^3+y*z+1", &field, &variables);
        let a = &small_field_polynomial("x^3*z+y^2*x+z^9+2", &field, &variables) * &common;
        let b = &small_field_polynomial("x*y*z+3*x+y^8", &field, &variables) * &common;
        let vars = [0, 1, 2];
        let points: Vec<_> = (1..7)
            .flat_map(|y| (1..7).map(move |z| (y, z)))
            .map(|(y, z)| vec![field.to_element(y), field.to_element(z)])
            .collect();
        let mut outcomes = [0; 3];
        for g in [
            "x^2*y+x*z^3+y*z+1",
            "x^2*y+x*z^3+y*z+2",
            "(y-z)*x+3",
            "x^9+y",
            "y*z+3",
        ] {
            let g = small_field_polynomial(g, &field, &variables);
            let mut dense = DivisionTest::new(&a, &b, &g, &vars);
            let mut sparse = DivisionTest::new(&a, &b, &g, &vars);
            assert!(dense.dense);
            sparse.dense = false;
            let mut expected = Some(0);
            for point in &points {
                let result = dense.test(std::slice::from_ref(point));
                assert_eq!(
                    result,
                    sparse.test(std::slice::from_ref(point)),
                    "g={g} {point:?}"
                );
                outcomes[result.map_or(0, |r| 1 + r)] += 1;
                expected = expected.zip(result).map(|(e, r)| e + r);
            }
            // all points at once
            assert_eq!(dense.test(&points), expected, "g={g}");
        }
        assert!(outcomes.iter().all(|o| *o > 0), "{outcomes:?}");
    }

    #[test]
    fn small_field_gcd_terminates_without_usable_sample_points() {
        // Sampling the shape of this GCD mod 5 used to restart forever, because no sample
        // point gave distinct values for all monomials of a coefficient.
        let field = Zp::new(5);
        let variables = std::sync::Arc::new(vec![
            PolyVariable::Symbol(crate::symbol!("x")),
            PolyVariable::Symbol(crate::symbol!("y")),
            PolyVariable::Symbol(crate::symbol!("z")),
        ]);
        let a = small_field_polynomial(
            "2*y^2*z^2+4*y^3*z^3+4*x+3*x*y*z+3*x^2*z^2+x^2*y*z^3+2*x^2*y^2*z^3+4*x^3*z+3*x^4*z^3",
            &field,
            &variables,
        );
        let b = small_field_polynomial(
            "2*y^2*z+4*y^3*z^2+2*x+2*x*y+4*x*y*z+4*x*y^2*z+2*x^2*y^2*z+2*x^2*y^2*z^2\
             +4*x^2*y^3*z^2+2*x^3*z+2*x^3*y*z+2*x^4*y^2*z^2",
            &field,
            &variables,
        );
        let common = small_field_polynomial("2+4*y*z+2*x^2*z", &field, &variables);
        for _ in 0..5 {
            let g = assert_gcd_with_cofactors(&a, &b);
            assert!(g.try_div(&common).is_some());
        }
    }

    /// Parse polynomials in `x` and `y` with coefficients in `GF(p,k)` with generator `t`.
    fn galois_field_polynomials<U: FiniteFieldWorkspace>(
        field: &AlgebraicExtension<FiniteField<U>>,
        inputs: &[&str],
    ) -> Vec<MultivariatePolynomial<AlgebraicExtension<FiniteField<U>>, u16>>
    where
        FiniteField<U>: FiniteFieldCore<U> + PolynomialGCD<u16>,
        <FiniteField<U> as Set>::Element: Copy,
        Integer: ToFiniteField<U>,
    {
        let variables = std::sync::Arc::new(vec![
            PolyVariable::Symbol(crate::symbol!("x")),
            PolyVariable::Symbol(crate::symbol!("y")),
            field.poly().get_vars_ref()[0].clone(),
        ]);
        inputs
            .iter()
            .map(|input| {
                parse!(input)
                    .to_polynomial::<_, u16>(field.poly().ring(), variables.clone())
                    .to_number_field(field)
            })
            .collect()
    }

    #[test]
    fn galois_field_gcd_keeps_common_factor_after_upgrade() {
        // The GCD is computed in GF(16), which used to receive the coefficients of GF(4) without
        // a field embedding, so that it returned 1.
        let field =
            AlgebraicExtension::galois_field(Z2, 2, PolyVariable::Symbol(crate::symbol!("t")));
        let [a, b, common] = galois_field_polynomials(
            &field,
            &[
                "x+x*y+t*x^2*y^2+(1+t)*x^3*y^3+x^4*y^4+t*x^5*y^4",
                "y+y^2+t*x*y+(1+t)*x^2*y^2+(1+t)*x^2*y^3+(1+t)*x^2*y^4+x^3*y^3+t*x^4*y^4",
                "1+y+t*x*y+(1+t)*x^2*y^2+(1+t)*x^2*y^3+x^3*y^3",
            ],
        )
        .try_into()
        .unwrap();
        for _ in 0..20 {
            assert_eq!(a.gcd(&b), common.clone().make_monic());
        }
    }

    #[test]
    fn galois_field_gcd_with_unlucky_field() {
        // Every point of GF(9) is unlucky, as for small_field_gcd_with_unlucky_field.
        let field = AlgebraicExtension::galois_field(
            Zp::new(3),
            2,
            PolyVariable::Symbol(crate::symbol!("t")),
        );
        let [a, b, common] = galois_field_polynomials(
            &field,
            &["(y-t*x)*(y+1)+x^9-x", "(y-t*x)*(y+t)+(x^9-x)*y", "x+y+t"],
        )
        .try_into()
        .unwrap();
        for _ in 0..20 {
            assert!(a.gcd(&b).is_one());
            assert_eq!(
                assert_gcd_with_cofactors(&(&a * &common), &(&b * &common)),
                common.clone().make_monic()
            );
            assert_eq!(
                (&a * &common).gcd(&(&b * &common)),
                common.clone().make_monic()
            );
        }
    }

    #[test]
    fn galois_field_gcd_with_derivative_keeps_squared_factor() {
        // Over GF(9), gcd(g^2*h, d/dx(g^2*h)) used to return 1 instead of g, so the
        // square-free factorization of g^2*h^4 listed g^2 with multiplicity 1.
        use crate::poly::factor::Factorize;
        let field = AlgebraicExtension::galois_field(
            Zp::new(3),
            2,
            PolyVariable::Symbol(crate::symbol!("t")),
        );
        let variables = std::sync::Arc::new(vec![
            PolyVariable::Symbol(crate::symbol!("x")),
            PolyVariable::Symbol(crate::symbol!("y")),
            field.poly().get_vars_ref()[0].clone(),
        ]);
        let [g, h] = ["2+2*t*y+2*y^2+t*x^2*y+x^2*y^2", "x^2+x+y"].map(|input| {
            parse!(input)
                .to_polynomial::<_, u16>(field.poly().ring(), variables.clone())
                .to_number_field(&field)
        });

        let a = &g.pow(2) * &h;
        let b = &(&g.pow(2) * &h.pow(4)) * &a.constant(field.generator());
        for _ in 0..20 {
            assert_eq!(a.gcd(&a.derivative(0)), g.clone().make_monic());

            let mut factors = b.square_free_factorization();
            factors.retain(|(f, _)| !f.is_constant());
            factors.sort_by_key(|(_, m)| *m);
            assert_eq!(
                factors,
                vec![(g.clone().make_monic(), 2), (h.clone().make_monic(), 4)]
            );
        }
    }
}
