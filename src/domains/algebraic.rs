//! Algebraic number fields, e.g. fields supporting sqrt(2).

#![warn(missing_docs)]

use std::{
    borrow::Cow,
    cmp::Ordering,
    collections::{HashMap, HashSet},
    hash::{Hash, Hasher},
    sync::{Arc, LazyLock, OnceLock, RwLock},
};

use rand::Rng;

use crate::{
    arith,
    atom::{Atom, AtomCore, AtomView},
    coefficient::ConvertToRing,
    combinatorics::CombinationIterator,
    domains::{
        RingOps, Set,
        atom::AtomField,
        float::Float,
        rational::Q,
        rational_polynomial::{
            FromNumeratorAndDenominator, RationalPolynomial, RationalPolynomialField,
        },
    },
    poly::{
        CoefficientToExpression, Exponent, IntoVariableMap, MonomialOrder, PolyVariable,
        PositiveExponent,
        factor::Factorize,
        gcd::PolynomialGCD,
        polynomial::MultivariatePolynomial,
        univariate::{IsolatedRoot, RootLocation},
    },
    tensors::matrix::Matrix,
    transcendental::{TranscendentalFunctions, imaginary_unit_generator, root, root_var},
};

use super::{
    EuclideanDomain, Field, InternalOrdering, OrderedRing, RealEmbedding, Ring, SampleableRing,
    UniformlySampleableRing,
    finite_field::{FiniteField, FiniteFieldCore, FiniteFieldWorkspace, ToFiniteField},
    integer::{Integer, IntegerRing, Z},
    rational::Rational,
};

mod kernels;

/// Sampling policy for an algebraic extension or quotient.
///
/// Each coefficient up to the chosen degree is sampled independently. Higher
/// coefficients are zero. The bound is clipped to the degree of the defining
/// polynomial minus one; it does not force the leading coefficient to be nonzero.
///
/// ```
/// use symbolica::prelude::*;
///
/// let field = AlgebraicExtension::new(parse!("a^2+a+1").to_polynomial::<_, u16>(&Z2, None));
/// let constants = AlgebraicSamplingPolicy {
///     max_degree: Some(0),
///     coefficient: FiniteFieldSamplingPolicy::Full,
/// };
/// let mut rng = rand::rng();
/// assert!(field.sample(&mut rng, &constants).poly().is_constant());
/// // With no degree bound, every field element is available.
/// let full = AlgebraicSamplingPolicy::default();
/// let value = field.sample_nonzero(&mut rng, &full);
/// assert!(!field.is_zero(&value));
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AlgebraicSamplingPolicy<P> {
    /// Maximum degree in the extension generator. `None` permits the entire basis.
    /// Use `Some(0)` to sample only elements of the coefficient ring.
    pub max_degree: Option<usize>,
    /// Distribution used independently for each permitted basis coefficient.
    pub coefficient: P,
}

impl<P> AlgebraicSamplingPolicy<P> {
    /// Allow every basis coefficient, sampling each according to `coefficient`.
    pub fn new(coefficient: P) -> Self {
        Self {
            max_degree: None,
            coefficient,
        }
    }
}

/// A Galois field `GF(p,n)` is a finite field with `p^n` elements.
/// It provides methods to upgrade and downgrade to Galois fields with the
/// same prime but with a different power.
pub trait GaloisField: Field + UniformlySampleableRing {
    /// Prime finite field over which this extension is defined.
    type Base: Field + UniformlySampleableRing;

    /// Return the degree over [`Self::Base`].
    fn extension_degree(&self) -> u64;

    /// Choose the coefficient distribution and maximum degree of sampled elements.
    ///
    /// `Some(0)` samples only constants from the prime subfield. `None` allows
    /// every basis coefficient. Prime fields ignore the degree bound.
    fn sampling_policy(
        &self,
        max_degree: Option<usize>,
        coefficient: <Self::Base as SampleableRing>::SamplingPolicy,
    ) -> Self::SamplingPolicy;

    /// Construct the field `GF(p,new_pow)`, which contains this field.
    ///
    /// Use [`Self::embedding_into`] to map elements between the two fields.
    ///
    /// # Panics
    ///
    /// Panics if `new_pow` is not a multiple of [`Self::extension_degree`], since
    /// `GF(p,new_pow)` then does not contain this field.
    fn upgrade(&self, new_pow: usize) -> AlgebraicExtension<Self::Base>
    where
        Self::Base: PolynomialGCD<u16>,
        <Self::Base as Set>::Element: Copy;

    /// Compute an embedding of this field into `larger_field`, a Galois field with the same
    /// prime, such as one returned by [`Self::upgrade`].
    ///
    /// # Panics
    ///
    /// Panics if `larger_field` has a different prime or if its extension degree is not a
    /// multiple of [`Self::extension_degree`].
    fn embedding_into(
        &self,
        larger_field: &AlgebraicExtension<Self::Base>,
    ) -> GaloisFieldEmbedding<Self::Base>
    where
        Self::Base: PolynomialGCD<u16>,
        <Self::Base as Set>::Element: Copy;

    /// Map `e` into the larger field of `embedding`.
    fn upgrade_element(
        &self,
        e: &Self::Element,
        embedding: &GaloisFieldEmbedding<Self::Base>,
    ) -> <AlgebraicExtension<Self::Base> as Set>::Element;

    /// Map `e` from the larger field of `embedding` back into this field.
    ///
    /// Returns `None` if `e` is not in the image of [`Self::upgrade_element`].
    fn try_downgrade_element(
        &self,
        e: &<AlgebraicExtension<Self::Base> as Set>::Element,
        embedding: &GaloisFieldEmbedding<Self::Base>,
    ) -> Option<Self::Element>;

    /// Map `e` from the larger field of `embedding` back into this field.
    ///
    /// # Panics
    ///
    /// Panics if [`Self::try_downgrade_element`] returns `None`.
    fn downgrade_element(
        &self,
        e: &<AlgebraicExtension<Self::Base> as Set>::Element,
        embedding: &GaloisFieldEmbedding<Self::Base>,
    ) -> Self::Element {
        self.try_downgrade_element(e, embedding)
            .expect("element is not in the image of the smaller field")
    }
}

/// An embedding of a Galois field `GF(p,k)` into a larger Galois field `GF(p,m)`, where `k`
/// divides `m`.
///
/// The smaller field is `F_p[t]/(f(t))`. The embedding maps `t` to a root of `f` in the
/// larger field. Since the larger field is generally defined by a different polynomial,
/// an element does not keep its polynomial representation.
///
/// Create it with [`GaloisField::embedding_into`].
///
/// # Examples
///
/// ```
/// use symbolica::domains::algebraic::{AlgebraicExtension, GaloisField};
/// use symbolica::prelude::*;
///
/// let field = AlgebraicExtension::galois_field(Zp::new(5), 2, symbol!("t").into());
/// let larger = field.upgrade(4);
/// let embedding = field.embedding_into(&larger);
///
/// let t = field.generator();
/// let t_up = field.upgrade_element(&t, &embedding);
/// // the image of t satisfies the defining polynomial of the smaller field
/// let f_t = field.poly().map_coeff(|c| larger.constant(*c), larger.clone())
///     .replace(0, &t_up);
/// assert!(f_t.is_zero());
/// assert_eq!(field.try_downgrade_element(&t_up, &embedding), Some(t));
/// assert_eq!(field.try_downgrade_element(&larger.generator(), &embedding), None);
/// ```
#[derive(Clone)]
pub struct GaloisFieldEmbedding<B: Ring> {
    larger_field: AlgebraicExtension<B>,
    /// The images of the power basis `1, t, ..., t^(k-1)` of the smaller field.
    basis: Vec<AlgebraicNumber<B>>,
    /// A `k x m` matrix that maps the coordinates of an element of the image to its
    /// coordinates in the power basis of the smaller field.
    left_inverse: Vec<Vec<B::Element>>,
    /// An `(m-k) x m` matrix whose kernel is the image of the embedding.
    annihilator: Vec<Vec<B::Element>>,
}

impl<B: Field> GaloisFieldEmbedding<B> {
    /// Create the embedding that maps the power basis of the smaller field to `basis`.
    fn from_basis(larger_field: &AlgebraicExtension<B>, basis: Vec<AlgebraicNumber<B>>) -> Self {
        let field = larger_field.poly.ring();
        let k = basis.len();
        let m = larger_field.poly.degree(0) as usize;

        // Row reduce [M | I], where column i of M holds the coordinates of basis[i]. The first
        // k rows then give a left inverse of M and the other rows annihilate the image of M.
        let mut rows: Vec<Vec<B::Element>> = (0..m)
            .map(|j| {
                let mut row = vec![field.zero(); k + m];
                row[k + j] = field.one();
                row
            })
            .collect();
        for (i, b) in basis.iter().enumerate() {
            for t in &b.poly {
                rows[t.exponents.first().map_or(0, |e| *e as usize)][i] = t.coefficient.clone();
            }
        }

        for i in 0..k {
            let pivot = (i..m)
                .find(|&r| !field.is_zero(&rows[r][i]))
                .expect("the images of the basis of a field must be linearly independent");
            rows.swap(i, pivot);
            let inv = field.inv(&rows[i][i]);
            for c in &mut rows[i] {
                *c = field.mul(&*c, &inv);
            }
            let pivot_row = rows[i].clone();
            for (r, row) in rows.iter_mut().enumerate() {
                if r == i || field.is_zero(&row[i]) {
                    continue;
                }
                let factor = row[i].clone();
                for (c, p) in row.iter_mut().zip(&pivot_row) {
                    field.sub_mul_assign(c, p, &factor);
                }
            }
        }

        let mut annihilator: Vec<_> = rows.iter().map(|r| r[k..].to_vec()).collect();
        let left_inverse = annihilator.drain(..k).collect();

        GaloisFieldEmbedding {
            larger_field: larger_field.clone(),
            basis,
            left_inverse,
            annihilator,
        }
    }

    /// Return the larger field.
    pub fn larger_field(&self) -> &AlgebraicExtension<B> {
        &self.larger_field
    }

    /// Map the coordinates of an element of the smaller field in its power basis to the
    /// larger field.
    fn embed(&self, coefficients: &[B::Element]) -> AlgebraicNumber<B> {
        let field = self.larger_field.poly.ring();
        let mut poly = self.larger_field.poly.zero();
        for (c, b) in coefficients.iter().zip(&self.basis) {
            if !field.is_zero(c) {
                poly = poly + b.poly.clone().mul_coeff(c.clone());
            }
        }
        AlgebraicNumber { poly }
    }

    /// Return the coordinates in the power basis of the smaller field of `e`, or `None`
    /// if `e` is not in the image of the embedding.
    fn project(&self, e: &AlgebraicNumber<B>) -> Option<Vec<B::Element>> {
        let field = self.larger_field.poly.ring();
        if e.poly.ring() != field {
            return None;
        }

        let m = self.larger_field.poly.degree(0) as usize;
        let mut coordinates = vec![field.zero(); m];
        for t in &e.poly {
            *coordinates.get_mut(t.exponents.first().map_or(0, |e| *e as usize))? =
                t.coefficient.clone();
        }

        let dot = |row: &Vec<B::Element>| {
            let mut sum = field.zero();
            for (r, c) in row.iter().zip(&coordinates) {
                field.add_mul_assign(&mut sum, r, c);
            }
            sum
        };

        if self.annihilator.iter().any(|row| !field.is_zero(&dot(row))) {
            return None;
        }

        Some(self.left_inverse.iter().map(dot).collect())
    }
}

impl<UField: FiniteFieldWorkspace> GaloisField for FiniteField<UField>
where
    FiniteField<UField>: Field + FiniteFieldCore<UField>,
{
    type Base = Self;

    fn extension_degree(&self) -> u64 {
        1
    }

    fn sampling_policy(
        &self,
        _max_degree: Option<usize>,
        coefficient: <Self::Base as SampleableRing>::SamplingPolicy,
    ) -> Self::SamplingPolicy {
        coefficient
    }

    fn upgrade(&self, new_pow: usize) -> AlgebraicExtension<FiniteField<UField>>
    where
        Self::Base: PolynomialGCD<u16>,
        <Self::Base as Set>::Element: Copy,
    {
        AlgebraicExtension::galois_field(self.clone(), new_pow, PolyVariable::Temporary(0))
    }

    fn embedding_into(
        &self,
        larger_field: &AlgebraicExtension<Self::Base>,
    ) -> GaloisFieldEmbedding<Self::Base>
    where
        Self::Base: PolynomialGCD<u16>,
        <Self::Base as Set>::Element: Copy,
    {
        assert!(
            larger_field.poly.ring() == self,
            "The larger field must be an extension of this prime field"
        );
        GaloisFieldEmbedding::from_basis(larger_field, vec![larger_field.one()])
    }

    fn upgrade_element(
        &self,
        e: &Self::Element,
        embedding: &GaloisFieldEmbedding<Self::Base>,
    ) -> <AlgebraicExtension<Self::Base> as Set>::Element {
        embedding.larger_field.constant(e.clone())
    }

    fn try_downgrade_element(
        &self,
        e: &<AlgebraicExtension<Self::Base> as Set>::Element,
        _embedding: &GaloisFieldEmbedding<Self::Base>,
    ) -> Option<Self::Element> {
        (e.poly.ring() == self && e.poly.is_constant()).then(|| e.poly.get_constant())
    }
}

/// An algebraic number ring, with a monic, irreducible defining polynomial.
///
/// # Examples
///
/// ```
/// use symbolica::prelude::*;
///
/// let extension = AlgebraicExtension::new(parse!("x^2-2").to_polynomial(&Q, None));
/// let sqrt_2 = extension.element_from_polynomial(parse!("x").to_polynomial::<_, u16>(&Q, None));
///
/// let square = extension.mul(&sqrt_2, &sqrt_2);
/// assert_eq!(
///      square,
///      extension.element_from_polynomial(parse!("2").to_polynomial(&Q, None))
/// );
///```
///
/// Galois field:
///
/// ```
/// use symbolica::prelude::*;
///
/// let field = AlgebraicExtension::galois_field(Zp::new(17), 4, symbol!("x0").into());
/// ```
///
// TODO: make special case for degree two and three and hardcode the multiplication table
/// A selected embedding of a simple algebraic extension.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum AlgebraicEmbedding {
    /// A canonical root index, or a formal branch label for a non-analytic
    /// coefficient field.
    Indexed(usize),
    /// A directly certified analytic root, without a globally computed root
    /// index.
    Isolated(Arc<IsolatedRoot>),
}

impl AlgebraicEmbedding {
    /// Return the canonical/formal root index, or `None` for a directly
    /// isolated analytic embedding.
    pub fn index(&self) -> Option<usize> {
        match self {
            Self::Indexed(index) => Some(*index),
            Self::Isolated(_) => None,
        }
    }
}

/// A simple algebraic extension `R[t]/(f)` with a selected embedding.
#[derive(Clone)]
pub struct AlgebraicExtension<R: Ring> {
    poly: Arc<MultivariatePolynomial<R, u16>>, // TODO: convert to univariate polynomial
    embedding: AlgebraicEmbedding,
    /// The image of the imaginary unit in this field, if known.
    imaginary_unit: Arc<OnceLock<AlgebraicNumber<R>>>,
}

impl<R: Ring> PartialEq for AlgebraicExtension<R> {
    fn eq(&self, other: &Self) -> bool {
        self.poly == other.poly && self.embedding == other.embedding
    }
}

impl<R: Ring> Eq for AlgebraicExtension<R> {}

impl<R: Ring> Hash for AlgebraicExtension<R> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.poly.hash(state);
        self.embedding.hash(state);
    }
}

impl<R: Ring> AlgebraicExtension<R> {
    fn set_embedding(&mut self, embedding: AlgebraicEmbedding) {
        // Even empty caches must detach: a sibling may populate its cache later.
        self.imaginary_unit = Arc::default();
        self.embedding = embedding;
    }
}

/// A formal simple algebraic quotient `R[t]/(f)` without a selected analytic
/// embedding.
///
/// This is the appropriate coefficient field for parametric algebraic roots:
/// before parameters are specialized, the conjugates of `f` have no globally
/// stable ordering in the complex plane.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct AlgebraicQuotient<R: Ring> {
    poly: Arc<MultivariatePolynomial<R, u16>>,
}

/// A selected root of a univariate polynomial over `R`.
///
/// For fields with an analytic embedding, such as [`Q`](tyalias@Q) and
/// [`AlgebraicExtension<Q>`], `index` refers to Symbolica's canonical ordering
/// of roots: real roots in increasing order, then nonreal roots ordered by
/// real part and imaginary part, counting multiplicity from index zero.
/// Over a parametric field such as `Q(a, b, ...)`, specialize the parameters
/// before selecting this index. It does not identify an analytic continuation
/// across parameter values where the root order or number of real roots changes.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Root<R: Ring> {
    polynomial: MultivariatePolynomial<R, u16>,
    index: usize,
}

impl TryFrom<AtomView<'_>> for Root<Q> {
    type Error = String;

    /// Try to convert a root function to a [Root].
    fn try_from(value: AtomView<'_>) -> Result<Self, Self::Error> {
        let AtomView::Fun(f) = value else {
            return Err("expected function tag".to_string());
        };
        if f.get_symbol() != root() {
            return Err("expected root function".to_string());
        }

        if f.get_nargs() != 2 && f.get_nargs() != 3 {
            return Err("expected 2 or 3 arguments".to_string());
        }

        let mut i = f.iter();
        let poly = i.next().unwrap();

        let mut var_or_index = i.next().unwrap();
        let mut var = None;

        if f.get_nargs() == 3 {
            if let AtomView::Var(variable) = var_or_index {
                var = Some(variable.get_symbol());
            } else {
                return Err("expected variable tag".to_string());
            };

            var_or_index = i.next().unwrap();
        };

        let Ok(index) = usize::try_from(var_or_index) else {
            return Err("expected index tag".to_string());
        };

        if let Some(variable) = var {
            Self::from_atom_with_variable(poly, variable.into(), index)
        } else {
            Self::from_atom(poly, index)
        }
    }
}

impl<R: Ring> Root<R> {
    /// Construct a root descriptor and discard inactive polynomial variables.
    ///
    /// The active variable is deliberately retained: replacing it with a
    /// fixed temporary variable could collide with the defining variable of a
    /// coefficient-field extension.
    pub fn new(polynomial: MultivariatePolynomial<R, u16>, index: usize) -> Result<Self, String> {
        let active_variables = (0..polynomial.nvars())
            .filter(|&variable| polynomial.degree(variable) > 0)
            .collect::<Vec<_>>();
        if active_variables.len() != 1 {
            return Err(format!(
                "root expects a non-constant univariate polynomial, got {} active variables",
                active_variables.len()
            ));
        }

        let polynomial = polynomial
            .to_univariate_from_univariate(active_variables[0])
            .to_multivariate::<u16>();
        let degree = polynomial.degree(0) as usize;
        if index >= degree {
            return Err(format!(
                "root index {index} is out of bounds for polynomial of degree {degree}"
            ));
        }
        Ok(Self { polynomial, index })
    }

    /// Return the polynomial that defines this root.
    pub fn polynomial(&self) -> &MultivariatePolynomial<R, u16> {
        &self.polynomial
    }

    /// Return the selected root index.
    pub fn index(&self) -> usize {
        self.index
    }

    /// Split this root into its defining polynomial and selected index.
    pub fn into_parts(self) -> (MultivariatePolynomial<R, u16>, usize) {
        (self.polynomial, self.index)
    }
}

/// A number field together with the images of algebraic atoms in that field.
///
/// When the field is enlarged, all stored images are transported to the new
/// primitive-element representation.
///
/// # Examples
///
/// ```
/// use symbolica::prelude::*;
///
/// let sqrt_2 = parse!("sqrt(2)");
/// let sqrt_3 = parse!("sqrt(3)");
/// let context =
///     AlgebraicContext::from_generators(&[sqrt_2.clone(), sqrt_3.clone()]).unwrap();
///
/// // Both radicals are represented in the same exact number field.
/// let sqrt_2_image = context.image(&sqrt_2).unwrap();
/// let sqrt_3_image = context.image(&sqrt_3).unwrap();
/// assert_eq!(
///     context.field().mul(sqrt_2_image, sqrt_2_image),
///     context.field().nth(2.into()),
/// );
/// assert_eq!(
///     context.field().mul(sqrt_3_image, sqrt_3_image),
///     context.field().nth(3.into()),
/// );
/// ```
#[derive(Clone)]
pub struct AlgebraicContext {
    field: AlgebraicExtension<Q>,
    images: HashMap<Atom, AlgebraicNumber<Q>>,
}

impl CoefficientToExpression<AlgebraicExtension<Q>> for AlgebraicNumber<Q> {
    fn coefficient_to_expression(&self, field: &AlgebraicExtension<Q>, out: &mut Atom) {
        *out = field.element_to_atom_simplified(self);
    }
}

impl<E: Exponent, O: MonomialOrder> MultivariatePolynomial<AlgebraicExtension<Q>, E, O> {
    /// Convert to an expression using the preferred algebraic representations recorded by
    /// `context`.
    pub fn to_expression_with_context(&self, context: &AlgebraicContext) -> Result<Atom, String> {
        context.polynomial_to_expression(self)
    }
}

impl<T: FiniteFieldWorkspace> AlgebraicExtension<FiniteField<T>>
where
    FiniteField<T>: FiniteFieldCore<T>,
{
    /// Encode a finite-extension element as an integer in base field order.
    pub fn to_integer(&self, a: &<Self as Set>::Element) -> Integer {
        let mut p = Integer::zero();
        for x in a.poly.into_iter() {
            p += &(self.poly.ring().to_integer(x.coefficient)
                * &self.characteristic().pow(x.exponents[0] as u64));
        }
        p
    }

    /// Encode an element using the symmetric integer representative.
    pub fn to_symmetric_integer(&self, a: &<Self as Set>::Element) -> Integer {
        let r = self.to_integer(a);
        let s = self.size().unwrap();
        if &r * 2 <= s { r } else { &r - &s }
    }
}

impl<T: FiniteFieldWorkspace> GaloisField for AlgebraicExtension<FiniteField<T>>
where
    FiniteField<T>: FiniteFieldCore<T> + PolynomialGCD<u16>,
{
    type Base = FiniteField<T>;

    fn extension_degree(&self) -> u64 {
        self.poly.degree(0) as u64
    }

    fn sampling_policy(
        &self,
        max_degree: Option<usize>,
        coefficient: <Self::Base as SampleableRing>::SamplingPolicy,
    ) -> Self::SamplingPolicy {
        AlgebraicSamplingPolicy {
            max_degree,
            coefficient,
        }
    }

    fn upgrade(&self, new_pow: usize) -> AlgebraicExtension<Self::Base>
    where
        Self::Base: PolynomialGCD<u16>,
        <Self::Base as Set>::Element: Copy,
    {
        let degree = self.extension_degree() as usize;
        assert!(
            new_pow % degree == 0,
            "GF(p,{new_pow}) does not contain GF(p,{degree})"
        );
        AlgebraicExtension::galois_field(
            self.poly.ring().clone(),
            new_pow,
            self.poly.variables()[0].clone(),
        )
    }

    fn embedding_into(
        &self,
        larger_field: &AlgebraicExtension<Self::Base>,
    ) -> GaloisFieldEmbedding<Self::Base>
    where
        Self::Base: PolynomialGCD<u16>,
        <Self::Base as Set>::Element: Copy,
    {
        let degree = self.extension_degree() as usize;
        let larger_degree = larger_field.extension_degree() as usize;
        assert!(
            larger_field.poly.ring() == self.poly.ring() && larger_degree % degree == 0,
            "GF(p,{larger_degree}) does not contain GF(p,{degree})"
        );

        // The generator of this field maps to a root of its defining polynomial f in the
        // larger field. Since f is irreducible over F_p and its degree divides the degree of
        // the larger field, f divides x^q-x with q the size of the larger field, so it splits
        // into distinct linear factors. Check this first, as the root search would not end
        // otherwise.
        let f = self
            .poly
            .map_coeff(|c| larger_field.constant(c.clone()), larger_field.clone());
        let x = f.one().mul_exp(&[1]);
        assert!(
            x.exp_mod_univariate(larger_field.size().unwrap(), &mut f.clone()) == x,
            "The defining polynomial {} of the Galois field is not irreducible",
            self.poly
        );
        let linear_factor = f.equal_degree_factorization(1).swap_remove(0);
        let root = larger_field.neg(&linear_factor.get_constant());

        let mut basis = vec![larger_field.one()];
        for _ in 1..degree {
            let next = larger_field.mul(basis.last().unwrap(), &root);
            basis.push(next);
        }
        GaloisFieldEmbedding::from_basis(larger_field, basis)
    }

    fn upgrade_element(
        &self,
        e: &Self::Element,
        embedding: &GaloisFieldEmbedding<Self::Base>,
    ) -> <AlgebraicExtension<Self::Base> as Set>::Element {
        let mut coefficients = vec![self.poly.ring().zero(); self.extension_degree() as usize];
        for t in &e.poly {
            coefficients[t.exponents.first().map_or(0, |e| *e as usize)] = t.coefficient.clone();
        }
        embedding.embed(&coefficients)
    }

    fn try_downgrade_element(
        &self,
        e: &<AlgebraicExtension<Self::Base> as Set>::Element,
        embedding: &GaloisFieldEmbedding<Self::Base>,
    ) -> Option<Self::Element> {
        if e.poly.ring() != self.poly.ring() {
            return None;
        }
        let coefficients = embedding.project(e)?;
        let mut poly = self.poly.zero();
        for (i, c) in coefficients.into_iter().enumerate() {
            if !self.poly.ring().is_zero(&c) {
                poly.append_monomial(c, &[i as u16]);
            }
        }
        Some(AlgebraicNumber { poly })
    }
}

impl<UField: FiniteFieldWorkspace> ConvertToRing for AlgebraicExtension<FiniteField<UField>>
where
    FiniteField<UField>: FiniteFieldCore<UField> + PolynomialGCD<u16>,
    Integer: ToFiniteField<UField>,
{
    fn element_from_integer(&self, number: Integer) -> Self::Element {
        let mut q = &number % &self.size().unwrap();
        let mut pow = 0;
        let mut poly = self.poly.zero();
        while !q.is_zero() {
            let (qn, r) = q.quot_rem(&self.poly.ring().size().unwrap());
            poly.append_monomial(r.to_finite_field(&self.poly.ring()), &[pow]);
            pow += 1;
            q = qn;
        }

        AlgebraicNumber { poly }
    }

    fn try_element_from_coefficient(
        &self,
        number: crate::coefficient::Coefficient,
    ) -> Result<Self::Element, String> {
        match number {
            crate::coefficient::Coefficient::Indeterminate => {
                Err("Cannot convert indeterminate to rational".to_string())
            }
            crate::coefficient::Coefficient::Infinity(_) => {
                Err("Cannot convert infinity to rational".to_string())
            }
            crate::coefficient::Coefficient::Complex(r) => {
                if r.is_real() {
                    let n = self.element_from_integer(r.re.numerator());
                    let d = self.element_from_integer(r.re.denominator());
                    Ok(self.div(&n, &d))
                } else if self.poly().exponents == [0, 2]
                    && self.poly().ring().is_one(&self.poly().get_constant())
                {
                    let ring = &self.poly().ring();
                    let re = {
                        let n = ring.element_from_integer(r.re.numerator());
                        let d = ring.element_from_integer(r.re.denominator());
                        ring.div(&n, &d)
                    };

                    let im = {
                        let n = ring.element_from_integer(r.im.numerator());
                        let d = ring.element_from_integer(r.im.denominator());
                        ring.div(&n, &d)
                    };

                    Ok(self.element_from_polynomial(
                        self.poly().monomial(re, vec![1]) + self.poly().constant(im),
                    ))
                } else {
                    Err(
                        "Cannot directly convert complex number to this extension. First create a polynomial with extension x^2+1 and then upgrade.".to_string()
                    )
                }
            }
            crate::coefficient::Coefficient::Float(_) => {
                Err("Cannot convert float coefficient to algebraic number".to_string())
            }
            crate::coefficient::Coefficient::FiniteField(_, _) => {
                // TODO: check if the field is the same? how?
                Err("Cannot convert finite field coefficient to algebraic number".to_string())
            }
            crate::coefficient::Coefficient::RationalPolynomial(_) => Err(
                "Cannot convert rational polynomial coefficient to algebraic number".to_string(),
            ),
        }
    }

    fn try_element_from_coefficient_view(
        &self,
        number: crate::coefficient::CoefficientView<'_>,
    ) -> Result<Self::Element, String> {
        match number {
            crate::coefficient::CoefficientView::Natural(r, d, cr, cd) => {
                if cr == 0 {
                    let n = self.element_from_integer(r.into());
                    let d = self.element_from_integer(d.into());
                    Ok(self.div(&n, &d))
                } else if self.poly().exponents == [0, 2]
                    && self.poly().ring().is_one(&self.poly().get_constant())
                {
                    let ring = &self.poly().ring();
                    let re = {
                        let n = ring.element_from_integer(r.into());
                        let d = ring.element_from_integer(d.into());
                        ring.div(&n, &d)
                    };

                    let im = {
                        let n = ring.element_from_integer(cr.into());
                        let d = ring.element_from_integer(cd.into());
                        ring.div(&n, &d)
                    };

                    Ok(self.element_from_polynomial(
                        self.poly().monomial(re, vec![1]) + self.poly().constant(im),
                    ))
                } else {
                    Err(
                        "Cannot directly convert complex number to this extension. First create a polynomial with extension x^2+1 and then upgrade.".to_string(),
                    )
                }
            }
            crate::coefficient::CoefficientView::Large(r, i) => {
                if i.is_zero() {
                    let r: Rational = r.to_rat();
                    let n = self.element_from_integer(r.numerator());
                    let d = self.element_from_integer(r.denominator());
                    Ok(self.div(&n, &d))
                } else if self.poly().exponents == [0, 2]
                    && self.poly().ring().is_one(&self.poly().get_constant())
                {
                    let ring = &self.poly().ring();
                    let re = {
                        let r = r.to_rat();
                        let n = ring.element_from_integer(r.numerator());
                        let d = ring.element_from_integer(r.denominator());
                        ring.div(&n, &d)
                    };

                    let im = {
                        let cr = i.to_rat();
                        let n = ring.element_from_integer(cr.numerator());
                        let d = ring.element_from_integer(cr.denominator());
                        ring.div(&n, &d)
                    };

                    Ok(self.element_from_polynomial(
                        self.poly().monomial(re, vec![1]) + self.poly().constant(im),
                    ))
                } else {
                    Err(
                        "Cannot directly convert complex number to this extension. First create a polynomial with extension x^2+1 and then upgrade.".to_string(),
                    )
                }
            }
            crate::coefficient::CoefficientView::Float(_, _) => {
                Err("Cannot convert float coefficient to algebraic number".to_string())
            }
            crate::coefficient::CoefficientView::FiniteField(_, _) => {
                Err("Cannot convert finite field coefficient to algebraic number".to_string())
            }
            crate::coefficient::CoefficientView::RationalPolynomial(_) => Err(
                "Cannot convert rational polynomial coefficient to algebraic number".to_string(),
            ),
            crate::coefficient::CoefficientView::Indeterminate => {
                Err("Cannot convert indeterminate to algebraic number".to_string())
            }
            crate::coefficient::CoefficientView::Infinity(_) => {
                Err("Cannot convert infinity to algebraic number".to_string())
            }
        }
    }
}

impl<UField: FiniteFieldWorkspace> AlgebraicExtension<FiniteField<UField>>
where
    FiniteField<UField>: FiniteFieldCore<UField> + PolynomialGCD<u16>,
    <FiniteField<UField> as Set>::Element: Copy,
{
    /// Construct the Galois field GF(prime^exp).
    /// The irreducible polynomial is determined automatically.
    pub fn galois_field(prime: FiniteField<UField>, exp: usize, var: PolyVariable) -> Self {
        assert!(exp > 0);

        if exp == 1 {
            let mut poly = MultivariatePolynomial::new(&prime, None, Arc::new(vec![var]));

            poly.append_monomial(prime.one(), &[1]);
            return AlgebraicExtension::new(poly);
        }

        fn is_irreducible<UField: FiniteFieldWorkspace>(
            coeffs: &[u64],
            poly: &mut MultivariatePolynomial<FiniteField<UField>, u16>,
        ) -> bool
        where
            FiniteField<UField>: FiniteFieldCore<UField> + PolynomialGCD<u16>,
            <FiniteField<UField> as Set>::Element: Copy,
            AlgebraicExtension<FiniteField<UField>>: PolynomialGCD<u16>,
        {
            poly.clear();
            for (i, c) in coeffs.iter().enumerate() {
                poly.append_monomial(poly.ring().nth((*c).into()), &[i as u16]);
            }

            poly.is_irreducible()
        }

        let mut coeffs = vec![0; exp + 1];
        coeffs[exp] = 1;
        let mut poly = MultivariatePolynomial::new(&prime, Some(coeffs.len()), Arc::new(vec![var]));

        // find the minimal polynomial
        let p = prime.get_prime().to_integer();
        if p == 2 {
            coeffs[0] = 1;

            // try all odd number of non-zero coefficients
            for g in 0..exp / 2 {
                let g = 2 * g + 1;

                let mut c = CombinationIterator::new(exp - 1, g);
                while let Some(comb) = c.next() {
                    for i in 0..g {
                        coeffs[comb[i] + 1] = 1;
                    }

                    if is_irreducible(&coeffs, &mut poly) {
                        return AlgebraicExtension::new(poly);
                    }

                    for i in 0..g {
                        coeffs[comb[i] + 1] = 0;
                    }
                }
            }

            unreachable!("No irreducible polynomial found for GF({},{})", prime, exp);
        }

        let sample_max = p.to_i64().unwrap_or(i64::MAX) as u64;
        if exp == 2 {
            for k in 1..sample_max {
                coeffs[0] = k;

                if is_irreducible(&coeffs, &mut poly) {
                    return AlgebraicExtension::new(poly);
                }
            }

            unreachable!("No irreducible polynomial found for GF({},{})", prime, exp);
        }

        // try shape x^n+a*x+b for fast division
        for k in 1..sample_max {
            for k2 in 1..sample_max {
                coeffs[0] = k;
                coeffs[1] = k2;

                if is_irreducible(&coeffs, &mut poly) {
                    return AlgebraicExtension::new(poly);
                }
            }
        }

        // try random polynomials
        let mut r = rand::rng();
        loop {
            for c in coeffs.iter_mut() {
                *c = r.random_range(0..sample_max);
            }
            coeffs[exp] = 1;

            if is_irreducible(&coeffs, &mut poly) {
                return AlgebraicExtension::new(poly);
            }
        }
    }
}

impl AlgebraicContext {
    fn positive_real_root_index(poly: &MultivariatePolynomial<Q, u16>) -> Option<usize> {
        let poly = poly.to_univariate_from_univariate(0);
        let mut index = 0;
        for (mut root, multiplicity) in poly.isolate_roots() {
            if root.is_positive_real() {
                return Some(index);
            }
            index += multiplicity;
        }
        None
    }

    fn coefficient_has_imaginary_part(number: crate::coefficient::CoefficientView<'_>) -> bool {
        match number {
            crate::coefficient::CoefficientView::Natural(_, _, imaginary, _) => imaginary != 0,
            crate::coefficient::CoefficientView::Large(_, imaginary) => !imaginary.is_zero(),
            _ => false,
        }
    }

    fn is_explicit_generator(atom: AtomView<'_>) -> bool {
        match atom {
            AtomView::Fun(function) => function.get_symbol() == root(),
            AtomView::Pow(power) => {
                let (_, exponent) = power.get_base_exp();
                Rational::try_from(exponent)
                    .is_ok_and(|rational| !rational.denominator_ref().is_one())
            }
            AtomView::Num(number) => Self::coefficient_has_imaginary_part(number.get_coeff_view()),
            _ => false,
        }
    }

    /// Create an empty context over `field`.
    pub fn new(field: AlgebraicExtension<Q>) -> Self {
        Self {
            field,
            images: HashMap::new(),
        }
    }

    /// Build a context and convert every algebraic subexpression in `atom`.
    pub fn from_atom(atom: AtomView<'_>) -> Result<Self, String> {
        let mut context = Self::new(AlgebraicExtension::trivial(Q));
        context.extend(atom)?;
        Ok(context)
    }

    /// Build a context from explicit algebraic generators.
    pub fn from_generators(generators: &[Atom]) -> Result<Self, String> {
        if generators.is_empty() {
            return Err("At least one algebraic generator is required".to_string());
        }

        let mut context = Self::new(AlgebraicExtension::trivial(Q));
        context.adjoin_generators(generators)?;
        Ok(context)
    }

    /// Adjoin explicit algebraic generators to this context.
    pub fn adjoin_generators(&mut self, generators: &[Atom]) -> Result<(), String> {
        for generator in generators {
            if !Self::is_explicit_generator(generator.as_view()) {
                return Err(format!(
                    "{} is not an explicit root or a rational power",
                    generator
                ));
            }
            self.convert_atom(generator.as_view())?;
        }
        Ok(())
    }

    /// Return the field containing all recorded images.
    pub fn field(&self) -> &AlgebraicExtension<Q> {
        &self.field
    }

    /// Return whether this context still represents the base field `Q`.
    pub fn is_trivial(&self) -> bool {
        self.field.poly.degree(0) <= 1
    }

    /// Return all known expression-to-field-element mappings.
    pub fn images(&self) -> &HashMap<Atom, AlgebraicNumber<Q>> {
        &self.images
    }

    /// Return the field element corresponding to `atom`, if already known.
    pub fn image(&self, atom: &Atom) -> Option<&AlgebraicNumber<Q>> {
        self.images.get(atom)
    }

    /// Record the image of an atom that is already known to belong to the
    /// current field.
    pub(crate) fn insert_image(&mut self, atom: Atom, image: AlgebraicNumber<Q>) {
        self.images.insert(atom, image);
    }

    /// Rename the primitive element in the field and every recorded image.
    #[cfg(any(feature = "python_api", feature = "python_export"))]
    pub(crate) fn rename_generator(&mut self, variable: PolyVariable) {
        let old_variable = self.field.poly.get_vars_ref()[0].clone();
        if old_variable == variable {
            return;
        }

        let mut polynomial = self.field.poly.as_ref().clone();
        polynomial.rename_variable(&old_variable, &variable);
        for image in self.images.values_mut() {
            image.poly.rename_variable(&old_variable, &variable);
        }
        let imaginary_unit = self.field.imaginary_unit.get().cloned().map(|mut image| {
            image.poly.rename_variable(&old_variable, &variable);
            image
        });
        let embedding = self.field.embedding.clone();
        self.field = AlgebraicExtension::from_polynomial_with_embedding(polynomial, 0);
        self.field.set_embedding(embedding);
        if let Some(image) = imaginary_unit {
            let _ = self.field.imaginary_unit.set(image);
        }
    }

    /// Return a known atom representing `element`, preferring canonical order.
    pub(crate) fn atom_for_element(&self, element: &AlgebraicNumber<Q>) -> Option<Atom> {
        self.images
            .iter()
            .filter_map(|(atom, image)| {
                self.field
                    .is_zero(&self.field.sub(image, element))
                    .then_some(atom)
            })
            .min()
            .cloned()
    }

    /// Convert a field element to an atom and cache that representation.
    pub fn atom_from_element(&mut self, element: AlgebraicNumber<Q>) -> Result<Atom, String> {
        if let Some(atom) = self.atom_for_element(&element) {
            return Ok(atom);
        }

        let atom = self.field.element_to_atom(&element);
        self.images.insert(atom.clone(), element);
        Ok(atom)
    }

    /// Adjoin one embedded root of an irreducible polynomial over this field.
    ///
    /// `polynomial` must be univariate, use this context's current field as
    /// its coefficient ring, and be irreducible over that field.
    pub fn adjoin_root(
        &mut self,
        polynomial: MultivariatePolynomial<AlgebraicExtension<Q>, u16>,
        embedding: usize,
    ) -> Result<Atom, String> {
        if polynomial.ring() != &self.field {
            return Err("The root polynomial uses a different coefficient field".to_string());
        }
        if polynomial.nvars() != 1 || polynomial.degree(0) == 0 {
            return Err("The root polynomial must be non-constant and univariate".to_string());
        }
        if embedding >= polynomial.degree(0) as usize {
            return Err(format!(
                "Root index {embedding} is out of bounds for polynomial of degree {}",
                polynomial.degree(0)
            ));
        }

        let extension = AlgebraicExtension::from_polynomial_with_embedding(polynomial, embedding);
        let new_variable = self.field.fresh_variable();
        let (field, old_generator, new_generator) = self
            .field
            .adjoin_with_embedding(&extension, Some(new_variable));

        for image in self.images.values_mut() {
            *image = Self::transport_element(image, &field, &old_generator);
        }
        self.field = field;
        self.atom_from_element(new_generator)
    }

    /// Split this context into its field and expression images.
    pub fn into_parts(self) -> (AlgebraicExtension<Q>, HashMap<Atom, AlgebraicNumber<Q>>) {
        (self.field, self.images)
    }

    fn transport_element(
        element: &AlgebraicNumber<Q>,
        field: &AlgebraicExtension<Q>,
        old_generator: &AlgebraicNumber<Q>,
    ) -> AlgebraicNumber<Q> {
        let mut coefficients = vec![Rational::zero(); element.poly.degree(0) as usize + 1];
        for term in element.poly() {
            coefficients[term.exponents[0] as usize] = term.coefficient.clone();
        }

        let mut result = field.zero();
        for coefficient in coefficients.into_iter().rev() {
            arith!(
                field,
                result *= old_generator,
                result += field.constant(coefficient)
            );
        }
        result
    }

    fn replace_field(&mut self, field: AlgebraicExtension<Q>) -> Result<(), String> {
        if self.field == field {
            return Ok(());
        }

        let old_embedding = self.field.canonical_embedding_index()?;
        let old_generator = field.embedded_rational_root(&self.field.poly, old_embedding)?;
        self.field.transport_imaginary_unit(&field, &old_generator);
        for image in self.images.values_mut() {
            *image = Self::transport_element(image, &field, &old_generator);
        }
        self.field = field;
        Ok(())
    }

    fn adjoin_rational_root(&mut self, root: &Root<Q>) -> Result<AlgebraicNumber<Q>, String> {
        let (field, old_generator, new_generator) = self
            .field
            .with_adjoined_rational_root_data(root.polynomial(), root.index())
            .ok_or_else(|| {
                format!(
                    "Could not construct an embedding field for root {} of {}",
                    root.index(),
                    root.polynomial()
                )
            })?;

        if field != self.field {
            for image in self.images.values_mut() {
                *image = Self::transport_element(image, &field, &old_generator);
            }
            self.field = field;
        }
        Ok(new_generator)
    }

    fn ensure_field_for(&mut self, atom: AtomView<'_>) -> Result<(), String> {
        if self.is_trivial() {
            if let Some(field) = atom.discover_embedding_field(None) {
                self.replace_field(field)?;
            }
            Ok(())
        } else {
            let field = atom
                .discover_embedding_field(Some(self.field.clone()))
                .ok_or_else(|| format!("Could not construct an embedding field for {atom}"))?;
            self.replace_field(field)
        }
    }

    /// Discover and cache every supported algebraic subexpression in `atom`.
    pub fn extend(&mut self, atom: AtomView<'_>) -> Result<(), String> {
        let key = atom.to_owned();
        if self.images.contains_key(&key) {
            return Ok(());
        }

        match atom {
            AtomView::Num(_) => {
                self.ensure_field_for(atom)?;
                let image = atom.to_algebraic(&self.field)?;
                self.images.insert(key, image);
            }
            AtomView::Var(_) => {}
            AtomView::Fun(function) => {
                if function.get_symbol() == root() {
                    let root = Root::<Q>::try_from(atom)?;
                    let image = self.adjoin_rational_root(&root)?;
                    self.images.insert(key, image);
                }
            }
            AtomView::Pow(power) => {
                let (base, exponent) = power.get_base_exp();
                self.extend(base)?;
                if !self.images.contains_key(&base.to_owned())
                    || Rational::try_from(exponent).is_err()
                {
                    return Ok(());
                }

                self.ensure_field_for(atom)?;
                let image = atom.to_algebraic(&self.field)?;
                self.images.insert(key, image);
            }
            AtomView::Mul(product) => {
                let factors = product.into_iter().collect::<Vec<_>>();
                for factor in &factors {
                    self.extend(*factor)?;
                }

                let mut result = self.field.one();
                for factor in factors {
                    let Some(image) = self.images.get(&factor.to_owned()) else {
                        return Ok(());
                    };
                    self.field.mul_assign(&mut result, image);
                }
                self.images.insert(key, result);
            }
            AtomView::Add(sum) => {
                let terms = sum.into_iter().collect::<Vec<_>>();
                for term in &terms {
                    self.extend(*term)?;
                }

                let mut result = self.field.zero();
                for term in terms {
                    let Some(image) = self.images.get(&term.to_owned()) else {
                        return Ok(());
                    };
                    self.field.add_assign(&mut result, image);
                }
                self.images.insert(key, result);
            }
        }

        Ok(())
    }

    /// Convert an algebraic atom to its image in the context's current field.
    pub fn convert_atom(&mut self, atom: AtomView<'_>) -> Result<AlgebraicNumber<Q>, String> {
        self.extend(atom)?;
        self.images
            .get(&atom.to_owned())
            .cloned()
            .ok_or_else(|| format!("{atom} is not an algebraic constant"))
    }

    fn polynomial_from_images<E: Exponent>(
        &self,
        atom: AtomView<'_>,
        var_map: &Arc<Vec<PolyVariable>>,
    ) -> Result<MultivariatePolynomial<AlgebraicExtension<Q>, E>, String> {
        if let Some(image) = self.images.get(&atom.to_owned()) {
            return Ok(
                MultivariatePolynomial::new(&self.field, None, var_map.clone())
                    .constant(image.clone()),
            );
        }

        match atom {
            AtomView::Add(sum) => {
                // Convert each term in the variables found so far, and add all
                // of them at once instead of accumulating a growing sum.
                let mut vars = var_map.clone();
                let mut terms = Vec::with_capacity(sum.get_nargs());
                for term in sum {
                    let term = self.polynomial_from_images(term, &vars)?;
                    vars = term.variables().clone();
                    terms.push(term);
                }
                Ok(MultivariatePolynomial::sum(terms).unwrap_or_else(|| {
                    MultivariatePolynomial::new(&self.field, None, var_map.clone())
                }))
            }
            AtomView::Mul(product) => {
                let mut result =
                    MultivariatePolynomial::new(&self.field, None, var_map.clone()).one();
                for factor in product {
                    let mut factor = self.polynomial_from_images(factor, &result.variables())?;
                    result.unify_variables(&mut factor);
                    result = &result * &factor;
                }
                Ok(result)
            }
            _ => atom
                .try_to_polynomial(&self.field, Some(var_map.clone()))
                .map_err(|error| error.to_string()),
        }
    }

    fn rational_polynomial_from_images<E: PositiveExponent>(
        &self,
        atom: AtomView<'_>,
        var_map: &Arc<Vec<PolyVariable>>,
    ) -> Result<RationalPolynomial<AlgebraicExtension<Q>, E>, String>
    where
        RationalPolynomial<AlgebraicExtension<Q>, E>:
            FromNumeratorAndDenominator<AlgebraicExtension<Q>, AlgebraicExtension<Q>, E>,
    {
        if let Some(image) = self.images.get(&atom.to_owned()) {
            let numerator = MultivariatePolynomial::new(&self.field, None, var_map.clone())
                .constant(image.clone());
            let denominator = numerator.one();
            return Ok(RationalPolynomial::from_num_den(
                numerator,
                denominator,
                &self.field,
                false,
            ));
        }

        match atom {
            AtomView::Add(sum) => {
                // Convert each term in the variables found so far, and add all
                // of them at once instead of accumulating a growing sum.
                let mut vars = var_map.clone();
                let mut terms = Vec::with_capacity(sum.get_nargs());
                for term in sum {
                    let term = self.rational_polynomial_from_images(term, &vars)?;
                    vars = term.numerator.variables().clone();
                    terms.push(term);
                }
                Ok(RationalPolynomial::sum(terms)
                    .unwrap_or_else(|| RationalPolynomial::new(&self.field, var_map.clone())))
            }
            AtomView::Mul(product) => {
                let mut result = RationalPolynomial::new(&self.field, var_map.clone());
                result.numerator = result.numerator.add_constant(self.field.one());
                for factor in product {
                    let mut factor = self
                        .rational_polynomial_from_images(factor, &result.numerator.variables())?;
                    result.unify_variables(&mut factor);
                    result = &result * &factor;
                }
                Ok(result)
            }
            AtomView::Pow(power) => {
                let (base, exponent) = power.get_base_exp();
                if let Ok(exponent) = Rational::try_from(exponent)
                    && exponent.is_integer()
                    && let Some(exponent) = exponent.numerator().to_i64()
                {
                    let base = self.rational_polynomial_from_images(base, var_map)?;
                    if exponent < 0 {
                        if base.is_zero() {
                            return Err(
                                "Division by an identically zero algebraic expression".into()
                            );
                        }
                        Ok(base.inv().pow(exponent.unsigned_abs()))
                    } else {
                        Ok(base.pow(exponent as u64))
                    }
                } else {
                    atom.try_to_rational_polynomial(&self.field, &self.field, Some(var_map.clone()))
                        .map_err(|error| error.to_string())
                }
            }
            _ => atom
                .try_to_rational_polynomial(&self.field, &self.field, Some(var_map.clone()))
                .map_err(|error| error.to_string()),
        }
    }

    fn polynomial_to_atom<E: Exponent, O: MonomialOrder>(
        &self,
        polynomial: &MultivariatePolynomial<AlgebraicExtension<Q>, E, O>,
        generator: Option<&Atom>,
        element_atoms: &mut HashMap<AlgebraicNumber<Q>, Atom>,
    ) -> Result<Atom, String> {
        // Algebraic generators are represented by opaque powers/functions here.
        // Preserve them when the general identity checker cannot decide them.
        let atom_field = AtomField {
            statistical_zero_test: false,
            ..AtomField::new()
        };
        let field_generator = &self.field.poly.get_vars_ref()[0];
        let fallback_generator = if generator.is_none()
            && polynomial
                .variables()
                .iter()
                .any(|variable| variable == field_generator)
        {
            Some(
                self.field
                    .element_to_atom_simplified(&self.field.generator()),
            )
        } else {
            None
        };
        let variable_generator = generator.or(fallback_generator.as_ref());
        let variables = polynomial
            .variables()
            .iter()
            .map(|variable| {
                if variable == field_generator {
                    PolyVariable::Power(
                        variable_generator
                            .expect("the field generator expression must be available")
                            .clone(),
                    )
                } else {
                    variable.clone()
                }
            })
            .collect();
        let mut converted = MultivariatePolynomial::<AtomField, E>::new(
            &atom_field,
            Some(polynomial.nterms()),
            Arc::new(variables),
        );
        for term in polynomial {
            let coefficient = if let Some(coefficient) = element_atoms.get(term.coefficient) {
                coefficient.clone()
            } else {
                let coefficient = if let Some(generator) = generator {
                    let mut coefficient = Atom::Zero;
                    for generator_term in term.coefficient.poly() {
                        let term = Atom::num(generator_term.coefficient.clone());
                        coefficient += if generator_term.exponents[0] == 0 {
                            term
                        } else {
                            generator.clone().pow(generator_term.exponents[0]) * term
                        };
                    }
                    coefficient
                } else {
                    self.field.element_to_atom_simplified(term.coefficient)
                };
                element_atoms.insert(term.coefficient.clone(), coefficient.clone());
                coefficient
            };
            converted.append_monomial(coefficient, term.exponents);
        }
        Ok(converted.flatten(false))
    }

    fn expression_conversion_data(&self) -> (HashMap<AlgebraicNumber<Q>, Atom>, Option<Atom>) {
        let mut element_atoms = HashMap::<AlgebraicNumber<Q>, Atom>::new();
        for (atom, element) in &self.images {
            match element_atoms.entry(element.clone()) {
                std::collections::hash_map::Entry::Occupied(mut entry) => {
                    if atom < entry.get() {
                        *entry.get_mut() = atom.clone();
                    }
                }
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(atom.clone());
                }
            }
        }

        let generator_image = self.field.generator();
        let preferred_generator = element_atoms.get(&generator_image).cloned();
        (element_atoms, preferred_generator)
    }

    /// Convert a polynomial over this context's algebraic number field to an expression.
    ///
    /// Known algebraic numbers are written using the preferred representations recorded by this
    /// context. An error is returned if `polynomial` uses a different coefficient field.
    pub fn polynomial_to_expression<E: Exponent, O: MonomialOrder>(
        &self,
        polynomial: &MultivariatePolynomial<AlgebraicExtension<Q>, E, O>,
    ) -> Result<Atom, String> {
        if polynomial.ring() != &self.field {
            return Err("The polynomial uses a different coefficient field".to_string());
        }

        let (mut element_atoms, generator) = self.expression_conversion_data();
        self.polynomial_to_atom(polynomial, generator.as_ref(), &mut element_atoms)
    }

    fn factorization_to_atom(
        &self,
        numerator: Vec<(MultivariatePolynomial<AlgebraicExtension<Q>, u16>, usize)>,
        denominator: Vec<(MultivariatePolynomial<AlgebraicExtension<Q>, u16>, usize)>,
    ) -> Result<Atom, String> {
        let (mut element_atoms, generator) = self.expression_conversion_data();

        let mut result = Atom::num(1);
        for (factor, exponent) in numerator {
            let factor =
                self.polynomial_to_atom(&factor, generator.as_ref(), &mut element_atoms)?;
            result *= factor.pow(Atom::num(exponent));
        }
        for (factor, exponent) in denominator {
            let factor =
                self.polynomial_to_atom(&factor, generator.as_ref(), &mut element_atoms)?;
            let exponent = i64::try_from(exponent)
                .map_err(|_| "Factor multiplicity is too large".to_string())?;
            result *= factor.pow(Atom::num(-exponent));
        }
        Ok(result)
    }

    /// Convert an atom to a polynomial whose coefficients are in the context's
    /// algebraic extension. Field construction and image transport happen
    /// before the polynomial is materialized.
    pub fn to_polynomial<E: Exponent>(
        &mut self,
        atom: AtomView<'_>,
        var_map: impl IntoVariableMap,
    ) -> Result<MultivariatePolynomial<AlgebraicExtension<Q>, E>, String> {
        self.extend(atom)?;
        let var_map = var_map
            .into_var_map()?
            .unwrap_or_else(|| Arc::new(Vec::new()));
        self.polynomial_from_images(atom, &var_map)
    }

    /// Convert an atom to a rational polynomial whose coefficients are in the
    /// context's algebraic extension.
    pub fn to_rational_polynomial<E: PositiveExponent>(
        &mut self,
        atom: AtomView<'_>,
        var_map: impl IntoVariableMap,
    ) -> Result<RationalPolynomial<AlgebraicExtension<Q>, E>, String>
    where
        RationalPolynomial<AlgebraicExtension<Q>, E>:
            FromNumeratorAndDenominator<AlgebraicExtension<Q>, AlgebraicExtension<Q>, E>,
    {
        self.extend(atom)?;
        let var_map = var_map
            .into_var_map()?
            .unwrap_or_else(|| Arc::new(Vec::new()));
        self.rational_polynomial_from_images(atom, &var_map)
    }
}

impl AtomView<'_> {
    /// Convert the atom to an algebraic number in the current ring, if possible.
    pub fn to_algebraic(&self, ring: &AlgebraicExtension<Q>) -> Result<AlgebraicNumber<Q>, String> {
        match self {
            AtomView::Num(n) => ring.try_element_from_coefficient_view(n.get_coeff_view()),
            AtomView::Var(_) => {
                Err("variable atoms cannot be converted to algebraic numbers".to_string())
            }
            AtomView::Fun(f) => {
                if f.get_symbol() == root() {
                    let r = Root::<Q>::try_from(*self)?;
                    ring.embedded_rational_root(r.polynomial(), r.index)
                } else {
                    Err("function atoms cannot be converted to algebraic numbers".to_string())
                }
            }
            AtomView::Pow(p) => {
                let (b, e) = p.get_base_exp();
                let base_converted = b.to_algebraic(&ring)?;

                if let Ok(r) = Rational::try_from(e)
                    && let Ok(numerator) = i64::try_from(r.numerator())
                    && let Ok(denominator) = u64::try_from(r.denominator())
                {
                    if ring.is_zero(&base_converted) {
                        return if r.is_negative() || r.is_zero() {
                            Err("Nonpositive power of zero".into())
                        } else {
                            Ok(ring.zero())
                        };
                    }
                    if r.is_integer() {
                        if r.is_negative() {
                            return Ok(
                                ring.inv(&ring.pow(&base_converted, numerator.unsigned_abs()))
                            );
                        }
                        return Ok(ring.pow(&base_converted, numerator.unsigned_abs()));
                    }

                    if !ring.is_positive_real(&base_converted)? {
                        let root = ring.principal_radical(&base_converted, denominator)?;
                        let mut value =
                            ring.embedded_rational_root(root.polynomial(), root.index())?;
                        if numerator < 0 {
                            value = ring.inv(&value);
                        }
                        return Ok(ring.pow(&value, numerator.unsigned_abs()));
                    }
                    if denominator > u16::MAX as u64 {
                        return Err("Algebraic root degree exceeds the exponent range".into());
                    }
                    let var = ring.fresh_variable();
                    let mut poly = MultivariatePolynomial::<_, u16>::new(
                        ring,
                        None,
                        Arc::new(vec![var.clone()]),
                    );
                    poly = poly.variable(&var).unwrap().pow(denominator as usize)
                        - poly.constant(base_converted);

                    let f = poly.factor();

                    let mut selected_root = None;
                    for (factor, _) in f {
                        if factor.degree(0) != 1 {
                            continue;
                        }

                        let root = arith!(ring, -(&factor.get_constant() / &factor.lcoeff()));
                        if ring.is_positive_real(&root)? {
                            if selected_root.is_some() {
                                return Err(format!(
                                    "More than one positive real value found for {}",
                                    self
                                ));
                            }
                            selected_root = Some(root);
                        }
                    }

                    let Some(mut root) = selected_root else {
                        return Err(format!(
                            "The current extension does not contain the principal root {}",
                            self
                        ));
                    };

                    if numerator < 0 {
                        root = ring.inv(&root);
                    }
                    return Ok(ring.pow(&root, numerator.unsigned_abs()));
                }

                Err("Exponent is not rational".to_string())
            }
            AtomView::Mul(m) => {
                let mut res = ring.one();
                for a in m {
                    ring.mul_assign(&mut res, &a.to_algebraic(&ring)?);
                }
                Ok(res)
            }
            AtomView::Add(a) => {
                let mut res = ring.zero();
                for a in a {
                    ring.add_assign(&mut res, &a.to_algebraic(&ring)?);
                }
                Ok(res)
            }
        }
    }

    /// Return the field that describes all algebraic numbers in the input.
    ///
    /// Use [`algebraic_context`](Self::algebraic_context) when the atom
    /// will subsequently be converted, so that the computed atom images are
    /// retained.
    pub fn embedding_field(&self) -> Option<AlgebraicExtension<Q>> {
        let context = self.algebraic_context().ok()?;
        (!context.is_trivial()).then_some(context.field)
    }

    /// Build a live algebraic context for the atom.
    pub fn algebraic_context(&self) -> Result<AlgebraicContext, String> {
        AlgebraicContext::from_atom(*self)
    }

    /// Factor an expression over an algebraic number field.
    ///
    /// Algebraic numbers already present in the expression define the initial
    /// field. `generators` are then adjoined to that field. Each additional
    /// generator must be an explicit `root(poly, index)`, a rational power
    /// such as `2^(1/2)`, or an exact complex coefficient defining `i`.
    ///
    /// An empty generator list factors over the algebraic extensions already
    /// present in the expression, or over `Q` if there are none.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// let factorization = parse!("x^2-2")
    ///     .as_view()
    ///     .factor_in_extension(&[parse!("sqrt(2)")])
    ///     .unwrap();
    /// assert_eq!(factorization, parse!("(x-sqrt(2))*(x+sqrt(2))"));
    /// ```
    pub fn factor_in_extension(&self, generators: &[Atom]) -> Result<Atom, String> {
        let mut context = AlgebraicContext::from_atom(*self)?;
        if context.is_trivial() && generators.is_empty() {
            return Ok(self.factor());
        }
        context.adjoin_generators(generators)?;
        let rational = context.to_rational_polynomial::<u16>(*self, None)?;
        if rational.is_zero() {
            return Ok(Atom::num(0));
        }

        let numerator = rational.numerator.factor();
        let denominator = rational.denominator.factor();
        context.factorization_to_atom(numerator, denominator)
    }

    fn discover_embedding_field(
        &self,
        mut cur: Option<AlgebraicExtension<Q>>,
    ) -> Option<AlgebraicExtension<Q>> {
        match self {
            AtomView::Num(number) => {
                if !AlgebraicContext::coefficient_has_imaginary_part(number.get_coeff_view()) {
                    return cur;
                }

                if let Some(current) = cur {
                    if current.imaginary_unit.get().is_some() {
                        return Some(current);
                    }
                    current.with_adjoined_rational_root(
                        &AlgebraicExtension::imaginary_unit_defining_polynomial(),
                        1,
                    )
                } else {
                    Some(AlgebraicExtension::complex(Q))
                }
            }
            AtomView::Var(_) => cur,
            AtomView::Fun(f) => {
                if f.get_symbol() == root() {
                    let (poly, index) = Root::try_from(*self).ok()?.into_parts();
                    if let Some(c) = cur {
                        c.with_adjoined_rational_root(&poly, index)
                    } else {
                        Some(AlgebraicExtension {
                            poly: Arc::new(poly),
                            embedding: AlgebraicEmbedding::Indexed(index),
                            imaginary_unit: Arc::default(),
                        })
                    }
                } else {
                    cur
                }
            }
            AtomView::Pow(p) => {
                let (b, e) = p.get_base_exp();
                cur = b.discover_embedding_field(cur);
                cur = e.discover_embedding_field(cur);

                if let Ok(r) = Rational::try_from(e)
                    && let Ok(denominator) = u64::try_from(r.denominator())
                    && denominator > 1
                {
                    if let Some(c) = cur {
                        // create min poly and adjoin if needed
                        let base_converted = b.to_algebraic(&c).ok()?;
                        if c.is_zero(&base_converted) {
                            return Some(c);
                        }
                        if !c.is_positive_real(&base_converted).ok()? {
                            let root = c.principal_radical(&base_converted, denominator).ok()?;
                            return c.with_adjoined_rational_root(root.polynomial(), root.index());
                        }
                        if denominator > u16::MAX as u64 {
                            return None;
                        }

                        let var = c.fresh_variable();
                        let mut poly = MultivariatePolynomial::<_, u16>::new(
                            &c,
                            None,
                            Arc::new(vec![var.clone()]),
                        );
                        poly = poly.variable(&var).unwrap().pow(denominator as usize)
                            - poly.constant(base_converted);

                        let factors = poly.factor();
                        let mut contained_root = false;
                        for (factor, _) in &factors {
                            if factor.degree(0) != 1 {
                                continue;
                            }

                            let candidate = arith!(c, -(&factor.get_constant() / &factor.lcoeff()));
                            if c.is_positive_real(&candidate).ok()? {
                                contained_root = true;
                                break;
                            }
                        }

                        if contained_root {
                            cur = Some(c);
                        } else {
                            let mut selected_factor = None;
                            for (factor, _) in factors {
                                let factor = factor.make_monic();
                                let degree = factor.degree(0) as usize;
                                if degree <= 1 {
                                    continue;
                                }

                                if factor.count_positive_real_roots().ok()? > 0 {
                                    if selected_factor.is_some() {
                                        return None;
                                    }
                                    selected_factor = Some(factor);
                                }
                            }

                            let factor = selected_factor?;

                            // A factor of x^d-base has exactly one positive
                            // root and no zero root. Its real-first index is
                            // the number of negative roots of this factor.
                            let mut reflected = factor.to_univariate_from_univariate(0);
                            for coefficient in reflected.coefficients.iter_mut().skip(1).step_by(2)
                            {
                                *coefficient = c.neg(&*coefficient);
                            }
                            let index = reflected
                                .to_multivariate::<u16>()
                                .count_positive_real_roots()
                                .ok()?;
                            let ext = AlgebraicExtension {
                                poly: Arc::new(factor),
                                embedding: AlgebraicEmbedding::Indexed(index),
                                imaginary_unit: Arc::default(),
                            };
                            cur = Some(c.adjoin_with_embedding(&ext, None).0);
                        }
                    } else if let Ok(rat_base) = Rational::try_from(b) {
                        if rat_base.is_zero() {
                            return None;
                        }
                        if rat_base.is_negative() {
                            let field = AlgebraicExtension::trivial(Q);
                            let root = field
                                .principal_radical(&field.constant(rat_base), denominator)
                                .ok()?;
                            return field
                                .with_adjoined_rational_root(root.polynomial(), root.index());
                        }
                        if denominator > u16::MAX as u64 {
                            return None;
                        }

                        let mut poly = MultivariatePolynomial::<_, u16>::new(
                            &Q,
                            None,
                            Arc::new(vec![PolyVariable::Temporary(0)]),
                        );
                        poly = poly
                            .variable(&PolyVariable::Temporary(0))
                            .unwrap()
                            .pow(denominator as usize)
                            - poly.constant(rat_base);

                        let mut selected = None;
                        for (factor, _) in poly.factor() {
                            let factor = factor.make_monic();
                            let Some(embedding) =
                                AlgebraicContext::positive_real_root_index(&factor)
                            else {
                                continue;
                            };

                            if factor.degree(0) == 1 {
                                continue;
                            }

                            if selected.is_some() {
                                return None;
                            }
                            let ext = AlgebraicExtension {
                                poly: Arc::new(factor),
                                embedding: AlgebraicEmbedding::Indexed(embedding),
                                imaginary_unit: Arc::default(),
                            };
                            selected = Some(ext);
                        }
                        cur = selected;
                    }
                }

                cur
            }
            AtomView::Mul(m) => {
                for a in m {
                    cur = a.discover_embedding_field(cur);
                }
                cur
            }
            AtomView::Add(a) => {
                for a in a {
                    cur = a.discover_embedding_field(cur);
                }
                cur
            }
        }
    }
}

impl<R: EuclideanDomain> AlgebraicExtension<R> {
    /// Construct the degree-one extension `R[t]/(t)`.
    ///
    /// This represents the base field itself while providing the same element
    /// type as a nontrivial algebraic extension.
    pub fn trivial(ring: R) -> AlgebraicExtension<R> {
        let variable = PolyVariable::Temporary(0);
        let prototype =
            MultivariatePolynomial::new(&ring, Some(1), Arc::new(vec![variable.clone()]));
        AlgebraicExtension::new(prototype.variable(&variable).unwrap())
    }

    /// Create a new algebraic extension from a univariate polynomial.
    /// The polynomial should be monic and irreducible.
    ///
    /// The default embedding is root index 0. Use [`Self::from_polynomial_with_embedding`]
    /// to specify a different root index.
    pub fn new(poly: MultivariatePolynomial<R, u16>) -> AlgebraicExtension<R> {
        if poly.nvars() == 1 {
            return AlgebraicExtension {
                poly: Arc::new(poly),
                embedding: AlgebraicEmbedding::Indexed(0),
                imaginary_unit: Arc::default(),
            };
        }

        assert_eq!((0..poly.nvars()).filter(|v| poly.degree(*v) > 0).count(), 1);
        let v = (0..poly.nvars()).find(|v| poly.degree(*v) > 0).unwrap();
        let uni = poly.to_univariate_from_univariate(v);

        AlgebraicExtension {
            poly: Arc::new(uni.to_multivariate()),
            embedding: AlgebraicEmbedding::Indexed(0),
            imaginary_unit: Arc::default(),
        }
    }

    /// Create an extension with an explicitly selected root embedding.
    pub fn from_polynomial_with_embedding(
        poly: MultivariatePolynomial<R, u16>,
        root_index: usize,
    ) -> AlgebraicExtension<R> {
        AlgebraicExtension {
            poly: Arc::new(poly),
            embedding: AlgebraicEmbedding::Indexed(root_index),
            imaginary_unit: Arc::default(),
        }
    }

    /// Embed a base-ring coefficient as a constant extension element.
    pub fn constant(&self, c: R::Element) -> AlgebraicNumber<R> {
        AlgebraicNumber {
            poly: self.poly.constant(c),
        }
    }

    /// Return the residue class of the defining polynomial's variable.
    pub fn generator(&self) -> AlgebraicNumber<R> {
        self.element_from_polynomial(self.poly.one().mul_exp(&[1]))
    }

    /// Return the polynomial defining this extension.
    pub fn poly(&self) -> &MultivariatePolynomial<R, u16> {
        &self.poly
    }

    /// Return the selected root index of the defining polynomial.
    pub fn embedding(&self) -> AlgebraicEmbedding {
        self.embedding.clone()
    }

    /// Map the defining polynomial and its embedding to a finite field.
    pub fn to_finite_field<UField: FiniteFieldWorkspace>(
        &self,
        field: &FiniteField<UField>,
    ) -> AlgebraicExtension<FiniteField<UField>>
    where
        R::Element: ToFiniteField<UField>,
        FiniteField<UField>: FiniteFieldCore<UField>,
    {
        AlgebraicExtension {
            poly: Arc::new(
                self.poly
                    .map_coeff(|c| c.to_finite_field(field), field.clone()),
            ),
            embedding: AlgebraicEmbedding::Indexed(0),
            imaginary_unit: Arc::default(),
        }
    }

    /// Reduce `poly` modulo the defining polynomial.
    ///
    /// Returns an error when `poly` is not univariate in the extension's
    /// generator.
    pub fn try_element_from_polynomial(
        &self,
        poly: MultivariatePolynomial<R, u16>,
    ) -> Result<<Self as Set>::Element, String> {
        if poly.nvars() == 0 {
            let mut new_poly = poly;
            new_poly.set_variables(self.poly.variables().clone());
            new_poly.exponents = vec![0; new_poly.coefficients.len()];

            return Ok(AlgebraicNumber { poly: new_poly });
        }

        if poly.nvars() != 1 {
            return Err(format!(
                "Polynomial has {} variables, expected 1",
                poly.nvars()
            ));
        }

        if poly.get_vars_ref()[0] != self.poly.get_vars_ref()[0] {
            return Err(format!(
                "Polynomial variable {:?} does not match extension variable {:?}",
                poly.get_vars_ref()[0],
                self.poly.get_vars_ref()[0]
            ));
        }

        if poly.degree(0) >= self.poly.degree(0) {
            Ok(AlgebraicNumber {
                poly: poly.quot_rem_univariate_monic(&self.poly).1,
            })
        } else {
            Ok(AlgebraicNumber { poly })
        }
    }

    /// Reduce `poly` modulo the defining polynomial.
    ///
    /// # Panics
    ///
    /// Panics when `poly` is not univariate in the extension's generator.
    pub fn element_from_polynomial(
        &self,
        poly: MultivariatePolynomial<R, u16>,
    ) -> <Self as Set>::Element {
        self.try_element_from_polynomial(poly).unwrap()
    }

    /// Get a variable that is not already used in the polynomial.
    pub(crate) fn fresh_variable(&self) -> PolyVariable {
        match self.poly.get_vars_ref()[0] {
            PolyVariable::Temporary(i) => PolyVariable::Temporary(i + 1),
            _ => PolyVariable::Temporary(0),
        }
    }
}

impl<R: EuclideanDomain> AlgebraicExtension<R> {
    /// Create a new algebraic extension `R(i)`.
    /// This ring can be used to convert expressions with complex coefficients
    /// to polynomials.
    ///
    /// # Examples
    ///
    /// Creating Gaussian rationals:
    /// ```rust
    /// use symbolica::prelude::*;
    /// let Q_i = AlgebraicExtension::complex(Q);
    /// let poly = parse!("(-1+6𝑖)*x+(4+2𝑖)*x^2+3𝑖").to_polynomial::<_, u8>(&Q_i, None);
    /// assert_eq!(poly.factor().len(), 3);
    /// ```
    pub fn complex(ring: R) -> Self {
        let poly = MultivariatePolynomial::new(
            &ring,
            Some(2),
            Arc::new(vec![imaginary_unit_generator().into()]),
        );

        let poly = poly.monomial(ring.one(), vec![2]) + poly.constant(ring.one());

        let field = AlgebraicExtension {
            poly: Arc::new(poly),
            embedding: AlgebraicEmbedding::Indexed(1),
            imaginary_unit: Arc::default(),
        };
        let _ = field.imaginary_unit.set(field.generator());
        field
    }

    /// Converts an algebraic number to an atom.
    /// For a version that simplifies the representation, see [AlgebraicExtension::element_to_atom_simplified].
    pub fn element_to_atom(&self, element: &<Self as Set>::Element) -> Atom
    where
        R::Element: Into<crate::coefficient::Coefficient>,
    {
        let mut p = self.poly.as_ref().clone();
        let variable = p.get_vars_ref()[0].clone();
        if variable != PolyVariable::Symbol(root_var()) {
            p.rename_variable(&variable, &PolyVariable::Symbol(root_var()));
        }
        let root = match &self.embedding {
            AlgebraicEmbedding::Isolated(root) => root.to_atom(),
            AlgebraicEmbedding::Indexed(index) => p.to_expression().root(*index),
        };

        // TODO: try simplification here

        let mut res = Atom::Zero;
        for t in element.poly() {
            let coefficient = t.coefficient.clone().into();
            if t.exponents[0] == 0 {
                res += coefficient;
            } else {
                res += root.pow(t.exponents[0]) * coefficient;
            }
        }
        return res;
    }
}

impl AlgebraicExtension<Q> {
    fn imaginary_unit_defining_polynomial() -> MultivariatePolynomial<Q, u16> {
        let variable = PolyVariable::Temporary(0);
        let mut polynomial =
            MultivariatePolynomial::new(&Q, Some(2), Arc::new(vec![variable.clone()]));
        polynomial = polynomial.variable(&variable).unwrap().pow(2) + polynomial.one();
        polynomial
    }

    /// Converts an algebraic number to an atom, simplifying the representation if possible.
    /// For a version that does not simplify, see [AlgebraicExtension::element_to_atom].
    pub fn element_to_atom_simplified(&self, element: &AlgebraicNumber<Q>) -> Atom {
        if element.poly.is_constant() {
            return element.poly.get_constant().into();
        }

        let s = self.simplify(element);
        let mut p = s.poly.as_ref().clone();
        let variable = p.get_vars_ref()[0].clone();
        if variable != PolyVariable::Symbol(root_var()) {
            p.rename_variable(&variable, &PolyVariable::Symbol(root_var()));
        }

        p.to_expression().root(
            s.embedding
                .index()
                .expect("a simplified field has a canonical embedding"),
        )
    }
}

impl<R: Ring> std::fmt::Debug for AlgebraicExtension<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, " % {:?}", self.poly)
    }
}

fn algebraic_polynomial_for_display<R: Ring>(
    polynomial: &MultivariatePolynomial<R, u16>,
) -> Cow<'_, MultivariatePolynomial<R, u16>> {
    let Some(PolyVariable::Temporary(_)) = polynomial.get_vars_ref().first() else {
        return Cow::Borrowed(polynomial);
    };

    let mut polynomial = polynomial.clone();
    let generator = polynomial.get_vars_ref()[0].clone();
    polynomial.rename_variable(&generator, &PolyVariable::Symbol(root_var()));
    Cow::Owned(polynomial)
}

impl<R: Ring> std::fmt::Display for AlgebraicExtension<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.poly.degree(0) <= 1 {
            return Ok(());
        }

        f.write_str(" % ")?;
        std::fmt::Display::fmt(&algebraic_polynomial_for_display(&self.poly), f)
    }
}

/// A number in an algebraic number field.
///
/// # Examples
///
/// ```
/// use symbolica::prelude::*;
///
/// let extension = AlgebraicExtension::new(parse!("x^2-2").to_polynomial(&Q, None));
/// let sqrt_2 = extension.element_from_polynomial(parse!("x").to_polynomial::<_, u16>(&Q, None));
///
/// let square = extension.mul(&sqrt_2, &sqrt_2);
/// assert_eq!(
///      square,
///      extension.element_from_polynomial(parse!("2").to_polynomial(&Q, None))
/// );
///```
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct AlgebraicNumber<R: Ring> {
    pub(crate) poly: MultivariatePolynomial<R, u16>,
}

impl<R: Ring> InternalOrdering for AlgebraicNumber<R> {
    fn internal_cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.poly.internal_cmp(&other.poly)
    }
}

impl<R: Ring> std::fmt::Debug for AlgebraicNumber<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.poly)
    }
}

impl<P: crate::printer::Printer, R: Ring> crate::printer::Printable<P> for AlgebraicNumber<R>
where
    MultivariatePolynomial<R, u16>: crate::printer::Printable<P>,
{
    fn print_to(&self, p: &mut P) -> crate::printer::PrintResult<P> {
        algebraic_polynomial_for_display(&self.poly).print_to(p)
    }
}

impl<R: Ring> std::fmt::Display for AlgebraicNumber<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&algebraic_polynomial_for_display(&self.poly), f)
    }
}

impl<R: Ring> AlgebraicNumber<R> {
    /// Multiply the polynomial representation by a base-ring coefficient.
    pub fn scale(self, coefficient: R::Element) -> Self {
        AlgebraicNumber {
            poly: self.poly.mul_coeff(coefficient),
        }
    }

    /// Map every coefficient of this number to a finite field.
    pub fn to_finite_field<UField: FiniteFieldWorkspace>(
        &self,
        field: &FiniteField<UField>,
    ) -> AlgebraicNumber<FiniteField<UField>>
    where
        R::Element: ToFiniteField<UField>,
        FiniteField<UField>: FiniteFieldCore<UField>,
    {
        AlgebraicNumber {
            poly: self
                .poly
                .map_coeff(|c| c.to_finite_field(field), field.clone()),
        }
    }

    /// Consume this number and return its reduced polynomial representation.
    pub fn into_polynomial(self) -> MultivariatePolynomial<R, u16> {
        self.poly
    }

    /// Return the reduced polynomial representation of this number.
    pub fn poly(&self) -> &MultivariatePolynomial<R, u16> {
        &self.poly
    }
}

impl<R: EuclideanDomain> Set for AlgebraicExtension<R> {
    type Element = AlgebraicNumber<R>;

    fn size(&self) -> Option<Integer> {
        self.poly
            .ring()
            .size()
            .map(|s| s.pow(self.poly.degree(0) as u64))
    }
}

impl<R: EuclideanDomain> RingOps<AlgebraicNumber<R>> for AlgebraicExtension<R> {
    fn add(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        AlgebraicNumber {
            poly: a.poly + b.poly,
        }
    }

    fn sub(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        AlgebraicNumber {
            poly: a.poly - b.poly,
        }
    }

    fn mul(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        AlgebraicNumber {
            poly: (&a.poly * &b.poly).quot_rem_univariate_monic(&self.poly).1,
        }
    }

    fn add_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = self.add(&*a, &b);
    }

    fn sub_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = self.sub(&*a, &b);
    }

    fn mul_assign(&self, a: &mut Self::Element, b: Self::Element) {
        *a = self.mul(&*a, &b);
    }

    fn add_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        *a = self.add(&*a, &self.mul(b, c));
    }

    fn sub_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        *a = self.sub(&*a, &self.mul(b, c));
    }

    fn neg(&self, a: Self::Element) -> Self::Element {
        AlgebraicNumber { poly: -a.poly }
    }
}

impl<R: EuclideanDomain> RingOps<&AlgebraicNumber<R>> for AlgebraicExtension<R> {
    fn add(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        AlgebraicNumber {
            poly: &a.poly + &b.poly,
        }
    }

    fn sub(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        AlgebraicNumber {
            poly: &a.poly - &b.poly,
        }
    }

    fn mul(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        AlgebraicNumber {
            poly: (&a.poly * &b.poly).quot_rem_univariate_monic(&self.poly).1,
        }
    }

    fn add_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.add(&*a, b);
    }

    fn sub_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.sub(&*a, b);
    }

    fn mul_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.mul(&*a, b);
    }

    fn add_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        *a = self.add(&*a, &self.mul(b, c));
    }

    fn sub_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        *a = self.sub(&*a, &self.mul(b, c));
    }

    fn neg(&self, a: &Self::Element) -> Self::Element {
        AlgebraicNumber {
            poly: -a.poly.clone(),
        }
    }
}

impl<P: crate::printer::Printer, R: EuclideanDomain> crate::printer::PrintableRing<P>
    for AlgebraicExtension<R>
where
    AlgebraicNumber<R>: crate::printer::Printable<P>,
{
    fn print_element(&self, element: &Self::Element, p: &mut P) -> crate::printer::PrintResult<P> {
        crate::printer::Printable::print_to(element, p)
    }
}

impl<R: EuclideanDomain> Ring for AlgebraicExtension<R> {
    fn kernels(&self) -> crate::kernels::RingKernels<'_, Self::Element> {
        crate::kernels::RingKernels::empty().with_checked_polynomial_division(self)
    }

    fn zero(&self) -> Self::Element {
        AlgebraicNumber {
            poly: self.poly.zero(),
        }
    }

    fn one(&self) -> Self::Element {
        AlgebraicNumber {
            poly: self.poly.one(),
        }
    }

    fn nth(&self, n: Integer) -> Self::Element {
        AlgebraicNumber {
            poly: self.poly.constant(self.poly.ring().nth(n)),
        }
    }

    fn pow(&self, b: &Self::Element, mut e: u64) -> Self::Element {
        let mut result = self.one();
        let mut power = b.clone();
        while e > 0 {
            if e & 1 == 1 {
                result = self.mul(&result, &power);
            }
            e >>= 1;
            if e > 0 {
                power = self.mul(&power, &power);
            }
        }
        result
    }

    fn is_zero(&self, a: &Self::Element) -> bool {
        a.poly.is_zero()
    }

    fn is_one(&self, a: &Self::Element) -> bool {
        a.poly.is_one()
    }

    fn one_is_gcd_unit() -> bool {
        true
    }

    fn characteristic(&self) -> Integer {
        self.poly.ring().characteristic()
    }

    fn try_inv(&self, a: &Self::Element) -> Option<Self::Element> {
        self.try_div(&self.one(), a)
    }

    /// Attempt to divide `a` by `b`, returning `None` if `b` is zero.
    /// This routine is slow, as it solves a linear system to compute the quotient.
    fn try_div(&self, a: &Self::Element, b: &Self::Element) -> Option<Self::Element> {
        if self.is_zero(b) {
            return None;
        }

        // solve the linear system (c_0 + c_1*x + c_(d-1)*x^(d-1)) * b % self = a
        // TODO: use the inverse if R is a field (requires specialization)
        let d = self.poly.degree(0) as usize;
        let mut m = vec![self.poly.ring().zero(); d * d];

        let mut f = self.one();

        for e in 0..d {
            let c = self.mul(b, &f);
            for monomial in &c.poly {
                m[monomial.exponents[0] as usize * d + e] = monomial.coefficient.clone();
            }
            f.poly.exponents[0] += 1;
        }

        let mut rhs = vec![self.poly.ring().zero(); d];
        for monomial in &a.poly {
            rhs[monomial.exponents[0] as usize] = monomial.coefficient.clone();
        }

        let m = Matrix::from_linear(m, d as u32, d as u32, self.poly.ring().clone()).unwrap();
        let rhs = Matrix::new_vec(rhs, self.poly.ring().clone());

        if let Ok(s) = m.solve_fraction_free(&rhs) {
            let mut new_poly = self.poly.zero();
            for (p, c) in s.into_vec().into_iter().enumerate() {
                new_poly = &new_poly + &new_poly.monomial(c, vec![p as u16]);
            }

            Some(AlgebraicNumber { poly: new_poly })
        } else {
            None
        }
    }

    fn format_mathml<W: std::fmt::Write>(
        &self,
        element: &Self::Element,
        opts: &crate::printer::legacy::PrintOptions,
        state: crate::printer::legacy::PrintState,
        f: &mut W,
    ) -> Result<bool, std::fmt::Error> {
        opts.write_in_mathml(self, element, state, f)
    }

    fn format<W: std::fmt::Write>(
        &self,
        element: &Self::Element,
        opts: &crate::printer::legacy::PrintOptions,
        state: crate::printer::legacy::PrintState,
        f: &mut W,
    ) -> Result<bool, std::fmt::Error> {
        crate::printer::AlgebraicSource::legacy_format(
            algebraic_polynomial_for_display(&element.poly).as_ref(),
            opts,
            state,
            f,
        )
    }
}

impl<R> UniformlySampleableRing for AlgebraicExtension<R>
where
    R: EuclideanDomain + UniformlySampleableRing,
{
    fn uniform_sampling_policy(&self) -> Self::SamplingPolicy {
        AlgebraicSamplingPolicy::new(self.poly.ring().uniform_sampling_policy())
    }
}

impl<R> SampleableRing for AlgebraicExtension<R>
where
    R: EuclideanDomain + SampleableRing,
{
    type SamplingPolicy = AlgebraicSamplingPolicy<R::SamplingPolicy>;

    fn sample<G: rand::RngCore + ?Sized>(
        &self,
        rng: &mut G,
        policy: &Self::SamplingPolicy,
    ) -> Self::Element {
        let basis_size = self.poly.degree(0) as usize;
        let coefficients = policy.max_degree.map_or(basis_size, |degree| {
            degree.saturating_add(1).min(basis_size)
        });
        let mut poly = self.poly.zero_with_capacity(coefficients);
        for i in 0..coefficients {
            let coefficient = self.poly.ring().sample(rng, &policy.coefficient);
            poly.append_monomial(coefficient, &[i as u16]);
        }
        AlgebraicNumber { poly }
    }
}

impl<R: Field> EuclideanDomain for AlgebraicExtension<R> {
    fn rem(&self, _a: &Self::Element, _b: &Self::Element) -> Self::Element {
        // TODO: due to the remainder requiring an inverse, we need to have R be a field
        // instead of a Euclidean domain. Relax this condition by doing a pseudo-division
        // to get the case where rem = 0 without requiring a field?
        self.zero()
    }

    fn quot_rem(&self, a: &Self::Element, b: &Self::Element) -> (Self::Element, Self::Element) {
        (self.div(a, b), self.zero())
    }

    fn gcd(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        let c1 = a.poly.content();
        let c2 = b.poly.content();
        AlgebraicNumber {
            poly: a.poly.constant(a.poly.ring().gcd(&c1, &c2)),
        }
    }
}

impl<R: Field> Field for AlgebraicExtension<R> {
    fn div(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        self.mul(a, &self.inv(b))
    }

    fn div_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.div(a, b);
    }

    fn inv(&self, a: &Self::Element) -> Self::Element {
        if a.poly.is_zero() {
            panic!("Division by zero");
        }

        AlgebraicNumber {
            poly: a.poly.eea_univariate(&self.poly).1,
        }
    }
}

impl<R: Ring> std::fmt::Debug for AlgebraicQuotient<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, " quotient {:?}", self.poly)
    }
}

impl<R: Ring> std::fmt::Display for AlgebraicQuotient<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, " quotient {}", self.poly)
    }
}

impl<R: EuclideanDomain> AlgebraicQuotient<R> {
    /// Construct `R[t]/(f)`.
    ///
    /// The polynomial must be monic and irreducible if the quotient is to be
    /// used as a field. This is not checked.
    pub fn new(poly: MultivariatePolynomial<R, u16>) -> Self {
        let extension = AlgebraicExtension::new(poly);
        Self {
            poly: extension.poly,
        }
    }

    /// Construct the degree-one quotient `R[t]/(t)`.
    pub fn trivial(ring: R) -> Self {
        let extension = AlgebraicExtension::trivial(ring);
        Self {
            poly: extension.poly,
        }
    }

    pub(crate) fn as_extension(&self) -> AlgebraicExtension<R> {
        AlgebraicExtension {
            poly: self.poly.clone(),
            embedding: AlgebraicEmbedding::Indexed(0),
            imaginary_unit: Arc::default(),
        }
    }

    /// Return the polynomial defining this formal quotient.
    pub fn poly(&self) -> &MultivariatePolynomial<R, u16> {
        &self.poly
    }

    /// Embed a base-ring coefficient as a constant quotient element.
    pub fn constant(&self, coefficient: R::Element) -> AlgebraicNumber<R> {
        AlgebraicNumber {
            poly: self.poly.constant(coefficient),
        }
    }

    /// Return the residue class of the defining polynomial's variable.
    pub fn generator(&self) -> AlgebraicNumber<R> {
        self.element_from_polynomial(self.poly.one().mul_exp(&[1]))
    }

    /// Reduce `polynomial` modulo the defining polynomial.
    pub fn try_element_from_polynomial(
        &self,
        polynomial: MultivariatePolynomial<R, u16>,
    ) -> Result<AlgebraicNumber<R>, String> {
        self.as_extension().try_element_from_polynomial(polynomial)
    }

    /// Reduce `polynomial` modulo the defining polynomial.
    ///
    /// # Panics
    ///
    /// Panics when `polynomial` is incompatible with this quotient.
    pub fn element_from_polynomial(
        &self,
        polynomial: MultivariatePolynomial<R, u16>,
    ) -> AlgebraicNumber<R> {
        self.try_element_from_polynomial(polynomial).unwrap()
    }

    pub(crate) fn fresh_variable(&self) -> PolyVariable {
        match self.poly.get_vars_ref()[0] {
            PolyVariable::Temporary(index) => PolyVariable::Temporary(index + 1),
            _ => PolyVariable::Temporary(0),
        }
    }
}

impl<R: EuclideanDomain> Set for AlgebraicQuotient<R> {
    type Element = AlgebraicNumber<R>;

    fn size(&self) -> Option<Integer> {
        self.as_extension().size()
    }
}

impl<R: EuclideanDomain> RingOps<AlgebraicNumber<R>> for AlgebraicQuotient<R> {
    fn add(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        self.as_extension().add(a, b)
    }

    fn sub(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        self.as_extension().sub(a, b)
    }

    fn mul(&self, a: Self::Element, b: Self::Element) -> Self::Element {
        self.as_extension().mul(a, b)
    }

    fn add_assign(&self, a: &mut Self::Element, b: Self::Element) {
        self.as_extension().add_assign(a, b)
    }

    fn sub_assign(&self, a: &mut Self::Element, b: Self::Element) {
        self.as_extension().sub_assign(a, b)
    }

    fn mul_assign(&self, a: &mut Self::Element, b: Self::Element) {
        self.as_extension().mul_assign(a, b)
    }

    fn add_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        self.as_extension().add_mul_assign(a, b, c)
    }

    fn sub_mul_assign(&self, a: &mut Self::Element, b: Self::Element, c: Self::Element) {
        self.as_extension().sub_mul_assign(a, b, c)
    }

    fn neg(&self, a: Self::Element) -> Self::Element {
        self.as_extension().neg(a)
    }
}

impl<R: EuclideanDomain> RingOps<&AlgebraicNumber<R>> for AlgebraicQuotient<R> {
    fn add(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        self.as_extension().add(a, b)
    }

    fn sub(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        self.as_extension().sub(a, b)
    }

    fn mul(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        self.as_extension().mul(a, b)
    }

    fn add_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        self.as_extension().add_assign(a, b)
    }

    fn sub_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        self.as_extension().sub_assign(a, b)
    }

    fn mul_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        self.as_extension().mul_assign(a, b)
    }

    fn add_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        self.as_extension().add_mul_assign(a, b, c)
    }

    fn sub_mul_assign(&self, a: &mut Self::Element, b: &Self::Element, c: &Self::Element) {
        self.as_extension().sub_mul_assign(a, b, c)
    }

    fn neg(&self, a: &Self::Element) -> Self::Element {
        self.as_extension().neg(a)
    }
}

impl<P: crate::printer::Printer, R: EuclideanDomain> crate::printer::PrintableRing<P>
    for AlgebraicQuotient<R>
where
    AlgebraicNumber<R>: crate::printer::Printable<P>,
{
    fn print_element(&self, element: &Self::Element, p: &mut P) -> crate::printer::PrintResult<P> {
        crate::printer::Printable::print_to(element, p)
    }
}

impl<R: EuclideanDomain> Ring for AlgebraicQuotient<R> {
    fn zero(&self) -> Self::Element {
        self.as_extension().zero()
    }

    fn one(&self) -> Self::Element {
        self.as_extension().one()
    }

    fn nth(&self, n: Integer) -> Self::Element {
        self.as_extension().nth(n)
    }

    fn pow(&self, b: &Self::Element, e: u64) -> Self::Element {
        self.as_extension().pow(b, e)
    }

    fn is_zero(&self, a: &Self::Element) -> bool {
        self.as_extension().is_zero(a)
    }

    fn is_one(&self, a: &Self::Element) -> bool {
        self.as_extension().is_one(a)
    }

    fn one_is_gcd_unit() -> bool {
        true
    }

    fn characteristic(&self) -> Integer {
        self.poly.ring().characteristic()
    }

    fn try_inv(&self, a: &Self::Element) -> Option<Self::Element> {
        self.as_extension().try_inv(a)
    }

    fn try_div(&self, a: &Self::Element, b: &Self::Element) -> Option<Self::Element> {
        self.as_extension().try_div(a, b)
    }

    fn format<W: std::fmt::Write>(
        &self,
        element: &Self::Element,
        opts: &crate::printer::legacy::PrintOptions,
        state: crate::printer::legacy::PrintState,
        f: &mut W,
    ) -> Result<bool, std::fmt::Error> {
        crate::printer::AlgebraicSource::legacy_format(
            algebraic_polynomial_for_display(&element.poly).as_ref(),
            opts,
            state,
            f,
        )
    }
}

impl<R> UniformlySampleableRing for AlgebraicQuotient<R>
where
    R: EuclideanDomain + UniformlySampleableRing,
{
    fn uniform_sampling_policy(&self) -> Self::SamplingPolicy {
        self.as_extension().uniform_sampling_policy()
    }
}

impl<R> SampleableRing for AlgebraicQuotient<R>
where
    R: EuclideanDomain + SampleableRing,
{
    type SamplingPolicy = AlgebraicSamplingPolicy<R::SamplingPolicy>;

    fn sample<G: rand::RngCore + ?Sized>(
        &self,
        rng: &mut G,
        policy: &Self::SamplingPolicy,
    ) -> Self::Element {
        self.as_extension().sample(rng, policy)
    }
}

impl<R: Field> EuclideanDomain for AlgebraicQuotient<R> {
    fn rem(&self, _a: &Self::Element, _b: &Self::Element) -> Self::Element {
        self.zero()
    }

    fn quot_rem(&self, a: &Self::Element, b: &Self::Element) -> (Self::Element, Self::Element) {
        (self.div(a, b), self.zero())
    }

    fn gcd(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        self.as_extension().gcd(a, b)
    }
}

impl<R: Field> Field for AlgebraicQuotient<R> {
    fn div(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        self.as_extension().div(a, b)
    }

    fn div_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        self.as_extension().div_assign(a, b)
    }

    fn inv(&self, a: &Self::Element) -> Self::Element {
        self.as_extension().inv(a)
    }
}

impl<R: Field + PolynomialGCD<u16>> AlgebraicQuotient<R> {
    /// Adjoin a formal root and collapse the resulting tower to one primitive
    /// quotient. The polynomial must be monic and irreducible.
    pub fn adjoin_formal(
        &self,
        polynomial: &MultivariatePolynomial<AlgebraicQuotient<R>>,
        new_symbol: Option<PolyVariable>,
    ) -> (AlgebraicQuotient<R>, AlgebraicNumber<R>, AlgebraicNumber<R>) {
        let (field, old_generator, new_generator, _) =
            self.adjoin_formal_with_shift(polynomial, new_symbol);
        (field, old_generator, new_generator)
    }

    pub(crate) fn adjoin_formal_with_shift(
        &self,
        polynomial: &MultivariatePolynomial<AlgebraicQuotient<R>>,
        new_symbol: Option<PolyVariable>,
    ) -> (
        AlgebraicQuotient<R>,
        AlgebraicNumber<R>,
        AlgebraicNumber<R>,
        usize,
    ) {
        assert_eq!(self, polynomial.ring());
        let extension = self.as_extension();
        let polynomial = polynomial.map_coeff(|coefficient| coefficient.clone(), extension.clone());
        let (field, old_generator, new_generator, shift) =
            extension.adjoin_formal_with_shift(&polynomial, new_symbol);
        (
            AlgebraicQuotient { poly: field.poly },
            old_generator,
            new_generator,
            shift,
        )
    }
}

impl<R: Field> AlgebraicExtension<R> {
    /// Compute the monic minimal polynomial of `element` over the base field `R`.
    ///
    /// The first linear dependence between successive powers of `element` in
    /// this finite-dimensional extension determines the polynomial. This
    /// method returns only that polynomial; when `R` has analytic embeddings,
    /// the caller must separately identify which root represents `element`.
    pub fn minimal_polynomial_of_element(
        &self,
        element: &AlgebraicNumber<R>,
    ) -> MultivariatePolynomial<R, u16> {
        let mut polys = vec![];

        let mut x_i = self.one();
        for _ in 0..=self.poly.degree(0) {
            x_i = self.mul(&x_i, element);
            polys.push(x_i.clone());

            // solve system c_0 + c_1 x + c_i x^2 + ... + x^i = 0
            let ncols = self.poly.degree(0).to_u32() as usize;

            let mut m = vec![self.poly.ring().zero(); polys.len() * ncols];
            for (row, p) in m.chunks_mut(ncols).zip(&polys) {
                for monomial in &p.poly {
                    row[monomial.exponents[0].to_u32() as usize] = monomial.coefficient.clone();
                }
            }

            let mut rhs = m.split_off((polys.len() - 1) * ncols);
            for e in &mut rhs {
                *e = self.poly.ring().neg(&*e);
            }

            if polys.len() == 1 {
                continue;
            }

            // TODO: recycle matrix
            let mat = Matrix::from_linear(
                m,
                (polys.len() - 1) as u32,
                ncols as u32,
                self.poly.ring().clone(),
            )
            .unwrap()
            .into_transposed();

            let rhs = Matrix::new_vec(rhs, self.poly.ring().clone());

            if let Ok(s) = mat.solve(&rhs) {
                let mut res = s.into_vec();
                res.push(self.poly.ring().one());
                let mut new_poly = self.poly.zero();
                for (p, c) in res.into_iter().enumerate() {
                    new_poly = &new_poly + &new_poly.monomial(c, vec![p as u16]);
                }

                return new_poly;
            }
        }

        unreachable!("Could not compute the minimal polynomial of an algebraic element");
    }
}

impl AlgebraicExtension<Q> {
    /// Create a new minimal field extension that has the algebraic number `x`
    /// as its generator, preserving the value selected by this field's
    /// embedding.
    pub fn simplify(&self, x: &AlgebraicNumber<Q>) -> AlgebraicExtension<Q> {
        let polynomial = self.minimal_polynomial_of_element(x);
        let embedding = self
            .root_index_of_element(x, &polynomial)
            .unwrap_or_else(|error| {
                panic!(
                    "Could not determine the embedding of a simplified algebraic number: {error}"
                )
            });
        AlgebraicExtension::from_polynomial_with_embedding(polynomial, embedding)
    }
}

impl<R: Field + PolynomialGCD<u16>> AlgebraicExtension<R> {
    /// Formally adjoin a root of a monic irreducible polynomial.
    ///
    /// This performs the primitive-element construction without selecting an
    /// analytic embedding. Irreducibility is required but not checked.
    pub fn adjoin_formal(
        &self,
        b: &MultivariatePolynomial<AlgebraicExtension<R>>,
        new_symbol: Option<PolyVariable>,
    ) -> (
        AlgebraicExtension<R>,
        AlgebraicNumber<R>,
        AlgebraicNumber<R>,
    ) {
        let (field, old_generator, new_generator, _) = self.adjoin_formal_with_shift(b, new_symbol);
        (field, old_generator, new_generator)
    }

    pub(crate) fn adjoin_formal_with_shift(
        &self,
        b: &MultivariatePolynomial<AlgebraicExtension<R>>,
        new_symbol: Option<PolyVariable>,
    ) -> (
        AlgebraicExtension<R>,
        AlgebraicNumber<R>,
        AlgebraicNumber<R>,
        usize,
    ) {
        assert_eq!(self, b.ring());

        let (_, s, g, r, linear_subresultant) = b.norm_with_shift_and_subresultant_data();
        self.adjoin_formal_from_norm(s, g, r, linear_subresultant, new_symbol)
    }

    fn adjoin_formal_from_norm(
        &self,
        s: usize,
        g: MultivariatePolynomial<R>,
        r: MultivariatePolynomial<R>,
        linear_subresultant: Option<(MultivariatePolynomial<R>, MultivariatePolynomial<R>)>,
        new_symbol: Option<PolyVariable>,
    ) -> (
        AlgebraicExtension<R>,
        AlgebraicNumber<R>,
        AlgebraicNumber<R>,
        usize,
    ) {
        let mut field = AlgebraicExtension::new(r);
        let mut old_generator = if let Some((constant, linear)) = linear_subresultant {
            let to_field_element = |coefficient: MultivariatePolynomial<R>| {
                let mut active_variables =
                    (0..coefficient.nvars()).filter(|&variable| coefficient.degree(variable) > 0);
                let polynomial = if let Some(variable) = active_variables.next() {
                    assert!(
                        active_variables.next().is_none(),
                        "a primitive linear subresultant coefficient must be univariate"
                    );
                    let mut polynomial = coefficient
                        .to_univariate_from_univariate(variable)
                        .to_multivariate::<u16>();
                    let variable = polynomial.get_vars_ref()[0].clone();
                    polynomial.rename_variable(&variable, &field.poly.get_vars_ref()[0]);
                    polynomial
                } else {
                    field.poly.constant(coefficient.get_constant())
                };
                field.element_from_polynomial(polynomial)
            };
            let constant = to_field_element(constant);
            let linear = to_field_element(linear);
            arith!(field, -(&constant / &linear))
        } else {
            let mut shifted = g.to_number_field(&field);
            let mut old_minimal_polynomial = self.poly.to_number_field(&field);

            shifted.unify_variables(&mut old_minimal_polynomial);
            let gcd = shifted.univariate_gcd(&old_minimal_polynomial);
            arith!(field, -(&gcd.get_constant() / &gcd.lcoeff()))
        };
        let mut new_generator = arith!(
            field,
            field.generator() - &old_generator * &field.nth(s.into())
        );

        if let Some(variable) = &new_symbol {
            let old_variable = &field.poly.get_vars_ref()[0];
            old_generator.poly.rename_variable(old_variable, variable);
            new_generator.poly.rename_variable(old_variable, variable);

            let mut new_polynomial = field.poly.as_ref().clone();
            new_polynomial.rename_variable(old_variable, variable);
            field = AlgebraicExtension {
                poly: Arc::new(new_polynomial),
                embedding: AlgebraicEmbedding::Indexed(0),
                imaginary_unit: Arc::default(),
            };
        }

        (field, old_generator, new_generator, s)
    }
}

impl<R: Field + PolynomialGCD<u16>> AlgebraicExtension<R> {
    /// Adjoin the current algebraic extension `R[a]` with `b`, whose minimal polynomial
    /// is `R[a][b]` and form `R[b]`. Also return the new representation of `a` and `b`.
    ///
    /// `b` must be irreducible over `R` and `R[a]`; this is not checked.
    ///
    /// If `new_symbol` is provided, the variable of the new extension will be renamed to it.
    /// Otherwise, the variable of the new extension will be the same as that of `b`.
    pub fn adjoin(
        &self,
        b: &MultivariatePolynomial<AlgebraicExtension<R>>,
        new_symbol: Option<PolyVariable>,
    ) -> (
        AlgebraicExtension<R>,
        <AlgebraicExtension<R> as Set>::Element,
        <AlgebraicExtension<R> as Set>::Element,
    )
    where
        AlgebraicExtension<R>: PolynomialGCD<u16> + Ring<Element = AlgebraicNumber<R>>,
        MultivariatePolynomial<R>: Factorize,
        MultivariatePolynomial<AlgebraicExtension<R>>: Factorize,
    {
        let (field, old_generator, new_generator, _) = self.adjoin_with_shift(b, new_symbol);
        (field, old_generator, new_generator)
    }

    /// Adjoin a root and also return the primitive-element shift.
    pub(crate) fn adjoin_with_shift(
        &self,
        b: &MultivariatePolynomial<AlgebraicExtension<R>>,
        new_symbol: Option<PolyVariable>,
    ) -> (
        AlgebraicExtension<R>,
        <AlgebraicExtension<R> as Set>::Element,
        <AlgebraicExtension<R> as Set>::Element,
        usize,
    )
    where
        AlgebraicExtension<R>: PolynomialGCD<u16> + Ring<Element = AlgebraicNumber<R>>,
        MultivariatePolynomial<R>: Factorize,
        MultivariatePolynomial<AlgebraicExtension<R>>: Factorize,
    {
        assert_eq!(self, b.ring());

        let (_, shift, shifted, norm, linear_subresultant) =
            b.norm_with_shift_and_subresultant_data();
        #[cfg(test)]
        assert!(norm.is_irreducible());
        self.adjoin_formal_from_norm(shift, shifted, norm, linear_subresultant, new_symbol)
    }
}

impl<R: Field + PolynomialGCD<E>, E: PositiveExponent>
    MultivariatePolynomial<AlgebraicExtension<R>, E>
{
    /// Get the norm of a non-constant square-free polynomial `f` in the algebraic number field.
    pub fn norm(&self) -> MultivariatePolynomial<R, E> {
        self.norm_with_shift_data().3
    }

    /// Get the norm of a non-constant square-free polynomial `f` in the algebraic number field.
    /// Returns `(v, s, g, r)` where `v` is the shifted variable, `s` is the number of steps,
    /// `g` is the shifted polynomial and `r` is the norm.
    pub(crate) fn norm_with_shift_data(
        &self,
    ) -> (
        usize,
        usize,
        MultivariatePolynomial<R, E>,
        MultivariatePolynomial<R, E>,
    ) {
        let (variable, shift, shifted, norm, _) = self.norm_with_shift_and_subresultant_data();
        (variable, shift, shifted, norm)
    }

    /// Compute norm data and retain a linear subresultant that expresses the
    /// old primitive generator in terms of the new one.
    fn norm_with_shift_and_subresultant_data(
        &self,
    ) -> (
        usize,
        usize,
        MultivariatePolynomial<R, E>,
        MultivariatePolynomial<R, E>,
        Option<(MultivariatePolynomial<R, E>, MultivariatePolynomial<R, E>)>,
    ) {
        assert!(!self.is_constant());

        let f = self.from_number_field();

        let alpha = f
            .get_vars()
            .iter()
            .position(|x| x == &self.ring().poly.variables()[0])
            .unwrap();

        let mut poly = f.zero();
        let mut exp = vec![E::zero(); f.nvars()];
        for x in self.ring().poly.into_iter() {
            exp[alpha] = E::from_u32(x.exponents[0] as u32);
            poly.append_monomial(x.coefficient.clone(), &exp);
        }

        let poly_uni = poly.to_univariate(alpha);

        let mut s = 0;
        loop {
            for v in 0..f.nvars() {
                if v == alpha || f.degree(v) == E::zero() {
                    continue;
                }

                // construct f(x-s*a)
                let alpha_poly = f.variable(&self.get_vars_ref()[v]).unwrap()
                    - f.variable(&self.ring().poly.variables()[0]).unwrap()
                        * &f.constant(f.ring().nth(s.into()));
                let g_multi = f.clone().replace_with_poly(v, &alpha_poly);
                let g_uni = g_multi.to_univariate(alpha);

                let (r, linear_subresultant) =
                    g_uni.resultant_brown_with_linear_subresultant(&poly_uni);

                let d = r.derivative(v);
                if r.gcd(&d).is_constant() {
                    return (v, s, g_multi, r, linear_subresultant);
                }
            }

            s += 1;
        }
    }
}

impl AlgebraicExtension<Q> {
    /// Select the principal d-th root of a nonzero, nonpositive-real element.
    /// Among its nonreal d-th roots the principal value has the largest real
    /// part, with positive imaginary part breaking the tie on the negative
    /// real axis. Root ordering and matching use certified rational enclosures.
    fn principal_radical(&self, base: &AlgebraicNumber<Q>, degree: u64) -> Result<Root<Q>, String> {
        if degree < 2 || self.is_zero(base) {
            return Err("Expected a nonzero radical of degree at least two".into());
        }
        let minimal = self.minimal_polynomial_of_element(base);
        let base_index = self.root_index_of_element(base, &minimal)?;
        let base_root = minimal
            .to_univariate_from_univariate(0)
            .root(base_index)
            .ok_or("Missing algebraic embedding")?;
        let mut polynomial = minimal.zero();
        for term in &minimal {
            let exponent = u64::from(term.exponents[0])
                .checked_mul(degree)
                .and_then(|e| u16::try_from(e).ok())
                .ok_or("Algebraic root degree exceeds the exponent range")?;
            polynomial.append_monomial(term.coefficient.clone(), &[exponent]);
        }
        let mut candidates = polynomial
            .to_univariate_from_univariate(0)
            .isolate_roots()
            .into_iter()
            .map(|(root, _)| root)
            .collect::<Vec<_>>();
        let power = minimal
            .zero()
            .monomial(Rational::one(), vec![degree as u16])
            .to_univariate_from_univariate(0);
        let matches = base_root
            .matching_roots(None, &mut candidates, Some(&power), degree as usize)
            .map_err(|error| error.to_string())?;
        for index in matches.into_iter().rev() {
            let candidate = &mut candidates[index];
            if matches!(
                candidate.classify_location(),
                RootLocation::Complex | RootLocation::Imaginary
            ) {
                let polynomial = candidate
                    .defining_polynomial()
                    .map_coeff(|c| c.re.clone(), Q)
                    .to_multivariate::<u16>();
                return Root::new(polynomial, candidate.index());
            }
        }
        Err("Could not select the principal complex radical".into())
    }

    /// Return the selected primitive root, using its structural embedding
    /// witness when this field was built from explicitly selected roots.
    fn isolated_embedding(&self) -> Option<IsolatedRoot> {
        let polynomial = self.poly.to_univariate_from_univariate(0);
        match &self.embedding {
            AlgebraicEmbedding::Indexed(index) => polynomial.root(*index),
            AlgebraicEmbedding::Isolated(root) => Some(root.as_ref().clone()),
        }
    }

    /// Resolve this field's selected embedding to a canonical root index.
    /// Cache-backed primitive embeddings pay for global ordering only when a
    /// caller explicitly needs that public index.
    fn canonical_embedding_index(&self) -> Result<usize, String> {
        if let AlgebraicEmbedding::Indexed(index) = &self.embedding {
            return Ok(*index);
        }

        let selected = self
            .isolated_embedding()
            .ok_or_else(|| "the selected embedding is missing from the root cache".to_string())?;
        let polynomial = self.poly.to_univariate_from_univariate(0);
        let mut roots = polynomial
            .isolate_roots()
            .into_iter()
            .map(|(root, _)| root)
            .collect::<Vec<_>>();
        selected
            .matching_roots(None, &mut roots, None, 1)
            .map(|matches| matches[0])
            .map_err(|error| format!("could not canonicalize the selected embedding: {error}"))
    }

    pub(crate) fn is_positive_real(&self, element: &AlgebraicNumber<Q>) -> Result<bool, String> {
        if self.is_zero(element) {
            return Ok(false);
        }
        if element.poly.is_constant() {
            return Ok(!element.poly.get_constant().is_negative());
        }

        let mut primitive_root = self.isolated_embedding().unwrap();
        let primitive_location = primitive_root.classify_location();

        if !matches!(primitive_location, RootLocation::Real | RootLocation::Zero) {
            let minimal_field = self.simplify(element);
            let element_embedding = minimal_field
                .embedding
                .index()
                .expect("a simplified field has a canonical embedding");
            let minimal_polynomial = minimal_field.poly.to_univariate_from_univariate(0);
            let mut root = minimal_polynomial.root(element_embedding).unwrap();
            let location = root.classify_location();
            if !matches!(location, RootLocation::Real | RootLocation::Zero) {
                return Ok(false);
            }
            return Ok(root.is_positive_real());
        }

        element
            .poly
            .to_univariate_from_univariate(0)
            .has_positive_real_part_at(&primitive_root)
            .map_err(|_| format!("Could not determine the sign of {} in {}", element, self))
    }

    /// Determine the sign of the real part at this field's embedding without
    /// first constructing a minimal polynomial for `element`.
    ///
    /// Returns an error if interval refinement cannot certify the sign of the
    /// real part.
    pub(crate) fn has_positive_real_part(
        &self,
        element: &AlgebraicNumber<Q>,
    ) -> Result<bool, String> {
        if element.poly.is_constant() {
            let constant = element.poly.get_constant();
            return Ok(!constant.is_negative() && !constant.is_zero());
        }

        let root = self.isolated_embedding().unwrap();
        element
            .poly
            .to_univariate_from_univariate(0)
            .has_positive_real_part_at(&root)
            .map_err(|_| {
                format!(
                    "Could not determine the sign of the real part of {} in {}",
                    element, self
                )
            })
    }

    fn root_index_of_element(
        &self,
        element: &AlgebraicNumber<Q>,
        polynomial: &MultivariatePolynomial<Q, u16>,
    ) -> Result<usize, String> {
        let polynomial = polynomial.to_univariate_from_univariate(0);
        let extension_root = self.isolated_embedding().unwrap();
        let mut roots = polynomial
            .isolate_roots()
            .into_iter()
            .map(|(root, _)| root)
            .collect::<Vec<_>>();
        let element_polynomial = element.poly.to_univariate_from_univariate(0);
        extension_root
            .matching_roots(Some(&element_polynomial), &mut roots, None, 1)
            .map(|matches| matches[0])
            .map_err(|_| format!("Could not identify {} as a root of {}", element, polynomial))
    }

    fn embedded_rational_root(
        &self,
        polynomial: &MultivariatePolynomial<Q, u16>,
        embedding: usize,
    ) -> Result<AlgebraicNumber<Q>, String> {
        let mut polynomial_over_self = polynomial.clone();
        polynomial_over_self.rename_variable(&polynomial.get_vars_ref()[0], &self.fresh_variable());
        let polynomial_over_self = polynomial_over_self.to_number_field(self);
        let factors = polynomial_over_self.factor();
        self.embedded_rational_root_from_factors(polynomial, embedding, &factors)
    }

    fn embedded_rational_root_from_factors(
        &self,
        polynomial: &MultivariatePolynomial<Q, u16>,
        embedding: usize,
        factors: &[(MultivariatePolynomial<AlgebraicExtension<Q>, u16>, usize)],
    ) -> Result<AlgebraicNumber<Q>, String> {
        let mut selected = None;

        for (factor, _) in factors {
            if factor.degree(0) != 1 {
                continue;
            }

            let candidate = arith!(self, -(&factor.get_constant() / &factor.lcoeff()));
            if self.root_index_of_element(&candidate, polynomial)? == embedding {
                if selected.is_some() {
                    return Err(format!(
                        "More than one field element matches root {} of {}",
                        embedding, polynomial
                    ));
                }
                selected = Some(candidate);
            }
        }

        selected.ok_or_else(|| {
            format!(
                "The current extension does not contain root {} of {}",
                embedding, polynomial
            )
        })
    }

    fn with_adjoined_rational_root_data(
        &self,
        polynomial: &MultivariatePolynomial<Q, u16>,
        embedding: usize,
    ) -> Option<(Self, AlgebraicNumber<Q>, AlgebraicNumber<Q>)> {
        let adjoining_i = embedding == 1
            && polynomial.nvars() == 1
            && polynomial.degree(0) == 2
            && Self::rational_binomial_data(polynomial) == Some((2, Rational::from(-1)));
        if adjoining_i && let Some(image) = self.imaginary_unit.get() {
            return Some((self.clone(), self.generator(), image.clone()));
        }

        let (field, old_generator, new_generator) =
            self.with_adjoined_rational_root_data_uncached(polynomial, embedding)?;
        self.transport_imaginary_unit(&field, &old_generator);
        if adjoining_i {
            let _ = field.imaginary_unit.set(new_generator.clone());
        }
        Some((field, old_generator, new_generator))
    }

    fn with_adjoined_rational_root_data_uncached(
        &self,
        polynomial: &MultivariatePolynomial<Q, u16>,
        embedding: usize,
    ) -> Option<(Self, AlgebraicNumber<Q>, AlgebraicNumber<Q>)> {
        let simplified = Root::new(polynomial.clone(), embedding)
            .ok()?
            .simplify()
            .ok()?;
        let polynomial = simplified.polynomial();
        let embedding = simplified.index();

        if self.poly.degree(0) == 1 {
            let extension =
                AlgebraicExtension::from_polynomial_with_embedding(polynomial.clone(), embedding);
            let old_value = arith!(Q, -(&self.poly.get_constant() / &self.poly.lcoeff()));
            let old_generator = extension.constant(old_value);
            let new_generator = extension.generator();
            return Some((extension, old_generator, new_generator));
        }

        let mut a = self.poly.degree(0) as usize;
        let mut b = polynomial.degree(0) as usize;
        while b != 0 {
            (a, b) = (b, a % b);
        }
        if a == 1 {
            let target = polynomial
                .to_univariate_from_univariate(0)
                .root(embedding)?;
            if let Some(extension) = self.adjoin_coprime_rational_binomial(polynomial, &target) {
                return Some(extension);
            }

            let mut polynomial_over_self = polynomial.clone();
            polynomial_over_self
                .rename_variable(&polynomial.get_vars_ref()[0], &self.fresh_variable());
            let polynomial_over_self = polynomial_over_self.to_number_field(self);
            return self.adjoin_with_rational_root_expression(&polynomial_over_self, &target, None);
        }

        let mut polynomial_over_self = polynomial.clone();
        polynomial_over_self.rename_variable(&polynomial.get_vars_ref()[0], &self.fresh_variable());
        let polynomial_over_self = polynomial_over_self.to_number_field(self);

        let factors = polynomial_over_self.factor();
        if let Ok(root) = self.embedded_rational_root_from_factors(polynomial, embedding, &factors)
        {
            return Some((self.clone(), self.generator(), root));
        }

        let target = polynomial
            .to_univariate_from_univariate(0)
            .root(embedding)?;

        let nonlinear_factors = factors
            .iter()
            .filter(|(factor, _)| factor.degree(0) > 1)
            .collect::<Vec<_>>();
        if let [factor] = nonlinear_factors.as_slice() {
            return self.adjoin_with_rational_root_expression(&factor.0, &target, None);
        }

        for (factor, _) in factors {
            let degree = factor.degree(0) as usize;
            if degree <= 1 {
                continue;
            }

            if let Some(extension) = self.adjoin_with_selected_rational_root(&factor, &target, None)
            {
                return Some(extension);
            }
        }

        None
    }

    /// Adjoin two coprime-degree binomial extensions through the product of
    /// their selected generators.
    ///
    /// If `alpha^m = a`, `beta^n = b`, and `gcd(m,n) = 1`, then
    /// `gamma = alpha beta` generates the compositum and satisfies
    /// `gamma^(mn) = a^n b^m`. Bezout inverses recover both old generators as
    /// monomials in `gamma`, so no resultant or number-field factorization is
    /// required.
    fn adjoin_coprime_rational_binomial(
        &self,
        polynomial: &MultivariatePolynomial<Q, u16>,
        target: &IsolatedRoot,
    ) -> Option<(Self, AlgebraicNumber<Q>, AlgebraicNumber<Q>)> {
        let (old_degree, old_power) = Self::rational_binomial_data(&self.poly)?;
        let (new_degree, new_power) = Self::rational_binomial_data(polynomial)?;
        let old_inverse =
            (1..old_degree).find(|inverse| (new_degree * inverse) % old_degree == 1)?;
        let new_inverse =
            (1..new_degree).find(|inverse| (old_degree * inverse) % new_degree == 1)?;

        let extension_degree = old_degree.checked_mul(new_degree)?;
        let extension_exponent = u16::try_from(extension_degree).ok()?;
        let old_exponent = new_degree.checked_mul(old_inverse)?;
        let new_exponent = old_degree.checked_mul(new_inverse)?;
        let old_power_exponent = (old_exponent - 1) / old_degree;
        let new_power_exponent = (new_exponent - 1) / new_degree;

        let primitive_power = arith!(
            Q,
            &old_power ^ (new_degree as u64) * &new_power ^ (old_degree as u64)
        );
        let variable = self.fresh_variable();
        let prototype = MultivariatePolynomial::new(&Q, Some(2), Arc::new(vec![variable.clone()]));
        let primitive_polynomial = prototype.monomial(Q.one(), vec![extension_exponent])
            - prototype.constant(primitive_power);

        let old_denominator = arith!(
            Q,
            &old_power ^ (old_power_exponent as u64) * &new_power ^ (old_inverse as u64)
        );
        let new_denominator = arith!(
            Q,
            &old_power ^ (new_inverse as u64) * &new_power ^ (new_power_exponent as u64)
        );

        let mut extension = AlgebraicExtension::new(primitive_polynomial);
        let old_generator = extension.element_from_polynomial(extension.poly.monomial(
            Q.inv(&old_denominator),
            vec![u16::try_from(old_exponent).ok()?],
        ));
        let new_generator = extension.element_from_polynomial(extension.poly.monomial(
            Q.inv(&new_denominator),
            vec![u16::try_from(new_exponent).ok()?],
        ));

        let old_root = self.isolated_embedding()?;
        let extension_polynomial = extension.poly.to_univariate_from_univariate(0);
        let selected_root =
            IsolatedRoot::from_rational_product(&extension_polynomial, &old_root, target);
        extension.set_embedding(AlgebraicEmbedding::Isolated(Arc::new(selected_root)));
        Some((extension, old_generator, new_generator))
    }

    /// Return `(degree, power)` for a rational binomial `x^degree - power`.
    fn rational_binomial_data(
        polynomial: &MultivariatePolynomial<Q, u16>,
    ) -> Option<(usize, Rational)> {
        let polynomial = polynomial.to_univariate_from_univariate(0);
        let degree = polynomial.degree();
        if degree <= 1
            || polynomial.coefficients()[1..degree]
                .iter()
                .any(|coefficient| !Q.is_zero(coefficient))
        {
            return None;
        }
        let power = arith!(
            Q,
            -(&polynomial.coefficients()[0] / &polynomial.coefficients()[degree])
        );
        (!Q.is_zero(&power)).then_some((degree, power))
    }

    /// Adjoin the sole nonlinear factor and retain the selected primitive root
    /// as the exact expression `target + shift * old_root`.
    fn adjoin_with_rational_root_expression(
        &self,
        polynomial: &MultivariatePolynomial<AlgebraicExtension<Q>, u16>,
        target: &IsolatedRoot,
        new_symbol: Option<PolyVariable>,
    ) -> Option<(Self, AlgebraicNumber<Q>, AlgebraicNumber<Q>)> {
        let old_root = self.isolated_embedding()?;
        let (mut extension, old_generator, new_generator, shift) =
            self.adjoin_with_shift(polynomial, new_symbol);
        let extension_polynomial = extension.poly.to_univariate_from_univariate(0);
        let selected_root = IsolatedRoot::from_rational_linear_combination(
            &extension_polynomial,
            &[
                (Rational::one(), target),
                (Rational::from(shift as u64), &old_root),
            ],
        );
        extension.set_embedding(AlgebraicEmbedding::Isolated(Arc::new(selected_root)));
        Some((extension, old_generator, new_generator))
    }

    /// Adjoin one factor whose selected generator is the supplied rational
    /// root. Only the primitive embedding compatible with both selected roots
    /// is retained.
    fn adjoin_with_selected_rational_root(
        &self,
        polynomial: &MultivariatePolynomial<AlgebraicExtension<Q>, u16>,
        target: &IsolatedRoot,
        new_symbol: Option<PolyVariable>,
    ) -> Option<(Self, AlgebraicNumber<Q>, AlgebraicNumber<Q>)> {
        let extension_degree = polynomial.degree(0) as usize;
        let (mut extension, old_generator, new_generator, shift) =
            self.adjoin_with_shift(polynomial, new_symbol);

        let old_polynomial = self.poly.to_univariate_from_univariate(0);
        let extension_polynomial = extension.poly.to_univariate_from_univariate(0);
        let old_root = self.isolated_embedding()?;
        let old_roots = old_polynomial
            .isolate_roots()
            .into_iter()
            .map(|(root, _)| root.to_float_center(64))
            .collect::<Vec<_>>();
        let new_roots = target
            .defining_polynomial()
            .isolate_roots()
            .into_iter()
            .map(|(root, _)| root.to_float_center(64))
            .collect::<Vec<_>>();
        let shift_float = Float::with_val(64, shift);
        let mut initial_guesses = Vec::with_capacity(old_roots.len() * new_roots.len());
        for old_root in &old_roots {
            for new_root in &new_roots {
                initial_guesses.push(new_root.clone() + old_root * &shift_float);
            }
        }
        let mut extension_roots = extension_polynomial
            .isolate_roots_with_initial_guesses(initial_guesses)
            .into_iter()
            .map(|(root, _)| root)
            .collect::<Vec<_>>();
        let old_generator_polynomial = old_generator.poly.to_univariate_from_univariate(0);
        let candidates = old_root
            .matching_roots(
                None,
                &mut extension_roots,
                Some(&old_generator_polynomial),
                extension_degree,
            )
            .unwrap_or_else(|error| {
                panic!(
                    "Could not select embeddings while adjoining roots of {}: {}",
                    polynomial, error
                )
            });

        let mut compatible_roots = candidates
            .iter()
            .map(|&candidate| extension_roots[candidate].clone())
            .collect::<Vec<_>>();
        let new_generator_polynomial = new_generator.poly.to_univariate_from_univariate(0);
        let selected = target
            .matching_roots(
                None,
                &mut compatible_roots,
                Some(&new_generator_polynomial),
                1,
            )
            .ok()?;
        extension.set_embedding(AlgebraicEmbedding::Indexed(candidates[selected[0]]));
        Some((extension, old_generator, new_generator))
    }

    fn with_adjoined_rational_root(
        &self,
        polynomial: &MultivariatePolynomial<Q, u16>,
        embedding: usize,
    ) -> Option<Self> {
        self.with_adjoined_rational_root_data(polynomial, embedding)
            .map(|(field, _, _)| field)
    }

    pub(crate) fn imaginary_unit(&self) -> Result<AlgebraicNumber<Q>, String> {
        if let Some(image) = self.imaginary_unit.get() {
            return Ok(image.clone());
        }

        let image = if let AlgebraicEmbedding::Indexed(index) = &self.embedding
            && *index <= 1
            && self.poly.nvars() == 1
            && self.poly.exponents == [0, 2]
            && self
                .poly
                .coefficients
                .iter()
                .all(|coefficient| coefficient.is_one())
        {
            if *index == 1 {
                self.generator()
            } else {
                self.neg(&self.generator())
            }
        } else {
            self.embedded_rational_root(&Self::imaginary_unit_defining_polynomial(), 1)?
        };

        let _ = self.imaginary_unit.set(image.clone());
        Ok(image)
    }

    fn cache_imaginary_unit_from_root(
        &self,
        polynomial: &MultivariatePolynomial<Q, u16>,
        embedding: usize,
        image: &AlgebraicNumber<Q>,
    ) {
        if embedding <= 1
            && polynomial.degree(0) == 2
            && Self::rational_binomial_data(polynomial) == Some((2, Rational::from(-1)))
        {
            let image = if embedding == 1 {
                image.clone()
            } else {
                self.neg(image)
            };
            let _ = self.imaginary_unit.set(image);
        }
    }

    fn transport_imaginary_unit(&self, field: &Self, old_generator: &AlgebraicNumber<Q>) {
        if field.imaginary_unit.get().is_none()
            && let Some(image) = self.imaginary_unit.get()
        {
            let image = AlgebraicContext::transport_element(image, field, old_generator);
            let _ = field.imaginary_unit.set(image);
        }
    }

    /// Adjoin the embedded extension `self[b]` and preserve the selected
    /// embeddings of both `self` and `b`.
    ///
    /// The result is represented as a simple extension over `Q`. Its embedding
    /// is the root of the primitive polynomial for which the returned
    /// representations of the old and new generators have the requested
    /// embeddings.
    pub fn adjoin_with_embedding(
        &self,
        b: &AlgebraicExtension<AlgebraicExtension<Q>>,
        new_symbol: Option<PolyVariable>,
    ) -> (
        AlgebraicExtension<Q>,
        <AlgebraicExtension<Q> as Set>::Element,
        <AlgebraicExtension<Q> as Set>::Element,
    ) {
        let (field, old_generator, new_generator, _) =
            self.adjoin_with_embedding_and_generator_field(b, new_symbol);
        (field, old_generator, new_generator)
    }

    /// Adjoin the selected root and also return the minimal embedded field of
    /// the new generator, reusing data computed while ordering the adjunction.
    pub(crate) fn adjoin_with_embedding_and_generator_field(
        &self,
        b: &AlgebraicExtension<AlgebraicExtension<Q>>,
        new_symbol: Option<PolyVariable>,
    ) -> (
        AlgebraicExtension<Q>,
        <AlgebraicExtension<Q> as Set>::Element,
        <AlgebraicExtension<Q> as Set>::Element,
        AlgebraicExtension<Q>,
    ) {
        let embedding = b
            .embedding
            .index()
            .expect("a root over the current field must use an indexed branch");
        let (
            mut extensions,
            old_generator,
            new_generator,
            new_generator_minimal_poly,
            mut new_generator_embeddings,
        ) = self.adjoin_with_all_embeddings_and_generator_data(&b.poly, new_symbol);
        assert!(
            embedding < extensions.len(),
            "Embedding index {} is out of bounds for polynomial of degree {}",
            embedding,
            extensions.len()
        );
        let new_generator_embedding = new_generator_embeddings.swap_remove(embedding);
        (
            extensions.swap_remove(embedding),
            old_generator,
            new_generator,
            AlgebraicExtension::from_polynomial_with_embedding(
                new_generator_minimal_poly,
                new_generator_embedding,
            ),
        )
    }

    /// Adjoin every embedding of an irreducible polynomial over `self`.
    #[cfg(test)]
    pub(crate) fn adjoin_with_all_embeddings(
        &self,
        polynomial: &MultivariatePolynomial<AlgebraicExtension<Q>, u16>,
        new_symbol: Option<PolyVariable>,
    ) -> (
        Vec<AlgebraicExtension<Q>>,
        <AlgebraicExtension<Q> as Set>::Element,
        <AlgebraicExtension<Q> as Set>::Element,
    ) {
        let (extensions, old_generator, new_generator, _, _) =
            self.adjoin_with_all_embeddings_and_generator_data(polynomial, new_symbol);
        (extensions, old_generator, new_generator)
    }

    fn adjoin_with_all_embeddings_and_generator_data(
        &self,
        polynomial: &MultivariatePolynomial<AlgebraicExtension<Q>, u16>,
        new_symbol: Option<PolyVariable>,
    ) -> (
        Vec<AlgebraicExtension<Q>>,
        <AlgebraicExtension<Q> as Set>::Element,
        <AlgebraicExtension<Q> as Set>::Element,
        MultivariatePolynomial<Q, u16>,
        Vec<usize>,
    ) {
        assert_eq!(
            self,
            polynomial.ring(),
            "The base field of the adjoined extension does not match"
        );

        let extension_degree = polynomial.degree(0) as usize;

        if self.poly.degree(0) == 1 {
            let mut rational_polynomial = polynomial.map_coeff(
                |coefficient| {
                    assert!(
                        coefficient.poly.is_constant(),
                        "an element of a degree-one extension must be constant"
                    );
                    coefficient.poly.get_constant()
                },
                Q,
            );
            if let Some(new_symbol) = new_symbol {
                let active_variable = (0..rational_polynomial.nvars())
                    .find(|&variable| rational_polynomial.degree(variable) > 0)
                    .expect("the adjoined polynomial must be non-constant");
                let old_symbol = rational_polynomial.get_vars_ref()[active_variable].clone();
                rational_polynomial.rename_variable(&old_symbol, &new_symbol);
            }

            let extension = AlgebraicExtension::new(rational_polynomial);
            let old_value = arith!(Q, -(&self.poly.get_constant() / &self.poly.lcoeff()));
            let old_generator = extension.constant(old_value);
            let new_generator = extension.generator();
            let new_generator_minimal_poly = extension.poly.as_ref().clone();
            let extensions = (0..extension_degree)
                .map(|embedding| {
                    let mut field = extension.clone();
                    field.set_embedding(AlgebraicEmbedding::Indexed(embedding));
                    field.cache_imaginary_unit_from_root(
                        &new_generator_minimal_poly,
                        embedding,
                        &new_generator,
                    );
                    field
                })
                .collect();

            return (
                extensions,
                old_generator,
                new_generator,
                new_generator_minimal_poly,
                (0..extension_degree).collect(),
            );
        }

        let (extension, old_generator, new_generator) = self.adjoin(polynomial, new_symbol);

        // The minimal polynomial of the image of b lets us reuse the rational
        // complex-root cache to put the roots over the selected embedding of
        // self into the same canonical order as b.
        let new_generator_minimal_poly = extension.minimal_polynomial_of_element(&new_generator);
        let extension_poly = extension.poly.to_univariate_from_univariate(0);
        let new_generator_poly = new_generator_minimal_poly.to_univariate_from_univariate(0);

        let old_root = self.isolated_embedding().unwrap();
        let mut extension_roots = extension_poly
            .isolate_roots()
            .into_iter()
            .map(|(root, _)| root)
            .collect::<Vec<_>>();
        let mut new_generator_roots = new_generator_poly
            .isolate_roots()
            .into_iter()
            .map(|(root, _)| root)
            .collect::<Vec<_>>();
        let old_generator_polynomial = old_generator.poly.to_univariate_from_univariate(0);
        let candidates = old_root
            .matching_roots(
                None,
                &mut extension_roots,
                Some(&old_generator_polynomial),
                extension_degree,
            )
            .unwrap_or_else(|error| {
                panic!(
                    "Could not select embeddings while adjoining roots of {}: {}",
                    polynomial, error
                )
            });

        let new_generator_polynomial = new_generator.poly.to_univariate_from_univariate(0);
        let mut ordered_candidates = candidates
            .into_iter()
            .map(|candidate| {
                let new_generator_embedding = extension_roots[candidate]
                    .matching_roots(
                        Some(&new_generator_polynomial),
                        &mut new_generator_roots,
                        None,
                        1,
                    )
                    .map(|matches| matches[0])
                    .unwrap_or_else(|error| {
                        panic!(
                            "Could not order an embedding while adjoining roots of {}: {}",
                            polynomial, error
                        )
                    });
                (new_generator_embedding, candidate)
            })
            .collect::<Vec<_>>();
        ordered_candidates.sort_unstable();
        assert!(
            !ordered_candidates
                .windows(2)
                .any(|pair| pair[0].0 == pair[1].0),
            "two extension embeddings map to the same new-generator embedding"
        );

        let (new_generator_embeddings, extensions): (Vec<_>, Vec<_>) = ordered_candidates
            .into_iter()
            .map(|(new_generator_embedding, embedding)| {
                let mut field = extension.clone();
                field.set_embedding(AlgebraicEmbedding::Indexed(embedding));
                self.transport_imaginary_unit(&field, &old_generator);
                field.cache_imaginary_unit_from_root(
                    &new_generator_minimal_poly,
                    new_generator_embedding,
                    &new_generator,
                );
                (new_generator_embedding, field)
            })
            .unzip();
        (
            extensions,
            old_generator,
            new_generator,
            new_generator_minimal_poly,
            new_generator_embeddings,
        )
    }

    /// Determine if the algebraic number is negative.
    /// This requires the embedding information to be set.
    pub fn is_negative(&self, element: &AlgebraicNumber<Q>) -> Result<bool, String> {
        self.try_sign(element).map(Ordering::is_lt)
    }

    /// Determine if the algebraic number is positive.
    /// This requires the embedding information to be set.
    pub fn is_positive(&self, element: &AlgebraicNumber<Q>) -> Result<bool, String> {
        self.try_sign(element).map(Ordering::is_gt)
    }
}

impl RealEmbedding for AlgebraicExtension<Q> {
    type Error = String;

    fn try_sign(&self, element: &AlgebraicNumber<Q>) -> Result<Ordering, Self::Error> {
        if self.is_zero(element) {
            return Ok(Ordering::Equal);
        }
        if element.poly.is_constant() {
            return Ok(OrderedRing::cmp(
                &Q,
                &element.poly.get_constant(),
                &Rational::zero(),
            ));
        }

        let mut primitive_root = self.isolated_embedding().unwrap();
        let primitive_location = primitive_root.classify_location();

        if matches!(primitive_location, RootLocation::Real | RootLocation::Zero) {
            return self.is_positive_real(element).map(|positive| {
                if positive {
                    Ordering::Greater
                } else {
                    Ordering::Less
                }
            });
        }

        let minimal_field = self.simplify(element);
        let minimal_polynomial = minimal_field.poly.to_univariate_from_univariate(0);
        let mut root = minimal_polynomial
            .root(
                minimal_field
                    .embedding
                    .index()
                    .expect("a simplified field has a canonical embedding"),
            )
            .unwrap();
        let location = root.classify_location();
        if !matches!(location, RootLocation::Real | RootLocation::Zero) {
            return Err(format!(
                "{} does not have a real image in {}",
                element, self
            ));
        }

        minimal_field
            .is_positive_real(&minimal_field.generator())
            .map(|positive| {
                if positive {
                    Ordering::Greater
                } else {
                    Ordering::Less
                }
            })
    }

    fn try_cmp(
        &self,
        a: &AlgebraicNumber<Q>,
        b: &AlgebraicNumber<Q>,
    ) -> Result<Ordering, Self::Error> {
        // Unlike a genuinely ordered ring, this extension may contain
        // non-real elements. Require both operands, rather than merely their
        // difference, to have real images.
        self.try_sign(a)?;
        self.try_sign(b)?;
        self.try_sign(&self.sub(a, b))
    }
}

impl Root<Q> {
    /// Convert an expression polynomial into a rational root descriptor.
    pub fn from_atom(polynomial: AtomView<'_>, index: usize) -> Result<Self, String> {
        Self::from_atom_with_optional_variable(polynomial, None, index)
    }

    /// Convert an expression polynomial into a rational root descriptor using
    /// `variable` as its polynomial variable.
    pub fn from_atom_with_variable(
        polynomial: AtomView<'_>,
        variable: PolyVariable,
        index: usize,
    ) -> Result<Self, String> {
        Self::from_atom_with_optional_variable(polynomial, Some(variable), index)
    }

    fn from_atom_with_optional_variable(
        polynomial: AtomView<'_>,
        variable: Option<PolyVariable>,
        index: usize,
    ) -> Result<Self, String> {
        let variables = variable.map(|variable| Arc::new(vec![variable]));
        let polynomial = polynomial
            .try_to_polynomial::<_, u16>(&Q, variables)
            .map_err(|error| {
                format!("could not convert root polynomial to a polynomial over Q: {error}")
            })?;
        Self::new(polynomial, index)
    }

    /// Replace the defining polynomial by the irreducible factor containing
    /// the selected root. Root isolation is served by the shared root cache.
    pub fn simplify(&self) -> Result<Self, String> {
        let polynomial = self.polynomial.to_univariate_from_univariate(0);
        let isolated = polynomial.root(self.index).ok_or_else(|| {
            format!(
                "root index {} is out of bounds for polynomial of degree {}",
                self.index,
                polynomial.degree()
            )
        })?;
        let minimal_polynomial = isolated.defining_polynomial();
        if minimal_polynomial.degree() >= polynomial.degree() {
            return Ok(self.clone());
        }
        if minimal_polynomial
            .coefficients
            .iter()
            .any(|coefficient| !coefficient.im.is_zero())
        {
            return Err("a rational polynomial produced a non-rational root factor".to_string());
        }

        let minimal_polynomial =
            minimal_polynomial.map_coeff(|coefficient| coefficient.re.clone(), Q);
        Root::new(
            minimal_polynomial.to_multivariate::<u16>(),
            isolated.index(),
        )
    }

    /// Convert this polynomial-native root to an expression.
    pub fn to_atom(&self) -> Atom {
        let polynomial = self.polynomial.to_univariate_from_univariate(0);
        if polynomial.degree() == 1 {
            return Atom::num(&polynomial.coefficients[0] / &-polynomial.coefficients[1].clone());
        }
        if polynomial.degree() == 2 {
            let [c, b, a] = polynomial.coefficients.as_slice() else {
                unreachable!("a quadratic has three coefficients");
            };
            let b = b / a;
            let c = c / a;
            let discriminant = Atom::num(&b * &b - c * Rational::from(4));
            return if self.index == 0 {
                ((-b - discriminant.sqrt()) / Rational::from(2)).expand_num()
            } else {
                ((-b + discriminant.sqrt()) / Rational::from(2)).expand_num()
            };
        }

        let mut polynomial = self.polynomial.clone();
        if polynomial.get_vars_ref()[0] != PolyVariable::Symbol(root_var()) {
            polynomial.rename_variable(
                &polynomial.get_vars_ref()[0].clone(),
                &PolyVariable::Symbol(root_var()),
            );
        }
        polynomial.to_expression().root(self.index)
    }
}

impl Root<RationalPolynomialField<IntegerRing, u16>> {
    /// Convert an expression polynomial into a root over `Q(parameters)`.
    ///
    /// The canonical root variable or the sole indeterminate is selected
    /// as the polynomial variable. If multiple
    /// other indeterminates occur, the root variable must be supplied
    /// explicitly. Every remaining indeterminate becomes part of the
    /// rational-function coefficient field.
    pub fn from_atom(polynomial: AtomView<'_>, index: usize) -> Result<Self, String> {
        Self::from_atom_with_optional_variable(polynomial, None, index)
    }

    /// Convert an expression polynomial into a root over `Q(parameters)`,
    /// explicitly selecting its polynomial variable.
    pub fn from_atom_with_variable(
        polynomial: AtomView<'_>,
        variable: PolyVariable,
        index: usize,
    ) -> Result<Self, String> {
        Self::from_atom_with_optional_variable(polynomial, Some(variable), index)
    }

    fn from_atom_with_optional_variable(
        polynomial: AtomView<'_>,
        explicit_variable: Option<PolyVariable>,
        index: usize,
    ) -> Result<Self, String> {
        let variables = explicit_variable
            .as_ref()
            .map(|variable| Arc::new(vec![variable.clone()]));
        let rational: RationalPolynomial<IntegerRing, u16> = polynomial
            .try_to_rational_polynomial(&Q, &Z, variables)
            .map_err(|error| format!("could not convert parametric root polynomial: {error}"))?;
        let variables = rational.numerator.variables().as_ref();
        let candidates = variables
            .iter()
            .enumerate()
            .filter(|(position, _)| rational.denominator.degree(*position) == 0)
            .collect::<Vec<_>>();
        let root_variable = if let Some(explicit_variable) = explicit_variable {
            candidates
                .iter()
                .find(|(_, variable)| variable == &&explicit_variable)
                .map(|(_, variable)| (*variable).clone())
                .ok_or_else(|| {
                    format!(
                        "the explicit root variable {explicit_variable} is not a polynomial variable"
                    )
                })?
        } else {
            candidates
                .iter()
                .find(|(_, variable)| variable == &&PolyVariable::from(root_var()))
                .map(|(_, variable)| (*variable).clone())
                .or_else(|| (candidates.len() == 1).then(|| candidates[0].1.clone()))
                .ok_or_else(|| {
                    "could not uniquely determine the root variable of the parametric polynomial"
                        .to_string()
                })?
        };
        let polynomial = rational
            .to_polynomial(&[root_variable], false)
            .map_err(str::to_string)?;
        Root::new(polynomial, index)
    }

    /// Normalize only when the expression preserves canonical root selection
    /// after parameter specialization. General radical formulas label analytic
    /// branches, which need not follow the specialized real-first ordering.
    pub fn simplify(&self) -> Option<Atom> {
        let polynomial = self.polynomial.to_univariate_from_univariate(0);
        let field = &polynomial.ring;

        if polynomial.degree() == 1 {
            let value = arith!(
                field,
                -(&polynomial.coefficients[0] / &polynomial.coefficients[1])
            );
            return Some(value.to_expression());
        }

        if polynomial.degree() == 2 {
            let [c, b, a] = polynomial.coefficients.as_slice() else {
                unreachable!("a quadratic has three coefficients");
            };

            // This common form avoids introducing and then simplifying a
            // superfluous factor of four in sqrt(4*a).
            if field.is_zero(b) && field.is_one(a) {
                let square_root = field.neg(c).to_expression().sqrt();
                return Some(if self.index == 0 {
                    -square_root
                } else {
                    square_root
                });
            }

            // Normalize before taking the square root so a negative leading
            // coefficient cannot reverse the branch order. A real midpoint
            // makes the minus/plus branches follow the canonical order even
            // for a complex discriminant. With a complex midpoint, either
            // branch can become the sole real root and move to index zero.
            let linear = field.div(b, a);
            let linear_expression = linear.to_expression();
            if linear_expression.is_real().is_true() {
                let constant = field.div(c, a);
                // `(linear * linear)` is computed first, so that the sum does
                // not start from a zero rational function.
                let discriminant = arith!(field, &linear * &linear - &4 * &constant)
                    .to_expression()
                    .sqrt();
                let numerator = if self.index == 0 {
                    -linear_expression - discriminant
                } else {
                    -linear_expression + discriminant
                };
                return Some((numerator / Atom::num(2)).expand_num());
            }
        }

        None
    }

    /// Convert this parameter-dependent root to an expression-level root.
    pub fn to_atom(&self) -> Atom {
        if let Some(simplified) = self.simplify() {
            return simplified;
        }

        let mut polynomial = self.polynomial.clone();
        if polynomial.get_vars_ref()[0] != PolyVariable::Symbol(root_var()) {
            polynomial.rename_variable(
                &polynomial.get_vars_ref()[0].clone(),
                &PolyVariable::Symbol(root_var()),
            );
        }
        polynomial
            .to_expression_with_coeff_map(|_, coefficient, out| coefficient.to_expression_into(out))
            .root(self.index)
    }
}

#[derive(Clone)]
struct RootCandidate {
    polynomial: MultivariatePolynomial<Q, u16>,
    embedding: usize,
    multiplicity: usize,
    order: Option<usize>,
}

struct RootListSlot {
    roots: OnceLock<Result<Vec<Root<Q>>, String>>,
}

impl RootListSlot {
    fn new() -> Self {
        Self {
            roots: OnceLock::new(),
        }
    }
}

struct RootNormalizationCache {
    entries: RwLock<HashMap<MultivariatePolynomial<AlgebraicExtension<Q>, u16>, Arc<RootListSlot>>>,
}

impl RootNormalizationCache {
    fn global() -> &'static Self {
        static CACHE: LazyLock<RootNormalizationCache> = LazyLock::new(|| RootNormalizationCache {
            entries: RwLock::new(HashMap::new()),
        });
        &CACHE
    }

    fn slot(
        &self,
        polynomial: &MultivariatePolynomial<AlgebraicExtension<Q>, u16>,
    ) -> Arc<RootListSlot> {
        if let Some(entry) = self.entries.read().unwrap().get(polynomial).cloned() {
            return entry;
        }

        self.entries
            .write()
            .unwrap()
            .entry(polynomial.clone())
            .or_insert_with(|| Arc::new(RootListSlot::new()))
            .clone()
    }
}

const MAX_GAUSSIAN_ROOT_NORMALIZATION_DEGREE: usize = 4;

impl RootCandidate {
    fn from_element(
        field: &AlgebraicExtension<Q>,
        value: &AlgebraicNumber<Q>,
        multiplicity: usize,
    ) -> Result<Self, String> {
        let minimal_polynomial = field.minimal_polynomial_of_element(value);
        let embedding = field.root_index_of_element(value, &minimal_polynomial)?;
        Ok(Self::from_minimal_polynomial(
            &minimal_polynomial,
            embedding,
            multiplicity,
        ))
    }

    fn from_minimal_polynomial(
        minimal_polynomial: &MultivariatePolynomial<Q, u16>,
        embedding: usize,
        multiplicity: usize,
    ) -> Self {
        let mut polynomial = minimal_polynomial.clone();
        let variable = polynomial.get_vars_ref()[0].clone();
        polynomial.rename_variable(&variable, &PolyVariable::Temporary(0));
        Self {
            polynomial,
            embedding,
            multiplicity,
            order: None,
        }
    }

    fn as_root(&self) -> Result<Root<Q>, String> {
        Root::new(self.polynomial.clone(), self.embedding)
    }
}

impl Root<AlgebraicExtension<Q>> {
    /// Convert an expression polynomial and all of its algebraic constants to
    /// one embedded simple extension.
    ///
    /// `Ok(None)` means that the expression has no algebraic coefficients.
    pub fn from_atom(polynomial: AtomView<'_>, index: usize) -> Result<Option<Self>, String> {
        Self::from_atom_with_optional_variable(polynomial, None, index)
    }

    /// Convert an expression polynomial and all of its algebraic constants to
    /// one embedded simple extension, explicitly selecting its polynomial
    /// variable.
    pub fn from_atom_with_variable(
        polynomial: AtomView<'_>,
        variable: PolyVariable,
        index: usize,
    ) -> Result<Option<Self>, String> {
        Self::from_atom_with_optional_variable(polynomial, Some(variable), index)
    }

    fn from_atom_with_optional_variable(
        polynomial: AtomView<'_>,
        variable: Option<PolyVariable>,
        index: usize,
    ) -> Result<Option<Self>, String> {
        let mut context = AlgebraicContext::from_atom(polynomial)?;
        if context.is_trivial() {
            return Ok(None);
        }
        let variables = variable.map(|variable| Arc::new(vec![variable]));
        let polynomial = context.to_polynomial::<u16>(polynomial, variables)?;
        Root::new(polynomial, index).map(Some)
    }

    /// Collapse a selected root over an embedded algebraic coefficient field
    /// to its rational minimal polynomial and embedding.
    ///
    /// `Ok(None)` retains the specialized exact-Gaussian isolation path for
    /// high-degree polynomials, where primitive-element collapse is usually
    /// substantially more expensive.
    pub fn simplify(&self) -> Result<Option<Root<Q>>, String> {
        if self.polynomial.ring() == &AlgebraicExtension::complex(Q)
            && self.polynomial.degree(0) as usize > MAX_GAUSSIAN_ROOT_NORMALIZATION_DEGREE
        {
            return Ok(None);
        }

        let entry = RootNormalizationCache::global().slot(&self.polynomial);
        let roots = entry.roots.get_or_init(|| self.simplify_all_roots());
        let roots = roots.as_ref().map_err(Clone::clone)?;
        let result = roots.get(self.index).cloned().ok_or_else(|| {
            format!(
                "root index {} is out of bounds for a polynomial of degree {}",
                self.index,
                self.polynomial.degree(0)
            )
        })?;
        Ok(Some(result))
    }

    fn simplify_all_roots(&self) -> Result<Vec<Root<Q>>, String> {
        let base_field = self.polynomial.ring().clone();
        let mut candidates = Vec::new();
        for (factor, multiplicity) in self.polynomial.factor() {
            if factor.is_constant() {
                continue;
            }

            let degree = factor.degree(0) as usize;
            if degree == 1 {
                let value = arith!(base_field, -(&factor.get_constant() / &factor.lcoeff()));
                candidates.push(RootCandidate::from_element(
                    &base_field,
                    &value,
                    multiplicity,
                )?);
                continue;
            }

            let variable = base_field.fresh_variable();
            let (_, _, _, minimal_polynomial, embeddings) =
                base_field.adjoin_with_all_embeddings_and_generator_data(&factor, Some(variable));
            for embedding in embeddings {
                candidates.push(RootCandidate::from_minimal_polynomial(
                    &minimal_polynomial,
                    embedding,
                    multiplicity,
                ));
            }
        }

        let counted_degree = candidates
            .iter()
            .map(|candidate| candidate.multiplicity)
            .sum::<usize>();
        if counted_degree != self.polynomial.degree(0) as usize {
            return Err(format!(
                "Factorization produced {counted_degree} roots for a polynomial of degree {}",
                self.polynomial.degree(0)
            ));
        }

        // When all candidates have the same rational minimal polynomial,
        // their embedding indices already provide their canonical global
        // order. In particular, adjoin_with_all_embeddings computed these
        // indices while ordering the primitive extension. Re-isolating the
        // degree-d product below would rediscover exactly the same ordering.
        if candidates
            .windows(2)
            .all(|pair| pair[0].polynomial == pair[1].polynomial)
        {
            candidates.sort_by_key(|candidate| candidate.embedding);
            let mut roots = Vec::with_capacity(self.polynomial.degree(0) as usize);
            for candidate in candidates {
                let root = candidate.as_root()?;
                for _ in 0..candidate.multiplicity {
                    roots.push(root.clone());
                }
            }
            return Ok(roots);
        }

        // Candidate minimal polynomials contain conjugates that need not be
        // roots over the selected embedding of the coefficient field. Their
        // square-free product nevertheless provides one rational, canonically
        // ordered root list into which every selected candidate can be
        // embedded.
        let mut seen_polynomials = HashSet::new();
        let prototype = MultivariatePolynomial::<Q, u16>::new(
            &Q,
            None,
            Arc::new(vec![PolyVariable::Temporary(0)]),
        );
        let mut union = prototype.one();
        for candidate in &candidates {
            let key = candidate
                .polynomial
                .to_univariate_from_univariate(0)
                .coefficients;
            if seen_polynomials.insert(key) {
                union = &union * &candidate.polynomial;
            }
        }
        let union = union.to_univariate_from_univariate(0);

        let mut union_roots = union
            .isolate_roots()
            .into_iter()
            .map(|(root, _)| root)
            .collect::<Vec<_>>();
        for candidate in &mut candidates {
            let candidate_polynomial = candidate.polynomial.to_univariate_from_univariate(0);
            let root = candidate_polynomial
                .root(candidate.embedding)
                .ok_or_else(|| {
                    format!(
                        "Could not isolate root {} of {}",
                        candidate.embedding, candidate.polynomial
                    )
                })?;
            candidate.order = Some(
                root.matching_roots(None, &mut union_roots, None, 1)
                    .map(|matches| matches[0])
                    .map_err(|_| {
                        format!(
                            "Could not canonically place root {} of {}",
                            candidate.embedding, candidate.polynomial
                        )
                    })?,
            );
        }
        candidates.sort_by_key(|candidate| candidate.order.unwrap());

        let mut roots = Vec::with_capacity(self.polynomial.degree(0) as usize);
        for candidate in candidates {
            let root = candidate.as_root()?;
            for _ in 0..candidate.multiplicity {
                roots.push(root.clone());
            }
        }
        Ok(roots)
    }
}

#[cfg(test)]
mod tests;
