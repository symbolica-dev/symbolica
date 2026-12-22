//! Growable multiquadratic extensions of Q(i).
//!
//! A shared gcd-free basis and binary elimination track which roots are
//! already present. Each number stores only nonzero terms in permanent
//! generator coordinates. Growth preserves existing numbers and their hashes.
//! Arithmetic never constructs a primitive element or its minimal polynomial.

mod basis;
mod factor;
mod gcd;
mod inverse;
mod sqrt;
use basis::{Basis, Mask, indices};
use std::{
    borrow::Borrow,
    cmp::Ordering,
    fmt,
    hash::{Hash, Hasher},
    num::NonZeroI64,
    sync::{Arc, RwLock},
};

use ahash::HashMap;
use smallvec::SmallVec;

use super::{
    EuclideanDomain, Field, InternalOrdering, PowerError, Ring, RingOps, RootRing, Set,
    algebraic::Root,
    integer::Integer,
    rational::{Q, Rational},
};
use crate::{
    atom::{Atom, AtomCore, AtomView},
    coefficient::{Coefficient, CoefficientView, ConvertToRing},
    poly::{CoefficientToExpression, PolyVariable, polynomial::MultivariatePolynomial},
    printer::{
        PrintResult, Printable, PrintableRing, SymbolicPrinter,
        legacy::{PrintOptions, PrintState},
    },
};

/// Exact arithmetic with arbitrary rational square roots, including `i`.
///
/// ```
/// use symbolica::prelude::*;
/// let k = MultiquadraticField::new();
/// let a = k.sqrt(2);
/// let b = k.sqrt((3, 2));
/// assert_eq!(k.mul(&a, &b), k.sqrt(3));
/// assert_eq!(k.pow(&k.i(), 2), k.constant(-1));
///
/// // The square roots and i are coefficients, leaving x as the only variable.
/// let expr = parse!("sqrt(2)+sqrt(3)+2i*x");
/// let p: MultivariatePolynomial<_> = expr.to_polynomial(&k, None);
/// assert_eq!(p.nvars(), 1);
/// assert_eq!(p.get_constant(), k.add(k.sqrt(2), k.sqrt(3)));
/// assert_eq!(p.lcoeff(), k.mul(k.constant(2), k.i()));
///
/// // Both the input coefficients and the result live in k.
/// let f: RationalPolynomial<_> = parse!("(x^2-2)/(x-sqrt(2))")
///     .to_rational_polynomial(&k, &k, None);
/// assert_eq!(f.to_expression(), parse!("x+sqrt(2)"));
///
/// // Factorization uses the current field and never adjoins roots.
/// let g: MultivariatePolynomial<_> = parse!("x^2-5").to_polynomial(&k, None);
/// assert!(g.is_irreducible());
/// k.sqrt(5);
/// assert_eq!(g.factor().len(), 2);
/// ```
#[derive(Clone, Default)]
pub struct MultiquadraticField {
    basis: Arc<RwLock<Basis>>,
}

// A cloned field shares one append-only generator numbering. Comparing or
// hashing the mutable basis itself would invalidate keys on extension.
impl PartialEq for MultiquadraticField {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.basis, &other.basis)
    }
}
impl Eq for MultiquadraticField {}
impl Hash for MultiquadraticField {
    fn hash<H: Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.basis).hash(state);
    }
}
impl fmt::Debug for MultiquadraticField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("MultiquadraticField")
            .field(&self.generator_radicands())
            .finish()
    }
}

/// An element of a [`MultiquadraticField`], stored as a sparse sum of
/// rational multiples of products of square roots.
///
/// Values outside Q(i) share the field's generator table for printing and
/// comparison. Use the original field or a clone for arithmetic on these values.
/// Zero and single terms with a one-word mask and a machine-sized rational
/// require no separate storage for terms.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct MultiquadraticNumber(Terms, Option<MultiquadraticField>);

// A zero denominator is available to Rust as the discriminant for Other.
// The empty boxed slice represents zero and needs no allocation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Terms {
    Inline(u64, i64, NonZeroI64),
    Other(Heap),
}

// Nesting these variants lets Rust use the slice pointer's null niche.
// A large monomial shares its payload without a one-element slice.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Heap {
    Large(Arc<(Mask, Rational)>),
    Sum(Box<[Term]>),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Term {
    Small(u64, i64, NonZeroI64),
    Large(Arc<(Mask, Rational)>),
}

impl Term {
    fn new(mask: Mask, c: Rational) -> Self {
        debug_assert!(!c.is_zero());
        match (
            mask.0.as_slice(),
            c.numerator_ref().to_i64(),
            c.denominator_ref().to_i64(),
        ) {
            ([bits], Some(n), Some(q)) => Self::Small(*bits, n, NonZeroI64::new(q).unwrap()),
            _ => Self::Large(Arc::new((mask, c))),
        }
    }

    fn words(&self) -> &[u64] {
        match self {
            Self::Small(bits, ..) => std::slice::from_ref(bits),
            Self::Large(t) => &t.0.0,
        }
    }

    fn mask(&self) -> Mask {
        Mask(SmallVec::from_slice(self.words()))
    }

    fn coefficient(&self) -> Rational {
        match self {
            Self::Small(_, n, q) if q.get() == 1 => Rational::from(*n),
            Self::Small(_, n, q) => Rational::from_int_unchecked(*n, q.get()),
            Self::Large(t) => t.1.clone(),
        }
    }

    fn product(&self, other: &Self, basis: &Basis) -> (Mask, Rational) {
        let mut mask = self.mask();
        let mut c = self.coefficient() * other.coefficient();
        for (i, (&a, &b)) in self.words().iter().zip(other.words()).enumerate() {
            let mut common = a & b;
            while common != 0 {
                c *= Rational::from(&basis.generators[i * 64 + common.trailing_zeros() as usize]);
                common &= common - 1;
            }
        }
        mask.xor(other.words());
        (mask, c)
    }
}

impl Default for Terms {
    fn default() -> Self {
        Self::Other(Heap::Sum(Box::default()))
    }
}

// Only builders need spare capacity. Stored sums own an exact-sized slice.
type TermBuffer = SmallVec<[Term; 1]>;

impl From<Term> for Terms {
    fn from(term: Term) -> Self {
        match term {
            Term::Small(mask, n, q) => Self::Inline(mask, n, q),
            Term::Large(t) => Self::Other(Heap::Large(t)),
        }
    }
}

impl From<TermBuffer> for Terms {
    fn from(mut terms: TermBuffer) -> Self {
        if terms.len() == 1 {
            return terms.pop().unwrap().into();
        }
        Self::Other(Heap::Sum(terms.into_boxed_slice()))
    }
}

// Present a uniform slice to arithmetic kernels. A single term lives on
// the stack for the duration of the operation. Sums are borrowed directly.
enum TermSlice<'a> {
    One(Term),
    Many(&'a [Term]),
}

impl std::ops::Deref for TermSlice<'_> {
    type Target = [Term];

    fn deref(&self) -> &Self::Target {
        match self {
            Self::One(t) => std::slice::from_ref(t),
            Self::Many(terms) => terms,
        }
    }
}

impl MultiquadraticNumber {
    /// Iterate over nonzero terms as (generator mask, coefficient). Word zero
    /// contains bits 0 through 63, with bit zero denoting i.
    pub fn masked_terms(&self) -> impl ExactSizeIterator<Item = (&[u64], Rational)> + '_ {
        let terms = &self.0;
        (0..terms.len()).map(move |i| match terms {
            Terms::Inline(mask, n, q) => (
                std::slice::from_ref(mask),
                Rational::from_int_unchecked(*n, q.get()),
            ),
            Terms::Other(Heap::Large(t)) => (t.0.0.as_slice(), t.1.clone()),
            Terms::Other(Heap::Sum(ts)) => (ts[i].words(), ts[i].coefficient()),
        })
    }

    /// Iterate over (d, c) representing c * sqrt(d). The signed radicand
    /// is the product of the selected generator radicands and may contain squares.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = (Integer, Rational)> + '_ {
        self.masked_terms().map(|(mask, c)| {
            let d = match &self.1 {
                Some(field) => field.basis.read().unwrap().product(mask),
                None => {
                    if mask[0] == 0 {
                        Integer::one()
                    } else {
                        (-1).into()
                    }
                }
            };
            (d, c)
        })
    }

    /// Return the exact rational value if there are no irrational terms.
    pub fn as_rational(&self) -> Option<Rational> {
        match &*self.0.as_slice() {
            [] => Some(Rational::zero()),
            [t] if t.words() == [0] => Some(t.coefficient()),
            _ => None,
        }
    }

    /// Whether the imaginary part is zero.
    pub fn is_real(&self) -> bool {
        self.0.as_slice().iter().all(|t| t.words()[0] & 1 == 0)
    }

    /// Express the number using rational coefficients, i, and the field's generators.
    /// Use [`Self::to_canonical_atom`] for output independent of the generators.
    pub fn to_atom(&self) -> Atom {
        self.masked_terms()
            .map(|(mask, c)| {
                let mut value = Atom::num(c);
                for i in indices(mask) {
                    if i == 0 {
                        value *= Atom::i();
                    } else {
                        let d =
                            self.1.as_ref().unwrap().basis.read().unwrap().generators[i].clone();
                        value *= Atom::num(d).sqrt();
                    }
                }
                value
            })
            .sum()
    }

    /// Express the number independently of the field's choice of generators.
    ///
    /// Each term uses at most one square root with a positive square-free
    /// radicand. Extracting square factors may require integer factorization.
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// let a = MultiquadraticField::new();
    /// let b = MultiquadraticField::new();
    /// let x = a.sqrt(6);
    /// let y = b.mul(b.sqrt(2), b.sqrt(3));
    /// assert_ne!(x.to_atom(), y.to_atom());
    /// assert_eq!(x.to_canonical_atom(), y.to_canonical_atom());
    /// ```
    pub fn to_canonical_atom(&self) -> Atom {
        self.terms()
            .map(|(d, c)| Atom::num(c) * Atom::num(d).sqrt())
            .sum()
    }
}

impl Terms {
    fn len(&self) -> usize {
        match self {
            Self::Inline(..) | Self::Other(Heap::Large(_)) => 1,
            Self::Other(Heap::Sum(terms)) => terms.len(),
        }
    }

    fn as_slice(&self) -> TermSlice<'_> {
        match self {
            &Self::Inline(mask, n, q) => TermSlice::One(Term::Small(mask, n, q)),
            Self::Other(Heap::Large(t)) => TermSlice::One(Term::Large(t.clone())),
            Self::Other(Heap::Sum(terms)) => TermSlice::Many(terms),
        }
    }

    fn monomial(mask: Mask, c: Rational) -> Self {
        if c.is_zero() {
            Self::default()
        } else {
            Term::new(mask, c).into()
        }
    }

    fn merge(&self, rhs: &Self, subtract: bool) -> Self {
        let mut out = TermBuffer::new();
        let terms = self.as_slice();
        let mut left = terms.iter().peekable();
        for term in rhs.as_slice().iter() {
            while left.peek().is_some_and(|t| t.words() < term.words()) {
                out.push(left.next().unwrap().clone());
            }
            let mut c = term.coefficient();
            if subtract {
                c = -c;
            }
            if let Some(t) = left.next_if(|t| t.words() == term.words()) {
                c += t.coefficient();
            }
            if !c.is_zero() {
                out.push(Term::new(term.mask(), c));
            }
        }
        out.extend(left.cloned());
        out.into()
    }

    // A short product of integral terms can stay entirely in machine words.
    // On overflow or a non-integral coefficient retry in the general representation.
    fn small_product(left: &[Term], right: &[Term], basis: &Basis) -> Option<Self> {
        const ONE: NonZeroI64 = NonZeroI64::new(1).unwrap();
        let mut sums = SmallVec::<[(u64, i64); 8]>::new();
        for x in left {
            let &Term::Small(a, n, ONE) = x else {
                return None;
            };
            for y in right {
                let &Term::Small(b, m, ONE) = y else {
                    return None;
                };
                let d = a ^ b;
                let mut common = a & b;
                let mut c = n.checked_mul(m)?;
                while common != 0 {
                    c = c.checked_mul(
                        basis.generators[common.trailing_zeros() as usize].to_i64()?,
                    )?;
                    common &= common - 1;
                }
                match sums.binary_search_by_key(&d, |t| t.0) {
                    Ok(i) => sums[i].1 = sums[i].1.checked_add(c)?,
                    Err(i) => sums.insert(i, (d, c)),
                }
            }
        }
        sums.retain(|&mut (_, c)| c != 0);
        Some(match sums.as_slice() {
            &[(mask, n)] => Self::Inline(mask, n, ONE),
            _ => Self::Other(Heap::Sum(
                sums.into_iter()
                    .map(|(d, c)| Term::Small(d, c, ONE))
                    .collect(),
            )),
        })
    }

    fn multiply(&self, rhs: &Self, basis: &Basis) -> Self {
        let (left, right) = (self.as_slice(), rhs.as_slice());
        if left.is_empty() || right.is_empty() {
            return Self::default();
        }
        if left.len() <= 8
            && right.len() <= 8
            && let Some(product) = Self::small_product(&left, &right, basis)
        {
            return product;
        }
        if left.len() == 1 || right.len() == 1 {
            let (factor, terms) = if left.len() == 1 {
                (&left[0], &right)
            } else {
                (&right[0], &left)
            };
            // Multiplication by one radical permutes the square classes.
            let mut out = terms
                .iter()
                .map(|t| {
                    let (d, c) = factor.product(t, basis);
                    Term::new(d, c)
                })
                .collect::<TermBuffer>();
            if factor.words() != [0] {
                out.sort_unstable_by(|a, b| a.words().cmp(b.words()));
            }
            return out.into();
        }
        let square = std::ptr::eq(self, rhs);
        let mut sums = HashMap::<Mask, Rational>::default();
        for (i, a) in left.iter().enumerate() {
            let start = if square { i } else { 0 };
            for (j, b) in right[start..].iter().enumerate() {
                let (d, mut c) = a.product(b, basis);
                if square && j != 0 {
                    c *= Rational::from(2);
                }
                sums.entry(d).and_modify(|sum| *sum += &c).or_insert(c);
            }
        }
        let mut out = sums
            .into_iter()
            .filter(|(_, c)| !c.is_zero())
            .map(|(d, c)| Term::new(d, c))
            .collect::<TermBuffer>();
        out.sort_unstable_by(|a, b| a.words().cmp(b.words()));
        out.into()
    }

    fn inverse(&self, basis: &Basis) -> Self {
        self.small_inverse(basis)
            .unwrap_or_else(|| self.sparse_inverse(basis))
    }

    fn sparse_inverse(&self, basis: &Basis) -> Self {
        let (mut numerator, norm) = self.inverse_parts(basis);
        if norm.is_one() {
            return numerator;
        }
        let scale = norm.inv();
        match &mut numerator {
            Self::Other(Heap::Sum(terms)) => {
                for t in terms.iter_mut() {
                    *t = Term::new(t.mask(), t.coefficient() * &scale);
                }
            }
            _ => {
                let terms = numerator.as_slice();
                return Self::monomial(terms[0].mask(), terms[0].coefficient() * scale);
            }
        }
        numerator
    }

    // Delay division until the final scaling. In particular, integral inputs
    // keep integral coefficients throughout the sequence of conjugations.
    fn inverse_parts(&self, basis: &Basis) -> (Self, Rational) {
        let terms = self.as_slice();
        if let [term] = &*terms {
            let norm = term.coefficient() * Rational::from(basis.product(term.words()));
            return (Self::monomial(term.mask(), Rational::one()), norm);
        }

        // Any two distinct square classes give a nonzero rational norm.
        if let [a, b] = &*terms {
            let norm = a.product(a, basis).1 - b.product(b, basis).1;
            let conjugate = Self::Other(Heap::Sum(Box::new([
                a.clone(),
                Term::new(b.mask(), -b.coefficient()),
            ])));
            return (conjugate, norm);
        }

        // Choose a bit on which two terms differ. The norm eliminates
        // this generator, irrespective of the total size of the field.
        let first = terms[0].words();
        let second = terms[1].words();
        let word = (0..first.len().max(second.len()))
            .find(|&i| first.get(i).unwrap_or(&0) != second.get(i).unwrap_or(&0))
            .unwrap();
        let diff = first.get(word).copied().unwrap_or(0) ^ second.get(word).copied().unwrap_or(0);
        let bit = 1 << diff.trailing_zeros();
        let (odd, even) = terms
            .iter()
            .cloned()
            .partition::<TermBuffer, _>(|t| t.words().get(word).is_some_and(|w| w & bit != 0));
        let (a, b) = (Self::from(even), Self::from(odd));
        let norm = a.multiply(&a, basis).merge(&b.multiply(&b, basis), true);
        let (numerator, denominator) = norm.inverse_parts(basis);
        (a.merge(&b, true).multiply(&numerator, basis), denominator)
    }
}

impl MultiquadraticField {
    /// Start a fresh field containing Q(i). Clones grow together and can
    /// exchange elements. Independently created fields have separate masks.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of independent generators, including i. The degree is 2^n.
    pub fn generator_count(&self) -> usize {
        self.basis.read().unwrap().generators.len()
    }

    /// Radicands in permanent bit order, starting with -1.
    pub fn generator_radicands(&self) -> Vec<Integer> {
        self.basis.read().unwrap().generators.clone()
    }

    fn wrap_terms(&self, terms: Terms) -> MultiquadraticNumber {
        let field = match &terms {
            Terms::Inline(mask, ..) => *mask > 1,
            Terms::Other(Heap::Large(t)) => t.0.0.len() > 1 || t.0.0[0] > 1,
            Terms::Other(Heap::Sum(ts)) => {
                ts.len() > 2 || ts.iter().any(|t| t.words().len() > 1 || t.words()[0] > 1)
            }
        };
        MultiquadraticNumber(terms, field.then(|| self.clone()))
    }

    fn check<'a>(&self, value: &'a MultiquadraticNumber) -> &'a Terms {
        assert!(
            value.1.as_ref().is_none_or(|k| k == self),
            "incompatible multiquadratic fields"
        );
        &value.0
    }

    /// Embed a rational constant.
    pub fn constant(&self, value: impl Into<Rational>) -> MultiquadraticNumber {
        self.wrap_terms(Terms::monomial(Mask::word(0), value.into()))
    }

    /// The imaginary unit.
    pub fn i(&self) -> MultiquadraticNumber {
        self.wrap_terms(Terms::monomial(Mask::word(1), Rational::one()))
    }

    /// Adjoin the principal square root, adding a generator only when independent.
    pub fn sqrt(&self, value: impl Into<Rational>) -> MultiquadraticNumber {
        self.resolve(value.into(), true).unwrap()
    }

    /// Return the principal square root if it already belongs to this field.
    /// This membership test never adjoins a generator.
    pub fn try_sqrt(&self, value: impl Into<Rational>) -> Option<MultiquadraticNumber> {
        self.resolve(value.into(), false)
    }

    fn resolve(&self, value: Rational, grow: bool) -> Option<MultiquadraticNumber> {
        if value.is_zero() {
            return Some(self.zero());
        }
        // sqrt(n/q) = sqrt(n*q)/q, with i handled separately.
        let d = value.numerator_ref().abs() * value.denominator_ref();
        let cached = self.basis.read().unwrap().lookup(&d);
        let (mut mask, mut c) = match cached {
            Some(root) => root,
            None => self.basis.write().unwrap().resolve(d, grow)?,
        };
        if value.is_negative() {
            mask.0[0] |= 1;
        }
        if !value.is_integer() {
            c /= Rational::from(value.denominator_ref());
        }
        Some(self.wrap_terms(Terms::monomial(mask, c)))
    }

    /// Evaluate a constant expression exactly, returning `None` for unsupported
    /// operations or division by zero. General algebraic numbers can instead
    /// be handled by [`super::algebraic::AlgebraicContext`].
    pub fn convert_atom(&self, atom: AtomView<'_>) -> Option<MultiquadraticNumber> {
        match atom {
            AtomView::Num(n) => self
                .try_element_from_coefficient_view(n.get_coeff_view())
                .ok(),
            AtomView::Add(a) => a
                .iter()
                .try_fold(self.zero(), |v, t| Some(self.add(v, self.convert_atom(t)?))),
            AtomView::Mul(m) => m
                .iter()
                .try_fold(self.one(), |v, t| Some(self.mul(v, self.convert_atom(t)?))),
            AtomView::Pow(p) => {
                let (base, exp) = p.get_base_exp();
                self.try_element_from_pow(base, Rational::try_from(exp).ok()?)
            }
            AtomView::Fun(_) => self.try_element_from_root(atom),
            _ => None,
        }
    }
}

impl ConvertToRing for MultiquadraticField {
    fn element_from_integer(&self, n: Integer) -> Self::Element {
        self.constant(n)
    }

    fn try_element_from_coefficient(&self, number: Coefficient) -> Result<Self::Element, String> {
        let Coefficient::Complex(c) = number else {
            return Err(format!("Expected an exact complex rational, got {number}"));
        };
        let mut terms = TermBuffer::new();
        if !c.re.is_zero() {
            terms.push(Term::new(Mask::word(0), c.re));
        }
        if !c.im.is_zero() {
            terms.push(Term::new(Mask::word(1), c.im));
        }
        Ok(self.wrap_terms(terms.into()))
    }

    fn try_element_from_coefficient_view(
        &self,
        number: CoefficientView<'_>,
    ) -> Result<Self::Element, String> {
        self.try_element_from_coefficient(number.to_owned())
    }

    fn try_element_from_pow(
        &self,
        base: AtomView<'_>,
        exponent: Rational,
    ) -> Option<Self::Element> {
        let mut value = if exponent.is_integer() {
            self.convert_atom(base)?
        } else if exponent.denominator_ref() == &2 {
            self.sqrt(Rational::try_from(base).ok()?)
        } else {
            return None;
        };
        let power = exponent.numerator_ref().to_i64()?;
        if power < 0 {
            value = self.try_inv(&value)?;
        }
        Some(self.pow(&value, power.unsigned_abs()))
    }

    fn try_element_from_root(&self, root: AtomView<'_>) -> Option<Self::Element> {
        if !matches!(root, AtomView::Fun(f) if f.get_symbol() == crate::transcendental::root()) {
            return None;
        }
        let root = Root::<Q>::try_from(root).ok()?;
        if root.polynomial().degree(0) > 2 {
            return None;
        }
        self.convert_atom(root.to_atom().as_view())
    }
}

impl InternalOrdering for MultiquadraticNumber {
    fn internal_cmp(&self, other: &Self) -> Ordering {
        let identity = |a: &Self| a.1.as_ref().map(|k| Arc::as_ptr(&k.basis));
        identity(self)
            .cmp(&identity(other))
            .then_with(|| self.masked_terms().cmp(other.masked_terms()))
    }
}

impl fmt::Display for MultiquadraticNumber {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.to_atom().fmt(f)
    }
}

impl fmt::Display for MultiquadraticField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Q(i; {} real generators)", self.generator_count() - 1)
    }
}

impl CoefficientToExpression<MultiquadraticField> for MultiquadraticNumber {
    fn coefficient_to_expression(&self, _: &MultiquadraticField, out: &mut Atom) {
        *out = self.to_atom();
    }
}

impl<P: SymbolicPrinter> Printable<P> for MultiquadraticNumber {
    fn print_to(&self, p: &mut P) -> PrintResult<P> {
        p.atom(self.to_atom().as_view())
    }
}

impl<P: SymbolicPrinter> PrintableRing<P> for MultiquadraticField {
    fn print_element(&self, element: &Self::Element, p: &mut P) -> PrintResult<P> {
        element.print_to(p)
    }
}

impl Set for MultiquadraticField {
    type Element = MultiquadraticNumber;
    fn size(&self) -> Option<Integer> {
        None
    }
}

impl<T: Borrow<MultiquadraticNumber>> RingOps<T> for MultiquadraticField {
    fn add(&self, a: T, b: T) -> Self::Element {
        self.wrap_terms(self.check(a.borrow()).merge(self.check(b.borrow()), false))
    }
    fn sub(&self, a: T, b: T) -> Self::Element {
        self.wrap_terms(self.check(a.borrow()).merge(self.check(b.borrow()), true))
    }
    fn mul(&self, a: T, b: T) -> Self::Element {
        let (a, b) = (self.check(a.borrow()), self.check(b.borrow()));
        self.wrap_terms(a.multiply(b, &self.basis.read().unwrap()))
    }
    fn neg(&self, a: T) -> Self::Element {
        self.wrap_terms(Terms::default().merge(self.check(a.borrow()), true))
    }
    fn add_assign(&self, a: &mut Self::Element, b: T) {
        *a = self.add(&*a, b.borrow());
    }
    fn sub_assign(&self, a: &mut Self::Element, b: T) {
        *a = self.sub(&*a, b.borrow());
    }
    fn mul_assign(&self, a: &mut Self::Element, b: T) {
        *a = self.mul(&*a, b.borrow());
    }
    fn add_mul_assign(&self, a: &mut Self::Element, b: T, c: T) {
        self.add_assign(a, self.mul(b, c));
    }
    fn sub_mul_assign(&self, a: &mut Self::Element, b: T, c: T) {
        self.sub_assign(a, self.mul(b, c));
    }
}

impl RootRing for MultiquadraticField {
    fn try_root(&self, a: &Self::Element, n: u64) -> Result<Self::Element, PowerError> {
        match n {
            0 => Err(PowerError::ZeroDegree),
            1 => Ok(a.clone()),
            2 => self.try_sqrt_element(a).ok_or(PowerError::NoRoot),
            // A non-rational root can exist even if no rational root does.
            _ => {
                if let Some(q) = a.as_rational()
                    && let Ok(root) = Q.try_root(&q, n)
                {
                    return Ok(self.constant(root));
                }
                MultivariatePolynomial::root_by_factorization(
                    self,
                    a,
                    n,
                    PolyVariable::Temporary(0),
                )
            }
        }
    }
}

impl Ring for MultiquadraticField {
    fn zero(&self) -> Self::Element {
        MultiquadraticNumber::default()
    }
    fn one(&self) -> Self::Element {
        self.constant(1)
    }
    fn nth(&self, n: impl Into<Integer>) -> Self::Element {
        self.constant(n)
    }
    fn is_zero(&self, a: &Self::Element) -> bool {
        a.0.len() == 0
    }
    fn is_one(&self, a: &Self::Element) -> bool {
        matches!(a.0, Terms::Inline(0, 1, q) if q.get() == 1)
    }
    fn one_is_gcd_unit() -> bool {
        true
    }
    fn characteristic(&self) -> Integer {
        Integer::zero()
    }
    fn pow(&self, b: &Self::Element, e: u64) -> Self::Element {
        self.check(b);
        if e == 0 {
            return self.one();
        }
        let mut result = b.clone();
        for bit in (0..e.ilog2()).rev() {
            result = self.mul(&result, &result);
            if e & (1 << bit) != 0 {
                self.mul_assign(&mut result, b);
            }
        }
        result
    }

    fn try_inv(&self, a: &Self::Element) -> Option<Self::Element> {
        (!self.is_zero(a))
            .then(|| self.wrap_terms(self.check(a).inverse(&self.basis.read().unwrap())))
    }
    fn try_div(&self, a: &Self::Element, b: &Self::Element) -> Option<Self::Element> {
        self.check(a);
        self.check(b);
        if self.is_zero(b) {
            return None;
        }
        if self.is_zero(a) || self.is_one(b) {
            return Some(a.clone());
        }
        if a == b {
            return Some(self.one());
        }
        Some(self.mul(a, &self.inv(b)))
    }
    fn format<W: fmt::Write>(
        &self,
        element: &Self::Element,
        opts: &PrintOptions,
        state: PrintState,
        f: &mut W,
    ) -> Result<bool, fmt::Error> {
        element.to_atom().as_view().format(f, opts, state)
    }
}

impl EuclideanDomain for MultiquadraticField {
    fn rem(&self, _: &Self::Element, b: &Self::Element) -> Self::Element {
        assert!(!self.is_zero(b), "Division by zero");
        self.zero()
    }
    fn quot_rem(&self, a: &Self::Element, b: &Self::Element) -> (Self::Element, Self::Element) {
        (self.div(a, b), self.zero())
    }
    fn gcd(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        if self.is_zero(a) && self.is_zero(b) {
            self.zero()
        } else {
            self.one()
        }
    }
}

impl Field for MultiquadraticField {
    fn div(&self, a: &Self::Element, b: &Self::Element) -> Self::Element {
        self.try_div(a, b).expect("Division by zero")
    }
    fn div_assign(&self, a: &mut Self::Element, b: &Self::Element) {
        *a = self.div(a, b);
    }
    fn inv(&self, a: &Self::Element) -> Self::Element {
        self.try_inv(a).expect("Division by zero")
    }
}

#[cfg(test)]
mod tests;
