//! Helpers shared by the reconstruction tests.

pub use std::{
    cell::{Cell, RefCell},
    collections::{HashMap, HashSet},
    sync::Arc,
    time::Duration,
};
pub use symbolica::{
    domains::{
        finite_field::{PrimeIteratorU64, SMOOTH_PRIMES, ToFiniteField},
        rational::RationalField,
        rational_polynomial::FromNumeratorAndDenominator,
    },
    poly::reconstruction::{
        OracleOutput, ReconstructionError, ReconstructionMethod, ReconstructionMethod::*,
        ReconstructionOutput, ReconstructionStats, Reconstructor,
    },
    prelude::*,
    utils::resources::{ResourceBudget, ResourceLimitError, ResourceLimits},
};

pub type Element = FiniteFieldElement<u64>;
pub type Poly = MultivariatePolynomial<Zp64, u16>;
pub type Fraction = RationalPolynomial<Zp64, u16>;
pub type QFraction = RationalPolynomial<IntegerRing, u16>;
pub type QPoly = MultivariatePolynomial<RationalField, u16>;

/// Every method. `PolynomialBma` only reconstructs polynomials, and only for
/// polynomial outputs.
pub const METHODS: [ReconstructionMethod; 7] = [
    Automatic,
    PolynomialBma,
    HuMonagan,
    CuytLee,
    CuytLeePruned,
    BalancedZippel,
    BalancedZippelSeparated,
];

/// The first prime of `SMOOTH_PRIMES` above 2^61, which every method accepts.
pub fn field() -> Zp64 {
    let (prime, _, _) = SMOOTH_PRIMES.iter().find(|(p, _, _)| *p > 1 << 61).unwrap();
    Zp64::new(*prime)
}

pub fn vars(names: &[&str]) -> Arc<Vec<PolyVariable>> {
    Arc::new(names.iter().map(|name| symbol!(*name).into()).collect())
}

/// The variables `v0`, `v1`, ... up to `v{count - 1}`.
pub fn numbered_vars(count: usize) -> Arc<Vec<PolyVariable>> {
    Arc::new(
        (0..count)
            .map(|i| symbol!(format!("v{i}")).into())
            .collect(),
    )
}

pub fn poly(field: &Zp64, vars: &Arc<Vec<PolyVariable>>, expression: &str) -> Poly {
    parse!(expression).to_polynomial(field, vars.clone())
}

/// `num / den` in the documented normal form: coprime, monic denominator.
pub fn fraction(num: &Poly, den: &Poly) -> Fraction {
    Fraction::from_num_den(num.clone(), den.clone(), num.ring(), true)
}

/// An oracle that evaluates `num / den` as written; `None` where `den` vanishes.
pub fn ratio<'a>(
    num: &'a Poly,
    den: &'a Poly,
) -> impl Fn(&Zp64, &[Element]) -> Option<Element> + 'a {
    move |f, p| {
        let d = den.replace_all(p);
        (!f.is_zero(&d)).then(|| f.div(&num.replace_all(p), &d))
    }
}

/// `num / den` over Q in normal form (coprime integer polynomials, positive
/// leading denominator coefficient).
pub fn q_fraction(vars: &Arc<Vec<PolyVariable>>, num: &str, den: &str) -> QFraction {
    parse!(format!("({num})/({den})")).to_rational_polynomial(&Q, &Z, vars.clone())
}

/// `f`, whose denominator must be constant, as a polynomial over Q.
pub fn q_polynomial(f: &QFraction) -> QPoly {
    assert!(f.denominator.is_constant(), "{f} is not a polynomial");
    let denominator = Rational::from(f.denominator.lcoeff());
    f.numerator
        .map_coeff(|c| Q.div(&Rational::from(c), &denominator), Q)
}

/// An oracle for `f mod p`, mapping the coefficients once per prime.
pub fn q_oracle(f: &QFraction) -> impl FnMut(&Zp64, &[Element]) -> Option<Element> + '_ {
    let mut images = HashMap::new();
    move |field, p| {
        let (num, den) = images.entry(field.get_prime()).or_insert_with(|| {
            let image = |p: &MultivariatePolynomial<IntegerRing, u16>| {
                p.map_coeff(|c| c.to_finite_field(field), field.clone())
            };
            (image(&f.numerator), image(&f.denominator))
        });
        ratio(num, den)(field, p)
    }
}

/// A time budget that turns a hang into a failed test.
pub fn safety_net() -> ResourceLimits {
    ResourceLimits {
        max_elapsed: Some(Duration::from_secs(60)),
        ..Default::default()
    }
}

/// Run `body` in a [`ResourceBudget`] with the [`safety_net`], for calls
/// whose settings cannot carry it, such as the associated functions.
pub fn with_safety_net<R>(body: impl FnOnce() -> R) -> R {
    ResourceBudget::new(safety_net()).run(body)
}

/// Count an oracle call, and panic instead of hanging once there are more
/// than `limit`.
pub fn count(calls: &Cell<usize>, limit: usize) {
    calls.set(calls.get() + 1);
    assert!(calls.get() <= limit, "more than {limit} oracle calls");
}

/// The default settings with the [`safety_net`].
pub fn settings() -> Reconstructor {
    Reconstructor::new().resource_limits(safety_net())
}

/// Reconstruct a `T` with a copy of `settings`, and return the result with the
/// statistics, which are available also after an error.
pub fn try_reconstruct<T: ReconstructionOutput, O: OracleOutput>(
    settings: &Reconstructor,
    ring: &T::Ring,
    vars: Arc<Vec<PolyVariable>>,
    oracle: impl FnMut(&Zp64, &[Element]) -> O,
) -> (
    Result<T, ReconstructionError<O::Error>>,
    ReconstructionStats,
) {
    let mut reconstructor = settings.clone();
    let result = reconstructor.reconstruct(ring, vars, oracle);
    (result, reconstructor.stats().clone())
}

/// Reconstruct a `T` over `field` with the [`safety_net`], and check that no
/// point is queried twice, that `probes` counts the oracle calls and that one
/// prime and one method were used.
#[track_caller]
pub fn reconstruct_as<T: ReconstructionOutput<Ring = Zp64>>(
    field: &Zp64,
    vars: &Arc<Vec<PolyVariable>>,
    mut oracle: impl FnMut(&Zp64, &[Element]) -> Option<Element>,
    settings: &Reconstructor,
) -> (T, ReconstructionStats) {
    let mut points = HashSet::new();
    let (result, stats) = try_reconstruct(
        &settings.clone().resource_limits(safety_net()),
        field,
        vars.clone(),
        |f, p| {
            assert!(points.insert(p.to_vec()), "repeated oracle call at {p:?}");
            oracle(f, p)
        },
    );
    let result = result.unwrap_or_else(|e| panic!("{e}, with {settings:?}"));
    assert_eq!(stats.probes, points.len(), "{settings:?}");
    assert!(
        stats.poles <= stats.probes && stats.attempts >= 1,
        "{stats:?}"
    );
    assert_eq!(
        (stats.primes, stats.selected_methods.len()),
        (1, 1),
        "{stats:?}"
    );
    (result, stats)
}

/// [`reconstruct_as`] a rational function.
#[track_caller]
pub fn reconstruct(
    field: &Zp64,
    vars: &Arc<Vec<PolyVariable>>,
    oracle: impl FnMut(&Zp64, &[Element]) -> Option<Element>,
    settings: &Reconstructor,
) -> (Fraction, ReconstructionStats) {
    reconstruct_as(field, vars, oracle, settings)
}

/// An expected result over `Z_p`, which knows its field and variables.
pub trait Expected: ReconstructionOutput<Ring = Zp64> + PartialEq + std::fmt::Debug {
    fn field(&self) -> &Zp64;
    fn vars(&self) -> &Arc<Vec<PolyVariable>>;
}

impl Expected for Fraction {
    fn field(&self) -> &Zp64 {
        self.numerator.ring()
    }

    fn vars(&self) -> &Arc<Vec<PolyVariable>> {
        self.numerator.variables()
    }
}

impl Expected for Poly {
    fn field(&self) -> &Zp64 {
        self.ring()
    }

    fn vars(&self) -> &Arc<Vec<PolyVariable>> {
        self.variables()
    }
}

/// [`reconstruct_as`] and check that the result is exactly `expected`, which
/// also checks the normal form and the caller's variable order.
#[track_caller]
pub fn assert_reconstructs<T: Expected>(
    expected: &T,
    oracle: impl FnMut(&Zp64, &[Element]) -> Option<Element>,
    settings: &Reconstructor,
) -> ReconstructionStats {
    let (result, stats) = reconstruct_as::<T>(expected.field(), expected.vars(), oracle, settings);
    assert_eq!(result, *expected, "{settings:?}");
    stats
}

/// [`assert_reconstructs`] for the oracle [`ratio`]`(num, den)`.
#[track_caller]
pub fn assert_reconstructs_ratio(
    field: &Zp64,
    vars: &Arc<Vec<PolyVariable>>,
    num: &str,
    den: &str,
    settings: &Reconstructor,
) -> ReconstructionStats {
    let (num, den) = (poly(field, vars, num), poly(field, vars, den));
    assert_reconstructs(&fraction(&num, &den), ratio(&num, &den), settings)
}

/// [`assert_reconstructs`] for the polynomial `num` as a [`Poly`].
#[track_caller]
pub fn assert_reconstructs_polynomial(
    field: &Zp64,
    vars: &Arc<Vec<PolyVariable>>,
    num: &str,
    settings: &Reconstructor,
) -> ReconstructionStats {
    let (num, one) = (poly(field, vars, num), poly(field, vars, "1"));
    assert_reconstructs(&num, ratio(&num, &one), settings)
}

/// Reconstruct a `T` over Q (`ring` is `Z` or `Q`) with the [`safety_net`], and
/// check that `probes` counts the oracle calls and `primes` the distinct
/// primes. Also returns the calls per prime.
#[track_caller]
pub fn reconstruct_over_q_as<T: ReconstructionOutput>(
    ring: &T::Ring,
    vars: &Arc<Vec<PolyVariable>>,
    mut oracle: impl FnMut(&Zp64, &[Element]) -> Option<Element>,
    settings: &Reconstructor,
) -> (T, ReconstructionStats, HashMap<u64, usize>) {
    let mut calls = HashMap::new();
    let (result, stats) = try_reconstruct(
        &settings.clone().resource_limits(safety_net()),
        ring,
        vars.clone(),
        |f, p| {
            *calls.entry(f.get_prime()).or_insert(0) += 1;
            oracle(f, p)
        },
    );
    let result = result.unwrap_or_else(|e| panic!("{e}, with {settings:?}"));
    assert_eq!(stats.probes, calls.values().sum::<usize>(), "{settings:?}");
    assert_eq!(stats.primes, calls.len(), "{settings:?}");
    (result, stats, calls)
}

/// [`reconstruct_over_q_as`] a rational function.
#[track_caller]
pub fn reconstruct_over_q(
    vars: &Arc<Vec<PolyVariable>>,
    oracle: impl FnMut(&Zp64, &[Element]) -> Option<Element>,
    settings: &Reconstructor,
) -> (QFraction, ReconstructionStats, HashMap<u64, usize>) {
    reconstruct_over_q_as(&Z, vars, oracle, settings)
}

/// [`reconstruct_over_q`] with the oracle [`q_oracle`]`(expected)`, and check
/// that the result is exactly `expected`.
#[track_caller]
pub fn assert_reconstructs_over_q(
    expected: &QFraction,
    settings: &Reconstructor,
) -> (ReconstructionStats, HashMap<u64, usize>) {
    let (result, stats, calls) =
        reconstruct_over_q(expected.numerator.variables(), q_oracle(expected), settings);
    assert_eq!(result, *expected, "{settings:?}");
    (stats, calls)
}

/// [`assert_reconstructs_over_q`] for a polynomial `expected`, reconstructed as
/// a [`QPoly`].
#[track_caller]
pub fn assert_reconstructs_polynomial_over_q(
    expected: &QFraction,
    settings: &Reconstructor,
) -> (ReconstructionStats, HashMap<u64, usize>) {
    let (result, stats, calls) = reconstruct_over_q_as::<QPoly>(
        &Q,
        expected.numerator.variables(),
        q_oracle(expected),
        settings,
    );
    assert_eq!(result, q_polynomial(expected), "{settings:?}");
    (stats, calls)
}

/// A term that vanishes at every oracle query made before it is complete, so
/// that an oracle adding it remains one consistent rational function whose
/// first slices do not show the term.
///
/// For `vars = [v0, v1, ...]`, value `c_i` is coordinate `v_i` of the first
/// query off the hyperplanes `x_{v_j} = c_j`, `j < i`. Once all values are
/// known the term is `prod_i (x_{v_i} - c_i)`; before, it is zero.
pub struct Hidden {
    vars: Vec<usize>,
    values: RefCell<Vec<Element>>,
}

impl Hidden {
    pub fn new(vars: &[usize]) -> Self {
        Hidden {
            vars: vars.to_vec(),
            values: RefCell::new(Vec::new()),
        }
    }

    pub fn value(&self, field: &Zp64, point: &[Element]) -> Element {
        let mut values = self.values.borrow_mut();
        let off_all = self
            .vars
            .iter()
            .zip(values.iter())
            .all(|(&v, c)| point[v] != *c);
        if values.len() < self.vars.len() && off_all {
            let next = point[self.vars[values.len()]];
            values.push(next);
        }
        if values.len() < self.vars.len() {
            return field.zero();
        }
        let factors = self.vars.iter().zip(values.iter());
        factors.fold(field.one(), |product, (&v, c)| {
            field.mul(&product, &field.sub(&point[v], c))
        })
    }

    /// The completed term as a polynomial in the variables of `template`.
    pub fn polynomial(&self, template: &Poly) -> Poly {
        let values = self.values.borrow();
        assert_eq!(
            values.len(),
            self.vars.len(),
            "the hidden term is incomplete"
        );
        let mut product = template.one();
        for (&v, c) in self.vars.iter().zip(values.iter()) {
            let mut exponents = vec![0; template.nvars()];
            exponents[v] = 1;
            let x = template.monomial(template.ring().one(), exponents);
            product = &product * &(&x - &template.constant(*c));
        }
        product
    }

    /// An oracle for `num / den`, polynomials in the variables of the caller
    /// followed by a variable that takes the value of this term.
    pub fn oracle<'a>(
        &'a self,
        num: &'a Poly,
        den: &'a Poly,
    ) -> impl Fn(&Zp64, &[Element]) -> Option<Element> + 'a {
        move |f, p| {
            let mut point = p.to_vec();
            point.push(self.value(f, p));
            ratio(num, den)(f, &point)
        }
    }

    /// The function of [`Hidden::oracle`] in the variables `vars`.
    pub fn expected(&self, num: &Poly, den: &Poly, vars: &Arc<Vec<PolyVariable>>) -> Fraction {
        let last = vars.len();
        let term = self.polynomial(num);
        let restrict = |p: &Poly| {
            let p = p.replace_with_poly(last, &term);
            let mut restricted = Poly::new(p.ring(), None, vars.clone());
            for t in &p {
                assert_eq!(t.exponents[last], 0);
                restricted.append_monomial(t.coefficient.clone(), &t.exponents[..last]);
            }
            restricted
        };
        fraction(&restrict(num), &restrict(den))
    }
}
