//! Reconstruction of multivariate rational functions and polynomials from their
//! values.
//!
//! Given only a way to evaluate an unknown rational function
//! `f(x_1, ..., x_n) = N(x) / D(x)` at points modulo a prime (a *black box* or
//! *oracle*), this module recovers the polynomials `N` and `D`. No degrees or
//! monomial supports need to be known. The type of the result selects what is
//! reconstructed, and the ring argument selects the coefficients:
//!
//! | Output | Ring | Reconstructs |
//! |---|---|---|
//! | [`RationalPolynomial<Zp64, E>`](RationalPolynomial) | a prime field [`Zp64`] | `f` over `Z_p` |
//! | [`RationalPolynomial<IntegerRing, E>`](RationalPolynomial) | [`Z`](const@crate::domains::integer::Z) | `f` over Q, with numerator and denominator in `Z[x]` |
//! | [`FactorizedRationalPolynomial<R, E>`](FactorizedRationalPolynomial) | `Zp64` or `Z` | as `RationalPolynomial`, with a factorized denominator |
//! | [`MultivariatePolynomial<Zp64, E>`](MultivariatePolynomial) | a prime field `Zp64` | a polynomial `f` over `Z_p` |
//! | [`MultivariatePolynomial<RationalField, E>`](MultivariatePolynomial) | [`Q`](const@crate::domains::rational::Q) | a polynomial `f` over Q |
//!
//! Each of these types has an associated function
//! `reconstruct(ring, variables, oracle)` that uses the default settings, for
//! example [`RationalPolynomial::reconstruct`]. A [`Reconstructor`] holds
//! settings, such as the method and limits on the work, and reports the work of
//! its last call in [`Reconstructor::stats`]. Over `Z_p` the function is
//! reconstructed in that field. Over Q it is reconstructed modulo several
//! primes, the images are combined by Chinese remaindering, and each coefficient
//! is recovered by rational number reconstruction \[6\].
//!
//! The exponent type `E` of the result (`u8`, `u16` or `u32`) is usually given
//! by a type annotation, as for
//! [`to_rational_polynomial`](crate::atom::AtomCore::to_rational_polynomial).
//! The reconstruction itself uses `u16` exponents. For a narrower `E` the degree
//! bound is capped at the largest exponent of `E`, as by
//! [`max_degree`](Reconstructor::max_degree) (for the total degree of the
//! Cuyt–Lee methods, at that exponent times the number of variables). A function
//! of higher degree fails as with `max_degree`: with
//! [`DegreeLimit`](ReconstructionError::DegreeLimit) over `Z_p`, while over Q
//! its prime images fail and the call ends with
//! [`PrimeLimit`](ReconstructionError::PrimeLimit). A result with an exponent
//! that `E` cannot hold fails with `DegreeLimit`.
//!
//! Use this module when `f` is expensive or impossible to compute symbolically
//! but cheap to evaluate modulo a prime, for example the solution of a linear
//! system whose entries depend on parameters, or the coefficients of an
//! integration-by-parts reduction. The cost is counted in oracle calls
//! (*probes*); it grows with the number of terms and the degrees of `N` and `D`,
//! not with the size of the intermediate expressions inside the oracle.
//!
//! # The oracle
//!
//! The oracle is a closure `FnMut(&Zp64, &[FiniteFieldElement<u64>]) -> O`. It
//! receives a prime field and a point with one coordinate per entry of
//! `variables`, in the same order, and returns the value of `f` at that point as
//! an element of the same field. Convert between integers and field elements
//! with `Zp64::to_element` and `Zp64::from_element`. The value `O` is an
//! `Option<FiniteFieldElement<u64>>`, or a
//! `Result<Option<FiniteFieldElement<u64>>, E>` for an oracle that can fail
//! (see [`OracleOutput`]).
//!
//! - It returns `None` (or `Ok(None)`) where `f` has no value, at a pole or
//!   where the value cannot be computed (for example a singular matrix). Such
//!   points are skipped, so they must be the exception.
//! - It must be deterministic: a point must always give the same value. The
//!   oracle is called sequentially, one point at a time. Over `Z_p` it is only
//!   called with that field, and each distinct point is requested at most once.
//! - Over Q it is called with several prime fields and must return `f mod p`
//!   for the same `f` every time. The images use primes above 2^61, or smooth
//!   primes for the BMA methods; the checks of every method use primes above
//!   2^62. At a prime that divides the denominator of a coefficient of `f`,
//!   `f mod p` does not exist: return `None` at every point, and that prime is
//!   skipped.
//! - Most coordinates are nonzero: powers of random field elements, or
//!   geometric sequences for the BMA methods. The Cuyt–Lee methods (and
//!   [`Automatic`](ReconstructionMethod::Automatic), which can select one) also
//!   evaluate at the origin and at points with zero coordinates; an oracle that
//!   is undefined there must return `None`.
//! - An `Err(e)` ends the call with
//!   [`ReconstructionError::Oracle(e)`](ReconstructionError::Oracle), and the
//!   oracle is not called again. With an `Option` oracle the error type is
//!   [`Infallible`].
//!
//! # Result and guarantees
//!
//! Over `Z_p` the numerator and denominator of a [`RationalPolynomial`] are
//! coprime and the leading coefficient of the denominator (in Symbolica's term
//! order) is one. Over Q they have integer coefficients and no common factor,
//! and the leading coefficient of the denominator is positive. A
//! [`FactorizedRationalPolynomial`] is the same function with its denominator
//! factored, as constructed by
//! [`from_num_den`](crate::domains::factorized_rational_polynomial::FromNumeratorAndFactorizedDenominator::from_num_den)
//! with factorization.
//!
//! A [`MultivariatePolynomial`] result requires `f` to be a polynomial. By
//! default each attempt interpolates it with
//! [`PolynomialBma`](ReconstructionMethod::PolynomialBma), whose probes grow
//! with the number of terms rather than the degree, in turns with
//! [`BalancedZippel`](ReconstructionMethod::BalancedZippel) where the field and
//! the degree bound allow it, and with `BalancedZippel` alone otherwise (see
//! [`Automatic`](ReconstructionMethod::Automatic)). `BalancedZippel` and the
//! other rational methods reconstruct `f` as a rational function, and a
//! non-constant denominator fails with
//! [`NotAPolynomial`](ReconstructionError::NotAPolynomial), over Q already at
//! the first prime image. So an oracle that is not a polynomial is rejected
//! after a few times as many probes as its reconstruction as a rational
//! function takes. An explicitly chosen `PolynomialBma` does not check this: on
//! such an oracle it ends with `DegreeLimit` (over Q with `PrimeLimit`),
//! possibly after very many probes.
//!
//! Reconstruction is probabilistic. A candidate is accepted only after it agrees
//! with the oracle at
//! [`verification_points`](Reconstructor::verification_points) (default 3)
//! fresh random points; over Q these checks are made modulo a prime above 2^62
//! that was not used to build the candidate. Over `Z_p`, a wrong candidate
//! `N'/D'` passes one check with probability at most `d / (p - 1)`, where `d` is
//! the larger total degree of `N·D'` and `N'·D`. Over Q the same bound holds at
//! the verification prime, provided the candidate differs from `f` modulo that
//! prime; the verification primes are fixed, not random. With primes of 61 bits
//! or more this is negligible. With a small prime, prefer a larger one or raise
//! `verification_points`.
//!
//! # Termination and limits
//!
//! The degrees are found adaptively. Each attempt starts from fresh random
//! points and assumes a degree bound, initially
//! [`initial_degree_bound`](Reconstructor::initial_degree_bound) (default 128),
//! which is doubled after a round of four failed attempts. A call over `Z_p`
//! ends with the result or with an error:
//!
//! - [`DegreeLimit`](ReconstructionError::DegreeLimit) when no candidate
//!   verifies at the largest degree bound. That is
//!   [`max_degree`](Reconstructor::max_degree) if set; by default the only caps
//!   are the field limit `min(32767, p/8 - verification_points - 1)` (for an
//!   explicitly chosen BMA method also the largest Kronecker box that fits the
//!   field) and the largest exponent of `E`;
//! - [`NoValues`](ReconstructionError::NoValues) when a whole round of attempts
//!   got no value from the oracle;
//! - [`InvalidSettings`](ReconstructionError::InvalidSettings) or
//!   [`UnsupportedField`](ReconstructionError::UnsupportedField) before the
//!   oracle is called, [`NotAPolynomial`](ReconstructionError::NotAPolynomial),
//!   an oracle error, or a limit from the settings.
//!
//! So a call terminates with the default settings, but an oracle that is not a
//! rational function is only rejected once the degree bound has grown to the
//! field limit, which can take many probes; an explicitly chosen BMA method can
//! take very long on an oracle that does not fit it. To bound the work, set
//!
//! - [`max_degree`](Reconstructor::max_degree), a hard cap on the degree bound;
//! - [`max_probes`](Reconstructor::max_probes) and
//!   [`max_attempts`](Reconstructor::max_attempts), caps on oracle calls and
//!   attempts;
//! - [`resource_limits`](Reconstructor::resource_limits), a time and memory
//!   budget for the whole call. Enclosing
//!   [`ResourceBudget`](crate::utils::resources::ResourceBudget) scopes apply as
//!   well. Limits are checked between oracle calls and between the steps of the
//!   reconstruction, so neither a running oracle call nor a running step is
//!   interrupted. A long step can overrun the time budget, for example the
//!   decoding of a BMA sequence of some 10^5 samples, which takes seconds.
//!
//! Over Q, a prime image that fails with `DegreeLimit`, `NoValues` or
//! [`AttemptLimit`](ReconstructionError::AttemptLimit) is skipped. After four
//! consecutive failed images, or four consecutive verification primes at which
//! the oracle gave too few values to accept or reject a candidate, the call fails
//! with [`PrimeLimit`](ReconstructionError::PrimeLimit). An oracle whose images
//! at different primes are not reductions of one function over Q never yields a
//! stable candidate; only [`max_primes`](Reconstructor::max_primes),
//! `max_probes` or the resource limits stop it.
//!
//! # Choosing a method
//!
//! | Method | Prime | Use when |
//! |---|---|---|
//! | [`Automatic`](ReconstructionMethod::Automatic) (default) | any | You know nothing about `f`. For a rational function, each attempt probes a few univariate slices and selects `BalancedZippel`, `BalancedZippelSeparated` or `CuytLeePruned`. For a polynomial, it alternates `PolynomialBma` with `BalancedZippel` where the field and degree bound allow it, and uses `BalancedZippel` otherwise. |
//! | [`BalancedZippel`](ReconstructionMethod::BalancedZippel) | any | `f` is sparse with high degrees in individual variables \[3\]. |
//! | [`BalancedZippelSeparated`](ReconstructionMethod::BalancedZippelSeparated) | any | The denominator factors into a polynomial in the last variable times one in the others, as in Eq. (28) of \[3\]. Otherwise the attempt continues as `BalancedZippel`. |
//! | [`CuytLee`](ReconstructionMethod::CuytLee) | any | `f` has a low total degree \[1, 2\]. |
//! | [`CuytLeePruned`](ReconstructionMethod::CuytLeePruned) | any | As `CuytLee`, usually with fewer probes \[1, 2\]. |
//! | [`PolynomialBma`](ReconstructionMethod::PolynomialBma) | in [`SMOOTH_PRIMES`] | Polynomial outputs, or rational outputs with [denominator hints](#denominator-hints) that contain the whole denominator: `f` (times the hints) is a polynomial with few terms of high degree; the probes grow with the number of terms, not the degree \[4, 5\]. |
//! | [`HuMonagan`](ReconstructionMethod::HuMonagan) | in [`SMOOTH_PRIMES`] | `f` is a sparse rational function with high degrees in every variable but the last \[4, 5\]. |
//!
//! The BMA methods (`PolynomialBma`, `HuMonagan`) need a prime from
//! [`SMOOTH_PRIMES`] whose `p - 1` exceeds their Kronecker box (see
//! [`bma_degree_bounds`](Reconstructor::bma_degree_bounds)), for example
//! `SMOOTH_PRIMES.iter().find(|(p, _, _)| *p > 1 << 61)`.
//!
//! The order of `variables` affects the cost, not the result. Balanced Zippel
//! adds one variable at a time, starting with the first. Put the variable that
//! separates from the rest of the denominator last for
//! `BalancedZippelSeparated` (with five or more variables, `Automatic` looks for
//! such a variable itself), and the variable of lowest degree last for
//! `HuMonagan`, which interpolates it densely.
//!
//! # Settings and statistics
//!
//! [`Reconstructor::new`] has the default settings, which suit most inputs; each
//! setter documents its default. The method is chosen with
//! [`method`](Reconstructor::method), the confidence with
//! [`verification_points`](Reconstructor::verification_points) and the random
//! samples with [`seed`](Reconstructor::seed). The degree search is steered by
//! [`initial_degree_bound`](Reconstructor::initial_degree_bound),
//! [`max_degree`](Reconstructor::max_degree) and, for the BMA methods,
//! [`bma_degree_bounds`](Reconstructor::bma_degree_bounds). The work is bounded
//! by [`max_probes`](Reconstructor::max_probes),
//! [`max_attempts`](Reconstructor::max_attempts),
//! [`max_primes`](Reconstructor::max_primes) and
//! [`resource_limits`](Reconstructor::resource_limits).
//! [`degree_race`](Reconstructor::degree_race) can save probes when numerator
//! and denominator degrees differ a lot, and
//! [`denominator_hint`](Reconstructor::denominator_hint) passes known factors of
//! the denominator (see below).
//!
//! After each call, [`Reconstructor::stats`] reports the work done, also when
//! the call failed, as [`ReconstructionStats`]; `probes` counts the oracle
//! calls.
//!
//! # Denominator hints
//!
//! Factors of the denominator are often known or suspected in advance: the
//! determinant of a linear system whose solution is reconstructed, or the
//! factors that can appear in the coefficients of an integration-by-parts
//! reduction. Pass them with
//! [`Reconstructor::denominator_hint`], each with a power. The reconstruction
//! then interpolates `g = f h_1^k_1 ... h_m^k_m`, whose denominator lacks the
//! hinted factors, and divides the hints out of `g` again. The result is the
//! same as without hints, for every method and over `Z_p` and Q; hints apply
//! to rational outputs only.
//!
//! - Hints pay off when they remove much of the degree of the denominator.
//!   When they contain the whole denominator, `g` is a polynomial: a sparse
//!   one then costs few probes. With hints,
//!   [`Automatic`](ReconstructionMethod::Automatic) first probes for a sparse
//!   polynomial, and [`PolynomialBma`](ReconstructionMethod::PolynomialBma)
//!   accepts a rational output.
//! - Hints may be partial, composite, scaled by a constant, or wrong. A wrong
//!   hint, or a power that is too high, raises the degree of `g` and costs
//!   probes, but it does not change the result.
//! - The degree settings and the exponent type of the output describe `f`, not
//!   `g`: the reconstruction raises its degree bounds by the degree of the
//!   hints, so a wrong hint does not make a call fail with `DegreeLimit`.
//!
//! ```
//! use std::sync::Arc;
//! use symbolica::{poly::reconstruction::Reconstructor, prelude::*};
//!
//! let field = Zp64::new(2_305_843_009_213_693_951); // 2^61 - 1
//! let vars: Arc<Vec<PolyVariable>> = Arc::new(vec![symbol!("x").into(), symbol!("y").into()]);
//! let num: MultivariatePolynomial<_, u16> = parse!("x^3+2*y").to_polynomial(&field, vars.clone());
//! let den: MultivariatePolynomial<_, u16> =
//!     parse!("(x+y+1)^6*(x*y+3)").to_polynomial(&field, vars.clone());
//! let oracle = |field: &Zp64, point: &[FiniteFieldElement<u64>]| {
//!     let d = den.replace_all(point);
//!     (!field.is_zero(&d)).then(|| field.div(&num.replace_all(point), &d))
//! };
//!
//! // A guess with integer coefficients: (x + y + 1)^6 divides the denominator.
//! let hint: MultivariatePolynomial<IntegerRing, u16> =
//!     parse!("x+y+1").to_polynomial(&Z, vars.clone());
//! let mut hinted = Reconstructor::new().denominator_hint(hint, 6);
//! let r: RationalPolynomial<Zp64, u16> = hinted.reconstruct(&field, vars.clone(), oracle)?;
//!
//! let mut plain = Reconstructor::new();
//! let expected: RationalPolynomial<Zp64, u16> = plain.reconstruct(&field, vars, oracle)?;
//! assert_eq!(r, expected);
//! assert!(hinted.stats().probes < plain.stats().probes);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Examples
//!
//! Over `Z_p`, with a closure standing in for an expensive computation:
//!
//! ```
//! use std::sync::Arc;
//! use symbolica::prelude::*;
//!
//! let field = Zp64::new(2_305_843_009_213_693_951); // 2^61 - 1
//! let vars: Arc<Vec<PolyVariable>> = Arc::new(vec![symbol!("x").into(), symbol!("y").into()]);
//! let num: MultivariatePolynomial<_, u16> = parse!("3*x+7*y").to_polynomial(&field, vars.clone());
//! let den: MultivariatePolynomial<_, u16> =
//!     parse!("x+y+4*x*y").to_polynomial(&field, vars.clone());
//!
//! let r: RationalPolynomial<Zp64, u16> = RationalPolynomial::reconstruct(&field, vars, |field, point| {
//!     let d = den.replace_all(point);
//!     // `None` marks a point where the function has no value.
//!     (!field.is_zero(&d)).then(|| field.div(&num.replace_all(point), &d))
//! })?;
//! assert_eq!(&r.numerator * &den, &r.denominator * &num);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! Over Q, for `f = (x^2/3 + 5y) / (xy - 7)` evaluated modulo whichever prime
//! the reconstruction asks for:
//!
//! ```
//! use std::sync::Arc;
//! use symbolica::prelude::*;
//!
//! let vars: Arc<Vec<PolyVariable>> = Arc::new(vec![symbol!("x").into(), symbol!("y").into()]);
//! let r: RationalPolynomial<IntegerRing, u16> = RationalPolynomial::reconstruct(&Z, vars.clone(), |field, p| {
//!     let x2_3 = field.div(&field.mul(&p[0], &p[0]), &field.to_element(3));
//!     let num = field.add(&x2_3, &field.mul(&field.to_element(5), &p[1]));
//!     let den = field.sub(&field.mul(&p[0], &p[1]), &field.to_element(7));
//!     (!field.is_zero(&den)).then(|| field.div(&num, &den))
//! })?;
//! let expected: RationalPolynomial<_, u16> =
//!     parse!("(x^2/3+5*y)/(x*y-7)").to_rational_polynomial(&Q, &Z, Some(vars));
//! assert_eq!(r, expected);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! A [`Reconstructor`] with a time budget and a method, which reports the work
//! of its last call:
//!
//! ```
//! use std::{sync::Arc, time::Duration};
//! use symbolica::{
//!     poly::reconstruction::{ReconstructionMethod, Reconstructor},
//!     prelude::*,
//!     utils::resources::ResourceLimits,
//! };
//!
//! let vars: Arc<Vec<PolyVariable>> = Arc::new(vec![symbol!("x").into(), symbol!("y").into()]);
//! let mut reconstructor = Reconstructor::new()
//!     .method(ReconstructionMethod::BalancedZippel)
//!     .resource_limits(ResourceLimits {
//!         max_elapsed: Some(Duration::from_secs(60)),
//!         ..Default::default()
//!     });
//! // f = (x^3 + 12345678901234567890 y) / (x + y + 1)
//! let r: RationalPolynomial<IntegerRing, u16> = reconstructor.reconstruct(&Z, vars.clone(), |field, p| {
//!     let c = field.to_element(12345678901234567890);
//!     let num = field.add(&field.pow(&p[0], 3), &field.mul(&c, &p[1]));
//!     let den = field.add(&field.add(&p[0], &p[1]), &field.one());
//!     (!field.is_zero(&den)).then(|| field.div(&num, &den))
//! })?;
//! let expected: RationalPolynomial<_, u16> =
//!     parse!("(x^3+12345678901234567890*y)/(x+y+1)").to_rational_polynomial(&Q, &Z, Some(vars));
//! assert_eq!(r, expected);
//! // At least one prime for the image and one to verify it.
//! let stats = reconstructor.stats();
//! assert!(stats.primes >= 2 && stats.probes > 0);
//! println!("{r} using {} primes and {} oracle calls", stats.primes, stats.probes);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! An oracle that can fail, here because the computation was cancelled. The
//! error ends the call:
//!
//! ```
//! use std::sync::Arc;
//! use symbolica::{poly::reconstruction::ReconstructionError, prelude::*};
//!
//! #[derive(Debug, PartialEq)]
//! struct Cancelled;
//!
//! let vars: Arc<Vec<PolyVariable>> = Arc::new(vec![symbol!("x").into()]);
//! let mut calls = 0;
//! let result = RationalPolynomial::<IntegerRing, u16>::reconstruct(&Z, vars, |field, p| {
//!     calls += 1;
//!     if calls > 5 {
//!         return Err(Cancelled);
//!     }
//!     Ok(Some(field.add(&p[0], &field.one())))
//! });
//! assert!(matches!(result, Err(ReconstructionError::Oracle(Cancelled))));
//! ```
//!
//! A polynomial with rational coefficients, and a rational function over `Z_p`
//! with its denominator factored:
//!
//! ```
//! use std::sync::Arc;
//! use symbolica::prelude::*;
//!
//! let vars: Arc<Vec<PolyVariable>> = Arc::new(vec![symbol!("x").into(), symbol!("y").into()]);
//! // f = x^100 y / 7 + 3 y^50 + 1
//! let p: MultivariatePolynomial<_, u16> = MultivariatePolynomial::reconstruct(&Q, vars.clone(), |field, p| {
//!     let t = field.div(&field.mul(&field.pow(&p[0], 100), &p[1]), &field.to_element(7));
//!     Some(field.add(&field.add(&t, &field.mul(&field.to_element(3), &field.pow(&p[1], 50))), &field.one()))
//! })?;
//! assert_eq!(p, parse!("x^100*y/7+3*y^50+1").to_polynomial(&Q, vars.clone()));
//!
//! let field = Zp64::new(1_000_003);
//! let f: FactorizedRationalPolynomial<Zp64, u16> = FactorizedRationalPolynomial::reconstruct(&field, vars, |field, p| {
//!     // 1 / ((x + 1) (x + y))
//!     let den = field.mul(&field.add(&p[0], &field.one()), &field.add(&p[0], &p[1]));
//!     (!field.is_zero(&den)).then(|| field.inv(&den))
//! })?;
//! assert_eq!(f.denominators.len(), 2);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! The example `examples/rational_function_reconstruction.rs` reconstructs the
//! solution of a parametric linear system that is solved numerically modulo each
//! prime, with and without the determinant of the system as a denominator hint.
//!
//! # References
//!
//! 1. A. Cuyt, W.-s. Lee, *Sparse interpolation of multivariate rational
//!    functions*, Theoret. Comput. Sci. 412 (2011).
//! 2. J. Klappert, F. Lange, *Reconstructing rational functions with FireFly*,
//!    Comput. Phys. Commun. 247 (2020), arXiv:1904.00009, Sect. 2.2.
//! 3. A. V. Smirnov, M. Zeng, *Feynman integral reduction: balanced
//!    reconstruction of sparse rational functions and implementation on
//!    supercomputers in a co-design approach*, arXiv:2409.19099, Sect. 2.5.
//! 4. M. Ben-Or, P. Tiwari, *A deterministic algorithm for sparse multivariate
//!    polynomial interpolation*, STOC 1988.
//! 5. J. Hu, M. Monagan, *A fast parallel sparse polynomial GCD algorithm*,
//!    J. Symbolic Comput. (2021).
//! 6. M. Monagan, *Maximal quotient rational reconstruction: an almost optimal
//!    algorithm for rational reconstruction*, ISSAC 2004.
//! 7. A. Maier, *Scaling up to multivariate rational function reconstruction*,
//!    arXiv:2409.08757, Eqs. (6)–(7).
//! 8. R. Zippel, *Interpolating polynomials from their values*, J. Symbolic
//!    Comput. 9 (1990).
//!
//! # Implementation map
//!
//! For readers of the source in `src/poly/reconstruction/`:
//!
//! - `reconstruction.rs`: this documentation and the public API;
//! - `output.rs`: the output types, their `reconstruct` functions and the
//!   conversion of results to them;
//! - `driver.rs`: validation, the attempt loop, degree-bound widening and
//!   termination;
//! - `context.rs`: sampling, the probe cache, oracle transforms, restoring the
//!   variable order and verification;
//! - `univariate.rs`: Thiele interpolation \[2, 7\], degree races, rows at learned
//!   degrees and sparse rows;
//! - `balanced.rs`: balanced Zippel \[3\];
//! - `cuyt_lee.rs`: Cuyt–Lee with Zippel interpolation \[1, 2, 8\];
//! - `bma.rs`: `PolynomialBma` and `HuMonagan` \[4, 5\], and the alternation
//!   of `PolynomialBma` with balanced Zippel by `Automatic` for polynomials;
//! - `automatic.rs`: the `Automatic` selection for rational functions and its
//!   reconstruction after removing shared univariate factors;
//! - `hints.rs`: denominator hints: their normalization, the hinted oracle, the
//!   raised degree bounds and the division of the hints out of the result;
//! - `over_q.rs`: lifting to Q by Chinese remaindering and rational
//!   reconstruction \[6\]; `over_q/support_reuse.rs` reconstructs later images
//!   from the learned support, and `over_q/content_factors.rs` removes small
//!   univariate factors.
//!
//! [`SMOOTH_PRIMES`]: crate::domains::finite_field::SMOOTH_PRIMES

use crate::{
    domains::{
        Ring,
        factorized_rational_polynomial::FactorizedRationalPolynomial,
        finite_field::{FiniteFieldElement, Zp64},
        integer::IntegerRing,
        rational_polynomial::RationalPolynomial,
    },
    poly::{PolyVariable, PositiveExponent, polynomial::MultivariatePolynomial},
    utils::resources::{ResourceLimitError, ResourceLimits},
};
use std::{convert::Infallible, fmt, sync::Arc};

mod automatic;
mod balanced;
mod bma;
mod context;
mod cuyt_lee;
mod driver;
mod hints;
mod output;
mod over_q;
mod univariate;

mod sealed {
    /// The supertrait that keeps [`ReconstructionOutput`](super::ReconstructionOutput)
    /// and [`OracleOutput`](super::OracleOutput) from being implemented outside
    /// this crate.
    pub trait Sealed {}

    /// An argument of the hidden methods of the sealed traits. Code outside
    /// this crate cannot name it, so it cannot call them.
    #[derive(Clone, Copy, Debug)]
    pub struct Token;
}

/// A type that a reconstruction can produce, with the ring that selects its
/// coefficients.
///
/// The output type of [`Reconstructor::reconstruct`] and of the associated
/// functions `reconstruct` of the implementing types. It is implemented, for
/// every [`PositiveExponent`] `E`, for
///
/// - [`RationalPolynomial<Zp64, E>`](RationalPolynomial) and
///   [`FactorizedRationalPolynomial<Zp64, E>`](FactorizedRationalPolynomial),
///   with `Ring = Zp64`: a rational function over the prime field;
/// - [`RationalPolynomial<IntegerRing, E>`](RationalPolynomial) and
///   [`FactorizedRationalPolynomial<IntegerRing, E>`](FactorizedRationalPolynomial),
///   with `Ring = IntegerRing`: a rational function over Q, with numerator and
///   denominator in `Z[x]`;
/// - [`MultivariatePolynomial<Zp64, E>`](MultivariatePolynomial), with
///   `Ring = Zp64`: a polynomial over the prime field;
/// - [`MultivariatePolynomial<RationalField, E>`](MultivariatePolynomial), with
///   `Ring = RationalField`: a polynomial over Q.
///
/// The trait is sealed: it cannot be implemented outside Symbolica.
///
/// ```compile_fail,E0277
/// use symbolica::{domains::integer::IntegerRing, poly::reconstruction::ReconstructionOutput};
///
/// struct Integers;
///
/// impl ReconstructionOutput for Integers {
///     type Ring = IntegerRing;
/// }
/// ```
pub trait ReconstructionOutput: Sized + sealed::Sealed {
    /// The ring argument: `Zp64` for a prime field, `IntegerRing` for a
    /// rational function over Q, `RationalField` for a polynomial over Q.
    type Ring: Ring;

    /// The implementation of [`Reconstructor::reconstruct`] for this type.
    #[doc(hidden)]
    fn reconstruct_with<F, O>(
        reconstructor: &mut Reconstructor,
        ring: &Self::Ring,
        variables: Arc<Vec<PolyVariable>>,
        oracle: F,
        _: sealed::Token,
    ) -> std::result::Result<Self, ReconstructionError<O::Error>>
    where
        F: FnMut(&Zp64, &[FiniteFieldElement<u64>]) -> O,
        O: OracleOutput;
}

/// A value that an oracle can return.
///
/// Implemented for
///
/// - `Option<FiniteFieldElement<u64>>`: the value, or `None` where the function
///   has no value. The error type is [`Infallible`], so the reconstruction
///   returns a [`ReconstructionError`] with its default parameter;
/// - `Result<Option<FiniteFieldElement<u64>>, E>`: as the `Option`, or `Err(e)`
///   to abort. The reconstruction then fails with
///   [`ReconstructionError::Oracle(e)`](ReconstructionError::Oracle), and the
///   oracle is not called again.
///
/// The trait is sealed: it cannot be implemented outside Symbolica.
///
/// ```compile_fail,E0277
/// use symbolica::poly::reconstruction::OracleOutput;
///
/// struct Value(u64);
///
/// impl OracleOutput for Value {
///     type Error = std::convert::Infallible;
/// }
/// ```
pub trait OracleOutput: sealed::Sealed {
    /// The error type of a fallible oracle, [`Infallible`] otherwise.
    type Error;

    /// The value, or the error of the oracle.
    #[doc(hidden)]
    fn into_result(
        self,
        _: sealed::Token,
    ) -> std::result::Result<Option<FiniteFieldElement<u64>>, Self::Error>;
}

/// Reconstructs functions from their values with configurable settings, and
/// reports the work of its last call.
///
/// Start from [`Reconstructor::new`], which has the default settings, and
/// adjust it with the builder methods, each of which documents its default.
/// The setters do not check their arguments; a value outside the documented
/// range makes [`reconstruct`](Self::reconstruct) fail with
/// [`ReconstructionError::InvalidSettings`] before the oracle is called. All
/// limits are optional; with the default settings a call over a prime field
/// always terminates (see the
/// [module documentation](crate::poly::reconstruction#termination-and-limits)).
///
/// The associated functions `reconstruct` of the output types, such as
/// [`RationalPolynomial::reconstruct`], are shorthands for
/// `Reconstructor::new().reconstruct(..)`.
///
/// ```
/// use std::sync::Arc;
/// use symbolica::{poly::reconstruction::Reconstructor, prelude::*};
///
/// let field = Zp64::new(1_000_003);
/// let vars: Arc<Vec<PolyVariable>> = Arc::new(vec![symbol!("x").into()]);
/// let mut reconstructor = Reconstructor::new().max_degree(500).max_probes(100_000);
/// // f = 1 / (x^2 + 1)
/// let f: RationalPolynomial<Zp64, u16> = reconstructor.reconstruct(&field, vars, |field, p| {
///     let den = field.add(&field.mul(&p[0], &p[0]), &field.one());
///     (!field.is_zero(&den)).then(|| field.inv(&den))
/// })?;
/// assert_eq!(f.denominator.degree(0), 2);
/// assert!(reconstructor.stats().probes > 0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug, Default)]
pub struct Reconstructor {
    settings: Settings,
    stats: ReconstructionStats,
}

impl Reconstructor {
    /// Create a reconstructor with the default settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Reconstruct the function that `oracle` evaluates, as a `T` in
    /// `variables` over `ring`.
    ///
    /// The output type `T` and `ring` select what is reconstructed, see
    /// [`ReconstructionOutput`]: a prime field `Zp64` reconstructs over `Z_p`,
    /// `Z` a rational function over Q and `Q` a polynomial over Q. `T` is
    /// usually given by a type annotation, which must name the complete type,
    /// such as `RationalPolynomial<Zp64, u16>`: unlike in the associated
    /// functions such as [`RationalPolynomial::reconstruct`], the ring argument
    /// does not determine the coefficient ring of `T`. With a turbofish, write
    /// `reconstruct::<RationalPolynomial<Zp64, u16>, _, _>`. The oracle receives a prime field
    /// and a point with one coordinate per entry of `variables`, in the same
    /// order, and returns the value of the function there in the same field:
    /// `None` at a pole or where no value is available, and for a fallible
    /// oracle `Err(e)` to abort (see [`OracleOutput`]). It must be
    /// deterministic. Over a prime field it is called with that field only, at
    /// most once per distinct point; over Q with the primes that the lifting
    /// picks, see the [module documentation](crate::poly::reconstruction). The
    /// order of `variables` affects the cost, not the result.
    ///
    /// The result is checked at
    /// [`verification_points`](Self::verification_points) fresh random points,
    /// which is a probabilistic guarantee, not a proof. A prime field must have
    /// a prime modulus (this is not checked) of at least
    /// `8 * (verification_points + 2)`; the BMA methods require a prime listed
    /// in [`SMOOTH_PRIMES`](crate::domains::finite_field::SMOOTH_PRIMES).
    ///
    /// [`stats`](Self::stats) reports the work of this call afterwards, also
    /// when it failed.
    ///
    /// # Errors
    ///
    /// - [`ReconstructionError::InvalidSettings`] or
    ///   [`ReconstructionError::UnsupportedField`] before the oracle is called;
    /// - [`ReconstructionError::Oracle`] when the oracle returned `Err`;
    /// - [`ReconstructionError::DegreeLimit`] when no candidate verifies at the
    ///   largest degree bound, and [`ReconstructionError::NoValues`] when a
    ///   round of attempts gets no value at all (over Q, such prime images are
    ///   skipped, see [`ReconstructionError::PrimeLimit`]);
    /// - [`ReconstructionError::PrimeLimit`] over Q, when the lifting runs out
    ///   of primes;
    /// - [`ReconstructionError::NotAPolynomial`] for a polynomial output whose
    ///   function has a non-constant denominator, unless the method is
    ///   [`PolynomialBma`](ReconstructionMethod::PolynomialBma), which fails
    ///   with `DegreeLimit` (over Q `PrimeLimit`) instead;
    /// - [`ReconstructionError::ProbeLimit`],
    ///   [`ReconstructionError::AttemptLimit`] and
    ///   [`ReconstructionError::ResourceLimit`] when a limit of the settings
    ///   is reached.
    ///
    /// Over a prime field the call terminates also without limits. An
    /// explicitly chosen BMA method can take very long before that on an
    /// oracle that does not fit it, see [`ReconstructionMethod::PolynomialBma`];
    /// `max_probes` or a time budget bounds the work. Over Q, an oracle that is
    /// not the reduction of one function with rational coefficients may need
    /// `max_primes` or a resource budget to stop.
    pub fn reconstruct<T, F, O>(
        &mut self,
        ring: &T::Ring,
        variables: Arc<Vec<PolyVariable>>,
        oracle: F,
    ) -> std::result::Result<T, ReconstructionError<O::Error>>
    where
        T: ReconstructionOutput,
        F: FnMut(&Zp64, &[FiniteFieldElement<u64>]) -> O,
        O: OracleOutput,
    {
        T::reconstruct_with(self, ring, variables, oracle, sealed::Token)
    }

    /// The work of the most recent call of [`reconstruct`](Self::reconstruct),
    /// also when it failed. All counters are zero before the first call.
    pub fn stats(&self) -> &ReconstructionStats {
        &self.stats
    }

    /// Reset the statistics and run `body` in the resource scope of the
    /// settings, with the oracle's errors kept aside for the caller.
    fn run<T, O: OracleOutput>(
        &mut self,
        mut oracle: impl FnMut(&Zp64, &[Element]) -> O,
        body: impl FnOnce(&mut BlackBox<'_>, &Settings, &mut ReconstructionStats) -> Result<T>,
    ) -> std::result::Result<T, ReconstructionError<O::Error>> {
        let Self { settings, stats } = self;
        *stats = ReconstructionStats::default();
        driver::run_with_oracle(
            settings,
            |field, point| oracle(field, point).into_result(sealed::Token),
            |black_box| body(black_box, settings, stats),
        )
    }

    /// Set the strategy used for each finite-field image (default:
    /// [`ReconstructionMethod::Automatic`]).
    pub fn method(mut self, method: ReconstructionMethod) -> Self {
        self.settings.method = method;
        self
    }

    /// Set the seed of the random sample points (default: a fixed constant).
    ///
    /// With a deterministic oracle, equal settings give the same result and the
    /// same oracle calls for a given Symbolica version built with the same Rust
    /// toolchain and dependencies; the sample streams use hashers and random
    /// number generators whose output may change between their releases.
    /// Different seeds give independent samples.
    pub fn seed(mut self, seed: u64) -> Self {
        self.settings.seed = seed;
        self
    }

    /// Set the number of fresh random points at which a candidate must agree
    /// with the oracle before it is accepted (default: 3). Must be between 1 and
    /// 65536.
    ///
    /// The same number of agreeing samples ends each univariate interpolation,
    /// and over Q the candidate is also checked at this many points modulo an
    /// independent prime. More points make a wrong result less likely, at the
    /// cost of more oracle calls.
    pub fn verification_points(mut self, points: usize) -> Self {
        self.settings.verification_points = points;
        self
    }

    /// Set the starting degree bound of the adaptive degree search (default:
    /// 128). Must be positive.
    ///
    /// The bound limits the degree of each variable for balanced Zippel and for
    /// the univariate rows of the BMA methods, the total degree for Cuyt–Lee, and
    /// the exponent of each variable in the Kronecker box of the BMA methods
    /// without [`bma_degree_bounds`](Self::bma_degree_bounds). After a round of
    /// four failed attempts the bound is doubled, up to the ceiling described
    /// at [`max_degree`](Self::max_degree). A bound close to the actual degree
    /// saves work. With [denominator hints](Self::denominator_hint) it bounds
    /// the function itself; the bound of the hinted function is raised by the
    /// degree of the hints.
    pub fn initial_degree_bound(mut self, degree: u16) -> Self {
        self.settings.initial_degree_bound = degree;
        self
    }

    /// Set a hard cap for the adaptive degree bound (default: none). Must be
    /// positive.
    ///
    /// When no candidate verifies at the cap, the call fails with
    /// [`ReconstructionError::DegreeLimit`]. Independently of this setting, the
    /// bound never exceeds `min(32767, p/8 - verification_points - 1)` for the
    /// prime `p`, nor the largest exponent of the output's exponent type (for
    /// the total degree of the Cuyt–Lee methods, that exponent times the number
    /// of variables), nor, for an explicitly chosen BMA method without
    /// [`bma_degree_bounds`](Self::bma_degree_bounds), the largest uniform
    /// Kronecker box that fits below `p - 1`. Over Q, a prime image that fails
    /// this way is skipped; four consecutive skipped images fail with
    /// [`ReconstructionError::PrimeLimit`]. With
    /// [denominator hints](Self::denominator_hint), the cap and the exponent
    /// type bound the function itself; the cap of the hinted function is raised
    /// by the degree of the hints.
    pub fn max_degree(mut self, degree: u16) -> Self {
        self.settings.max_degree = Some(degree);
        self
    }

    /// Set the degree of each variable in the Kronecker box of the BMA methods,
    /// one entry per variable (default: none, the adaptive degree bound in every
    /// variable). Ignored by the rational methods.
    ///
    /// The box is fixed: it is not widened, so every exponent must be at most
    /// its entry, and no entry may exceed [`max_degree`](Self::max_degree) or
    /// the largest exponent of the output's exponent type. The product of
    /// `entry + 1` over the encoded variables (all variables for
    /// `PolynomialBma`, all but the last for `HuMonagan`) must be below `p - 1`.
    /// `HuMonagan` ignores the last entry; the last variable uses the adaptive
    /// degree bound. With a fixed box, `PolynomialBma` fails with
    /// [`ReconstructionError::DegreeLimit`] after one round of four failed
    /// attempts. A tight box allows a smaller smooth prime.
    ///
    /// For a polynomial output, [`Automatic`](ReconstructionMethod::Automatic)
    /// checks the bounds as well, and uses `PolynomialBma` with this box when
    /// it fits the field (over Q, a prime of
    /// [`SMOOTH_PRIMES`](crate::domains::finite_field::SMOOTH_PRIMES) below
    /// 2^63) and `BalancedZippel`, which ignores them, otherwise. For a
    /// rational output with [denominator hints](Self::denominator_hint),
    /// `Automatic` checks them too and uses this box for its polynomial probe.
    /// With hints, the entries bound the function itself: each is raised by
    /// the degree of the hints in its variable, and the raised box must fit
    /// below `p - 1`.
    pub fn bma_degree_bounds(mut self, bounds: Vec<u16>) -> Self {
        self.settings.bma_degree_bounds = Some(bounds);
        self
    }

    /// Allow at most this many oracle calls (default: no limit); fail with
    /// [`ReconstructionError::ProbeLimit`] when another call would be needed.
    /// Must be positive.
    ///
    /// Every distinct call counts, including calls that return `None`, calls of
    /// failed attempts and verification; repeated points are answered from a
    /// cache. Over Q this is the total over all primes, including verification.
    pub fn max_probes(mut self, probes: usize) -> Self {
        self.settings.max_probes = Some(probes);
        self
    }

    /// Allow at most this many attempts (default: no limit); fail with
    /// [`ReconstructionError::AttemptLimit`] when another attempt would be
    /// needed. Must be positive.
    ///
    /// Each attempt uses new random anchors; one fails at an unlucky anchor or
    /// when the degree bound is too small. Over Q this limits each prime image:
    /// an image that reaches the limit is skipped, and four consecutive skipped
    /// images fail with [`ReconstructionError::PrimeLimit`].
    pub fn max_attempts(mut self, attempts: usize) -> Self {
        self.settings.max_attempts = Some(attempts);
        self
    }

    /// Over Q, use at most this many primes, verification primes included
    /// (default: no limit); fail with [`ReconstructionError::PrimeLimit`] when
    /// another prime would be needed. Must be at least 2.
    ///
    /// Primes used to verify a candidate count as well. Ignored when the ring is
    /// a prime field.
    pub fn max_primes(mut self, primes: usize) -> Self {
        self.settings.max_primes = Some(primes);
        self
    }

    /// Set a cooperative RAM and elapsed-time budget for the whole call (default:
    /// no limits).
    ///
    /// When it is exceeded, the call fails with
    /// [`ReconstructionError::ResourceLimit`]. Budgets of enclosing
    /// [`ResourceBudget`](crate::utils::resources::ResourceBudget) scopes apply as
    /// well. The budget is checked between oracle calls and between the steps
    /// of the reconstruction, so a running oracle call is not interrupted, and
    /// a long step, such as decoding a long BMA sequence, can overrun it.
    pub fn resource_limits(mut self, limits: ResourceLimits) -> Self {
        self.settings.resource_limits = limits;
        self
    }

    /// Also try rational functions with a much smaller numerator or denominator
    /// degree on every univariate slice (default: false).
    ///
    /// The candidates use the same samples as Thiele interpolation, so this
    /// trades extra arithmetic for fewer oracle calls on slices whose numerator
    /// and denominator degrees differ a lot.
    pub fn degree_race(mut self, race: bool) -> Self {
        self.settings.degree_race = race;
        self
    }

    /// Add a hint: a guess that `factor^power` divides the denominator of the
    /// function (default: no hints). Unlike the other setters, this one
    /// accumulates: every call adds a hint to those before, and the hints apply
    /// to every later call of [`reconstruct`](Self::reconstruct).
    ///
    /// The reconstruction interpolates the function times the hints, whose
    /// denominator has a lower degree, and divides the hints out again, so the
    /// result is the same as without hints (see
    /// [Denominator hints](crate::poly::reconstruction#denominator-hints)). A
    /// hint may be partial (a factor of the denominator, or a lower power),
    /// composite (a product of factors), scaled by a constant, or wrong (a
    /// factor that does not divide the denominator, or a power that is too
    /// high); a wrong hint only costs probes. The variables of `factor` are
    /// matched by name to the `variables` of each call, so it may use a subset
    /// of them, in any order. Its integer coefficients serve every ring: over a
    /// prime field they are reduced modulo `p`.
    ///
    /// Hints apply to rational outputs ([`RationalPolynomial`] and
    /// [`FactorizedRationalPolynomial`]). With hints, such an output also
    /// accepts [`PolynomialBma`](ReconstructionMethod::PolynomialBma), for hints
    /// that contain the whole denominator, and
    /// [`Automatic`](ReconstructionMethod::Automatic) first probes for a sparse
    /// polynomial. A call fails with [`ReconstructionError::InvalidSettings`]
    /// before the oracle is called when it has hints and a
    /// [`MultivariatePolynomial`] output, or when a hint is zero or constant
    /// (also after reduction modulo `p`), has power zero, depends on a variable
    /// that the call does not have, or has a degree above 32767 in a variable
    /// (also all hints together).
    ///
    /// The degree settings ([`initial_degree_bound`](Self::initial_degree_bound),
    /// [`max_degree`](Self::max_degree) and
    /// [`bma_degree_bounds`](Self::bma_degree_bounds)) and the exponent type of
    /// the output describe the function itself. The bounds of the hinted
    /// function are raised by the degree of the product of the hints: by its
    /// total degree for the Cuyt–Lee methods, by its largest degree in one
    /// variable otherwise, and per variable for `bma_degree_bounds`, at most to
    /// the limits of the field. So a wrong hint makes a call fail with
    /// [`DegreeLimit`](ReconstructionError::DegreeLimit) only when the hinted
    /// function exceeds those limits.
    ///
    /// The oracle is called at every point the reconstruction needs, also where
    /// a hint vanishes; there its value is discarded and counts as a pole, so
    /// `probes` still counts the oracle calls.
    pub fn denominator_hint<E: PositiveExponent>(
        mut self,
        factor: MultivariatePolynomial<IntegerRing, E>,
        power: usize,
    ) -> Self {
        self.settings
            .denominator_hints
            .push((hints::widen(factor), power));
        self
    }

    // Tuning switches for benchmarks and tests. Their effect may change between
    // versions.

    /// Over Q, reconstruct later images from the support and the stable
    /// coefficients of earlier ones (default: true).
    #[doc(hidden)]
    pub fn reuse_coefficients(mut self, reuse: bool) -> Self {
        self.settings.reuse_coefficients = reuse;
        self
    }

    /// Over Q, remove confirmed small univariate factors when lifting stalls
    /// (default: true). Requires `reuse_coefficients`.
    #[doc(hidden)]
    pub fn reuse_rational_factors(mut self, reuse: bool) -> Self {
        self.settings.reuse_rational_factors = reuse;
        self
    }

    /// Interpolate balanced rows on the exponents of an earlier row when that
    /// saves probes (default: true).
    #[doc(hidden)]
    pub fn reuse_row_support(mut self, reuse: bool) -> Self {
        self.settings.reuse_row_support = reuse;
        self
    }

    /// The number of samples of the polynomial probe that `HuMonagan` tries
    /// before rational interpolation, and that `Automatic` tries first for a
    /// rational output with denominator hints (default: 32). Zero disables
    /// both probes.
    #[doc(hidden)]
    pub fn bma_polynomial_probe_limit(mut self, samples: usize) -> Self {
        self.settings.bma_polynomial_probe_limit = samples;
        self
    }
}

/// The settings of a [`Reconstructor`], documented at its setters, and of one
/// call (`polynomial`).
#[derive(Clone, Debug)]
struct Settings {
    /// The output of the call is a polynomial: `Automatic` then interpolates
    /// with `PolynomialBma` where it can (see `Settings::for_output`).
    polynomial: bool,
    method: ReconstructionMethod,
    seed: u64,
    verification_points: usize,
    initial_degree_bound: u16,
    max_degree: Option<u16>,
    bma_degree_bounds: Option<Vec<u16>>,
    max_probes: Option<usize>,
    max_attempts: Option<usize>,
    max_primes: Option<usize>,
    resource_limits: ResourceLimits,
    degree_race: bool,
    reuse_coefficients: bool,
    reuse_rational_factors: bool,
    reuse_row_support: bool,
    bma_polynomial_probe_limit: usize,
    /// The guesses of [`Reconstructor::denominator_hint`], in the order given.
    /// The entry points of the output types take them out of the settings of
    /// a call (see `hints.rs`), so the reconstruction kernel never sees them.
    denominator_hints: Vec<hints::RawHint>,
    /// The call has denominator hints (set by `Settings::for_output`). The
    /// function times the hints may be a polynomial: a rational `Automatic`
    /// then probes for one (see `Context::hinted_polynomial_probe`), and over
    /// Q it takes smooth image primes first.
    hinted: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            polynomial: false,
            method: ReconstructionMethod::Automatic,
            seed: DEFAULT_SEED,
            verification_points: 3,
            initial_degree_bound: 128,
            max_degree: None,
            bma_degree_bounds: None,
            max_probes: None,
            max_attempts: None,
            max_primes: None,
            resource_limits: ResourceLimits::default(),
            degree_race: false,
            reuse_coefficients: true,
            reuse_rational_factors: true,
            reuse_row_support: true,
            bma_polynomial_probe_limit: 32,
            denominator_hints: Vec::new(),
            hinted: false,
        }
    }
}

/// The strategy used to reconstruct each finite-field image.
///
/// Every method returns the same function; they differ in the number of oracle
/// calls and in the arithmetic cost. Each method only assumes a degree bound,
/// never the monomial support, and widens it when it is too small.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ReconstructionMethod {
    /// For a rational function, choose a method in every attempt from a few
    /// univariate slices (the function along one variable, with the others
    /// fixed at random values): balanced Zippel, its separated variant when the
    /// slices suggest a separated denominator, or pruned Cuyt–Lee when its
    /// estimated number of probes is lower, possibly after removing factors in a
    /// single variable that the slices share. The probes spent on the choice
    /// count towards the limits. The recommended default.
    ///
    /// For a polynomial output ([`MultivariatePolynomial`]), every attempt
    /// where [`PolynomialBma`](Self::PolynomialBma) can run, that is, where `p`
    /// is listed in [`SMOOTH_PRIMES`](crate::domains::finite_field::SMOOTH_PRIMES)
    /// and the Kronecker box of the current degree bound in every variable fits
    /// below `p - 1`, alternates its BMA sequence with
    /// [`BalancedZippel`](Self::BalancedZippel). They take turns with the same
    /// probe budget, which starts at `2 (degree bound + 1) +
    /// verification_points` and doubles every turn, and the first to finish
    /// wins. Sparse polynomials thus cost at most about twice the probes of
    /// `PolynomialBma`, and a function that is not a polynomial is
    /// reconstructed by `BalancedZippel` at about three times its cost, after
    /// which its non-constant denominator fails with
    /// [`NotAPolynomial`](ReconstructionError::NotAPolynomial). Other attempts
    /// use `BalancedZippel`, so the degree bound grows as for the rational
    /// methods, not only as far as the box fits. Over Q, the prime images are
    /// smooth primes below 2^63 when the box of the starting degree bound fits
    /// the largest of them. With
    /// [`bma_degree_bounds`](Reconstructor::bma_degree_bounds), this is
    /// `PolynomialBma` with that box where it fits, and `BalancedZippel`
    /// otherwise.
    ///
    /// For a rational output with
    /// [denominator hints](Reconstructor::denominator_hint), the function
    /// times the hints is a polynomial when the hints contain the whole
    /// denominator. So the first attempt in each prime field first samples it
    /// along one geometric sequence of at most 32 points, where `p` is listed
    /// in `SMOOTH_PRIMES` and the Kronecker box fits, and takes a polynomial
    /// with up to about 14 terms that it finds there. Otherwise the attempt
    /// selects a rational method as above, and the probe has cost at most
    /// `32 + verification_points` oracle calls, counted in
    /// [`selection_probes`](ReconstructionStats::selection_probes). Over Q,
    /// such a call takes the smooth primes below 2^63 first.
    #[default]
    Automatic,
    /// Sparse polynomial interpolation (Ben-Or–Tiwari with the Berlekamp–Massey
    /// algorithm, BMA), as in the Hu–Monagan sparse GCD. The number of probes
    /// grows with the number of terms rather than with the degree. For
    /// polynomial outputs ([`MultivariatePolynomial`]), and for rational
    /// outputs with [denominator hints](Reconstructor::denominator_hint) that
    /// contain the whole denominator, so that the function times the hints is
    /// a polynomial; a rational output without hints fails with
    /// [`ReconstructionError::InvalidSettings`]. The field must be listed in
    /// [`SMOOTH_PRIMES`](crate::domains::finite_field::SMOOTH_PRIMES), and the
    /// degree bound only grows as far as the Kronecker box fits below `p - 1`.
    /// For an oracle that is not a polynomial (with hints: hints that miss a
    /// factor of the denominator), each attempt samples up to twice the number
    /// of exponents in the Kronecker box, which in several variables takes very
    /// long, and the call ends with
    /// [`DegreeLimit`](ReconstructionError::DegreeLimit) (over Q with
    /// [`PrimeLimit`](ReconstructionError::PrimeLimit)); set `max_probes` or a
    /// time budget when the oracle may not be a polynomial, or use `Automatic`.
    PolynomialBma,
    /// Rational interpolation after the Hu–Monagan sparse GCD. At points where
    /// the other variables follow a geometric progression, the function along
    /// the last variable is reconstructed with Thiele interpolation; the
    /// coefficients of these univariate rows are then interpolated in the other
    /// variables with the sparse BMA interpolation of
    /// [`PolynomialBma`](Self::PolynomialBma). Suited to sparse functions of high
    /// degree in the other variables. The field must be listed in
    /// [`SMOOTH_PRIMES`](crate::domains::finite_field::SMOOTH_PRIMES).
    HuMonagan,
    /// Cuyt–Lee reconstruction as in FireFly (arXiv:1904.00009, Sect. 2.2):
    /// homogenize along random lines, find the degrees with Thiele
    /// interpolation, and reconstruct each homogeneous part with polynomial
    /// Zippel interpolation. Suited to functions of low total degree.
    CuytLee,
    /// [`CuytLee`](Self::CuytLee) that removes monomial factors seen in the
    /// slices first, and finishes the homogeneous parts with the fewest unknown
    /// terms first so that later line fits have fewer unknowns.
    CuytLeePruned,
    /// Balanced Zippel interpolation (Smirnov–Zeng, arXiv:2409.19099,
    /// Sect. 2.5): reconstruct one variable at a time from univariate rows,
    /// reusing the degrees and exponents learned from the first row. Suited to
    /// functions of high individual degree.
    BalancedZippel,
    /// [`BalancedZippel`](Self::BalancedZippel) that first assumes the
    /// denominator factors into a part in the last variable and a part in the
    /// others. When that assumption fails verification, the same attempt
    /// continues with ordinary balanced Zippel.
    BalancedZippelSeparated,
}

impl ReconstructionMethod {
    fn uses_bma(self) -> bool {
        matches!(self, Self::PolynomialBma | Self::HuMonagan)
    }
}

/// The work done by a call of [`Reconstructor::reconstruct`], over a prime
/// field or summed over all primes over Q.
///
/// `selected_methods`, `probes`, `poles`, `attempts` and `primes` are meant for
/// users. The other counters describe internal strategies and may change
/// between versions. The counters of the lifting to Q are zero over a prime
/// field.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ReconstructionStats {
    /// The method of each reconstructed prime image, in order; for
    /// `Automatic`, the one selected. Over a prime field there is at most one.
    /// Over Q, images reconstructed from a learned support select no method and
    /// are omitted.
    pub selected_methods: Vec<ReconstructionMethod>,
    /// Distinct oracle calls, including poles, failed attempts and
    /// verification; over Q, the total over all primes.
    pub probes: usize,
    /// Oracle calls that returned no value, or whose value was discarded
    /// because a denominator hint vanishes at the point.
    pub poles: usize,
    /// Attempts started, each with independent random anchors; over Q, summed
    /// over the prime images.
    pub attempts: usize,
    /// Primes used: one over a prime field; over Q, including verification
    /// primes and failed images. Zero when the settings or the field were
    /// rejected before the oracle was called.
    pub primes: usize,
    /// Oracle calls spent selecting a method, including rejected forecasts.
    pub selection_probes: usize,
    /// Rows interpolated on the exponents of an earlier row, including rows of
    /// failed attempts.
    pub sparse_rows: usize,
    /// Rejected sparse rows, interpolated again at the learned degrees.
    pub sparse_row_fallbacks: usize,
    /// Repeated points answered from the cache instead of the oracle.
    pub cache_hits: usize,
    /// Univariate interpolations with degree discovery (Thiele).
    pub univariate_interpolations: usize,
    /// Univariate rows interpolated at degrees learned from an earlier row.
    pub degree_interpolations: usize,
    /// Rejected separation hypotheses, continued with ordinary balanced Zippel.
    pub separation_fallbacks: usize,
    /// Dense linear systems solved.
    pub linear_solves: usize,
    /// Polynomial sequences decoded by sparse BMA interpolation, including the
    /// polynomial probes of `HuMonagan`.
    pub bma_sequences: usize,
    /// Over Q, prime images reconstructed successfully.
    pub successful_images: usize,
    /// Over Q, restarts of the coefficient lifting because the support of an
    /// image changed, e.g. at an unlucky prime.
    pub support_resets: usize,
    /// Over Q, images reconstructed from the learned support and the stable
    /// rational coefficients.
    pub support_reuses: usize,
    /// Over Q, rejected support reuses, followed by ordinary reconstruction of
    /// the image.
    pub support_fallbacks: usize,
    /// Over Q, confirmed univariate factors removed from the oracle to shrink
    /// the lifted coefficients.
    pub factor_reductions: usize,
    /// Over Q, univariate factor hypotheses submitted for confirmation at
    /// another prime.
    pub factor_hypotheses: usize,
}

/// The reasons a reconstruction fails. `E` is the error type of a fallible
/// oracle (see [`OracleOutput`]); it is [`Infallible`] for an oracle that
/// returns an `Option`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReconstructionError<E = Infallible> {
    /// The oracle returned `Err`; it was not called again.
    Oracle(E),
    /// A RAM or elapsed-time budget was exceeded.
    ResourceLimit(ResourceLimitError),
    /// The variables, field or settings are unusable; the message says why.
    /// Detected before the oracle is called.
    InvalidSettings(String),
    /// An explicitly chosen BMA method cannot run in this field: it must be
    /// listed in [`SMOOTH_PRIMES`](crate::domains::finite_field::SMOOTH_PRIMES)
    /// and `p - 1` must exceed the Kronecker box of the degree bounds. Over Q:
    /// no listed prime below 2^63 holds the box. The message says which.
    UnsupportedField(String),
    /// Another oracle call would exceed
    /// [`max_probes`](Reconstructor::max_probes).
    ProbeLimit,
    /// Another attempt would exceed
    /// [`max_attempts`](Reconstructor::max_attempts). Over Q, a prime image
    /// that fails this way is skipped; four consecutive skipped images fail
    /// with [`PrimeLimit`](Self::PrimeLimit).
    AttemptLimit,
    /// Over Q: another prime would exceed
    /// [`max_primes`](Reconstructor::max_primes), the prime source is
    /// exhausted, four consecutive prime images failed, or four consecutive
    /// verification primes gave too few values to accept or reject a candidate.
    PrimeLimit,
    /// No candidate verified up to the largest allowed degree bound (see
    /// [`Reconstructor::max_degree`]): the function's degree exceeds the
    /// bound, or the oracle is not a consistent rational function on this field
    /// (for [`PolynomialBma`](ReconstructionMethod::PolynomialBma), not a
    /// polynomial). Over Q, a prime image that fails this way is skipped; four
    /// consecutive skipped images fail with [`PrimeLimit`](Self::PrimeLimit).
    /// Also returned when the result has an exponent that the exponent type of
    /// the output cannot hold.
    DegreeLimit,
    /// A whole round of attempts produced no oracle value (every point was
    /// `None`). Over Q, a prime image that fails this way is skipped; four
    /// consecutive skipped images fail with [`PrimeLimit`](Self::PrimeLimit).
    NoValues,
    /// The reconstructed function is not a polynomial: a rational method found
    /// a non-constant denominator for a polynomial output. Over Q this is
    /// reported at the first prime image with such a denominator.
    NotAPolynomial,
}

// The oracle and resource errors are reported by `source`, not repeated here.
impl<E> fmt::Display for ReconstructionError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Oracle(_) => f.write_str("the reconstruction oracle failed"),
            Self::ResourceLimit(_) => f.write_str("reconstruction stopped at a resource limit"),
            Self::InvalidSettings(message) => {
                write!(f, "invalid reconstruction settings: {message}")
            }
            Self::UnsupportedField(message) => {
                write!(f, "unsupported field for BMA reconstruction: {message}")
            }
            Self::ProbeLimit => f.write_str("reconstruction reached its probe limit"),
            Self::AttemptLimit => f.write_str("reconstruction reached its attempt limit"),
            Self::PrimeLimit => f.write_str(
                "reconstruction over Q ran out of primes: the prime limit was reached, \
                 no prime is left, four consecutive prime images failed, or four \
                 consecutive verification primes could not check the candidate",
            ),
            Self::DegreeLimit => f.write_str(
                "no candidate verified up to the largest allowed degree bound; \
                 the degree is too high or the oracle is not a rational function",
            ),
            Self::NoValues => {
                f.write_str("the oracle returned no value during a whole round of attempts")
            }
            Self::NotAPolynomial => f.write_str("the reconstructed function is not a polynomial"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for ReconstructionError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Oracle(error) => Some(error),
            Self::ResourceLimit(error) => Some(error),
            _ => None,
        }
    }
}

impl<E> From<ResourceLimitError> for ReconstructionError<E> {
    fn from(error: ResourceLimitError) -> Self {
        Self::ResourceLimit(error)
    }
}

// Internal types shared by the submodules.

type Element = FiniteFieldElement<u64>;
type Polynomial = MultivariatePolynomial<Zp64, u16>;
type Fraction = RationalPolynomial<Zp64, u16>;
/// The caller's oracle, with its error replaced by [`Error::Oracle`].
type BlackBox<'a> = dyn FnMut(&Zp64, &[Element]) -> Result<Option<Element>> + 'a;

/// The default seed of the random samples (ASCII "reconstr").
const DEFAULT_SEED: u64 = 0x7265636f6e737472;

/// An internal failure. [`Error::Unlucky`] ends an attempt and
/// [`Error::TrialLimit`] a turn of balanced Zippel in
/// `Context::automatic_polynomial`; neither is returned to the caller.
/// [`Error::Oracle`] marks an oracle error whose value the public wrapper
/// keeps.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Error {
    Unlucky,
    TrialLimit,
    Oracle,
    ResourceLimit(ResourceLimitError),
    InvalidSettings(String),
    UnsupportedField(String),
    ProbeLimit,
    AttemptLimit,
    PrimeLimit,
    DegreeLimit,
    NoValues,
    NotAPolynomial,
}

impl Error {
    /// Whether another attempt with fresh random anchors may succeed.
    fn is_retryable(&self) -> bool {
        matches!(self, Self::Unlucky)
    }

    fn into_public<E>(self, oracle_error: &mut Option<E>) -> ReconstructionError<E> {
        match self {
            Self::Unlucky => unreachable!("unlucky attempts are always retried"),
            Self::TrialLimit => {
                unreachable!("a turn that reaches its budget is followed by another")
            }
            Self::Oracle => ReconstructionError::Oracle(
                oracle_error
                    .take()
                    .expect("the oracle error is stored before it is reported"),
            ),
            Self::ResourceLimit(error) => ReconstructionError::ResourceLimit(error),
            Self::InvalidSettings(message) => ReconstructionError::InvalidSettings(message),
            Self::UnsupportedField(message) => ReconstructionError::UnsupportedField(message),
            Self::ProbeLimit => ReconstructionError::ProbeLimit,
            Self::AttemptLimit => ReconstructionError::AttemptLimit,
            Self::PrimeLimit => ReconstructionError::PrimeLimit,
            Self::DegreeLimit => ReconstructionError::DegreeLimit,
            Self::NoValues => ReconstructionError::NoValues,
            Self::NotAPolynomial => ReconstructionError::NotAPolynomial,
        }
    }
}

impl From<ResourceLimitError> for Error {
    fn from(error: ResourceLimitError) -> Self {
        Self::ResourceLimit(error)
    }
}

type Result<T> = std::result::Result<T, Error>;
