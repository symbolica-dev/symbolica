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
//! example [`RationalPolynomial::reconstruct`]. A [`Reconstructor`] of one of
//! these types holds the ring, the variables and the settings, such as the
//! method and limits on the work, and reports the work of its last call in
//! [`Reconstructor::stats`] (see
//! [Settings and statistics](#settings-and-statistics)). Over `Z_p` the
//! function is reconstructed in that field. Over Q it is reconstructed modulo
//! several primes, the images are combined by Chinese remaindering, and each
//! coefficient is recovered by rational number reconstruction \[6\].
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
//! `Result<Option<FiniteFieldElement<u64>>, E>` for an oracle that can fail;
//! an [`OracleValue`] in place of the `Option` can also reject the whole prime
//! (see [`OracleOutput`]). A fallible oracle that never returns an `Ok` value
//! must name its value type, as in `Err::<Option<_>, _>(error)`, since the
//! `Result` can hold either value form.
//!
//! - It returns `None` (or `Ok(None)`) where `f` has no value, at a pole or
//!   where the value cannot be computed (for example a singular matrix). Such
//!   points are skipped, so they must be the exception.
//! - It must be deterministic: a point must always give the same value, which
//!   depends only on the prime and the point. With the default single
//!   [core](Reconstructor::cores) the oracle is called sequentially, one point
//!   at a time; with more, clones of it are called on several threads at once
//!   (see [Batches and threads](#batches-and-threads)). Over `Z_p` it is only
//!   called with that field, and each distinct point is requested at most
//!   once.
//! - Over Q it is called with several prime fields and must return `f mod p`
//!   for the same `f` every time. The images use primes above 2^61, or smooth
//!   primes for the BMA methods; the checks of every method use primes above
//!   2^62. At a prime that divides the denominator of a coefficient of `f`,
//!   `f mod p` does not exist: return `None` at every point, and that prime is
//!   skipped. An oracle that knows this at once can answer
//!   [`OracleValue::UnusablePrime`] instead, which skips the prime after one
//!   call; over `Z_p` it ends the call with
//!   [`ReconstructionError::UnusablePrime`].
//! - Most coordinates are nonzero: powers of random field elements, or
//!   geometric sequences for the BMA methods. The Cuyt–Lee methods (and
//!   [`Automatic`](ReconstructionMethod::Automatic), which can select one) also
//!   evaluate at the origin and at points with zero coordinates; an oracle that
//!   is undefined there must return `None`.
//! - An `Err(e)` ends the call with
//!   [`ReconstructionError::Oracle(e)`](ReconstructionError::Oracle), and on
//!   one core the oracle is not called again. With an `Option` oracle the
//!   error type is [`Infallible`]. A [batched](#batches-and-threads) oracle,
//!   or one on several [cores](Reconstructor::cores), can also evaluate
//!   points ahead of the reconstruction; there an `Err` ends the call once
//!   the reconstruction needs the value at that point, so the call fails
//!   exactly where the per-point oracle would, and an `Err` at a point that
//!   it never needs is ignored.
//!
//! The oracle is `Clone + Send`, so that it can run on other threads: a
//! closure that borrows its data (the polynomials it evaluates, a matrix) is
//! both when the data is `Sync`, and one that owns its data when the data is
//! `Clone + Send`. The error type of a fallible oracle must be `Send` as well.
//! Count calls or log points through a shared reference to an
//! atomic integer or a [`Mutex`], not through a `&mut`
//! borrow, an `Rc` or a `RefCell`; [`Reconstructor::stats`] counts the calls
//! already. An oracle that is not `Clone` can be shared behind a mutex. See
//! [Batches and threads](#batches-and-threads).
//!
//! Several functions that one computation produces together, such as the
//! solutions of one linear system or the coefficients of one reduction, are
//! reconstructed by [`Reconstructor::reconstruct_multiple`]. Its oracle
//! returns the values of all functions at a point as a vector, with `None` for
//! a function that has no value there (see [`OracleValues`]); the length of
//! the first vector is the number of functions. Each oracle call serves every
//! function that needs the point, and each function gets its own result. The
//! rules above apply to it as well; the values of one prime are kept for the
//! other functions until the reconstruction moves on to the next prime, which
//! takes memory (see `reconstruct_multiple`).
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
//! The degrees are found adaptively. Each attempt assumes a degree bound,
//! initially
//! [`initial_degree_bound`](Reconstructor::initial_degree_bound) (default 128).
//! An attempt after a failed one starts from fresh random points, and after a
//! round of four failed attempts the bound is doubled. A univariate slice
//! whose degree exceeds the bound doubles it at once: the attempt is repeated
//! with the larger bound at the same anchors, where it finds its earlier oracle
//! values in the cache. A call over `Z_p` ends with the result or with an
//! error:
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
//! with [`PrimeLimit`](ReconstructionError::PrimeLimit), and so it does after
//! [`MAX_CONSECUTIVE_UNUSABLE_PRIMES`] consecutive primes that the oracle
//! declared unusable. An oracle whose images
//! at different primes are not reductions of one function over Q never yields a
//! stable candidate; only [`max_primes`](Reconstructor::max_primes),
//! `max_probes` or the resource limits stop it.
//!
//! # Choosing a method
//!
//! | Method | Prime | Use when |
//! |---|---|---|
//! | [`Automatic`](ReconstructionMethod::Automatic) (default) | any | You know nothing about `f`. For a rational function, each attempt probes a few univariate slices and selects `BalancedZippel`, `BalancedZippelSeparated` or `CuytLeePruned`; with [`reconstruct_multiple`](Reconstructor::reconstruct_multiple), rational functions currently use `BalancedZippel`, so that they share their points. For a polynomial, it alternates `PolynomialBma` with `BalancedZippel` where the field and degree bound allow it, and uses `BalancedZippel` otherwise. |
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
//! A [`Reconstructor`] reconstructs one output type, in the variables and over
//! the ring it was created with, from any number of oracles. Its output type is
//! usually inferred from a type annotation that names only the kind of output
//! and the exponent type, since the ring argument determines the coefficients:
//!
//! - `let f: RationalPolynomial<_, u16> = Reconstructor::new(&Z, vars).seed(7).reconstruct(oracle)?;`
//! - `let mut reconstructor = RationalPolynomial::<_, u16>::reconstructor(&Z, vars);`
//!   with the associated function `reconstructor` of the output type, see
//!   [`RationalPolynomial::reconstructor`].
//!
//! It starts with the default settings, which suit most inputs; each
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
//! the denominator (see below). [`cores`](Reconstructor::cores) and
//! [`lookahead`](Reconstructor::lookahead) set how the oracle is evaluated
//! (see [Batches and threads](#batches-and-threads)); they never change the
//! result of a call that returns.
//!
//! After each call, [`Reconstructor::stats`] reports the work done, also when
//! the call failed, as [`ReconstructionStats`]; `probes` counts the oracle
//! calls and `used_primes` lists the primes at which the oracle was called.
//! [`Reconstructor::output_stats`] reports the work of each function, which
//! differs from the whole call only for
//! [`reconstruct_multiple`](Reconstructor::reconstruct_multiple) and when
//! points are evaluated ahead, by a [`batched`] oracle or on several cores.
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
//! to rational outputs only. With
//! [`reconstruct_multiple`](Reconstructor::reconstruct_multiple), the hints of
//! `denominator_hint` apply to every function, and
//! [`Reconstructor::output_denominator_hint`] adds hints for one function.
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
//! use symbolica::prelude::*;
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
//! let mut hinted =
//!     RationalPolynomial::<_, u16>::reconstructor(&field, vars.clone()).denominator_hint(hint, 6);
//! let r = hinted.reconstruct(oracle)?;
//!
//! let mut plain = RationalPolynomial::<_, u16>::reconstructor(&field, vars);
//! let expected = plain.reconstruct(oracle)?;
//! assert_eq!(r, expected);
//! assert!(hinted.stats().probes < plain.stats().probes);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Batches and threads
//!
//! The oracle is `Clone + Send` so that the reconstruction can evaluate it
//! away from the calling thread, each thread with a clone of its own. This
//! asks three things of it:
//!
//! - The value at a point depends only on the prime and the point, never on
//!   the points that the oracle, or its clone, has seen before: a clone sees
//!   only some of the points.
//! - State shared by the calls, such as a counter or a log of the points,
//!   goes through a shared reference to an atomic integer or a
//!   [`Mutex`].
//! - Scratch space comes with the clone: a closure that owns an
//!   [`ExpressionEvaluator`](crate::evaluate::ExpressionEvaluator) and its
//!   buffers, or data reduced modulo the current prime, works as it is, with
//!   one copy per thread.
//!
//! An oracle that cannot be cloned, or that needs `&mut` access to data of
//! the caller, can be shared as an `Arc<Mutex<_>>` that each call locks, as
//! in `move |field, point| oracle.lock().unwrap()(field, point)`. It then
//! works on several cores as well, but its calls run one at a time.
//!
//! With [`cores(n)`](Reconstructor::cores) above one, the reconstruction runs
//! on the calling thread and up to `n` worker threads evaluate a per-point
//! oracle, each with a clone that it makes at its first point. The workers
//! evaluate the point that the reconstruction waits for and, with the default
//! [`Lookahead::Certain`], the points that it will certainly ask for next, so
//! that several points are evaluated at once; at most `n` threads compute at
//! a time, the calling thread included. The oracle is called at one prime at
//! a time: it sees a point of the next prime only after every call at the
//! previous one has returned. The workers run inside the
//! [resource budget](Reconstructor::resource_limits) of the call and with the
//! license of the calling thread. Each has a stack of 8 MiB, or the size that
//! the environment variable `RUST_MIN_STACK` sets if that is larger; an
//! oracle that overflows it aborts the process, as on any thread. While it
//! waits for a value, the calling thread spins for up to a millisecond
//! before it sleeps, and so does one idle worker for a shorter time, since
//! waking a thread takes about as long as a fast oracle call.
//!
//! With several functions,
//! [`reconstruct_multiple`](Reconstructor::reconstruct_multiple) on `n` cores
//! also reconstructs up to `n` of them at once, on *lanes*: in each phase at
//! a prime, the calling thread and up to `n - 1` threads that it starts for
//! the phase take the functions one at a time in the order of their index,
//! and request their points from the workers. A lane holds one of the `n`
//! permits while it reconstructs and lends it to the workers while it waits
//! for a value, so at most `n` threads compute at a time, lanes and workers
//! together. A function sees only the values at its own points, which do not
//! depend on which thread evaluated them or when, so it uses the same points
//! and gets the same result as on one thread. When functions fail with an
//! error of the whole call, such as an oracle `Err` at a point that they
//! use, the call reports the error of the function with the lowest index,
//! as on one thread: the lanes of the functions above it stop, while those
//! below it finish their work at that prime.
//!
//! Several cores pay off when an oracle call takes much longer than the work
//! of the reconstruction per point, which ranges from some microseconds to
//! some hundred for the BMA methods, or, for many functions, when their
//! reconstruction takes long next to the oracle: the reconstruction of one
//! function stays on one thread, and with [`Lookahead::None`] only one point
//! per lane is evaluated at a time. For an oracle that computes,
//! [`available_parallelism`](std::thread::available_parallelism) is a good
//! count; more threads than cores help only an oracle that waits, for
//! example for another process.
//!
//! ```
//! use std::{
//!     collections::HashMap,
//!     sync::{
//!         Arc,
//!         atomic::{AtomicUsize, Ordering},
//!     },
//! };
//! use symbolica::{domains::finite_field::ToFiniteField, prelude::*};
//!
//! let vars: Arc<Vec<PolyVariable>> = Arc::new(vec![symbol!("x").into(), symbol!("y").into()]);
//! let f: RationalPolynomial<_, u16> =
//!     parse!("(x^3+2*y)/(5*x*y-7)").to_rational_polynomial(&Q, &Z, Some(vars.clone()));
//! let calls = AtomicUsize::new(0);
//! // The clones count their calls together, and each keeps the numerator and
//! // the denominator modulo the primes that it has seen.
//! let (calls, function, mut images) = (&calls, &f, HashMap::new());
//! let oracle = move |field: &Zp64, point: &[FiniteFieldElement<u64>]| {
//!     calls.fetch_add(1, Ordering::Relaxed);
//!     let (num, den) = images.entry(field.get_prime()).or_insert_with(|| {
//!         let modular = |p: &MultivariatePolynomial<IntegerRing, u16>| {
//!             p.map_coeff(|c| c.to_finite_field(field), field.clone())
//!         };
//!         (modular(&function.numerator), modular(&function.denominator))
//!     });
//!     let d = den.replace_all(point);
//!     (!field.is_zero(&d)).then(|| field.div(&num.replace_all(point), &d))
//! };
//!
//! let mut one = RationalPolynomial::<_, u16>::reconstructor(&Z, vars.clone());
//! assert_eq!(one.reconstruct(oracle.clone())?, f);
//! let mut four = RationalPolynomial::<_, u16>::reconstructor(&Z, vars).cores(4);
//! assert_eq!(four.reconstruct(oracle)?, f);
//! // The function used the same points; the threads may have evaluated a few
//! // more ahead.
//! assert_eq!(four.output_stats(), one.output_stats());
//! assert_eq!(calls.load(Ordering::Relaxed), one.stats().probes + four.stats().probes);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! An oracle that evaluates many points at once, on a GPU, in a process pool
//! or on a cluster, is wrapped with [`batched`]:
//! `reconstructor.reconstruct(batched(|batch| ...))`. It receives a [`Batch`]
//! of points at one prime and returns one value per point, in any of the
//! forms of [`OracleOutput`] (for
//! [`reconstruct_multiple`](Reconstructor::reconstruct_multiple), of
//! [`OracleValues`]). A batch holds the points that the reconstruction waits
//! for and, with the default [`Lookahead::Certain`], the points that it will
//! certainly ask for next, such as the remaining samples of a univariate
//! interpolation or the points of a check. The batch black box is called on
//! the calling thread, one batch at a time, so it need be neither `Clone` nor
//! `Sync`, and may borrow local data mutably. With several functions,
//! [`cores(n)`](Reconstructor::cores) sets the number of lanes alone: up to
//! `n` functions are reconstructed at once, as above, and the calling thread
//! forms a batch only once every lane waits for a value, from the points
//! that all of them wait for and announced. So a batch holds more points and
//! the black box is called fewer times; the sequence of batches depends on
//! `n`, but never on the timing of the lanes. It must be `Send`, since every
//! oracle is: it can own its state, borrow it with `&mut`, or share it
//! through atomics or a [`Mutex`], but not through an `Rc` or a shared
//! reference to a `Cell` or `RefCell`.
//!
//! The result of a call that returns, the points that each function uses
//! and [`output_stats`](Reconstructor::output_stats) are those of the
//! per-point oracle on one thread with the same settings.
//! [`stats`](Reconstructor::stats) also counts the points evaluated ahead
//! that no function used ([`unused_probes`](ReconstructionStats::unused_probes),
//! included in `probes`) and the [`batches`](ReconstructionStats::batches).
//! The points of one prime are all evaluated before the next prime starts.
//! With [`Lookahead::None`] on one lane every batch is the one point of a
//! per-point call, in the same order, and several cores evaluate one point
//! at a time; on several lanes a batch holds the point that each lane waits
//! for. The points that several cores evaluate, and so `probes`, are those
//! of a batched oracle with the same lookahead, whatever the number of
//! threads and lanes and their timing, with one exception: when the call
//! ends with an error of the whole call, such as an oracle `Err` at a point
//! that a function used or a resource limit, or at an empty first value
//! vector of [`reconstruct_multiple`](Reconstructor::reconstruct_multiple),
//! the calls that had started on other threads complete and count, so
//! `probes` and `unused_probes` can vary between runs.
//!
//! A batched oracle or several cores take an [`OracleValue::UnusablePrime`]
//! answer as the answer at its point only: a function that asks for another
//! point of that prime gets its own oracle call. Once one function of a
//! phase over Q met the answer, every function that used a value at that
//! prime in the phase skips it as well. For an oracle that declares the
//! whole prime unusable, as it must, this changes no result and no
//! [`output_stats`](Reconstructor::output_stats), but the points announced at
//! that prime are still evaluated, and `probes` counts them. For one that
//! declares only some points of a prime unusable, it keeps the outcome
//! independent of the number of lanes and of their timing, though it can
//! then differ from that of a per-point oracle on one thread.
//!
//! Points evaluated ahead also change what a failing oracle sees. An `Err` at
//! a point ends the call only when a function needs that value, and is
//! ignored at a point that no function uses; until then, the oracle goes on
//! being called at other points. A panic of the oracle, on the other hand, is
//! raised on the calling thread wherever it happens, also at a point that a
//! per-point oracle on one thread would never have reached.
//!
//! ```
//! use std::sync::Arc;
//! use symbolica::{poly::reconstruction::batched, prelude::*};
//!
//! let vars: Arc<Vec<PolyVariable>> = Arc::new(vec![symbol!("x").into(), symbol!("y").into()]);
//! // f = (x^2 + y) / (x - 3 y + 1), one value per point of each batch.
//! let mut sizes = Vec::new();
//! let mut reconstructor = RationalPolynomial::<_, u16>::reconstructor(&Z, vars.clone());
//! let r = reconstructor.reconstruct(batched(|batch| {
//!     sizes.push(batch.len());
//!     let field = batch.field();
//!     batch
//!         .points()
//!         .map(|p| {
//!             let num = field.add(&field.mul(&p[0], &p[0]), &p[1]);
//!             let den = field.add(&field.sub(&p[0], &field.mul(&field.to_element(3), &p[1])), &field.one());
//!             (!field.is_zero(&den)).then(|| field.div(&num, &den))
//!         })
//!         .collect()
//! }))?;
//! let expected: RationalPolynomial<_, u16> =
//!     parse!("(x^2+y)/(x-3*y+1)").to_rational_polynomial(&Q, &Z, Some(vars));
//! assert_eq!(r, expected);
//! assert_eq!(reconstructor.stats().batches, sizes.len());
//! assert!(sizes.len() < reconstructor.stats().probes);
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
//! let mut reconstructor = Reconstructor::new(&Z, vars.clone())
//!     .method(ReconstructionMethod::BalancedZippel)
//!     .resource_limits(ResourceLimits {
//!         max_elapsed: Some(Duration::from_secs(60)),
//!         ..Default::default()
//!     });
//! // f = (x^3 + 12345678901234567890 y) / (x + y + 1). The ring `Z` makes `_`
//! // the integers: a rational function over Q.
//! let r: RationalPolynomial<_, u16> = reconstructor.reconstruct(|field, p| {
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
//! An oracle that can fail, here because the computation was cancelled after
//! five calls. The error ends the call. The oracle counts its calls with an
//! atomic integer, which its clones share:
//!
//! ```
//! use std::sync::{
//!     Arc,
//!     atomic::{AtomicUsize, Ordering},
//! };
//! use symbolica::{poly::reconstruction::ReconstructionError, prelude::*};
//!
//! #[derive(Debug, PartialEq)]
//! struct Cancelled;
//!
//! let vars: Arc<Vec<PolyVariable>> = Arc::new(vec![symbol!("x").into()]);
//! let calls = AtomicUsize::new(0);
//! let result = RationalPolynomial::<IntegerRing, u16>::reconstruct(&Z, vars, |field, p| {
//!     if calls.fetch_add(1, Ordering::Relaxed) >= 5 {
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
//! - `output.rs`: the output types, their `reconstructor` and `reconstruct`
//!   functions, the work specific to their coefficient rings and the
//!   conversion of results to them;
//! - `session.rs`: the oracle as the outputs of one call see it: the store of
//!   the value vectors of several outputs, the number of outputs and the log
//!   of oracle calls and primes;
//! - `store.rs`: the store of the points that the outputs request and
//!   announce ahead, and the batched oracle, which evaluates the announced
//!   points together with the ones that its lanes wait for;
//! - `parallel.rs`: the pool of worker threads that evaluates the points of
//!   that store with a per-point oracle when `cores` is above one, and the
//!   threads of its lanes;
//! - `driver.rs`: validation, the loop over the outputs of a phase, in turn
//!   or on lanes, the round of a call over a prime field, the attempt loop,
//!   degree-bound widening and termination;
//! - `context.rs`: sampling, the probe cache, oracle transforms, restoring the
//!   variable order, verification, and the points that a reconstruction
//!   announces before it asks for them;
//! - `keys.rs`: the keyed, portable streams of sample points: each point is a
//!   hash of the seed, the prime, its role and the epoch;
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
//! - `over_q.rs`: lifting to Q in rounds of an image prime and a verification
//!   prime, shared by all outputs; `over_q/lifting.rs` holds the state of one
//!   output between primes,
//!   its Chinese remaindering and rational reconstruction \[6\];
//!   `over_q/support_reuse.rs` reconstructs later images from the learned
//!   support, and `over_q/content_factors.rs` removes small univariate
//!   factors.
//!
//! [`SMOOTH_PRIMES`]: crate::domains::finite_field::SMOOTH_PRIMES

use crate::{
    domains::{
        Ring,
        factorized_rational_polynomial::FactorizedRationalPolynomial,
        finite_field::{FiniteFieldCore, FiniteFieldElement, Zp64},
        integer::IntegerRing,
        rational_polynomial::RationalPolynomial,
    },
    license::LicenseManager,
    poly::{PolyVariable, PositiveExponent, polynomial::MultivariatePolynomial},
    utils::resources::{self, ResourceLimitError, ResourceLimits},
};
use std::{
    collections::BTreeMap,
    convert::Infallible,
    fmt,
    sync::{Arc, Mutex, PoisonError},
};

mod automatic;
mod balanced;
mod bma;
mod context;
mod cuyt_lee;
mod driver;
mod hints;
mod keys;
mod output;
mod over_q;
mod parallel;
mod session;
mod store;
mod univariate;

mod sealed {
    use super::{
        Element, FactorizedRationalPolynomial, MultivariatePolynomial, OracleOutput, OracleValue,
        OracleValues, PositiveExponent, RationalPolynomial, Ring, ValueVector,
        session::{Outcome, Session},
    };

    /// The supertrait that keeps [`ReconstructionOutput`](super::ReconstructionOutput),
    /// [`OracleOutput`] and [`OracleValues`] from being implemented outside
    /// this crate.
    pub trait Sealed {}

    /// An argument of the hidden methods of the sealed traits. Code outside
    /// this crate cannot name it, so it cannot call them.
    #[derive(Clone, Copy, Debug)]
    pub struct Token;

    /// The value of a black box of one function at one point: every form of
    /// [`OracleOutput`] except [`Batched`](super::Batched), which is a whole
    /// black box. A batch black box returns these, so batches do not nest.
    #[diagnostic::on_unimplemented(
        message = "a batched black box of `reconstruct` returns one value per point, such as `Option<FiniteFieldElement<u64>>`, not `{Self}`",
        note = "value vectors of several functions are for `reconstruct_multiple`"
    )]
    pub trait PointOutput: OracleOutput {
        /// The value, or the error of the black box.
        fn into_result(self) -> Result<OracleValue<Element>, Self::Error>;
    }

    /// The values of a black box of several functions at one point: every
    /// form of [`OracleValues`] except [`Batched`](super::Batched).
    #[diagnostic::on_unimplemented(
        message = "a batched black box of `reconstruct_multiple` returns one value vector per point, such as `Vec<Option<FiniteFieldElement<u64>>>`, not `{Self}`",
        note = "single values of one function are for `reconstruct`"
    )]
    pub trait PointValues: OracleValues {
        /// The values, or the error of the black box.
        fn into_values(self) -> Result<OracleValue<ValueVector>, Self::Error>;
    }

    // `ReconstructionOutput` has one implementation per kind of output,
    // generic in the coefficient ring, rather than one per ring: then the
    // ring argument of `Reconstructor::new` determines the ring of the output,
    // and a type annotation such as `RationalPolynomial<_, u16>` suffices. The
    // work that depends on the ring is behind the two traits below, which are
    // implemented in `output.rs`. They see the oracle only through the
    // session, so one implementation serves `reconstruct` and
    // `reconstruct_multiple`.

    /// The coefficient rings of rational outputs: `Zp64` for a rational
    /// function over a prime field, `IntegerRing` for one over Q.
    #[diagnostic::on_unimplemented(
        message = "a rational function cannot be reconstructed with coefficients in `{Self}`",
        note = "use a prime field `Zp64`, or `IntegerRing` (`Z`) for a rational function over Q"
    )]
    pub trait RationalRing: Ring {
        /// Reconstruct the outputs of `session` as [`RationalPolynomial`]s
        /// over `ring`.
        fn reconstruct_rational<E: PositiveExponent>(
            ring: &Self,
            session: Session<'_>,
            _: Token,
        ) -> Outcome<RationalPolynomial<Self, E>>;

        /// Reconstruct the outputs of `session` as
        /// [`FactorizedRationalPolynomial`]s over `ring`.
        fn reconstruct_factorized<E: PositiveExponent>(
            ring: &Self,
            session: Session<'_>,
            _: Token,
        ) -> Outcome<FactorizedRationalPolynomial<Self, E>>;
    }

    /// The coefficient rings of polynomial outputs: `Zp64` for a polynomial
    /// over a prime field, `RationalField` for one over Q.
    #[diagnostic::on_unimplemented(
        message = "a polynomial cannot be reconstructed with coefficients in `{Self}`",
        note = "use a prime field `Zp64`, or `RationalField` (`Q`) for a polynomial over Q"
    )]
    pub trait PolynomialRing: Ring {
        /// Reconstruct the outputs of `session` as [`MultivariatePolynomial`]s
        /// over `ring`.
        fn reconstruct_polynomial<E: PositiveExponent>(
            ring: &Self,
            session: Session<'_>,
            _: Token,
        ) -> Outcome<MultivariatePolynomial<Self, E>>;
    }
}

/// A type that a reconstruction can produce, with the ring that selects its
/// coefficients.
///
/// The output type `T` of a [`Reconstructor<T>`](Reconstructor) and of the
/// associated functions `reconstructor` and `reconstruct` of the implementing
/// types. It is implemented, for every [`PositiveExponent`] `E`, for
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
/// In each case `Ring` is the coefficient ring of the type, so the ring
/// argument of [`Reconstructor::new`] determines it, and a type annotation
/// such as `RationalPolynomial<_, u16>` determines the rest.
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

    /// Reconstruct the outputs of `session` as values of this type over
    /// `ring`: the implementation of [`Reconstructor::reconstruct`] and
    /// [`Reconstructor::reconstruct_multiple`].
    #[doc(hidden)]
    fn reconstruct_session(
        ring: &Self::Ring,
        session: session::Session<'_>,
        _: sealed::Token,
    ) -> session::Outcome<Self>;
}

/// A value that the oracle of [`Reconstructor::reconstruct`] can return.
///
/// Implemented for
///
/// - `Option<FiniteFieldElement<u64>>`: the value, or `None` where the function
///   has no value. The error type is [`Infallible`], so the reconstruction
///   returns a [`ReconstructionError`] with its default parameter;
/// - [`OracleValue<FiniteFieldElement<u64>>`](OracleValue): as the `Option`,
///   with [`OracleValue::UnusablePrime`] in addition to skip the current prime
///   over Q;
/// - `Result<V, E>` for either of these `V`: as `V`, or `Err(e)` to abort. The
///   reconstruction then fails with
///   [`ReconstructionError::Oracle(e)`](ReconstructionError::Oracle) once it
///   needs the value at that point (see
///   [Batches and threads](crate::poly::reconstruction#batches-and-threads)
///   for points evaluated ahead);
/// - [`Batched<B>`](Batched), the value of the closure that [`batched`]
///   makes from a black box `B` that evaluates whole batches of points. It
///   returns one of the forms above per point, and the reconstruction calls
///   it with a [`Batch`] of points instead of one point at a time.
///
/// The form decides how the oracle is evaluated: one point at a time for a
/// value, in batches for `Batched`.
///
/// A closure that never returns an `Ok` value leaves `V` open between the two
/// `Result` forms, and the compiler asks for a type annotation. Name the value
/// type in that case, as in `Err::<Option<_>, _>(error)`.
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
pub trait OracleOutput: sealed::Sealed + Sized {
    /// The error type of a fallible oracle, [`Infallible`] otherwise.
    type Error;

    /// Reconstruct a `T` with `reconstructor` from `black_box`, which returns
    /// values of this type: one point at a time for a value, in batches for
    /// [`Batched`].
    #[doc(hidden)]
    fn reconstruct<T, F>(
        reconstructor: &mut Reconstructor<T>,
        black_box: F,
        _: sealed::Token,
    ) -> std::result::Result<T, ReconstructionError<Self::Error>>
    where
        T: ReconstructionOutput,
        F: FnMut(&Zp64, &[FiniteFieldElement<u64>]) -> Self + Clone + Send,
        Self::Error: Send;
}

/// The values that the oracle of [`Reconstructor::reconstruct_multiple`] can
/// return at one point: one value per function.
///
/// Implemented for
///
/// - `Vec<Option<FiniteFieldElement<u64>>>`: the value of each function, with
///   `None` for a function that has no value at this point (a pole of that
///   function only). The error type is [`Infallible`];
/// - `Option<Vec<Option<FiniteFieldElement<u64>>>>`: as the `Vec`, or `None`
///   where no function has a value, for example where the computation that
///   produces them fails;
/// - [`OracleValue<Vec<Option<FiniteFieldElement<u64>>>>`](OracleValue): as
///   the `Option`, with [`OracleValue::UnusablePrime`] in addition to skip the
///   current prime over Q;
/// - `Result<V, E>` for each of these `V`: as `V`, or `Err(e)` to abort. The
///   call then fails with
///   [`ReconstructionError::Oracle(e)`](ReconstructionError::Oracle) once a
///   function needs the values at that point;
/// - [`Batched<B>`](Batched), the value of the closure that [`batched`]
///   makes from a black box `B` that evaluates whole batches of points. It
///   returns one of the forms above per point of a [`Batch`].
///
/// The first value vector sets the number of functions; every later one must
/// have the same length. A vector built from an iterator needs its type named,
/// as in `.collect::<Vec<_>>()`, since the oracle may return other forms. As
/// for [`OracleOutput`], a closure that never returns an `Ok` value needs the
/// value type named, as in `Err::<Vec<Option<_>>, _>(error)`.
///
/// The trait is sealed: it cannot be implemented outside Symbolica.
///
/// ```compile_fail,E0277
/// use symbolica::poly::reconstruction::OracleValues;
///
/// struct Values(Vec<u64>);
///
/// impl OracleValues for Values {
///     type Error = std::convert::Infallible;
/// }
/// ```
pub trait OracleValues: sealed::Sealed + Sized {
    /// The error type of a fallible oracle, [`Infallible`] otherwise.
    type Error;

    /// Reconstruct several functions as `T`s with `reconstructor` from
    /// `black_box`, which returns values of this type: one point at a time
    /// for value vectors, in batches for [`Batched`].
    #[doc(hidden)]
    fn reconstruct_multiple<T, F>(
        reconstructor: &mut Reconstructor<T>,
        black_box: F,
        _: sealed::Token,
    ) -> std::result::Result<
        Vec<std::result::Result<T, ReconstructionError>>,
        ReconstructionError<Self::Error>,
    >
    where
        T: ReconstructionOutput,
        F: FnMut(&Zp64, &[FiniteFieldElement<u64>]) -> Self + Clone + Send,
        Self::Error: Send;
}

/// Wrap a black box that evaluates whole batches of points as an oracle of
/// [`Reconstructor::reconstruct`] or [`Reconstructor::reconstruct_multiple`]
/// (see [Batches and threads](crate::poly::reconstruction#batches-and-threads)).
///
/// `black_box` receives a [`Batch`] of points modulo one prime and returns
/// one value per point, in the order of the batch, in any form that a
/// per-point oracle may return: [`OracleOutput`] for `reconstruct`, a value
/// vector of [`OracleValues`] for `reconstruct_multiple`. It must return at
/// least [`Batch::required`] values and at most [`Batch::len`]; the optional
/// points at the end may be left out. A value `Err(e)` at a point ends the
/// call with [`ReconstructionError::Oracle(e)`](ReconstructionError::Oracle)
/// once the reconstruction needs that value, which for a
/// [`Blocking`](Priority::Blocking) point is at once. To fail a whole batch,
/// put an `Err` first; the vector may then be shorter. Another length ends
/// the call with [`ReconstructionError::BatchValues`].
///
/// The black box is called on the thread that called the reconstruction, one
/// batch at a time, so it need be neither `Clone` nor `Sync`, and may borrow
/// local data mutably; the value at a point must depend only on the prime and
/// the point. It must be `Send`, as every oracle of `reconstruct` is: it can
/// own its state, borrow it with `&mut`, or share it through atomics or a
/// [`Mutex`], but not through an `Rc` or a shared reference to a `Cell` or
/// `RefCell`. It can hand the points of a batch to threads, other processes,
/// a GPU or a cluster. The resource budget of
/// [`resource_limits`](Reconstructor::resource_limits) is checked before each
/// batch; a long batch can call
/// [`checkpoint`](crate::utils::resources::checkpoint) itself, since it runs
/// inside the budget.
///
/// The result is a `Clone + Send` closure whose value, [`Batched`], tells the
/// reconstruction to evaluate in batches. Its clones share `black_box`:
/// reconstructions that use clones at the same time take turns calling it.
///
/// # Examples
///
/// Two functions over `Z_p`, from a black box that evaluates the points of a
/// batch in parallel threads:
///
/// ```
/// use std::sync::Arc;
/// use symbolica::{poly::reconstruction::batched, prelude::*};
///
/// let field = Zp64::new(1_000_003);
/// let vars: Arc<Vec<PolyVariable>> = Arc::new(vec![symbol!("x").into(), symbol!("y").into()]);
/// // x + y and 1 / (x y + 1) at one point.
/// let values = |field: &Zp64, p: &[FiniteFieldElement<u64>]| {
///     let den = field.add(&field.mul(&p[0], &p[1]), &field.one());
///     vec![Some(field.add(&p[0], &p[1])), (!field.is_zero(&den)).then(|| field.inv(&den))]
/// };
/// let mut reconstructor = RationalPolynomial::<_, u16>::reconstructor(&field, vars);
/// let results = reconstructor.reconstruct_multiple(batched(|batch| {
///     let field = batch.field();
///     std::thread::scope(|scope| {
///         let threads: Vec<_> = batch
///             .points()
///             .map(|point| scope.spawn(move || values(field, point)))
///             .collect();
///         threads.into_iter().map(|t| t.join().unwrap()).collect::<Vec<_>>()
///     })
/// }))?;
/// assert_eq!(results.len(), 2);
/// assert_eq!(results[1].as_ref().unwrap().denominator.degree(0), 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn batched<B, O>(
    black_box: B,
) -> impl FnMut(&Zp64, &[FiniteFieldElement<u64>]) -> Batched<B> + Clone + Send
where
    B: FnMut(&Batch<'_>) -> Vec<O> + Send,
{
    let shared = Arc::new(Mutex::new(black_box));
    move |_: &Zp64, _: &[FiniteFieldElement<u64>]| Batched(shared.clone())
}

/// A black box that evaluates whole batches of points: the value of the
/// closure that [`batched`] returns, which hands the reconstruction the batch
/// black box `B` (see there). It has no use of its own.
///
/// The reconstruction calls that closure once, with a placeholder field and
/// an empty point, to take the batch black box.
pub struct Batched<B>(Arc<Mutex<B>>);

impl<B> fmt::Debug for Batched<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Batched").finish_non_exhaustive()
    }
}

impl<B> Batched<B> {
    /// The batch black box of the closure `black_box` of [`batched`], which
    /// ignores its arguments.
    fn take<F: FnMut(&Zp64, &[Element]) -> Self>(mut black_box: F) -> Arc<Mutex<B>> {
        black_box(&Zp64::new(BATCHED_PLACEHOLDER_PRIME), &[]).0
    }

    /// Call the shared batch black box. A panic in an earlier call poisons
    /// the mutex; the black box is the caller's, who sees the panic, so its
    /// state is used as it is.
    fn call<O>(shared: &Mutex<B>, batch: &Batch<'_>) -> Vec<O>
    where
        B: FnMut(&Batch<'_>) -> Vec<O>,
    {
        (shared.lock().unwrap_or_else(PoisonError::into_inner))(batch)
    }
}

/// The prime of the field with which the closure of [`batched`] is called to
/// take its batch black box: any odd number serves, since that closure
/// ignores it.
const BATCHED_PLACEHOLDER_PRIME: u64 = 1_000_003;

impl<B> sealed::Sealed for Batched<B> {}

impl<B, O> OracleOutput for Batched<B>
where
    B: FnMut(&Batch<'_>) -> Vec<O> + Send,
    O: sealed::PointOutput,
{
    type Error = O::Error;

    fn reconstruct<T, F>(
        reconstructor: &mut Reconstructor<T>,
        black_box: F,
        _: sealed::Token,
    ) -> std::result::Result<T, ReconstructionError<O::Error>>
    where
        T: ReconstructionOutput,
        F: FnMut(&Zp64, &[FiniteFieldElement<u64>]) -> Self + Clone + Send,
        O::Error: Send,
    {
        let shared = Self::take(black_box);
        reconstructor.reconstruct_batches(&mut |batch: &Batch<'_>| Self::call(&shared, batch))
    }
}

impl<B, O> OracleValues for Batched<B>
where
    B: FnMut(&Batch<'_>) -> Vec<O> + Send,
    O: sealed::PointValues,
{
    type Error = O::Error;

    fn reconstruct_multiple<T, F>(
        reconstructor: &mut Reconstructor<T>,
        black_box: F,
        _: sealed::Token,
    ) -> std::result::Result<
        Vec<std::result::Result<T, ReconstructionError>>,
        ReconstructionError<O::Error>,
    >
    where
        T: ReconstructionOutput,
        F: FnMut(&Zp64, &[FiniteFieldElement<u64>]) -> Self + Clone + Send,
        O::Error: Send,
    {
        let shared = Self::take(black_box);
        reconstructor
            .reconstruct_multiple_batches(&mut |batch: &Batch<'_>| Self::call(&shared, batch))
    }
}

/// Points modulo one prime that a batch black box (see [`batched`])
/// evaluates in one call.
///
/// - All points of a batch are modulo one prime. Batches follow the prime
///   order of the per-point oracle: once a batch at a new prime has been
///   handed out, no batch at an earlier prime follows.
/// - The points come in [`Priority`] order: the
///   [`blocking`](Self::blocking) points, which the reconstruction waits for,
///   then the rest of the [`required`](Self::required) ones, then optional
///   [`Speculative`](Priority::Speculative) points.
/// - A point is in at most one batch of a call, except that a `Speculative`
///   point that the black box left out can come back in a later batch.
/// - The sizes of the batches and the work done between them may change
///   between versions. For fixed settings and oracle values, the sequence of
///   batches is always the same. The settings include
///   [`cores`](Reconstructor::cores), which sets how many functions of
///   [`reconstruct_multiple`](Reconstructor::reconstruct_multiple) add their
///   points to a batch at once (see
///   [Batches and threads](crate::poly::reconstruction#batches-and-threads)).
#[derive(Clone, Copy, Debug)]
pub struct Batch<'a> {
    field: &'a Zp64,
    variables: usize,
    /// The coordinates of the points, point after point.
    points: &'a [FiniteFieldElement<u64>],
    /// `points` as integers in `[0, p)`.
    residues: &'a [u64],
    /// The priority of each point.
    priorities: &'a [Priority],
    blocking: usize,
    required: usize,
}

impl<'a> Batch<'a> {
    /// The prime field of every point.
    pub fn field(&self) -> &'a Zp64 {
        self.field
    }

    /// The prime of [`field`](Self::field).
    pub fn prime(&self) -> u64 {
        self.field.get_prime()
    }

    /// The number of points, at least one.
    pub fn len(&self) -> usize {
        self.priorities.len()
    }

    /// Always `false`: a batch has at least one point.
    pub fn is_empty(&self) -> bool {
        self.priorities.is_empty()
    }

    /// The number of coordinates of each point: one per variable, in the
    /// order given to [`Reconstructor::new`].
    pub fn variables(&self) -> usize {
        self.variables
    }

    /// Point `index`, as a per-point oracle would receive it.
    ///
    /// # Panics
    ///
    /// When `index` is not below [`len`](Self::len).
    pub fn point(&self, index: usize) -> &'a [FiniteFieldElement<u64>] {
        assert!(
            index < self.len(),
            "point {index} of a batch of {}",
            self.len()
        );
        &self.points[index * self.variables..(index + 1) * self.variables]
    }

    /// All points, in the order of the batch.
    pub fn points(&self) -> impl ExactSizeIterator<Item = &'a [FiniteFieldElement<u64>]> + 'a {
        self.points.chunks_exact(self.variables)
    }

    /// All coordinates as integers in `[0, p)`, point after point: point `i`
    /// is `residues()[i * variables()..(i + 1) * variables()]`. Use these
    /// for other processes, files and logs; field elements are kept in
    /// Montgomery form.
    pub fn residues(&self) -> &'a [u64] {
        self.residues
    }

    /// The priority of point `index`.
    ///
    /// # Panics
    ///
    /// When `index` is not below [`len`](Self::len).
    pub fn priority(&self, index: usize) -> Priority {
        assert!(
            index < self.len(),
            "priority {index} of a batch of {}",
            self.len()
        );
        self.priorities[index]
    }

    /// The number of leading points that the reconstruction waits for: one,
    /// or with several functions on several [`cores`](Reconstructor::cores)
    /// up to one per lane. Zero only in a batch that evaluates the remaining
    /// announced points of a prime before the reconstruction moves on to the
    /// next prime.
    pub fn blocking(&self) -> usize {
        self.blocking
    }

    /// The number of leading points that must be answered: the
    /// [`Blocking`](Priority::Blocking) and [`Certain`](Priority::Certain)
    /// ones.
    pub fn required(&self) -> usize {
        self.required
    }
}

/// How soon the reconstruction needs the value at a point of a [`Batch`]. A
/// batch lists its points in this order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum Priority {
    /// The reconstruction waits for this value.
    Blocking,
    /// The reconstruction will ask for this value, unless its current attempt
    /// fails first (an unlucky random point, a refuted candidate) or it
    /// reaches a limit.
    Certain,
    /// The reconstruction may ask for this value (only with
    /// [`Lookahead::Speculative`]).
    Speculative,
}

/// Which points a batched oracle (see [`batched`]), or a per-point oracle on
/// several [`cores`](Reconstructor::cores), evaluates before the
/// reconstruction asks for them (see [`Reconstructor::lookahead`]).
///
/// The setting never changes the result of a call that returns, or the
/// points that each function uses ([`Reconstructor::output_stats`]). It
/// changes how many points a batch holds or several threads can evaluate at
/// once, and with `Speculative` how many points are evaluated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Lookahead {
    /// Only the points that the reconstruction waits for: every batch is the
    /// one point that a per-point oracle would receive, in the same order,
    /// and several cores evaluate one point at a time. With several functions
    /// on several [`cores`](Reconstructor::cores), each lane waits for one
    /// point at a time, and a batch holds the point of each lane that waits.
    None,
    /// Also the points that the reconstruction will certainly ask for
    /// (default). Each is evaluated before the reconstruction moves on to the
    /// next prime. Points beyond those of a per-point oracle are evaluated
    /// only where a function announced a point and then did not use it,
    /// because its attempt failed;
    /// [`ReconstructionStats::unused_probes`] counts them.
    #[default]
    Certain,
    /// Also the points that the reconstruction may ask for. Not yet
    /// announced by any method: currently the same as `Certain`.
    Speculative,
}

/// For tests of the lookahead: the points that each step of the
/// reconstructions on this thread announced as certain (see
/// [`Lookahead::Certain`]) since the last call, and those of them that it
/// then did not use. Each entry is the name of the step, the points that it
/// announced, the points that it left unused in work that succeeded with
/// nothing failing after it announced them, which should never happen, and
/// the points it left unused in all. The counts are reset.
///
/// Only debug builds count; in release builds every count is zero. Not part
/// of the stable API.
#[doc(hidden)]
pub fn debug_stranded_points() -> Vec<(&'static str, usize, usize, usize)> {
    context::take_stranded()
}

/// The method of [`Reconstructor::reconstruct_multiple`] for rational outputs
/// when the settings ask for [`ReconstructionMethod::Automatic`]. The method of
/// a call with several outputs is chosen once for all of them, so that they
/// request the same points, and `Automatic` chooses per output from its
/// slices.
///
/// This choice is provisional. When it changes, also change the docs that
/// name it (the method table of the module documentation,
/// [`Reconstructor::reconstruct_multiple`] and
/// [`ReconstructionMethod::Automatic`]) and `MULTIPLE_AUTOMATIC` in
/// `tests/reconstruction/multiple.rs`.
const MULTIPLE_OUTPUT_METHOD: ReconstructionMethod = ReconstructionMethod::BalancedZippel;

/// The number of unusable primes in a row after which a reconstruction over Q
/// fails with [`ReconstructionError::PrimeLimit`].
///
/// A prime is unusable when the oracle answers [`OracleValue::UnusablePrime`]
/// there. An oracle that rejects this many large primes in a row most likely
/// rejects every prime. With
/// [`reconstruct_multiple`](Reconstructor::reconstruct_multiple) the count
/// belongs to each function: it counts the unusable primes at which that
/// function asked for a value since its last usable one, so that a function
/// fails here exactly when it would fail alone.
pub const MAX_CONSECUTIVE_UNUSABLE_PRIMES: usize = 8;

/// What an oracle reports at one point: a value, no value at this point, or
/// no usable value at any point modulo the current prime.
///
/// `V` is the value: a [`FiniteFieldElement<u64>`] for one function, or a
/// vector of `Option` values for several functions at once, where a `None`
/// entry is a pole of that function only.
///
/// [`UnusablePrime`](Self::UnusablePrime) is meant for an oracle that cannot
/// work modulo some primes, e.g. because a quantity it divides by vanishes
/// there. Over Q the reconstruction then discards everything it learned at
/// that prime, for every function, and continues at the next one; over a
/// prime field there is no other prime, and the call fails with
/// [`ReconstructionError::UnusablePrime`].
///
/// Over Q, an unusable prime counts towards
/// [`max_primes`](Reconstructor::max_primes) and is recorded in
/// [`ReconstructionStats::unusable_primes`]; after
/// [`MAX_CONSECUTIVE_UNUSABLE_PRIMES`] unusable primes in a row the
/// reconstruction fails with [`ReconstructionError::PrimeLimit`]. The answer
/// must hold for the whole prime: the oracle is not asked again at that
/// prime.
///
/// An oracle that divides by a quantity that vanishes modulo some prime, such
/// as the determinant of a linear system, can reject that prime:
///
/// ```
/// use std::sync::Arc;
/// use symbolica::{poly::reconstruction::OracleValue, prelude::*};
///
/// #[derive(Debug)]
/// struct Cancelled;
///
/// // f = 1 / (c x + 1), from an oracle that divides by c. The prime c, which
/// // is the first image prime of the reconstruction, cannot be used.
/// let c = 2_305_843_009_213_693_967u64;
/// let vars: Arc<Vec<PolyVariable>> = Arc::new(vec![symbol!("x").into()]);
/// let mut reconstructor = RationalPolynomial::<_, u16>::reconstructor(&Z, vars.clone());
/// let r = reconstructor.reconstruct(|field, p| {
///     let c = field.to_element(c);
///     if field.is_zero(&c) {
///         return Ok(OracleValue::UnusablePrime);
///     }
///     // f = c^-1 / (x + c^-1)
///     let inverse = field.inv(&c);
///     let den = field.add(&p[0], &inverse);
///     if field.is_zero(&den) {
///         return Ok(OracleValue::Unusable);
///     }
///     // A real oracle could also fail, for example when it is cancelled.
///     Ok::<_, Cancelled>(OracleValue::Value(field.div(&inverse, &den)))
/// });
/// let expected: RationalPolynomial<_, u16> =
///     parse!("1/(2305843009213693967*x+1)").to_rational_polynomial(&Q, &Z, Some(vars));
/// assert_eq!(r.unwrap(), expected);
/// assert_eq!(reconstructor.stats().unusable_primes, 1);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum OracleValue<V> {
    /// The value of the function at the point.
    Value(V),
    /// The function has no value at this point (a pole), as `None` does.
    Unusable,
    /// The oracle cannot evaluate the function modulo this prime at all.
    UnusablePrime,
}

/// Reconstructs functions of the output type `T` in fixed variables over a
/// fixed ring, with configurable settings, and reports the work of its last
/// call.
///
/// Start from [`Reconstructor::new`] or from the associated function
/// `reconstructor` of the output type, such as
/// [`RationalPolynomial::reconstructor`], which have the default settings, and
/// adjust it with the builder methods, each of which documents its default.
/// The setters do not check their arguments; a value outside the documented
/// range makes [`reconstruct`](Self::reconstruct) fail with
/// [`ReconstructionError::InvalidSettings`] before the oracle is called. All
/// limits are optional; with the default settings a call over a prime field
/// always terminates (see the
/// [module documentation](crate::poly::reconstruction#termination-and-limits)).
/// One reconstructor serves any number of calls, each with its own oracle.
///
/// The associated functions `reconstruct` of the output types, such as
/// [`RationalPolynomial::reconstruct`], are shorthands for
/// `Reconstructor::new(ring, variables).reconstruct(oracle)`.
///
/// `T` is rarely named in full: the ring argument determines its coefficient
/// ring, so a type annotation of the result that names the kind of output and
/// the exponent type suffices, or the `reconstructor` function of the kind of
/// output with the exponent type alone:
///
/// ```
/// use std::sync::Arc;
/// use symbolica::{poly::reconstruction::Reconstructor, prelude::*};
///
/// let field = Zp64::new(1_000_003);
/// let vars: Arc<Vec<PolyVariable>> = Arc::new(vec![symbol!("x").into()]);
/// // f = 1 / (x^2 + 1)
/// let oracle = |field: &Zp64, p: &[FiniteFieldElement<u64>]| {
///     let den = field.add(&field.mul(&p[0], &p[0]), &field.one());
///     (!field.is_zero(&den)).then(|| field.inv(&den))
/// };
///
/// let mut reconstructor = Reconstructor::new(&field, vars.clone())
///     .max_degree(500)
///     .max_probes(100_000);
/// let f: RationalPolynomial<_, u16> = reconstructor.reconstruct(oracle)?;
/// assert_eq!(f.denominator.degree(0), 2);
/// assert!(reconstructor.stats().probes > 0);
///
/// // The same reconstruction, with the kind of output in the constructor.
/// let mut reconstructor = RationalPolynomial::<_, u16>::reconstructor(&field, vars)
///     .max_degree(500)
///     .max_probes(100_000);
/// assert_eq!(reconstructor.reconstruct(oracle)?, f);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct Reconstructor<T: ReconstructionOutput> {
    ring: T::Ring,
    variables: Arc<Vec<PolyVariable>>,
    settings: Settings,
    /// The work of the last call.
    stats: ReconstructionStats,
    /// The work of each output of the last call.
    output_stats: Vec<ReconstructionStats>,
}

// By hand: a derive would require `T: Clone` and `T: Debug`, but no `T` is
// stored.
impl<T: ReconstructionOutput> Clone for Reconstructor<T> {
    fn clone(&self) -> Self {
        Self {
            ring: self.ring.clone(),
            variables: self.variables.clone(),
            settings: self.settings.clone(),
            stats: self.stats.clone(),
            output_stats: self.output_stats.clone(),
        }
    }
}

impl<T: ReconstructionOutput> fmt::Debug for Reconstructor<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Reconstructor")
            .field("ring", &self.ring)
            .field("variables", &self.variables)
            .field("settings", &self.settings)
            .field("stats", &self.stats)
            .field("output_stats", &self.output_stats)
            .finish()
    }
}

impl<T: ReconstructionOutput> Reconstructor<T> {
    /// Create a reconstructor of a `T` in `variables` over `ring`, with the
    /// default settings.
    ///
    /// The output type `T` and `ring` select what is reconstructed, see
    /// [`ReconstructionOutput`]: a prime field `Zp64` reconstructs over `Z_p`,
    /// `Z` a rational function over Q and `Q` a polynomial over Q. Since
    /// `ring` determines the coefficient ring of `T`, a type annotation of the
    /// result that names the kind of output and the exponent type determines
    /// `T`, as in
    /// `let f: RationalPolynomial<_, u16> = Reconstructor::new(&Z, vars).reconstruct(oracle)?;`.
    /// The associated functions `reconstructor` of the output types, such as
    /// [`RationalPolynomial::reconstructor`], name the kind of output instead.
    ///
    /// The reconstructor keeps a copy of `ring` and of the variables for all
    /// its calls. The order of `variables` affects the cost, not the result.
    pub fn new(ring: &T::Ring, variables: Arc<Vec<PolyVariable>>) -> Self {
        Self {
            ring: ring.clone(),
            variables,
            settings: Settings::default(),
            stats: ReconstructionStats::default(),
            output_stats: Vec::new(),
        }
    }

    /// Reconstruct the function that `oracle` evaluates, as a `T` in the
    /// variables and over the ring of this reconstructor.
    ///
    /// The oracle receives a prime field and a point with one coordinate per
    /// variable, in the order given to [`new`](Self::new), and returns the
    /// value of the function there in the same field: `None` at a pole or
    /// where no value is available, and for a fallible oracle `Err(e)` to
    /// abort (see [`OracleOutput`]). It must be deterministic: the value
    /// depends only on the prime and the point. Over a prime field it is
    /// called with that field only, at most once per distinct point; over Q
    /// with the primes that the lifting picks, see the
    /// [module documentation](crate::poly::reconstruction).
    ///
    /// The oracle is `Clone + Send`, so that it can run on other threads with
    /// a clone each: with [`cores`](Self::cores) above one, up to that many
    /// threads call it at once. Count calls or record points through a shared
    /// reference to an atomic integer or a [`Mutex`], and keep
    /// scratch space, such as an owned
    /// [`ExpressionEvaluator`](crate::evaluate::ExpressionEvaluator), in the
    /// closure; share an oracle that is not `Clone` behind a mutex. An oracle
    /// wrapped with [`batched`] receives whole batches of points instead, on
    /// the calling thread (see
    /// [Batches and threads](crate::poly::reconstruction#batches-and-threads)).
    /// When the call returns, its result and
    /// [`output_stats`](Self::output_stats) do not depend on how the oracle is
    /// evaluated.
    ///
    /// The result is checked at
    /// [`verification_points`](Self::verification_points) fresh random points,
    /// which is a probabilistic guarantee, not a proof. A prime field must have
    /// a prime modulus (this is not checked) of at least
    /// `8 * (verification_points + 2)`; the BMA methods require a prime listed
    /// in [`SMOOTH_PRIMES`](crate::domains::finite_field::SMOOTH_PRIMES).
    ///
    /// [`stats`](Self::stats) reports the work of this call afterwards, also
    /// when it failed. To reconstruct several functions that one oracle
    /// computes together, use
    /// [`reconstruct_multiple`](Self::reconstruct_multiple).
    ///
    /// # Errors
    ///
    /// - [`ReconstructionError::InvalidSettings`] or
    ///   [`ReconstructionError::UnsupportedField`] before the oracle is called;
    /// - [`ReconstructionError::Oracle`] when the oracle returned `Err` at a
    ///   point whose value the reconstruction needed, and
    ///   [`ReconstructionError::UnusablePrime`] over a prime field when it
    ///   answered [`OracleValue::UnusablePrime`] there;
    /// - [`ReconstructionError::BatchValues`] when a [`batched`] oracle
    ///   returned too few or too many values for a batch;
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
    ///
    /// # Panics
    ///
    /// When the oracle panics. With [`cores`](Self::cores) above one, a panic
    /// on a worker thread is raised again on this thread, once every worker
    /// has finished its current call. With cores above one, or a [`batched`]
    /// oracle, the oracle is also called at points evaluated ahead that no
    /// function may use (counted in
    /// [`unused_probes`](ReconstructionStats::unused_probes)); a panic there
    /// is raised as well, although a per-point oracle on one core would never
    /// have reached that point. Also when a worker thread cannot be started.
    ///
    /// An oracle that overflows the stack of a worker thread (see
    /// [`cores`](Self::cores)) aborts the process, as on any thread.
    pub fn reconstruct<F, O>(
        &mut self,
        oracle: F,
    ) -> std::result::Result<T, ReconstructionError<O::Error>>
    where
        F: FnMut(&Zp64, &[FiniteFieldElement<u64>]) -> O + Clone + Send,
        O: OracleOutput,
        O::Error: Send,
    {
        O::reconstruct(self, oracle, sealed::Token)
    }

    /// [`reconstruct`](Self::reconstruct) with an oracle that returns a
    /// value per point: called on this thread, or on worker threads with
    /// [`cores`](Self::cores) above one.
    fn reconstruct_points<F, O>(
        &mut self,
        oracle: F,
    ) -> std::result::Result<T, ReconstructionError<O::Error>>
    where
        F: FnMut(&Zp64, &[FiniteFieldElement<u64>]) -> O + Clone + Send,
        O: sealed::PointOutput,
        O::Error: Send,
    {
        let threads = self.threads();
        if threads < 2 {
            return self.reconstruct_serial(oracle);
        }
        let settings = self.settings.clone();
        // The only function runs on the calling thread.
        let (results, mut oracle_error) = self.run_session_on_threads(
            oracle,
            threads,
            1,
            store::Store::single(),
            &settings,
            |value: O| store::Answer::of_value(value.into_result()),
        );
        self.only_result(results)
            .map_err(|error| error.into_public(&mut oracle_error))
    }

    /// The threads that evaluate a per-point oracle: one, the calling thread
    /// itself, unless [`cores`](Self::cores) asks for more and the license
    /// allows them.
    fn threads(&self) -> usize {
        if self.settings.cores < 2 {
            1
        } else {
            LicenseManager::max_threads(self.settings.cores)
        }
    }

    /// [`reconstruct`](Self::reconstruct) with an oracle that returns a
    /// value per point, called on this thread at each point when the
    /// function asks for it, for oracles that cannot be sent to other
    /// threads, such as the Python callbacks.
    pub(crate) fn reconstruct_serial<F, O>(
        &mut self,
        mut oracle: F,
    ) -> std::result::Result<T, ReconstructionError<O::Error>>
    where
        F: FnMut(&Zp64, &[FiniteFieldElement<u64>]) -> O,
        O: sealed::PointOutput,
    {
        let mut oracle_error = None;
        // The oracle is called at each point when the function asks for it,
        // in that order, so no point is announced ahead.
        let settings = Settings {
            lookahead: Lookahead::None,
            ..self.settings.clone()
        };
        let mut values = session::SingleOracle::new(|field: &Zp64, point: &[Element]| {
            oracle(field, point).into_result().map_err(|error| {
                oracle_error = Some(error);
                Error::Oracle
            })
        });
        let results = self.run_session(&mut values, &settings);
        drop(values);
        self.only_result(results)
            .map_err(|error| error.into_public(&mut oracle_error))
    }

    /// [`reconstruct`](Self::reconstruct) with the batch black box of a
    /// [`batched`] oracle, called on this thread.
    fn reconstruct_batches<B, O>(
        &mut self,
        black_box: &mut B,
    ) -> std::result::Result<T, ReconstructionError<O::Error>>
    where
        B: FnMut(&Batch<'_>) -> Vec<O>,
        O: sealed::PointOutput,
    {
        let settings = self.settings.clone();
        let (results, mut oracle_error) = self.run_session_in_batches(
            black_box,
            1,
            store::Store::single(),
            &settings,
            |value: O| store::Answer::of_value(value.into_result()),
        );
        self.only_result(results)
            .map_err(|error| error.into_public(&mut oracle_error))
    }

    /// The result of the only output of a session of
    /// [`reconstruct`](Self::reconstruct): its failure is the failure of the
    /// call.
    fn only_result(&self, results: Result<Vec<Result<T>>>) -> Result<T> {
        debug_assert!(
            self.output_stats.len() != 1
                || self.output_stats[0].probes + self.stats.unused_probes == self.stats.probes,
            "every evaluated point is used by the only output or unused"
        );
        results.and_then(|results| {
            let [result] = <[_; 1]>::try_from(results)
                .unwrap_or_else(|_| unreachable!("the oracle of one output has one output"));
            result
        })
    }

    /// Reconstruct several functions that one oracle evaluates together, each
    /// as a `T` in the variables and over the ring of this reconstructor, from
    /// shared oracle calls.
    ///
    /// The oracle receives a prime field and a point, as for
    /// [`reconstruct`](Self::reconstruct), and returns the values of all
    /// functions there, as a vector with one entry per function: `None` for a
    /// function without a value at this point, or `None` instead of the
    /// vector where no function has one (see [`OracleValues`]). The length of
    /// the first vector it returns is the number of functions, and the result
    /// has one entry per function, in the same order. The oracle is
    /// `Clone + Send` as for `reconstruct`, and runs on several threads with
    /// [`cores`](Self::cores) above one; an oracle wrapped with
    /// [`batched`] receives whole batches of points, with one value vector
    /// per point (see
    /// [Batches and threads](crate::poly::reconstruction#batches-and-threads)).
    /// Each function is reconstructed as by `reconstruct`, with these
    /// differences:
    ///
    /// - The oracle is called at most once per point and prime, and the
    ///   functions read their values at a point from that call. Functions
    ///   reconstructed with the same settings request largely the same points,
    ///   so the oracle calls are usually far fewer than the sum of the calls
    ///   of separate reconstructions, and close to the largest of them.
    /// - The method is the same for all functions:
    ///   [`Automatic`](ReconstructionMethod::Automatic) currently becomes
    ///   [`BalancedZippel`](ReconstructionMethod::BalancedZippel) for rational
    ///   outputs, whatever the number of functions, while a polynomial output
    ///   keeps `Automatic`. With a single function, the call does the same
    ///   work as `reconstruct` with this method.
    /// - Over Q, the functions share the primes: round `k` reconstructs every
    ///   unfinished function modulo the `k`-th image prime, then checks every
    ///   candidate modulo the `k`-th verification prime. The oracle is still
    ///   called for one prime at a time, and never again for a prime once the
    ///   next one has started. The call uses the primes of all functions, so a
    ///   function that is checked in a round in which no other function has a
    ///   candidate adds that verification prime. A zero or constant function,
    ///   for example, is checked after the first image prime: unless another
    ///   function is checked in the first round too, it costs the first
    ///   verification prime and `verification_points` oracle calls there.
    /// - [`OracleValue::UnusablePrime`] skips the prime for every function
    ///   that asks for a value there, after one oracle call at it, and
    ///   [`MAX_CONSECUTIVE_UNUSABLE_PRIMES`] counts the unusable primes of
    ///   each function by itself.
    /// - [`max_probes`](Self::max_probes) and
    ///   [`max_attempts`](Self::max_attempts) limit each function by itself:
    ///   a point counts for every function that uses it, whether or not
    ///   another function requested it first. [`max_primes`](Self::max_primes)
    ///   and [`resource_limits`](Self::resource_limits) limit the whole call.
    /// - Each function is reconstructed times its own denominator hints: those
    ///   of [`denominator_hint`](Self::denominator_hint), which apply to every
    ///   function, and those of
    ///   [`output_denominator_hint`](Self::output_denominator_hint) for it.
    ///   The degree bounds, which decide the points, are the same for all
    ///   functions: each is raised by the hints of the function that raises
    ///   it most. So functions with and without hints share their points, and
    ///   a function with hints that contain its denominator uses fewer.
    /// - The values of the current prime are kept for the functions that have
    ///   not read them yet: 8 bytes per function for every point at which the
    ///   oracle was called at that prime, plus the point. Over a prime field
    ///   they are kept for the whole call, over Q for one phase of a round.
    ///   For example, 10^4 functions with 10^5 points at one prime keep 8 GB.
    ///   Bound the memory with a budget in
    ///   [`resource_limits`](Self::resource_limits), or reconstruct the
    ///   functions in groups.
    ///
    /// With [`cores`](Self::cores) above one, up to that many functions are
    /// reconstructed at once, with a per-point oracle as with a [`batched`]
    /// one (see
    /// [Batches and threads](crate::poly::reconstruction#batches-and-threads)).
    /// The results, the points of each function and the errors are those of
    /// one core.
    ///
    /// The points that a function uses and its result depend only on the
    /// settings, the primes and its own values, so they do not change when
    /// the functions are reordered or some are dropped, and
    /// [`output_stats`](Self::output_stats) reports the work of a call of
    /// that function alone, provided that every
    /// [`UnusablePrime`](OracleValue::UnusablePrime) answer holds for its
    /// whole prime, as it must. The exceptions are the limits of the whole
    /// call, and the settings that the hints of other functions change for
    /// the whole call (see
    /// [`output_denominator_hint`](Self::output_denominator_hint)): the
    /// degree bounds, so that dropping or adding the function whose hints
    /// raise a bound most can change the points of the others (not their
    /// results), and with `PolynomialBma` whether a function without hints
    /// can be reconstructed at all.
    ///
    /// The functions of a polynomial output widen their degree bounds each by
    /// itself: a function whose degree exceeds the starting degree bound
    /// samples its wider Kronecker boxes alone. A starting degree bound
    /// ([`initial_degree_bound`](Self::initial_degree_bound)) at or above the
    /// degree of every function, or
    /// [`bma_degree_bounds`](Self::bma_degree_bounds), keeps the box shared.
    ///
    /// [`stats`](Self::stats) reports the work of the call afterwards, also
    /// when it failed, with `probes` counting the oracle calls, and
    /// [`output_stats`](Self::output_stats) the work of each function.
    ///
    /// # Errors
    ///
    /// The outer error ends the whole call, for all functions:
    ///
    /// - [`ReconstructionError::InvalidSettings`] or
    ///   [`ReconstructionError::UnsupportedField`] before the oracle is called,
    ///   and `InvalidSettings` when the first value vector has no function
    ///   for an [`output_denominator_hint`](Self::output_denominator_hint);
    /// - [`ReconstructionError::Oracle`] when the oracle returned `Err` at a
    ///   point whose values a function needed;
    /// - [`ReconstructionError::OutputCount`] when the oracle returned a value
    ///   vector with another length than its first one;
    /// - [`ReconstructionError::UnusablePrime`] over a prime field, when the
    ///   oracle answered [`OracleValue::UnusablePrime`];
    /// - [`ReconstructionError::BatchValues`] when a [`batched`] oracle
    ///   returned too few or too many value vectors for a batch;
    /// - [`ReconstructionError::ResourceLimit`] when the resource budget is
    ///   exhausted;
    /// - when the oracle never returned a value vector, so that the number of
    ///   functions is unknown, the error that ended the reconstruction of the
    ///   first function, such as [`ReconstructionError::NoValues`] over a
    ///   prime field or [`ReconstructionError::PrimeLimit`] over Q.
    ///
    /// The functions check the length of a value vector and the functions
    /// that the output hints name when they use it, and meet an oracle `Err`
    /// at a point that they use. When several functions meet such an error,
    /// the call reports that of the function with the lowest index, also on
    /// several [`cores`](Self::cores), whatever the timing. A resource limit
    /// stops every function at once.
    ///
    /// Otherwise each function has its own result: the function, or the error
    /// of its reconstruction, as [`reconstruct`](Self::reconstruct) describes
    /// them (`DegreeLimit`, `NoValues`, `PrimeLimit`, `NotAPolynomial`,
    /// `ProbeLimit`, `AttemptLimit`). One function that fails does not stop
    /// the others. An oracle whose first vector is empty gives `Ok` with no
    /// results, unless an output hint names a function. Such a call ends at
    /// its first value vector; with [`cores`](Self::cores) above one, how many
    /// points the other threads evaluated by then, and so
    /// [`stats`](Self::stats), depends on the timing.
    ///
    /// # Panics
    ///
    /// As [`reconstruct`](Self::reconstruct): when the oracle panics, on this
    /// thread or on a worker thread, also at a point evaluated ahead that no
    /// function uses, or a worker thread cannot be started. An oracle that
    /// overflows the stack of a worker thread aborts the process.
    ///
    /// # Examples
    ///
    /// Two rational functions over Q with the denominator `x + y + 1` in
    /// common, from one oracle:
    ///
    /// ```
    /// use std::sync::Arc;
    /// use symbolica::prelude::*;
    ///
    /// let vars: Arc<Vec<PolyVariable>> = Arc::new(vec![symbol!("x").into(), symbol!("y").into()]);
    /// let mut reconstructor = RationalPolynomial::<_, u16>::reconstructor(&Z, vars.clone());
    /// let results = reconstructor.reconstruct_multiple(|field, p| {
    ///     let den = field.add(&field.add(&p[0], &p[1]), &field.one());
    ///     if field.is_zero(&den) {
    ///         return None;
    ///     }
    ///     let inverse = field.inv(&den);
    ///     // x / (x + y + 1) and y^2 / (3 (x + y + 1))
    ///     let second = field.div(&field.mul(&p[1], &p[1]), &field.to_element(3));
    ///     Some(vec![
    ///         Some(field.mul(&p[0], &inverse)),
    ///         Some(field.mul(&second, &inverse)),
    ///     ])
    /// })?;
    /// let expected = ["x/(x+y+1)", "y^2/(3*x+3*y+3)"];
    /// for (result, expected) in results.into_iter().zip(expected) {
    ///     let expected: RationalPolynomial<_, u16> =
    ///         parse!(expected).to_rational_polynomial(&Q, &Z, Some(vars.clone()));
    ///     assert_eq!(result?, expected);
    /// }
    /// // Each function used these points, most of them shared.
    /// let per_function: usize = reconstructor.output_stats().iter().map(|s| s.probes).sum();
    /// assert!(reconstructor.stats().probes < per_function);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn reconstruct_multiple<F, O>(
        &mut self,
        oracle: F,
    ) -> std::result::Result<
        Vec<std::result::Result<T, ReconstructionError>>,
        ReconstructionError<O::Error>,
    >
    where
        F: FnMut(&Zp64, &[FiniteFieldElement<u64>]) -> O + Clone + Send,
        O: OracleValues,
        O::Error: Send,
    {
        O::reconstruct_multiple(self, oracle, sealed::Token)
    }

    /// [`reconstruct_multiple`](Self::reconstruct_multiple) with an oracle
    /// that returns the values at one point: called on this thread at each
    /// point when a function asks for it, or on worker threads with
    /// [`cores`](Self::cores) above one.
    fn reconstruct_multiple_points<F, O>(
        &mut self,
        oracle: F,
    ) -> std::result::Result<
        Vec<std::result::Result<T, ReconstructionError>>,
        ReconstructionError<O::Error>,
    >
    where
        F: FnMut(&Zp64, &[FiniteFieldElement<u64>]) -> O + Clone + Send,
        O: sealed::PointValues,
        O::Error: Send,
    {
        let threads = self.threads();
        if threads < 2 {
            return self.reconstruct_multiple_serial(oracle);
        }
        let settings = Settings {
            multiple: true,
            ..self.settings.clone()
        };
        // Up to one function per thread reconstructs at once.
        let (results, mut oracle_error) = self.run_session_on_threads(
            oracle,
            threads,
            threads,
            store::Store::multiple(settings.last_hinted_output()),
            &settings,
            |values: O| store::Answer::of_values(values.into_values()),
        );
        Self::multiple_results(results, &mut oracle_error)
    }

    /// [`reconstruct_multiple`](Self::reconstruct_multiple) with an oracle
    /// that returns the values at one point, called on this thread at each
    /// point when a function asks for it, for oracles that cannot be sent to
    /// other threads, such as the Python callbacks.
    pub(crate) fn reconstruct_multiple_serial<F, O>(
        &mut self,
        mut oracle: F,
    ) -> std::result::Result<
        Vec<std::result::Result<T, ReconstructionError>>,
        ReconstructionError<O::Error>,
    >
    where
        F: FnMut(&Zp64, &[FiniteFieldElement<u64>]) -> O,
        O: sealed::PointValues,
    {
        let mut oracle_error = None;
        // As for `reconstruct`: one call at a time, when a function asks.
        let settings = Settings {
            multiple: true,
            lookahead: Lookahead::None,
            ..self.settings.clone()
        };
        let mut values = session::MultipleOracle::new(
            |field: &Zp64, point: &[Element]| {
                oracle(field, point).into_values().map_err(|error| {
                    oracle_error = Some(error);
                    Error::Oracle
                })
            },
            settings.last_hinted_output(),
        );
        let results = self.run_session(&mut values, &settings);
        drop(values);
        Self::multiple_results(results, &mut oracle_error)
    }

    /// [`reconstruct_multiple`](Self::reconstruct_multiple) with the batch
    /// black box of a [`batched`] oracle, called on this thread.
    fn reconstruct_multiple_batches<B, O>(
        &mut self,
        black_box: &mut B,
    ) -> std::result::Result<
        Vec<std::result::Result<T, ReconstructionError>>,
        ReconstructionError<O::Error>,
    >
    where
        B: FnMut(&Batch<'_>) -> Vec<O>,
        O: sealed::PointValues,
    {
        let settings = Settings {
            multiple: true,
            ..self.settings.clone()
        };
        // One lane per licensed core (see `cores`).
        let lanes = self.threads();
        let (results, mut oracle_error) = self.run_session_in_batches(
            black_box,
            lanes,
            store::Store::multiple(settings.last_hinted_output()),
            &settings,
            |values: O| store::Answer::of_values(values.into_values()),
        );
        Self::multiple_results(results, &mut oracle_error)
    }

    /// The results of a session of
    /// [`reconstruct_multiple`](Self::reconstruct_multiple), with
    /// `oracle_error` the error of the oracle if it ended the session.
    fn multiple_results<E>(
        results: Result<Vec<Result<T>>>,
        oracle_error: &mut Option<E>,
    ) -> std::result::Result<Vec<std::result::Result<T, ReconstructionError>>, ReconstructionError<E>>
    {
        match results {
            Ok(results) => Ok(results
                .into_iter()
                .map(|result| result.map_err(Error::into_output_error))
                .collect()),
            Err(error) => Err(error.into_public(oracle_error)),
        }
    }

    /// The work of the most recent call of [`reconstruct`](Self::reconstruct)
    /// or [`reconstruct_multiple`](Self::reconstruct_multiple), also when it
    /// failed. All counters are zero before the first call.
    ///
    /// `probes` counts the oracle calls of the whole call, `primes` and
    /// `used_primes` the primes at which the oracle was called, and
    /// `unusable_primes` those at which it answered
    /// [`OracleValue::UnusablePrime`]. With a [`batched`] oracle, or on
    /// several [`cores`](Self::cores), `probes` counts the points evaluated,
    /// including `unused_probes`, those that no function used, and `batches`
    /// the calls of a batched oracle. On several cores, `probes` and
    /// `unused_probes` of a call that ended with an error of the whole call,
    /// or at an empty first value vector, depend on the timing of the threads
    /// (see [Batches and threads](crate::poly::reconstruction#batches-and-threads)).
    /// With several functions, `cache_hits` also counts the values that a
    /// function read from an oracle call that another function had requested,
    /// `selected_methods` lists the methods of the functions one after
    /// another, and the other counters are the sums of those of
    /// [`output_stats`](Self::output_stats). So `poles`, the points without a
    /// value summed over the functions, can exceed `probes`.
    pub fn stats(&self) -> &ReconstructionStats {
        &self.stats
    }

    /// The work of each function of the most recent call, in the order of the
    /// results: one entry for [`reconstruct`](Self::reconstruct), and one per
    /// function for [`reconstruct_multiple`](Self::reconstruct_multiple).
    /// Empty before the first call.
    ///
    /// The counters are those of a reconstruction of this function alone:
    /// `probes` counts the points it used, whether the oracle was called for
    /// it or another function had requested the point first, and `max_probes`
    /// applies to it. `primes` and `used_primes` count the primes at which it
    /// used a point, and `unusable_primes` those of them that the oracle
    /// declared unusable when it asked for a value there. When a call fails
    /// as a whole, the functions that had not started yet have no work. A
    /// call whose oracle never returned a value vector, so that the number of
    /// functions is unknown, reports the first function only.
    pub fn output_stats(&self) -> &[ReconstructionStats] {
        &self.output_stats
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
    /// same oracle calls. Every sample point is computed from the seed, the
    /// prime and the role of the point with a hash that is part of Symbolica,
    /// so this holds on every platform and with every Rust toolchain and
    /// dependency version; a later Symbolica version may change the points.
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
    /// at [`max_degree`](Self::max_degree); it is doubled at once when a
    /// univariate slice exceeds it. A bound close to the actual degree saves
    /// work. With [denominator hints](Self::denominator_hint) it bounds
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
    /// For [`reconstruct_multiple`](Self::reconstruct_multiple) the limit
    /// applies to each function: it counts the points that function used,
    /// including those that another function requested first, and a function
    /// that reaches it fails alone.
    ///
    /// With a [`batched`] oracle, or on several [`cores`](Self::cores), the
    /// limit still counts the points that each function uses, so the call
    /// fails at the same point as with a per-point oracle on one thread. The
    /// points that a function announces ahead count against the limit until
    /// it uses them, so that the oracle evaluates at most twice the limit for
    /// one function: `probes` plus
    /// [`unused_probes`](ReconstructionStats::unused_probes), which is at
    /// most the limit. With [`Lookahead::None`] the evaluated points are
    /// exactly those of a per-point oracle.
    pub fn max_probes(mut self, probes: usize) -> Self {
        self.settings.max_probes = Some(probes);
        self
    }

    /// Allow at most this many attempts (default: no limit); fail with
    /// [`ReconstructionError::AttemptLimit`] when another attempt would be
    /// needed. Must be positive.
    ///
    /// An attempt fails at an unlucky anchor or when the degree bound is too
    /// small. The next attempt uses new random anchors, except after an
    /// attempt that found the degree bound too small: that one is repeated at
    /// the same anchors with a larger bound, which counts as another attempt.
    /// Over Q this limits each prime image: an image that reaches the limit is
    /// skipped, and four consecutive skipped images fail with
    /// [`ReconstructionError::PrimeLimit`]. For
    /// [`reconstruct_multiple`](Self::reconstruct_multiple) the limit applies
    /// to each function.
    pub fn max_attempts(mut self, attempts: usize) -> Self {
        self.settings.max_attempts = Some(attempts);
        self
    }

    /// Over Q, use at most this many primes, verification primes included
    /// (default: no limit); fail with [`ReconstructionError::PrimeLimit`] when
    /// another prime would be needed. Must be at least 2.
    ///
    /// A prime counts once the oracle has been called at it: primes used to
    /// verify a candidate count as well, and so do primes at which the oracle
    /// answered [`OracleValue::UnusablePrime`]. For
    /// [`reconstruct_multiple`](Self::reconstruct_multiple) the limit applies
    /// to the whole call: every function that has not finished when it is
    /// reached fails with `PrimeLimit`. Ignored when the ring is a prime field.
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
    /// well. The budget is checked before each oracle call, before each call
    /// of a [`batched`] oracle and between the steps of the reconstruction,
    /// so a running oracle call is not interrupted, and a long step, such as
    /// decoding a long BMA sequence, can overrun it. A batched oracle runs
    /// inside the budget and may call
    /// [`checkpoint`](crate::utils::resources::checkpoint) itself. A memory
    /// budget reads the size of the process at every check, which costs some
    /// microseconds. On several [`cores`](Self::cores), every worker thread
    /// runs inside the budget and checks it before each of its calls; the
    /// first that finds it exceeded stops the call, and the other workers
    /// stop after their current call. For
    /// [`reconstruct_multiple`](Self::reconstruct_multiple) it also bounds the
    /// oracle values that the call keeps for its functions (see there).
    pub fn resource_limits(mut self, limits: ResourceLimits) -> Self {
        self.settings.resource_limits = limits;
        self
    }

    /// Set the number of threads that may evaluate the oracle at the same
    /// time (default: 1). Must be positive.
    ///
    /// The count is capped by the threads that the license allows (see
    /// [`LicenseManager::max_threads`](crate::license::LicenseManager::max_threads));
    /// without a license that allows several, the call runs on one thread.
    /// Otherwise it is taken as it is: for an oracle that computes,
    /// [`available_parallelism`](std::thread::available_parallelism) is a
    /// good count, and a larger one only oversubscribes the machine, unless
    /// the oracle mostly waits.
    ///
    /// With one thread, a per-point oracle is called on the calling thread,
    /// one point at a time, at the points and in the order in which the
    /// functions ask for them, and the functions of
    /// [`reconstruct_multiple`](Self::reconstruct_multiple) are reconstructed
    /// one after another. With more, up to `cores` worker threads call the
    /// oracle, each with a clone that it makes once per call, at the points
    /// that the functions wait for and those that they announce ahead (see
    /// [`lookahead`](Self::lookahead) and
    /// [Batches and threads](crate::poly::reconstruction#batches-and-threads)).
    /// The reconstruction of one function stays on one thread, but
    /// `reconstruct_multiple` reconstructs up to `min(cores, functions)`
    /// functions at once, on the calling thread and on threads that it
    /// starts for them (lanes); at most `cores` threads compute at a time,
    /// lanes and workers together. This pays off when an oracle call takes
    /// much longer than the work of the reconstruction per point, or, with
    /// many functions, when their reconstruction takes long next to the
    /// oracle. Workers start only while points wait for them, so a call with
    /// few points to evaluate at once starts few threads. Each thread has a
    /// stack of 8 MiB, or the size that the environment variable
    /// `RUST_MIN_STACK` sets if that is larger.
    ///
    /// A [`batched`] oracle is always called on the calling thread. With
    /// several functions, the count is then the number of lanes: up to
    /// `cores` functions are reconstructed at once, and a batch holds the
    /// points that all lanes wait for and announced, formed once every lane
    /// waits. The sequence of batches depends on the count, but not on the
    /// timing of the lanes.
    ///
    /// The count never changes the result of a call that returns, the points
    /// that each function uses ([`output_stats`](Self::output_stats)), or the
    /// error of a call that fails: on several lanes it is that of the
    /// function with the lowest index that fails, as on one. The points
    /// evaluated, and so [`stats`](Self::stats) apart from `batches`, are
    /// those of a [`batched`] oracle with the same lookahead, whatever the
    /// count and the timing of the threads, unless the call ends with an
    /// error of the whole call or at an empty first value vector: then the
    /// calls that had started on other threads complete and count, so
    /// `probes` and `unused_probes` can vary between runs. A panic of the
    /// oracle at a point evaluated ahead, which a call on one thread would not
    /// reach, is raised as well (see [`reconstruct`](Self::reconstruct)).
    pub fn cores(mut self, cores: usize) -> Self {
        self.settings.cores = cores;
        self
    }

    /// Set which points a [`batched`] oracle, or a per-point oracle on
    /// several [`cores`](Self::cores), evaluates before the reconstruction
    /// asks for them (default: [`Lookahead::Certain`]).
    ///
    /// The setting never changes the result of a call that returns, or the
    /// points that each function uses ([`output_stats`](Self::output_stats)),
    /// only how the points are grouped into batches, how many threads can
    /// work at once and, with [`Lookahead::Speculative`], how many are
    /// evaluated. A per-point oracle on one thread ignores it.
    pub fn lookahead(mut self, lookahead: Lookahead) -> Self {
        self.settings.lookahead = lookahead;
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
    /// to every later call of [`reconstruct`](Self::reconstruct), and to
    /// every function of [`reconstruct_multiple`](Self::reconstruct_multiple).
    /// [`output_denominator_hint`](Self::output_denominator_hint) adds a hint
    /// for one function only.
    ///
    /// The reconstruction interpolates the function times the hints, whose
    /// denominator has a lower degree, and divides the hints out again, so the
    /// result is the same as without hints (see
    /// [Denominator hints](crate::poly::reconstruction#denominator-hints)). A
    /// hint may be partial (a factor of the denominator, or a lower power),
    /// composite (a product of factors), scaled by a constant, or wrong (a
    /// factor that does not divide the denominator, or a power that is too
    /// high); a wrong hint only costs probes. The variables of `factor` are
    /// matched by name to the variables of the reconstructor, so it may use a
    /// subset of them, in any order. Its integer coefficients serve every
    /// ring: over a prime field they are reduced modulo `p`.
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
    /// that the reconstructor does not have, or has a degree above 32767 in a
    /// variable (also all hints together).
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

    /// Add a hint for one function: a guess that `factor^power` divides the
    /// denominator of function `output`, the entry `output` of the value
    /// vectors of [`reconstruct_multiple`](Self::reconstruct_multiple)
    /// (default: no hints). For [`reconstruct`](Self::reconstruct) the only
    /// function is output 0. Like
    /// [`denominator_hint`](Self::denominator_hint), this setter accumulates,
    /// and its hints apply to every later call; the function is reconstructed
    /// with the hints of `denominator_hint` and its own together. Everything
    /// that `denominator_hint` says about the hints and their result holds for
    /// these too.
    ///
    /// Each function is reconstructed times its own hints, but the choices
    /// that decide which points are sampled are made once for the whole call,
    /// so that functions with and without hints still share their oracle
    /// calls. The degree bounds are raised by the hints of every function,
    /// each bound to the largest of its raised values; the Kronecker box of
    /// the BMA methods and, over Q, their image primes follow from those
    /// bounds. And a call in which some function has hints counts as hinted:
    /// with [`PolynomialBma`](ReconstructionMethod::PolynomialBma), the
    /// functions without hints are then reconstructed as that method
    /// describes, instead of failing with `InvalidSettings`.
    ///
    /// A function with hints of a lower degree than another, or without hints,
    /// is therefore reconstructed with higher degree bounds than in a call of
    /// its own. For the rational methods that changes its points only when
    /// its degree comes close to the bounds; for the BMA methods, the larger
    /// box moves the points of their sequences. The
    /// promise of `reconstruct_multiple` that the points of a function do not
    /// depend on the other functions holds among calls in which these choices
    /// agree: adding or dropping the function whose hints raise a bound most
    /// can change the points of the others and their cost, not their results.
    ///
    /// The call fails with [`ReconstructionError::InvalidSettings`] when
    /// `output` is not below the number of functions: for `reconstruct`, when
    /// it is not 0, before the oracle is called; for `reconstruct_multiple`,
    /// when the first value vector of the oracle is shorter than `output + 1`
    /// (including an empty one), as soon as it arrives.
    pub fn output_denominator_hint<E: PositiveExponent>(
        mut self,
        output: usize,
        factor: MultivariatePolynomial<IntegerRing, E>,
        power: usize,
    ) -> Self {
        self.settings
            .output_denominator_hints
            .entry(output)
            .or_default()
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

    /// Run a session with the oracle `values` and `settings`, in the resource
    /// scope of the settings, and record its statistics. Returns the result of
    /// each output, or the error that ended the session.
    fn run_session(
        &mut self,
        values: &mut dyn session::Values,
        settings: &Settings,
    ) -> Result<Vec<Result<T>>> {
        let outcome = resources::ResourceBudget::new(settings.resource_limits)
            .run(|| self.session_outcome(values, settings));
        self.record(outcome, values.outputs(), values.log())
    }

    /// [`Self::run_session`] with the per-point `oracle` evaluated on up to
    /// `threads` worker threads, with the points of `store`, at which
    /// `answer` turns its values into answers, and the functions of each
    /// phase on up to `lanes` lanes (see `parallel.rs`). The threads run in
    /// the resource scope of the settings. Also returns the error of the
    /// oracle that ended the session, if any.
    ///
    /// # Panics
    ///
    /// When the oracle panics: the panic is raised again here, once every
    /// thread has stopped.
    fn run_session_on_threads<F, V, E>(
        &mut self,
        oracle: F,
        threads: usize,
        lanes: usize,
        store: store::Store,
        settings: &Settings,
        answer: fn(V) -> std::result::Result<store::Answer, E>,
    ) -> (Result<Vec<Result<T>>>, Option<E>)
    where
        F: FnMut(&Zp64, &[FiniteFieldElement<u64>]) -> V + Clone + Send,
        E: Send,
    {
        let (outcome, finished) =
            resources::ResourceBudget::new(settings.resource_limits).run(|| {
                parallel::run(oracle, threads, lanes, store, answer, |values| {
                    self.session_outcome(values, settings)
                })
            });
        let results = self.record(outcome, finished.outputs, finished.log);
        (results, finished.failure)
    }

    /// [`Self::run_session`] with the batch black box `black_box` of a
    /// [`batched`] oracle, called on this thread for the points of `store`,
    /// whose values `answer` turns into answers, with the functions of each
    /// phase on up to `lanes` lanes (see `store.rs`). Also returns the error
    /// of the oracle that ended the session, if any.
    ///
    /// # Panics
    ///
    /// When the black box panics, or the reconstruction on a lane: the panic
    /// is raised again here, once every lane has stopped.
    fn run_session_in_batches<V, E>(
        &mut self,
        black_box: &mut impl FnMut(&Batch<'_>) -> Vec<V>,
        lanes: usize,
        store: store::Store,
        settings: &Settings,
        answer: fn(V) -> std::result::Result<store::Answer, E>,
    ) -> (Result<Vec<Result<T>>>, Option<E>) {
        // The errors of the black box, by the index that the session keeps
        // at the failed points; the one at the point that a function used is
        // reported.
        let mut errors = Vec::new();
        let mut answers = |batch: &Batch<'_>| -> Vec<store::Answer> {
            black_box(batch)
                .into_iter()
                .map(|value| {
                    answer(value).unwrap_or_else(|error| {
                        errors.push(error);
                        store::Answer::Failed(errors.len() - 1)
                    })
                })
                .collect()
        };
        let mut values = store::BatchedOracle::new(&mut answers, store, lanes);
        let results = self.run_session(&mut values, settings);
        let failure = values.failure();
        drop(values);
        (results, failure.map(|index| errors.swap_remove(index)))
    }

    /// The outcome of a session with the oracle `values` and `settings`, in
    /// the current resource scope.
    fn session_outcome(
        &self,
        values: &mut dyn session::Values,
        settings: &Settings,
    ) -> session::Outcome<T> {
        if let Err(error) = resources::checkpoint() {
            return session::Outcome::failed(error.into());
        }
        let session = session::Session {
            variables: self.variables.clone(),
            settings,
            values,
        };
        let mut outcome = T::reconstruct_session(&self.ring, session, sealed::Token);
        if let Err(error) = resources::checkpoint() {
            outcome.results = Err(error.into());
        }
        outcome
    }

    /// Record the statistics of a session that ended with `outcome`, whose
    /// oracle told `outputs_known` outputs and made the calls of `log`.
    /// Returns the result of each output, or the error that ended the
    /// session.
    fn record(
        &mut self,
        outcome: session::Outcome<T>,
        outputs_known: Option<usize>,
        log: session::OracleLog,
    ) -> Result<Vec<Result<T>>> {
        let session::Outcome {
            mut results,
            stats: mut outputs,
            unusable_primes,
        } = outcome;
        match &results {
            // The first value vector was empty: nothing to reconstruct. The
            // first output's work before that answer belongs to no output.
            Err(Error::NoOutputs) => {
                results = Ok(Vec::new());
                outputs.clear();
            }
            // Outputs that never started did no work.
            Err(_) => {
                if let Some(count) = outputs_known {
                    outputs.resize_with(count.max(outputs.len()), Default::default);
                }
            }
            Ok(results) => debug_assert_eq!(results.len(), outputs.len()),
        }
        let mut stats = ReconstructionStats::default();
        for output in &outputs {
            stats.add_output(output);
        }
        stats.probes = log.calls;
        stats.cache_hits += log.store_hits;
        stats.used_primes = log.used_primes;
        stats.primes = stats.used_primes.len();
        stats.unusable_primes = unusable_primes;
        stats.unused_probes = log.unused;
        stats.batches = log.batches;
        self.stats = stats;
        self.output_stats = outputs;
        results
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
    /// The guesses of [`Reconstructor::output_denominator_hint`], by output
    /// and in the order given; taken out of the settings as
    /// `denominator_hints` are.
    output_denominator_hints: BTreeMap<usize, Vec<hints::RawHint>>,
    /// Some output of the call has denominator hints (set by
    /// `Settings::for_output`). The function times the hints may be a
    /// polynomial: a rational `Automatic` then probes for one (see
    /// `Context::hinted_polynomial_probe`), over Q it takes smooth image
    /// primes first, and a rational output accepts `PolynomialBma`. It is
    /// the same for all outputs, since it can change the image primes.
    hinted: bool,
    /// The call is one of [`Reconstructor::reconstruct_multiple`], whose
    /// outputs share their points: a rational `Automatic` becomes
    /// [`MULTIPLE_OUTPUT_METHOD`] (see `Settings::for_output`).
    multiple: bool,
    /// The BMA sequence of `PolynomialBma` takes turns with balanced Zippel,
    /// as for a polynomial `Automatic` (see `Context::automatic_polynomial`).
    /// Set for a rational output without hints in a call whose other outputs
    /// have some (see `Settings::for_hints`).
    bma_alternation: bool,
    /// The threads that may call the oracle at the same time, before the
    /// cap of the license.
    cores: usize,
    /// Which points are evaluated before a function asks for them. The
    /// per-point oracle on one thread sets [`Lookahead::None`], which keeps
    /// every announcement off (see `Context::ahead`), so its oracle calls are
    /// exactly the requests of the functions.
    lookahead: Lookahead,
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
            output_denominator_hints: BTreeMap::new(),
            hinted: false,
            multiple: false,
            bma_alternation: false,
            cores: 1,
            lookahead: Lookahead::Certain,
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
    /// With [`reconstruct_multiple`](Reconstructor::reconstruct_multiple), a
    /// choice per function would give the functions different points, so
    /// rational functions currently use [`BalancedZippel`](Self::BalancedZippel)
    /// instead, also when there is only one.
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
    /// a polynomial; a call of rational outputs without any hints fails with
    /// [`ReconstructionError::InvalidSettings`]. With
    /// [`reconstruct_multiple`](Reconstructor::reconstruct_multiple), a
    /// function without hints in a call where other functions have some need
    /// not be a polynomial: its BMA sequence, which has the points of the
    /// others', takes turns with balanced Zippel with the probe budgets of a
    /// polynomial output under [`Automatic`](Self::Automatic). So it is
    /// reconstructed either way; when it is not a polynomial with few terms,
    /// at the cost of balanced Zippel plus the first turn of
    /// `2 (degree bound + 1) + verification_points` samples, or about three
    /// times the cost of balanced Zippel when that is more. The field must be
    /// listed in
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

/// The work done by a call of [`Reconstructor::reconstruct`] or
/// [`Reconstructor::reconstruct_multiple`], over a prime field or summed over
/// all primes over Q: of the whole call in [`Reconstructor::stats`], and of
/// each function in [`Reconstructor::output_stats`] (see there for how they
/// add up).
///
/// `selected_methods`, `probes`, `poles`, `attempts`, `primes`, `used_primes`,
/// `unusable_primes`, `unused_probes` and `batches` are meant for users. The
/// other counters describe internal strategies and may change between
/// versions. The counters of the lifting to Q are zero over a prime field.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ReconstructionStats {
    /// The method of each reconstructed prime image, in order; for
    /// `Automatic`, the one selected. Over a prime field there is at most one
    /// per function. Over Q, images reconstructed from a learned support
    /// select no method and are omitted.
    pub selected_methods: Vec<ReconstructionMethod>,
    /// Distinct oracle calls, including poles, failed attempts and
    /// verification; over Q, the total over all primes. With a [`batched`]
    /// oracle or several [cores](Reconstructor::cores), the points evaluated,
    /// including `unused_probes`. For one
    /// function of [`Reconstructor::output_stats`], the distinct points it
    /// used, whether the oracle was called for it or not.
    pub probes: usize,
    /// Points used without a value: the oracle returned none, or a
    /// denominator hint vanishes at the point. In [`Reconstructor::stats`] of
    /// [`reconstruct_multiple`](Reconstructor::reconstruct_multiple), the sum
    /// over the functions, which can exceed `probes`.
    pub poles: usize,
    /// Attempts started, each with independent random anchors, or repeated
    /// at the same anchors with a larger degree bound; over Q, summed over the
    /// prime images.
    pub attempts: usize,
    /// The number of primes at which the oracle was called, the length of
    /// `used_primes`: one over a prime field; over Q, including verification
    /// primes, failed images and unusable primes. Zero when the settings or
    /// the field were rejected before the oracle was called.
    pub primes: usize,
    /// The primes at which the oracle was called, image and verification
    /// primes alike, in the order of their first use. Over Q, a prime that
    /// the lifting chose but did not need, because no function used a point
    /// there, is not listed.
    pub used_primes: Vec<u64>,
    /// Over Q, primes skipped because the oracle answered
    /// [`OracleValue::UnusablePrime`] there; they are included in `primes`.
    /// For one function of [`Reconstructor::output_stats`], those at which it
    /// asked for a value.
    pub unusable_primes: usize,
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
    /// Points that a [`batched`] oracle, or the threads of several
    /// [cores](Reconstructor::cores), evaluated before a function asked for
    /// them and that no function then used, because the attempt that
    /// announced them failed, a limit was reached, or the call ended with an
    /// error; included in `probes`. After an error of the whole call on
    /// several cores, the count depends on the timing of the threads. Zero
    /// for a per-point oracle on one thread and in
    /// [`Reconstructor::output_stats`].
    pub unused_probes: usize,
    /// Calls of a [`batched`] oracle; zero for a per-point oracle and in
    /// [`Reconstructor::output_stats`].
    pub batches: usize,
}

/// The reasons a reconstruction fails. `E` is the error type of a fallible
/// oracle (see [`OracleOutput`]); it is [`Infallible`] for an oracle that
/// returns an `Option`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReconstructionError<E = Infallible> {
    /// The oracle returned `Err` at a point whose value the reconstruction
    /// needed. Once the reconstruction used that value, no new call started;
    /// calls that were running on other threads were completed. A [`batched`]
    /// oracle, or one on several [cores](Reconstructor::cores), may have
    /// returned the `Err` at a point evaluated ahead, and been called at other
    /// points after that, until the reconstruction needed the value.
    Oracle(E),
    /// A RAM or elapsed-time budget was exceeded.
    ResourceLimit(ResourceLimitError),
    /// The variables, field or settings are unusable; the message says why.
    /// Detected before the oracle is called, except for an
    /// [`output_denominator_hint`](Reconstructor::output_denominator_hint)
    /// that names a function beyond those of the first value vector of
    /// [`reconstruct_multiple`](Reconstructor::reconstruct_multiple), which
    /// ends that call when the vector arrives.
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
    /// [`max_primes`](Reconstructor::max_primes), the image primes are
    /// exhausted, four consecutive prime images failed, four consecutive
    /// verification primes gave too few values to accept or reject a
    /// candidate, or the oracle answered [`OracleValue::UnusablePrime`] at
    /// [`MAX_CONSECUTIVE_UNUSABLE_PRIMES`] consecutive primes at which the
    /// function asked for a value.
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
    /// The oracle of [`Reconstructor::reconstruct_multiple`] returned value
    /// vectors of different lengths: `expected` is the length of the first
    /// vector, which sets the number of functions, and `found` that of a later
    /// one. The oracle is not called again.
    OutputCount {
        /// The number of values of the first answer.
        expected: usize,
        /// The number of values of the answer that differs.
        found: usize,
    },
    /// Over a prime field: the oracle answered
    /// [`OracleValue::UnusablePrime`]. There is no other prime to continue
    /// with, so the call ends; the oracle is not called again.
    UnusablePrime,
    /// A [`batched`] oracle returned `values` values for a batch of `points`
    /// points, of which the first `required` must be answered (see
    /// [`Batch::required`]), without an `Err` first. The oracle is not called
    /// again.
    BatchValues {
        /// The number of points of the batch.
        points: usize,
        /// The number of points that must be answered.
        required: usize,
        /// The number of values that the oracle returned.
        values: usize,
    },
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
                 no prime is left, four consecutive prime images failed, four \
                 consecutive verification primes could not check the candidate, or \
                 the oracle rejected too many consecutive primes as unusable",
            ),
            Self::DegreeLimit => f.write_str(
                "no candidate verified up to the largest allowed degree bound; \
                 the degree is too high or the oracle is not a rational function",
            ),
            Self::NoValues => {
                f.write_str("the oracle returned no value during a whole round of attempts")
            }
            Self::NotAPolynomial => f.write_str("the reconstructed function is not a polynomial"),
            Self::OutputCount { expected, found } => write!(
                f,
                "the oracle returned {found} values where it returned {expected} before"
            ),
            Self::UnusablePrime => {
                f.write_str("the oracle cannot evaluate the function modulo the given prime")
            }
            Self::BatchValues {
                points,
                required,
                values,
            } => write!(
                f,
                "the batched oracle returned {values} values for a batch of {points} points, \
                 of which {required} must be answered"
            ),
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
/// A map keyed by sample points, for the bookkeeping of the points that the
/// session evaluates ahead of the requests (see `session.rs`), which runs
/// once or more per point. The points are pseudorandom field elements, so a
/// fast hash serves; the serial entry points never fill one.
type PointMap<V> = ahash::HashMap<Box<[Element]>, V>;
/// A set of sample points (see [`PointMap`]).
type PointSet = ahash::HashSet<Box<[Element]>>;
/// The values of several outputs at one point, `None` where one has no value.
type ValueVector = Vec<Option<Element>>;
type Polynomial = MultivariatePolynomial<Zp64, u16>;
type Fraction = RationalPolynomial<Zp64, u16>;
/// The caller's oracle as one function sees it, with its error replaced by
/// [`Error::Oracle`]. Its root is the function's view of the session
/// (`session::OutputValues`); the wrappers that scale its values, such as
/// the denominator hints, are [`Mapped`] black boxes, which transform
/// values and pass the points and the announcements on unchanged.
trait BlackBox {
    /// The value at `point` modulo the prime of `field`, `None` where the
    /// function has none. `ahead` holds the points that the function has
    /// announced since its previous request (see [`Announced`]); the
    /// session takes them over and leaves it empty.
    fn value(
        &mut self,
        field: &Zp64,
        point: &[Element],
        ahead: &mut Vec<Announced>,
    ) -> Result<Option<Element>>;

    /// Hand the points in `ahead`, announced at the prime of `field`, to the
    /// session without a request (see `session::Values::post`).
    fn post(&mut self, field: &Zp64, ahead: &mut Vec<Announced>);
}

impl<B: BlackBox + ?Sized> BlackBox for &mut B {
    fn value(
        &mut self,
        field: &Zp64,
        point: &[Element],
        ahead: &mut Vec<Announced>,
    ) -> Result<Option<Element>> {
        (**self).value(field, point, ahead)
    }

    fn post(&mut self, field: &Zp64, ahead: &mut Vec<Announced>) {
        (**self).post(field, ahead);
    }
}

/// The black box `inner` with its value `v` at a point `p` replaced by
/// `map(field, p, v)`.
struct Mapped<B, M> {
    inner: B,
    map: M,
}

impl<B, M> Mapped<B, M>
where
    B: BlackBox,
    M: FnMut(&Zp64, &[Element], Option<Element>) -> Option<Element>,
{
    fn new(inner: B, map: M) -> Self {
        Self { inner, map }
    }
}

impl<B, M> BlackBox for Mapped<B, M>
where
    B: BlackBox,
    M: FnMut(&Zp64, &[Element], Option<Element>) -> Option<Element>,
{
    fn value(
        &mut self,
        field: &Zp64,
        point: &[Element],
        ahead: &mut Vec<Announced>,
    ) -> Result<Option<Element>> {
        let value = self.inner.value(field, point, ahead)?;
        Ok((self.map)(field, point, value))
    }

    fn post(&mut self, field: &Zp64, ahead: &mut Vec<Announced>) {
        self.inner.post(field, ahead);
    }
}

/// A point at which a function will or may ask for the value, announced
/// before it does so that the session can evaluate it ahead, together with
/// the other points of the prime. The coordinates of a point never depend on
/// oracle values (see `keys.rs`), so a function knows them in advance.
#[derive(Clone, Debug)]
struct Announced {
    /// The point, in the caller's variable order.
    point: Box<[Element]>,
    /// [`Priority::Certain`] or [`Priority::Speculative`]: a function waits
    /// only for the point that it requests.
    priority: Priority,
}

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
    UnusablePrime,
    OutputCount {
        expected: usize,
        found: usize,
    },
    /// The first value vector of the oracle of several outputs was empty.
    /// The session ends with no outputs, which is not a failure.
    NoOutputs,
    /// [`Reconstructor::output_denominator_hint`] named `output`, but the
    /// session has only `outputs` outputs. Invalid settings, which over
    /// several outputs show only once the oracle has told their number, so
    /// they end the session like an oracle error.
    HintedOutput {
        output: usize,
        outputs: usize,
    },
    /// A batched oracle returned a number of values outside
    /// `required..=points` for a batch, without an error first (see
    /// [`ReconstructionError::BatchValues`]).
    BatchValues {
        points: usize,
        required: usize,
        values: usize,
    },
    /// A thread of the session panicked, or on several lanes a lower output
    /// ended the session (see `Store::fail_from`): this output stops. Never
    /// reported: the panic is raised again on the calling thread first, and
    /// the error of the lower output is the error of the session.
    Stopped,
}

impl Error {
    /// Whether another attempt with fresh random anchors may succeed.
    fn is_retryable(&self) -> bool {
        matches!(self, Self::Unlucky)
    }

    /// Whether the error ends the whole call, not only the reconstruction of
    /// the output that met it: the oracle failed or answered inconsistently
    /// and must not be called again, there is nothing to reconstruct, a hint
    /// names an output that does not exist, or the resource budget, which all
    /// outputs share, is exhausted.
    fn ends_session(&self) -> bool {
        // An unusable prime ends every output's work at that prime; over Q
        // the round driver catches it and moves on to the next prime.
        matches!(
            self,
            Self::Oracle
                | Self::ResourceLimit(_)
                | Self::UnusablePrime
                | Self::OutputCount { .. }
                | Self::NoOutputs
                | Self::HintedOutput { .. }
                | Self::BatchValues { .. }
                | Self::Stopped
        )
    }

    /// The public error of one output of a session that did not end as a
    /// whole: errors that end the session are never the error of one output.
    fn into_output_error(self) -> ReconstructionError {
        debug_assert!(!self.ends_session(), "{self:?} ends the session");
        self.into_public(&mut None)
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
            Self::UnusablePrime => ReconstructionError::UnusablePrime,
            Self::OutputCount { expected, found } => {
                ReconstructionError::OutputCount { expected, found }
            }
            Self::NoOutputs => unreachable!("a session without outputs succeeds"),
            Self::HintedOutput { output, outputs } => {
                ReconstructionError::InvalidSettings(format!(
                    "output_denominator_hint names output {output}, but the call has {outputs} \
                     function{}",
                    if outputs == 1 { "" } else { "s" }
                ))
            }
            Self::BatchValues {
                points,
                required,
                values,
            } => ReconstructionError::BatchValues {
                points,
                required,
                values,
            },
            Self::Stopped => {
                unreachable!("a panic, or the error of a lower output, is reported first")
            }
        }
    }
}

impl From<ResourceLimitError> for Error {
    fn from(error: ResourceLimitError) -> Self {
        Self::ResourceLimit(error)
    }
}

type Result<T> = std::result::Result<T, Error>;
