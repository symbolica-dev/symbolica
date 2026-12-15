//! Reconstruction of multivariate rational functions and polynomials from their
//! values.
//!
//! Given only a way to evaluate an unknown rational function
//! `f(x_1, ..., x_n) = N(x) / D(x)` at points modulo a prime (a *black box* or
//! *oracle*), this module recovers the polynomials `N` and `D`. No degrees or
//! monomial supports need to be known. Use it when `f` is expensive or
//! impossible to compute symbolically but cheap to evaluate modulo a prime, for
//! example the solution of a linear system whose entries depend on parameters,
//! or the coefficients of an integration-by-parts reduction. The cost is
//! counted in oracle calls (*probes*); it grows with the number of terms and the
//! degrees of `N` and `D`, not with the size of the intermediate expressions
//! inside the oracle.
//!
//! The type of the result selects what is reconstructed, and the ring argument
//! selects the coefficients:
//!
//! | Output | Ring | Reconstructs |
//! |---|---|---|
//! | [`RationalPolynomial<Zp64, E>`](RationalPolynomial) | a prime field [`Zp64`] | `f` over `Z_p` |
//! | [`RationalPolynomial<IntegerRing, E>`](RationalPolynomial) | [`Z`](const@crate::domains::integer::Z) | `f` over Q, with numerator and denominator in `Z[x]` |
//! | [`FactorizedRationalPolynomial<R, E>`](FactorizedRationalPolynomial) | `Zp64` or `Z` | as `RationalPolynomial`, with a factorized denominator |
//! | [`MultivariatePolynomial<Zp64, E>`](MultivariatePolynomial) | a prime field `Zp64` | a polynomial `f` over `Z_p` |
//! | [`MultivariatePolynomial<RationalField, E>`](MultivariatePolynomial) | [`Q`](const@crate::domains::rational::Q) | a polynomial `f` over Q |
//! | [`Rational`] | `Q` | a number over Q, without variables (see [Rational numbers](#rational-numbers)) |
//!
//! Over `Z_p` the function is reconstructed in that field. Over Q it is
//! reconstructed modulo several primes, the images are combined by Chinese
//! remaindering, and each coefficient is recovered by rational number
//! reconstruction \[6\]. The exponent type `E` of the result (`u8`, `u16` or
//! `u32`) is usually given by a type annotation, as for
//! [`to_rational_polynomial`](crate::atom::AtomCore::to_rational_polynomial).
//!
//! Each of these types has an associated function
//! `reconstruct(ring, variables, oracle)` that uses the default settings, such
//! as [`RationalPolynomial::reconstruct`]. The variables are given as for
//! [`to_polynomial`](crate::atom::AtomCore::to_polynomial): as
//! `symbol!("x", "y")`, an array such as `[x, y]`, a `Vec`, or an
//! `Arc<Vec<PolyVariable>>` that is shared with other polynomials (see
//! [`Reconstructor::new`]). Here for
//! `f = (x^2/3 + 5y) / (xy - 7)` over Q, from an oracle that evaluates it
//! modulo whichever prime the reconstruction asks for:
//!
//! ```
//! use symbolica::prelude::*;
//!
//! let vars = symbol!("x", "y");
//! let r: RationalPolynomial<IntegerRing, u16> = RationalPolynomial::reconstruct(&Z, vars, |field, p| {
//!     let num = arith!(field, &(&p[0] ^ 2) / &3 + 5 * p[1]);
//!     let den = arith!(field, p[0] * p[1] - 7);
//!     // `None` marks a point where the function has no value.
//!     (!field.is_zero(&den)).then(|| field.div(&num, &den))
//! })?;
//! let expected: RationalPolynomial<_, u16> =
//!     parse!("(x^2/3+5*y)/(x*y-7)").to_rational_polynomial(&Q, &Z, vars);
//! assert_eq!(r, expected);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! A [`Reconstructor`] holds the ring, the variables and the settings, and
//! reports the work of its last call (see [Statistics](#statistics)). Its
//! output type is usually inferred from a type annotation that names only the
//! kind of output and the exponent type, since the ring argument determines the
//! coefficients:
//!
//! - `let f: RationalPolynomial<_, u16> = Reconstructor::new(&Z, vars).seed(7).reconstruct(oracle)?;`
//! - `let mut reconstructor = RationalPolynomial::<_, u16>::reconstructor(&Z, vars);`
//!   with the associated function `reconstructor` of the output type, see
//!   [`RationalPolynomial::reconstructor`].
//!
//! It starts with the default settings, which suit most inputs; each setter
//! documents its default. They choose the method
//! ([`method`](Reconstructor::method), see
//! [Choosing a method](#choosing-a-method)), the confidence
//! ([`verification_points`](Reconstructor::verification_points)), the random
//! samples ([`seed`](Reconstructor::seed)), the degree search
//! ([`initial_degree_bound`](Reconstructor::initial_degree_bound),
//! [`max_degree`](Reconstructor::max_degree) and, for the BMA methods,
//! [`bma_degree_bounds`](Reconstructor::bma_degree_bounds)), limits on the work
//! (see [Limits and errors](#limits-and-errors)), known factors of the
//! denominator (see [Denominator hints](#denominator-hints)) and how the oracle
//! is evaluated (see [Multi-core evaluation](#multi-core-evaluation)).
//! [`degree_race`](Reconstructor::degree_race) (on by default) saves probes
//! when numerator and denominator degrees differ a lot.
//! [`degree_race_limit`](Reconstructor::degree_race_limit) optionally caps
//! the smaller degree searched by that shortcut. One reconstructor
//! serves any number of calls, each with its own oracle.
//!
//! # The oracle
//!
//! The oracle is a closure `FnMut(&Zp64, &[FiniteFieldElement<u64>]) -> O` that
//! is also `Clone + Send`. It receives a prime field and a point with one
//! coordinate per entry of `variables`, in the same order, and returns the
//! value of `f` at that point as an element of the same field. Convert between
//! integers and field elements with
//! [`Zp64::to_element`](crate::domains::finite_field::FiniteFieldCore::to_element)
//! and
//! [`Zp64::from_element`](crate::domains::finite_field::FiniteFieldCore::from_element).
//! The value `O` takes one of these forms (see
//! [`OracleOutput`]):
//!
//! - `Option<FiniteFieldElement<u64>>`: the value, or `None` where `f` has no
//!   value, at a pole or where the value cannot be computed (for example a
//!   singular matrix). Such points are skipped, so they must be the exception.
//! - An [`OracleValue`]: `Value`, `Unusable` (the same as `None`), or
//!   `UnusablePrime` where no point of this prime can be evaluated, for example
//!   because an input has a pole modulo `p`. Over Q that prime is then skipped;
//!   over `Z_p` the call fails with [`ReconstructionError::UnusablePrime`].
//! - `Result<V, E>` with either of these `V`, for an oracle that can fail:
//!   `Err(e)` ends the call with
//!   [`ReconstructionError::Oracle(e)`](ReconstructionError::Oracle). For the
//!   other forms the error type is [`Infallible`]. A closure that never returns
//!   an `Ok` value must name its value type, as in `Err::<Option<_>, _>(error)`,
//!   since the `Result` can hold either value form.
//!
//! [`reconstruct_multiple`](Reconstructor::reconstruct_multiple) takes vectors
//! of values (see [Several functions at once](#several-functions-at-once)), and
//! [`BlackBox::batched`] wraps a black box that evaluates whole batches of
//! points (see [Multi-core evaluation](#multi-core-evaluation)). The
//! reconstruction relies on these rules:
//!
//! - The value depends only on the prime and the point, never on the points
//!   evaluated before, the order of the calls or the thread. Over Q the oracle
//!   returns `f mod p` for the same `f` at every prime. At a prime that divides
//!   the denominator of a coefficient of `f`, `f mod p` does not exist: return
//!   `None` at every point, or `UnusablePrime`, after which the prime is
//!   skipped.
//! - The primes come one at a time. Once the oracle has been called at a new
//!   prime, it is never called at an earlier one again, and on several threads
//!   it sees a point of the next prime only after every call at the previous
//!   one has returned, except for a [`Rational`] output, whose plain closure
//!   is called at up to `cores` primes at once, each prime once, in the order
//!   of the sequence (see [Rational numbers](#rational-numbers)). So it can
//!   prepare data once per prime, such as its
//!   inputs modulo `p`, and keep only that of the current prime;
//!   [`BlackBox::with_state`] does this once for all threads (see
//!   [Black boxes](#black-boxes)). Over `Z_p` there is one prime. Over Q
//!   the images use the consecutive primes above 2^61, except where they
//!   come from [`SMOOTH_PRIMES`], largest first: for the BMA methods, and
//!   for [`Automatic`](ReconstructionMethod::Automatic) when the largest
//!   smooth prime holds the Kronecker box of the starting degree bound, with a
//!   polynomial output or with [denominator hints](#denominator-hints) (which
//!   go on with the primes above 2^61 once the smooth ones are used; with
//!   [`reconstruct_multiple`](Reconstructor::reconstruct_multiple), rational
//!   outputs use `BalancedZippel` and so take no smooth primes). The
//!   dedicated verification primes exceed 2^62 and are outside the image
//!   sequence. In multiple reconstruction, another output's image prime
//!   above 2^61 can also serve as a verification prime.
//! - The oracle is called at most once per point and prime. Most coordinates
//!   are nonzero: powers of random field elements, or geometric sequences for
//!   the BMA methods. The Cuyt–Lee methods (and
//!   [`Automatic`](ReconstructionMethod::Automatic), which can select one) also
//!   evaluate at the origin and at points with zero coordinates; an oracle that
//!   is undefined there must return `None`.
//! - An `Err` ends the call once the reconstruction needs the value at its
//!   point, and no oracle call starts after that. With the default single
//!   [core](Reconstructor::cores) that is at once; an `Err` at a point
//!   evaluated ahead that is never used is ignored (see
//!   [Multi-core evaluation](#multi-core-evaluation)).
//!
//! The oracle is `Clone + Send` so that several threads can evaluate it, each
//! with a clone of its own (see [`cores`](Reconstructor::cores)). On one core
//! it is called on the calling thread and never cloned, but the bounds apply
//! all the same. A closure that borrows its data (the polynomials it evaluates,
//! a matrix) meets them when the data is `Sync`, and one that owns its data
//! when the data is `Clone + Send`; the error type of a fallible oracle must be
//! `Send` as well. State goes where it fits:
//!
//! - Scratch space and caches that only make the oracle faster, such as the
//!   buffers of an
//!   [`ExpressionEvaluator`](crate::evaluate::ExpressionEvaluator) or a cache
//!   of rows, belong to the closure: each clone then keeps its own.
//! - Data that depends only on the prime and is only read afterwards, such as
//!   the inputs modulo the current prime or rules built for it, belongs in
//!   the state of [`BlackBox::with_state`]: its setup prepares it once per
//!   prime, and all threads share it (see [Black boxes](#black-boxes)). Kept
//!   in the closure instead, each clone prepares its own copy, which costs up
//!   to `cores` times the time and memory. An object that changes while it
//!   evaluates, such as an
//!   [`ExpressionEvaluator`](crate::evaluate::ExpressionEvaluator), whose
//!   `evaluate` takes `&mut self`, is prepared in the state once and copied
//!   from it by each clone (see [`WithState::points`]).
//! - State that all calls share, such as a count of the calls, a log of the
//!   points or a cache that every clone fills, goes behind a shared reference
//!   to an atomic integer or a [`Mutex`], not behind a `&mut`, an `Rc` or a
//!   `RefCell`. ([`stats`](Reconstructor::stats) counts the calls already.)
//! - A black box that is not `Clone`, or that needs `&mut` access to data of
//!   the caller, is borrowed through a `&Mutex`, as in
//!   `|field, point| black_box.lock().unwrap().evaluate(field, point)`. Its
//!   calls then take turns, also on several cores. An oracle passed as
//!   `&mut f`, or a closure that mutably borrows local state such as a cache,
//!   is not `Clone` and does not compile, even on one core: move the state
//!   into the closure (each clone then has its own) or borrow it through a
//!   `&Mutex`.
//! - State that decides values must not depend on the points that a clone has
//!   seen: each clone sees only some of the points, in an order that depends
//!   on the timing. A black box that fixes the pivots of its elimination at the
//!   first point of a prime, for example, and rejects later points with other
//!   pivots, must fix them before the call, or from the prime alone, for
//!   example from one sample evaluation in the setup of
//!   [`BlackBox::with_state`]. Otherwise the points that each
//!   function uses, and even its result, can differ between runs and from
//!   `cores(1)`: the guarantees of
//!   [Multi-core evaluation](#multi-core-evaluation) hold only for an oracle
//!   that follows these rules.
//!
//! A black box that solves a linear system at each point with a buffer that it
//! reuses through `&mut self`, owned by the closure or borrowed through a
//! mutex:
//!
//! ```
//! use std::sync::Mutex;
//! use symbolica::prelude::*;
//!
//! type Element = FiniteFieldElement<u64>;
//!
//! /// Solves `(x + y) u_0 = 1` and `u_1 = x u_0 - y`.
//! #[derive(Clone, Default)]
//! struct Solver {
//!     buffer: Vec<Element>,
//! }
//!
//! impl Solver {
//!     fn solve(&mut self, field: &Zp64, point: &[Element]) -> Option<Vec<Option<Element>>> {
//!         self.buffer.clear();
//!         self.buffer.push(field.add(&point[0], &point[1]));
//!         // A singular system: no unknown has a value at this point.
//!         let u0 = (!field.is_zero(&self.buffer[0])).then(|| field.inv(&self.buffer[0]))?;
//!         Some(vec![Some(u0), Some(arith!(field, point[0] * u0 - point[1]))])
//!     }
//! }
//!
//! let vars = symbol!("x", "y");
//! let mut reconstructor = RationalPolynomial::<_, u16>::reconstructor(&Z, vars).cores(4);
//!
//! // Each thread clones the solver of the closure.
//! let mut solver = Solver::default();
//! let owned = reconstructor.reconstruct_multiple(move |field, point| solver.solve(field, point))?;
//!
//! // One solver for all threads, which take turns.
//! let shared = Mutex::new(Solver::default());
//! let borrowed =
//!     reconstructor.reconstruct_multiple(|field, point| shared.lock().unwrap().solve(field, point))?;
//! assert_eq!(owned, borrowed);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Black boxes
//!
//! A black box takes one of three forms, which the reconstruction tells apart
//! by the type of the closure's value (see [`BlackBox`]):
//!
//! - A plain closure `|field, point| ...`, as above: the default. Use it when
//!   the work at a point is all there is, or when what the closure prepares
//!   does not depend on the prime, or is cheap to keep in each clone.
//! - [`BlackBox::with_state`]`(setup).points(eval)`: a setup that prepares a
//!   state once per prime, and a closure `|state, field, point| ...` that
//!   evaluates one point with it. Use it when part of the work depends only
//!   on the prime and costs time or memory: the inputs reduced modulo `p`, a
//!   factorization, rules built for `p`, pivots fixed from a sample point, or
//!   an evaluator built for `p` that each thread copies (see
//!   [`WithState::points`]). The setup runs once per prime, on one thread,
//!   before any point of that prime is evaluated, and all threads share its
//!   state, which is dropped when the next prime starts. The setup can also
//!   declare a prime unusable (`None`), so that the black box is not called
//!   at that prime, or fail.
//! - [`BlackBox::batched`]`(|batch| ...)`, or
//!   [`BlackBox::with_state`]`(setup).batched(|state, batch| ...)` with a
//!   state: a black box that evaluates a whole [`Batch`] of points per call,
//!   on the calling thread. Use it when the black box evaluates many points
//!   at once better than one at a time: on a GPU, in a process pool or on a
//!   cluster, or with work shared between the points of a batch (see
//!   [Multi-core evaluation](#multi-core-evaluation)).
//!
//! Pass the closure that `BlackBox::batched`, `points` or `batched` returns
//! to the reconstruction as it is. The reconstruction calls it only once, with
//! a placeholder field and an empty point, to take the black box out of its
//! value, so a closure that wraps it, to log or check the points, never sees
//! a point: put such code into the setup or the black box. Code that builds a
//! black box in one place for a call in another can return the [`WithState`],
//! as in `-> WithState<impl FnMut(&Zp64) -> Option<S> + Send, Option<S>>`,
//! and call `points` or `batched` at the call, since the type of the closure
//! that they return cannot be named in a return type.
//!
//! All forms give the same results, and every function uses the same points,
//! whatever the form and the number of cores; a state changes neither, since
//! it is a function of the prime. A black box of an application that already
//! splits its work into a part per prime and a part per point, such as
//! `at_prime(prime) -> Option<PrimeBox>` and `PrimeBox::probe(point)`, maps
//! onto `with_state` directly:
//!
//! ```
//! use symbolica::{
//!     domains::finite_field::ToFiniteField, poly::reconstruction::BlackBox, prelude::*,
//! };
//!
//! type Element = FiniteFieldElement<u64>;
//!
//! /// The linear system `[[x + a, 1], [1, y + b]] u = (1, 0)`, whose
//! /// coefficients are large integers.
//! struct System {
//!     a: Integer,
//!     b: Integer,
//! }
//!
//! /// The system modulo one prime.
//! struct PrimeSystem {
//!     a: Element,
//!     b: Element,
//! }
//!
//! impl System {
//!     /// The system modulo the prime of `field`, or `None` where it cannot be
//!     /// used, for example where a denominator of its data vanishes.
//!     fn at_prime(&self, field: &Zp64) -> Option<PrimeSystem> {
//!         Some(PrimeSystem { a: self.a.to_finite_field(field), b: self.b.to_finite_field(field) })
//!     }
//! }
//!
//! impl PrimeSystem {
//!     /// The unknowns at `point`, or `None` where the matrix is singular,
//!     /// with `rows` as scratch space.
//!     fn probe(
//!         &self,
//!         field: &Zp64,
//!         point: &[Element],
//!         rows: &mut Vec<Element>,
//!     ) -> Option<Vec<Option<Element>>> {
//!         rows.clear();
//!         rows.extend([field.add(&point[0], &self.a), field.add(&point[1], &self.b)]);
//!         let (m00, m11) = (&rows[0], &rows[1]);
//!         let det = arith!(field, m00 * m11 - 1);
//!         let inverse = (!field.is_zero(&det)).then(|| field.inv(&det))?;
//!         Some(vec![Some(field.mul(m11, &inverse)), Some(field.neg(&inverse))])
//!     }
//! }
//!
//! let system = System { a: Integer::from(12345678901234567890u64), b: Integer::from(3u64) };
//! let vars = symbol!("x", "y");
//! let mut reconstructor = RationalPolynomial::<_, u16>::reconstructor(&Z, vars).cores(4);
//!
//! // One point at a time, on four threads that share the system of each prime.
//! // Each thread clones the closure, and so has rows of its own.
//! let mut rows = Vec::new();
//! let results = reconstructor.reconstruct_multiple(
//!     BlackBox::with_state(|field| system.at_prime(field))
//!         .points(move |modp, field, point| modp.probe(field, point, &mut rows)),
//! )?;
//! // In batches, with the same system per prime.
//! let mut rows = Vec::new();
//! let in_batches = reconstructor.reconstruct_multiple(
//!     BlackBox::with_state(|field| system.at_prime(field)).batched(|modp, batch| {
//!         let field = batch.field();
//!         batch.points().map(|point| modp.probe(field, point, &mut rows)).collect::<Vec<_>>()
//!     }),
//! )?;
//! assert_eq!(results, in_batches);
//! let expected: RationalPolynomial<_, u16> = parse!("-1/((x+12345678901234567890)*(y+3)-1)")
//!     .to_rational_polynomial(&Q, &Z, vars);
//! assert_eq!(results[1], Ok(expected));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Several functions at once
//!
//! Functions that one computation produces together, such as the unknowns of
//! one linear system or the coefficients of one reduction, are reconstructed by
//! [`Reconstructor::reconstruct_multiple`]. Its oracle returns the values of all
//! functions at a point as a vector, with `None` for a function that has no
//! value there, or `None` instead of the vector where none has one (see
//! [`OracleValues`] for all forms). The length of the first vector is the number
//! of functions; a later vector of another length ends the call with
//! [`OutputCount`](ReconstructionError::OutputCount).
//!
//! The oracle is called once per point and prime for all the functions that
//! need the point, so a black box that caches its results to serve separate
//! calls for each function needs no cache here. Functions reconstructed with
//! the same settings request largely the same points: for families of rational
//! functions like the coefficients of an integration-by-parts reduction, a
//! call typically makes 1 to 1.4 times the oracle calls of its costliest
//! function alone, a small fraction of those of separate calls. So the method
//! is the same for all functions: [`Automatic`](ReconstructionMethod::Automatic)
//! becomes [`BalancedZippel`](ReconstructionMethod::BalancedZippel) for
//! rational functions, which needed fewer oracle calls than `CuytLee` on every
//! family measured, while polynomial outputs keep `Automatic`. Over Q the
//! functions share primes in rounds. By default, a candidate can be
//! [checked at the next image prime](Reconstructor::verify_on_image_primes)
//! needed by another function, saving a prime setup and often the probes too.
//!
//! The call returns one result per function, in order. A function that fails
//! with an error of its own (`DegreeLimit`, `NoValues`, `PrimeLimit`, `BadPrimeLimit`,
//! `NotAPolynomial`, `ProbeLimit` or `AttemptLimit`) has it as its result and
//! does not stop the others, and so has a function that a
//! [progress callback](#progress-and-early-results) stopped (`Stopped`). An
//! error of the whole call ends it for all functions, such as an oracle `Err` at a point that a function uses, a
//! vector of another length, `UnusablePrime` over `Z_p`, an interrupt or the time limit.
//!
//! Opt in to [`shared_denominator_group`](Reconstructor::shared_denominator_group)
//! to use other functions at the same points for univariate interpolation.
//! Changing the set or order of functions can change the primes, points and
//! cost per function. [`output_stats`](Reconstructor::output_stats) reports
//! the work each function did in this call. [`stats`](Reconstructor::stats)
//! counts shared evaluations once.
//! [`max_probes`](Reconstructor::max_probes) and
//! [`max_attempts`](Reconstructor::max_attempts) limit each function by itself,
//! and [`output_denominator_hint`](Reconstructor::output_denominator_hint)
//! passes known denominator factors of one function. The values of the current
//! prime are kept until every function has read them; see
//! `reconstruct_multiple` for the memory that takes, and for the details.
//!
//! ```
//! use symbolica::{poly::reconstruction::ReconstructionError, prelude::*};
//!
//! let field = Zp64::new(2_305_843_009_213_693_951); // 2^61 - 1
//! let vars = symbol!("x", "y");
//! // The denominator of the third function is known.
//! let hint: MultivariatePolynomial<IntegerRing, u16> = parse!("x+y+1").to_polynomial(&Z, vars);
//! let mut reconstructor = RationalPolynomial::<_, u16>::reconstructor(&field, vars)
//!     .max_degree(20)
//!     .output_denominator_hint(2, hint, 2);
//! // 1 / (x + y + 1), x^40 / (x + y + 1), whose degree exceeds the cap, and
//! // y / (x + y + 1)^2, from one evaluation per point.
//! let results = reconstructor.reconstruct_multiple(|field, p| {
//!     let d = arith!(field, p[0] + p[1] + 1);
//!     let inverse = (!field.is_zero(&d)).then(|| field.inv(&d))?;
//!     Some(vec![
//!         Some(inverse),
//!         Some(arith!(field, &p[0] ^ 40 * inverse)),
//!         Some(arith!(field, p[1] * &inverse ^ 2)),
//!     ])
//! })?;
//! let expected: RationalPolynomial<_, u16> =
//!     parse!("y/(x+y+1)^2").to_rational_polynomial(&field, &field, vars);
//! assert_eq!(results[2].as_ref(), Ok(&expected));
//! // The second function fails alone.
//! assert!(results[0].is_ok());
//! assert!(matches!(results[1], Err(ReconstructionError::DegreeLimit)));
//! // A shared point counts once for the call and once for each user of it.
//! let total: usize = reconstructor.output_stats().iter().map(|s| s.probes).sum();
//! assert!(reconstructor.stats().probes < total);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Rational numbers
//!
//! A [`Rational`] output reconstructs one number over Q from its values
//! modulo primes: a black box that computes a number at a fixed rational
//! point, such as a determinant, the value of a function or the coefficients
//! of a reduction at that point, possibly many numbers at once. A number has
//! no variables. With the [prelude](crate::prelude),
//! `Rational::reconstruct(oracle)` and `Rational::reconstructor()` come from
//! [`RationalReconstruction`]:
//!
//! ```
//! use symbolica::prelude::*;
//!
//! // 22/7 - 1/3, from a black box that computes it modulo any prime.
//! let r = Rational::reconstruct(|field, _| {
//!     Some(arith!(field, &22 / &7 - &1 / &3))
//! })?;
//! assert_eq!(r, (59, 21));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! The oracle is the usual closure `|field, point|` in any form of
//! [`OracleOutput`] and [`BlackBox`]. Its point is empty, or the point of
//! [`sample_point`](Reconstructor::sample_point) modulo the prime, which
//! turns the black box of a function into one of its value at that point. A
//! [`Reconstructor<Rational>`](Reconstructor) takes the settings of every
//! reconstructor, and its
//! [`reconstruct_multiple`](Reconstructor::reconstruct_multiple)
//! reconstructs several numbers from vectors of values, one entry per number.
//!
//! There is nothing to interpolate, so the values are lifted directly. The
//! oracle is called once per prime, at the consecutive primes above 2^61,
//! without those that divide a denominator of the sample point. A candidate
//! is accepted after [`verification_primes`](Reconstructor::verification_primes)
//! agreements. If there is no candidate or the value refutes it, the value
//! joins the earlier images by Chinese remaindering, and maximal quotient
//! rational reconstruction \[6\] gives the next candidate. A number that
//! needs `k` images normally costs `k + verification_primes` calls. With
//! the default settings this is two for zero and small numbers, and about
//! one more per 61 bits of
//! `|numerator| · denominator`. With several numbers, each value vector
//! serves all of them, so the call makes the calls of its costliest number,
//! and each number has the result and the
//! [`output_stats`](Reconstructor::output_stats) of a call of its own.
//!
//! The settings of the interpolation do not apply: the method, the degree
//! settings, `max_attempts`, `degree_race` and `degree_race_limit` are ignored
//! (but checked for their ranges), and so are [`seed`](Reconstructor::seed), since the primes
//! are fixed and nothing is random, and
//! [`verification_points`](Reconstructor::verification_points), since the
//! check uses one value per verification prime (see
//! [Results and guarantees](#results-and-guarantees)). Variables and
//! denominator hints give [`InvalidSettings`](ReconstructionError::InvalidSettings).
//! A number ends with its result, with [`PrimeLimit`](ReconstructionError::PrimeLimit)
//! after 4 primes in a row without a value, after
//! [`MAX_CONSECUTIVE_UNUSABLE_PRIMES`] unusable primes in a row or at
//! [`max_primes`](Reconstructor::max_primes), with
//! [`ProbeLimit`](ReconstructionError::ProbeLimit) once it has read
//! [`max_probes`](Reconstructor::max_probes) primes, or with an error of the
//! whole call, such as an oracle `Err` at a prime that it reads. With
//! [bad prime recovery](Reconstructor::max_bad_primes), a verified candidate
//! can also yield [`BadPrimeLimit`](ReconstructionError::BadPrimeLimit).
//! Set `max_primes` or a time limit for a call that must end.
//!
//! A number has one point per prime, so [`cores(n)`](Reconstructor::cores)
//! evaluates a plain closure at up to `n` primes at once, each on a worker
//! thread with a clone of the oracle, in the order of the sequence. The
//! [`lookahead`](Reconstructor::lookahead) decides which primes, for a number
//! that `J` calls reconstruct on one core:
//!
//! - [`Lookahead::Certain`] (default): windows of `n` primes; the next window
//!   starts when the reconstruction reads its first prime. `n · ⌈J/n⌉`
//!   calls, in `⌈J/n⌉` rounds of calls.
//! - [`Lookahead::Speculative`]: a rolling window: before it reads a prime,
//!   the reconstruction hands over the `n - 1` after it as well, so that a
//!   slow call holds back no other. `J + n - 1` calls.
//! - [`Lookahead::None`]: one prime at a time, `J` calls.
//!
//! The windows end at `max_primes` and at `max_probes`, so neither limit is
//! exceeded on several cores. Every prime handed over is evaluated,
//! also after an oracle `Err`, and which primes are handed over follows from
//! the values read, so unlike for functions every lookahead is deterministic:
//! `probes`, `used_primes` and `unused_probes` depend on the cores and the
//! lookahead, with timing affecting them only on timeout or interruption. The
//! result, the error and `output_stats` are those of one core. A
//! [`BlackBox::with_state`] black box runs one prime at a time, so that one
//! state is alive at a time: its setup may be the whole computation, with
//! threads of its own. A batched black box receives one point, of one prime,
//! per batch.
//!
//! Several numbers on four cores, and a batched black box:
//!
//! ```
//! use symbolica::{poly::reconstruction::BlackBox, prelude::*};
//!
//! let mut reconstructor = Rational::reconstructor().cores(4).max_primes(64);
//! let numbers = reconstructor.reconstruct_multiple(|field, _| {
//!     vec![Some(arith!(field, &1 / &3)), Some(arith!(field, -(&5 / &2)))]
//! })?;
//! assert_eq!(numbers[0], Ok((1, 3).into()));
//! assert_eq!(numbers[1], Ok((-5, 2).into()));
//! // An image and a check for each number, whatever the cores.
//! assert_eq!(reconstructor.output_stats()[1].probes, 2);
//!
//! // 2^-100, from a black box that evaluates batches, here of one point.
//! let r = Rational::reconstruct(BlackBox::batched(|batch| {
//!     let field = batch.field();
//!     let value = arith!(field, &1 / &(&2 ^ 100));
//!     batch.points().map(|_| Some(value)).collect::<Vec<_>>()
//! }))?;
//! assert_eq!(r, Rational::from((Integer::one(), Integer::from(2).pow(100))));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! [`sample_point`](Reconstructor::sample_point) shows a black box with a
//! state.
//!
//! # Choosing a method
//!
//! | Method | Prime | Use when |
//! |---|---|---|
//! | [`Automatic`](ReconstructionMethod::Automatic) (default) | any | You know nothing about `f`. For a rational function, each attempt probes a few univariate slices and selects `BalancedZippel`, `BalancedZippelSeparated` or `CuytLeePruned`; with [`reconstruct_multiple`](Reconstructor::reconstruct_multiple), rational functions use `BalancedZippel`, so that they share their points. For a polynomial, it alternates `PolynomialBma` with `BalancedZippel` where the field and degree bound allow it, and uses `BalancedZippel` otherwise. |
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
//! use symbolica::prelude::*;
//!
//! let field = Zp64::new(2_305_843_009_213_693_951); // 2^61 - 1
//! let num: MultivariatePolynomial<_, u16> =
//!     parse!("x^3+2*y").to_polynomial(&field, symbol!("x", "y"));
//! // The variables of `num`, an `Arc` that the other polynomials and the
//! // reconstructors share instead of copying the list.
//! let vars = num.variables().clone();
//! let den: MultivariatePolynomial<_, u16> =
//!     parse!("(x+y+1)^6*(x*y+3)").to_polynomial(&field, &vars);
//! let oracle = |field: &Zp64, point: &[FiniteFieldElement<u64>]| {
//!     let d = den.replace_all(point);
//!     (!field.is_zero(&d)).then(|| field.div(&num.replace_all(point), &d))
//! };
//!
//! // A guess with integer coefficients: (x + y + 1)^6 divides the denominator.
//! let hint: MultivariatePolynomial<IntegerRing, u16> =
//!     parse!("x+y+1").to_polynomial(&Z, &vars);
//! let mut hinted =
//!     RationalPolynomial::<_, u16>::reconstructor(&field, &vars).denominator_hint(hint, 6);
//! let r = hinted.reconstruct(oracle)?;
//!
//! let mut plain = RationalPolynomial::<_, u16>::reconstructor(&field, vars);
//! let expected = plain.reconstruct(oracle)?;
//! assert_eq!(r, expected);
//! assert!(hinted.stats().probes < plain.stats().probes);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! ## Known numerator factors
//!
//! If `f = F Q / D` and `F` is known, have the oracle return `f / F` and
//! return `None` where `F` vanishes. Reconstruct `Q / D` and multiply the
//! result by `F`. This can save probes even at the first prime. The
//! denominator hint methods multiply the oracle value by the given factor,
//! so use them only for factors of the denominator.
//!
//! For a dense univariate numerator over Q, the lifting step can also
//! discover a small remainder `a` in `N = a + (x-c) Q` after removing
//! the denominator. It tries small integer centers on the saved images
//! and can change centers at each division. A root gives `a = 0`.
//! A nonzero remainder can be just as useful if it lifts early.
//!
//! # Multi-core evaluation
//!
//! By default the oracle is called on the calling thread, one point at a time,
//! at the points and in the order in which the reconstruction asks for them.
//! Two ways spread the work:
//!
//! - [`cores(n)`](Reconstructor::cores) with `n` above one lets up to `n`
//!   worker threads evaluate a per-point oracle at once, each with a clone of
//!   the oracle that it makes at its first point (see
//!   [The oracle](#the-oracle) for what that asks of the oracle). The
//!   reconstruction of one function stays on one thread, but
//!   [`reconstruct_multiple`](Reconstructor::reconstruct_multiple) reconstructs
//!   up to `n` functions at once, on *lanes* that take the functions in the
//!   order of their index. At most `n` threads compute at a time, lanes and
//!   workers together, and workers start only while points wait for them.
//! - [`BlackBox::batched`] wraps a black box that evaluates many points at
//!   once, on a GPU, in a process pool or on a cluster:
//!   `reconstructor.reconstruct(BlackBox::batched(|batch| ...))`. It receives
//!   a [`Batch`] of points at one prime and returns one value per point, in
//!   any of the forms of [`OracleOutput`] (for `reconstruct_multiple`, of
//!   [`OracleValues`]). It is called on the calling thread, one batch at a
//!   time, so it need be neither `Clone` nor `Sync`, and may borrow local data
//!   mutably. It must be `Send`, as every oracle is: it can own its state,
//!   borrow it with `&mut`, or share it through atomics or a [`Mutex`], but
//!   not through an `Rc` or a shared reference to a `Cell` or `RefCell`. With
//!   several functions, `cores(n)` is the number of lanes, and a batch is
//!   formed once every lane waits, from the points of all of them. One
//!   function has one lane, whose batch already holds every point that can
//!   be evaluated at that moment; evaluating them in parallel is the black
//!   box's job.
//!
//! A black box with a state per prime ([`BlackBox::with_state`]) takes either
//! way: `points` on the worker threads, `batched` in batches, with its setup
//! run once per prime for all of them (see [Black boxes](#black-boxes)).
//!
//! A [`Rational`] number has one point per prime, so its plain closure is
//! evaluated at up to `n` primes at once instead, as
//! [Rational numbers](#rational-numbers) describes; the rest of this section
//! is about functions.
//!
//! The count of `cores` is capped by the threads that the license allows (see
//! [`LicenseManager::max_threads`](crate::license::LicenseManager::max_threads)),
//! also where it sets the lanes and how far ahead
//! [`Lookahead::Speculative`] reads: without a license that allows several,
//! every call, per-point or batched and with any lookahead, runs exactly as
//! with `cores(1)`.
//!
//! Both evaluate points before the reconstruction asks for them, so that many
//! are evaluated at once. [`lookahead`](Reconstructor::lookahead) sets which:
//!
//! - [`Lookahead::None`]: only the points that the reconstruction waits for,
//!   one at a time per lane. On one lane, a batched oracle then receives the
//!   calls of the per-point oracle as batches of one point, in the same order.
//! - [`Lookahead::Certain`] (default): also the points that the reconstruction
//!   will certainly ask for next, such as the remaining samples of a
//!   univariate interpolation or the points of a check. Each is evaluated
//!   before the reconstruction moves on to the next prime. Points that no
//!   function uses arise only where an attempt fails after announcing its
//!   points, and [`unused_probes`](ReconstructionStats::unused_probes) counts
//!   them.
//! - [`Lookahead::Speculative`]: also points that the reconstruction may ask
//!   for, such as further samples of an interpolation whose length is not
//!   known yet. Threads evaluate them only when no other point waits, and in a
//!   batch they come last, as optional points that the black box may leave
//!   out. `cores(n)` sets how far ahead the reconstruction reads, also for a
//!   batched oracle of one function. The ones that turn out unused cost
//!   extra oracle calls.
//!
//! For an oracle that follows the rules of [The oracle](#the-oracle), these
//! settings never change the result of a call that returns, the error of a
//! call that fails, the points that each function uses,
//! [`output_stats`](Reconstructor::output_stats) or the primes: they are those
//! of the per-point oracle on one core with the same settings. On several
//! lanes, the error of a call is that of the failing function with the lowest
//! index, as on one. With `None` or `Certain`, the points that are evaluated,
//! and so [`stats`](Reconstructor::stats) apart from `batches`, are those of a
//! batched oracle with the same lookahead, whatever the number of threads and
//! lanes and their timing (a per-point oracle on one core evaluates exactly
//! the points that the functions use), and a batched oracle receives the same
//! sequence of batches every time for the same `cores` and lookahead. What
//! depends on the timing:
//!
//! - the order of the calls within a prime, and which clone makes them;
//! - with `Speculative` on several cores, which speculative points are
//!   evaluated, and so `probes` and `unused_probes`;
//! - after an error of the whole call, such as an oracle `Err` at a point that
//!   a function uses or the time limit, and after an empty first vector of
//!   values: the calls that had started on other threads complete and count,
//!   so `probes` and `unused_probes` can vary between runs.
//!
//! An `Err` at a point evaluated ahead ends the call only when a function
//! needs that value, so the call fails where the per-point oracle on one core
//! fails; an `Err` at a point that no function uses is ignored, and until a
//! function uses one, the oracle goes on being called at other points. An
//! [`OracleValue::UnusablePrime`] answer likewise counts at its point: a
//! function that asks for another point of that prime gets its own oracle call,
//! and the points announced at that prime are still evaluated and counted in
//! `probes`. For an oracle that declares the whole prime unusable, as it must,
//! this changes no result and no `output_stats`; for one that rejects only some
//! points of a prime, the outcome does not depend on the timing, but it can
//! differ from that on one core.
//!
//! The workers run with the license of the calling thread and check the
//! [time limit](Reconstructor::max_time) and [interrupt predicate](Reconstructor::interrupt_check)
//! before every oracle call. On timeout or interruption, calls already
//! running on other threads can finish. A panic of
//! the oracle on any thread is raised on the calling thread once every thread
//! has finished its current call, including a panic at a point evaluated ahead
//! that the per-point oracle on one core would never reach. Each thread has a
//! stack of 8 MiB, or the size that the environment variable `RUST_MIN_STACK`
//! sets if that is larger; an oracle that overflows it aborts the process, as
//! on any thread.
//!
//! Several cores pay off when an oracle call takes much longer than the work of
//! the reconstruction per point, which ranges from some microseconds to some
//! hundred for the BMA methods, or, for many functions, when their
//! reconstruction takes long next to the oracle. For an oracle that computes,
//! [`available_parallelism`](std::thread::available_parallelism) is a good
//! count; more threads than cores help only an oracle that waits, for example
//! for another process. A thread that waits for a value spins briefly before it
//! sleeps, since waking a thread takes about as long as a fast oracle call.
//!
//! ```
//! use std::{
//!     collections::HashMap,
//!     sync::atomic::{AtomicUsize, Ordering},
//! };
//! use symbolica::{domains::finite_field::ToFiniteField, prelude::*};
//!
//! let vars = symbol!("x", "y");
//! let f: RationalPolynomial<_, u16> =
//!     parse!("(x^3+2*y)/(5*x*y-7)").to_rational_polynomial(&Q, &Z, vars);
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
//! let mut one = RationalPolynomial::<_, u16>::reconstructor(&Z, vars);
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
//! A batched oracle, here for `f = (x^2 + y) / (x - 3y + 1)`, which records the
//! size of each batch:
//!
//! ```
//! use symbolica::{poly::reconstruction::BlackBox, prelude::*};
//!
//! let vars = symbol!("x", "y");
//! let mut sizes = Vec::new();
//! let mut reconstructor = RationalPolynomial::<_, u16>::reconstructor(&Z, vars);
//! let r = reconstructor.reconstruct(BlackBox::batched(|batch| {
//!     sizes.push(batch.len());
//!     let field = batch.field();
//!     batch
//!         .points()
//!         .map(|p| {
//!             let num = arith!(field, &p[0] ^ 2 + p[1]);
//!             let den = arith!(field, p[0] - 3 * p[1] + 1);
//!             (!field.is_zero(&den)).then(|| field.div(&num, &den))
//!         })
//!         .collect()
//! }))?;
//! let expected: RationalPolynomial<_, u16> =
//!     parse!("(x^2+y)/(x-3*y+1)").to_rational_polynomial(&Q, &Z, vars);
//! assert_eq!(r, expected);
//! assert_eq!(reconstructor.stats().batches, sizes.len());
//! assert!(sizes.len() < reconstructor.stats().probes);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Results and guarantees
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
//! fresh random points. Over Q this check must pass at each of
//! [`verification_primes`](Reconstructor::verification_primes) distinct primes
//! (default 1). Each prime is fresh for that candidate. A
//! [shared check](Reconstructor::verify_on_image_primes) uses another
//! function's image prime above 2^61. Dedicated checks use primes above
//! 2^62 outside the image sequence. Over `Z_p`,
//! a wrong candidate `N'/D'` passes one check with probability at most `d / (p - 1)`, where `d` is
//! the larger total degree of `N·D'` and `N'·D`. Over Q the same bound holds at
//! the verification prime, provided the candidate differs from `f` modulo that
//! prime; the verification primes are fixed, not random. With primes of 61 bits
//! or more this is negligible. With a small prime, prefer a larger one or raise
//! `verification_points`.
//!
//! A [`Rational`] number `c` is accepted when the candidate of the earlier
//! primes agrees at `verification_primes` further primes. A wrong candidate `c'`
//! agrees only when every such prime divides the numerator of `c' - c`. Against
//! that case the check of a function over Q protects no better, since every
//! verification point agrees when a lifted coefficient is wrong in this way;
//! the points guard against a wrong function modulo the prime, which a
//! number cannot have. A wrong candidate also needs a spurious result of
//! maximal quotient rational reconstruction first, which is rare in itself,
//! and a numerator of `B` bits has at most `B / 61` prime factors among the
//! about 2^55 primes between 2^61 and 2^62. The primes of a number are the
//! same in every call, whatever the [`seed`](Reconstructor::seed) or the
//! cores, so a second call reads the same primes and repeats a wrong result;
//! to check a result independently, compare it with the black box at a
//! prime outside the sequence, such as one below 2^61.
//!
//! The sample points follow from the [`seed`](Reconstructor::seed), the prime
//! and their role, so equal settings give the same result, and on one core the
//! same oracle calls, on every platform.
//!
//! # Limits and errors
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
//!   an error of the oracle ([`Oracle`](ReconstructionError::Oracle),
//!   [`UnusablePrime`](ReconstructionError::UnusablePrime),
//!   [`OutputCount`](ReconstructionError::OutputCount) or, for a batched
//!   oracle, [`BatchValues`](ReconstructionError::BatchValues)), or a limit
//!   from the settings.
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
//! - [`max_time`](Reconstructor::max_time), a time limit for the whole call.
//!   It is checked between oracle calls and between the steps of the
//!   reconstruction, so neither a running oracle call nor a running step is
//!   interrupted. A long step can overrun it, for example the decoding of a
//!   BMA sequence of some 10^5 samples, which takes seconds.
//!
//! A [progress callback](#progress-and-early-results) can also stop a call
//! by a rule of its own, for example when the user cancels it.
//!
//! Over Q, a prime image that fails with `DegreeLimit`, `NoValues` or
//! [`AttemptLimit`](ReconstructionError::AttemptLimit) is skipped. After four
//! consecutive failed images, or four consecutive verification primes at which
//! the oracle gave too few values to accept or reject a candidate, the call fails
//! with [`PrimeLimit`](ReconstructionError::PrimeLimit), and so it does after
//! [`MAX_CONSECUTIVE_UNUSABLE_PRIMES`] consecutive primes that the oracle
//! declared unusable.
//!
//! A corrupted image can prevent a lift from ever verifying because the
//! Chinese remainder keeps the wrong residue. When an oracle knows that a
//! prime is unusable it should return [`OracleValue::UnusablePrime`]. For
//! undetected errors, set [`max_bad_primes`](Reconstructor::max_bad_primes)
//! to a positive number. Recovery looks for a candidate supported by a
//! common subset of the retained images, using the same fresh checks as an
//! ordinary lift. The [statistics](ReconstructionStats::inconsistent_primes)
//! report the conflicting primes only after verification. If the candidate
//! is refuted, the original CRT is still available for the next image.
//!
//! Recovery can take additional primes and cannot guarantee termination
//! with an inconsistent oracle. Set `max_primes` or a time limit for a call
//! that must terminate. Each image prime adds about 18 decimal digits to the
//! numerators and denominators of the coefficients that can be recovered,
//! and each candidate requires up to `verification_primes` successful
//! checks. Allow extra primes for refuted candidates and unusable primes.
//!
//! The reconstruction itself uses `u16` exponents. For a narrower exponent type
//! `E` the degree bound is capped at the largest exponent of `E`, as by
//! `max_degree` (for the total degree of the Cuyt–Lee methods, at that exponent
//! times the number of variables). A function of higher degree fails as with
//! `max_degree`: with `DegreeLimit` over `Z_p`, while over Q its prime images
//! fail and the call ends with `PrimeLimit`. A result with an exponent that `E`
//! cannot hold fails with `DegreeLimit`.
//!
//! [`Reconstructor::reconstruct`] and [`Reconstructor::reconstruct_multiple`]
//! list the errors that each can return.
//!
//! # Progress and early results
//!
//! [`on_progress`](Reconstructor::on_progress) sets a callback that the
//! reconstruction calls on the calling thread between its steps, never per
//! oracle call: over Q after each phase, once every function has
//! reconstructed its image modulo an image prime or checked its candidate
//! modulo a verification prime; for a [`Rational`] number after each prime;
//! over `Z_p` after each function. It receives a [`Progress`] with the
//! [statistics](#statistics) of the call so far, the prime of the phase, and
//! the functions that have finished since its previous call, with their
//! results. These are the results that the call returns, so a caller of
//! [`reconstruct_multiple`](Reconstructor::reconstruct_multiple) can use
//! each function as soon as it is known, and report the progress of a long
//! call from the oracle calls and primes so far and the number of functions
//! that have finished.
//!
//! The callback stops the call by returning [`ControlFlow::Break`]: the
//! functions that have finished keep their results, and the others end with
//! [`ReconstructionError::Stopped`]. For cancellation within a phase,
//! [`interrupt_check`](Reconstructor::interrupt_check) lets workers poll a
//! shared flag before each oracle call. An interrupt, an oracle `Err` or the
//! [time limit](Reconstructor::max_time) stops the whole session without
//! returning partial results. A progress callback that never stops
//! changes neither the results nor the points at which the oracle is called.
//!
//! ```
//! use std::{
//!     ops::ControlFlow,
//!     sync::{Arc, Mutex},
//! };
//! use symbolica::prelude::*;
//!
//! let vars = symbol!("x", "y");
//! let found = Arc::new(Mutex::new(Vec::new()));
//! let found_by_callback = found.clone();
//! let mut reconstructor = RationalPolynomial::<_, u16>::reconstructor(&Z, vars)
//!     .on_progress(move |progress| {
//!         println!(
//!             "{} functions after {} oracle calls at {} primes",
//!             progress.done(),
//!             progress.stats().probes,
//!             progress.stats().primes
//!         );
//!         let mut found = found_by_callback.lock().unwrap();
//!         found.extend(progress.finished().map(|(index, result)| (index, result.cloned())));
//!         ControlFlow::Continue(())
//!     });
//! // (x + y) / 2 and 10^30 / (x - y); the second needs more primes.
//! let results = reconstructor.reconstruct_multiple(|field, p| {
//!     let den = field.sub(&p[0], &p[1]);
//!     let inverse = (!field.is_zero(&den)).then(|| field.inv(&den))?;
//!     Some(vec![
//!         Some(arith!(field, &(p[0] + p[1]) / &2)),
//!         Some(arith!(field, &10 ^ 30 * inverse)),
//!     ])
//! })?;
//! // The callback saw each result once, as the functions finished.
//! let found = found.lock().unwrap();
//! assert_eq!(found[0], (0, results[0].clone()));
//! assert_eq!(found[1], (1, results[1].clone()));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Replaying recorded values
//!
//! A long call that stopped, at a limit, by a
//! [progress callback](#progress-and-early-results), an error of the black
//! box or a crash of the process, can resume without evaluating the black
//! box again at the points that it had evaluated. The sample points follow
//! from the settings, the prime and their role, so a second call with the
//! same settings asks for the same points at the same primes, and
//! [`Reconstructor::replay`] answers those that a record holds:
//!
//! - The black box records its answers as it gives them, for example as a
//!   line per answer in a file, with the prime, the coordinates of the
//!   point and the value or values as integers: the residues of
//!   [`Zp64::from_element`](crate::domains::finite_field::FiniteFieldCore::from_element),
//!   or [`Batch::residues`] for the points of a batch. It records a prime
//!   at which it answers [`OracleValue::UnusablePrime`], or at which the
//!   setup of [`BlackBox::with_state`] returns `None`, as such. The format
//!   of the record is up to the caller: [`ReplaySample`] is built from it
//!   when the call resumes.
//! - The next call takes the record as [`ReplaySample`]s. It looks up each
//!   point that it evaluates, at the request of a function or ahead of it,
//!   by its prime and coordinates, and only the points without a sample
//!   reach the black box. A [`BlackBox::with_state`] black box runs its
//!   setup only at a prime where a point reaches it, so not at the primes
//!   that the record covers.
//! - The call returns the result and the error, and has the
//!   [`output_stats`](Reconstructor::output_stats), of the same call without
//!   a replay. [`stats`](Reconstructor::stats) counts the points that the
//!   record answered as `probes` and as `replayed_probes`, and the samples
//!   that answered no point as `unused_replay_samples`, and `batches` only
//!   the batches that reached the black box.
//!
//! Nothing ties a record to a call: a call uses each sample at a point that
//! it evaluates, whatever the call that recorded it, and leaves the others
//! unused. So a record made with other settings, such as another seed or
//! method, or of a call with other [cores](Reconstructor::cores) or batches,
//! saves the calls at the points that the two calls share, and changes no
//! result, provided that its samples are answers of the same black box. A
//! caller that accepts only a record of the same call checks that
//! `unused_replay_samples` is zero. With [`Lookahead::Speculative`] on
//! several cores, which points are evaluated ahead depends on the timing, so
//! a replay of such a call can leave samples of those unused.
//!
//! The call need not run to its end to tell: a
//! [progress callback](#progress-and-early-results) sees both counts grow
//! during the call. `replayed_probes` counts the points answered so far, and
//! `unused_replay_samples` the samples left unused at the primes that the
//! call has left. Over Q and for a [`Rational`] number, the reconstruction
//! never comes back to a prime, so once the phase at a prime has ended, a
//! sample there that answered no point never will, and counts at once, in
//! the report of that phase. A callback that returns [`ControlFlow::Break`]
//! when `unused_replay_samples` is above zero, or when `replayed_probes` is
//! zero, which a non-empty record of the same call never gives, rejects a
//! record of another call at its first report, after the first prime, with
//! [`ReconstructionError::Stopped`] (see the
//! [recipe](#recording-to-a-file-and-resuming)). The second test catches a
//! record without a sample at the first prime, such as one of a method that
//! uses other primes, whose samples count as unused only when the call
//! returns. Over a prime field, the call has a single prime, which it leaves
//! when it returns. The test holds for a record of a call with the same
//! settings, apart from the [limits](#limits-and-errors) and the callback,
//! and not with [`Lookahead::Speculative`] on several cores.
//!
//! Two functions from a batched black box with a state, recorded and then
//! replayed in full:
//!
//! ```
//! use std::sync::Mutex;
//! use symbolica::{
//!     poly::reconstruction::{BlackBox, ReplaySample},
//!     prelude::*,
//! };
//!
//! let vars = symbol!("x", "y");
//! let (log, setups) = (Mutex::new(Vec::new()), Mutex::new(0));
//! // x + y and 1 / (x y + 3), with 3 prepared once per prime.
//! let black_box = || {
//!     BlackBox::with_state(|field: &Zp64| {
//!         *setups.lock().unwrap() += 1;
//!         Some(field.to_element(3))
//!     })
//!     .batched(|c, batch| {
//!         let field = batch.field();
//!         let values: Vec<Vec<Option<FiniteFieldElement<u64>>>> = batch
//!             .points()
//!             .map(|p| {
//!                 let den = arith!(field, p[0] * p[1] + *c);
//!                 vec![Some(field.add(&p[0], &p[1])), (!field.is_zero(&den)).then(|| field.inv(&den))]
//!             })
//!             .collect();
//!         // Record each point with its values, as residues.
//!         let mut log = log.lock().unwrap();
//!         let points = batch.residues().chunks_exact(batch.variables());
//!         for (point, values) in points.zip(&values) {
//!             let residues = values.iter().map(|v| v.map(|v| field.from_element(&v))).collect();
//!             log.push(ReplaySample::values(batch.prime(), point, Some(residues)));
//!         }
//!         values
//!     })
//! };
//!
//! let mut reconstructor = RationalPolynomial::<_, u16>::reconstructor(&Z, vars);
//! let first = reconstructor.reconstruct_multiple(black_box())?;
//!
//! let samples = std::mem::take(&mut *log.lock().unwrap());
//! *setups.lock().unwrap() = 0;
//! let mut reconstructor = reconstructor.replay(samples);
//! let replayed = reconstructor.reconstruct_multiple(black_box())?;
//! assert_eq!(replayed, first);
//! // Neither the setup nor the black box ran.
//! assert_eq!(*setups.lock().unwrap(), 0);
//! assert!(log.lock().unwrap().is_empty());
//! let stats = reconstructor.stats();
//! assert_eq!(stats.replayed_probes, stats.probes);
//! assert_eq!(stats.unused_replay_samples, 0);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Statistics
//!
//! After each call, also one that failed, [`Reconstructor::stats`] reports the
//! work of the whole call as [`ReconstructionStats`]: `probes` counts the oracle
//! calls, `primes` and `used_primes` the primes at which the oracle was called,
//! `unusable_primes` those that it declared unusable, `attempts` the attempts
//! and `selected_methods` the method of each image. With points evaluated
//! ahead, `unused_probes` counts those that no function used (they are included
//! in `probes`), and `batches` counts the calls of a batched oracle. With a
//! [replay](#replaying-recorded-values), `replayed_probes` counts the points
//! that the samples answered (also included in `probes`), and
//! `unused_replay_samples` the samples that answered none.
//! [`Reconstructor::output_stats`] reports the points each function used in
//! this call, whichever function requested them first. It differs from
//! `stats` only for [`reconstruct_multiple`](Reconstructor::reconstruct_multiple) and
//! when points are evaluated ahead. The other counters describe internal
//! strategies and may change between versions.
//!
//! # More examples
//!
//! Over `Z_p`, with a closure standing in for an expensive computation:
//!
//! ```
//! use symbolica::prelude::*;
//!
//! let field = Zp64::new(2_305_843_009_213_693_951); // 2^61 - 1
//! let vars = symbol!("x", "y");
//! let num: MultivariatePolynomial<_, u16> = parse!("3*x+7*y").to_polynomial(&field, vars);
//! let den: MultivariatePolynomial<_, u16> =
//!     parse!("x+y+4*x*y").to_polynomial(&field, vars);
//!
//! let r: RationalPolynomial<Zp64, u16> = RationalPolynomial::reconstruct(&field, vars, |field, point| {
//!     let d = den.replace_all(point);
//!     (!field.is_zero(&d)).then(|| field.div(&num.replace_all(point), &d))
//! })?;
//! assert_eq!(&r.numerator * &den, &r.denominator * &num);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! A [`Reconstructor`] with a time limit and a method, which reports the work
//! of its last call:
//!
//! ```
//! use std::time::Duration;
//! use symbolica::{
//!     poly::reconstruction::{ReconstructionMethod, Reconstructor},
//!     prelude::*,
//! };
//!
//! let vars = symbol!("x", "y");
//! let mut reconstructor = Reconstructor::new(&Z, vars)
//!     .method(ReconstructionMethod::BalancedZippel)
//!     .max_time(Duration::from_secs(60));
//! // f = (x^3 + 12345678901234567890 y) / (x + y + 1). The ring `Z` makes `_`
//! // the integers: a rational function over Q.
//! let r: RationalPolynomial<_, u16> = reconstructor.reconstruct(|field, p| {
//!     let c = field.to_element(12345678901234567890);
//!     let num = arith!(field, &p[0] ^ 3 + c * p[1]);
//!     let den = arith!(field, p[0] + p[1] + 1);
//!     (!field.is_zero(&den)).then(|| field.div(&num, &den))
//! })?;
//! let expected: RationalPolynomial<_, u16> =
//!     parse!("(x^3+12345678901234567890*y)/(x+y+1)").to_rational_polynomial(&Q, &Z, vars);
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
//! use std::sync::atomic::{AtomicUsize, Ordering};
//! use symbolica::{poly::reconstruction::ReconstructionError, prelude::*};
//!
//! #[derive(Debug, PartialEq)]
//! struct Cancelled;
//!
//! let x = symbol!("x");
//! let calls = AtomicUsize::new(0);
//! let result = RationalPolynomial::<IntegerRing, u16>::reconstruct(&Z, x, |field, p| {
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
//! use symbolica::prelude::*;
//!
//! let vars = symbol!("x", "y");
//! // f = x^100 y / 7 + 3 y^50 + 1
//! let p: MultivariatePolynomial<_, u16> = MultivariatePolynomial::reconstruct(&Q, vars, |field, p| {
//!     Some(arith!(field, &(&p[0] ^ 100 * p[1]) / &7 + 3 * &p[1] ^ 50 + 1))
//! })?;
//! assert_eq!(p, parse!("x^100*y/7+3*y^50+1").to_polynomial(&Q, vars));
//!
//! let field = Zp64::new(1_000_003);
//! let f: FactorizedRationalPolynomial<Zp64, u16> = FactorizedRationalPolynomial::reconstruct(&field, vars, |field, p| {
//!     // 1 / ((x + 1) (x + y))
//!     let den = arith!(field, (p[0] + 1) * (p[0] + p[1]));
//!     (!field.is_zero(&den)).then(|| field.inv(&den))
//! })?;
//! assert_eq!(f.denominators.len(), 2);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! The example `examples/rational_function_reconstruction.rs` reconstructs the
//! solution of a parametric linear system that is solved numerically modulo
//! each prime: one unknown with and without the determinant of the system as a
//! denominator hint, then all unknowns at once, on several cores and in
//! batches.
//!
//! # Recipes
//!
//! - [From expressions](#from-expressions): a black box that evaluates
//!   expressions modulo each prime.
//! - [Several points at once with SIMD](#several-points-at-once-with-simd).
//! - [Recording to a file and resuming](#recording-to-a-file-and-resuming).
//! - Parallel evaluation: [`cores(n)`](Reconstructor::cores) evaluates a
//!   per-point black box on `n` threads, as the first recipe does, and
//!   [`BlackBox::batched`] hands whole batches to a pool, a GPU or a cluster
//!   (see [Multi-core evaluation](#multi-core-evaluation)).
//! - [Choosing the variable order](#choosing-the-variable-order), and early
//!   results of many functions with
//!   [`on_progress`](Reconstructor::on_progress) (see
//!   [Progress and early results](#progress-and-early-results)).
//! - Rational numbers: see [Rational numbers](#rational-numbers).
//!
//! ## From expressions
//!
//! Expressions that are cheap to evaluate but expensive to normalize, such as
//! a large sum of fractions, are evaluated modulo each prime by an
//! [`ExpressionEvaluator`](crate::evaluate::ExpressionEvaluator), built once.
//! The setup of [`BlackBox::with_state`] maps its coefficients to the prime,
//! or declares the prime unusable where a denominator of a coefficient
//! vanishes modulo it. The evaluator changes while it evaluates, so each
//! thread copies it from the state when the prime changes (see
//! [`WithState::points`]). An inversion of zero, at a pole, gives no value:
//!
//! ```
//! use symbolica::{poly::reconstruction::BlackBox, prelude::*};
//!
//! let vars = symbol!("x", "y");
//! let params = [parse!("x"), parse!("y")];
//! let exprs = [parse!("1/(x-y) - 1/(x+y)"), parse!("(x^2-y^2)/(3*x-3*y)")];
//! let evaluator = Atom::evaluator_multiple(&exprs, &params).build()?;
//!
//! let mut reconstructor = RationalPolynomial::<_, u16>::reconstructor(&Z, vars).cores(4);
//! // The copy of this thread, and the prime that it was copied at.
//! let mut copy = None;
//! let results = reconstructor.reconstruct_multiple(
//!     BlackBox::with_state(|field| evaluator.clone().map_to_ring(field).ok()).points(
//!         move |modp, field, point| {
//!             if copy.as_ref().map(|(prime, _)| *prime) != Some(field.get_prime()) {
//!                 copy = Some((field.get_prime(), modp.clone()));
//!             }
//!             let (_, evaluator) = copy.as_mut().unwrap();
//!             let mut values = vec![field.zero(); 2];
//!             evaluator.try_evaluate_in_ring(point, &mut values, field).ok()?;
//!             Some(values.into_iter().map(Some).collect::<Vec<_>>())
//!         },
//!     ),
//! )?;
//! let expected: RationalPolynomial<_, u16> =
//!     parse!("2*y/(x^2-y^2)").to_rational_polynomial(&Q, &Z, vars);
//! assert_eq!(results[0], Ok(expected));
//! let expected: RationalPolynomial<_, u16> = parse!("(x+y)/3").to_rational_polynomial(&Q, &Z, vars);
//! assert_eq!(results[1], Ok(expected));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! A pole of one expression here leaves all of them without a value at that
//! point; such points are rare, so this costs little.
//!
//! ## Several points at once with SIMD
//!
//! [`Zp64x4`](crate::domains::finite_field::Zp64x4) and
//! [`Zp64x8`](crate::domains::finite_field::Zp64x8) hold 4 or 8 elements of
//! one prime field, one per *lane*, so that an evaluator mapped to them
//! evaluates as many points in one pass, with AVX2 instructions when they are
//! enabled at compile time (for example with `-C target-cpu=native`, see
//! [`Zp64Lanes`](crate::domains::finite_field::Zp64Lanes)). [`Batch::evaluate_lanes`]
//! packs the points and retries a group containing a pole one point at a
//! time. The same evaluator handles both cases.
//!
//! ```
//! use std::sync::Mutex;
//! use symbolica::{
//!     domains::finite_field::Zp64x4,
//!     poly::reconstruction::{BlackBox, Reconstructor},
//!     prelude::*,
//! };
//!
//! let vars = symbol!("x", "y");
//! let params = [parse!("x"), parse!("y")];
//! let evaluator = parse!("(x^3+2*y)/(x*y-7)").evaluator(&params).build()?;
//!
//! let f: RationalPolynomial<_, u16> = Reconstructor::new(&Z, vars).reconstruct(
//!     BlackBox::with_state(|field| {
//!         let simd = evaluator.clone().map_to_ring(&Zp64x4::from_field(field.clone())).ok()?;
//!         Some(Mutex::new(simd))
//!     })
//!     .batched(|state, batch| {
//!         let mut simd = state.lock().unwrap();
//!         batch.evaluate_lanes::<4>(|ring, args| {
//!             let mut out = [ring.zero()];
//!             simd.try_evaluate_in_ring(args, &mut out, ring).ok().map(|_| out[0])
//!         })
//!     }),
//! )?;
//! assert_eq!(f, parse!("(x^3+2*y)/(x*y-7)").to_rational_polynomial(&Q, &Z, vars));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! Lanes branch together, so an expression with conditionals is evaluated
//! one point at a time instead. With several functions, the evaluator has an
//! output per function and the black box returns a vector per point.
//!
//! ## Recording to a file and resuming
//!
//! A black box that writes each answer as a line of JSON, `[prime, point,
//! value]` with `null` for no value and `[prime, null, null]` for a prime it
//! cannot use, lets a call that stopped, crashed or ran out of time resume
//! with [`Reconstructor::replay`] (see
//! [Replaying recorded values](#replaying-recorded-values)). The resumed call
//! appends the answers of its new points to the same file, so the file stays
//! complete for the next resume. Here the first call is stopped by its
//! progress callback after the first prime, as a user would stop it:
//!
//! ```
//! use std::{
//!     io::{BufRead, Write},
//!     ops::ControlFlow,
//!     sync::Mutex,
//! };
//! use symbolica::{poly::reconstruction::ReplaySample, prelude::*};
//!
//! let vars = symbol!("x", "y");
//! // A file, in practice: File::options().create(true).append(true).open("samples.jsonl")?
//! let log = Mutex::new(Vec::<u8>::new());
//! // (x + 1) / (x y - 7), recorded line by line.
//! let black_box = |field: &Zp64, p: &[FiniteFieldElement<u64>]| {
//!     let den = arith!(field, p[0] * p[1] - 7);
//!     let value = (!field.is_zero(&den)).then(|| arith!(field, &(p[0] + 1) / &den));
//!     let point: Vec<u64> = p.iter().map(|c| field.from_element(c)).collect();
//!     let entry = (field.get_prime(), point, value.map(|v| field.from_element(&v)));
//!     writeln!(log.lock().unwrap(), "{}", serde_json::to_string(&entry).unwrap()).unwrap();
//!     value
//! };
//!
//! let mut first = RationalPolynomial::<_, u16>::reconstructor(&Z, vars)
//!     .on_progress(|_| ControlFlow::Break(()));
//! assert!(first.reconstruct(black_box).is_err());
//!
//! // Read the file back.
//! let samples: Vec<_> = log.lock().unwrap().as_slice().lines().map(|line| {
//!     let (prime, point, value): (u64, Option<Vec<u64>>, Option<u64>) =
//!         serde_json::from_str(&line.unwrap()).unwrap();
//!     match point {
//!         Some(point) => ReplaySample::value(prime, point, value),
//!         None => ReplaySample::unusable_prime(prime),
//!     }
//! }).collect();
//!
//! let mut resumed = RationalPolynomial::<_, u16>::reconstructor(&Z, vars).replay(samples.clone());
//! let f = resumed.reconstruct(black_box)?;
//! assert_eq!(f, parse!("(x+1)/(x*y-7)").to_rational_polynomial(&Q, &Z, vars));
//! assert_eq!(resumed.stats().replayed_probes, first.stats().probes);
//! assert_eq!(resumed.stats().unused_replay_samples, 0);
//!
//! // A record of another call, here with another seed, leaves samples unused.
//! let mut other = RationalPolynomial::<_, u16>::reconstructor(&Z, vars).seed(1).replay(samples.clone());
//! assert_eq!(other.reconstruct(black_box)?, f);
//! assert!(other.stats().unused_replay_samples > 0);
//!
//! // To reject such a record before the black box runs for the whole call,
//! // stop at the first report that shows it: after the first prime.
//! let mut strict = RationalPolynomial::<_, u16>::reconstructor(&Z, vars)
//!     .seed(1)
//!     .replay(samples)
//!     .on_progress(|progress| {
//!         let stats = progress.stats();
//!         if stats.unused_replay_samples > 0 || stats.replayed_probes == 0 {
//!             ControlFlow::Break(())
//!         } else {
//!             ControlFlow::Continue(())
//!         }
//!     });
//! assert!(strict.reconstruct(black_box).is_err());
//! assert_eq!(strict.stats().primes, 1);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! Nothing ties a record to its call, so a nonzero `unused_replay_samples`
//! is the sign of a record of another call or of other settings, which the
//! progress callback above sees after the first prime (see
//! [Replaying recorded values](#replaying-recorded-values)). It changes
//! no result as long as the record holds answers of the same black box, which
//! the reconstruction cannot check: to resume only with the right file, also
//! write a first line that names the black box, its inputs and the settings,
//! and start a new file when it differs.
//!
//! ## Choosing the variable order
//!
//! The order of the variables changes the cost of a call, not its result. The
//! functions of [`reconstruct_multiple`](Reconstructor::reconstruct_multiple)
//! share it. [`BalancedZippel`](ReconstructionMethod::BalancedZippel), which
//! they use for rational functions, interpolates the first variable along one
//! line and each later variable along about as many lines as the result in
//! the earlier variables has terms, so a variable of high degree is usually
//! cheaper early (see also [Choosing a method](#choosing-a-method)). No order
//! is best for every input: to choose between orders, reconstruct one image
//! modulo a prime, with a [`Zp64`] ring, for each, and compare the oracle
//! calls. A call over Q makes such an image at its first prime and builds on
//! it at the others, so the order that is cheaper modulo one prime is usually
//! cheaper there too. The black box receives the coordinates in the order of
//! the variables:
//!
//! ```
//! use symbolica::prelude::*;
//!
//! let field = Zp64::new(2_305_843_009_213_693_951); // 2^61 - 1
//! let (x, y, z) = symbol!("x", "y", "z");
//! let exprs = [parse!("(x^12*y+z)/(x+y*z+1)"), parse!("x^12+y*z^2")];
//! let probes = |order: [Symbol; 3]| -> Result<usize, Box<dyn std::error::Error>> {
//!     let params = order.map(Atom::var);
//!     let mut evaluator =
//!         Atom::evaluator_multiple(&exprs, &params).build()?.map_to_ring(&field)?;
//!     let mut reconstructor = RationalPolynomial::<_, u16>::reconstructor(&field, order);
//!     reconstructor.reconstruct_multiple(move |field, point| {
//!         let mut values = vec![field.zero(); 2];
//!         evaluator.try_evaluate_in_ring(point, &mut values, field).ok()?;
//!         Some(values.into_iter().map(Some).collect::<Vec<_>>())
//!     })?;
//!     Ok(reconstructor.stats().probes)
//! };
//! println!("x, y, z: {} calls; z, y, x: {} calls", probes([x, y, z])?, probes([z, y, x])?);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! With many functions, [`on_progress`](Reconstructor::on_progress) hands
//! over each result as soon as its function has finished (see
//! [Progress and early results](#progress-and-early-results)): save it
//! there, and the work survives a stop. With a
//! [record](#recording-to-a-file-and-resuming), a resumed call reconstructs
//! the finished functions again without calling the black box at their
//! points.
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
//! - `black_box.rs`: the black boxes with a state per prime of
//!   [`BlackBox::with_state`]: the states of a call, set up once per prime,
//!   on the paths of a per-point and of a batched oracle;
//! - `store.rs`: the store of the points that the outputs request and
//!   announce ahead, and the batched oracle, which evaluates the announced
//!   points together with the ones that its lanes wait for;
//! - `parallel.rs`: the pool of worker threads that evaluates the points of
//!   that store with a per-point oracle when `cores` is above one, and the
//!   threads of its lanes;
//! - `prime_window.rs`: the worker threads that evaluate the oracle of
//!   rational numbers at several primes at once;
//! - `driver.rs`: validation, the loop over the outputs of a phase, in turn
//!   or on lanes, the round of a call over a prime field, the attempt loop,
//!   degree-bound widening and termination;
//! - `progress.rs`: the reports of a call to the callback of
//!   [`Reconstructor::on_progress`], with the results converted when a
//!   function finishes;
//! - `replay.rs`: the samples of [`Reconstructor::replay`], which the
//!   sessions, the store and the window of numbers look up before they call
//!   the oracle;
//! - `context.rs`: sampling, the probe cache, oracle transforms, restoring the
//!   variable order, verification, and the points that a reconstruction
//!   announces before it asks for them;
//! - `keys.rs`: the keyed, portable streams of sample points: each point is a
//!   hash of the seed, the prime, its role and the epoch;
//! - `univariate.rs`: Thiele interpolation \[2, 7\], degree races, rows at learned
//!   degrees and sparse rows;
//! - `ben_or_tiwari.rs`: the Ben-Or–Tiwari race against the univariate
//!   interpolations: an online Berlekamp–Massey, the exponents of the terms
//!   and the recovery of sparse polynomials;
//! - `balanced.rs`: balanced Zippel \[3\];
//! - `cuyt_lee.rs`: Cuyt–Lee with Zippel interpolation \[1, 2, 8\];
//! - `bma.rs`: `PolynomialBma` and `HuMonagan` \[4, 5\], and the alternation
//!   of `PolynomialBma` with balanced Zippel by `Automatic` for polynomials;
//! - `automatic.rs`: the `Automatic` selection for rational functions and its
//!   reconstruction after removing shared univariate factors;
//! - `hints.rs`: denominator hints: their normalization, the hinted oracle, the
//!   raised degree bounds and the division of the hints out of the result;
//! - `lifting.rs`: lifting to Q in rounds of an image prime and a verification
//!   prime, shared by all outputs; `lifting/functions.rs` holds the state of one
//!   output between primes, its Chinese remaindering and rational
//!   reconstruction \[6\]; `lifting/support_reuse.rs` reconstructs later
//!   images from the learned support, and `lifting/content_factors.rs` removes
//!   small univariate factors. For one variable `lifting/denominator.rs`
//!   learns factors from the first image, lifts the remaining square-free
//!   parts across primes and tries partial fractions as each factor becomes
//!   available. `lifting/numerator.rs` tries a common scalar denominator
//!   and Taylor and Newton expansions of the reduced numerator.
//!   `lifting/number.rs` lifts rational numbers, with one sequence of
//!   primes that are images and checks at once.
//!
//! [`SMOOTH_PRIMES`]: crate::domains::finite_field::SMOOTH_PRIMES

use crate::{
    domains::{
        Ring,
        factorized_rational_polynomial::FactorizedRationalPolynomial,
        finite_field::{FiniteFieldCore, FiniteFieldElement, Zp64, Zp64LaneElement, Zp64Lanes},
        integer::IntegerRing,
        rational::Rational,
        rational_polynomial::RationalPolynomial,
    },
    license::LicenseManager,
    poly::{IntoVariableMap, PolyVariable, PositiveExponent, polynomial::MultivariatePolynomial},
};
use std::{
    collections::BTreeMap,
    convert::Infallible,
    fmt,
    marker::PhantomData,
    ops::ControlFlow,
    sync::{Arc, Mutex, PoisonError},
    time::{Duration, Instant},
};

mod automatic;
mod balanced;
mod ben_or_tiwari;
mod black_box;
mod bma;
mod context;
mod cuyt_lee;
mod driver;
mod hints;
mod keys;
mod lifting;
mod output;
mod parallel;
mod prime_window;
mod progress;
mod replay;
mod session;
mod shared_denominator;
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

    /// The value of a black box at one point in any form of
    /// [`PointOutput`] or [`PointValues`]: `Value` is the value of one
    /// function or the value vector of several.
    #[diagnostic::on_unimplemented(
        message = "the black box of `BlackBox::with_state` returns a value that a per-point oracle may return, such as `Option<FiniteFieldElement<u64>>` for `reconstruct` or `Vec<Option<FiniteFieldElement<u64>>>` for `reconstruct_multiple`, or a `Result` of one, not `{Self}`",
        note = "wrap a value in `Some`, as in `Ok(Some(value))`"
    )]
    pub trait PointForm {
        /// [`Element`] or [`ValueVector`].
        type Value;
        /// The error of a fallible black box, [`Infallible`](std::convert::Infallible) otherwise.
        type Error;
        /// The value, or the error of the black box.
        fn into_form(self) -> Result<OracleValue<Self::Value>, Self::Error>;
    }

    /// What the setup of [`BlackBox::with_state`](super::BlackBox::with_state)
    /// returns at a prime: `Option<S>`, with `None` where the prime is
    /// unusable, or `Result<Option<S>, E>` for a setup that can fail.
    #[diagnostic::on_unimplemented(
        message = "the setup of `BlackBox::with_state` returns `Option<S>` or `Result<Option<S>, E>`, not `{Self}`",
        note = "return `None` at a prime that cannot be used"
    )]
    pub trait SetupValue {
        /// The state `S` that the black box receives.
        type State;
        /// The error of a fallible setup, [`Infallible`](std::convert::Infallible) otherwise.
        type Error;
        /// The state, `None` for an unusable prime, or the error.
        fn into_state(self) -> Result<Option<Self::State>, Self::Error>;
    }

    /// The value at one point of the black box of
    /// [`BlackBox::with_state`](super::BlackBox::with_state) whose setup
    /// returns `T`, with the errors of the setup and of the black box joined
    /// into one type: that of the fallible one, or of the black box when
    /// both are fallible, into which the error of the setup converts.
    #[diagnostic::on_unimplemented(
        message = "the black box of `BlackBox::with_state` returns a value that a black box of `reconstruct` or `reconstruct_multiple` may return, not `{Self}`",
        note = "when the setup and the black box both return `Result`, the error of the setup must convert into that of the black box with `Into`"
    )]
    pub trait StateOutput<T: SetupValue> {
        /// [`Element`] or [`ValueVector`].
        type Value;
        /// The joined error, [`Infallible`](std::convert::Infallible) when neither can fail.
        type Error;
        /// The value, or the error of the black box.
        fn into_joined(self) -> Result<OracleValue<Self::Value>, Self::Error>;
        /// The error of a failed setup.
        fn setup_error(error: T::Error) -> Self::Error;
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
            session: Session<'_, RationalPolynomial<Self, E>>,
            _: Token,
        ) -> Outcome<RationalPolynomial<Self, E>>;

        /// Reconstruct the outputs of `session` as
        /// [`FactorizedRationalPolynomial`]s over `ring`.
        fn reconstruct_factorized<E: PositiveExponent>(
            ring: &Self,
            session: Session<'_, FactorizedRationalPolynomial<Self, E>>,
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
            session: Session<'_, MultivariatePolynomial<Self, E>>,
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
///   `Ring = RationalField`: a polynomial over Q;
/// - [`Rational`], with `Ring = RationalField`: a number over Q, which has
///   no variables (see
///   [Rational numbers](crate::poly::reconstruction#rational-numbers)), and
///   whose `reconstructor` and `reconstruct` come from
///   [`RationalReconstruction`].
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

    /// The output is a [`Rational`]: a number, which has no variables (see
    /// [Rational numbers](crate::poly::reconstruction#rational-numbers)).
    #[doc(hidden)]
    const NUMBER: bool = false;

    /// Reconstruct the outputs of `session` as values of this type over
    /// `ring`: the implementation of [`Reconstructor::reconstruct`] and
    /// [`Reconstructor::reconstruct_multiple`].
    #[doc(hidden)]
    fn reconstruct_session(
        ring: &Self::Ring,
        session: session::Session<'_, Self>,
        _: sealed::Token,
    ) -> session::Outcome<Self>;
}

/// The reconstruction of a [`Rational`] number from its values modulo
/// primes, as the associated functions `Rational::reconstructor()` and
/// `Rational::reconstruct(oracle)` (see
/// [Rational numbers](crate::poly::reconstruction#rational-numbers)).
///
/// [`Rational`] belongs to the `numerica` crate, so these functions come
/// from this trait, which the [prelude](crate::prelude) exports: with
/// `use symbolica::prelude::*`, `Rational::reconstruct(..)` works as an
/// associated function of `Rational`. They mirror
/// [`RationalPolynomial::reconstructor`] and
/// [`RationalPolynomial::reconstruct`], without the ring and the variables:
/// a number is reconstructed over Q, and has no variables. A
/// [`Reconstructor<Rational>`](Reconstructor) offers every setting, and
/// [`reconstruct_multiple`](Reconstructor::reconstruct_multiple) for several
/// numbers at once.
///
/// The trait is sealed: it is implemented for `Rational` only.
///
/// # Examples
///
/// `22/7 - 1/3` from a black box that computes it modulo any prime:
///
/// ```
/// use symbolica::prelude::*;
///
/// let r = Rational::reconstruct(|field, _| {
///     Some(arith!(field, &22 / &7 - &1 / &3))
/// })?;
/// assert_eq!(r, (59, 21));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub trait RationalReconstruction: ReconstructionOutput {
    /// Create a [`Reconstructor`] of a rational number with the default
    /// settings: `Reconstructor::new(&Q, ())`.
    ///
    /// # Examples
    ///
    /// `-3/8` on four cores, with a limit on the primes:
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// let mut reconstructor = Rational::reconstructor().cores(4).max_primes(64);
    /// let r = reconstructor.reconstruct(|field, _| {
    ///     Some(arith!(field, -(&3 / &8)))
    /// })?;
    /// assert_eq!(r, (-3, 8));
    /// // An image and a check.
    /// assert_eq!(reconstructor.output_stats()[0].probes, 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn reconstructor() -> Reconstructor<Self>;

    /// Reconstruct a rational number from its values modulo primes with the
    /// default settings.
    ///
    /// This is `Self::reconstructor().reconstruct(oracle)`: the oracle
    /// receives a prime field and an empty point, and returns the number
    /// modulo that prime, in any form of [`OracleOutput`] (see
    /// [Rational numbers](crate::poly::reconstruction#rational-numbers)).
    /// Use a [`Reconstructor`] to change the settings, to read the
    /// statistics, to give the black box a point with
    /// [`sample_point`](Reconstructor::sample_point), or to reconstruct
    /// several numbers at once.
    ///
    /// # Errors
    ///
    /// Those of [`Reconstructor::reconstruct`] for a number, with the default
    /// settings: [`ReconstructionError::Oracle`] when the oracle returned
    /// `Err` at a prime that was read, and [`ReconstructionError::PrimeLimit`]
    /// when the oracle has no value at 4 primes in a row, or answers
    /// [`OracleValue::UnusablePrime`] at
    /// [`MAX_CONSECUTIVE_UNUSABLE_PRIMES`] primes in a row. An oracle that is
    /// not the reduction of one rational number never gives a candidate that
    /// agrees at the next prime; with the default settings, which set no
    /// limits, the call then does not end.
    ///
    /// # Panics
    ///
    /// As [`Reconstructor::reconstruct`]: when the oracle panics.
    ///
    /// # Examples
    ///
    /// A fallible black box, which can also reject a prime:
    ///
    /// ```
    /// use symbolica::{poly::reconstruction::OracleValue, prelude::*};
    ///
    /// // -10^30 / 7, from a black box that divides by 7.
    /// let r = Rational::reconstruct(|field, _| {
    ///     let seven = field.to_element(7);
    ///     if field.is_zero(&seven) {
    ///         return Ok(OracleValue::UnusablePrime);
    ///     }
    ///     Ok::<_, String>(OracleValue::Value(arith!(field, -(&(&10 ^ 30) / &seven))))
    /// });
    /// let expected = Rational::from((Integer::from(10).pow(30), Integer::from(-7)));
    /// assert_eq!(r, Ok(expected));
    /// ```
    fn reconstruct<F, O>(oracle: F) -> std::result::Result<Self, ReconstructionError<O::Error>>
    where
        F: FnMut(&Zp64, &[FiniteFieldElement<u64>]) -> O + Clone + Send,
        O: OracleOutput,
        O::Error: Send;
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
///   [Multi-core evaluation](crate::poly::reconstruction#multi-core-evaluation)
///   for points evaluated ahead);
/// - [`Batched<B>`](Batched), the value of the closure that
///   [`BlackBox::batched`] makes from a black box `B` that evaluates whole
///   batches of points. It returns one of the forms above per point, and the
///   reconstruction calls it with a [`Batch`] of points instead of one point
///   at a time;
/// - [`StatePoints`] and [`StateBatches`], the values of the closures that
///   [`BlackBox::with_state`] makes from a setup and a black box of one point
///   or of batches, which returns one of the forms above per point. The error
///   type joins those of the setup and the black box.
///
/// The form decides how the oracle is evaluated: one point at a time for a
/// value or `StatePoints`, in batches for `Batched` or `StateBatches`.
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
#[diagnostic::on_unimplemented(
    message = "an oracle of `reconstruct` returns `Option<FiniteFieldElement<u64>>`, an `OracleValue` or a `Result` of either, not `{Self}`",
    note = "wrap a value in `Some`; value vectors of several functions are for `reconstruct_multiple`"
)]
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
/// - [`Batched<B>`](Batched), the value of the closure that
///   [`BlackBox::batched`] makes from a black box `B` that evaluates whole
///   batches of points. It returns one of the forms above per point of a
///   [`Batch`];
/// - [`StatePoints`] and [`StateBatches`], the values of the closures that
///   [`BlackBox::with_state`] makes, whose black box returns one of the forms
///   above per point.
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
#[diagnostic::on_unimplemented(
    message = "an oracle of `reconstruct_multiple` returns a value vector such as `Vec<Option<FiniteFieldElement<u64>>>`, an `Option` or `OracleValue` of one, or a `Result` of these, not `{Self}`",
    note = "single values of one function are for `reconstruct`"
)]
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

/// The special forms of a black box for [`Reconstructor::reconstruct`] and
/// [`Reconstructor::reconstruct_multiple`] (see
/// [Black boxes](crate::poly::reconstruction#black-boxes)). A plain closure
/// `|field, point| ...` needs none of them.
///
/// - [`BlackBox::batched`] wraps a black box that evaluates whole batches of
///   points, on a GPU, in a process pool or on a cluster.
/// - [`BlackBox::with_state`] adds a state that a setup prepares once per
///   prime, such as the inputs of a computation reduced modulo the prime,
///   which every thread shares; its black box evaluates points one at a time
///   ([`WithState::points`]) or in batches ([`WithState::batched`]).
///
/// The functions return closures that the reconstruction recognizes by the
/// type of their value, so they are passed where a closure goes:
/// `reconstructor.reconstruct(BlackBox::batched(|batch| ...))`.
#[derive(Debug)]
pub enum BlackBox {}

impl BlackBox {
    /// Wrap a black box that evaluates whole batches of points as an oracle
    /// of [`Reconstructor::reconstruct`] or
    /// [`Reconstructor::reconstruct_multiple`] (see
    /// [Multi-core evaluation](crate::poly::reconstruction#multi-core-evaluation)).
    ///
    /// `black_box` receives a [`Batch`] of points modulo one prime and returns
    /// one value per point, in the order of the batch, in any form that a
    /// per-point oracle may return: [`OracleOutput`] for `reconstruct`, a
    /// value vector of [`OracleValues`] for `reconstruct_multiple`. It must
    /// return at least [`Batch::required`] values and at most [`Batch::len`];
    /// the optional points at the end may be left out. A value `Err(e)` at a
    /// point ends the call with
    /// [`ReconstructionError::Oracle(e)`](ReconstructionError::Oracle) once
    /// the reconstruction needs that value, which for a
    /// [`Blocking`](Priority::Blocking) point is at once. To fail a whole
    /// batch, put an `Err` first; the vector may then be shorter. Another
    /// length ends the call with [`ReconstructionError::BatchValues`].
    ///
    /// The black box is called on the thread that called the reconstruction,
    /// one batch at a time, so it need be neither `Clone` nor `Sync`, and may
    /// borrow local data mutably; the value at a point must depend only on
    /// the prime and the point. It must be `Send`, as every oracle of
    /// `reconstruct` is: it can own its state, borrow it with `&mut`, or
    /// share it through atomics or a [`Mutex`], but not through an `Rc` or a
    /// shared reference to a `Cell` or `RefCell`. It can hand the points of a
    /// batch to threads, other processes, a GPU or a cluster. The time limit
    /// of [`max_time`](Reconstructor::max_time) is checked before each batch,
    /// not during one. For data that the black box prepares once per prime,
    /// use [`BlackBox::with_state`] with [`WithState::batched`].
    ///
    /// The result is a `Clone + Send` closure whose value, [`Batched`], tells
    /// the reconstruction to evaluate in batches. Its clones share
    /// `black_box`: reconstructions that use clones at the same time take
    /// turns calling it. Pass it to the reconstruction as it is: a closure
    /// that wraps it is called only once, with a placeholder, and never sees
    /// a point (see [Black boxes](crate::poly::reconstruction#black-boxes)).
    ///
    /// # Examples
    ///
    /// Two functions over `Z_p`, from a black box that evaluates the points of
    /// a batch in parallel threads:
    ///
    /// ```
    /// use symbolica::{poly::reconstruction::BlackBox, prelude::*};
    ///
    /// let field = Zp64::new(1_000_003);
    /// let vars = symbol!("x", "y");
    /// // x + y and 1 / (x y + 1) at one point.
    /// let values = |field: &Zp64, p: &[FiniteFieldElement<u64>]| {
    ///     let den = arith!(field, p[0] * p[1] + 1);
    ///     vec![Some(field.add(&p[0], &p[1])), (!field.is_zero(&den)).then(|| field.inv(&den))]
    /// };
    /// let mut reconstructor = RationalPolynomial::<_, u16>::reconstructor(&field, vars);
    /// let results = reconstructor.reconstruct_multiple(BlackBox::batched(|batch| {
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

    /// Start a black box with a state that `setup` prepares once per prime,
    /// such as the inputs of a computation reduced modulo the prime or a
    /// factorization. Finish it with
    /// [`WithState::points`] for a black box of one point at a time, or with
    /// [`WithState::batched`] for one of whole batches:
    ///
    /// ```text
    /// reconstructor.reconstruct_multiple(
    ///     BlackBox::with_state(|field| system.reduce_mod(field))
    ///         .points(|state, field, point| state.solve(field, point)),
    /// )?;
    /// ```
    ///
    /// `setup` receives the prime field and returns the state `S` as
    /// `Some(state)`, `None` when the prime cannot be used (for example
    /// because a denominator of the inputs vanishes modulo it), or for a setup
    /// that can fail, `Result<Option<S>, E>`. A setup kept in a variable
    /// before it is passed here needs its argument typed, as in
    /// `|field: &Zp64| ...`, as any closure that takes a reference does.
    ///
    /// - `None` answers [`OracleValue::UnusablePrime`] at every point of the
    ///   prime without calling the black box: over Q the prime is skipped, and
    ///   over `Z_p` the call fails with [`ReconstructionError::UnusablePrime`].
    /// - `Err(e)` ends the call with
    ///   [`ReconstructionError::Oracle(e)`](ReconstructionError::Oracle), as
    ///   an `Err` of the black box at a point of that prime would, without
    ///   calling the black box. When the black box can fail too, the error of
    ///   the call is that of the black box, and `E` must convert into it
    ///   with [`Into`].
    ///
    /// The reconstruction runs `setup` once for every prime at which it calls
    /// the black box, image and verification primes alike, so the number of
    /// setups of a call is [`ReconstructionStats::primes`], less the primes
    /// whose points all come from the samples of a
    /// [`replay`](Reconstructor::replay). It runs lazily,
    /// when the first point of the prime is evaluated, on one thread, also
    /// on several [`cores`](Reconstructor::cores): no point of the prime is
    /// evaluated before `setup` has returned, and the threads that need the
    /// state wait for it. `setup` may use threads of its own. The time that
    /// it takes counts against the time limit of the call (see
    /// [`max_time`](Reconstructor::max_time)), as part of the oracle call at
    /// that point, and a panic of `setup` is raised as a panic of the black
    /// box is.
    ///
    /// The black box receives the state by shared reference, on every thread
    /// that evaluates points, so `S` must be `Send + Sync`. The oracle is
    /// called for one prime at a time (see
    /// [The oracle](crate::poly::reconstruction#the-oracle)), so at most one
    /// state is alive: that of the current prime, which is dropped before the
    /// setup of the next prime runs, and when the call returns. Each call
    /// starts without states.
    ///
    /// The result of a call, its errors, the points that each function uses
    /// and [`output_stats`](Reconstructor::output_stats) are those of a plain
    /// closure that runs `setup` at every point and then the black box, as in
    /// `|field, point| setup(field).map(|state| eval(&state, field, point))`
    /// (with `UnusablePrime` for `None`), for every number of cores,
    /// lookahead and batching. So are [`stats`](Reconstructor::stats), except
    /// on several cores where they depend on the timing for the plain closure
    /// too: with [`Speculative`](Lookahead::Speculative), and after an error
    /// of the whole call (see
    /// [Multi-core evaluation](crate::poly::reconstruction#multi-core-evaluation)).
    ///
    /// Pass the closure that `points` or `batched` returns to the
    /// reconstruction as it is: a closure that wraps it is called only once,
    /// with a placeholder, and never sees a point (see
    /// [Black boxes](crate::poly::reconstruction#black-boxes)).
    ///
    /// The type of the state is fixed by `setup`, so the closures of `points`
    /// and `batched` need no type annotations:
    ///
    /// ```
    /// use std::sync::atomic::{AtomicUsize, Ordering};
    /// use symbolica::{poly::reconstruction::BlackBox, prelude::*};
    ///
    /// let x = symbol!("x");
    /// let setups = AtomicUsize::new(0);
    /// // f = 1 / (x + 12345678901234567890), whose constant the setup reduces
    /// // modulo each prime once.
    /// let setup = |field: &Zp64| {
    ///     setups.fetch_add(1, Ordering::Relaxed);
    ///     Some(field.to_element(12345678901234567890))
    /// };
    /// let mut reconstructor = RationalPolynomial::<_, u16>::reconstructor(&Z, x).cores(4);
    /// let f = reconstructor.reconstruct(BlackBox::with_state(setup).points(|c, field, p| {
    ///     let den = field.add(&p[0], c);
    ///     (!field.is_zero(&den)).then(|| field.inv(&den))
    /// }))?;
    /// assert_eq!(setups.load(Ordering::Relaxed), reconstructor.stats().primes);
    ///
    /// // The same, in batches; a setup that can fail.
    /// let g = reconstructor.reconstruct(
    ///     BlackBox::with_state(|field| Ok::<_, std::io::Error>(Some(field.to_element(12345678901234567890))))
    ///         .batched(|c, batch| {
    ///             let field = batch.field();
    ///             batch
    ///                 .points()
    ///                 .map(|p| {
    ///                     let den = field.add(&p[0], c);
    ///                     (!field.is_zero(&den)).then(|| field.inv(&den))
    ///                 })
    ///                 .collect()
    ///         }),
    /// )?;
    /// assert_eq!(f, g);
    /// let expected: RationalPolynomial<_, u16> =
    ///     parse!("1/(x+12345678901234567890)").to_rational_polynomial(&Q, &Z, x);
    /// assert_eq!(f, expected);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn with_state<Setup, T>(setup: Setup) -> WithState<Setup, T>
    where
        Setup: FnMut(&Zp64) -> T + Send,
        T: sealed::SetupValue,
    {
        WithState {
            setup,
            value: PhantomData,
        }
    }
}

/// A black box with a state per prime, started by [`BlackBox::with_state`]
/// with its setup; [`points`](Self::points) or [`batched`](Self::batched)
/// adds the black box that evaluates the points.
///
/// `Setup` is the setup and `T` the type of its value, `Option<S>` or
/// `Result<Option<S>, E>` for a state `S`.
pub struct WithState<Setup, T> {
    setup: Setup,
    value: PhantomData<fn() -> T>,
}

impl<Setup, T> fmt::Debug for WithState<Setup, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WithState").finish_non_exhaustive()
    }
}

impl<Setup, T> WithState<Setup, T>
where
    Setup: FnMut(&Zp64) -> T + Send,
    T: sealed::SetupValue<State: Send + Sync>,
{
    /// The oracle of [`Reconstructor::reconstruct`] or
    /// [`Reconstructor::reconstruct_multiple`] that evaluates one point at a
    /// time with `eval`, which receives the state of the prime (see
    /// [`BlackBox::with_state`]), the prime field and the point.
    ///
    /// `eval` returns a value in any form of a per-point oracle:
    /// [`OracleOutput`] for `reconstruct`, a value vector of
    /// [`OracleValues`] for `reconstruct_multiple`. It is `Clone + Send` as a
    /// plain closure is, and on several [`cores`](Reconstructor::cores) each
    /// worker thread clones it once, so its scratch space belongs in the
    /// closure and its prepared data in the state.
    ///
    /// The state is shared by reference, so an object that changes while it
    /// evaluates, such as an
    /// [`ExpressionEvaluator`](crate::evaluate::ExpressionEvaluator), whose
    /// `evaluate` takes `&mut self`, cannot be used in it directly. Either put
    /// it behind a [`Mutex`] in the state, whose calls then take turns, or let
    /// each clone of `eval` copy it from the state when the prime changes,
    /// which keeps one copy per worker thread alive:
    ///
    /// ```
    /// use symbolica::{poly::reconstruction::BlackBox, prelude::*};
    ///
    /// type Element = FiniteFieldElement<u64>;
    ///
    /// /// Evaluates `c / (x + c)` with a buffer that it reuses.
    /// #[derive(Clone)]
    /// struct Evaluator {
    ///     c: Element,
    ///     buffer: Vec<Element>,
    /// }
    ///
    /// impl Evaluator {
    ///     fn evaluate(&mut self, field: &Zp64, x: &Element) -> Option<Element> {
    ///         self.buffer.clear();
    ///         self.buffer.push(field.add(x, &self.c));
    ///         let den = &self.buffer[0];
    ///         (!field.is_zero(den)).then(|| arith!(field, &self.c / den))
    ///     }
    /// }
    ///
    /// let x = symbol!("x");
    /// let mut reconstructor = RationalPolynomial::<_, u16>::reconstructor(&Z, x).cores(4);
    /// // The copy of this clone, and the prime that it was copied at.
    /// let mut copy: Option<(u64, Evaluator)> = None;
    /// let f = reconstructor.reconstruct(
    ///     BlackBox::with_state(|field| Some(Evaluator { c: field.to_element(3), buffer: vec![] }))
    ///         .points(move |shared, field, point| {
    ///             if copy.as_ref().map(|(prime, _)| *prime) != Some(field.get_prime()) {
    ///                 copy = Some((field.get_prime(), shared.clone()));
    ///             }
    ///             copy.as_mut().unwrap().1.evaluate(field, &point[0])
    ///         }),
    /// )?;
    /// assert_eq!(f.numerator.degree(0), 0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// A black box of [`batched`](Self::batched) is called on one thread and
    /// can keep a single copy the same way.
    ///
    /// The result is a `Clone + Send` closure whose value, [`StatePoints`],
    /// tells the reconstruction to evaluate with a state; its clones share
    /// `setup` and `eval`, and each call of the reconstruction sets up its
    /// own states.
    pub fn points<Eval, O>(
        self,
        eval: Eval,
    ) -> impl FnMut(&Zp64, &[FiniteFieldElement<u64>]) -> StatePoints<Setup, Eval> + Clone + Send
    where
        Eval: FnMut(&T::State, &Zp64, &[FiniteFieldElement<u64>]) -> O + Clone + Send,
    {
        let shared = Arc::new(black_box::Parts::new(self.setup, eval));
        move |_: &Zp64, _: &[FiniteFieldElement<u64>]| StatePoints(shared.clone())
    }

    /// The oracle of [`Reconstructor::reconstruct`] or
    /// [`Reconstructor::reconstruct_multiple`] that evaluates whole batches of
    /// points with `eval`, which receives the state of the prime of the batch
    /// (see [`BlackBox::with_state`]) and the [`Batch`].
    ///
    /// `eval` is the batch black box of [`BlackBox::batched`], with the state
    /// as its first argument, and the rules there apply: it returns one value
    /// per point and is called on the calling thread, one batch at a time.
    /// At a prime whose setup returned `None` or an error, the batches are
    /// answered without calling `eval`.
    ///
    /// The result is a `Clone + Send` closure whose value, [`StateBatches`],
    /// tells the reconstruction to evaluate in batches with a state; its
    /// clones share `setup` and `eval`, and each call of the reconstruction
    /// sets up its own states.
    pub fn batched<Eval, O>(
        self,
        eval: Eval,
    ) -> impl FnMut(&Zp64, &[FiniteFieldElement<u64>]) -> StateBatches<Setup, Eval> + Clone + Send
    where
        Eval: FnMut(&T::State, &Batch<'_>) -> Vec<O> + Send,
    {
        let shared = Arc::new(black_box::Parts::new(self.setup, eval));
        move |_: &Zp64, _: &[FiniteFieldElement<u64>]| StateBatches(shared.clone())
    }
}

/// A black box with a state per prime that evaluates one point at a time:
/// the value of the closure that [`WithState::points`] returns, which hands
/// the reconstruction the setup and the black box (see there). It has no use
/// of its own.
///
/// The reconstruction calls that closure once, with a placeholder field and
/// an empty point, to take them.
pub struct StatePoints<Setup, Eval>(Arc<black_box::Parts<Setup, Eval>>);

impl<Setup, Eval> fmt::Debug for StatePoints<Setup, Eval> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StatePoints").finish_non_exhaustive()
    }
}

/// A black box with a state per prime that evaluates whole batches of
/// points: the value of the closure that [`WithState::batched`] returns,
/// which hands the reconstruction the setup and the batch black box (see
/// there). It has no use of its own.
///
/// The reconstruction calls that closure once, with a placeholder field and
/// an empty point, to take them.
pub struct StateBatches<Setup, Eval>(Arc<black_box::Parts<Setup, Eval>>);

impl<Setup, Eval> fmt::Debug for StateBatches<Setup, Eval> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StateBatches").finish_non_exhaustive()
    }
}

/// A black box that evaluates whole batches of points: the value of the
/// closure that [`BlackBox::batched`] returns, which hands the reconstruction
/// the batch black box `B` (see there). It has no use of its own.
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
    /// The batch black box of the closure `black_box` of [`BlackBox::batched`],
    /// which ignores its arguments.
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

/// The prime of the field with which the closure of [`BlackBox::batched`] is
/// called to take its batch black box: any odd number serves, since that closure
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

/// Points modulo one prime that a batch black box (see [`BlackBox::batched`])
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
///   [Multi-core evaluation](crate::poly::reconstruction#multi-core-evaluation)).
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
        // Not `chunks_exact`, which rejects the points without coordinates
        // of a number.
        let (points, variables) = (self.points, self.variables);
        (0..self.len()).map(move |index| &points[index * variables..(index + 1) * variables])
    }

    /// Evaluate one function at all points in batch order using [`Zp64Lanes`].
    /// `N` must be a positive multiple of four. Each argument holds one
    /// variable across `N` points. The lanes must compute independently.
    /// See [Several points at once with SIMD](crate::poly::reconstruction#several-points-at-once-with-simd).
    ///
    /// Return `None` if any lane encounters a pole. In that case each point
    /// in the group is retried with the same point in every lane, so only
    /// poles return `None` in the result. A short last group repeats its
    /// last point to fill the unused lanes.
    pub fn evaluate_lanes<const N: usize>(
        &self,
        mut evaluate: impl FnMut(&Zp64Lanes<N>, &[Zp64LaneElement<N>]) -> Option<Zp64LaneElement<N>>,
    ) -> Vec<Option<FiniteFieldElement<u64>>> {
        let ring = Zp64Lanes::<N>::from_field(self.field.clone());
        let mut args = vec![ring.zero(); self.variables];
        let mut values = Vec::with_capacity(self.len());
        for start in (0..self.len()).step_by(N) {
            let count = N.min(self.len() - start);
            for (v, arg) in args.iter_mut().enumerate() {
                *arg = Zp64LaneElement::from_lanes(std::array::from_fn(|i| {
                    self.point(start + i.min(count - 1))[v]
                }));
            }
            if let Some(value) = evaluate(&ring, &args) {
                values.extend(value.to_lanes().into_iter().take(count).map(Some));
            } else if count == 1 {
                values.push(None);
            } else {
                for i in start..start + count {
                    for (arg, x) in args.iter_mut().zip(self.point(i)) {
                        *arg = Zp64LaneElement::splat(x);
                    }
                    values.push(evaluate(&ring, &args).map(|value| value.lane(0)));
                }
            }
        }
        values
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
    /// [`Lookahead::Speculative`]). Optional: a batched oracle may leave out
    /// any number of the trailing points of this priority, and on several
    /// [`cores`](Reconstructor::cores) such points are evaluated only by
    /// threads that have nothing else to do.
    Speculative,
}

/// Which points a batched oracle (see [`BlackBox::batched`]), or a per-point
/// oracle on several [`cores`](Reconstructor::cores), evaluates before the
/// reconstruction asks for them (see [`Reconstructor::lookahead`]).
///
/// For an oracle that follows the rules of
/// [The oracle](crate::poly::reconstruction#the-oracle), the setting never
/// changes the result of a call that returns, the error of a call that
/// fails, or the points that each function uses
/// ([`Reconstructor::output_stats`]). It changes how many points a batch
/// holds or several threads can evaluate at once, and with `Speculative` how
/// many points are evaluated.
///
/// For a [`Rational`] number, which has one point per prime, the variants
/// choose which primes a per-point oracle on several cores evaluates ahead:
/// none, windows of `cores` primes (`Certain`), or a rolling window of
/// `cores` primes (`Speculative`). For numbers all three are deterministic
/// (see [Rational numbers](crate::poly::reconstruction#rational-numbers)).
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
    ///
    /// For a [`Rational`] number, of which nothing beyond the next prime is
    /// certain, it means a fixed window instead: on `n` cores, the primes in
    /// windows of `n`, so `n · ⌈J/n⌉` calls for a number that `J` calls
    /// reconstruct on one core. A small number, which takes two, then makes
    /// `n` calls, of which up to `n - 2` are unused; which they are does not
    /// depend on the timing.
    #[default]
    Certain,
    /// Also the points that the reconstruction may ask for
    /// ([`Priority::Speculative`]), for a call on several
    /// [`cores`](Reconstructor::cores) whose reconstruction is held up by
    /// steps that read their points one after another:
    ///
    /// - A univariate Thiele interpolation, until a candidate agrees with a
    ///   sample, announces the samples after those that it will certainly
    ///   read: as many as it has read, plus one, up to `cores` samples ahead
    ///   in all. It does not know its degrees, and so its length, before its
    ///   end.
    /// - A BMA sequence announces up to `cores` samples after its next
    ///   possible recovery.
    /// - Before they start, the first few samples of the slices along the
    ///   other variables that `Automatic` surveys, and those of the first row
    ///   of every stage of balanced Zippel.
    ///
    /// On several cores, a thread evaluates a speculative point only when
    /// no other point waits, and those still waiting when the
    /// reconstruction moves on to the next prime are dropped. A
    /// [`BlackBox::batched`] oracle gets them after the required points of a
    /// batch, and may leave out any number of them at the end (see
    /// [`Batch::required`]); with it, `cores` sets only how far ahead the
    /// reconstruction speculates (and with several functions the lanes), so it
    /// is best set to the number of points that the oracle evaluates at once. A
    /// batch is formed only when the reconstruction waits for a point, so the
    /// batches become fewer and larger.
    ///
    /// The cost is the speculative points that are evaluated and never
    /// used, counted in [`ReconstructionStats::unused_probes`]: at most
    /// about `cores` per interpolation or sequence, so most for many short
    /// ones. On 8 cores with an oracle that costs nothing, so that idle
    /// threads evaluate every speculative point, they were a few percent of
    /// the points used, at most about a quarter, on reconstructions of
    /// hundreds of points or more, and up to about two thirds on small ones
    /// of a few dozen points. Which speculative points are evaluated depends
    /// on the timing of the threads, so `probes` and `unused_probes` may
    /// vary between runs; the result, the points that each function uses
    /// ([`Reconstructor::output_stats`]) and the error of a call that fails
    /// do not. A point announced ahead also counts against
    /// [`max_probes`](Reconstructor::max_probes) until it is used.
    ///
    /// Use it when an oracle call is expensive enough that idle cores are
    /// the bottleneck and extra calls cost little: it pays off most for
    /// functions of high degree in some variable, whose slices are long, at
    /// eight cores or more. With few cores, or many functions of
    /// [`reconstruct_multiple`](Reconstructor::reconstruct_multiple) that
    /// keep the cores busy already, it gains little.
    Speculative,
}

/// The method of [`Reconstructor::reconstruct_multiple`] for rational outputs
/// when the settings ask for [`ReconstructionMethod::Automatic`]. The method of
/// a call with several outputs is chosen once for all of them, so that they
/// request the same points, and `Automatic` chooses per output from its
/// slices.
///
/// Balanced Zippel was measured against Cuyt–Lee, the other method that
/// needs no structure of the functions, on families of 1 to 256 rational
/// functions in 2 to 5 variables shaped like the coefficients of an
/// integration-by-parts reduction (shared linear and quadratic denominator
/// factors, numerators of 6 to 80 terms, some zero and constant functions),
/// over `Z_p` and Q, with and without the denominators as hints: 80 pairs of
/// calls. Cuyt–Lee made more oracle calls in every pair, 1.1 to 2.9 times as
/// many, and 1.2 to 2.1 times as many in the geometric mean over the numbers
/// of variables. Its functions also share fewer points: its calls made 1.1 to
/// 1.6 times the oracle calls of the costliest function alone, against 1.0 to
/// 1.4 for balanced Zippel (geometric means). And it spent 1.3 to 1.7 times
/// as much time outside the oracle. So balanced Zippel stays.
///
/// When this changes, also change the docs that name it (the method table and
/// "Several functions at once" in the module documentation,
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
/// function asked for a value since its last usable one. Other functions
/// can affect which primes it visits by sharing verification primes.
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
/// use symbolica::{poly::reconstruction::OracleValue, prelude::*};
///
/// #[derive(Debug)]
/// struct Cancelled;
///
/// // f = 1 / (c x + 1), from an oracle that divides by c. The prime c, which
/// // is the first image prime of the reconstruction, cannot be used.
/// let c = 2_305_843_009_213_693_967u64;
/// let x = symbol!("x");
/// let mut reconstructor = RationalPolynomial::<_, u16>::reconstructor(&Z, x);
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
///     parse!("1/(2305843009213693967*x+1)").to_rational_polynomial(&Q, &Z, x);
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

/// One recorded answer of a black box, which [`Reconstructor::replay`] gives
/// to a later call in place of the black box (see
/// [Replaying recorded values](crate::poly::reconstruction#replaying-recorded-values)):
/// the value or values at a point modulo a prime, or a prime at which the
/// black box cannot be evaluated.
///
/// The prime, the coordinates of the point and the values are integers, the
/// residues in `[0, prime)` that
/// [`Zp64::from_element`](crate::domains::finite_field::FiniteFieldCore::from_element)
/// gives, as do [`Batch::residues`] and [`Batch::prime`] for the points of a
/// batch. The point has one coordinate per variable, in the order given to
/// [`Reconstructor::new`], or for a [`Rational`] number those of
/// [`sample_point`](Reconstructor::sample_point), none by default.
///
/// - [`value`](Self::value) records the answer of a black box of
///   [`Reconstructor::reconstruct`]: the value, or `None` where it has none
///   (`None`, or [`OracleValue::Unusable`]).
/// - [`values`](Self::values) records the answer of a black box of
///   [`Reconstructor::reconstruct_multiple`]: one value per function, or
///   `None` instead of the vector where no function has one.
/// - [`unusable_prime`](Self::unusable_prime) records an
///   [`OracleValue::UnusablePrime`] answer, or the `None` of the setup of
///   [`BlackBox::with_state`], for every point of the prime that has no
///   sample of its own.
///
/// An `Err` of the black box has no sample: a call that replays the others
/// calls the black box there again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplaySample {
    prime: u64,
    /// The residues of the coordinates; empty for an unusable prime.
    point: Box<[u64]>,
    value: replay::Recorded,
}

impl ReplaySample {
    /// The answer of a black box of [`Reconstructor::reconstruct`] at `point`
    /// modulo `prime`: `value`, or `None` where the function has no value.
    pub fn value(prime: u64, point: impl Into<Box<[u64]>>, value: Option<u64>) -> Self {
        Self {
            prime,
            point: point.into(),
            value: value.map_or(replay::Recorded::NoValue, replay::Recorded::Value),
        }
    }

    /// The answer of a black box of [`Reconstructor::reconstruct_multiple`]
    /// at `point` modulo `prime`: a value per function, `None` where one has
    /// no value, or `None` instead of the vector where none has one.
    pub fn values(
        prime: u64,
        point: impl Into<Box<[u64]>>,
        values: Option<Vec<Option<u64>>>,
    ) -> Self {
        Self {
            prime,
            point: point.into(),
            value: values.map_or(replay::Recorded::NoValue, |values| {
                replay::Recorded::Values(values.into())
            }),
        }
    }

    /// `prime` cannot be used: the black box answered
    /// [`OracleValue::UnusablePrime`] there, or the setup of
    /// [`BlackBox::with_state`] returned `None`. It answers every point of the
    /// prime that has no sample of its own, for
    /// [`Reconstructor::reconstruct`] and
    /// [`Reconstructor::reconstruct_multiple`] alike. So a black box that
    /// gave values at some points of a prime before it declared the prime
    /// unusable is replayed as it ran. A sample recorded by a call with other
    /// settings answers the points of this call at the prime as well, so
    /// this call may skip a prime at which its own points would have had
    /// values; its result stays the same.
    pub fn unusable_prime(prime: u64) -> Self {
        Self {
            prime,
            point: Box::new([]),
            value: replay::Recorded::UnusablePrime,
        }
    }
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
/// [module documentation](crate::poly::reconstruction#limits-and-errors)).
/// One reconstructor serves any number of calls, each with its own oracle.
///
/// The associated functions `reconstruct` of the output types, such as
/// [`RationalPolynomial::reconstruct`], are shorthands for
/// `Reconstructor::new(ring, variables).reconstruct(oracle)`.
///
/// A [`Rational`] number has no variables: start from
/// `Rational::reconstructor()` of [`RationalReconstruction`] (see
/// [Rational numbers](crate::poly::reconstruction#rational-numbers)).
///
/// `T` is rarely named in full: the ring argument determines its coefficient
/// ring, so a type annotation of the result that names the kind of output and
/// the exponent type suffices, or the `reconstructor` function of the kind of
/// output with the exponent type alone:
///
/// ```
/// use symbolica::{poly::reconstruction::Reconstructor, prelude::*};
///
/// let field = Zp64::new(1_000_003);
/// let x = symbol!("x");
/// // f = 1 / (x^2 + 1)
/// let oracle = |field: &Zp64, p: &[FiniteFieldElement<u64>]| {
///     let den = arith!(field, &p[0] ^ 2 + 1);
///     (!field.is_zero(&den)).then(|| field.inv(&den))
/// };
///
/// let mut reconstructor = Reconstructor::new(&field, x)
///     .max_degree(500)
///     .max_probes(100_000);
/// let f: RationalPolynomial<_, u16> = reconstructor.reconstruct(oracle)?;
/// assert_eq!(f.denominator.degree(0), 2);
/// assert!(reconstructor.stats().probes > 0);
///
/// // The same reconstruction, with the kind of output in the constructor.
/// let mut reconstructor = RationalPolynomial::<_, u16>::reconstructor(&field, x)
///     .max_degree(500)
///     .max_probes(100_000);
/// assert_eq!(reconstructor.reconstruct(oracle)?, f);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct Reconstructor<T: ReconstructionOutput> {
    ring: T::Ring,
    /// The variables, or why the argument of [`Reconstructor::new`] gives
    /// none: a call fails with this message as `InvalidSettings`.
    variables: std::result::Result<Arc<Vec<PolyVariable>>, String>,
    settings: Settings,
    /// The work of the last call.
    stats: ReconstructionStats,
    /// The work of each output of the last call.
    output_stats: Vec<ReconstructionStats>,
    /// The callback of [`Reconstructor::on_progress`], which the clones
    /// share.
    progress: Option<Arc<Mutex<progress::Callback<T>>>>,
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
            progress: self.progress.clone(),
        }
    }
}

impl<T: ReconstructionOutput> fmt::Debug for Reconstructor<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Reconstructor")
            .field("ring", &self.ring)
            .field(
                "variables",
                match &self.variables {
                    Ok(variables) => variables as &dyn fmt::Debug,
                    Err(message) => message,
                },
            )
            .field("settings", &self.settings)
            .field("on_progress", &self.progress.is_some())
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
    /// `variables` takes the forms that
    /// [`to_polynomial`](crate::atom::AtomCore::to_polynomial) takes, see
    /// [`IntoVariableMap`]: a symbol, a tuple such as `symbol!("x", "y")`, an
    /// array, slice or `Vec` of symbols or of atoms that are variables, or an
    /// `Arc<Vec<PolyVariable>>`, which is shared rather than copied, for
    /// example with the polynomials of a hint or of a later conversion. The
    /// order of `variables` affects the cost, not the result. The reconstructor
    /// keeps a copy of `ring` and the variables (an `Arc` is shared) for all
    /// its calls.
    ///
    /// Like the setters, `new` does not check its arguments: variables that
    /// cannot be converted, such as the atom `x + 1`, an empty list, and `()`
    /// or `None`, which leave the variables to be discovered and so give none
    /// here, make every call fail with [`ReconstructionError::InvalidSettings`]
    /// before the oracle is called. A [`Rational`] number is the exception:
    /// it has no variables, so it takes `()`, `None` or an empty list, and
    /// any variable makes its calls fail with `InvalidSettings` (see
    /// [`sample_point`](Reconstructor::sample_point) for the point of a
    /// function).
    pub fn new(ring: &T::Ring, variables: impl IntoVariableMap) -> Self {
        let variables = variables.into_var_map().and_then(|variables| {
            if T::NUMBER {
                return match variables {
                    Some(variables) if !variables.is_empty() => Err(
                        "a number has no variables: give `()`, and the point of a function \
                         with `sample_point`"
                            .to_owned(),
                    ),
                    _ => Ok(Arc::new(Vec::new())),
                };
            }
            variables.ok_or_else(|| {
                "the variables must be given: `()` or `None` leaves them to be discovered, \
                 which a reconstruction cannot do"
                    .to_owned()
            })
        });
        Self {
            ring: ring.clone(),
            variables,
            settings: Settings::default(),
            stats: ReconstructionStats::default(),
            output_stats: Vec::new(),
            progress: None,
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
    /// wrapped with [`BlackBox::batched`] receives whole batches of points
    /// instead, on the calling thread (see
    /// [Multi-core evaluation](crate::poly::reconstruction#multi-core-evaluation)),
    /// and [`BlackBox::with_state`] adds a state that is prepared once per
    /// prime (see [Black boxes](crate::poly::reconstruction#black-boxes)).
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
    /// - [`ReconstructionError::BatchValues`] when a [`BlackBox::batched`] oracle
    ///   returned too few or too many values for a batch;
    /// - [`ReconstructionError::DegreeLimit`] when no candidate verifies at the
    ///   largest degree bound, and [`ReconstructionError::NoValues`] when a
    ///   round of attempts gets no value at all (over Q, such prime images are
    ///   skipped, see [`ReconstructionError::PrimeLimit`]);
    /// - [`ReconstructionError::PrimeLimit`] over Q, when the lifting runs out
    ///   of primes;
    /// - [`ReconstructionError::BadPrimeLimit`] when a verified recovery
    ///   exceeds [`max_bad_primes`](Self::max_bad_primes);
    /// - [`ReconstructionError::NotAPolynomial`] for a polynomial output whose
    ///   function has a non-constant denominator, unless the method is
    ///   [`PolynomialBma`](ReconstructionMethod::PolynomialBma), which fails
    ///   with `DegreeLimit` (over Q `PrimeLimit`) instead;
    /// - [`ReconstructionError::ProbeLimit`],
    ///   [`ReconstructionError::AttemptLimit`] and
    ///   [`ReconstructionError::TimeLimit`] when a limit of the settings
    ///   is reached;
    /// - [`ReconstructionError::Interrupted`] when [`interrupt_check`](Self::interrupt_check)
    ///   requests cancellation;
    /// - [`ReconstructionError::Stopped`] when the callback of
    ///   [`on_progress`](Self::on_progress) stopped the call before the
    ///   function finished.
    ///
    /// A [`Rational`] number fails only with the errors of the whole call,
    /// `PrimeLimit`, `BadPrimeLimit`, `Stopped` and `ProbeLimit` (see
    /// [Rational numbers](crate::poly::reconstruction#rational-numbers)).
    ///
    /// Over a prime field the call terminates also without limits. An
    /// explicitly chosen BMA method can take very long before that on an
    /// oracle that does not fit it, see [`ReconstructionMethod::PolynomialBma`];
    /// `max_probes` or [`max_time`](Self::max_time) bounds the work. Over Q,
    /// an oracle that is not the reduction of one function with rational
    /// coefficients may need `max_primes` or `max_time` to stop.
    ///
    /// # Panics
    ///
    /// When the oracle panics. With [`cores`](Self::cores) above one, a panic
    /// on a worker thread is raised again on this thread, once every worker
    /// has finished its current call. With cores above one, or a
    /// [`BlackBox::batched`] oracle, the oracle is also called at points
    /// evaluated ahead that no function may use (counted in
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
        let settings = self.call_settings(threads);
        if T::NUMBER {
            let (results, mut oracle_error) = self.run_session_on_prime_window(
                oracle,
                threads,
                Some(1),
                &settings,
                |value: O| store::Answer::of_value(value.into_result()),
            );
            return self
                .only_result(results)
                .map_err(|error| error.into_public(&mut oracle_error));
        }
        // The only function runs on the calling thread.
        let (results, mut oracle_error) = self.run_session_on_threads(
            oracle,
            threads,
            1,
            store::Store::single(settings.replay.clone()),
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

    /// The settings of a call that starts now on `threads` threads, the
    /// value of [`threads`](Self::threads): with the deadline of
    /// [`max_time`](Self::max_time) fixed now, and `cores` capped by the
    /// license, since it also sets how far ahead [`Lookahead::Speculative`]
    /// reads, so that a call without a license for several threads does
    /// exactly what one with `cores(1)` does. A count of zero stays, to be
    /// rejected as invalid.
    fn call_settings(&self, threads: usize) -> Settings {
        Settings {
            cores: self.settings.cores.min(threads),
            deadline: self.settings.deadline.start(self.settings.max_time),
            replay: self.call_replay(),
            ..self.settings.clone()
        }
    }

    /// The replay of a call that starts now, with none of its samples used
    /// yet, if the settings have one (see [`replay`](Self::replay)).
    fn call_replay(&self) -> Option<Arc<replay::Replay>> {
        self.settings
            .replay
            .as_ref()
            .map(|replay| Arc::new(replay.restart()))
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
            deadline: self.settings.deadline.start(self.settings.max_time),
            replay: self.call_replay(),
            ..self.settings.clone()
        };
        let mut values = session::SingleOracle::new(
            |field: &Zp64, point: &[Element]| {
                oracle(field, point).into_result().map_err(|error| {
                    oracle_error = Some(error);
                    Error::Oracle
                })
            },
            settings.replay.clone(),
            settings.deadline.clone(),
        );
        let results = self.run_session(&mut values, &settings);
        drop(values);
        self.only_result(results)
            .map_err(|error| error.into_public(&mut oracle_error))
    }

    /// [`reconstruct`](Self::reconstruct) with the batch black box of a
    /// [`BlackBox::batched`] oracle, called on this thread.
    fn reconstruct_batches<B, O>(
        &mut self,
        black_box: &mut B,
    ) -> std::result::Result<T, ReconstructionError<O::Error>>
    where
        B: FnMut(&Batch<'_>) -> Vec<O>,
        O: sealed::PointOutput,
    {
        let settings = self.call_settings(self.threads());
        let (results, mut oracle_error) = self.run_session_in_batches(
            black_box,
            1,
            store::Store::single(settings.replay.clone()),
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
    /// [`BlackBox::batched`] receives whole batches of points, with one value
    /// vector per point (see
    /// [Multi-core evaluation](crate::poly::reconstruction#multi-core-evaluation)).
    /// Each function is reconstructed as by `reconstruct`, with these
    /// differences:
    ///
    /// - The oracle is called at most once per point and prime, and the
    ///   functions read their values at a point from that call. Functions
    ///   reconstructed with the same settings request largely the same points,
    ///   so the oracle calls are usually far fewer than the sum of the calls
    ///   of separate reconstructions, and close to the largest of them.
    /// - The method is the same for all functions:
    ///   [`Automatic`](ReconstructionMethod::Automatic) becomes
    ///   [`BalancedZippel`](ReconstructionMethod::BalancedZippel) for rational
    ///   outputs, whatever the number of functions, since it needed fewer
    ///   oracle calls than `CuytLee` on every family of functions measured,
    ///   while a polynomial output keeps `Automatic`. With a single function,
    ///   the call does the same work as `reconstruct` with this method.
    /// - Over Q, the oracle is called for one prime at a time and never
    ///   returns to a prime once the next one has started. By default, a
    ///   candidate is checked at the next image prime needed by another
    ///   function if it exceeds 2^61. For example, a constant can be checked
    ///   at the second prime used to lift a large coefficient. Each check
    ///   uses a fresh prime for that candidate. When no suitable image is
    ///   needed, checks use dedicated primes. To always use dedicated primes,
    ///   set [`verify_on_image_primes(false)`](Self::verify_on_image_primes).
    /// - [`OracleValue::UnusablePrime`] skips the prime for every function
    ///   that asks for a value there, after one oracle call at it on one core,
    ///   and
    ///   [`MAX_CONSECUTIVE_UNUSABLE_PRIMES`] counts the unusable primes of
    ///   each function by itself.
    /// - [`max_probes`](Self::max_probes) and
    ///   [`max_attempts`](Self::max_attempts) limit each function by itself:
    ///   a point counts for every function that uses it, whether or not
    ///   another function requested it first. [`max_primes`](Self::max_primes)
    ///   and [`max_time`](Self::max_time) limit the whole call.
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
    ///   To bound the memory, reconstruct the functions in groups.
    ///
    /// With [`cores`](Self::cores) above one, up to that many functions are
    /// reconstructed at once, with a per-point or a [`BlackBox::batched`]
    /// oracle (see [Multi-core
    /// evaluation](crate::poly::reconstruction#multi-core-evaluation)). The
    /// results, the points of each function and the errors are those of one core.
    ///
    /// Changing the set or order of outputs can change the primes, points
    /// and work of an output. For reproducible sampling or replay, keep the
    /// same outputs in the same order with the same settings. Besides shared
    /// verification, [denominator hints](Self::output_denominator_hint) can
    /// raise the degree bounds for all outputs, and a
    /// [denominator group](Self::shared_denominator_group) can reduce the
    /// points its members need. The experimental reuse of factors from
    /// earlier outputs applies only on one core.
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
    /// - [`ReconstructionError::BatchValues`] when a [`BlackBox::batched`] oracle
    ///   returned too few or too many value vectors for a batch;
    /// - [`ReconstructionError::TimeLimit`] when the time limit has passed;
    /// - [`ReconstructionError::Interrupted`] when [`interrupt_check`](Self::interrupt_check)
    ///   requests cancellation;
    /// - when the oracle never returned a value vector, so that the number of
    ///   functions is unknown, the error that ended the reconstruction of the
    ///   first function, such as [`ReconstructionError::NoValues`] over a
    ///   prime field or [`ReconstructionError::PrimeLimit`] over Q, or
    ///   [`ReconstructionError::Stopped`] when the callback of
    ///   [`on_progress`](Self::on_progress) stopped the call.
    ///
    /// The functions check the length of a value vector and the functions
    /// that the output hints name when they use it, and meet an oracle `Err`
    /// at a point that they use. When several functions meet such an error,
    /// the call reports that of the function with the lowest index, also on
    /// several [`cores`](Self::cores), whatever the timing. A timeout or
    /// interruption stops every function at once.
    ///
    /// Otherwise each function has its own result: the function, or the error
    /// of its reconstruction, as [`reconstruct`](Self::reconstruct) describes
    /// them (`DegreeLimit`, `NoValues`, `PrimeLimit`, `BadPrimeLimit`, `NotAPolynomial`,
    /// `ProbeLimit`, `AttemptLimit`, and `Stopped` for the functions that had
    /// not finished when the callback of [`on_progress`](Self::on_progress)
    /// stopped the call). One function that fails does not stop the others.
    /// An oracle whose first vector is empty gives `Ok` with no results, unless an output hint names a function. Such a call ends at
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
    /// use symbolica::prelude::*;
    ///
    /// let vars = symbol!("x", "y");
    /// let mut reconstructor = RationalPolynomial::<_, u16>::reconstructor(&Z, vars);
    /// let results = reconstructor.reconstruct_multiple(|field, p| {
    ///     let den = arith!(field, p[0] + p[1] + 1);
    ///     if field.is_zero(&den) {
    ///         return None;
    ///     }
    ///     let inverse = field.inv(&den);
    ///     // x / (x + y + 1) and y^2 / (3 (x + y + 1))
    ///     let second = arith!(field, &(&p[1] ^ 2) / &3);
    ///     Some(vec![
    ///         Some(field.mul(&p[0], &inverse)),
    ///         Some(field.mul(&second, &inverse)),
    ///     ])
    /// })?;
    /// let expected = ["x/(x+y+1)", "y^2/(3*x+3*y+3)"];
    /// for (result, expected) in results.into_iter().zip(expected) {
    ///     let expected: RationalPolynomial<_, u16> =
    ///         parse!(expected).to_rational_polynomial(&Q, &Z, vars);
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
            ..self.call_settings(threads)
        };
        if T::NUMBER {
            let (results, mut oracle_error) =
                self.run_session_on_prime_window(oracle, threads, None, &settings, |values: O| {
                    store::Answer::of_values(values.into_values())
                });
            return Self::multiple_results(results, &mut oracle_error);
        }
        // Up to one function per thread reconstructs at once.
        let (results, mut oracle_error) = self.run_session_on_threads(
            oracle,
            threads,
            threads,
            store::Store::multiple(settings.last_hinted_output(), settings.replay.clone()),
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
            deadline: self.settings.deadline.start(self.settings.max_time),
            replay: self.call_replay(),
            ..self.settings.clone()
        };
        let mut values = session::MultipleOracle::new(
            |field: &Zp64, point: &[Element]| {
                oracle(field, point).into_values().map_err(|error| {
                    oracle_error = Some(error);
                    Error::Oracle
                })
            },
            settings.replay.clone(),
            settings.last_hinted_output(),
            settings.deadline.clone(),
        );
        let results = self.run_session(&mut values, &settings);
        drop(values);
        Self::multiple_results(results, &mut oracle_error)
    }

    /// [`reconstruct_multiple`](Self::reconstruct_multiple) with the batch
    /// black box of a [`BlackBox::batched`] oracle, called on this thread.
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
        // One lane per licensed core (see `cores`). The numbers of a phase
        // read one value each, which leaves nothing to run at once.
        let threads = self.threads();
        let lanes = if T::NUMBER { 1 } else { threads };
        let settings = Settings {
            multiple: true,
            ..self.call_settings(threads)
        };
        let (results, mut oracle_error) = self.run_session_in_batches(
            black_box,
            lanes,
            store::Store::multiple(settings.last_hinted_output(), settings.replay.clone()),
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
    /// [`OracleValue::UnusablePrime`]. With a [`BlackBox::batched`] oracle, or on
    /// several [`cores`](Self::cores), `probes` counts the points evaluated,
    /// including `unused_probes`, those that no function used, and `batches`
    /// the calls of a batched oracle. On several cores, `probes` and
    /// `unused_probes` depend on the timing of the threads with
    /// [`Lookahead::Speculative`], and after a call that ended with an error of
    /// the whole call or at an empty first value vector (see
    /// [Multi-core evaluation](crate::poly::reconstruction#multi-core-evaluation)).
    /// With several functions, `cache_hits` also counts the values that a
    /// function read from an oracle call that another function had requested,
    /// `selected_methods` lists the methods of the functions one after
    /// another, and the other counters are the sums of those of
    /// [`output_stats`](Self::output_stats). So `poles`, the points without a
    /// value summed over the functions, can exceed `probes`.
    ///
    /// For [`Rational`] numbers, `successful_images` counts the values that
    /// were combined into a candidate, and the counters of the interpolation,
    /// such as `attempts` and `selected_methods`, stay zero.
    ///
    /// With a [`replay`](Self::replay), the points that its samples answered
    /// count as oracle calls in `probes` and the primes, and also in
    /// `replayed_probes`, so that `probes - replayed_probes` points were
    /// left to the black box: those at which it was called, and those at a
    /// prime at which the setup of [`BlackBox::with_state`] returned `None`;
    /// `unused_replay_samples` counts the samples that answered no point.
    pub fn stats(&self) -> &ReconstructionStats {
        &self.stats
    }

    /// The work of each function of the most recent call, in the order of the
    /// results: one entry for [`reconstruct`](Self::reconstruct), and one per
    /// function for [`reconstruct_multiple`](Self::reconstruct_multiple).
    /// Empty before the first call.
    ///
    /// The counters measure this function's work in the call. Sharing checks
    /// or denominator information can change that work.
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
    /// Ignored for a [`Rational`] number, which uses no random points.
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
    /// and over Q the candidate is checked at this many points per verification
    /// prime. More points make a wrong result less likely at the cost of more
    /// oracle calls. Ignored for a [`Rational`] number, which is
    /// checked once per verification prime (see
    /// [Results and guarantees](crate::poly::reconstruction#results-and-guarantees)).
    pub fn verification_points(mut self, points: usize) -> Self {
        self.settings.verification_points = points;
        self
    }

    /// Over Q, require a candidate to agree at this many distinct fresh
    /// primes before accepting it (default 1). Must be positive. Ignored
    /// over a prime field.
    ///
    /// Each prime checks [`verification_points`](Self::verification_points)
    /// fresh points for a function, or one value for a rational number.
    /// Additional primes guard against a wrong candidate that happens to be
    /// identical modulo one prime. Every prime used counts towards
    /// [`max_primes`](Self::max_primes).
    pub fn verification_primes(mut self, primes: usize) -> Self {
        self.settings.verification_primes = primes;
        self
    }

    /// Allow up to this many inconsistent images in the CRT of each output
    /// over Q (default 0, recovery disabled). Ignored over a prime field.
    ///
    /// Try to recover from corrupted residues when a lift stalls. The same
    /// set of primes must work for all coefficients of an output. Recovery
    /// costs extra arithmetic and may need additional good images. Every
    /// candidate still needs [fresh verification](Self::verification_primes).
    /// If a verified recovery needs more exclusions than allowed, that
    /// output fails with [`ReconstructionError::BadPrimeLimit`].
    ///
    /// A change of support still restarts the CRT. Set [`max_primes`](Self::max_primes)
    /// to bound the work if the oracle may never yield a consistent lift.
    pub fn max_bad_primes(mut self, limit: usize) -> Self {
        self.settings.max_bad_primes = limit;
        self
    }

    /// In [multiple reconstruction](Self::reconstruct_multiple) of functions
    /// over Q, check a waiting candidate at the next prime already needed
    /// for another output's image when that prime exceeds 2^61 (default true).
    ///
    /// Each check still uses a prime fresh for the candidate and the requested
    /// number of random points. Outputs share these evaluations when possible.
    /// A refuted candidate resumes lifting at a later prime. Once no output
    /// needs another image, dedicated verification primes finish the checks.
    /// Set this to false to use only dedicated verification primes, for
    /// example when replaying samples recorded with that schedule.
    pub fn verify_on_image_primes(mut self, enabled: bool) -> Self {
        self.settings.verify_on_image_primes = enabled;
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
    /// that reaches it fails alone. For a [`Rational`] number it counts the
    /// primes at which the number read a value.
    ///
    /// With a [`BlackBox::batched`] oracle, or on several
    /// [`cores`](Self::cores), the limit still counts the points that each
    /// function uses, so the call fails at the same point as with a per-point
    /// oracle on one thread. The points that a function announces ahead count
    /// against the limit until it uses them, and those it never uses count for
    /// good, so a function stops announcing once the limit is reached. The
    /// oracle then evaluates at most twice the limit for one function: the
    /// points it uses, at most the limit, and those evaluated for it that it
    /// does not use ([`unused_probes`](ReconstructionStats::unused_probes),
    /// which `probes` includes), also at most the limit. With
    /// [`Lookahead::Speculative`] the speculative points take part of that
    /// room, so a tight limit can leave fewer points to announce as certain,
    /// and a batched oracle then gets more, smaller batches. With
    /// [`Lookahead::None`] the evaluated points are exactly those of a per-point oracle.
    ///
    /// For a [`Rational`] number on several cores, the primes evaluated ahead
    /// stop at the limit, so the oracle is called at most `max_probes`
    /// times, as on one core.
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
    ///
    /// A [`Rational`] number needing `k` images requires at least
    /// `k + verification_primes` primes. On several [`cores`](Self::cores),
    /// primes evaluated ahead stop at the limit too (see
    /// [Rational numbers](crate::poly::reconstruction#rational-numbers)).
    pub fn max_primes(mut self, primes: usize) -> Self {
        self.settings.max_primes = Some(primes);
        self
    }

    /// Set a time limit for the whole call (default: none): each call of
    /// [`reconstruct`](Self::reconstruct) or
    /// [`reconstruct_multiple`](Self::reconstruct_multiple) fails with
    /// [`ReconstructionError::TimeLimit`] once `limit` has passed since it
    /// started.
    ///
    /// The limit is checked before each oracle call, before each call of a
    /// [`BlackBox::batched`] oracle and between the steps of the
    /// reconstruction, so a running oracle call is not interrupted, and a
    /// long step, such as decoding a BMA sequence of some 10^5 samples, can
    /// overrun it. On several [`cores`](Self::cores), every worker thread
    /// checks it before each of its calls; the first that finds it passed
    /// stops the call, and the other workers stop after their current call.
    /// A limit of zero fails at the first check, before the oracle is
    /// called. On `wasm32-unknown-unknown`, which has no clock, a call with a
    /// time limit fails with [`ReconstructionError::InvalidSettings`] before
    /// the oracle is called.
    pub fn max_time(mut self, limit: Duration) -> Self {
        self.settings.max_time = Some(limit);
        self
    }

    /// Interrupt the entire session with [`ReconstructionError::Interrupted`]
    /// when `check` returns true. This is polled at the same boundaries as
    /// [`max_time`](Self::max_time), including on workers before oracle calls.
    /// Calls already in progress may finish. Keep the check cheap, for example
    /// by reading an atomic flag. The closure can be called concurrently.
    ///
    /// To stop at phase boundaries while keeping completed outputs, return
    /// [`ControlFlow::Break`] from [`on_progress`](Self::on_progress) instead.
    /// In either case the oracle can record completed probes for [replay](Self::replay).
    pub fn interrupt_check<F>(mut self, check: F) -> Self
    where
        F: Fn() -> bool + Send + Sync + 'static,
    {
        self.settings.deadline.interrupt = Some(Arc::new(check));
        self
    }

    /// Report the progress of each call to `callback`, which can also stop
    /// the call (default: no callback). For cancellation within a phase see
    /// [`interrupt_check`](Self::interrupt_check).
    ///
    /// The callback is called on the calling thread, between the steps of
    /// the reconstruction, never per oracle call:
    ///
    /// - over Q, after each phase: once every function has reconstructed its
    ///   image modulo an image prime, and once every candidate has been
    ///   checked modulo a verification prime (see
    ///   [`reconstruct_multiple`](Self::reconstruct_multiple));
    /// - for a [`Rational`] number, after each prime;
    /// - over a prime field, after each function, when the functions are
    ///   reconstructed in turn. On several lanes (see [`cores`](Self::cores))
    ///   they finish on other threads, and the callback is called once, for
    ///   all of them, when the last has finished;
    /// - once more at the end, without a prime, when functions finished
    ///   without a phase, such as at [`max_primes`](Self::max_primes).
    ///
    /// It receives a [`Progress`]: the statistics of the call so far, the
    /// prime of the phase that has ended, and the functions that have
    /// finished since the previous call, with their results. These are the
    /// results that the call returns, so a caller can use them before the
    /// other functions have finished. A call that fails as a whole, for
    /// example with [`ReconstructionError::Oracle`] or
    /// [`ReconstructionError::TimeLimit`], returns no results, also for the
    /// functions that the callback has seen finished.
    ///
    /// When the callback returns [`ControlFlow::Break`], the call stops
    /// without another oracle call. Every function that has not finished
    /// then ends with [`ReconstructionError::Stopped`]:
    /// [`reconstruct`](Self::reconstruct) fails with it, and
    /// [`reconstruct_multiple`](Self::reconstruct_multiple) returns the
    /// results of the functions that have finished and this error for the
    /// others, or fails with it before the oracle has returned a value
    /// vector, while the number of functions is unknown. A `Break` when
    /// every function has finished changes nothing. The callback is not
    /// called again in that call. [`stats`](Self::stats)
    /// and [`output_stats`](Self::output_stats) report the work up to the
    /// stop. The [time limit](Self::max_time) and an oracle `Err` stop a
    /// call as well, as errors of the whole call.
    ///
    /// A callback that never returns `Break` changes nothing else: the
    /// results, the points evaluated and the statistics are those of a call
    /// without it. A panic of the callback is raised from the call, which
    /// ends.
    ///
    /// The reconstructor keeps the callback for all its calls, so it is
    /// `Send + 'static`, as is the reconstructor itself: it owns its state,
    /// or shares it through an [`Arc`] (see the example). Clones of the
    /// reconstructor share the callback and its state, and calls of clones
    /// on several threads call it in turn; a callback must therefore not
    /// start a call of a reconstructor that shares it. A later call of this
    /// setter replaces the callback, of this reconstructor only.
    ///
    /// # Examples
    ///
    /// Two functions over Q, `1 / (x + y + 1)` and `10^40 x / (x + y + 1)`,
    /// whose coefficient needs several primes. The callback keeps the
    /// results as the functions finish, and stops the call after the
    /// first:
    ///
    /// ```
    /// use std::{
    ///     ops::ControlFlow,
    ///     sync::{Arc, Mutex},
    /// };
    /// use symbolica::{poly::reconstruction::ReconstructionError, prelude::*};
    ///
    /// let vars = symbol!("x", "y");
    /// let early = Arc::new(Mutex::new(Vec::new()));
    /// let seen = early.clone();
    /// let mut reconstructor = RationalPolynomial::<_, u16>::reconstructor(&Z, vars)
    ///     .on_progress(move |progress| {
    ///         let mut seen = seen.lock().unwrap();
    ///         for (index, result) in progress.finished() {
    ///             seen.push((index, result.cloned()));
    ///         }
    ///         if seen.is_empty() { ControlFlow::Continue(()) } else { ControlFlow::Break(()) }
    ///     });
    /// let results = reconstructor.reconstruct_multiple(|field, p| {
    ///     let den = arith!(field, p[0] + p[1] + 1);
    ///     let inverse = (!field.is_zero(&den)).then(|| field.inv(&den))?;
    ///     Some(vec![Some(inverse), Some(arith!(field, &10 ^ 40 * p[0] * inverse))])
    /// })?;
    /// let expected: RationalPolynomial<_, u16> =
    ///     parse!("1/(x+y+1)").to_rational_polynomial(&Q, &Z, vars);
    /// assert_eq!(results[0], Ok(expected));
    /// assert_eq!(results[1], Err(ReconstructionError::Stopped));
    /// // The callback saw the result that the call returned.
    /// assert_eq!(*early.lock().unwrap(), [(0, results[0].clone())]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn on_progress<F>(mut self, callback: F) -> Self
    where
        F: FnMut(&Progress<'_, T>) -> ControlFlow<()> + Send + 'static,
    {
        self.progress = Some(Arc::new(Mutex::new(callback)));
        self
    }

    /// Set the number of threads that may evaluate the oracle at the same
    /// time (default: 1). Must be positive.
    ///
    /// With one, a per-point oracle is called on the calling thread, one point
    /// at a time, at the points and in the order in which the functions ask
    /// for them, and the functions of
    /// [`reconstruct_multiple`](Self::reconstruct_multiple) are reconstructed
    /// one after another. With `n` above one, up to `n` worker threads call the
    /// oracle, each with a clone that it makes at its first point, at the
    /// points that the functions wait for and at those that they announce
    /// ahead (see [`lookahead`](Self::lookahead)); workers start only while
    /// points wait for them. The reconstruction of one function stays on one
    /// thread, but `reconstruct_multiple` reconstructs up to `n` functions at
    /// once, on the calling thread and on threads that it starts for them
    /// (lanes). At most `n` threads compute at a time, lanes and workers
    /// together.
    ///
    /// A [`BlackBox::batched`] oracle is always called on the calling thread,
    /// and for it `n` is the number of lanes of `reconstruct_multiple`. One
    /// function runs on one lane, and its batch already holds every point that
    /// can be evaluated at that moment, since the next batch depends on its values:
    /// evaluating the points of a batch in parallel is the black box's job.
    /// So with [`Lookahead::None`] or [`Lookahead::Certain`], `n` has no
    /// effect on [`reconstruct`](Self::reconstruct) with a batched oracle.
    /// With [`Lookahead::Speculative`] it also sets how far ahead the
    /// reconstruction reads, and so the size of the optional tail of a
    /// batch, for one function or several.
    ///
    /// The count is capped by the threads that the license allows (see
    /// [`LicenseManager::max_threads`](crate::license::LicenseManager::max_threads));
    /// without a license that allows several, the call runs on one thread.
    /// Otherwise it is taken as it is: for an oracle that computes,
    /// [`available_parallelism`](std::thread::available_parallelism) is a
    /// good count, and a larger one only oversubscribes the machine, unless
    /// the oracle mostly waits.
    ///
    /// For an oracle that follows the rules of
    /// [The oracle](crate::poly::reconstruction#the-oracle), the count never
    /// changes the result of a call that returns, the error of a call that
    /// fails, or the points that each function uses
    /// ([`output_stats`](Self::output_stats)). See
    /// [Multi-core evaluation](crate::poly::reconstruction#multi-core-evaluation)
    /// for what it can change, and for errors, panics and the stack of the
    /// threads.
    ///
    /// For a [`Rational`] number, which has one point per prime, the workers
    /// evaluate a plain closure at up to `n` primes at once instead (see
    /// [Rational numbers](crate::poly::reconstruction#rational-numbers)).
    /// With the default [`Lookahead::Certain`] they evaluate windows of `n`
    /// primes: a number that takes `J` calls on one core takes `n · ⌈J/n⌉`,
    /// in `⌈J/n⌉` rounds, so a small number, of two calls, takes `n`. The
    /// calls stop at [`max_primes`](Self::max_primes) and at
    /// [`max_probes`](Self::max_probes), and do not depend on the timing.
    pub fn cores(mut self, cores: usize) -> Self {
        self.settings.cores = cores;
        self
    }

    /// Set which points a [`BlackBox::batched`] oracle, or a per-point oracle on
    /// several [`cores`](Self::cores), evaluates before the reconstruction
    /// asks for them (default: [`Lookahead::Certain`]).
    ///
    /// For an oracle that follows the rules of
    /// [The oracle](crate::poly::reconstruction#the-oracle), the setting never
    /// changes the result of a call that returns, the error of a call that
    /// fails, or the points that each function uses
    /// ([`output_stats`](Self::output_stats)), only how the points are
    /// grouped into batches, how many threads can work at once and, with
    /// [`Lookahead::Speculative`], how many are evaluated. A per-point oracle
    /// on one thread ignores it. For a [`Rational`] number on several cores it
    /// sets which primes are evaluated ahead (see
    /// [Rational numbers](crate::poly::reconstruction#rational-numbers)).
    pub fn lookahead(mut self, lookahead: Lookahead) -> Self {
        self.settings.lookahead = lookahead;
        self
    }

    /// Answer the points of `samples`, answers of the black box recorded
    /// during earlier calls, from the samples instead of calling the black
    /// box (default: no samples), so that a call that was stopped or crashed
    /// can resume without evaluating its points again (see
    /// [Replaying recorded values](crate::poly::reconstruction#replaying-recorded-values)).
    ///
    /// Every call of the reconstructor uses the samples, which it keeps until
    /// a later call of this setter replaces them; an empty `samples` removes
    /// them. Each point that a call evaluates, at its request or ahead of it,
    /// is looked up by its prime and coordinates: a sample there gives its
    /// answer, and only the points without one reach the black box. A
    /// [`BlackBox::with_state`] black box runs its setup at a prime only when
    /// a point there reaches it.
    ///
    /// The samples must be answers of the same black box: a call does not
    /// compare them with it. With them, a call returns the result and the
    /// error, and has the [`output_stats`](Self::output_stats), of the same
    /// call without them. [`stats`](Self::stats) counts the points that the
    /// samples answered in `probes`, as calls, and in
    /// [`replayed_probes`](ReconstructionStats::replayed_probes), so that
    /// `probes - replayed_probes` points were left to the black box (see
    /// [`stats`](Self::stats)), and counts the
    /// samples that the call did not use in
    /// [`unused_replay_samples`](ReconstructionStats::unused_replay_samples).
    /// Samples recorded with other settings or for another call match some
    /// points or none, and are otherwise unused. To use only a record of
    /// the same call, check that the second count is zero. A callback of
    /// [`on_progress`](Self::on_progress) sees it during the call: over Q
    /// and for a [`Rational`] number, the samples that the call left unused
    /// at a prime count once the call has left that prime, so a callback
    /// that stops the call when the count is above zero, or when
    /// `replayed_probes` is zero, rejects a record of another call after
    /// its first prime (see
    /// [Replaying recorded values](crate::poly::reconstruction#replaying-recorded-values)).
    ///
    /// Samples at the same point with the same answer are one sample. The
    /// call fails with [`ReconstructionError::InvalidSettings`] before the
    /// black box is called when a coordinate or a value is not below its
    /// prime, when two samples at the same point differ, when the points
    /// have different numbers of coordinates or another number than the
    /// black box receives, when value vectors have different lengths or are
    /// empty, and when [`ReplaySample::value`] samples are given to
    /// [`reconstruct_multiple`](Self::reconstruct_multiple) or
    /// [`ReplaySample::values`] samples to
    /// [`reconstruct`](Self::reconstruct). A value vector of another length
    /// than those of the black box fails the call with
    /// [`ReconstructionError::OutputCount`] as soon as a function uses both.
    ///
    /// # Examples
    ///
    /// A black box that records its answers, and a call that fails after a
    /// few of them and resumes:
    ///
    /// ```
    /// use std::sync::Mutex;
    /// use symbolica::{poly::reconstruction::ReplaySample, prelude::*};
    ///
    /// let vars = symbol!("x", "y");
    /// // (x^2 + y) / (x - y + 1), recorded in `log` as the prime, the point
    /// // and the value; a real black box would append them to a file, in a
    /// // format of its choice.
    /// let log = Mutex::new(Vec::new());
    /// let calls = Mutex::new(0);
    /// let black_box = |field: &Zp64, p: &[FiniteFieldElement<u64>], limit: usize| {
    ///     let mut calls = calls.lock().unwrap();
    ///     *calls += 1;
    ///     if *calls > limit {
    ///         return Err(std::io::Error::other("crashed"));
    ///     }
    ///     let den = arith!(field, p[0] - p[1] + 1);
    ///     let value = (!field.is_zero(&den)).then(|| arith!(field, &(&p[0] ^ 2 + p[1]) / &den));
    ///     let point: Vec<u64> = p.iter().map(|c| field.from_element(c)).collect();
    ///     let residue = value.map(|v| field.from_element(&v));
    ///     log.lock().unwrap().push((field.get_prime(), point, residue));
    ///     Ok(value)
    /// };
    ///
    /// let mut reconstructor = RationalPolynomial::<_, u16>::reconstructor(&Z, vars);
    /// let crashed = reconstructor.reconstruct(|field, p| black_box(field, p, 5));
    /// assert!(crashed.is_err());
    ///
    /// // Resume: the first 5 points come from the log.
    /// let samples = log.lock().unwrap().clone();
    /// let samples = samples
    ///     .into_iter()
    ///     .map(|(prime, point, value)| ReplaySample::value(prime, point, value));
    /// let mut reconstructor = reconstructor.replay(samples);
    /// let f = reconstructor.reconstruct(|field, p| black_box(field, p, usize::MAX))?;
    /// let expected: RationalPolynomial<_, u16> =
    ///     parse!("(x^2+y)/(x-y+1)").to_rational_polynomial(&Q, &Z, vars);
    /// assert_eq!(f, expected);
    /// let stats = reconstructor.stats();
    /// assert_eq!(stats.replayed_probes, 5);
    /// assert_eq!(stats.unused_replay_samples, 0);
    /// // 5 calls and a crash, then the calls of the rest.
    /// assert_eq!(*calls.lock().unwrap(), 6 + stats.probes - 5);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn replay(mut self, samples: impl IntoIterator<Item = ReplaySample>) -> Self {
        self.settings.replay = replay::Replay::new(samples).map(Arc::new);
        self
    }

    /// Race standard interpolation against a search for unequal numerator
    /// and denominator degrees on each univariate slice (default: true).
    ///
    /// Both methods use the same samples. Standard Thiele interpolation
    /// grows the two degrees in turn. The extra search can find a degree
    /// pair such as `(100, 5)` much sooner. The first method to pass its
    /// checks wins, trading arithmetic for fewer oracle calls. Polynomial
    /// outputs only need polynomial candidates.
    ///
    /// A candidate that agrees with its checks but has a degree above
    /// the current bound also ends the attempt early, so that the retry at a
    /// larger bound starts sooner. The race only ends a slice early and adds
    /// no samples of its own. Each candidate needs as many agreeing samples
    /// ([`verification_points`](Self::verification_points)) as Thiele
    /// interpolation. A slice has many candidates, though, so where a wrong
    /// one could pass a check with a noticeable chance (a prime that is
    /// small compared to the degree bound and the number of candidates),
    /// the race requires more checks or stops if the field is too small.
    /// Turn it off to save its arithmetic when the oracle is very cheap,
    /// or cap the search with [`degree_race_limit`](Self::degree_race_limit).
    pub fn degree_race(mut self, race: bool) -> Self {
        self.settings.degree_race = race;
        self
    }

    /// Limit the smaller of the numerator and denominator degrees tried by
    /// the [`degree_race`](Self::degree_race) on each univariate slice.
    ///
    /// By default (`None`) the search grows with the samples up to the
    /// current degree bound. For example, `Some(5)` allows degree pairs
    /// `(100, 5)` and `(5, 100)` and excludes `(100, 6)` from the race.
    /// `Some(0)` tries only polynomials and their reciprocals.
    ///
    /// A smaller limit can save time when probes are cheap or the degrees
    /// are nearly equal. It can cost extra probes when the degrees differ
    /// greatly. Thiele interpolation and [`max_degree`](Self::max_degree)
    /// are unchanged.
    /// Setting this limit does not enable a disabled race.
    pub fn degree_race_limit(mut self, limit: Option<u16>) -> Self {
        self.settings.degree_race_limit = limit;
        self
    }

    /// Try factors shared by univariate rational outputs. Before the first
    /// denominator is known, screen the same samples of later outputs for
    /// small numerators. Then try common factors of the two most recent
    /// nonconstant denominators, or the single known denominator.
    /// This experiment runs alongside scalar interpolation on one core
    /// with balanced Zippel, without explicit hints. Off by default.
    #[doc(hidden)]
    pub fn reuse_output_factors(mut self, enabled: bool) -> Self {
        self.settings.output_factors = enabled.then(Default::default);
        self
    }

    /// Try a common denominator for these zero-based output indices in
    /// [`reconstruct_multiple`](Self::reconstruct_multiple). For example,
    /// `.shared_denominator_group([0, 2, 5])` uses the values of those three
    /// functions at the same points. No denominator or degrees are needed.
    ///
    /// This adds a simultaneous interpolation alongside balanced Zippel
    /// for univariate rational outputs without denominator hints. Group
    /// functions of similar degrees with many common denominator factors.
    /// The common denominator must include every private factor, at its
    /// highest multiplicity. If each function adds private factors, several
    /// pairs can use fewer points than one large group.
    /// Each node costs arithmetic quadratic in the group size or linear
    /// in the group size times the number of nodes, whichever is larger.
    /// Missing values skip a joint step. Ordinary interpolation continues
    /// on the same points when the denominators differ.
    ///
    /// The groups are optional. Grouped outputs can finish earlier depending
    /// on the values of their peers. For an output listed several times the
    /// last group wins. An absent index makes its group unusable.
    pub fn shared_denominator_group(mut self, outputs: impl IntoIterator<Item = usize>) -> Self {
        let group = shared_denominator::Group::new(outputs);
        self.settings.denominator_groups.push(Arc::new(group));
        self
    }

    /// Race Ben-Or–Tiwari sparse interpolation against Newton interpolation
    /// in every univariate step of the Zippel interpolation of Cuyt–Lee
    /// (default: false). Experimental.
    ///
    /// The samples of a step are powers of an anchor, so an online
    /// Berlekamp–Massey algorithm on the same samples finds a coefficient
    /// with `t` terms after about `2 t + verification_points` steps instead
    /// of its degree plus one; Newton interpolation wins a tie. The sample
    /// points are unchanged, so the switch only ever removes oracle calls.
    #[doc(hidden)]
    pub fn ben_or_tiwari_race(mut self, race: bool) -> Self {
        self.settings.ben_or_tiwari_race = race;
        self
    }

    /// Sample every line at a geometric sequence of points and race
    /// Ben-Or–Tiwari sparse interpolation of the function and of its
    /// reciprocal against every Thiele interpolation (default: false).
    /// Experimental.
    ///
    /// A univariate slice that is a polynomial, or one over a polynomial,
    /// with `t` terms is then found after about `2 t + verification_points`
    /// samples, whatever its degree, instead of about twice its degree. The
    /// switch changes the sample points of every line.
    #[doc(hidden)]
    pub fn ben_or_tiwari_lines(mut self, lines: bool) -> Self {
        self.settings.ben_or_tiwari_lines = lines;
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
    /// box moves the points of their sequences. Adding or dropping the
    /// function whose hints raise a bound most can therefore change the
    /// sampling cost for other functions.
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

    /// Spend less time looking for individual rational coefficients when
    /// successive primes stop yielding new guesses. Off by default.
    ///
    /// For functions over the rationals, this retains the learned monomials
    /// and stable coefficients. After a stall, each new prime tests a rotating
    /// subset of unresolved coefficients first. Any new guess triggers a
    /// full pass, so a complete candidate can still be found at every prime.
    /// The final verification is unchanged.
    ///
    /// Useful for cheap oracles and large coefficients. A coefficient found
    /// later can cost extra probes at intervening primes, which count towards
    /// [`max_probes`](Self::max_probes). Has no effect over a prime field,
    /// for a single rational number, or when coefficient reuse is disabled.
    pub fn adaptive_lifting(mut self, adaptive: bool) -> Self {
        self.settings.adaptive_lifting = adaptive;
        self
    }

    // Tuning switches for benchmarks and tests. Their effect may change between
    // versions.

    /// Over Q, reconstruct later images from the support and the stable
    /// coefficients of earlier ones (default: true). With learned or
    /// supplied denominator factors in one variable, reuse a common scalar
    /// denominator of the stable coefficients. For a dense polynomial
    /// remainder, try Taylor and Newton expansions when they need fewer
    /// probes. Centers are chosen automatically from the saved images.
    #[doc(hidden)]
    pub fn reuse_coefficients(mut self, reuse: bool) -> Self {
        self.settings.reuse_coefficients = reuse;
        self
    }

    /// Over Q, reuse univariate factors (default: true). Requires
    /// `reuse_coefficients`. For one variable, try small denominator factors
    /// from the first image and lift the remaining square-free parts by
    /// multiplicity. For proper fractions, lift residues as their factors
    /// become known and interpolate only the remaining fraction when this
    /// saves probes. With several variables, search for small content factors
    /// when lifting stalls. Every reused image is checked at fresh points.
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

    /// Run a session with the oracle `values` and `settings`, the settings
    /// of a call that has started (see [`Self::call_settings`]), and record
    /// its statistics. Returns the result of each output, or the error that
    /// ended the session.
    fn run_session(
        &mut self,
        values: &mut dyn session::Values,
        settings: &Settings,
    ) -> Result<Vec<Result<T>>> {
        let outcome = self.session_outcome(values, settings);
        self.record(outcome, values.outputs(), values.log(), settings)
    }

    /// [`Self::run_session`] with the per-point `oracle` evaluated on up to
    /// `threads` worker threads, with the points of `store`, at which
    /// `answer` turns its values into answers, and the functions of each
    /// phase on up to `lanes` lanes (see `parallel.rs`). The workers check
    /// the deadline of the settings before each call. Also returns the error
    /// of the oracle that ended the session, if any.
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
        let (outcome, finished) = parallel::run(
            oracle,
            threads,
            lanes,
            store,
            settings.deadline.clone(),
            answer,
            |values| self.session_outcome(values, settings),
        );
        let results = self.record(outcome, finished.outputs, finished.log, settings);
        (results, finished.failure)
    }

    /// [`Self::run_session`] for a session of numbers (see `lifting/number.rs`)
    /// with the per-point `oracle` evaluated at several primes at once on up
    /// to `threads` worker threads, whose values `answer` turns into answers
    /// (see `prime_window.rs`): `outputs` is `Some(1)` for
    /// [`reconstruct`](Self::reconstruct) and `None` for
    /// [`reconstruct_multiple`](Self::reconstruct_multiple). The workers
    /// check the deadline of the settings before each call. Also returns the
    /// error of the oracle that ended the session, if any.
    ///
    /// # Panics
    ///
    /// When the oracle panics: the panic is raised again here, once every
    /// thread has stopped.
    fn run_session_on_prime_window<F, V, E>(
        &mut self,
        oracle: F,
        threads: usize,
        outputs: Option<usize>,
        settings: &Settings,
        answer: fn(V) -> std::result::Result<store::Answer, E>,
    ) -> (Result<Vec<Result<T>>>, Option<E>)
    where
        F: FnMut(&Zp64, &[FiniteFieldElement<u64>]) -> V + Clone + Send,
        E: Send,
    {
        let (outcome, finished) = prime_window::run(
            oracle,
            threads,
            outputs,
            settings.last_hinted_output(),
            settings.replay.clone(),
            settings.deadline.clone(),
            answer,
            |values| self.session_outcome(values, settings),
        );
        let results = self.record(outcome, finished.outputs, finished.log, settings);
        (results, finished.failure)
    }

    /// [`Self::run_session`] with the batch black box `black_box` of a
    /// [`BlackBox::batched`] oracle, called on this thread for the points of
    /// `store`, whose values `answer` turns into answers, with the functions of
    /// each phase on up to `lanes` lanes (see `store.rs`). Also returns the error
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
        let mut values =
            store::BatchedOracle::new(&mut answers, store, lanes, settings.deadline.clone());
        let results = self.run_session(&mut values, settings);
        let failure = values.failure();
        drop(values);
        (results, failure.map(|index| errors.swap_remove(index)))
    }

    /// The outcome of a session with the oracle `values` and `settings`.
    fn session_outcome(
        &self,
        values: &mut dyn session::Values,
        settings: &Settings,
    ) -> session::Outcome<T> {
        if let Err(error) = settings.deadline.check() {
            return session::Outcome::failed(error);
        }
        let variables = match &self.variables {
            Ok(variables) => variables.clone(),
            Err(message) => {
                return session::Outcome::failed(Error::InvalidSettings(message.clone()));
            }
        };
        if let Some(replay) = &settings.replay {
            // The oracle of a number receives the sample point.
            let coordinates = if T::NUMBER {
                settings
                    .sample_point
                    .as_ref()
                    .map_or(0, |point| point.len())
            } else {
                variables.len()
            };
            if let Err(error) = replay.check(coordinates, settings.multiple) {
                return session::Outcome::failed(error);
            }
        }
        let session = session::Session {
            variables,
            settings,
            values,
            progress: self.progress.as_deref(),
        };
        let mut outcome = T::reconstruct_session(&self.ring, session, sealed::Token);
        if let Err(error) = settings.deadline.check() {
            outcome.results = Err(error);
        }
        outcome
    }

    /// Record the statistics of a session with `settings` that ended with
    /// `outcome`, whose oracle told `outputs_known` outputs and made the
    /// calls of `log`. Returns the result of each output, or the error that
    /// ended the session.
    fn record(
        &mut self,
        outcome: session::Outcome<T>,
        outputs_known: Option<usize>,
        log: session::OracleLog,
        settings: &Settings,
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
        stats.add_session(&log, unusable_primes);
        stats.unused_replay_samples = settings.replay.as_ref().map_or(0, |r| r.unused());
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
    verification_primes: usize,
    max_bad_primes: usize,
    verify_on_image_primes: bool,
    initial_degree_bound: u16,
    max_degree: Option<u16>,
    bma_degree_bounds: Option<Vec<u16>>,
    max_probes: Option<usize>,
    max_attempts: Option<usize>,
    max_primes: Option<usize>,
    max_time: Option<Duration>,
    /// Shared cancellation predicate and the deadline set at call start.
    deadline: Deadline,
    degree_race: bool,
    degree_race_limit: Option<u16>,
    denominator_groups: Vec<Arc<shared_denominator::Group>>,
    output_factors: Option<Arc<Mutex<shared_denominator::History>>>,
    /// See [`Reconstructor::ben_or_tiwari_race`].
    ben_or_tiwari_race: bool,
    /// See [`Reconstructor::ben_or_tiwari_lines`].
    ben_or_tiwari_lines: bool,
    adaptive_lifting: bool,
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
    /// The point of [`Reconstructor::sample_point`], for a [`Rational`]
    /// output.
    sample_point: Option<Arc<[Rational]>>,
    /// The samples of [`Reconstructor::replay`]. A call takes a replay of
    /// its own, which marks the samples that it uses (see
    /// [`Reconstructor::call_replay`]); this one, of the reconstructor,
    /// stays unused.
    replay: Option<Arc<replay::Replay>>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            polynomial: false,
            method: ReconstructionMethod::Automatic,
            seed: DEFAULT_SEED,
            verification_points: 3,
            verification_primes: 1,
            max_bad_primes: 0,
            verify_on_image_primes: true,
            initial_degree_bound: 128,
            max_degree: None,
            bma_degree_bounds: None,
            max_probes: None,
            max_attempts: None,
            max_primes: None,
            max_time: None,
            deadline: Deadline::default(),
            degree_race: true,
            degree_race_limit: None,
            denominator_groups: Vec::new(),
            output_factors: None,
            ben_or_tiwari_race: false,
            ben_or_tiwari_lines: false,
            adaptive_lifting: false,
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
            sample_point: None,
            replay: None,
        }
    }
}

/// Call-wide time limit and optional cancellation predicate. Only the time
/// limit is reset when starting another call.
#[derive(Clone, Default)]
struct Deadline {
    end: Option<Instant>,
    interrupt: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
}

impl fmt::Debug for Deadline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Deadline")
            .field("end", &self.end)
            .field("interrupt", &self.interrupt.is_some())
            .finish()
    }
}

impl Deadline {
    /// The deadline of a call that starts now and may take `max_time`. A
    /// limit beyond what the clock can represent is no limit.
    /// `wasm32-unknown-unknown` has no clock: there the call has no deadline,
    /// and the validation of the settings rejects a time limit before the
    /// oracle is called (see `Settings::validate_ranges`).
    fn start(&self, max_time: Option<Duration>) -> Self {
        #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
        let deadline = max_time.and_then(|limit| Instant::now().checked_add(limit));
        #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
        let deadline = {
            let _ = max_time;
            None
        };
        let mut limits = Self {
            end: deadline,
            interrupt: None,
        };
        if let Some(check) = &self.interrupt {
            use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

            // A worker may observe a transient request while evaluating
            // ahead. Remember it for the whole call, including the final
            // check, without carrying it into another call or clone.
            let cancelled = AtomicBool::new(false);
            let check = check.clone();
            limits.interrupt = Some(Arc::new(move || {
                if cancelled.load(Relaxed) {
                    return true;
                }
                if check() {
                    cancelled.store(true, Relaxed);
                    return true;
                }
                false
            }));
        }
        limits
    }

    /// Check both limits at the same safe points.
    fn check(&self) -> Result<()> {
        match self.end {
            Some(deadline) if Instant::now() >= deadline => Err(Error::TimeLimit),
            _ if self.interrupt.as_ref().is_some_and(|check| check()) => Err(Error::Cancelled),
            _ => Ok(()),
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
    /// rational functions use [`BalancedZippel`](Self::BalancedZippel)
    /// instead, also when there is only one: on families of functions like
    /// the coefficients of an integration-by-parts reduction, it needed fewer
    /// oracle calls than [`CuytLee`](Self::CuytLee) in every case measured.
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
    /// [`PrimeLimit`](ReconstructionError::PrimeLimit)); set `max_probes` or
    /// [`max_time`](Reconstructor::max_time) when the oracle may not be a
    /// polynomial, or use `Automatic`.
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

/// The progress of a call of [`Reconstructor::reconstruct`] or
/// [`Reconstructor::reconstruct_multiple`], as the callback of
/// [`Reconstructor::on_progress`] receives it after a phase or a function
/// has finished.
///
/// It tells the statistics of the call so far, the prime of the phase that
/// has ended, and the functions that have finished since the previous call
/// of the callback, with their results: the results that the call returns,
/// before the other functions have finished. Each function is listed once,
/// in the call after it finished.
pub struct Progress<'a, T> {
    stats: &'a ReconstructionStats,
    prime: Option<u64>,
    /// The indices of the outputs that have finished since the previous
    /// report, in increasing order.
    finished: &'a [usize],
    /// The result of each output that has been reported, by index.
    results: &'a [Option<Result<T>>],
    done: usize,
    outputs: Option<usize>,
}

impl<'a, T> Progress<'a, T> {
    /// The work of the call so far, as [`Reconstructor::stats`] reports it
    /// after a call: the oracle calls, primes and batches so far, and the
    /// work of the functions, over Q at the end of the phase. Over a prime
    /// field, a function that has not finished is not counted yet, except in
    /// the counters of the oracle calls (`probes`, `primes`, `used_primes`,
    /// `unusable_primes`, `unused_probes` and `batches`) and the store hits in
    /// `cache_hits`. With a [replay](Reconstructor::replay),
    /// `replayed_probes` counts the points that it answered so far, and
    /// `unused_replay_samples` its samples that the call left unused at the
    /// primes that it has left (see
    /// [`ReconstructionStats::unused_replay_samples`]).
    pub fn stats(&self) -> &'a ReconstructionStats {
        self.stats
    }

    /// The prime of the phase that has ended: over Q an image or a
    /// verification prime, for a [`Rational`] number the prime that was
    /// read, and over a prime field its prime. `None` for the functions
    /// that finished without a phase, for example at
    /// [`max_primes`](Reconstructor::max_primes).
    pub fn prime(&self) -> Option<u64> {
        self.prime
    }

    /// The functions that have finished since the previous call of the
    /// callback, in increasing order of their index: the index and the
    /// result, which is the entry of that function in the results of
    /// [`reconstruct_multiple`](Reconstructor::reconstruct_multiple), and
    /// for [`reconstruct`](Reconstructor::reconstruct) its result. Empty when
    /// only a phase has ended.
    pub fn finished(
        &self,
    ) -> impl ExactSizeIterator<Item = (usize, std::result::Result<&'a T, ReconstructionError>)> + 'a
    {
        let results = self.results;
        self.finished.iter().map(move |&index| {
            let result = results[index]
                .as_ref()
                .expect("a finished output has a result");
            (
                index,
                result
                    .as_ref()
                    .map_err(|error| error.clone().into_output_error()),
            )
        })
    }

    /// The number of functions that have finished so far, including those
    /// of [`finished`](Self::finished).
    pub fn done(&self) -> usize {
        self.done
    }

    /// The number of functions: one for
    /// [`reconstruct`](Reconstructor::reconstruct), and for
    /// [`reconstruct_multiple`](Reconstructor::reconstruct_multiple) the
    /// length of the first value vector, or `None` before the oracle has
    /// returned one.
    pub fn outputs(&self) -> Option<usize> {
        self.outputs
    }
}

impl<T> fmt::Debug for Progress<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Progress")
            .field("stats", self.stats)
            .field("prime", &self.prime)
            .field("finished", &self.finished)
            .field("done", &self.done)
            .field("outputs", &self.outputs)
            .finish_non_exhaustive()
    }
}

/// The work done by a call of [`Reconstructor::reconstruct`] or
/// [`Reconstructor::reconstruct_multiple`], over a prime field or summed over
/// all primes over Q: of the whole call in [`Reconstructor::stats`], and of
/// each function in [`Reconstructor::output_stats`] (see there for how they
/// add up).
///
/// `selected_methods`, `probes`, `poles`, `attempts`, `primes`, `used_primes`,
/// `unusable_primes`, `unused_probes`, `batches`, `replayed_probes` and
/// `unused_replay_samples` are meant for users. The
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
    /// verification; over Q, the total over all primes. With a
    /// [`BlackBox::batched`] oracle or several [cores](Reconstructor::cores),
    /// the points evaluated, including `unused_probes`. For one
    /// function of [`Reconstructor::output_stats`], the distinct points it
    /// used, whether the oracle was called for it or not. With a
    /// [`replay`](Reconstructor::replay), including the points that its
    /// samples answered (`replayed_probes`).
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
    /// Univariate polynomials, or reciprocals of polynomials on a line,
    /// recovered by the Ben-Or–Tiwari race (see
    /// `Reconstructor::ben_or_tiwari_race` and
    /// `Reconstructor::ben_or_tiwari_lines`) before the interpolation that
    /// discovers their degree finished.
    pub ben_or_tiwari_interpolations: usize,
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
    /// Over Q, groups of univariate factors confirmed at a later image
    /// and removed to shrink the lifted coefficients.
    pub factor_reductions: usize,
    /// Over Q, groups of univariate factors proposed for reuse. A final
    /// candidate may pass verification before a further image is needed.
    pub factor_hypotheses: usize,
    /// Over Q, times a later image could not be divided by the learned
    /// univariate denominator factors without a degree drop. The lift
    /// restores the original images and continues without these factors.
    pub denominator_fallbacks: usize,
    /// Over Q, rational function candidates rejected by a mismatch at a
    /// verification prime. An inconclusive check is not a refutation.
    pub candidate_refutations: usize,
    /// Retained CRT primes contradicted by an independently verified recovery,
    /// including one that exceeded [`max_bad_primes`](Reconstructor::max_bad_primes).
    /// The call reports the sorted union across its outputs.
    pub inconsistent_primes: Vec<u64>,
    /// Points that a [`BlackBox::batched`] oracle, or the threads of several
    /// [cores](Reconstructor::cores), evaluated before a function asked for
    /// them and that no function then used, because the attempt that
    /// announced them failed, they were only speculative (see
    /// [`Lookahead::Speculative`]), a limit was reached, or the call ended
    /// with an error; included in `probes`. On several cores, the count
    /// depends on the timing of the threads with `Lookahead::Speculative`
    /// and after an error of the whole call. Zero for a per-point oracle on
    /// one thread and in [`Reconstructor::output_stats`].
    ///
    /// For a [`Rational`] number on several cores it counts the primes of
    /// the window that were evaluated after the last one that a number read:
    /// up to `cores - 1` with either lookahead (see
    /// [Rational numbers](crate::poly::reconstruction#rational-numbers)). The
    /// count follows from the cores, the lookahead and the primes read, also
    /// with `Speculative` and after an oracle `Err`. A timeout, interrupt or
    /// panic can make it depend on the timing.
    pub unused_probes: usize,
    /// Calls of a [`BlackBox::batched`] oracle; zero for a per-point oracle and in
    /// [`Reconstructor::output_stats`].
    pub batches: usize,
    /// Points that the samples of [`Reconstructor::replay`] answered
    /// instead of the black box; included in `probes`, so that
    /// `probes - replayed_probes` points were left to the black box (see
    /// [`Reconstructor::stats`]). Zero in
    /// [`Reconstructor::output_stats`].
    pub replayed_probes: usize,
    /// Samples of [`Reconstructor::replay`] that the call did not use,
    /// counting samples at the same point with the same answer once: zero
    /// when every sample answered a point of the call. Zero in
    /// [`Reconstructor::output_stats`]. In the statistics of a [`Progress`],
    /// the samples left unused at the primes that the call has left, which
    /// over Q and for a [`Rational`] number are the primes of the phases
    /// that have ended, since the call never comes back to them; over a
    /// prime field none. The count when the call returns also includes the
    /// samples at the primes that it did not reach (see
    /// [Replaying recorded values](crate::poly::reconstruction#replaying-recorded-values)).
    pub unused_replay_samples: usize,
}

/// The reasons a reconstruction fails. `E` is the error type of a fallible
/// oracle (see [`OracleOutput`]); it is [`Infallible`] for an oracle that
/// returns an `Option`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReconstructionError<E = Infallible> {
    /// The oracle returned `Err` at a point whose value the reconstruction
    /// needed. Once the reconstruction used that value, no new call started;
    /// calls that were running on other threads were completed. A
    /// [`BlackBox::batched`] oracle, or one on several
    /// [cores](Reconstructor::cores), may have returned the `Err` at a point
    /// evaluated ahead, and been called at other points after that, until the reconstruction needed the value.
    Oracle(E),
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
    /// The time limit of [`max_time`](Reconstructor::max_time) has passed.
    /// It ends the whole call, for all functions.
    TimeLimit,
    /// The [interrupt check](Reconstructor::interrupt_check) stopped the session.
    Interrupted,
    /// A verified candidate contradicts more retained images than allowed
    /// by [`max_bad_primes`](Reconstructor::max_bad_primes).
    BadPrimeLimit,
    /// The callback of [`on_progress`](Reconstructor::on_progress) returned
    /// [`ControlFlow::Break`] before this function finished. With
    /// [`reconstruct_multiple`](Reconstructor::reconstruct_multiple), the
    /// functions that had finished keep their results, and the others have
    /// this error.
    Stopped,
    /// Over Q: another prime would exceed
    /// [`max_primes`](Reconstructor::max_primes), the image primes are
    /// exhausted, four consecutive prime images failed, four consecutive
    /// verification primes gave too few values to accept or reject a
    /// candidate, or the oracle answered [`OracleValue::UnusablePrime`] at
    /// [`MAX_CONSECUTIVE_UNUSABLE_PRIMES`] consecutive primes at which the
    /// function asked for a value. For a [`Rational`] number: another prime
    /// would exceed `max_primes`, the oracle had no value at four
    /// consecutive primes, or it answered `UnusablePrime` at
    /// `MAX_CONSECUTIVE_UNUSABLE_PRIMES` consecutive primes.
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
    /// A [`BlackBox::batched`] oracle returned `values` values for a batch of
    /// `points` points, of which the first `required` must be answered (see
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

// The oracle error is reported by `source`, not repeated here.
impl<E> fmt::Display for ReconstructionError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Oracle(_) => f.write_str("the reconstruction oracle failed"),
            Self::InvalidSettings(message) => {
                write!(f, "invalid reconstruction settings: {message}")
            }
            Self::UnsupportedField(message) => {
                write!(f, "unsupported field for BMA reconstruction: {message}")
            }
            Self::ProbeLimit => f.write_str("reconstruction reached its probe limit"),
            Self::AttemptLimit => f.write_str("reconstruction reached its attempt limit"),
            Self::TimeLimit => f.write_str("reconstruction reached its time limit"),
            Self::Interrupted => f.write_str("reconstruction was interrupted"),
            Self::BadPrimeLimit => f.write_str("too many inconsistent prime images"),
            Self::Stopped => f.write_str("reconstruction was stopped by its progress callback"),
            Self::PrimeLimit => f.write_str(
                "reconstruction over Q ran out of primes: the prime limit was reached, \
                 no prime is left, four consecutive prime images failed or had no \
                 value, four consecutive verification primes could not check the \
                 candidate, or \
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
            _ => None,
        }
    }
}

impl<E> ReconstructionError<E> {
    /// The error with the error of the oracle replaced by `map(e)`: the
    /// black boxes with a state report the error of a failed setup this way
    /// (see `black_box.rs`).
    fn map_oracle<F>(self, map: impl FnOnce(E) -> F) -> ReconstructionError<F> {
        match self {
            Self::Oracle(error) => ReconstructionError::Oracle(map(error)),
            Self::InvalidSettings(message) => ReconstructionError::InvalidSettings(message),
            Self::UnsupportedField(message) => ReconstructionError::UnsupportedField(message),
            Self::ProbeLimit => ReconstructionError::ProbeLimit,
            Self::AttemptLimit => ReconstructionError::AttemptLimit,
            Self::TimeLimit => ReconstructionError::TimeLimit,
            Self::Interrupted => ReconstructionError::Interrupted,
            Self::BadPrimeLimit => ReconstructionError::BadPrimeLimit,
            Self::Stopped => ReconstructionError::Stopped,
            Self::PrimeLimit => ReconstructionError::PrimeLimit,
            Self::DegreeLimit => ReconstructionError::DegreeLimit,
            Self::NoValues => ReconstructionError::NoValues,
            Self::NotAPolynomial => ReconstructionError::NotAPolynomial,
            Self::OutputCount { expected, found } => {
                ReconstructionError::OutputCount { expected, found }
            }
            Self::UnusablePrime => ReconstructionError::UnusablePrime,
            Self::BatchValues {
                points,
                required,
                values,
            } => ReconstructionError::BatchValues {
                points,
                required,
                values,
            },
        }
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
trait OutputOracle {
    /// Read-only access to the original vector at points already probed.
    fn row_source(&self) -> Option<(usize, &dyn session::Values)> {
        None
    }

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

impl<B: OutputOracle + ?Sized> OutputOracle for &mut B {
    fn row_source(&self) -> Option<(usize, &dyn session::Values)> {
        (**self).row_source()
    }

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
    B: OutputOracle,
    M: FnMut(&Zp64, &[Element], Option<Element>) -> Option<Element>,
{
    fn new(inner: B, map: M) -> Self {
        Self { inner, map }
    }
}

impl<B, M> OutputOracle for Mapped<B, M>
where
    B: OutputOracle,
    M: FnMut(&Zp64, &[Element], Option<Element>) -> Option<Element>,
{
    fn row_source(&self) -> Option<(usize, &dyn session::Values)> {
        self.inner.row_source()
    }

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
    InvalidSettings(String),
    UnsupportedField(String),
    ProbeLimit,
    AttemptLimit,
    TimeLimit,
    Cancelled,
    BadPrimeLimit,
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
    /// The callback of [`Reconstructor::on_progress`] stopped the call
    /// before this output finished: [`ReconstructionError::Stopped`]. The
    /// drivers end every unfinished output with it (see `progress.rs`), so
    /// it is the error of an output, not of the session.
    Interrupted,
}

impl Error {
    /// Whether another attempt with fresh random anchors may succeed.
    fn is_retryable(&self) -> bool {
        matches!(self, Self::Unlucky)
    }

    /// Whether the error ends the whole call, not only the reconstruction of
    /// the output that met it: the oracle failed or answered inconsistently
    /// and must not be called again, there is nothing to reconstruct, a hint
    /// names an output that does not exist, or a timeout or interrupt
    /// stopped the call.
    fn ends_session(&self) -> bool {
        // An unusable prime ends every output's work at that prime; over Q
        // the round driver catches it and moves on to the next prime.
        matches!(
            self,
            Self::Oracle
                | Self::TimeLimit
                | Self::Cancelled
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
            Self::InvalidSettings(message) => ReconstructionError::InvalidSettings(message),
            Self::UnsupportedField(message) => ReconstructionError::UnsupportedField(message),
            Self::ProbeLimit => ReconstructionError::ProbeLimit,
            Self::AttemptLimit => ReconstructionError::AttemptLimit,
            Self::TimeLimit => ReconstructionError::TimeLimit,
            Self::Cancelled => ReconstructionError::Interrupted,
            Self::BadPrimeLimit => ReconstructionError::BadPrimeLimit,
            Self::Interrupted => ReconstructionError::Stopped,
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

type Result<T> = std::result::Result<T, Error>;
