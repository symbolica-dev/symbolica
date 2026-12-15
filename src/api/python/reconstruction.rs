//! Shared code of the `reconstruct` and `reconstruct_multiple` class methods
//! of the polynomial classes, and of `Expression.reconstruct_number` and
//! `Expression.reconstruct_numbers`: the black-box wrappers, the settings,
//! the statistics and the errors. The reconstruction itself is
//! [`crate::poly::reconstruction`].
//!
//! A per-point black box is called one call at a time, on this thread,
//! through the serial entry points of [`Reconstructor`]: every call needs the
//! interpreter, so worker threads would only take turns calling it. A batch black box
//! (`batch=True`) is called through [`BlackBox::batched`]: the reconstruction runs
//! without the GIL and takes it again for each batch, so that other Python
//! threads, such as those that feed a process pool, run in the meantime.
//!
//! The black box of a number is the exception: it is called once per prime,
//! with the whole computation at that prime, so with `n_cores` above one it
//! is called at several primes at once, from the worker threads of the
//! reconstruction (see `prime_window.rs`). The calls then overlap wherever
//! the black box releases the GIL, for example while it waits for a process
//! pool, or on a free-threaded interpreter.

use std::{
    collections::BTreeMap,
    ops::ControlFlow,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use pyo3::types::{PyList, PyListMethods};

use super::*;
use crate::{
    domains::{EuclideanDomain, finite_field::FiniteFieldElement},
    poly::reconstruction::{
        Batch, BlackBox, Lookahead, OracleValue, Progress, ReconstructionError,
        ReconstructionMethod, ReconstructionOutput, ReconstructionStats, Reconstructor,
        ReplaySample,
    },
};

/// Python exceptions raised by the reconstruction.
pub mod errors {
    use pyo3::create_exception;
    create_exception!(
        symbolica,
        ReconstructionError,
        pyo3::exceptions::PyRuntimeError,
        "A reconstruction of a rational function, a polynomial or a number failed or \
         reached a limit.\n\n\
         Every ReconstructionError that Symbolica raises, or returns as an entry of the list \
         of `reconstruct_multiple`, `reconstruct_numbers` or of the `finished` entries of \
         `progress`, has two attributes:\n\n\
         - `kind`: the reason, a str that names the variant of the Rust \
         `ReconstructionError`: \"probe_limit\", \"attempt_limit\", \"time_limit\", \
         \"prime_limit\", \"bad_prime_limit\", \"interrupted\", \"degree_limit\", \"no_values\", \"not_a_polynomial\", \
         \"stopped\" (by `progress`) or \"unusable_prime\" (over a finite field).\n\
         - `stats`: for a raised error, the work of the call until it failed, as a dict \
         in the form that `return_stats=True` returns, also without `return_stats`; None for \
         the entries of a list, whose work is in `output_stats`.\n\n\
         Invalid settings raise ValueError instead, and an exception raised by the black box \
         or by either callback is re-raised unchanged."
    );

    /// The ReconstructionError class, with the attributes `kind` and `stats`
    /// that every instance raised or returned by Symbolica sets, None for an
    /// instance created otherwise.
    pub fn reconstruction_error_type(
        py: pyo3::Python<'_>,
    ) -> pyo3::PyResult<pyo3::Bound<'_, pyo3::types::PyType>> {
        use pyo3::types::PyAnyMethods;
        let class = py.get_type::<ReconstructionError>();
        class.setattr("kind", py.None())?;
        class.setattr("stats", py.None())?;
        Ok(class)
    }

    create_exception!(
        symbolica,
        UnusablePrime,
        pyo3::exceptions::PyException,
        "Raised by the black box of a reconstruction when it cannot evaluate the function \
         modulo the current prime at any point, for example because it divides by a number \
         that this prime divides. Over the rationals the reconstruction moves on to the next \
         prime; over a finite field it fails with ReconstructionError."
    );
}

type Element = FiniteFieldElement<u64>;

/// The method names accepted by `method`, in the order of the documentation.
const METHODS: [(&str, ReconstructionMethod); 7] = [
    ("automatic", ReconstructionMethod::Automatic),
    ("cuyt_lee", ReconstructionMethod::CuytLee),
    ("cuyt_lee_pruned", ReconstructionMethod::CuytLeePruned),
    ("balanced_zippel", ReconstructionMethod::BalancedZippel),
    (
        "balanced_zippel_separated",
        ReconstructionMethod::BalancedZippelSeparated,
    ),
    ("hu_monagan", ReconstructionMethod::HuMonagan),
    ("polynomial_bma", ReconstructionMethod::PolynomialBma),
];

/// The values accepted by `lookahead`.
const LOOKAHEADS: [(&str, Lookahead); 3] = [
    ("none", Lookahead::None),
    ("certain", Lookahead::Certain),
    ("speculative", Lookahead::Speculative),
];

/// The value of `name` in `table`, or a ValueError that lists the names.
fn parse<V: Copy>(what: &str, table: &[(&str, V)], name: &str) -> PyResult<V> {
    table
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, value)| *value)
        .ok_or_else(|| {
            let names: Vec<_> = table.iter().map(|(n, _)| format!("\"{n}\"")).collect();
            exceptions::PyValueError::new_err(format!(
                "unknown {what} \"{name}\"; use one of {}",
                names.join(", ")
            ))
        })
}

fn method_name(method: ReconstructionMethod) -> &'static str {
    METHODS
        .iter()
        .find(|(_, m)| *m == method)
        .map(|(n, _)| *n)
        .unwrap_or("unknown")
}

/// A factor of a denominator hint.
#[derive(FromPyObject)]
pub enum HintFactor {
    Polynomial(PythonPolynomial),
    Expression(PythonExpression),
}

/// A denominator hint: a factor, with power one, or a `(factor, power)` tuple.
#[derive(FromPyObject)]
pub enum DenominatorHint {
    WithPower(HintFactor, i64),
    Factor(HintFactor),
}

impl HintFactor {
    /// The factor scaled to integer coefficients; hints are scale-invariant.
    fn to_integer_polynomial(&self) -> PyResult<MultivariatePolynomial<IntegerRing, u16>> {
        let converted;
        let poly = match self {
            Self::Polynomial(p) => &p.poly,
            Self::Expression(e) => {
                converted = e
                    .expr
                    .try_to_polynomial::<_, u16>(&Q, None::<Arc<Vec<PolyVariable>>>)
                    .map_err(|e| {
                        exceptions::PyValueError::new_err(format!(
                            "a denominator hint must be a polynomial: {e}"
                        ))
                    })?;
                &converted
            }
        };
        let lcm = poly
            .coefficients
            .iter()
            .fold(Integer::one(), |lcm, c| lcm.lcm(c.denominator_ref()));
        Ok(poly.map_coeff(
            |c| Z.mul(c.numerator_ref(), &Z.quot_rem(&lcm, c.denominator_ref()).0),
            Z,
        ))
    }
}

impl DenominatorHint {
    /// The factor, scaled to integer coefficients, and its power.
    fn into_factor(self) -> PyResult<(MultivariatePolynomial<IntegerRing, u16>, usize)> {
        let (factor, power) = match self {
            Self::WithPower(factor, power) => (factor, power),
            Self::Factor(factor) => (factor, 1),
        };
        let power = bounded("the power of a denominator hint", power, usize::MAX as u64)?;
        Ok((factor.to_integer_polynomial()?, power))
    }
}

fn bounded<T: TryFrom<i64>>(name: &str, value: i64, max: u64) -> PyResult<T> {
    T::try_from(value).map_err(|_| {
        exceptions::PyValueError::new_err(format!(
            "{name} must be an integer between 0 and {max}, not {value}"
        ))
    })
}

/// The keyword arguments of the `reconstruct` and `reconstruct_multiple`
/// class methods, and those of `Expression.reconstruct_number` and
/// `Expression.reconstruct_numbers` (see [`Settings::number`]). `None` keeps
/// the default of [`Reconstructor`].
pub struct Settings {
    pub method: String,
    pub seed: Option<u64>,
    pub verification_points: i64,
    pub initial_degree_bound: Option<i64>,
    pub max_degree: Option<i64>,
    pub bma_degree_bounds: Option<Vec<i64>>,
    pub max_probes: Option<i64>,
    pub max_attempts: Option<i64>,
    pub verification_primes: i64,
    pub max_bad_primes: i64,
    pub verify_on_image_primes: bool,
    pub max_primes: Option<i64>,
    pub max_time: Option<f64>,
    pub degree_race: bool,
    pub degree_race_limit: Option<i64>,
    pub denominator_hints: Option<Vec<DenominatorHint>>,
    /// The hints of single functions, keyed by their index
    /// (`reconstruct_multiple` only).
    pub output_denominator_hints: Option<BTreeMap<i64, Vec<DenominatorHint>>>,
    pub shared_denominator_groups: Option<Vec<Vec<i64>>>,
    /// Call the black box with batches of points instead of single points.
    pub batch: bool,
    pub n_cores: i64,
    pub lookahead: String,
    /// Called with a dict after each phase or function, as
    /// `progress(info)`; a truthy return value stops the call (see
    /// [`Reconstructor::on_progress`]).
    pub progress: Option<Py<PyAny>>,
    pub interrupt_check: Option<Py<PyAny>>,
    /// Recorded answers of the black box, an iterable of
    /// `(prime, point, value)` tuples (see [`replay_samples`]).
    pub replay: Option<Py<PyAny>>,
}

impl Settings {
    /// The settings of `Expression.reconstruct_number` and
    /// `Expression.reconstruct_numbers`: the defaults of the functions for
    /// the settings that a number ignores (see
    /// [Rational numbers](crate::poly::reconstruction#rational-numbers)).
    #[allow(clippy::too_many_arguments)]
    pub fn number(
        verification_primes: i64,
        max_bad_primes: i64,
        max_primes: Option<i64>,
        max_time: Option<f64>,
        n_cores: i64,
        lookahead: &str,
        progress: Option<Py<PyAny>>,
        interrupt_check: Option<Py<PyAny>>,
        replay: Option<Py<PyAny>>,
    ) -> Self {
        Self {
            method: "automatic".to_owned(),
            seed: None,
            verification_points: 3,
            initial_degree_bound: None,
            max_degree: None,
            bma_degree_bounds: None,
            max_probes: None,
            max_attempts: None,
            verification_primes,
            max_bad_primes,
            max_primes,
            max_time,
            degree_race: true,
            degree_race_limit: None,
            denominator_hints: None,
            output_denominator_hints: None,
            shared_denominator_groups: None,
            verify_on_image_primes: false,
            batch: false,
            n_cores,
            lookahead: lookahead.to_owned(),
            progress,
            interrupt_check,
            replay,
        }
    }

    /// Whether the black box of a number is called on the worker threads of
    /// the reconstruction, at several primes at once.
    fn threaded<T: ReconstructionOutput>(&self) -> bool {
        T::NUMBER && !self.batch && self.n_cores > 1
    }

    /// Whether a batch black box receives the number of points that it must
    /// answer and may leave out the rest (`lookahead="speculative"`).
    fn speculative(&self) -> bool {
        self.lookahead == "speculative"
    }

    /// Validate both callbacks before reading replay data.
    ///
    /// # Errors
    ///
    /// A `TypeError` when it is not callable.
    fn validate_callbacks(&self, py: Python<'_>) -> PyResult<()> {
        if let Some(check) = &self.interrupt_check
            && !check.bind(py).is_callable()
        {
            return Err(exceptions::PyTypeError::new_err(
                "interrupt_check must be callable as interrupt_check()",
            ));
        }
        if let Some(progress) = &self.progress
            && !progress.bind(py).is_callable()
        {
            return Err(exceptions::PyTypeError::new_err(
                "progress must be callable as progress(info)",
            ));
        }
        Ok(())
    }

    /// Take the samples of `replay` out of the settings, for
    /// `reconstruct_multiple` if `multiple` is set, and for a number if
    /// `number` is set (see [`replay_samples`]).
    fn take_replay(
        &mut self,
        py: Python<'_>,
        multiple: bool,
        number: bool,
    ) -> PyResult<Vec<ReplaySample>> {
        match self.replay.take() {
            Some(replay) => replay_samples(replay.bind(py), multiple, number),
            None => Ok(Vec::new()),
        }
    }

    /// A reconstructor of a `T` in `variables` over `ring` with these
    /// settings, for `black_box`.
    fn reconstructor<T: ReconstructionOutput>(
        self,
        ring: &T::Ring,
        black_box: &Bound<'_, PyAny>,
        variables: Vec<PythonExpression>,
    ) -> PyResult<Reconstructor<T>> {
        if !black_box.is_callable() {
            return Err(exceptions::PyTypeError::new_err(if T::NUMBER {
                "black_box must be callable as black_box(prime)"
            } else if self.batch && self.speculative() {
                "black_box must be callable as black_box(prime, points, required)"
            } else if self.batch {
                "black_box must be callable as black_box(prime, points)"
            } else {
                "black_box must be callable as black_box(prime, point)"
            }));
        }
        let variables = variables
            .into_iter()
            .map(|v| {
                v.expr
                    .try_into()
                    .map_err(|e: String| exceptions::PyValueError::new_err(e))
            })
            .collect::<PyResult<Vec<PolyVariable>>>()?;
        // A per-point black box runs on this thread, one call at a time,
        // since every call needs the interpreter; asking for more cores
        // without batches is a mistake, not a request to ignore. The black
        // box of a number is called once per prime, at several primes at
        // once on several cores (see the module documentation).
        if self.n_cores < 1 {
            return Err(exceptions::PyValueError::new_err(format!(
                "n_cores must be a positive integer, not {}",
                self.n_cores
            )));
        }
        if self.n_cores > 1 && !self.batch && !T::NUMBER {
            return Err(exceptions::PyValueError::new_err(
                "n_cores above 1 needs batch=True: a per-point black box is called one call at \
                 a time, on this thread; with batch=True it receives batches of points, which \
                 it can evaluate in parallel, for example in a process pool",
            ));
        }
        let u16_max = u64::from(u16::MAX);
        let usize_max = usize::MAX as u64;
        let mut r = Reconstructor::new(ring, variables)
            .method(parse("reconstruction method", &METHODS, &self.method)?)
            .verification_points(bounded(
                "verification_points",
                self.verification_points,
                usize_max,
            )?)
            .verification_primes(bounded(
                "verification_primes",
                self.verification_primes,
                usize_max,
            )?)
            .max_bad_primes(bounded("max_bad_primes", self.max_bad_primes, usize_max)?)
            .verify_on_image_primes(self.verify_on_image_primes)
            .degree_race(self.degree_race)
            .degree_race_limit(
                self.degree_race_limit
                    .map(|d| bounded("degree_race_limit", d, u16_max))
                    .transpose()?,
            )
            .cores(bounded("n_cores", self.n_cores, usize_max)?)
            .lookahead(parse("lookahead", &LOOKAHEADS, &self.lookahead)?);
        if let Some(seed) = self.seed {
            r = r.seed(seed);
        }
        if let Some(d) = self.initial_degree_bound {
            r = r.initial_degree_bound(bounded("initial_degree_bound", d, u16_max)?);
        }
        if let Some(d) = self.max_degree {
            r = r.max_degree(bounded("max_degree", d, u16_max)?);
        }
        if let Some(bounds) = self.bma_degree_bounds {
            let bounds = bounds
                .into_iter()
                .map(|b| bounded("bma_degree_bounds", b, u16_max))
                .collect::<PyResult<_>>()?;
            r = r.bma_degree_bounds(bounds);
        }
        if let Some(p) = self.max_probes {
            r = r.max_probes(bounded("max_probes", p, usize_max)?);
        }
        if let Some(a) = self.max_attempts {
            r = r.max_attempts(bounded("max_attempts", a, usize_max)?);
        }
        if let Some(p) = self.max_primes {
            r = r.max_primes(bounded("max_primes", p, usize_max)?);
        }
        if let Some(seconds) = self.max_time {
            let limit = Duration::try_from_secs_f64(seconds).map_err(|_| {
                exceptions::PyValueError::new_err(format!(
                    "max_time must be a non-negative number of seconds, not {seconds}"
                ))
            })?;
            r = r.max_time(limit);
        }
        for hint in self.denominator_hints.unwrap_or_default() {
            let (factor, power) = hint.into_factor()?;
            r = r.denominator_hint(factor, power);
        }
        for group in self.shared_denominator_groups.unwrap_or_default() {
            let indices = group
                .into_iter()
                .map(|index| {
                    bounded(
                        "an output index of shared_denominator_groups",
                        index,
                        usize_max,
                    )
                })
                .collect::<PyResult<Vec<usize>>>()?;
            r = r.shared_denominator_group(indices);
        }
        for (output, hints) in self.output_denominator_hints.unwrap_or_default() {
            let output = bounded(
                "a function index of output_denominator_hints",
                output,
                usize_max,
            )?;
            for hint in hints {
                let (factor, power) = hint.into_factor()?;
                r = r.output_denominator_hint(output, factor, power);
            }
        }
        Ok(r)
    }
}

/// Validate a prime for the finite-field outputs.
pub fn prime_field(prime: u64) -> PyResult<Zp64> {
    if prime < 3 || prime.is_multiple_of(2) || !Integer::from(prime).is_prime(1) {
        return Err(exceptions::PyValueError::new_err(format!(
            "the modulus must be an odd prime, not {prime}"
        )));
    }
    Ok(Zp64::new(prime))
}

/// A TypeError for `value`, which is not `what`.
fn type_error(value: &Bound<'_, PyAny>, what: &str) -> PyErr {
    let name = value
        .get_type()
        .name()
        .map_or_else(|_| "an unknown type".to_owned(), |name| name.to_string());
    exceptions::PyTypeError::new_err(format!("{what}, not {name}"))
}

/// `value`, a value that the black box returned, modulo `prime`, or `None`
/// for None. `what` says what the value must be, for the TypeError of a
/// value that is not an int.
fn residue(value: &Bound<'_, PyAny>, prime: u64, what: &str) -> PyResult<Option<u64>> {
    if value.is_none() {
        return Ok(None);
    }
    let py = value.py();
    let value = if value.is_instance_of::<PyInt>() {
        value.clone()
    } else if value.hasattr(intern!(py, "__index__"))? {
        value.call_method0(intern!(py, "__index__"))?
    } else {
        return Err(type_error(value, what));
    };
    Ok(Some(value.rem(prime)?.extract()?))
}

/// The answer of a black box of one function at a point: an int, or None
/// where the function has no value.
fn function_value(value: &Bound<'_, PyAny>, field: &Zp64) -> PyResult<OracleValue<Element>> {
    let what = "the black box must return an int or None";
    Ok(match residue(value, field.get_prime(), what)? {
        Some(residue) => OracleValue::Value(field.to_element(residue)),
        None => OracleValue::Unusable,
    })
}

/// The answer of a black box of several functions at a point: a list with
/// an int or None per function, or None where no function has a value.
fn function_values(
    value: &Bound<'_, PyAny>,
    field: &Zp64,
) -> PyResult<OracleValue<Vec<Option<Element>>>> {
    if value.is_none() {
        return Ok(OracleValue::Unusable);
    }
    let prime = field.get_prime();
    let values = value.try_iter().map_err(|_| {
        type_error(
            value,
            "the black box must return a list with a value per function, or None",
        )
    })?;
    values
        .map(|value| {
            let residue = residue(&value?, prime, "each value must be an int or None")?;
            Ok(residue.map(|residue| field.to_element(residue)))
        })
        .collect::<PyResult<_>>()
        .map(OracleValue::Value)
}

/// The samples of `replay`, an iterable of `(prime, point, value)`
/// sequences (see [`Reconstructor::replay`]): `point` a list of ints, and
/// `value` an int or None, or with `multiple` a list of them or None, as the
/// black box received and returned them; values are reduced modulo the
/// prime, as those of the black box are. `(prime, None, None)` marks a prime
/// at which the black box raised `UnusablePrime`. For a `number`, whose
/// point is empty, `(prime, value)` is short for `(prime, [], value)`; so
/// `(prime, None)` is a value None, not an unusable prime.
///
/// # Errors
///
/// A TypeError or ValueError for an entry of another form. Coordinates that
/// are not below their prime, and points of another number of coordinates
/// than the variables, fail the call with ValueError instead (see
/// [`Reconstructor::replay`]).
fn replay_samples(
    replay: &Bound<'_, PyAny>,
    multiple: bool,
    number: bool,
) -> PyResult<Vec<ReplaySample>> {
    let form = match (number, multiple) {
        (false, false) => "(prime, point, value) tuples, with value an int or None",
        (false, true) => "(prime, point, values) tuples, with values a list or None",
        (true, false) => "(prime, value) tuples, with value an int or None",
        (true, true) => "(prime, values) tuples, with values a list or None",
    };
    let lengths = if number { "2 or 3" } else { "3" };
    let entries = replay
        .try_iter()
        .map_err(|_| type_error(replay, &format!("replay must be an iterable of {form}")))?;
    entries
        .enumerate()
        .map(|(index, entry)| {
            let entry = entry?;
            let invalid = |problem: &str| {
                exceptions::PyValueError::new_err(format!(
                    "entry {index} of replay {problem}; use {form}, or (prime, None, None) \
                     for an unusable prime"
                ))
            };
            let fields = entry
                .try_iter()
                .map_err(|_| {
                    type_error(
                        &entry,
                        &format!("each entry of replay must be one of {form}"),
                    )
                })?
                .collect::<PyResult<Vec<_>>>()?;
            let count = fields.len();
            let mut fields = fields.into_iter();
            // The point of a number is empty, and may be left out.
            let (prime, point, value) =
                match (fields.next(), fields.next(), fields.next(), fields.next()) {
                    (Some(prime), Some(point), Some(value), None) => (prime, Some(point), value),
                    (Some(prime), Some(value), None, None) if number => (prime, None, value),
                    _ => return Err(invalid(&format!("has {count} entries, not {lengths}"))),
                };
            let prime: u64 = prime
                .extract()
                .ok()
                .filter(|&prime| prime >= 3)
                .ok_or_else(|| invalid("has no prime: an int of at least 3"))?;
            let point: Vec<u64> = match point {
                None => Vec::new(),
                Some(point) if point.is_none() => {
                    if !value.is_none() {
                        return Err(invalid("has no point but a value"));
                    }
                    return Ok(ReplaySample::unusable_prime(prime));
                }
                Some(point) => point
                    .extract()
                    .map_err(|_| invalid("has no point: a list of non-negative ints"))?,
            };
            if !multiple {
                let what = "the value of a sample must be an int or None";
                return Ok(ReplaySample::value(
                    prime,
                    point,
                    residue(&value, prime, what)?,
                ));
            }
            let values = if value.is_none() {
                None
            } else {
                let values = value.try_iter().map_err(|_| {
                    type_error(&value, "the values of a sample must be a list or None")
                })?;
                let what = "each value of a sample must be an int or None";
                Some(
                    values
                        .map(|value| residue(&value?, prime, what))
                        .collect::<PyResult<_>>()?,
                )
            };
            Ok(ReplaySample::values(prime, point, values))
        })
        .collect()
}

/// The reading of the answer of a black box at one point.
type Read<V> = fn(&Bound<'_, PyAny>, &Zp64) -> PyResult<OracleValue<V>>;

/// Call a per-point black box at `point` modulo the prime of `field`, and
/// read its answer with `read`. The black box of a `number` is called with
/// the prime alone. `UnusablePrime` raised by the black box declares the
/// prime unusable.
fn evaluate<V>(
    py: Python<'_>,
    black_box: &Bound<'_, PyAny>,
    number: bool,
    field: &Zp64,
    point: &[Element],
    read: Read<V>,
) -> PyResult<OracleValue<V>> {
    py.check_signals()?;
    let prime = field.get_prime();
    let value = if number {
        black_box.call1((prime,))
    } else {
        let point: Vec<u64> = point.iter().map(|c| field.from_element(c)).collect();
        black_box.call1((prime, point))
    };
    match value {
        Ok(value) => read(&value, field),
        Err(error) if error.is_instance_of::<errors::UnusablePrime>(py) => {
            Ok(OracleValue::UnusablePrime)
        }
        Err(error) => Err(error),
    }
}

/// Call a batch black box with the points of `batch`, and read its answer
/// at each point with `read`. `UnusablePrime` raised by the black box
/// declares the prime of the batch unusable. With `speculative`, the black
/// box also receives the number of leading points that it must answer, and
/// may leave out the optional points after them.
///
/// `failure` keeps the first exception, which is also the KeyboardInterrupt
/// of the signal check before each batch. The reconstruction ignores an
/// error at a point that it ends up not using, so the exception has to stick:
/// every later batch fails at once with the same exception, without a call of
/// the black box, and the caller raises it when the reconstruction returns.
fn evaluate_batch<V>(
    py: Python<'_>,
    black_box: &Bound<'_, PyAny>,
    batch: &Batch<'_>,
    read: fn(&Bound<'_, PyAny>, &Zp64) -> PyResult<OracleValue<V>>,
    speculative: bool,
    failure: &mut Option<PyErr>,
) -> Vec<PyResult<OracleValue<V>>> {
    if let Some(error) = failure {
        return fail_batch(py, error, batch);
    }
    let answers = (|| {
        py.check_signals()?;
        let points = PyList::new(py, batch.residues().chunks_exact(batch.variables()))?;
        let answer = if speculative {
            black_box.call1((batch.prime(), points, batch.required()))?
        } else {
            black_box.call1((batch.prime(), points))?
        };
        let values = answer
            .try_iter()
            .map_err(|_| {
                type_error(
                    &answer,
                    "the black box must return a list with a value per point",
                )
            })?
            .collect::<PyResult<Vec<_>>>()?;
        if speculative && !(batch.required()..=batch.len()).contains(&values.len()) {
            return Err(exceptions::PyValueError::new_err(format!(
                "the black box returned {} values for a batch of {} points, of which the \
                 first {} are required",
                values.len(),
                batch.len(),
                batch.required()
            )));
        }
        if !speculative && values.len() != batch.len() {
            return Err(exceptions::PyValueError::new_err(format!(
                "the black box returned {} values for a batch of {} points",
                values.len(),
                batch.len()
            )));
        }
        values
            .iter()
            .map(|value| read(value, batch.field()))
            .collect::<PyResult<Vec<_>>>()
    })();
    match answers {
        Ok(values) => values.into_iter().map(Ok).collect(),
        // All points of a batch share the prime.
        Err(error) if error.is_instance_of::<errors::UnusablePrime>(py) => (0..batch.len())
            .map(|_| Ok(OracleValue::UnusablePrime))
            .collect(),
        Err(error) => {
            *failure = Some(error.clone_ref(py));
            fail_batch(py, &error, batch)
        }
    }
}

/// The answers of a batch at which the black box failed with `error`.
fn fail_batch<V>(py: Python<'_>, error: &PyErr, batch: &Batch<'_>) -> Vec<PyResult<V>> {
    (0..batch.len()).map(|_| Err(error.clone_ref(py))).collect()
}

/// The oracle of the black box of a number on the worker threads of the
/// reconstruction, which calls it with the GIL and reads its answers with
/// `read`. An exception is the `Err` of its prime: the reconstruction raises
/// it as [`ReconstructionError::Oracle`] when it reads that prime, and
/// ignores it at a prime that it does not read, as on one core, so the
/// outcome does not depend on the number of threads or on their timing.
fn number_oracle<'a, V: 'a>(
    black_box: &'a Py<PyAny>,
    read: Read<V>,
) -> impl FnMut(&Zp64, &[Element]) -> PyResult<OracleValue<V>> + Clone + Send + 'a {
    move |field: &Zp64, point: &[Element]| {
        Python::attach(|py| evaluate(py, black_box.bind(py), true, field, point, read))
    }
}

/// The `kind` of the ReconstructionError of `error`: the name of its variant
/// in snake case.
fn error_kind<E>(error: &ReconstructionError<E>) -> &'static str {
    match error {
        ReconstructionError::Oracle(_) => "oracle",
        ReconstructionError::InvalidSettings(_) => "invalid_settings",
        ReconstructionError::UnsupportedField(_) => "unsupported_field",
        ReconstructionError::ProbeLimit => "probe_limit",
        ReconstructionError::AttemptLimit => "attempt_limit",
        ReconstructionError::TimeLimit => "time_limit",
        ReconstructionError::Interrupted => "interrupted",
        ReconstructionError::BadPrimeLimit => "bad_prime_limit",
        ReconstructionError::Stopped => "stopped",
        ReconstructionError::PrimeLimit => "prime_limit",
        ReconstructionError::DegreeLimit => "degree_limit",
        ReconstructionError::NoValues => "no_values",
        ReconstructionError::NotAPolynomial => "not_a_polynomial",
        ReconstructionError::OutputCount { .. } => "output_count",
        ReconstructionError::UnusablePrime => "unusable_prime",
        ReconstructionError::BatchValues { .. } => "batch_values",
    }
}

/// The Python exception of a failed reconstruction, with `oracle` that of an
/// error of the black box. A ReconstructionError gets the attributes `kind`
/// and `stats`, the statistics of a call that raises it, or None for an
/// error that is an entry of a list.
fn into_py_error<E>(
    py: Python<'_>,
    error: ReconstructionError<E>,
    stats: Option<Bound<'_, PyDict>>,
    oracle: impl FnOnce(E) -> PyErr,
) -> PyErr {
    let kind = error_kind(&error);
    let message = match error {
        ReconstructionError::Oracle(error) => return oracle(error),
        ReconstructionError::InvalidSettings(_)
        | ReconstructionError::UnsupportedField(_)
        | ReconstructionError::BatchValues { .. } => {
            return exceptions::PyValueError::new_err(error.to_string());
        }
        ReconstructionError::OutputCount { expected, found } => {
            return exceptions::PyValueError::new_err(format!(
                "the black box returned {found} values where it returned {expected} before"
            ));
        }
        ReconstructionError::UnusablePrime => "the black box raised UnusablePrime, but a \
                                               reconstruction over a finite field has no \
                                               other prime"
            .to_owned(),
        error => error.to_string(),
    };
    let exception = errors::ReconstructionError::new_err(message);
    let value = exception.value(py);
    match value
        .setattr(intern!(py, "kind"), kind)
        .and_then(|()| value.setattr(intern!(py, "stats"), stats))
    {
        Ok(()) => exception,
        Err(error) => error,
    }
}

/// Reconstruct `T` from `black_box` and return it with the statistics of the
/// call.
///
/// # Errors
///
/// The Python exception of invalid settings, of a failed reconstruction (see
/// `into_py_error`), with the statistics of the call, or that the black box
/// raised.
pub fn reconstruct<T>(
    py: Python<'_>,
    ring: &T::Ring,
    black_box: &Bound<'_, PyAny>,
    variables: Vec<PythonExpression>,
    mut settings: Settings,
    wrap: Wrap<T>,
) -> PyResult<(T, ReconstructionStats)>
where
    T: ReconstructionOutput + Clone + Send + 'static,
    T::Ring: Send,
{
    let batch = settings.batch;
    let speculative = settings.speculative();
    let threaded = settings.threaded::<T>();
    settings.validate_callbacks(py)?;
    let progress = settings.progress.take();
    let interrupt_check = settings.interrupt_check.take();
    let replay = settings.take_replay(py, false, T::NUMBER)?;
    let reconstructor = settings
        .reconstructor::<T>(ring, black_box, variables)?
        .replay(replay);
    let (mut reconstructor, callback_error) =
        with_callbacks(reconstructor, progress, interrupt_check, wrap, threaded);
    let result = if batch {
        let black_box = black_box.clone().unbind();
        let mut failure = None;
        let result = detach(py, || {
            reconstructor.reconstruct(BlackBox::batched(|batch: &Batch<'_>| {
                Python::attach(|py| {
                    evaluate_batch(
                        py,
                        black_box.bind(py),
                        batch,
                        function_value,
                        speculative,
                        &mut failure,
                    )
                })
            }))
        });
        if let Some(error) = take_error(&callback_error).or(failure) {
            return Err(error);
        }
        result
    } else if threaded {
        let black_box = black_box.clone().unbind();
        detach(py, || {
            reconstructor.reconstruct(number_oracle(&black_box, function_value))
        })
    } else {
        reconstructor.reconstruct_serial(|field, point| {
            evaluate(py, black_box, T::NUMBER, field, point, function_value)
        })
    };
    if let Some(error) = take_error(&callback_error) {
        return Err(error);
    }
    let stats = reconstructor.stats().clone();
    match result {
        Ok(result) => Ok((result, stats)),
        Err(error) => Err(into_py_error(
            py,
            error,
            Some(stats_dict(py, &stats)?),
            |error| error,
        )),
    }
}

/// The results of `reconstruct_multiple`, one per function, with the
/// statistics of the call and those of each function.
pub type Multiple<T> = (
    Vec<Result<T, ReconstructionError>>,
    ReconstructionStats,
    Vec<ReconstructionStats>,
);

/// Reconstruct the functions of `black_box` as `T`s, and return them with the
/// statistics of the call and of each function.
///
/// # Errors
///
/// As [`reconstruct`], for the errors that end the whole call, with the
/// statistics of the call and of each function; the failure of one function
/// is its entry of the results.
pub fn reconstruct_multiple<T>(
    py: Python<'_>,
    ring: &T::Ring,
    black_box: &Bound<'_, PyAny>,
    variables: Vec<PythonExpression>,
    mut settings: Settings,
    wrap: Wrap<T>,
) -> PyResult<Multiple<T>>
where
    T: ReconstructionOutput + Clone + Send + 'static,
    T::Ring: Send,
{
    let batch = settings.batch;
    let speculative = settings.speculative();
    let threaded = settings.threaded::<T>();
    settings.validate_callbacks(py)?;
    let progress = settings.progress.take();
    let interrupt_check = settings.interrupt_check.take();
    let replay = settings.take_replay(py, true, T::NUMBER)?;
    let reconstructor = settings
        .reconstructor::<T>(ring, black_box, variables)?
        .replay(replay);
    let (mut reconstructor, callback_error) =
        with_callbacks(reconstructor, progress, interrupt_check, wrap, threaded);
    let result = if batch {
        let black_box = black_box.clone().unbind();
        let mut failure = None;
        let result = detach(py, || {
            reconstructor.reconstruct_multiple(BlackBox::batched(|batch: &Batch<'_>| {
                Python::attach(|py| {
                    evaluate_batch(
                        py,
                        black_box.bind(py),
                        batch,
                        function_values,
                        speculative,
                        &mut failure,
                    )
                })
            }))
        });
        if let Some(error) = take_error(&callback_error).or(failure) {
            return Err(error);
        }
        result
    } else if threaded {
        let black_box = black_box.clone().unbind();
        detach(py, || {
            reconstructor.reconstruct_multiple(number_oracle(&black_box, function_values))
        })
    } else {
        reconstructor.reconstruct_multiple_serial(|field, point| {
            evaluate(py, black_box, T::NUMBER, field, point, function_values)
        })
    };
    if let Some(error) = take_error(&callback_error) {
        return Err(error);
    }
    let stats = reconstructor.stats().clone();
    let output_stats = reconstructor.output_stats().to_vec();
    match result {
        Ok(results) => Ok((results, stats, output_stats)),
        Err(error) => Err(into_py_error(
            py,
            error,
            Some(multiple_stats_dict(py, &stats, &output_stats)?),
            |error| error,
        )),
    }
}

/// The conversion of a result to its Python class.
pub type Wrap<T> = fn(Python<'_>, T) -> PyResult<Py<PyAny>>;

/// The exception that a progress or cancellation callback raised, kept until the call
/// returns.
type CallbackError = Arc<Mutex<Option<PyErr>>>;

/// The exception that a progress or cancellation callback raised, if any.
fn take_error(error: &CallbackError) -> Option<PyErr> {
    error.lock().unwrap_or_else(PoisonError::into_inner).take()
}

/// `reconstructor` with the Python callable `progress`, if any, as its
/// progress callback (see [`Reconstructor::on_progress`]), and the slot of
/// the exception that the callable raises. The callable receives the dict of
/// [`progress_dict`], with the results made Python objects by `wrap`, and
/// stops the call with a truthy return value. An exception stops the call as
/// well, and is kept in the slot, for the caller to raise when the call
/// returns. Once the callback has stopped the call, the reconstruction does
/// not call it again (see [`Reconstructor::on_progress`]), so a later report
/// can neither reach the callable nor replace the exception in the slot.
/// The callable runs with the GIL, which the batched path takes again for
/// it.
///
/// The optional `interrupt_check` takes no arguments and can run on a
/// worker. Both callbacks preserve the first exception for the caller.
///
/// With `check_signals`, the callback also stops the call for a signal,
/// such as the KeyboardInterrupt of Ctrl-C, which it keeps in the slot: the
/// black box of a number on several threads is not called on this thread,
/// which alone handles signals, so the check runs after each prime instead.
fn with_callbacks<T>(
    reconstructor: Reconstructor<T>,
    progress: Option<Py<PyAny>>,
    interrupt_check: Option<Py<PyAny>>,
    wrap: Wrap<T>,
    check_signals: bool,
) -> (Reconstructor<T>, CallbackError)
where
    T: ReconstructionOutput + Clone + 'static,
{
    let error = CallbackError::default();
    let mut reconstructor = reconstructor;
    if let Some(check) = interrupt_check {
        let slot = error.clone();
        reconstructor = reconstructor.interrupt_check(move || {
            Python::attach(
                |py| match check.bind(py).call0().and_then(|v| v.is_truthy()) {
                    Ok(stop) => stop,
                    Err(exception) => {
                        slot.lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .get_or_insert(exception);
                        true
                    }
                },
            )
        });
    }
    if progress.is_none() && !check_signals {
        return (reconstructor, error);
    }
    let slot = error.clone();
    let reconstructor = reconstructor.on_progress(move |info: &Progress<'_, T>| {
        Python::attach(|py| {
            let signals = if check_signals {
                py.check_signals()
            } else {
                Ok(())
            };
            let stop = signals.and_then(|()| match &progress {
                Some(progress) => progress_dict(py, info, wrap)
                    .and_then(|info| progress.bind(py).call1((info,)))
                    .and_then(|stop| stop.is_truthy()),
                None => Ok(false),
            });
            match stop {
                Ok(false) => return ControlFlow::Continue(()),
                Ok(true) => {}
                Err(exception) => {
                    slot.lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .get_or_insert(exception);
                }
            }
            ControlFlow::Break(())
        })
    });
    (reconstructor, error)
}

/// The dict that the progress callable receives: the statistics of the call
/// so far, keyed as by [`stats_dict`], and `prime`, `finished` (a list of
/// pairs of the index of a function that has finished since the previous
/// call and its result, made a Python object by `wrap`, or the
/// ReconstructionError of its failure, not raised), `done` and `outputs`.
fn progress_dict<'py, T: Clone>(
    py: Python<'py>,
    info: &Progress<'_, T>,
    wrap: Wrap<T>,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = stats_dict(py, info.stats())?;
    dict.set_item("prime", info.prime())?;
    let finished = PyList::empty(py);
    for (index, result) in info.finished() {
        let result = match result {
            Ok(value) => wrap(py, value.clone())?,
            Err(error) => into_py_error(py, error, None, |never| match never {})
                .into_value(py)
                .into_any(),
        };
        finished.append((index, result))?;
    }
    dict.set_item("finished", finished)?;
    dict.set_item("done", info.done())?;
    dict.set_item("outputs", info.outputs())?;
    Ok(dict)
}

/// The statistics as a dict keyed by the fields of [`ReconstructionStats`].
fn stats_dict<'py>(py: Python<'py>, stats: &ReconstructionStats) -> PyResult<Bound<'py, PyDict>> {
    let ReconstructionStats {
        selected_methods,
        probes,
        poles,
        attempts,
        primes,
        used_primes,
        unusable_primes,
        selection_probes,
        sparse_rows,
        sparse_row_fallbacks,
        cache_hits,
        univariate_interpolations,
        degree_interpolations,
        // The Ben-Or–Tiwari race is not available from Python.
        ben_or_tiwari_interpolations: _,
        separation_fallbacks,
        linear_solves,
        bma_sequences,
        successful_images,
        support_resets,
        support_reuses,
        support_fallbacks,
        factor_reductions,
        factor_hypotheses,
        denominator_fallbacks,
        candidate_refutations,
        inconsistent_primes,
        unused_probes,
        batches,
        replayed_probes,
        unused_replay_samples,
    } = stats;
    let dict = PyDict::new(py);
    dict.set_item(
        "selected_methods",
        selected_methods
            .iter()
            .map(|m| method_name(*m))
            .collect::<Vec<_>>(),
    )?;
    dict.set_item("used_primes", used_primes)?;
    dict.set_item("inconsistent_primes", inconsistent_primes)?;
    for (name, value) in [
        ("probes", probes),
        ("poles", poles),
        ("attempts", attempts),
        ("primes", primes),
        ("unusable_primes", unusable_primes),
        ("unused_probes", unused_probes),
        ("batches", batches),
        ("replayed_probes", replayed_probes),
        ("unused_replay_samples", unused_replay_samples),
        ("selection_probes", selection_probes),
        ("sparse_rows", sparse_rows),
        ("sparse_row_fallbacks", sparse_row_fallbacks),
        ("cache_hits", cache_hits),
        ("univariate_interpolations", univariate_interpolations),
        ("degree_interpolations", degree_interpolations),
        ("separation_fallbacks", separation_fallbacks),
        ("linear_solves", linear_solves),
        ("bma_sequences", bma_sequences),
        ("successful_images", successful_images),
        ("support_resets", support_resets),
        ("support_reuses", support_reuses),
        ("support_fallbacks", support_fallbacks),
        ("factor_reductions", factor_reductions),
        ("factor_hypotheses", factor_hypotheses),
        ("denominator_fallbacks", denominator_fallbacks),
        ("candidate_refutations", candidate_refutations),
    ] {
        dict.set_item(name, *value)?;
    }
    Ok(dict)
}

/// The statistics of a call of `reconstruct_multiple` as a dict, keyed as by
/// [`stats_dict`], with those of each function under `output_stats`.
fn multiple_stats_dict<'py>(
    py: Python<'py>,
    stats: &ReconstructionStats,
    output_stats: &[ReconstructionStats],
) -> PyResult<Bound<'py, PyDict>> {
    let dict = stats_dict(py, stats)?;
    let output_stats = output_stats
        .iter()
        .map(|stats| stats_dict(py, stats))
        .collect::<PyResult<Vec<_>>>()?;
    dict.set_item("output_stats", output_stats)?;
    Ok(dict)
}

/// The result, or the result and the statistics when `return_stats` is set.
pub fn output<'py, T: IntoPyObject<'py>>(
    py: Python<'py>,
    value: T,
    stats: &ReconstructionStats,
    return_stats: bool,
) -> PyResult<Py<PyAny>> {
    if return_stats {
        (value, stats_dict(py, stats)?).into_py_any(py)
    } else {
        value.into_py_any(py)
    }
}

/// The results of `reconstruct_multiple` as a list with an entry per
/// function: the function, made a Python object by `wrap`, or the exception of
/// its failure, not raised. With `return_stats`, also the statistics of the
/// call, with those of each function under `output_stats`.
pub fn multiple_output<'py, T, W: IntoPyObject<'py>>(
    py: Python<'py>,
    (results, stats, output_stats): Multiple<T>,
    wrap: impl Fn(T) -> W,
    return_stats: bool,
) -> PyResult<Py<PyAny>> {
    let list = PyList::empty(py);
    for result in results {
        match result {
            Ok(value) => list.append(wrap(value))?,
            Err(error) => {
                list.append(into_py_error(py, error, None, |never| match never {}).into_value(py))?
            }
        }
    }
    if return_stats {
        let dict = multiple_stats_dict(py, &stats, &output_stats)?;
        (list, dict).into_py_any(py)
    } else {
        list.into_py_any(py)
    }
}

// Stubs of the overloads on `return_stats`; the class methods themselves are
// skipped by the stub generator.

#[cfg(feature = "python_stubgen")]
macro_rules! stub_param {
    ($name:literal, $kind:ident, $ty:literal) => {
        ParameterInfo {
            name: $name,
            kind: ParameterKind::$kind,
            type_info: || TypeInfo::unqualified($ty),
            default: ParameterDefault::None,
        }
    };
    ($name:literal, $ty:literal = $default:literal) => {
        ParameterInfo {
            name: $name,
            kind: ParameterKind::KeywordOnly,
            type_info: || TypeInfo::unqualified($ty),
            default: ParameterDefault::Expr(|| $default.into()),
        }
    };
}

#[cfg(feature = "python_stubgen")]
macro_rules! reconstruct_stub {
    ($class:ty, $name:literal, $output:expr, $with_stats:expr, $doc:expr, [$($param:expr),* $(,)?]) => {
        submit! {
            PyMethodsInfo {
                struct_id: std::any::TypeId::of::<$class>,
                attrs: &[],
                getters: &[],
                setters: &[],
                file: "python.rs",
                line: line!(),
                column: column!(),
                methods: &[
                    MethodInfo {
                        name: $name,
                        parameters: &[
                            $($param,)*
                            stub_param!("return_stats", "typing.Literal[False]" = "False"),
                        ],
                        r#type: MethodType::Class,
                        r#return: || TypeInfo::unqualified($output),
                        doc: $doc,
                        is_async: false,
                        deprecated: None,
                        type_ignored: None,
                        is_overload: true,
                    },
                    MethodInfo {
                        name: $name,
                        parameters: &[
                            $($param,)*
                            stub_param!("return_stats", KeywordOnly, "typing.Literal[True]"),
                        ],
                        r#type: MethodType::Class,
                        r#return: || TypeInfo::unqualified($with_stats),
                        doc: $doc,
                        is_async: false,
                        deprecated: None,
                        type_ignored: None,
                        is_overload: true,
                    },
                ],
            }
        }
    };
}

// The overloads of `reconstruct` and `reconstruct_multiple` of `$class`, with
// `$positional` after `variables` and `$settings` before the keywords of
// batches, and `$multiple` after them in `reconstruct_multiple`.
#[cfg(feature = "python_stubgen")]
macro_rules! reconstruct_stubs {
    (
        $class:ty,
        $output:literal,
        $doc:expr,
        $multiple_doc:expr,
        [$($positional:expr),* $(,)?],
        [$($settings:expr),* $(,)?],
        [$($multiple:expr),* $(,)?] $(,)?
    ) => {
        reconstruct_stub!(
            $class,
            "reconstruct",
            $output,
            concat!("tuple[", $output, ", dict[str, int | list[int] | list[str]]]"),
            $doc,
            [
                stub_param!(
                    "black_box",
                    PositionalOrKeyword,
                    "typing.Callable[[int, list[int]], int | None] | typing.Callable[[int, list[list[int]]], typing.Sequence[int | None]] | typing.Callable[[int, list[list[int]], int], typing.Sequence[int | None]]"
                ),
                stub_param!("variables", PositionalOrKeyword, "typing.Sequence[Expression]"),
                $($positional,)*
                $($settings,)*
                stub_param!("batch", "bool" = "False"),
                stub_param!("n_cores", "int" = "1"),
                stub_param!(
                    "lookahead",
                    "typing.Literal[\"none\", \"certain\", \"speculative\"]" = "\"certain\""
                ),
                stub_param!(
                    "progress",
                    "typing.Callable[[dict[str, typing.Any]], typing.Any] | None" = "None"
                ),
                stub_param!("interrupt_check", "typing.Callable[[], bool] | None" = "None"),
                stub_param!(
                    "replay",
                    "typing.Iterable[typing.Sequence[typing.Any]] | None" = "None"
                ),
            ]
        );
        reconstruct_stub!(
            $class,
            "reconstruct_multiple",
            concat!("list[", $output, " | ReconstructionError]"),
            concat!(
                "tuple[list[",
                $output,
                " | ReconstructionError], dict[str, int | list[int] | list[str] | list[dict[str, int | list[int] | list[str]]]]]"
            ),
            $multiple_doc,
            [
                stub_param!(
                    "black_box",
                    PositionalOrKeyword,
                    "typing.Callable[[int, list[int]], typing.Sequence[int | None] | None] | typing.Callable[[int, list[list[int]]], typing.Sequence[typing.Sequence[int | None] | None]] | typing.Callable[[int, list[list[int]], int], typing.Sequence[typing.Sequence[int | None] | None]]"
                ),
                stub_param!("variables", PositionalOrKeyword, "typing.Sequence[Expression]"),
                $($positional,)*
                $($settings,)*
                $($multiple,)*
                stub_param!("batch", "bool" = "False"),
                stub_param!("n_cores", "int" = "1"),
                stub_param!(
                    "lookahead",
                    "typing.Literal[\"none\", \"certain\", \"speculative\"]" = "\"certain\""
                ),
                stub_param!(
                    "progress",
                    "typing.Callable[[dict[str, typing.Any]], typing.Any] | None" = "None"
                ),
                stub_param!("interrupt_check", "typing.Callable[[], bool] | None" = "None"),
                stub_param!(
                    "replay",
                    "typing.Iterable[typing.Sequence[typing.Any]] | None" = "None"
                ),
            ]
        );
    };
}

// The docstrings of the class methods, shared by the bindings and the stubs.
// Generated from one source together with the overloads in symbolica.pyi.
// The paragraphs that all of them share are separate macros, which the others
// name by their full path, since a docstring is expanded in polynomial.rs.

macro_rules! calls_doc {
    () => {
        r#"The black box must be deterministic: a point must always give the same value.
Most coordinates are nonzero, but some methods also evaluate at points with
zero coordinates. It is called on this thread, one call at a time: once per
point, or with `batch=True` once per batch of points. An exception other than
`UnusablePrime` raised by the black box stops the reconstruction and is
re-raised unchanged, and the black box is not called again; a return value of
another type raises TypeError in the same way. With `batch=True` and a
`lookahead` other than "none", the black box is also called at points
evaluated ahead that the reconstruction may then not use; an exception
there ends the call all the same, so return None at a pole
instead of raising, for example instead of letting `pow(den, -1, prime)`
raise ValueError. Ctrl-C interrupts the reconstruction between two calls.

The primes come one at a time, and the black box is never called at an
earlier prime again. To prepare data once per prime, such as its inputs
reduced modulo the prime, cache a function of the prime with
`functools.lru_cache(maxsize=1)`, which keeps the data of the current prime
only:

    from functools import lru_cache

    @lru_cache(maxsize=1)
    def setup(prime):
        ...  # the inputs modulo prime, or None if they do not exist

    def black_box(prime, point):
        inputs = setup(prime)
        if inputs is None:
            raise UnusablePrime
        ...

With `batch=True`, call it with the prime of the batch. The cache knows only
the prime: define `setup` next to the call, or call `setup.cache_clear()`
before it, so that a call at the same prime as an earlier one does not reuse
the data of other inputs. Return None rather than raise in `setup`, since
`lru_cache` does not keep an exception and would run `setup` again.
"#
    };
}
pub(crate) use calls_doc;

// `$value` is what the black box returns at a point, `$call` the call of the
// recipe.
macro_rules! batch_doc {
    ($value:literal, $call:literal) => {
        concat!(
            r#"With `batch=True`, the black box is called as `black_box(prime, points)` with
a list of points modulo one prime. It returns a list with an entry per point,
in order: "#,
            $value,
            r#" at that point, in the same form as above. A list
of another length raises ValueError. With `lookahead="speculative"`, it is
called as `black_box(prime, points, required)` instead: the first `required`
points must be answered, and the others are points that the reconstruction
may ask for later. It returns a list for the leading points, at least
`required` of them and at most all; a shorter list raises ValueError, and a
point that it leaves out can come back in a later batch. Raising
`UnusablePrime` declares the whole prime unusable. Between the calls, the
reconstruction runs without the GIL, so that other Python threads keep
running. The black box can evaluate the points of a batch in parallel, for
example in a process pool, with a function at the top level of a module, so
that it can be pickled; with `lookahead="speculative"`, this one evaluates
the required points, and optional ones only to keep every worker busy:

    from concurrent.futures import ProcessPoolExecutor

    def f(prime, point):
        ...  # "#,
            $value,
            r#" at one point, as without batch=True

    if __name__ == "__main__":
        with ProcessPoolExecutor(8) as pool:
            def black_box(prime, points, required=None):
                if required is not None:
                    points = points[:max(required, 8)]
                chunk = max(1, len(points) // 32)
                return list(pool.map(f, [prime] * len(points), points, chunksize=chunk))

            g = "#,
            $call,
            r#"

Worker processes that run only Python code or other programs need no
license. Workers that call Symbolica themselves need one, since without a
license Symbolica runs on one thread per user, across all processes. With the
start methods "spawn" and "forkserver" (the default on every platform since
Python 3.14), the workers import the main module again: keep its code that
uses Symbolica under `if __name__ == "__main__":`.
"#
        )
    };
}
pub(crate) use batch_doc;

macro_rules! keywords_doc {
    (single) => {
        r#"batch: bool
    Call the black box once per batch of points, as
    `black_box(prime, points)`, or `black_box(prime, points, required)` with
    `lookahead="speculative"`, instead of once per point (default: False),
    see above.
n_cores: int
    Above 1, it needs `batch=True` (default: 1). One function is
    reconstructed on one lane, so a batch already holds every point that can
    be evaluated at that moment, since the next batch depends on its values:
    evaluating the points of a batch in parallel is the job of the black
    box, for example with a process pool or vectorised code. With
    `lookahead="speculative"`, `n_cores` sets how far ahead the
    reconstruction reads, and so how many optional points a batch can hold:
    set it to the number of points that the black box evaluates at once.
    With "none" or "certain" it has no effect here.
lookahead: str
    Which points a batch holds (default: "certain"): "none" for only the
    point that the reconstruction waits for, so that the batches are the
    points of `batch=False`, in the same order; "certain" also for the points
    that it will ask for unless an attempt fails, which makes the batches
    larger at the cost of a few points that are evaluated but not used
    (`unused_probes`); "speculative" also for points that it may ask for,
    which the black box may leave out (see above), at the cost of more
    unused points. For a black box that raises no exception (see above), it
    never changes the result. Ignored without `batch=True`.
progress: Callable[[dict[str, Any]], Any] | None
    Called as `progress(info)` between the steps of the reconstruction,
    never per point (default: None): over the rationals after the images
    and after the checks at each prime, over a finite field once the
    function has finished. `info` is a dict with the work of the call so
    far, keyed as with `return_stats`, and with the keys `prime` (the prime
    of the step, or None), `finished` (a list of `(index, result)` pairs of
    the functions that have finished since the previous call, here
    `(0, result)` once the function has finished, with the
    ReconstructionError of a failure, not raised), `done` (the number of
    functions that have finished) and `outputs` (the number of functions).
    A truthy return value stops the reconstruction, which then raises
    ReconstructionError unless the function has finished. An exception
    raised by `progress` stops it as well, and is re-raised unchanged. A
    `progress` that returns a falsy value changes neither the result nor
    the calls of the black box.
interrupt_check: Callable[[], bool] | None
    Optional cancellation check, called between steps and before black-box
    calls, including on worker threads. A truthy result interrupts the whole
    call with error kind "interrupted". For example, pass `event.is_set`.
    Use `progress` to stop at phase boundaries and keep finished results.
replay: Iterable[Sequence[Any]] | None
    Answers of the black box recorded during earlier calls, to resume a
    call that was interrupted or crashed without evaluating its points again
    (default: None). Each entry is a `(prime, point, value)` tuple or list,
    with the point and the value as the black box received and returned
    them, or `(prime, None, None)` for a prime at which it raised
    `UnusablePrime`. The sample points follow from the settings, so a call
    with the settings of the recorded one evaluates the same points: each
    point is looked up first, and only the points without an entry reach
    the black box. The entries must be answers of the same black box, which
    is not checked; entries of other points are not used, and do not change
    the result. With `return_stats=True`, `replayed_probes` counts the points
    answered from `replay`, included in `probes`, and `unused_replay_samples`
    the entries that were not used: check that it is zero to accept only a
    record of the same call. `progress` sees both counts during the call:
    `replayed_probes` so far, and over the rationals the entries left unused
    at the primes that the reconstruction has left, which it never comes
    back to (over a finite field, a single prime, the count stays 0 until
    the call returns). So `progress=lambda info:
    info["unused_replay_samples"] > 0 or info["replayed_probes"] == 0`
    rejects a record of another call at the first call of `progress`,
    after one prime, with a ReconstructionError of `kind` "stopped": the
    second test catches a record without an entry at the first prime. It
    holds for a non-empty record of a call with the same settings, apart
    from the limits and `progress`, and not with `lookahead="speculative"`
    and `n_cores` above 1. The values are reduced modulo the prime, as
    those that the black box returns are, so the raw return values can be
    recorded. Points that are not below their prime, or of another number
    of coordinates than the variables, and two entries at the same point
    with different values raise ValueError. To record, wrap the black box,
    here in a file of JSON lines:

        import json

        def record(entry):
            with open("samples.jsonl", "a") as log:
                log.write(json.dumps(entry) + "\n")

        def recorded(prime, point):
            try:
                value = black_box(prime, point)
            except UnusablePrime:
                record([prime, None, None])
                raise
            record([prime, point, value])
            return value

        with open("samples.jsonl") as log:
            samples = [json.loads(line) for line in log]

    and repeat the call with `recorded` as the black box and with
    `replay=samples`. A batch black box records the entries of
    `zip(points, values)` for the values that it returns, which with
    `lookahead="speculative"` can be fewer than the points, and
    `[prime, None, None]` when it raises `UnusablePrime`. An entry
    `(prime, None, None)` answers the points of the prime that have no
    entry of their own, so a black box that returned values at some points
    of a prime before it raised `UnusablePrime` is replayed as it ran.
"#
    };
    (multiple) => {
        r#"batch: bool
    Call the black box once per batch of points, as
    `black_box(prime, points)`, or `black_box(prime, points, required)` with
    `lookahead="speculative"`, instead of once per point (default: False),
    see above.
n_cores: int
    The number of functions that are reconstructed at once (default: 1),
    capped by the threads that the license allows. Above 1, it needs
    `batch=True`: a batch then holds the points of all functions that are
    being reconstructed, so the batches are larger. With
    `lookahead="speculative"`, it also sets how far ahead each function
    reads. For a black box that raises no exception (see above), it never
    changes the results.
lookahead: str
    Which points a batch holds (default: "certain"): "none" for only the
    points that the functions wait for, one per function that is being
    reconstructed; "certain" also for the points that they will ask for
    unless an attempt fails, which makes the batches larger at the cost of a
    few points that are evaluated but not used (`unused_probes`);
    "speculative" also for points that they may ask for, which the black box
    may leave out (see above), at the cost of more unused points. For a
    black box that raises no exception (see above), it never changes the
    results. Ignored without `batch=True`.
progress: Callable[[dict[str, Any]], Any] | None
    Called as `progress(info)` between the steps of the reconstruction,
    never per point (default: None): over the rationals after the images
    and after the checks at each prime, over a finite field after each
    function, or with `n_cores` above 1 once all functions have finished.
    `info` is a dict with the work of the call so far, keyed as with
    `return_stats` (without `output_stats`), and with the keys `prime` (the
    prime of the step, or None), `finished` (a list of `(index, result)`
    pairs of the functions that have finished since the previous call, with
    the entry that the returned list will have for each), `done` (the
    number of functions that have finished) and `outputs` (the number of
    functions, or None before the black box has returned a list). So the
    results can be used before the other functions have finished. A truthy
    return value stops the reconstruction: the functions that have finished
    keep their results, and the others get a ReconstructionError. An
    exception raised by `progress` stops it as well, and is re-raised
    unchanged. A `progress` that returns a falsy value changes neither the
    results nor the calls of the black box.
interrupt_check: Callable[[], bool] | None
    Optional cancellation check, called between steps and before black-box
    calls, including on worker threads. A truthy result interrupts the whole
    call with error kind "interrupted". For example, pass `event.is_set`.
    Use `progress` to stop at phase boundaries and keep finished results.
replay: Iterable[Sequence[Any]] | None
    Answers of the black box recorded during earlier calls, to resume a
    call that was interrupted or crashed without evaluating its points again
    (default: None). Each entry is a `(prime, point, values)` tuple or list,
    with the point and the values as the black box received and returned
    them, or `(prime, None, None)` for a prime at which it raised
    `UnusablePrime`. The sample points follow from the settings, so a call
    with the settings of the recorded one evaluates the same points: each
    point is looked up first, and only the points without an entry reach
    the black box. The entries must be answers of the same black box, which
    is not checked; entries of other points are not used, and do not change
    the results. With `return_stats=True`, `replayed_probes` counts the points
    answered from `replay`, included in `probes`, and `unused_replay_samples`
    the entries that were not used: check that it is zero to accept only a
    record of the same call. `progress` sees both counts during the call:
    `replayed_probes` so far, and over the rationals the entries left unused
    at the primes that the reconstruction has left, which it never comes
    back to (over a finite field, a single prime, the count stays 0 until
    the call returns). So `progress=lambda info:
    info["unused_replay_samples"] > 0 or info["replayed_probes"] == 0`
    stops the call at the first call of `progress`, after one prime, if the
    record is one of another call: the second test catches a record without
    an entry at the first prime. It holds for a non-empty record of a call
    with the same settings, apart from the limits and `progress`, and not
    with `lookahead="speculative"` and `n_cores` above 1. The values are
    reduced modulo the prime, as
    those that the black box returns are, so the raw return values can be
    recorded. Points that are not below their prime, or of another number
    of coordinates than the variables, two entries at the same point with
    different values, and lists of values of different lengths or of none
    raise ValueError. To record, wrap the black box, here in a file of JSON
    lines:

        import json

        def record(entry):
            with open("samples.jsonl", "a") as log:
                log.write(json.dumps(entry) + "\n")

        def recorded(prime, point):
            try:
                value = black_box(prime, point)
            except UnusablePrime:
                record([prime, None, None])
                raise
            record([prime, point, value])
            return value

        with open("samples.jsonl") as log:
            samples = [json.loads(line) for line in log]

    and repeat the call with `recorded` as the black box and with
    `replay=samples`. A batch black box records the entries of
    `zip(points, values)` for the values that it returns, which with
    `lookahead="speculative"` can be fewer than the points, and
    `[prime, None, None]` when it raises `UnusablePrime`. An entry
    `(prime, None, None)` answers the points of the prime that have no
    entry of their own, so a black box that returned values at some points
    of a prime before it raised `UnusablePrime` is replayed as it ran.
"#
    };
}
pub(crate) use keywords_doc;

macro_rules! stats_doc {
    () => {
        r#"    With `return_stats=True`, a tuple of the result and a dict with the
    work of the call, keyed by the fields of the Rust `ReconstructionStats`:
    `probes` (the points at which the black box was evaluated, including
    those that gave None), `poles`, `attempts`, `primes`, `used_primes` (the
    primes at which the black box was called, in order), `unusable_primes`
    (those at which it raised UnusablePrime), `batches` (the calls of a batch
    black box), `unused_probes` (points of batches that no attempt used),
    `replayed_probes` and `unused_replay_samples` (see `replay`),
    `selected_methods` (a list of method names) and more counters.
"#
    };
}
pub(crate) use stats_doc;

// The paragraph of the docstrings of `reconstruct_multiple` on how the
// functions share the work.
// `$unless` names what besides the limits of the whole call can change the
// points of a function.
macro_rules! multiple_doc {
    () => {
        r#"The black box is evaluated once at each point shared by several functions.
Changing the set or order of functions can change the points used and the
cost per function. If a function fails, its entry in the result is a
ReconstructionError and the other functions continue.
"#
    };
}
pub(crate) use multiple_doc;

macro_rules! multiple_returns_doc {
    ($class:literal) => {
        concat!(
            r#"Returns
-------
list["#,
            $class,
            r#" | ReconstructionError] | tuple[list["#,
            $class,
            r#" | ReconstructionError], dict[str, int | list[int] | list[str] | list[dict[str, int | list[int] | list[str]]]]]
    A list with an entry per function, in the order of the lists of the
    black box: the function, as `reconstruct` returns it, or the
    ReconstructionError of its failure.
    With `return_stats=True`, a tuple of the list and a dict with the work
    of the call, keyed as for `reconstruct`, in which `probes` counts the
    points at which the black box was evaluated, and with the key
    `output_stats`: a list with a dict per function, of the same form,
    with its work in this call. Its `probes` are the points that
    the function used, whichever function asked for them first.
"#
        )
    };
}
pub(crate) use multiple_returns_doc;

macro_rules! rational_polynomial_reconstruct_doc {
    () => {
        concat!(
            r#"Reconstruct a rational function with rational coefficients from its values
modulo primes, given by a black box.

No degrees or monomials need to be known: they are found adaptively, and the
cost, counted in black-box calls (probes), grows with the number of terms and
the degrees of the result.

`black_box(prime, point)` returns the value of the unknown function `f`
modulo `prime` at `point`, a list of ints in `[0, prime)` with one coordinate
per entry of `variables`, in the same order. It returns an int (any int: it is
reduced modulo `prime`, negative values are allowed) or None where `f` has no
value, for example at a pole; such points are skipped, so they must be the
exception. The reconstruction chooses the primes (above 2^61, or smooth primes
for the BMA methods), so the black box must return `f mod prime` for the same
`f` at every prime. Where it cannot evaluate `f` modulo `prime` at all, for
example at a prime that divides the denominator of a coefficient of `f`, it
raises `UnusablePrime`, and the reconstruction moves on to another prime.

"#,
            $crate::api::python::reconstruction::calls_doc!(),
            r#"
With the same settings and black box, the black box is called at the same
points and gives the same result, for a given Symbolica version. The result is
probabilistic: a candidate is accepted only after it agrees with the black box
at `verification_points` fresh random points for each of `verification_primes`
distinct primes outside the set used to build the candidate.

"#,
            $crate::api::python::reconstruction::batch_doc!("the value", "RationalPolynomial.reconstruct(black_box, [x, y], batch=True)"),
            r#"
Parameters
----------
black_box: Callable[[int, list[int]], int | None] | Callable[[int, list[list[int]]], Sequence[int | None]] | Callable[[int, list[list[int]], int], Sequence[int | None]]
    Evaluates the function modulo a prime at a point, or with `batch=True`
    at each point of a list, see above.
variables: Sequence[Expression]
    The variables of the function, as for `Expression.to_polynomial(vars=...)`.
    Their order affects the cost, not the result.
method: str
    The method of each prime image (default: "automatic"). "automatic"
    probes a few univariate slices in each attempt and selects
    "balanced_zippel", "balanced_zippel_separated" or "cuyt_lee_pruned".
    The others: "balanced_zippel" for sparse functions with high degrees in
    single variables; "balanced_zippel_separated" when the denominator is a
    polynomial in the last variable times one in the others; "cuyt_lee" and
    "cuyt_lee_pruned" for a low total degree; "hu_monagan" for sparse rational
    functions with high degrees in all but the last variable; and
    "polynomial_bma", only with denominator hints that contain the whole
    denominator.
seed: int | None
    The seed of the random sample points, between 0 and 2^64 - 1 (default:
    a fixed constant).
verification_points: int
    The number of fresh random points at which a candidate must agree with
    the black box (default: 3), between 1 and 65536. More points make a
    wrong result less likely, at the cost of more probes.
initial_degree_bound: int | None
    The starting degree bound of the adaptive degree search (default: 128).
    It is doubled after four failed attempts, and at once when a univariate
    slice exceeds it. A bound close to the actual degree saves work.
max_degree: int | None
    A hard cap on the degree bound (default: none, only the limits of the
    field and of the 16-bit exponents).
bma_degree_bounds: Sequence[int] | None
    The degree of each variable in the Kronecker box of "polynomial_bma" and
    "hu_monagan", one entry per variable (default: none, the adaptive degree
    bound). Ignored by the other methods.
max_probes: int | None
    The largest number of black-box calls, over all primes (default: no
    limit).
max_attempts: int | None
    The largest number of attempts per prime image (default: no limit).
verification_primes: int
    The number of distinct fresh primes at which the same candidate must
    agree before acceptance (default 1). Must be positive. Each prime counts
    towards `max_primes`.
max_bad_primes: int
    Allow this many inconsistent images per output (default 0, disabled).
    Recovery costs extra arithmetic. Only fresh checks confirm a recovery.
    If a verified candidate exceeds the limit, the error kind is
    "bad_prime_limit". Stats list the offending primes in `inconsistent_primes`.
    Use `max_primes` to bound attempts when recovery is impossible.
max_primes: int | None
    The largest number of primes, verification primes included (default:
    no limit). At least 2.
max_time: float | None
    A time limit in seconds for the whole call (default: none). It is
    checked between black-box calls and between the steps of the
    reconstruction, so a long step can overrun it.
degree_race: bool
    On each univariate slice, try unequal numerator and denominator
    degrees alongside standard interpolation using the same samples
    (default: True). The first method to pass its checks wins. This
    extra arithmetic can save probes when the degrees differ greatly.
degree_race_limit: int | None
    Cap the smaller of the two degrees tried by the race (default:
    None, no extra cap). For example, 5 allows degrees (100, 5) and
    (5, 100). Zero tries only polynomials and their reciprocals.
    Standard interpolation still runs up to `max_degree`. Ignored
    when `degree_race=False`. A smaller cap can save time when probes
    are cheap or the two degrees are nearly equal.
denominator_hints: Sequence[Expression | Polynomial | tuple[Expression | Polynomial, int]] | None
    Known or suspected factors of the denominator, each a polynomial or a
    `(polynomial, power)` tuple; a bare factor has power 1 (default: no
    hints). The reconstruction interpolates the function times the hints
    and divides them out again, so the result does not change. Hints save
    probes when they remove much of the degree of the denominator. They may
    be partial, composite, scaled by a constant, or wrong: a wrong hint only
    costs probes. Their variables must be among `variables`.
"#,
            $crate::api::python::reconstruction::keywords_doc!(single),
            r#"return_stats: bool
    Also return the statistics of the call (default: False).

Returns
-------
RationalPolynomial | tuple[RationalPolynomial, dict[str, int | list[int] | list[str]]]
    The function in lowest terms, with integer coefficients and a
    denominator with a positive leading coefficient.
"#,
            $crate::api::python::reconstruction::stats_doc!(),
            r#"
Raises
------
ValueError
    If the settings, the variables or a denominator hint are invalid, or the
    method is unknown or does not support the field.
    Also if `n_cores` is above 1 without `batch=True`, or a batch black box
    returns a list of the wrong length (see above).
ReconstructionError
    If the reconstruction fails: no candidate verifies up to the largest
    degree bound, the black box gives no values, the primes run out,
    or a limit of the settings is reached.
    Its `kind` says why, and its `stats` holds the work of the call (see
    ReconstructionError).
TypeError
    If the black box is not callable or returns something else than an int
    or None (with `batch=True`, a list of them).
Exception
    Any exception raised by the black box, `progress` or `interrupt_check`, unchanged.

Examples
--------
>>> from symbolica import E, S, RationalPolynomial
>>> x, y = S('x', 'y')
>>> def black_box(prime, point):
...     x, y = point
...     den = (x * y - 7) % prime
...     if den == 0:
...         return None  # a pole
...     num = x * x * pow(3, -1, prime) + 5 * y
...     return num * pow(den, -1, prime)
>>> f = RationalPolynomial.reconstruct(black_box, [x, y])
>>> f == E('(x^2/3+5*y)/(x*y-7)').to_rational_polynomial([x, y])
True
>>> f, stats = RationalPolynomial.reconstruct(
...     black_box, [x, y], denominator_hints=[E('x*y-7')], return_stats=True)
>>> stats['probes'] > 0
True"#
        )
    };
}
pub(crate) use rational_polynomial_reconstruct_doc;

macro_rules! finite_field_rational_polynomial_reconstruct_doc {
    () => {
        concat!(
            r#"Reconstruct a rational function over the finite field of `prime` from its
values, given by a black box.

No degrees or monomials need to be known: they are found adaptively, and the
cost, counted in black-box calls (probes), grows with the number of terms and
the degrees of the result.

`black_box(prime, point)` returns the value of the unknown function `f`
modulo `prime` at `point`, a list of ints in `[0, prime)` with one coordinate
per entry of `variables`, in the same order. It is only called with the
`prime` of this call, and each distinct point is requested at most once. It
returns an int (any int: it is reduced modulo `prime`, negative values are
allowed) or None where `f` has no value, for example at a pole; such points
are skipped, so they must be the exception. A black box that cannot evaluate
`f` modulo `prime` at all raises `UnusablePrime`, which over a finite field
raises ReconstructionError, since there is no other prime.

"#,
            $crate::api::python::reconstruction::calls_doc!(),
            r#"
With the same settings and black box, the black box is called at the same
points and gives the same result, for a given Symbolica version. The result is
probabilistic: a candidate is accepted only after it agrees with the black box
at `verification_points` fresh random points. A wrong candidate passes one
check with probability at most `d / (prime - 1)`, with `d` about the total
degree of the result. Prefer a prime of 61 bits or more, or raise
`verification_points` for a small prime.

"#,
            $crate::api::python::reconstruction::batch_doc!("the value", "FiniteFieldRationalPolynomial.reconstruct(black_box, [x, y], p, batch=True)"),
            r#"
Parameters
----------
black_box: Callable[[int, list[int]], int | None] | Callable[[int, list[list[int]]], Sequence[int | None]] | Callable[[int, list[list[int]], int], Sequence[int | None]]
    Evaluates the function modulo a prime at a point, or with `batch=True`
    at each point of a list, see above.
variables: Sequence[Expression]
    The variables of the function, as for `Expression.to_polynomial(vars=...)`.
    Their order affects the cost, not the result.
prime: int
    The odd prime of the finite field. The degree bound cannot exceed about
    `prime / 8`.
method: str
    The method of each prime image (default: "automatic"). "automatic"
    probes a few univariate slices in each attempt and selects
    "balanced_zippel", "balanced_zippel_separated" or "cuyt_lee_pruned".
    The others: "balanced_zippel" for sparse functions with high degrees in
    single variables; "balanced_zippel_separated" when the denominator is a
    polynomial in the last variable times one in the others; "cuyt_lee" and
    "cuyt_lee_pruned" for a low total degree; "hu_monagan" for sparse rational
    functions with high degrees in all but the last variable; and
    "polynomial_bma", only with denominator hints that contain the whole
    denominator.
    "hu_monagan" and "polynomial_bma" need a prime whose `p - 1` is
    smooth; with another prime they raise ValueError.
seed: int | None
    The seed of the random sample points, between 0 and 2^64 - 1 (default:
    a fixed constant).
verification_points: int
    The number of fresh random points at which a candidate must agree with
    the black box (default: 3), between 1 and 65536. More points make a
    wrong result less likely, at the cost of more probes.
initial_degree_bound: int | None
    The starting degree bound of the adaptive degree search (default: 128).
    It is doubled after four failed attempts, and at once when a univariate
    slice exceeds it. A bound close to the actual degree saves work.
max_degree: int | None
    A hard cap on the degree bound (default: none, only the limits of the
    field and of the 16-bit exponents).
bma_degree_bounds: Sequence[int] | None
    The degree of each variable in the Kronecker box of "polynomial_bma" and
    "hu_monagan", one entry per variable (default: none, the adaptive degree
    bound). Ignored by the other methods.
max_probes: int | None
    The largest number of black-box calls (default: no
    limit).
max_attempts: int | None
    The largest number of attempts (default: no limit).
max_time: float | None
    A time limit in seconds for the whole call (default: none). It is
    checked between black-box calls and between the steps of the
    reconstruction, so a long step can overrun it.
degree_race: bool
    On each univariate slice, try unequal numerator and denominator
    degrees alongside standard interpolation using the same samples
    (default: True). The first method to pass its checks wins. This
    extra arithmetic can save probes when the degrees differ greatly.
degree_race_limit: int | None
    Cap the smaller of the two degrees tried by the race (default:
    None, no extra cap). For example, 5 allows degrees (100, 5) and
    (5, 100). Zero tries only polynomials and their reciprocals.
    Standard interpolation still runs up to `max_degree`. Ignored
    when `degree_race=False`. A smaller cap can save time when probes
    are cheap or the two degrees are nearly equal.
denominator_hints: Sequence[Expression | Polynomial | tuple[Expression | Polynomial, int]] | None
    Known or suspected factors of the denominator, each a polynomial or a
    `(polynomial, power)` tuple; a bare factor has power 1 (default: no
    hints). The reconstruction interpolates the function times the hints
    and divides them out again, so the result does not change. Hints save
    probes when they remove much of the degree of the denominator. They may
    be partial, composite, scaled by a constant, or wrong: a wrong hint only
    costs probes. Their variables must be among `variables`.
"#,
            $crate::api::python::reconstruction::keywords_doc!(single),
            r#"return_stats: bool
    Also return the statistics of the call (default: False).

Returns
-------
FiniteFieldRationalPolynomial | tuple[FiniteFieldRationalPolynomial, dict[str, int | list[int] | list[str]]]
    The function in lowest terms, with a monic denominator.
"#,
            $crate::api::python::reconstruction::stats_doc!(),
            r#"
Raises
------
ValueError
    If the settings, the variables, a denominator hint or the prime are
    invalid, or the method is unknown or does not support the field.
    Also if `n_cores` is above 1 without `batch=True`, or a batch black box
    returns a list of the wrong length (see above).
ReconstructionError
    If the reconstruction fails: no candidate verifies up to the largest
    degree bound, the black box gives no values,
    the black box raises UnusablePrime, or a limit of the settings is reached.
    Its `kind` says why, and its `stats` holds the work of the call (see
    ReconstructionError).
TypeError
    If the black box is not callable or returns something else than an int
    or None (with `batch=True`, a list of them).
Exception
    Any exception raised by the black box, `progress` or `interrupt_check`, unchanged.

Examples
--------
>>> from symbolica import E, S, FiniteFieldRationalPolynomial
>>> x, y = S('x', 'y')
>>> p = 2305843009213693951  # 2^61 - 1
>>> def black_box(prime, point):
...     x, y = point
...     den = (x + y + 4 * x * y) % prime
...     return None if den == 0 else (3 * x + 7 * y) * pow(den, -1, prime)
>>> f = FiniteFieldRationalPolynomial.reconstruct(black_box, [x, y], p)
>>> f == E('(3*x+7*y)/(x+y+4*x*y)').to_rational_polynomial([x, y]).to_finite_field(p)
True"#
        )
    };
}
pub(crate) use finite_field_rational_polynomial_reconstruct_doc;

macro_rules! polynomial_reconstruct_doc {
    () => {
        concat!(
            r#"Reconstruct a polynomial with rational coefficients from its values modulo
primes, given by a black box.

No degrees or monomials need to be known: they are found adaptively, and the
cost, counted in black-box calls (probes), grows with the number of terms and
the degrees of the result.

`black_box(prime, point)` returns the value of the unknown function `f`
modulo `prime` at `point`, a list of ints in `[0, prime)` with one coordinate
per entry of `variables`, in the same order. It returns an int (any int: it is
reduced modulo `prime`, negative values are allowed) or None where `f` has no
value, for example at a pole; such points are skipped, so they must be the
exception. The reconstruction chooses the primes (above 2^61, or smooth primes
for the BMA methods), so the black box must return `f mod prime` for the same
`f` at every prime. Where it cannot evaluate `f` modulo `prime` at all, for
example at a prime that divides the denominator of a coefficient of `f`, it
raises `UnusablePrime`, and the reconstruction moves on to another prime.

"#,
            $crate::api::python::reconstruction::calls_doc!(),
            r#"
With the same settings and black box, the black box is called at the same
points and gives the same result, for a given Symbolica version. The result is
probabilistic: a candidate is accepted only after it agrees with the black box
at `verification_points` fresh random points for each of `verification_primes`
distinct primes outside the set used to build the candidate.

"#,
            $crate::api::python::reconstruction::batch_doc!("the value", "Polynomial.reconstruct(black_box, [x, y], batch=True)"),
            r#"
Parameters
----------
black_box: Callable[[int, list[int]], int | None] | Callable[[int, list[list[int]]], Sequence[int | None]] | Callable[[int, list[list[int]], int], Sequence[int | None]]
    Evaluates the function modulo a prime at a point, or with `batch=True`
    at each point of a list, see above.
variables: Sequence[Expression]
    The variables of the function, as for `Expression.to_polynomial(vars=...)`.
    Their order affects the cost, not the result.
method: str
    The method of each prime image (default: "automatic"). "automatic"
    alternates "polynomial_bma", whose probes grow with the number of
    terms, with "balanced_zippel" where the field allows it, and rejects a
    function that is not a polynomial.
    The others: "balanced_zippel" for sparse functions with high degrees in
    single variables; "balanced_zippel_separated" when the denominator is a
    polynomial in the last variable times one in the others; "cuyt_lee" and
    "cuyt_lee_pruned" for a low total degree; "hu_monagan" for sparse rational
    functions with high degrees in all but the last variable; and
    "polynomial_bma" for sparse polynomials.
seed: int | None
    The seed of the random sample points, between 0 and 2^64 - 1 (default:
    a fixed constant).
verification_points: int
    The number of fresh random points at which a candidate must agree with
    the black box (default: 3), between 1 and 65536. More points make a
    wrong result less likely, at the cost of more probes.
initial_degree_bound: int | None
    The starting degree bound of the adaptive degree search (default: 128).
    It is doubled after four failed attempts, and at once when a univariate
    slice exceeds it. A bound close to the actual degree saves work.
max_degree: int | None
    A hard cap on the degree bound (default: none, only the limits of the
    field and of the 16-bit exponents).
bma_degree_bounds: Sequence[int] | None
    The degree of each variable in the Kronecker box of "polynomial_bma" and
    "hu_monagan", one entry per variable (default: none, the adaptive degree
    bound). Ignored by the other methods.
max_probes: int | None
    The largest number of black-box calls, over all primes (default: no
    limit).
max_attempts: int | None
    The largest number of attempts per prime image (default: no limit).
verification_primes: int
    The number of distinct fresh primes at which the same candidate must
    agree before acceptance (default 1). Must be positive. Each prime counts
    towards `max_primes`.
max_bad_primes: int
    Allow this many inconsistent images per output (default 0, disabled).
    Recovery costs extra arithmetic. Only fresh checks confirm a recovery.
    If a verified candidate exceeds the limit, the error kind is
    "bad_prime_limit". Stats list the offending primes in `inconsistent_primes`.
    Use `max_primes` to bound attempts when recovery is impossible.
max_primes: int | None
    The largest number of primes, verification primes included (default:
    no limit). At least 2.
max_time: float | None
    A time limit in seconds for the whole call (default: none). It is
    checked between black-box calls and between the steps of the
    reconstruction, so a long step can overrun it.
degree_race: bool
    On each univariate slice, try unequal numerator and denominator
    degrees alongside standard interpolation using the same samples
    (default: True). The first method to pass its checks wins. This
    extra arithmetic can save probes when the degrees differ greatly.
degree_race_limit: int | None
    Cap the smaller of the two degrees tried by the race (default:
    None, no extra cap). For example, 5 allows degrees (100, 5) and
    (5, 100). Zero tries only polynomials and their reciprocals.
    Standard interpolation still runs up to `max_degree`. Ignored
    when `degree_race=False`. A smaller cap can save time when probes
    are cheap or the two degrees are nearly equal.
"#,
            $crate::api::python::reconstruction::keywords_doc!(single),
            r#"return_stats: bool
    Also return the statistics of the call (default: False).

Returns
-------
Polynomial | tuple[Polynomial, dict[str, int | list[int] | list[str]]]
    The polynomial.
"#,
            $crate::api::python::reconstruction::stats_doc!(),
            r#"
Raises
------
ValueError
    If the settings or the variables are invalid, or the method is unknown
    or does not support the field.
    Also if `n_cores` is above 1 without `batch=True`, or a batch black box
    returns a list of the wrong length (see above).
ReconstructionError
    If the reconstruction fails: no candidate verifies up to the largest
    degree bound, the black box gives no values, the primes run out, the function is not a polynomial,
    or a limit of the settings is reached.
    Its `kind` says why, and its `stats` holds the work of the call (see
    ReconstructionError).
TypeError
    If the black box is not callable or returns something else than an int
    or None (with `batch=True`, a list of them).
Exception
    Any exception raised by the black box, `progress` or `interrupt_check`, unchanged.

Examples
--------
>>> from symbolica import E, S, Polynomial
>>> x, y = S('x', 'y')
>>> def black_box(prime, point):
...     x, y = point
...     return pow(x, 100, prime) * y * pow(7, -1, prime) + 3 * pow(y, 50, prime) + 1
>>> f = Polynomial.reconstruct(black_box, [x, y])
>>> f == E('x^100*y/7+3*y^50+1').to_polynomial(vars=[x, y])
True"#
        )
    };
}
pub(crate) use polynomial_reconstruct_doc;

macro_rules! finite_field_polynomial_reconstruct_doc {
    () => {
        concat!(
            r#"Reconstruct a polynomial over the finite field of `prime` from its values,
given by a black box.

No degrees or monomials need to be known: they are found adaptively, and the
cost, counted in black-box calls (probes), grows with the number of terms and
the degrees of the result.

`black_box(prime, point)` returns the value of the unknown function `f`
modulo `prime` at `point`, a list of ints in `[0, prime)` with one coordinate
per entry of `variables`, in the same order. It is only called with the
`prime` of this call, and each distinct point is requested at most once. It
returns an int (any int: it is reduced modulo `prime`, negative values are
allowed) or None where `f` has no value, for example at a pole; such points
are skipped, so they must be the exception. A black box that cannot evaluate
`f` modulo `prime` at all raises `UnusablePrime`, which over a finite field
raises ReconstructionError, since there is no other prime.

"#,
            $crate::api::python::reconstruction::calls_doc!(),
            r#"
With the same settings and black box, the black box is called at the same
points and gives the same result, for a given Symbolica version. The result is
probabilistic: a candidate is accepted only after it agrees with the black box
at `verification_points` fresh random points. A wrong candidate passes one
check with probability at most `d / (prime - 1)`, with `d` about the total
degree of the result. Prefer a prime of 61 bits or more, or raise
`verification_points` for a small prime.

"#,
            $crate::api::python::reconstruction::batch_doc!("the value", "FiniteFieldPolynomial.reconstruct(black_box, [x, y], p, batch=True)"),
            r#"
Parameters
----------
black_box: Callable[[int, list[int]], int | None] | Callable[[int, list[list[int]]], Sequence[int | None]] | Callable[[int, list[list[int]], int], Sequence[int | None]]
    Evaluates the function modulo a prime at a point, or with `batch=True`
    at each point of a list, see above.
variables: Sequence[Expression]
    The variables of the function, as for `Expression.to_polynomial(vars=...)`.
    Their order affects the cost, not the result.
prime: int
    The odd prime of the finite field. The degree bound cannot exceed about
    `prime / 8`.
method: str
    The method of each prime image (default: "automatic"). "automatic"
    alternates "polynomial_bma", whose probes grow with the number of
    terms, with "balanced_zippel" where the field allows it, and rejects a
    function that is not a polynomial.
    The others: "balanced_zippel" for sparse functions with high degrees in
    single variables; "balanced_zippel_separated" when the denominator is a
    polynomial in the last variable times one in the others; "cuyt_lee" and
    "cuyt_lee_pruned" for a low total degree; "hu_monagan" for sparse rational
    functions with high degrees in all but the last variable; and
    "polynomial_bma" for sparse polynomials.
    "hu_monagan" and "polynomial_bma" need a prime whose `p - 1` is
    smooth; with another prime they raise ValueError.
seed: int | None
    The seed of the random sample points, between 0 and 2^64 - 1 (default:
    a fixed constant).
verification_points: int
    The number of fresh random points at which a candidate must agree with
    the black box (default: 3), between 1 and 65536. More points make a
    wrong result less likely, at the cost of more probes.
initial_degree_bound: int | None
    The starting degree bound of the adaptive degree search (default: 128).
    It is doubled after four failed attempts, and at once when a univariate
    slice exceeds it. A bound close to the actual degree saves work.
max_degree: int | None
    A hard cap on the degree bound (default: none, only the limits of the
    field and of the 16-bit exponents).
bma_degree_bounds: Sequence[int] | None
    The degree of each variable in the Kronecker box of "polynomial_bma" and
    "hu_monagan", one entry per variable (default: none, the adaptive degree
    bound). Ignored by the other methods.
max_probes: int | None
    The largest number of black-box calls (default: no
    limit).
max_attempts: int | None
    The largest number of attempts (default: no limit).
max_time: float | None
    A time limit in seconds for the whole call (default: none). It is
    checked between black-box calls and between the steps of the
    reconstruction, so a long step can overrun it.
degree_race: bool
    On each univariate slice, try unequal numerator and denominator
    degrees alongside standard interpolation using the same samples
    (default: True). The first method to pass its checks wins. This
    extra arithmetic can save probes when the degrees differ greatly.
degree_race_limit: int | None
    Cap the smaller of the two degrees tried by the race (default:
    None, no extra cap). For example, 5 allows degrees (100, 5) and
    (5, 100). Zero tries only polynomials and their reciprocals.
    Standard interpolation still runs up to `max_degree`. Ignored
    when `degree_race=False`. A smaller cap can save time when probes
    are cheap or the two degrees are nearly equal.
"#,
            $crate::api::python::reconstruction::keywords_doc!(single),
            r#"return_stats: bool
    Also return the statistics of the call (default: False).

Returns
-------
FiniteFieldPolynomial | tuple[FiniteFieldPolynomial, dict[str, int | list[int] | list[str]]]
    The polynomial.
"#,
            $crate::api::python::reconstruction::stats_doc!(),
            r#"
Raises
------
ValueError
    If the settings, the variables or the prime are invalid, or the method
    is unknown or does not support the field.
    Also if `n_cores` is above 1 without `batch=True`, or a batch black box
    returns a list of the wrong length (see above).
ReconstructionError
    If the reconstruction fails: no candidate verifies up to the largest
    degree bound, the black box gives no values, the function is not a polynomial,
    the black box raises UnusablePrime, or a limit of the settings is reached.
    Its `kind` says why, and its `stats` holds the work of the call (see
    ReconstructionError).
TypeError
    If the black box is not callable or returns something else than an int
    or None (with `batch=True`, a list of them).
Exception
    Any exception raised by the black box, `progress` or `interrupt_check`, unchanged.

Examples
--------
>>> from symbolica import E, S, FiniteFieldPolynomial
>>> x, y = S('x', 'y')
>>> p = 2305843009213693951  # 2^61 - 1
>>> def black_box(prime, point):
...     x, y = point
...     return x**3 * y + 5 * x - 2
>>> f = FiniteFieldPolynomial.reconstruct(black_box, [x, y], p)
>>> f == E('x^3*y+5*x-2').to_polynomial(modulus=p, vars=[x, y])
True"#
        )
    };
}
pub(crate) use finite_field_polynomial_reconstruct_doc;

macro_rules! rational_polynomial_reconstruct_multiple_doc {
    () => {
        concat!(
            r#"Reconstruct several rational functions with rational coefficients from their
values modulo primes, given by one black box that evaluates them all.

`black_box(prime, point)` returns a list with the value of each function
modulo `prime` at `point`, each an int or None as for `reconstruct`, or None
where no function has a value. The first list sets the number of functions,
and every later list must have the same length. Where the black box cannot
evaluate the functions modulo `prime` at all, it raises `UnusablePrime`, and
the reconstruction moves on to another prime.

"#,
            $crate::api::python::reconstruction::multiple_doc!(),
            r#"Over the rationals, the functions also share the primes: the black box is
called for one prime at a time, and never again for a prime once the next one
has started.

"#,
            $crate::api::python::reconstruction::calls_doc!(),
            r#"
With the same settings and black box, the black box is called at the same
points and gives the same results, for a given Symbolica version. Each result
is probabilistic, as for `reconstruct`.

"#,
            $crate::api::python::reconstruction::batch_doc!(
                "the list of values",
                "RationalPolynomial.reconstruct_multiple(black_box, [x, y], batch=True, n_cores=8)"
            ),
            r#"
Parameters
----------
black_box: Callable[[int, list[int]], Sequence[int | None] | None] | Callable[[int, list[list[int]]], Sequence[Sequence[int | None] | None]] | Callable[[int, list[list[int]], int], Sequence[Sequence[int | None] | None]]
    Evaluates every function modulo a prime at a point, or with
    `batch=True` at each point of a list, see above.
variables: Sequence[Expression]
    The variables of the functions, as for `Expression.to_polynomial(vars=...)`.
method, seed, verification_points, initial_degree_bound, max_degree, bma_degree_bounds, degree_race, degree_race_limit
    As for `reconstruct`; they apply to every function.
max_probes: int | None
    The largest number of points that each function uses, over all primes
    (default: no limit). A point counts for every function that uses it.
max_attempts: int | None
    The largest number of attempts of each function per prime image
    (default: no limit).
verification_primes: int
    The number of distinct fresh primes at which the same candidate must
    agree before acceptance (default 1). Must be positive. Each prime counts
    towards `max_primes`.
verify_on_image_primes: bool
    By default (True), check waiting candidates at the next image prime
    needed by another function if it exceeds 2^61. Each check still uses
    a fresh prime for that candidate. Set to False to use only dedicated
    verification primes.
max_bad_primes: int
    Allow this many inconsistent images per output (default 0, disabled).
    Recovery costs extra arithmetic. Only fresh checks confirm a recovery.
    If a verified candidate exceeds the limit, the error kind is
    "bad_prime_limit". Stats list the offending primes in `inconsistent_primes`.
    Use `max_primes` to bound attempts when recovery is impossible.
max_primes: int | None
    The largest number of primes of the whole call, verification primes
    included (default: no limit). At least 2.
max_time: float | None
    A time limit in seconds for the whole call (default: none), as for
    `reconstruct`.
denominator_hints: Sequence[Expression | Polynomial | tuple[Expression | Polynomial, int]] | None
    Known or suspected factors of the denominators of all functions, as for
    `reconstruct` (default: no hints).
output_denominator_hints: dict[int, Sequence[Expression | Polynomial | tuple[Expression | Polynomial, int]]] | None
    Known or suspected factors of the denominators of single functions,
    keyed by the index of the function in the lists of the black box, in
    the form of `denominator_hints` (default: no hints). Each function is
    reconstructed with `denominator_hints` and its own hints. The degree
    bounds, which decide the points, are raised for all functions by the
    hints of the function that raises them most, so that functions with and
    without hints share their points.
shared_denominator_groups: Sequence[Sequence[int]] | None
    Try a common denominator for each group of zero-based output indices,
    for example `[[0, 2, 5], [1, 3]]`. No degrees or factors are required.
    This can save samples for univariate outputs of similar degrees when
    many denominator factors coincide. It runs alongside balanced Zippel
    without denominator hints. The default is no groups. The last group
    containing an index takes precedence. An absent index prevents joint
    interpolation for that group.
"#,
            $crate::api::python::reconstruction::keywords_doc!(multiple),
            r#"return_stats: bool
    Also return the statistics of the call and of each function (default:
    False).

"#,
            $crate::api::python::reconstruction::multiple_returns_doc!("RationalPolynomial"),
            r#"
Raises
------
ValueError
    If the settings, the variables or a denominator hint are invalid, the
    method is unknown or does not support the field, an output hint names a
    function that the black box does not return, or the black box returns
    lists of different lengths.
    Also if `n_cores` is above 1 without `batch=True`, or a batch black box
    returns a list of the wrong length (see above).
ReconstructionError
    If interrupted, if `max_time` is exceeded or if the black box never returns a list of
    values; the error is then that of the first function.
    Its `kind` says why, and its `stats` holds the work of the call (see
    ReconstructionError).
TypeError
    If the black box is not callable or returns something else than a list
    of ints or None, or None (with `batch=True`, a list of them).
Exception
    Any exception raised by the black box, `progress` or `interrupt_check`, unchanged.

Examples
--------
>>> from symbolica import E, S, RationalPolynomial
>>> x, y = S('x', 'y')
>>> def black_box(prime, point):
...     x, y = point
...     den = (x * y - 7) % prime
...     if den == 0:
...         return [x + y, None]  # a pole of the second function only
...     return [x + y, (x * x + pow(3, -1, prime) * y) * pow(den, -1, prime)]
>>> f, g = RationalPolynomial.reconstruct_multiple(black_box, [x, y])
>>> f == E('x+y').to_rational_polynomial([x, y])
True
>>> g == E('(x^2+y/3)/(x*y-7)').to_rational_polynomial([x, y])
True
>>> [f, g], stats = RationalPolynomial.reconstruct_multiple(
...     black_box, [x, y], output_denominator_hints={1: [E('x*y-7')]},
...     return_stats=True)
>>> stats['probes'] < sum(s['probes'] for s in stats['output_stats'])
True

Functions of rational inputs, here the inverse of a matrix whose entries are
rational functions. The entries are reduced modulo each prime once; a pole of
an entry gives no values, and a prime that divides a denominator of their
coefficients is unusable:

>>> from functools import lru_cache
>>> from symbolica import UnusablePrime
>>> entries = [E(e).to_rational_polynomial([x, y]) for e in ['x/(y+1)', '1', 'y', 'x^2/3']]
>>> @lru_cache(maxsize=1)
... def entries_mod(prime):
...     try:
...         return [e.to_finite_field(prime) for e in entries]
...     except ZeroDivisionError:
...         return None
>>> def inverse(prime, point):
...     m = entries_mod(prime)
...     if m is None:
...         raise UnusablePrime
...     try:
...         a, b, c, d = (e.evaluate(point) for e in m)
...     except ZeroDivisionError:
...         return None
...     det = (a * d - b * c) % prime
...     if det == 0:
...         return None
...     inv = pow(det, -1, prime)
...     return [d * inv, -b * inv, -c * inv, a * inv]
>>> m = RationalPolynomial.reconstruct_multiple(inverse, [x, y])
>>> m[1] == E('-1/(x^3/(3*y+3)-y)').to_rational_polynomial([x, y])
True"#
        )
    };
}
pub(crate) use rational_polynomial_reconstruct_multiple_doc;

macro_rules! finite_field_rational_polynomial_reconstruct_multiple_doc {
    () => {
        concat!(
            r#"Reconstruct several rational functions over the finite field of `prime` from
their values, given by one black box that evaluates them all.

`black_box(prime, point)` returns a list with the value of each function
modulo `prime` at `point`, each an int or None as for `reconstruct`, or None
where no function has a value. It is only called with the `prime` of this
call, and each distinct point is requested at most once. The first list sets
the number of functions, and every later list must have the same length. A
black box that cannot evaluate the functions modulo `prime` at all raises
`UnusablePrime`, which over a finite field raises ReconstructionError, since
there is no other prime.

"#,
            $crate::api::python::reconstruction::multiple_doc!(),
            "\n",
            $crate::api::python::reconstruction::calls_doc!(),
            r#"
With the same settings and black box, the black box is called at the same
points and gives the same results, for a given Symbolica version. Each result
is probabilistic, as for `reconstruct`.

"#,
            $crate::api::python::reconstruction::batch_doc!(
                "the list of values",
                "FiniteFieldRationalPolynomial.reconstruct_multiple(black_box, [x, y], p, batch=True, n_cores=8)"
            ),
            r#"
Parameters
----------
black_box: Callable[[int, list[int]], Sequence[int | None] | None] | Callable[[int, list[list[int]]], Sequence[Sequence[int | None] | None]] | Callable[[int, list[list[int]], int], Sequence[Sequence[int | None] | None]]
    Evaluates every function modulo a prime at a point, or with
    `batch=True` at each point of a list, see above.
variables: Sequence[Expression]
    The variables of the functions, as for `Expression.to_polynomial(vars=...)`.
prime: int
    The odd prime of the finite field, as for `reconstruct`.
method, seed, verification_points, initial_degree_bound, max_degree, bma_degree_bounds, degree_race, degree_race_limit
    As for `reconstruct`; they apply to every function.
max_probes: int | None
    The largest number of points that each function uses (default: no
    limit). A point counts for every function that uses it.
max_attempts: int | None
    The largest number of attempts of each function (default: no limit).
max_time: float | None
    A time limit in seconds for the whole call (default: none), as for
    `reconstruct`.
denominator_hints: Sequence[Expression | Polynomial | tuple[Expression | Polynomial, int]] | None
    Known or suspected factors of the denominators of all functions, as for
    `reconstruct` (default: no hints).
output_denominator_hints: dict[int, Sequence[Expression | Polynomial | tuple[Expression | Polynomial, int]]] | None
    Known or suspected factors of the denominators of single functions,
    keyed by the index of the function in the lists of the black box, in
    the form of `denominator_hints` (default: no hints). Each function is
    reconstructed with `denominator_hints` and its own hints. The degree
    bounds, which decide the points, are raised for all functions by the
    hints of the function that raises them most, so that functions with and
    without hints share their points.
shared_denominator_groups: Sequence[Sequence[int]] | None
    Try a common denominator for each group of zero-based output indices,
    for example `[[0, 2, 5], [1, 3]]`. No degrees or factors are required.
    This can save samples for univariate outputs of similar degrees when
    many denominator factors coincide. It runs alongside balanced Zippel
    without denominator hints. The default is no groups. The last group
    containing an index takes precedence. An absent index prevents joint
    interpolation for that group.
"#,
            $crate::api::python::reconstruction::keywords_doc!(multiple),
            r#"return_stats: bool
    Also return the statistics of the call and of each function (default:
    False).

"#,
            $crate::api::python::reconstruction::multiple_returns_doc!(
                "FiniteFieldRationalPolynomial"
            ),
            r#"
Raises
------
ValueError
    If the settings, the variables, a denominator hint or the prime are
    invalid, the method is unknown or does not support the field, an output
    hint names a function that the black box does not return, or the black
    box returns lists of different lengths.
    Also if `n_cores` is above 1 without `batch=True`, or a batch black box
    returns a list of the wrong length (see above).
ReconstructionError
    If the black box raises UnusablePrime, `max_time` is exceeded, or the
    black box never returns a list of values; the error is then that of the
    first function.
    Its `kind` says why, and its `stats` holds the work of the call (see
    ReconstructionError).
TypeError
    If the black box is not callable or returns something else than a list
    of ints or None, or None (with `batch=True`, a list of them).
Exception
    Any exception raised by the black box, `progress` or `interrupt_check`, unchanged.

Examples
--------
>>> from symbolica import E, S, FiniteFieldRationalPolynomial
>>> x, y = S('x', 'y')
>>> p = 2305843009213693951  # 2^61 - 1
>>> def black_box(prime, point):
...     x, y = point
...     den = (x + y + 4 * x * y) % prime
...     if den == 0:
...         return [3 * x, None]
...     return [3 * x, (3 * x + 7 * y) * pow(den, -1, prime)]
>>> f, g = FiniteFieldRationalPolynomial.reconstruct_multiple(black_box, [x, y], p)
>>> g == E('(3*x+7*y)/(x+y+4*x*y)').to_rational_polynomial([x, y]).to_finite_field(p)
True"#
        )
    };
}
pub(crate) use finite_field_rational_polynomial_reconstruct_multiple_doc;

macro_rules! polynomial_reconstruct_multiple_doc {
    () => {
        concat!(
            r#"Reconstruct several polynomials with rational coefficients from their values
modulo primes, given by one black box that evaluates them all.

`black_box(prime, point)` returns a list with the value of each polynomial
modulo `prime` at `point`, each an int or None as for `reconstruct`, or None
where no polynomial has a value. The first list sets the number of
polynomials, and every later list must have the same length. Where the black
box cannot evaluate the polynomials modulo `prime` at all, it raises
`UnusablePrime`, and the reconstruction moves on to another prime.

"#,
            $crate::api::python::reconstruction::multiple_doc!(),
            r#"A function that is not a polynomial fails this way. Over the rationals, the
functions also share the primes: the black box is called for one prime at a
time, and never again for a prime once the next one has started.

"#,
            $crate::api::python::reconstruction::calls_doc!(),
            r#"
With the same settings and black box, the black box is called at the same
points and gives the same results, for a given Symbolica version. Each result
is probabilistic, as for `reconstruct`.

"#,
            $crate::api::python::reconstruction::batch_doc!(
                "the list of values",
                "Polynomial.reconstruct_multiple(black_box, [x, y], batch=True, n_cores=8)"
            ),
            r#"
Parameters
----------
black_box: Callable[[int, list[int]], Sequence[int | None] | None] | Callable[[int, list[list[int]]], Sequence[Sequence[int | None] | None]] | Callable[[int, list[list[int]], int], Sequence[Sequence[int | None] | None]]
    Evaluates every polynomial modulo a prime at a point, or with
    `batch=True` at each point of a list, see above.
variables: Sequence[Expression]
    The variables of the polynomials, as for `Expression.to_polynomial(vars=...)`.
method, seed, verification_points, initial_degree_bound, max_degree, bma_degree_bounds, degree_race, degree_race_limit
    As for `reconstruct`; they apply to every polynomial.
max_probes: int | None
    The largest number of points that each polynomial uses, over all primes
    (default: no limit). A point counts for every polynomial that uses it.
max_attempts: int | None
    The largest number of attempts of each polynomial per prime image
    (default: no limit).
verification_primes: int
    The number of distinct fresh primes at which the same candidate must
    agree before acceptance (default 1). Must be positive. Each prime counts
    towards `max_primes`.
verify_on_image_primes: bool
    By default (True), check waiting candidates at the next image prime
    needed by another function if it exceeds 2^61. Each check still uses
    a fresh prime for that candidate. Set to False to use only dedicated
    verification primes.
max_bad_primes: int
    Allow this many inconsistent images per output (default 0, disabled).
    Recovery costs extra arithmetic. Only fresh checks confirm a recovery.
    If a verified candidate exceeds the limit, the error kind is
    "bad_prime_limit". Stats list the offending primes in `inconsistent_primes`.
    Use `max_primes` to bound attempts when recovery is impossible.
max_primes: int | None
    The largest number of primes of the whole call, verification primes
    included (default: no limit). At least 2.
max_time: float | None
    A time limit in seconds for the whole call (default: none), as for
    `reconstruct`.
"#,
            $crate::api::python::reconstruction::keywords_doc!(multiple),
            r#"return_stats: bool
    Also return the statistics of the call and of each polynomial (default:
    False).

"#,
            $crate::api::python::reconstruction::multiple_returns_doc!("Polynomial"),
            r#"
Raises
------
ValueError
    If the settings or the variables are invalid, the method is unknown or
    does not support the field, or the black box returns lists of different
    lengths.
    Also if `n_cores` is above 1 without `batch=True`, or a batch black box
    returns a list of the wrong length (see above).
ReconstructionError
    If interrupted, if `max_time` is exceeded or if the black box never returns a list of
    values; the error is then that of the first polynomial.
    Its `kind` says why, and its `stats` holds the work of the call (see
    ReconstructionError).
TypeError
    If the black box is not callable or returns something else than a list
    of ints or None, or None (with `batch=True`, a list of them).
Exception
    Any exception raised by the black box, `progress` or `interrupt_check`, unchanged.

Examples
--------
>>> from symbolica import E, S, Polynomial
>>> x, y = S('x', 'y')
>>> def black_box(prime, point):
...     x, y = point
...     return [x * y + 1, pow(x, 20, prime) * pow(7, -1, prime) + y]
>>> f, g = Polynomial.reconstruct_multiple(black_box, [x, y])
>>> g == E('x^20/7+y').to_polynomial(vars=[x, y])
True"#
        )
    };
}
pub(crate) use polynomial_reconstruct_multiple_doc;

macro_rules! finite_field_polynomial_reconstruct_multiple_doc {
    () => {
        concat!(
            r#"Reconstruct several polynomials over the finite field of `prime` from their
values, given by one black box that evaluates them all.

`black_box(prime, point)` returns a list with the value of each polynomial
modulo `prime` at `point`, each an int or None as for `reconstruct`, or None
where no polynomial has a value. It is only called with the `prime` of this
call, and each distinct point is requested at most once. The first list sets
the number of polynomials, and every later list must have the same length. A
black box that cannot evaluate the polynomials modulo `prime` at all raises
`UnusablePrime`, which over a finite field raises ReconstructionError, since
there is no other prime.

"#,
            $crate::api::python::reconstruction::multiple_doc!(),
            r#"A function that is not a polynomial fails this way.

"#,
            $crate::api::python::reconstruction::calls_doc!(),
            r#"
With the same settings and black box, the black box is called at the same
points and gives the same results, for a given Symbolica version. Each result
is probabilistic, as for `reconstruct`.

"#,
            $crate::api::python::reconstruction::batch_doc!(
                "the list of values",
                "FiniteFieldPolynomial.reconstruct_multiple(black_box, [x, y], p, batch=True, n_cores=8)"
            ),
            r#"
Parameters
----------
black_box: Callable[[int, list[int]], Sequence[int | None] | None] | Callable[[int, list[list[int]]], Sequence[Sequence[int | None] | None]] | Callable[[int, list[list[int]], int], Sequence[Sequence[int | None] | None]]
    Evaluates every polynomial modulo a prime at a point, or with
    `batch=True` at each point of a list, see above.
variables: Sequence[Expression]
    The variables of the polynomials, as for `Expression.to_polynomial(vars=...)`.
prime: int
    The odd prime of the finite field, as for `reconstruct`.
method, seed, verification_points, initial_degree_bound, max_degree, bma_degree_bounds, degree_race, degree_race_limit
    As for `reconstruct`; they apply to every polynomial.
max_probes: int | None
    The largest number of points that each polynomial uses (default: no
    limit). A point counts for every polynomial that uses it.
max_attempts: int | None
    The largest number of attempts of each polynomial (default: no limit).
max_time: float | None
    A time limit in seconds for the whole call (default: none), as for
    `reconstruct`.
"#,
            $crate::api::python::reconstruction::keywords_doc!(multiple),
            r#"return_stats: bool
    Also return the statistics of the call and of each polynomial (default:
    False).

"#,
            $crate::api::python::reconstruction::multiple_returns_doc!(
                "FiniteFieldPolynomial"
            ),
            r#"
Raises
------
ValueError
    If the settings, the variables or the prime are invalid, the method is
    unknown or does not support the field, or the black box returns lists of
    different lengths.
    Also if `n_cores` is above 1 without `batch=True`, or a batch black box
    returns a list of the wrong length (see above).
ReconstructionError
    If the black box raises UnusablePrime, `max_time` is exceeded, or the
    black box never returns a list of values; the error is then that of the
    first polynomial.
    Its `kind` says why, and its `stats` holds the work of the call (see
    ReconstructionError).
TypeError
    If the black box is not callable or returns something else than a list
    of ints or None, or None (with `batch=True`, a list of them).
Exception
    Any exception raised by the black box, `progress` or `interrupt_check`, unchanged.

Examples
--------
>>> from symbolica import E, S, FiniteFieldPolynomial
>>> x, y = S('x', 'y')
>>> p = 2305843009213693951  # 2^61 - 1
>>> def black_box(prime, point):
...     x, y = point
...     return [x**3 * y + 5 * x - 2, x - y]
>>> f, g = FiniteFieldPolynomial.reconstruct_multiple(black_box, [x, y], p)
>>> f == E('x^3*y+5*x-2').to_polynomial(modulus=p, vars=[x, y])
True"#
        )
    };
}
pub(crate) use finite_field_polynomial_reconstruct_multiple_doc;

// The paragraphs of the docstrings of `Expression.reconstruct_number` and
// `Expression.reconstruct_numbers` on the primes and the calls of the black
// box, with `$what` what the black box computes and `$call` the call of the
// recipe.
macro_rules! number_calls_doc {
    ($what:literal, $call:literal) => {
        concat!(
            r#"The black box is called once per prime, at the consecutive primes above 2^61,
and the reconstruction reads the values in increasing order of the primes.
Each value checks the current candidate. Acceptance requires agreement at
`verification_primes` distinct primes. A mismatch joins the earlier values
in the Chinese remainder calculation to give a new candidate. By default
a small number costs two calls, with about one more per 61 bits
of `|numerator| * denominator`. The values at all primes must be the
reductions of the same rationals: otherwise no candidate ever agrees, so set
`max_primes` or `max_time` for a call that must end.

The primes are the same in every call, so the same black box gives the same
calls and the same result. A wrong result needs a spurious candidate, and then
a prime of the check that divides the numerator of its difference with the
number, which is very unlikely; another call would repeat it, so check a
result independently, where needed, against the black box at a prime below
2^61.

With `n_cores=1`, the black box is called on this thread, one call at a time,
in increasing order of the primes, and never at an earlier prime again, so it
can prepare its data for one prime at a time. An exception other than
`UnusablePrime` raised by the black box stops the reconstruction and is
re-raised unchanged, and the black box is not called again; a return value of
another type raises TypeError in the same way. Ctrl-C interrupts the
reconstruction between two calls.

With `n_cores` above 1, the black box is called at up to `n_cores` primes at
once, each call on a worker thread of the reconstruction, so it must be thread
safe, and the calls can start and finish in any order. The calls overlap where
the black box releases the GIL: while it waits for a process pool, while it
runs Symbolica code that releases the GIL, or on a free-threaded build of
Python. With a process pool, the function of the workers must be at the top
level of a module, so that it can be pickled:

    from concurrent.futures import ProcessPoolExecutor

    def f(prime):
        ...  # "#,
            $what,
            r#" modulo prime, as without n_cores

    if __name__ == "__main__":
        with ProcessPoolExecutor(8) as pool:
            r = "#,
            $call,
            r#"

`lookahead` decides at which primes the black box is called before the
reconstruction reads them (see below). The primes at which it is called follow
from `n_cores`, `lookahead` and the values read, and not from the timing of
the threads, and neither `n_cores` nor `lookahead` changes the result or the
error. An exception raised by the black box, or a return value of another
type, is an error of its prime, as on one core: the reconstruction raises it
unchanged when it reads that prime, once the calls that it has started have
returned, and ignores it at a prime that it does not read. So the black box
can still be called at up to `n_cores - 1` primes after the prime of an
exception. Ctrl-C interrupts the reconstruction once the call that it waits
for has returned. Worker processes that run only Python code or other programs
need no license; workers that call Symbolica themselves need one, since
without a license Symbolica runs on one thread per user, across all processes,
and `n_cores` is then capped at 1.
"#
        )
    };
}
pub(crate) use number_calls_doc;

// The keywords of `Expression.reconstruct_number` and
// `Expression.reconstruct_numbers` that both share.
macro_rules! number_keywords_doc {
    () => {
        r#"verification_primes: int
    The number of distinct fresh primes at which the same candidate must
    agree before acceptance (default 1). Must be positive. Each prime counts
    towards `max_primes`.
max_bad_primes: int
    Allow this many inconsistent images per output (default 0, disabled).
    Recovery costs extra arithmetic. Only fresh checks confirm a recovery.
    If a verified candidate exceeds the limit, the error kind is
    "bad_prime_limit". Stats list the offending primes in `inconsistent_primes`.
    Use `max_primes` to bound attempts when recovery is impossible.
max_primes: int | None
    The largest number of primes, and so of calls of the black box, also with
    `n_cores` above 1 (default: no limit). At least 2: one value and one
    check.
max_time: float | None
    A time limit in seconds for the whole call (default: none). It is checked
    between the calls of the black box, so a long call can overrun it.
n_cores: int
    The largest number of primes at which the black box is called at once
    (default: 1), capped by the threads that the license allows. See above.
    Each of these calls runs on a thread of its own, and unless `lookahead`
    is "none", `max_primes` is smaller or `replay` answers the primes, the
    black box is called at least `n_cores` times, so keep it to the calls
    that can usefully run at once.
lookahead: str
    At which primes the black box is called before the reconstruction reads
    them, with `n_cores` above 1 (default: "certain"). For a call that reads
    `J` primes: "certain" calls it at windows of `n_cores` primes, the next
    window once the reconstruction reads its first prime, which makes
    `n_cores * ceil(J / n_cores)` calls; "speculative", before the
    reconstruction reads a prime, also at the `n_cores - 1` primes after it,
    so that a slow call holds back no other, which makes `J + n_cores - 1`
    calls; "none" only at the prime that the reconstruction reads, one call
    at a time, `J` calls.
"#
    };
}
pub(crate) use number_keywords_doc;

// The `replay` keyword of `Expression.reconstruct_number` (`value`) and
// `Expression.reconstruct_numbers` (`values`).
macro_rules! number_replay_doc {
    (value) => {
        r#"interrupt_check: Callable[[], bool] | None
    Optional cancellation check, called between steps and before black-box
    calls, including on worker threads. A truthy result interrupts the whole
    call with error kind "interrupted". For example, pass `event.is_set`.
    Use `progress` to stop at phase boundaries and keep finished results.
replay: Iterable[tuple[int, int | None] | tuple[int, list[int] | None, int | None]] | None
    Answers of the black box recorded during earlier calls, to resume a call
    that was interrupted or crashed without calling the black box again at
    their primes (default: None). Each entry is a `(prime, value)` tuple or
    list, with the value that the black box returned at `prime`, or
    `(prime, None, None)` for a prime at which it raised `UnusablePrime`, as
    in the `replay` of `RationalPolynomial.reconstruct`. So `(prime, None)`
    is a prime at which the black box returned None. The form of that
    `replay`, `(prime, [], value)` with the empty point of a number, is
    accepted as well. The primes are the same in every call, so the
    black box is called only at the primes without an entry. The entries must
    be answers of the same black box, which is not checked; entries of other
    primes are not used, and do not change the result. With
    `return_stats=True`, `replayed_probes` counts the primes answered from
    `replay`, included in `probes`, and `unused_replay_samples` the entries
    that were not used. The values are reduced modulo the prime, as those
    that the black box returns are, so the raw return values can be
    recorded. Points that are not empty, and two entries at the same prime
    with different values, raise ValueError. To record, wrap the black box,
    with `record` as in `RationalPolynomial.reconstruct`:

        def recorded(prime):
            try:
                value = black_box(prime)
            except UnusablePrime:
                record([prime, None, None])
                raise
            record([prime, value])
            return value

    and repeat the call with `recorded` as the black box and with
    `replay=samples`.
"#
    };
    (values) => {
        r#"interrupt_check: Callable[[], bool] | None
    Optional cancellation check, called between steps and before black-box
    calls, including on worker threads. A truthy result interrupts the whole
    call with error kind "interrupted". For example, pass `event.is_set`.
    Use `progress` to stop at phase boundaries and keep finished results.
replay: Iterable[tuple[int, list[int | None] | None] | tuple[int, list[int] | None, list[int | None] | None]] | None
    Answers of the black box recorded during earlier calls, to resume a call
    that was interrupted or crashed without calling the black box again at
    their primes (default: None). Each entry is a `(prime, values)` tuple or
    list, with the list or None that the black box returned at `prime`, or
    `(prime, None, None)` for a prime at which it raised `UnusablePrime`, as
    in the `replay` of `RationalPolynomial.reconstruct_multiple`. So
    `(prime, None)` is a prime at which the black box returned None. The
    form of that `replay`, `(prime, [], values)` with the empty point of a
    number, is accepted as well. The primes are the same in every call,
    so the black box is called only at the primes without an entry. The
    entries must be answers of the same black box, which is not checked;
    entries of other primes are not used, and do not change the results.
    With `return_stats=True`, `replayed_probes` counts the primes answered
    from `replay`, included in `probes`, and `unused_replay_samples` the
    entries that were not used. The values are reduced modulo the prime, as
    those that the black box returns are, so the raw return values can be
    recorded. Points that are not empty, two entries at the same prime with
    different values, and lists of values of different lengths or of none
    raise ValueError. To record, wrap the black box, with `record` as in
    `RationalPolynomial.reconstruct`:

        def recorded(prime):
            try:
                values = black_box(prime)
            except UnusablePrime:
                record([prime, None, None])
                raise
            record([prime, values])
            return values

    and repeat the call with `recorded` as the black box and with
    `replay=samples`.
"#
    };
}
pub(crate) use number_replay_doc;

macro_rules! number_reconstruct_doc {
    () => {
        concat!(
            r#"Reconstruct a rational number from its values modulo primes, given by a black
box.

Use it for a number that is expensive to compute over the rationals but cheap
modulo a prime, such as a determinant, a component of the solution of a linear
system, or the value of a function at a rational point. The cost is counted in
calls of the black box, one per prime.

`black_box(prime)` returns the number modulo `prime`: an int (any int: it is
reduced modulo `prime`, negative values are allowed), or None where the number
has no value modulo `prime`, for example where its computation would divide by
a multiple of `prime`. Where it cannot compute the number modulo `prime` at
all, it raises `UnusablePrime`. Either way the reconstruction moves on to the
next prime.

"#,
            $crate::api::python::reconstruction::number_calls_doc!(
                "the number",
                "Expression.reconstruct_number(lambda p: pool.submit(f, p).result(), n_cores=8)"
            ),
            r#"
Parameters
----------
black_box: Callable[[int], int | None]
    Computes the number modulo a prime, see above.
"#,
            $crate::api::python::reconstruction::number_keywords_doc!(),
            r#"progress: Callable[[dict[str, Any]], Any] | None
    Called as `progress(info)` on this thread after each prime that the
    reconstruction reads, and at the end if the reconstruction ended without
    a prime, at `max_primes` (default: None). `info` is a dict with the work
    of the call so far, keyed as with `return_stats`, and with the keys
    `prime` (the prime that was read, or None), `finished` (a list of
    `(index, result)` pairs, here `(0, result)` once the number is known,
    with the ReconstructionError of a failure, not raised), `done` (1 once
    the number is known, else 0) and `outputs` (1). A truthy return value
    stops the reconstruction, which then raises ReconstructionError unless
    the number is known. An exception raised by `progress` stops it as well,
    and is re-raised unchanged. Once `progress` has stopped the
    reconstruction, it is not called again. A `progress` that returns a
    falsy value changes neither the result nor the calls of the black box.
"#,
            $crate::api::python::reconstruction::number_replay_doc!(value),
            r#"return_stats: bool
    Also return the statistics of the call (default: False).

Returns
-------
Expression | tuple[Expression, dict[str, int | list[int] | list[str]]]
    The number, as an Expression.
    With `return_stats=True`, a tuple of the number and a dict with the work
    of the call, keyed as for `RationalPolynomial.reconstruct`: `probes` (the
    calls of the black box), `primes` and `used_primes` (the primes at which
    it was called), `unusable_primes` (those at which it raised
    UnusablePrime), `poles` (the calls that returned None),
    `successful_images` (the values combined into a candidate) and
    `unused_probes` (with `n_cores` above 1, the calls at primes that the
    reconstruction did not read, included in `probes`), `replayed_probes`
    and `unused_replay_samples` (see `replay`). The counters of the
    interpolation of functions are zero.

Raises
------
ValueError
    If a setting is invalid: `max_primes` below 2, `n_cores` below 1, an
    unknown `lookahead` or an invalid entry of `replay`.
ReconstructionError
    If the reconstruction fails: the black box returned None at 4 primes in
    a row or raised UnusablePrime at 8 primes in a row, or `max_primes` is
    reached (all with `kind` "prime_limit"), `max_time` is exceeded
    ("time_limit"), a verified lift exceeds `max_bad_primes` ("bad_prime_limit"),
    `interrupt_check` cancels the call ("interrupted") or `progress` stops it
    ("stopped"). Its `stats` holds
    the work of the call.
TypeError
    If the black box is not callable or returns something else than an int
    or None.
Exception
    Any exception raised by the black box, `progress` or `interrupt_check`, unchanged.

Examples
--------
>>> from symbolica import E, Expression
>>> def black_box(prime):
...     return 22 * pow(7, -1, prime) - pow(3, -1, prime)
>>> r = Expression.reconstruct_number(black_box)
>>> r == E('22/7-1/3')
True
>>> r, stats = Expression.reconstruct_number(black_box, return_stats=True)
>>> stats['probes']  # a value and its check
2"#
        )
    };
}
pub(crate) use number_reconstruct_doc;

macro_rules! number_reconstruct_multiple_doc {
    () => {
        concat!(
            r#"Reconstruct several rational numbers from their values modulo primes, given by
one black box that computes them all.

`black_box(prime)` returns a list with each number modulo `prime`, each an int
or None as for `reconstruct_number`, or None where no number has a value. The
first list sets the count of the numbers, and every later list must have the
same length. Where the black box cannot compute the numbers modulo `prime` at
all, it raises `UnusablePrime`, and the reconstruction moves on to the next
prime.

The numbers share the calls of the black box: it is called once per prime,
until every number is known, so the call costs the calls of its costliest
number. Each number gets the result that `reconstruct_number` would give it
alone, unless a limit of the whole call intervenes, and its work alone in
`output_stats`. A number that fails does not stop the others: its entry of
the result is the ReconstructionError of its failure, which is not raised.

"#,
            $crate::api::python::reconstruction::number_calls_doc!(
                "the list of the numbers",
                "Expression.reconstruct_numbers(lambda p: pool.submit(f, p).result(), n_cores=8)"
            ),
            r#"
Parameters
----------
black_box: Callable[[int], Sequence[int | None] | None]
    Computes every number modulo a prime, see above.
"#,
            $crate::api::python::reconstruction::number_keywords_doc!(),
            r#"progress: Callable[[dict[str, Any]], Any] | None
    Called as `progress(info)` on this thread after each prime that the
    reconstruction reads, and at the end if numbers ended without a prime, at
    `max_primes` (default: None). `info` is a dict with the work of the call
    so far, keyed as with `return_stats` (without `output_stats`), and with
    the keys `prime` (the prime that was read, or None), `finished` (a list
    of `(index, result)` pairs of the numbers that have finished since the
    previous call, with the entry that the returned list will have for
    each), `done` (the count of the numbers that have finished) and
    `outputs` (the count of the numbers, or None before the black box has
    returned a list). So the numbers can be used before the others have
    finished. A truthy return value stops the reconstruction: the numbers
    that have finished keep their results, and the others get a
    ReconstructionError. An exception raised by `progress` stops it as well,
    and is re-raised unchanged. Once `progress` has stopped the
    reconstruction, it is not called again. A `progress` that returns a
    falsy value changes neither the results nor the calls of the black box.
"#,
            $crate::api::python::reconstruction::number_replay_doc!(values),
            r#"return_stats: bool
    Also return the statistics of the call and of each number (default:
    False).

Returns
-------
list[Expression | ReconstructionError] | tuple[list[Expression | ReconstructionError], dict[str, int | list[int] | list[str] | list[dict[str, int | list[int] | list[str]]]]]
    A list with an entry per number, in the order of the lists of the black
    box: the number, as an Expression, or the ReconstructionError of its
    failure.
    With `return_stats=True`, a tuple of the list and a dict with the work of
    the call, keyed as for `reconstruct_number`, and with the key
    `output_stats`: a list with a dict per number, of the same form, with the
    work of that number alone.

Raises
------
ValueError
    If a setting is invalid: `max_primes` below 2, `n_cores` below 1, an
    unknown `lookahead` or an invalid entry of `replay`. Also if the black
    box returns lists of different lengths.
ReconstructionError
    If interrupted, if `max_time` is exceeded or if the black box never
    returns a list of values; the error is then that of the first number.
    Its `stats` holds the work of the call.
TypeError
    If the black box is not callable or returns something else than a list
    of ints or None, or None.
Exception
    Any exception raised by the black box, `progress` or `interrupt_check`, unchanged.

Examples
--------
>>> from symbolica import E, Expression
>>> def black_box(prime):
...     third = pow(3, -1, prime)
...     return [third, -5 * pow(2, -1, prime), 10**40 * third]
>>> a, b, c = Expression.reconstruct_numbers(black_box)
>>> (a, b, c) == (E('1/3'), E('-5/2'), E('10^40/3'))
True
>>> numbers, stats = Expression.reconstruct_numbers(black_box, return_stats=True)
>>> [s['probes'] for s in stats['output_stats']], stats['probes']
([2, 2, 4], 4)"#
        )
    };
}
pub(crate) use number_reconstruct_multiple_doc;

#[cfg(feature = "python_stubgen")]
reconstruct_stub!(
    PythonExpression,
    "reconstruct_number",
    "Expression",
    "tuple[Expression, dict[str, int | list[int] | list[str]]]",
    number_reconstruct_doc!(),
    [
        stub_param!(
            "black_box",
            PositionalOrKeyword,
            "typing.Callable[[int], int | None]"
        ),
        stub_param!("verification_primes", "int" = "1"),
        stub_param!("max_bad_primes", "int" = "0"),
        stub_param!("max_primes", "int | None" = "None"),
        stub_param!("max_time", "float | None" = "None"),
        stub_param!("n_cores", "int" = "1"),
        stub_param!(
            "lookahead",
            "typing.Literal[\"none\", \"certain\", \"speculative\"]" = "\"certain\""
        ),
        stub_param!(
            "progress",
            "typing.Callable[[dict[str, typing.Any]], typing.Any] | None" = "None"
        ),
        stub_param!(
            "interrupt_check",
            "typing.Callable[[], bool] | None" = "None"
        ),
        stub_param!(
            "replay",
            "typing.Iterable[typing.Sequence[typing.Any]] | None" = "None"
        ),
    ]
);

#[cfg(feature = "python_stubgen")]
reconstruct_stub!(
    PythonExpression,
    "reconstruct_numbers",
    "list[Expression | ReconstructionError]",
    "tuple[list[Expression | ReconstructionError], dict[str, int | list[int] | list[str] | list[dict[str, int | list[int] | list[str]]]]]",
    number_reconstruct_multiple_doc!(),
    [
        stub_param!(
            "black_box",
            PositionalOrKeyword,
            "typing.Callable[[int], typing.Sequence[int | None] | None]"
        ),
        stub_param!("verification_primes", "int" = "1"),
        stub_param!("max_bad_primes", "int" = "0"),
        stub_param!("max_primes", "int | None" = "None"),
        stub_param!("max_time", "float | None" = "None"),
        stub_param!("n_cores", "int" = "1"),
        stub_param!(
            "lookahead",
            "typing.Literal[\"none\", \"certain\", \"speculative\"]" = "\"certain\""
        ),
        stub_param!(
            "progress",
            "typing.Callable[[dict[str, typing.Any]], typing.Any] | None" = "None"
        ),
        stub_param!(
            "interrupt_check",
            "typing.Callable[[], bool] | None" = "None"
        ),
        stub_param!(
            "replay",
            "typing.Iterable[typing.Sequence[typing.Any]] | None" = "None"
        ),
    ]
);

#[cfg(feature = "python_stubgen")]
reconstruct_stubs!(
    PythonRationalPolynomial,
    "RationalPolynomial",
    rational_polynomial_reconstruct_doc!(),
    rational_polynomial_reconstruct_multiple_doc!(),
    [],
    [
        stub_param!(
            "method",
            "typing.Literal[\"automatic\", \"cuyt_lee\", \"cuyt_lee_pruned\", \"balanced_zippel\", \"balanced_zippel_separated\", \"hu_monagan\", \"polynomial_bma\"]" =
                "\"automatic\""
        ),
        stub_param!("seed", "int | None" = "None"),
        stub_param!("verification_points", "int" = "3"),
        stub_param!("initial_degree_bound", "int | None" = "None"),
        stub_param!("max_degree", "int | None" = "None"),
        stub_param!("bma_degree_bounds", "typing.Sequence[int] | None" = "None"),
        stub_param!("max_probes", "int | None" = "None"),
        stub_param!("max_attempts", "int | None" = "None"),
        stub_param!("verification_primes", "int" = "1"),
        stub_param!("max_bad_primes", "int" = "0"),
        stub_param!("max_primes", "int | None" = "None"),
        stub_param!("max_time", "float | None" = "None"),
        stub_param!("degree_race", "bool" = "True"),
        stub_param!("degree_race_limit", "int | None" = "None"),
        stub_param!(
            "denominator_hints",
            "typing.Sequence[Expression | Polynomial | tuple[Expression | Polynomial, int]] | None" =
                "None"
        ),
    ],
    [
        stub_param!(
            "shared_denominator_groups",
            "typing.Sequence[typing.Sequence[int]] | None" = "None"
        ),
        stub_param!(
            "output_denominator_hints",
            "dict[int, typing.Sequence[Expression | Polynomial | tuple[Expression | Polynomial, int]]] | None" =
                "None"
        ),
        stub_param!("verify_on_image_primes", "bool" = "True"),
    ],
);

#[cfg(feature = "python_stubgen")]
reconstruct_stubs!(
    PythonFiniteFieldRationalPolynomial,
    "FiniteFieldRationalPolynomial",
    finite_field_rational_polynomial_reconstruct_doc!(),
    finite_field_rational_polynomial_reconstruct_multiple_doc!(),
    [stub_param!("prime", PositionalOrKeyword, "int"),],
    [
        stub_param!(
            "method",
            "typing.Literal[\"automatic\", \"cuyt_lee\", \"cuyt_lee_pruned\", \"balanced_zippel\", \"balanced_zippel_separated\", \"hu_monagan\", \"polynomial_bma\"]" =
                "\"automatic\""
        ),
        stub_param!("seed", "int | None" = "None"),
        stub_param!("verification_points", "int" = "3"),
        stub_param!("initial_degree_bound", "int | None" = "None"),
        stub_param!("max_degree", "int | None" = "None"),
        stub_param!("bma_degree_bounds", "typing.Sequence[int] | None" = "None"),
        stub_param!("max_probes", "int | None" = "None"),
        stub_param!("max_attempts", "int | None" = "None"),
        stub_param!("max_time", "float | None" = "None"),
        stub_param!("degree_race", "bool" = "True"),
        stub_param!("degree_race_limit", "int | None" = "None"),
        stub_param!(
            "denominator_hints",
            "typing.Sequence[Expression | Polynomial | tuple[Expression | Polynomial, int]] | None" =
                "None"
        ),
    ],
    [
        stub_param!(
            "shared_denominator_groups",
            "typing.Sequence[typing.Sequence[int]] | None" = "None"
        ),
        stub_param!(
            "output_denominator_hints",
            "dict[int, typing.Sequence[Expression | Polynomial | tuple[Expression | Polynomial, int]]] | None" =
                "None"
        ),
    ],
);

#[cfg(feature = "python_stubgen")]
reconstruct_stubs!(
    PythonPolynomial,
    "Polynomial",
    polynomial_reconstruct_doc!(),
    polynomial_reconstruct_multiple_doc!(),
    [],
    [
        stub_param!(
            "method",
            "typing.Literal[\"automatic\", \"cuyt_lee\", \"cuyt_lee_pruned\", \"balanced_zippel\", \"balanced_zippel_separated\", \"hu_monagan\", \"polynomial_bma\"]" =
                "\"automatic\""
        ),
        stub_param!("seed", "int | None" = "None"),
        stub_param!("verification_points", "int" = "3"),
        stub_param!("initial_degree_bound", "int | None" = "None"),
        stub_param!("max_degree", "int | None" = "None"),
        stub_param!("bma_degree_bounds", "typing.Sequence[int] | None" = "None"),
        stub_param!("max_probes", "int | None" = "None"),
        stub_param!("max_attempts", "int | None" = "None"),
        stub_param!("verification_primes", "int" = "1"),
        stub_param!("max_bad_primes", "int" = "0"),
        stub_param!("max_primes", "int | None" = "None"),
        stub_param!("max_time", "float | None" = "None"),
        stub_param!("degree_race", "bool" = "True"),
        stub_param!("degree_race_limit", "int | None" = "None"),
    ],
    [stub_param!("verify_on_image_primes", "bool" = "True"),],
);

#[cfg(feature = "python_stubgen")]
reconstruct_stubs!(
    PythonFiniteFieldPolynomial,
    "FiniteFieldPolynomial",
    finite_field_polynomial_reconstruct_doc!(),
    finite_field_polynomial_reconstruct_multiple_doc!(),
    [stub_param!("prime", PositionalOrKeyword, "int"),],
    [
        stub_param!(
            "method",
            "typing.Literal[\"automatic\", \"cuyt_lee\", \"cuyt_lee_pruned\", \"balanced_zippel\", \"balanced_zippel_separated\", \"hu_monagan\", \"polynomial_bma\"]" =
                "\"automatic\""
        ),
        stub_param!("seed", "int | None" = "None"),
        stub_param!("verification_points", "int" = "3"),
        stub_param!("initial_degree_bound", "int | None" = "None"),
        stub_param!("max_degree", "int | None" = "None"),
        stub_param!("bma_degree_bounds", "typing.Sequence[int] | None" = "None"),
        stub_param!("max_probes", "int | None" = "None"),
        stub_param!("max_attempts", "int | None" = "None"),
        stub_param!("max_time", "float | None" = "None"),
        stub_param!("degree_race", "bool" = "True"),
        stub_param!("degree_race_limit", "int | None" = "None"),
    ],
    [],
);
