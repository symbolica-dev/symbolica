//! Shared code of the `reconstruct` class methods of the polynomial classes:
//! the black-box wrapper, the settings, the statistics and the errors. The
//! reconstruction itself is [`crate::poly::reconstruction`].

use std::time::Duration;

use super::*;
use crate::{
    domains::{EuclideanDomain, finite_field::FiniteFieldElement},
    poly::reconstruction::{
        ReconstructionError, ReconstructionMethod, ReconstructionOutput, ReconstructionStats,
        Reconstructor,
    },
    utils::resources::ResourceLimits,
};

/// Python exceptions raised by the reconstruction.
pub mod errors {
    use pyo3::create_exception;
    create_exception!(
        symbolica,
        ReconstructionError,
        pyo3::exceptions::PyRuntimeError,
        "A rational-function or polynomial reconstruction failed or reached a limit."
    );
}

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

fn parse_method(name: &str) -> PyResult<ReconstructionMethod> {
    METHODS
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, method)| *method)
        .ok_or_else(|| {
            let names: Vec<_> = METHODS.iter().map(|(n, _)| format!("\"{n}\"")).collect();
            exceptions::PyValueError::new_err(format!(
                "unknown reconstruction method \"{name}\"; use one of {}",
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

fn bounded<T: TryFrom<i64>>(name: &str, value: i64, max: u64) -> PyResult<T> {
    T::try_from(value).map_err(|_| {
        exceptions::PyValueError::new_err(format!(
            "{name} must be an integer between 0 and {max}, not {value}"
        ))
    })
}

/// The keyword arguments of the `reconstruct` class methods. `None` keeps the
/// default of [`Reconstructor`].
pub struct Settings {
    pub method: String,
    pub seed: Option<u64>,
    pub verification_points: i64,
    pub initial_degree_bound: Option<i64>,
    pub max_degree: Option<i64>,
    pub bma_degree_bounds: Option<Vec<i64>>,
    pub max_probes: Option<i64>,
    pub max_attempts: Option<i64>,
    pub max_primes: Option<i64>,
    pub max_time: Option<f64>,
    pub degree_race: bool,
    pub denominator_hints: Option<Vec<DenominatorHint>>,
}

impl Settings {
    /// A reconstructor of a `T` in `variables` over `ring` with these settings.
    fn reconstructor<T: ReconstructionOutput>(
        self,
        ring: &T::Ring,
        variables: Arc<Vec<PolyVariable>>,
    ) -> PyResult<Reconstructor<T>> {
        let u16_max = u64::from(u16::MAX);
        let usize_max = usize::MAX as u64;
        let mut r = Reconstructor::new(ring, variables)
            .method(parse_method(&self.method)?)
            .verification_points(bounded(
                "verification_points",
                self.verification_points,
                usize_max,
            )?)
            .degree_race(self.degree_race);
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
            let elapsed = Duration::try_from_secs_f64(seconds).map_err(|_| {
                exceptions::PyValueError::new_err(format!(
                    "max_time must be a non-negative number of seconds, not {seconds}"
                ))
            })?;
            r = r.resource_limits(ResourceLimits {
                max_elapsed: Some(elapsed),
                ..Default::default()
            });
        }
        for hint in self.denominator_hints.unwrap_or_default() {
            let (factor, power) = match hint {
                DenominatorHint::WithPower(factor, power) => (factor, power),
                DenominatorHint::Factor(factor) => (factor, 1),
            };
            let power = bounded("the power of a denominator hint", power, usize_max)?;
            r = r.denominator_hint(factor.to_integer_polynomial()?, power);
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

/// Call the black box at `point` modulo the prime of `field`.
fn evaluate(
    py: Python<'_>,
    black_box: &Bound<'_, PyAny>,
    field: &Zp64,
    point: &[FiniteFieldElement<u64>],
) -> PyResult<Option<FiniteFieldElement<u64>>> {
    py.check_signals()?;
    let prime = field.get_prime();
    let point: Vec<u64> = point.iter().map(|c| field.from_element(c)).collect();
    let value = black_box.call1((prime, point))?;
    if value.is_none() {
        return Ok(None);
    }
    let value = if value.is_instance_of::<PyInt>() {
        value
    } else if value.hasattr(intern!(py, "__index__"))? {
        value.call_method0(intern!(py, "__index__"))?
    } else {
        return Err(exceptions::PyTypeError::new_err(format!(
            "the black box must return an int or None, not {}",
            value.get_type().name()?
        )));
    };
    let residue: u64 = value.rem(prime)?.extract()?;
    Ok(Some(field.to_element(residue)))
}

fn into_py_error(error: ReconstructionError<PyErr>) -> PyErr {
    match error {
        ReconstructionError::Oracle(error) => error,
        ReconstructionError::InvalidSettings(_) | ReconstructionError::UnsupportedField(_) => {
            exceptions::PyValueError::new_err(error.to_string())
        }
        ReconstructionError::ResourceLimit(ref limit) => {
            errors::ReconstructionError::new_err(format!("{error}: {limit}"))
        }
        _ => errors::ReconstructionError::new_err(error.to_string()),
    }
}

/// Reconstruct `T` from `black_box` and return it with the statistics of the call.
pub fn reconstruct<T: ReconstructionOutput>(
    py: Python<'_>,
    ring: &T::Ring,
    black_box: &Bound<'_, PyAny>,
    variables: Vec<PythonExpression>,
    settings: Settings,
) -> PyResult<(T, ReconstructionStats)> {
    if !black_box.is_callable() {
        return Err(exceptions::PyTypeError::new_err(
            "black_box must be callable as black_box(prime, point)",
        ));
    }
    let variables = variables
        .into_iter()
        .map(|v| {
            v.expr
                .try_into()
                .map_err(|e: String| exceptions::PyValueError::new_err(e))
        })
        .collect::<PyResult<Vec<PolyVariable>>>()?;
    let mut reconstructor = settings.reconstructor::<T>(ring, Arc::new(variables))?;
    let result =
        reconstructor.reconstruct_serial(|field, point| evaluate(py, black_box, field, point));
    let stats = reconstructor.stats().clone();
    result.map(|r| (r, stats)).map_err(into_py_error)
}

/// The statistics as a dict keyed by the fields of [`ReconstructionStats`],
/// except those of batched oracles.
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
        separation_fallbacks,
        linear_solves,
        bma_sequences,
        successful_images,
        support_resets,
        support_reuses,
        support_fallbacks,
        factor_reductions,
        factor_hypotheses,
        // A Python black box is called one point at a time, on this thread:
        // it has no batches and evaluates nothing ahead.
        unused_probes: _,
        batches: _,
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
    for (name, value) in [
        ("probes", probes),
        ("poles", poles),
        ("attempts", attempts),
        ("primes", primes),
        ("unusable_primes", unusable_primes),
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
    ] {
        dict.set_item(name, *value)?;
    }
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
    ($class:ty, $output:literal, $doc:expr, [$($param:expr),* $(,)?]) => {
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
                        name: "reconstruct",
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
                        name: "reconstruct",
                        parameters: &[
                            $($param,)*
                            stub_param!("return_stats", KeywordOnly, "typing.Literal[True]"),
                        ],
                        r#type: MethodType::Class,
                        r#return: || TypeInfo::unqualified(
                            concat!("tuple[", $output, ", dict[str, int | list[str]]]"),
                        ),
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

// The docstrings of the class methods, shared by the bindings and the stubs.
// Generated from one source together with the overloads in symbolica.pyi.

macro_rules! rational_polynomial_reconstruct_doc {
    () => {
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
`f` at every prime; at a prime that divides the denominator of a coefficient of
`f`, return None at every point.

The black box must be deterministic: a point must always give the same value.
It is called sequentially, with the GIL held. Most coordinates are nonzero,
but some methods also evaluate at points with zero coordinates. An exception
raised by the black box stops the reconstruction and is re-raised unchanged,
and the black box is not called again; a return value that is not an int or
None raises TypeError in the same way. Ctrl-C interrupts the reconstruction
between two calls.

With the same settings and black box, the black box is called at the same
points and gives the same result, for a given Symbolica version. The result is
probabilistic: a candidate is accepted only after it agrees with the black box
at `verification_points` fresh random points, modulo a prime that was not used to
build it. With primes of 61 bits or more a wrong result is very unlikely.

Parameters
----------
black_box: Callable[[int, list[int]], int | None]
    Evaluates the function modulo a prime at a point, see above.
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
max_primes: int | None
    The largest number of primes, verification primes included (default:
    no limit). At least 2.
max_time: float | None
    A time budget in seconds for the whole call (default: none). It is
    checked between black-box calls and between the steps of the
    reconstruction, so a long step can overrun it.
degree_race: bool
    Also try rational functions with a much smaller numerator or denominator
    degree on every univariate slice (default: False). This can save probes
    when the two degrees differ a lot.
denominator_hints: Sequence[Expression | Polynomial | tuple[Expression | Polynomial, int]] | None
    Known or suspected factors of the denominator, each a polynomial or a
    `(polynomial, power)` tuple; a bare factor has power 1 (default: no
    hints). The reconstruction interpolates the function times the hints
    and divides them out again, so the result does not change. Hints save
    probes when they remove much of the degree of the denominator. They may
    be partial, composite, scaled by a constant, or wrong: a wrong hint only
    costs probes. Their variables must be among `variables`.
return_stats: bool
    Also return the statistics of the call (default: False).

Returns
-------
RationalPolynomial | tuple[RationalPolynomial, dict[str, int | list[str]]]
    The function in lowest terms, with integer coefficients and a
    denominator with a positive leading coefficient.
    With `return_stats=True`, a tuple of the result and a dict with the
    work of the call, keyed by the fields of the Rust `ReconstructionStats`:
    `probes` (black-box calls, including those that returned None), `poles`,
    `attempts`, `primes`, `selected_methods` (a list of method names) and more
    counters.

Raises
------
ValueError
    If the settings, the variables or a denominator hint are invalid, or the
    method is unknown or does not support the field.
ReconstructionError
    If the reconstruction fails: no candidate verifies up to the largest
    degree bound, the black box gives no values, the primes run out,
    or a limit of the settings is reached.
TypeError
    If the black box is not callable or returns something else than an int
    or None.
Exception
    Any exception raised by the black box, unchanged.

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
    };
}
pub(crate) use rational_polynomial_reconstruct_doc;

macro_rules! finite_field_rational_polynomial_reconstruct_doc {
    () => {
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
are skipped, so they must be the exception.

The black box must be deterministic: a point must always give the same value.
It is called sequentially, with the GIL held. Most coordinates are nonzero,
but some methods also evaluate at points with zero coordinates. An exception
raised by the black box stops the reconstruction and is re-raised unchanged,
and the black box is not called again; a return value that is not an int or
None raises TypeError in the same way. Ctrl-C interrupts the reconstruction
between two calls.

With the same settings and black box, the black box is called at the same
points and gives the same result, for a given Symbolica version. The result is
probabilistic: a candidate is accepted only after it agrees with the black box
at `verification_points` fresh random points. A wrong candidate passes one
check with probability at most `d / (prime - 1)`, with `d` about the total
degree of the result. Prefer a prime of 61 bits or more, or raise
`verification_points` for a small prime.

Parameters
----------
black_box: Callable[[int, list[int]], int | None]
    Evaluates the function modulo a prime at a point, see above.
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
    A time budget in seconds for the whole call (default: none). It is
    checked between black-box calls and between the steps of the
    reconstruction, so a long step can overrun it.
degree_race: bool
    Also try rational functions with a much smaller numerator or denominator
    degree on every univariate slice (default: False). This can save probes
    when the two degrees differ a lot.
denominator_hints: Sequence[Expression | Polynomial | tuple[Expression | Polynomial, int]] | None
    Known or suspected factors of the denominator, each a polynomial or a
    `(polynomial, power)` tuple; a bare factor has power 1 (default: no
    hints). The reconstruction interpolates the function times the hints
    and divides them out again, so the result does not change. Hints save
    probes when they remove much of the degree of the denominator. They may
    be partial, composite, scaled by a constant, or wrong: a wrong hint only
    costs probes. Their variables must be among `variables`.
return_stats: bool
    Also return the statistics of the call (default: False).

Returns
-------
FiniteFieldRationalPolynomial | tuple[FiniteFieldRationalPolynomial, dict[str, int | list[str]]]
    The function in lowest terms, with a monic denominator.
    With `return_stats=True`, a tuple of the result and a dict with the
    work of the call, keyed by the fields of the Rust `ReconstructionStats`:
    `probes` (black-box calls, including those that returned None), `poles`,
    `attempts`, `primes`, `selected_methods` (a list of method names) and more
    counters.

Raises
------
ValueError
    If the settings, the variables, a denominator hint or the prime are invalid,
    or the method is unknown or does not support the field.
ReconstructionError
    If the reconstruction fails: no candidate verifies up to the largest
    degree bound, the black box gives no values,
    or a limit of the settings is reached.
TypeError
    If the black box is not callable or returns something else than an int
    or None.
Exception
    Any exception raised by the black box, unchanged.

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
    };
}
pub(crate) use finite_field_rational_polynomial_reconstruct_doc;

macro_rules! polynomial_reconstruct_doc {
    () => {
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
`f` at every prime; at a prime that divides the denominator of a coefficient of
`f`, return None at every point.

The black box must be deterministic: a point must always give the same value.
It is called sequentially, with the GIL held. Most coordinates are nonzero,
but some methods also evaluate at points with zero coordinates. An exception
raised by the black box stops the reconstruction and is re-raised unchanged,
and the black box is not called again; a return value that is not an int or
None raises TypeError in the same way. Ctrl-C interrupts the reconstruction
between two calls.

With the same settings and black box, the black box is called at the same
points and gives the same result, for a given Symbolica version. The result is
probabilistic: a candidate is accepted only after it agrees with the black box
at `verification_points` fresh random points, modulo a prime that was not used to
build it. With primes of 61 bits or more a wrong result is very unlikely.

Parameters
----------
black_box: Callable[[int, list[int]], int | None]
    Evaluates the function modulo a prime at a point, see above.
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
max_primes: int | None
    The largest number of primes, verification primes included (default:
    no limit). At least 2.
max_time: float | None
    A time budget in seconds for the whole call (default: none). It is
    checked between black-box calls and between the steps of the
    reconstruction, so a long step can overrun it.
degree_race: bool
    Also try rational functions with a much smaller numerator or denominator
    degree on every univariate slice (default: False). This can save probes
    when the two degrees differ a lot.
return_stats: bool
    Also return the statistics of the call (default: False).

Returns
-------
Polynomial | tuple[Polynomial, dict[str, int | list[str]]]
    The polynomial.
    With `return_stats=True`, a tuple of the result and a dict with the
    work of the call, keyed by the fields of the Rust `ReconstructionStats`:
    `probes` (black-box calls, including those that returned None), `poles`,
    `attempts`, `primes`, `selected_methods` (a list of method names) and more
    counters.

Raises
------
ValueError
    If the settings or the variables are invalid, or the method is unknown or
    does not support the field.
ReconstructionError
    If the reconstruction fails: no candidate verifies up to the largest
    degree bound, the black box gives no values, the primes run out, the function is not a polynomial,
    or a limit of the settings is reached.
TypeError
    If the black box is not callable or returns something else than an int
    or None.
Exception
    Any exception raised by the black box, unchanged.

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
    };
}
pub(crate) use polynomial_reconstruct_doc;

macro_rules! finite_field_polynomial_reconstruct_doc {
    () => {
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
are skipped, so they must be the exception.

The black box must be deterministic: a point must always give the same value.
It is called sequentially, with the GIL held. Most coordinates are nonzero,
but some methods also evaluate at points with zero coordinates. An exception
raised by the black box stops the reconstruction and is re-raised unchanged,
and the black box is not called again; a return value that is not an int or
None raises TypeError in the same way. Ctrl-C interrupts the reconstruction
between two calls.

With the same settings and black box, the black box is called at the same
points and gives the same result, for a given Symbolica version. The result is
probabilistic: a candidate is accepted only after it agrees with the black box
at `verification_points` fresh random points. A wrong candidate passes one
check with probability at most `d / (prime - 1)`, with `d` about the total
degree of the result. Prefer a prime of 61 bits or more, or raise
`verification_points` for a small prime.

Parameters
----------
black_box: Callable[[int, list[int]], int | None]
    Evaluates the function modulo a prime at a point, see above.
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
    A time budget in seconds for the whole call (default: none). It is
    checked between black-box calls and between the steps of the
    reconstruction, so a long step can overrun it.
degree_race: bool
    Also try rational functions with a much smaller numerator or denominator
    degree on every univariate slice (default: False). This can save probes
    when the two degrees differ a lot.
return_stats: bool
    Also return the statistics of the call (default: False).

Returns
-------
FiniteFieldPolynomial | tuple[FiniteFieldPolynomial, dict[str, int | list[str]]]
    The polynomial.
    With `return_stats=True`, a tuple of the result and a dict with the
    work of the call, keyed by the fields of the Rust `ReconstructionStats`:
    `probes` (black-box calls, including those that returned None), `poles`,
    `attempts`, `primes`, `selected_methods` (a list of method names) and more
    counters.

Raises
------
ValueError
    If the settings, the variables or the prime are invalid, or the method is
    unknown or does not support the field.
ReconstructionError
    If the reconstruction fails: no candidate verifies up to the largest
    degree bound, the black box gives no values, the function is not a polynomial,
    or a limit of the settings is reached.
TypeError
    If the black box is not callable or returns something else than an int
    or None.
Exception
    Any exception raised by the black box, unchanged.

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
    };
}
pub(crate) use finite_field_polynomial_reconstruct_doc;

#[cfg(feature = "python_stubgen")]
reconstruct_stub!(
    PythonRationalPolynomial,
    "RationalPolynomial",
    rational_polynomial_reconstruct_doc!(),
    [
        stub_param!(
            "black_box",
            PositionalOrKeyword,
            "typing.Callable[[int, list[int]], int | None]"
        ),
        stub_param!(
            "variables",
            PositionalOrKeyword,
            "typing.Sequence[Expression]"
        ),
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
        stub_param!("max_primes", "int | None" = "None"),
        stub_param!("max_time", "float | None" = "None"),
        stub_param!("degree_race", "bool" = "False"),
        stub_param!(
            "denominator_hints",
            "typing.Sequence[Expression | Polynomial | tuple[Expression | Polynomial, int]] | None" =
                "None"
        ),
    ]
);

#[cfg(feature = "python_stubgen")]
reconstruct_stub!(
    PythonFiniteFieldRationalPolynomial,
    "FiniteFieldRationalPolynomial",
    finite_field_rational_polynomial_reconstruct_doc!(),
    [
        stub_param!(
            "black_box",
            PositionalOrKeyword,
            "typing.Callable[[int, list[int]], int | None]"
        ),
        stub_param!(
            "variables",
            PositionalOrKeyword,
            "typing.Sequence[Expression]"
        ),
        stub_param!("prime", PositionalOrKeyword, "int"),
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
        stub_param!("degree_race", "bool" = "False"),
        stub_param!(
            "denominator_hints",
            "typing.Sequence[Expression | Polynomial | tuple[Expression | Polynomial, int]] | None" =
                "None"
        ),
    ]
);

#[cfg(feature = "python_stubgen")]
reconstruct_stub!(
    PythonPolynomial,
    "Polynomial",
    polynomial_reconstruct_doc!(),
    [
        stub_param!(
            "black_box",
            PositionalOrKeyword,
            "typing.Callable[[int, list[int]], int | None]"
        ),
        stub_param!(
            "variables",
            PositionalOrKeyword,
            "typing.Sequence[Expression]"
        ),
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
        stub_param!("max_primes", "int | None" = "None"),
        stub_param!("max_time", "float | None" = "None"),
        stub_param!("degree_race", "bool" = "False"),
    ]
);

#[cfg(feature = "python_stubgen")]
reconstruct_stub!(
    PythonFiniteFieldPolynomial,
    "FiniteFieldPolynomial",
    finite_field_polynomial_reconstruct_doc!(),
    [
        stub_param!(
            "black_box",
            PositionalOrKeyword,
            "typing.Callable[[int, list[int]], int | None]"
        ),
        stub_param!(
            "variables",
            PositionalOrKeyword,
            "typing.Sequence[Expression]"
        ),
        stub_param!("prime", PositionalOrKeyword, "int"),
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
        stub_param!("degree_race", "bool" = "False"),
    ]
);
