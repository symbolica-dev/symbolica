"""Check the reconstruction signatures with ty."""

from typing import Literal, assert_type

from symbolica import (
    E,
    Expression,
    FiniteFieldPolynomial,
    FiniteFieldRationalPolynomial,
    Polynomial,
    RationalPolynomial,
    ReconstructionError,
    S,
    UnusablePrime,
)

x, y = S("x", "y")
prime = 2305843009213693951


def black_box(prime: int, point: list[int]) -> int | None:
    return (point[0] + 2 * point[1]) % prime


def batch_black_box(prime: int, points: list[list[int]]) -> list[int | None]:
    return [black_box(prime, point) for point in points]


def speculative_black_box(prime: int, points: list[list[int]], required: int) -> list[int | None]:
    return batch_black_box(prime, points[:required])


def values(prime: int, point: list[int]) -> list[int | None]:
    return [black_box(prime, point), None]


Stats = dict[str, int | list[int] | list[str]]
MultipleStats = dict[str, int | list[int] | list[str] | list[Stats]]

assert_type(RationalPolynomial.reconstruct(black_box, [x, y]), RationalPolynomial)
assert_type(
    RationalPolynomial.reconstruct(
        black_box,
        [x, y],
        method="balanced_zippel",
        seed=1,
        verification_points=4,
        initial_degree_bound=16,
        max_degree=64,
        bma_degree_bounds=[4, 4],
        max_probes=1000,
        max_attempts=8,
        max_primes=10,
        max_bad_primes=1,
        interrupt_check=lambda: False,
        max_time=1.5,
        degree_race=True,
        degree_race_limit=32,
        denominator_hints=[E("x+1"), (E("x+y").to_polynomial(), 2)],
        return_stats=False,
    ),
    RationalPolynomial,
)
assert_type(
    RationalPolynomial.reconstruct(black_box, [x, y], return_stats=True),
    tuple[RationalPolynomial, Stats],
)
assert_type(
    FiniteFieldRationalPolynomial.reconstruct(black_box, [x, y], prime),
    FiniteFieldRationalPolynomial,
)
assert_type(
    FiniteFieldRationalPolynomial.reconstruct(
        black_box, [x, y], prime, denominator_hints=[(E("x+1"), 3)], return_stats=True
    ),
    tuple[FiniteFieldRationalPolynomial, Stats],
)
assert_type(Polynomial.reconstruct(black_box, [x, y], max_primes=4), Polynomial)
assert_type(
    Polynomial.reconstruct(black_box, [x, y], method="polynomial_bma", return_stats=True),
    tuple[Polynomial, Stats],
)
assert_type(
    FiniteFieldPolynomial.reconstruct(black_box, [x, y], prime, bma_degree_bounds=[3, 3]),
    FiniteFieldPolynomial,
)
assert_type(
    FiniteFieldPolynomial.reconstruct(black_box, [x, y], prime, return_stats=True),
    tuple[FiniteFieldPolynomial, Stats],
)

assert_type(
    RationalPolynomial.reconstruct(
        batch_black_box, [x, y], batch=True, n_cores=4, lookahead="none"
    ),
    RationalPolynomial,
)
assert_type(
    FiniteFieldPolynomial.reconstruct(
        speculative_black_box, [x, y], prime, batch=True, n_cores=8, lookahead="speculative"
    ),
    FiniteFieldPolynomial,
)
assert_type(
    RationalPolynomial.reconstruct_multiple(values, [x, y], verify_on_image_primes=False),
    list[RationalPolynomial | ReconstructionError],
)
assert_type(
    RationalPolynomial.reconstruct_multiple(
        values,
        [x, y],
        denominator_hints=[E("x+1")],
        output_denominator_hints={0: [(E("x+y"), 2)], 1: [E("y+1").to_polynomial()]},
        return_stats=True,
    ),
    tuple[list[RationalPolynomial | ReconstructionError], MultipleStats],
)
assert_type(
    FiniteFieldRationalPolynomial.reconstruct_multiple(
        values, [x, y], prime, max_probes=100, shared_denominator_groups=[[0, 1]]
    ),
    list[FiniteFieldRationalPolynomial | ReconstructionError],
)
assert_type(
    Polynomial.reconstruct_multiple(
        lambda p, points, required: [values(p, point) for point in points[:required]],
        [x, y],
        batch=True,
        verify_on_image_primes=False,
        lookahead="speculative",
        return_stats=True,
    ),
    tuple[list[Polynomial | ReconstructionError], MultipleStats],
)
assert_type(
    FiniteFieldPolynomial.reconstruct_multiple(values, [x, y], prime, n_cores=1),
    list[FiniteFieldPolynomial | ReconstructionError],
)

error: RuntimeError = ReconstructionError("failed")
unusable: Exception = UnusablePrime()

assert_type(Expression.reconstruct_number(lambda p: 1), Expression)
assert_type(
    Expression.reconstruct_number(
        lambda p: None,
        max_primes=10,
        max_bad_primes=1,
        interrupt_check=lambda: False,
        max_time=1.5,
        n_cores=4,
        lookahead="speculative",
        progress=lambda info: info["done"] > 0,
        return_stats=False,
    ),
    Expression,
)
assert_type(
    Expression.reconstruct_number(lambda p: 1, return_stats=True), tuple[Expression, Stats]
)


def numbers(prime: int) -> list[int | None]:
    return [1, None]


assert_type(Expression.reconstruct_numbers(numbers), list[Expression | ReconstructionError])
assert_type(
    Expression.reconstruct_numbers(numbers, n_cores=2, lookahead="none", return_stats=True),
    tuple[list[Expression | ReconstructionError], MultipleStats],
)
assert_type(
    Expression.reconstruct_number(lambda p: 1, replay=[(prime, [], 1), (prime, None, None)]),
    Expression,
)
assert_type(
    Expression.reconstruct_number(lambda p: 1, replay=[(prime, 1), (prime, None)]),
    Expression,
)
assert_type(
    Expression.reconstruct_numbers(numbers, replay=[[prime, [], [1, None]]]),
    list[Expression | ReconstructionError],
)
assert_type(
    Expression.reconstruct_numbers(numbers, replay=[[prime, [1, None]], [prime, None, None]]),
    list[Expression | ReconstructionError],
)

Kind = Literal[
    "probe_limit",
    "attempt_limit",
    "time_limit",
    "interrupted",
    "bad_prime_limit",
    "prime_limit",
    "degree_limit",
    "no_values",
    "not_a_polynomial",
    "stopped",
    "unusable_prime",
]
assert_type(error.kind, Kind | None)
stats: MultipleStats | None = error.stats
