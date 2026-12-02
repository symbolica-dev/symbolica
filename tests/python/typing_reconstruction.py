"""Check the reconstruction signatures with ty."""

from typing import assert_type

from symbolica import (
    E,
    FiniteFieldPolynomial,
    FiniteFieldRationalPolynomial,
    Polynomial,
    RationalPolynomial,
    ReconstructionError,
    S,
)

x, y = S("x", "y")
prime = 2305843009213693951


def black_box(prime: int, point: list[int]) -> int | None:
    return (point[0] + 2 * point[1]) % prime


Stats = dict[str, int | list[str]]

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
        max_time=1.5,
        degree_race=True,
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

error: RuntimeError = ReconstructionError("failed")
