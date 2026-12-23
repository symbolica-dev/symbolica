"""
Symbolica is a blazing fast computer algebra system.

It can be used to perform mathematical operations,
such as symbolic differentiation, integration, simplification,
pattern matching and solving equations.

Threads
-------
Heavy computations, such as factorization, expansion, solving and the evaluation
of batches, release the GIL, so that other Python threads can run meanwhile.

Python callbacks, such as pattern conditions, `map` functions and the `eval`,
`print`, `normalize` and `derivative` functions of symbols, can run concurrently
on several OS threads, such as Symbolica's worker threads. They must be thread
safe.

Do not modify or resize a NumPy array while a call reads it.

An `Evaluator` and the compiled evaluators can be shared between threads: several
threads can evaluate the same evaluator at the same time, without making copies. A
`TermStreamer` can be shared as well: calls on it wait for each other. So do the
in-place methods of a `Matrix`, such as `row_reduce`. See the documentation of these
classes.

Do not share other objects with mutating methods, such as `NumericalIntegrator`,
`RandomNumberGenerator` and iterators, between threads. Using one from several
threads at the same time can raise a `RuntimeError` saying that it is already
borrowed. Give each thread its own object instead, for example a copy made with
`copy.copy`.

Examples
--------

>>> from symbolica import *
>>> e = E('x^2*log(2*x + y) + exp(3*x)')
>>> a = e.derivative(S('x'))
>>> print("d/dx {} = {}".format(e, a))
"""

from __future__ import annotations

from decimal import Decimal
from enum import Enum
from typing import Any, Callable, Iterable, Iterator, Literal, Protocol, Sequence, overload

import numpy as np
import numpy.typing as npt

class Float:
    """An immutable real number with arbitrary binary precision.

    Notes
    -----
    Values use binary floating-point arithmetic, so decimal fractions need not
    be exact. Arithmetic tracks accuracy and may change the result's precision.
    Native numeric operands are converted at this Float's precision; existing
    Float operands keep their own precision. Increasing precision does not
    recover lost digits. Operations return new values; Float is unhashable.

    Supports arithmetic and real comparisons with Float, int, float and Decimal.
    Addition, subtraction, multiplication and division with complex operands
    return ComplexFloat. Use float(x), int(x), to_decimal() or as_integer_ratio()
    for explicit conversion. str(x) displays significant digits; repr(x)
    preserves value and precision. Formatting accepts Decimal-style specifications.

    Examples
    --------
    >>> from symbolica import Float
    >>> x = Float("1.25", decimal_digits=80)
    >>> x.precision
    266
    >>> x.as_integer_ratio()
    (5, 4)
    >>> str(x + 2)
    '3.25'
    >>> Float.from_ratio(1, 3, precision=200).to_decimal(10)
    Decimal('0.3333333333')
    >>> Float.pi(decimal_digits=60).sin().is_finite()
    True
    """
    def __new__(cls, value: Float | int | float | str | Decimal | None = None, *, precision: int | None = None, decimal_digits: int | None = None) -> Float:
        """Construct an immutable real number with arbitrary binary precision.

        Parameters
        ----------
        value : Float, int, float, str, Decimal, optional
            Initial value; omitted or None means zero. Strings and Decimal values
            are rounded directly to the requested binary precision. For decimal
            input, use a string such as "0.1".
        precision : int, optional
            Working precision in bits. Mutually exclusive with decimal_digits.
        decimal_digits : int, optional
            Decimal working precision, converted to ceil(decimal_digits * log2(10)) bits.

        Notes
        -----
        Without a precision option, Float inputs retain their precision, native
        floats use 53 bits, and strings, integers and Decimal inputs infer precision
        from their significant decimal digits, with a minimum of 53 bits.
        Unsupported input types raise TypeError; malformed strings, invalid precision,
        or supplying both precision options raise ValueError. Negative or out-of-range
        integer precision arguments raise OverflowError.
        """
    @staticmethod
    def from_ratio(numerator: int, denominator: int, *, precision: int | None = None, decimal_digits: int | None = None) -> Float:
        """Construct numerator / denominator from two Python integers.

        Specify precision in bits or decimal_digits, never both; the default is
        53 bits. The rational is rounded directly without conversion through a
        native float. A zero denominator raises ZeroDivisionError.

        Examples
        --------
        >>> Float.from_ratio(1, 8, precision=100).to_decimal()
        Decimal('0.125')

        Parameters
        ----------
        numerator : int
            Numerator of the rational value; accepts arbitrary-sized Python
            integers.
        denominator : int
            Nonzero denominator of the rational value; either sign is accepted.
        precision : int, optional
            Positive working precision in bits. Mutually exclusive with
            decimal_digits. If neither option is supplied, use 53 bits.
        decimal_digits : int, optional
            Positive decimal working precision, converted to ceil(decimal_digits *
            log2(10)) bits. Mutually exclusive with precision. If neither option is
            supplied, use 53 bits.
        """
    @property
    def precision(self) -> int:
        """The working precision in bits. Read-only; use with_precision() to return a rounded copy."""
    @property
    def real(self) -> Float:
        """The real part as a Float with the same value and precision."""
    @property
    def imag(self) -> Float:
        """Zero as a Float at this value's precision."""
    def with_precision(self, *, precision: int | None = None, decimal_digits: int | None = None) -> Float:
        """Return a copy rounded to a new working precision.

        Specify exactly one of precision (bits) or decimal_digits. Missing, invalid,
        or conflicting precision options raise ValueError; negative or out-of-range
        integer arguments raise OverflowError. Increasing precision
        cannot recover digits already lost. The original value is unchanged.

        Parameters
        ----------
        precision : int, optional
            Positive working precision in bits. Mutually exclusive with
            decimal_digits. Exactly one precision option is required.
        decimal_digits : int, optional
            Positive decimal working precision, converted to ceil(decimal_digits *
            log2(10)) bits. Mutually exclusive with precision. Exactly one precision
            option is required.
        """
    def to_decimal(self, digits: int | None = None) -> Decimal:
        """Convert the stored binary value to Decimal.

        With digits omitted, conversion is exact. A positive digits value rounds
        to that many significant decimal digits, using round-half-even. Neither
        mode depends on or modifies Python's global decimal context. Preserves
        signed zero, NaN and infinity. Zero digits raises ValueError; negative or
        out-of-range integer digits raise OverflowError.

        Examples
        --------
        >>> Float.from_ratio(1, 3, precision=100).to_decimal(digits=5)
        Decimal('0.33333')

        Parameters
        ----------
        digits : int, optional
            Positive number of significant decimal digits per converted value.
            Omitted or None converts the stored binary value exactly; otherwise
            round half-even.
        """
    def as_integer_ratio(self) -> tuple[int, int]:
        """Return the exact (numerator, denominator) of the stored binary value.

        Both entries are Python integers and the denominator is positive. This
        describes the stored value, which may approximate the original decimal
        input. NaN and infinity raise ValueError.

        Examples
        --------
        >>> Float("1.25").as_integer_ratio()
        (5, 4)
        """
    def is_finite(self) -> bool:
        """Return True for finite values, including zero; False for NaN and infinities."""
    def is_nan(self) -> bool:
        """Return whether the value is NaN (not a number)."""
    def is_infinite(self) -> bool:
        """Return whether the value is positive or negative infinity; False for NaN."""
    def __str__(self) -> str:
        """Return a decimal display using significant digits appropriate to the precision."""
    def _repr_html_(self) -> str:
        """Return native MathML with the same significant digits as str(self)."""
    def _repr_latex_(self) -> str:
        """Return LaTeX with the same significant digits as str(self), using powers of ten for scientific notation."""
    def _repr_pretty_(self, pretty: Any, cycle: bool) -> None:
        """Write the same significant digits as str(self) to a notebook pretty printer.

        Parameters
        ----------
        pretty : object
            Pretty printer providing a text(string) method.
        cycle : bool
            Whether the printer detected a reference cycle; prints ... if True.
        """
    def __repr__(self) -> str:
        """Return a constructor expression that preserves the value and its precision."""
    def __format__(self, spec: str) -> str:
        """Format with a Decimal-style specification. An empty specification uses str(self).

        Parameters
        ----------
        spec : str
            Decimal-style format specification, such as ".12f". An empty string uses
            str(self).
        """
    def __float__(self) -> float:
        """Convert to a native binary64 float, potentially losing precision or overflowing to infinity."""
    def __int__(self) -> int:
        """Convert to a Python integer by truncating toward zero. NaN and infinity cannot be converted."""
    def __bool__(self) -> bool:
        """Return False for zero and True otherwise, including NaN."""
    def __copy__(self) -> Float:
        """Return a copy preserving the value and precision."""
    def __deepcopy__(self, memo: Any) -> Float:
        """Return a copy preserving the value and precision.

        Parameters
        ----------
        memo : dict
            Memo dictionary supplied by copy.deepcopy.
        """
    def __eq__(self, other: object) -> bool:
        """Compare numeric values exactly across compatible scalar types; NaN is unequal to every value.

        Parameters
        ----------
        other : object
            Value to compare numerically. Compatible numeric types compare by value;
            unsupported types are not equal.
        """
    def __ne__(self, other: object) -> bool:
        """Return the negation of numeric equality, including True for NaN.

        Parameters
        ----------
        other : object
            Value to compare numerically. Compatible numeric types compare by value;
            unsupported types are not equal.
        """
    def __lt__(self, other: Float | int | float | Decimal) -> bool:
        """Return self < other using numeric comparison. Comparisons with NaN return False.

        Parameters
        ----------
        other : Float, int, float or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    def __le__(self, other: Float | int | float | Decimal) -> bool:
        """Return self <= other using numeric comparison. Comparisons with NaN return False.

        Parameters
        ----------
        other : Float, int, float or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    def __gt__(self, other: Float | int | float | Decimal) -> bool:
        """Return self > other using numeric comparison. Comparisons with NaN return False.

        Parameters
        ----------
        other : Float, int, float or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    def __ge__(self, other: Float | int | float | Decimal) -> bool:
        """Return self >= other using numeric comparison. Comparisons with NaN return False.

        Parameters
        ----------
        other : Float, int, float or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    def __neg__(self) -> Float:
        """Return the additive inverse."""
    def __pos__(self) -> Float:
        """Return a copy of this value."""
    def __abs__(self) -> Float:
        """Return the magnitude as a real Float."""
    def __pow__(self, exponent: Float | int | float | Decimal, modulo: None = None) -> Float:
        """Raise to an integer or real numeric exponent. Negative integer powers are supported; zero to a negative power raises ZeroDivisionError. Modular powers are unsupported.

        Parameters
        ----------
        exponent : Float, int, float or Decimal
            Numeric exponent. Use ** for signed integer powers.
        modulo : None, optional
            Must be None. Three-argument modular exponentiation is unsupported.
        """
    def sqrt(self) -> Float:
        """Return the nonnegative square root. Negative real inputs yield NaN; use ComplexFloat for complex roots."""
    def exp(self) -> Float:
        """Return the exponential e**self with accuracy tracking."""
    def ln(self) -> Float:
        """Return the natural logarithm. Zero yields negative infinity; negative inputs yield NaN."""
    def log(self) -> Float:
        """Alias for ln(), the natural logarithm (base e)."""
    def log1p(self) -> Float:
        """Return log(1+self), retaining small increments lost when adding one."""
    def sin(self) -> Float:
        """Return the sine, with the argument in radians."""
    def cos(self) -> Float:
        """Return the cosine, with the argument in radians."""
    def tan(self) -> Float:
        """Return the tangent, with the argument in radians."""
    @overload
    def __add__(self, other: Float | int | float | Decimal) -> Float:
        """Return self + other with accuracy tracking; complex operands produce ComplexFloat.

        Parameters
        ----------
        other : Float, ComplexFloat, int, float, complex or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    @overload
    def __add__(self, other: ComplexFloat | complex) -> ComplexFloat:
        """Return self + other with accuracy tracking; complex operands produce ComplexFloat.

        Parameters
        ----------
        other : Float, ComplexFloat, int, float, complex or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    @overload
    def __radd__(self, other: Float | int | float | Decimal) -> Float:
        """Return other + self with accuracy tracking; complex operands produce ComplexFloat.

        Parameters
        ----------
        other : Float, ComplexFloat, int, float, complex or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    @overload
    def __radd__(self, other: ComplexFloat | complex) -> ComplexFloat:
        """Return other + self with accuracy tracking; complex operands produce ComplexFloat.

        Parameters
        ----------
        other : Float, ComplexFloat, int, float, complex or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    @overload
    def __sub__(self, other: Float | int | float | Decimal) -> Float:
        """Return self - other with accuracy tracking; complex operands produce ComplexFloat.

        Parameters
        ----------
        other : Float, ComplexFloat, int, float, complex or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    @overload
    def __sub__(self, other: ComplexFloat | complex) -> ComplexFloat:
        """Return self - other with accuracy tracking; complex operands produce ComplexFloat.

        Parameters
        ----------
        other : Float, ComplexFloat, int, float, complex or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    @overload
    def __rsub__(self, other: Float | int | float | Decimal) -> Float:
        """Return other - self with accuracy tracking; complex operands produce ComplexFloat.

        Parameters
        ----------
        other : Float, ComplexFloat, int, float, complex or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    @overload
    def __rsub__(self, other: ComplexFloat | complex) -> ComplexFloat:
        """Return other - self with accuracy tracking; complex operands produce ComplexFloat.

        Parameters
        ----------
        other : Float, ComplexFloat, int, float, complex or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    @overload
    def __mul__(self, other: Float | int | float | Decimal) -> Float:
        """Return self * other with accuracy tracking; complex operands produce ComplexFloat.

        Parameters
        ----------
        other : Float, ComplexFloat, int, float, complex or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    @overload
    def __mul__(self, other: ComplexFloat | complex) -> ComplexFloat:
        """Return self * other with accuracy tracking; complex operands produce ComplexFloat.

        Parameters
        ----------
        other : Float, ComplexFloat, int, float, complex or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    @overload
    def __rmul__(self, other: Float | int | float | Decimal) -> Float:
        """Return other * self with accuracy tracking; complex operands produce ComplexFloat.

        Parameters
        ----------
        other : Float, ComplexFloat, int, float, complex or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    @overload
    def __rmul__(self, other: ComplexFloat | complex) -> ComplexFloat:
        """Return other * self with accuracy tracking; complex operands produce ComplexFloat.

        Parameters
        ----------
        other : Float, ComplexFloat, int, float, complex or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    @overload
    def __truediv__(self, other: Float | int | float | Decimal) -> Float:
        """Return self / other with accuracy tracking; complex operands produce ComplexFloat. A zero divisor raises ZeroDivisionError.

        Parameters
        ----------
        other : Float, ComplexFloat, int, float, complex or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    @overload
    def __truediv__(self, other: ComplexFloat | complex) -> ComplexFloat:
        """Return self / other with accuracy tracking; complex operands produce ComplexFloat. A zero divisor raises ZeroDivisionError.

        Parameters
        ----------
        other : Float, ComplexFloat, int, float, complex or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    @overload
    def __rtruediv__(self, other: Float | int | float | Decimal) -> Float:
        """Return other / self with accuracy tracking; complex operands produce ComplexFloat. A zero divisor raises ZeroDivisionError.

        Parameters
        ----------
        other : Float, ComplexFloat, int, float, complex or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    @overload
    def __rtruediv__(self, other: ComplexFloat | complex) -> ComplexFloat:
        """Return other / self with accuracy tracking; complex operands produce ComplexFloat. A zero divisor raises ZeroDivisionError.

        Parameters
        ----------
        other : Float, ComplexFloat, int, float, complex or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    def asin(self) -> Float:
        """Return the inverse sine in radians, in [-pi/2, pi/2]. Inputs outside [-1, 1] yield NaN."""
    def acos(self) -> Float:
        """Return the inverse cosine in radians, in [0, pi]. Inputs outside [-1, 1] yield NaN."""
    def atan(self) -> Float:
        """Return the inverse tangent in radians, in [-pi/2, pi/2]."""
    def sinh(self) -> Float:
        """Return the hyperbolic sine with accuracy tracking."""
    def cosh(self) -> Float:
        """Return the hyperbolic cosine with accuracy tracking."""
    def tanh(self) -> Float:
        """Return the hyperbolic tangent with accuracy tracking."""
    def sech(self) -> Float:
        """Return the reciprocal hyperbolic cosine without overflowing an intermediate cosh."""
    def csch(self) -> Float:
        """Return the reciprocal hyperbolic sine, retaining accuracy near zero and at infinity."""
    def asinh(self) -> Float:
        """Return the inverse hyperbolic sine."""
    def acosh(self) -> Float:
        """Return the nonnegative inverse hyperbolic cosine. Inputs below one yield NaN."""
    def atanh(self) -> Float:
        """Return the inverse hyperbolic tangent. Inputs outside [-1, 1] yield NaN; +/-1 yield signed infinity."""
    @staticmethod
    def pi(*, precision: int | None = None, decimal_digits: int | None = None) -> Float:
        """Construct pi with precision in bits or decimal_digits (default: 53 bits).

        Parameters
        ----------
        precision : int, optional
            Positive working precision in bits. Mutually exclusive with
            decimal_digits. If neither option is supplied, use 53 bits.
        decimal_digits : int, optional
            Positive decimal working precision, converted to ceil(decimal_digits *
            log2(10)) bits. Mutually exclusive with precision. If neither option is
            supplied, use 53 bits.
        """
    @staticmethod
    def e(*, precision: int | None = None, decimal_digits: int | None = None) -> Float:
        """Construct Euler's number e with precision in bits or decimal_digits (default: 53 bits).

        Parameters
        ----------
        precision : int, optional
            Positive working precision in bits. Mutually exclusive with
            decimal_digits. If neither option is supplied, use 53 bits.
        decimal_digits : int, optional
            Positive decimal working precision, converted to ceil(decimal_digits *
            log2(10)) bits. Mutually exclusive with precision. If neither option is
            supplied, use 53 bits.
        """
    @staticmethod
    def euler(*, precision: int | None = None, decimal_digits: int | None = None) -> Float:
        """Construct the Euler-Mascheroni constant with precision in bits or decimal_digits (default: 53 bits).

        Parameters
        ----------
        precision : int, optional
            Positive working precision in bits. Mutually exclusive with
            decimal_digits. If neither option is supplied, use 53 bits.
        decimal_digits : int, optional
            Positive decimal working precision, converted to ceil(decimal_digits *
            log2(10)) bits. Mutually exclusive with precision. If neither option is
            supplied, use 53 bits.
        """
    @staticmethod
    def euler_gamma(*, precision: int | None = None, decimal_digits: int | None = None) -> Float:
        """Alias for euler(), the Euler-Mascheroni constant; precision defaults to 53 bits.

        Parameters
        ----------
        precision : int, optional
            Positive working precision in bits. Mutually exclusive with
            decimal_digits. If neither option is supplied, use 53 bits.
        decimal_digits : int, optional
            Positive decimal working precision, converted to ceil(decimal_digits *
            log2(10)) bits. Mutually exclusive with precision. If neither option is
            supplied, use 53 bits.
        """
    @staticmethod
    def phi(*, precision: int | None = None, decimal_digits: int | None = None) -> Float:
        """Construct the golden ratio (1+sqrt(5))/2 with precision in bits or decimal_digits (default: 53 bits).

        Parameters
        ----------
        precision : int, optional
            Positive working precision in bits. Mutually exclusive with
            decimal_digits. If neither option is supplied, use 53 bits.
        decimal_digits : int, optional
            Positive decimal working precision, converted to ceil(decimal_digits *
            log2(10)) bits. Mutually exclusive with precision. If neither option is
            supplied, use 53 bits.
        """
    @staticmethod
    def new_zero(*, precision: int | None = None, decimal_digits: int | None = None) -> Float:
        """Construct zero with precision in bits or decimal_digits (default: 53 bits). Use zero() to retain instance precision.

        Parameters
        ----------
        precision : int, optional
            Positive working precision in bits. Mutually exclusive with
            decimal_digits. If neither option is supplied, use 53 bits.
        decimal_digits : int, optional
            Positive decimal working precision, converted to ceil(decimal_digits *
            log2(10)) bits. Mutually exclusive with precision. If neither option is
            supplied, use 53 bits.
        """
    @staticmethod
    def new_one(*, precision: int | None = None, decimal_digits: int | None = None) -> Float:
        """Construct one with precision in bits or decimal_digits (default: 53 bits). Use one() to retain instance precision.

        Parameters
        ----------
        precision : int, optional
            Positive working precision in bits. Mutually exclusive with
            decimal_digits. If neither option is supplied, use 53 bits.
        decimal_digits : int, optional
            Positive decimal working precision, converted to ceil(decimal_digits *
            log2(10)) bits. Mutually exclusive with precision. If neither option is
            supplied, use 53 bits.
        """
    @staticmethod
    def i() -> Float | None:
        """Return None. Construct the imaginary unit with ComplexFloat.i()."""
    def conjugate(self) -> Float:
        """Return a copy with the same value and precision."""
    def to_f64(self) -> float:
        """Convert to a native binary64 float; alias for float(self). Precision can be lost and overflow yields infinity."""
    def round_to_nearest_integer(self) -> int:
        """Return the nearest Python integer, rounding ties to even. NaN and infinity raise ValueError."""
    def to_usize_clamped(self) -> int:
        """Round ties to even and clamp to [0, 2**pointer_bits-1]. Negative values become zero, positive infinity becomes the maximum, and NaN raises ValueError."""
    def conj(self) -> Float:
        """Alias for conjugate()."""
    def neg(self) -> Float:
        """Return the additive inverse, equivalent to -self."""
    def zero(self) -> Float:
        """Return zero at this value's precision."""
    def one(self) -> Float:
        """Return one at this value's precision."""
    def nan(self) -> Float:
        """Return NaN at this value's precision."""
    def inv(self) -> Float:
        """Return 1/self. Zero raises ZeroDivisionError."""
    def norm(self) -> Float:
        """Return the magnitude as a real Float, equivalent to abs(self)."""
    def hypot(self, other: Float | int | float | Decimal) -> Float:
        """Return sqrt(self**2 + other**2), avoiding unnecessary overflow and underflow.

        Parameters
        ----------
        other : Float, int, float, Decimal
            Second coordinate. Native numbers use this value's precision;
            existing arbitrary-precision scalars retain their precision.
        """
    def is_zero(self) -> bool:
        """Return whether the value is zero; signed zero also counts as zero."""
    def is_one(self) -> bool:
        """Return whether the value equals one."""
    def is_fully_zero(self) -> bool:
        """Return whether the value is exactly zero."""
    def fixed_precision(self) -> bool:
        """Return False: arithmetic dynamically tracks precision for these scalar types."""
    def get_precision(self) -> int:
        """Return the working precision in bits; alias for the precision property."""
    def get_epsilon(self) -> float:
        """Return 2**(-precision) as a native float. Very high precision can underflow to zero."""
    def from_usize(self, value: int) -> Float:
        """Convert a nonnegative platform-sized integer at this value's precision. Out-of-range inputs raise OverflowError.

        Parameters
        ----------
        value : int
            Integer in [0, 2**pointer_bits-1] to convert.
        """
    def from_i64(self, value: int) -> Float:
        """Convert a signed 64-bit integer at this value's precision. Out-of-range inputs raise OverflowError.

        Parameters
        ----------
        value : int
            Integer in [-2**63, 2**63-1] to convert.
        """
    def from_rational(self, numerator: int, denominator: int) -> Float:
        """Convert numerator / denominator at this value's precision. Both inputs must be Python integers; zero denominator raises ZeroDivisionError.

        Parameters
        ----------
        numerator : int
            Numerator of the rational value; accepts arbitrary-sized Python
            integers.
        denominator : int
            Nonzero denominator of the rational value; either sign is accepted.
        """
    def sample_unit(self, rng: Any = None) -> Float:
        """Sample uniformly from [0, 1) using the full working precision.

        rng must supply getrandbits(bits); omitted or None uses Python's random
        module. Pass random.Random(seed) for reproducibility.

        Parameters
        ----------
        rng : object, optional
            Random generator with a getrandbits(bits) method returning an integer in
            [0, 2**bits). Omitted or None uses Python's random module; use
            random.Random(seed) for reproducible samples.
        """
    def set_from(self, other: Float | int | float | str | Decimal) -> Float:
        """Return a new value converted from other, with precision inferred as in the constructor.

        Parameters
        ----------
        other : Float, int, float, str or Decimal
            Value to copy or convert using constructor precision inference.
        """
    def pow(self, exponent: int) -> Float:
        """Raise to an unsigned 64-bit integer exponent. Negative or out-of-range exponents raise OverflowError; use ** for signed integer powers.

        Parameters
        ----------
        exponent : int
            Unsigned exponent in [0, 2**64-1]; zero returns one, including for a
            zero base.
        """
    def powf(self, exponent: Float | int | float | Decimal) -> Float:
        """Raise to a real numeric exponent with accuracy tracking. Zero to a negative power raises ZeroDivisionError; non-real results yield NaN.

        Parameters
        ----------
        exponent : Float, int, float or Decimal
            Numeric exponent. Use ** for signed integer powers.
        """
    def atan2(self, x: Float | int | float | Decimal) -> Float:
        """Return the quadrant-aware angle atan2(self, x) in radians in [-pi, pi]. Accepts real numeric operands and preserves signed-zero quadrant conventions.

        Parameters
        ----------
        x : Float, int, float or Decimal
            Horizontal coordinate; self is the vertical coordinate in atan2(self,
            x).
        """
    def mul_add(self, a: Float | int | float | Decimal, b: Float | int | float | Decimal) -> Float:
        """Return self*a+b with accuracy tracking, rounding the multiplication and addition separately.

        Parameters
        ----------
        a : Float, int, float or Decimal
            Multiplier in self*a+b.
        b : Float, int, float or Decimal
            Addend in self*a+b.
        """


class ComplexFloat:
    """An immutable complex number with arbitrary-precision Float components.

    Notes
    -----
    Each component tracks its own precision. The precision property reports
    the minimum; real.precision and imag.precision expose each component.

    Arithmetic accepts Float, ComplexFloat, int, float, complex and Decimal
    operands. Use the constructor to convert strings or (real, imag) pairs.
    Accuracy tracking may change component precision. Values are immutable and
    unhashable. Equality is supported; ordering comparisons raise TypeError.
    abs(z) and norm() return a real Float. Elementary functions use the principal
    complex branch; signed zero selects the side of a branch cut where applicable.

    Use complex(z) for a native complex value, as_tuple() for Float components,
    or to_decimal_tuple() for Decimal components. Decimal conversion is exact
    by default and independent of the global decimal context.

    Examples
    --------
    >>> from symbolica import ComplexFloat, Float
    >>> z = ComplexFloat("3", "4", decimal_digits=60)
    >>> z.as_tuple() == (Float(3), Float(4))
    True
    >>> abs(z) == Float(5)
    True
    >>> str(z.conjugate())
    '(3-4j)'
    >>> ComplexFloat("1.25-2.5j").to_decimal_tuple()
    (Decimal('1.25'), Decimal('-2.5'))
    >>> ComplexFloat.i(precision=200) ** 2 == -1
    True
    """
    def __new__(cls, real: ComplexFloat | Float | int | float | complex | str | Decimal | tuple[Float | int | float | str | Decimal, Float | int | float | str | Decimal] | None = None, imag: Float | int | float | str | Decimal | None = None, *, precision: int | None = None, decimal_digits: int | None = None) -> ComplexFloat:
        """Construct an immutable complex number from scalars or a complex value.

        Parameters
        ----------
        real : ComplexFloat, Float, int, float, complex, str, Decimal, tuple, optional
            Real component when imag is supplied. Otherwise, accepts a real scalar,
            a complete complex value, a (real, imag) pair, or a string such as
            "1.25-2.5j", "(1+2i)" or "-j". Omitted or None means zero.
        imag : Float, int, float, str, Decimal, optional
            Imaginary component. When supplied, real must also be a real scalar.
        precision : int, optional
            Working precision of both components in bits; exclusive with decimal_digits.
        decimal_digits : int, optional
            Decimal working precision for both components, converted to
            ceil(decimal_digits * log2(10)) bits.

        Notes
        -----
        Without a precision option, existing components retain their precision;
        native complex components use 53 bits. Other components follow Float's
        precision inference. precision reports the minimum component precision;
        real.precision and imag.precision expose the individual values.
        Invalid inputs raise TypeError, ValueError or OverflowError, as for Float.
        """
    @property
    def real(self) -> Float:
        """The real component as a Float, preserving its own precision."""
    @property
    def imag(self) -> Float:
        """The imaginary component as a Float, preserving its own precision."""
    @property
    def precision(self) -> int:
        """The minimum component precision in bits. Read-only; inspect real.precision and imag.precision individually."""
    def with_precision(self, *, precision: int | None = None, decimal_digits: int | None = None) -> ComplexFloat:
        """Return a copy with both components rounded to the requested precision in bits or decimal_digits. Specify exactly one option; invalid options raise ValueError or OverflowError. Increasing precision cannot recover lost digits.

        Parameters
        ----------
        precision : int, optional
            Positive working precision in bits. Mutually exclusive with
            decimal_digits. Exactly one precision option is required. Applies to
            both components.
        decimal_digits : int, optional
            Positive decimal working precision, converted to ceil(decimal_digits *
            log2(10)) bits. Mutually exclusive with precision. Exactly one precision
            option is required. Applies to both components.
        """
    def to_decimal_tuple(self, digits: int | None = None) -> tuple[Decimal, Decimal]:
        """Return (real, imag) as Decimal values.

        Conversion of each stored component is exact when digits is omitted.
        A positive digits value rounds each component to that many significant
        decimal digits, using round-half-even. Conversion is independent of
        Python's global decimal context and preserves signed zero and special values.

        Examples
        --------
        >>> ComplexFloat("1.25", "-2.5").to_decimal_tuple()
        (Decimal('1.25'), Decimal('-2.5'))

        Parameters
        ----------
        digits : int, optional
            Positive number of significant decimal digits per converted value.
            Omitted or None converts the stored binary value exactly; otherwise
            round half-even.
        """
    def as_tuple(self) -> tuple[Float, Float]:
        """Return (real, imag) as two Float values, preserving their individual precisions."""
    def is_finite(self) -> bool:
        """Return True only when both components are finite."""
    def is_nan(self) -> bool:
        """Return True if either component is NaN."""
    def conjugate(self) -> ComplexFloat:
        """Return the complex conjugate, negating the imaginary component."""
    def __str__(self) -> str:
        """Return a decimal display using significant digits appropriate to the precision."""
    def _repr_html_(self) -> str:
        """Return native MathML with the same significant digits as str(self)."""
    def _repr_latex_(self) -> str:
        """Return LaTeX preserving each component's displayed precision, using i for the imaginary unit."""
    def _repr_pretty_(self, pretty: Any, cycle: bool) -> None:
        """Write the same significant digits as str(self) to a notebook pretty printer.

        Parameters
        ----------
        pretty : object
            Pretty printer providing a text(string) method.
        cycle : bool
            Whether the printer detected a reference cycle; prints ... if True.
        """
    def __repr__(self) -> str:
        """Return a constructor expression that preserves the value and its precision."""
    def __format__(self, spec: str) -> str:
        """Format with a Decimal-style specification, applied separately to complex components. An empty specification uses str(self).

        Parameters
        ----------
        spec : str
            Decimal-style format specification, such as ".12f". An empty string uses
            str(self). Applied to both components.
        """
    def __complex__(self) -> complex:
        """Convert both components to native binary64 floats, potentially losing precision or overflowing to infinity."""
    def __bool__(self) -> bool:
        """Return False for zero and True otherwise, including NaN."""
    def __copy__(self) -> ComplexFloat:
        """Return a copy preserving the value and component precisions."""
    def __deepcopy__(self, memo: Any) -> ComplexFloat:
        """Return a copy preserving the value and component precisions.

        Parameters
        ----------
        memo : dict
            Memo dictionary supplied by copy.deepcopy.
        """
    def __eq__(self, other: object) -> bool:
        """Compare numeric values exactly across compatible scalar types; NaN is unequal to every value.

        Parameters
        ----------
        other : object
            Value to compare numerically. Compatible numeric types compare by value;
            unsupported types are not equal.
        """
    def __ne__(self, other: object) -> bool:
        """Return the negation of numeric equality, including True for NaN.

        Parameters
        ----------
        other : object
            Value to compare numerically. Compatible numeric types compare by value;
            unsupported types are not equal.
        """
    def __neg__(self) -> ComplexFloat:
        """Return the additive inverse."""
    def __pos__(self) -> ComplexFloat:
        """Return a copy of this value."""
    def __abs__(self) -> Float:
        """Return the magnitude as a real Float."""
    def __pow__(self, exponent: Float | int | float | Decimal | ComplexFloat | complex, modulo: None = None) -> ComplexFloat:
        """Raise to an integer, real or complex numeric exponent. Integer powers support negative exponents; other powers use the principal branch. Modular powers are unsupported.

        Parameters
        ----------
        exponent : Float, ComplexFloat, int, float, complex or Decimal
            Numeric exponent. Use ** for signed integer powers. Non-integer powers
            use the principal complex branch.
        modulo : None, optional
            Must be None. Three-argument modular exponentiation is unsupported.
        """
    def sqrt(self) -> ComplexFloat:
        """Return the principal complex square root; signed zero distinguishes the sides of the negative-real branch cut."""
    def exp(self) -> ComplexFloat:
        """Return the exponential e**self with accuracy tracking."""
    def ln(self) -> ComplexFloat:
        """Return the principal complex natural logarithm. Its imaginary part is the argument in [-pi, pi]."""
    def log(self) -> ComplexFloat:
        """Alias for ln(), the principal natural logarithm (base e)."""
    def log1p(self) -> ComplexFloat:
        """Return the principal log(1+self), retaining small increments and signed-zero branch cuts."""
    def sin(self) -> ComplexFloat:
        """Return the sine, with the argument in radians."""
    def cos(self) -> ComplexFloat:
        """Return the cosine, with the argument in radians."""
    def __add__(self, other: ComplexFloat | Float | int | float | complex | Decimal) -> ComplexFloat:
        """Return self + other with accuracy tracking; complex operands produce ComplexFloat.

        Parameters
        ----------
        other : Float, ComplexFloat, int, float, complex or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    def __radd__(self, other: ComplexFloat | Float | int | float | complex | Decimal) -> ComplexFloat:
        """Return other + self with accuracy tracking; complex operands produce ComplexFloat.

        Parameters
        ----------
        other : Float, ComplexFloat, int, float, complex or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    def __sub__(self, other: ComplexFloat | Float | int | float | complex | Decimal) -> ComplexFloat:
        """Return self - other with accuracy tracking; complex operands produce ComplexFloat.

        Parameters
        ----------
        other : Float, ComplexFloat, int, float, complex or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    def __rsub__(self, other: ComplexFloat | Float | int | float | complex | Decimal) -> ComplexFloat:
        """Return other - self with accuracy tracking; complex operands produce ComplexFloat.

        Parameters
        ----------
        other : Float, ComplexFloat, int, float, complex or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    def __mul__(self, other: ComplexFloat | Float | int | float | complex | Decimal) -> ComplexFloat:
        """Return self * other with accuracy tracking; complex operands produce ComplexFloat.

        Parameters
        ----------
        other : Float, ComplexFloat, int, float, complex or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    def __rmul__(self, other: ComplexFloat | Float | int | float | complex | Decimal) -> ComplexFloat:
        """Return other * self with accuracy tracking; complex operands produce ComplexFloat.

        Parameters
        ----------
        other : Float, ComplexFloat, int, float, complex or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    def __truediv__(self, other: ComplexFloat | Float | int | float | complex | Decimal) -> ComplexFloat:
        """Return self / other with accuracy tracking; complex operands produce ComplexFloat. A zero divisor raises ZeroDivisionError.

        Parameters
        ----------
        other : Float, ComplexFloat, int, float, complex or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    def __rtruediv__(self, other: ComplexFloat | Float | int | float | complex | Decimal) -> ComplexFloat:
        """Return other / self with accuracy tracking; complex operands produce ComplexFloat. A zero divisor raises ZeroDivisionError.

        Parameters
        ----------
        other : Float, ComplexFloat, int, float, complex or Decimal
            Numeric operand. Existing arbitrary-precision scalars retain their
            precision; native numbers are converted at the receiver's precision.
        """
    def asin(self) -> ComplexFloat:
        """Return the principal complex inverse sine; signed zero selects the side of a real-axis branch cut."""
    def acos(self) -> ComplexFloat:
        """Return the principal complex inverse cosine; signed zero selects the side of a real-axis branch cut."""
    def atan(self) -> ComplexFloat:
        """Return the principal complex inverse tangent."""
    def sinh(self) -> ComplexFloat:
        """Return the hyperbolic sine with accuracy tracking."""
    def cosh(self) -> ComplexFloat:
        """Return the hyperbolic cosine with accuracy tracking."""
    def tanh(self) -> ComplexFloat:
        """Return the hyperbolic tangent with accuracy tracking."""
    def sech(self) -> ComplexFloat:
        """Return the reciprocal hyperbolic cosine without overflowing an intermediate cosh."""
    def csch(self) -> ComplexFloat:
        """Return the reciprocal hyperbolic sine, retaining accuracy near zero and at infinity."""
    def asinh(self) -> ComplexFloat:
        """Return the principal complex inverse hyperbolic sine."""
    def acosh(self) -> ComplexFloat:
        """Return the principal complex inverse hyperbolic cosine."""
    def atanh(self) -> ComplexFloat:
        """Return the principal complex inverse hyperbolic tangent."""
    def tan(self) -> ComplexFloat:
        """Return the tangent, with the argument in radians."""
    @staticmethod
    def pi(*, precision: int | None = None, decimal_digits: int | None = None) -> ComplexFloat:
        """Construct pi with precision in bits or decimal_digits (default: 53 bits). Complex results have zero imaginary part.

        Parameters
        ----------
        precision : int, optional
            Positive working precision in bits. Mutually exclusive with
            decimal_digits. If neither option is supplied, use 53 bits. Applies to
            both components.
        decimal_digits : int, optional
            Positive decimal working precision, converted to ceil(decimal_digits *
            log2(10)) bits. Mutually exclusive with precision. If neither option is
            supplied, use 53 bits. Applies to both components.
        """
    @staticmethod
    def e(*, precision: int | None = None, decimal_digits: int | None = None) -> ComplexFloat:
        """Construct Euler's number e with precision in bits or decimal_digits (default: 53 bits). Complex results have zero imaginary part.

        Parameters
        ----------
        precision : int, optional
            Positive working precision in bits. Mutually exclusive with
            decimal_digits. If neither option is supplied, use 53 bits. Applies to
            both components.
        decimal_digits : int, optional
            Positive decimal working precision, converted to ceil(decimal_digits *
            log2(10)) bits. Mutually exclusive with precision. If neither option is
            supplied, use 53 bits. Applies to both components.
        """
    @staticmethod
    def euler(*, precision: int | None = None, decimal_digits: int | None = None) -> ComplexFloat:
        """Construct the Euler-Mascheroni constant with precision in bits or decimal_digits (default: 53 bits). Complex results have zero imaginary part.

        Parameters
        ----------
        precision : int, optional
            Positive working precision in bits. Mutually exclusive with
            decimal_digits. If neither option is supplied, use 53 bits. Applies to
            both components.
        decimal_digits : int, optional
            Positive decimal working precision, converted to ceil(decimal_digits *
            log2(10)) bits. Mutually exclusive with precision. If neither option is
            supplied, use 53 bits. Applies to both components.
        """
    @staticmethod
    def euler_gamma(*, precision: int | None = None, decimal_digits: int | None = None) -> ComplexFloat:
        """Alias for euler(), the Euler-Mascheroni constant; precision defaults to 53 bits.

        Parameters
        ----------
        precision : int, optional
            Positive working precision in bits. Mutually exclusive with
            decimal_digits. If neither option is supplied, use 53 bits. Applies to
            both components.
        decimal_digits : int, optional
            Positive decimal working precision, converted to ceil(decimal_digits *
            log2(10)) bits. Mutually exclusive with precision. If neither option is
            supplied, use 53 bits. Applies to both components.
        """
    @staticmethod
    def phi(*, precision: int | None = None, decimal_digits: int | None = None) -> ComplexFloat:
        """Construct the golden ratio (1+sqrt(5))/2 with precision in bits or decimal_digits (default: 53 bits). Complex results have zero imaginary part.

        Parameters
        ----------
        precision : int, optional
            Positive working precision in bits. Mutually exclusive with
            decimal_digits. If neither option is supplied, use 53 bits. Applies to
            both components.
        decimal_digits : int, optional
            Positive decimal working precision, converted to ceil(decimal_digits *
            log2(10)) bits. Mutually exclusive with precision. If neither option is
            supplied, use 53 bits. Applies to both components.
        """
    @staticmethod
    def new_zero(*, precision: int | None = None, decimal_digits: int | None = None) -> ComplexFloat:
        """Construct zero with precision in bits or decimal_digits (default: 53 bits). Use zero() to retain instance precision.

        Parameters
        ----------
        precision : int, optional
            Positive working precision in bits. Mutually exclusive with
            decimal_digits. If neither option is supplied, use 53 bits. Applies to
            both components.
        decimal_digits : int, optional
            Positive decimal working precision, converted to ceil(decimal_digits *
            log2(10)) bits. Mutually exclusive with precision. If neither option is
            supplied, use 53 bits. Applies to both components.
        """
    @staticmethod
    def new_one(*, precision: int | None = None, decimal_digits: int | None = None) -> ComplexFloat:
        """Construct one with precision in bits or decimal_digits (default: 53 bits). Use one() to retain instance precision.

        Parameters
        ----------
        precision : int, optional
            Positive working precision in bits. Mutually exclusive with
            decimal_digits. If neither option is supplied, use 53 bits. Applies to
            both components.
        decimal_digits : int, optional
            Positive decimal working precision, converted to ceil(decimal_digits *
            log2(10)) bits. Mutually exclusive with precision. If neither option is
            supplied, use 53 bits. Applies to both components.
        """
    @staticmethod
    def i(*, precision: int | None = None, decimal_digits: int | None = None) -> ComplexFloat:
        """Construct the imaginary unit 0+1j with precision in bits or decimal_digits (default: 53 bits).

        Parameters
        ----------
        precision : int, optional
            Positive working precision in bits. Mutually exclusive with
            decimal_digits. If neither option is supplied, use 53 bits. Applies to
            both components.
        decimal_digits : int, optional
            Positive decimal working precision, converted to ceil(decimal_digits *
            log2(10)) bits. Mutually exclusive with precision. If neither option is
            supplied, use 53 bits. Applies to both components.
        """
    @staticmethod
    def from_ratio(numerator: int, denominator: int, *, precision: int | None = None, decimal_digits: int | None = None) -> ComplexFloat:
        """Construct numerator / denominator from two Python integers.

        Specify precision in bits or decimal_digits, never both; the default is
        53 bits. The rational is rounded directly without conversion through a
        native float. A zero denominator raises ZeroDivisionError.

        Examples
        --------
        >>> Float.from_ratio(1, 8, precision=100).to_decimal()
        Decimal('0.125')

        Parameters
        ----------
        numerator : int
            Numerator of the rational value; accepts arbitrary-sized Python
            integers.
        denominator : int
            Nonzero denominator of the rational value; either sign is accepted.
        precision : int, optional
            Positive working precision in bits. Mutually exclusive with
            decimal_digits. If neither option is supplied, use 53 bits. Applies to
            both components.
        decimal_digits : int, optional
            Positive decimal working precision, converted to ceil(decimal_digits *
            log2(10)) bits. Mutually exclusive with precision. If neither option is
            supplied, use 53 bits. Applies to both components.
        """
    def conj(self) -> ComplexFloat:
        """Alias for conjugate()."""
    def neg(self) -> ComplexFloat:
        """Return the additive inverse, equivalent to -self."""
    def zero(self) -> ComplexFloat:
        """Return zero at this value's precision, preserving component precisions."""
    def one(self) -> ComplexFloat:
        """Return one at this value's precision, preserving component precisions."""
    def nan(self) -> ComplexFloat:
        """Return NaN at this value's precision; both complex components become NaN."""
    def inv(self) -> ComplexFloat:
        """Return 1/self. Zero raises ZeroDivisionError."""
    def norm(self) -> Float:
        """Return the magnitude as a real Float, equivalent to abs(self)."""
    def hypot(self, other: Float | int | float | Decimal | ComplexFloat | complex) -> Float:
        """Return sqrt(abs(self)**2 + abs(other)**2) as a real Float, using scaled arithmetic.

        Parameters
        ----------
        other : Float, int, float, Decimal, ComplexFloat, complex
            Second coordinate. Native numbers use this value's precision;
            existing arbitrary-precision scalars retain their precision.
        """
    def is_zero(self) -> bool:
        """Return whether the value is zero; signed zero also counts as zero."""
    def is_one(self) -> bool:
        """Return whether the value equals one (1+0j for ComplexFloat)."""
    def is_fully_zero(self) -> bool:
        """Return whether the value is exactly zero in every component."""
    def fixed_precision(self) -> bool:
        """Return False: arithmetic dynamically tracks precision for these scalar types."""
    def get_precision(self) -> int:
        """Return the working precision in bits; alias for the precision property."""
    def get_epsilon(self) -> float:
        """Return 2**(-precision) as a native float. Very high precision can underflow to zero."""
    def from_usize(self, value: int) -> ComplexFloat:
        """Convert a nonnegative platform-sized integer at this value's precision. Out-of-range inputs raise OverflowError.

        Parameters
        ----------
        value : int
            Integer in [0, 2**pointer_bits-1] to convert.
        """
    def from_i64(self, value: int) -> ComplexFloat:
        """Convert a signed 64-bit integer at this value's precision. Out-of-range inputs raise OverflowError.

        Parameters
        ----------
        value : int
            Integer in [-2**63, 2**63-1] to convert.
        """
    def from_rational(self, numerator: int, denominator: int) -> ComplexFloat:
        """Convert numerator / denominator at this value's precision. Both inputs must be Python integers; zero denominator raises ZeroDivisionError.

        Parameters
        ----------
        numerator : int
            Numerator of the rational value; accepts arbitrary-sized Python
            integers.
        denominator : int
            Nonzero denominator of the rational value; either sign is accepted.
        """
    def sample_unit(self, rng: Any = None) -> ComplexFloat:
        """Sample uniformly from [0, 1) using the full working precision.

        rng must supply getrandbits(bits); omitted or None uses Python's random
        module. Pass random.Random(seed) for reproducibility. Complex samples have
        zero imaginary part and preserve the receiver's component precisions.

        Parameters
        ----------
        rng : object, optional
            Random generator with a getrandbits(bits) method returning an integer in
            [0, 2**bits). Omitted or None uses Python's random module; use
            random.Random(seed) for reproducible samples.
        """
    def set_from(self, other: ComplexFloat | Float | int | float | str | Decimal | complex | tuple[Float | int | float | str | Decimal, Float | int | float | str | Decimal]) -> ComplexFloat:
        """Return a new value converted from other, with precision inferred as in the constructor.

        Parameters
        ----------
        other : Float, ComplexFloat, int, float, complex, str, Decimal or tuple
            Value to copy or convert using constructor precision inference.
            A tuple supplies (real, imag).
        """
    def pow(self, exponent: int) -> ComplexFloat:
        """Raise to an unsigned 64-bit integer exponent. Negative or out-of-range exponents raise OverflowError; use ** for signed integer powers.

        Parameters
        ----------
        exponent : int
            Unsigned exponent in [0, 2**64-1]; zero returns one, including for a
            zero base.
        """
    def powf(self, exponent: Float | int | float | Decimal | ComplexFloat | complex) -> ComplexFloat:
        """Raise to a real or complex numeric exponent on the principal branch. Zero to a negative-real or non-real exponent raises ZeroDivisionError.

        Parameters
        ----------
        exponent : Float, ComplexFloat, int, float, complex or Decimal
            Numeric exponent. Use ** for signed integer powers. Non-integer powers
            use the principal complex branch.
        """
    def atan2(self, x: Float | int | float | Decimal | ComplexFloat | complex) -> ComplexFloat:
        """Return atan(self/x) for complex arguments; two real arguments use the usual quadrant-aware atan2. A zero complex denominator raises ZeroDivisionError.

        Parameters
        ----------
        x : Float, ComplexFloat, int, float, complex or Decimal
            Horizontal coordinate; self is the vertical coordinate in atan2(self,
            x). For non-real arguments, this is the divisor in atan(self/x).
        """
    def mul_add(self, a: Float | int | float | Decimal | ComplexFloat | complex, b: Float | int | float | Decimal | ComplexFloat | complex) -> ComplexFloat:
        """Return self*a+b with accuracy tracking, rounding the multiplication and addition separately.

        Parameters
        ----------
        a : Float, ComplexFloat, int, float, complex or Decimal
            Multiplier in self*a+b.
        b : Float, ComplexFloat, int, float, complex or Decimal
            Addend in self*a+b.
        """


def use_custom_logger() -> None:
    """
    Enable logging using Python's logging module instead of using the default logging.
    This is useful when using Symbolica in a Jupyter notebook or other environments
    where stdout is not easily accessible.

    This function must be called before any Symbolica logging events are emitted.
    """

def get_namespace() -> str:
    """
    Get the Symbolica namespace for the calling module. Use `set_namespace` to set a namespace.
    """

def set_namespace(namespace: str) -> None:
    """
    Set the Symbolica namespace for the calling module.
    All subsequently created symbols in the calling module will be defined within this namespace.

    This function sets the `SYMBOLICA_NAMESPACE` variable in the global scope of the calling module.

    Parameters
    ----------
    namespace: str
        The namespace to set for subsequently created symbols.
    """

def set_mathml_font_size(size: float | None) -> None:
    """
    Set the font size of all MathML output, in CSS pixels.

    Applies to outputs displayed afterwards, unless they set their own `font_size`.
    `None` restores the default of 21 pixels, which a notebook may also override
    with the CSS custom property `--symbolica-math-font-size`.

    Examples
    --------
    >>> from symbolica import *
    >>> set_mathml_font_size(16)
    >>> E('x^2 + y')  # displayed at 16 pixels in a notebook

    Parameters
    ----------
    size: float | None
        The font size in CSS pixels, between 1 and 1000, or `None` for the default.
    """

def get_mathml_font_size() -> float | None:
    """
    Get the font size of MathML output in CSS pixels, set with `set_mathml_font_size`,
    or `None` for the default.
    """

def set_library_key(key: str) -> None:
    """
    Set the Symbolica library key for this Python package.

    Obtaining and using a library key requires a separate agreement with Symbolica.
    Contact license@symbolica.io to arrange one. Possessing a copied or stolen key
    does not authorize its use, even if Symbolica accepts it.

    Call this from your package during import, before using Symbolica. It lets users run
    your library without their own Symbolica license; it does not license their other code.
    The key must be issued for your package.

    If the key has expired, an internet connection and an active subscription are required.
    Renew the key when prompted to keep your library usable offline.

    Parameters
    ----------
    key: str
        The Symbolica library key issued for your package.
    """

def get_version() -> str:
    """
    Get the current Symbolica version.
    """

def is_licensed() -> bool:
    """
    Check if the current Symbolica instance has a valid license key set.
    """

def set_license_key(key: str) -> None:
    """
    Set the Symbolica license key for this computer. Can only be called before calling any other Symbolica functions
    and before importing any community modules.

    Parameters
    ----------
    key: str
        The license key to register for this machine.
    """

def request_hobbyist_license(name: str, email: str) -> None:
    """
    Request a key for **non-professional** use for the user `name`, that will be sent to the e-mail address `email`.

    Parameters
    ----------
    name: str
        The name of the user.
    email: str
        The email address that should receive the license.
    """

def request_trial_license(name: str, email: str, company: str) -> None:
    """
    Request a key for a trial license for the user `name` working at `company`, that will be sent to the e-mail address `email`.

    Parameters
    ----------
    name: str
        The name of the user.
    email: str
        The email address that should receive the license.
    company: str
        The company of the user.
    """

def request_sublicense(name: str, email: str, company: str, super_licence: str) -> None:
    """
    Request a sublicense key for the user `name` working at `company` that has the site-wide license `super_license`.
    The key will be sent to the e-mail address `email`.

    Parameters
    ----------
    name: str
        The name of the sublicense user.
    email: str
        The email address that should receive the sublicense.
    company: str
        The company of the sublicense user.
    super_licence: str
        The parent site-wide license key.
    """

def get_license_key(email: str) -> str:
    """
    Get the license key for the account registered with the provided email address.

    Parameters
    ----------
    email: str
        The email address of the licensed account.
    """

@overload
def S(
    name: str,
    /,
    *,
    is_symmetric: bool | None = None,
    is_antisymmetric: bool | None = None,
    is_cyclesymmetric: bool | None = None,
    is_linear: bool | None = None,
    is_flat: bool | None = None,
    is_scalar: bool | None = None,
    is_real: bool | None = None,
    is_integer: bool | None = None,
    is_positive: bool | None = None,
    tags: Sequence[str] | None = None,
    aliases: Sequence[str] | None = None,
    normalization: Transformer | Callable[[Expression], Expression] | None = None,
    print: Print | Callable[..., str | Print | None] | dict[str, str] | dict[PrintMode, str] | dict[str | PrintMode, str] | None = None,
    derivative: Callable[[Expression, int], Expression] | None = None,
    series: Callable[[Sequence[Series]], tuple[Expression, Expression] | None]
    | None = None,
    eval: dict[str, Any] | None = None,
    data: str
    | int
    | Expression
    | bytes
    | list[Any]
    | dict[str | int | Expression, Any]
    | None = None,
) -> Expression:
    """
    Create new symbols from `names`. Symbols can have attributes,
    such as symmetries. If no attributes
    are specified and the symbol was previously defined, the attributes are inherited.
    Once attributes are defined on a symbol, they cannot be redefined later.

    Examples
    --------
    Define a regular symbol and use it as a variable:
    >>> x = S('x')
    >>> e = x**2 + 5
    >>> print(e)  # x**2 + 5

    Define a regular symbol and use it as a function:
    >>> f = S('f')
    >>> e = f(1,2)
    >>> print(e)  # f(1,2)

    Define a symmetric function:
    >>> f = S('f', is_symmetric=True)
    >>> e = f(2,1)
    >>> print(e)  # f(1,2)

    Display vectors with numeric subscripts and a symmetric, linear dot product.
    >>> from symbolica import Print, S
    >>> p = S("p", print=Print.text("p", style="bold").subscript(Print.arg(0)))
    >>> dot = S("dot", is_symmetric=True, is_linear=True, print=Print.infix("·"))
    >>> dot(p(1), p(2)).format()
    '𝐩₁·𝐩₂'
    >>> dot(p(1) + p(2), p(3)).format()
    '𝐩₁·𝐩₃+𝐩₂·𝐩₃'

    Define a custom normalization function:
    >>> e = S('real_log', normalization=T().replace(E("x_(exp(x1_))"), E("x1_")))
    >>> E("real_log(exp(x)) + real_log(5)")

    Define a custom derivative function:
    >>> tag = S('tag', derivative=lambda f, index: f)
    >>> x = S('x')
    >>> tag(3, x).derivative(x)

    Define a custom series function that returns the principal part and the regular part,
    or `None` if a standard construction through the derivative can be used:
    >>> def inv_series(args: Sequence[Series]) -> tuple[Expression, Expression] | None:
    >>>     return (N(0), args[0].pow(-1).to_expression())
    >>>
    >>> t = S('t')
    >>> inv = S('inv', series=inv_series)

    Define a function with a custom evaluation:
    >>> cosh = S(
    >>>     "my_cosh",
    >>>     eval={
    >>>         "float": lambda args: math.cosh(args[0]),
    >>>         "complex": lambda args: cmath.cosh(args[0]),
    >>>         "cpp": "template<typename T> T python_my_cosh(T a) { return std::cosh(a); }",
    >>>     },
    >>> )

    Add custom data to a symbol:
    >>> x = S('x', data={'my_tag': 'my_value'})
    >>> r = x.get_symbol_data('my_tag')s

    Parameters
    ----------
    name : str
        The name of the symbol
    is_symmetric : bool | None
        Set to true if the symbol is symmetric.
    is_antisymmetric : bool | None
        Set to true if the symbol is antisymmetric.
    is_cyclesymmetric : bool | None
        Set to true if the symbol is cyclesymmetric.
    is_linear : bool | None
        Set to true if the symbol is linear.
    is_flat : bool | None
        Set to true if the symbol is flat (associative). A flat function removes nesting.
    is_scalar : bool | None
        Set to true if the symbol is a scalar. It will be moved out of linear functions.
    is_real : bool | None
        Set to true if the symbol is a real number.
    is_integer : bool | None
        Set to true if the symbol is an integer.
    is_positive : bool | None
        Set to true if the symbol is a positive number.
    tags: Sequence[str] | None = None
        A list of tags to associate with the symbol.
    aliases: Sequence[str] | None = None
        A list of aliases to associate with the symbol.
    normalization : Transformer | None
        A transformer that is called after every normalization. Note that the symbol
        name cannot be used in the transformer as this will lead to a definition of the
        symbol. Use a wildcard with the same attributes instead.
    print : Print | Callable[..., str | Print | None] | dict[str | PrintMode, str] | None:
        Pass a `Print` template, even for an existing symbol, or a function receiving the variable or call as its first argument.
        Return a `Print` template for pageable arguments, `None` for default printing, or a verbatim string.
        Use `def printer(atom, ctx)` to receive a PrintContext, or `def printer(atom, **options)` for formatting keywords.
        Alternatively, provide a dictionary mapping mode names (case-insensitive strings
        or `PrintMode` values) to strings, e.g. `{'latex': r'\\overline{a}', PrintMode.Typst: '#overline(a)'}`.
        Values replace the entire variable or function call verbatim. Missing modes use default printing.
        The dictionary is copied when the symbol is defined; duplicate modes are rejected.
    derivative: Callable[[Expression, int], Expression] | None:
        A function that is called when computing the derivative of a function in a given argument.
    series: Callable[[Sequence[Series]], tuple[Expression, Expression] | None] | None:
        A function that is called for custom series expansion. It receives the argument series and can return
        the singular factor and regularized expression, or `None` to use the default series expansion.
    eval: dict[str, Any] | None:
        Numeric evaluation function(s). The dictionary may contain:
        - `tag_count: int`: the number of leading symbolic tag arguments.
        - `cpp: str`: a C++ function definition inserted into exported C++ code for this symbol.

        For arbitrary precision evaluation of constant functions, register a function that
        maps the tags and the requested decimal precision to a number:
        - `constant`: (Sequence[Expression], int) -> Float | ComplexFloat | Decimal | float | complex | tuple[Decimal, Decimal]

        Evaluators for non-constant functions when `tag_count = 0`:
        - `float`: Sequence[float] -> float
        - `complex`: Sequence[complex] -> complex
        - `decimal`: Sequence[Float] -> Float
        - `decimal_complex`: Sequence[ComplexFloat] -> ComplexFloat

        Evaluators for non-constant functions when `tag_count > 0` are generators:
        - `float`: Sequence[Expression] -> (Sequence[float] -> float)
        - `complex`: Sequence[Expression] -> (Sequence[complex] -> complex)
        - `decimal`: Sequence[Expression] -> (Sequence[Float] -> Float)
        - `decimal_complex`: Sequence[Expression] -> (Sequence[ComplexFloat] -> ComplexFloat)
    data: str | int | Expression | bytes | list | dict | None = None
        Custom user data to associate with the symbol.
    """

@overload
def S(
    name0: str,
    name1: str,
    /,
    *names: str,
    is_symmetric: bool | None = None,
    is_antisymmetric: bool | None = None,
    is_cyclesymmetric: bool | None = None,
    is_linear: bool | None = None,
    is_flat: bool | None = None,
    is_scalar: bool | None = None,
    is_real: bool | None = None,
    is_integer: bool | None = None,
    is_positive: bool | None = None,
    tags: Sequence[str] | None = None,
    aliases: Sequence[str] | None = None,
    normalization: Transformer | Callable[[Expression], Expression] | None = None,
    print: Print | Callable[..., str | Print | None] | dict[str, str] | dict[PrintMode, str] | dict[str | PrintMode, str] | None = None,
    derivative: Callable[[Expression, int], Expression] | None = None,
    series: Callable[[Sequence[Series]], tuple[Expression, Expression] | None]
    | None = None,
    eval: dict[str, Any] | None = None,
    data: str
    | int
    | Expression
    | bytes
    | list[Any]
    | dict[str | int | Expression, Any]
    | None = None,
) -> list[Expression]:
    """
    Create new symbols from `names`. Symbols can have attributes,
    such as symmetries. If no attributes
    are specified and the symbol was previously defined, the attributes are inherited.
    Once attributes are defined on a symbol, they cannot be redefined later.

    Examples
    --------
    Define two regular symbols:
    >>> x, y = S('x', 'y')

    Define two symmetric functions:
    >>> f, g = S('f', 'g', is_symmetric=True)
    >>> e = f(2,1)
    >>> print(e)  # f(1,2)

    Parameters
    ----------
    names : str
        The names of the symbols.
    is_symmetric : bool | None
        Set to true if the symbol is symmetric.
    is_antisymmetric : bool | None
        Set to true if the symbol is antisymmetric.
    is_cyclesymmetric : bool | None
        Set to true if the symbol is cyclesymmetric.
    is_linear : bool | None
        Set to true if the symbol is multilinear.
    is_flat : bool | None
        Set to true if the symbol is flat (associative).
    is_scalar : bool | None
        Set to true if the symbol is a scalar. It will be moved out of linear functions.
    is_real : bool | None
        Set to true if the symbol is a real number.
    is_integer : bool | None
        Set to true if the symbol is an integer.
    is_positive : bool | None
        Set to true if the symbol is a positive number.
    tags: Sequence[str] | None = None
        A list of tags to associate with the symbol.
    """

def N(
    num: int | float | complex | str | Float | ComplexFloat | Decimal, relative_error: float | None = None
) -> Expression:
    """
    Create a new Symbolica number from an int, a float, or a string.
    A floating point number is kept as a float with the same precision as the input,
    but it can also be converted to the smallest rational number given a `relative_error`.

    Examples
    --------
    >>> e = N(1) / 2
    >>> print(e)  # 1/2

    >>> print(N(1/3))
    >>> print(N(0.33, 0.1))
    >>> print(N('0.333`3'))
    >>> print(N(Decimal('0.1234')))
    3.3333333333333331e-1
    1/3
    3.33e-1
    1.2340e-1

    Parameters
    ----------
    num: int | float | complex | str | Float | ComplexFloat | Decimal
        The value to convert into a Symbolica number.
    relative_error: float | None
        The maximum relative error used when converting floating-point input to a rational number.
    """

def E(
    input: str,
    mode: ParseMode = ParseMode.Symbolica,
    default_namespace: str | None = None,
) -> Expression:
    """
    Parse a Symbolica expression from a string.

    Examples
    --------
    >>> e = E('x^2+y+y*4')
    >>> print(e) # x^2+5*y

    Parse a Mathematica expression:
    >>> e = E('Cos[test`x] (2 + 3 I)', mode=ParseMode.Mathematica)
    >>> print(e) # cos(test::x)(2+3i)

    Parameters
    ----------
    input: str
        An input string. UTF-8 characters are allowed.
    mode: ParseMode
        The parsing mode. Use `ParseMode.Mathematica` to parse Mathematica expressions.
    default_namespace: str | None
        The namespace assumed for unqualified symbols during parsing.

    Raises
    ------
    ValueError
        If the input is not a valid expression.
    """

def T() -> Transformer:
    """
    Create a new transformer that maps an expression.
    """

@overload
def P(
    poly: str,
    default_namespace: str | None = None,
    vars: Sequence[Expression] | None = None,
) -> Polynomial:
    """
    Parse a string a polynomial, optionally, with the variable ordering specified in `vars`.
    All non-polynomial parts will be converted to new, independent variables.

    Parameters
    ----------
    poly: str
        The polynomial expression to parse.
    default_namespace: str | None
        The namespace assumed for unqualified symbols during parsing.
    vars: Sequence[Expression] | None
        The variables to treat as polynomial variables, in the given order.
    """

@overload
def P(
    poly: str,
    minimal_poly: Polynomial,
    default_namespace: str | None = None,
    vars: Sequence[Expression] | None = None,
) -> NumberFieldPolynomial:
    """
    Parse string to a polynomial, optionally, with the variables and the ordering specified in `vars`.
    All non-polynomial elements will be converted to new independent variables.

    The coefficients will be converted to a number field with the minimal polynomial `minimal_poly`.
    The minimal polynomial must be a monic, irreducible univariate polynomial.

    Parameters
    ----------
    poly: str
        The polynomial expression to parse.
    minimal_poly: Polynomial
        The minimal polynomial that defines the algebraic extension.
    default_namespace: str | None
        The namespace assumed for unqualified symbols during parsing.
    vars: Sequence[Expression] | None
        The variables to treat as polynomial variables, in the given order.
    """

@overload
def P(
    poly: str,
    modulus: int,
    default_namespace: str | None = None,
    power: tuple[int, Expression] | None = None,
    minimal_poly: Polynomial | None = None,
    vars: Sequence[Expression] | None = None,
) -> FiniteFieldPolynomial:
    """
    Parse a string to a polynomial, optionally, with the variables and the ordering specified in `vars`.
    All non-polynomial elements will be converted to new independent variables.

    The coefficients will be converted to finite field elements modulo `modulus`.
    If on top a `power` is provided, for example `(2, a)`, the polynomial will be converted to the Galois field
    `GF(modulus^2)` where `a` is the variable of the minimal polynomial of the field.

    If a `minimal_poly` is provided, the Galois field will be created with `minimal_poly` as the minimal polynomial.

    Parameters
    ----------
    poly: str
        The polynomial expression to parse.
    modulus: int
        The modulus that defines the finite field.
    default_namespace: str | None
        The namespace assumed for unqualified symbols during parsing.
    power: tuple[int, Expression] | None
        The extension degree and generator that define the finite field.
    minimal_poly: Polynomial | None
        The minimal polynomial that defines the algebraic extension.
    vars: Sequence[Expression] | None
        The variables to treat as polynomial variables, in the given order.
    """

class AtomType(Enum):
    """Specifies the type of the atom."""

    Num = 1
    """The expression is a number."""
    Var = 2
    """The expression is a variable."""
    Fn = 3
    """The expression is a function."""
    Add = 4
    """The expression is a sum."""
    Mul = 5
    """The expression is a product."""
    Pow = 6
    """The expression is a power."""

class SymbolAttribute(Enum):
    """Specifies the attributes of a symbol."""

    Symmetric = (1,)
    """ The function is symmetric. """
    Antisymmetric = (2,)
    """ The function is antisymmetric."""
    Cyclesymmetric = (3,)
    """ The function is cyclesymmetric."""
    Linear = (4,)
    """The function is linear."""
    Scalar = (5,)
    """The symbol represents a scalar. It will be moved out of linear functions."""
    Real = (6,)
    """The symbol represents a real number."""
    Integer = (7,)
    """The symbol represents an integer."""
    Positive = (8,)
    """The symbol represents a positive number."""
    Flat = (9,)
    """The function is flat (associative)."""

class AtomTree:
    """
    A Python representation of a Symbolica expression.
    The type of the atom is provided in `atom_type`.

    The `head` contains the string representation of:
    - a number if the type is `Num`
    - the variable if the type is `Var`
    - the function name if the type is `Fn`
    - otherwise it is `None`.

    The tail contains the child atoms:
    - the summand for type `Add`
    - the factors for type `Mul`
    - the base and exponent for type `Pow`
    - the function arguments for type `Fn`
    """

    atom_type: AtomType
    """ The type of this atom."""
    head: str | None
    """The string data of this atom."""
    tail: list[AtomTree]
    """The list of child atoms of this atom."""

class ParseMode(Enum):
    """Specifies the parse mode."""

    Symbolica = 1
    """Parse using Symbolica notation."""
    Mathematica = 2
    """Parse using Mathematica notation."""

class SolveDomain(Enum):
    """A domain supported by the exact equation solver."""

    Integers = 1
    Rationals = 2
    Reals = 3
    Complexes = 4

Integers: SolveDomain
Rationals: SolveDomain
Reals: SolveDomain
Complexes: SolveDomain

class SolveError(ValueError):
    """Base exception for invalid solve requests or failures to obtain the requested result."""

class UnsupportedProblem(SolveError):
    """The equations require a solving method that is not supported."""

class IncompleteCoverage(SolveError):
    """The requested conclusion cannot be established for all relevant cases."""

class ReconstructionError(RuntimeError):
    """
    A reconstruction of a rational function, a polynomial or a number failed or
    reached a limit.

    Every ReconstructionError that Symbolica raises, or returns as an entry of
    the list of `reconstruct_multiple`, `reconstruct_numbers` or of the
    `finished` entries of `progress`, has two attributes:

    - `kind`: the reason, a str that names the variant of the Rust
      `ReconstructionError`: "probe_limit", "attempt_limit", "time_limit",
      "prime_limit", "bad_prime_limit", "interrupted", "degree_limit", "no_values", "not_a_polynomial", "stopped"
      (by `progress`) or "unusable_prime" (over a finite field).
    - `stats`: for a raised error, the work of the call until it failed, as a
      dict in the form that `return_stats=True` returns, also without
      `return_stats`; None for the entries of a list, whose work is in
      `output_stats`.

    Invalid settings raise ValueError instead, and an exception raised by the
    black box or by either callback is re-raised unchanged.
    """

    kind: Literal[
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
    ] | None
    """
    The reason of the failure: "probe_limit", "attempt_limit", "time_limit",
    "prime_limit", "bad_prime_limit", "interrupted", "degree_limit", "no_values", "not_a_polynomial", "stopped"
    or "unusable_prime". None for an instance that Symbolica did not create.
    """

    stats: dict[str, int | list[int] | list[str] | list[dict[str, int | list[int] | list[str]]]] | None
    """
    The work of the call that raised the error, as `return_stats=True` would
    have returned it with the result, with `output_stats` for the calls that
    reconstruct several functions or numbers. None for an error that is an
    entry of a list of results, or that Symbolica did not create.
    """

class UnusablePrime(Exception):
    """Raised by the black box of a reconstruction when it cannot evaluate the function modulo the current prime at any point, for example because it divides by a number that this prime divides. Over the rationals the reconstruction moves on to the next prime; over a finite field it fails with ReconstructionError."""

class SolutionCondition:
    """A formula or domain restriction under which a solution branch is valid."""

    @property
    def kind(self) -> Literal["formula", "domain_membership"]:
        """The restriction type: ``"formula"`` or ``"domain_membership"``."""
    @property
    def formula(self) -> Condition | None:
        """The symbolic condition, or None for a domain-membership restriction."""
    @property
    def variable(self) -> Expression | None:
        """The variable restricted by a domain-membership condition, otherwise None."""
    @property
    def value(self) -> Expression | None:
        """The expression restricted by a domain-membership condition, otherwise None."""
    @property
    def domain(self) -> SolveDomain | None:
        """The required domain for a domain-membership condition, otherwise None."""
    def __repr__(self) -> str: ...
    def _repr_html_(self) -> str: ...

class Solution:
    """One equality-solution branch: Expression assignments and validity conditions.

    Index or iterate over the mapping to read assigned variables and their values.
    Use ``free_variables()`` for the family's free coordinates and ``variables``
    for all requested unknowns. All assignments hold simultaneously, subject to
    ``conditions()``, which includes the parent set's coverage guard.

    Examples
    --------
    >>> from symbolica import Expression, S
    >>> x, y = S("x", "y")
    >>> branch = Expression.solve(x + y - 1, [x, y])[0]
    >>> branch[x] == 1 - y
    True
    >>> dict(branch) == {x: 1-y}
    True
    >>> branch.free_variables() == [y]
    True
    >>> y in branch
    False
    """
    def as_dict(self) -> dict[Expression, Expression]:
        """Return assigned variables mapped directly to Expressions.

        Use ``free_variables()`` for free coordinates and ``conditions()`` for the
        restrictions under which these assignments are valid.
        """
    @property
    def variables(self) -> list[Expression]:
        """All requested unknowns in coordinate order, including free variables.
        """
    def free_variables(self) -> list[Expression]:
        """Return the unknowns that remain free within this branch.
        """
    def conditions(self) -> list[SolutionCondition]:
        """Return additional conditions that must hold for this branch to be valid.
        """
    @property
    def domain(self) -> SolveDomain:
        """The allowed domain of this branch's unknowns.
        """
    def is_conditional(self) -> bool:
        """Return whether this branch has additional validity conditions.
        """
    def is_point(self) -> bool:
        """Return whether all unknowns have assigned expressions, possibly subject to conditions.
        """
    def dimension(self) -> int | None:
        """Return the number of independent coordinates in this branch, or None if unknown.
        """
    def codimension(self) -> int | None:
        """Return the number of unknowns minus the dimension, or None if unknown.
        """
    def keys(self) -> list[Expression]:
        """Return the assigned variables in coordinate order; free variables are omitted.
        """
    def values(self) -> list[Expression]:
        """Return the assigned Expressions in the same order as ``keys()``.
        """
    def items(self) -> list[tuple[Expression, Expression]]:
        """Return (variable, Expression) pairs, omitting free variables.
        """
    def get(self, variable: Expression) -> Expression | None:
        """Return an assigned Expression, or None for a free or absent variable.

        Parameters
        ----------
        variable: Expression
            Variable whose assignment to retrieve. ``branch[variable]`` raises
            KeyError when the variable is free or absent.
        """
    def __getitem__(self, variable: Expression) -> Expression:
        """Retrieve an assigned Expression; raise KeyError for a free or absent variable.

        Parameters
        ----------
        variable: Expression
            Variable whose assignment to retrieve.
        """
    def __contains__(self, variable: Expression) -> bool:
        """Check whether a variable has an assignment in this branch.

        Parameters
        ----------
        variable: Expression
            Variable to look up; free variables are not mapping keys.
        """
    def __len__(self) -> int:
        """Count assignments, excluding free variables.
        """
    def __iter__(self) -> Iterator[Expression]: ...
    def __repr__(self) -> str: ...
    def __str__(self) -> str: ...
    def _repr_html_(self) -> str: ...
    def _repr_pretty_(self, pretty: Any, cycle: bool) -> None:
        """Display the assignments in IPython.

        Parameters
        ----------
        pretty: object
            IPython's pretty printer.
        cycle: bool
            Whether this object is already being displayed.
        """

class SolutionSet:
    """Exact solutions returned by ``Expression.solve``.

    Iterate or index this set to get Solution branches. Each branch describes
    an alternative: a point, or a family of points with free variables.
    ``len(result)`` counts branches, so a set of length one can still contain
    infinitely many points. Branch order is not guaranteed.

    For a generic result, the assignments apply where ``coverage_guard`` is true.
    Solve again after substituting parameter values outside that guard.
    Use ``dict(result[i])`` or ``result[i].as_dict()`` to extract assignments.
    Use ``branch.free_variables()`` and ``branch.conditions()`` to inspect a
    family's free coordinates and validity restrictions.

    Printing a set shows each branch's assignments and restrictions; notebooks
    display them as aligned equations. A branch with an empty mapping describes
    a family in which all requested variables are free.

    Examples
    --------
    >>> from symbolica import Expression, S, Reals
    >>> x = S("x")
    >>> result = Expression.solve(x.eq(2), [x], domain=Reals)
    >>> print(result)
    [0] {x = 2}
    >>> dict(result[0]) == {x: 2}
    True
    >>> bool(Expression.solve(x**2 + 1, [x], domain=Reals))
    False
    """
    @property
    def variables(self) -> list[Expression]:
        """The unknowns requested in the solve, in the original input order."""
    @property
    def parameters(self) -> list[Expression]:
        """Symbols treated as fixed parameters during the solve."""
    @property
    def domain(self) -> SolveDomain:
        """The solve domain, also used as the default domain of external parameters."""
    @property
    def coverage(self) -> Literal["complete", "generic"]:
        """Whether the represented solutions are complete or generic."""
    @property
    def coverage_guard(self) -> Condition:
        """The condition under which the coverage claim applies."""
    def dimension(self) -> int | None:
        """Return the largest branch dimension for fixed external parameter values.

        A finite nonempty collection of points has dimension zero; a free line
        has dimension one. Returns -1 for a complete empty set, or None if unknown.
        """
    def is_empty(self) -> bool:
        """Return whether there are no solutions.

        Raises IncompleteCoverage if completeness is not established or emptiness
        depends on unresolved branch conditions. ``bool(result)`` is the opposite
        of this check; use ``len(result)`` to count represented branches.
        """
    def __len__(self) -> int: ...
    def __bool__(self) -> bool: ...
    def __getitem__(self, index: int) -> Solution: ...
    def __iter__(self) -> Iterator[Solution]: ...
    def __repr__(self) -> str: ...
    def __str__(self) -> str: ...
    def _repr_html_(self) -> str: ...
    def _repr_pretty_(self, pretty: Any, cycle: bool) -> None:
        """Display assignments using IPython's pretty printer.

        Parameters
        ----------
        pretty: Any
            IPython's pretty printer.
        cycle: bool
            Whether this object is already being displayed.
        """

class Precedence(Enum):
    """Binding strength from weakest to strongest."""

    Lowest = ...
    Relation = ...
    Sum = ...
    Product = ...
    Power = ...
    Atom = ...

class Associativity(Enum):
    """Sides on which equal-precedence operands may omit parentheses."""

    NonAssociative = ...
    Left = ...
    Right = ...
    Both = ...

_MathStyle = Literal["upright", "italic", "bold", "calligraphic", "blackboard", "fraktur"]
_Accent = Literal["hat", "tilde", "bar", "vec", "dot", "ddot", "slashed", "cancel", "overline", "underline"]

class Print:
    """An immutable display template for a variable or function.

    Strings inside a layout are escaped literal text. Select each argument
    at most once. A missing argument restores ordinary printing for the
    whole call. Use Print.arguments() to show all arguments with paging.

    Examples
    --------
    >>> from symbolica import Print, S
    >>> p = S("printDemo::momentum", print=Print.text("p", style="bold").subscript(Print.arg(0)))
    >>> dot = S("printDemo::dot", print=Print.infix("·"))
    >>> print(dot(p(1), p(2)))
    𝐩₁·𝐩₂
    """

    def validate(self) -> None:
        """Check the layout without applying it to an expression. Raise ValueError for
        conflicting argument references or an invalid layout.

        Examples
        --------
        >>> from symbolica import Print
        >>> Print.fraction().validate()

        Parameters
        ----------
        None
        """

    def validate_for(self, expression: Expression) -> None:
        """Check that the layout fits an expression. Raise ValueError for invalid
        layouts or missing arguments, including inside Print.at.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> pair = S("pair")
        >>> Print.fraction().validate_for(pair(1, 2))

        Parameters
        ----------
        expression : Expression
            Variable or call whose arguments the layout will use.
        """

    @staticmethod
    def text(
        text: str,
        style: _MathStyle | Sequence[_MathStyle] | None = None,
    ) -> Print:
        """Create a literal identifier. The renderer escapes special characters for
        each output format.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> f = S("printDemo::velocity", print=Print.text("v", style=("bold", "italic")))
        >>> f.format()
        '𝒗'

        Parameters
        ----------
        text : str
            Label to display.
        style : str | Sequence[str] | None
            Use "upright" or "italic" for shape and at most one of "calligraphic",
            "blackboard" and "fraktur" for the family. A family takes priority over
            shape. Combine "bold" with ordinary, calligraphic or fraktur letters.
            None uses the default lettering.
        """

    @staticmethod
    def map_arg(index: int, transform: Callable[[Print], Print | str]) -> Print:
        """Edit a child's usual layout just for this call. Use Print.at to supply a
        replacement layout instead. A failed edit keeps the original layout unless
        strict printing is enabled.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> p = S("printDemo::p", print=Print.text("p").subscript(Print.arg(0)))
        >>> edit = Print.map_arg(0, lambda child: child.map_base(Print.hat))
        >>> unit = S("printDemo::unitVector", print=edit)
        >>> unit(p(1)).format()
        'hat(p)₁'

        Parameters
        ----------
        index : int
            Zero-based position of the argument to show.
        transform : Callable[[Print], Print | str]
            Function that receives the child's layout. Argument references in the
            result select that child's arguments.
        """

    def map_base(self, transform: Callable[[Print], Print | str]) -> Print:
        """Transform the base beneath the scripts. The original template stays
        unchanged.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> p = Print.text("p").subscript(Print.arg(0))
        >>> S("printDemo::unit", print=p.map_base(Print.hat))(1).format()
        'hat(p)₁'

        Parameters
        ----------
        transform : Callable[[Print], Print | str]
            Function that receives the base and returns its replacement.
        """

    def with_base(self, base: Print | str) -> Print:
        """Replace the base while keeping its scripts, head color and precedence.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> p = Print.text("p").subscript(Print.arg(0))
        >>> S("printDemo::renamed", print=p.with_base("q"))(2).format()
        'q₂'

        Parameters
        ----------
        base : Print | str
            New base for the existing scripts.
        """

    def with_style(self, style: _MathStyle | Sequence[_MathStyle]) -> Print:
        """Change the lettering of a literal base and keep its scripts. Composite bases
        are unchanged.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> p = Print.text("p").subscript(Print.arg(0))
        >>> S("printDemo::bold", print=p.with_style("bold"))(2).format()
        '𝐩₂'

        Parameters
        ----------
        style : str | Sequence[str]
            One style name or a combination such as ("bold", "italic"). See
            Print.text for available styles.
        """

    def with_subscript(self, script: Print | str) -> Print:
        """Set or replace the subscript, keeping any aligned superscript.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> t = Print.text("T").scripts("i", "j")
        >>> S("printDemo::editsub", print=t.with_subscript("k")).format()
        'T_(k)^(j)'

        Parameters
        ----------
        script : Print | str
            New subscript.
        """

    def with_superscript(self, script: Print | str) -> Print:
        """Set or replace the superscript, keeping any aligned subscript.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> t = Print.text("T").scripts("i", "j")
        >>> S("printDemo::editsuper", print=t.with_superscript("k")).format()
        'T_(i)^(k)'

        Parameters
        ----------
        script : Print | str
            New superscript.
        """

    def as_head(self) -> Print:
        """Use the terminal color for function names. Apply this before attaching a
        script to color only the base.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> layout = Print.text("p").as_head().subscript(Print.arg(0))
        >>> p = S("printDemo::head", print=layout)
        >>> p(2).format(color=False)
        'p₂'

        Parameters
        ----------
        None
        """

    def accent(self, kind: _Accent) -> Print:
        """Decorate this fragment, including any scripts already attached. Apply the
        accent first to decorate only the base.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> layout = Print.text("p").accent("hat").subscript(Print.arg(0))
        >>> S("printDemo::axis", print=layout)(1).format()
        'hat(p)₁'

        Parameters
        ----------
        kind : str
            One of "hat", "tilde", "bar", "vec", "dot", "ddot", "slashed", "cancel",
            "overline" or "underline".
        """

    def hat(self) -> Print:
        """Place a hat over the fragment, for example to mark a unit vector.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> f = S("printDemo::hat", print=Print.text("n").hat())
        >>> f.format()
        'hat(n)'

        Parameters
        ----------
        None
        """

    def tilde(self) -> Print:
        """Place a tilde over the fragment, for example to mark a transformed quantity.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> f = S("printDemo::tilde", print=Print.text("f").tilde())
        >>> f.format()
        'tilde(f)'

        Parameters
        ----------
        None
        """

    def bar(self) -> Print:
        """Place a short bar over the fragment. Use Print.overline for a line spanning
        several symbols.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> f = S("printDemo::bar", print=Print.text("z").bar())
        >>> f.format()
        'bar(z)'

        Parameters
        ----------
        None
        """

    def vec(self) -> Print:
        """Mark a vector with a right arrow.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> f = S("printDemo::vec", print=Print.text("v").vec())
        >>> f.format()
        'vec(v)'

        Parameters
        ----------
        None
        """

    def dot(self) -> Print:
        """Place one dot above the fragment, for example for a time derivative. Use
        Print.infix("·") for a dot product.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> f = S("printDemo::dot", print=Print.text("x").dot())
        >>> f.format()
        'dot(x)'

        Parameters
        ----------
        None
        """

    def ddot(self) -> Print:
        """Place two dots above the fragment to denote a second time derivative.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> f = S("printDemo::ddot", print=Print.text("x").ddot())
        >>> f.format()
        'ddot(x)'

        Parameters
        ----------
        None
        """

    def slashed(self) -> Print:
        """Apply Feynman slash notation. LaTeX output requires the slashed package.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> p, q = S("p", "q")
        >>> slash = S("printDemo::slash", is_linear=True, print=Print.arg(0).slashed())
        >>> slash(p + q).format()
        'slashed(p)+slashed(q)'

        Parameters
        ----------
        None
        """

    def cancel(self) -> Print:
        """Strike through the fragment. LaTeX output requires the cancel package.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> f = S("printDemo::cancel", print=Print.text("x").cancel())
        >>> f.format()
        'cancel(x)'

        Parameters
        ----------
        None
        """

    def overline(self) -> Print:
        """Draw a line across the full width of the fragment.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> f = S("printDemo::overline", print=Print.text("AB").overline())
        >>> f.format()
        'overline(AB)'

        Parameters
        ----------
        None
        """

    def underline(self) -> Print:
        """Underline the full width of the fragment.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> f = S("printDemo::underline", print=Print.text("AB").underline())
        >>> f.format()
        'underline(AB)'

        Parameters
        ----------
        None
        """

    @staticmethod
    def raw(source: str) -> Print:
        """Insert source verbatim. Only use trusted input intended for the selected
        format. Use Print.text for an escaped label.

        Examples
        --------
        >>> from symbolica import Print, S, PrintMode
        >>> x = S("printDemo::raw", print=Print.raw("<mi>x</mi>"))
        >>> x.format(mode=PrintMode.MathML)
        '<mrow><mi>x</mi></mrow>'

        Parameters
        ----------
        source : str
            Source in the target format, inserted without escaping.
        """

    @staticmethod
    def arg(index: int) -> Print:
        """Show one argument using its own notation. Unselected arguments stay hidden.
        A missing argument restores ordinary printing for the whole call.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> f = S("printDemo::second", print=Print.arg(1))
        >>> f(3, 5, 7).format()
        '5'

        Parameters
        ----------
        index : int
            Zero-based position of the argument to show.
        """

    @staticmethod
    def at(index: int, layout: Print) -> Print:
        """Display an argument with a local layout. Visible descendants keep their
        printers and MathML paths. A missing reference restores ordinary printing
        for the outer call.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> slot = S("slot")
        >>> layout = Print.text("T").superscript(Print.at(0, Print.arg(1)))
        >>> T = S("printDemo::tensorSlot", print=layout)
        >>> T(slot(4, S("mu"))).format()
        'T^(mu)'

        Parameters
        ----------
        index : int
            Zero-based position of the argument to show.
        layout : Print
            Layout whose references select arguments of the chosen child.
        """

    @staticmethod
    def index(argument: int) -> Print:
        """Display nonnegative integers below 2**63 as i, j, …, h, ii, ij, and so on.
        Other values retain their notation. Use Print.arg to keep numeric indices.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> layout = Print.text("p").subscript(Print.index(0))
        >>> p = S("printDemo::indexed", print=layout)
        >>> p(4).format()
        'p_(m)'

        Parameters
        ----------
        argument : int
            Zero-based position of the argument to name.
        """

    @staticmethod
    def infix(
        operator: str, left: Print | str | None = None, right: Print | str | None = None, *,
        precedence: Precedence | None = None,
        associativity: Associativity | None = None,
    ) -> Print:
        """Join two or more arguments with an operator. Supplying either operand
        selects a binary layout. Parentheses follow the binding strength and
        associativity of the operator.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> concat = S("printDemo::concat", print=Print.infix("++"))
        >>> concat(1, 2, 3).format()
        '1++2++3'
        >>> reverse = S("printDemo::reverse", print=Print.infix("/", Print.arg(1), Print.arg(0)))
        >>> reverse(2, 3).format()
        '3/2'

        Parameters
        ----------
        operator : str
            Operator to place between operands.
        left : Print | str | None
            Left operand for a binary layout. Defaults to Print.arg(0).
        right : Print | str | None
            Right operand for a binary layout. Defaults to Print.arg(1).
        precedence : Precedence | None
            Binding strength. Relations, sums and powers are recognized. Other
            operators default to product precedence.
        associativity : Associativity | None
            Sides on which operands of equal precedence may omit parentheses. The
            default groups both sides.
        """

    def in_role(self, name: str) -> Print:
        """Give this layout a name that child printers can test with ctx.has_role.

        Examples
        --------
        >>> layout = Print.arguments().in_role("trace")

        Parameters
        ----------
        name : str
            Application-defined role for this layout and its descendants.
        """
    def with_precedence(self, precedence: Precedence) -> Print:
        """Set the binding strength of the fragment. For an infix operator this also
        controls how its operands are grouped.

        Examples
        --------
        >>> from symbolica import Print, S, Precedence
        >>> layout = Print.infix("⊕").with_precedence(Precedence.Sum)
        >>> add = S("printDemo::add", print=layout)
        >>> dot = S("printDemo::product", print=Print.infix("·"))
        >>> dot(add(1, 2), 3).format()
        '(1⊕2)·3'

        Parameters
        ----------
        precedence : Precedence
            Binding strength used when deciding where to add parentheses.
        """

    @staticmethod
    def fraction(numerator: Print | str | None = None, denominator: Print | str | None = None) -> Print:
        """Display a fraction. The numerator and denominator can be paged independently
        in MathML.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> f = S("printDemo::ratio", print=Print.fraction())
        >>> f(1, 2).format()
        '1/2'

        Parameters
        ----------
        numerator : Print | str | None
            Top of the fraction. Defaults to Print.arg(0).
        denominator : Print | str | None
            Bottom of the fraction. Defaults to Print.arg(1).
        """

    @staticmethod
    def root(radicand: Print | str | None = None, degree: Print | str | None = None) -> Print:
        """Display a square root or a root of a specified degree.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> f = S("printDemo::cubeRoot", print=Print.root(degree="3"))
        >>> f(8).format()
        'root(3,8)'

        Parameters
        ----------
        radicand : Print | str | None
            Expression under the radical. Defaults to Print.arg(0).
        degree : Print | str | None
            Index of the root. None selects a square root.
        """

    @staticmethod
    def arguments() -> Print:
        """Show all arguments with commas and MathML paging. Use Print.args to select a
        range or change the separator.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> f = S("printDemo::list", print=Print.fenced("[", Print.arguments(), "]"))
        >>> f(1, 2, 3).format()
        '[1,2,3]'

        Parameters
        ----------
        None
        """

    @staticmethod
    def args(
        start: int = 0, stop: int | None = None, *,
        separator: Literal["comma", "space", "product"] = "comma",
    ) -> Print:
        """Display a pageable range of arguments. Arguments outside the range can
        appear elsewhere in the layout.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> f = S("printDemo::slice", print=Print.args(1, 3))
        >>> f(1, 2, 3, 4).format()
        '2,3'

        Parameters
        ----------
        start : int
            Zero-based position of the first argument to show.
        stop : int | None
            Exclusive end of the range. None includes all remaining arguments.
        separator : str
            Use "comma", "space" or "product". The renderer chooses spacing and
            multiplication notation.
        """

    @staticmethod
    def factors(start: int = 0, stop: int | None = None) -> Print:
        """Display the selected arguments as a product in their original order. Sums
        are grouped with parentheses.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> x, y, z = S("x", "y", "z")
        >>> chain = S("printDemo::chain", print=Print.factors())
        >>> chain(x + y, z).format()
        '(x+y)·z'

        Parameters
        ----------
        start : int
            Zero-based position of the first argument to show.
        stop : int | None
            Exclusive end of the range. None includes all remaining arguments.
        """

    @staticmethod
    def sequence(parts: Sequence[Print | str]) -> Print:
        """Place fragments next to one another in order, without a separator.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> f = S("printDemo::delta", print=Print.sequence(["Δ", Print.arg(0)]))
        >>> f(S("x")).format()
        'Δx'

        Parameters
        ----------
        parts : Sequence[Print | str]
            Fragments and literal labels to display from left to right.
        """

    @staticmethod
    def fenced(open: str, body: Print | str, close: str) -> Print:
        """Surround a fragment with literal delimiters.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> f = S("printDemo::abs", print=Print.fenced("|", Print.arg(0), "|"))
        >>> f(-3).format()
        '|-3|'

        Parameters
        ----------
        open : str
            Opening delimiter.
        body : Print | str
            Content between the delimiters.
        close : str
            Closing delimiter.
        """

    @staticmethod
    def tensor(base: Print | str, positions: str, *, indices: Sequence[Print | str] | None = None) -> Print:
        """Attach an ordered sequence of upper and lower indices. Use Print.scripts to
        align a lower and an upper index in one column.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> R = S("printDemo::curvature", print=Print.tensor("R", "^___"))
        >>> R(0, 1, 2, 3).format()
        'R⁰₍₁,₂,₃₎'
        >>> layout = Print.tensor("g", "__", indices=[Print.index(0), Print.index(1)])
        >>> S("printDemo::metric", print=layout)(0, 1).format()
        'g_(i,j)'

        Parameters
        ----------
        base : Print | str
            Symbol or layout to annotate.
        positions : str
            One character per index, "^" for upper and "_" for lower.
        indices : Sequence[Print | str] | None
            One layout per position. By default the arguments appear in order with
            their numeric values.
        """

    def scripts(self, lower: Print | str, upper: Print | str) -> Print:
        """Align a subscript and superscript in one column to the right of the base.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> layout = Print.text("T").scripts(lower=Print.arg(0), upper="a")
        >>> S("printDemo::component", print=layout)(2).format()
        'T₂^(a)'

        Parameters
        ----------
        lower : Print | str
            Subscript in the column.
        upper : Print | str
            Superscript in the same column.
        """

    def multiscripts(
        self,
        *,
        left: Sequence[tuple[Print | str | None, Print | str | None]] | None = None,
        right: Sequence[tuple[Print | str | None, Print | str | None]] | None = None,
    ) -> Print:
        """Place columns of scripts on either side of the base. Each column is a
        (lower, upper) pair. Use None for a missing script and supply at least one
        column.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> layout = Print.text("C").multiscripts(
        ...     left=[(Print.arg(0), Print.arg(1))], right=[(None, "+")])
        >>> S("printDemo::carbon", print=layout)(6, 14).format()
        '₆¹⁴C^(+)'

        Parameters
        ----------
        left : Sequence[tuple[Print | str | None, Print | str | None]] | None
            Columns on the left, in left-to-right order.
        right : Sequence[tuple[Print | str | None, Print | str | None]] | None
            Columns on the right, in left-to-right order.
        """

    def subscript(self, script: Print | str) -> Print:
        """Attach a script below the base. Use Print.scripts to align a subscript and a
        superscript in one column.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> layout = Print.text("p").subscript(Print.arg(0))
        >>> p = S("printDemo::subscript", print=layout)
        >>> print(p(2))
        p₂

        Parameters
        ----------
        script : Print | str
            Label or argument to display below the base. Use Print.arg for numbers
            and Print.index for index names.
        """

    def superscript(self, script: Print | str) -> Print:
        """Attach a script above the base. Use Print.scripts to align a subscript and a
        superscript in one column.

        Examples
        --------
        >>> from symbolica import Print, S
        >>> layout = Print.text("p").superscript(Print.arg(0))
        >>> p = S("printDemo::superscript", print=layout)
        >>> p(2).format()
        'p²'

        Parameters
        ----------
        script : Print | str
            Label or argument to display above the base. Use Print.arg for numbers
            and Print.index for index names.
        """

class PrintContext:
    """Position and notation passed to a print callback declared as printer(atom, ctx)."""
    @property
    def mode(self) -> PrintMode: ...
    @property
    def role(self) -> str: ...
    @property
    def depth(self) -> int: ...
    @property
    def script_depth(self) -> int: ...
    @property
    def custom_role(self) -> str | None: ...
    @property
    def accent(self) -> str | None: ...
    @property
    def parent_precedence(self) -> Precedence | None: ...
    @property
    def custom_print_mode(self) -> dict[str, object]: ...
    def is_script(self) -> bool: ...
    def has_accent(self, kind: str) -> bool: ...
    def has_role(self, name: str) -> bool: ...


class PrintMode(Enum):
    """Specifies the print mode."""

    Symbolica = 1
    """Print using Symbolica notation."""
    Latex = 2
    """Print using LaTeX notation."""
    Mathematica = 3
    """Print using Mathematica notation."""
    Sympy = 4
    """Print using Sympy notation."""
    Typst = 5
    """Print using Typst notation."""
    MathML = 6
    """Print a bounded MathML fragment; custom printers return MathML fragments."""

class RootLocation(Enum):
    """Proven location of an isolated root relative to the coordinate axes."""

    Complex = ...
    Real = ...
    Imaginary = ...
    Zero = ...

class Citation:
    """A scientific reference with explanations of its relevance to a computation.

    Fields are read-only. Reasons and description may contain Markdown.
    """

    def __new__(
        cls,
        id: str,
        reference: str,
        bibtex: str,
        *,
        reasons: Sequence[str] = (),
        description: str = "",
        url: str = "",
        relevance: int | None = None,
    ) -> Citation:
        """Create a citation. Relevance is a nonnegative library-defined score."""

    @property
    def id(self) -> str:
        """The stable identity of the citation, preferably a DOI or arXiv ID."""
    @property
    def reference(self) -> str:
        """The human-readable bibliographic reference."""

    @property
    def url(self) -> str:
        """A hyperlink to the work."""

    @property
    def bibtex(self) -> str:
        """The ready-to-export BibTeX entry."""
    @property
    def reasons(self) -> list[str]:
        """The reasons for including this citation, optionally formatted as Markdown."""
    @property
    def description(self) -> str:
        """A description of the citation, optionally formatted as Markdown."""
    @property
    def relevance(self) -> int | None:
        """The relevance score, or None if unknown."""

    def __str__(self) -> str:
        """Display the reference, identifier, URL, description, reasons and known relevance."""

    def __repr__(self) -> str:
        """Return a compact representation suitable for lists of citations."""

    def to_markdown(self, include_bibtex: bool = False) -> str:
        """Return a Markdown report, optionally including a fenced BibTeX entry."""

    def to_bibtex(self) -> str:
        """Return the original BibTeX entry unchanged, ready to write to a .bib file."""

    def _repr_markdown_(self) -> str: ...
    def _repr_html_(self) -> str:
        """Display an HTML report, with description and reasons as escaped text."""
    def _repr_pretty_(self, pretty: Any, cycle: bool) -> None: ...

class MathMLMarker:
    """An omission with an absolute source path and first omitted item offset."""
    path: Sequence[int]
    label: str
    start: int
    def __init__(self, path: Sequence[int], label: str, start: int = 0) -> None: ...
    @staticmethod
    def marker(index: int) -> str:
        """Return MathML for the numbered marker at this index in page.markers."""
        ...

class MathMLPage:
    """Bounded MathML and metadata for the half-open range [start, end)."""
    html: str
    start: int
    end: int
    total: int
    kind: str
    unit: str
    markers: Sequence[MathMLMarker]
    def __init__(self, html: str, start: int, end: int, total: int,
                 kind: str = "Expression", unit: str = "items",
                 markers: Sequence[MathMLMarker] | None = None) -> None: ...

class MathMLPageSource(Protocol):
    def page(self, path: list[int], start: int, size: int, layout: int = 0,
             expansions: Sequence[tuple[list[int], int]] = ()) -> MathMLPage:
        """Render one bounded page. Paths are absolute; expansion paths are relative to path."""
        ...

class MathMLViewer:
    """Shared streaming MathML viewer for Python and PyO3 expression providers.

    Reuses popup pagination, inspection/back, keyboard zoom and notebook display.
    Responsive layouts and in-place expansion are optional source capabilities.
    page() includes the resolved font_size in CSS pixels, or None for the default,
    which a host page may set with the CSS property --symbolica-math-font-size.
    """
    def __init__(self, source: MathMLPageSource, page_size: int = 25, *,
                 layout_count: int = 1, supports_expansion: bool = False,
                 font_size: float | None = None,
                 _automatic_product_preview: bool = False) -> None:
        """Create a viewer. font_size sets the MathML font size in CSS pixels
        (1–1000); None uses set_mathml_font_size, or 21 pixels."""
    def close(self) -> None:
        """Release the retained source, widget and cached pages."""
        ...
    def page(self) -> dict[str, Any]:
        """Return a bounded page and responsive layouts without widget dependencies."""
        ...
    def handle_message(self, message: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
        """Process a frontend request; return (field, payload), or None."""
        ...
    @staticmethod
    def javascript() -> str:
        """Return the pager ES module with a dependency-free mount() export."""
        ...
    def _display_(self) -> Any:
        """Return an interactive marimo pager when available, otherwise static HTML."""
        ...
    def _repr_html_(self) -> str: ...
    def _repr_mimebundle_(self, include: list[str] | None = None,
                         exclude: list[str] | None = None) -> dict[str, Any]: ...

class FormattedOutput:
    """A formatted string with rich notebook display representations."""

    def __init__(
        self, text: str, html: str | None = None, latex: str | None = None
    ) -> None:
        """Create a formatted output object."""

    def __str__(self) -> str:
        """Convert the formatted output into plain text."""

    def __repr__(self) -> str:
        """Convert the formatted output into plain text."""

    def format_plain(self) -> str:
        """Convert the formatted output into plain text."""

    def mathml_viewer(self) -> MathMLViewer | None:
        """Return the underlying viewer without importing notebook packages."""

    def _display_(self) -> Any:
        """Return rich output for marimo notebooks."""

    def _repr_mimebundle_(self, include: list[str] | None = None, exclude: list[str] | None = None) -> dict[str, Any]:
        """Return rich notebook output, including a widget when paginated."""

    def _repr_html_(self) -> str | None:
        """Convert the formatted output into an HTML representation."""

    def _repr_latex_(self) -> str | None:
        """Convert the formatted output into a LaTeX representation."""

    def _repr_pretty_(self, pretty, cycle: bool):
        """Convert the formatted output into a pretty string representation."""

class IntegrationStep:
    """One accepted transformation in a symbolic integration derivation."""

    @property
    def rule(self) -> int | None:
        """The integration rule number, if available."""

    @property
    def depth(self) -> int:
        """The zero-based depth in the recursive integration tree."""

    @property
    def description(self) -> str:
        """A description of the transformation."""

    @property
    def references(self) -> list[str]:
        """Bibliographic references associated with the rule."""

    @property
    def source(self) -> str:
        """The original Rubi rule or pattern used by the integration backend."""

    @property
    def input(self) -> Expression:
        """The integrand to which the rule was applied."""

    @property
    def output(self) -> Expression:
        """The immediate result produced by the rule."""

    def __repr__(self) -> str: ...
    def __str__(self) -> str: ...
    def _repr_html_(self) -> str: ...
    def _repr_latex_(self) -> str: ...
    def _repr_pretty_(self, pretty, cycle: bool) -> None: ...

class Symbol:
    """Built-in Symbolica symbols."""

    E: Expression
    """Euler's number `e`, approximately `2.7182`."""

    PI: Expression
    """The mathematical constant `π`, approximately `3.1415`."""

    EULER_GAMMA: Expression
    """The Euler-Mascheroni constant `γ`, approximately `0.57721`."""

    I: Expression
    """The mathematical constant `i`, where `i^2 = -1`."""

    INFINITY: Expression
    """The number that represents infinity: `∞`."""

    COMPLEX_INFINITY: Expression
    """The number that represents infinity with an unknown complex phase: `∞`."""

    INDETERMINATE: Expression
    """The number that represents indeterminacy: `¿`."""

    COEFF: Expression
    """The built-in function that convert a rational polynomials to a coefficient."""

    COS: Expression
    """The built-in cosine function."""

    SIN: Expression
    """The built-in sine function."""

    EXP: Expression
    """The built-in exponential function."""

    LOG: Expression
    """The built-in logarithm function."""

    SQRT: Expression
    """The built-in square root function."""

    ABS: Expression
    """The built-in absolute value function."""

    CONJ: Expression
    """The built-in complex conjugate function."""

    IF: Expression
    """The built-in function for piecewise-defined expressions. `IF(cond, true_expr, false_expr)` evaluates to `true_expr` if `cond` is non-zero and `false_expr` otherwise."""

    TAN: Expression
    """The built-in tangent function."""

    COT: Expression
    """The built-in cotangent function."""

    SEC: Expression
    """The built-in secant function."""

    CSC: Expression
    """The built-in cosecant function."""

    ASIN: Expression
    """The built-in inverse sine function."""

    ACOS: Expression
    """The built-in inverse cosine function."""

    ATAN: Expression
    """The built-in inverse tangent function."""

    ACOT: Expression
    """The built-in inverse cotangent function."""

    ASEC: Expression
    """The built-in inverse secant function."""

    ACSC: Expression
    """The built-in inverse cosecant function."""

    SINH: Expression
    """The built-in hyperbolic sine function."""

    COSH: Expression
    """The built-in hyperbolic cosine function."""

    TANH: Expression
    """The built-in hyperbolic tangent function."""

    COTH: Expression
    """The built-in hyperbolic cotangent function."""

    SECH: Expression
    """The built-in hyperbolic secant function."""

    CSCH: Expression
    """The built-in hyperbolic cosecant function."""

    ASINH: Expression
    """The built-in inverse hyperbolic sine function."""

    ACOSH: Expression
    """The built-in inverse hyperbolic cosine function."""

    ATANH: Expression
    """The built-in inverse hyperbolic tangent function."""

    ACOTH: Expression
    """The built-in inverse hyperbolic cotangent function."""

    ASECH: Expression
    """The built-in inverse hyperbolic secant function."""

    ACSCH: Expression
    """The built-in inverse hyperbolic cosecant function."""

    ZETA: Expression
    """The built-in Riemann zeta function."""

    GAMMA: Expression
    """The built-in gamma function."""

    ERF: Expression
    """The built-in error function."""

    POLYGAMMA: Expression
    """The built-in polygamma function."""

    POLYLOG: Expression
    """The built-in polylogarithm function."""

    BESSEL_J: Expression
    """The built-in cylindrical Bessel function of the first kind."""

    BESSEL_Y: Expression
    """The built-in cylindrical Bessel function of the second kind."""

    BESSEL_I: Expression
    """The built-in modified Bessel function of the first kind."""

    BESSEL_K: Expression
    """The built-in modified Bessel function of the second kind."""

    ROOT: Expression
    """The built-in algebraic root function."""

    ALT: Expression
    """The built-in alternative-pattern function."""

    @classmethod
    def get(_cls, name: str) -> Expression | None:
        """Returns the variable with the given name, if it exists."""

class Expression:
    """
    A Symbolica expression.

    Supports standard arithmetic operations, such
    as addition and multiplication.

    Examples
    --------
    >>> x = S('x')
    >>> e = x**2 + 2 - x + 1 / x**4
    >>> print(e)
    """

    @overload
    @classmethod
    def symbol(
        _cls,
        name: str,
        /,
        *,
        is_symmetric: bool | None = None,
        is_antisymmetric: bool | None = None,
        is_cyclesymmetric: bool | None = None,
        is_linear: bool | None = None,
        is_flat: bool | None = None,
        is_scalar: bool | None = None,
        is_real: bool | None = None,
        is_integer: bool | None = None,
        is_positive: bool | None = None,
        tags: Sequence[str] | None = None,
        aliases: Sequence[str] | None = None,
        normalization: Transformer | Callable[[Expression], Expression] | None = None,
        print: Print | Callable[..., str | Print | None] | dict[str, str] | dict[PrintMode, str] | dict[str | PrintMode, str] | None = None,
        derivative: Callable[[Expression, int], Expression] | None = None,
        series: Callable[[Sequence[Series]], tuple[Expression, Expression] | None]
        | None = None,
        eval: dict[str, Any] | None = None,
        data: str
        | int
        | Expression
        | bytes
        | list[Any]
        | dict[str | int | Expression, Any]
        | None = None,
    ) -> Expression:
        """
        Create new symbols from `names`. Symbols can have attributes,
        such as symmetries. If no attributes
        are specified and the symbol was previously defined, the attributes are inherited.
        Once attributes are defined on a symbol, they cannot be redefined later.

        Examples
        --------
        Define a regular symbol and use it as a variable:
        >>> x = S('x')
        >>> e = x**2 + 5
        >>> print(e)  # x**2 + 5

        Define a regular symbol and use it as a function:
        >>> f = S('f')
        >>> e = f(1,2)
        >>> print(e)  # f(1,2)

        Define a symmetric function:
        >>> f = S('f', is_symmetric=True)
        >>> e = f(2,1)
        >>> print(e)  # f(1,2)

        Display vectors with numeric subscripts and a symmetric, linear dot product.
        >>> from symbolica import Print, S
        >>> p = S("p", print=Print.text("p", style="bold").subscript(Print.arg(0)))
        >>> dot = S("dot", is_symmetric=True, is_linear=True, print=Print.infix("·"))
        >>> dot(p(1), p(2)).format()
        '𝐩₁·𝐩₂'
        >>> dot(p(1) + p(2), p(3)).format()
        '𝐩₁·𝐩₃+𝐩₂·𝐩₃'

        Define a custom normalization function:
        >>> e = S('real_log', normalization=T().replace(E("x_(exp(x1_))"), E("x1_")))
        >>> E("real_log(exp(x)) + real_log(5)")

        Define a custom derivative function:
        >>> tag = S('tag', derivative=lambda f, index: f)
        >>> x = S('x')
        >>> tag(3, x).derivative(x)

        Define a custom series function that returns the principal part and the regular part,
        or `None` if a standard construction through the derivative can be used:
        >>> def inv_series(args: Sequence[Series]) -> tuple[Expression, Expression] | None:
        >>>     return (N(0), args[0].pow(-1).to_expression())
        >>>
        >>> t = S('t')
        >>> inv = S('inv', series=inv_series)

        Define a function with a custom evaluation:
        >>> cosh = S(
        >>>     "my_cosh",
        >>>     eval={
        >>>         "float": lambda args: math.cosh(args[0]),
        >>>         "complex": lambda args: cmath.cosh(args[0]),
        >>>         "cpp": "template<typename T> T python_my_cosh(T a) { return std::cosh(a); }",
        >>>     },
        >>> )

        Add custom data to a symbol:
        >>> x = S('x', data={'my_tag': 'my_value'})
        >>> r = x.get_symbol_data('my_tag')

        Parameters
        ----------
        name : str
            The name of the symbol
        is_symmetric : bool | None
            Set to true if the symbol is symmetric.
        is_antisymmetric : bool | None
            Set to true if the symbol is antisymmetric.
        is_cyclesymmetric : bool | None
            Set to true if the symbol is cyclesymmetric.
        is_linear : bool | None
            Set to true if the symbol is linear.
        is_flat : bool | None
            Set to true if the symbol is flat (associative).  A flat function removes nesting.
        is_scalar : bool | None
            Set to true if the symbol is a scalar. It will be moved out of linear functions.
        is_real : bool | None
            Set to true if the symbol is a real number.
        is_integer : bool | None
            Set to true if the symbol is an integer.
        is_positive : bool | None
            Set to true if the symbol is a positive number.
        tags: Sequence[str] | None
            A list of tags to associate with the symbol.
        aliases: Sequence[str] | None
            A list of aliases to associate with the symbol.
        normalization : Transformer | None
            A transformer that is called after every normalization. Note that the symbol
            name cannot be used in the transformer as this will lead to a definition of the
            symbol. Use a wildcard with the same attributes instead.
        print : Print | Callable[..., str | Print | None] | dict[str | PrintMode, str] | None:
            Pass a `Print` template, even for an existing symbol, or a function receiving the variable or call as its first argument.
            Return a `Print` template for pageable arguments, `None` for default printing, or a verbatim string.
            Use `def printer(atom, ctx)` to receive a PrintContext, or `def printer(atom, **options)` for formatting keywords.
            Alternatively, provide a dictionary mapping mode names (case-insensitive strings
            or `PrintMode` values) to strings, e.g. `{'latex': r'\\overline{a}', PrintMode.Typst: '#overline(a)'}`.
            Values replace the entire variable or function call verbatim. Missing modes use default printing.
            The dictionary is copied when the symbol is defined; duplicate modes are rejected.
        derivative: Callable[[Expression, int], Expression] | None:
            A function that is called when computing the derivative of a function in a given argument.
        series: Callable[[Sequence[Series]], tuple[Expression, Expression] | None] | None:
            A function that is called for custom series expansion. It receives the argument series and can return
            the singular factor and regularized expression, or `None` to use the default series expansion.
        eval: dict[str, Any] | None:
            Numeric evaluation function(s). The dictionary may contain:
            - `tag_count: int`: the number of leading symbolic tag arguments.
            - `cpp: str`: a C++ function definition inserted into exported C++ code for this symbol.

            For arbitrary precision evaluation of constant functions, register a function that
            maps the tags and the requested decimal precision to a number:
            - `constant`: (Sequence[Expression], int) -> Float | ComplexFloat | Decimal | float | complex | tuple[Decimal, Decimal]

            Evaluators for non-constant functions when `tag_count = 0`:
            - `float`: Sequence[float] -> float
            - `complex`: Sequence[complex] -> complex
            - `decimal`: Sequence[Float] -> Float
            - `decimal_complex`: Sequence[ComplexFloat] -> ComplexFloat

            Evaluators for non-constant functions when `tag_count > 0` are generators:
            - `float`: Sequence[Expression] -> (Sequence[float] -> float)
            - `complex`: Sequence[Expression] -> (Sequence[complex] -> complex)
            - `decimal`: Sequence[Expression] -> (Sequence[Float] -> Float)
            - `decimal_complex`: Sequence[Expression] -> (Sequence[ComplexFloat] -> ComplexFloat)
        data: str | int | Expression | bytes | list | dict | None = None
            Custom user data to associate with the symbol.
        """

    @overload
    @classmethod
    def symbol(
        _cls,
        name0: str,
        name1: str,
        /,
        *names: str,
        is_symmetric: bool | None = None,
        is_antisymmetric: bool | None = None,
        is_cyclesymmetric: bool | None = None,
        is_linear: bool | None = None,
        is_flat: bool | None = None,
        is_scalar: bool | None = None,
        is_real: bool | None = None,
        is_integer: bool | None = None,
        is_positive: bool | None = None,
        tags: Sequence[str] | None = None,
        aliases: Sequence[str] | None = None,
        normalization: Transformer | Callable[[Expression], Expression] | None = None,
        print: Print | Callable[..., str | Print | None] | dict[str, str] | dict[PrintMode, str] | dict[str | PrintMode, str] | None = None,
        derivative: Callable[[Expression, int], Expression] | None = None,
        series: Callable[[Sequence[Series]], tuple[Expression, Expression] | None]
        | None = None,
        eval: dict[str, Any] | None = None,
        data: str
        | int
        | Expression
        | bytes
        | list[Any]
        | dict[str | int | Expression, Any]
        | None = None,
    ) -> list[Expression]:
        """
        Create new symbols from `names`. Symbols can have attributes,
        such as symmetries. If no attributes
        are specified and the symbol was previously defined, the attributes are inherited.
        Once attributes are defined on a symbol, they cannot be redefined later.

        Examples
        --------
        Define two regular symbols:
        >>> x, y = S('x', 'y')

        Define two symmetric functions:
        >>> f, g = S('f', 'g', is_symmetric=True)
        >>> e = f(2,1)
        >>> print(e)  # f(1,2)

        Parameters
        ----------
        name : str
            The name of the symbol
        is_symmetric : bool | None
            Set to true if the symbol is symmetric.
        is_antisymmetric : bool | None
            Set to true if the symbol is antisymmetric.
        is_cyclesymmetric : bool | None
            Set to true if the symbol is cyclesymmetric.
        is_linear : bool | None
            Set to true if the symbol is multilinear.
        is_flat : bool | None
            Set to true if the symbol is flat (associative).
        is_scalar : bool | None
            Set to true if the symbol is a scalar. It will be moved out of linear functions.
        is_real : bool | None
            Set to true if the symbol is a real number.
        is_integer : bool | None
            Set to true if the symbol is an integer.
        is_positive : bool | None
            Set to true if the symbol is a positive number.
        tags: Sequence[str] | None
            A list of tags to associate with the symbol.
        """

    def __int__(self) -> int:
        """
        Convert the expression to an integer if possible.
        Raises a `ValueError` if the expression cannot be converted to an integer.
        """

    def __float__(self) -> float:
        """
        Convert the expression to a float if possible.
        Raises a `ValueError` if the expression cannot be converted to a float.
        """

    def __complex__(self) -> complex:
        """
        Convert the expression to a complex number if possible.
        Raises a `ValueError` if the expression cannot be converted to a complex number.
        """

    @overload
    def __call__(
        self, *args: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ) -> Expression:
        """
        Create a Symbolica expression or transformer by calling the function with appropriate arguments.

        Examples
        -------
        >>> x, f = S('x', 'f')
        >>> e = f(3,x)
        >>> print(e)  # f(3,x)

        Parameters
        ----------
        args: Expression | int | float | complex | Float | ComplexFloat | Decimal
            The arguments passed to the expression call.
        """

    @overload
    def __call__(
        self, *args: HeldExpression | Expression | int | float | complex | Float | ComplexFloat | Decimal
    ) -> HeldExpression:
        """
        Create a Symbolica expression or transformer by calling the function with appropriate arguments.

        Examples
        -------
        >>> x, f = S('x', 'f')
        >>> e = f(3,x)
        >>> print(e)  # f(3,x)

        Parameters
        ----------
        args: HeldExpression | Expression | int | float | complex | Float | ComplexFloat | Decimal
            The arguments passed to the expression or transformer call.
        """

    @classmethod
    def num(
        _cls,
        num: int | float | complex | str | Float | ComplexFloat | Decimal,
        relative_error: float | None = None,
    ) -> Expression:
        """
        Create a new Symbolica number from an int, a float, or a string.
        A floating point number is kept as a float with the same precision as the input,
        but it can also be converted to the smallest rational number given a `relative_error`.

        Examples
        --------
        >>> e = Expression.num(1) / 2
        >>> print(e)  # 1/2

        >>> print(Expression.num(1/3))
        >>> print(Expression.num(0.33, 0.1))
        >>> print(Expression.num('0.333`3'))
        >>> print(Expression.num(Decimal('0.1234')))
        3.3333333333333331e-1
        1/3
        3.33e-1
        1.2340e-1

        Parameters
        ----------
        num: int | float | complex | str | Float | ComplexFloat | Decimal
            The value to convert into a Symbolica number.
        relative_error: float | None
            The maximum relative error used when converting floating-point input to a rational number.
        """

    @classmethod
    def sum(
        _cls,
        terms: Iterable[Expression | int | float | complex | Float | ComplexFloat | Decimal],
    ) -> Expression:
        """
        Add all expressions in `terms` at once.

        This is much faster than repeated addition, such as with Python's built-in `sum`
        or `+=` in a loop, which copies the growing sum for every term and therefore
        scales quadratically with the number of terms.

        Examples
        --------
        >>> from symbolica import *
        >>> x = S('x')
        >>> e = Expression.sum(x**i for i in range(5))
        >>> print(e)
        1+x+x^2+x^3+x^4

        Parameters
        ----------
        terms: Iterable[Expression | int | float | complex | Float | ComplexFloat | Decimal]
            The terms to add. An empty iterable gives `0`.
        """

    @classmethod
    def product(
        _cls,
        factors: Iterable[Expression | int | float | complex | Float | ComplexFloat | Decimal],
    ) -> Expression:
        """
        Multiply all expressions in `factors` at once.

        This is much faster than repeated multiplication, such as with `math.prod`
        or `*=` in a loop, which renormalizes the growing product for every factor.

        Examples
        --------
        >>> from symbolica import *
        >>> x = S('x')
        >>> e = Expression.product(x + i for i in range(3))
        >>> print(e)
        x*(1+x)*(2+x)

        Parameters
        ----------
        factors: Iterable[Expression | int | float | complex | Float | ComplexFloat | Decimal]
            The factors to multiply. An empty iterable gives `1`.
        """

    @overload
    @classmethod
    def reconstruct_number(
        _cls,
        black_box: Callable[[int], int | None],
        *,
        verification_primes: int = 1,
        max_bad_primes: int = 0,
        max_primes: int | None = None,
        max_time: float | None = None,
        n_cores: int = 1,
        lookahead: Literal["none", "certain", "speculative"] = "certain",
        progress: Callable[[dict[str, Any]], Any] | None = None,
        interrupt_check: Callable[[], bool] | None = None,
        replay: Iterable[Sequence[Any]] | None = None,
        return_stats: Literal[False] = False,
    ) -> Expression:
        """
        Reconstruct a rational number from its values modulo primes, given by a black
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

        The black box is called once per prime, at the consecutive primes above 2^61,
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
                ...  # the number modulo prime, as without n_cores

            if __name__ == "__main__":
                with ProcessPoolExecutor(8) as pool:
                    r = Expression.reconstruct_number(lambda p: pool.submit(f, p).result(), n_cores=8)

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
        2

        Parameters
        ----------
        black_box: Callable[[int], int | None]
            Computes the number modulo a prime, see above.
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
        progress: Callable[[dict[str, Any]], Any] | None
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
        interrupt_check: Callable[[], bool] | None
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
        return_stats: bool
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
        """

    @overload
    @classmethod
    def reconstruct_number(
        _cls,
        black_box: Callable[[int], int | None],
        *,
        verification_primes: int = 1,
        max_bad_primes: int = 0,
        max_primes: int | None = None,
        max_time: float | None = None,
        n_cores: int = 1,
        lookahead: Literal["none", "certain", "speculative"] = "certain",
        progress: Callable[[dict[str, Any]], Any] | None = None,
        interrupt_check: Callable[[], bool] | None = None,
        replay: Iterable[Sequence[Any]] | None = None,
        return_stats: Literal[True],
    ) -> tuple[Expression, dict[str, int | list[int] | list[str]]]:
        """
        Reconstruct a rational number from its values modulo primes, given by a black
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

        The black box is called once per prime, at the consecutive primes above 2^61,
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
                ...  # the number modulo prime, as without n_cores

            if __name__ == "__main__":
                with ProcessPoolExecutor(8) as pool:
                    r = Expression.reconstruct_number(lambda p: pool.submit(f, p).result(), n_cores=8)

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
        2

        Parameters
        ----------
        black_box: Callable[[int], int | None]
            Computes the number modulo a prime, see above.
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
        progress: Callable[[dict[str, Any]], Any] | None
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
        interrupt_check: Callable[[], bool] | None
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
        return_stats: bool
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
        """

    @overload
    @classmethod
    def reconstruct_numbers(
        _cls,
        black_box: Callable[[int], Sequence[int | None] | None],
        *,
        verification_primes: int = 1,
        max_bad_primes: int = 0,
        max_primes: int | None = None,
        max_time: float | None = None,
        n_cores: int = 1,
        lookahead: Literal["none", "certain", "speculative"] = "certain",
        progress: Callable[[dict[str, Any]], Any] | None = None,
        interrupt_check: Callable[[], bool] | None = None,
        replay: Iterable[Sequence[Any]] | None = None,
        return_stats: Literal[False] = False,
    ) -> list[Expression | ReconstructionError]:
        """
        Reconstruct several rational numbers from their values modulo primes, given by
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

        The black box is called once per prime, at the consecutive primes above 2^61,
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
                ...  # the list of the numbers modulo prime, as without n_cores

            if __name__ == "__main__":
                with ProcessPoolExecutor(8) as pool:
                    r = Expression.reconstruct_numbers(lambda p: pool.submit(f, p).result(), n_cores=8)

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
        ([2, 2, 4], 4)

        Parameters
        ----------
        black_box: Callable[[int], Sequence[int | None] | None]
            Computes every number modulo a prime, see above.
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
        progress: Callable[[dict[str, Any]], Any] | None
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
        interrupt_check: Callable[[], bool] | None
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
        return_stats: bool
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
        """

    @overload
    @classmethod
    def reconstruct_numbers(
        _cls,
        black_box: Callable[[int], Sequence[int | None] | None],
        *,
        verification_primes: int = 1,
        max_bad_primes: int = 0,
        max_primes: int | None = None,
        max_time: float | None = None,
        n_cores: int = 1,
        lookahead: Literal["none", "certain", "speculative"] = "certain",
        progress: Callable[[dict[str, Any]], Any] | None = None,
        interrupt_check: Callable[[], bool] | None = None,
        replay: Iterable[Sequence[Any]] | None = None,
        return_stats: Literal[True],
    ) -> tuple[list[Expression | ReconstructionError], dict[str, int | list[int] | list[str] | list[dict[str, int | list[int] | list[str]]]]]:
        """
        Reconstruct several rational numbers from their values modulo primes, given by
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

        The black box is called once per prime, at the consecutive primes above 2^61,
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
                ...  # the list of the numbers modulo prime, as without n_cores

            if __name__ == "__main__":
                with ProcessPoolExecutor(8) as pool:
                    r = Expression.reconstruct_numbers(lambda p: pool.submit(f, p).result(), n_cores=8)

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
        ([2, 2, 4], 4)

        Parameters
        ----------
        black_box: Callable[[int], Sequence[int | None] | None]
            Computes every number modulo a prime, see above.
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
        progress: Callable[[dict[str, Any]], Any] | None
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
        interrupt_check: Callable[[], bool] | None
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
        return_stats: bool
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
        """

    @classmethod
    def get_all_symbol_names(_cls) -> list[str]:
        """
        Return all defined symbol names (function names and variables).
        """

    @classmethod
    def parse(
        _cls,
        input: str,
        mode: ParseMode = ParseMode.Symbolica,
        default_namespace: str | None = None,
    ) -> Expression:
        """
        Parse a Symbolica expression from a string.

        Examples
        --------
        >>> e = E('x^2+y+y*4')
        >>> print(e) # x^2+5*y

        Parse a Mathematica expression:
        >>> e = E('Cos[test`x] (2 + 3 I)', mode=ParseMode.Mathematica)
        >>> print(e) # cos(test::x)(2+3i)

        Parameters
        ----------
        input: str
            An input string. UTF-8 characters are allowed.
        mode: ParseMode
            The parsing mode. Use `ParseMode.Mathematica` to parse Mathematica expressions.
        default_namespace: str
            The namespace assumed for unqualified symbols during parsing.

        Raises
        ------
        ValueError
            If the input is not a valid expression.
        """

    def __new__(cls) -> Expression:
        """
        Create a new expression that represents 0.
        """

    def __getstate__(self) -> bytes:
        """
        Get a serialized version of the expression and its required state.
        """

    def __reduce__(self) -> tuple[Callable[[bytes], Expression], tuple[bytes]]:
        """
        Pickle the expression and its required state. Unpickling merges the state
        into the current session and raises ValueError on a symbol conflict.
        Older pickles without state are not supported.

        Pickling requires the module exposing Expression to be importable.
        """

    def __copy__(self) -> Expression:
        """
        Copy the expression.
        """

    def __deepcopy__(self, memo: Any) -> Expression:
        """
        Copy the expression (equivalent to `__copy__`).

        Parameters
        ----------
        memo : dict
            Memo dictionary supplied by copy.deepcopy.
        """

    def __str__(self) -> str:
        """
        Convert the expression into a human-readable string.
        """

    def to_canonical_string(self) -> str:
        """
        Convert the expression into a canonical string that
        is independent on the order of the variables and other
        implementation details.
        """

    @classmethod
    def load(
        _cls, filename: str | bytes, conflict_fn: Callable[[str], str] | None = None
    ) -> Expression:
        """
        Load an expression and its state from a file or bytes returned by save().
        The state will be merged
        with the current one. If a symbol has conflicting attributes, the conflict
        can be resolved using the renaming function `conflict_fn`.

        Expressions can be saved using `Expression.save`.

        Examples
        --------
        If `export.dat` contains a serialized expression: `f(x)+f(y)`:
        >>> e = Expression.load('export.dat')

        whill yield `f(x)+f(y)`.

        If we have defined symbols in a different order:
        >>> y, x = S('y', 'x')
        >>> e = Expression.load('export.dat')

        we get `f(y)+f(x)`.

        If we define a symbol with conflicting attributes, we can resolve the conflict
        using a renaming function:

        >>> x = S('x', is_symmetric=True)
        >>> e = Expression.load('export.dat', lambda x: x + '_new')
        print(e)

        will yield `f(x_new)+f(y)`.

        Parameters
        ----------
        filename: str | bytes
            The file path to load from, or the serialized bytes.
        conflict_fn: Callable[[str], str] | None
            A callback that resolves symbol conflicts during loading.
        """

    @overload
    def save(self, filename: None = None, compression_level: int = 9) -> bytes:
        """
        Save the expression and its state to a binary file, or return bytes if
        no filename is supplied. Pickling uses the same format.
        The data is compressed and the compression level can be set between 0 and 11.

        The data can be loaded using `Expression.load`.

        Examples
        --------
        >>> e = E("f(x)+f(y)").expand()
        >>> e.save('export.dat')

        Parameters
        ----------
        filename: str | None
            The file path to save to. Omit it to return the serialized bytes.
        compression_level: int
            The compression level for serialized output.
        """

    @overload
    def save(self, filename: str, compression_level: int = 9) -> None: ...

    def get_byte_size(self) -> int:
        """
        Get the number of bytes that this expression takes up in memory.
        """

    def _display_(self) -> Any:
        """Return rich output for marimo notebooks."""

    def _repr_mimebundle_(self, include: list[str] | None = None, exclude: list[str] | None = None) -> dict[str, Any]:
        """Return native MathML with optional live zoom and pagination."""

    def _repr_html_(self) -> str:
        """
        Convert the expression into an HTML representation.
        """

    def _repr_latex_(self) -> str:
        """
        Convert the expression into a LaTeX representation.
        """

    def _repr_pretty_(self, pretty, cycle: bool):
        """
        Convert the expression into a pretty string representation.
        """

    def format(
        self,
        max_terms: int | None = 100,
        mode: PrintMode = PrintMode.Symbolica,
        max_line_length: int | None = 80,
        indentation: int = 4,
        fill_indented_lines: bool = True,
        terms_on_new_line: bool = False,
        color_top_level_sum: bool = True,
        color_builtin_symbols: bool = True,
        bracket_level_colors: Sequence[int] | None = [
            244,
            25,
            97,
            36,
            38,
            40,
            42,
            44,
            46,
            48,
            50,
            52,
            54,
            56,
            58,
            60,
        ],
        print_ring: bool = True,
        symmetric_representation_for_finite_field: bool = False,
        explicit_rational_polynomial: bool = False,
        number_thousands_separator: str | None = None,
        multiplication_operator: str | None = None,
        double_star_for_exponentiation: bool = False,
        function_brackets: tuple[str, str] = ("(", ")"),
        num_exp_as_superscript: bool = True,
        precision: int | None = None,
        show_namespaces: bool = False,
        hide_namespace: str | None = None,
        include_attributes: bool = False,
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None = None,
        *,
        print: Callable[..., str | Print | None] | None = None,
        strict: bool = False,
        color: bool | None = None,
        num_sub_as_subscript: bool = True,
        printer_order: Literal["scoped_first", "registered_first"] = "scoped_first",
    ) -> str:
        """
        Convert the expression into a human-readable string, with tunable settings.
        Use `formatted` for interactive notebooks and `to_mathml` for complete export.
        The local print callback may return Print, trusted source or None to delegate.
        strict raises ValueError for a rejected layout. color overrides automatic
        ANSI terminal detection in Symbolica mode. num_sub_as_subscript
        compacts exact integer indices. Use printer_order="registered_first"
        to let symbol printers delegate to the local callback.

        Examples
        --------
        >>> a = E('128378127123 z^(2/3)*w^2/x/y + y^4 + z^34 + x^(x+2)+3/5+f(x,x^2)')
        >>> print(a.format(number_thousands_separator='_', multiplication_operator=' '))

        Yields `z³⁴+x^(x+2)+y⁴+f(x,x²)+128_378_127_123 z^(2/3) w² x⁻¹ y⁻¹+3/5`.

        >>> print(E('x^2 + f(x)').format(PrintMode.Sympy))

        yields `x**2+f(x)`

        >>> print(E('x^2 + f(x)').format(PrintMode.Mathematica))

        yields `x^2 + f[x]`

        mode=PrintMode.MathML returns a bounded fragment for embedding inside
        <math>. Use formatted(mode=PrintMode.MathML) for notebook display.

        Parameters
        ----------
        max_terms: int | None
            The maximum number of terms to print before truncating the output.
        mode: PrintMode
            The mode that controls how the input is interpreted or formatted.
        max_line_length: int | None
            The preferred maximum line length before wrapping.
        indentation: int
            The number of spaces used for wrapped lines.
        fill_indented_lines: bool
            Whether wrapped lines should be padded to the configured indentation.
        terms_on_new_line: bool
            Whether wrapped output should place terms on separate lines.
        color_top_level_sum: bool
            Whether top-level sums should be colorized.
        color_builtin_symbols: bool
            Whether built-in symbols should be colorized.
        bracket_level_colors: Sequence[int] | None
            The colors assigned to successive nested bracket levels.
        print_ring: bool
            Whether the coefficient ring should be included in the printed output.
        symmetric_representation_for_finite_field: bool
            Whether finite-field elements should be printed using symmetric representatives.
        explicit_rational_polynomial: bool
            Whether rational polynomials should be printed explicitly as numerator and denominator.
        number_thousands_separator: str | None
            The separator inserted between groups of digits in printed integers.
        multiplication_operator: str | None
            Defaults to '·' in text and implicit multiplication in MathML. LaTeX and Typst always use implicit multiplication.
        double_star_for_exponentiation: bool
            Whether exponentiation should be printed as `**` instead of `^`.
        function_brackets: tuple[str, str]
            The opening and closing brackets used when printing function arguments.
        num_exp_as_superscript: bool
            Whether small integer exponents should be printed as superscripts.
        precision: int | None
            The number of digits to use when printing approximate numbers.
        show_namespaces: bool
            Whether namespaces should be included in the formatted output.
        hide_namespace: str | None
            A namespace prefix to omit from printed symbol names.
        include_attributes: bool
            Whether symbol attributes should be included in the printed output.
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None
            Custom print data passed through to custom print callbacks.
        """

    def formatted(
        self,
        max_terms: int | None = 100,
        mode: PrintMode = PrintMode.Symbolica,
        max_line_length: int | None = 80,
        indentation: int = 4,
        fill_indented_lines: bool = True,
        terms_on_new_line: bool = False,
        color_top_level_sum: bool = True,
        color_builtin_symbols: bool = True,
        bracket_level_colors: Sequence[int] | None = [
            244,
            25,
            97,
            36,
            38,
            40,
            42,
            44,
            46,
            48,
            50,
            52,
            54,
            56,
            58,
            60,
        ],
        print_ring: bool = True,
        symmetric_representation_for_finite_field: bool = False,
        explicit_rational_polynomial: bool = False,
        number_thousands_separator: str | None = None,
        multiplication_operator: str | None = None,
        double_star_for_exponentiation: bool = False,
        function_brackets: tuple[str, str] = ("(", ")"),
        num_exp_as_superscript: bool = True,
        precision: int | None = None,
        show_namespaces: bool = False,
        hide_namespace: str | None = None,
        include_attributes: bool = False,
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None = None,
        *,
        mathml: bool = True,
        page_size: int | None = None,
        font_size: float | None = None,
        print: Callable[..., str | Print | None] | None = None,
        strict: bool = False,
        num_sub_as_subscript: bool = True,
        printer_order: Literal["scoped_first", "registered_first"] = "scoped_first",
    ) -> FormattedOutput:
        """
        Display native MathML with bounded pagination. Use mathml=False for the
        highlighted text view. Marimo provides native navigation. For Jupyter,
        install symbolica[notebook].
        page_size (1–500) sets the initial preview and popup page size. The default,
        None, shows 25 items and lets a compact product extend that preview when it
        fits, as in automatic display. font_size sets the MathML font size in CSS
        pixels (1–1000); None uses set_mathml_font_size, or 21 pixels. Use
        .mathml_viewer() on the result for a pager without notebook packages, for
        example to connect a custom frontend. Nested detail adapts to the available width. Paged output uses a short text
        summary; max_terms controls the legacy text view and small expressions.
        The callback is local to this output. Return a Print layout, trusted
        source for the requested mode, or None to delegate. Structured layouts
        keep visible children pageable. With strict=True, a rejected layout
        raises ValueError when its representation or page is rendered.

        Parameters
        ----------
        max_terms: int | None
            The maximum number of terms to print before truncating the output.
        mode: PrintMode
            The mode that controls how the input is interpreted or formatted.
        max_line_length: int | None
            The preferred maximum line length before wrapping.
        indentation: int
            The number of spaces used for wrapped lines.
        fill_indented_lines: bool
            Whether wrapped lines should be padded to the configured indentation.
        terms_on_new_line: bool
            Whether wrapped output should place terms on separate lines.
        color_top_level_sum: bool
            Whether top-level sums should be colorized.
        color_builtin_symbols: bool
            Whether built-in symbols should be colorized.
        bracket_level_colors: Sequence[int] | None
            The colors assigned to successive nested bracket levels.
        print_ring: bool
            Whether the coefficient ring should be included in the printed output.
        symmetric_representation_for_finite_field: bool
            Whether finite-field elements should be printed using symmetric representatives.
        explicit_rational_polynomial: bool
            Whether rational polynomials should be printed explicitly as numerator and denominator.
        number_thousands_separator: str | None
            The separator inserted between groups of digits in printed integers.
        multiplication_operator: str | None
            Defaults to '·' in text and implicit multiplication in MathML. LaTeX and Typst always use implicit multiplication.
        double_star_for_exponentiation: bool
            Whether exponentiation should be printed as `**` instead of `^`.
        function_brackets: tuple[str, str]
            The opening and closing brackets used when printing function arguments.
        num_exp_as_superscript: bool
            Whether small integer exponents should be printed as superscripts.
        precision: int | None
            The number of digits to use when printing approximate numbers.
        show_namespaces: bool
            Whether namespaces should be included in the formatted output.
        hide_namespace: str | None
            A namespace prefix to omit from printed symbol names.
        include_attributes: bool
            Whether symbol attributes should be included in the printed output.
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None
            Custom print data passed through to custom print callbacks.
        """

    def format_plain(self) -> str:
        """
        Convert the expression into a plain string, useful for importing and exporting.

        Examples
        --------
        >>> a = E('5 + x^2')
        >>> print(a.format_plain())

        Yields `5 + x^2`, without any coloring.
        """

    def to_latex(
        self, max_line_length: int | None = None,
        *,
        print: Callable[..., str | Print | None] | None = None,
        strict: bool = False,
        printer_order: Literal["scoped_first", "registered_first"] = "scoped_first",
    ) -> str:
        """
        Convert the expression into a LaTeX string.

        Examples
        --------
        >>> a = E('128378127123 z^(2/3)*w^2/x/y + y^4 + z^34 + x^(x+2)+3/5+f(x,x^2)')
        >>> print(a.to_latex())

        Yields `$$z^{34}+x^{x+2}+y^{4}+f(x,x^{2})+128378127123 z^{\\frac{2}{3}} w^{2} \\frac{1}{x} \\frac{1}{y}+\\frac{3}{5}$$`.

        Parameters
        ----------
        max_line_length: int | None
            The preferred maximum line length before wrapping top-level sums.
        """

    def to_typst(
        self, show_namespaces: bool = False,
        *,
        print: Callable[..., str | Print | None] | None = None,
        strict: bool = False,
        printer_order: Literal["scoped_first", "registered_first"] = "scoped_first",
    ) -> str:
        """
        Convert the expression into a Typst string.

        Examples
        --------
        >>> a = E('f(x+2i + 3) * 2 / x')
        >>> print(a.to_typst())

        Yields ```(2 op(f)(3+2𝑖+x))/x```.

        Parameters
        ----------
        show_namespaces: bool
            Whether namespaces should be included in the formatted output.
        """

    def to_mathml(
        self,
        *,
        max_nodes: int = 1_000_000,
        max_bytes: int = 16_777_216,
        max_depth: int = 64,
        show_namespaces: bool = False,
        preserve_letters: bool = False,
        multiplication_operator: str | None = None,
        print: Callable[..., str | Print | None] | None = None,
        strict: bool = False,
        printer_order: Literal["scoped_first", "registered_first"] = "scoped_first",
    ) -> str:
        """Export a complete math element or raise ValueError on a limit.

        Limits count rendered expression visits, UTF-8 bytes, and nesting
        levels (up to 64). With strict=True a rejected layout raises ValueError.
        Multiplication is implicit by default. Set multiplication_operator="×" to show a cross.
        Set preserve_letters=True to keep the original letters and put styling in mathvariant.
        """

    def to_sympy(self) -> str:
        """
        Convert the expression into a sympy-parsable string.

        Examples
        --------
        >>> from sympy import *
        >>> s = sympy.parse_expr(E('x^2+f((1+x)^y)').to_sympy())
        """

    def to_mathematica(self, show_namespaces: bool = True) -> str:
        """
        Convert the expression into a Mathematica-parsable string.

        Examples
        --------
        >>> a = E('cos(x+2i + 3)+sqrt(conj(x)) + test::y')
        >>> print(a.to_mathematica(show_namespaces=True))

        Yields ```test`y+Cos[x+3+2I]+Sqrt[Conjugate[x]]```.

        Parameters
        ----------
        show_namespaces: bool
            Whether namespaces should be included in the formatted output.
        """

    def __hash__(self) -> int:
        """
        Hash the expression.
        """

    def get_type(self) -> AtomType:
        """
        Get the type of the atom.
        """

    def to_atom_tree(self) -> AtomTree:
        """
        Convert the expression to a tree.
        """

    def get_name(self) -> str:
        """
        Get the name of a variable or function if the current atom
        is a variable or function, otherwise throw an error.
        """

    def get_head(self) -> Expression:
        """
        Get the function symbol of a function or return the variable itself.
        Throw an error if the current atom is neither a variable nor a function.

        Examples
        --------
        >>> x, f = S('x', 'f')
        >>> f(x).get_head() == f
        True
        >>> x.get_head() == x
        True
        """

    def get_tags(self) -> list[str]:
        """
        Get the tags of a variable or function if the current atom
        is a variable or function, otherwise throw an error.
        """

    def get_attributes(self) -> list[SymbolAttribute]:
        """
        Get the attributes of a variable or function if the current atom
        is a variable or function, otherwise throw an error.
        """

    def get_symbol_data(
        self, key: str | int | Expression | None = None
    ) -> str | int | Expression | bytes | dict[str | int | Expression, Any] | list[Any]:
        """
        Get the data of a variable or function if the current atom
        is a variable or function, otherwise throw an error.
        Optionally, provide a key to access a specific entry in the data map, if
        the data is a map.

        Examples
        --------
        >>> x = S('x', data={'my_tag': 'my_value'})
        >>> print(x.get_symbol_data('my_tag'))  # my_value
        >>> y = S('y', data=3)
        >>> print(y.get_symbol_data())  # 3
        Parameters
        ----------
        key: str | int | Expression | None
            The symbol-data key to retrieve. Omit it to return all stored data.
        """

    def check_zero(
        self,
        *,
        finite_field_samples: int = 5,
        numerical_samples: int = 5,
        max_precision: int = 1024,
        exact_fallback: bool = True,
        treat_floats_as_exact: bool = False,
    ) -> bool | None:
        """
        Test whether the expression is identically zero wherever it is defined.

        Returns True when zero is established, False when the expression is found
        to be nonzero, and None when the test cannot decide. Use `is True` when
        proof of zero is required. This tests an identity: `S('x')` returns False
        even though it vanishes at x = 0. Small values are never treated as zero
        using a numerical tolerance.

        Numerical nonzero results are heuristic; set numerical_samples=0 to
        disable them. Calls to user-defined functions without evaluation info
        are assumed independent unless identical, which can give false nonzero
        results for identities involving those functions.

        Examples
        --------
        >>> E('(x+1)^2-x^2-2*x-1').check_zero()
        True
        >>> E('sin(x)^2+cos(x)^2-1').check_zero()
        True
        >>> E('x').check_zero()
        False
        >>> E('log(2)+log(3)-log(6)').check_zero() is None
        True

        Parameters
        ----------
        finite_field_samples: int, optional
            Maximum finite-field samples (default: 5). Zero disables this stage;
            values above five have no additional effect.
        numerical_samples: int, optional
            Maximum numerical sample points (default: 5). Zero disables this stage.
        max_precision: int, optional
            Maximum numerical working precision in binary bits (default: 1024).
            Values below 128 restrict numerical testing to machine precision.
        exact_fallback: bool, optional
            Allow more expensive symbolic checks (default: True). Disable this
            to limit work, accepting more inconclusive results.
        treat_floats_as_exact: bool, optional
            Interpret finite floating coefficients as their exact stored values
            (default: False), including in function arguments and exponents.
            This ignores their rounding uncertainty and cannot recover lost accuracy.
        """

    def is_scalar(self) -> bool | None:
        """
        Check if the expression is a scalar. Symbols must have the scalar attribute.

        Returns None when the property is unknown. Use `is True` or `is False`
        to distinguish a proof from an inconclusive result.

        Examples
        --------
        >>> x = S('x', is_scalar=True)
        >>> e = (x + 1)**2 + 5
        >>> print(e.is_scalar())  # True
        """

    def is_real(self) -> bool | None:
        """
        Check if the expression is real. Symbols must have the real attribute.

        Returns None when the property is unknown. Use `is True` or `is False`
        to distinguish a proof from an inconclusive result.

        Examples
        --------
        >>> x = S('x', is_real=True)
        >>> e = (x + 1)**2 / 2 + 5
        >>> print(e.is_real())  # True
        """

    def is_integer(self) -> bool | None:
        """
        Check if the expression is integer. Symbols must have the integer attribute.

        Returns None when the property is unknown. Use `is True` or `is False`
        to distinguish a proof from an inconclusive result.

        Examples
        --------
        >>> x = S('x', is_integer=True)
        >>> e = (x + 1)**2 + 5
        >>> print(e.is_integer())  # True
        """

    def is_positive(self) -> bool | None:
        """
        Check if the expression is strictly positive. Zero returns False.
        A real square may vanish: use is_nonnegative() for a weak inequality.

        Returns None when the property is unknown. Use `is True` or `is False`
        to distinguish a proof from an inconclusive result.

        Examples
        --------
        >>> x = S('x', is_positive=True)
        >>> e = (x + 1)**2 + 5
        >>> print(e.is_positive())  # True
        """

    def is_nonnegative(self) -> bool | None:
        """
        Check if the expression is real and greater than or equal to zero.
        Returns None when its sign is unknown. This does not test absence of poles.
        """

    def is_finite(self) -> bool:
        """
        Check if the expression has no infinities and is not indeterminate.

        Examples
        --------
        >>> e = E('1/x + x^2 + log(0)')
        >>> print(e.is_finite())  # False
        """

    def is_constant(self) -> bool:
        """
        Check if the expression is constant, i.e. contains no user-defined symbols or functions.

        Examples
        --------
        >>> e = E('cos(2 + exp(3)) + 5')
        >>> print(e.is_constant())  # True
        """

    def __add__(
        self, other: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ) -> Expression:
        """
        Add this expression to `other`, returning the result.

        Parameters
        ----------
        other: Expression | int | float | complex | Float | ComplexFloat | Decimal
            The other operand to combine or compare with.
        """

    def __radd__(
        self, other: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ) -> Expression:
        """
        Add this expression to `other`, returning the result.

        Parameters
        ----------
        other: Expression | int | float | complex | Float | ComplexFloat | Decimal
            The other operand to combine or compare with.
        """

    def __sub__(
        self, other: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ) -> Expression:
        """
        Subtract `other` from this expression, returning the result.

        Parameters
        ----------
        other: Expression | int | float | complex | Float | ComplexFloat | Decimal
            The other operand to combine or compare with.
        """

    def __rsub__(
        self, other: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ) -> Expression:
        """
        Subtract this expression from `other`, returning the result.

        Parameters
        ----------
        other: Expression | int | float | complex | Float | ComplexFloat | Decimal
            The other operand to combine or compare with.
        """

    def __mul__(
        self, other: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ) -> Expression:
        """
        Multiply this expression with `other`, returning the result.

        Parameters
        ----------
        other: Expression | int | float | complex | Float | ComplexFloat | Decimal
            The other operand to combine or compare with.
        """

    def __rmul__(
        self, other: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ) -> Expression:
        """
        Multiply this expression with `other`, returning the result.

        Parameters
        ----------
        other: Expression | int | float | complex | Float | ComplexFloat | Decimal
            The other operand to combine or compare with.
        """

    def __truediv__(
        self, other: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ) -> Expression:
        """
        Divide this expression by `other`, returning the result.

        Parameters
        ----------
        other: Expression | int | float | complex | Float | ComplexFloat | Decimal
            The other operand to combine or compare with.
        """

    def __rtruediv__(
        self, other: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ) -> Expression:
        """
        Divide `other` by this expression, returning the result.

        Parameters
        ----------
        other: Expression | int | float | complex | Float | ComplexFloat | Decimal
            The other operand to combine or compare with.
        """

    def __pow__(self, exp: Expression | int | float | complex | Float | ComplexFloat | Decimal) -> Expression:
        """
        Take `self` to power `exp`, returning the result.

        Parameters
        ----------
        exp: Expression | int | float | complex | Float | ComplexFloat | Decimal
            The exponent.
        """

    def __rpow__(
        self, base: Expression | int | float | complex | Float | ComplexFloat | Decimal
    ) -> Expression:
        """
        Take `base` to power `self`, returning the result.

        Parameters
        ----------
        base: Expression | int | float | complex | Float | ComplexFloat | Decimal
            The base expression.
        """

    def __xor__(self, a: Any) -> Expression:
        """
        Returns a warning that `**` should be used instead of ` ^ ` for taking a power.

        Parameters
        ----------
        a: Any
            The operand passed with `^`; use `**` for exponentiation instead.
        """

    def __rxor__(self, a: Any) -> Expression:
        """
        Returns a warning that `**` should be used instead of ` ^ ` for taking a power.

        Parameters
        ----------
        a: Any
            The operand passed with `^`; use `**` for exponentiation instead.
        """

    def __neg__(self) -> Expression:
        """
        Negate the current expression, returning the result.
        """

    def __len__(self) -> int:
        """
        Return the number of terms in this expression.
        """

    def cos(self) -> Expression:
        """
        Take the cosine of this expression, returning the result.
        """

    def sin(self) -> Expression:
        """
        Take the sine of this expression, returning the result.
        """

    def tan(self) -> Expression:
        """
        Take the tangent of this expression, returning the result.
        `tan(z)` is meromorphic with simple poles at `pi/2 + k pi`.
        """

    def cot(self) -> Expression:
        """
        Take the cotangent of this expression, returning the result.
        `cot(z)` is meromorphic with simple poles at `k pi`.
        """

    def sec(self) -> Expression:
        """
        Take the secant of this expression, returning the result.
        `sec(z)` is meromorphic with simple poles at `pi/2 + k pi`.
        """

    def csc(self) -> Expression:
        """
        Take the cosecant of this expression, returning the result.
        `csc(z)` is meromorphic with simple poles at `k pi`.
        """

    def asin(self) -> Expression:
        """
        Take the inverse sine of this expression, returning the result.
        Uses the principal branch with cuts on `(-infinity, -1]` and `[1, +infinity)`.
        """

    def acos(self) -> Expression:
        """
        Take the inverse cosine of this expression, returning the result.
        Uses the principal branch with cuts on `(-infinity, -1]` and `[1, +infinity)`.
        """

    def atan(
        self, y: Expression | int | float | complex | Float | ComplexFloat | Decimal | None = None
    ) -> Expression:
        """
        Take the inverse tangent of this expression, returning the result.
        Uses the principal branch with cuts on `(-i infinity, -i]` and `[i, i infinity)`.

        If `y` is provided, compute `atan(self, y)`, the quadrant-aware inverse
        tangent equivalent to `atan2(y, self)` for real numeric inputs.
        """

    def acot(self) -> Expression:
        """
        Take the inverse cotangent of this expression, returning the result.
        Uses the principal branch with cuts on `(-i infinity, -i]` and `[i, i infinity)`.
        """

    def asec(self) -> Expression:
        """
        Take the inverse secant of this expression, returning the result.
        Uses the principal branch with branch cut on `[-1, 1]`.
        """

    def acsc(self) -> Expression:
        """
        Take the inverse cosecant of this expression, returning the result.
        Uses the principal branch with branch cut on `[-1, 1]`.
        """

    def sinh(self) -> Expression:
        """
        Take the hyperbolic sine of this expression, returning the result.
        `sinh(z)` is entire.
        """

    def cosh(self) -> Expression:
        """
        Take the hyperbolic cosine of this expression, returning the result.
        `cosh(z)` is entire.
        """

    def tanh(self) -> Expression:
        """
        Take the hyperbolic tangent of this expression, returning the result.
        `tanh(z)` is meromorphic with simple poles at `i (pi/2 + k pi)`.
        """

    def coth(self) -> Expression:
        """
        Take the hyperbolic cotangent of this expression, returning the result.
        `coth(z)` is meromorphic with simple poles at `i k pi`.
        """

    def sech(self) -> Expression:
        """
        Take the hyperbolic secant of this expression, returning the result.
        `sech(z)` is meromorphic with simple poles at `i (pi/2 + k pi)`.
        """

    def csch(self) -> Expression:
        """
        Take the hyperbolic cosecant of this expression, returning the result.
        `csch(z)` is meromorphic with simple poles at `i k pi`.
        """

    def asinh(self) -> Expression:
        """
        Take the inverse hyperbolic sine of this expression, returning the result.
        Uses the principal branch with cuts on `(-i infinity, -i]` and `[i, i infinity)`.
        """

    def acosh(self) -> Expression:
        """
        Take the inverse hyperbolic cosine of this expression, returning the result.
        Uses the principal branch with branch cut on `(-infinity, 1]`.
        """

    def atanh(self) -> Expression:
        """
        Take the inverse hyperbolic tangent of this expression, returning the result.
        Uses the principal branch with cuts on `(-infinity, -1]` and `[1, +infinity)`.
        """

    def acoth(self) -> Expression:
        """
        Take the inverse hyperbolic cotangent of this expression, returning the result.
        Uses the principal branch with branch cut on `[-1, 1]`.
        """

    def asech(self) -> Expression:
        """
        Take the inverse hyperbolic secant of this expression, returning the result.
        Uses the principal branch with cuts on `(-infinity, 0]` and `[1, +infinity)`.
        """

    def acsch(self) -> Expression:
        """
        Take the inverse hyperbolic cosecant of this expression, returning the result.
        Uses the principal branch with branch cut on the imaginary interval `[-i, i]`.
        """

    def exp(self) -> Expression:
        """
        Take the exponential of this expression, returning the result.
        """

    def log(self) -> Expression:
        """
        Take the logarithm of this expression, returning the result.
        """

    def sqrt(self) -> Expression:
        """
        Take the square root of this expression, returning the result.
        """

    def root(self, index: int, variable: Expression | None = None) -> Expression:
        """
        Construct the root with index `index` of the polynomial represented by
        this expression. If `variable` is provided, explicitly select it as the
        polynomial variable.

        Examples
        --------
        >>> E("x^3-1").root(1) == E("root(x^3-1,1)")
        True

        If the polynomial contains parameters, explicitly select the polynomial
        variable:
        >>> x = E("x")
        >>> E("x^2-a").root(1, x) == E("root(x^2-a,x,1)")
        True
        """

    def abs(self) -> Expression:
        """
        Take the absolute value of this expression, returning the result.
        """

    def zeta(self) -> Expression:
        """
        Compute the Riemann zeta function symbol `zeta`.
        `zeta(s)` is meromorphic with a simple pole at `s = 1` and no branch cuts.
        """

    def gamma(self) -> Expression:
        """
        Apply the gamma function to this expression.
        `gamma(z)` is meromorphic with simple poles at the non-positive integers.
        """

    def erf(self) -> Expression:
        """
        Compute the error function of the expression.
        `erf(z)` is entire and odd, with derivative `2*exp(-z^2)/sqrt(pi)`.
        """

    def polygamma(self, n: Expression | int | Float | float | Decimal) -> Expression:
        """
        Apply the polygamma function of order `n` to this expression.
        For fixed non-negative integer `n`, this is meromorphic with poles at the non-positive integers.
        """

    def polylog(self, s: Expression | int | Float | float | Decimal) -> Expression:
        """
        Apply the polylogarithm of order `s` to this expression.
        Uses the principal branch in `z`, with the standard branch cut on `[1, +infinity)`.
        """

    def bessel_j(self, nu: Expression | int | Float | float | Decimal) -> Expression:
        """
        Apply the cylindrical Bessel function of the first kind of order `nu` to this expression.
        For fixed `nu`, `bessel_j(nu, z)` is entire in `z`.
        """

    def bessel_y(self, nu: Expression | int | Float | float | Decimal) -> Expression:
        """
        Apply the cylindrical Bessel function of the second kind of order `nu` to this expression.
        Uses the principal branch in `z`, with branch cut on `(-infinity, 0]`.
        """

    def bessel_i(self, nu: Expression | int | Float | float | Decimal) -> Expression:
        """
        Apply the modified Bessel function of the first kind of order `nu` to this expression.
        For fixed `nu`, `bessel_i(nu, z)` is entire in `z`.
        """

    def bessel_k(self, nu: Expression | int | Float | float | Decimal) -> Expression:
        """
        Apply the modified Bessel function of the second kind of order `nu` to this expression.
        Uses the principal branch in `z`, with branch cut on `(-infinity, 0]`.
        """

    def conj(self) -> Expression:
        """
        Take the complex conjugate of this expression, returning the result.

        Examples
        --------
        >>> e = E('x+2 + 3^x + (5+2i) * (test::{real}::real) + (-2)^x')
        >>> print(e.conj())

        Yields `(5-2𝑖)*real+3^conj(x)+conj(x)+conj((-2)^x)+2`.
        """

    def hold(self, t: Transformer) -> HeldExpression:
        """
        Create a held expression that delays the execution of the transformer `t` until the
        resulting held expression is called. Held expressions can be composed like regular expressions
        and are useful for the right-hand side of pattern matching, to act a transformer
        on a wildcard *after* it has been substituted.

        Examples
        -------
        >>> f, x, x_ = S('f', 'x', 'x_')
        >>> e = f((x+1)**2)
        >>> e = e.replace(f(x_), f(x_.hold(T().expand())))

        Parameters
        ----------
        t: Transformer
            The transformer to bind to the expression.
        """

    def alt(
        self,
        other: Expression | int | float | complex | Float | ComplexFloat | Decimal,
        *others: Expression | int | float | complex | Float | ComplexFloat | Decimal,
    ) -> Expression:
        """
        Create an alternative pattern that matches this expression or any of the
        supplied alternatives.

        Examples
        --------
        >>> x, y, z, w_ = S('x', 'y', 'z', 'w_')
        >>> next(E('y*a').match(x.alt(y, z) * w_), None) is not None
        True

        Parameters
        ----------
        other: Expression | int | float | complex | Float | ComplexFloat | Decimal
            The first alternative.
        others: Expression | int | float | complex | Float | ComplexFloat | Decimal
            Additional alternatives.
        """

    def opt(self) -> Expression:
        """
        Turn a wildcard `x_` into an optional wildcard which will match a default value if the wildcard is not matched.
        Equivalent to writing `opt(x_)`.

        Examples
        --------
        >>> from symbolica import *
        >>> x, b_, e_ = S('x', 'b_', 'e_')
        >>> x.replace(b_**e_.opt(), 1) # 1
        """

    def contains(
        self, a: Transformer | HeldExpression | Expression | int | Float | float | Decimal
    ) -> Condition:
        """
        Returns true iff `self` contains `a` literally.

        Examples
        --------
        >>> from symbolica import *
        >>> x, y, z = S('x', 'y', 'z')
        >>> e = x * y * z
        >>> e.contains(x) # True
        >>> e.contains(x*y*z) # True
        >>> e.contains(x*y) # False

        Parameters
        ----------
        a: Transformer | HeldExpression | Expression | int | Float | float | Decimal
            The subexpression or pattern that should be contained literally.
        """

    def get_all_symbols(
        self, include_function_symbols: bool = True
    ) -> Sequence[Expression]:
        """
        Get all symbols in the current expression, optionally including function symbols.
        The symbols are sorted in Symbolica's internal ordering.

        Parameters
        ----------
        include_function_symbols: bool
            Whether function symbols should be included in the collected symbol set.
        """

    def get_all_indeterminates(
        self, enter_functions: bool = True
    ) -> Sequence[Expression]:
        """
        Get all symbols and functions in the current expression, optionally including function symbols.
        The symbols are sorted in Symbolica's internal ordering.

        Parameters
        ----------
        enter_functions: bool
            Whether function arguments should be traversed when collecting indeterminates.
        """

    def to_float(self, decimal_prec: int = 16) -> Expression:
        """
        Convert all coefficients and built-in functions to floats with a given precision `decimal_prec`.
        The precision of floating point coefficients in the input will be truncated to `decimal_prec`.

        Parameters
        ----------
        decimal_prec: int
            The decimal precision used during numerical evaluation.
        """

    def rationalize(self, relative_error: float = 0.01) -> Expression:
        """
        Map all floating point and rational coefficients to the best rational approximation
        in the interval `[self*(1-relative_error),self*(1+relative_error)]`.

        Parameters
        ----------
        relative_error: float
            The maximum relative error used when converting floating-point input to a rational number.
        """

    def req_len(self, min_length: int, max_length: int | None) -> PatternRestriction:
        """
        Create a pattern restriction based on the wildcard length before downcasting.

        Parameters
        ----------
        min_length: int
            The minimum required match length.
        max_length: int | None
            The maximum allowed match length.
        """

    def req_tag(self, tag: str) -> PatternRestriction:
        """
        Create a pattern restriction based on the tag of a matched variable or function.

        Examples
        --------
        >>> from symbolica import *
        >>> x = S('x', tags=['a', 'b'])
        >>> x_ = S('x_')
        >>> e = x.replace(x_, 1, x_.req_tag('b'))
        >>> print(e)  # 1
        Parameters
        ----------
        tag: str
            The tag to test or require.
        """

    def req_attr(self, tag: SymbolAttribute) -> PatternRestriction:
        """
        Create a pattern restriction based on the attributes of a matched variable or function.

        Examples
        --------
        >>> from symbolica import *
        >>> x = S('f', is_linear=True)
        >>> x_ = S('x_')
        >>> print(E('f(x)').replace(E('x_(x)'), 1, ~S('x_').req_attr(SymbolAttribute.Linear)))
        >>> print(e)  # f(x)
        Parameters
        ----------
        tag: SymbolAttribute
            The tag to test or require.
        """

    def req_type(self, atom_type: AtomType) -> PatternRestriction:
        """
        Create a pattern restriction that tests the type of the atom.

        Examples
        --------
        >>> from symbolica import *
        >>> x, x_ = S('x', 'x_')
        >>> f = S('f')
        >>> e = f(x)*f(2)*f(f(3))
        >>> e = e.replace(f(x_), 1, x_.req_type(AtomType.Num))
        >>> print(e)  # f(x)*f(1)
        Parameters
        ----------
        atom_type: AtomType
            The atom type to test or require.
        """

    def is_type(self, atom_type: AtomType) -> Condition:
        """
        Test if the expression is of a certain type.

        Parameters
        ----------
        atom_type: AtomType
            The atom type to test or require.
        """

    def req_contains(self, a: Expression) -> PatternRestriction:
        """
        Create a pattern restriction that filters for expressions that contain `a`.

        Parameters
        ----------
        a: Expression
            The expression that must occur inside the match.
        """

    def req_lit(self) -> PatternRestriction:
        """
        Create a pattern restriction that treats the wildcard as a literal variable,
        so that it only matches to itself.
        """

    def req(
        self,
        filter_fn: Callable[[Expression], bool | None | Condition],
    ) -> PatternRestriction:
        """
        Restrict a wildcard using a callback receiving its matched expression.
        Return `True` to accept, `False` to reject, or `None` when undecidable.
        A returned `Condition` is evaluated explicitly and may also be undecidable.
        Unknown decisions stay unknown under negation and do not complete a match.

        Examples
        --------
        >>> from symbolica import *
        >>> x_ = S('x_')
        >>> f = S('f')
        >>> e = f(1)*f(2)*f(3)
        >>> e = e.replace(f(x_), 1, x_.req(lambda m: m == 2 or m == 3))

        Parameters
        ----------
        filter_fn: Callable[[Expression], bool | None | Condition]
            A callback deciding whether the wildcard value is accepted.
        """

    def req_cmp(
        self,
        other: Expression | int | float | complex | Float | ComplexFloat | Decimal,
        cmp_fn: Callable[[Expression, Expression], bool | None | Condition],
    ) -> PatternRestriction:
        """
        Restrict two wildcards using a callback receiving their matched expressions.
        The callback runs only once both wildcards have values.
        Return `True` to accept, `False` to reject, or `None` when undecidable.
        A returned `Condition` is evaluated explicitly and may also be undecidable.

        Examples
        --------
        >>> from symbolica import *
        >>> x_, y_ = S('x_', 'y_')
        >>> f = S('f')
        >>> e = f(1)*f(2)*f(3)
        >>> e = e.replace(f(x_)*f(y_), 1, x_.req_cmp(y_, lambda m1, m2: m1 + m2 == 4))

        Parameters
        ----------
        other: Expression | int | float | complex | Float | ComplexFloat | Decimal
            The other operand to combine or compare with.
        cmp_fn: Callable[[Expression, Expression], bool | None | Condition]
            The comparison callback applied to the matched values.
        """

    def req_lt(
        self, num: Expression | int | float | complex | Float | ComplexFloat | Decimal, cmp_any_atom=False
    ) -> PatternRestriction:
        """
        Create a pattern restriction that passes when the wildcard is smaller than a number `num`.
        If the matched wildcard is not a number, the pattern fails.

        When the option `cmp_any_atom` is set to `True`, this function compares atoms
        of any type. The result depends on the internal ordering and may change between
        different Symbolica versions.

        Examples
        --------
        >>> from symbolica import *
        >>> x_ = S('x_')
        >>> f = S('f')
        >>> e = f(1)*f(2)*f(3)
        >>> e = e.replace(f(x_), 1, x_.req_lt(2))

        Parameters
        ----------
        num: Expression | int | float | complex | Float | ComplexFloat | Decimal
            The value that the match is compared against.
        cmp_any_atom: Any
            Whether the comparison may be satisfied by any atom in the expression instead of only the whole match.
        """

    def req_gt(
        self, num: Expression | int | float | complex | Float | ComplexFloat | Decimal, cmp_any_atom=False
    ) -> PatternRestriction:
        """
        Create a pattern restriction that passes when the wildcard is greater than a number `num`.
        If the matched wildcard is not a number, the pattern fails.

        When the option `cmp_any_atom` is set to `True`, this function compares atoms
        of any type. The result depends on the internal ordering and may change between
        different Symbolica versions.

        Examples
        --------
        >>> from symbolica import *
        >>> x_ = S('x_')
        >>> f = S('f')
        >>> e = f(1)*f(2)*f(3)
        >>> e = e.replace(f(x_), 1, x_.req_gt(2))

        Parameters
        ----------
        num: Expression | int | float | complex | Float | ComplexFloat | Decimal
            The value that the match is compared against.
        cmp_any_atom: Any
            Whether the comparison may be satisfied by any atom in the expression instead of only the whole match.
        """

    def req_le(
        self, num: Expression | int | float | complex | Float | ComplexFloat | Decimal, cmp_any_atom=False
    ) -> PatternRestriction:
        """
        Create a pattern restriction that passes when the wildcard is smaller than or equal to a number `num`.
        If the matched wildcard is not a number, the pattern fails.

        When the option `cmp_any_atom` is set to `True`, this function compares atoms
        of any type. The result depends on the internal ordering and may change between
        different Symbolica versions.

        Examples
        --------
        >>> from symbolica import *
        >>> x_ = S('x_')
        >>> f = S('f')
        >>> e = f(1)*f(2)*f(3)
        >>> e = e.replace(f(x_), 1, x_.req_le(2))

        Parameters
        ----------
        num: Expression | int | float | complex | Float | ComplexFloat | Decimal
            The value that the match is compared against.
        cmp_any_atom: Any
            Whether the comparison may be satisfied by any atom in the expression instead of only the whole match.
        """

    def req_ge(
        self, num: Expression | int | float | complex | Float | ComplexFloat | Decimal, cmp_any_atom=False
    ) -> PatternRestriction:
        """
        Create a pattern restriction that passes when the wildcard is greater than or equal to a number `num`.
        If the matched wildcard is not a number, the pattern fails.

        When the option `cmp_any_atom` is set to `True`, this function compares atoms
        of any type. The result depends on the internal ordering and may change between
        different Symbolica versions.

        Examples
        --------
        >>> from symbolica import *
        >>> x_ = S('x_')
        >>> f = S('f')
        >>> e = f(1)*f(2)*f(3)
        >>> e = e.replace(f(x_), 1, x_.req_ge(2))

        Parameters
        ----------
        num: Expression | int | float | complex | Float | ComplexFloat | Decimal
            The value that the match is compared against.
        cmp_any_atom: Any
            Whether the comparison may be satisfied by any atom in the expression instead of only the whole match.
        """

    def req_cmp_lt(self, num: Expression, cmp_any_atom=False) -> PatternRestriction:
        """
        Create a pattern restriction that passes when the wildcard is smaller than another wildcard.
        If the matched wildcards are not a numbers, the pattern fails.

        When the option `cmp_any_atom` is set to `True`, this function compares atoms
        of any type. The result depends on the internal ordering and may change between
        different Symbolica versions.

        Examples
        --------
        >>> from symbolica import *
        >>> x_, y_ = S('x_', 'y_')
        >>> f = S('f')
        >>> e = f(1,2)
        >>> e = e.replace(f(x_,y_), 1, x_.req_cmp_lt(y_))

        Parameters
        ----------
        num: Expression
            The expression that the match is compared against.
        cmp_any_atom: Any
            Whether the comparison may be satisfied by any atom in the expression instead of only the whole match.
        """

    def req_cmp_gt(self, num: Expression, cmp_any_atom=False) -> PatternRestriction:
        """
        Create a pattern restriction that passes when the wildcard is greater than another wildcard.
        If the matched wildcards are not a numbers, the pattern fails.

        When the option `cmp_any_atom` is set to `True`, this function compares atoms
        of any type. The result depends on the internal ordering and may change between
        different Symbolica versions.

        Examples
        --------
        >>> from symbolica import *
        >>> x_, y_ = S('x_', 'y_')
        >>> f = S('f')
        >>> e = f(1,2)
        >>> e = e.replace(f(x_,y_), 1, x_.req_cmp_gt(y_))

        Parameters
        ----------
        num: Expression
            The expression that the match is compared against.
        cmp_any_atom: Any
            Whether the comparison may be satisfied by any atom in the expression instead of only the whole match.
        """

    def req_cmp_le(self, num: Expression, cmp_any_atom=False) -> PatternRestriction:
        """
        Create a pattern restriction that passes when the wildcard is smaller than or equal to another wildcard.
        If the matched wildcards are not a numbers, the pattern fails.

        When the option `cmp_any_atom` is set to `True`, this function compares atoms
        of any type. The result depends on the internal ordering and may change between
        different Symbolica versions.

        Examples
        --------
        >>> from symbolica import *
        >>> x_, y_ = S('x_', 'y_')
        >>> f = S('f')
        >>> e = f(1,2)
        >>> e = e.replace(f(x_,y_), 1, x_.req_cmp_le(y_))

        Parameters
        ----------
        num: Expression
            The expression that the match is compared against.
        cmp_any_atom: Any
            Whether the comparison may be satisfied by any atom in the expression instead of only the whole match.
        """

    def req_cmp_ge(self, num: Expression, cmp_any_atom=False) -> PatternRestriction:
        """
        Create a pattern restriction that passes when the wildcard is greater than or equal to another wildcard.
        If the matched wildcards are not a numbers, the pattern fails.

        When the option `cmp_any_atom` is set to `True`, this function compares atoms
        of any type. The result depends on the internal ordering and may change between
        different Symbolica versions.

        Examples
        --------
        >>> from symbolica import *
        >>> x_, y_ = S('x_', 'y_')
        >>> f = S('f')
        >>> e = f(1,2)
        >>> e = e.replace(f(x_,y_), 1, x_.req_cmp_ge(y_))

        Parameters
        ----------
        num: Expression
            The expression that the match is compared against.
        cmp_any_atom: Any
            Whether the comparison may be satisfied by any atom in the expression instead of only the whole match.
        """

    def __eq__(self, other: object) -> bool:
        """Compare structural equality and exact scalar values. Use .eq() for a deferred Condition."""

    def eq(
        self,
        other: Expression
        | HeldExpression
        | Transformer
        | int
        | float
        | complex
        | Float
        | ComplexFloat
        | Decimal,
    ) -> Condition:
        """Construct a deferred equality Condition for solve, matching, or Transformers.

        Predicate evaluation compares substituted expressions structurally, with exact-value equality for scalar numbers.
        """

    def __ne__(self, other: object) -> bool:
        """Compare structural equality and exact scalar values. Use .ne() for a deferred Condition."""

    def ne(
        self,
        other: Expression
        | HeldExpression
        | Transformer
        | int
        | float
        | complex
        | Float
        | ComplexFloat
        | Decimal,
    ) -> Condition:
        """Construct a deferred disequality Condition for solve, matching, or Transformers.

        Predicate evaluation compares substituted expressions structurally, with exact-value equality for scalar numbers.
        """

    def __lt__(
        self,
        other: Expression
        | int
        | float
        | complex
        | Decimal
        | Transformer
        | HeldExpression,
    ) -> Condition:
        """Construct a mathematical ordering Condition. Undecidable bool conversion raises TypeError."""

    def __le__(
        self,
        other: Expression
        | int
        | float
        | complex
        | Decimal
        | Transformer
        | HeldExpression,
    ) -> Condition:
        """Construct a mathematical ordering Condition. Undecidable bool conversion raises TypeError."""

    def __gt__(
        self,
        other: Expression
        | int
        | float
        | complex
        | Decimal
        | Transformer
        | HeldExpression,
    ) -> Condition:
        """Construct a mathematical ordering Condition. Undecidable bool conversion raises TypeError."""

    def __ge__(
        self,
        other: Expression
        | int
        | float
        | complex
        | Decimal
        | Transformer
        | HeldExpression,
    ) -> Condition:
        """Construct a mathematical ordering Condition. Undecidable bool conversion raises TypeError."""

    def compare_structure(self, other: Expression) -> int:
        """Return -1, 0, or 1 for internal structural ordering; this order may change between versions."""

    def __bool__(self) -> bool:
        """Return numeric truth for scalar numbers; raise TypeError for ambiguous symbolic truth."""

    def __iter__(self) -> Iterator[Expression]:
        """
        Create an iterator over all subexpressions of the expression.
        """

    def terms(self) -> Iterator[Expression]:
        """
        Create an iterator over all terms in the expression.
        """

    @overload
    def __getitem__(self, idx: int, /) -> Expression:
        """Get a child expression by index. Negative indices count from the end."""

    @overload
    def __getitem__(self, idx: slice, /) -> list[Expression]:
        """
        Get a slice of the expression's immediate children as a list.

        Slices follow Python's usual bounds and step rules, including reverse
        slices, and use the same child order as iteration. Leaf expressions
        cannot be indexed or sliced.

        Examples
        --------
        >>> f, x, y, z = S('f', 'x', 'y', 'z')
        >>> f(x, y, z)[1:]
        [y, z]
        >>> f(x, y, z)[::-1]
        [z, y, x]

        Parameters
        ----------
        idx: slice
            The slice to access.
        """

    def map(
        self,
        transformations: Transformer,
        n_cores: int | None = 1,
        stats_to_file: str | None = None,
    ) -> Expression:
        """
        Map the transformations to every term in the expression.
        The execution happens in parallel using `n_cores`.

        Examples
        --------
        >>> x, x_ = S('x', 'x_')
        >>> e = (1+x)**2
        >>> r = e.map(T().expand().replace(x, 6))
        >>> print(r)

        Parameters
        ----------
        transformations: Transformer
            The transformations to apply.
        n_cores: int, optional
            The number of CPU cores used for parallel execution.
        stats_to_file: str, optional
            If set, the output of the `stats` transformer will be written to a file in JSON format.
        """

    def set_coefficient_ring(self, vars: Sequence[Expression]) -> Expression:
        """
        Set the coefficient ring to contain the variables in the `vars` list.
        This will move all variables into a rational polynomial function.

        Parameters
        ----------
        vars : Sequence[Expression]
                A list of variables
        """

    def expand(
        self, var: Expression | None = None, via_poly: bool | None = None
    ) -> Expression:
        """
        Expand the expression. Optionally, expand in `var` only. `var` can be a variable or a function.
        If it is a variable, any function with that variable name is also expanded in.
        To expand in multiple functions at the same time, wrap them in a function with the same symbol first,
        using a match and replace, and then expand in that function.

        Using `via_poly=True` may give a significant speedup for large expressions.

        Examples
        --------
        >>> from symbolica import *
        >>> x, y, f, g = S('x', 'y', 'f', 'g')
        >>> e = (f(1) + g(2))*(f(3) + (y+1)**2)
        >>> print(e.expand(f))

        yields `f(1)*f(3)+f(3)*g(2)+(1+y)^2*f(1)+(1+y)^2*g(2)`.

        Parameters
        ----------
        var: Expression | None
            The variable to expand with respect to. If omitted, expand all variables.
        via_poly: bool | None
            Whether the operation should use an intermediate polynomial representation.
        """

    def expand_num(self) -> Expression:
        """
         Distribute numbers in the expression, for example: `2*(x+y)` -> `2*x+2*y`.

        Examples
        --------

        >>> from symbolica import *
        >>> x, y = S('x', 'y')
        >>> e = 3*(x+y)*(4*x+5*y)
        >>> print(e.expand_num())

        yields

        ```
        (3*x+3*y)*(4*x+5*y)
        ```
        """

    def collect(
        self,
        *x: Expression,
        key_map: Callable[[Expression], Expression] | None = None,
        coeff_map: Callable[[Expression], Expression] | None = None,
    ) -> Expression:
        """
        Collect terms involving the same power of the indeterminate(s) `x`.
        Return the list of key-coefficient pairs and the remainder that matched no key.

        Both the key (the quantity collected in) and its coefficient can be mapped using
        `key_map` and `coeff_map` respectively.

        Examples
        --------
        >>> from symbolica import *
        >>> x, y = S('x', 'y')
        >>> e = 5*x + x * y + x**2 + 5
        >>>
        >>> print(e.collect(x))  # x^2+x*(y+5)+5
        >>> from symbolica import *
        >>> x, y = S('x', 'y')
        >>> var, coeff = S('var', 'coeff')
        >>> e = 5*x + x * y + x**2 + 5
        >>>
        >>> print(e.collect(x, key_map=lambda x: var(x), coeff_map=lambda x: coeff(x)))

        yields `var(1)*coeff(5)+var(x)*coeff(y+5)+var(x^2)*coeff(1)`.

        Parameters
        ----------
        *x: Expression
            The variable(s) or function(s) to collect terms in
        key_map
            A function to be applied to the quantity collected in
        coeff_map
            A function to be applied to the coefficient
        """

    def collect_symbol(
        self,
        x: Expression,
        key_map: Callable[[Expression], Expression] | None = None,
        coeff_map: Callable[[Expression], Expression] | None = None,
    ) -> Expression:
        """
        Collect terms involving the same power of variables or functions with the name `x`.

        Both the *key* (the quantity collected in) and its coefficient can be mapped using
        `key_map` and `coeff_map` respectively.

        Examples
        --------

        >>> from symbolica import *
        >>> x, f = S('x', 'f')
        >>> e = f(1,2) + x*f(1,2)
        >>>
        >>> print(e.collect_symbol(f))  # (1+x)*f(1,2)
        Parameters
        ----------
        x: Expression
            The symbol to collect in
        key_map
            A function to be applied to the quantity collected in
        coeff_map
            A function to be applied to the coefficient
        """

    def collect_factors(self) -> Expression:
        """
        Collect common factors from (nested) sums.

        Examples
        --------

        >>> from symbolica import *
        >>> e = E('x*(x+y*x+x^2+y*(x+x^2))')
        >>> e.collect_factors()

        yields

        ```
        v1^2*(1+v1+v2+v2*(1+v1))
        ```
        """

    def collect_horner(self, vars: Sequence[Expression] | None = None) -> Expression:
        """
        Iteratively extract the minimal common powers of an indeterminate `v` for every term that contains `v`
        and continue to the next indeterminate in `variables`.
        This is a generalization of Horner's method for polynomials.

        If no variables are provided, a heuristically determined variable ordering is used
        that minimizes the number of operations.

        Examples
        --------

        >>> from symbolica import *
        >>> expr = E('v1 + v1*v2 + 2 v1*v2*v3 + v1^2 + v1^3*y + v1^4*z')
        >>> collected = expr.collect_horner([S('v1'), S('v2')])

        yields `v1*(1+v1*(1+v1*(v1*z+y))+v2*(1+2*v3))`.

        Parameters
        ----------
        vars: Sequence[Expression] | None
            The variables treated as polynomial variables, in the given order.
        """

    def collect_num(self) -> Expression:
        """
        Collect numerical factors by removing the content from additions.
        For example, `-2*x + 4*x^2 + 6*x^3` will be transformed into `-2*(x - 2*x^2 - 3*x^3)`.

        The first argument of the addition is normalized to a positive quantity.

        Examples
        --------

        >>> from symbolica import *
        >>> x, y = S('x', 'y')
        >>> e = (-3*x+6*y)*(2*x+2*y)
        >>> print(e.collect_num())

        yields

        ```
        -6*(x+y)*(x-2*y)
        ```
        """

    def collect_by_coefficient(self) -> Expression:
        """
        Collect terms that have the same numerical coefficient.
        For example, `2*x + 2*x^2 + x^3` will be transformed into `2*(x+x^2)+x^3`.

        Examples
        --------

        >>> from symbolica import *
        >>> x = S('x')
        >>> e = 2*x + 2*x**2 + x**3
        >>> print(e.collect_by_coefficient())

        yields

        ```
        x^3+2*(x+x^2)
        ```
        """

    def coefficient_list(
        self, *x: Expression
    ) -> Sequence[tuple[Expression, Expression]]:
        """
        Collect terms involving the same power of `x`, where `x` are variables or functions.
        Return the list of key-coefficient pairs.

        Examples
        --------

        >>> from symbolica import *
        >>> x, y = S('x', 'y')
        >>> e = 5*x + x * y + x**2 + 5
        >>>
        >>> for a in e.coefficient_list(x):
        >>>     print(a[0], a[1])

        yields
        ```
        x y+5
        x^2 1
        1 5
        ```

        Parameters
        ----------
        x: Expression
            The variables whose coefficient exponents should be listed.
        """

    def coefficient(self, x: Expression) -> Expression:
        """
        Collect terms involving the literal occurrence of `x`.

        Examples
        --------

        >>> from symbolica import *
        >>> x, y = S('x', 'y')
        >>> e = 5*x + x * y + x**2 + y*x**2
        >>> print(e.coefficient(x**2))

        yields

        ```
        y + 1
        ```

        Parameters
        ----------
        x: Expression
            The variable whose coefficient should be extracted.
        """

    def derivative(self, x: Expression) -> Expression:
        """
        Derive the expression w.r.t the variable `x`.

        Parameters
        ----------
        x: Expression
            The variable with respect to which to differentiate.
        """

    def series(
        self,
        x: Expression,
        expansion_point: Expression | int | float | complex | Float | ComplexFloat | Decimal,
        depth: int,
        depth_denom: int = 1,
        depth_is_absolute: bool = True,
    ) -> Series:
        """
        Series expand in `x` around `expansion_point`, including powers through
        `depth / depth_denom`. The remainder starts at `Series.get_absolute_order()`.

        Examples
        --------

        >>> p = E('cos(x)/(x+1)')
        >>> print(p.series(S('x'), 0, 3))

        yields `1-x+1/2*x^2-1/2*x^3+𝒪(x^4)`

        Parameters
        ----------

        x : Expression
            The variable to expand in.
        expansion_point : Expression | int | float | complex | Float | ComplexFloat | Decimal
            The point around which to expand.
        depth : int
            The depth of the expansion.
        depth_denom : int, optional
            The denominator of the depth (for a rational depth), by default 1.
        depth_is_absolute : bool, optional
            If `True`, `depth` is the absolute depth in `x`; if `False`, `depth` is the
            relative to the lowest order encountered in the expression.
        """

    def integrate(self, x: Expression) -> Expression:
        """
        Integrate the expression with respect to `x`.

        If the integral cannot be completely solved, the best-effort result is
        returned and may contain an unevaluated integral.

        Examples
        --------
        >>> from symbolica import *
        >>> x = S('x')
        >>> e = 1/(x**2+1)
        >>> print(e.integrate(x))  # atan(x)

        Parameters
        ----------
        x: Expression
            The variable with respect to which to integrate.
        """

    def integrate_with_steps(
        self, x: Expression
    ) -> tuple[Expression, str, list[IntegrationStep]]:
        """
        Integrate the expression and return the result, an overview of the steps, and each individual transformation step.

        Steps are ordered from the outer transformation to recursively solved
        subintegrals.

        Examples
        --------
        >>> from symbolica import *
        >>> x = S('x')
        >>> e = x/(1+x)
        >>> result, overview, steps = e.integrate_with_steps(x)
        >>> print(overview)

        yields

        ```
        ∫ x/(1+x) dx = ∫ 1-1/(1+x) dx
            ∫ 1-1/(1+x) dx = ∫ 1 dx+∫ 1/(-1-x) dx
                ∫ 1 dx = x
                ∫ -1/(1+x) dx = -log(1+x)
            = x-log(1+x)
        ```

        Parameters
        ----------
        x: Expression
            The variable with respect to which to integrate.
        """

    def apart(self, *variables: Expression) -> Expression:
        """
        Compute a partial fraction decomposition in the specified variables.

        A single variable uses univariate partial fractioning. Multiple variables
        use multivariate partial fractioning in the chosen variables. With no
        arguments, the expression is decomposed in all variables. Multivariate
        decomposition computes a Groebner basis and may be expensive.


        Examples
        --------

        >>> p = E('1/((x+y)*(x^2+x*y+1)(x+1))')
        >>> print(p.apart(S('x')))

        Multivariate partial fractioning:
        >>> p = E('(2y-x)/(y*(x+y)*(y-x))')
        >>> print(p.apart())

        yields `3/2*y^-1*(x+y)^-1+1/2*y^-1*(-x+y)^-1`

        Multivariate partial fractioning in chosen variables:
        >>> p = E('(2*y-x)/(y*(x+z*y)*(y-x))')
        >>> print(p.apart(S('x'), S('y')))

        Parameters
        ----------
        variables: Expression
            No variables for decomposition in all variables, one variable for
            univariate decomposition, or multiple chosen variables for
            multivariate decomposition.
        """

    def together(self) -> Expression:
        """
        Write the expression over a common denominator.

        Examples
        --------

        >>> from symbolica import *
        >>> p = E('v1^2/2+v1^3/v4*v2+v3/(1+v4)')
        >>> print(p.together())
        """

    def cancel(self) -> Expression:
        """
        Cancel common factors between numerators and denominators.
        Any non-canceling parts of the expression will not be rewritten.

        Examples
        --------

        >>> from symbolica import *
        >>> p = E('1+(y+1)^10*(x+1)/(x^2+2x+1)')
        >>> print(p.cancel())  # 1+(y+1)**10/(x+1)
        """

    def factor(
        self,
        complex: bool = False,
        extension: Sequence[Expression] | None = None,
    ) -> Expression:
        """
        Factor the expression over the rationals, over the complex rationals, or
        over an algebraic number field generated by `extension`.

        Examples
        --------

        >>> from symbolica import *
        >>> p = E('(6 + x)/(7776 + 6480*x + 2160*x^2 + 360*x^3 + 30*x^4 + x^5)')
        >>> print(p.factor())  # (x+6)**-4
        >>> E("x^2-2").factor(extension=[E("sqrt(2)")])

        Parameters
        ----------
        complex: bool
            If `True`, factor over the complex rationals.
        extension: Sequence[Expression] | None
            Algebraic generators of the field, adjoined in the given order.
            Algebraic numbers in the expression that the field does not contain
            yet are adjoined afterwards.
        """

    @overload
    def to_polynomial(
        self,
        *,
        extensions: Sequence[Expression],
        vars: Sequence[Expression] | None = None,
    ) -> NumberFieldPolynomial:
        """
        Convert the expression to a polynomial over an automatically constructed algebraic number field.

        The supplied generators are adjoined first, in the given order, followed by the
        algebraic coefficients of the expression that the field does not contain yet.
        An empty `extensions` sequence uses the algebraic coefficients of the
        expression only.

        Parameters
        ----------
        extensions: Sequence[Expression]
            Algebraic generators of the field, adjoined in the given order. Use an
            empty sequence for the algebraic coefficients of the expression only.
        vars: Sequence[Expression] | None
            The variables treated as polynomial variables, in the given order.
        """

    @overload
    def to_polynomial(
        self,
        *,
        vars: Sequence[Expression] | None = None,
        extensions: None = None,
    ) -> Polynomial:
        """
        Convert the expression to a polynomial, optionally, with the variable ordering specified in `vars`.
        All non-polynomial parts will be converted to new, independent variables.

        Parameters
        ----------
        vars: Sequence[Expression] | None
            The variables treated as polynomial variables, in the given order.
        """

    @overload
    def to_polynomial(
        self,
        *,
        minimal_poly: Polynomial,
        vars: Sequence[Expression] | None = None,
        extensions: None = None,
    ) -> NumberFieldPolynomial:
        """
        Convert the expression to a polynomial, optionally, with the variables and the ordering specified in `vars`.
        All non-polynomial elements will be converted to new independent variables.

        The coefficients will be converted to a number field with the minimal polynomial `minimal_poly`.
        The minimal polynomial must be a monic, irreducible univariate polynomial.

        Parameters
        ----------
        minimal_poly: Polynomial
            The minimal polynomial that defines the algebraic extension.
        vars: Sequence[Expression] | None
            The variables treated as polynomial variables, in the given order.
        """

    @overload
    def to_polynomial(
        self,
        modulus: int,
        power: tuple[int, Expression] | None = None,
        minimal_poly: Polynomial | None = None,
        vars: Sequence[Expression] | None = None,
        *,
        extensions: None = None,
    ) -> FiniteFieldPolynomial:
        """
        Convert the expression to a polynomial, optionally, with the variables and the ordering specified in `vars`.
        All non-polynomial elements will be converted to new independent variables.

        The coefficients will be converted to finite field elements modulo `modulus`.
        If on top a `power` is provided, for example `(2, a)`, the polynomial will be converted to the Galois field
        `GF(modulus^2)` where `a` is the variable of the minimal polynomial of the field.

        If a `minimal_poly` is provided, the Galois field will be created with `minimal_poly` as the minimal polynomial.

        Parameters
        ----------
        modulus: int
            The modulus that defines the finite field.
        power: tuple[int, Expression] | None
            The extension degree and generator that define the finite field.
        minimal_poly: Polynomial | None
            The minimal polynomial that defines the algebraic extension.
        vars: Sequence[Expression] | None
            The variables treated as polynomial variables, in the given order.
        """

    def to_rational_polynomial(
        self,
        vars: Sequence[Expression] | None = None,
    ) -> RationalPolynomial:
        """
        Convert the expression to a rational polynomial, optionally, with the variable ordering specified in `vars`.
        The latter is useful if it is known in advance that more variables may be added in the future to the
        rational polynomial through composition with other rational polynomials.

        All non-rational polynomial parts are converted to new, independent variables.

        Examples
        --------
        >>> a = E('(1 + 3*x1 + 5*x2 + 7*x3 + 9*x4 + 11*x5 + 13*x6 + 15*x7)^2 - 1').to_rational_polynomial()
        >>> print(a)

        Parameters
        ----------
        vars: Sequence[Expression] | None
            The variables treated as polynomial variables, in the given order.
        """

    def to_factorized_rational_polynomial(
        self, vars: Sequence[Expression] | None = None,
    ) -> FactorizedRationalPolynomial:
        """
        Convert to a rational polynomial with a factorized denominator.
        The optional `vars` list sets the variable order.
        """

    def match(
        self,
        lhs: Expression | int | float | complex | Float | ComplexFloat | Decimal,
        cond: PatternRestriction | Condition | None = None,
        min_level: int = 0,
        max_level: int | None = None,
        level_is_tree_depth: bool = False,
        partial: bool = True,
    ) -> MatchIterator:
        """
        Return an iterator over the pattern `self` matching to `lhs`.
        Restrictions on the pattern can be supplied through `cond`.

        `min_level` and `max_level` specify the inclusive matching bounds.
        The first level is 0 and the level is increased when going into a function or one level deeper in the expression tree,
        depending on `level_is_tree_depth`.

        Examples
        --------

        >>> x, x_ = S('x','x_')
        >>> f = S('f')
        >>> e = f(x)*f(1)*f(2)*f(3)
        >>> for match in e.match(f(x_)):
        >>>    for map in match:
        >>>        print(map[0],'=', map[1])

        Parameters
        ----------
        lhs: Expression | int | float | complex | Float | ComplexFloat | Decimal
            The expression to match against.
        cond: PatternRestriction | Condition | None
            An additional restriction that a match or replacement must satisfy.
        min_level: int
            The minimum level at which a match is allowed.
        max_level: int | None
            The maximum level at which a match is allowed.
        level_is_tree_depth: bool
            Whether levels should be measured by tree depth instead of function nesting.
        partial: bool
            Whether matches are allowed inside larger expressions instead of only at the top level.
        """

    def matches(
        self,
        lhs: Expression | int | float | complex | Float | ComplexFloat | Decimal,
        cond: PatternRestriction | Condition | None = None,
        min_level: int = 0,
        max_level: int | None = None,
        level_is_tree_depth: bool = False,
        partial: bool = True,
    ) -> Condition:
        """
        Test whether the pattern is found in the expression.
        Restrictions on the pattern can be supplied through `cond`.

        Examples
        --------

        >>> f = S('f')
        >>> if f(1).matches(f(2)):
        >>>    print('match')

        Parameters
        ----------
        lhs: Expression | int | float | complex | Float | ComplexFloat | Decimal
            The expression to match against.
        cond: PatternRestriction | Condition | None
            An additional restriction that a match or replacement must satisfy.
        min_level: int
            The minimum level at which a match is allowed.
        max_level: int | None
            The maximum level at which a match is allowed.
        level_is_tree_depth: bool
            Whether levels should be measured by tree depth instead of function nesting.
        partial: bool
            Whether matches are allowed inside larger expressions instead of only at the top level.
        """

    def replace_iter(
        self,
        lhs: Expression | int | float | complex | Float | ComplexFloat | Decimal,
        rhs: HeldExpression
        | Expression
        | Callable[[dict[Expression, Expression]], Expression]
        | int
        | float
        | complex
        | Float
        | ComplexFloat
        | Decimal,
        cond: PatternRestriction | Condition | None = None,
        min_level: int = 0,
        max_level: int | None = None,
        level_is_tree_depth: bool = False,
        partial: bool = True,
        allow_new_wildcards_on_rhs: bool = False,
    ) -> ReplaceIterator:
        """
        Return an iterator over the replacement of the pattern `self` on `lhs` by `rhs`.
        Restrictions on pattern can be supplied through `cond`.

        Examples
        --------

        >>> from symbolica import *
        >>> x_ = S('x_')
        >>> f = S('f')
        >>> e = f(1)*f(2)*f(3)
        >>> for r in e.replace_iter(f(x_), f(x_ + 1)):
        >>>     print(r)

        Yields:
        ```
        f(2)*f(2)*f(3)
        f(1)*f(3)*f(3)
        f(1)*f(2)*f(4)
        ```

        Parameters
        ----------
        lhs:
            The pattern to match.
        rhs:
            The right-hand side to replace the matched subexpression with. Can be a transformer, expression or a function that maps a dictionary of wildcards to an expression.
        cond:
            Conditions on the pattern.
        min_level: int, optional
            The minimum level at which the pattern is allowed to match. The first level is 0 and the level is increased when going into a function or one level deeper in the expression tree, depending on `level_is_tree_depth`.
        max_level: int | None, optional
            The maximum level at which the pattern is allowed to match. `None` means no maximum.
        level_is_tree_depth: bool, optional
            If set to `True`, the level is increased when going one level deeper in the expression tree.
        partial: bool, optional
            If set to `True`, allow the pattern to match to a part of a term. For example, with `partial=True`, the pattern `x+y` matches to `x+2+y`.
        allow_new_wildcards_on_rhs: bool, optional
            If set to `True`, allow wildcards that do not appear in the pattern on the right-hand side.
        """

    def replace(
        self,
        pattern: Expression | int | float | complex | Float | ComplexFloat | Decimal,
        rhs: HeldExpression
        | Expression
        | Callable[[dict[Expression, Expression]], Expression]
        | int
        | float
        | complex
        | Float
        | ComplexFloat
        | Decimal,
        cond: PatternRestriction | Condition | None = None,
        non_greedy_wildcards: Sequence[Expression] | None = None,
        min_level: int = 0,
        max_level: int | None = None,
        level_is_tree_depth: bool = False,
        partial: bool = True,
        allow_new_wildcards_on_rhs: bool = False,
        rhs_cache_size: int | None = None,
        repeat: bool = False,
        once: bool = False,
        bottom_up: bool = False,
        nested: bool = False,
    ) -> Expression:
        """
        Replace all subexpressions matching the pattern `pattern` by the right-hand side `rhs`.
        The right-hand side can be an expression with wildcards, a held expression (see :meth:`Expression.hold`) or
        a function that maps a dictionary of wildcards to an expression.

        Examples
        --------

        >>> x, w1_, w2_ = S('x','w1_','w2_')
        >>> f = S('f')
        >>> e = f(3,x)
        >>> r = e.replace(f(w1_,w2_), f(w1_ - 1, w2_**2), w1_ >= 1)
        >>> print(r)

        Parameters
        ----------
        self:
            The expression to match and replace on.
        pattern:
            The pattern to match.
        rhs:
            The right-hand side to replace the matched subexpression with. Can be a transformer, expression or a function that maps a dictionary of wildcards to an expression.
        cond: PatternRestriction | Condition, optional
            Conditions on the pattern.
        non_greedy_wildcards: Sequence[Expression], optional
            Wildcards that try to match as little as possible.
        min_level: int, optional
            The minimum level at which the pattern is allowed to match. The first level is 0 and the level is increased when going into a function or one level deeper in the expression tree, depending on `level_is_tree_depth`.
        max_level: int | None, optional
            The maximum level at which the pattern is allowed to match. `None` means no maximum.
        level_is_tree_depth: bool, optional
            If set to `True`, the level is increased when going one level deeper in the expression tree.
        partial: bool, optional
            If set to `True`, allow the pattern to match to a part of a term. For example, with `partial=True`, the pattern `x+y` matches to `x+2+y`.
        allow_new_wildcards_on_rhs: bool, optional
            If set to `True`, allow wildcards that do not appear in the pattern on the right-hand side.
        rhs_cache_size: int, optional
            Cache the first `rhs_cache_size` substituted patterns. If set to `None`, an internally determined cache size is used.
            **Warning**: caching should be disabled (`rhs_cache_size=0`) if the right-hand side contains side effects, such as updating a global variable.
        repeat: bool, optional
            If set to `True`, the entire operation will be repeated until there are no more matches.
        once: bool, optional
            If set to `True`, only the first match will be replaced, instead of all non-overlapping matches.
        bottom_up: bool, optional
            Replace deepest nested matches first instead of replacing the outermost matches first.
            For example, replacing `f(x_)` with `x_^2` in `f(f(x))` would yield `f(x)^2` with the default settings and `f(x^2)` with bottom-up replacement.
        nested: bool, optional
            Replace nested matches, starting from the deepest first and acting on the result of that replacement.
            For example, replacing `f(x_)` with `x_^2` in `f(f(x))` would yield `f(x)^2` with the default settings and `f(x^2)^2` with nested replacement.
        """

    def replace_multiple(
        self,
        replacements: Sequence[Replacement],
        repeat: bool = False,
        once: bool = False,
        bottom_up: bool = False,
        nested: bool = False,
    ) -> Expression:
        """
        Replace all atoms matching the patterns. See `replace` for more information.

        The entire operation can be repeated until there are no more matches using `repeat=True`.

        Examples
        --------

        >>> x, y, f = S('x', 'y', 'f')
        >>> e = f(x,y)
        >>> r = e.replace_multiple([Replacement(x, y), Replacement(y, x)])
        >>> print(r)  # f(y,x)

        Parameters
        ----------
        replacements: Sequence[Replacement]
            The list of replacements to apply.
        repeat: bool, optional
            If set to `True`, the entire operation will be repeated until there are no more matches.
        """

    def replace_wildcards(
        self, replacements: dict[Expression, Expression]
    ) -> Expression:
        """
        Replace all wildcards in the expression with the corresponding values in `replacements`.
        This function can be used to substitute the result from (see :meth:`Expression.match`)
        into its pattern.

        Examples
        --------

        >>> x, x_, f= S('x', 'x_', 'f')
        >>> e = 1 + x + f(2)
        >>> p = f(x_)
        >>> r = next(e.match(p))
        >>> p.replace_wildcards(r)
        f(2)

        Parameters
        ----------
        replacements: dict[Expression, Expression]
            A map of wildcards to their replacements.
        """

    @classmethod
    def solve(
        _cls,
        system: (
            Expression | Condition | bool | int | float | complex | Float | ComplexFloat | Decimal
            | Sequence[Expression | Condition | bool | int | float | complex | Float | ComplexFloat | Decimal]
        ),
        variables: Sequence[Expression], *,
        domain: SolveDomain | None = None,
    ) -> SolutionSet:
        """Find exact solutions to an equation or a system of equations.

        An expression represents an equation equal to zero; a list asks for solutions
        that satisfy every equation. The returned SolutionSet contains solution
        branches. Each branch maps solved variables directly to Expressions and may
        include conditions on when those assignments are valid.

        Examples
        --------
        Solve a linear system, then read an individual value or extract a dictionary:

        >>> from symbolica import Expression, S, Reals
        >>> x, y, a = S("x", "y", "a")
        >>> result = Expression.solve([x + y - 3, x - y - 1], [x, y])
        >>> result[0][x]
        2
        >>> dict(result[0])
        {x: 2, y: 1}

        Use ``eq`` to write a right-hand side. Python ``==`` tests equality immediately
        instead of constructing an equation:

        >>> Expression.solve(x.eq(2), [x])[0][x]
        2

        Nonlinear systems can have several solutions. Iterate over the result to
        collect them; their order is not guaranteed:

        >>> result = Expression.solve([x**2 + y**2 - 5, x*y - 2], [x, y])
        >>> len(result)
        4
        >>> points = [dict(branch) for branch in result]
        >>> {x: 1, y: 2} in points
        True

        Solutions are complex by default. Choose Reals to keep only real solutions:

        >>> len(Expression.solve(x**2 + 1, [x]))
        2
        >>> Expression.solve(x**2 + 1, [x], domain=Reals).is_empty()
        True
        >>> roots = Expression.solve(x**2 - 1, [x], domain=Reals)
        >>> {branch[x] for branch in roots} == {-1, 1}
        True

        A branch can describe a whole family. Free variables are omitted from its
        dictionary and are available through ``free_variables()``:

        >>> family = Expression.solve(x + y - 1, [x, y])
        >>> dict(family[0])
        {x: 1-y}
        >>> family[0].free_variables()
        [y]

        Symbols outside the variables list act as parameters. A symbolic answer may
        exclude some parameter values; inspect ``coverage_guard`` before substituting
        values. Excluded values may need to be solved separately:

        >>> result = Expression.solve(a*x - 1, [x])
        >>> result[0][x]
        1/a
        >>> print(result.coverage_guard)
        a != 0

        Other restrictions stay with the branch. For example, a denominator must
        remain nonzero even when it no longer appears in the answer:

        >>> branch = Expression.solve(x/y, [x, y])[0]
        >>> dict(branch)
        {x: 0}
        >>> print(branch.conditions()[0])
        y != 0

        Parameters
        ----------
        system: Expression, Condition, bool, number, or sequence of these
            Equation or equations to satisfy, written as expressions equal to zero
            or using ``eq``. Supports polynomial and rational equations and some
            equations involving rational powers. Inequalities and general Boolean
            combinations are not supported. True and an empty list impose no
            constraints; False has no solutions. Use exact coefficients, such as
            ``Expression.parse("1/10")`` instead of the Python float ``0.1``.
        variables: Sequence[Expression]
            Variables to solve for. Earlier variables are solved for preferentially,
            leaving later ones free when possible. For ``x + y = 1``, ``[x, y]``
            gives x = 1 - y; ``[y, x]`` gives y = 1 - x. Symbols outside this list
            are parameters.
        domain: SolveDomain | None
            Domain of variables and parameters: Complexes (default), Reals,
            Rationals, or Integers. Symbol attributes, such as ``is_integer=True``,
            can restrict individual symbols further. For example, Reals also treats
            parameters as real for this solve, without changing their attributes.
            Any domain restrictions that cannot be resolved remain in
            ``branch.conditions()``.
        """

    def nsolve(
        self,
        variable: Expression,
        init: Float | int | float | Decimal,
        prec: float = 1e-4,
        max_iterations: int = 1000,
    ) -> Float:
        """Find a real root with Newton's method, using the precision of init.

        Use Float(1, decimal_digits=80) for an 80-digit initial guess.
        The return value is always Float, including for native float inputs.
        """

    @classmethod
    def nsolve_system(
        _cls,
        system: Sequence[Expression | int | float | complex | Float | ComplexFloat | Decimal],
        variables: Sequence[Expression],
        init: Sequence[Float | int | float | Decimal],
        prec: float = 1e-4,
        max_iterations: int = 1000,
    ) -> list[Float]:
        """Find a common real root using the precision of the initial guesses."""

    @overload
    def evaluate(
        self,
        constants: dict[
            Expression, int | float | complex | Float | ComplexFloat | Decimal | tuple[Decimal, Decimal]
        ],
    ) -> complex:
        """
        Evaluate the expression, using a map of all constants and user functions.

        Examples
        --------
        >>> from symbolica import *
        >>> x, f = S('x', 'f')
        >>> e = E('cos(x)')*3 + f(2)
        >>> print(e.evaluate({x: 1, f(2): 4.}))

        Parameters
        ----------
        constants: dict[Expression, int | float | complex | Float | ComplexFloat | Decimal | tuple[Decimal, Decimal]]
            The constant substitutions applied during evaluation.
        decimal_digit_precision: int | None
            If omitted, evaluates at double precision and returns a complex.
            If specified, sets the working precision in decimal digits and returns a ComplexFloat.
        """

    @overload
    def evaluate(
        self,
        constants: dict[
            Expression, int | float | complex | Float | ComplexFloat | Decimal | tuple[Decimal, Decimal]
        ],
        decimal_digit_precision: int,
    ) -> ComplexFloat:
        """
        Evaluate the expression, using a map of all constants and user functions.

        Examples
        --------
        >>> from symbolica import *
        >>> x, f = S('x', 'f')
        >>> e = E('cos(x)')*3 + f(2)
        >>> print(e.evaluate({x: 1, f(2): 4.}))

        Parameters
        ----------
        constants: dict[Expression, int | float | complex | Float | ComplexFloat | Decimal | tuple[Decimal, Decimal]]
            The constant substitutions applied during evaluation.
        decimal_digit_precision: int
            If omitted, evaluates at double precision and returns a complex.
            If specified, sets the working precision in decimal digits and returns a ComplexFloat.
        """

    def evaluator(
        self,
        params: Sequence[Expression],
        functions: Sequence[FunctionDefinition] = [],
        iterations: int = 1,
        cpe_iterations: int | None = None,
        n_cores: int = 4,
        verbose: bool = False,
        jit_compile: bool = True,
        direct_translation: bool = True,
        jit_direct_translation: bool = False,
        jit_optimization_level: int = 3,
        jit_options: dict[str, str] = {},
        max_horner_scheme_variables: int = 500,
        max_common_pair_cache_entries: int = 1000000,
        max_common_pair_distance: int = 100,
        horner_use_cpe: bool = False,
    ) -> Evaluator:
        """
        Create an evaluator that can evaluate (nested) expressions in an optimized fashion.
        Function definitions can be provided with `functions`.
        All free parameters should be provided in the `params` list.

        If `KeyboardInterrupt` is triggered during the optimization, the optimization will stop and will yield the
        current best result.

        Examples
        --------
        >>> from symbolica import *
        >>> x, y, z, pi, f, g = S('x', 'y', 'z', 'pi', 'f', 'g')
        >>>
        >>> e1 = E("x + pi + cos(x) + f(g(x+1), x*2)")
        >>> fd = E("y^2 + z^2*y^2")
        >>> gd = E("y + 5")
        >>>
        >>> ev = e1.evaluator(
        >>>     [x],
        >>>     functions=[
        >>>         FunctionDefinition(f, [y, z], fd, inlining="never"),
        >>>         FunctionDefinition(g, [y], gd),
        >>>     ],
        >>> )
        >>> res = ev.evaluate([[1.], [2.], [3.]])  # evaluate at x=1, x=2, x=3
        >>> print(res)

        The built-in `if` yields `x+1` when `y != 0` and `x+2` when `y == 0`:

        >>> E("if(y, x + 1, x + 2)").evaluator([S("x"), S("y")])

        Parameters
        ----------
        params: Sequence[Expression]
            A list of free parameters.
        functions: Sequence[FunctionDefinition]
            Function definitions available to the evaluator.
        iterations: int, optional
            The number of Horner schemes to try.
        cpe_iterations: int | None, optional
            The maximum number of common-pair elimination iterations. If `None`, continue until no more pairs are eliminated.
        n_cores: int, optional
            The number of CPU cores used for the optimization.
        verbose: bool, optional
            Print the progress of the optimization.
        jit_compile: bool, optional
            Just-in-time compile the evaluator upon first use with SymJIT. This can provide
            significant performance improvements. In WebAssembly builds, such as Pyodide, the
            evaluator is compiled to WebAssembly; if that is not possible, for example because
            it uses a retained function body with several outputs, a `RuntimeWarning` is
            issued and the evaluator is interpreted.
        direct_translation: bool, optional
            If set to `True`, the optimized expression will be directly constructed from atoms without building a tree.
        jit_direct_translation: bool, optional
            If set to `True`, JIT compilation directly translates Symbolica instructions to SymJIT IR.
        jit_optimization_level: int, optional
            The optimization level to use for JIT compilation.
        jit_options: dict[str, str], optional
            A dictionary of options to pass to the JIT compiler.
        max_horner_scheme_variables: int, optional
            The maximum number of variables in a Horner scheme.
        max_common_pair_cache_entries: int, optional
            The maximum number of entries in the common pair cache.
        max_common_pair_distance: int, optional
            The maximum distance between common pairs. Used when clearing cache entries.
        horner_use_cpe: bool, optional
            If `False` (the default), rank Horner candidates using common-subexpression elimination only.
            If `True`, also run common-pair elimination for each candidate; this can improve the selected scheme but is more expensive.
            The selected scheme receives final common-pair elimination in either mode, controlled by `cpe_iterations`.
        """

    @classmethod
    def evaluator_multiple(
        _cls,
        exprs: Sequence[Expression],
        params: Sequence[Expression],
        functions: Sequence[FunctionDefinition] = [],
        iterations: int = 1,
        cpe_iterations: int | None = None,
        n_cores: int = 4,
        verbose: bool = False,
        jit_compile: bool = True,
        direct_translation: bool = True,
        jit_direct_translation: bool = False,
        jit_optimization_level: int = 3,
        jit_options: dict[str, str] = {},
        max_horner_scheme_variables: int = 500,
        max_common_pair_cache_entries: int = 1000000,
        max_common_pair_distance: int = 100,
        horner_use_cpe: bool = False,
    ) -> Evaluator:
        """
        Create an evaluator that can jointly evaluate (nested) expressions in an optimized fashion.
        See `Expression.evaluator()` for more information.

        Examples
        --------
        >>> from symbolica import *
        >>> x = S('x')
        >>> e1 = E("x^2 + 1")
        >>> e2 = E("x^2 + 2")
        >>> ev = Expression.evaluator_multiple([e1, e2], [x])

        will recycle the `x^2`

        Parameters
        ----------
        exprs: Sequence[Expression]
            The expressions to compile into a joint evaluator.
        params: Sequence[Expression]
            The evaluator parameters, in input order.
        functions: Sequence[FunctionDefinition]
            Function definitions available to the evaluator.
        iterations: int, optional
            The number of Horner schemes to try.
        cpe_iterations: int | None, optional
            The maximum number of common-pair elimination iterations. If `None`, continue until no more pairs are eliminated.
        n_cores: int, optional
            The number of CPU cores used for parallel optimization.
        verbose: bool, optional
            Whether verbose output should be enabled.
        jit_compile: bool, optional
            Whether JIT compilation should be enabled. In WebAssembly builds, such as Pyodide, an
            evaluator that cannot be compiled to WebAssembly is interpreted, with a `RuntimeWarning`.
        direct_translation: bool, optional
            Whether to prefer direct translation when compiling the evaluator.
        jit_direct_translation: bool, optional
            Whether to directly translate Symbolica instructions to SymJIT IR.
        jit_optimization_level: int, optional
            The optimization level to use for JIT compilation.
        jit_options: dict[str, str], optional
            A dictionary of options to pass to the JIT compiler.
        max_horner_scheme_variables: int, optional
            The maximum number of variables considered for Horner-scheme optimization.
        max_common_pair_cache_entries: int, optional
            The maximum number of common-subexpression pairs to cache.
        max_common_pair_distance: int, optional
            The maximum distance between factors when searching for common pairs.
        horner_use_cpe: bool, optional
            If `False` (the default), rank Horner candidates using common-subexpression elimination only.
            If `True`, also run common-pair elimination for each candidate; this can improve the selected scheme but is more expensive.
            The selected scheme receives final common-pair elimination in either mode, controlled by `cpe_iterations`.
        """

    def canonize_tensors(
        self, contracted_indices: Sequence[tuple[Expression | int, Expression | int]]
    ) -> tuple[
        Expression,
        list[tuple[Expression, Expression]],
        list[tuple[Expression, Expression]],
    ]:
        """
        Canonize (products of) tensors in the expression by relabeling repeated indices.
        The tensors must be written as functions, with its indices as the arguments.
        Subexpressions, constants and open indices are supported.

        If the contracted indices are distinguishable (for example in their dimension),
        you can provide a group marker as the second element in the tuple of the index
        specification.
        This makes sure that an index will not be renamed to an index from a different group.

        Returns the canonical expression, as well as the external indices and ordered dummy indices
        appearing in the canonical expression.

        Examples
        --------
        >>> g = S('g', is_symmetric=True)
        >>> fc = S('fc', is_cyclesymmetric=True)
        >>> mu1, mu2, mu3, mu4, k1 = S('mu1', 'mu2', 'mu3', 'mu4', 'k1')
        >>> e = g(mu2, mu3)*fc(mu4, mu2, k1, mu4, k1, mu3)
        >>> (r, external, dummy) = e.canonize_tensors([(mu1, 0), (mu2, 0), (mu3, 0), (mu4, 0)])
        >>> print(r)

        yields `g(mu1, mu2)*fc(mu1, mu3, mu2, k1, mu3, k1)`.

        Parameters
        ----------
        contracted_indices: Sequence[tuple[Expression | int, Expression | int]]
            The index patterns that should be treated as contracted, optionally grouped by a marker.
        """

class Replacement:
    """A replacement of a pattern by a right-hand side."""

    def __new__(
        cls,
        pattern: Expression | int | float | complex | Float | ComplexFloat | Decimal,
        rhs: HeldExpression
        | Expression
        | Callable[[dict[Expression, Expression]], Expression]
        | int
        | float
        | complex
        | Float
        | ComplexFloat
        | Decimal,
        cond: PatternRestriction | Condition | None = None,
        non_greedy_wildcards: Sequence[Expression] | None = None,
        min_level: int = 0,
        max_level: int | None = None,
        level_is_tree_depth: bool = False,
        partial: bool = True,
        allow_new_wildcards_on_rhs: bool = False,
        rhs_cache_size: int = 100,
    ) -> Replacement:
        """
        Create a new replacement. See `replace` for more information.

        Parameters
        ----------
        pattern: Expression | int | float | complex | Float | ComplexFloat | Decimal
            The left-hand-side pattern to match.
        rhs: HeldExpression | Expression | Callable[[dict[Expression, Expression]], Expression] | int | float | complex | Float | ComplexFloat | Decimal
            The right-hand-side operand.
        cond: PatternRestriction | Condition | None
            An additional restriction that a match or replacement must satisfy.
        non_greedy_wildcards: Sequence[Expression] | None
            Wildcards that should be matched non-greedily.
        min_level: int
            The minimum level at which a match is allowed.
        max_level: int | None
            The maximum level at which a match is allowed.
        level_is_tree_depth: bool
            Whether levels should be measured by tree depth instead of function nesting.
        partial: bool
            Whether matches are allowed inside larger expressions instead of only at the top level.
        allow_new_wildcards_on_rhs: bool
            Whether wildcards that appear only on the right-hand side are allowed.
        rhs_cache_size: int
            The cache size for memoizing right-hand-side evaluations.
        """

class PatternRestriction:
    """A restriction on wildcards."""

    def __and__(self, other: PatternRestriction) -> PatternRestriction:
        """
        Create a new pattern restriction that is the logical and operation between two restrictions (i.e., both should hold).

        Parameters
        ----------
        other: PatternRestriction
            The other operand to combine or compare with.
        """

    def __or__(self, other: PatternRestriction) -> PatternRestriction:
        """
        Create a new pattern restriction that is the logical 'or' operation between two restrictions (i.e., one of the two should hold).

        Parameters
        ----------
        other: PatternRestriction
            The other operand to combine or compare with.
        """

    def __invert__(self) -> PatternRestriction:
        """
        Create a new pattern restriction that takes the logical 'not' of the current restriction.
        """

    @classmethod
    def req_matches(
        _cls,
        match_fn: Callable[[dict[Expression, Expression]], bool | None | Condition],
    ) -> PatternRestriction:
        """
        Create a restriction from a callback receiving the currently matched wildcards.
        Return `True` to accept, `False` to reject, or `None` when undecidable.
        The dictionary may be incomplete: return `None` until the required wildcards
        are present. A completed match is accepted only when the restriction is true.
        A returned `Condition` is evaluated using the same three-valued contract.

        Examples
        --------
        >>> from symbolica import *
        >>> f, x_, y_, z_ = S('f', 'x_', 'y_', 'z_')
        >>> def ordered(m: dict[Expression, Expression]) -> bool | None:
        ...     if x_ not in m or y_ not in m:
        ...         return None
        ...     if m[x_] <= m[y_] is False:
        ...         return False
        ...     if z_ not in m:
        ...         return None
        ...     return (m[x_] <= m[y_]) & (m[y_] <= m[z_])
        >>> e = f(1, 2, 3).replace(f(x_, y_, z_), 1,
        ...     PatternRestriction.req_matches(ordered))
        >>> assert e == 1
        """

class Condition:
    """A deferred relation or logical combination consumed by Transformers, matching, and solve."""

    def eval(self) -> bool | None:
        """Evaluate, returning None for undecidable truth. Unbound Transformers need an execution input."""

    def __repr__(self) -> str: ...
    def _repr_html_(self) -> str: ...
    def __str__(self) -> str: ...
    def __bool__(self) -> bool:
        """Return known truth; raise TypeError when truth is undecidable."""

    def __and__(self, other: Condition) -> Condition:
        """
        Create a condition that is the logical and operation between two conditions (i.e., both should hold).

        Parameters
        ----------
        other: Condition
            The other operand to combine or compare with.
        """

    def __or__(self, other: Condition) -> Condition:
        """
        Create a condition that is the logical 'or' operation between two conditions (i.e., at least one of the two should hold).

        Parameters
        ----------
        other: Condition
            The other operand to combine or compare with.
        """

    def __invert__(self) -> Condition:
        """
        Create a condition that takes the logical 'not' of the current condition.
        """

    def to_req(self) -> PatternRestriction:
        """
        Convert the condition to a pattern restriction.
        """

class CompareOp:
    """One of the following comparison operators: `<`,`>`,`<=`,`>=`,`==`,`!=`."""

class HeldExpression:
    """A deferred symbolic computation. Call the object to execute it."""

    def __call__(self) -> Expression:
        """
        Execute a bound transformer. If the transformer is unbound,
        you can call it with an expression as an argument.

        Examples
        --------
        >>> from symbolica import *
        >>> x = S('x')
        >>> e = (x+1)**5
        >>> e = e.hold(T().expand())()
        >>> print(e)
        """

    def __eq__(self, other: object) -> bool:
        """Compare object identity without executing the computation. Use .eq() for a deferred Condition."""

    def eq(
        self,
        other: Expression
        | HeldExpression
        | Transformer
        | int
        | float
        | complex
        | Float
        | ComplexFloat
        | Decimal,
    ) -> Condition:
        """Construct a deferred equality Condition for solve, matching, or Transformers.

        Predicate evaluation compares substituted expressions structurally, with exact-value equality for scalar numbers.
        """

    def __ne__(self, other: object) -> bool:
        """Compare object identity without executing the computation. Use .ne() for a deferred Condition."""

    def ne(
        self,
        other: Expression
        | HeldExpression
        | Transformer
        | int
        | float
        | complex
        | Float
        | ComplexFloat
        | Decimal,
    ) -> Condition:
        """Construct a deferred disequality Condition for solve, matching, or Transformers.

        Predicate evaluation compares substituted expressions structurally, with exact-value equality for scalar numbers.
        """

    def __lt__(
        self,
        other: HeldExpression
        | Transformer
        | Expression
        | int
        | float
        | complex
        | Float
        | ComplexFloat
        | Decimal,
    ) -> Condition:
        """
        Construct a deferred Condition using mathematical real ordering after execution. Unknown truth is not false.

        Parameters
        ----------
        other: HeldExpression | Transformer | Expression | int | float | complex | Float | ComplexFloat | Decimal
            The other operand to combine or compare with.
        """

    def __le__(
        self,
        other: HeldExpression
        | Transformer
        | Expression
        | int
        | float
        | complex
        | Float
        | ComplexFloat
        | Decimal,
    ) -> Condition:
        """
        Construct a deferred Condition using mathematical real ordering after execution. Unknown truth is not false.

        Parameters
        ----------
        other: HeldExpression | Transformer | Expression | int | float | complex | Float | ComplexFloat | Decimal
            The other operand to combine or compare with.
        """

    def __gt__(
        self,
        other: HeldExpression
        | Transformer
        | Expression
        | int
        | float
        | complex
        | Float
        | ComplexFloat
        | Decimal,
    ) -> Condition:
        """
        Construct a deferred Condition using mathematical real ordering after execution. Unknown truth is not false.

        Parameters
        ----------
        other: HeldExpression | Transformer | Expression | int | float | complex | Float | ComplexFloat | Decimal
            The other operand to combine or compare with.
        """

    def __ge__(
        self,
        other: HeldExpression
        | Transformer
        | Expression
        | int
        | float
        | complex
        | Float
        | ComplexFloat
        | Decimal,
    ) -> Condition:
        """
        Construct a deferred Condition using mathematical real ordering after execution. Unknown truth is not false.

        Parameters
        ----------
        other: HeldExpression | Transformer | Expression | int | float | complex | Float | ComplexFloat | Decimal
            The other operand to combine or compare with.
        """

    def is_type(self, atom_type: AtomType) -> Condition:
        """
        Test if the transformed expression is of a certain type.

        Parameters
        ----------
        atom_type: AtomType
            The atom type to test or require.
        """

    def contains(
        self, element: HeldExpression | Expression | int | float | complex | Float | ComplexFloat | Decimal
    ) -> Condition:
        """
        Create a transformer that checks if the expression contains the given `element`.

        Parameters
        ----------
        element: HeldExpression | Expression | int | float | complex | Float | ComplexFloat | Decimal
            The element that should be contained in the expression.
        """

    def matches(
        self,
        lhs: Expression | int | float | complex | Float | ComplexFloat | Decimal,
        cond: PatternRestriction | Condition | None = None,
        min_level: int = 0,
        max_level: int | None = None,
        level_is_tree_depth: bool = False,
        partial: bool = True,
    ) -> Condition:
        """
        Create a transformer that tests whether the pattern is found in the expression.
        Restrictions on the pattern can be supplied through `cond`.

        Parameters
        ----------
        lhs: Expression | int | float | complex | Float | ComplexFloat | Decimal
            The expression to match against.
        cond: PatternRestriction | Condition | None
            An additional restriction that a match or replacement must satisfy.
        min_level: int
            The minimum level at which a match is allowed.
        max_level: int | None
            The maximum level at which a match is allowed.
        level_is_tree_depth: bool
            Whether levels should be measured by tree depth instead of function nesting.
        partial: bool
            Whether matches are allowed inside larger expressions instead of only at the top level.
        """

    def __add__(
        self,
        other: HeldExpression
        | Transformer
        | Expression
        | int
        | float
        | complex
        | Float
        | ComplexFloat
        | Decimal,
    ) -> HeldExpression:
        """
        Add this transformer to `other`, returning the result.

        Parameters
        ----------
        other: HeldExpression | Transformer | Expression | int | float | complex | Float | ComplexFloat | Decimal
            The other operand to combine or compare with.
        """

    def __radd__(
        self,
        other: HeldExpression
        | Transformer
        | Expression
        | int
        | float
        | complex
        | Float
        | ComplexFloat
        | Decimal,
    ) -> HeldExpression:
        """
        Add this transformer to `other`, returning the result.

        Parameters
        ----------
        other: HeldExpression | Transformer | Expression | int | float | complex | Float | ComplexFloat | Decimal
            The other operand to combine or compare with.
        """

    def __sub__(
        self,
        other: HeldExpression
        | Transformer
        | Expression
        | int
        | float
        | complex
        | Float
        | ComplexFloat
        | Decimal,
    ) -> HeldExpression:
        """
        Subtract `other` from this transformer, returning the result.

        Parameters
        ----------
        other: HeldExpression | Transformer | Expression | int | float | complex | Float | ComplexFloat | Decimal
            The other operand to combine or compare with.
        """

    def __rsub__(
        self,
        other: HeldExpression
        | Transformer
        | Expression
        | int
        | float
        | complex
        | Float
        | ComplexFloat
        | Decimal,
    ) -> HeldExpression:
        """
        Subtract this transformer from `other`, returning the result.

        Parameters
        ----------
        other: HeldExpression | Transformer | Expression | int | float | complex | Float | ComplexFloat | Decimal
            The other operand to combine or compare with.
        """

    def __mul__(
        self,
        other: HeldExpression
        | Transformer
        | Expression
        | int
        | float
        | complex
        | Float
        | ComplexFloat
        | Decimal,
    ) -> HeldExpression:
        """
        Add this transformer to `other`, returning the result.

        Parameters
        ----------
        other: HeldExpression | Transformer | Expression | int | float | complex | Float | ComplexFloat | Decimal
            The other operand to combine or compare with.
        """

    def __rmul__(
        self,
        other: HeldExpression
        | Transformer
        | Expression
        | int
        | float
        | complex
        | Float
        | ComplexFloat
        | Decimal,
    ) -> HeldExpression:
        """
        Add this transformer to `other`, returning the result.

        Parameters
        ----------
        other: HeldExpression | Transformer | Expression | int | float | complex | Float | ComplexFloat | Decimal
            The other operand to combine or compare with.
        """

    def __truediv__(
        self,
        other: HeldExpression
        | Transformer
        | Expression
        | int
        | float
        | complex
        | Float
        | ComplexFloat
        | Decimal,
    ) -> HeldExpression:
        """
        Divide this transformer by `other`, returning the result.

        Parameters
        ----------
        other: HeldExpression | Transformer | Expression | int | float | complex | Float | ComplexFloat | Decimal
            The other operand to combine or compare with.
        """

    def __rtruediv__(
        self,
        other: HeldExpression
        | Transformer
        | Expression
        | int
        | float
        | complex
        | Float
        | ComplexFloat
        | Decimal,
    ) -> HeldExpression:
        """
        Divide `other` by this transformer, returning the result.

        Parameters
        ----------
        other: HeldExpression | Transformer | Expression | int | float | complex | Float | ComplexFloat | Decimal
            The other operand to combine or compare with.
        """

    def __pow__(
        self, exp: HeldExpression | Expression | int | float | complex | Float | ComplexFloat | Decimal
    ) -> HeldExpression:
        """
        Take `self` to power `exp`, returning the result.

        Parameters
        ----------
        exp: HeldExpression | Expression | int | float | complex | Float | ComplexFloat | Decimal
            The exponent.
        """

    def __rpow__(
        self, base: HeldExpression | Expression | int | float | complex | Float | ComplexFloat | Decimal
    ) -> HeldExpression:
        """
        Take `base` to power `self`, returning the result.

        Parameters
        ----------
        base: HeldExpression | Expression | int | float | complex | Float | ComplexFloat | Decimal
            The base expression.
        """

    def __xor__(self, a: Any) -> HeldExpression:
        """
        Returns a warning that `**` should be used instead of `^` for taking a power.

        Parameters
        ----------
        a: Any
            The operand passed with `^`; use `**` for exponentiation instead.
        """

    def __rxor__(self, a: Any) -> HeldExpression:
        """
        Returns a warning that `**` should be used instead of `^` for taking a power.

        Parameters
        ----------
        a: Any
            The operand passed with `^`; use `**` for exponentiation instead.
        """

    def __neg__(self) -> HeldExpression:
        """
        Negate the current transformer, returning the result.
        """

class Transformer:
    """Operations that transform an expression."""

    def __new__(_cls) -> Transformer:
        """
        Create a new transformer for a term provided by `Expression.map`.
        """

    def __call__(
        self,
        expr: Expression | int | float | complex | Float | ComplexFloat | Decimal,
        stats_to_file: str | None = None,
    ) -> Expression:
        """
        Execute an unbound transformer on the given expression. If the transformer
        is bound, use `execute()` instead.

        Examples
        --------
        >>> x = S('x')
        >>> e = T().expand()((1+x)**2)

        Parameters
        ----------
        expr: Expression
            The expression to transform.
        stats_to_file: str, optional
            If set, the output of the `stats` transformer will be written to a file in JSON format.
        """

    def if_then(
        self,
        condition: Condition,
        if_block: Transformer,
        else_block: Transformer | None = None,
    ) -> Transformer:
        """
        Evaluate the condition and apply the `if_block` if the condition is true, otherwise apply the `else_block`.
        The expression that is the input of the transformer is the input for the condition, the `if_block` and the `else_block`.

        Examples
        --------
        >>> t = T().map_terms(T().if_then(T().contains(x), T().print()))
        >>> t(x + y + 4)

        prints `x`.

        Parameters
        ----------
        condition: Condition
            The condition to evaluate.
        if_block: Transformer
            The transformer to apply when the condition is true.
        else_block: Transformer | None
            The transformer to apply when the condition is false.
        """

    def if_changed(
        self,
        condition: Transformer,
        if_block: Transformer,
        else_block: Transformer | None = None,
    ) -> Transformer:
        """
        Execute the `condition` transformer. If the result of the `condition` transformer is different from the input expression,
        apply the `if_block`, otherwise apply the `else_block`. The input expression of the `if_block` is the output
        of the `condition` transformer.

        Examples
        --------
        >>> t = T().map_terms(T().if_changed(T().replace(x, y), T().print()))
        >>> print(t(x + y + 4))

        prints
        ```
        y
        2*y+4
        ```

        Parameters
        ----------
        condition: Transformer
            The condition to evaluate.
        if_block: Transformer
            The transformer to apply when the condition is true.
        else_block: Transformer | None
            The transformer to apply when the condition is false.
        """

    def break_chain(self) -> Transformer:
        """
        Break the current chain and all higher-level chains containing `if` transformers.

        Examples
        --------
        >>> from symbolica import *
        >>> t = T().map_terms(T().repeat(
        >>>     T().replace(y, 4),
        >>>     T().if_changed(T().replace(x, y),
        >>>                 T().break_chain()),
        >>>     T().print()  # print of y is never reached
        >>> ))
        >>> print(t(x))
        """

    def expand(
        self, var: Expression | None = None, via_poly: bool | None = None
    ) -> Transformer:
        """
        Create a transformer that expands products and powers. Optionally, expand in `var` only.

        Using `via_poly=True` may give a significant speedup for large expressions.

        Examples
        --------
        >>> from symbolica import *
        >>> x, x_ = S('x', 'x_')
        >>> f = S('f')
        >>> e = f((x+1)**2).replace(f(x_), x_.hold(T().expand()))
        >>> print(e)

        Parameters
        ----------
        var: Expression | None
            The variable to expand with respect to. If omitted, expand all variables.
        via_poly: bool | None
            Whether the operation should use an intermediate polynomial representation.
        """

    def expand_num(self) -> Expression:
        """
        Create a transformer that distributes numbers in the expression, for example: `2*(x+y)` -> `2*x+2*y`.

        Examples
        --------

        >>> from symbolica import *
        >>> x, y = S('x', 'y')
        >>> e = 3*(x+y)*(4*x+5*y)
        >>> print(T().expand_num()(e))

        yields

        ```
        (3*x+3*y)*(4*x+5*y)
        ```
        """

    def prod(self) -> Transformer:
        """
        Create a transformer that computes the product of a list of arguments.

        Examples
        --------
        >>> from symbolica import *
        >>> x__ = S('x__')
        >>> f = S('f')
        >>> e = f(2,3).replace(f(x__), x__.hold(T().prod()))
        >>> print(e)
        """

    def sum(self) -> Transformer:
        """
        Create a transformer that computes the sum of a list of arguments.

        Examples
        --------
        >>> from symbolica import *
        >>> x__ = S('x__')
        >>> f = S('f')
        >>> e = f(2,3).replace(f(x__), x__.hold(T().sum()))
        >>> print(e)
        """

    def nargs(self, only_for_arg_fun: bool = False) -> Transformer:
        """
        Create a transformer that returns the number of arguments.
        If the argument is not a function, return 0.

        If `only_for_arg_fun` is `True`, only count the number of arguments
        in the `arg()` function and return 1 if the input is not `arg`.
        This is useful for obtaining the length of a range during pattern matching.

        Examples
        --------
        >>> from symbolica import *
        >>> x__ = S('x__')
        >>> f = S('f')
        >>> e = f(2,3,4).replace(f(x__), x__.hold(T().nargs()))
        >>> print(e)

        Parameters
        ----------
        only_for_arg_fun: bool
            Whether the transformer should only count arguments of `arg(...)`.
        """

    def sort(self) -> Transformer:
        """
        Create a transformer that sorts a list of arguments.

        Examples
        --------
        >>> from symbolica import *
        >>> x__ = S('x__')
        >>> f = S('f')
        >>> e = f(3,2,1).replace(f(x__), x__.hold(T().sort()))
        >>> print(e)
        """

    def cycle_symmetrize(self) -> Transformer:
        """
        Create a transformer that cycle-symmetrizes a function.

        Examples
        --------
        >>> from symbolica import *
        >>> x_ = S('x__')
        >>> f = S('f')
        >>> e = f(1,2,4,1,2,3).replace(f(x__), x_.hold(T().cycle_symmetrize()))
        >>> print(e)  # f(1,2,3,1,2,4)
        """

    def deduplicate(self) -> Transformer:
        """
        Create a transformer that removes elements from a list if they occur
        earlier in the list as well.

        Examples
        --------
        >>> from symbolica import *
        >>> x__ = S('x__')
        >>> f = S('f')
        >>> e = f(1,2,1,2).replace(f(x__), x__.hold(T().deduplicate()))
        >>> print(e)  # f(1,2)
        """

    def from_coeff(self) -> Transformer:
        """
        Create a transformer that extracts a rational polynomial from a coefficient.

        Examples
        --------
        >>> from symbolica import *
        >>> e = Expression.COEFF((x**2+1)/y**2).hold(T().from_coeff())
        >>> print(e)
        """

    def split(self) -> Transformer:
        """
        Create a transformer that split a sum or product into a list of arguments.

        Examples
        --------
        >>> from symbolica import *
        >>> x, x__ = S('x', 'x__')
        >>> f = S('f')
        >>> e = (x + 1).replace(x__, f(x_.hold(T().split())))
        >>> print(e)
        """

    def linearize(self, symbols: Sequence[Expression] | None) -> Transformer:
        """
        Create a transformer that linearizes a function, optionally extracting `symbols`
        as well.

        Examples
        --------

        >>> from symbolica import *
        >>> x, y, z, w, f, x__ = S('x', 'y', 'z', 'w', 'f', 'x__')
        >>> e = f(x+y, 4*z*w+3).replace(f(x__), f(x__).hold(T().linearize([z])))
        >>> print(e)  # f(x,3)+f(y,3)+4*z*f(x,w)+4*z*f(y,w)
        Parameters
        ----------
        symbols: Sequence[Expression] | None
            The symbols to linearize with respect to.
        """

    def partitions(
        self,
        bins: Sequence[tuple[Transformer | Expression, int]],
        fill_last: bool = False,
        repeat: bool = False,
    ) -> Transformer:
        """
        Create a transformer that partitions a list of arguments into named bins of a given length,
        returning all partitions and their multiplicity.

        If the unordered list `elements` is larger than the bins, setting the flag `fill_last`
        will add all remaining elements to the last bin.

        Setting the flag `repeat` means that the bins will be repeated to exactly fit all elements,
        if possible.

        Note that the functions names to be provided for the bin names must be generated through `Expression.var`.

        Examples
        --------
        >>> from symbolica import *
        >>> x_, f_id, g_id = S('x__', 'f', 'g')
        >>> f = S('f')
        >>> e = f(1,2,1,3).replace(f(x_), x_.hold(T().partitions([(f_id, 2), (g_id, 1), (f_id, 1)])))
        >>> print(e)

        yields:
        ```
        2*f(1)*f(1,2)*g(3)+2*f(1)*f(1,3)*g(2)+2*f(1)*f(2,3)*g(1)+f(2)*f(1,1)*g(3)+2*f(2)*f(1,3)*g(1)+f(3)*f(1,1)*g(2)+2*f(3)*f(1,2)*g(1)
        ```

        Parameters
        ----------
        bins: Sequence[tuple[Transformer | Expression, int]]
            The output bins and their required lengths.
        fill_last: bool
            Whether any remaining elements should be placed in the last bin.
        repeat: bool
            Whether the transformation should be applied repeatedly until it no longer changes the expression.
        """

    def permutations(self, function_name: Transformer | Expression) -> Transformer:
        """
        Create a transformer that generates all permutations of a list of arguments.

        Examples
        --------
        >>> from symbolica import *
        >>> x_, f_id = S('x__', 'f')
        >>> f = S('f')
        >>> e = f(1,2,1,2).replace(f(x_), x_.hold(T().permutations(f_id)))
        >>> print(e)

        yields:
        ```
        4*f(1,1,2,2)+4*f(1,2,1,2)+4*f(1,2,2,1)+4*f(2,1,1,2)+4*f(2,1,2,1)+4*f(2,2,1,1)
        ```

        Parameters
        ----------
        function_name: Transformer | Expression
            The function symbol used to wrap each generated permutation.
        """

    def map(
        self, f: Callable[[Expression], Expression | int | float | complex | Float | ComplexFloat | Decimal]
    ) -> Transformer:
        """
        Create a transformer that applies a Python function.

        Examples
        --------
        >>> from symbolica import *
        >>> x_ = S('x_')
        >>> f = S('f')
        >>> e = f(2).replace(f(x_), x_.hold(T().map(lambda r: r**2)))
        >>> print(e)

        Parameters
        ----------
        f: Callable[[Expression], Expression | int | float | complex | Float | ComplexFloat | Decimal]
            The callback or function to apply.
        """

    def map_terms(self, *transformers: Transformer, n_cores: int = 1) -> Transformer:
        """
        Map a chain of transformer over the terms of the expression, optionally using multiple cores.

        Examples
        --------
        >>> from symbolica import *
        >>> x, y = S('x', 'y')
        >>> t = T().map_terms(T().print(), n_cores=2)
        >>> e = t(x + y)

        Parameters
        ----------
        transformers: Transformer
            The transformers to chain or apply.
        n_cores: int
            The number of CPU cores used to map over terms.
        """

    def for_each(self, *transformers: Transformer) -> Transformer:
        """
        Create a transformer that applies a transformer chain to every argument of the `arg()` function.
        If the input is not `arg()`, the transformer is applied to the input.

        Examples
        --------
        >>> from symbolica import *
        >>> x = S('x')
        >>> f = S('f')
        >>> t = T().split().for_each(T().map(f))
        >>> e = t(1+x)

        Parameters
        ----------
        transformers: Transformer
            The transformers to chain or apply.
        """

    def check_interrupt(self) -> Transformer:
        """
        Create a transformer that checks for a Python interrupt,
        such as ctrl-c and aborts the current transformer.

        Examples
        --------
        >>> from symbolica import *
        >>> x_ = S('x_')
        >>> f = S('f')
        >>> t = T().replace(f(x_), f(x_ + 1)).check_interrupt()
        >>> t(f(10))
        """

    def repeat(self, *transformers: Transformer) -> Transformer:
        """
        Create a transformer that repeatedly executes the arguments in order
        until there are no more changes.
        The output from one transformer is inserted into the next.

        Examples
        --------
        >>> from symbolica import *
        >>> x_ = S('x_')
        >>> f = S('f')
        >>> t = T().repeat(
        >>>     T().expand(),
        >>>     T().replace(f(x_), f(x_ - 1) + f(x_ - 2), x_.req_gt(1))
        >>> )
        >>> e = t(f(5))

        Parameters
        ----------
        transformers: Transformer
            The transformers to chain or apply.
        """

    def chain(self, *transformers: Transformer) -> Transformer:
        """
        Chain several transformers. `chain(A,B,C)` is the same as `A.B.C`,
        where `A`, `B`, `C` are transformers.

        Examples
        --------
        >>> from symbolica import *
        >>> x_ = S('x_')
        >>> f = S('f')
        >>> e = E("f(5)")
        >>> t = T().chain(
        >>>     T().expand(),
        >>>     T().replace(f(x_), f(5))
        >>> )
        >>> e = t(f(5))

        Parameters
        ----------
        transformers: Transformer
            The transformers to chain or apply.
        """

    def derivative(self, x: HeldExpression | Expression) -> Transformer:
        """
        Create a transformer that derives `self` w.r.t the variable `x`.

        Parameters
        ----------
        x: HeldExpression | Expression
            The variable with respect to which to differentiate.
        """

    def set_coefficient_ring(self, vars: Sequence[Expression]) -> Transformer:
        """
        Create a transformer that sets the coefficient ring to contain the variables in the `vars` list.
        This will move all variables into a rational polynomial function.

        Parameters
        ----------
        vars : Sequence[Expression]
                A list of variables
        """

    def collect(
        self,
        *x: Expression,
        key_map: Transformer | None = None,
        coeff_map: Transformer | None = None,
    ) -> Transformer:
        """
        Create a transformer that collects terms involving the same power of the indeterminate(s) `x`.
        Return the list of key-coefficient pairs and the remainder that matched no key.

        Both the key (the quantity collected in) and its coefficient can be mapped using
        `key_map` and `coeff_map` transformers respectively.

        Examples
        --------
        >>> from symbolica import *
        >>> x, y = S('x', 'y')
        >>> e = 5*x + x * y + x**2 + 5
        >>>
        >>> print(e.hold(T().collect(x).execute()))  # x^2+x*(y+5)+5
        >>> from symbolica import *
        >>> x, y, x_, var, coeff = S('x', 'y', 'x_', 'var', 'coeff')
        >>> e = 5*x + x * y + x**2 + 5
        >>> print(e.collect(
        ...     x,
        ...     key_map=T().replace(x_, var(x_)),
        ...     coeff_map=T().replace(x_, coeff(x_)),
        ... ))

        yields `var(1)*coeff(5)+var(x)*coeff(y+5)+var(x^2)*coeff(1)`.

        Parameters
        ----------
        *x: Expression
            The variable(s) or function(s) to collect terms in
        key_map: Transformer
            A transformer to be applied to the quantity collected in
        coeff_map: Transformer
            A transformer to be applied to the coefficient
        """

    def collect_symbol(
        self,
        x: Expression,
        key_map: Callable[[Expression], Expression] | None = None,
        coeff_map: Callable[[Expression], Expression] | None = None,
    ) -> Transformer:
        """
        Create a transformer that collects terms involving the same power of variables or functions with the name `x`.

        Both the *key* (the quantity collected in) and its coefficient can be mapped using
        `key_map` and `coeff_map` respectively.

        Examples
        --------

        >>> from symbolica import *
        >>> x, f = S('x', 'f')
        >>> e = f(1,2) + x*f(1,2)
        >>>
        >>> print(T().collect_symbol(x)(e))  # (1+x)*f(1,2)
        Parameters
        ----------
        x: Expression
            The symbol to collect in
        key_map: Transformer
            A transformer to be applied to the quantity collected in
        coeff_map: Transformer
            A transformer to be applied to the coefficient
        """

    def collect_factors(self) -> Transformer:
        """
        Create a transformer that collects common factors from (nested) sums.

        Examples
        --------

        >>> from symbolica import *
        >>> t = T().collect_factors()
        >>> t(E('x*(x+y*x+x^2+y*(x+x^2))'))

        yields

        ```
        v1^2*(1+v1+v2+v2*(1+v1))
        ```
        """

    def collect_horner(self, vars: Sequence[Expression] | None = None) -> Transformer:
        """
        Create a transformer that iteratively extracts the minimal common powers of an indeterminate `v` for every term that contains `v`
        and continues to the next indeterminate in `variables`.
        This is a generalization of Horner's method for polynomials.

        If no variables are provided, a heuristically determined variable ordering is used
        that minimizes the number of operations.

        Examples
        --------

        >>> from symbolica import *
        >>> expr = E('v1 + v1*v2 + 2 v1*v2*v3 + v1^2 + v1^3*y + v1^4*z')
        >>> collected = expr.hold(T().collect_horner([S('v1'), S('v2')]))()

        yields `v1*(1+v1*(1+v1*(v1*z+y))+v2*(1+2*v3))`.

        Parameters
        ----------
        vars: Sequence[Expression] | None
            The variables treated as polynomial variables, in the given order.
        """

    def collect_num(self) -> Transformer:
        """
        Create a transformer that collects numerical factors by removing the content from additions.
        For example, `-2*x + 4*x^2 + 6*x^3` will be transformed into `-2*(x - 2*x^2 - 3*x^3)`.

        The first argument of the addition is normalized to a positive quantity.

        Examples
        --------

        >>> from symbolica import *
        >>> x, y = S('x', 'y')
        >>> e = (-3*x+6*y)*(2*x+2*y)
        >>> print(T().collect_num()(e))

        yields

        ```
        -6*(x+y)*(x-2*y)
        ```
        """

    def collect_by_coefficient(self) -> Transformer:
        """
        Create a transformer that collects terms that have the same numerical coefficient.
        For example, `2*x + 2*x^2 + x^3` will be transformed into `2*(x+x^2)+x^3`.

        Examples
        --------

        >>> from symbolica import *
        >>> x = S('x')
        >>> e = 2*x + 2*x**2 + x**3
        >>> print(T().collect_by_coefficient()(e))

        yields

        ```
        x^3+2*(x+x^2)
        ```
        """

    def conjugate(self) -> Transformer:
        """
        Complex conjugate the expression.
        """

    def coefficient(self, x: Expression) -> Transformer:
        """
        Create a transformer that collects terms involving the literal occurrence of `x`.

        Parameters
        ----------
        x: Expression
            The variable whose coefficient should be extracted.
        """

    def apart(self, x: Expression) -> Transformer:
        """
        Create a transformer that computes the partial fraction decomposition in `x`.

        Parameters
        ----------
        x: Expression
            The variable with respect to which to perform the partial-fraction decomposition.
        """

    def together(self) -> Transformer:
        """
        Create a transformer that writes the expression over a common denominator.
        """

    def cancel(self) -> Transformer:
        """
        Create a transformer that cancels common factors between numerators and denominators.
        Any non-canceling parts of the expression will not be rewritten.
        """

    def factor(self, complex: bool = False) -> Transformer:
        """
        Create a transformer that factors the expression over the rationals, or over the complex rationals if `complex` is set to `True` or if an `i` is present in the expression.
        """

    def series(
        self,
        x: Expression,
        expansion_point: Expression | int | float | complex | Float | ComplexFloat | Decimal,
        depth: int,
        depth_denom: int = 1,
        depth_is_absolute: bool = True,
    ) -> Transformer:
        """
        Create a transformer that series expands in `x` around `expansion_point` to depth `depth`.

        Examples
        -------
        >>> from symbolica import *
        >>> x, y = S('x', 'y')
        >>> f = S('f')
        >>>
        >>> e = 2* x**2 * y + f(x)
        >>> e = e.series(x, 0, 2)
        >>>
        >>> print(e)

        yields `f(0)+x*der(1,f,0)+1/2*x^2*(der(2,f,0)+4*y)`.

        Parameters
        ----------
        x: Expression
            The variable around which the series is expanded.
        expansion_point: Expression | int | float | complex | Float | ComplexFloat | Decimal
            The point around which the series should be expanded.
        depth: int
            The numerator of the expansion depth.
        depth_denom: int
            The denominator of the fractional expansion depth.
        depth_is_absolute: bool
            Whether the requested depth is measured as an absolute order instead of relative to the leading term.
        """

    def replace(
        self,
        pat: HeldExpression | Expression | int | float | complex | Float | ComplexFloat | Decimal,
        rhs: HeldExpression
        | Expression
        | Callable[[dict[Expression, Expression]], Expression]
        | int
        | float
        | complex
        | Float
        | ComplexFloat
        | Decimal,
        cond: PatternRestriction | Condition | None = None,
        non_greedy_wildcards: Sequence[Expression] | None = None,
        min_level: int = 0,
        max_level: int | None = None,
        level_is_tree_depth: bool = False,
        partial: bool = True,
        allow_new_wildcards_on_rhs: bool = False,
        rhs_cache_size: int | None = None,
        once: bool = False,
        bottom_up: bool = False,
        nested: bool = False,
    ) -> Transformer:
        """
        Create a transformer that replaces all subexpressions matching the pattern `pat` by the right-hand side `rhs`.

        Examples
        --------

        >>> x, w1_, w2_ = S('x','w1_','w2_')
        >>> f = S('f')
        >>> t = T().replace(f(w1_, w2_), f(w1_ - 1, w2_**2), w1_ >= 1)
        >>> r = t(f(3,x))
        >>> print(r)

        Parameters
        ----------
        pat:
            The pattern to match.
        rhs:
            The right-hand side to replace the matched subexpression with. Can be a transformer, expression or a function that maps a dictionary of wildcards to an expression.
        cond:
            Conditions on the pattern.
        non_greedy_wildcards:
            Wildcards that try to match as little as possible.
        cond: PatternRestriction | Condition, optional
            Conditions on the pattern.
        non_greedy_wildcards: Sequence[Expression], optional
            Wildcards that try to match as little as possible.
        min_level: int, optional
            The minimum level at which the pattern is allowed to match. The first level is 0 and the level is increased when going into a function or one level deeper in the expression tree, depending on `level_is_tree_depth`.
        max_level: int | None, optional
            The maximum level at which the pattern is allowed to match. `None` means no maximum.
        level_is_tree_depth: bool, optional
            If set to `True`, the level is increased when going one level deeper in the expression tree.
        partial: bool, optional
            If set to `True`, allow the pattern to match to a part of a term. For example, with `partial=True`, the pattern `x+y` matches to `x+2+y`.
        allow_new_wildcards_on_rhs: bool, optional
            If set to `True`, allow wildcards that do not appear in the pattern on the right-hand side.
        rhs_cache_size: int, optional
            Cache the first `rhs_cache_size` substituted patterns. If set to `None`, an internally determined cache size is used.
            **Warning**: caching should be disabled (`rhs_cache_size=0`) if the right-hand side contains side effects, such as updating a global variable.
        once: bool, optional
            If set to `True`, only the first match will be replaced, instead of all non-overlapping matches.
        bottom_up: bool, optional
            Replace deepest nested matches first instead of replacing the outermost matches first.
            For example, replacing `f(x_)` with `x_^2` in `f(f(x))` would yield `f(x)^2` with the default settings and `f(x^2)` with bottom-up replacement.
        nested: bool, optional
            Replace nested matches, starting from the deepest first and acting on the result of that replacement.
            For example, replacing `f(x_)` with `x_^2` in `f(f(x))` would yield `f(x)^2` with the default settings and `f(x^2)^2` with nested replacement.
        """

    def replace_multiple(
        self,
        replacements: Sequence[Replacement],
        once: bool = False,
        bottom_up: bool = False,
        nested: bool = False,
    ) -> Transformer:
        """
        Create a transformer that replaces all atoms matching the patterns. See `replace` for more information.

        Examples
        --------

        >>> x, y, f = S('x', 'y', 'f')
        >>> t = T().replace_multiple([Replacement(x, y), Replacement(y, x)])
        >>> r = t(f(x,y))
        >>> print(r)

        Parameters
        ----------
        replacements: Sequence[Replacement]
            The replacements to apply.
        once: bool
            Whether only the first matching replacement should be applied.
        bottom_up: bool
            Whether the transformation should traverse the expression from leaves to root.
        nested: bool
            Whether matches created by replacements may be matched again inside the same pass.
        """

    def print(
        self,
        mode: PrintMode = PrintMode.Symbolica,
        max_line_length: int | None = 80,
        indentation: int = 4,
        fill_indented_lines: bool = True,
        terms_on_new_line: bool = False,
        color_top_level_sum: bool = True,
        color_builtin_symbols: bool = True,
        bracket_level_colors: Sequence[int] | None = [
            244,
            25,
            97,
            36,
            38,
            40,
            42,
            44,
            46,
            48,
            50,
            52,
            54,
            56,
            58,
            60,
        ],
        print_ring: bool = True,
        symmetric_representation_for_finite_field: bool = False,
        explicit_rational_polynomial: bool = False,
        number_thousands_separator: str | None = None,
        multiplication_operator: str | None = None,
        double_star_for_exponentiation: bool = False,
        function_brackets: tuple[str, str] = ("(", ")"),
        num_exp_as_superscript: bool = True,
        show_namespaces: bool = False,
        hide_namespace: str | None = None,
        include_attributes: bool = False,
        max_terms: int | None = None,
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None = None,
    ) -> Transformer:
        """
        Create a transformer that prints the expression.

        Examples
        --------
        >>> T().print(terms_on_new_line = True)

        Parameters
        ----------
        mode: PrintMode
            The mode that controls how the input is interpreted or formatted.
        max_line_length: int | None
            The preferred maximum line length before wrapping.
        indentation: int
            The number of spaces used for wrapped lines.
        fill_indented_lines: bool
            Whether wrapped lines should be padded to the configured indentation.
        terms_on_new_line: bool
            Whether wrapped output should place terms on separate lines.
        color_top_level_sum: bool
            Whether top-level sums should be colorized.
        color_builtin_symbols: bool
            Whether built-in symbols should be colorized.
        bracket_level_colors: Sequence[int] | None
            The colors assigned to successive nested bracket levels.
        print_ring: bool
            Whether the coefficient ring should be included in the printed output.
        symmetric_representation_for_finite_field: bool
            Whether finite-field elements should be printed using symmetric representatives.
        explicit_rational_polynomial: bool
            Whether rational polynomials should be printed explicitly as numerator and denominator.
        number_thousands_separator: str | None
            The separator inserted between groups of digits in printed integers.
        multiplication_operator: str | None
            Defaults to '·' in text and implicit multiplication in MathML. LaTeX and Typst always use implicit multiplication.
        double_star_for_exponentiation: bool
            Whether exponentiation should be printed as `**` instead of `^`.
        function_brackets: tuple[str, str]
            The opening and closing brackets used when printing function arguments.
        num_exp_as_superscript: bool
            Whether small integer exponents should be printed as superscripts.
        show_namespaces: bool
            Whether namespaces should be included in the formatted output.
        hide_namespace: str | None
            A namespace prefix to omit from printed symbol names.
        include_attributes: bool
            Whether symbol attributes should be included in the printed output.
        max_terms: int | None
            The maximum number of terms to print before truncating the output.
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None
            Custom print data passed through to custom print callbacks.
        """

    def stats(
        self,
        tag: str,
        transformer: Transformer,
        color_medium_change_threshold: float | None = 10.0,
        color_large_change_threshold: float | None = 100.0,
    ) -> Transformer:
        """
        Print statistics of a transformer, tagging it with `tag`.

        Examples
        --------
        >>> from symbolica import *
        >>> x_ = S('x_')
        >>> f = S('f')
        >>> t = T().stats('replace', T().replace(f(x_), 1)).execute()
        >>> t(eE('f(5)'))

        yields
        ```
        Stats for replace:
            In  │ 1 │  10.00 B │
            Out │ 1 │   3.00 B │ ⧗ 40.15µs
        ```

        Parameters
        ----------
        tag: str
            The tag to test or require.
        transformer: Transformer
            The transformer whose statistics should be recorded.
        color_medium_change_threshold: float | None
            The percentage change threshold that should be highlighted as a medium change.
        color_large_change_threshold: float | None
            The percentage change threshold that should be highlighted as a large change.
        """

    def __eq__(self, other: object) -> bool:
        """Compare object identity without executing the computation. Use .eq() for a deferred Condition."""

    def eq(
        self,
        other: Expression
        | HeldExpression
        | Transformer
        | int
        | float
        | complex
        | Float
        | ComplexFloat
        | Decimal,
    ) -> Condition:
        """Construct a deferred equality Condition for solve, matching, or Transformers.

        Predicate evaluation compares substituted expressions structurally, with exact-value equality for scalar numbers.
        """

    def __ne__(self, other: object) -> bool:
        """Compare object identity without executing the computation. Use .ne() for a deferred Condition."""

    def ne(
        self,
        other: Expression
        | HeldExpression
        | Transformer
        | int
        | float
        | complex
        | Float
        | ComplexFloat
        | Decimal,
    ) -> Condition:
        """Construct a deferred disequality Condition for solve, matching, or Transformers.

        Predicate evaluation compares substituted expressions structurally, with exact-value equality for scalar numbers.
        """

    def __lt__(
        self, other: Transformer | Expression | int | Float | float | Decimal
    ) -> Condition:
        """
        Construct a deferred Condition using mathematical real ordering after execution. Unknown truth is not false.

        Parameters
        ----------
        other: Transformer | Expression | int | Float | float | Decimal
            The other operand to combine or compare with.
        """

    def __le__(
        self, other: Transformer | Expression | int | Float | float | Decimal
    ) -> Condition:
        """
        Construct a deferred Condition using mathematical real ordering after execution. Unknown truth is not false.

        Parameters
        ----------
        other: Transformer | Expression | int | Float | float | Decimal
            The other operand to combine or compare with.
        """

    def __gt__(
        self, other: Transformer | Expression | int | Float | float | Decimal
    ) -> Condition:
        """
        Construct a deferred Condition using mathematical real ordering after execution. Unknown truth is not false.

        Parameters
        ----------
        other: Transformer | Expression | int | Float | float | Decimal
            The other operand to combine or compare with.
        """

    def __ge__(
        self, other: Transformer | Expression | int | Float | float | Decimal
    ) -> Condition:
        """
        Construct a deferred Condition using mathematical real ordering after execution. Unknown truth is not false.

        Parameters
        ----------
        other: Transformer | Expression | int | Float | float | Decimal
            The other operand to combine or compare with.
        """

    def is_type(self, atom_type: AtomType) -> Condition:
        """
        Test if the transformed expression is of a certain type.

        Parameters
        ----------
        atom_type: AtomType
            The atom type to test or require.
        """

    def contains(
        self, element: Transformer | HeldExpression | Expression | int | Float | float | Decimal
    ) -> Condition:
        """
        Create a transformer that checks if the expression contains the given `element`.

        Parameters
        ----------
        element: Transformer | HeldExpression | Expression | int | Float | float | Decimal
            The element that should be contained in the expression.
        """

    def matches(
        self,
        lhs: HeldExpression | Expression | int | Float | float | Decimal,
        cond: PatternRestriction | Condition | None = None,
        min_level: int = 0,
        max_level: int | None = None,
        level_is_tree_depth: bool = False,
        partial: bool = True,
    ) -> Condition:
        """
        Create a transformer that tests whether the pattern is found in the expression.
        Restrictions on the pattern can be supplied through `cond`.

        Parameters
        ----------
        lhs: HeldExpression | Expression | int | Float | float | Decimal
            The expression to match against.
        cond: PatternRestriction | Condition | None
            An additional restriction that a match or replacement must satisfy.
        min_level: int
            The minimum level at which a match is allowed.
        max_level: int | None
            The maximum level at which a match is allowed.
        level_is_tree_depth: bool
            Whether levels should be measured by tree depth instead of function nesting.
        partial: bool
            Whether matches are allowed inside larger expressions instead of only at the top level.
        """

class Series:
    """
    A series expansion class.

    Supports standard arithmetic operations, such
    as addition and multiplication.

    Examples
    --------
    >>> x = S('x')
    >>> s = E("(1-cos(x))/sin(x)").series(x, 0, 4) * x
    >>> print(s)
    """

    def rescale(
        self, scale: Expression | int, *, variable: Expression | None = None
    ) -> Series:
        """Substitute `x = expansion_point + scale*variable` and expand about zero.
        The variable defaults to `x`. The scale must be nonzero and independent
        of the original and new variables. Fractional powers use a common
        symbolic root of the scale."""

    def inv(self) -> Series:
        """Return the reciprocal with the same relative precision. Raises ValueError for a pure remainder."""

    def rational_reconstruct(self) -> tuple[Expression, Expression, int]:
        """Return numerator and denominator in the original variable, and surplus after removing the Laurent shift. Raises ValueError for ramified series or insufficient precision."""

    def __getitem__(self, expr: Expression | int) -> Expression:
        """
        Get the coefficient of `(x - expansion_point)**exp`.
        Known absent terms return zero. Raises IndexError at or above the
        absolute order, where the coefficient is unknown.

        Parameters
        ----------
        expr: Expression | int
            The expression to operate on.
        """

    def get_coefficient(self, exp: Expression | int) -> Expression:
        """
        Get the coefficient of the term with exponent `exp`. Alternatively, use `series[exp]`.
        Known absent terms return zero. Raises IndexError at or above the absolute order.

        Parameters
        ----------
        exp: Expression | int
            The exponent whose coefficient should be returned.
        """

    def __iter__(self) -> Iterator[tuple[Expression, Expression]]:
        """
        Iterate over the terms of the series, yielding pairs of exponent and coefficient.
        """

    def __str__(self) -> str:
        """
        Print the series in a human-readable format.
        """

    def _repr_html_(self) -> str:
        """
        Convert the series into an HTML representation.
        """

    def _repr_mimebundle_(self, include: list[str] | None = None, exclude: list[str] | None = None) -> Any:
        """Prefer the shared MathML pager in notebooks."""
    def _display_(self) -> Any:
        """Display native MathML with paging in marimo."""
    def _repr_latex_(self) -> str:
        """
        Convert the series into a LaTeX representation.
        """

    def _repr_pretty_(self, pretty, cycle: bool):
        """
        Convert the series into a pretty string representation.
        """

    def to_latex(self) -> str:
        """
        Convert the series into a LaTeX string.
        """

    def format(
        self,
        mode: PrintMode = PrintMode.Symbolica,
        max_line_length: int | None = 80,
        indentation: int = 4,
        fill_indented_lines: bool = True,
        terms_on_new_line: bool = False,
        color_top_level_sum: bool = True,
        color_builtin_symbols: bool = True,
        bracket_level_colors: Sequence[int] | None = [
            244,
            25,
            97,
            36,
            38,
            40,
            42,
            44,
            46,
            48,
            50,
            52,
            54,
            56,
            58,
            60,
        ],
        print_ring: bool = True,
        symmetric_representation_for_finite_field: bool = False,
        explicit_rational_polynomial: bool = False,
        number_thousands_separator: str | None = None,
        multiplication_operator: str | None = None,
        double_star_for_exponentiation: bool = False,
        function_brackets: tuple[str, str] = ("(", ")"),
        num_exp_as_superscript: bool = True,
        precision: int | None = None,
        show_namespaces: bool = False,
        hide_namespace: str | None = None,
        include_attributes: bool = False,
        max_terms: int | None = None,
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None = None,
    ) -> str:
        """
        Convert the series into a human-readable string.

        Parameters
        ----------
        mode: PrintMode
            The mode that controls how the input is interpreted or formatted.
        max_line_length: int | None
            The preferred maximum line length before wrapping.
        indentation: int
            The number of spaces used for wrapped lines.
        fill_indented_lines: bool
            Whether wrapped lines should be padded to the configured indentation.
        terms_on_new_line: bool
            Whether wrapped output should place terms on separate lines.
        color_top_level_sum: bool
            Whether top-level sums should be colorized.
        color_builtin_symbols: bool
            Whether built-in symbols should be colorized.
        bracket_level_colors: Sequence[int] | None
            The colors assigned to successive nested bracket levels.
        print_ring: bool
            Whether the coefficient ring should be included in the printed output.
        symmetric_representation_for_finite_field: bool
            Whether finite-field elements should be printed using symmetric representatives.
        explicit_rational_polynomial: bool
            Whether rational polynomials should be printed explicitly as numerator and denominator.
        number_thousands_separator: str | None
            The separator inserted between groups of digits in printed integers.
        multiplication_operator: str | None
            Defaults to '·' in text and implicit multiplication in MathML. LaTeX and Typst always use implicit multiplication.
        double_star_for_exponentiation: bool
            Whether exponentiation should be printed as `**` instead of `^`.
        function_brackets: tuple[str, str]
            The opening and closing brackets used when printing function arguments.
        num_exp_as_superscript: bool
            Whether small integer exponents should be printed as superscripts.
        precision: int | None
            The decimal precision used when printing numeric coefficients.
        show_namespaces: bool
            Whether namespaces should be included in the formatted output.
        hide_namespace: str | None
            A namespace prefix to omit from printed symbol names.
        include_attributes: bool
            Whether symbol attributes should be included in the printed output.
        max_terms: int | None
            The maximum number of terms to print before truncating the output.
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None
            Custom print data passed through to custom print callbacks.
        """

    def formatted(
        self,
        max_terms: int | None = None,
        mode: PrintMode = PrintMode.Symbolica,
        max_line_length: int | None = 80,
        indentation: int = 4,
        fill_indented_lines: bool = True,
        terms_on_new_line: bool = False,
        color_top_level_sum: bool = True,
        color_builtin_symbols: bool = True,
        bracket_level_colors: Sequence[int] | None = [
            244,
            25,
            97,
            36,
            38,
            40,
            42,
            44,
            46,
            48,
            50,
            52,
            54,
            56,
            58,
            60,
        ],
        print_ring: bool = True,
        symmetric_representation_for_finite_field: bool = False,
        explicit_rational_polynomial: bool = False,
        number_thousands_separator: str | None = None,
        multiplication_operator: str | None = None,
        double_star_for_exponentiation: bool = False,
        function_brackets: tuple[str, str] = ("(", ")"),
        num_exp_as_superscript: bool = True,
        precision: int | None = None,
        show_namespaces: bool = False,
        hide_namespace: str | None = None,
        include_attributes: bool = False,
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None = None,
        *,
        mathml: bool = True,
        page_size: int | None = None,
        font_size: float | None = None,
    ) -> FormattedOutput:
        """
        Convert the series into a rich display object, with tunable settings.
        Native MathML is used by default; mathml=False restores highlighted text.
        page_size (1–500) sets the initial preview and popup page size; None
        shows 25 terms. font_size sets the MathML font size in CSS pixels
        (1–1000); None uses set_mathml_font_size, or 21 pixels. Use
        .mathml_viewer() on the result for a pager without notebook packages.
        str(...) continues to return plain text.

        Parameters
        ----------
        max_terms: int | None
            The maximum number of terms to print before truncating the output.
        mode: PrintMode
            The mode that controls how the input is interpreted or formatted.
        max_line_length: int | None
            The preferred maximum line length before wrapping.
        indentation: int
            The number of spaces used for wrapped lines.
        fill_indented_lines: bool
            Whether wrapped lines should be padded to the configured indentation.
        terms_on_new_line: bool
            Whether wrapped output should place terms on separate lines.
        color_top_level_sum: bool
            Whether top-level sums should be colorized.
        color_builtin_symbols: bool
            Whether built-in symbols should be colorized.
        bracket_level_colors: Sequence[int] | None
            The colors assigned to successive nested bracket levels.
        print_ring: bool
            Whether the coefficient ring should be included in the printed output.
        symmetric_representation_for_finite_field: bool
            Whether finite-field elements should be printed using symmetric representatives.
        explicit_rational_polynomial: bool
            Whether rational polynomials should be printed explicitly as numerator and denominator.
        number_thousands_separator: str | None
            The separator inserted between groups of digits in printed integers.
        multiplication_operator: str | None
            Defaults to '·' in text and implicit multiplication in MathML. LaTeX and Typst always use implicit multiplication.
        double_star_for_exponentiation: bool
            Whether exponentiation should be printed as `**` instead of `^`.
        function_brackets: tuple[str, str]
            The opening and closing brackets used when printing function arguments.
        num_exp_as_superscript: bool
            Whether small integer exponents should be printed as superscripts.
        precision: int | None
            The decimal precision used when printing numeric coefficients.
        show_namespaces: bool
            Whether namespaces should be included in the formatted output.
        hide_namespace: str | None
            A namespace prefix to omit from printed symbol names.
        include_attributes: bool
            Whether symbol attributes should be included in the printed output.
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None
            Custom print data passed through to custom print callbacks.
        """

    def __add__(self, other: Series | Expression) -> Series:
        """
        Add another series or expression to this series, returning the result.

        Parameters
        ----------
        other: Series | Expression
            The other operand to combine or compare with.
        """

    def __radd__(self, other: Expression) -> Series:
        """
        Add two series together, returning the result.

        Parameters
        ----------
        other: Expression
            The other operand to combine or compare with.
        """

    def __sub__(self, other: Series | Expression) -> Series:
        """
        Subtract `other` from `self`, returning the result.

        Parameters
        ----------
        other: Series | Expression
            The other operand to combine or compare with.
        """

    def __rsub__(self, other: Expression) -> Series:
        """
        Subtract `self` from `other`, returning the result.

        Parameters
        ----------
        other: Expression
            The other operand to combine or compare with.
        """

    def __mul__(self, other: Series | Expression) -> Series:
        """
        Multiply another series or expression to this series, returning the result.

        Parameters
        ----------
        other: Series | Expression
            The other operand to combine or compare with.
        """

    def __rmul__(self, other: Expression) -> Series:
        """
        Multiply two series together, returning the result.

        Parameters
        ----------
        other: Expression
            The other operand to combine or compare with.
        """

    def __truediv__(self, other: Series | Expression) -> Series:
        """
        Divide `self` by `other`, returning the result.

        Parameters
        ----------
        other: Series | Expression
            The other operand to combine or compare with.
        """

    def __rtruediv__(self, other: Expression) -> Series:
        """
        Divide `other` by `self`, returning the result.

        Parameters
        ----------
        other: Expression
            The other operand to combine or compare with.
        """

    def __pow__(self, exp: int) -> Series:
        """
        Raise the series to the power of `exp`, returning the result.

        Parameters
        ----------
        exp: int
            The exponent.
        """

    def __neg__(self) -> Series:
        """
        Negate the series.
        """

    def sin(self) -> Series:
        """
        Compute the sine of the series, returning the result.
        """

    def cos(self) -> Series:
        """
        Compute the cosine of the series, returning the result.
        """

    def exp(self) -> Series:
        """
        Compute the exponential of the series, returning the result.
        """

    def log(self) -> Series:
        """
        Compute the natural logarithm of the series, returning the result.
        """

    def pow(self, num: int, den: int = 1) -> Series:
        """
        Raise the series to the power of `num/den`, returning the result.

        Parameters
        ----------
        num: int
            The numerator of the rational exponent.
        den: int
            The denominator of the rational exponent.
        """

    def spow(self, exp: Series) -> Series:
        """
        Raise the series to the power of `exp`, returning the result.

        Parameters
        ----------
        exp: Series
            The series exponent.
        """

    def shift(self, e: int) -> Series:
        """
        Shift the series by `e` units of the ramification.

        Parameters
        ----------
        e: int
            The shift measured in units of the series ramification.
        """

    def get_ramification(self) -> int:
        """
        Get the ramification.
        """

    def get_trailing_exponent(self) -> tuple[int, int]:
        """
        Get the trailing exponent; the exponent of the first non-zero term.
        """

    def get_relative_order(self) -> tuple[int, int]:
        """
        Get the relative order.
        """

    def get_absolute_order(self) -> tuple[int, int]:
        """
        Get the absolute order.
        """

    def to_expression(self) -> Expression:
        """
        Convert the series to an expression
        """

class TermStreamer:
    """
    A term streamer that can handle large expressions, by
    streaming terms to and from disk.

    Threads
    -------
    A term streamer can be shared between threads. Calls on the same term streamer
    wait for each other, without holding the GIL, so for example several threads can
    push terms into one term streamer.

    Calling a method of a term streamer from a callback of one of its own operations,
    such as a Python function in the transformer of `map`, raises a `RuntimeError`.
    Callbacks may use other term streamers, but callbacks on two threads that each use
    the term streamer of the other thread's operation, for example when the
    transformer of `s.map` pushes into `t` while that of `t.map` pushes into `s`,
    wait for each other forever.

    If an operation fails halfway, for example because a Python callback raised an
    exception, the term streamer stays usable but may hold only part of its terms.
    """

    def __new__(
        _cls,
        path: str | None = None,
        max_mem_bytes: int | None = None,
        n_cores: int | None = None,
    ) -> TermStreamer:
        """
        Create a new term streamer with a given path for its files,
        the maximum size of the memory buffer and the number of cores.

        Parameters
        ----------
        path: str | None
            The directory used for the streamer's temporary files.
        max_mem_bytes: int | None
            The maximum in-memory buffer size in bytes.
        n_cores: int | None
            The number of CPU cores used for streaming operations.
        """

    def __add__(self, other: TermStreamer) -> TermStreamer:
        """
        Add two term streamers together, returning the result.

        Parameters
        ----------
        other: TermStreamer
            The other operand to combine or compare with.
        """

    def __iadd__(self, other: TermStreamer) -> None:
        """
        Add another term streamer to this one.

        Parameters
        ----------
        other: TermStreamer
            The other operand to combine or compare with.
        """

    def clear(self) -> None:
        """
        Clear the term streamer.
        """

    def load(
        self, filename: str, conflict_fn: Callable[[str], str] | None = None
    ) -> int:
        """
        Load terms and their state from a binary file into the term streamer. The number of terms loaded is returned.

        The state will be merged with the current one. If a symbol has conflicting attributes, the conflict
        can be resolved using the renaming function `conflict_fn`.

        A term stream can be exported using `TermStreamer.save`.

        Parameters
        ----------
        filename: str
            The file path to load from or save to.
        conflict_fn: Callable[[str], str] | None
            A callback that resolves symbol conflicts during loading.
        """

    def save(self, filename: str, compression_level: int = 9) -> None:
        """
        Export terms and their state to a binary file.
        The resulting file can be read back using `TermStreamer.load` or
        by using `Expression.load`. In the latter case, the whole term stream will be read into memory
        as a single expression.

        Parameters
        ----------
        filename: str
            The file path to load from or save to.
        compression_level: int
            The compression level for serialized output.
        """

    def get_byte_size(self) -> int:
        """
        Get the byte size of the term stream.
        """

    def get_num_terms(self) -> int:
        """
        Get the number of terms in the stream.
        """

    def fits_in_memory(self) -> bool:
        """
        Check if the term stream fits in memory.
        """

    def push(self, expr: Expression) -> None:
        """
        Push an expression to the term stream.

        Parameters
        ----------
        expr: Expression
            The expression to operate on.
        """

    def normalize(self) -> None:
        """
        Sort and fuse all terms in the stream.
        """

    def to_expression(self) -> Expression:
        """
        Convert the term stream into an expression. This may exceed the available memory.
        """

    def map(self, f: Transformer, stats_to_file: str | None = None) -> TermStreamer:
        """
        Apply a transformer to all terms in the stream.

        Parameters
        ----------
        f: Transformer
            The transformer to apply.
        stats_to_file: str, optional
            If set, the output of the `stats` transformer will be written to a file in JSON format.
        """

    def map_single_thread(
        self, f: Transformer, stats_to_file: str | None = None
    ) -> TermStreamer:
        """
        Apply a transformer to all terms in the stream using a single thread.

        Parameters
        ----------
        f: Transformer
            The transformer to apply.
        stats_to_file: str, optional
            If set, the output of the `stats` transformer will be written to a file in JSON format.
        """

class MatchIterator:
    """An iterator over matches."""

    def __iter__(self) -> MatchIterator:
        """
        Create the iterator.
        """

    def __next__(self) -> dict[Expression, Expression]:
        """
        Return the next match.
        """

class ReplaceIterator:
    """An iterator over single replacements."""

    def __iter__(self) -> ReplaceIterator:
        """
        Create the iterator.
        """

    def __next__(self) -> Expression:
        """
        Return the next replacement.
        """

class IsolatedRoot:
    """A certified isolated root in the complex plane."""

    @property
    def index(self) -> int:
        """Canonical index of this root within its defining polynomial."""

    @property
    def center(self) -> tuple[Expression, Expression]:
        """Center of the certified complex disk as exact real and imaginary parts."""

    @property
    def radius(self) -> Expression:
        """Radius of the certified complex disk."""

    def to_expression(self) -> Expression:
        """Convert this isolated root to an exact expression."""

    def refine(self, tolerance: Float | float | Decimal) -> IsolatedRoot:
        """Return a root whose cached enclosure has at most the requested radius."""

    def location(self) -> RootLocation:
        """Resolve and cache the root's relationship to the coordinate axes."""

    def is_positive(self) -> bool:
        """Determine whether this root lies on the positive real axis."""

    def __repr__(self) -> str: ...

class Polynomial:
    """A Symbolica polynomial with rational coefficients."""

    def inverse_mod_pow(self, order: int) -> Polynomial | None:
        """Invert a univariate polynomial modulo `x**order`, or return None for a zero constant term."""

    def div_mod_pow(self, den: Polynomial, order: int) -> Polynomial | None:
        """Divide univariate polynomials modulo `x**order`, or return None if `den(0) == 0`."""

    def rational_reconstruct_mod_pow(self, order: int) -> tuple[Polynomial, Polynomial, int] | None:
        """Reconstruct from coefficients below x**order. Return numerator, denominator with constant term one, and unused orders, or None at order zero."""

    def rational_approximant(self, deg_n: int, deg_d: int) -> tuple[Polynomial, Polynomial, int] | None:
        """Return the Padé numerator, normalized denominator, and surplus, or None if no admissible pair exists. Each degree bound must be between 0 and 65535."""

    @classmethod
    def parse(
        _cls, input: str, vars: Sequence[str], default_namespace: str | None = None
    ) -> Polynomial:
        """
        Parse a polynomial with integer coefficients from a string.
        The input must be written in an expanded format and a list of all
        the variables must be provided.

        If these requirements are too strict, use `Expression.to_polynomial()` or
        `RationalPolynomial.parse()` instead.

        Examples
        --------
        >>> e = Polynomial.parse('3*x^2+y+y*4', ['x', 'y'])

        Parameters
        ----------
        input: str
            The input value.
        vars: Sequence[str]
            The variables treated as polynomial variables, in the given order.
        default_namespace: str | None
            The namespace assumed for unqualified symbols during parsing.

        Raises
        ------
        ValueError
            If the input is not a valid Symbolica polynomial.
        """

    def __copy__(self) -> Polynomial:
        """
        Copy the polynomial.
        """

    def __deepcopy__(self, memo: Any) -> Polynomial:
        """
        Deep copy this object.
        """

    def __str__(self) -> str:
        """
        Print the polynomial in a human-readable format.
        """

    def format_plain(self) -> str:
        """
        Convert the polynomial into a plain string, useful for importing and exporting.
        """

    def _repr_html_(self) -> str:
        """
        Convert the polynomial into an HTML representation.
        """

    def _repr_mimebundle_(self, include: list[str] | None = None, exclude: list[str] | None = None) -> Any:
        """Prefer the shared MathML pager in notebooks."""
    def _display_(self) -> Any:
        """Display native MathML with paging in marimo."""
    def _repr_latex_(self) -> str:
        """
        Convert the polynomial into a LaTeX representation.
        """

    def _repr_pretty_(self, pretty, cycle: bool):
        """
        Convert the polynomial into a pretty string representation.
        """

    def to_latex(self) -> str:
        """
        Convert the polynomial into a LaTeX string.
        """

    def format(
        self,
        max_terms: int | None = None,
        mode: PrintMode = PrintMode.Symbolica,
        max_line_length: int | None = 80,
        indentation: int = 4,
        fill_indented_lines: bool = True,
        terms_on_new_line: bool = False,
        color_top_level_sum: bool = True,
        color_builtin_symbols: bool = True,
        bracket_level_colors: Sequence[int] | None = [
            244,
            25,
            97,
            36,
            38,
            40,
            42,
            44,
            46,
            48,
            50,
            52,
            54,
            56,
            58,
            60,
        ],
        print_ring: bool = True,
        symmetric_representation_for_finite_field: bool = False,
        explicit_rational_polynomial: bool = False,
        number_thousands_separator: str | None = None,
        multiplication_operator: str | None = None,
        double_star_for_exponentiation: bool = False,
        function_brackets: tuple[str, str] = ("(", ")"),
        num_exp_as_superscript: bool = True,
        precision: int | None = None,
        show_namespaces: bool = False,
        hide_namespace: str | None = None,
        include_attributes: bool = False,
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None = None,
    ) -> str:
        """
        Convert the polynomial into a human-readable string, with tunable settings.

        Examples
        --------
        >>> p = FiniteFieldPolynomial.parse("3*x^2+2*x+7*x^3", ['x'], 11)
        >>> print(p.format(symmetric_representation_for_finite_field=True))

        Yields `z³⁴+x^(x+2)+y⁴+f(x,x²)+128_378_127_123 z^(2/3) w² x⁻¹ y⁻¹+3/5`.

        Parameters
        ----------
        max_terms: int | None
            The maximum number of terms to print before truncating the output.
        mode: PrintMode
            The mode that controls how the input is interpreted or formatted.
        max_line_length: int | None
            The preferred maximum line length before wrapping.
        indentation: int
            The number of spaces used for wrapped lines.
        fill_indented_lines: bool
            Whether wrapped lines should be padded to the configured indentation.
        terms_on_new_line: bool
            Whether wrapped output should place terms on separate lines.
        color_top_level_sum: bool
            Whether top-level sums should be colorized.
        color_builtin_symbols: bool
            Whether built-in symbols should be colorized.
        bracket_level_colors: Sequence[int] | None
            The colors assigned to successive nested bracket levels.
        print_ring: bool
            Whether the coefficient ring should be included in the printed output.
        symmetric_representation_for_finite_field: bool
            Whether finite-field elements should be printed using symmetric representatives.
        explicit_rational_polynomial: bool
            Whether rational polynomials should be printed explicitly as numerator and denominator.
        number_thousands_separator: str | None
            The separator inserted between groups of digits in printed integers.
        multiplication_operator: str | None
            Defaults to '·' in text and implicit multiplication in MathML. LaTeX and Typst always use implicit multiplication.
        double_star_for_exponentiation: bool
            Whether exponentiation should be printed as `**` instead of `^`.
        function_brackets: tuple[str, str]
            The opening and closing brackets used when printing function arguments.
        num_exp_as_superscript: bool
            Whether small integer exponents should be printed as superscripts.
        precision: int | None
            The decimal precision used when printing numeric coefficients.
        show_namespaces: bool
            Whether namespaces should be included in the formatted output.
        hide_namespace: str | None
            A namespace prefix to omit from printed symbol names.
        include_attributes: bool
            Whether symbol attributes should be included in the printed output.
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None
            Custom print data passed through to custom print callbacks.
        """

    def formatted(
        self,
        max_terms: int | None = None,
        mode: PrintMode = PrintMode.Symbolica,
        max_line_length: int | None = 80,
        indentation: int = 4,
        fill_indented_lines: bool = True,
        terms_on_new_line: bool = False,
        color_top_level_sum: bool = True,
        color_builtin_symbols: bool = True,
        bracket_level_colors: Sequence[int] | None = None,
        print_ring: bool = True,
        symmetric_representation_for_finite_field: bool = False,
        explicit_rational_polynomial: bool = False,
        number_thousands_separator: str | None = None,
        multiplication_operator: str | None = None,
        double_star_for_exponentiation: bool = False,
        function_brackets: tuple[str, str] = ("(", ")"),
        num_exp_as_superscript: bool = True,
        precision: int | None = None,
        show_namespaces: bool = False,
        hide_namespace: str | None = None,
        include_attributes: bool = False,
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None = None,
        *,
        mathml: bool = True,
        page_size: int | None = None,
        font_size: float | None = None,
    ) -> FormattedOutput:
        """
        Convert the polynomial into a rich display object, with tunable settings.
        Native MathML is used by default; mathml=False restores highlighted text.
        page_size (1–500) sets the initial preview and popup page size; None
        shows 25 terms. font_size sets the MathML font size in CSS pixels
        (1–1000); None uses set_mathml_font_size, or 21 pixels. Use
        .mathml_viewer() on the result for a pager without notebook packages.
        str(...) continues to return plain text.

        Parameters
        ----------
        max_terms: int | None
            The maximum number of terms to print before truncating the output.
        mode: PrintMode
            The mode that controls how the input is interpreted or formatted.
        max_line_length: int | None
            The preferred maximum line length before wrapping.
        indentation: int
            The number of spaces used for wrapped lines.
        fill_indented_lines: bool
            Whether wrapped lines should be padded to the configured indentation.
        terms_on_new_line: bool
            Whether wrapped output should place terms on separate lines.
        color_top_level_sum: bool
            Whether top-level sums should be colorized.
        color_builtin_symbols: bool
            Whether built-in symbols should be colorized.
        bracket_level_colors: Sequence[int] | None
            The colors assigned to successive nested bracket levels.
        print_ring: bool
            Whether the coefficient ring should be included in the printed output.
        symmetric_representation_for_finite_field: bool
            Whether finite-field elements should be printed using symmetric representatives.
        explicit_rational_polynomial: bool
            Whether rational polynomials should be printed explicitly as numerator and denominator.
        number_thousands_separator: str | None
            The separator inserted between groups of digits in printed integers.
        multiplication_operator: str | None
            Defaults to '·' in text and implicit multiplication in MathML. LaTeX and Typst always use implicit multiplication.
        double_star_for_exponentiation: bool
            Whether exponentiation should be printed as `**` instead of `^`.
        function_brackets: tuple[str, str]
            The opening and closing brackets used when printing function arguments.
        num_exp_as_superscript: bool
            Whether small integer exponents should be printed as superscripts.
        precision: int | None
            The decimal precision used when printing numeric coefficients.
        show_namespaces: bool
            Whether namespaces should be included in the formatted output.
        hide_namespace: str | None
            A namespace prefix to omit from printed symbol names.
        include_attributes: bool
            Whether symbol attributes should be included in the printed output.
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None
            Custom print data passed through to custom print callbacks.
        """

    def nterms(self) -> int:
        """
        Get the number of terms in the polynomial.
        """

    def get_variables(self) -> Sequence[Expression]:
        """
        Get the list of variables in the internal ordering of the polynomial.
        """

    def __eq__(self, rhs: object) -> bool:
        """
        Check if two polynomials are equal.

        Parameters
        ----------
        rhs: Polynomial | int
            The right-hand-side operand.
        """

    def __ne__(self, rhs: object) -> bool:
        """
        Check if two polynomials are not equal.

        Parameters
        ----------
        rhs: Polynomial | int
            The right-hand-side operand.
        """

    def __lt__(self, rhs: int) -> bool:
        """
        Check if the polynomial is less than an integer.

        Parameters
        ----------
        rhs: int
            The right-hand-side operand.
        """

    def __le__(self, rhs: int) -> bool:
        """
        Check if the polynomial is less than or equal to an integer.

        Parameters
        ----------
        rhs: int
            The right-hand-side operand.
        """

    def __gt__(self, rhs: int) -> bool:
        """
        Check if the polynomial is greater than an integer.

        Parameters
        ----------
        rhs: int
            The right-hand-side operand.
        """

    def __ge__(self, rhs: int) -> bool:
        """
        Check if the polynomial is greater than or equal to an integer.

        Parameters
        ----------
        rhs: int
            The right-hand-side operand.
        """

    def __add__(self, rhs: Polynomial | int) -> Polynomial:
        """
        Add two polynomials `self` and `rhs`, returning the result.

        Parameters
        ----------
        rhs: Polynomial | int
            The right-hand-side operand.
        """

    def __sub__(self, rhs: Polynomial | int) -> Polynomial:
        """
        Subtract polynomials `rhs` from `self`, returning the result.

        Parameters
        ----------
        rhs: Polynomial | int
            The right-hand-side operand.
        """

    def __mul__(self, rhs: Polynomial | int) -> Polynomial:
        """
        Multiply two polynomials `self` and `rhs`, returning the result.

        Parameters
        ----------
        rhs: Polynomial | int
            The right-hand-side operand.
        """

    def __radd__(self, rhs: Polynomial | int) -> Polynomial:
        """
        Add two polynomials `self` and `rhs`, returning the result.

        Parameters
        ----------
        rhs: Polynomial | int
            The right-hand-side operand.
        """

    def __rsub__(self, rhs: Polynomial | int) -> Polynomial:
        """
        Subtract polynomials `self` from `rhs`, returning the result.

        Parameters
        ----------
        rhs: Polynomial | int
            The right-hand-side operand.
        """

    def __rmul__(self, rhs: Polynomial | int) -> Polynomial:
        """
        Multiply two polynomials `self` and `rhs`, returning the result.

        Parameters
        ----------
        rhs: Polynomial | int
            The right-hand-side operand.
        """

    def __floordiv__(self, rhs: Polynomial) -> Polynomial:
        """
        Divide the polynomial `self` by `rhs`, rounding down, returning the result.

        Parameters
        ----------
        rhs: Polynomial
            The right-hand-side operand.
        """

    def __truediv__(self, rhs: Polynomial) -> Polynomial:
        """
        Divide the polynomial `self` by `rhs` if possible, returning the result.

        Parameters
        ----------
        rhs: Polynomial
            The right-hand-side operand.
        """

    def quot_rem(self, rhs: Polynomial) -> tuple[Polynomial, Polynomial]:
        """
        Divide `self` by `rhs`, returning the quotient and remainder.

        Parameters
        ----------
        rhs: Polynomial
            The right-hand-side operand.
        """

    def __mod__(self, rhs: Polynomial) -> Polynomial:
        """
        Compute the remainder of the division of `self` by `rhs`.

        Parameters
        ----------
        rhs: Polynomial
            The right-hand-side operand.
        """

    def __neg__(self) -> Polynomial:
        """
        Negate the polynomial.
        """

    def __pow__(self, exp: int) -> Polynomial:
        """
        Raise the polynomial to the power of `exp`, returning the result.

        Parameters
        ----------
        exp: int
            The exponent.
        """

    def __contains__(self, var: Expression) -> bool:
        """
        Check if the polynomial contains the given variable.

        Parameters
        ----------
        var: Expression
            The variable whose presence should be tested.
        """

    def contains(self, var: Expression) -> bool:
        """
        Check if the polynomial contains the given variable.

        Parameters
        ----------
        var: Expression
            The variable whose presence should be tested.
        """

    def degree(self, var: Expression) -> int:
        """
        Get the degree of the polynomial in `var`.

        Parameters
        ----------
        var: Expression
            The variable whose degree should be returned.
        """

    def reorder(self, vars: Sequence[Expression]) -> None:
        """
        Reorder the polynomial in-place to use the given variable order.

        Parameters
        ----------
        vars: Sequence[Expression]
            The variables treated as polynomial variables, in the given order.
        """

    def gcd(self, *rhs: Polynomial) -> Polynomial:
        """
        Compute the greatest common divisor (GCD) of two or more polynomials.

        Parameters
        ----------
        rhs: Polynomial
            The right-hand-side operand.
        """

    def extended_gcd(
        self, rhs: Polynomial
    ) -> tuple[Polynomial, Polynomial, Polynomial]:
        """
        Compute the extended GCD of two polynomials, yielding the GCD and the Bezout coefficients `s` and `t`
        such that `self * s + rhs * t = gcd(self, rhs)`.

        Examples
        --------

        >>> from symbolica import *
        >>> E('(1+x)(20+x)').to_polynomial().extended_gcd(E('x^2+2').to_polynomial())

        yields `(1, 1/67-7/402*x, 47/134+7/402*x)`.

        Parameters
        ----------
        rhs: Polynomial
            The right-hand-side operand.
        """

    def resultant(self, rhs: Polynomial, var: Expression) -> Polynomial:
        """
        Compute the resultant of two polynomials with respect to the variable `var`.

        Parameters
        ----------
        rhs: Polynomial
            The right-hand-side operand.
        var: Expression
            The variable with respect to which the resultant is computed.
        """

    def to_finite_field(self, prime: int) -> FiniteFieldPolynomial:
        """
        Convert the coefficients of the polynomial to a finite field with prime `prime`.

        Parameters
        ----------
        prime: int
            The prime modulus of the target finite field.
        """

    def root(self, index: int) -> IsolatedRoot | None:
        """Return one root from the canonical ordering, counting multiplicity."""

    def isolate_roots(self) -> list[tuple[IsolatedRoot, int]]:
        """
        Isolate all distinct roots in the complex plane, together with their
        multiplicities.

        Examples
        --------
        >>> from symbolica import *
        >>> p = E('(x-1)^2*(x^2+1)').to_polynomial()
        >>> for root, multiplicity in p.isolate_roots():
        ...     print(root.center, multiplicity)
        """

    def isolate_real_roots(self) -> list[tuple[IsolatedRoot, int]]:
        """Isolate all distinct real roots, together with their multiplicities."""

    def isolate_real_root_intervals(
        self,
    ) -> list[tuple[Expression, Expression, int]]:
        """
        Isolate the real roots as rational intervals containing exactly one
        distinct root, together with their multiplicities.
        """

    @overload
    def approximate_roots(
        self,
        max_iterations: int,
        tolerance: float,
    ) -> list[tuple[complex, int]]:
        """
        Approximate all complex roots of a univariate polynomial, given a maximal number of iterations
        and a given tolerance. Returns the roots and their multiplicity.

        Specify `decimal_digit_precision` to return roots as ComplexFloat values.

        Examples
        --------

        >>> p = E('x^10+9x^7+4x^3+2x+1').to_polynomial()
        >>> for (r, m) in p.approximate_roots(1000, 1e-10):
        >>>     print(r, m)

        Parameters
        ----------
        max_iterations: int
            The maximum number of iterations for the root finder.
        tolerance: float
            The convergence tolerance for the root finder.
        """

    @overload
    def approximate_roots(
        self,
        max_iterations: int,
        tolerance: float,
        decimal_digit_precision: int,
    ) -> list[tuple[ComplexFloat, int]]:
        """
        Approximate all complex roots of a univariate polynomial, given a maximal number of iterations
        and a given tolerance. Returns the roots and their multiplicity.

        If `decimal_digit_precision` is omitted, roots are returned as complex numbers.
        If it is specified, roots are returned as ComplexFloat values.

        Examples
        --------

        >>> p = E('x^2-2').to_polynomial()
        >>> for (r, m) in p.approximate_roots(1000, 1e-10, 100):
        >>>     print(r.real, r.imag, m)

        Parameters
        ----------
        max_iterations: int
            The maximum number of iterations for the root finder.
        tolerance: float
            The convergence tolerance for the root finder.
        decimal_digit_precision: int
            The decimal precision of the numerical type used for root finding.
        """

    def factor_square_free(self) -> list[tuple[Polynomial, int]]:
        """
        Compute the square-free factorization of the polynomial.

        Examples
        --------

        >>> from symbolica import *
        >>> p = E('3*(2*x^2+y)(x^3+y)^2(1+4*y)^2(1+x)').expand().to_polynomial()
        >>> print('Square-free factorization of {}:'.format(p))
        >>> for f, exp in p.factor_square_free():
        >>>     print('\t({})^{}'.format(f, exp))
        """

    def factor(self) -> list[tuple[Polynomial, int]]:
        """
        Factorize the polynomial.

        Examples
        --------

        >>> from symbolica import *
        >>> p = E('(x+1)(x+2)(x+3)(x+4)(x+5)(x^2+6)(x^3+7)(x+8)(x^4+9)(x^5+x+10)').expand().to_polynomial()
        >>> print('Factorization of {}:'.format(p))
        >>> for f, exp in p.factor():
        >>>     print('\t({})^{}'.format(f, exp))
        """

    def derivative(self, x: Expression) -> Polynomial:
        """
        Take a derivative in `x`.

        Examples
        --------

        >>> from symbolica import *
        >>> x = S('x')
        >>> p = E('x^2+2').to_polynomial()
        >>> print(p.derivative(x))

        Parameters
        ----------
        x: Expression
            The variable with respect to which to differentiate.
        """

    def integrate(self, x: Expression) -> Polynomial:
        """
        Integrate the polynomial in `x`.

        Examples
        --------

        >>> from symbolica import *
        >>> x = S('x')
        >>> p = E('x^2+2').to_polynomial()
        >>> print(p.integrate(x))

        Parameters
        ----------
        x: Expression
            The variable with respect to which to integrate.
        """

    def content(self) -> Polynomial:
        """
        Get the content, i.e., the GCD of the coefficients.

        Examples
        --------

        >>> from symbolica import *
        >>> p = E('3x^2+6x+9').to_polynomial()
        >>> print(p.content())
        """

    def primitive(self) -> Polynomial:
        """
        Get the primitive part of the polynomial, i.e., the polynomial
        with the content removed.

        Examples
        --------
        >>> from symbolica import Expression as E
        >>> p = E('6x^2+3x+9').to_polynomial()
        >>> print(p.primitive())  # 2*x^2+x+3
        """

    def monic(self) -> Polynomial:
        """
        Get the monic part of the polynomial, i.e., the polynomial
        divided by its leading coefficient.

        Examples
        --------
        >>> from symbolica import Expression as E
        >>> p = E('6x^2+3x+9').to_polynomial()
        >>> print(p.monic())  # x^2+1/2*x+2/3
        """

    def lcoeff(self) -> Polynomial:
        """
        Get the leading coefficient.

        Examples
        --------
        >>> from symbolica import Expression as E
        >>> p = E('3x^2+6x+9').to_polynomial().lcoeff()
        >>> print(p)  # 3
        """

    def coefficient_list(
        self, xs: Expression | Sequence[Expression] | None = None
    ) -> list[tuple[list[int], Polynomial]]:
        """
        Get the coefficient list, optionally in the variables `xs`.

        Examples
        --------

        >>> from symbolica import *
        >>> x = S('x')
        >>> p = E('x*y+2*x+x^2').to_polynomial()
        >>> for n, pp in p.coefficient_list(x):
        >>>     print(n, pp)

        Parameters
        ----------
        xs: Expression | Sequence[Expression] | None
            The variables with respect to which coefficients should be listed.
        """

    @classmethod
    def groebner_basis(
        _cls,
        system: Sequence[Polynomial],
        grevlex: bool = True,
        print_stats: bool = False,
        *,
        modular: bool = True,
        certified: bool = False,
        verification_primes: int = 2,
        use_fglm: bool = False,
    ) -> list[Polynomial]:
        """
        Compute the Groebner basis of a polynomial system.

        If `grevlex=True`, reverse graded lexicographical ordering is used,
        otherwise the ordering is lexicographical.

        If `print_stats=True` intermediate statistics will be printed.

        By default, modular F4 checks the reconstructed basis against two
        fresh random primes. For exact results, use `certified=True` for
        certified modular F4 or `modular=False` for direct rational F4.

        Examples
        --------
        >>> basis = Polynomial.groebner_basis(
        >>>     [E("a b c d - 1").to_polynomial(),
        >>>     E("a b c + a b d + a c d + b c d").to_polynomial(),
        >>>     E("a b + b c + a d + c d").to_polynomial(),
        >>>     E("a + b + c + d").to_polynomial()],
        >>>     grevlex=True,
        >>>     print_stats=True
        >>> )
        >>> for p in basis:
        >>>     print(p)

        >>> ideal = [E("x^2-y").to_polynomial(), E("x*y-1").to_polynomial()]
        >>> lex = Polynomial.groebner_basis(ideal, grevlex=False, use_fglm=True)
        >>> checked = Polynomial.groebner_basis(ideal, verification_primes=4)
        >>> exact = Polynomial.groebner_basis(ideal, certified=True)
        >>> direct = Polynomial.groebner_basis(ideal, modular=False)

        Parameters
        ----------
        system: Sequence[Polynomial]
            The equations or polynomials that define the system.
        grevlex: bool
            Whether graded reverse lexicographic ordering should be used.
        print_stats: bool
            Whether Groebner basis statistics should be printed during computation.
        modular: bool
            Use modular F4 by default. Set `modular=False` for direct rational F4.
        certified: bool
            Certify each reconstructed F4 batch over the rationals (default False).
            Ignored when `modular=False`.
        verification_primes: int
            Number of fresh primes used for probabilistic verification (default 2).
            Must be positive. Ignored when `certified=True` or `modular=False`.
        use_fglm: bool
            With `grevlex=False`, compute in grevlex order first and convert
            to lex with FGLM for zero-dimensional systems. If conversion fails,
            compute in lex order instead. Ignored when `grevlex=True`.
        """

    def reduce(self, gs: Sequence[Polynomial], grevlex: bool = True) -> Polynomial:
        """
        Completely reduce the polynomial w.r.t the polynomials `gs`.

        If `grevlex=True`, reverse graded lexicographical ordering is used,
        otherwise the ordering is lexicographical.

        Examples
        --------
        >>> E('y^2+x').to_polynomial().reduce([E('x').to_polynomial()])

        yields `y^2`

        Parameters
        ----------
        gs: Sequence[Polynomial]
            The polynomials that define the reducing set.
        grevlex: bool
            Whether graded reverse lexicographic ordering should be used.
        """

    def to_expression(self) -> Expression:
        """
        Convert the polynomial to an expression.

        Examples
        --------

        >>> from symbolica import *
        >>> e = E('x*y+2*x+x^2')
        >>> p = e.to_polynomial()
        >>> print((e - p.to_expression()).expand())
        """

    def evaluate(self, input: npt.ArrayLike) -> float:
        """
        Evaluate the polynomial at point `input`.

        Examples
        --------

        >>> from symbolica import *
        >>> P('x*y+2*x+x^2').evaluate([2., 3.])

        Yields `14.0`.

        Parameters
        ----------
        input: npt.ArrayLike
            The input value.
        """

    def evaluate_complex(self, input: npt.ArrayLike) -> complex:
        """
        Evaluate the polynomial at point `input` with complex input.

        Examples
        --------

        >>> from symbolica import *
        >>> P('x*y+2*x+x^2').evaluate([2+1j, 3+2j])

        Yields `11+13j`.

        Parameters
        ----------
        input: npt.ArrayLike
            The input value.
        """

    def replace(self, x: Expression, v: Polynomial | int) -> Polynomial:
        """
        Replace the variable `x` with a polynomial `v`.

        Examples
        --------

        >>> from symbolica import *
        >>> x = S('x')
        >>> p = E('x*y+2*x+x^2').to_polynomial()
        >>> r = E('y+1').to_polynomial()
        >>> p.replace(x, r)

        Parameters
        ----------
        x: Expression
            The variable to replace.
        v: Polynomial | int
            The polynomial or scalar value that should replace `x`.
        """

    @classmethod
    def interpolate(
        _cls,
        x: Expression,
        sample_points: Sequence[Expression | int],
        values: Sequence[Polynomial],
    ) -> Polynomial:
        """
        Perform Newton interpolation in the variable `x` given the sample points
        `sample_points` and the values `values`.

        Examples
        --------
        >>> x, y = S('x', 'y')
        >>> a = Polynomial.interpolate(
        >>>         x, [4, 5], [(y**2+5).to_polynomial(), (y**3).to_polynomial()])
        >>> print(a)  # 25-5*x+5*y^2-y^2*x-4*y^3+y^3*x
        Parameters
        ----------
        x: Expression
            The interpolation variable.
        sample_points: Sequence[Expression | int]
            The sample points used for interpolation.
        values: Sequence[Polynomial]
            The values associated with the sample points.
        """

    @overload
    @classmethod
    def reconstruct(
        _cls,
        black_box: Callable[[int, list[int]], int | None] | Callable[[int, list[list[int]]], Sequence[int | None]] | Callable[[int, list[list[int]], int], Sequence[int | None]],
        variables: Sequence[Expression],
        *,
        method: Literal["automatic", "cuyt_lee", "cuyt_lee_pruned", "balanced_zippel", "balanced_zippel_separated", "hu_monagan", "polynomial_bma"] = "automatic",
        seed: int | None = None,
        verification_points: int = 3,
        initial_degree_bound: int | None = None,
        max_degree: int | None = None,
        bma_degree_bounds: Sequence[int] | None = None,
        max_probes: int | None = None,
        max_attempts: int | None = None,
        verification_primes: int = 1,
        max_bad_primes: int = 0,
        max_primes: int | None = None,
        max_time: float | None = None,
        degree_race: bool = True,
        degree_race_limit: int | None = None,
        batch: bool = False,
        n_cores: int = 1,
        lookahead: Literal["none", "certain", "speculative"] = "certain",
        progress: Callable[[dict[str, Any]], Any] | None = None,
        interrupt_check: Callable[[], bool] | None = None,
        replay: Iterable[Sequence[Any]] | None = None,
        return_stats: Literal[False] = False,
    ) -> Polynomial:
        """
        Reconstruct a polynomial with rational coefficients from its values modulo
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

        The black box must be deterministic: a point must always give the same value.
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

        With the same settings and black box, the black box is called at the same
        points and gives the same result, for a given Symbolica version. The result is
        probabilistic: a candidate is accepted only after it agrees with the black box
        at `verification_points` fresh random points for each of `verification_primes`
        distinct primes outside the set used to build the candidate.

        With `batch=True`, the black box is called as `black_box(prime, points)` with
        a list of points modulo one prime. It returns a list with an entry per point,
        in order: the value at that point, in the same form as above. A list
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
                ...  # the value at one point, as without batch=True

            if __name__ == "__main__":
                with ProcessPoolExecutor(8) as pool:
                    def black_box(prime, points, required=None):
                        if required is not None:
                            points = points[:max(required, 8)]
                        chunk = max(1, len(points) // 32)
                        return list(pool.map(f, [prime] * len(points), points, chunksize=chunk))

                    g = Polynomial.reconstruct(black_box, [x, y], batch=True)

        Worker processes that run only Python code or other programs need no
        license. Workers that call Symbolica themselves need one, since without a
        license Symbolica runs on one thread per user, across all processes. With the
        start methods "spawn" and "forkserver" (the default on every platform since
        Python 3.14), the workers import the main module again: keep its code that
        uses Symbolica under `if __name__ == "__main__":`.

        Examples
        --------
        >>> from symbolica import E, S, Polynomial
        >>> x, y = S('x', 'y')
        >>> def black_box(prime, point):
        ...     x, y = point
        ...     return pow(x, 100, prime) * y * pow(7, -1, prime) + 3 * pow(y, 50, prime) + 1
        >>> f = Polynomial.reconstruct(black_box, [x, y])
        >>> f == E('x^100*y/7+3*y^50+1').to_polynomial(vars=[x, y])
        True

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
        batch: bool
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
                        log.write(json.dumps(entry) + "\\n")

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
        return_stats: bool
            Also return the statistics of the call (default: False).

        Returns
        -------
        Polynomial | tuple[Polynomial, dict[str, int | list[int] | list[str]]]
            The polynomial.
            With `return_stats=True`, a tuple of the result and a dict with the
            work of the call, keyed by the fields of the Rust `ReconstructionStats`:
            `probes` (the points at which the black box was evaluated, including
            those that gave None), `poles`, `attempts`, `primes`, `used_primes` (the
            primes at which the black box was called, in order), `unusable_primes`
            (those at which it raised UnusablePrime), `batches` (the calls of a batch
            black box), `unused_probes` (points of batches that no attempt used),
            `replayed_probes` and `unused_replay_samples` (see `replay`),
            `selected_methods` (a list of method names) and more counters.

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
        """

    @overload
    @classmethod
    def reconstruct(
        _cls,
        black_box: Callable[[int, list[int]], int | None] | Callable[[int, list[list[int]]], Sequence[int | None]] | Callable[[int, list[list[int]], int], Sequence[int | None]],
        variables: Sequence[Expression],
        *,
        method: Literal["automatic", "cuyt_lee", "cuyt_lee_pruned", "balanced_zippel", "balanced_zippel_separated", "hu_monagan", "polynomial_bma"] = "automatic",
        seed: int | None = None,
        verification_points: int = 3,
        initial_degree_bound: int | None = None,
        max_degree: int | None = None,
        bma_degree_bounds: Sequence[int] | None = None,
        max_probes: int | None = None,
        max_attempts: int | None = None,
        verification_primes: int = 1,
        max_bad_primes: int = 0,
        max_primes: int | None = None,
        max_time: float | None = None,
        degree_race: bool = True,
        degree_race_limit: int | None = None,
        batch: bool = False,
        n_cores: int = 1,
        lookahead: Literal["none", "certain", "speculative"] = "certain",
        progress: Callable[[dict[str, Any]], Any] | None = None,
        interrupt_check: Callable[[], bool] | None = None,
        replay: Iterable[Sequence[Any]] | None = None,
        return_stats: Literal[True],
    ) -> tuple[Polynomial, dict[str, int | list[int] | list[str]]]:
        """
        Reconstruct a polynomial with rational coefficients from its values modulo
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

        The black box must be deterministic: a point must always give the same value.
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

        With the same settings and black box, the black box is called at the same
        points and gives the same result, for a given Symbolica version. The result is
        probabilistic: a candidate is accepted only after it agrees with the black box
        at `verification_points` fresh random points for each of `verification_primes`
        distinct primes outside the set used to build the candidate.

        With `batch=True`, the black box is called as `black_box(prime, points)` with
        a list of points modulo one prime. It returns a list with an entry per point,
        in order: the value at that point, in the same form as above. A list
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
                ...  # the value at one point, as without batch=True

            if __name__ == "__main__":
                with ProcessPoolExecutor(8) as pool:
                    def black_box(prime, points, required=None):
                        if required is not None:
                            points = points[:max(required, 8)]
                        chunk = max(1, len(points) // 32)
                        return list(pool.map(f, [prime] * len(points), points, chunksize=chunk))

                    g = Polynomial.reconstruct(black_box, [x, y], batch=True)

        Worker processes that run only Python code or other programs need no
        license. Workers that call Symbolica themselves need one, since without a
        license Symbolica runs on one thread per user, across all processes. With the
        start methods "spawn" and "forkserver" (the default on every platform since
        Python 3.14), the workers import the main module again: keep its code that
        uses Symbolica under `if __name__ == "__main__":`.

        Examples
        --------
        >>> from symbolica import E, S, Polynomial
        >>> x, y = S('x', 'y')
        >>> def black_box(prime, point):
        ...     x, y = point
        ...     return pow(x, 100, prime) * y * pow(7, -1, prime) + 3 * pow(y, 50, prime) + 1
        >>> f = Polynomial.reconstruct(black_box, [x, y])
        >>> f == E('x^100*y/7+3*y^50+1').to_polynomial(vars=[x, y])
        True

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
        batch: bool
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
                        log.write(json.dumps(entry) + "\\n")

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
        return_stats: bool
            Also return the statistics of the call (default: False).

        Returns
        -------
        Polynomial | tuple[Polynomial, dict[str, int | list[int] | list[str]]]
            The polynomial.
            With `return_stats=True`, a tuple of the result and a dict with the
            work of the call, keyed by the fields of the Rust `ReconstructionStats`:
            `probes` (the points at which the black box was evaluated, including
            those that gave None), `poles`, `attempts`, `primes`, `used_primes` (the
            primes at which the black box was called, in order), `unusable_primes`
            (those at which it raised UnusablePrime), `batches` (the calls of a batch
            black box), `unused_probes` (points of batches that no attempt used),
            `replayed_probes` and `unused_replay_samples` (see `replay`),
            `selected_methods` (a list of method names) and more counters.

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
        """

    @overload
    @classmethod
    def reconstruct_multiple(
        _cls,
        black_box: Callable[[int, list[int]], Sequence[int | None] | None] | Callable[[int, list[list[int]]], Sequence[Sequence[int | None] | None]] | Callable[[int, list[list[int]], int], Sequence[Sequence[int | None] | None]],
        variables: Sequence[Expression],
        *,
        method: Literal["automatic", "cuyt_lee", "cuyt_lee_pruned", "balanced_zippel", "balanced_zippel_separated", "hu_monagan", "polynomial_bma"] = "automatic",
        seed: int | None = None,
        verification_points: int = 3,
        initial_degree_bound: int | None = None,
        max_degree: int | None = None,
        bma_degree_bounds: Sequence[int] | None = None,
        max_probes: int | None = None,
        max_attempts: int | None = None,
        verification_primes: int = 1,
        max_bad_primes: int = 0,
        max_primes: int | None = None,
        max_time: float | None = None,
        degree_race: bool = True,
        degree_race_limit: int | None = None,
        verify_on_image_primes: bool = True,
        batch: bool = False,
        n_cores: int = 1,
        lookahead: Literal["none", "certain", "speculative"] = "certain",
        progress: Callable[[dict[str, Any]], Any] | None = None,
        interrupt_check: Callable[[], bool] | None = None,
        replay: Iterable[Sequence[Any]] | None = None,
        return_stats: Literal[False] = False,
    ) -> list[Polynomial | ReconstructionError]:
        """
        Reconstruct several polynomials with rational coefficients from their values
        modulo primes, given by one black box that evaluates them all.

        `black_box(prime, point)` returns a list with the value of each polynomial
        modulo `prime` at `point`, each an int or None as for `reconstruct`, or None
        where no polynomial has a value. The first list sets the number of
        polynomials, and every later list must have the same length. Where the black
        box cannot evaluate the polynomials modulo `prime` at all, it raises
        `UnusablePrime`, and the reconstruction moves on to another prime.

        The black box is evaluated once at each point shared by several functions.
        Changing the set or order of functions can change the points used and the
        cost per function. If a function fails, its entry in the result is a
        ReconstructionError and the other functions continue.
        A function that is not a polynomial fails this way. Over the rationals, the
        functions also share the primes: the black box is called for one prime at a
        time, and never again for a prime once the next one has started.

        The black box must be deterministic: a point must always give the same value.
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

        With the same settings and black box, the black box is called at the same
        points and gives the same results, for a given Symbolica version. Each result
        is probabilistic, as for `reconstruct`.

        With `batch=True`, the black box is called as `black_box(prime, points)` with
        a list of points modulo one prime. It returns a list with an entry per point,
        in order: the list of values at that point, in the same form as above. A list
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
                ...  # the list of values at one point, as without batch=True

            if __name__ == "__main__":
                with ProcessPoolExecutor(8) as pool:
                    def black_box(prime, points, required=None):
                        if required is not None:
                            points = points[:max(required, 8)]
                        chunk = max(1, len(points) // 32)
                        return list(pool.map(f, [prime] * len(points), points, chunksize=chunk))

                    g = Polynomial.reconstruct_multiple(black_box, [x, y], batch=True, n_cores=8)

        Worker processes that run only Python code or other programs need no
        license. Workers that call Symbolica themselves need one, since without a
        license Symbolica runs on one thread per user, across all processes. With the
        start methods "spawn" and "forkserver" (the default on every platform since
        Python 3.14), the workers import the main module again: keep its code that
        uses Symbolica under `if __name__ == "__main__":`.

        Examples
        --------
        >>> from symbolica import E, S, Polynomial
        >>> x, y = S('x', 'y')
        >>> def black_box(prime, point):
        ...     x, y = point
        ...     return [x * y + 1, pow(x, 20, prime) * pow(7, -1, prime) + y]
        >>> f, g = Polynomial.reconstruct_multiple(black_box, [x, y])
        >>> g == E('x^20/7+y').to_polynomial(vars=[x, y])
        True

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
        batch: bool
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
                        log.write(json.dumps(entry) + "\\n")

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
        return_stats: bool
            Also return the statistics of the call and of each polynomial (default:
            False).

        Returns
        -------
        list[Polynomial | ReconstructionError] | tuple[list[Polynomial | ReconstructionError], dict[str, int | list[int] | list[str] | list[dict[str, int | list[int] | list[str]]]]]
            A list with an entry per function, in the order of the lists of the
            black box: the function, as `reconstruct` returns it, or the
            ReconstructionError of its failure.
            With `return_stats=True`, a tuple of the list and a dict with the work
            of the call, keyed as for `reconstruct`, in which `probes` counts the
            points at which the black box was evaluated, and with the key
            `output_stats`: a list with a dict per function, of the same form,
            with its work in this call. Its `probes` are the points that
            the function used, whichever function asked for them first.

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
        """

    @overload
    @classmethod
    def reconstruct_multiple(
        _cls,
        black_box: Callable[[int, list[int]], Sequence[int | None] | None] | Callable[[int, list[list[int]]], Sequence[Sequence[int | None] | None]] | Callable[[int, list[list[int]], int], Sequence[Sequence[int | None] | None]],
        variables: Sequence[Expression],
        *,
        method: Literal["automatic", "cuyt_lee", "cuyt_lee_pruned", "balanced_zippel", "balanced_zippel_separated", "hu_monagan", "polynomial_bma"] = "automatic",
        seed: int | None = None,
        verification_points: int = 3,
        initial_degree_bound: int | None = None,
        max_degree: int | None = None,
        bma_degree_bounds: Sequence[int] | None = None,
        max_probes: int | None = None,
        max_attempts: int | None = None,
        verification_primes: int = 1,
        max_bad_primes: int = 0,
        max_primes: int | None = None,
        max_time: float | None = None,
        degree_race: bool = True,
        degree_race_limit: int | None = None,
        verify_on_image_primes: bool = True,
        batch: bool = False,
        n_cores: int = 1,
        lookahead: Literal["none", "certain", "speculative"] = "certain",
        progress: Callable[[dict[str, Any]], Any] | None = None,
        interrupt_check: Callable[[], bool] | None = None,
        replay: Iterable[Sequence[Any]] | None = None,
        return_stats: Literal[True],
    ) -> tuple[list[Polynomial | ReconstructionError], dict[str, int | list[int] | list[str] | list[dict[str, int | list[int] | list[str]]]]]:
        """
        Reconstruct several polynomials with rational coefficients from their values
        modulo primes, given by one black box that evaluates them all.

        `black_box(prime, point)` returns a list with the value of each polynomial
        modulo `prime` at `point`, each an int or None as for `reconstruct`, or None
        where no polynomial has a value. The first list sets the number of
        polynomials, and every later list must have the same length. Where the black
        box cannot evaluate the polynomials modulo `prime` at all, it raises
        `UnusablePrime`, and the reconstruction moves on to another prime.

        The black box is evaluated once at each point shared by several functions.
        Changing the set or order of functions can change the points used and the
        cost per function. If a function fails, its entry in the result is a
        ReconstructionError and the other functions continue.
        A function that is not a polynomial fails this way. Over the rationals, the
        functions also share the primes: the black box is called for one prime at a
        time, and never again for a prime once the next one has started.

        The black box must be deterministic: a point must always give the same value.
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

        With the same settings and black box, the black box is called at the same
        points and gives the same results, for a given Symbolica version. Each result
        is probabilistic, as for `reconstruct`.

        With `batch=True`, the black box is called as `black_box(prime, points)` with
        a list of points modulo one prime. It returns a list with an entry per point,
        in order: the list of values at that point, in the same form as above. A list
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
                ...  # the list of values at one point, as without batch=True

            if __name__ == "__main__":
                with ProcessPoolExecutor(8) as pool:
                    def black_box(prime, points, required=None):
                        if required is not None:
                            points = points[:max(required, 8)]
                        chunk = max(1, len(points) // 32)
                        return list(pool.map(f, [prime] * len(points), points, chunksize=chunk))

                    g = Polynomial.reconstruct_multiple(black_box, [x, y], batch=True, n_cores=8)

        Worker processes that run only Python code or other programs need no
        license. Workers that call Symbolica themselves need one, since without a
        license Symbolica runs on one thread per user, across all processes. With the
        start methods "spawn" and "forkserver" (the default on every platform since
        Python 3.14), the workers import the main module again: keep its code that
        uses Symbolica under `if __name__ == "__main__":`.

        Examples
        --------
        >>> from symbolica import E, S, Polynomial
        >>> x, y = S('x', 'y')
        >>> def black_box(prime, point):
        ...     x, y = point
        ...     return [x * y + 1, pow(x, 20, prime) * pow(7, -1, prime) + y]
        >>> f, g = Polynomial.reconstruct_multiple(black_box, [x, y])
        >>> g == E('x^20/7+y').to_polynomial(vars=[x, y])
        True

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
        batch: bool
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
                        log.write(json.dumps(entry) + "\\n")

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
        return_stats: bool
            Also return the statistics of the call and of each polynomial (default:
            False).

        Returns
        -------
        list[Polynomial | ReconstructionError] | tuple[list[Polynomial | ReconstructionError], dict[str, int | list[int] | list[str] | list[dict[str, int | list[int] | list[str]]]]]
            A list with an entry per function, in the order of the lists of the
            black box: the function, as `reconstruct` returns it, or the
            ReconstructionError of its failure.
            With `return_stats=True`, a tuple of the list and a dict with the work
            of the call, keyed as for `reconstruct`, in which `probes` counts the
            points at which the black box was evaluated, and with the key
            `output_stats`: a list with a dict per function, of the same form,
            with its work in this call. Its `probes` are the points that
            the function used, whichever function asked for them first.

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
        """

    def to_number_field(self, min_poly: Polynomial) -> NumberFieldPolynomial:
        """
        Convert the coefficients of the polynomial to a number field defined by the minimal polynomial `min_poly`.

        Examples
        --------
        >>> from symbolica import *
        >>> a = P('a').to_number_field(P('a^2-2'))
        >>> print(a * a)  # 2
        Parameters
        ----------
        min_poly: Polynomial
            The minimal polynomial that defines the algebraic extension.
        """

    def adjoin(
        self, min_poly: Polynomial, new_symbol: Expression | None = None
    ) -> tuple[Polynomial, Polynomial, Polynomial]:
        """
        Adjoin the coefficient ring of this polynomial `R[a]` with `b`, whose minimal polynomial
        is `R[a][b]` and form `R[b]`. Also return the new representation of `a` and `b`.

        `b`  must be irreducible over `R` and `R[a]`; this is not checked.

        If `new_symbol` is provided, the variable of the new extension will be renamed to it.
        Otherwise, the variable of the new extension will be the same as that of `b`.

        Examples
        --------

        >>> from symbolica import *
        >>> sqrt2 = P('a^2-2')
        >>> sqrt23 = P('b^2-a-3')
        >>> (min_poly, rep2, rep23) = sqrt2.adjoin(sqrt23)
        >>>
        >>> # convert to number field
        >>> a = P('a^2+b').replace(S('b'), rep23).replace(S('a'), rep2).to_number_field(min_poly)

        Parameters
        ----------
        min_poly: Polynomial
            The minimal polynomial that defines the algebraic extension.
        new_symbol: Expression | None
            The symbol chosen for the adjoined generator.
        """

    def simplify_algebraic_number(self, min_poly: Polynomial) -> Polynomial:
        """
        Find the minimal polynomial for the algebraic number represented by this polynomial
        expressed in the number field defined by `minimal_poly`.

        Examples
        --------

        >>> from symbolica import *
        >>> (min_poly, rep2, rep23) = P('a^2-2').adjoin(P('b^2-3'))
        >>> rep2.simplify_algebraic_number(min_poly)

        Yields `b^2-2`.

        Parameters
        ----------
        min_poly: Polynomial
            The minimal polynomial that defines the algebraic extension.
        """

class NumberFieldPolynomial:
    """A Symbolica polynomial with rational coefficients."""

    def inverse_mod_pow(self, order: int) -> NumberFieldPolynomial | None:
        """Invert a univariate polynomial modulo `x**order`, or return None for a zero constant term."""

    def div_mod_pow(self, den: NumberFieldPolynomial, order: int) -> NumberFieldPolynomial | None:
        """Divide univariate polynomials modulo `x**order`, or return None if `den(0) == 0`."""

    def rational_reconstruct_mod_pow(self, order: int) -> tuple[NumberFieldPolynomial, NumberFieldPolynomial, int] | None:
        """Reconstruct from coefficients below x**order. Return numerator, denominator with constant term one, and unused orders, or None at order zero."""

    def rational_approximant(self, deg_n: int, deg_d: int) -> tuple[NumberFieldPolynomial, NumberFieldPolynomial, int] | None:
        """Return the Padé numerator, normalized denominator, and surplus, or None if no admissible pair exists. Each degree bound must be between 0 and 65535."""

    def __copy__(self) -> NumberFieldPolynomial:
        """
        Copy the polynomial.
        """

    def __deepcopy__(self, memo: Any) -> NumberFieldPolynomial:
        """
        Deep copy this object.
        """

    def __str__(self) -> str:
        """
        Print the polynomial in a human-readable format.
        """

    def format_plain(self) -> str:
        """
        Convert the polynomial into a plain string, useful for importing and exporting.
        """

    def _repr_html_(self) -> str:
        """
        Convert the polynomial into an HTML representation.
        """

    def formatted(
        self,
        max_terms: int | None = None,
        mode: PrintMode = PrintMode.Symbolica,
        max_line_length: int | None = 80,
        indentation: int = 4,
        fill_indented_lines: bool = True,
        terms_on_new_line: bool = False,
        color_top_level_sum: bool = True,
        color_builtin_symbols: bool = True,
        bracket_level_colors: Sequence[int] | None = None,
        print_ring: bool = True,
        symmetric_representation_for_finite_field: bool = False,
        explicit_rational_polynomial: bool = False,
        number_thousands_separator: str | None = None,
        multiplication_operator: str | None = None,
        double_star_for_exponentiation: bool = False,
        function_brackets: tuple[str, str] = ("(", ")"),
        num_exp_as_superscript: bool = True,
        precision: int | None = None,
        show_namespaces: bool = False,
        hide_namespace: str | None = None,
        include_attributes: bool = False,
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None = None,
        *,
        mathml: bool = True,
        page_size: int | None = None,
        font_size: float | None = None,
    ) -> FormattedOutput:
        """
        Convert the polynomial into a rich display object, with tunable settings.
        Native MathML is used by default; mathml=False restores highlighted text.
        page_size (1–500) sets the initial preview and popup page size; None
        shows 25 terms. font_size sets the MathML font size in CSS pixels
        (1–1000); None uses set_mathml_font_size, or 21 pixels. Use
        .mathml_viewer() on the result for a pager without notebook packages.
        str(...) continues to return plain text.

        Parameters
        ----------
        max_terms: int | None
            The maximum number of terms to print before truncating the output.
        mode: PrintMode
            The mode that controls how the input is interpreted or formatted.
        max_line_length: int | None
            The preferred maximum line length before wrapping.
        indentation: int
            The number of spaces used for wrapped lines.
        fill_indented_lines: bool
            Whether wrapped lines should be padded to the configured indentation.
        terms_on_new_line: bool
            Whether wrapped output should place terms on separate lines.
        color_top_level_sum: bool
            Whether top-level sums should be colorized.
        color_builtin_symbols: bool
            Whether built-in symbols should be colorized.
        bracket_level_colors: Sequence[int] | None
            The colors assigned to successive nested bracket levels.
        print_ring: bool
            Whether the coefficient ring should be included in the printed output.
        symmetric_representation_for_finite_field: bool
            Whether finite-field elements should be printed using symmetric representatives.
        explicit_rational_polynomial: bool
            Whether rational polynomials should be printed explicitly as numerator and denominator.
        number_thousands_separator: str | None
            The separator inserted between groups of digits in printed integers.
        multiplication_operator: str | None
            Defaults to '·' in text and implicit multiplication in MathML. LaTeX and Typst always use implicit multiplication.
        double_star_for_exponentiation: bool
            Whether exponentiation should be printed as `**` instead of `^`.
        function_brackets: tuple[str, str]
            The opening and closing brackets used when printing function arguments.
        num_exp_as_superscript: bool
            Whether small integer exponents should be printed as superscripts.
        precision: int | None
            The decimal precision used when printing numeric coefficients.
        show_namespaces: bool
            Whether namespaces should be included in the formatted output.
        hide_namespace: str | None
            A namespace prefix to omit from printed symbol names.
        include_attributes: bool
            Whether symbol attributes should be included in the printed output.
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None
            Custom print data passed through to custom print callbacks.
        """

    def _repr_mimebundle_(self, include: list[str] | None = None, exclude: list[str] | None = None) -> Any:
        """Prefer the shared MathML pager in notebooks."""
    def _display_(self) -> Any:
        """Display native MathML with paging in marimo."""
    def _repr_latex_(self) -> str:
        """
        Convert the polynomial into a LaTeX representation.
        """

    def _repr_pretty_(self, pretty, cycle: bool):
        """
        Convert the polynomial into a pretty string representation.
        """

    def to_latex(self) -> str:
        """
        Convert the polynomial into a LaTeX string.
        """

    def format(
        self,
        mode: PrintMode = PrintMode.Symbolica,
        max_line_length: int | None = 80,
        indentation: int = 4,
        fill_indented_lines: bool = True,
        terms_on_new_line: bool = False,
        color_top_level_sum: bool = True,
        color_builtin_symbols: bool = True,
        bracket_level_colors: Sequence[int] | None = [
            244,
            25,
            97,
            36,
            38,
            40,
            42,
            44,
            46,
            48,
            50,
            52,
            54,
            56,
            58,
            60,
        ],
        print_ring: bool = True,
        symmetric_representation_for_finite_field: bool = False,
        explicit_rational_polynomial: bool = False,
        number_thousands_separator: str | None = None,
        multiplication_operator: str | None = None,
        double_star_for_exponentiation: bool = False,
        function_brackets: tuple[str, str] = ("(", ")"),
        num_exp_as_superscript: bool = True,
        precision: int | None = None,
        show_namespaces: bool = False,
        hide_namespace: str | None = None,
        include_attributes: bool = False,
        max_terms: int | None = None,
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None = None,
    ) -> str:
        """
        Convert the polynomial into a human-readable string, with tunable settings.

        Examples
        --------
        >>> p = FiniteFieldNumberFieldPolynomial.parse("3*x^2+2*x+7*x^3", ['x'], 11)
        >>> print(p.format(symmetric_representation_for_finite_field=True))

        Yields `z³⁴+x^(x+2)+y⁴+f(x,x²)+128_378_127_123 z^(2/3) w² x⁻¹ y⁻¹+3/5`.

        Parameters
        ----------
        mode: PrintMode
            The mode that controls how the input is interpreted or formatted.
        max_line_length: int | None
            The preferred maximum line length before wrapping.
        indentation: int
            The number of spaces used for wrapped lines.
        fill_indented_lines: bool
            Whether wrapped lines should be padded to the configured indentation.
        terms_on_new_line: bool
            Whether wrapped output should place terms on separate lines.
        color_top_level_sum: bool
            Whether top-level sums should be colorized.
        color_builtin_symbols: bool
            Whether built-in symbols should be colorized.
        bracket_level_colors: Sequence[int] | None
            The colors assigned to successive nested bracket levels.
        print_ring: bool
            Whether the coefficient ring should be included in the printed output.
        symmetric_representation_for_finite_field: bool
            Whether finite-field elements should be printed using symmetric representatives.
        explicit_rational_polynomial: bool
            Whether rational polynomials should be printed explicitly as numerator and denominator.
        number_thousands_separator: str | None
            The separator inserted between groups of digits in printed integers.
        multiplication_operator: str | None
            Defaults to '·' in text and implicit multiplication in MathML. LaTeX and Typst always use implicit multiplication.
        double_star_for_exponentiation: bool
            Whether exponentiation should be printed as `**` instead of `^`.
        function_brackets: tuple[str, str]
            The opening and closing brackets used when printing function arguments.
        num_exp_as_superscript: bool
            Whether small integer exponents should be printed as superscripts.
        precision: int | None
            The decimal precision used when printing numeric coefficients.
        show_namespaces: bool
            Whether namespaces should be included in the formatted output.
        hide_namespace: str | None
            A namespace prefix to omit from printed symbol names.
        include_attributes: bool
            Whether symbol attributes should be included in the printed output.
        max_terms: int | None
            The maximum number of terms to print before truncating the output.
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None
            Custom print data passed through to custom print callbacks.
        """

    def nterms(self) -> int:
        """
        Get the number of terms in the polynomial.
        """

    def get_variables(self) -> Sequence[Expression]:
        """
        Get the list of variables in the internal ordering of the polynomial.
        """

    def __eq__(self, rhs: object) -> bool:
        """
        Check if two polynomials are equal.

        Parameters
        ----------
        rhs: Polynomial | int
            The right-hand-side operand.
        """

    def __ne__(self, rhs: object) -> bool:
        """
        Check if two polynomials are not equal.

        Parameters
        ----------
        rhs: Polynomial | int
            The right-hand-side operand.
        """

    def __lt__(self, rhs: int) -> bool:
        """
        Check if the polynomial is less than an integer.

        Parameters
        ----------
        rhs: int
            The right-hand-side operand.
        """

    def __le__(self, rhs: int) -> bool:
        """
        Check if the polynomial is less than or equal to an integer.

        Parameters
        ----------
        rhs: int
            The right-hand-side operand.
        """

    def __gt__(self, rhs: int) -> bool:
        """
        Check if the polynomial is greater than an integer.

        Parameters
        ----------
        rhs: int
            The right-hand-side operand.
        """

    def __ge__(self, rhs: int) -> bool:
        """
        Check if the polynomial is greater than or equal to an integer.

        Parameters
        ----------
        rhs: int
            The right-hand-side operand.
        """

    def __add__(self, rhs: NumberFieldPolynomial | int) -> NumberFieldPolynomial:
        """
        Add two polynomials `self` and `rhs`, returning the result.

        Parameters
        ----------
        rhs: NumberFieldPolynomial | int
            The right-hand-side operand.
        """

    def __sub__(self, rhs: NumberFieldPolynomial | int) -> NumberFieldPolynomial:
        """
        Subtract polynomials `rhs` from `self`, returning the result.

        Parameters
        ----------
        rhs: NumberFieldPolynomial | int
            The right-hand-side operand.
        """

    def __mul__(self, rhs: NumberFieldPolynomial | int) -> NumberFieldPolynomial:
        """
        Multiply two polynomials `self` and `rhs`, returning the result.

        Parameters
        ----------
        rhs: NumberFieldPolynomial | int
            The right-hand-side operand.
        """

    def __radd__(self, rhs: NumberFieldPolynomial | int) -> NumberFieldPolynomial:
        """
        Add two polynomials `self` and `rhs`, returning the result.

        Parameters
        ----------
        rhs: NumberFieldPolynomial | int
            The right-hand-side operand.
        """

    def __rsub__(self, rhs: NumberFieldPolynomial | int) -> NumberFieldPolynomial:
        """
        Subtract polynomials `self` from `rhs`, returning the result.

        Parameters
        ----------
        rhs: NumberFieldPolynomial | int
            The right-hand-side operand.
        """

    def __rmul__(self, rhs: NumberFieldPolynomial | int) -> NumberFieldPolynomial:
        """
        Multiply two polynomials `self` and `rhs`, returning the result.

        Parameters
        ----------
        rhs: NumberFieldPolynomial | int
            The right-hand-side operand.
        """

    def __floordiv__(self, rhs: Polynomial) -> Polynomial:
        """
        Divide the polynomial `self` by `rhs`, rounding down, returning the result.

        Parameters
        ----------
        rhs: Polynomial
            The right-hand-side operand.
        """

    def __truediv__(self, rhs: NumberFieldPolynomial) -> NumberFieldPolynomial:
        """
        Divide the polynomial `self` by `rhs` if possible, returning the result.

        Parameters
        ----------
        rhs: NumberFieldPolynomial
            The right-hand-side operand.
        """

    def quot_rem(
        self, rhs: NumberFieldPolynomial
    ) -> tuple[NumberFieldPolynomial, NumberFieldPolynomial]:
        """
        Divide `self` by `rhs`, returning the quotient and remainder.

        Parameters
        ----------
        rhs: NumberFieldPolynomial
            The right-hand-side operand.
        """

    def __mod__(self, rhs: NumberFieldPolynomial) -> NumberFieldPolynomial:
        """
        Compute the remainder of the division of `self` by `rhs`.

        Parameters
        ----------
        rhs: NumberFieldPolynomial
            The right-hand-side operand.
        """

    def __neg__(self) -> NumberFieldPolynomial:
        """
        Negate the polynomial.
        """

    def __pow__(self, exp: int) -> NumberFieldPolynomial:
        """
        Raise the polynomial to the power of `exp`, returning the result.

        Parameters
        ----------
        exp: int
            The exponent.
        """

    def __contains__(self, var: Expression) -> bool:
        """
        Check if the polynomial contains the given variable.

        Parameters
        ----------
        var: Expression
            The variable whose presence should be tested.
        """

    def contains(self, var: Expression) -> bool:
        """
        Check if the polynomial contains the given variable.

        Parameters
        ----------
        var: Expression
            The variable whose presence should be tested.
        """

    def degree(self, var: Expression) -> int:
        """
        Get the degree of the polynomial in `var`.

        Parameters
        ----------
        var: Expression
            The variable whose degree should be returned.
        """

    def reorder(self, vars: Sequence[Expression]) -> None:
        """
        Reorder the polynomial in-place to use the given variable order.

        Parameters
        ----------
        vars: Sequence[Expression]
            The variables treated as polynomial variables, in the given order.
        """

    def gcd(self, *rhs: NumberFieldPolynomial) -> NumberFieldPolynomial:
        """
        Compute the greatest common divisor (GCD) of two or more polynomials.

        Parameters
        ----------
        rhs: NumberFieldPolynomial
            The right-hand-side operand.
        """

    def extended_gcd(
        self, rhs: NumberFieldPolynomial
    ) -> tuple[NumberFieldPolynomial, NumberFieldPolynomial, NumberFieldPolynomial]:
        """
        Compute the extended GCD of two polynomials, yielding the GCD and the Bezout coefficients `s` and `t`
        such that `self * s + rhs * t = gcd(self, rhs)`.

        Parameters
        ----------
        rhs: NumberFieldPolynomial
            The right-hand-side operand.
        """

    def resultant(
        self, rhs: NumberFieldPolynomial, var: Expression
    ) -> NumberFieldPolynomial:
        """
        Compute the resultant of two polynomials with respect to the variable `var`.

        Parameters
        ----------
        rhs: NumberFieldPolynomial
            The right-hand-side operand.
        var: Expression
            The variable with respect to which the resultant is computed.
        """

    def factor_square_free(self) -> list[tuple[NumberFieldPolynomial, int]]:
        """
        Compute the square-free factorization of the polynomial.

        Examples
        --------

        >>> from symbolica import *
        >>> p = E('3*(2*x^2+y)(x^3+y)^2(1+4*y)^2(1+x)').expand().to_polynomial()
        >>> print('Square-free factorization of {}:'.format(p))
        >>> for f, exp in p.factor_square_free():
        >>>     print('\t({})^{}'.format(f, exp))
        """

    def factor(self) -> list[tuple[NumberFieldPolynomial, int]]:
        """
        Factorize the polynomial.

        Examples
        --------

        >>> from symbolica import *
        >>> p = E('(x+1)(x+2)(x+3)(x+4)(x+5)(x^2+6)(x^3+7)(x+8)(x^4+9)(x^5+x+10)').expand().to_polynomial()
        >>> print('Factorization of {}:'.format(p))
        >>> for f, exp in p.factor():
        >>>     print('\t({})^{}'.format(f, exp))
        """

    def derivative(self, x: Expression) -> NumberFieldPolynomial:
        """
        Take a derivative in `x`.

        Examples
        --------

        >>> from symbolica import *
        >>> x = S('x')
        >>> p = E('x^2+2').to_polynomial()
        >>> print(p.derivative(x))

        Parameters
        ----------
        x: Expression
            The variable with respect to which to differentiate.
        """

    def integrate(self, x: Expression) -> NumberFieldPolynomial:
        """
        Integrate the polynomial in `x`.

        Examples
        --------

        >>> from symbolica import *
        >>> x = S('x')
        >>> p = E('x^2+2').to_polynomial()
        >>> print(p.integrate(x))

        Parameters
        ----------
        x: Expression
            The variable with respect to which to integrate.
        """

    def content(self) -> NumberFieldPolynomial:
        """
        Get the content, i.e., the GCD of the coefficients.

        Examples
        --------

        >>> from symbolica import *
        >>> p = E('3x^2+6x+9').to_polynomial()
        >>> print(p.content())
        """

    def primitive(self) -> NumberFieldPolynomial:
        """
        Get the primitive part of the polynomial, i.e., the polynomial
        with the content removed.

        Examples
        --------
        >>> from symbolica import Expression as E
        >>> p = E('3x^2+6x+9').to_polynomial()
        >>> print(p.primitive())  # x^2+2*x+3
        """

    def monic(self) -> NumberFieldPolynomial:
        """
        Get the monic part of the polynomial, i.e., the polynomial
        divided by its leading coefficient.

        Examples
        --------
        >>> from symbolica import Expression as E
        >>> p = E('6x^2+3x+9').to_polynomial()
        >>> print(p.monic())  # x^2+1/2*x+2/3
        """

    def lcoeff(self) -> NumberFieldPolynomial:
        """
        Get the leading coefficient.

        Examples
        --------
        >>> from symbolica import Expression as E
        >>> p = E('3x^2+6x+9').to_polynomial().lcoeff()
        >>> print(p)  # 3
        """

    def coefficient_list(
        self, xs: Expression | Sequence[Expression] | None = None
    ) -> list[tuple[list[int], NumberFieldPolynomial]]:
        """
        Get the coefficient list, optionally in the variables `xs`.

        Examples
        --------

        >>> from symbolica import *
        >>> x = S('x')
        >>> p = E('x*y+2*x+x^2').to_polynomial()
        >>> for n, pp in p.coefficient_list(x):
        >>>     print(n, pp)

        Parameters
        ----------
        xs: Expression | Sequence[Expression] | None
            The variables with respect to which coefficients should be listed.
        """

    @classmethod
    def groebner_basis(
        _cls,
        system: list[NumberFieldPolynomial],
        grevlex: bool = True,
        print_stats: bool = False,
        *,
        use_fglm: bool = False,
    ) -> list[NumberFieldPolynomial]:
        """
        Compute the Groebner basis of a polynomial system.

        If `grevlex=True`, reverse graded lexicographical ordering is used,
        otherwise the ordering is lexicographical.

        If `print_stats=True` intermediate statistics will be printed.

        Parameters
        ----------
        system: list[NumberFieldPolynomial]
            The equations or polynomials that define the system.
        grevlex: bool
            Whether graded reverse lexicographic ordering should be used.
        print_stats: bool
            Whether Groebner basis statistics should be printed during computation.
        use_fglm: bool
            With `grevlex=False`, compute in grevlex order first and convert
            to lex with FGLM for zero-dimensional systems. If conversion fails,
            compute in lex order instead. Ignored when `grevlex=True`.
        """

    def reduce(
        self, gs: Sequence[Polynomial], grevlex: bool = True
    ) -> NumberFieldPolynomial:
        """
        Completely reduce the polynomial w.r.t the polynomials `gs`.

        If `grevlex=True`, reverse graded lexicographical ordering is used,
        otherwise the ordering is lexicographical.

        Examples
        --------
        >>> E('y^2+x').to_polynomial().reduce([E('x').to_polynomial()])

        yields `y^2`

        Parameters
        ----------
        gs: Sequence[Polynomial]
            The polynomials that define the reducing set.
        grevlex: bool
            Whether graded reverse lexicographic ordering should be used.
        """

    def to_expression(self) -> Expression:
        """
        Convert the polynomial to an expression.

        Examples
        --------

        >>> from symbolica import *
        >>> e = E('x*y+2*x+x^2')
        >>> p = e.to_polynomial()
        >>> print((e - p.to_expression()).expand())
        """

    def replace(
        self, x: Expression, v: NumberFieldPolynomial | int
    ) -> NumberFieldPolynomial:
        """
        Replace the variable `x` with a polynomial `v`.

        Examples
        --------

        >>> from symbolica import *
        >>> x = S('x')
        >>> p = E('x*y+2*x+x^2').to_polynomial()
        >>> r = E('y+1').to_polynomial()
        >>> p.replace(x, r)

        Parameters
        ----------
        x: Expression
            The variable to replace.
        v: NumberFieldPolynomial | int
            The polynomial or scalar value that should replace `x`.
        """

    def get_minimal_polynomial(self) -> Polynomial:
        """
        Get the minimal polynomial of the algebraic extension.
        """

    def to_polynomial(self) -> Polynomial:
        """
        Convert the number field polynomial to a rational polynomial.
        """

class FiniteFieldPolynomial:
    """A Symbolica polynomial with finite field coefficients."""

    def inverse_mod_pow(self, order: int) -> FiniteFieldPolynomial | None:
        """Invert a univariate polynomial modulo `x**order`, or return None for a zero constant term."""

    def div_mod_pow(self, den: FiniteFieldPolynomial, order: int) -> FiniteFieldPolynomial | None:
        """Divide univariate polynomials modulo `x**order`, or return None if `den(0) == 0`."""

    def rational_reconstruct_mod_pow(self, order: int) -> tuple[FiniteFieldPolynomial, FiniteFieldPolynomial, int] | None:
        """Reconstruct from coefficients below x**order. Return numerator, denominator with constant term one, and unused orders, or None at order zero."""

    def rational_approximant(self, deg_n: int, deg_d: int) -> tuple[FiniteFieldPolynomial, FiniteFieldPolynomial, int] | None:
        """Return the Padé numerator, normalized denominator, and surplus, or None if no admissible pair exists. Each degree bound must be between 0 and 65535."""

    @classmethod
    def parse(
        _cls,
        input: str,
        vars: Sequence[str],
        prime: int,
        default_namespace: str | None = None,
    ) -> FiniteFieldPolynomial:
        """
        Parse a polynomial with integer coefficients from a string.
        The input must be written in an expanded format and a list of all
        the variables must be provided.

        If these requirements are too strict, use `Expression.to_polynomial()` or
        `RationalPolynomial.parse()` instead.

        Examples
        --------
        >>> e = FiniteFieldPolynomial.parse('18*x^2+y+y*4', ['x', 'y'], 17)

        Parameters
        ----------
        input: str
            The input value.
        vars: Sequence[str]
            The variables treated as polynomial variables, in the given order.
        prime: int
            The prime modulus of the finite field.
        default_namespace: str | None
            The namespace assumed for unqualified symbols during parsing.

        Raises
        ------
        ValueError
            If the input is not a valid Symbolica polynomial.
        """

    def __copy__(self) -> FiniteFieldPolynomial:
        """
        Copy the polynomial.
        """

    def __deepcopy__(self, memo: Any) -> FiniteFieldPolynomial:
        """
        Deep copy this object.
        """

    def __str__(self) -> str:
        """
        Print the polynomial in a human-readable format.
        """

    def format_plain(self) -> str:
        """
        Convert the polynomial into a plain string, useful for importing and exporting.
        """

    def _repr_html_(self) -> str:
        """
        Convert the polynomial into an HTML representation.
        """

    def formatted(
        self,
        max_terms: int | None = None,
        mode: PrintMode = PrintMode.Symbolica,
        max_line_length: int | None = 80,
        indentation: int = 4,
        fill_indented_lines: bool = True,
        terms_on_new_line: bool = False,
        color_top_level_sum: bool = True,
        color_builtin_symbols: bool = True,
        bracket_level_colors: Sequence[int] | None = None,
        print_ring: bool = True,
        symmetric_representation_for_finite_field: bool = False,
        explicit_rational_polynomial: bool = False,
        number_thousands_separator: str | None = None,
        multiplication_operator: str | None = None,
        double_star_for_exponentiation: bool = False,
        function_brackets: tuple[str, str] = ("(", ")"),
        num_exp_as_superscript: bool = True,
        precision: int | None = None,
        show_namespaces: bool = False,
        hide_namespace: str | None = None,
        include_attributes: bool = False,
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None = None,
        *,
        mathml: bool = True,
        page_size: int | None = None,
        font_size: float | None = None,
    ) -> FormattedOutput:
        """
        Convert the polynomial into a rich display object, with tunable settings.
        Native MathML is used by default; mathml=False restores highlighted text.
        page_size (1–500) sets the initial preview and popup page size; None
        shows 25 terms. font_size sets the MathML font size in CSS pixels
        (1–1000); None uses set_mathml_font_size, or 21 pixels. Use
        .mathml_viewer() on the result for a pager without notebook packages.
        str(...) continues to return plain text.

        Parameters
        ----------
        max_terms: int | None
            The maximum number of terms to print before truncating the output.
        mode: PrintMode
            The mode that controls how the input is interpreted or formatted.
        max_line_length: int | None
            The preferred maximum line length before wrapping.
        indentation: int
            The number of spaces used for wrapped lines.
        fill_indented_lines: bool
            Whether wrapped lines should be padded to the configured indentation.
        terms_on_new_line: bool
            Whether wrapped output should place terms on separate lines.
        color_top_level_sum: bool
            Whether top-level sums should be colorized.
        color_builtin_symbols: bool
            Whether built-in symbols should be colorized.
        bracket_level_colors: Sequence[int] | None
            The colors assigned to successive nested bracket levels.
        print_ring: bool
            Whether the coefficient ring should be included in the printed output.
        symmetric_representation_for_finite_field: bool
            Whether finite-field elements should be printed using symmetric representatives.
        explicit_rational_polynomial: bool
            Whether rational polynomials should be printed explicitly as numerator and denominator.
        number_thousands_separator: str | None
            The separator inserted between groups of digits in printed integers.
        multiplication_operator: str | None
            Defaults to '·' in text and implicit multiplication in MathML. LaTeX and Typst always use implicit multiplication.
        double_star_for_exponentiation: bool
            Whether exponentiation should be printed as `**` instead of `^`.
        function_brackets: tuple[str, str]
            The opening and closing brackets used when printing function arguments.
        num_exp_as_superscript: bool
            Whether small integer exponents should be printed as superscripts.
        precision: int | None
            The decimal precision used when printing numeric coefficients.
        show_namespaces: bool
            Whether namespaces should be included in the formatted output.
        hide_namespace: str | None
            A namespace prefix to omit from printed symbol names.
        include_attributes: bool
            Whether symbol attributes should be included in the printed output.
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None
            Custom print data passed through to custom print callbacks.
        """

    def _repr_mimebundle_(self, include: list[str] | None = None, exclude: list[str] | None = None) -> Any:
        """Prefer the shared MathML pager in notebooks."""
    def _display_(self) -> Any:
        """Display native MathML with paging in marimo."""
    def _repr_latex_(self) -> str:
        """
        Convert the polynomial into a LaTeX representation.
        """

    def _repr_pretty_(self, pretty, cycle: bool):
        """
        Convert the polynomial into a pretty string representation.
        """

    def to_latex(self) -> str:
        """
        Convert the polynomial into a LaTeX string.
        """

    def format(
        self,
        mode: PrintMode = PrintMode.Symbolica,
        max_line_length: int | None = 80,
        indentation: int = 4,
        fill_indented_lines: bool = True,
        terms_on_new_line: bool = False,
        color_top_level_sum: bool = True,
        color_builtin_symbols: bool = True,
        bracket_level_colors: Sequence[int] | None = [
            244,
            25,
            97,
            36,
            38,
            40,
            42,
            44,
            46,
            48,
            50,
            52,
            54,
            56,
            58,
            60,
        ],
        print_ring: bool = True,
        symmetric_representation_for_finite_field: bool = False,
        explicit_rational_polynomial: bool = False,
        number_thousands_separator: str | None = None,
        multiplication_operator: str | None = None,
        double_star_for_exponentiation: bool = False,
        function_brackets: tuple[str, str] = ("(", ")"),
        num_exp_as_superscript: bool = True,
        precision: int | None = None,
        show_namespaces: bool = False,
        hide_namespace: str | None = None,
        include_attributes: bool = False,
        max_terms: int | None = None,
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None = None,
    ) -> str:
        """
        Convert the polynomial into a human-readable string, with tunable settings.

        Examples
        --------
        >>> p = FiniteFieldPolynomial.parse("3*x^2+2*x+7*x^3", ['x'], 11)
        >>> print(p.format(symmetric_representation_for_finite_field=True))

        Yields `z³⁴+x^(x+2)+y⁴+f(x,x²)+128_378_127_123 z^(2/3) w² x⁻¹ y⁻¹+3/5`.

        Parameters
        ----------
        mode: PrintMode
            The mode that controls how the input is interpreted or formatted.
        max_line_length: int | None
            The preferred maximum line length before wrapping.
        indentation: int
            The number of spaces used for wrapped lines.
        fill_indented_lines: bool
            Whether wrapped lines should be padded to the configured indentation.
        terms_on_new_line: bool
            Whether wrapped output should place terms on separate lines.
        color_top_level_sum: bool
            Whether top-level sums should be colorized.
        color_builtin_symbols: bool
            Whether built-in symbols should be colorized.
        bracket_level_colors: Sequence[int] | None
            The colors assigned to successive nested bracket levels.
        print_ring: bool
            Whether the coefficient ring should be included in the printed output.
        symmetric_representation_for_finite_field: bool
            Whether finite-field elements should be printed using symmetric representatives.
        explicit_rational_polynomial: bool
            Whether rational polynomials should be printed explicitly as numerator and denominator.
        number_thousands_separator: str | None
            The separator inserted between groups of digits in printed integers.
        multiplication_operator: str | None
            Defaults to '·' in text and implicit multiplication in MathML. LaTeX and Typst always use implicit multiplication.
        double_star_for_exponentiation: bool
            Whether exponentiation should be printed as `**` instead of `^`.
        function_brackets: tuple[str, str]
            The opening and closing brackets used when printing function arguments.
        num_exp_as_superscript: bool
            Whether small integer exponents should be printed as superscripts.
        precision: int | None
            The decimal precision used when printing numeric coefficients.
        show_namespaces: bool
            Whether namespaces should be included in the formatted output.
        hide_namespace: str | None
            A namespace prefix to omit from printed symbol names.
        include_attributes: bool
            Whether symbol attributes should be included in the printed output.
        max_terms: int | None
            The maximum number of terms to print before truncating the output.
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None
            Custom print data passed through to custom print callbacks.
        """

    def nterms(self) -> int:
        """
        Get the number of terms in the polynomial.
        """

    def get_variables(self) -> Sequence[Expression]:
        """
        Get the list of variables in the internal ordering of the polynomial.
        """

    def __eq__(self, rhs: object) -> bool:
        """
        Check if two polynomials are equal.

        Parameters
        ----------
        rhs: Polynomial | int
            The right-hand-side operand.
        """

    def __ne__(self, rhs: object) -> bool:
        """
        Check if two polynomials are not equal.

        Parameters
        ----------
        rhs: Polynomial | int
            The right-hand-side operand.
        """

    def __add__(self, rhs: FiniteFieldPolynomial | int) -> FiniteFieldPolynomial:
        """
        Add two polynomials `self` and `rhs`, returning the result.

        Parameters
        ----------
        rhs: FiniteFieldPolynomial | int
            The right-hand-side operand.
        """

    def __sub__(self, rhs: FiniteFieldPolynomial | int) -> FiniteFieldPolynomial:
        """
        Subtract polynomials `rhs` from `self`, returning the result.

        Parameters
        ----------
        rhs: FiniteFieldPolynomial | int
            The right-hand-side operand.
        """

    def __mul__(self, rhs: FiniteFieldPolynomial | int) -> FiniteFieldPolynomial:
        """
        Multiply two polynomials `self` and `rhs`, returning the result.

        Parameters
        ----------
        rhs: FiniteFieldPolynomial | int
            The right-hand-side operand.
        """

    def __radd__(self, rhs: FiniteFieldPolynomial | int) -> FiniteFieldPolynomial:
        """
        Add two polynomials `self` and `rhs`, returning the result.

        Parameters
        ----------
        rhs: FiniteFieldPolynomial | int
            The right-hand-side operand.
        """

    def __rsub__(self, rhs: FiniteFieldPolynomial | int) -> FiniteFieldPolynomial:
        """
        Subtract polynomials `self` from `rhs`, returning the result.

        Parameters
        ----------
        rhs: FiniteFieldPolynomial | int
            The right-hand-side operand.
        """

    def __rmul__(self, rhs: FiniteFieldPolynomial | int) -> FiniteFieldPolynomial:
        """
        Multiply two polynomials `self` and `rhs`, returning the result.

        Parameters
        ----------
        rhs: FiniteFieldPolynomial | int
            The right-hand-side operand.
        """

    def __floordiv__(self, rhs: Polynomial) -> Polynomial:
        """
        Divide the polynomial `self` by `rhs`, rounding down, returning the result.

        Parameters
        ----------
        rhs: Polynomial
            The right-hand-side operand.
        """

    def __truediv__(self, rhs: FiniteFieldPolynomial) -> FiniteFieldPolynomial:
        """
        Divide the polynomial `self` by `rhs` if possible, returning the result.

        Parameters
        ----------
        rhs: FiniteFieldPolynomial
            The right-hand-side operand.
        """

    def quot_rem(
        self, rhs: FiniteFieldPolynomial
    ) -> tuple[FiniteFieldPolynomial, FiniteFieldPolynomial]:
        """
        Divide `self` by `rhs`, returning the quotient and remainder.

        Parameters
        ----------
        rhs: FiniteFieldPolynomial
            The right-hand-side operand.
        """

    def __mod__(self, rhs: FiniteFieldPolynomial) -> FiniteFieldPolynomial:
        """
        Compute the remainder of the division of `self` by `rhs`.

        Parameters
        ----------
        rhs: FiniteFieldPolynomial
            The right-hand-side operand.
        """

    def __neg__(self) -> FiniteFieldPolynomial:
        """
        Negate the polynomial.
        """

    def __pow__(self, exp: int) -> FiniteFieldPolynomial:
        """
        Raise the polynomial to the power of `exp`, returning the result.

        Parameters
        ----------
        exp: int
            The exponent.
        """

    def __contains__(self, var: Expression) -> bool:
        """
        Check if the polynomial contains the given variable.

        Parameters
        ----------
        var: Expression
            The variable whose presence should be tested.
        """

    def contains(self, var: Expression) -> bool:
        """
        Check if the polynomial contains the given variable.

        Parameters
        ----------
        var: Expression
            The variable whose presence should be tested.
        """

    def degree(self, var: Expression) -> int:
        """
        Get the degree of the polynomial in `var`.

        Parameters
        ----------
        var: Expression
            The variable whose degree should be returned.
        """

    def reorder(self, vars: Sequence[Expression]) -> None:
        """
        Reorder the polynomial in-place to use the given variable order.

        Parameters
        ----------
        vars: Sequence[Expression]
            The variables treated as polynomial variables, in the given order.
        """

    def gcd(self, *rhs: FiniteFieldPolynomial) -> FiniteFieldPolynomial:
        """
        Compute the greatest common divisor (GCD) of two or more polynomials.

        Parameters
        ----------
        rhs: FiniteFieldPolynomial
            The right-hand-side operand.
        """

    def extended_gcd(
        self, rhs: FiniteFieldPolynomial
    ) -> tuple[FiniteFieldPolynomial, FiniteFieldPolynomial, FiniteFieldPolynomial]:
        """
        Compute the extended GCD of two polynomials, yielding the GCD and the Bezout coefficients `s` and `t`
        such that `self * s + rhs * t = gcd(self, rhs)`.

        Examples
        --------

        >>> from symbolica import *
        >>> E('(1+x)(20+x)').to_polynomial(modulus=5).extended_gcd(E('x^2+2').to_polynomial(modulus=5))

        yields `(1, 3+4*x, 3+x)`.

        Parameters
        ----------
        rhs: FiniteFieldPolynomial
            The right-hand-side operand.
        """

    def to_integer_polynomial(
        self, symmetric_representation: bool = True
    ) -> Polynomial:
        """
        Convert the polynomial to a polynomial with integer coefficients.

        Parameters
        ----------
        symmetric_representation: bool
            Whether finite-field coefficients should use symmetric integer representatives.
        """

    def resultant(
        self, rhs: FiniteFieldPolynomial, var: Expression
    ) -> FiniteFieldPolynomial:
        """
        Compute the resultant of two polynomials with respect to the variable `var`.

        Parameters
        ----------
        rhs: FiniteFieldPolynomial
            The right-hand-side operand.
        var: Expression
            The variable with respect to which the resultant is computed.
        """

    def factor_square_free(self) -> list[tuple[FiniteFieldPolynomial, int]]:
        """
        Compute the square-free factorization of the polynomial.

        Examples
        --------

        >>> from symbolica import *
        >>> p = E('3*(2*x^2+y)(x^3+y)^2(1+4*y)^2(1+x)').expand().to_polynomial().to_finite_field(7)
        >>> print('Square-free factorization of {}:'.format(p))
        >>> for f, exp in p.factor_square_free():
        >>>     print('\t({})^{}'.format(f, exp))
        """

    def factor(self) -> list[tuple[FiniteFieldPolynomial, int]]:
        """
        Factorize the polynomial.

        Examples
        --------

        >>> from symbolica import *
        >>> p = E('(x+1)(x+2)(x+3)(x+4)(x+5)(x^2+6)(x^3+7)(x+8)(x^4+9)(x^5+x+10)').expand().to_polynomial().to_finite_field(7)
        >>> print('Factorization of {}:'.format(p))
        >>> for f, exp in p.factor():
        >>>     print('\t({})^{}'.format(f, exp))
        """

    def derivative(self, x: Expression) -> FiniteFieldPolynomial:
        """
        Take a derivative in `x`.

        Examples
        --------

        >>> from symbolica import *
        >>> x = S('x')
        >>> p = E('x^2+2').to_polynomial()
        >>> print(p.derivative(x))

        Parameters
        ----------
        x: Expression
            The variable with respect to which to differentiate.
        """

    def integrate(self, x: Expression) -> FiniteFieldPolynomial:
        """
        Integrate the polynomial in `x`.

        Examples
        --------

        >>> from symbolica import *
        >>> x = S('x')
        >>> p = E('x^2+2').to_polynomial()
        >>> print(p.integrate(x))

        Parameters
        ----------
        x: Expression
            The variable with respect to which to integrate.
        """

    def monic(self) -> FiniteFieldPolynomial:
        """
        Get the monic part of the polynomial, i.e., the polynomial
        divided by its leading coefficient.

        Examples
        --------
        >>> from symbolica import Expression as E
        >>> p = E('6x^2+3x+9').to_polynomial()
        >>> print(p.monic())  # x^2+1/2*x+3/2
        """

    def lcoeff(self) -> FiniteFieldPolynomial:
        """
        Get the leading coefficient.

        Examples
        --------
        >>> from symbolica import Expression as E
        >>> p = E('3x^2+6x+9').to_polynomial().lcoeff()
        >>> print(p)  # 3
        """

    def coefficient_list(
        self, xs: Expression | Sequence[Expression] | None = None
    ) -> list[tuple[list[int], FiniteFieldPolynomial]]:
        """
        Get the coefficient list, optionally in the variables `xs`.

        Examples
        --------

        >>> from symbolica import *
        >>> x = S('x')
        >>> p = E('x*y+2*x+x^2').to_polynomial()
        >>> for n, pp in p.coefficient_list(x):
        >>>     print(n, pp)

        Parameters
        ----------
        xs: Expression | Sequence[Expression] | None
            The variables with respect to which coefficients should be listed.
        """

    @classmethod
    def groebner_basis(
        _cls,
        system: list[FiniteFieldPolynomial],
        grevlex: bool = True,
        print_stats: bool = False,
        *,
        use_fglm: bool = False,
    ) -> list[FiniteFieldPolynomial]:
        """
        Compute the Groebner basis of a polynomial system.

        Examples
        --------
        >>> basis = Polynomial.groebner_basis(
        >>>     [E("a b c d - 1").to_polynomial(),
        >>>     E("a b c + a b d + a c d + b c d").to_polynomial(),
        >>>     E("a b + b c + a d + c d").to_polynomial(),
        >>>     E("a + b + c + d").to_polynomial()],
        >>>     grevlex=True,
        >>>     print_stats=True
        >>> )
        >>> for p in basis:
        >>>     print(p)

        Parameters
        ----------
        grevlex: bool
            If `True`, reverse graded lexicographical ordering is used, otherwise the ordering is lexicographical.
        print_stats: bool
            If `True`, intermediate statistics will be printed.
        use_fglm: bool
            With `grevlex=False`, compute in grevlex order first and convert
            to lex with FGLM for zero-dimensional systems. If conversion fails,
            compute in lex order instead. Ignored when `grevlex=True`.
        """

    def reduce(
        self, gs: Sequence[Polynomial], grevlex: bool = True
    ) -> FiniteFieldPolynomial:
        """
        Completely reduce the polynomial w.r.t the polynomials `gs`.

        If `grevlex=True`, reverse graded lexicographical ordering is used,
        otherwise the ordering is lexicographical.

        Examples
        --------
        >>> E('y^2+x').to_polynomial().reduce([E('x').to_polynomial()])

        yields `y^2`

        Parameters
        ----------
        gs: Sequence[Polynomial]
            The polynomials that define the reducing set.
        grevlex: bool
            Whether graded reverse lexicographic ordering should be used.
        """

    def evaluate(self, input: Sequence[int]) -> int:
        """
        Evaluate the polynomial at point `input`.

        Examples
        --------

        >>> from symbolica import *
        >>> P('x*y+2*x+x^2', modulus=5).evaluate([2, 3])

        Yields `4`.

        Parameters
        ----------
        input: Sequence[int]
            The input value.
        """

    def replace(
        self, x: Expression, v: FiniteFieldPolynomial | int
    ) -> FiniteFieldPolynomial:
        """
        Replace the variable `x` with a polynomial `v`.

        Examples
        --------

        >>> from symbolica import *
        >>> p = E('x*y+2*x+x^2').to_polynomial()
        >>> r = E('y+1').to_polynomial()
        >>> p.replace(S('x'), r)

        Parameters
        ----------
        x: Expression
            The variable to replace.
        v: FiniteFieldPolynomial | int
            The polynomial or scalar value that should replace `x`.
        """

    def to_expression(self) -> Expression:
        """
        Convert the polynomial to an expression.
        """

    def to_polynomial(self) -> Polynomial:
        """
        Convert a Galois field polynomial to a simple finite field polynomial.
        """

    def to_galois_field(self, min_poly: FiniteFieldPolynomial) -> FiniteFieldPolynomial:
        """
        Convert the coefficients of the polynomial to a Galois field defined by the minimal polynomial `min_poly`.

        Parameters
        ----------
        min_poly: FiniteFieldPolynomial
            The minimal polynomial that defines the algebraic extension.
        """

    def get_minimal_polynomial(self) -> FiniteFieldPolynomial:
        """
        Get the minimal polynomial of the algebraic extension.
        """

    def get_modulus(self) -> int:
        """
        Get the modulus of the finite field.
        """

    def adjoin(
        self, b: FiniteFieldPolynomial, new_symbol: Expression | None = None
    ) -> tuple[FiniteFieldPolynomial, FiniteFieldPolynomial, FiniteFieldPolynomial]:
        """
        Adjoin the coefficient ring of this polynomial `R[a]` with `b`, whose minimal polynomial
        is `R[a][b]` and form `R[b]`. Also return the new representation of `a` and `b`.

        `b`  must be irreducible over `R` and `R[a]`; this is not checked.

        If `new_symbol` is provided, the variable of the new extension will be renamed to it.
        Otherwise, the variable of the new extension will be the same as that of `b`.

        Parameters
        ----------
        b: FiniteFieldPolynomial
            The finite-field polynomial that defines the extension to adjoin.
        new_symbol: Expression | None
            The symbol chosen for the adjoined generator.
        """

    def simplify_algebraic_number(
        self, min_poly: FiniteFieldPolynomial
    ) -> FiniteFieldPolynomial:
        """
        Find the minimal polynomial for the algebraic number represented by this polynomial
        expressed in the number field defined by `minimal_poly`.

        Parameters
        ----------
        min_poly: FiniteFieldPolynomial
            The minimal polynomial that defines the algebraic extension.
        """

    @overload
    @classmethod
    def reconstruct(
        _cls,
        black_box: Callable[[int, list[int]], int | None] | Callable[[int, list[list[int]]], Sequence[int | None]] | Callable[[int, list[list[int]], int], Sequence[int | None]],
        variables: Sequence[Expression],
        prime: int,
        *,
        method: Literal["automatic", "cuyt_lee", "cuyt_lee_pruned", "balanced_zippel", "balanced_zippel_separated", "hu_monagan", "polynomial_bma"] = "automatic",
        seed: int | None = None,
        verification_points: int = 3,
        initial_degree_bound: int | None = None,
        max_degree: int | None = None,
        bma_degree_bounds: Sequence[int] | None = None,
        max_probes: int | None = None,
        max_attempts: int | None = None,
        max_time: float | None = None,
        degree_race: bool = True,
        degree_race_limit: int | None = None,
        batch: bool = False,
        n_cores: int = 1,
        lookahead: Literal["none", "certain", "speculative"] = "certain",
        progress: Callable[[dict[str, Any]], Any] | None = None,
        interrupt_check: Callable[[], bool] | None = None,
        replay: Iterable[Sequence[Any]] | None = None,
        return_stats: Literal[False] = False,
    ) -> FiniteFieldPolynomial:
        """
        Reconstruct a polynomial over the finite field of `prime` from its values,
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

        The black box must be deterministic: a point must always give the same value.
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

        With the same settings and black box, the black box is called at the same
        points and gives the same result, for a given Symbolica version. The result is
        probabilistic: a candidate is accepted only after it agrees with the black box
        at `verification_points` fresh random points. A wrong candidate passes one
        check with probability at most `d / (prime - 1)`, with `d` about the total
        degree of the result. Prefer a prime of 61 bits or more, or raise
        `verification_points` for a small prime.

        With `batch=True`, the black box is called as `black_box(prime, points)` with
        a list of points modulo one prime. It returns a list with an entry per point,
        in order: the value at that point, in the same form as above. A list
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
                ...  # the value at one point, as without batch=True

            if __name__ == "__main__":
                with ProcessPoolExecutor(8) as pool:
                    def black_box(prime, points, required=None):
                        if required is not None:
                            points = points[:max(required, 8)]
                        chunk = max(1, len(points) // 32)
                        return list(pool.map(f, [prime] * len(points), points, chunksize=chunk))

                    g = FiniteFieldPolynomial.reconstruct(black_box, [x, y], p, batch=True)

        Worker processes that run only Python code or other programs need no
        license. Workers that call Symbolica themselves need one, since without a
        license Symbolica runs on one thread per user, across all processes. With the
        start methods "spawn" and "forkserver" (the default on every platform since
        Python 3.14), the workers import the main module again: keep its code that
        uses Symbolica under `if __name__ == "__main__":`.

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
        True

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
        batch: bool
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
                        log.write(json.dumps(entry) + "\\n")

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
        return_stats: bool
            Also return the statistics of the call (default: False).

        Returns
        -------
        FiniteFieldPolynomial | tuple[FiniteFieldPolynomial, dict[str, int | list[int] | list[str]]]
            The polynomial.
            With `return_stats=True`, a tuple of the result and a dict with the
            work of the call, keyed by the fields of the Rust `ReconstructionStats`:
            `probes` (the points at which the black box was evaluated, including
            those that gave None), `poles`, `attempts`, `primes`, `used_primes` (the
            primes at which the black box was called, in order), `unusable_primes`
            (those at which it raised UnusablePrime), `batches` (the calls of a batch
            black box), `unused_probes` (points of batches that no attempt used),
            `replayed_probes` and `unused_replay_samples` (see `replay`),
            `selected_methods` (a list of method names) and more counters.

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
        """

    @overload
    @classmethod
    def reconstruct(
        _cls,
        black_box: Callable[[int, list[int]], int | None] | Callable[[int, list[list[int]]], Sequence[int | None]] | Callable[[int, list[list[int]], int], Sequence[int | None]],
        variables: Sequence[Expression],
        prime: int,
        *,
        method: Literal["automatic", "cuyt_lee", "cuyt_lee_pruned", "balanced_zippel", "balanced_zippel_separated", "hu_monagan", "polynomial_bma"] = "automatic",
        seed: int | None = None,
        verification_points: int = 3,
        initial_degree_bound: int | None = None,
        max_degree: int | None = None,
        bma_degree_bounds: Sequence[int] | None = None,
        max_probes: int | None = None,
        max_attempts: int | None = None,
        max_time: float | None = None,
        degree_race: bool = True,
        degree_race_limit: int | None = None,
        batch: bool = False,
        n_cores: int = 1,
        lookahead: Literal["none", "certain", "speculative"] = "certain",
        progress: Callable[[dict[str, Any]], Any] | None = None,
        interrupt_check: Callable[[], bool] | None = None,
        replay: Iterable[Sequence[Any]] | None = None,
        return_stats: Literal[True],
    ) -> tuple[FiniteFieldPolynomial, dict[str, int | list[int] | list[str]]]:
        """
        Reconstruct a polynomial over the finite field of `prime` from its values,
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

        The black box must be deterministic: a point must always give the same value.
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

        With the same settings and black box, the black box is called at the same
        points and gives the same result, for a given Symbolica version. The result is
        probabilistic: a candidate is accepted only after it agrees with the black box
        at `verification_points` fresh random points. A wrong candidate passes one
        check with probability at most `d / (prime - 1)`, with `d` about the total
        degree of the result. Prefer a prime of 61 bits or more, or raise
        `verification_points` for a small prime.

        With `batch=True`, the black box is called as `black_box(prime, points)` with
        a list of points modulo one prime. It returns a list with an entry per point,
        in order: the value at that point, in the same form as above. A list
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
                ...  # the value at one point, as without batch=True

            if __name__ == "__main__":
                with ProcessPoolExecutor(8) as pool:
                    def black_box(prime, points, required=None):
                        if required is not None:
                            points = points[:max(required, 8)]
                        chunk = max(1, len(points) // 32)
                        return list(pool.map(f, [prime] * len(points), points, chunksize=chunk))

                    g = FiniteFieldPolynomial.reconstruct(black_box, [x, y], p, batch=True)

        Worker processes that run only Python code or other programs need no
        license. Workers that call Symbolica themselves need one, since without a
        license Symbolica runs on one thread per user, across all processes. With the
        start methods "spawn" and "forkserver" (the default on every platform since
        Python 3.14), the workers import the main module again: keep its code that
        uses Symbolica under `if __name__ == "__main__":`.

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
        True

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
        batch: bool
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
                        log.write(json.dumps(entry) + "\\n")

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
        return_stats: bool
            Also return the statistics of the call (default: False).

        Returns
        -------
        FiniteFieldPolynomial | tuple[FiniteFieldPolynomial, dict[str, int | list[int] | list[str]]]
            The polynomial.
            With `return_stats=True`, a tuple of the result and a dict with the
            work of the call, keyed by the fields of the Rust `ReconstructionStats`:
            `probes` (the points at which the black box was evaluated, including
            those that gave None), `poles`, `attempts`, `primes`, `used_primes` (the
            primes at which the black box was called, in order), `unusable_primes`
            (those at which it raised UnusablePrime), `batches` (the calls of a batch
            black box), `unused_probes` (points of batches that no attempt used),
            `replayed_probes` and `unused_replay_samples` (see `replay`),
            `selected_methods` (a list of method names) and more counters.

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
        """

    @overload
    @classmethod
    def reconstruct_multiple(
        _cls,
        black_box: Callable[[int, list[int]], Sequence[int | None] | None] | Callable[[int, list[list[int]]], Sequence[Sequence[int | None] | None]] | Callable[[int, list[list[int]], int], Sequence[Sequence[int | None] | None]],
        variables: Sequence[Expression],
        prime: int,
        *,
        method: Literal["automatic", "cuyt_lee", "cuyt_lee_pruned", "balanced_zippel", "balanced_zippel_separated", "hu_monagan", "polynomial_bma"] = "automatic",
        seed: int | None = None,
        verification_points: int = 3,
        initial_degree_bound: int | None = None,
        max_degree: int | None = None,
        bma_degree_bounds: Sequence[int] | None = None,
        max_probes: int | None = None,
        max_attempts: int | None = None,
        max_time: float | None = None,
        degree_race: bool = True,
        degree_race_limit: int | None = None,
        batch: bool = False,
        n_cores: int = 1,
        lookahead: Literal["none", "certain", "speculative"] = "certain",
        progress: Callable[[dict[str, Any]], Any] | None = None,
        interrupt_check: Callable[[], bool] | None = None,
        replay: Iterable[Sequence[Any]] | None = None,
        return_stats: Literal[False] = False,
    ) -> list[FiniteFieldPolynomial | ReconstructionError]:
        """
        Reconstruct several polynomials over the finite field of `prime` from their
        values, given by one black box that evaluates them all.

        `black_box(prime, point)` returns a list with the value of each polynomial
        modulo `prime` at `point`, each an int or None as for `reconstruct`, or None
        where no polynomial has a value. It is only called with the `prime` of this
        call, and each distinct point is requested at most once. The first list sets
        the number of polynomials, and every later list must have the same length. A
        black box that cannot evaluate the polynomials modulo `prime` at all raises
        `UnusablePrime`, which over a finite field raises ReconstructionError, since
        there is no other prime.

        The black box is evaluated once at each point shared by several functions.
        Changing the set or order of functions can change the points used and the
        cost per function. If a function fails, its entry in the result is a
        ReconstructionError and the other functions continue.
        A function that is not a polynomial fails this way.

        The black box must be deterministic: a point must always give the same value.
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

        With the same settings and black box, the black box is called at the same
        points and gives the same results, for a given Symbolica version. Each result
        is probabilistic, as for `reconstruct`.

        With `batch=True`, the black box is called as `black_box(prime, points)` with
        a list of points modulo one prime. It returns a list with an entry per point,
        in order: the list of values at that point, in the same form as above. A list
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
                ...  # the list of values at one point, as without batch=True

            if __name__ == "__main__":
                with ProcessPoolExecutor(8) as pool:
                    def black_box(prime, points, required=None):
                        if required is not None:
                            points = points[:max(required, 8)]
                        chunk = max(1, len(points) // 32)
                        return list(pool.map(f, [prime] * len(points), points, chunksize=chunk))

                    g = FiniteFieldPolynomial.reconstruct_multiple(black_box, [x, y], p, batch=True, n_cores=8)

        Worker processes that run only Python code or other programs need no
        license. Workers that call Symbolica themselves need one, since without a
        license Symbolica runs on one thread per user, across all processes. With the
        start methods "spawn" and "forkserver" (the default on every platform since
        Python 3.14), the workers import the main module again: keep its code that
        uses Symbolica under `if __name__ == "__main__":`.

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
        True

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
        batch: bool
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
                        log.write(json.dumps(entry) + "\\n")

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
        return_stats: bool
            Also return the statistics of the call and of each polynomial (default:
            False).

        Returns
        -------
        list[FiniteFieldPolynomial | ReconstructionError] | tuple[list[FiniteFieldPolynomial | ReconstructionError], dict[str, int | list[int] | list[str] | list[dict[str, int | list[int] | list[str]]]]]
            A list with an entry per function, in the order of the lists of the
            black box: the function, as `reconstruct` returns it, or the
            ReconstructionError of its failure.
            With `return_stats=True`, a tuple of the list and a dict with the work
            of the call, keyed as for `reconstruct`, in which `probes` counts the
            points at which the black box was evaluated, and with the key
            `output_stats`: a list with a dict per function, of the same form,
            with its work in this call. Its `probes` are the points that
            the function used, whichever function asked for them first.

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
        """

    @overload
    @classmethod
    def reconstruct_multiple(
        _cls,
        black_box: Callable[[int, list[int]], Sequence[int | None] | None] | Callable[[int, list[list[int]]], Sequence[Sequence[int | None] | None]] | Callable[[int, list[list[int]], int], Sequence[Sequence[int | None] | None]],
        variables: Sequence[Expression],
        prime: int,
        *,
        method: Literal["automatic", "cuyt_lee", "cuyt_lee_pruned", "balanced_zippel", "balanced_zippel_separated", "hu_monagan", "polynomial_bma"] = "automatic",
        seed: int | None = None,
        verification_points: int = 3,
        initial_degree_bound: int | None = None,
        max_degree: int | None = None,
        bma_degree_bounds: Sequence[int] | None = None,
        max_probes: int | None = None,
        max_attempts: int | None = None,
        max_time: float | None = None,
        degree_race: bool = True,
        degree_race_limit: int | None = None,
        batch: bool = False,
        n_cores: int = 1,
        lookahead: Literal["none", "certain", "speculative"] = "certain",
        progress: Callable[[dict[str, Any]], Any] | None = None,
        interrupt_check: Callable[[], bool] | None = None,
        replay: Iterable[Sequence[Any]] | None = None,
        return_stats: Literal[True],
    ) -> tuple[list[FiniteFieldPolynomial | ReconstructionError], dict[str, int | list[int] | list[str] | list[dict[str, int | list[int] | list[str]]]]]:
        """
        Reconstruct several polynomials over the finite field of `prime` from their
        values, given by one black box that evaluates them all.

        `black_box(prime, point)` returns a list with the value of each polynomial
        modulo `prime` at `point`, each an int or None as for `reconstruct`, or None
        where no polynomial has a value. It is only called with the `prime` of this
        call, and each distinct point is requested at most once. The first list sets
        the number of polynomials, and every later list must have the same length. A
        black box that cannot evaluate the polynomials modulo `prime` at all raises
        `UnusablePrime`, which over a finite field raises ReconstructionError, since
        there is no other prime.

        The black box is evaluated once at each point shared by several functions.
        Changing the set or order of functions can change the points used and the
        cost per function. If a function fails, its entry in the result is a
        ReconstructionError and the other functions continue.
        A function that is not a polynomial fails this way.

        The black box must be deterministic: a point must always give the same value.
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

        With the same settings and black box, the black box is called at the same
        points and gives the same results, for a given Symbolica version. Each result
        is probabilistic, as for `reconstruct`.

        With `batch=True`, the black box is called as `black_box(prime, points)` with
        a list of points modulo one prime. It returns a list with an entry per point,
        in order: the list of values at that point, in the same form as above. A list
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
                ...  # the list of values at one point, as without batch=True

            if __name__ == "__main__":
                with ProcessPoolExecutor(8) as pool:
                    def black_box(prime, points, required=None):
                        if required is not None:
                            points = points[:max(required, 8)]
                        chunk = max(1, len(points) // 32)
                        return list(pool.map(f, [prime] * len(points), points, chunksize=chunk))

                    g = FiniteFieldPolynomial.reconstruct_multiple(black_box, [x, y], p, batch=True, n_cores=8)

        Worker processes that run only Python code or other programs need no
        license. Workers that call Symbolica themselves need one, since without a
        license Symbolica runs on one thread per user, across all processes. With the
        start methods "spawn" and "forkserver" (the default on every platform since
        Python 3.14), the workers import the main module again: keep its code that
        uses Symbolica under `if __name__ == "__main__":`.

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
        True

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
        batch: bool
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
                        log.write(json.dumps(entry) + "\\n")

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
        return_stats: bool
            Also return the statistics of the call and of each polynomial (default:
            False).

        Returns
        -------
        list[FiniteFieldPolynomial | ReconstructionError] | tuple[list[FiniteFieldPolynomial | ReconstructionError], dict[str, int | list[int] | list[str] | list[dict[str, int | list[int] | list[str]]]]]
            A list with an entry per function, in the order of the lists of the
            black box: the function, as `reconstruct` returns it, or the
            ReconstructionError of its failure.
            With `return_stats=True`, a tuple of the list and a dict with the work
            of the call, keyed as for `reconstruct`, in which `probes` counts the
            points at which the black box was evaluated, and with the key
            `output_stats`: a list with a dict per function, of the same form,
            with its work in this call. Its `probes` are the points that
            the function used, whichever function asked for them first.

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
        """

class FactorizedRationalPolynomial:
    """A rational polynomial with a factorized denominator, created by
    `Expression.to_factorized_rational_polynomial()`.
    """
    def __repr__(self) -> str: ...
    def __str__(self) -> str: ...
    def get_variables(self) -> list[Expression]:
        """Get the polynomial variables in their internal order."""

    def to_expression(self) -> Expression:
        """Convert to an expression, preserving the denominator factors."""

    def series(
        self,
        x: Expression,
        expansion_point: Expression | int,
        depth: int,
        depth_denom: int = 1,
        depth_is_absolute: bool = True,
    ) -> Series:
        """Like `RationalPolynomial.series`, keeping the denominator factorized."""

class RationalPolynomial:
    """A Symbolica rational polynomial."""

    def __new__(_cls, num: Polynomial, den: Polynomial) -> RationalPolynomial:
        """
        Create a new rational polynomial from a numerator and denominator polynomial.

        Parameters
        ----------
        num: Polynomial
            The numerator polynomial.
        den: Polynomial
            The denominator polynomial.

        Raises
        ------
        ZeroDivisionError
            If `den` is zero.
        """

    @classmethod
    def parse(
        _cls, input: str, vars: Sequence[str], default_namespace: str | None = None
    ) -> RationalPolynomial:
        """
        Parse a rational polynomial from a string.
        The list of all the variables must be provided.

        If this requirements is too strict, use `Expression.to_polynomial()` instead.

        Examples
        --------
        >>> e = RationalPolynomial.parse('(3/4*x^2+y+y*4)/(1+x)', ['x', 'y'])

        Parameters
        ----------
        input: str
            The input value.
        vars: Sequence[str]
            The variables treated as polynomial variables, in the given order.
        default_namespace: str | None
            The namespace assumed for unqualified symbols during parsing.

        Raises
        ------
        ValueError
            If the input is not a valid Symbolica rational polynomial.
        ZeroDivisionError
            If the input divides by zero.
        """

    def __copy__(self) -> RationalPolynomial:
        """
        Copy the rational polynomial.
        """

    def __deepcopy__(self, memo: Any) -> RationalPolynomial:
        """
        Deep copy this object.
        """

    def __str__(self) -> str:
        """
        Print the rational polynomial in a human-readable format.
        """

    def format_plain(self) -> str:
        """
        Convert the rational polynomial into a plain string, useful for importing and exporting.
        """

    def _repr_html_(self) -> str:
        """
        Convert the rational polynomial into an HTML representation.
        """

    def formatted(
        self,
        max_terms: int | None = None,
        mode: PrintMode = PrintMode.Symbolica,
        max_line_length: int | None = 80,
        indentation: int = 4,
        fill_indented_lines: bool = True,
        terms_on_new_line: bool = False,
        color_top_level_sum: bool = True,
        color_builtin_symbols: bool = True,
        bracket_level_colors: Sequence[int] | None = None,
        print_ring: bool = True,
        symmetric_representation_for_finite_field: bool = False,
        explicit_rational_polynomial: bool = False,
        number_thousands_separator: str | None = None,
        multiplication_operator: str | None = None,
        double_star_for_exponentiation: bool = False,
        function_brackets: tuple[str, str] = ("(", ")"),
        num_exp_as_superscript: bool = True,
        precision: int | None = None,
        show_namespaces: bool = False,
        hide_namespace: str | None = None,
        include_attributes: bool = False,
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None = None,
        *,
        mathml: bool = True,
        page_size: int | None = None,
        font_size: float | None = None,
    ) -> FormattedOutput:
        """
        Convert the rational polynomial into a rich display object, with tunable settings.
        Native MathML is used by default; mathml=False restores highlighted text.
        page_size (1–500) sets the initial preview and popup page size; None
        shows 25 terms. font_size sets the MathML font size in CSS pixels
        (1–1000); None uses set_mathml_font_size, or 21 pixels. Use
        .mathml_viewer() on the result for a pager without notebook packages.
        str(...) continues to return plain text.

        Parameters
        ----------
        max_terms: int | None
            The maximum number of terms to print before truncating the output.
        mode: PrintMode
            The mode that controls how the input is interpreted or formatted.
        max_line_length: int | None
            The preferred maximum line length before wrapping.
        indentation: int
            The number of spaces used for wrapped lines.
        fill_indented_lines: bool
            Whether wrapped lines should be padded to the configured indentation.
        terms_on_new_line: bool
            Whether wrapped output should place terms on separate lines.
        color_top_level_sum: bool
            Whether top-level sums should be colorized.
        color_builtin_symbols: bool
            Whether built-in symbols should be colorized.
        bracket_level_colors: Sequence[int] | None
            The colors assigned to successive nested bracket levels.
        print_ring: bool
            Whether the coefficient ring should be included in the printed output.
        symmetric_representation_for_finite_field: bool
            Whether finite-field elements should be printed using symmetric representatives.
        explicit_rational_polynomial: bool
            Whether rational polynomials should be printed explicitly as numerator and denominator.
        number_thousands_separator: str | None
            The separator inserted between groups of digits in printed integers.
        multiplication_operator: str | None
            Defaults to '·' in text and implicit multiplication in MathML. LaTeX and Typst always use implicit multiplication.
        double_star_for_exponentiation: bool
            Whether exponentiation should be printed as `**` instead of `^`.
        function_brackets: tuple[str, str]
            The opening and closing brackets used when printing function arguments.
        num_exp_as_superscript: bool
            Whether small integer exponents should be printed as superscripts.
        precision: int | None
            The decimal precision used when printing numeric coefficients.
        show_namespaces: bool
            Whether namespaces should be included in the formatted output.
        hide_namespace: str | None
            A namespace prefix to omit from printed symbol names.
        include_attributes: bool
            Whether symbol attributes should be included in the printed output.
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None
            Custom print data passed through to custom print callbacks.
        """

    def _repr_mimebundle_(self, include: list[str] | None = None, exclude: list[str] | None = None) -> Any:
        """Prefer the shared MathML pager in notebooks."""
    def _display_(self) -> Any:
        """Display native MathML with paging in marimo."""
    def _repr_latex_(self) -> str:
        """
        Convert the rational polynomial into a LaTeX representation.
        """

    def _repr_pretty_(self, pretty, cycle: bool):
        """
        Convert the rational polynomial into a pretty string representation.
        """

    def to_latex(self) -> str:
        """
        Convert the rational polynomial into a LaTeX string.
        """

    def get_variables(self) -> Sequence[Expression]:
        """
        Get the list of variables in the internal ordering of the polynomial.
        """

    def numerator(self) -> Polynomial:
        """
        Get the numerator.
        """

    def denominator(self) -> Polynomial:
        """
        Get the denominator.
        """

    def __eq__(self, rhs: object) -> bool:
        """
        Check if two rational polynomials are equal.

        Parameters
        ----------
        rhs: Polynomial | int
            The right-hand-side operand.
        """

    def __ne__(self, rhs: object) -> bool:
        """
        Check if two rational polynomials are not equal.

        Parameters
        ----------
        rhs: Polynomial | int
            The right-hand-side operand.
        """

    def __add__(self, rhs: RationalPolynomial) -> RationalPolynomial:
        """
        Add two rational polynomials `self` and `rhs`, returning the result.

        Parameters
        ----------
        rhs: RationalPolynomial
            The right-hand-side operand.
        """

    def __sub__(self, rhs: RationalPolynomial) -> RationalPolynomial:
        """
        Subtract rational polynomials `rhs` from `self`, returning the result.

        Parameters
        ----------
        rhs: RationalPolynomial
            The right-hand-side operand.
        """

    def __mul__(self, rhs: RationalPolynomial) -> RationalPolynomial:
        """
        Multiply two rational polynomials `self` and `rhs`, returning the result.

        Parameters
        ----------
        rhs: RationalPolynomial
            The right-hand-side operand.
        """

    def __truediv__(self, rhs: RationalPolynomial) -> RationalPolynomial:
        """
        Divide the rational polynomial `self` by `rhs` if possible, returning the result.

        Parameters
        ----------
        rhs: RationalPolynomial
            The right-hand-side operand.

        Raises
        ------
        ZeroDivisionError
            If `rhs` is zero.
        """

    def __neg__(self) -> RationalPolynomial:
        """
        Negate the rational polynomial.
        """

    def gcd(self, rhs: RationalPolynomial) -> RationalPolynomial:
        """
        Compute the greatest common divisor (GCD) of two rational polynomials.

        Parameters
        ----------
        rhs: RationalPolynomial
            The right-hand-side operand.
        """

    def to_finite_field(self, prime: int) -> FiniteFieldRationalPolynomial:
        """
        Convert the coefficients of the rational polynomial to a finite field with prime `prime`.

        Parameters
        ----------
        prime: int
            The prime modulus of the target finite field.

        Raises
        ------
        ValueError
            If `prime` is not an odd prime.
        ZeroDivisionError
            If the denominator vanishes modulo `prime`.
        """

    def to_expression(self) -> Expression:
        """
        Convert the polynomial to an expression.

        Examples
        --------

        >>> from symbolica import *
        >>> e = E('(x*y+2*x+x^2)/(x^7+y+1)')
        >>> p = e.to_polynomial()
        >>> print((e - p.to_expression()).expand())
        """

    def derivative(self, x: Expression) -> RationalPolynomial:
        """
        Take a derivative in `x`.

        Examples
        --------

        >>> from symbolica import *
        >>> x = S('x')
        >>> p = E('1/((x+y)*(x^2+x*y+1)(x+1))').to_rational_polynomial()
        >>> print(p.derivative(x))

        Parameters
        ----------
        x: Expression
            The variable with respect to which to differentiate.
        """

    def series(
        self,
        x: Expression,
        expansion_point: Expression | int,
        depth: int,
        depth_denom: int = 1,
        depth_is_absolute: bool = True,
    ) -> Series:
        """Expand in `x` about an exact rational number or rational function
        independent of `x`, treating other variables as parameters.
        The depth `depth / depth_denom` includes the specified power for an
        absolute depth, or counts from the lowest power for a relative depth."""

    def apart(self, x: Expression | None = None) -> list[RationalPolynomial]:
        """
        Compute the partial fraction decomposition in `x`.

        If `None` is passed, the expression will be decomposed in all variables
        which involves a potentially expensive Groebner basis computation.

        Examples
        --------

        >>> from symbolica import *
        >>> x = S('x')
        >>> p = E('1/((x+y)*(x^2+x*y+1)(x+1))').to_rational_polynomial()
        >>> for pp in p.apart(x):
        >>>     print(pp)

        Parameters
        ----------
        x: Expression | None
            The variable with respect to which to perform the partial-fraction decomposition.
        """

    @classmethod
    def interpolate(
        _cls,
        x: Expression,
        sample_points: Sequence[Expression | int],
        values: Sequence[Expression | int | Polynomial | RationalPolynomial],
    ) -> RationalPolynomial:
        """
        Interpolate a rational function of `x` from exact samples using Thiele's
        continued fraction. The sample points must be distinct rational numbers.
        Values may depend on parameters other than `x`.

        The result agrees with every sample. The interpolant can depend on the
        order of the samples. If a singularity prevents interpolation, try more
        points or a different order.

        Examples
        --------
        >>> x = S("x")
        >>> f = RationalPolynomial.interpolate(x, [0, 1, 2], [1, N(3)/2, N(5)/3])
        >>> assert f == ((2*x + 1)/(x + 1)).to_rational_polynomial()

        Raises
        ------
        ValueError
            If the samples are empty, mismatched, invalid or singular.
        """

    @overload
    @classmethod
    def reconstruct(
        _cls,
        black_box: Callable[[int, list[int]], int | None] | Callable[[int, list[list[int]]], Sequence[int | None]] | Callable[[int, list[list[int]], int], Sequence[int | None]],
        variables: Sequence[Expression],
        *,
        method: Literal["automatic", "cuyt_lee", "cuyt_lee_pruned", "balanced_zippel", "balanced_zippel_separated", "hu_monagan", "polynomial_bma"] = "automatic",
        seed: int | None = None,
        verification_points: int = 3,
        initial_degree_bound: int | None = None,
        max_degree: int | None = None,
        bma_degree_bounds: Sequence[int] | None = None,
        max_probes: int | None = None,
        max_attempts: int | None = None,
        verification_primes: int = 1,
        max_bad_primes: int = 0,
        max_primes: int | None = None,
        max_time: float | None = None,
        degree_race: bool = True,
        degree_race_limit: int | None = None,
        denominator_hints: Sequence[Expression | Polynomial | tuple[Expression | Polynomial, int]] | None = None,
        batch: bool = False,
        n_cores: int = 1,
        lookahead: Literal["none", "certain", "speculative"] = "certain",
        progress: Callable[[dict[str, Any]], Any] | None = None,
        interrupt_check: Callable[[], bool] | None = None,
        replay: Iterable[Sequence[Any]] | None = None,
        return_stats: Literal[False] = False,
    ) -> RationalPolynomial:
        """
        Reconstruct a rational function with rational coefficients from its values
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

        The black box must be deterministic: a point must always give the same value.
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

        With the same settings and black box, the black box is called at the same
        points and gives the same result, for a given Symbolica version. The result is
        probabilistic: a candidate is accepted only after it agrees with the black box
        at `verification_points` fresh random points for each of `verification_primes`
        distinct primes outside the set used to build the candidate.

        With `batch=True`, the black box is called as `black_box(prime, points)` with
        a list of points modulo one prime. It returns a list with an entry per point,
        in order: the value at that point, in the same form as above. A list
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
                ...  # the value at one point, as without batch=True

            if __name__ == "__main__":
                with ProcessPoolExecutor(8) as pool:
                    def black_box(prime, points, required=None):
                        if required is not None:
                            points = points[:max(required, 8)]
                        chunk = max(1, len(points) // 32)
                        return list(pool.map(f, [prime] * len(points), points, chunksize=chunk))

                    g = RationalPolynomial.reconstruct(black_box, [x, y], batch=True)

        Worker processes that run only Python code or other programs need no
        license. Workers that call Symbolica themselves need one, since without a
        license Symbolica runs on one thread per user, across all processes. With the
        start methods "spawn" and "forkserver" (the default on every platform since
        Python 3.14), the workers import the main module again: keep its code that
        uses Symbolica under `if __name__ == "__main__":`.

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
        True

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
        batch: bool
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
                        log.write(json.dumps(entry) + "\\n")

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
        return_stats: bool
            Also return the statistics of the call (default: False).

        Returns
        -------
        RationalPolynomial | tuple[RationalPolynomial, dict[str, int | list[int] | list[str]]]
            The function in lowest terms, with integer coefficients and a
            denominator with a positive leading coefficient.
            With `return_stats=True`, a tuple of the result and a dict with the
            work of the call, keyed by the fields of the Rust `ReconstructionStats`:
            `probes` (the points at which the black box was evaluated, including
            those that gave None), `poles`, `attempts`, `primes`, `used_primes` (the
            primes at which the black box was called, in order), `unusable_primes`
            (those at which it raised UnusablePrime), `batches` (the calls of a batch
            black box), `unused_probes` (points of batches that no attempt used),
            `replayed_probes` and `unused_replay_samples` (see `replay`),
            `selected_methods` (a list of method names) and more counters.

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
        """

    @overload
    @classmethod
    def reconstruct(
        _cls,
        black_box: Callable[[int, list[int]], int | None] | Callable[[int, list[list[int]]], Sequence[int | None]] | Callable[[int, list[list[int]], int], Sequence[int | None]],
        variables: Sequence[Expression],
        *,
        method: Literal["automatic", "cuyt_lee", "cuyt_lee_pruned", "balanced_zippel", "balanced_zippel_separated", "hu_monagan", "polynomial_bma"] = "automatic",
        seed: int | None = None,
        verification_points: int = 3,
        initial_degree_bound: int | None = None,
        max_degree: int | None = None,
        bma_degree_bounds: Sequence[int] | None = None,
        max_probes: int | None = None,
        max_attempts: int | None = None,
        verification_primes: int = 1,
        max_bad_primes: int = 0,
        max_primes: int | None = None,
        max_time: float | None = None,
        degree_race: bool = True,
        degree_race_limit: int | None = None,
        denominator_hints: Sequence[Expression | Polynomial | tuple[Expression | Polynomial, int]] | None = None,
        batch: bool = False,
        n_cores: int = 1,
        lookahead: Literal["none", "certain", "speculative"] = "certain",
        progress: Callable[[dict[str, Any]], Any] | None = None,
        interrupt_check: Callable[[], bool] | None = None,
        replay: Iterable[Sequence[Any]] | None = None,
        return_stats: Literal[True],
    ) -> tuple[RationalPolynomial, dict[str, int | list[int] | list[str]]]:
        """
        Reconstruct a rational function with rational coefficients from its values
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

        The black box must be deterministic: a point must always give the same value.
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

        With the same settings and black box, the black box is called at the same
        points and gives the same result, for a given Symbolica version. The result is
        probabilistic: a candidate is accepted only after it agrees with the black box
        at `verification_points` fresh random points for each of `verification_primes`
        distinct primes outside the set used to build the candidate.

        With `batch=True`, the black box is called as `black_box(prime, points)` with
        a list of points modulo one prime. It returns a list with an entry per point,
        in order: the value at that point, in the same form as above. A list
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
                ...  # the value at one point, as without batch=True

            if __name__ == "__main__":
                with ProcessPoolExecutor(8) as pool:
                    def black_box(prime, points, required=None):
                        if required is not None:
                            points = points[:max(required, 8)]
                        chunk = max(1, len(points) // 32)
                        return list(pool.map(f, [prime] * len(points), points, chunksize=chunk))

                    g = RationalPolynomial.reconstruct(black_box, [x, y], batch=True)

        Worker processes that run only Python code or other programs need no
        license. Workers that call Symbolica themselves need one, since without a
        license Symbolica runs on one thread per user, across all processes. With the
        start methods "spawn" and "forkserver" (the default on every platform since
        Python 3.14), the workers import the main module again: keep its code that
        uses Symbolica under `if __name__ == "__main__":`.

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
        True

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
        batch: bool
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
                        log.write(json.dumps(entry) + "\\n")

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
        return_stats: bool
            Also return the statistics of the call (default: False).

        Returns
        -------
        RationalPolynomial | tuple[RationalPolynomial, dict[str, int | list[int] | list[str]]]
            The function in lowest terms, with integer coefficients and a
            denominator with a positive leading coefficient.
            With `return_stats=True`, a tuple of the result and a dict with the
            work of the call, keyed by the fields of the Rust `ReconstructionStats`:
            `probes` (the points at which the black box was evaluated, including
            those that gave None), `poles`, `attempts`, `primes`, `used_primes` (the
            primes at which the black box was called, in order), `unusable_primes`
            (those at which it raised UnusablePrime), `batches` (the calls of a batch
            black box), `unused_probes` (points of batches that no attempt used),
            `replayed_probes` and `unused_replay_samples` (see `replay`),
            `selected_methods` (a list of method names) and more counters.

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
        """

    @overload
    @classmethod
    def reconstruct_multiple(
        _cls,
        black_box: Callable[[int, list[int]], Sequence[int | None] | None] | Callable[[int, list[list[int]]], Sequence[Sequence[int | None] | None]] | Callable[[int, list[list[int]], int], Sequence[Sequence[int | None] | None]],
        variables: Sequence[Expression],
        *,
        method: Literal["automatic", "cuyt_lee", "cuyt_lee_pruned", "balanced_zippel", "balanced_zippel_separated", "hu_monagan", "polynomial_bma"] = "automatic",
        seed: int | None = None,
        verification_points: int = 3,
        initial_degree_bound: int | None = None,
        max_degree: int | None = None,
        bma_degree_bounds: Sequence[int] | None = None,
        max_probes: int | None = None,
        max_attempts: int | None = None,
        verification_primes: int = 1,
        max_bad_primes: int = 0,
        max_primes: int | None = None,
        max_time: float | None = None,
        degree_race: bool = True,
        degree_race_limit: int | None = None,
        denominator_hints: Sequence[Expression | Polynomial | tuple[Expression | Polynomial, int]] | None = None,
        output_denominator_hints: dict[int, Sequence[Expression | Polynomial | tuple[Expression | Polynomial, int]]] | None = None,
        shared_denominator_groups: Sequence[Sequence[int]] | None = None,
        verify_on_image_primes: bool = True,
        batch: bool = False,
        n_cores: int = 1,
        lookahead: Literal["none", "certain", "speculative"] = "certain",
        progress: Callable[[dict[str, Any]], Any] | None = None,
        interrupt_check: Callable[[], bool] | None = None,
        replay: Iterable[Sequence[Any]] | None = None,
        return_stats: Literal[False] = False,
    ) -> list[RationalPolynomial | ReconstructionError]:
        """
        Reconstruct several rational functions with rational coefficients from their
        values modulo primes, given by one black box that evaluates them all.

        `black_box(prime, point)` returns a list with the value of each function
        modulo `prime` at `point`, each an int or None as for `reconstruct`, or None
        where no function has a value. The first list sets the number of functions,
        and every later list must have the same length. Where the black box cannot
        evaluate the functions modulo `prime` at all, it raises `UnusablePrime`, and
        the reconstruction moves on to another prime.

        The black box is evaluated once at each point shared by several functions.
        Changing the set or order of functions can change the points used and the
        cost per function. If a function fails, its entry in the result is a
        ReconstructionError and the other functions continue.
        Over the rationals, the functions also share the primes: the black box is
        called for one prime at a time, and never again for a prime once the next one
        has started.

        The black box must be deterministic: a point must always give the same value.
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

        With the same settings and black box, the black box is called at the same
        points and gives the same results, for a given Symbolica version. Each result
        is probabilistic, as for `reconstruct`.

        With `batch=True`, the black box is called as `black_box(prime, points)` with
        a list of points modulo one prime. It returns a list with an entry per point,
        in order: the list of values at that point, in the same form as above. A list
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
                ...  # the list of values at one point, as without batch=True

            if __name__ == "__main__":
                with ProcessPoolExecutor(8) as pool:
                    def black_box(prime, points, required=None):
                        if required is not None:
                            points = points[:max(required, 8)]
                        chunk = max(1, len(points) // 32)
                        return list(pool.map(f, [prime] * len(points), points, chunksize=chunk))

                    g = RationalPolynomial.reconstruct_multiple(black_box, [x, y], batch=True, n_cores=8)

        Worker processes that run only Python code or other programs need no
        license. Workers that call Symbolica themselves need one, since without a
        license Symbolica runs on one thread per user, across all processes. With the
        start methods "spawn" and "forkserver" (the default on every platform since
        Python 3.14), the workers import the main module again: keep its code that
        uses Symbolica under `if __name__ == "__main__":`.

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
        True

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
        batch: bool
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
                        log.write(json.dumps(entry) + "\\n")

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
        return_stats: bool
            Also return the statistics of the call and of each function (default:
            False).

        Returns
        -------
        list[RationalPolynomial | ReconstructionError] | tuple[list[RationalPolynomial | ReconstructionError], dict[str, int | list[int] | list[str] | list[dict[str, int | list[int] | list[str]]]]]
            A list with an entry per function, in the order of the lists of the
            black box: the function, as `reconstruct` returns it, or the
            ReconstructionError of its failure.
            With `return_stats=True`, a tuple of the list and a dict with the work
            of the call, keyed as for `reconstruct`, in which `probes` counts the
            points at which the black box was evaluated, and with the key
            `output_stats`: a list with a dict per function, of the same form,
            with its work in this call. Its `probes` are the points that
            the function used, whichever function asked for them first.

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
        """

    @overload
    @classmethod
    def reconstruct_multiple(
        _cls,
        black_box: Callable[[int, list[int]], Sequence[int | None] | None] | Callable[[int, list[list[int]]], Sequence[Sequence[int | None] | None]] | Callable[[int, list[list[int]], int], Sequence[Sequence[int | None] | None]],
        variables: Sequence[Expression],
        *,
        method: Literal["automatic", "cuyt_lee", "cuyt_lee_pruned", "balanced_zippel", "balanced_zippel_separated", "hu_monagan", "polynomial_bma"] = "automatic",
        seed: int | None = None,
        verification_points: int = 3,
        initial_degree_bound: int | None = None,
        max_degree: int | None = None,
        bma_degree_bounds: Sequence[int] | None = None,
        max_probes: int | None = None,
        max_attempts: int | None = None,
        verification_primes: int = 1,
        max_bad_primes: int = 0,
        max_primes: int | None = None,
        max_time: float | None = None,
        degree_race: bool = True,
        degree_race_limit: int | None = None,
        denominator_hints: Sequence[Expression | Polynomial | tuple[Expression | Polynomial, int]] | None = None,
        output_denominator_hints: dict[int, Sequence[Expression | Polynomial | tuple[Expression | Polynomial, int]]] | None = None,
        shared_denominator_groups: Sequence[Sequence[int]] | None = None,
        verify_on_image_primes: bool = True,
        batch: bool = False,
        n_cores: int = 1,
        lookahead: Literal["none", "certain", "speculative"] = "certain",
        progress: Callable[[dict[str, Any]], Any] | None = None,
        interrupt_check: Callable[[], bool] | None = None,
        replay: Iterable[Sequence[Any]] | None = None,
        return_stats: Literal[True],
    ) -> tuple[list[RationalPolynomial | ReconstructionError], dict[str, int | list[int] | list[str] | list[dict[str, int | list[int] | list[str]]]]]:
        """
        Reconstruct several rational functions with rational coefficients from their
        values modulo primes, given by one black box that evaluates them all.

        `black_box(prime, point)` returns a list with the value of each function
        modulo `prime` at `point`, each an int or None as for `reconstruct`, or None
        where no function has a value. The first list sets the number of functions,
        and every later list must have the same length. Where the black box cannot
        evaluate the functions modulo `prime` at all, it raises `UnusablePrime`, and
        the reconstruction moves on to another prime.

        The black box is evaluated once at each point shared by several functions.
        Changing the set or order of functions can change the points used and the
        cost per function. If a function fails, its entry in the result is a
        ReconstructionError and the other functions continue.
        Over the rationals, the functions also share the primes: the black box is
        called for one prime at a time, and never again for a prime once the next one
        has started.

        The black box must be deterministic: a point must always give the same value.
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

        With the same settings and black box, the black box is called at the same
        points and gives the same results, for a given Symbolica version. Each result
        is probabilistic, as for `reconstruct`.

        With `batch=True`, the black box is called as `black_box(prime, points)` with
        a list of points modulo one prime. It returns a list with an entry per point,
        in order: the list of values at that point, in the same form as above. A list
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
                ...  # the list of values at one point, as without batch=True

            if __name__ == "__main__":
                with ProcessPoolExecutor(8) as pool:
                    def black_box(prime, points, required=None):
                        if required is not None:
                            points = points[:max(required, 8)]
                        chunk = max(1, len(points) // 32)
                        return list(pool.map(f, [prime] * len(points), points, chunksize=chunk))

                    g = RationalPolynomial.reconstruct_multiple(black_box, [x, y], batch=True, n_cores=8)

        Worker processes that run only Python code or other programs need no
        license. Workers that call Symbolica themselves need one, since without a
        license Symbolica runs on one thread per user, across all processes. With the
        start methods "spawn" and "forkserver" (the default on every platform since
        Python 3.14), the workers import the main module again: keep its code that
        uses Symbolica under `if __name__ == "__main__":`.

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
        True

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
        batch: bool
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
                        log.write(json.dumps(entry) + "\\n")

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
        return_stats: bool
            Also return the statistics of the call and of each function (default:
            False).

        Returns
        -------
        list[RationalPolynomial | ReconstructionError] | tuple[list[RationalPolynomial | ReconstructionError], dict[str, int | list[int] | list[str] | list[dict[str, int | list[int] | list[str]]]]]
            A list with an entry per function, in the order of the lists of the
            black box: the function, as `reconstruct` returns it, or the
            ReconstructionError of its failure.
            With `return_stats=True`, a tuple of the list and a dict with the work
            of the call, keyed as for `reconstruct`, in which `probes` counts the
            points at which the black box was evaluated, and with the key
            `output_stats`: a list with a dict per function, of the same form,
            with its work in this call. Its `probes` are the points that
            the function used, whichever function asked for them first.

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
        """

class FiniteFieldRationalPolynomial:
    """A Symbolica rational polynomial."""

    def __new__(
        _cls, num: FiniteFieldPolynomial, den: FiniteFieldPolynomial
    ) -> FiniteFieldRationalPolynomial:
        """
        Create a new rational polynomial from a numerator and denominator polynomial.

        Parameters
        ----------
        num: FiniteFieldPolynomial
            The numerator polynomial.
        den: FiniteFieldPolynomial
            The denominator polynomial.

        Raises
        ------
        ValueError
            If `num` and `den` have different moduli.
        ZeroDivisionError
            If `den` is zero.
        """

    @classmethod
    def parse(
        _cls,
        input: str,
        vars: Sequence[str],
        prime: int,
        default_namespace: str | None = None,
    ) -> FiniteFieldRationalPolynomial:
        """
        Parse a rational polynomial from a string.
        The list of all the variables must be provided.

        If this requirements is too strict, use `Expression.to_polynomial()` instead.

        Examples
        --------
        >>> e = FiniteFieldRationalPolynomial.parse('3*x^2+y+y*4', ['x', 'y'], 17)

        Parameters
        ----------
        input: str
            The input value.
        vars: Sequence[str]
            The variables treated as polynomial variables, in the given order.
        prime: int
            The prime modulus of the finite field.
        default_namespace: str | None
            The namespace assumed for unqualified symbols during parsing.

        Raises
        ------
        ValueError
            If the input is not a valid Symbolica rational polynomial, or if `prime`
            is not an odd prime.
        ZeroDivisionError
            If a denominator in the input vanishes modulo `prime`.
        """

    def __eq__(self, rhs: object) -> bool:
        """
        Check if two polynomials are equal.

        Parameters
        ----------
        rhs: Polynomial | int
            The right-hand-side operand.
        """

    def __ne__(self, rhs: object) -> bool:
        """
        Check if two polynomials are not equal.

        Parameters
        ----------
        rhs: Polynomial | int
            The right-hand-side operand.
        """

    def __copy__(self) -> FiniteFieldRationalPolynomial:
        """
        Copy the rational polynomial.
        """

    def __deepcopy__(self, memo: Any) -> FiniteFieldRationalPolynomial:
        """
        Deep copy this object.
        """

    def __str__(self) -> str:
        """
        Print the rational polynomial in a human-readable format.
        """

    def format_plain(self) -> str:
        """
        Convert the rational polynomial into a plain string, useful for importing and exporting.
        """

    def _repr_html_(self) -> str:
        """
        Convert the rational polynomial into an HTML representation.
        """

    def formatted(
        self,
        max_terms: int | None = None,
        mode: PrintMode = PrintMode.Symbolica,
        max_line_length: int | None = 80,
        indentation: int = 4,
        fill_indented_lines: bool = True,
        terms_on_new_line: bool = False,
        color_top_level_sum: bool = True,
        color_builtin_symbols: bool = True,
        bracket_level_colors: Sequence[int] | None = None,
        print_ring: bool = True,
        symmetric_representation_for_finite_field: bool = False,
        explicit_rational_polynomial: bool = False,
        number_thousands_separator: str | None = None,
        multiplication_operator: str | None = None,
        double_star_for_exponentiation: bool = False,
        function_brackets: tuple[str, str] = ("(", ")"),
        num_exp_as_superscript: bool = True,
        precision: int | None = None,
        show_namespaces: bool = False,
        hide_namespace: str | None = None,
        include_attributes: bool = False,
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None = None,
        *,
        mathml: bool = True,
        page_size: int | None = None,
        font_size: float | None = None,
    ) -> FormattedOutput:
        """
        Convert the rational polynomial into a rich display object, with tunable settings.
        Native MathML is used by default; mathml=False restores highlighted text.
        page_size (1–500) sets the initial preview and popup page size; None
        shows 25 terms. font_size sets the MathML font size in CSS pixels
        (1–1000); None uses set_mathml_font_size, or 21 pixels. Use
        .mathml_viewer() on the result for a pager without notebook packages.
        str(...) continues to return plain text.

        Parameters
        ----------
        max_terms: int | None
            The maximum number of terms to print before truncating the output.
        mode: PrintMode
            The mode that controls how the input is interpreted or formatted.
        max_line_length: int | None
            The preferred maximum line length before wrapping.
        indentation: int
            The number of spaces used for wrapped lines.
        fill_indented_lines: bool
            Whether wrapped lines should be padded to the configured indentation.
        terms_on_new_line: bool
            Whether wrapped output should place terms on separate lines.
        color_top_level_sum: bool
            Whether top-level sums should be colorized.
        color_builtin_symbols: bool
            Whether built-in symbols should be colorized.
        bracket_level_colors: Sequence[int] | None
            The colors assigned to successive nested bracket levels.
        print_ring: bool
            Whether the coefficient ring should be included in the printed output.
        symmetric_representation_for_finite_field: bool
            Whether finite-field elements should be printed using symmetric representatives.
        explicit_rational_polynomial: bool
            Whether rational polynomials should be printed explicitly as numerator and denominator.
        number_thousands_separator: str | None
            The separator inserted between groups of digits in printed integers.
        multiplication_operator: str | None
            Defaults to '·' in text and implicit multiplication in MathML. LaTeX and Typst always use implicit multiplication.
        double_star_for_exponentiation: bool
            Whether exponentiation should be printed as `**` instead of `^`.
        function_brackets: tuple[str, str]
            The opening and closing brackets used when printing function arguments.
        num_exp_as_superscript: bool
            Whether small integer exponents should be printed as superscripts.
        precision: int | None
            The decimal precision used when printing numeric coefficients.
        show_namespaces: bool
            Whether namespaces should be included in the formatted output.
        hide_namespace: str | None
            A namespace prefix to omit from printed symbol names.
        include_attributes: bool
            Whether symbol attributes should be included in the printed output.
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None
            Custom print data passed through to custom print callbacks.
        """

    def _repr_mimebundle_(self, include: list[str] | None = None, exclude: list[str] | None = None) -> Any:
        """Prefer the shared MathML pager in notebooks."""
    def _display_(self) -> Any:
        """Display native MathML with paging in marimo."""
    def _repr_latex_(self) -> str:
        """
        Convert the rational polynomial into a LaTeX representation.
        """

    def _repr_pretty_(self, pretty, cycle: bool):
        """
        Convert the rational polynomial into a pretty string representation.
        """

    def to_latex(self) -> str:
        """
        Convert the rational polynomial into a LaTeX string.
        """

    def get_variables(self) -> Sequence[Expression]:
        """
        Get the list of variables in the internal ordering of the polynomial.
        """

    def numerator(self) -> FiniteFieldPolynomial:
        """
        Get the numerator.
        """

    def denominator(self) -> FiniteFieldPolynomial:
        """
        Get the denominator.
        """

    def __add__(
        self, rhs: FiniteFieldRationalPolynomial
    ) -> FiniteFieldRationalPolynomial:
        """
        Add two rational polynomials `self` and `rhs`, returning the result.

        Parameters
        ----------
        rhs: FiniteFieldRationalPolynomial
            The right-hand-side operand.
        """

    def __sub__(
        self, rhs: FiniteFieldRationalPolynomial
    ) -> FiniteFieldRationalPolynomial:
        """
        Subtract rational polynomials `rhs` from `self`, returning the result.

        Parameters
        ----------
        rhs: FiniteFieldRationalPolynomial
            The right-hand-side operand.
        """

    def __mul__(
        self, rhs: FiniteFieldRationalPolynomial
    ) -> FiniteFieldRationalPolynomial:
        """
        Multiply two rational polynomials `self` and `rhs`, returning the result.

        Parameters
        ----------
        rhs: FiniteFieldRationalPolynomial
            The right-hand-side operand.
        """

    def __truediv__(
        self, rhs: FiniteFieldRationalPolynomial
    ) -> FiniteFieldRationalPolynomial:
        """
        Divide the rational polynomial `self` by `rhs` if possible, returning the result.

        Parameters
        ----------
        rhs: FiniteFieldRationalPolynomial
            The right-hand-side operand.

        Raises
        ------
        ZeroDivisionError
            If `rhs` is zero.
        """

    def __neg__(self) -> FiniteFieldRationalPolynomial:
        """
        Negate the rational polynomial.
        """

    def gcd(self, rhs: FiniteFieldRationalPolynomial) -> FiniteFieldRationalPolynomial:
        """
        Compute the greatest common divisor (GCD) of two rational polynomials.

        Parameters
        ----------
        rhs: FiniteFieldRationalPolynomial
            The right-hand-side operand.
        """

    def get_modulus(self) -> int:
        """
        Get the modulus of the finite field.
        """

    def evaluate(self, values: Sequence[int]) -> int:
        """
        Evaluate the rational polynomial at point `values`.

        Examples
        --------

        >>> from symbolica import *
        >>> f = E('(x*y+2*x+x^2)/(x-y)').to_rational_polynomial().to_finite_field(5)
        >>> f.evaluate([2, 4])

        Yields `2`.

        Parameters
        ----------
        values: Sequence[int]
            The input value.

        Raises
        ------
        ZeroDivisionError
            If the denominator vanishes at `values`.
        """

    def to_expression(self) -> Expression:
        """
        Convert the rational polynomial to an expression.

        The coefficients are written in the symmetric representation.
        """

    def derivative(self, x: Expression) -> FiniteFieldRationalPolynomial:
        """
        Take a derivative in `x`.

        Examples
        --------

        >>> from symbolica import *
        >>> x = S('x')
        >>> p = E('1/((x+y)*(x^2+x*y+1)(x+1))').to_rational_polynomial()
        >>> print(p.derivative(x))

        Parameters
        ----------
        x: Expression
            The variable with respect to which to differentiate.
        """

    def apart(self, x: Expression | None = None) -> list[FiniteFieldRationalPolynomial]:
        """
        Compute the partial fraction decomposition in `x`.

        If `None` is passed, the expression will be decomposed in all variables
        which involves a potentially expensive Groebner basis computation.

        Examples
        --------

        >>> from symbolica import *
        >>> x = S('x')
        >>> p = E('1/((x+y)*(x^2+x*y+1)(x+1))').to_rational_polynomial()
        >>> for pp in p.apart(x):
        >>>     print(pp)

        Parameters
        ----------
        x: Expression | None
            The variable with respect to which to perform the partial-fraction decomposition.
        """

    @overload
    @classmethod
    def reconstruct(
        _cls,
        black_box: Callable[[int, list[int]], int | None] | Callable[[int, list[list[int]]], Sequence[int | None]] | Callable[[int, list[list[int]], int], Sequence[int | None]],
        variables: Sequence[Expression],
        prime: int,
        *,
        method: Literal["automatic", "cuyt_lee", "cuyt_lee_pruned", "balanced_zippel", "balanced_zippel_separated", "hu_monagan", "polynomial_bma"] = "automatic",
        seed: int | None = None,
        verification_points: int = 3,
        initial_degree_bound: int | None = None,
        max_degree: int | None = None,
        bma_degree_bounds: Sequence[int] | None = None,
        max_probes: int | None = None,
        max_attempts: int | None = None,
        max_time: float | None = None,
        degree_race: bool = True,
        degree_race_limit: int | None = None,
        denominator_hints: Sequence[Expression | Polynomial | tuple[Expression | Polynomial, int]] | None = None,
        batch: bool = False,
        n_cores: int = 1,
        lookahead: Literal["none", "certain", "speculative"] = "certain",
        progress: Callable[[dict[str, Any]], Any] | None = None,
        interrupt_check: Callable[[], bool] | None = None,
        replay: Iterable[Sequence[Any]] | None = None,
        return_stats: Literal[False] = False,
    ) -> FiniteFieldRationalPolynomial:
        """
        Reconstruct a rational function over the finite field of `prime` from its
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

        The black box must be deterministic: a point must always give the same value.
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

        With the same settings and black box, the black box is called at the same
        points and gives the same result, for a given Symbolica version. The result is
        probabilistic: a candidate is accepted only after it agrees with the black box
        at `verification_points` fresh random points. A wrong candidate passes one
        check with probability at most `d / (prime - 1)`, with `d` about the total
        degree of the result. Prefer a prime of 61 bits or more, or raise
        `verification_points` for a small prime.

        With `batch=True`, the black box is called as `black_box(prime, points)` with
        a list of points modulo one prime. It returns a list with an entry per point,
        in order: the value at that point, in the same form as above. A list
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
                ...  # the value at one point, as without batch=True

            if __name__ == "__main__":
                with ProcessPoolExecutor(8) as pool:
                    def black_box(prime, points, required=None):
                        if required is not None:
                            points = points[:max(required, 8)]
                        chunk = max(1, len(points) // 32)
                        return list(pool.map(f, [prime] * len(points), points, chunksize=chunk))

                    g = FiniteFieldRationalPolynomial.reconstruct(black_box, [x, y], p, batch=True)

        Worker processes that run only Python code or other programs need no
        license. Workers that call Symbolica themselves need one, since without a
        license Symbolica runs on one thread per user, across all processes. With the
        start methods "spawn" and "forkserver" (the default on every platform since
        Python 3.14), the workers import the main module again: keep its code that
        uses Symbolica under `if __name__ == "__main__":`.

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
        True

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
        batch: bool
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
                        log.write(json.dumps(entry) + "\\n")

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
        return_stats: bool
            Also return the statistics of the call (default: False).

        Returns
        -------
        FiniteFieldRationalPolynomial | tuple[FiniteFieldRationalPolynomial, dict[str, int | list[int] | list[str]]]
            The function in lowest terms, with a monic denominator.
            With `return_stats=True`, a tuple of the result and a dict with the
            work of the call, keyed by the fields of the Rust `ReconstructionStats`:
            `probes` (the points at which the black box was evaluated, including
            those that gave None), `poles`, `attempts`, `primes`, `used_primes` (the
            primes at which the black box was called, in order), `unusable_primes`
            (those at which it raised UnusablePrime), `batches` (the calls of a batch
            black box), `unused_probes` (points of batches that no attempt used),
            `replayed_probes` and `unused_replay_samples` (see `replay`),
            `selected_methods` (a list of method names) and more counters.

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
        """

    @overload
    @classmethod
    def reconstruct(
        _cls,
        black_box: Callable[[int, list[int]], int | None] | Callable[[int, list[list[int]]], Sequence[int | None]] | Callable[[int, list[list[int]], int], Sequence[int | None]],
        variables: Sequence[Expression],
        prime: int,
        *,
        method: Literal["automatic", "cuyt_lee", "cuyt_lee_pruned", "balanced_zippel", "balanced_zippel_separated", "hu_monagan", "polynomial_bma"] = "automatic",
        seed: int | None = None,
        verification_points: int = 3,
        initial_degree_bound: int | None = None,
        max_degree: int | None = None,
        bma_degree_bounds: Sequence[int] | None = None,
        max_probes: int | None = None,
        max_attempts: int | None = None,
        max_time: float | None = None,
        degree_race: bool = True,
        degree_race_limit: int | None = None,
        denominator_hints: Sequence[Expression | Polynomial | tuple[Expression | Polynomial, int]] | None = None,
        batch: bool = False,
        n_cores: int = 1,
        lookahead: Literal["none", "certain", "speculative"] = "certain",
        progress: Callable[[dict[str, Any]], Any] | None = None,
        interrupt_check: Callable[[], bool] | None = None,
        replay: Iterable[Sequence[Any]] | None = None,
        return_stats: Literal[True],
    ) -> tuple[FiniteFieldRationalPolynomial, dict[str, int | list[int] | list[str]]]:
        """
        Reconstruct a rational function over the finite field of `prime` from its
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

        The black box must be deterministic: a point must always give the same value.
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

        With the same settings and black box, the black box is called at the same
        points and gives the same result, for a given Symbolica version. The result is
        probabilistic: a candidate is accepted only after it agrees with the black box
        at `verification_points` fresh random points. A wrong candidate passes one
        check with probability at most `d / (prime - 1)`, with `d` about the total
        degree of the result. Prefer a prime of 61 bits or more, or raise
        `verification_points` for a small prime.

        With `batch=True`, the black box is called as `black_box(prime, points)` with
        a list of points modulo one prime. It returns a list with an entry per point,
        in order: the value at that point, in the same form as above. A list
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
                ...  # the value at one point, as without batch=True

            if __name__ == "__main__":
                with ProcessPoolExecutor(8) as pool:
                    def black_box(prime, points, required=None):
                        if required is not None:
                            points = points[:max(required, 8)]
                        chunk = max(1, len(points) // 32)
                        return list(pool.map(f, [prime] * len(points), points, chunksize=chunk))

                    g = FiniteFieldRationalPolynomial.reconstruct(black_box, [x, y], p, batch=True)

        Worker processes that run only Python code or other programs need no
        license. Workers that call Symbolica themselves need one, since without a
        license Symbolica runs on one thread per user, across all processes. With the
        start methods "spawn" and "forkserver" (the default on every platform since
        Python 3.14), the workers import the main module again: keep its code that
        uses Symbolica under `if __name__ == "__main__":`.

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
        True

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
        batch: bool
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
                        log.write(json.dumps(entry) + "\\n")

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
        return_stats: bool
            Also return the statistics of the call (default: False).

        Returns
        -------
        FiniteFieldRationalPolynomial | tuple[FiniteFieldRationalPolynomial, dict[str, int | list[int] | list[str]]]
            The function in lowest terms, with a monic denominator.
            With `return_stats=True`, a tuple of the result and a dict with the
            work of the call, keyed by the fields of the Rust `ReconstructionStats`:
            `probes` (the points at which the black box was evaluated, including
            those that gave None), `poles`, `attempts`, `primes`, `used_primes` (the
            primes at which the black box was called, in order), `unusable_primes`
            (those at which it raised UnusablePrime), `batches` (the calls of a batch
            black box), `unused_probes` (points of batches that no attempt used),
            `replayed_probes` and `unused_replay_samples` (see `replay`),
            `selected_methods` (a list of method names) and more counters.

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
        """

    @overload
    @classmethod
    def reconstruct_multiple(
        _cls,
        black_box: Callable[[int, list[int]], Sequence[int | None] | None] | Callable[[int, list[list[int]]], Sequence[Sequence[int | None] | None]] | Callable[[int, list[list[int]], int], Sequence[Sequence[int | None] | None]],
        variables: Sequence[Expression],
        prime: int,
        *,
        method: Literal["automatic", "cuyt_lee", "cuyt_lee_pruned", "balanced_zippel", "balanced_zippel_separated", "hu_monagan", "polynomial_bma"] = "automatic",
        seed: int | None = None,
        verification_points: int = 3,
        initial_degree_bound: int | None = None,
        max_degree: int | None = None,
        bma_degree_bounds: Sequence[int] | None = None,
        max_probes: int | None = None,
        max_attempts: int | None = None,
        max_time: float | None = None,
        degree_race: bool = True,
        degree_race_limit: int | None = None,
        denominator_hints: Sequence[Expression | Polynomial | tuple[Expression | Polynomial, int]] | None = None,
        output_denominator_hints: dict[int, Sequence[Expression | Polynomial | tuple[Expression | Polynomial, int]]] | None = None,
        shared_denominator_groups: Sequence[Sequence[int]] | None = None,
        batch: bool = False,
        n_cores: int = 1,
        lookahead: Literal["none", "certain", "speculative"] = "certain",
        progress: Callable[[dict[str, Any]], Any] | None = None,
        interrupt_check: Callable[[], bool] | None = None,
        replay: Iterable[Sequence[Any]] | None = None,
        return_stats: Literal[False] = False,
    ) -> list[FiniteFieldRationalPolynomial | ReconstructionError]:
        """
        Reconstruct several rational functions over the finite field of `prime` from
        their values, given by one black box that evaluates them all.

        `black_box(prime, point)` returns a list with the value of each function
        modulo `prime` at `point`, each an int or None as for `reconstruct`, or None
        where no function has a value. It is only called with the `prime` of this
        call, and each distinct point is requested at most once. The first list sets
        the number of functions, and every later list must have the same length. A
        black box that cannot evaluate the functions modulo `prime` at all raises
        `UnusablePrime`, which over a finite field raises ReconstructionError, since
        there is no other prime.

        The black box is evaluated once at each point shared by several functions.
        Changing the set or order of functions can change the points used and the
        cost per function. If a function fails, its entry in the result is a
        ReconstructionError and the other functions continue.

        The black box must be deterministic: a point must always give the same value.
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

        With the same settings and black box, the black box is called at the same
        points and gives the same results, for a given Symbolica version. Each result
        is probabilistic, as for `reconstruct`.

        With `batch=True`, the black box is called as `black_box(prime, points)` with
        a list of points modulo one prime. It returns a list with an entry per point,
        in order: the list of values at that point, in the same form as above. A list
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
                ...  # the list of values at one point, as without batch=True

            if __name__ == "__main__":
                with ProcessPoolExecutor(8) as pool:
                    def black_box(prime, points, required=None):
                        if required is not None:
                            points = points[:max(required, 8)]
                        chunk = max(1, len(points) // 32)
                        return list(pool.map(f, [prime] * len(points), points, chunksize=chunk))

                    g = FiniteFieldRationalPolynomial.reconstruct_multiple(black_box, [x, y], p, batch=True, n_cores=8)

        Worker processes that run only Python code or other programs need no
        license. Workers that call Symbolica themselves need one, since without a
        license Symbolica runs on one thread per user, across all processes. With the
        start methods "spawn" and "forkserver" (the default on every platform since
        Python 3.14), the workers import the main module again: keep its code that
        uses Symbolica under `if __name__ == "__main__":`.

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
        True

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
        batch: bool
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
                        log.write(json.dumps(entry) + "\\n")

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
        return_stats: bool
            Also return the statistics of the call and of each function (default:
            False).

        Returns
        -------
        list[FiniteFieldRationalPolynomial | ReconstructionError] | tuple[list[FiniteFieldRationalPolynomial | ReconstructionError], dict[str, int | list[int] | list[str] | list[dict[str, int | list[int] | list[str]]]]]
            A list with an entry per function, in the order of the lists of the
            black box: the function, as `reconstruct` returns it, or the
            ReconstructionError of its failure.
            With `return_stats=True`, a tuple of the list and a dict with the work
            of the call, keyed as for `reconstruct`, in which `probes` counts the
            points at which the black box was evaluated, and with the key
            `output_stats`: a list with a dict per function, of the same form,
            with its work in this call. Its `probes` are the points that
            the function used, whichever function asked for them first.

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
        """

    @overload
    @classmethod
    def reconstruct_multiple(
        _cls,
        black_box: Callable[[int, list[int]], Sequence[int | None] | None] | Callable[[int, list[list[int]]], Sequence[Sequence[int | None] | None]] | Callable[[int, list[list[int]], int], Sequence[Sequence[int | None] | None]],
        variables: Sequence[Expression],
        prime: int,
        *,
        method: Literal["automatic", "cuyt_lee", "cuyt_lee_pruned", "balanced_zippel", "balanced_zippel_separated", "hu_monagan", "polynomial_bma"] = "automatic",
        seed: int | None = None,
        verification_points: int = 3,
        initial_degree_bound: int | None = None,
        max_degree: int | None = None,
        bma_degree_bounds: Sequence[int] | None = None,
        max_probes: int | None = None,
        max_attempts: int | None = None,
        max_time: float | None = None,
        degree_race: bool = True,
        degree_race_limit: int | None = None,
        denominator_hints: Sequence[Expression | Polynomial | tuple[Expression | Polynomial, int]] | None = None,
        output_denominator_hints: dict[int, Sequence[Expression | Polynomial | tuple[Expression | Polynomial, int]]] | None = None,
        shared_denominator_groups: Sequence[Sequence[int]] | None = None,
        batch: bool = False,
        n_cores: int = 1,
        lookahead: Literal["none", "certain", "speculative"] = "certain",
        progress: Callable[[dict[str, Any]], Any] | None = None,
        interrupt_check: Callable[[], bool] | None = None,
        replay: Iterable[Sequence[Any]] | None = None,
        return_stats: Literal[True],
    ) -> tuple[list[FiniteFieldRationalPolynomial | ReconstructionError], dict[str, int | list[int] | list[str] | list[dict[str, int | list[int] | list[str]]]]]:
        """
        Reconstruct several rational functions over the finite field of `prime` from
        their values, given by one black box that evaluates them all.

        `black_box(prime, point)` returns a list with the value of each function
        modulo `prime` at `point`, each an int or None as for `reconstruct`, or None
        where no function has a value. It is only called with the `prime` of this
        call, and each distinct point is requested at most once. The first list sets
        the number of functions, and every later list must have the same length. A
        black box that cannot evaluate the functions modulo `prime` at all raises
        `UnusablePrime`, which over a finite field raises ReconstructionError, since
        there is no other prime.

        The black box is evaluated once at each point shared by several functions.
        Changing the set or order of functions can change the points used and the
        cost per function. If a function fails, its entry in the result is a
        ReconstructionError and the other functions continue.

        The black box must be deterministic: a point must always give the same value.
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

        With the same settings and black box, the black box is called at the same
        points and gives the same results, for a given Symbolica version. Each result
        is probabilistic, as for `reconstruct`.

        With `batch=True`, the black box is called as `black_box(prime, points)` with
        a list of points modulo one prime. It returns a list with an entry per point,
        in order: the list of values at that point, in the same form as above. A list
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
                ...  # the list of values at one point, as without batch=True

            if __name__ == "__main__":
                with ProcessPoolExecutor(8) as pool:
                    def black_box(prime, points, required=None):
                        if required is not None:
                            points = points[:max(required, 8)]
                        chunk = max(1, len(points) // 32)
                        return list(pool.map(f, [prime] * len(points), points, chunksize=chunk))

                    g = FiniteFieldRationalPolynomial.reconstruct_multiple(black_box, [x, y], p, batch=True, n_cores=8)

        Worker processes that run only Python code or other programs need no
        license. Workers that call Symbolica themselves need one, since without a
        license Symbolica runs on one thread per user, across all processes. With the
        start methods "spawn" and "forkserver" (the default on every platform since
        Python 3.14), the workers import the main module again: keep its code that
        uses Symbolica under `if __name__ == "__main__":`.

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
        True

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
        batch: bool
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
                        log.write(json.dumps(entry) + "\\n")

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
        return_stats: bool
            Also return the statistics of the call and of each function (default:
            False).

        Returns
        -------
        list[FiniteFieldRationalPolynomial | ReconstructionError] | tuple[list[FiniteFieldRationalPolynomial | ReconstructionError], dict[str, int | list[int] | list[str] | list[dict[str, int | list[int] | list[str]]]]]
            A list with an entry per function, in the order of the lists of the
            black box: the function, as `reconstruct` returns it, or the
            ReconstructionError of its failure.
            With `return_stats=True`, a tuple of the list and a dict with the work
            of the call, keyed as for `reconstruct`, in which `probes` counts the
            points at which the black box was evaluated, and with the key
            `output_stats`: a list with a dict per function, of the same form,
            with its work in this call. Its `probes` are the points that
            the function used, whichever function asked for them first.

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
        """

class Matrix:
    """A matrix with rational polynomial coefficients.

    Threads
    -------
    A matrix can be shared between threads. The in-place methods `row_reduce`,
    `swap_rows` and `swap_cols` wait for each other, without holding the GIL. They
    store their result at once: a thread that reads the matrix while another thread
    row-reduces it sees the matrix as it was before the reduction. Printing and `map`
    work on a copy of the matrix, so their callbacks, such as the `print` function of a
    symbol, can change the matrix in place.
    """

    def __new__(cls, nrows: int, ncols: int) -> Matrix:
        """
        Create a new zeroed matrix with `nrows` rows and `ncols` columns.

        Parameters
        ----------
        nrows: int
            The number of rows.
        ncols: int
            The number of columns.
        """

    @classmethod
    def identity(cls, nrows: int) -> Matrix:
        """
        Create a new square matrix with `nrows` rows and ones on the main diagonal and zeroes elsewhere.

        Parameters
        ----------
        nrows: int
            The number of rows.
        """

    @classmethod
    def eye(
        cls, diag: Sequence[RationalPolynomial | Polynomial | Expression | int]
    ) -> Matrix:
        """
        Create a new matrix with the scalars `diag` on the main diagonal and zeroes elsewhere.

        Parameters
        ----------
        diag: Sequence[RationalPolynomial | Polynomial | Expression | int]
            The entries to place on the diagonal.
        """

    @classmethod
    def vec(
        cls, entries: Sequence[RationalPolynomial | Polynomial | Expression | int]
    ) -> Matrix:
        """
        Create a new column vector from a list of scalars.

        Parameters
        ----------
        entries: Sequence[RationalPolynomial | Polynomial | Expression | int]
            The entries of the column vector, from top to bottom.
        """

    @classmethod
    def from_linear(
        cls,
        nrows: int,
        ncols: int,
        entries: Sequence[RationalPolynomial | Polynomial | Expression | int],
    ) -> Matrix:
        """
        Create a new matrix from a 1-dimensional vector of scalars.

        Parameters
        ----------
        nrows: int
            The number of rows.
        ncols: int
            The number of columns.
        entries: Sequence[RationalPolynomial | Polynomial | Expression | int]
            The matrix entries in row-major order.
        """

    @classmethod
    def from_nested(
        cls,
        entries: Sequence[Sequence[RationalPolynomial | Polynomial | Expression | int]],
    ) -> Matrix:
        """
        Create a new matrix from a 2-dimensional vector of scalars.

        Parameters
        ----------
        entries: Sequence[Sequence[RationalPolynomial | Polynomial | Expression | int]]
            The nested row entries of the matrix.
        """

    def nrows(self) -> int:
        """
        Get the number of rows in the matrix.
        """

    def ncols(self) -> int:
        """
        Get the number of columns in the matrix.
        """

    def is_zero(self) -> bool:
        """
        Return true iff every entry in the matrix is zero.
        """

    def is_diagonal(self) -> bool:
        """
        Return true iff every non- main diagonal entry in the matrix is zero.
        """

    def transpose(self) -> Matrix:
        """
        Return the transpose of the matrix.
        """

    def swap_rows(self, i: int, j: int, start: int = 0) -> None:
        """
        Swap rows `i` and `j` of the matrix in-place, starting from column `start`.

        Parameters
        ----------
        i: int
            The first index.
        j: int
            The second index.
        start: int
            The starting index or value.
        """

    def swap_cols(self, i: int, j: int) -> None:
        """
        Swap columns `i` and `j` of the matrix in-place.

        Parameters
        ----------
        i: int
            The first index.
        j: int
            The second index.
        """

    def inv(self) -> Matrix:
        """
        Return the inverse of the matrix, if it exists.
        """

    def det(self) -> RationalPolynomial:
        """
        Return the determinant of the matrix.
        """

    def solve(self, b: Matrix) -> Matrix:
        """
        Solve `A * x = b` for `x`, where `A` is the current matrix.

        Parameters
        ----------
        b: Matrix
            The right-hand-side matrix `b` in `A * x = b`.
        """

    def solve_any(self, b: Matrix) -> Matrix:
        """
        Solve `A * x = b` for `x`, where `A` is the current matrix and return any solution if the
        system is underdetermined.

        Parameters
        ----------
        b: Matrix
            The right-hand-side matrix `b` in `A * x = b`.
        """

    def row_reduce(self, max_col: int) -> int:
        """
        Row-reduce the first `max_col` columns of the matrix in-place using Gaussian elimination and return the rank.

        The reduction runs on a copy of the matrix without the GIL, and the result is
        stored at the end, so other threads can read the matrix meanwhile. Concurrent
        in-place operations on the same matrix wait for each other.

        Parameters
        ----------
        max_col: int
            The highest column index included in row reduction.
        """

    def augment(self, b: Matrix) -> Matrix:
        """
        Augment the matrix with another matrix, e.g. create `[A B]` from matrix `A` and `B`.

        Returns an error when the matrices do not have the same number of rows.

        Parameters
        ----------
        b: Matrix
            The matrix to append as additional columns.
        """

    def split_col(self, col: int) -> tuple[Matrix, Matrix]:
        """
        Split the matrix into two matrices at column `col`.

        Parameters
        ----------
        col: int
            The column index at which to split the matrix.
        """

    def content(self) -> RationalPolynomial:
        """
        Get the content, i.e., the GCD of the coefficients.
        """

    def primitive_part(self) -> Matrix:
        """
        Construct the same matrix, but with the content removed.
        """

    def map(self, f: Callable[[RationalPolynomial], RationalPolynomial]) -> Matrix:
        """
        Apply a function `f` to every entry of the matrix.

        Parameters
        ----------
        f: Callable[[RationalPolynomial], RationalPolynomial]
            The callback or function to apply.
        """

    def format(
        self,
        mode: PrintMode = PrintMode.Symbolica,
        max_line_length: int | None = 80,
        indentation: int = 4,
        fill_indented_lines: bool = True,
        pretty_matrix=True,
        number_thousands_separator: str | None = None,
        multiplication_operator: str | None = None,
        double_star_for_exponentiation: bool = False,
        function_brackets: tuple[str, str] = ("(", ")"),
        num_exp_as_superscript: bool = True,
        precision: int | None = None,
        show_namespaces: bool = False,
        hide_namespace: str | None = None,
        include_attributes: bool = False,
        max_terms: int | None = None,
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None = None,
    ) -> str:
        """
        Convert the matrix into a human-readable string, with tunable settings.

        Parameters
        ----------
        mode: PrintMode
            The mode that controls how the input is interpreted or formatted.
        max_line_length: int | None
            The preferred maximum line length before wrapping.
        indentation: int
            The number of spaces used for wrapped lines.
        fill_indented_lines: bool
            Whether wrapped lines should be padded to the configured indentation.
        pretty_matrix: Any
            Whether matrices should be printed in the pretty multi-line layout.
        number_thousands_separator: str | None
            The separator inserted between groups of digits in printed integers.
        multiplication_operator: str | None
            Defaults to '·' in text and implicit multiplication in MathML. LaTeX and Typst always use implicit multiplication.
        double_star_for_exponentiation: bool
            Whether exponentiation should be printed as `**` instead of `^`.
        function_brackets: tuple[str, str]
            The opening and closing brackets used when printing function arguments.
        num_exp_as_superscript: bool
            Whether small integer exponents should be printed as superscripts.
        precision: int | None
            The decimal precision used when printing numeric coefficients.
        show_namespaces: bool
            Whether namespaces should be included in the formatted output.
        hide_namespace: str | None
            A namespace prefix to omit from printed symbol names.
        include_attributes: bool
            Whether symbol attributes should be included in the printed output.
        max_terms: int | None
            The maximum number of terms to print before truncating the output.
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None
            Custom print data passed through to custom print callbacks.
        """

    def to_latex(self) -> str:
        """
        Convert the matrix into a LaTeX string.
        """

    def __copy__(self) -> Matrix:
        """
        Copy the matrix.
        """

    def __deepcopy__(self, memo: Any) -> Matrix:
        """
        Deep copy this object.
        """

    def __getitem__(self, key: tuple[int, int]) -> RationalPolynomial:
        """
        Get the entry at position `key` in the matrix.

        Parameters
        ----------
        key: tuple[int, int]
            The `(row, column)` index of the entry to retrieve.
        """

    def __str__(self) -> str:
        """
        Print the matrix in a human-readable format.
        """

    def format_plain(self) -> str:
        """
        Convert the matrix into a plain string, useful for importing and exporting.
        """

    def _repr_html_(self) -> str:
        """Render bounded native MathML cells in a matrix layout."""

    def formatted(
        self,
        mode: PrintMode = PrintMode.Symbolica,
        max_line_length: int | None = 80,
        indentation: int = 4,
        fill_indented_lines: bool = True,
        pretty_matrix: bool = True,
        number_thousands_separator: str | None = None,
        multiplication_operator: str | None = None,
        double_star_for_exponentiation: bool = False,
        function_brackets: tuple[str, str] = ("(", ")"),
        num_exp_as_superscript: bool = True,
        precision: int | None = None,
        show_namespaces: bool = False,
        hide_namespace: str | None = None,
        include_attributes: bool = False,
        max_terms: int | None = None,
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None = None,
        *,
        mathml: bool = True,
        page_size: int | None = None,
        font_size: float | None = None,
    ) -> FormattedOutput:
        """
        Convert the matrix into a rich display object, with tunable settings.
        Native MathML is used by default; mathml=False restores highlighted text.
        page_size (1–500) sets the number of rows and of terms per entry in the
        preview; None shows 25. font_size sets the MathML font size in CSS pixels
        (1–1000); None uses set_mathml_font_size, or 21 pixels. Use
        .mathml_viewer() on the result for a pager without notebook packages.

        Parameters
        ----------
        mode: PrintMode
            The mode that controls how the input is interpreted or formatted.
        max_line_length: int | None
            The preferred maximum line length before wrapping.
        indentation: int
            The number of spaces used for wrapped lines.
        fill_indented_lines: bool
            Whether wrapped lines should be padded to the configured indentation.
        pretty_matrix: bool
            Whether matrices should be printed in the pretty multi-line layout.
        number_thousands_separator: str | None
            The separator inserted between groups of digits in printed integers.
        multiplication_operator: str | None
            Defaults to '·' in text and implicit multiplication in MathML. LaTeX and Typst always use implicit multiplication.
        double_star_for_exponentiation: bool
            Whether exponentiation should be printed as `**` instead of `^`.
        function_brackets: tuple[str, str]
            The opening and closing brackets used when printing function arguments.
        num_exp_as_superscript: bool
            Whether small integer exponents should be printed as superscripts.
        precision: int | None
            The decimal precision used when printing numeric coefficients.
        show_namespaces: bool
            Whether namespaces should be included in the formatted output.
        hide_namespace: str | None
            A namespace prefix to omit from printed symbol names.
        include_attributes: bool
            Whether symbol attributes should be included in the printed output.
        max_terms: int | None
            The maximum number of terms to print before truncating the output.
        custom_print_mode: dict[str, int | str | dict[str | int, Any]] | None
            Custom print data passed through to custom print callbacks.
        """

    def _repr_mimebundle_(self, include: list[str] | None = None, exclude: list[str] | None = None) -> Any:
        """Prefer the shared MathML pager in notebooks."""

    def _display_(self) -> Any:
        """Display a matrix with the shared pager in marimo."""

    def _repr_latex_(self) -> str:
        """
        Convert the matrix into a LaTeX representation.
        """

    def _repr_pretty_(self, pretty, cycle: bool):
        """
        Convert the matrix into a pretty string representation.
        """

    def __eq__(self, other: object) -> bool:
        """
        Compare two matrices.

        Parameters
        ----------
        other: Matrix
            The other operand to combine or compare with.
        """

    def __ne__(self, other: object) -> bool:
        """
        Compare two matrices.

        Parameters
        ----------
        other: Matrix
            The other operand to combine or compare with.
        """

    def __add__(self, rhs: Matrix) -> Matrix:
        """
        Add two matrices `self` and `rhs`, returning the result.

        Parameters
        ----------
        rhs: Matrix
            The right-hand-side operand.
        """

    def __sub__(self, rhs: Matrix) -> Matrix:
        """
        Subtract matrix `rhs` from `self`, returning the result.

        Parameters
        ----------
        rhs: Matrix
            The right-hand-side operand.
        """

    def __mul__(
        self, rhs: Matrix | RationalPolynomial | Polynomial | Expression | int
    ) -> Matrix:
        """
        Matrix multiply `self` and `rhs`, returning the result.

        Parameters
        ----------
        rhs: Matrix | RationalPolynomial | Polynomial | Expression | int
            The right-hand-side operand.
        """

    def __rmul__(
        self, rhs: RationalPolynomial | Polynomial | Expression | int
    ) -> Matrix:
        """
        Matrix multiply  `rhs` and `self`, returning the result.

        Parameters
        ----------
        rhs: RationalPolynomial | Polynomial | Expression | int
            The right-hand-side operand.
        """

    def __matmul__(
        self, rhs: Matrix | RationalPolynomial | Polynomial | Expression | int
    ) -> Matrix:
        """
        Matrix multiply `self` and `rhs`, returning the result.

        Parameters
        ----------
        rhs: Matrix | RationalPolynomial | Polynomial | Expression | int
            The right-hand-side operand.
        """

    def __rmatmul__(
        self, rhs: RationalPolynomial | Polynomial | Expression | int
    ) -> Matrix:
        """
        Matrix multiply  `rhs` and `self`, returning the result.

        Parameters
        ----------
        rhs: RationalPolynomial | Polynomial | Expression | int
            The right-hand-side operand.
        """

    def __truediv__(
        self, rhs: RationalPolynomial | Polynomial | Expression | int
    ) -> Matrix:
        """
        Divide this matrix by scalar `rhs` and return the result.

        Parameters
        ----------
        rhs: RationalPolynomial | Polynomial | Expression | int
            The right-hand-side operand.
        """

    def __neg__(self) -> Matrix:
        """
        Negate the matrix, returning the result.
        """

class FunctionDefinition:
    """A function definition and its evaluator registration settings."""

    def __new__(
        cls,
        function: Expression,
        arguments: Sequence[Expression],
        body: Expression,
        inlining: Literal["always", "never", "auto"] = "auto",
    ) -> FunctionDefinition:
        """
        Define a function for an evaluator. The function may either
        be a symbol (e.g. `f`) or a function call, where each argument is considered a tag.
        For example, `function=f(1)` would treat the `1` as a tag that is not passed
        to the function body.
        """

class EvaluatorInstructions:
    """A structured instruction stream for evaluating an expression."""

    @property
    def input_count(self) -> int:
        """The number of input parameter values expected by this instruction stream."""

    @property
    def output_count(self) -> int:
        """The number of output values produced by this instruction stream."""

    @property
    def instructions(self) -> list[tuple]:
        """
        Return a structured instruction representation for efficiently evaluating the expression.
        This can be used to generate code for the expression evaluation in any programming
        language.
        Function names and tags remain `Expression` objects.

        There are four lists that are used in the evaluation instructions:
        - `param`: the list of input parameters.
        - `temp`: the list of temporary slots. Its size is available as `temporary_count`.
        - `const`: the list of constants.
        - `out`: the list of outputs.

        The instructions are of the form:
        - `('add', ('out', 0), [('const', 1), ('param', 0)], 0)` which means `out[0] = const[1] + param[0]` where the first `0` arguments are real.
        - `('mul', ('out', 0), [('temp', 0), ('param', 0)], 1)` which means `out[0] = temp[0] * param[0]`, where the first `1` arguments are real.
        - `('pow', ('out', 0), ('param', 0), -1, true)` which means `out[0] = param[0]^-1` and the output is real (`true`).
        - `('powf', ('out', 0), ('param', 0), ('param', 1), false)` which means `out[0] = param[0]^param[1]`.
        - `('fun', ('temp', 1), f, [Expression.num(0)], [('param', 0)], true)` which means `temp[1] = f(0, param[0])` and the output is real (`true`).
        - `('if_else', ('temp', 0), 5)` which means `if temp[0] == 0 goto label 5` (false branch).
        - `('goto', 10)` which means `goto label 10`.
        - `('label', 3)` which means `label 3`.
        - `('join', ('out', 0), ('temp', 0), 3, 7)` which means `out[0] = (temp[0] != 0) ? label 3 : label 7`.
        """

    @property
    def temporary_count(self) -> int:
        """The number of temporary storage slots required by `instructions`."""

    @property
    def constants(self) -> list[Expression]:
        """Exact constants referenced by `('const', index)` slots."""

    @property
    def constant_functions(self) -> list[EvaluatorConstantFunction]:
        """Registered constants and fixed-argument functions (such as `pi`) held in
        `('const', index)` slots. Each entry exposes `index`, `function`, `tags`,
        and `arguments`. The exact `constants` hold placeholders at these indices:
        evaluate `function` with its `tags` at the exact `arguments` in the target
        precision before using such a slot."""

    @property
    def sub_evaluators(self) -> list[EvaluatorFunction]:
        """Non-inlined function bodies referenced by `fun` instructions in this stream."""

    def __repr__(self) -> str: ...

class EvaluatorConstantFunction:
    """A registered constant or fixed-argument function in an evaluator constant slot.

    Returned by `EvaluatorInstructions.constant_functions`. Its properties are
    read-only; function names, tags, and arguments are `Expression` objects.
    """

    @property
    def index(self) -> int:
        """The index of the corresponding slot in `EvaluatorInstructions.constants`."""

    @property
    def function(self) -> Expression:
        """The registered function or constant symbol."""

    @property
    def tags(self) -> list[Expression]:
        """The expression tags used to distinguish this function implementation."""

    @property
    def arguments(self) -> list[Expression]:
        """The exact numerical arguments, empty for a registered constant such as `pi`."""

    def __repr__(self) -> str: ...

class EvaluatorFunction:
    """A non-inlined function evaluator referenced by an instruction stream."""

    @property
    def function(self) -> Expression:
        """The function referenced by the calling `fun` instruction."""

    @property
    def tags(self) -> list[Expression]:
        """The expression tags used to distinguish this function implementation."""

    @property
    def evaluator(self) -> EvaluatorInstructions:
        """The exported instruction body of this sub-evaluator."""

    def __repr__(self) -> str: ...

class Evaluator:
    """An optimized evaluator of an expression.

    Notes
    -----
    An evaluator can be shared between threads: several threads can call its evaluation
    methods on the same evaluator at the same time, without making copies. Each call
    takes its own working memory from a small pool that the evaluator keeps, while the
    instructions, the JIT-compiled code and the registered functions are shared.
    `evaluate` and `evaluate_complex` release the GIL while they evaluate more than one
    input row, so that threads evaluate in parallel. Python functions registered with
    `eval` are called with the GIL held. If the evaluator calls such functions, a build
    of Python with a GIL keeps it during the whole evaluation, as taking it back for
    every call is slow, unless the JIT-compiled code evaluates on several threads.

    The first evaluation compiles the evaluator if JIT compilation is enabled (the
    default), and the first evaluation with a precision prepares an evaluator for that
    precision; threads that evaluate in the meantime wait for the compilation. Methods
    that change the evaluator, such as `merge`, `dualize`, `set_real_params` and
    `jit_compile`, raise a `RuntimeError` saying that the evaluator is already borrowed
    when another thread is evaluating it at that moment.

    In WebAssembly builds, such as Pyodide, the JIT compiles the evaluator to a WebAssembly
    module. Registered `eval` functions are supported, as are retained function bodies with
    one output. If the evaluator cannot be compiled, a
    `RuntimeWarning` is issued once and the evaluator is interpreted. An evaluation that the
    JavaScript host refuses, such as evaluating the evaluator again from one of its own
    `eval` functions, is interpreted as well.

    Do not modify a NumPy input array while it is being evaluated.
    """

    @classmethod
    def from_instructions(cls, instructions: EvaluatorInstructions) -> Evaluator:
        """Create an evaluator from the output of `get_instructions()`.

        Retained function bodies and registered constant definitions are preserved.
        External functions must still be registered on their symbols. JIT compilation
        can be enabled afterwards with `jit_compile(True)`.
        """

    def __copy__(self) -> Evaluator:
        """
        Copy the evaluator. The copy shares the JIT-compiled code. Copies are not needed
        to evaluate from several threads, as an evaluator can be shared between threads.
        """

    def __deepcopy__(self, memo: Any) -> Evaluator:
        """
        Deep copy the evaluator without serializing it.
        """

    @classmethod
    def load(
        cls,
        evaluator: bytes,
    ) -> Evaluator:
        """
        Load the evaluator into memory, preparing it for evaluation.

        Evaluators saved by native and WebAssembly (Pyodide) builds can be loaded in both.
        JIT-compiled code stored by a native build is only reused by native builds; other
        builds JIT-compile the evaluator again when it is first evaluated.

        Parameters
        ----------
        evaluator: bytes
            The serialized evaluator state.
        """

    def jit_compile(
        self,
        jit_compile: bool,
        direct_translation: bool | None = None,
        optimization_level: int | None = None,
        options: dict[str, str] | None = None,
    ) -> None:
        """
        JIT compile the evaluator for faster evaluation. This may take some time, but will speed up subsequent evaluations.
        The evaluator is compiled when it is first evaluated.

        In WebAssembly builds, such as Pyodide, the evaluator is compiled to WebAssembly. If
        that is not possible, for example because it uses a retained function body with several
        outputs, a `RuntimeWarning` is issued and the evaluator is interpreted instead.

        Parameters
        ----------
        jit_compile: bool
            Whether JIT compilation should be enabled.
        direct_translation: bool | None
            If set, controls direct translation from Symbolica instructions to SymJIT IR.
        optimization_level: int | None
            If set, controls the JIT optimization level.
        options: dict[str, str] | None
            If set, options to pass to the JIT compiler, in addition to the current ones.
        """

    def save(self) -> bytes:
        """
        Save the evaluator to a byte string that can be imported in another thread or machine.
        The external functions are not exported, so they need to be provided separately when importing.
        If the evaluator refers to functions or tags that are not built-in, Symbolica's symbolic
        state is included and restored automatically by `load`.

        Native builds also store the JIT-compiled code; WebAssembly (Pyodide) builds store
        only the JIT settings.
        """

    def export_symjit(self, complex: bool = False) -> bytes:
        """
        Export the serialized SymJIT application used for double or complex evaluation, which
        can be loaded by the `symjit` module.

        Only native builds can export a SymJIT application. WebAssembly (Pyodide) builds raise
        a `RuntimeError`, as their JIT compiles to WebAssembly modules.

        Parameters
        ----------
        complex: bool
            Whether to export the real or complex evaluator.
        """

    def get_instructions(
        self,
    ) -> EvaluatorInstructions:
        """
        Return a structured instruction representation for efficiently evaluating the expression.
        This can be used to generate code for the expression evaluation in any programming
        language.
        Function names and tags remain `Expression` objects.

        There are four lists that are used in the evaluation instructions:
        - `param`: the list of input parameters.
        - `temp`: the list of temporary slots. Its size is available as `temporary_count`.
        - `const`: the list of constants.
        - `out`: the list of outputs.

        The instructions are of the form:
        - `('add', ('out', 0), [('const', 1), ('param', 0)], 0)` which means `out[0] = const[1] + param[0]` where the first `0` arguments are real.
        - `('mul', ('out', 0), [('temp', 0), ('param', 0)], 1)` which means `out[0] = temp[0] * param[0]`, where the first `1` arguments are real.
        - `('pow', ('out', 0), ('param', 0), -1, true)` which means `out[0] = param[0]^-1` and the output is real (`true`).
        - `('powf', ('out', 0), ('param', 0), ('param', 1), false)` which means `out[0] = param[0]^param[1]`.
        - `('fun', ('temp', 1), f, [Expression.num(0)], [('param', 0)], true)` which means `temp[1] = f(0, param[0])` and the output is real (`true`).
        - `('if_else', ('temp', 0), 5)` which means `if temp[0] == 0 goto label 5` (false branch).
        - `('goto', 10)` which means `goto label 10`.
        - `('label', 3)` which means `label 3`.
        - `('join', ('out', 0), ('temp', 0), 3, 7)` which means `out[0] = (temp[0] != 0) ? label 3 : label 7`.

        Examples
        --------

        >>> from symbolica import *
        >>> exported = E('x^2+5/3+cos(x)').evaluator([S('x')]).get_instructions()
        >>>
        >>> for x in exported.instructions:
        >>>     print(x)
        >>> print('temp list length:', exported.temporary_count)
        >>> print('constants:', exported.constants)
        >>> print('sub-evaluators:', exported.sub_evaluators)

        yields

        ```
        ('mul', ('out', 0), [('param', 0), ('param', 0)], 0)
        ('fun', ('temp', 1), cos, ('param', 0), false)
        ('add', ('out', 0), [('const', 0), ('out', 0), ('temp', 1)])
        temp list length: 2
        constants: [5/3]
        sub-evaluators: []
        ```
        """

    def merge(self, other: Evaluator, cpe_iterations: int | None = None) -> None:
        """
        Merge evaluator `other` into `self`. The parameters must be the same, and
        the outputs will be concatenated.

        The optional `cpe_iterations` parameter can be used to limit the number of common
        pair elimination rounds after the merge.

        Examples
        --------

        >>> from symbolica import *
        >>> e1 = E('x').evaluator([S('x')])
        >>> e2 = E('x+1').evaluator([S('x')])
        >>> e1.merge(e2)
        >>> e1.evaluate([[2.]])

        yields `[2, 3]`.

        Parameters
        ----------
        other: Evaluator
            The other operand to combine or compare with.
        cpe_iterations: int | None
            The number of common subexpression elimination iterations to perform.
        """

    def dualize(
        self,
        dual_shape: list[list[int]],
        zero_components: list[tuple[int, int]] | None = None,
    ) -> None:
        """
        Dualize the evaluator to support hyper-dual numbers with the given shape,
        indicating the number of derivatives in every variable per term.
        This allows for efficient computation of derivatives.

        For example, to compute first derivatives in two variables `x` and `y`,
        use `dual_shape = [[0, 0], [1, 0], [0, 1]]`.

        External functions are dualized automatically using their symbolic derivative
        rules. Functions appearing in those derivatives must support evaluation.
        An explicit function with the suffix `_v` overrides automatic dualization
        and computes one component per vector-index tag. The input to these functions
        is the flattened vector of all components of all parameters,
        followed by all previously computed output components.

        Examples
        --------

        >>> from symbolica import *
        >>> e1 = E('x^2 + y*x').evaluator([S('x'), S('y')])
        >>> e1.dualize([[0, 0], [1, 0], [0, 1]])
        >>> r = e1.evaluate([[2., 1., 0., 3., 0., 1.]])
        >>> print(r)  # [10, 7, 2]

        Parameters
        ----------
        dual_shape : list[list[int]]
            The shape of the dual numbers, indicating the number of derivatives
            in every variable per term.
        zero_components : list[tuple[int, int]] | None
            A list of components that are known to be zero and can be skipped in the dualization.
            Each component is specified as a tuple of (parameter index, dual index).
        """

    def set_real_params(
        self,
        real_params: list[int],
        sqrt_real=False,
        log_real=False,
        powf_real=False,
        real_if_args_real=False,
        verbose=False,
    ) -> None:
        """
        Set which parameters are fully real. This allows for more optimal
        assembly output that uses real arithmetic instead of complex arithmetic
        where possible.

        You can also set if all encountered sqrt, log, powf, and custom evaluator
        operations with real arguments are expected to yield real results.

        Must be called after all optimization functions and merging are performed
        on the evaluator, or the registration will be lost.

        Parameters
        ----------
        real_params: list[int]
            The parameter indices that should be treated as real.
        sqrt_real: Any
            Whether square roots should be assumed real.
        log_real: Any
            Whether logarithms should be assumed real.
        powf_real: Any
            Whether fractional powers should be assumed real.
        real_if_args_real: Any
            Whether custom evaluators should yield real results for real arguments.
        verbose: Any
            Whether verbose output should be enabled.
        """

    @overload
    def compile(
        self,
        function_name: str,
        filename: str,
        library_name: str,
        number_type: Literal["real"],
        inline_asm: str = "default",
        optimization_level: int = 3,
        native: bool = True,
        compiler_path: str | None = None,
        compiler_flags: Sequence[str] | None = None,
        custom_header: str | None = None,
    ) -> CompiledRealEvaluator:
        """
        Compile the evaluator to a shared library using C++ and optionally inline assembly and load it.

        Parameters
        ----------
        function_name : str
            The name of the function to generate and compile.
        filename : str
            The name of the file to generate.
        library_name : str
            The name of the shared library to generate.
        number_type : Literal['real'] | Literal['complex'] | Literal['real_4x'] | Literal['complex_4x'] | Literal['cuda_real'] | Literal['cuda_complex']
            The numeric backend to generate. Use 'real' for double precision or 'complex' for complex double.
            For 4x SIMD runs, use 'real_4x' or 'complex_4x'.
            For GPU runs with CUDA, use 'cuda_real' or 'cuda_complex'.
        inline_asm : str
            The inline ASM option can be set to 'default', 'x64', 'avx2', 'aarch64' or 'none'.
        optimization_level : int
            The compiler optimization level. This can be set to 0, 1, 2 or 3.
        native: bool
            If `True`, compile for the native architecture. This may produce faster code, but is less portable.
        compiler_path : str | None
            The custom path to the compiler executable.
        compiler_flags : Sequence[str] | None
            The custom flags to pass to the compiler.
        custom_header : str | None
            The custom header to include in the generated code.
        """

    @overload
    def compile(
        self,
        function_name: str,
        filename: str,
        library_name: str,
        number_type: Literal["complex"],
        inline_asm: str = "default",
        optimization_level: int = 3,
        native: bool = True,
        compiler_path: str | None = None,
        compiler_flags: Sequence[str] | None = None,
        custom_header: str | None = None,
    ) -> CompiledComplexEvaluator:
        """
        Compile the evaluator to a shared library using C++ and optionally inline assembly and load it.

        Parameters
        ----------
        function_name : str
            The name of the function to generate and compile.
        filename : str
            The name of the file to generate.
        library_name : str
            The name of the shared library to generate.
        number_type : Literal['real'] | Literal['complex'] | Literal['real_4x'] | Literal['complex_4x'] | Literal['cuda_real'] | Literal['cuda_complex']
            The numeric backend to generate. Use 'real' for double precision or 'complex' for complex double.
            For 4x SIMD runs, use 'real_4x' or 'complex_4x'.
            For GPU runs with CUDA, use 'cuda_real' or 'cuda_complex'.
        inline_asm : str
            The inline ASM option can be set to 'default', 'x64', 'avx2', 'aarch64' or 'none'.
        optimization_level : int
            The compiler optimization level. This can be set to 0, 1, 2 or 3.
        native: bool
            If `True`, compile for the native architecture. This may produce faster code, but is less portable.
        compiler_path : str | None
            The custom path to the compiler executable.
        compiler_flags : Sequence[str] | None
            The custom flags to pass to the compiler.
        custom_header : str | None
            The custom header to include in the generated code.
        """

    @overload
    def compile(
        self,
        function_name: str,
        filename: str,
        library_name: str,
        number_type: Literal["real_4x"],
        inline_asm: str = "default",
        optimization_level: int = 3,
        native: bool = True,
        compiler_path: str | None = None,
        compiler_flags: Sequence[str] | None = None,
        custom_header: str | None = None,
    ) -> CompiledSimdRealEvaluator:
        """
        Compile the evaluator to a shared library with 4x SIMD using C++ and optionally inline assembly and load it.

        Parameters
        ----------
        function_name : str
            The name of the function to generate and compile.
        filename : str
            The name of the file to generate.
        library_name : str
            The name of the shared library to generate.
        number_type : Literal['real'] | Literal['complex'] | Literal['real_4x'] | Literal['complex_4x'] | Literal['cuda_real'] | Literal['cuda_complex']
            The numeric backend to generate. Use 'real' for double precision or 'complex' for complex double.
            For 4x SIMD runs, use 'real_4x' or 'complex_4x'.
            For GPU runs with CUDA, use 'cuda_real' or 'cuda_complex'.
        inline_asm : str
            The inline ASM option can be set to 'default', 'x64', 'avx2', 'aarch64' or 'none'.
        optimization_level : int
            The compiler optimization level. This can be set to 0, 1, 2 or 3.
        native: bool
            If `True`, compile for the native architecture. This may produce faster code, but is less portable.
        compiler_path : str | None
            The custom path to the compiler executable.
        compiler_flags : Sequence[str] | None
            The custom flags to pass to the compiler.
        custom_header : str | None
            The custom header to include in the generated code.
        """

    @overload
    def compile(
        self,
        function_name: str,
        filename: str,
        library_name: str,
        number_type: Literal["complex_4x"],
        inline_asm: str = "default",
        optimization_level: int = 3,
        native: bool = True,
        compiler_path: str | None = None,
        compiler_flags: Sequence[str] | None = None,
        custom_header: str | None = None,
    ) -> CompiledSimdComplexEvaluator:
        """
        Compile the evaluator to a shared library with 4x SIMD using C++ and optionally inline assembly and load it.

        Parameters
        ----------
        function_name : str
            The name of the function to generate and compile.
        filename : str
            The name of the file to generate.
        library_name : str
            The name of the shared library to generate.
        number_type : Literal['real'] | Literal['complex'] | Literal['real_4x'] | Literal['complex_4x'] | Literal['cuda_real'] | Literal['cuda_complex']
            The numeric backend to generate. Use 'real' for double precision or 'complex' for complex double.
            For 4x SIMD runs, use 'real_4x' or 'complex_4x'.
            For GPU runs with CUDA, use 'cuda_real' or 'cuda_complex'.
        inline_asm : str
            The inline ASM option can be set to 'default', 'x64', 'avx2', 'aarch64' or 'none'.
        optimization_level : int
            The compiler optimization level. This can be set to 0, 1, 2 or 3.
        native: bool
            If `True`, compile for the native architecture. This may produce faster code, but is less portable.
        compiler_path : str | None
            The custom path to the compiler executable.
        compiler_flags : Sequence[str] | None
            The custom flags to pass to the compiler.
        custom_header : str | None
            The custom header to include in the generated code.
        """

    @overload
    def compile(
        self,
        function_name: str,
        filename: str,
        library_name: str,
        number_type: Literal["cuda_real"],
        inline_asm: str = "default",
        optimization_level: int = 3,
        native: bool = True,
        compiler_path: str | None = None,
        compiler_flags: Sequence[str] | None = None,
        custom_header: str | None = None,
        cuda_number_of_evaluations: int | None = None,
        cuda_block_size: int | None = 256,
    ) -> CompiledCudaRealEvaluator:
        """
        Compile the evaluator to a shared library using C++ and optionally inline assembly and load it.

        You may have to specify `-code=sm_XY` for your architecture `XY` in the compiler flags to prevent a potentially long
        JIT compilation upon the first evaluation.

        Parameters
        ----------
        function_name : str
            The name of the function to generate and compile.
        filename : str
            The name of the file to generate.
        library_name : str
            The name of the shared library to generate.
        number_type : Literal['real'] | Literal['complex'] | Literal['real_4x'] | Literal['complex_4x'] | Literal['cuda_real'] | Literal['cuda_complex']
            The numeric backend to generate. Use 'real' for double precision or 'complex' for complex double.
            For 4x SIMD runs, use 'real_4x' or 'complex_4x'.
            For GPU runs with CUDA, use 'cuda_real' or 'cuda_complex'.
        inline_asm : str
            The inline ASM option can be set to 'default', 'x64', 'avx2', 'aarch64' or 'none'.
        optimization_level : int
            The compiler optimization level. This can be set to 0, 1, 2 or 3.
        native: bool
            If `True`, compile for the native architecture. This may produce faster code, but is less portable.
        compiler_path : str | None
            The custom path to the compiler executable.
        compiler_flags : Sequence[str] | None
            The custom flags to pass to the compiler.
        custom_header : str | None
            The custom header to include in the generated code.
        cuda_number_of_evaluations: int | None
            The number of parallel evaluations to perform on the CUDA device. The input to evaluate must
            have the length `cuda_number_of_evaluations * arg_len`.
        cuda_block_size: int | None
            The block size for CUDA kernel launches.
        """

    @overload
    def compile(
        self,
        function_name: str,
        filename: str,
        library_name: str,
        number_type: Literal["cuda_complex"],
        inline_asm: str = "default",
        optimization_level: int = 3,
        native: bool = True,
        compiler_path: str | None = None,
        compiler_flags: Sequence[str] | None = None,
        custom_header: str | None = None,
        cuda_number_of_evaluations: int | None = None,
        cuda_block_size: int | None = 256,
    ) -> CompiledCudaComplexEvaluator:
        """
        Compile the evaluator to a shared library using C++ and optionally inline assembly and load it.

        You may have to specify `-code=sm_XY` for your architecture `XY` in the compiler flags to prevent a potentially long
        JIT compilation upon the first evaluation.

        Parameters
        ----------
        function_name : str
            The name of the function to generate and compile.
        filename : str
            The name of the file to generate.
        library_name : str
            The name of the shared library to generate.
        number_type :  Literal['real'] | Literal['complex'] | Literal['real_4x'] | Literal['complex_4x'] | Literal['cuda_real'] | Literal['cuda_complex']
            The numeric backend to generate. Use 'real' for double precision or 'complex' for complex double.
            For 4x SIMD runs, use 'real_4x' or 'complex_4x'.
            For GPU runs with CUDA, use 'cuda_real' or 'cuda_complex'.
        inline_asm : str
            The inline ASM option can be set to 'default', 'x64', 'avx2', 'aarch64' or 'none'.
        optimization_level : int
            The compiler optimization level. This can be set to 0, 1, 2 or 3.
        native: bool
            If `True`, compile for the native architecture. This may produce faster code, but is less portable.
        compiler_path : str | None
            The custom path to the compiler executable.
        compiler_flags : Sequence[str] | None
            The custom flags to pass to the compiler.
        custom_header : str | None
            The custom header to include in the generated code.
        cuda_number_of_evaluations: int | None
            The number of parallel evaluations to perform on the CUDA device. The input to evaluate must
            have the length `cuda_number_of_evaluations * arg_len`.
        cuda_block_size: int | None
            The block size for CUDA kernel launches.
        """

    def evaluate(self, inputs: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """
        Evaluate the expression for multiple inputs and return the result.
        For best performance, use NumPy arrays for input; results are returned as
        NumPy arrays when NumPy is installed and as nested Python lists otherwise.

        On the first call, the expression is JIT compiled using SymJIT.

        Examples
        --------
        Evaluate the function for three sets of inputs:

        >>> from symbolica import *
        >>> import numpy as np
        >>> ev = E('x * y + 2').evaluator([S('x'), S('y')])
        >>> print(ev.evaluate(np.array([1., 2., 3., 4., 5., 6.]).reshape((3, 2))))

        Yields`[[ 4.] [ 8.] [14.]]`

        Parameters
        ----------
        inputs: npt.ArrayLike
            The input values or batches to evaluate.
        """

    def evaluate_with_prec(
        self, inputs: Sequence[Float | int | float | Decimal], decimal_digit_precision: int
    ) -> list[Float]:
        """
        Input counts must match the evaluator. Precision must be positive and
        fit the supported range; violations raise ValueError. Values outside
        the u32 argument range raise OverflowError during Python conversion.

        Evaluate one set of real inputs.

        A request for 32 decimal digits selects 106-bit double-float arithmetic and
        a request for 77 selects 256-bit Float256 arithmetic. These fixed precisions
        apply to inputs, constants and intermediate results. They cannot recover
        digits already lost in the inputs.

        Other precisions use arbitrary-precision arithmetic, which keeps input
        precision and uses `decimal_digit_precision` for constants. At 77 digits,
        evaluations with user callbacks, negative zero inputs or values outside
        the Float256 range also use this path.

        Examples
        --------
        Evaluate the function for a single input with 50 digits of precision:

        >>> from symbolica import *
        >>> ev = E('x^2').evaluator([S('x')])
        >>> print(ev.evaluate_with_prec([Decimal('1.234567890121223456789981273238947212312338947923')], 50))

        Yields `1.524157875318369274550121833760353508310334033629`

        Parameters
        ----------
        inputs: Sequence[Float | int | float | Decimal]
            The input values or batches to evaluate.
        decimal_digit_precision: int
            Positive decimal precision. Invalid precision or input counts raise ValueError.
        """

    def evaluate_complex(self, inputs: npt.ArrayLike) -> npt.NDArray[np.complex128]:
        """
        Evaluate the expression for multiple inputs and return the result.
        For best performance, use NumPy arrays with dtype `np.complex128` for input;
        results are returned as NumPy arrays when NumPy is installed and as nested
        Python lists otherwise.

        On the first call, the expression is JIT compiled using SymJIT.

        Examples
        --------
        Evaluate the function for three sets of inputs:

        >>> from symbolica import *
        >>> import numpy as np
        >>> ev = E('x * y + 2').evaluator([S('x'), S('y')])
        >>> print(ev.evaluate(np.array([1.+2j, 2., 3., 4., 5., 6.]).reshape((3, 2))))

        Yields`[[ 4.+4.j] [14.+0.j] [32.+0.j]]`

        Parameters
        ----------
        inputs: npt.ArrayLike
            The input values or batches to evaluate.
        """

    def evaluate_complex_with_prec(
        self,
        inputs: Sequence[ComplexFloat | Float | int | float | complex | Decimal | tuple[Float | int | float | Decimal, Float | int | float | Decimal]],
        decimal_digit_precision: int,
    ) -> list[ComplexFloat]:
        """
        Input counts must match the evaluator. Precision must be positive and
        fit the supported range; violations raise ValueError. Values outside
        the u32 argument range raise OverflowError during Python conversion.

        Evaluate one set of complex inputs.

        A request for 32 decimal digits selects 106-bit double-float arithmetic and
        a request for 77 selects 256-bit Float256 arithmetic. These fixed precisions
        apply to inputs, constants and intermediate results. They cannot recover
        digits already lost in the inputs.

        Other precisions use arbitrary-precision arithmetic, which keeps input
        precision and uses `decimal_digit_precision` for constants. At 77 digits,
        evaluations with user callbacks, negative zero inputs or values outside
        the Float256 range also use this path. Complex square roots, logarithms
        and general powers of intermediate results use arbitrary precision
        to preserve signed zeros on branch cuts.

        Examples
        --------
        Evaluate the function for a single input with 50 digits of precision:

        >>> from symbolica import *
        >>> ev = E('x^2').evaluator([S('x')])
        >>> print(ev.evaluate_complex_with_prec(
        >>>     [(Decimal('1.234567890121223456789981273238947212312338947923'), Decimal('3.434567890121223356789981273238947212312338947923'))], 50))

        Returns a list of ComplexFloat values. Use `to_decimal_tuple()` for Decimal components.

        Parameters
        ----------
        inputs: Sequence[ComplexFloat | Float | int | float | complex | Decimal | tuple[Float | int | float | Decimal, Float | int | float | Decimal]]
            The input values or batches to evaluate.
        decimal_digit_precision: int
            Positive decimal precision. Invalid precision or input counts raise ValueError.
        """

class CompiledRealEvaluator:
    """A compiled evaluator of an expression.

    An evaluator can be shared between threads: several threads can call `evaluate` on
    the same evaluator at the same time, without making copies. Each call takes its own
    evaluation buffer from a small pool that the evaluator keeps, while the loaded library
    is shared. `evaluate` releases the GIL while it evaluates a batch.
    """

    def __copy__(self) -> CompiledRealEvaluator:
        """
        Copy the evaluator. The copy shares the loaded library. Copies are not needed
        to evaluate from several threads, as an evaluator can be shared between threads.
        """

    def __deepcopy__(self, memo: Any) -> CompiledRealEvaluator:
        """
        Copy the evaluator. The copy shares the loaded library.
        """

    @classmethod
    def load(
        _cls,
        filename: str,
        function_name: str,
    ) -> CompiledRealEvaluator:
        """
        Load a compiled library, previously generated with `Evaluator.compile()`.
        Input and output dimensions are read from the library.
        Libraries generated before Symbolica 3.0 must be re-exported and recompiled.

        Parameters
        ----------
        filename: str
            The file path to load from or save to.
        function_name: str
            The exported symbol name of the compiled entry point.
        """

    def evaluate(self, inputs: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """
        Evaluate the expression for multiple inputs and return the result.
        For best performance, use NumPy arrays for input; results are returned as
        NumPy arrays when NumPy is installed and as nested Python lists otherwise.

        Parameters
        ----------
        inputs: npt.ArrayLike
            The input values or batches to evaluate.
        """

class CompiledComplexEvaluator:
    """A compiled evaluator of an expression.

    An evaluator can be shared between threads: several threads can call `evaluate` on
    the same evaluator at the same time, without making copies. Each call takes its own
    evaluation buffer from a small pool that the evaluator keeps, while the loaded library
    is shared. `evaluate` releases the GIL while it evaluates a batch.
    """

    def __copy__(self) -> CompiledComplexEvaluator:
        """
        Copy the evaluator. The copy shares the loaded library. Copies are not needed
        to evaluate from several threads, as an evaluator can be shared between threads.
        """

    def __deepcopy__(self, memo: Any) -> CompiledComplexEvaluator:
        """
        Copy the evaluator. The copy shares the loaded library.
        """

    @classmethod
    def load(
        _cls,
        filename: str,
        function_name: str,
    ) -> CompiledComplexEvaluator:
        """
        Load a compiled library, previously generated with `Evaluator.compile()`.
        Input and output dimensions are read from the library.
        Libraries generated before Symbolica 3.0 must be re-exported and recompiled.

        Parameters
        ----------
        filename: str
            The file path to load from or save to.
        function_name: str
            The exported symbol name of the compiled entry point.
        """

    def evaluate(self, inputs: npt.ArrayLike) -> npt.NDArray[np.complex128]:
        """
        Evaluate the expression for multiple inputs and return the result.
        For best performance, use NumPy arrays for input; results are returned as
        NumPy arrays when NumPy is installed and as nested Python lists otherwise.

        Parameters
        ----------
        inputs: npt.ArrayLike
            The input values or batches to evaluate.
        """

class CompiledSimdRealEvaluator:
    """A compiled evaluator of an expression that packs 4 double using SIMD.

    An evaluator can be shared between threads: several threads can call `evaluate` on
    the same evaluator at the same time, without making copies. Each call takes its own
    evaluation buffer from a small pool that the evaluator keeps, while the loaded library
    is shared. `evaluate` releases the GIL while it evaluates a batch.
    """

    def __copy__(self) -> CompiledSimdRealEvaluator:
        """
        Copy the evaluator. The copy shares the loaded library. Copies are not needed
        to evaluate from several threads, as an evaluator can be shared between threads.
        """

    def __deepcopy__(self, memo: Any) -> CompiledSimdRealEvaluator:
        """
        Copy the evaluator. The copy shares the loaded library.
        """

    @classmethod
    def load(
        _cls,
        filename: str,
        function_name: str,
    ) -> CompiledSimdRealEvaluator:
        """
        Load a compiled library, previously generated with `Evaluator.compile()`.
        Input and output dimensions are read from the library.
        Libraries generated before Symbolica 3.0 must be re-exported and recompiled.

        Parameters
        ----------
        filename: str
            The file path to load from or save to.
        function_name: str
            The exported symbol name of the compiled entry point.
        """

    def evaluate(self, inputs: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """
        Evaluate the expression for multiple inputs and return the result.
        For best performance, use NumPy arrays for input; results are returned as
        NumPy arrays when NumPy is installed and as nested Python lists otherwise.

        Parameters
        ----------
        inputs: npt.ArrayLike
            The input values or batches to evaluate.
        """

class CompiledSimdComplexEvaluator:
    """A compiled evaluator of an expression that packs 4 double using SIMD.

    An evaluator can be shared between threads: several threads can call `evaluate` on
    the same evaluator at the same time, without making copies. Each call takes its own
    evaluation buffer from a small pool that the evaluator keeps, while the loaded library
    is shared. `evaluate` releases the GIL while it evaluates a batch.
    """

    def __copy__(self) -> CompiledSimdComplexEvaluator:
        """
        Copy the evaluator. The copy shares the loaded library. Copies are not needed
        to evaluate from several threads, as an evaluator can be shared between threads.
        """

    def __deepcopy__(self, memo: Any) -> CompiledSimdComplexEvaluator:
        """
        Copy the evaluator. The copy shares the loaded library.
        """

    @classmethod
    def load(
        _cls,
        filename: str,
        function_name: str,
    ) -> CompiledSimdComplexEvaluator:
        """
        Load a compiled library, previously generated with `Evaluator.compile()`.
        Input and output dimensions are read from the library.
        Libraries generated before Symbolica 3.0 must be re-exported and recompiled.

        Parameters
        ----------
        filename: str
            The file path to load from or save to.
        function_name: str
            The exported symbol name of the compiled entry point.
        """

    def evaluate(self, inputs: npt.ArrayLike) -> npt.NDArray[np.complex128]:
        """
        Evaluate the expression for multiple inputs and return the result.
        For best performance, use NumPy arrays for input; results are returned as
        NumPy arrays when NumPy is installed and as nested Python lists otherwise.

        Parameters
        ----------
        inputs: npt.ArrayLike
            The input values or batches to evaluate.
        """

class CompiledCudaRealEvaluator:
    """A compiled evaluator of an expression that uses CUDA for GPU acceleration.

    An evaluator can be shared between threads. `evaluate` releases the GIL while it
    evaluates, but calls on the same evaluator run one at a time, as they use the device
    buffers of the evaluator. A copy made with `copy.copy` has its own device buffers, so
    that threads with their own copy can launch evaluations concurrently.
    """

    def __copy__(self) -> CompiledCudaRealEvaluator:
        """
        Copy the evaluator. The copy shares the loaded library but has its own device
        buffers, so that threads with their own copy can evaluate concurrently.
        """

    def __deepcopy__(self, memo: Any) -> CompiledCudaRealEvaluator:
        """
        Copy the evaluator. The copy shares the loaded library but has its own device
        buffers.
        """

    @classmethod
    def load(
        _cls,
        filename: str,
        function_name: str,
        number_of_evaluations: int,
        block_size: int = 512,
    ) -> CompiledCudaRealEvaluator:
        """
        Load a compiled library, previously generated with `Evaluator.compile()`.
        Input and output dimensions are read from the library.
        Libraries generated before Symbolica 3.0 must be re-exported and recompiled.

        Parameters
        ----------
        filename: str
            The file path to load from or save to.
        function_name: str
            The exported symbol name of the compiled entry point.
        number_of_evaluations: int
            The number of evaluations to batch per CUDA kernel launch.
        block_size: int
            The CUDA thread block size used by the compiled kernel.
        """

    def evaluate(self, inputs: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """
        Evaluate the expression for multiple inputs and return the result.
        For best performance, use NumPy arrays for input; results are returned as
        NumPy arrays when NumPy is installed and as nested Python lists otherwise.

        Parameters
        ----------
        inputs: npt.ArrayLike
            The input values or batches to evaluate.
        """

class CompiledCudaComplexEvaluator:
    """A compiled evaluator of an expression that uses CUDA for GPU acceleration.

    An evaluator can be shared between threads. `evaluate` releases the GIL while it
    evaluates, but calls on the same evaluator run one at a time, as they use the device
    buffers of the evaluator. A copy made with `copy.copy` has its own device buffers, so
    that threads with their own copy can launch evaluations concurrently.
    """

    def __copy__(self) -> CompiledCudaComplexEvaluator:
        """
        Copy the evaluator. The copy shares the loaded library but has its own device
        buffers, so that threads with their own copy can evaluate concurrently.
        """

    def __deepcopy__(self, memo: Any) -> CompiledCudaComplexEvaluator:
        """
        Copy the evaluator. The copy shares the loaded library but has its own device
        buffers.
        """

    @classmethod
    def load(
        _cls,
        filename: str,
        function_name: str,
        number_of_evaluations: int,
        block_size: int = 512,
    ) -> CompiledCudaComplexEvaluator:
        """
        Load a compiled library, previously generated with `Evaluator.compile()`.
        Input and output dimensions are read from the library.
        Libraries generated before Symbolica 3.0 must be re-exported and recompiled.

        Parameters
        ----------
        filename: str
            The file path to load from or save to.
        function_name: str
            The exported symbol name of the compiled entry point.
        number_of_evaluations: int
            The number of evaluations to batch per CUDA kernel launch.
        block_size: int
            The CUDA thread block size used by the compiled kernel.
        """

    def evaluate(self, inputs: npt.ArrayLike) -> npt.NDArray[np.complex128]:
        """
        Evaluate the expression for multiple inputs and return the result.
        For best performance, use NumPy arrays for input; results are returned as
        NumPy arrays when NumPy is installed and as nested Python lists otherwise.

        Parameters
        ----------
        inputs: npt.ArrayLike
            The input values or batches to evaluate.
        """

class NumericalIntegrator:
    """A numerical integrator for high-dimensional integrals.

    Threads
    -------
    Do not share an integrator between threads: using it from several threads at the
    same time can raise a `RuntimeError` saying that it is already borrowed. Give each
    thread its own copy, made with `copy.copy`, and combine their training samples
    with `merge`.
    """

    def __copy__(self) -> NumericalIntegrator:
        """
        Copy the grid without any unprocessed samples.
        """

    def __deepcopy__(self, memo: Any) -> NumericalIntegrator:
        """
        Deep copy the integration grid, including unprocessed samples.
        """

    @classmethod
    def continuous(
        _cls,
        n_dims: int,
        n_bins: int = 128,
        min_samples_for_update: int = 100,
        bin_number_evolution: Sequence[int] | None = None,
        train_on_avg: bool = False,
        min_probability_density: float = 0.0,
    ) -> NumericalIntegrator:
        """
        Create a new continuous grid for the numerical integrator.

        Parameters
        ----------
        n_dims: int
            The number of continuous integration dimensions.
        n_bins: int
            The number of bins per continuous dimension.
        min_samples_for_update: int
            The minimum number of samples to accumulate before updating the grid.
        bin_number_evolution: Sequence[int] | None
            An optional schedule that changes the number of bins during training.
        train_on_avg: bool
            Whether integrator training should use average sample values.
        min_probability_density: float
            The uniform probability-density floor for the joint continuous grid.
            A positive value bounds the continuous inverse density by its reciprocal.
            Zero disables the safeguard.
        """

    @classmethod
    def discrete(
        _cls,
        bins: Sequence[NumericalIntegrator | None],
        max_prob_ratio: float = 100.0,
        train_on_avg: bool = False,
    ) -> NumericalIntegrator:
        """
        Create a new discrete grid for the numerical integrator. Each
        bin can have a sub-grid.

        Examples
        --------
        >>> def integrand(samples: list[Sample]):
        >>>     res = []
        >>>     for sample in samples:
        >>>         if sample.d[0] == 0:
        >>>             res.append(sample.c[0]**2)
        >>>         else:
        >>>             res.append(sample.c[0]**1/2)
        >>>     return res
        >>>
        >>> integrator = NumericalIntegrator.discrete(
        >>>     [NumericalIntegrator.continuous(1), NumericalIntegrator.continuous(1)])
        >>> integrator.integrate(integrand, True, 10, 10000)

        Parameters
        ----------
        bins: Sequence[NumericalIntegrator | None]
            The optional subgrid assigned to each discrete bin.
        max_prob_ratio: float
            The maximum probability ratio allowed between bins.
        train_on_avg: bool
            Whether integrator training should use average sample values.
        """

    @classmethod
    def uniform(
        _cls,
        bins: Sequence[int],
        continuous_subgrid: NumericalIntegrator,
    ) -> NumericalIntegrator:
        """
        Create a new uniform layered grid for the numerical integrator.
        `len(bins)` specifies the number of discrete layers, and each entry in `bins` specifies the number of bins in that layer.
        Each discrete bin has equal probability.

        Examples
        --------
        >>> def integrand(samples: Sequence[Sample]) -> list[float]:
        >>>     res = []
        >>>     for sample in samples:
        >>>         if sample.d[0] == 0:
        >>>             res.append(sample.c[0]**2)
        >>>         else:
        >>>             res.append(sample.c[0]**3)
        >>>     return res
        >>>
        >>>
        >>> integrator = NumericalIntegrator.uniform(
        >>>     [2], NumericalIntegrator.continuous(1))
        >>> integrator.integrate(integrand, min_error=1e-3)

        Parameters
        ----------
        bins: Sequence[int]
            The number of bins in each discrete layer.
        continuous_subgrid: NumericalIntegrator
            The continuous subgrid attached beneath the discrete layers.
        """

    @classmethod
    def rng(_cls, seed: int, stream_id: int) -> RandomNumberGenerator:
        """
        Create a new random number generator, suitable for use with the integrator.
        Each thread of instance of the integrator should have its own random number generator,
        that is initialized with the same seed but with a different stream id.

        Parameters
        ----------
        seed: int
            The seed used to initialize the random number generator.
        stream_id: int
            The stream identifier for the random number generator.
        """

    @classmethod
    def import_grid(_cls, grid: bytes) -> NumericalIntegrator:
        """
        Import an exported grid from another thread or machine.
        Use `export_grid` to export the grid.

        Parameters
        ----------
        grid: bytes
            The serialized integration grid to import.
        """

    def export_grid(
        self,
        export_samples: bool = True,
    ) -> bytes:
        """
        Export the grid, so that it can be sent to another thread or machine.
        If you are exporting your main grid, make sure to set `export_samples` to `False` to avoid copying unprocessed samples.

        Use `import_grid` to load the grid.

        Parameters
        ----------
        export_samples: bool
            Whether pending samples should be included in the exported grid.
        """

    def get_live_estimate(
        self,
    ) -> tuple[float, float, float, float, float, int]:
        """
        Get the estamate of the average, error, chi-squared, maximum negative and positive evaluations, and the number of processed samples
        for the current iteration, including the points submitted in the current iteration.
        """

    def probe(self, probe: Probe) -> float:
        """
        Probe the Jacobian weight for a region in the grid.

        Parameters
        ----------
        probe: Probe
            The probe that identifies the region of interest.
        """

    def sample(self, num_samples: int, rng: RandomNumberGenerator) -> list[Sample]:
        """
        Sample `num_samples` points from the grid using the random number generator
        `rng`. See `rng()` for how to create a random number generator.

        Parameters
        ----------
        num_samples: int
            The number of samples to draw.
        rng: RandomNumberGenerator
            The random number generator used to draw the samples.
        """

    def merge(self, other: NumericalIntegrator) -> None:
        """
        Add the accumulated training samples from the grid `other` to the current grid.
        The grid structure of `self` and `other` must be equivalent.

        Parameters
        ----------
        other: NumericalIntegrator
            The other operand to combine or compare with.
        """

    def add_training_samples(
        self, samples: Sequence[Sample], evals: Sequence[float]
    ) -> None:
        """
        Add the samples and their corresponding function evaluations to the grid.
        Call `update` after to update the grid and to obtain the new expected value for the integral.

        Parameters
        ----------
        samples: Sequence[Sample]
            The samples to add or process.
        evals: Sequence[float]
            The function evaluations associated with the samples.
        """

    def update(
        self, discrete_learning_rate: float, continous_learning_rate: float
    ) -> tuple[float, float, float]:
        """
        Update the grid using the `discrete_learning_rate` and `continuous_learning_rate`.
        Examples
        --------
        >>> from symbolica import NumericalIntegrator, Sample
        >>>
        >>> def integrand(samples: list[Sample]):
        >>>     res = []
        >>>     for sample in samples:
        >>>         res.append(sample.c[0]**2+sample.c[1]**2)
        >>>     return res
        >>>
        >>> integrator = NumericalIntegrator.continuous(2)
        >>> for i in range(10):
        >>>     samples = integrator.sample(10000 + i * 1000)
        >>>     res = integrand(samples)
        >>>     integrator.add_training_samples(samples, res)
        >>>     avg, err, chi_sq = integrator.update(1.5, 1.5)
        >>>     print('Iteration {}: {:.6} +- {:.6}, chi={:.6}'.format(i+1, avg, err, chi_sq))

        Parameters
        ----------
        discrete_learning_rate: float
            The learning rate for discrete layers.
        continous_learning_rate: float
            The learning rate for continuous layers.
        """

    def integrate(
        self,
        integrand: Callable[[Sequence[Sample]], list[float]],
        max_n_iter: int = 10000000,
        min_error: float = 0.01,
        n_samples_per_iter: int = 10000,
        seed: int = 0,
        show_stats: bool = True,
    ) -> tuple[float, float, float]:
        """
        Integrate the function `integrand` that maps a list of `Sample`s to a list of `float`s.
        The return value is the average, the statistical error, and chi-squared of the integral.

        With `show_stats=True`, intermediate statistics will be printed. `max_n_iter` determines the number
        of iterations and `n_samples_per_iter` determine the number of samples per iteration. This is
        the same amount of samples that the integrand function will be called with.

        For more flexibility, use `sample`, `add_training_samples` and `update`. See `update` for an example.

        Examples
        --------
        >>> from symbolica import NumericalIntegrator, Sample
        >>>
        >>> def integrand(samples: list[Sample]):
        >>>     res = []
        >>>     for sample in samples:
        >>>         res.append(sample.c[0]**2+sample.c[1]**2)
        >>>     return res
        >>>
        >>> avg, err = NumericalIntegrator.continuous(2).integrate(integrand, True, 10, 100000)
        >>> print('Result: {} +- {}'.format(avg, err))

        Parameters
        ----------
        integrand: Callable[[Sequence[Sample]], list[float]]
            The function to integrate.
        max_n_iter: int
            The maximum number of integration iterations.
        min_error: float
            The target statistical error.
        n_samples_per_iter: int
            The number of samples drawn per integration iteration.
        seed: int
            The seed used to initialize the random number generator.
        show_stats: bool
            Whether intermediate integration statistics should be shown.
        """

class Sample:
    """A sample from the Symbolica integrator. It could consist of discrete layers,
    accessible with `d` (empty when there are not discrete layers), and the final continuous layer `c` if it is present."""

    """ The weights the integrator assigned to this sample point, given in descending order:
    first the discrete layer weights and then the continuous layer weight."""
    weights: list[float]
    d: list[int]
    """ A sample point per (nested) discrete layer. Empty if not present."""
    c: list[float]
    """ A sample in the continuous layer. Empty if not present."""

class Probe:
    """A probe that is used to access the Jacobian weight of a point or region
    of interest.

    For continuous probes, `None` skips that dimension and includes the full
    range of the dimension (Jacobian weight of 1).

    For discrete probes, the first vector specifies a path through nested
    discrete grids, and the second vector specifies the final continuous probe.
    The path may stop before the full grid depth, in which case the remaining
    sub-Jacobian weight is 1 and the continuous probe must be empty.

    For uniform probes, `None` in the discrete indices skips that discrete
    dimension and includes its full range (Jacobian weight of 1)."""

    d: list[int]
    """ A sample point per (nested) discrete layer. Empty if not present."""
    c: list[float | None]
    """ A sample in the continuous layer. Empty if not present."""
    u: list[int | None]
    """ A sample in the uniform layer. Empty if not present."""

    @classmethod
    def discrete(_cls, d: list[int], c: list[float | None] | None = None) -> Probe:
        """
        Create a probe with the given discrete indices and optional continuous sample.
        The discrete indices are allowed to be less deep than the grid depth.

        Parameters
        ----------
        d: list[int]
            The discrete probe indices for each nested discrete layer.
        c: list[float | None] | None
            The continuous probe coordinates; use `None` to include the full range of a dimension.
        """

    @classmethod
    def continuous(_cls, c: list[float | None]) -> Probe:
        """
        Create a probe with the given continuous sample. Entering `None` skips that dimension and includes the full
        range of the dimension (Jacobian weight of 1).

        Parameters
        ----------
        c: list[float | None]
            The continuous probe coordinates; use `None` to include the full range of a dimension.
        """

    @classmethod
    def uniform(
        _cls, u: list[int | None], c: list[float | None] | None = None
    ) -> Probe:
        """
        Create a probe with the given uniform indices and optional continuous sample.
        Entering `None` skips that dimension and includes the full
        range of the dimension (Jacobian weight of 1).

        Parameters
        ----------
        u: list[int | None]
            The uniform discrete probe indices; use `None` to include the full range of a layer.
        c: list[float | None] | None
            The continuous probe coordinates; use `None` to include the full range of a dimension.
        """

class RandomNumberGenerator:
    """A reproducible, fast, non-cryptographic random number generator suitable for parallel Monte Carlo simulations.
    A `seed` has to be set, which can be any `u64` number (small numbers work just as well as large numbers).

    Each thread or instance generating samples should use the same `seed` but a different `stream_id`,
    which is an instance counter starting at 0.

    Threads
    -------
    Do not share a generator between threads: using it from several threads at the same
    time can raise a `RuntimeError` saying that it is already borrowed."""

    def __new__(_cls, seed: int, stream_id: int):
        """
        Create a new random number generator with a given `seed` and `stream_id`. For parallel runs,
        each thread or instance generating samples should use the same `seed` but a different `stream_id`.

        Parameters
        ----------
        seed: int
            The seed used to initialize the random number generator.
        stream_id: int
            The stream identifier for the random number generator.
        """

    def __copy__(self) -> RandomNumberGenerator:
        """
        Copy the random number generator, so that the copy will generate the same sequence of random numbers.
        """

    def __deepcopy__(self, memo: Any) -> RandomNumberGenerator:
        """
        Deep copy this object.
        """

    def next(self) -> int:
        """
        Generate the next random unsigned 64-bit integer in the sequence.
        """

    def next_float(self) -> float:
        """
        Generate the next random floating-point number in the sequence, uniformly distributed in the range [0, 1).
        """

    @classmethod
    def load(_cls, state: bytes) -> RandomNumberGenerator:
        """
        Import a random number generator from a previously exported state. The state should be a bytes object of length 32.

        Parameters
        ----------
        state: bytes
            The serialized state to load.
        """

    def save(self) -> bytes:
        """
        Export the random number generator state as a bytes object of length 32, which can be imported again to restore the state.
        """

class HalfEdge:
    """A half-edge in a graph that connects to one vertex, consisting of a direction (or `None` if undirected) and edge data."""

    def __new__(_cls, data: Expression | int, direction: bool | None = None):
        """
        Create a new half-edge. The `data` can be any expression, and the `direction` can be `True` (outgoing),
        `False` (incoming) or `None` (undirected).

        Parameters
        ----------
        data: Expression | int
            The data to associate with the object.
        direction: bool | None
            The direction of the edge or half-edge.
        """

    def flip(self) -> HalfEdge:
        """
        Return a new half-edge with the direction flipped (if it has a direction).
        """

    def direction(self) -> bool | None:
        """
        Get the direction of the half-edge. `True` means outgoing, `False` means incoming, and `None` means undirected.
        """

    def data(self) -> Expression:
        """
        Get the data of the half-edge.
        """

class Graph:
    """A graph that supported directional edges, parallel edges, self-edges and expression data on the nodes and edges.

    Warning: modifying the graph if it is contained in a `dict` or `set` will invalidate the hash.
    """

    def __new__(_cls):
        """
        Create a new empty graph.
        """

    def __str__(self) -> str:
        """
        Print the graph in a human-readable format.
        """

    def _repr_html_(self) -> str:
        """
        Convert the graph into an HTML Mermaid representation.
        """

    def __hash__(self) -> int:
        """
        Hash the graph.
        """

    def __copy__(self) -> Graph:
        """
        Copy the graph.
        """

    def __deepcopy__(self, memo: Any) -> Graph:
        """
        Deep copy this object.
        """

    def __len__(self) -> int:
        """
        Get the number of nodes in the graph.
        """

    def __eq__(self, other: object) -> bool:
        """
        Compare two graphs.

        Parameters
        ----------
        other: Graph
            The other operand to combine or compare with.
        """

    def __ne__(self, other: object) -> bool:
        """
        Compare two graphs.

        Parameters
        ----------
        other: Graph
            The other operand to combine or compare with.
        """

    def __getitem__(self, idx: int) -> tuple[Sequence[int], Expression]:
        """
        Get the `idx`th node, consisting of the edge indices and the data.

        Parameters
        ----------
        idx: int
            The zero-based index to access.
        """

    @classmethod
    def generate(
        _cls,
        external_edges: Sequence[tuple[Expression | int, HalfEdge]],
        vertex_signatures: Sequence[Sequence[HalfEdge]],
        max_vertices: int | None = None,
        max_loops: int | None = None,
        max_bridges: int | None = None,
        allow_self_loops: bool = False,
        allow_zero_flow_edges: bool = False,
        filter_fn: Callable[[Graph, int], bool] | None = None,
        progress_fn: Callable[[Graph], bool] | None = None,
    ) -> dict[Graph, Expression]:
        """
        Generate all connected graphs with `external_edges` half-edges and the given allowed list
        of vertex connections. The vertex signatures are given in terms of an edge direction (or `None` if
        there is no direction) and edge data.

        Returns the canonical form of the graph and the size of its automorphism group (including edge permutations).
        If `KeyboardInterrupt` is triggered during the generation, the generation will stop and will yield the currently generated
        graphs.

        Examples
        --------
        >>> from symbolica import *
        >>> g, q = HalfEdge(S("g")), HalfEdge(S("q"), True)
        >>> graphs = Graph.generate(
        >>>     [(1, g), (2, g)],
        >>>     [[g, g, g], [g, g, g, g], [q.flip(), q, g]],
        >>>     max_loops=2,
        >>> )
        >>> for (g, sym) in graphs.items():
        >>>     print(f'Symmetry factor = 1/{sym}:')
        >>>     print(g.to_dot())

        generates all connected graphs up to 2 loops with the specified vertices.

        Parameters
        ----------
        external_edges: Sequence[tuple[Expression | int, HalfEdge]]
            The external edges, consisting of a tuple of the node data and a tuple of the edge direction and edge data.
            If the node data is the same, flip symmetries will be recognized.
        vertex_signatures: Sequence[Sequence[HalfEdge]]
            The allowed connections for each vertex.
        max_vertices: int, optional
            The maximum number of vertices in the graph.
        max_loops: int, optional
            The maximum number of loops in the graph.
        max_bridges: int, optional
            The maximum number of bridges in the graph.
        allow_self_loops: bool, optional
            Whether self-edges are allowed.
        allow_zero_flow_edges: bool, optional
            Whether bridges that do not need to be crossed to connect external vertices are allowed.
        filter_fn: Callable[[Graph, int], bool] | None, optional
            Set a filter function that is called during the graph generation.
            The first argument is the graph `g` and the second argument the vertex count `n`
            that specifies that the first `n` vertices are completed (no new edges will) be
            assigned to them. The filter function should return `true` if the current
            incomplete graph is allowed, else it should return `false` and the graph is discarded.
        progress_fn: Callable[[Graph], bool] | None, optional
            Set a progress function that is called every time a new unique graph is created.
            The argument is the currently generated graph.
            If the function returns `false`, the generation is aborted and the currently
            generated graphs are returned.
        """

    def to_dot(self) -> str:
        """
        Convert the graph to a graphviz dot string.
        """

    def to_mermaid(self) -> str:
        """
        Convert the graph to a mermaid string.
        """

    def num_nodes(self) -> int:
        """
        Get the number of nodes in the graph.
        """

    def num_edges(self) -> int:
        """
        Get the number of edges in the graph.
        """

    def num_loops(self) -> int:
        """
        Get the number of loops in the graph.
        """

    def node(self, idx: int) -> tuple[Sequence[int], Expression]:
        """
        Get the `idx`th node, consisting of the edge indices and the data.

        Parameters
        ----------
        idx: int
            The zero-based index to access.
        """

    def nodes(self) -> list[tuple[Sequence[int], Expression]]:
        """
        Get all nodes, consisting of the edge indices and the data.
        """

    def edge(self, idx: int) -> tuple[int, int, bool, Expression]:
        """
        Get the `idx`th edge, consisting of the the source vertex, target vertex, whether the edge is directed, and the data.

        Parameters
        ----------
        idx: int
            The zero-based index to access.
        """

    def edges(self) -> list[tuple[int, int, bool, Expression]]:
        """
        Get all edges, consisting of the the source vertex, target vertex, whether the edge is directed, and the data.
        """

    def add_node(self, data: Expression | int | None = None) -> int:
        """
        Add a node with data `data` to the graph, returning the index of the node.
        The default data is the number 0.

        Parameters
        ----------
        data: Expression | int | None
            The data to associate with the object.
        """

    def add_edge(
        self,
        source: int,
        target: int,
        directed: bool = False,
        data: Expression | int | None = None,
    ) -> int:
        """
        Add an edge between the `source` and `target` nodes, returning the index of the edge.

        Optionally, the edge can be set as directed. The default data is the number 0.

        Parameters
        ----------
        source: int
            The source node index.
        target: int
            The target node index.
        directed: bool
            Whether the edge is directed.
        data: Expression | int | None
            The data to associate with the object.
        """

    def set_node_data(self, index: int, data: Expression | int) -> Expression:
        """
        Set the data of the node at index `index`, returning the old data.

        Parameters
        ----------
        index: int
            The index of the node whose data should be replaced.
        data: Expression | int
            The data to associate with the object.
        """

    def set_edge_data(self, index: int, data: Expression | int) -> Expression:
        """
        Set the data of the edge at index `index`, returning the old data.

        Parameters
        ----------
        index: int
            The index of the edge whose data should be replaced.
        data: Expression | int
            The data to associate with the object.
        """

    def set_directed(self, index: int, directed: bool) -> bool:
        """
        Set the directed status of the edge at index `index`, returning the old value.

        Parameters
        ----------
        index: int
            The index of the edge whose direction flag should be changed.
        directed: bool
            Whether the edge is directed.
        """

    def canonize(self) -> tuple[Graph, Sequence[int], Expression, Sequence[int]]:
        """
        Write the graph in a canonical form. Returns the canonized graph, the vertex map, the automorphism group size, and the orbit.
        """

    def canonize_edges(self) -> None:
        """
        Sort and relabel the edges of the graph, keeping the vertices fixed.
        """

    def is_isomorphic(self, other: Graph) -> bool:
        """
        Check if the graph is isomorphic to another graph.

        Parameters
        ----------
        other: Graph
            The other operand to combine or compare with.
        """

class Integer:
    """Number-theoretic operations on Python integers, including factoring and primality testing."""

    @classmethod
    def prime_iter(_cls, start: int = 1) -> Iterator[int]:
        """
        Create an iterator over all 64-bit prime numbers starting from `start`.

        Parameters
        ----------
        start: int
            The starting index or value.
        """

    @classmethod
    def is_prime(_cls, n: int, k: int = 24) -> bool:
        """
        Check if the number `n` is a prime number, using the Miller-Rabin primality test.

        Parameters
        ----------
        n: int
            The integer to test for primality.
        k: int
            The number of iterations to perform in the Miller-Rabin test.
        """

    @classmethod
    def factor(_cls, n: int) -> Sequence[tuple[int, int]]:
        """
        Factor the number `n` into its prime factors and return a list of tuples `(p, e)` where `p` is a prime factor and `e` is its exponent.

        Parameters
        ----------
        n: int
            The integer to factor.
        """

    @classmethod
    def totient(_cls, n: int) -> int:
        """
        Compute the Euler totient function of the number `n`, i.e., the number of integers less than `n` that are coprime to `n`.

        Parameters
        ----------
        n: int
            The integer whose Euler totient should be computed.
        """

    @classmethod
    def gcd(_cls, a: int, b: int) -> int:
        """
        Compute the greatest common divisor of the numbers `a` and `b`.

        Parameters
        ----------
        a: int
            The first integer.
        b: int
            The second integer.
        """

    @classmethod
    def lcm(_cls, a: int, b: int) -> int:
        """
        Compute the least common multiple of the numbers `a` and `b`.

        Parameters
        ----------
        a: int
            The first integer.
        b: int
            The second integer.
        """

    @classmethod
    def extended_gcd(_cls, a: int, b: int) -> tuple[int, int, int]:
        """
        Compute the greatest common divisor of the numbers `a` and `b` and the Bézout coefficients.

        Parameters
        ----------
        a: int
            The first integer.
        b: int
            The second integer.
        """

    @classmethod
    def chinese_remainder(_cls, n1: int, m1: int, n2: int, m2: int) -> int:
        """
        Solve the Chinese remainder theorem for the equations:
        `x = n1 mod m1` and `x = n2 mod m2`.

        Parameters
        ----------
        n1: int
            The first residue.
        m1: int
            The modulus for the first congruence.
        n2: int
            The second residue.
        m2: int
            The modulus for the second congruence.
        """

    @classmethod
    def solve_integer_relation(
        _cls,
        x: Sequence[Float | int | float | str | Decimal],
        tolerance: Float | int | float | str | Decimal,
        max_iter: int = 1000,
        max_coeff: int | None = None,
        gamma: Float | int | float | str | Decimal | None = None,
    ) -> list[int]:
        """
        Use the PSLQ algorithm to find a vector of integers `a` that satisfies `a.x = 0`,
        where every element of `a` is less than `max_coeff`, using a specified tolerance and number
        of iterations. The parameter `gamma` must be more than or equal to `2/sqrt(3)`.

        Examples
        --------
        Solve a `32.0177=b*pi+c*e` where `b` and `c` are integers:

        >>> r = Integer.solve_integer_relation([-32.0177, 3.1416, 2.7183], 1e-5, max_iter=100)
        >>> print(r)  # [1,5,6]
        Parameters
        ----------
        x: Sequence[Float | int | float | str | Decimal]
            The numeric vector for which an integer relation is sought.
        tolerance: Float | int | float | str | Decimal
            The tolerance used to accept an integer relation.
        max_iter: int
            Maximum number of PSLQ iterations (default 1000).
        max_coeff: int | None
            The maximum coefficient size to consider.
        gamma: Float | int | float | str | Decimal | None
            The PSLQ gamma parameter controlling the reduction strategy.
        """
