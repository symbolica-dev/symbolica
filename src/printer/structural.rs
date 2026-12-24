//! Print values and ring elements with a custom printer.
use crate::domains::{
    Ring, SelfRing, WrappedRingElement,
    finite_field::{FiniteField, FiniteFieldCore, FiniteFieldWorkspace, Zp64Lanes},
    float::{
        Complex, DoubleFloat, ErrorPropagatingFloat, F64, FixedFloat, Float, FloatField, Scalar,
    },
    integer::MultiPrecisionIntegerRing,
};
use std::{borrow::Borrow, fmt};

/// How to write integers that exceed the range of `i128`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum IntegerFormat {
    /// Write the integer in base ten.
    #[default]
    Decimal,
    /// Write large integers in hexadecimal with a leading `#`. Smaller
    /// integers still use decimal notation.
    HexLarge,
}

/// Control the precision and notation of numbers in the output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[must_use]
#[non_exhaustive]
pub struct NumberOptions {
    /// Display precision for floating-point numbers. Use `None` for the available precision.
    pub precision: Option<usize>,
    /// Include the tracked precision of floating-point coefficients.
    pub print_precision: bool,
    /// Write floating-point literals that preserve their values, precisions and error estimates.
    pub lossless_floats: bool,
    /// Use signed representatives for finite field elements, for example `-1` for `6` modulo 7.
    pub symmetric_finite_field: bool,
    /// Optional separator between groups of three digits.
    pub thousands_separator: Option<char>,
    /// Decimal or hexadecimal notation for large integers.
    pub integer_format: IntegerFormat,
}

impl NumberOptions {
    /// Start with the available precision and decimal integers without digit separators.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the display precision for floats. Pass `None` to use the available precision.
    pub fn precision(mut self, digits: impl Into<Option<usize>>) -> Self {
        self.precision = digits.into();
        self
    }

    /// Include the tracked precision of floating-point coefficients.
    pub fn print_precision(mut self, enabled: bool) -> Self {
        self.print_precision = enabled;
        self
    }

    /// Preserve floating-point values, precisions and error estimates in literals.
    pub fn lossless_floats(mut self, enabled: bool) -> Self {
        self.lossless_floats = enabled;
        self
    }

    /// Use signed representatives, for example `-1` for `6` modulo 7.
    pub fn symmetric_finite_field(mut self, enabled: bool) -> Self {
        self.symmetric_finite_field = enabled;
        self
    }

    /// Separate groups of three digits. Pass `None` to remove the separator.
    pub fn thousands_separator(mut self, separator: impl Into<Option<char>>) -> Self {
        self.thousands_separator = separator.into();
        self
    }

    /// Write decimal digits, grouping from the units place.
    pub fn write_digits(&self, digits: &str, out: &mut (impl fmt::Write + ?Sized)) -> fmt::Result {
        let Some(separator) = self.thousands_separator else {
            return out.write_str(digits);
        };
        if !digits.is_ascii() || digits.is_empty() {
            return out.write_str(digits);
        }
        let (first, rest) = digits.split_at((digits.len() - 1) % 3 + 1);
        out.write_str(first)?;
        for group in rest.as_bytes().chunks_exact(3) {
            out.write_char(separator)?;
            out.write_str(std::str::from_utf8(group).unwrap())?;
        }
        Ok(())
    }

    /// Choose decimal or hexadecimal notation for large integers.
    pub fn integer_format(mut self, format: IntegerFormat) -> Self {
        self.integer_format = format;
        self
    }
}

/// How a number appears in a sum or product.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NumberState {
    /// Include a leading sign, even for a positive value.
    pub signed: bool,
    /// Print only the sign for a coefficient of 1 or −1.
    pub suppress_one: bool,
}

impl NumberState {
    pub(crate) fn write_unit(
        self,
        negative: bool,
        out: &mut (impl fmt::Write + ?Sized),
    ) -> Result<Printed<()>, fmt::Error> {
        if negative {
            out.write_char('-')?;
        } else if self.signed {
            out.write_char('+')?;
        }
        Ok(Printed {
            part: (),
            suppressed_unit: true,
        })
    }
}

impl From<super::legacy::PrintState> for NumberState {
    fn from(state: super::legacy::PrintState) -> Self {
        Self {
            signed: state.in_sum,
            suppress_one: state.suppress_one,
        }
    }
}

/// The result of printing one value, including whether to omit a multiplication sign.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Printed<T> {
    /// The formatted value, or `()` if the printer wrote it directly to a destination.
    pub part: T,
    /// The printer omitted a coefficient of `1` or printed only the sign of `-1`.
    /// Write the next factor directly, as in `x` or `-x`.
    pub suppressed_unit: bool,
}

impl<T> Printed<T> {
    /// Return a value whose next factor needs the usual multiplication separator.
    pub fn shown(part: T) -> Self {
        Self {
            part,
            suppressed_unit: false,
        }
    }
}

/// A value printed by `P`, or the error that stopped printing.
pub type PrintResult<P> = Result<Printed<<P as Printer>::Part>, <P as Printer>::Error>;

/// Placement and notation of a numeric literal in a larger expression.
#[derive(Clone, Copy, Default)]
pub struct NumberLayout {
    /// Use parentheses around sums, as in `(a+b)*x`.
    pub group_sum: bool,
    /// Use parentheses around products, as in `(b*i)^x`.
    pub group_product: bool,
    /// Include terminal highlighting on the imaginary unit.
    pub color: bool,
}

/// Choose how a printer emits numeric values. Composite values implement
/// [`Printable`] or [`PrintableRing`] and print their children with the same printer.
pub trait Printer: Sized {
    /// The output of printing one value. Use `()` when writing directly to a destination.
    type Part;
    /// An error that stops printing.
    type Error;

    /// Select the notation for scientific exponents in numeric literals.
    fn number_mode(&self) -> super::PrintMode {
        super::PrintMode::Symbolica
    }

    /// Choose the grouping and highlighting of compound numeric literals.
    fn number_layout(&self) -> NumberLayout {
        NumberLayout::default()
    }

    /// Write a numeric literal using the current precision, sign and unit conventions.
    fn write_number(
        &mut self,
        write: impl FnOnce(
            &NumberOptions,
            NumberState,
            &mut dyn fmt::Write,
        ) -> Result<Printed<()>, fmt::Error>,
    ) -> PrintResult<Self>;

    /// Print a value using its ring, for example a residue modulo a prime.
    fn scalar<R: Ring>(&mut self, ring: &R, value: &R::Element) -> PrintResult<Self>;

    /// Print a number that can be formatted on its own.
    fn number<T: SelfRing>(&mut self, value: &T) -> PrintResult<Self>;
}

/// Implement this trait for a value that can be printed on its own.
/// For values that need a separate ring, implement [`PrintableRing`] on the ring.
pub trait Printable<P: Printer> {
    /// Print this value with `printer`, using it for any nested values as well.
    fn print_to(&self, printer: &mut P) -> PrintResult<P>;
}

/// Implement this trait on a ring to print its elements with `P`.
///
/// For scalar elements, the default method calls [`Printer::scalar`]. For
/// composite elements, use the supplied printer to format the parts. If an
/// element simply wraps a coefficient, return the coefficient's [`PrintResult`]
/// unchanged so that `1` prints on its own but `1*x` prints as `x`.
pub trait PrintableRing<P: Printer>: Ring {
    /// Print `value` as an element of this ring.
    fn print_element(&self, value: &Self::Element, printer: &mut P) -> PrintResult<P> {
        printer.scalar(self, value)
    }
}

impl<P: Printer> PrintableRing<P> for MultiPrecisionIntegerRing {
    fn print_element(&self, value: &Self::Element, p: &mut P) -> PrintResult<P> {
        p.write_number(|_, state, out| self.write_element(value, state, out))
    }
}
impl<P: Printer, T: FiniteFieldWorkspace> PrintableRing<P> for FiniteField<T>
where
    Self: FiniteFieldCore<T>,
{
    fn print_element(&self, value: &Self::Element, p: &mut P) -> PrintResult<P> {
        p.write_number(|opts, state, out| {
            self.representative(value, opts.symmetric_finite_field)
                .write_integer(opts, state, out)
        })
    }
}
impl<P: Printer, const N: usize> PrintableRing<P> for Zp64Lanes<N> {
    fn print_element(&self, value: &Self::Element, p: &mut P) -> PrintResult<P> {
        p.write_number(|opts, state, out| self.write_element(value, opts, state, out))
    }
}
impl<P: Printer, T: Scalar> PrintableRing<P> for FloatField<T>
where
    Self: Ring<Element = T>,
{
    fn print_element(&self, value: &T, p: &mut P) -> PrintResult<P> {
        let mode = p.number_mode();
        p.write_number(|opts, state, out| opts.write_float(value, mode, state, out))
    }
}

macro_rules! printable_complex {
    ($($ty:ty),*) => {$(
        impl<P: Printer> Printable<P> for $ty {
            fn print_to(&self, p: &mut P) -> PrintResult<P> {
                let mode = p.number_mode();
                let layout = p.number_layout();
                p.write_number(|opts, state, out| self.write_complex(opts, mode, layout, state, out))
            }
        }
    )*};
}
printable_complex!(Complex<Float>, Complex<ErrorPropagatingFloat<Float>>);

impl<P: Printer> Printable<P> for Float {
    fn print_to(&self, p: &mut P) -> PrintResult<P> {
        let mode = p.number_mode();
        p.write_number(|opts, state, out| opts.write_float(self, mode, state, out))
    }
}

impl<P: Printer> Printable<P> for F64 {
    fn print_to(&self, p: &mut P) -> PrintResult<P> {
        let mode = p.number_mode();
        p.write_number(|opts, state, out| opts.write_float(self, mode, state, out))
    }
}

impl<P: Printer, const N: usize> Printable<P> for FixedFloat<N> {
    fn print_to(&self, p: &mut P) -> PrintResult<P> {
        self.to_float().print_to(p)
    }
}

impl<P: Printer> Printable<P> for DoubleFloat {
    fn print_to(&self, p: &mut P) -> PrintResult<P> {
        Float::from(*self).print_to(p)
    }
}

impl<P: Printer, R: PrintableRing<P>, C: Clone + Borrow<R>> Printable<P>
    for WrappedRingElement<R, C>
{
    fn print_to(&self, p: &mut P) -> PrintResult<P> {
        self.ring.borrow().print_element(self, p)
    }
}

impl From<&super::legacy::PrintOptions> for IntegerFormat {
    fn from(opts: &super::legacy::PrintOptions) -> Self {
        if opts.explicit_rational_polynomial {
            Self::HexLarge
        } else {
            Self::Decimal
        }
    }
}

impl From<&super::legacy::PrintOptions> for NumberOptions {
    fn from(old: &super::legacy::PrintOptions) -> Self {
        Self {
            precision: old.precision,
            print_precision: old.print_precision,
            lossless_floats: old.lossless_floats,
            symmetric_finite_field: old.symmetric_representation_for_finite_field,
            thousands_separator: old.number_thousands_separator,
            integer_format: old.into(),
        }
    }
}
