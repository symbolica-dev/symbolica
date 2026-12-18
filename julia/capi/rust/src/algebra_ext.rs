//! Extended algebraic domains: finite-field polynomials, rational polynomials,
//! Puiseux/Laurent series, exact symbolic matrices, and general exact solving.

use std::{borrow::Cow, ffi::c_char, sync::Arc};

use symbolica::{
    prelude::*,
    tensors::matrix::MatrixError,
};

use crate::{
    atom::{SymAtom, atom, atoms, plain_options, produce},
    ffi::{Result, borrow, clear, failed, free, guard, invalid, write, write_handle, write_string},
    poly::SymPoly,
};

type FFPoly = MultivariatePolynomial<Zp64, u16>;
type RatPoly = RationalPolynomial<IntegerRing, u16>;
type FFRatPoly = RationalPolynomial<Zp64, u16>;
type AtomSeries = Series<AtomField>;
type RatMatrix = Matrix<RationalPolynomialField<IntegerRing, u16>>;
type FFMatrix = Matrix<Zp64>;

/// An immutable multivariate polynomial over a prime finite field `Zp64`.
pub struct SymFFPoly(pub(crate) FFPoly);

/// A factorization of a finite-field polynomial into a constant in `0..p` and nonconstant factors.
pub struct SymFFFactors {
    constant: u64,
    factors: Vec<(FFPoly, usize)>,
}

/// An immutable multivariate rational polynomial over the integers.
pub struct SymRatPoly(pub(crate) RatPoly);

/// An immutable multivariate rational polynomial over a prime finite field `Zp64`.
pub struct SymFFRatPoly(pub(crate) FFRatPoly);

/// An immutable Laurent / Puiseux series with symbolic coefficients.
pub struct SymSeries(pub(crate) AtomSeries);

/// An immutable exact matrix with rational-polynomial entries.
pub struct SymMatrix(pub(crate) RatMatrix);

/// An immutable exact matrix over a prime finite field `Zp64`.
pub struct SymFFMatrix(pub(crate) FFMatrix);

/// An immutable exact solution set produced by `sym_solve`.
pub struct SymSolutionSet(pub(crate) SolutionSet);

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<SymFFPoly>();
    assert_send_sync::<SymFFFactors>();
    assert_send_sync::<SymRatPoly>();
    assert_send_sync::<SymFFRatPoly>();
    assert_send_sync::<SymSeries>();
    assert_send_sync::<SymMatrix>();
    assert_send_sync::<SymFFMatrix>();
    assert_send_sync::<SymSolutionSet>();
};

// Shared helpers

fn plain(a: &Atom) -> String {
    a.render().with(&plain_options()).to_string()
}

fn indeterminate(a: &Atom) -> Result<Indeterminate> {
    Indeterminate::try_from(a.clone())
        .map_err(|_| invalid(format!("{} is not a variable or function", plain(a))))
}

fn parse_var_map(vars: *const *const SymAtom, n_vars: usize) -> Result<Option<Arc<Vec<PolyVariable>>>> {
    let vars = unsafe { atoms(vars, n_vars) }?
        .into_iter()
        .map(PolyVariable::try_from)
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(invalid)?;
    if (1..vars.len()).any(|i| vars[..i].contains(&vars[i])) {
        return Err(invalid("a variable is given more than once"));
    }
    Ok((!vars.is_empty()).then(|| Arc::new(vars)))
}

fn prime_field(prime: u64) -> Result<Zp64> {
    if prime < 3 || prime.is_multiple_of(2) || !Integer::from(prime).is_prime(1) {
        return Err(invalid(format!(
            "the modulus must be an odd prime, not {prime}"
        )));
    }
    Ok(Zp64::new(prime))
}

fn check_u32_poly_degrees<R: Ring>(poly: &MultivariatePolynomial<R, u32>) -> Result<()> {
    for i in 0..poly.nvars() {
        if poly.degree(i) > u32::from(u16::MAX) {
            return Err(failed(format!("the degree exceeds {}", u16::MAX)));
        }
    }
    Ok(())
}

fn check_u16_poly_degrees<R: Ring>(
    poly: &MultivariatePolynomial<R, u16>,
    degree: impl Fn(usize, u64) -> u64,
) -> Result<()> {
    match (0..poly.nvars()).all(|i| degree(i, poly.degree(i).into()) <= u64::from(u16::MAX)) {
        true => Ok(()),
        false => Err(failed(format!("the degree exceeds {}", u16::MAX))),
    }
}

fn print_options(latex: i32) -> RenderOptions {
    if latex == 0 {
        plain_options()
    } else {
        RenderOptions::latex()
    }
}

// ============================================================================================
// 1. Finite-field multivariate polynomials (Zp64)
// ============================================================================================

unsafe fn ffpoly<'a>(p: *const SymFFPoly) -> Result<&'a FFPoly> {
    Ok(&unsafe { borrow(p) }?.0)
}

unsafe fn produce_ffpoly(out: *mut *mut SymFFPoly, f: impl FnOnce() -> Result<FFPoly>) -> i32 {
    unsafe { clear(out) };
    guard(|| unsafe { write_handle(out, SymFFPoly(f()?)) })
}

fn unify_ff<'a>(a: &'a FFPoly, b: &'a FFPoly) -> Result<(Cow<'a, FFPoly>, Cow<'a, FFPoly>)> {
    if a.ring() != b.ring() {
        return Err(invalid(format!(
            "polynomials have different prime moduli ({} vs {})",
            a.ring().get_prime(),
            b.ring().get_prime()
        )));
    }
    if a.variables() == b.variables() {
        return Ok((Cow::Borrowed(a), Cow::Borrowed(b)));
    }
    let (mut a, mut b) = (a.clone(), b.clone());
    a.unify_variables(&mut b);
    Ok((Cow::Owned(a), Cow::Owned(b)))
}

fn ff_quot_rem(a: &FFPoly, b: &FFPoly) -> Result<(FFPoly, FFPoly)> {
    if b.is_zero() {
        return Err(failed("polynomial division by zero"));
    }
    Ok(a.quot_rem(b, false))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffpoly_free(p: *mut SymFFPoly) {
    unsafe { free(p) }
}

/// Convert an expression to a multivariate polynomial modulo an odd prime `prime`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffpoly_from_atom(
    a: *const SymAtom,
    prime: u64,
    vars: *const *const SymAtom,
    n_vars: usize,
    out: *mut *mut SymFFPoly,
) -> i32 {
    unsafe {
        produce_ffpoly(out, || {
            let field = prime_field(prime)?;
            let vars = parse_var_map(vars, n_vars)?;
            let poly: MultivariatePolynomial<Zp64, u32> =
                atom(a)?.try_to_polynomial(&field, vars).map_err(failed)?;
            check_u32_poly_degrees(&poly)?;
            Ok(poly.map_exp(|&e| e as u16))
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffpoly_to_atom(p: *const SymFFPoly, out: *mut *mut SymAtom) -> i32 {
    unsafe {
        produce(out, || {
            let p = ffpoly(p)?;
            Ok(p.map_coeff(|c| p.ring().to_integer(c), Z).to_expression())
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffpoly_to_string(
    p: *const SymFFPoly,
    latex: i32,
    out: *mut *mut c_char,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let options = print_options(latex);
        let s = unsafe { ffpoly(p) }?.render().with(&options).to_string();
        unsafe { write_string(out, s) }
    })
}

/// Mathematical equality, independent of the variable order. Polynomials over different primes
/// compare unequal.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffpoly_eq(
    a: *const SymFFPoly,
    b: *const SymFFPoly,
    out: *mut i32,
) -> i32 {
    guard(|| {
        let (a, b) = (unsafe { ffpoly(a) }?, unsafe { ffpoly(b) }?);
        if a.ring() != b.ring() {
            return unsafe { write(out, 0) };
        }
        let (a, b) = unify_ff(a, b)?;
        unsafe { write(out, (a == b).into()) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffpoly_neg(p: *const SymFFPoly, out: *mut *mut SymFFPoly) -> i32 {
    unsafe { produce_ffpoly(out, || Ok(-ffpoly(p)?.clone())) }
}

macro_rules! ff_binary {
    ($($(#[$doc:meta])* $name:ident: $f:expr;)*) => {$(
        $(#[$doc])*
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            a: *const SymFFPoly,
            b: *const SymFFPoly,
            out: *mut *mut SymFFPoly,
        ) -> i32 {
            let f: fn(&FFPoly, &FFPoly) -> Result<FFPoly> = $f;
            unsafe {
                produce_ffpoly(out, || {
                    let (a, b) = unify_ff(ffpoly(a)?, ffpoly(b)?)?;
                    f(&a, &b)
                })
            }
        }
    )*};
}

ff_binary! {
    sym_ffpoly_add: |a, b| Ok(a + b);
    sym_ffpoly_sub: |a, b| Ok(a - b);
    sym_ffpoly_mul: |a, b| {
        check_u16_poly_degrees(a, |i, d| d + u64::from(b.degree(i)))?;
        Ok(a * b)
    };
    sym_ffpoly_div: |a, b| Ok(ff_quot_rem(a, b)?.0);
    sym_ffpoly_rem: |a, b| Ok(ff_quot_rem(a, b)?.1);
    sym_ffpoly_gcd: |a, b| Ok(a.gcd(b));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffpoly_pow(
    p: *const SymFFPoly,
    power: u32,
    out: *mut *mut SymFFPoly,
) -> i32 {
    unsafe {
        produce_ffpoly(out, || {
            let p = ffpoly(p)?;
            check_u16_poly_degrees(p, |_, d| d * u64::from(power))?;
            Ok(p.pow(power as usize))
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffpoly_nterms(p: *const SymFFPoly, out: *mut usize) -> i32 {
    guard(|| unsafe { write(out, ffpoly(p)?.nterms()) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffpoly_degree(
    p: *const SymFFPoly,
    var: *const SymAtom,
    out: *mut u32,
) -> i32 {
    guard(|| {
        let p = unsafe { ffpoly(p) }?;
        let var = PolyVariable::try_from(unsafe { atom(var) }?.clone()).map_err(invalid)?;
        let index = p.variables().iter().position(|v| *v == var);
        unsafe { write(out, index.map_or(0, |i| p.degree(i).into())) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffpoly_prime(p: *const SymFFPoly, out: *mut u64) -> i32 {
    guard(|| unsafe { write(out, ffpoly(p)?.ring().get_prime()) })
}

/// Factor over the finite field into a constant in `0..p` and nonconstant irreducible factors.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffpoly_factor(
    p: *const SymFFPoly,
    out: *mut *mut SymFFFactors,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let p = unsafe { ffpoly(p) }?;
        let ring = p.ring();
        let mut constant = if p.is_zero() { ring.zero() } else { ring.one() };
        let mut factors = vec![];
        if p.is_constant() {
            constant = p.get_constant();
        } else {
            for (f, multiplicity) in p.factor() {
                if f.is_constant() {
                    let power = Ring::pow(ring, &f.get_constant(), multiplicity as u64);
                    constant = ring.mul(&constant, &power);
                } else {
                    factors.push((f, multiplicity));
                }
            }
        }
        let result = SymFFFactors {
            constant: ring.from_element(&constant),
            factors,
        };
        unsafe { write_handle(out, result) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fffactors_free(f: *mut SymFFFactors) {
    unsafe { free(f) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fffactors_len(f: *const SymFFFactors, out: *mut usize) -> i32 {
    guard(|| unsafe { write(out, borrow(f)?.factors.len()) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fffactors_constant(f: *const SymFFFactors, out: *mut u64) -> i32 {
    guard(|| unsafe { write(out, borrow(f)?.constant) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fffactors_get(
    f: *const SymFFFactors,
    i: usize,
    multiplicity: *mut usize,
    out: *mut *mut SymFFPoly,
) -> i32 {
    unsafe {
        produce_ffpoly(out, || {
            let factor = borrow(f)?.factors.get(i);
            let (p, m) = factor.ok_or_else(|| invalid("index out of range"))?;
            write(multiplicity, *m)?;
            Ok(p.clone())
        })
    }
}

// ============================================================================================
// 2. Rational polynomials over Z and over Zp64
// ============================================================================================

unsafe fn ratpoly<'a>(p: *const SymRatPoly) -> Result<&'a RatPoly> {
    Ok(&unsafe { borrow(p) }?.0)
}

unsafe fn produce_ratpoly(out: *mut *mut SymRatPoly, f: impl FnOnce() -> Result<RatPoly>) -> i32 {
    unsafe { clear(out) };
    guard(|| unsafe { write_handle(out, SymRatPoly(f()?)) })
}

fn atom_to_ratpoly(a: &Atom, vars: Option<Arc<Vec<PolyVariable>>>) -> Result<RatPoly> {
    let rp32: RationalPolynomial<IntegerRing, u32> =
        a.try_to_rational_polynomial(&Q, &Z, vars).map_err(failed)?;
    check_u32_poly_degrees(&rp32.numerator)?;
    check_u32_poly_degrees(&rp32.denominator)?;
    Ok(RationalPolynomial {
        numerator: rp32.numerator.map_exp(|&e| e as u16),
        denominator: rp32.denominator.map_exp(|&e| e as u16),
    })
}

fn unify_rat<'a>(a: &'a RatPoly, b: &'a RatPoly) -> (Cow<'a, RatPoly>, Cow<'a, RatPoly>) {
    if a.get_variables() == b.get_variables() {
        return (Cow::Borrowed(a), Cow::Borrowed(b));
    }
    let (mut a, mut b) = (a.clone(), b.clone());
    a.unify_variables(&mut b);
    (Cow::Owned(a), Cow::Owned(b))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ratpoly_free(p: *mut SymRatPoly) {
    unsafe { free(p) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ratpoly_from_atom(
    a: *const SymAtom,
    vars: *const *const SymAtom,
    n_vars: usize,
    out: *mut *mut SymRatPoly,
) -> i32 {
    unsafe {
        produce_ratpoly(out, || {
            let vars = parse_var_map(vars, n_vars)?;
            atom_to_ratpoly(atom(a)?, vars)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ratpoly_to_atom(p: *const SymRatPoly, out: *mut *mut SymAtom) -> i32 {
    unsafe { produce(out, || Ok(ratpoly(p)?.to_expression())) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ratpoly_to_string(
    p: *const SymRatPoly,
    latex: i32,
    out: *mut *mut c_char,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let options = print_options(latex);
        let s = unsafe { ratpoly(p) }?.render().with(&options).to_string();
        unsafe { write_string(out, s) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ratpoly_eq(
    a: *const SymRatPoly,
    b: *const SymRatPoly,
    out: *mut i32,
) -> i32 {
    guard(|| {
        let (a, b) = unify_rat(unsafe { ratpoly(a) }?, unsafe { ratpoly(b) }?);
        unsafe { write(out, (a == b).into()) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ratpoly_neg(p: *const SymRatPoly, out: *mut *mut SymRatPoly) -> i32 {
    unsafe { produce_ratpoly(out, || Ok(-ratpoly(p)?.clone())) }
}

macro_rules! rat_binary {
    ($($(#[$doc:meta])* $name:ident: $f:expr;)*) => {$(
        $(#[$doc])*
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            a: *const SymRatPoly,
            b: *const SymRatPoly,
            out: *mut *mut SymRatPoly,
        ) -> i32 {
            let f: fn(&RatPoly, &RatPoly) -> Result<RatPoly> = $f;
            unsafe {
                produce_ratpoly(out, || {
                    let (a, b) = unify_rat(ratpoly(a)?, ratpoly(b)?);
                    f(&a, &b)
                })
            }
        }
    )*};
}

rat_binary! {
    sym_ratpoly_add: |a, b| Ok(a + b);
    sym_ratpoly_sub: |a, b| Ok(a - b);
    sym_ratpoly_mul: |a, b| {
        check_u16_poly_degrees(&a.numerator, |i, d| d + u64::from(b.numerator.degree(i)))?;
        check_u16_poly_degrees(&a.denominator, |i, d| d + u64::from(b.denominator.degree(i)))?;
        Ok(a * b)
    };
    sym_ratpoly_div: |a, b| {
        if b.is_zero() {
            return Err(failed("rational polynomial division by zero"));
        }
        check_u16_poly_degrees(&a.numerator, |i, d| d + u64::from(b.denominator.degree(i)))?;
        check_u16_poly_degrees(&a.denominator, |i, d| d + u64::from(b.numerator.degree(i)))?;
        Ok(a / b)
    };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ratpoly_pow(
    p: *const SymRatPoly,
    power: i32,
    out: *mut *mut SymRatPoly,
) -> i32 {
    unsafe {
        produce_ratpoly(out, || {
            let p = ratpoly(p)?;
            if power == 0 {
                return Ok(p.pow(0));
            }
            let abs_pow = u64::from(power.unsigned_abs());
            check_u16_poly_degrees(&p.numerator, |_, d| d.saturating_mul(abs_pow))?;
            check_u16_poly_degrees(&p.denominator, |_, d| d.saturating_mul(abs_pow))?;
            if power > 0 {
                Ok(p.pow(abs_pow))
            } else {
                if p.is_zero() {
                    return Err(failed(
                        "cannot raise zero rational polynomial to a negative power",
                    ));
                }
                Ok(p.clone().inv().pow(abs_pow))
            }
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ratpoly_numerator(
    p: *const SymRatPoly,
    out: *mut *mut SymPoly,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let num = (&unsafe { ratpoly(p) }?.numerator).into();
        unsafe { write_handle(out, SymPoly(num)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ratpoly_denominator(
    p: *const SymRatPoly,
    out: *mut *mut SymPoly,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let den = (&unsafe { ratpoly(p) }?.denominator).into();
        unsafe { write_handle(out, SymPoly(den)) }
    })
}

// Finite-field rational polynomials

unsafe fn ffratpoly<'a>(p: *const SymFFRatPoly) -> Result<&'a FFRatPoly> {
    Ok(&unsafe { borrow(p) }?.0)
}

unsafe fn produce_ffratpoly(
    out: *mut *mut SymFFRatPoly,
    f: impl FnOnce() -> Result<FFRatPoly>,
) -> i32 {
    unsafe { clear(out) };
    guard(|| unsafe { write_handle(out, SymFFRatPoly(f()?)) })
}

fn unify_ffrat<'a>(
    a: &'a FFRatPoly,
    b: &'a FFRatPoly,
) -> Result<(Cow<'a, FFRatPoly>, Cow<'a, FFRatPoly>)> {
    if a.numerator.ring() != b.numerator.ring() {
        return Err(invalid(format!(
            "rational polynomials have different prime moduli ({} vs {})",
            a.numerator.ring().get_prime(),
            b.numerator.ring().get_prime()
        )));
    }
    if a.get_variables() == b.get_variables() {
        return Ok((Cow::Borrowed(a), Cow::Borrowed(b)));
    }
    let (mut a, mut b) = (a.clone(), b.clone());
    a.unify_variables(&mut b);
    Ok((Cow::Owned(a), Cow::Owned(b)))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffratpoly_free(p: *mut SymFFRatPoly) {
    unsafe { free(p) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffratpoly_from_atom(
    a: *const SymAtom,
    prime: u64,
    vars: *const *const SymAtom,
    n_vars: usize,
    out: *mut *mut SymFFRatPoly,
) -> i32 {
    unsafe {
        produce_ffratpoly(out, || {
            let field = prime_field(prime)?;
            let vars = parse_var_map(vars, n_vars)?;
            let rp32: RationalPolynomial<Zp64, u32> = atom(a)?
                .try_to_rational_polynomial(&field, &field, vars)
                .map_err(failed)?;
            check_u32_poly_degrees(&rp32.numerator)?;
            check_u32_poly_degrees(&rp32.denominator)?;
            Ok(RationalPolynomial {
                numerator: rp32.numerator.map_exp(|&e| e as u16),
                denominator: rp32.denominator.map_exp(|&e| e as u16),
            })
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffratpoly_to_atom(
    p: *const SymFFRatPoly,
    out: *mut *mut SymAtom,
) -> i32 {
    unsafe {
        produce(out, || {
            let p = ffratpoly(p)?;
            let field = p.numerator.ring();
            let lifted = RationalPolynomial {
                numerator: p.numerator.map_coeff(|c| field.to_integer(c), Z),
                denominator: p.denominator.map_coeff(|c| field.to_integer(c), Z),
            };
            Ok(lifted.to_expression())
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffratpoly_to_string(
    p: *const SymFFRatPoly,
    latex: i32,
    out: *mut *mut c_char,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let options = print_options(latex);
        let s = unsafe { ffratpoly(p) }?.render().with(&options).to_string();
        unsafe { write_string(out, s) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffratpoly_eq(
    a: *const SymFFRatPoly,
    b: *const SymFFRatPoly,
    out: *mut i32,
) -> i32 {
    guard(|| {
        let (a, b) = (unsafe { ffratpoly(a) }?, unsafe { ffratpoly(b) }?);
        if a.numerator.ring() != b.numerator.ring() {
            return unsafe { write(out, 0) };
        }
        let (a, b) = unify_ffrat(a, b)?;
        unsafe { write(out, (a == b).into()) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffratpoly_neg(
    p: *const SymFFRatPoly,
    out: *mut *mut SymFFRatPoly,
) -> i32 {
    unsafe { produce_ffratpoly(out, || Ok(-ffratpoly(p)?.clone())) }
}

macro_rules! ffrat_binary {
    ($($(#[$doc:meta])* $name:ident: $f:expr;)*) => {$(
        $(#[$doc])*
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            a: *const SymFFRatPoly,
            b: *const SymFFRatPoly,
            out: *mut *mut SymFFRatPoly,
        ) -> i32 {
            let f: fn(&FFRatPoly, &FFRatPoly) -> Result<FFRatPoly> = $f;
            unsafe {
                produce_ffratpoly(out, || {
                    let (a, b) = unify_ffrat(ffratpoly(a)?, ffratpoly(b)?)?;
                    f(&a, &b)
                })
            }
        }
    )*};
}

ffrat_binary! {
    sym_ffratpoly_add: |a, b| Ok(a + b);
    sym_ffratpoly_sub: |a, b| Ok(a - b);
    sym_ffratpoly_mul: |a, b| {
        check_u16_poly_degrees(&a.numerator, |i, d| d + u64::from(b.numerator.degree(i)))?;
        check_u16_poly_degrees(&a.denominator, |i, d| d + u64::from(b.denominator.degree(i)))?;
        Ok(a * b)
    };
    sym_ffratpoly_div: |a, b| {
        if b.is_zero() {
            return Err(failed("rational polynomial division by zero"));
        }
        check_u16_poly_degrees(&a.numerator, |i, d| d + u64::from(b.denominator.degree(i)))?;
        check_u16_poly_degrees(&a.denominator, |i, d| d + u64::from(b.numerator.degree(i)))?;
        Ok(a / b)
    };
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffratpoly_pow(
    p: *const SymFFRatPoly,
    power: i32,
    out: *mut *mut SymFFRatPoly,
) -> i32 {
    unsafe {
        produce_ffratpoly(out, || {
            let p = ffratpoly(p)?;
            if power == 0 {
                return Ok(p.pow(0));
            }
            let abs_pow = u64::from(power.unsigned_abs());
            check_u16_poly_degrees(&p.numerator, |_, d| d.saturating_mul(abs_pow))?;
            check_u16_poly_degrees(&p.denominator, |_, d| d.saturating_mul(abs_pow))?;
            if power > 0 {
                Ok(p.pow(abs_pow))
            } else {
                if p.is_zero() {
                    return Err(failed(
                        "cannot raise zero rational polynomial to a negative power",
                    ));
                }
                Ok(p.clone().inv().pow(abs_pow))
            }
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffratpoly_numerator(
    p: *const SymFFRatPoly,
    out: *mut *mut SymFFPoly,
) -> i32 {
    unsafe { produce_ffpoly(out, || Ok(ffratpoly(p)?.numerator.clone())) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffratpoly_denominator(
    p: *const SymFFRatPoly,
    out: *mut *mut SymFFPoly,
) -> i32 {
    unsafe { produce_ffpoly(out, || Ok(ffratpoly(p)?.denominator.clone())) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffratpoly_prime(p: *const SymFFRatPoly, out: *mut u64) -> i32 {
    guard(|| unsafe { write(out, ffratpoly(p)?.numerator.ring().get_prime()) })
}

// ============================================================================================
// 3. First-class Laurent / Taylor / Puiseux Series
// ============================================================================================

unsafe fn series<'a>(s: *const SymSeries) -> Result<&'a AtomSeries> {
    Ok(&unsafe { borrow(s) }?.0)
}

unsafe fn produce_series(
    out: *mut *mut SymSeries,
    f: impl FnOnce() -> Result<AtomSeries>,
) -> i32 {
    unsafe { clear(out) };
    guard(|| unsafe { write_handle(out, SymSeries(f()?)) })
}

fn check_series_compat(a: &AtomSeries, b: &AtomSeries) -> Result<()> {
    if a.get_vars_ref() != b.get_vars_ref() {
        return Err(invalid("series have different expansion variables"));
    }
    if a.get_expansion_point() != b.get_expansion_point() {
        return Err(invalid("series have different expansion points"));
    }
    Ok(())
}

fn rational_to_i64_pair(r: &Rational) -> Result<(i64, i64)> {
    let n = r
        .numerator_ref()
        .to_i64()
        .ok_or_else(|| failed("series order numerator does not fit in i64"))?;
    let d = r
        .denominator_ref()
        .to_i64()
        .ok_or_else(|| failed("series order denominator does not fit in i64"))?;
    Ok((n, d))
}

fn single_series_term(
    template: &AtomSeries,
    coeff: Atom,
    exp: Rational,
    target_abs: &Rational,
) -> Result<AtomSeries> {
    let rel = target_abs - &exp;
    let (rel_n, rel_d) = rational_to_i64_pair(&rel)?;
    let _ = rational_to_i64_pair(&exp)?;
    if rel_n <= 0 || rel_d <= 0 {
        return Err(failed("series term order exceeds target truncation order"));
    }
    let base = Series::new(
        template.get_field(),
        Some(1),
        template.get_variable(),
        template.get_expansion_point(),
        rel,
    );
    Ok(base.monomial(coeff, exp))
}

fn zero_series_at(template: &AtomSeries, target_abs: &Rational) -> Result<AtomSeries> {
    let (_, d) = rational_to_i64_pair(target_abs)?;
    let step = Rational::from((1, d));
    let exp = target_abs - &step;
    let unit = single_series_term(template, template.get_field().one(), exp, target_abs)?;
    Ok(unit.zero())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_series_free(s: *mut SymSeries) {
    unsafe { free(s) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_series_from_atom(
    a: *const SymAtom,
    var: *const SymAtom,
    point: *const SymAtom,
    depth_num: i64,
    depth_den: i64,
    relative: i32,
    out: *mut *mut SymSeries,
) -> i32 {
    unsafe {
        produce_series(out, || {
            if depth_den == 0 {
                return Err(invalid("zero denominator"));
            }
            let var = indeterminate(atom(var)?)?;
            let depth = (depth_num, depth_den);
            let depth = if relative == 0 {
                SeriesDepth::absolute(depth)
            } else {
                SeriesDepth::relative(depth)
            };
            atom(a)?.series(var, atom(point)?, depth).map_err(failed)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_series_to_atom(s: *const SymSeries, out: *mut *mut SymAtom) -> i32 {
    unsafe { produce(out, || Ok(series(s)?.to_atom())) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_series_to_string(
    s: *const SymSeries,
    latex: i32,
    out: *mut *mut c_char,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let options = print_options(latex);
        let text = unsafe { series(s) }?.render().with(&options).to_string();
        unsafe { write_string(out, text) }
    })
}

/// Equality of two series: same expansion variable, expansion point, absolute truncation order,
/// and identical known coefficients.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_series_eq(
    a: *const SymSeries,
    b: *const SymSeries,
    out: *mut i32,
) -> i32 {
    guard(|| {
        let (a, b) = (unsafe { series(a) }?, unsafe { series(b) }?);
        let equal = a.get_vars_ref() == b.get_vars_ref()
            && a.get_expansion_point() == b.get_expansion_point()
            && a.absolute_order() == b.absolute_order()
            && (a - b).is_zero();
        unsafe { write(out, equal.into()) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_series_neg(s: *const SymSeries, out: *mut *mut SymSeries) -> i32 {
    unsafe { produce_series(out, || Ok(-series(s)?.clone())) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_series_add(
    a: *const SymSeries,
    b: *const SymSeries,
    out: *mut *mut SymSeries,
) -> i32 {
    unsafe {
        produce_series(out, || {
            let (a, b) = (series(a)?, series(b)?);
            check_series_compat(a, b)?;
            Ok(a + b)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_series_sub(
    a: *const SymSeries,
    b: *const SymSeries,
    out: *mut *mut SymSeries,
) -> i32 {
    unsafe {
        produce_series(out, || {
            let (a, b) = (series(a)?, series(b)?);
            check_series_compat(a, b)?;
            Ok(a - b)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_series_mul(
    a: *const SymSeries,
    b: *const SymSeries,
    out: *mut *mut SymSeries,
) -> i32 {
    unsafe {
        produce_series(out, || {
            let (a, b) = (series(a)?, series(b)?);
            check_series_compat(a, b)?;
            Ok(a * b)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_series_div(
    a: *const SymSeries,
    b: *const SymSeries,
    out: *mut *mut SymSeries,
) -> i32 {
    unsafe {
        produce_series(out, || {
            let (a, b) = (series(a)?, series(b)?);
            check_series_compat(a, b)?;
            let inv = b.rpow((-1, 1).into()).map_err(failed)?;
            Ok(&inv * a)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_series_pow(
    s: *const SymSeries,
    exp: *const SymSeries,
    out: *mut *mut SymSeries,
) -> i32 {
    unsafe {
        produce_series(out, || {
            let (s, exp) = (series(s)?, series(exp)?);
            check_series_compat(s, exp)?;
            s.pow(exp).map_err(failed)
        })
    }
}

/// Raise a series to a rational power `num/den`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_series_rpow(
    s: *const SymSeries,
    num: i64,
    den: i64,
    out: *mut *mut SymSeries,
) -> i32 {
    unsafe {
        produce_series(out, || {
            if den == 0 {
                return Err(invalid("zero denominator"));
            }
            series(s)?.rpow((num, den).into()).map_err(failed)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_series_sin(s: *const SymSeries, out: *mut *mut SymSeries) -> i32 {
    unsafe { produce_series(out, || series(s)?.sin().map_err(failed)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_series_cos(s: *const SymSeries, out: *mut *mut SymSeries) -> i32 {
    unsafe { produce_series(out, || series(s)?.cos().map_err(failed)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_series_exp(s: *const SymSeries, out: *mut *mut SymSeries) -> i32 {
    unsafe { produce_series(out, || series(s)?.exp().map_err(failed)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_series_log(s: *const SymSeries, out: *mut *mut SymSeries) -> i32 {
    unsafe { produce_series(out, || series(s)?.log().map_err(failed)) }
}

/// Term-by-term derivative with respect to the series expansion variable.
/// Reduces the absolute truncation order by 1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_series_derivative(
    s: *const SymSeries,
    out: *mut *mut SymSeries,
) -> i32 {
    unsafe {
        produce_series(out, || {
            let s = series(s)?;
            let target_abs = &s.absolute_order() - &Rational::from(1);
            let one = Rational::from(1);
            let mut terms = Vec::new();
            for (k, c) in s.terms() {
                if c.is_zero() || k.is_zero() {
                    continue;
                }
                let coeff = Atom::num(k.clone()) * c;
                if coeff.is_zero() {
                    continue;
                }
                terms.push(single_series_term(s, coeff, &k - &one, &target_abs)?);
            }
            if terms.is_empty() {
                zero_series_at(s, &target_abs)
            } else {
                Ok(Series::sum(terms))
            }
        })
    }
}

/// Term-by-term antiderivative (with zero integration constant) with respect to the series
/// expansion variable. Increases the absolute truncation order by 1. Fails if a `(x - p)^(-1)`
/// residue term is present.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_series_integrate(
    s: *const SymSeries,
    out: *mut *mut SymSeries,
) -> i32 {
    unsafe {
        produce_series(out, || {
            let s = series(s)?;
            let one = Rational::from(1);
            let neg_one = Rational::from(-1);
            let target_abs = &s.absolute_order() + &one;
            let mut terms = Vec::new();
            for (k, c) in s.terms() {
                if c.is_zero() {
                    continue;
                }
                if k == neg_one {
                    return Err(failed(
                        "cannot integrate series with a residue term at exponent -1",
                    ));
                }
                let kp1 = &k + &one;
                let coeff = Atom::num(kp1.inv()) * c;
                if coeff.is_zero() {
                    continue;
                }
                terms.push(single_series_term(s, coeff, kp1, &target_abs)?);
            }
            if terms.is_empty() {
                zero_series_at(s, &target_abs)
            } else {
                Ok(Series::sum(terms))
            }
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_series_coefficient(
    s: *const SymSeries,
    num: i64,
    den: i64,
    out: *mut *mut SymAtom,
) -> i32 {
    unsafe {
        produce(out, || {
            if den == 0 {
                return Err(invalid("zero denominator"));
            }
            let s = series(s)?;
            let exp = Rational::from((num, den));
            s.coefficient(exp.clone()).ok_or_else(|| {
                failed(format!(
                    "coefficient at exponent {exp} is unknown: series is known only below {}",
                    s.absolute_order()
                ))
            })
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_series_relative_order(
    s: *const SymSeries,
    num: *mut i64,
    den: *mut i64,
) -> i32 {
    guard(|| {
        if num.is_null() || den.is_null() {
            return Err(invalid("null output pointer"));
        }
        let (n, d) = rational_to_i64_pair(&unsafe { series(s) }?.relative_order())?;
        unsafe {
            write(num, n)?;
            write(den, d)
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_series_absolute_order(
    s: *const SymSeries,
    num: *mut i64,
    den: *mut i64,
) -> i32 {
    guard(|| {
        if num.is_null() || den.is_null() {
            return Err(invalid("null output pointer"));
        }
        let (n, d) = rational_to_i64_pair(&unsafe { series(s) }?.absolute_order())?;
        unsafe {
            write(num, n)?;
            write(den, d)
        }
    })
}

// ============================================================================================
// 4. Exact Symbolic Matrix
// ============================================================================================

unsafe fn matrix<'a>(m: *const SymMatrix) -> Result<&'a RatMatrix> {
    Ok(&unsafe { borrow(m) }?.0)
}

unsafe fn produce_matrix(
    out: *mut *mut SymMatrix,
    f: impl FnOnce() -> Result<RatMatrix>,
) -> i32 {
    unsafe { clear(out) };
    guard(|| unsafe { write_handle(out, SymMatrix(f()?)) })
}

fn unify_matrices(a: &RatMatrix, b: &RatMatrix) -> (RatMatrix, RatMatrix) {
    let mut a_data = a.clone().into_vec();
    let n_a = a_data.len();
    a_data.extend(b.clone().into_vec());
    RationalPolynomial::unify_variables_list(&mut a_data);
    let b_data = a_data.split_off(n_a);
    (
        Matrix::from_linear(
            a_data,
            a.nrows() as u32,
            a.ncols() as u32,
            RationalPolynomialField::new(Z),
        )
        .unwrap(),
        Matrix::from_linear(
            b_data,
            b.nrows() as u32,
            b.ncols() as u32,
            RationalPolynomialField::new(Z),
        )
        .unwrap(),
    )
}

fn map_matrix_error<F: Ring>(e: MatrixError<F>) -> crate::ffi::Error {
    match e {
        MatrixError::Underdetermined { rank, .. } => {
            failed(format!("the system is underdetermined with rank {rank}"))
        }
        e => failed(e),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_matrix_free(m: *mut SymMatrix) {
    unsafe { free(m) }
}

/// Construct an exact matrix from `nrows * ncols` expressions stored in column-major order.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_matrix_new(
    nrows: usize,
    ncols: usize,
    entries_col_major: *const *const SymAtom,
    out: *mut *mut SymMatrix,
) -> i32 {
    unsafe {
        produce_matrix(out, || {
            if nrows == 0 || ncols == 0 {
                return Err(invalid(
                    "matrix must have at least one row and one column",
                ));
            }
            let nrows_u32 = u32::try_from(nrows).map_err(|_| invalid("too many matrix rows"))?;
            let ncols_u32 =
                u32::try_from(ncols).map_err(|_| invalid("too many matrix columns"))?;
            let total = nrows
                .checked_mul(ncols)
                .ok_or_else(|| invalid("matrix dimensions overflow"))?;
            let entries = atoms(entries_col_major, total)?;

            // Convert from column-major input to Symbolica's row-major storage.
            let mut data = Vec::with_capacity(total);
            for row in 0..nrows {
                for col in 0..ncols {
                    data.push(atom_to_ratpoly(&entries[col * nrows + row], None)?);
                }
            }
            RationalPolynomial::unify_variables_list(&mut data);

            Matrix::from_linear(data, nrows_u32, ncols_u32, RationalPolynomialField::new(Z))
                .map_err(failed)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_matrix_shape(
    m: *const SymMatrix,
    nrows: *mut usize,
    ncols: *mut usize,
) -> i32 {
    guard(|| {
        if nrows.is_null() || ncols.is_null() {
            return Err(invalid("null output pointer"));
        }
        let m = unsafe { matrix(m) }?;
        unsafe {
            write(nrows, m.nrows())?;
            write(ncols, m.ncols())
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_matrix_get(
    m: *const SymMatrix,
    row: usize,
    col: usize,
    out: *mut *mut SymAtom,
) -> i32 {
    unsafe {
        produce(out, || {
            let m = matrix(m)?;
            if row >= m.nrows() || col >= m.ncols() {
                return Err(invalid("matrix index out of range"));
            }
            Ok(m[(row as u32, col as u32)].to_expression())
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_matrix_add(
    a: *const SymMatrix,
    b: *const SymMatrix,
    out: *mut *mut SymMatrix,
) -> i32 {
    unsafe {
        produce_matrix(out, || {
            let (a, b) = (matrix(a)?, matrix(b)?);
            if a.nrows() != b.nrows() || a.ncols() != b.ncols() {
                return Err(invalid(format!(
                    "cannot add matrices of different dimensions: ({}, {}) vs ({}, {})",
                    a.nrows(),
                    a.ncols(),
                    b.nrows(),
                    b.ncols()
                )));
            }
            let (a, b) = unify_matrices(a, b);
            Ok(&a + &b)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_matrix_sub(
    a: *const SymMatrix,
    b: *const SymMatrix,
    out: *mut *mut SymMatrix,
) -> i32 {
    unsafe {
        produce_matrix(out, || {
            let (a, b) = (matrix(a)?, matrix(b)?);
            if a.nrows() != b.nrows() || a.ncols() != b.ncols() {
                return Err(invalid(format!(
                    "cannot subtract matrices of different dimensions: ({}, {}) vs ({}, {})",
                    a.nrows(),
                    a.ncols(),
                    b.nrows(),
                    b.ncols()
                )));
            }
            let (a, b) = unify_matrices(a, b);
            Ok(&a - &b)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_matrix_mul(
    a: *const SymMatrix,
    b: *const SymMatrix,
    out: *mut *mut SymMatrix,
) -> i32 {
    unsafe {
        produce_matrix(out, || {
            let (a, b) = (matrix(a)?, matrix(b)?);
            if a.ncols() != b.nrows() {
                return Err(invalid(format!(
                    "cannot multiply matrices with incompatible dimensions: ({}, {}) vs ({}, {})",
                    a.nrows(),
                    a.ncols(),
                    b.nrows(),
                    b.ncols()
                )));
            }
            let (a, b) = unify_matrices(a, b);
            Ok(&a * &b)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_matrix_transpose(
    m: *const SymMatrix,
    out: *mut *mut SymMatrix,
) -> i32 {
    unsafe { produce_matrix(out, || Ok(matrix(m)?.transpose())) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_matrix_det(m: *const SymMatrix, out: *mut *mut SymAtom) -> i32 {
    unsafe {
        produce(out, || {
            let d = matrix(m)?.det().map_err(map_matrix_error)?;
            Ok(d.to_expression())
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_matrix_inv(m: *const SymMatrix, out: *mut *mut SymMatrix) -> i32 {
    unsafe { produce_matrix(out, || matrix(m)?.inv().map_err(map_matrix_error)) }
}

/// Solve `a * x = b` for `x`. Supports single- and multi-column right-hand sides `b`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_matrix_solve(
    a: *const SymMatrix,
    b: *const SymMatrix,
    out: *mut *mut SymMatrix,
) -> i32 {
    unsafe {
        produce_matrix(out, || {
            let (a, b) = (matrix(a)?, matrix(b)?);
            if a.nrows() != b.nrows() {
                return Err(invalid(format!(
                    "row count mismatch in matrix solve: ({}, {}) vs ({}, {})",
                    a.nrows(),
                    a.ncols(),
                    b.nrows(),
                    b.ncols()
                )));
            }
            let (a, b) = unify_matrices(a, b);
            if b.ncols() == 1 {
                return a.solve(&b).map_err(map_matrix_error);
            }

            let nrows = a.nrows();
            let nvars = a.ncols();
            let rhs_cols = b.ncols();
            let mut cols = Vec::with_capacity(rhs_cols);
            for col in 0..rhs_cols {
                let col_vec: Vec<_> = (0..nrows)
                    .map(|row| b[(row as u32, col as u32)].clone())
                    .collect();
                let col_mat = Matrix::new_vec(col_vec, RationalPolynomialField::new(Z));
                let sol = a.solve(&col_mat).map_err(map_matrix_error)?;
                cols.push(sol.into_vec());
            }
            let mut data = Vec::with_capacity(nvars * rhs_cols);
            for row in 0..nvars {
                for col in &cols {
                    data.push(col[row].clone());
                }
            }
            Matrix::from_linear(
                data,
                nvars as u32,
                rhs_cols as u32,
                RationalPolynomialField::new(Z),
            )
            .map_err(failed)
        })
    }
}

/// Compute the reduced row echelon form and rank of `m`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_matrix_row_reduce(
    m: *const SymMatrix,
    out: *mut *mut SymMatrix,
    out_rank: *mut usize,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        if out.is_null() || out_rank.is_null() {
            return Err(invalid("null output pointer"));
        }
        let mut r = unsafe { matrix(m) }?.clone();
        let rank = r.row_reduce(r.ncols() as u32);
        unsafe {
            write(out_rank, rank)?;
            write_handle(out, SymMatrix(r))
        }
    })
}

/// Construct an exact symbolic matrix directly from column-major `SymRatPoly` handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_matrix_from_ratpoly(
    nrows: usize,
    ncols: usize,
    entries_col_major: *const *const SymRatPoly,
    out: *mut *mut SymMatrix,
) -> i32 {
    unsafe {
        produce_matrix(out, || {
            if nrows == 0 || ncols == 0 {
                return Err(invalid(
                    "matrix dimensions must be positive (got 0 rows or columns)",
                ));
            }
            let nrows_u32 = u32::try_from(nrows).map_err(|_| invalid("too many matrix rows"))?;
            let ncols_u32 =
                u32::try_from(ncols).map_err(|_| invalid("too many matrix columns"))?;
            let total = nrows
                .checked_mul(ncols)
                .ok_or_else(|| invalid("matrix dimensions overflow"))?;
            if entries_col_major.is_null() {
                return Err(invalid("null matrix entries pointer"));
            }
            let ptrs = std::slice::from_raw_parts(entries_col_major, total);
            let mut data = Vec::with_capacity(total);
            for row in 0..nrows {
                for col in 0..ncols {
                    data.push(ratpoly(ptrs[col * nrows + row])?.clone());
                }
            }
            RationalPolynomial::unify_variables_list(&mut data);

            Matrix::from_linear(data, nrows_u32, ncols_u32, RationalPolynomialField::new(Z))
                .map_err(failed)
        })
    }
}

/// Extract entry `(row, col)` of `m` directly as a `SymRatPoly` without expression roundtrip.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_matrix_get_ratpoly(
    m: *const SymMatrix,
    row: usize,
    col: usize,
    out: *mut *mut SymRatPoly,
) -> i32 {
    unsafe {
        produce_ratpoly(out, || {
            let m = matrix(m)?;
            if row >= m.nrows() || col >= m.ncols() {
                return Err(invalid("matrix index out of range"));
            }
            Ok(m[(row as u32, col as u32)].clone())
        })
    }
}

/// Compute the determinant of a square `SymMatrix` directly as a `SymRatPoly`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_matrix_det_ratpoly(
    m: *const SymMatrix,
    out: *mut *mut SymRatPoly,
) -> i32 {
    unsafe { produce_ratpoly(out, || matrix(m)?.det().map_err(map_matrix_error)) }
}

// ============================================================================================
// 4b. Exact Finite-Field Matrix (Matrix<Zp64>)
// ============================================================================================

unsafe fn ffmatrix<'a>(m: *const SymFFMatrix) -> Result<&'a FFMatrix> {
    Ok(&unsafe { borrow(m) }?.0)
}

unsafe fn produce_ffmatrix(
    out: *mut *mut SymFFMatrix,
    f: impl FnOnce() -> Result<FFMatrix>,
) -> i32 {
    unsafe { clear(out) };
    guard(|| unsafe { write_handle(out, SymFFMatrix(f()?)) })
}

fn check_ffmatrix_primes(a: &FFMatrix, b: &FFMatrix) -> Result<Zp64> {
    let pa = a.field().get_prime();
    let pb = b.field().get_prime();
    if pa != pb {
        return Err(invalid(format!(
            "finite-field matrices have different prime moduli ({pa} vs {pb})"
        )));
    }
    Ok(a.field().clone())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffmatrix_free(m: *mut SymFFMatrix) {
    unsafe { free(m) }
}

/// Construct a matrix over `Zp64` from column-major `u64` entries (reduced modulo `prime`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffmatrix_new(
    nrows: usize,
    ncols: usize,
    prime: u64,
    entries_col_major: *const u64,
    out: *mut *mut SymFFMatrix,
) -> i32 {
    unsafe {
        produce_ffmatrix(out, || {
            if nrows == 0 || ncols == 0 {
                return Err(invalid(
                    "matrix dimensions must be positive (got 0 rows or columns)",
                ));
            }
            let field = prime_field(prime)?;
            let nrows_u32 = u32::try_from(nrows).map_err(|_| invalid("too many matrix rows"))?;
            let ncols_u32 =
                u32::try_from(ncols).map_err(|_| invalid("too many matrix columns"))?;
            let total = nrows
                .checked_mul(ncols)
                .ok_or_else(|| invalid("matrix dimensions overflow"))?;
            if entries_col_major.is_null() {
                return Err(invalid("null matrix entries pointer"));
            }
            let raw = std::slice::from_raw_parts(entries_col_major, total);
            let mut data = Vec::with_capacity(total);
            for row in 0..nrows {
                for col in 0..ncols {
                    data.push(field.to_element(raw[col * nrows + row] % prime));
                }
            }
            Matrix::from_linear(data, nrows_u32, ncols_u32, field).map_err(failed)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffmatrix_shape(
    m: *const SymFFMatrix,
    nrows: *mut usize,
    ncols: *mut usize,
) -> i32 {
    guard(|| {
        if nrows.is_null() || ncols.is_null() {
            return Err(invalid("null output pointer"));
        }
        let m = unsafe { ffmatrix(m) }?;
        unsafe {
            write(nrows, m.nrows())?;
            write(ncols, m.ncols())
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffmatrix_prime(m: *const SymFFMatrix, out: *mut u64) -> i32 {
    guard(|| unsafe { write(out, ffmatrix(m)?.field().get_prime()) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffmatrix_get(
    m: *const SymFFMatrix,
    row: usize,
    col: usize,
    out: *mut u64,
) -> i32 {
    guard(|| {
        let m = unsafe { ffmatrix(m) }?;
        if row >= m.nrows() || col >= m.ncols() {
            return Err(invalid("matrix index out of range"));
        }
        let val = m.field().from_element(&m[(row as u32, col as u32)]);
        unsafe { write(out, val) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffmatrix_add(
    a: *const SymFFMatrix,
    b: *const SymFFMatrix,
    out: *mut *mut SymFFMatrix,
) -> i32 {
    unsafe {
        produce_ffmatrix(out, || {
            let (a, b) = (ffmatrix(a)?, ffmatrix(b)?);
            check_ffmatrix_primes(a, b)?;
            if a.nrows() != b.nrows() || a.ncols() != b.ncols() {
                return Err(invalid(format!(
                    "cannot add matrices of different dimensions: ({}, {}) vs ({}, {})",
                    a.nrows(),
                    a.ncols(),
                    b.nrows(),
                    b.ncols()
                )));
            }
            Ok(a + b)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffmatrix_sub(
    a: *const SymFFMatrix,
    b: *const SymFFMatrix,
    out: *mut *mut SymFFMatrix,
) -> i32 {
    unsafe {
        produce_ffmatrix(out, || {
            let (a, b) = (ffmatrix(a)?, ffmatrix(b)?);
            check_ffmatrix_primes(a, b)?;
            if a.nrows() != b.nrows() || a.ncols() != b.ncols() {
                return Err(invalid(format!(
                    "cannot subtract matrices of different dimensions: ({}, {}) vs ({}, {})",
                    a.nrows(),
                    a.ncols(),
                    b.nrows(),
                    b.ncols()
                )));
            }
            Ok(a - b)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffmatrix_mul(
    a: *const SymFFMatrix,
    b: *const SymFFMatrix,
    out: *mut *mut SymFFMatrix,
) -> i32 {
    unsafe {
        produce_ffmatrix(out, || {
            let (a, b) = (ffmatrix(a)?, ffmatrix(b)?);
            check_ffmatrix_primes(a, b)?;
            if a.ncols() != b.nrows() {
                return Err(invalid(format!(
                    "cannot multiply matrices with incompatible dimensions: ({}, {}) vs ({}, {})",
                    a.nrows(),
                    a.ncols(),
                    b.nrows(),
                    b.ncols()
                )));
            }
            Ok(a * b)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffmatrix_transpose(
    m: *const SymFFMatrix,
    out: *mut *mut SymFFMatrix,
) -> i32 {
    unsafe { produce_ffmatrix(out, || Ok(ffmatrix(m)?.transpose())) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffmatrix_det(m: *const SymFFMatrix, out: *mut u64) -> i32 {
    guard(|| {
        let m = unsafe { ffmatrix(m) }?;
        let d = m.det().map_err(map_matrix_error)?;
        unsafe { write(out, m.field().from_element(&d)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffmatrix_inv(
    m: *const SymFFMatrix,
    out: *mut *mut SymFFMatrix,
) -> i32 {
    unsafe { produce_ffmatrix(out, || ffmatrix(m)?.inv().map_err(map_matrix_error)) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffmatrix_solve(
    a: *const SymFFMatrix,
    b: *const SymFFMatrix,
    out: *mut *mut SymFFMatrix,
) -> i32 {
    unsafe {
        produce_ffmatrix(out, || {
            let (a, b) = (ffmatrix(a)?, ffmatrix(b)?);
            let field = check_ffmatrix_primes(a, b)?;
            if a.nrows() != b.nrows() {
                return Err(invalid(format!(
                    "row count mismatch in matrix solve: ({}, {}) vs ({}, {})",
                    a.nrows(),
                    a.ncols(),
                    b.nrows(),
                    b.ncols()
                )));
            }
            if b.ncols() == 1 {
                return a.solve(b).map_err(map_matrix_error);
            }

            let nrows = a.nrows();
            let nvars = a.ncols();
            let rhs_cols = b.ncols();
            let mut cols = Vec::with_capacity(rhs_cols);
            for col in 0..rhs_cols {
                let col_vec: Vec<_> = (0..nrows)
                    .map(|row| b[(row as u32, col as u32)])
                    .collect();
                let col_mat = Matrix::new_vec(col_vec, field.clone());
                let sol = a.solve(&col_mat).map_err(map_matrix_error)?;
                cols.push(sol.into_vec());
            }
            let mut data = Vec::with_capacity(nvars * rhs_cols);
            for row in 0..nvars {
                for col in &cols {
                    data.push(col[row]);
                }
            }
            Matrix::from_linear(data, nvars as u32, rhs_cols as u32, field).map_err(failed)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_ffmatrix_row_reduce(
    m: *const SymFFMatrix,
    out: *mut *mut SymFFMatrix,
    out_rank: *mut usize,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        if out.is_null() || out_rank.is_null() {
            return Err(invalid("null output pointer"));
        }
        let mut r = unsafe { ffmatrix(m) }?.clone();
        let rank = r.row_reduce(r.ncols() as u32);
        unsafe {
            write(out_rank, rank)?;
            write_handle(out, SymFFMatrix(r))
        }
    })
}

// ============================================================================================
// 5. General Symbolic Solver
// ============================================================================================

fn format_condition_plain(cond: &SolutionCondition) -> String {
    match cond {
        SolutionCondition::Zero(a) => format!("{} = 0", plain(a)),
        SolutionCondition::NonZero(a) => format!("{} != 0", plain(a)),
        SolutionCondition::Positive(a) => format!("{} > 0", plain(a)),
        SolutionCondition::DomainMembership { value, domain, .. } => {
            format!("{} in {domain:?}", plain(value))
        }
        other => other.to_string(),
    }
}

fn format_solution_plain(sol: &Solution) -> String {
    let assignments = sol
        .iter()
        .map(|(v, val)| format!("{} = {}", plain(&v.to_atom()), plain(val)))
        .collect::<Vec<_>>()
        .join(", ");
    let mut text = format!("{{{assignments}}}");
    if sol.is_conditional() {
        text.push_str(" where ");
        text.push_str(
            &sol.conditions()
                .iter()
                .map(format_condition_plain)
                .collect::<Vec<_>>()
                .join(" & "),
        );
    }
    text
}

fn format_solutionset_plain(set: &SolutionSet) -> String {
    let mut lines = Vec::new();
    if set.iter().next().is_none() {
        lines.push(if set.coverage() == SolveCoverage::Complete {
            "No solutions.".to_owned()
        } else {
            "No branches represented; emptiness is not established.".to_owned()
        });
    } else {
        for (i, sol) in set.iter().enumerate() {
            lines.push(format!("[{i}] {}", format_solution_plain(sol)));
        }
    }
    if !set.coverage_guard().is_empty() {
        let guard_str = set
            .coverage_guard()
            .iter()
            .map(|a| format!("{} != 0", plain(a)))
            .collect::<Vec<_>>()
            .join(" & ");
        lines.push(format!(
            "For {guard_str}; other parameter values are not covered."
        ));
    }
    lines.join("\n")
}

/// Solve `eqs[i] = 0` for `vars` over `domain` (0=Complex, 1=Real, 2=Rational, 3=Integer).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_solve(
    eqs: *const *const SymAtom,
    n_eqs: usize,
    vars: *const *const SymAtom,
    n_vars: usize,
    domain: i32,
    out: *mut *mut SymSolutionSet,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let domain = match domain {
            0 => SolveDomain::Complexes,
            1 => SolveDomain::Reals,
            2 => SolveDomain::Rationals,
            3 => SolveDomain::Integers,
            _ => return Err(invalid(format!("unknown solve domain {domain}"))),
        };
        let eqs = unsafe { atoms(eqs, n_eqs) }?;
        let vars = unsafe { atoms(vars, n_vars) }?;
        let set = Atom::solve(&eqs).over(domain).wrt(&vars).map_err(failed)?;
        unsafe { write_handle(out, SymSolutionSet(set)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_solutionset_free(ss: *mut SymSolutionSet) {
    unsafe { free(ss) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_solutionset_len(ss: *const SymSolutionSet, out: *mut usize) -> i32 {
    guard(|| unsafe { write(out, borrow(ss)?.0.len()) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_solutionset_is_complete(
    ss: *const SymSolutionSet,
    out: *mut i32,
) -> i32 {
    guard(|| unsafe {
        write(
            out,
            (borrow(ss)?.0.coverage() == SolveCoverage::Complete).into(),
        )
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_solutionset_sol_len(
    ss: *const SymSolutionSet,
    sol_idx: usize,
    out: *mut usize,
) -> i32 {
    guard(|| {
        let sol = unsafe { borrow(ss) }?
            .0
            .get(sol_idx)
            .ok_or_else(|| invalid("solution index out of range"))?;
        unsafe { write(out, sol.len()) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_solutionset_sol_get(
    ss: *const SymSolutionSet,
    sol_idx: usize,
    coord_idx: usize,
    out_var: *mut *mut SymAtom,
    out_val: *mut *mut SymAtom,
) -> i32 {
    unsafe {
        clear(out_var);
        clear(out_val);
    }
    guard(|| {
        let coord = unsafe { borrow(ss) }?
            .0
            .get(sol_idx)
            .and_then(|sol| sol.coordinates().get(coord_idx))
            .ok_or_else(|| invalid("solution or coordinate index out of range"))?;
        if out_var.is_null() || out_val.is_null() {
            return Err(invalid("null output pointer"));
        }
        unsafe { write_handle(out_var, SymAtom(coord.0.to_atom())) }?;
        unsafe { write_handle(out_val, SymAtom(coord.1.clone())) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_solutionset_to_string(
    ss: *const SymSolutionSet,
    out: *mut *mut c_char,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let text = format_solutionset_plain(&unsafe { borrow(ss) }?.0);
        unsafe { write_string(out, text) }
    })
}
