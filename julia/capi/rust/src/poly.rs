//! Multivariate polynomials over the rationals.

use std::{borrow::Cow, ffi::c_char, sync::Arc};

use symbolica::{
    domains::{SelfRing, rational::RationalField},
    prelude::*,
};

use crate::{
    atom::{SymAtom, atom, atoms, plain_options, produce},
    ffi::{Result, borrow, clear, failed, free, guard, invalid, write, write_handle, write_string},
};

pub(crate) type Polynomial = MultivariatePolynomial<RationalField, u16>;

/// An immutable polynomial.
pub struct SymPoly(pub(crate) Polynomial);

/// A factorization into a rational constant and nonconstant factors with multiplicities.
pub struct SymFactors {
    constant: Rational,
    factors: Vec<(Polynomial, usize)>,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<SymPoly>();
    assert_send_sync::<SymFactors>();
};

unsafe fn poly<'a>(p: *const SymPoly) -> Result<&'a Polynomial> {
    Ok(&unsafe { borrow(p) }?.0)
}

unsafe fn produce_poly(out: *mut *mut SymPoly, f: impl FnOnce() -> Result<Polynomial>) -> i32 {
    unsafe { clear(out) };
    guard(|| unsafe { write_handle(out, SymPoly(f()?)) })
}

/// Bring two polynomials to a common variable map.
fn unify<'a>(a: &'a Polynomial, b: &'a Polynomial) -> (Cow<'a, Polynomial>, Cow<'a, Polynomial>) {
    if a.variables() == b.variables() {
        return (Cow::Borrowed(a), Cow::Borrowed(b));
    }
    let (mut a, mut b) = (a.clone(), b.clone());
    a.unify_variables(&mut b);
    (Cow::Owned(a), Cow::Owned(b))
}

/// Exponents are 16 bit and would silently wrap around in release builds.
fn check_degrees(a: &Polynomial, degree: impl Fn(usize, u64) -> u64) -> Result<()> {
    match (0..a.nvars()).all(|i| degree(i, a.degree(i).into()) <= u64::from(u16::MAX)) {
        true => Ok(()),
        false => Err(failed(format!("the degree exceeds {}", u16::MAX))),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_poly_free(p: *mut SymPoly) {
    unsafe { free(p) }
}

/// Convert an expression. `vars` fixes the first variables and their order. Further variables
/// and non-polynomial parts become additional variables.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_poly_from_atom(
    a: *const SymAtom,
    vars: *const *const SymAtom,
    n_vars: usize,
    out: *mut *mut SymPoly,
) -> i32 {
    unsafe {
        produce_poly(out, || {
            let vars = atoms(vars, n_vars)?
                .into_iter()
                .map(PolyVariable::try_from)
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(invalid)?;
            if (1..vars.len()).any(|i| vars[..i].contains(&vars[i])) {
                return Err(invalid("a variable is given more than once"));
            }
            let vars = (!vars.is_empty()).then(|| Arc::new(vars));
            // Powers of sums are expanded during conversion, so use u32 exponents first
            // and verify degrees fit in u16 before narrowing.
            let poly: MultivariatePolynomial<RationalField, u32> =
                atom(a)?.try_to_polynomial(&Q, vars).map_err(failed)?;
            for i in 0..poly.nvars() {
                if poly.degree(i) > u32::from(u16::MAX) {
                    return Err(failed(format!("the degree exceeds {}", u16::MAX)));
                }
            }
            Ok(poly.map_exp(|&e| e as u16))
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_poly_to_atom(p: *const SymPoly, out: *mut *mut SymAtom) -> i32 {
    unsafe { produce(out, || Ok(poly(p)?.to_expression())) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_poly_to_string(
    p: *const SymPoly,
    latex: i32,
    out: *mut *mut c_char,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let options = if latex == 0 {
            plain_options()
        } else {
            PrintOptions::latex()
        };
        let s = unsafe { poly(p) }?.format_string(&options, PrintState::new());
        unsafe { write_string(out, s) }
    })
}

/// Mathematical equality, independent of the variable order.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_poly_eq(a: *const SymPoly, b: *const SymPoly, out: *mut i32) -> i32 {
    guard(|| {
        let (a, b) = unify(unsafe { poly(a) }?, unsafe { poly(b) }?);
        unsafe { write(out, (a == b).into()) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_poly_neg(p: *const SymPoly, out: *mut *mut SymPoly) -> i32 {
    unsafe { produce_poly(out, || Ok(-poly(p)?.clone())) }
}

macro_rules! binary {
    ($($(#[$doc:meta])* $name:ident: $f:expr;)*) => {$(
        $(#[$doc])*
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            a: *const SymPoly,
            b: *const SymPoly,
            out: *mut *mut SymPoly,
        ) -> i32 {
            let f: fn(&Polynomial, &Polynomial) -> Result<Polynomial> = $f;
            unsafe {
                produce_poly(out, || {
                    let (a, b) = unify(poly(a)?, poly(b)?);
                    f(&a, &b)
                })
            }
        }
    )*};
}

fn quot_rem(a: &Polynomial, b: &Polynomial) -> Result<(Polynomial, Polynomial)> {
    if b.is_zero() {
        return Err(failed("polynomial division by zero"));
    }
    Ok(a.quot_rem(b, false))
}

binary! {
    sym_poly_add: |a, b| Ok(a.clone() + b.clone());
    sym_poly_sub: |a, b| Ok(a.clone() - b.clone());
    sym_poly_mul: |a, b| {
        check_degrees(a, |i, d| d + u64::from(b.degree(i)))?;
        Ok(a * b)
    };
    /// Quotient of the multivariate division in lexicographic order.
    sym_poly_div: |a, b| Ok(quot_rem(a, b)?.0);
    /// Remainder of the multivariate division in lexicographic order.
    sym_poly_rem: |a, b| Ok(quot_rem(a, b)?.1);
    sym_poly_gcd: |a, b| Ok(a.gcd(b));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_poly_pow(
    p: *const SymPoly,
    power: u32,
    out: *mut *mut SymPoly,
) -> i32 {
    unsafe {
        produce_poly(out, || {
            let p = poly(p)?;
            check_degrees(p, |_, d| d * u64::from(power))?;
            Ok(p.pow(power as usize))
        })
    }
}

/// The gcd of the coefficients, as a rational number.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_poly_content(p: *const SymPoly, out: *mut *mut SymAtom) -> i32 {
    unsafe { produce(out, || Ok(Atom::num(poly(p)?.content()))) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_poly_nterms(p: *const SymPoly, out: *mut usize) -> i32 {
    guard(|| unsafe { write(out, poly(p)?.nterms()) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_poly_nvars(p: *const SymPoly, out: *mut usize) -> i32 {
    guard(|| unsafe { write(out, poly(p)?.nvars()) })
}

/// Variable `i` of the polynomial.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_poly_variable(
    p: *const SymPoly,
    i: usize,
    out: *mut *mut SymAtom,
) -> i32 {
    unsafe {
        produce(out, || {
            let variable = poly(p)?.variables().get(i);
            Ok(variable
                .ok_or_else(|| invalid("index out of range"))?
                .to_atom())
        })
    }
}

/// Degree in `var`, which is 0 if it does not occur.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_poly_degree(
    p: *const SymPoly,
    var: *const SymAtom,
    out: *mut u32,
) -> i32 {
    guard(|| {
        let p = unsafe { poly(p) }?;
        let var = PolyVariable::try_from(unsafe { atom(var) }?.clone()).map_err(invalid)?;
        let index = p.variables().iter().position(|v| *v == var);
        unsafe { write(out, index.map_or(0, |i| p.degree(i).into())) }
    })
}

/// Factor over the rationals.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_poly_factor(p: *const SymPoly, out: *mut *mut SymFactors) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let p = unsafe { poly(p) }?;
        let mut result = SymFactors {
            constant: if p.is_zero() { 0 } else { 1 }.into(),
            factors: vec![],
        };
        if p.is_constant() {
            result.constant = p.get_constant();
        } else {
            for (f, multiplicity) in p.factor() {
                if f.is_constant() {
                    let power = Q.pow(&f.get_constant(), multiplicity as u64);
                    result.constant = &result.constant * &power;
                } else {
                    result.factors.push((f, multiplicity));
                }
            }
        }
        unsafe { write_handle(out, result) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_factors_free(f: *mut SymFactors) {
    unsafe { free(f) }
}

/// Number of nonconstant factors.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_factors_len(f: *const SymFactors, out: *mut usize) -> i32 {
    guard(|| unsafe { write(out, borrow(f)?.factors.len()) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_factors_constant(f: *const SymFactors, out: *mut *mut SymAtom) -> i32 {
    unsafe { produce(out, || Ok(Atom::num(borrow(f)?.constant.clone()))) }
}

/// Copy factor `i` and its multiplicity.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_factors_get(
    f: *const SymFactors,
    i: usize,
    multiplicity: *mut usize,
    out: *mut *mut SymPoly,
) -> i32 {
    unsafe {
        produce_poly(out, || {
            let factor = borrow(f)?.factors.get(i);
            let (p, m) = factor.ok_or_else(|| invalid("index out of range"))?;
            write(multiplicity, *m)?;
            Ok(p.clone())
        })
    }
}
