//! Expressions and symbols.

use std::{
    collections::HashMap,
    ffi::c_char,
    hash::{DefaultHasher, Hash, Hasher},
    ptr,
};

use symbolica::{
    atom::{DefaultNamespace, SymbolAttribute, SymbolBuilder},
    domains::float::FixedPrecision,
    prelude::*,
    printer::ColorMode,
    tensors::matrix::MatrixError,
    transcendental,
};

use crate::{
    NAMESPACE,
    ffi::{
        Result, borrow, clear, failed, free, guard, invalid, slice, slice_mut, text, write,
        write_handle, write_string,
    },
};

/// An immutable expression.
pub struct SymAtom(pub Atom);

impl SymAtom {
    pub fn new(atom: Atom) -> Self {
        SymAtom(atom)
    }

    pub fn as_atom(&self) -> &Atom {
        &self.0
    }

    pub fn into_atom(self) -> Atom {
        self.0
    }

    pub fn as_atom_view(&self) -> AtomView<'_> {
        self.0.as_view()
    }
}

impl From<Atom> for SymAtom {
    fn from(atom: Atom) -> Self {
        SymAtom(atom)
    }
}

/// The matches of a pattern: for every match, the sorted wildcards and their values.
pub struct SymMatches(Vec<Vec<(String, Atom)>>);

const _: () = {
    // Garbage collectors free handles on arbitrary threads, and expressions may be shared.
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<SymAtom>();
    assert_send_sync::<SymMatches>();
};

/// Borrow the expression of a handle, failing on null.
pub unsafe fn atom<'a>(a: *const SymAtom) -> Result<&'a Atom> {
    Ok(&unsafe { borrow(a) }?.0)
}

/// Clone the expressions of an array of `n` handles, failing on a null array or handle.
pub unsafe fn atoms(a: *const *const SymAtom, n: usize) -> Result<Vec<Atom>> {
    unsafe { slice(a, n) }?
        .iter()
        .map(|a| unsafe { atom(*a) }.cloned())
        .collect()
}

/// Store the atom computed by `f` in `out`, as a new handle owned by the caller. `out` is
/// nulled first, and errors and panics become a status code; see [`guard`].
pub unsafe fn produce(out: *mut *mut SymAtom, f: impl FnOnce() -> Result<Atom>) -> i32 {
    unsafe { clear(out) };
    guard(|| unsafe { write_handle(out, SymAtom(f()?)) })
}

fn indeterminate(a: &Atom) -> Result<Indeterminate> {
    Indeterminate::try_from(a.clone())
        .map_err(|_| invalid(format!("{} is not a variable or function", plain(a))))
}

/// Render options without terminal escape codes.
pub fn plain_options() -> RenderOptions {
    RenderOptions::new()
        .color_mode(ColorMode::Never)
        .color_top_level_sum(false)
        .color_builtin_symbols(false)
        .color_namespace(false)
        .bracket_level_colors(None)
}

fn plain(a: &Atom) -> String {
    a.render().with(&plain_options()).to_string()
}

/// Parse a decimal integer.
fn integer(s: &str) -> Result<Integer> {
    s.parse()
        .map_err(|e| invalid(format!("invalid integer '{s}': {e}")))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_free(a: *mut SymAtom) {
    unsafe { free(a) }
}

// Construction

const ATTRIBUTES: [SymbolAttribute; 8] = [
    SymbolAttribute::Symmetric,
    SymbolAttribute::Antisymmetric,
    SymbolAttribute::Cyclesymmetric,
    SymbolAttribute::Linear,
    SymbolAttribute::Real,
    SymbolAttribute::Integer,
    SymbolAttribute::Positive,
    SymbolAttribute::Scalar,
];

pub(crate) fn symbol_builder(name: &str, attributes: u32) -> Result<SymbolBuilder> {
    if attributes >> ATTRIBUTES.len() != 0 {
        return Err(invalid("unknown symbol attribute"));
    }
    if (attributes & 0b111).count_ones() > 1 {
        return Err(invalid(
            "a symbol can only be one of symmetric, antisymmetric and cyclesymmetric",
        ));
    }
    let namespace = DefaultNamespace {
        namespace: NAMESPACE.into(),
        data: "",
        file: "".into(),
        line: 0,
    };
    let mut builder = SymbolBuilder::new(namespace.attach_namespace(name));
    if attributes != 0 {
        let attributes: Vec<_> = (0..ATTRIBUTES.len())
            .filter(|i| attributes >> i & 1 == 1)
            .map(|i| ATTRIBUTES[i].clone())
            .collect();
        builder = builder.with_attributes(attributes);
    }
    Ok(builder)
}

/// Get or define a symbol. Bit `i` of `attributes` selects `ATTRIBUTES[i]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_symbol(
    name: *const c_char,
    len: usize,
    attributes: u32,
    out: *mut *mut SymAtom,
) -> i32 {
    unsafe {
        produce(out, || {
            let name = text(name, len)?;
            let builder = symbol_builder(name, attributes)?;
            Ok(Atom::var(builder.build().map_err(failed)?))
        })
    }
}

/// Parse an expression in Symbolica syntax.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_parse(
    input: *const c_char,
    len: usize,
    out: *mut *mut SymAtom,
) -> i32 {
    unsafe {
        produce(out, || {
            let settings = ParseSettings::symbolica();
            let input = text(input, len)?;
            if input.contains('\0') {
                // The parser would silently stop here.
                return Err(invalid("the input contains a NUL byte"));
            }
            Atom::parse(input, NAMESPACE, settings).map_err(failed)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_from_i64(value: i64, out: *mut *mut SymAtom) -> i32 {
    unsafe { produce(out, || Ok(Atom::num(value))) }
}

/// Create `num/den` from decimal integers of arbitrary size.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_from_ratio(
    num: *const c_char,
    num_len: usize,
    den: *const c_char,
    den_len: usize,
    out: *mut *mut SymAtom,
) -> i32 {
    unsafe {
        produce(out, || {
            let num = integer(text(num, num_len)?)?;
            let den = integer(text(den, den_len)?)?;
            if den.is_zero() {
                return Err(invalid("zero denominator"));
            }
            Ok(Atom::num(Rational::from((num, den))))
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_from_f64(value: f64, out: *mut *mut SymAtom) -> i32 {
    unsafe {
        produce(out, || {
            if !value.is_finite() {
                return Err(invalid("cannot convert non-finite float to an expression"));
            }
            Ok(Atom::num(value))
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_from_complex_f64(
    re: f64,
    im: f64,
    out: *mut *mut SymAtom,
) -> i32 {
    unsafe {
        produce(out, || {
            if !re.is_finite() || !im.is_finite() {
                return Err(invalid("cannot convert non-finite complex float to an expression"));
            }
            let float = |x| Float::with_val(53, x);
            Ok(Atom::num(Complex::new(float(re), float(im))))
        })
    }
}

/// Parse a decimal float with `binary_precision` bits.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_from_decimal(
    value: *const c_char,
    len: usize,
    binary_precision: u32,
    out: *mut *mut SymAtom,
) -> i32 {
    unsafe {
        produce(out, || {
            if binary_precision == 0 {
                return Err(invalid("the precision must be positive"));
            }
            let value = text(value, len)?;
            let value = Float::parse(value, Some(binary_precision)).map_err(invalid)?;
            Ok(Atom::num(value))
        })
    }
}

/// Apply the symbol `f` to `args`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_call(
    f: *const SymAtom,
    args: *const *const SymAtom,
    n_args: usize,
    out: *mut *mut SymAtom,
) -> i32 {
    unsafe {
        produce(out, || {
            let f = atom(f)?;
            let AtomView::Var(v) = f.as_view() else {
                return Err(invalid(format!("{} is not a symbol", plain(f))));
            };
            let mut builder = FunctionBuilder::new(v.get_symbol());
            for arg in slice(args, n_args)? {
                builder = builder.add_arg(atom(*arg)?);
            }
            Ok(builder.finish())
        })
    }
}

// Inspection

/// Structural equality.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_eq(a: *const SymAtom, b: *const SymAtom, out: *mut i32) -> i32 {
    guard(|| unsafe { write(out, (atom(a)? == atom(b)?).into()) })
}

/// A hash that is consistent with `sym_atom_eq` within this process.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_hash(a: *const SymAtom, out: *mut u64) -> i32 {
    guard(|| {
        let mut hasher = DefaultHasher::new();
        unsafe { atom(a) }?.hash(&mut hasher);
        unsafe { write(out, hasher.finish()) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_byte_size(a: *const SymAtom, out: *mut usize) -> i32 {
    guard(|| unsafe { write(out, atom(a)?.as_view().get_byte_size()) })
}

/// Print in format 0 (plain), 1 (LaTeX) or 2 (canonical, machine-readable).
/// At most `max_terms` top-level terms are printed, unless it is 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_to_string(
    a: *const SymAtom,
    format: i32,
    max_terms: usize,
    out: *mut *mut c_char,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let a = unsafe { atom(a) }?;
        let max_terms = (max_terms > 0).then_some(max_terms);
        let options = match format {
            0 => plain_options(),
            1 => RenderOptions::latex(),
            2 => return unsafe { write_string(out, a.to_canonical_string()) },
            _ => return Err(invalid("unknown print format")),
        };
        let options = options.max_terms(max_terms);
        unsafe { write_string(out, a.render().with(&options).to_string()) }
    })
}

/// Classify a number: 0 (not a finite number), 1 (exact real), 2 (exact complex),
/// 3 (real float) or 4 (complex float).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_number_kind(a: *const SymAtom, out: *mut i32) -> i32 {
    guard(|| {
        let kind = match Coefficient::try_from(unsafe { atom(a) }?) {
            Ok(Coefficient::Complex(c)) => 1 + i32::from(!c.im.is_zero()),
            Ok(Coefficient::Float(c)) => 3 + i32::from(!c.im.is_zero()),
            _ => 0,
        };
        unsafe { write(out, kind) }
    })
}

/// Expression AST node kind: 0 Num, 1 Var, 2 Add, 3 Mul, 4 Pow, 5 Fun.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_type(a: *const SymAtom, out: *mut i32) -> i32 {
    guard(|| {
        let kind = match unsafe { atom(a) }?.as_view() {
            AtomView::Num(_) => 0,
            AtomView::Var(_) => 1,
            AtomView::Add(_) => 2,
            AtomView::Mul(_) => 3,
            AtomView::Pow(_) => 4,
            AtomView::Fun(_) => 5,
        };
        unsafe { write(out, kind) }
    })
}

/// Number of child subexpressions (0 for Num and Var, 2 for Pow, arity for Add/Mul/Fun).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_nargs(a: *const SymAtom, out: *mut usize) -> i32 {
    guard(|| {
        let n = match unsafe { atom(a) }?.as_view() {
            AtomView::Num(_) | AtomView::Var(_) => 0,
            AtomView::Add(v) => v.get_nargs(),
            AtomView::Mul(v) => v.get_nargs(),
            AtomView::Pow(_) => 2,
            AtomView::Fun(v) => v.get_nargs(),
        };
        unsafe { write(out, n) }
    })
}

/// Get the `index`-th child subexpression (0-based).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_arg(
    a: *const SymAtom,
    index: usize,
    out: *mut *mut SymAtom,
) -> i32 {
    unsafe {
        produce(out, || match atom(a)?.as_view() {
            AtomView::Add(v) => v
                .iter()
                .nth(index)
                .map(|c| c.to_owned())
                .ok_or_else(|| invalid("child index out of range")),
            AtomView::Mul(v) => v
                .iter()
                .nth(index)
                .map(|c| c.to_owned())
                .ok_or_else(|| invalid("child index out of range")),
            AtomView::Pow(v) => match index {
                0 => Ok(v.get_base().to_owned()),
                1 => Ok(v.get_exp().to_owned()),
                _ => Err(invalid("child index out of range")),
            },
            AtomView::Fun(v) => v
                .iter()
                .nth(index)
                .map(|c| c.to_owned())
                .ok_or_else(|| invalid("child index out of range")),
            AtomView::Num(_) | AtomView::Var(_) => Err(invalid("expression has no children")),
        })
    }
}

/// Symbol of a variable or function head, as a variable expression.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_head(a: *const SymAtom, out: *mut *mut SymAtom) -> i32 {
    unsafe {
        produce(out, || match atom(a)?.as_view() {
            AtomView::Var(v) => Ok(Atom::var(v.get_symbol())),
            AtomView::Fun(v) => Ok(Atom::var(v.get_symbol())),
            _ => Err(invalid("expression does not have a symbol head")),
        })
    }
}

/// Write the real (`part` 0) or imaginary (`part` 1) part of an exact number as `num/den`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_to_ratio(
    a: *const SymAtom,
    part: i32,
    num: *mut *mut c_char,
    den: *mut *mut c_char,
) -> i32 {
    unsafe {
        clear(num);
        clear(den);
    }
    guard(|| {
        let Ok(Coefficient::Complex(c)) = Coefficient::try_from(unsafe { atom(a) }?) else {
            return Err(invalid("the expression is not an exact number"));
        };
        let value = match part {
            0 => c.re,
            1 => c.im,
            _ => return Err(invalid("the part must be 0 or 1")),
        };
        if num.is_null() || den.is_null() {
            return Err(invalid("null output pointer"));
        }
        unsafe { write_string(num, value.numerator().to_string()) }?;
        unsafe { write_string(den, value.denominator().to_string()) }
    })
}

/// Round a number to double precision and write its real and imaginary part to `out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_to_complex_f64(a: *const SymAtom, out: *mut f64) -> i32 {
    guard(|| {
        let value = match Coefficient::try_from(unsafe { atom(a) }?) {
            Ok(Coefficient::Complex(c)) => [c.re.to_f64(), c.im.to_f64()],
            Ok(Coefficient::Float(c)) => [c.re.to_f64(), c.im.to_f64()],
            _ => return Err(invalid("the expression is not a number")),
        };
        unsafe { slice_mut(out, 2) }?.copy_from_slice(&value);
        Ok(())
    })
}

// Arithmetic and algebra

macro_rules! unary {
    ($($(#[$doc:meta])* $name:ident: $f:expr;)*) => {$(
        $(#[$doc])*
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(a: *const SymAtom, out: *mut *mut SymAtom) -> i32 {
            let f: fn(&Atom) -> Atom = $f;
            unsafe { produce(out, || Ok(f(atom(a)?))) }
        }
    )*};
}

unary! {
    sym_atom_neg: |a| -a;
    sym_atom_sin: |a| a.sin();
    sym_atom_cos: |a| a.cos();
    sym_atom_tan: |a| FunctionBuilder::new(transcendental::tan()).add_arg(a).finish();
    sym_atom_exp: |a| a.exp();
    sym_atom_log: |a| a.log();
    sym_atom_sqrt: |a| a.sqrt();
    sym_atom_expand: |a| a.expand();
    sym_atom_factor: |a| a.factor();
    sym_atom_together: |a| a.together();
    sym_atom_cancel: |a| a.cancel();
}

macro_rules! binary {
    ($($(#[$doc:meta])* $name:ident: $f:expr;)*) => {$(
        $(#[$doc])*
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(
            a: *const SymAtom,
            b: *const SymAtom,
            out: *mut *mut SymAtom,
        ) -> i32 {
            let f: fn(&Atom, &Atom) -> Result<Atom> = $f;
            unsafe { produce(out, || f(atom(a)?, atom(b)?)) }
        }
    )*};
}

binary! {
    sym_atom_add: |a, b| Ok(a + b);
    sym_atom_sub: |a, b| Ok(a - b);
    sym_atom_mul: |a, b| Ok(a * b);
    sym_atom_div: |a, b| Ok(a / b);
    sym_atom_pow: |a, b| Ok(a.pow(b));
    /// Expand with respect to the variable or function `b` only.
    sym_atom_expand_in: |a, b| {
        indeterminate(b)?;
        Ok(a.expand_in(b))
    };
    sym_atom_derivative: |a, b| Ok(a.derivative(indeterminate(b)?));
    /// Collect powers of the variable or function `b`.
    sym_atom_collect: |a, b| {
        indeterminate(b)?;
        Ok(a.collect::<i32>(b))
    };
    /// Collect every occurrence of the symbol `b`, including as a function head.
    sym_atom_collect_symbol: |a, b| {
        let symbol = b.get_symbol().ok_or_else(|| invalid(format!("{} is not a symbol", plain(b))))?;
        Ok(a.collect_symbol::<i32>(symbol))
    };
    /// Partial fraction decomposition in the variable `b`.
    sym_atom_apart: |a, b| Ok(a.apart(indeterminate(b)?));
}

/// Coefficient of `var^power` after expanding in `var`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_coefficient(
    a: *const SymAtom,
    var: *const SymAtom,
    power: i64,
    out: *mut *mut SymAtom,
) -> i32 {
    unsafe {
        produce(out, || {
            let var = atom(var)?;
            indeterminate(var)?;
            let key = var.pow(power);
            let expanded = atom(a)?.expand_in(var);
            if i32::try_from(power).is_ok() {
                let terms = expanded.coefficient_list::<i32>(std::slice::from_ref(var));
                Ok(terms
                    .into_iter()
                    .find_map(|(k, c)| (k == key).then_some(c))
                    .unwrap_or_default())
            } else {
                Ok(expanded.coefficient(&key))
            }
        })
    }
}

/// Series in `var` around `point` up to the power `depth_num/depth_den`, which counts from
/// the lowest appearing power if `relative` is nonzero. The remainder is dropped.
///
/// Legacy: kept for C ABI compatibility; SymbolicaCAPI.jl uses the `Series` handles
/// (`sym_series_from_atom`), which keep the order of the remainder.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_series(
    a: *const SymAtom,
    var: *const SymAtom,
    point: *const SymAtom,
    depth_num: i64,
    depth_den: i64,
    relative: i32,
    out: *mut *mut SymAtom,
) -> i32 {
    unsafe {
        produce(out, || {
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
            let series = atom(a)?.series(var, atom(point)?, depth).map_err(failed)?;
            Ok(series.to_atom())
        })
    }
}

/// Solve linear equations `system[i] = 0` and write one solution per variable to `out`.
/// Fails unless the system is linear and has a unique solution for generic parameters.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_solve_linear_system(
    system: *const *const SymAtom,
    n_equations: usize,
    vars: *const *const SymAtom,
    n_vars: usize,
    out: *mut *mut SymAtom,
) -> i32 {
    guard(|| {
        let out = unsafe { slice_mut(out, n_vars) }?;
        out.fill(ptr::null_mut());
        let system = unsafe { atoms(system, n_equations) }?;
        let vars = unsafe { atoms(vars, n_vars) }?;
        for var in &vars {
            indeterminate(var)?;
        }
        let (matrix, rhs) = Atom::system_to_matrix::<u32, _, _>(&system, &vars).map_err(failed)?;
        let solution = matrix
            .solve(&rhs)
            .map_err(|e| match e {
                MatrixError::Underdetermined { rank, .. } => {
                    failed(format!("The system is underdetermined with rank {rank}"))
                }
                e => failed(e),
            })?
            .into_vec();
        let solution: Vec<_> = solution.iter().map(|x| x.to_expression()).collect();
        for (slot, value) in out.iter_mut().zip(solution) {
            *slot = Box::into_raw(Box::new(SymAtom(value)));
        }
        Ok(())
    })
}

// Pattern matching

/// Replace in one pass every match of `patterns[i]` by `rhs[i]`, trying rules in order.
/// `changed` is set to whether anything matched.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_replace(
    a: *const SymAtom,
    patterns: *const *const SymAtom,
    rhs: *const *const SymAtom,
    n_rules: usize,
    changed: *mut i32,
    out: *mut *mut SymAtom,
) -> i32 {
    unsafe {
        produce(out, || {
            let rules = slice(patterns, n_rules)?
                .iter()
                .zip(slice(rhs, n_rules)?)
                .map(|(pattern, rhs)| {
                    let (pattern, rhs) = (atom(*pattern)?.to_pattern(), atom(*rhs)?.to_pattern());
                    if let Some(w) = pattern.find_new_wildcard(&rhs) {
                        return Err(invalid(format!(
                            "wildcard {} does not appear in the pattern",
                            w.get_stripped_name()
                        )));
                    }
                    Ok(Replacement::new(pattern, rhs))
                })
                .collect::<Result<Vec<_>>>()?;
            let a = atom(a)?;
            let mut result = Atom::new();
            let matched = a.replace_multiple_into(&rules, &mut result);
            write(changed, (matched && result != *a).into())?;
            Ok(result)
        })
    }
}

/// Find all matches of `pattern` in `a` and its subexpressions.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_matches(
    a: *const SymAtom,
    pattern: *const SymAtom,
    out: *mut *mut SymMatches,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let a = unsafe { atom(a) }?;
        let pattern = unsafe { atom(pattern) }?.to_pattern();
        let matches = a
            .pattern_match(&pattern, None, None)
            .map(|m| {
                let mut m: Vec<_> = m
                    .into_iter()
                    .map(|(k, v)| (k.get_stripped_name().to_owned(), v))
                    .collect();
                m.sort_by(|a, b| a.0.cmp(&b.0));
                m
            })
            .collect();
        unsafe { write_handle(out, SymMatches(matches)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_matches_free(m: *mut SymMatches) {
    unsafe { free(m) }
}

/// Number of matches.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_matches_len(m: *const SymMatches, out: *mut usize) -> i32 {
    guard(|| unsafe { write(out, borrow(m)?.0.len()) })
}

/// Number of wildcards bound by match `i`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_matches_bindings(
    m: *const SymMatches,
    i: usize,
    out: *mut usize,
) -> i32 {
    guard(|| {
        let m = unsafe { borrow(m) }?.0.get(i);
        unsafe { write(out, m.ok_or_else(|| invalid("index out of range"))?.len()) }
    })
}

/// Copy the name and value of wildcard `j` of match `i`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_matches_get(
    m: *const SymMatches,
    i: usize,
    j: usize,
    name: *mut *mut c_char,
    value: *mut *mut SymAtom,
) -> i32 {
    unsafe {
        clear(name);
        clear(value);
    }
    guard(|| {
        let binding = unsafe { borrow(m) }?.0.get(i).and_then(|m| m.get(j));
        let (k, v) = binding.ok_or_else(|| invalid("index out of range"))?;
        if name.is_null() || value.is_null() {
            return Err(invalid("null output pointer"));
        }
        unsafe { write_string(name, k.clone()) }?;
        unsafe { write_handle(value, SymAtom(v.clone())) }
    })
}

// Numerical evaluation at a single point

unsafe fn evaluate<T>(
    a: *const SymAtom,
    keys: *const *const SymAtom,
    values: *const T,
    n: usize,
    out: *mut T,
) -> i32
where
    T: ElementaryFunctions + EvaluationDomain + FixedPrecision + Copy,
{
    guard(|| {
        let keys = unsafe { atoms(keys, n) }?;
        let values = unsafe { slice(values, n) }?;
        let map: HashMap<_, _> = keys
            .iter()
            .map(|k| k.as_view())
            .zip(values.iter().copied())
            .collect();
        let result = unsafe { atom(a) }?.evaluate(&map).map_err(failed)?;
        unsafe { write(out, result) }
    })
}

/// Evaluate over the reals, with `keys[i]` set to `values[i]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_evaluate(
    a: *const SymAtom,
    keys: *const *const SymAtom,
    values: *const f64,
    n: usize,
    out: *mut f64,
) -> i32 {
    unsafe { evaluate(a, keys, values, n, out) }
}

/// Evaluate over the complex numbers, given as `[re, im]` pairs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_evaluate_complex(
    a: *const SymAtom,
    keys: *const *const SymAtom,
    values: *const f64,
    n: usize,
    out: *mut f64,
) -> i32 {
    // `Complex` is `repr(C)` with the fields `re` and `im`.
    unsafe { evaluate(a, keys, values.cast::<Complex<f64>>(), n, out.cast()) }
}
