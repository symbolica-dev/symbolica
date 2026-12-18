//! Pattern conditions, composable transformers, VEGAS numerical integration,
//! graphs, and binary expression serialization.

use std::{
    cmp::Ordering,
    ffi::{CStr, CString, c_char, c_void},
    io::Cursor,
    panic::{AssertUnwindSafe, catch_unwind},
    ptr,
    sync::{Mutex, MutexGuard},
};

use symbolica::{
    graph::Graph,
    prelude::*,
    state::Workspace,
    transformer::{TransformerError, TransformerState},
};

use crate::{
    atom::{SymAtom, atom, plain_options, produce},
    eval::{SymCompiledEvaluator, sym_compiled_evaluate, sym_compiled_shape},
    ffi::{
        Result, borrow, clear, failed, free, guard, invalid, last_error, slice, slice_mut, write,
        write_handle, write_string,
    },
};

/// A pattern-matching condition restricting wildcard matches.
pub struct SymCondition(pub Condition<PatternRestriction>);

/// A composable chain of expression transformations.
pub struct SymTransformer(Mutex<Vec<Transformer>>);

/// An adaptive continuous VEGAS grid for Monte Carlo numerical integration.
pub struct SymIntegrator(Mutex<ContinuousGrid<f64>>);

/// A multigraph with `i64` node and edge labels.
pub struct SymGraph(Mutex<Graph<i64, i64>>);

/// C integrand callback: `(coords_ptr, dims, userdata) -> f(coords)`.
pub type SymIntegrandFn = unsafe extern "C" fn(*const f64, usize, *mut c_void) -> f64;

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<SymCondition>();
    assert_send_sync::<SymTransformer>();
    assert_send_sync::<SymIntegrator>();
    assert_send_sync::<SymGraph>();
};

fn lock_or_recover<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn plain(a: &Atom) -> String {
    a.render().with(&plain_options()).to_string()
}

fn indeterminate(a: &Atom) -> Result<Indeterminate> {
    Indeterminate::try_from(a.clone())
        .map_err(|_| invalid(format!("{} is not a variable or function", plain(a))))
}

fn wildcard_symbol(a: &Atom) -> Result<Symbol> {
    match a.as_view() {
        AtomView::Var(v) if v.get_wildcard_level() > 0 => Ok(v.get_symbol()),
        _ => Err(invalid(format!("{} is not a wildcard symbol", plain(a)))),
    }
}

fn atom_type_from_i32(kind: i32) -> Result<AtomType> {
    match kind {
        0 => Ok(AtomType::Num),
        1 => Ok(AtomType::Var),
        2 => Ok(AtomType::Add),
        3 => Ok(AtomType::Mul),
        4 => Ok(AtomType::Pow),
        5 => Ok(AtomType::Fun),
        _ => Err(invalid("unknown atom type")),
    }
}

fn exact_numeric_value(atom: AtomView<'_>) -> Option<Complex<Rational>> {
    let AtomView::Num(n) = atom else {
        return None;
    };
    match n.get_coeff_view().to_owned() {
        Coefficient::Complex(value) => Some(value),
        Coefficient::Float(value) => Some(Complex::new(
            value.re.try_to_rational()?,
            value.im.try_to_rational()?,
        )),
        _ => None,
    }
}

fn equal_atoms(lhs: AtomView<'_>, rhs: AtomView<'_>) -> bool {
    if let (Some(a), Some(b)) = (exact_numeric_value(lhs), exact_numeric_value(rhs)) {
        a == b
    } else {
        lhs == rhs
    }
}

fn compare_real_atoms(lhs: AtomView<'_>, rhs: AtomView<'_>) -> Option<Ordering> {
    if let (Some(a), Some(b)) = (exact_numeric_value(lhs), exact_numeric_value(rhs)) {
        return (a.im.is_zero() && b.im.is_zero()).then(|| a.re.cmp(&b.re));
    }
    if !lhs.is_real().is_true() || !rhs.is_real().is_true() {
        return None;
    }
    let difference = lhs - rhs;
    if difference == Atom::Zero {
        Some(Ordering::Equal)
    } else if difference.is_positive().is_true() {
        Some(Ordering::Greater)
    } else if (-difference).is_positive().is_true() {
        Some(Ordering::Less)
    } else {
        None
    }
}

fn matching_relation(value: Relation) -> Result<PatternRestriction> {
    let (lhs, rhs) = match &value {
        Relation::Eq(a, b)
        | Relation::Ne(a, b)
        | Relation::Lt(a, b)
        | Relation::Le(a, b)
        | Relation::Gt(a, b)
        | Relation::Ge(a, b) => (a, b),
        _ => unreachable!(),
    };
    let mut wildcards = Vec::new();
    let mut valid = true;
    for operand in [lhs, rhs] {
        operand.visitor(&mut |p| match p {
            Pattern::Wildcard(name, _) => wildcards.push(*name),
            Pattern::Transformer(_) | Pattern::Alternative(_) => valid = false,
            Pattern::Fn(name, _) if name.get_wildcard_level() > 0 => valid = false,
            _ => {}
        });
    }
    if !valid {
        return Err(invalid(
            "matching comparisons require expression operands with fixed function names",
        ));
    }
    Ok(PatternRestriction::MatchStack(Box::new(
        move |stack: &MatchStack| {
            if wildcards.iter().any(|name| stack.get(*name).is_none()) {
                return ConditionResult::Inconclusive;
            }
            let (a, b) = match &value {
                Relation::Eq(a, b)
                | Relation::Ne(a, b)
                | Relation::Lt(a, b)
                | Relation::Le(a, b)
                | Relation::Gt(a, b)
                | Relation::Ge(a, b) => (a, b),
                _ => unreachable!(),
            };
            let a = a.replace_wildcards_with_matches(stack);
            let b = b.replace_wildcards_with_matches(stack);
            match value {
                Relation::Eq(..) => equal_atoms(a.as_view(), b.as_view()).into(),
                Relation::Ne(..) => (!equal_atoms(a.as_view(), b.as_view())).into(),
                _ => {
                    let Some(order) = compare_real_atoms(a.as_view(), b.as_view()) else {
                        return ConditionResult::Inconclusive;
                    };
                    match value {
                        Relation::Lt(..) => order.is_lt(),
                        Relation::Le(..) => order.is_le(),
                        Relation::Gt(..) => order.is_gt(),
                        Relation::Ge(..) => order.is_ge(),
                        _ => unreachable!(),
                    }
                    .into()
                }
            }
        },
    )))
}

unsafe fn produce_condition(
    out: *mut *mut SymCondition,
    f: impl FnOnce() -> Result<Condition<PatternRestriction>>,
) -> i32 {
    unsafe { clear(out) };
    guard(|| unsafe { write_handle(out, SymCondition(f()?)) })
}

fn last_error_message() -> String {
    let ptr = last_error();
    if ptr.is_null() {
        return "unknown error".into();
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

// ============================================================================
// 1. Pattern Conditions and Conditional Replacement
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_condition_free(c: *mut SymCondition) {
    unsafe { free(c) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_condition_and(
    a: *const SymCondition,
    b: *const SymCondition,
    out: *mut *mut SymCondition,
) -> i32 {
    unsafe {
        produce_condition(out, || {
            let a = borrow(a)?.0.clone();
            let b = borrow(b)?.0.clone();
            Ok(a & b)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_condition_or(
    a: *const SymCondition,
    b: *const SymCondition,
    out: *mut *mut SymCondition,
) -> i32 {
    unsafe {
        produce_condition(out, || {
            let a = borrow(a)?.0.clone();
            let b = borrow(b)?.0.clone();
            Ok(a | b)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_condition_not(
    a: *const SymCondition,
    out: *mut *mut SymCondition,
) -> i32 {
    unsafe {
        produce_condition(out, || {
            let a = borrow(a)?.0.clone();
            Ok(!a)
        })
    }
}

/// Restrict `wild` to match only expressions of `atom_type`:
/// 0 Num, 1 Var, 2 Add, 3 Mul, 4 Pow, 5 Fun.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_condition_req_type(
    wild: *const SymAtom,
    atom_type: i32,
    out: *mut *mut SymCondition,
) -> i32 {
    unsafe {
        produce_condition(out, || {
            let name = wildcard_symbol(atom(wild)?)?;
            let ty = atom_type_from_i32(atom_type)?;
            Ok(name.restrict(WildcardRestriction::IsAtomType(ty)))
        })
    }
}

/// Restrict `wild` to match only itself literally.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_condition_req_lit(
    wild: *const SymAtom,
    out: *mut *mut SymCondition,
) -> i32 {
    unsafe {
        produce_condition(out, || {
            let name = wildcard_symbol(atom(wild)?)?;
            Ok(name.restrict(WildcardRestriction::IsLiteralWildcard(name)))
        })
    }
}

/// Restrict the match length of `wild` to `[min_len, max_len]` (or `>= min_len` when `has_max == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_condition_req_len(
    wild: *const SymAtom,
    min_len: usize,
    max_len: usize,
    has_max: i32,
    out: *mut *mut SymCondition,
) -> i32 {
    unsafe {
        produce_condition(out, || {
            let name = wildcard_symbol(atom(wild)?)?;
            let max = (has_max != 0).then_some(max_len);
            if max.is_some_and(|m| m < min_len) {
                return Err(invalid("max_len must be at least min_len"));
            }
            Ok(name.restrict(WildcardRestriction::Length(min_len, max)))
        })
    }
}

/// Restrict matches by comparing `lhs` and `rhs` after substituting matched wildcards.
/// `op`: 0 Eq, 1 Ne, 2 Lt, 3 Le, 4 Gt, 5 Ge.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_condition_relation(
    lhs: *const SymAtom,
    rhs: *const SymAtom,
    op: i32,
    out: *mut *mut SymCondition,
) -> i32 {
    unsafe {
        produce_condition(out, || {
            let lhs = atom(lhs)?.to_pattern();
            let rhs = atom(rhs)?.to_pattern();
            let rel = match op {
                0 => Relation::Eq(lhs, rhs),
                1 => Relation::Ne(lhs, rhs),
                2 => Relation::Lt(lhs, rhs),
                3 => Relation::Le(lhs, rhs),
                4 => Relation::Gt(lhs, rhs),
                5 => Relation::Ge(lhs, rhs),
                _ => return Err(invalid("unknown comparison operator")),
            };
            Ok(Condition::from(matching_relation(rel)?))
        })
    }
}

/// Replace `pat` with `rhs` under an optional `cond_or_null`.
/// When `repeat` is nonzero, repeats until nothing matches or the expression stops changing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_replace_cond(
    a: *const SymAtom,
    pat: *const SymAtom,
    rhs: *const SymAtom,
    cond_or_null: *const SymCondition,
    repeat: i32,
    changed: *mut i32,
    out: *mut *mut SymAtom,
) -> i32 {
    unsafe {
        produce(out, || {
            let a = atom(a)?;
            let pat = atom(pat)?.to_pattern();
            let rhs = atom(rhs)?.to_pattern();
            if let Some(w) = pat.find_new_wildcard(&rhs) {
                return Err(invalid(format!(
                    "wildcard {} does not appear in the pattern",
                    w.get_stripped_name()
                )));
            }
            let cond = if cond_or_null.is_null() {
                None
            } else {
                Some(&borrow(cond_or_null)?.0)
            };
            let mut builder = a.replace(&pat);
            if let Some(cond) = cond {
                builder = builder.when(cond);
            }
            if repeat != 0 {
                builder = builder.repeat();
            }
            let mut result = Atom::new();
            let matched = builder.with_into(&rhs, &mut result);
            write(changed, (matched && result != *a).into())?;
            Ok(result)
        })
    }
}

// ============================================================================
// 2. Composable Transformer
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_transformer_new(out: *mut *mut SymTransformer) -> i32 {
    unsafe { clear(out) };
    guard(|| unsafe { write_handle(out, SymTransformer(Mutex::new(Vec::new()))) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_transformer_free(t: *mut SymTransformer) {
    unsafe { free(t) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_transformer_push_expand(
    t: *mut SymTransformer,
    var_or_null: *const SymAtom,
) -> i32 {
    guard(|| {
        let t = unsafe { borrow(t.cast_const()) }?;
        let var = if var_or_null.is_null() {
            None
        } else {
            let v = unsafe { atom(var_or_null) }?;
            indeterminate(v)?;
            Some(v.clone())
        };
        lock_or_recover(&t.0).push(Transformer::Expand(var, false));
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_transformer_push_collect(
    t: *mut SymTransformer,
    var: *const SymAtom,
) -> i32 {
    guard(|| {
        let t = unsafe { borrow(t.cast_const()) }?;
        let var = unsafe { atom(var) }?;
        indeterminate(var)?;
        lock_or_recover(&t.0).push(Transformer::Collect(
            vec![var.clone()],
            Vec::new(),
            Vec::new(),
        ));
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_transformer_push_collect_symbol(
    t: *mut SymTransformer,
    sym: *const SymAtom,
) -> i32 {
    guard(|| {
        let t = unsafe { borrow(t.cast_const()) }?;
        let sym = unsafe { atom(sym) }?;
        let symbol = sym
            .get_symbol()
            .ok_or_else(|| invalid(format!("{} is not a symbol", plain(sym))))?;
        lock_or_recover(&t.0).push(Transformer::CollectSymbol(symbol, Vec::new(), Vec::new()));
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_transformer_push_factor(t: *mut SymTransformer) -> i32 {
    guard(|| {
        let t = unsafe { borrow(t.cast_const()) }?;
        lock_or_recover(&t.0).push(Transformer::Map(Box::new(
            |i: AtomView<'_>, _state: &TransformerState, o: &mut Atom| {
                *o = i.factor();
                Ok(())
            },
        )));
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_transformer_push_together(t: *mut SymTransformer) -> i32 {
    guard(|| {
        let t = unsafe { borrow(t.cast_const()) }?;
        lock_or_recover(&t.0).push(Transformer::Map(Box::new(
            |i: AtomView<'_>, _state: &TransformerState, o: &mut Atom| {
                *o = i.together();
                Ok(())
            },
        )));
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_transformer_push_cancel(t: *mut SymTransformer) -> i32 {
    guard(|| {
        let t = unsafe { borrow(t.cast_const()) }?;
        lock_or_recover(&t.0).push(Transformer::Map(Box::new(
            |i: AtomView<'_>, _state: &TransformerState, o: &mut Atom| {
                *o = i.cancel();
                Ok(())
            },
        )));
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_transformer_push_apart(
    t: *mut SymTransformer,
    var: *const SymAtom,
) -> i32 {
    guard(|| {
        let t = unsafe { borrow(t.cast_const()) }?;
        let var = indeterminate(unsafe { atom(var) }?)?;
        lock_or_recover(&t.0).push(Transformer::Map(Box::new(
            move |i: AtomView<'_>, _state: &TransformerState, o: &mut Atom| {
                *o = i.apart(&var);
                Ok(())
            },
        )));
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_transformer_push_derivative(
    t: *mut SymTransformer,
    var: *const SymAtom,
) -> i32 {
    guard(|| {
        let t = unsafe { borrow(t.cast_const()) }?;
        let var = indeterminate(unsafe { atom(var) }?)?;
        lock_or_recover(&t.0).push(Transformer::Derivative(var));
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_transformer_push_replace(
    t: *mut SymTransformer,
    pat: *const SymAtom,
    rhs: *const SymAtom,
    cond_or_null: *const SymCondition,
    repeat: i32,
) -> i32 {
    guard(|| {
        let t = unsafe { borrow(t.cast_const()) }?;
        let pat = unsafe { atom(pat) }?.to_pattern();
        let rhs = unsafe { atom(rhs) }?.to_pattern();
        if let Some(w) = pat.find_new_wildcard(&rhs) {
            return Err(invalid(format!(
                "wildcard {} does not appear in the pattern",
                w.get_stripped_name()
            )));
        }
        let cond = if cond_or_null.is_null() {
            Condition::default()
        } else {
            unsafe { borrow(cond_or_null) }?.0.clone()
        };
        let step = Transformer::ReplaceAll(
            pat,
            rhs.into(),
            cond,
            MatchSettings::default(),
            ReplaceSettings::default(),
        );
        let step = if repeat != 0 {
            Transformer::Repeat(vec![step])
        } else {
            step
        };
        lock_or_recover(&t.0).push(step);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_transformer_push_repeat(
    t: *mut SymTransformer,
    sub_transformer: *const SymTransformer,
) -> i32 {
    guard(|| {
        let t = unsafe { borrow(t.cast_const()) }?;
        let sub = unsafe { borrow(sub_transformer) }?;
        // Clone `sub` before locking `t` so `t == sub_transformer` cannot deadlock.
        let sub_chain = lock_or_recover(&sub.0).clone();
        lock_or_recover(&t.0).push(Transformer::Repeat(sub_chain));
        Ok(())
    })
}

/// Create a new transformer that runs `first` followed by `second`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_transformer_concat(
    first: *const SymTransformer,
    second: *const SymTransformer,
    out: *mut *mut SymTransformer,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let first = unsafe { borrow(first) }?;
        let second = unsafe { borrow(second) }?;
        let mut chain = lock_or_recover(&first.0).clone();
        let tail = lock_or_recover(&second.0).clone();
        chain.extend(tail);
        unsafe { write_handle(out, SymTransformer(Mutex::new(chain))) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_transformer_execute(
    t: *const SymTransformer,
    a: *const SymAtom,
    out: *mut *mut SymAtom,
) -> i32 {
    unsafe {
        produce(out, || {
            let t = borrow(t)?;
            let a = atom(a)?;
            let chain = lock_or_recover(&t.0).clone();
            let mut result = Atom::new();
            let state = TransformerState::default();
            let _ = Workspace::get_local()
                .with(|ws| Transformer::execute_chain(a.as_view(), &chain, ws, &state, &mut result))
                .map_err(|e| match e {
                    TransformerError::ValueError(msg) => failed(msg),
                    TransformerError::Interrupt => failed("transformation interrupted"),
                })?;
            Ok(result)
        })
    }
}

// ============================================================================
// 3. VEGAS Numerical Integration
// ============================================================================

fn validate_vegas_params(
    n_samples: usize,
    n_iterations: usize,
    learning_rate: f64,
    out_avg: *mut f64,
    out_err: *mut f64,
    out_chi_sq: *mut f64,
) -> Result<()> {
    if n_samples < 2 {
        return Err(invalid("n_samples must be at least 2"));
    }
    if n_iterations == 0 {
        return Err(invalid("n_iterations must be positive"));
    }
    if !learning_rate.is_finite() || learning_rate < 0.0 {
        return Err(invalid("learning_rate must be finite and non-negative"));
    }
    if out_avg.is_null() || out_err.is_null() || out_chi_sq.is_null() {
        return Err(invalid("null output pointer"));
    }
    Ok(())
}

unsafe fn write_vegas_stats(
    grid: &ContinuousGrid<f64>,
    out_avg: *mut f64,
    out_err: *mut f64,
    out_chi_sq: *mut f64,
) -> Result<()> {
    let stats = &grid.accumulator;
    let chi_sq = if stats.cur_iter > 0 {
        stats.chi_sq / stats.cur_iter as f64
    } else {
        0.0
    };
    unsafe {
        write(out_avg, stats.avg)?;
        write(out_err, stats.err)?;
        write(out_chi_sq, chi_sq)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_integrator_continuous(
    dims: usize,
    n_bins: usize,
    min_samples_for_update: usize,
    out: *mut *mut SymIntegrator,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let grid = ContinuousGrid::new(dims, n_bins, min_samples_for_update, None, false)
            .map_err(invalid)?;
        unsafe { write_handle(out, SymIntegrator(Mutex::new(grid))) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_integrator_free(g: *mut SymIntegrator) {
    unsafe { free(g) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_integrator_dims(g: *const SymIntegrator, out: *mut usize) -> i32 {
    guard(|| {
        let grid = lock_or_recover(&unsafe { borrow(g) }?.0);
        unsafe { write(out, grid.continuous_dimensions.len()) }
    })
}

/// Run `n_iterations` of VEGAS sampling, invoking `cb(coords, dims, userdata)` directly inside Rust.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_integrator_integrate_cfunc(
    g: *const SymIntegrator,
    n_samples: usize,
    n_iterations: usize,
    seed: u64,
    learning_rate: f64,
    cb: Option<SymIntegrandFn>,
    userdata: *mut c_void,
    out_avg: *mut f64,
    out_err: *mut f64,
    out_chi_sq: *mut f64,
) -> i32 {
    guard(|| {
        validate_vegas_params(
            n_samples,
            n_iterations,
            learning_rate,
            out_avg,
            out_err,
            out_chi_sq,
        )?;
        let cb = cb.ok_or_else(|| invalid("null integrand callback"))?;
        let mut grid = lock_or_recover(&unsafe { borrow(g) }?.0);
        let dims = grid.continuous_dimensions.len();
        let mut rng = MonteCarloRng::new(seed, 0);
        let mut sample = Sample::new();

        for _ in 0..n_iterations {
            for _ in 0..n_samples {
                grid.sample(&mut rng, &mut sample);
                let xs = match &sample {
                    Sample::Continuous(_, xs) => xs,
                    _ => unreachable!(),
                };
                let val = unsafe { cb(xs.as_ptr(), dims, userdata) };
                grid.add_training_sample(&sample, val).map_err(failed)?;
            }
            grid.update(learning_rate);
        }

        unsafe { write_vegas_stats(&grid, out_avg, out_err, out_chi_sq) }
    })
}

/// Run `n_iterations` of VEGAS integration directly against a 1-output real SymJIT evaluator.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_integrator_integrate_compiled(
    g: *const SymIntegrator,
    cev: *const SymCompiledEvaluator,
    n_samples: usize,
    n_iterations: usize,
    seed: u64,
    learning_rate: f64,
    out_avg: *mut f64,
    out_err: *mut f64,
    out_chi_sq: *mut f64,
) -> i32 {
    guard(|| {
        validate_vegas_params(
            n_samples,
            n_iterations,
            learning_rate,
            out_avg,
            out_err,
            out_chi_sq,
        )?;
        if cev.is_null() {
            return Err(invalid("null compiled evaluator"));
        }
        let mut n_params: usize = 0;
        let mut n_outputs: usize = 0;
        let status = unsafe { sym_compiled_shape(cev, &mut n_params, &mut n_outputs) };
        if status != 0 {
            return Err(failed(last_error_message()));
        }
        if n_outputs != 1 {
            return Err(invalid(format!(
                "compiled integrator requires a 1-output evaluator, got {n_outputs}"
            )));
        }

        let mut grid = lock_or_recover(&unsafe { borrow(g) }?.0);
        let dims = grid.continuous_dimensions.len();
        if n_params != dims {
            return Err(invalid(format!(
                "evaluator expects {n_params} parameters, but integrator has {dims} dimensions"
            )));
        }
        let total_coords = n_samples
            .checked_mul(dims)
            .ok_or_else(|| invalid("too many samples"))?;

        let mut rng = MonteCarloRng::new(seed, 0);
        let mut samples = vec![Sample::new(); n_samples];
        let mut coords = vec![0.0f64; total_coords];
        let mut values = vec![0.0f64; n_samples];

        for _ in 0..n_iterations {
            for (i, sample) in samples.iter_mut().enumerate() {
                grid.sample(&mut rng, sample);
                let xs = match sample {
                    Sample::Continuous(_, xs) => xs,
                    _ => unreachable!(),
                };
                coords[i * dims..(i + 1) * dims].copy_from_slice(xs);
            }

            let status = unsafe {
                sym_compiled_evaluate(cev, coords.as_ptr(), values.as_mut_ptr(), n_samples)
            };
            if status != 0 {
                return Err(failed(last_error_message()));
            }

            for (sample, &val) in samples.iter().zip(&values) {
                grid.add_training_sample(sample, val).map_err(failed)?;
            }
            grid.update(learning_rate);
        }

        unsafe { write_vegas_stats(&grid, out_avg, out_err, out_chi_sq) }
    })
}

/// Sample `n_samples` points from the grid.
/// `out_points` receives `dims * n_samples` doubles (one contiguous `dims`-element point per sample);
/// `out_weights` receives `n_samples` Jacobian weights.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_integrator_sample_batch(
    g: *const SymIntegrator,
    n_samples: usize,
    seed: u64,
    stream_id: usize,
    out_points: *mut f64,
    out_weights: *mut f64,
) -> i32 {
    guard(|| {
        let mut grid = lock_or_recover(&unsafe { borrow(g) }?.0);
        let dims = grid.continuous_dimensions.len();
        let total = n_samples
            .checked_mul(dims)
            .ok_or_else(|| invalid("too many samples"))?;
        let points = unsafe { slice_mut(out_points, total) }?;
        let weights = unsafe { slice_mut(out_weights, n_samples) }?;
        let mut rng = MonteCarloRng::new(seed, stream_id);
        let mut sample = Sample::new();

        for i in 0..n_samples {
            grid.sample(&mut rng, &mut sample);
            let (w, xs) = match &sample {
                Sample::Continuous(w, xs) => (*w, xs),
                _ => unreachable!(),
            };
            weights[i] = w;
            points[i * dims..(i + 1) * dims].copy_from_slice(xs);
        }
        Ok(())
    })
}

/// Feed a batch of `(points, weights, values)` into the grid, adapt it with `learning_rate`,
/// and write the accumulated `(avg, err, chi_sq)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_integrator_update(
    g: *const SymIntegrator,
    points: *const f64,
    weights: *const f64,
    values: *const f64,
    n_samples: usize,
    learning_rate: f64,
    out_avg: *mut f64,
    out_err: *mut f64,
    out_chi_sq: *mut f64,
) -> i32 {
    guard(|| {
        if !learning_rate.is_finite() || learning_rate < 0.0 {
            return Err(invalid("learning_rate must be finite and non-negative"));
        }
        if out_avg.is_null() || out_err.is_null() || out_chi_sq.is_null() {
            return Err(invalid("null output pointer"));
        }
        let mut grid = lock_or_recover(&unsafe { borrow(g) }?.0);
        let dims = grid.continuous_dimensions.len();
        let total = n_samples
            .checked_mul(dims)
            .ok_or_else(|| invalid("too many samples"))?;
        let points = unsafe { slice(points, total) }?;
        let weights = unsafe { slice(weights, n_samples) }?;
        let values = unsafe { slice(values, n_samples) }?;

        let mut sample = Sample::Continuous(0.0, vec![0.0; dims]);
        for i in 0..n_samples {
            if let Sample::Continuous(w, xs) = &mut sample {
                *w = weights[i];
                xs.copy_from_slice(&points[i * dims..(i + 1) * dims]);
            }
            grid.add_training_sample(&sample, values[i])
                .map_err(failed)?;
        }
        grid.update(learning_rate);

        unsafe { write_vegas_stats(&grid, out_avg, out_err, out_chi_sq) }
    })
}

// ============================================================================
// 4. Graphs
// ============================================================================

fn graph_num_loops(g: &Graph<i64, i64>) -> usize {
    let n = g.nodes().len();
    if n == 0 {
        return 0;
    }
    let mut visited = vec![false; n];
    let mut components = 0usize;
    let mut stack = Vec::new();
    for start in 0..n {
        if visited[start] {
            continue;
        }
        components += 1;
        visited[start] = true;
        stack.push(start);
        while let Some(u) = stack.pop() {
            for &edge_idx in &g.node(u).edges {
                let edge = g.edge(edge_idx);
                let next = if edge.vertices.0 == u {
                    edge.vertices.1
                } else {
                    edge.vertices.0
                };
                if !visited[next] {
                    visited[next] = true;
                    stack.push(next);
                }
            }
        }
    }
    g.edges().len() + components - n
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_graph_new(out: *mut *mut SymGraph) -> i32 {
    unsafe { clear(out) };
    guard(|| unsafe { write_handle(out, SymGraph(Mutex::new(Graph::new()))) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_graph_free(g: *mut SymGraph) {
    unsafe { free(g) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_graph_add_node(
    g: *mut SymGraph,
    data: i64,
    out_idx: *mut usize,
) -> i32 {
    guard(|| {
        if out_idx.is_null() {
            return Err(invalid("null output pointer"));
        }
        let mut graph = lock_or_recover(&unsafe { borrow(g.cast_const()) }?.0);
        let idx = graph.add_node(data);
        unsafe { write(out_idx, idx) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_graph_add_edge(
    g: *mut SymGraph,
    u: usize,
    v: usize,
    directed: i32,
    data: i64,
    out_idx: *mut usize,
) -> i32 {
    guard(|| {
        if out_idx.is_null() {
            return Err(invalid("null output pointer"));
        }
        let mut graph = lock_or_recover(&unsafe { borrow(g.cast_const()) }?.0);
        let idx = graph.add_edge(u, v, directed != 0, data).map_err(invalid)?;
        unsafe { write(out_idx, idx) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_graph_counts(
    g: *const SymGraph,
    out_nodes: *mut usize,
    out_edges: *mut usize,
    out_loops: *mut usize,
) -> i32 {
    guard(|| {
        let graph = lock_or_recover(&unsafe { borrow(g) }?.0);
        unsafe {
            write(out_nodes, graph.nodes().len())?;
            write(out_edges, graph.edges().len())?;
            write(out_loops, graph_num_loops(&graph))
        }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_graph_is_connected(g: *const SymGraph, out: *mut i32) -> i32 {
    guard(|| {
        let graph = lock_or_recover(&unsafe { borrow(g) }?.0);
        unsafe { write(out, graph.is_connected().into()) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_graph_is_isomorphic(
    a: *const SymGraph,
    b: *const SymGraph,
    out: *mut i32,
) -> i32 {
    guard(|| {
        let a_ref = unsafe { borrow(a) }?;
        let b_ref = unsafe { borrow(b) }?;
        if ptr::eq(a, b) {
            return unsafe { write(out, 1) };
        }
        // Lock in address order to avoid AB-BA deadlock across threads.
        let iso = if (a as usize) < (b as usize) {
            let ga = lock_or_recover(&a_ref.0);
            let gb = lock_or_recover(&b_ref.0);
            ga.is_isomorphic(&gb)
        } else {
            let gb = lock_or_recover(&b_ref.0);
            let ga = lock_or_recover(&a_ref.0);
            ga.is_isomorphic(&gb)
        };
        unsafe { write(out, iso.into()) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_graph_canonize(
    g: *const SymGraph,
    out_graph: *mut *mut SymGraph,
    out_aut_size: *mut *mut c_char,
) -> i32 {
    unsafe {
        clear(out_graph);
        clear(out_aut_size);
    }
    guard(|| {
        if out_graph.is_null() || out_aut_size.is_null() {
            return Err(invalid("null output pointer"));
        }
        let cloned = lock_or_recover(&unsafe { borrow(g) }?.0).clone();
        let canon = cloned.canonize();
        let aut = CString::new(canon.automorphism_group_size.to_string())
            .map_err(|_| failed("output contains a NUL byte"))?;
        unsafe {
            out_graph.write(Box::into_raw(Box::new(SymGraph(Mutex::new(canon.graph)))));
            out_aut_size.write(aut.into_raw());
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_graph_to_dot(g: *const SymGraph, out: *mut *mut c_char) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let dot = lock_or_recover(&unsafe { borrow(g) }?.0).to_dot();
        unsafe { write_string(out, dot) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_graph_to_mermaid(g: *const SymGraph, out: *mut *mut c_char) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let mermaid = lock_or_recover(&unsafe { borrow(g) }?.0).to_mermaid();
        unsafe { write_string(out, mermaid) }
    })
}

// ============================================================================
// 5. Binary Serialization
// ============================================================================

/// Serialize an expression together with its required symbol state into a binary buffer.
/// Free the returned buffer with `sym_bytes_free(ptr, len)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_serialize(
    a: *const SymAtom,
    out_ptr: *mut *mut u8,
    out_len: *mut usize,
) -> i32 {
    unsafe { clear(out_ptr) };
    if !out_len.is_null() {
        unsafe { out_len.write(0) };
    }
    guard(|| {
        if out_ptr.is_null() || out_len.is_null() {
            return Err(invalid("null output pointer"));
        }
        let a = unsafe { atom(a) }?;
        let mut buf = Vec::new();
        a.export(&mut buf).map_err(failed)?;
        let boxed = buf.into_boxed_slice();
        let len = boxed.len();
        let ptr = Box::into_raw(boxed) as *mut u8;
        unsafe {
            out_ptr.write(ptr);
            out_len.write(len);
        }
        Ok(())
    })
}

/// Deserialize an expression from bytes produced by `sym_atom_serialize`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_atom_deserialize(
    data: *const u8,
    len: usize,
    out: *mut *mut SymAtom,
) -> i32 {
    unsafe {
        produce(out, || {
            let bytes = slice(data, len)?;
            let mut cursor = Cursor::new(bytes);
            Atom::import(&mut cursor, None).map_err(failed)
        })
    }
}

/// Free a byte buffer returned by `sym_atom_serialize`. Null is ignored.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_bytes_free(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        let slice_ptr = ptr::slice_from_raw_parts_mut(ptr, len);
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(unsafe { Box::from_raw(slice_ptr) });
        }));
    }
}
