//! Structured rendering (`RenderOptions`, `PrintFragment`, scoped `Render` callbacks)
//! and symbol display notation over the C ABI.

use std::{
    borrow::Cow,
    collections::HashMap,
    ffi::{c_char, c_void},
    sync::{Arc, Mutex, OnceLock, RwLock},
};

use symbolica::{
    atom::{AtomView, Symbol},
    printer::{
        Accent, ArgumentSeparator, ColorMode, MathStyle, Precedence, PrintContext, PrintFragment,
        PrintMode, PrintOutput, PrintRole, PrinterOrder, Render, RenderOptions, ScriptPair,
    },
};

use crate::{
    algebra_ext::{SymFFMatrix, SymFFPoly, SymFFRatPoly, SymMatrix, SymRatPoly, SymSeries},
    atom::{SymAtom, atom, produce, symbol_builder},
    ffi::{Result, borrow, clear, failed, free, guard, invalid, text, write_handle, write_string},
    poly::SymPoly,
};

/// Opaque handle owning a Symbolica `RenderOptions` configuration.
pub struct SymRenderOptions {
    pub(crate) options: RenderOptions,
    pub(crate) strict: bool,
}

/// Opaque handle owning a Symbolica `PrintFragment` template.
pub struct SymPrintFragment(pub(crate) PrintFragment);

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<SymRenderOptions>();
    assert_send_sync::<SymPrintFragment>();
};

/// Flat C-compatible configuration struct mapped onto `RenderOptions`.
#[repr(C)]
pub struct SymRenderConfig {
    /// 0=Symbolica, 1=Latex, 2=Mathematica, 3=Sympy, 4=Typst, 5=MathML.
    pub mode: i32,
    /// -1=Auto, 0=Never, 1=Always.
    pub color_mode: i32,
    /// -1=mode default, 0=false, 1=true.
    pub color_top_level_sum: i32,
    /// -1=mode default, 0=false, 1=true.
    pub color_builtin_symbols: i32,
    /// -1=mode default, 0=false, 1=true.
    pub color_namespace: i32,
    /// 0=None, else wrap width in columns.
    pub max_line_length: usize,
    /// 0=default (4), else spaces per indentation level.
    pub indentation: usize,
    /// 0=None, else cap top-level sum terms.
    pub max_terms: usize,
    /// 0=false, 1=true.
    pub terms_on_new_line: i32,
    /// 0=false, 1=true.
    pub pretty_matrix: i32,
    /// -1=mode default, 0=false, 1=true.
    pub num_exp_as_superscript: i32,
    /// -1=mode default, 0=false, 1=true.
    pub num_sub_as_subscript: i32,
    /// -1=mode default, 0=false, 1=true.
    pub double_star_for_exponentiation: i32,
    /// 0=false, 1=true.
    pub symmetric_finite_field: i32,
    /// -1=mode default, 0=false, 1=true.
    pub print_ring: i32,
    /// 0=false, 1=true.
    pub explicit_rational_polynomial: i32,
    /// -1=mode default, 0=false, 1=true.
    pub hide_all_namespaces: i32,
    /// 0=false, 1=true.
    pub include_attributes: i32,
    /// 0=None, else decimal precision for floats.
    pub precision: usize,
    /// 0=mode default, else Unicode scalar value for multiplication operator.
    pub multiplication_op: u32,
    /// 0=ScopedFirst, 1=RegisteredFirst.
    pub printer_order: i32,
    /// 0=fallback on invalid fragment, 1=return error on invalid fragment.
    pub strict: i32,
    /// Optional namespace prefix to hide (nullable when `hide_namespace_len == 0`).
    pub hide_namespace: *const c_char,
    pub hide_namespace_len: usize,
}

/// Read-only context passed to a scoped custom print callback.
#[repr(C)]
pub struct SymPrintContextInfo {
    /// 0=Symbolica, 1=Latex, 2=Mathematica, 3=Sympy, 4=Typst, 5=MathML.
    pub mode: i32,
    /// Semantic role code (0=Root..15=MatrixEntry, 16=Custom).
    pub role: i32,
    pub depth: usize,
    pub script_depth: usize,
    /// -1=None, else 0..9 matching Accent.
    pub accent: i32,
    /// 0-based matrix row (valid when `role == 15`).
    pub matrix_row: usize,
    /// 0-based matrix column (valid when `role == 15`).
    pub matrix_col: usize,
}

/// Scoped custom print callback signature.
///
/// `atom` is an owned `SymAtom*` whose ownership transfers to the callback (so Julia may wrap it
/// with its normal finalizer). Returning `NULL` falls back to default printing; returning a
/// non-NULL owned `SymPrintFragment*` transfers ownership back to Rust (which consumes and frees
/// it). Set `*error_flag = 1` to abort rendering with an error.
pub type SymPrintCallbackFn = unsafe extern "C" fn(
    atom: *mut SymAtom,
    ctx: *const SymPrintContextInfo,
    userdata: *mut c_void,
    error_flag: *mut i32,
) -> *mut SymPrintFragment;

fn decode_mode(mode: i32) -> Result<PrintMode> {
    match mode {
        0 => Ok(PrintMode::Symbolica),
        1 => Ok(PrintMode::Latex),
        2 => Ok(PrintMode::Mathematica),
        3 => Ok(PrintMode::Sympy),
        4 => Ok(PrintMode::Typst),
        5 => Ok(PrintMode::MathML),
        _ => Err(invalid(format!("unknown print mode {mode}"))),
    }
}

fn encode_mode(mode: PrintMode) -> i32 {
    match mode {
        PrintMode::Symbolica => 0,
        PrintMode::Latex => 1,
        PrintMode::Mathematica => 2,
        PrintMode::Sympy => 3,
        PrintMode::Typst => 4,
        PrintMode::MathML => 5,
        _ => 0,
    }
}

fn decode_accent(code: i32) -> Result<Accent> {
    match code {
        0 => Ok(Accent::Hat),
        1 => Ok(Accent::Tilde),
        2 => Ok(Accent::Bar),
        3 => Ok(Accent::Vec),
        4 => Ok(Accent::Dot),
        5 => Ok(Accent::DDot),
        6 => Ok(Accent::Slashed),
        7 => Ok(Accent::Cancel),
        8 => Ok(Accent::Overline),
        9 => Ok(Accent::Underline),
        _ => Err(invalid(format!("unknown accent code {code}"))),
    }
}

fn encode_accent(accent: Option<Accent>) -> i32 {
    match accent {
        None => -1,
        Some(Accent::Hat) => 0,
        Some(Accent::Tilde) => 1,
        Some(Accent::Bar) => 2,
        Some(Accent::Vec) => 3,
        Some(Accent::Dot) => 4,
        Some(Accent::DDot) => 5,
        Some(Accent::Slashed) => 6,
        Some(Accent::Cancel) => 7,
        Some(Accent::Overline) => 8,
        Some(Accent::Underline) => 9,
        Some(_) => -1,
    }
}

fn encode_role(role: PrintRole) -> (i32, usize, usize) {
    match role {
        PrintRole::Root => (0, 0, 0),
        PrintRole::Argument => (1, 0, 0),
        PrintRole::Term => (2, 0, 0),
        PrintRole::Factor => (3, 0, 0),
        PrintRole::Coefficient => (4, 0, 0),
        PrintRole::Variable => (5, 0, 0),
        PrintRole::ExpansionPoint => (6, 0, 0),
        PrintRole::Numerator => (7, 0, 0),
        PrintRole::Denominator => (8, 0, 0),
        PrintRole::PowerBase => (9, 0, 0),
        PrintRole::Exponent => (10, 0, 0),
        PrintRole::Script => (11, 0, 0),
        PrintRole::ScriptBase => (12, 0, 0),
        PrintRole::Subscript => (13, 0, 0),
        PrintRole::Superscript => (14, 0, 0),
        PrintRole::MatrixEntry(r, c) => (15, r, c),
        PrintRole::Custom(_) => (16, 0, 0),
        _ => (0, 0, 0),
    }
}

fn decode_precedence(code: i32) -> Result<Precedence> {
    match code {
        0 => Ok(Precedence::Lowest),
        1 => Ok(Precedence::Relation),
        2 => Ok(Precedence::Sum),
        3 => Ok(Precedence::Product),
        4 => Ok(Precedence::Power),
        5 => Ok(Precedence::Atom),
        _ => Err(invalid(format!("unknown precedence code {code}"))),
    }
}

fn decode_style(bits: u8) -> Result<MathStyle> {
    if bits == 0 || bits > 63 {
        return Err(invalid(format!("invalid math style bitmask {bits}")));
    }
    let flags = [
        (1u8, MathStyle::Upright),
        (2u8, MathStyle::Italic),
        (4u8, MathStyle::Bold),
        (8u8, MathStyle::Calligraphic),
        (16u8, MathStyle::Blackboard),
        (32u8, MathStyle::Fraktur),
    ];
    let mut acc: Option<MathStyle> = None;
    for (mask, style) in flags {
        if bits & mask != 0 {
            acc = Some(match acc {
                None => style,
                Some(prev) => prev | style,
            });
        }
    }
    acc.ok_or_else(|| invalid("empty math style"))
}

fn base_options_for_mode(mode: PrintMode) -> RenderOptions {
    match mode {
        PrintMode::Symbolica => RenderOptions::new()
            .color_mode(ColorMode::Never)
            .color_top_level_sum(false)
            .color_builtin_symbols(false)
            .color_namespace(false)
            .bracket_level_colors(None),
        PrintMode::Latex => RenderOptions::latex(),
        PrintMode::Typst => RenderOptions::typst(),
        PrintMode::MathML => RenderOptions::mathml(),
        PrintMode::Mathematica => RenderOptions::new()
            .mode(PrintMode::Mathematica)
            .color_mode(ColorMode::Never)
            .color_top_level_sum(false)
            .color_builtin_symbols(false)
            .color_namespace(false)
            .bracket_level_colors(None),
        PrintMode::Sympy => RenderOptions::new()
            .mode(PrintMode::Sympy)
            .double_star_for_exponentiation(true)
            .color_mode(ColorMode::Never)
            .color_top_level_sum(false)
            .color_builtin_symbols(false)
            .color_namespace(false)
            .bracket_level_colors(None),
        _ => RenderOptions::new(),
    }
}

unsafe fn fragment<'a>(f: *const SymPrintFragment) -> Result<&'a PrintFragment> {
    Ok(&unsafe { borrow(f) }?.0)
}

unsafe fn produce_fragment(
    out: *mut *mut SymPrintFragment,
    f: impl FnOnce() -> Result<PrintFragment>,
) -> i32 {
    unsafe { clear(out) };
    guard(|| unsafe { write_handle(out, SymPrintFragment(f()?)) })
}

// ============================================================================================
// 1. RenderOptions
// ============================================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_render_options_free(opts: *mut SymRenderOptions) {
    unsafe { free(opts) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_render_options_from_config(
    cfg: *const SymRenderConfig,
    out: *mut *mut SymRenderOptions,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let cfg = unsafe { borrow(cfg) }?;
        let mode = decode_mode(cfg.mode)?;
        let mut opts = base_options_for_mode(mode);

        match cfg.color_mode {
            -1 => {
                opts = opts.color_mode(ColorMode::Auto);
            }
            0 => {
                opts = opts
                    .color_mode(ColorMode::Never)
                    .color_top_level_sum(false)
                    .color_builtin_symbols(false)
                    .color_namespace(false)
                    .bracket_level_colors(None);
            }
            1 => {
                let defaults = RenderOptions::new();
                opts = opts
                    .color_mode(ColorMode::Always)
                    .color_top_level_sum(true)
                    .color_builtin_symbols(true)
                    .color_namespace(true)
                    .bracket_level_colors(defaults.style.bracket_level_colors);
            }
            c => return Err(invalid(format!("unknown color_mode {c}"))),
        }

        if cfg.color_top_level_sum >= 0 {
            opts = opts.color_top_level_sum(cfg.color_top_level_sum != 0);
        }
        if cfg.color_builtin_symbols >= 0 {
            opts = opts.color_builtin_symbols(cfg.color_builtin_symbols != 0);
        }
        if cfg.color_namespace >= 0 {
            opts = opts.color_namespace(cfg.color_namespace != 0);
        }
        if cfg.max_line_length > 0 {
            opts = opts.max_line_length(Some(cfg.max_line_length));
        }
        if cfg.indentation > 0 {
            opts = opts.indentation(cfg.indentation);
        }
        if cfg.max_terms > 0 {
            opts = opts.max_terms(Some(cfg.max_terms));
        }
        if cfg.terms_on_new_line != 0 {
            opts = opts.terms_on_new_line(true);
        }
        if cfg.pretty_matrix != 0 {
            opts = opts.pretty_matrix(true);
        }
        if cfg.num_exp_as_superscript >= 0 {
            opts = opts.num_exp_as_superscript(cfg.num_exp_as_superscript != 0);
        }
        if cfg.num_sub_as_subscript >= 0 {
            opts = opts.num_sub_as_subscript(cfg.num_sub_as_subscript != 0);
        }
        if cfg.double_star_for_exponentiation >= 0 {
            opts = opts.double_star_for_exponentiation(cfg.double_star_for_exponentiation != 0);
        }
        if cfg.symmetric_finite_field != 0 {
            opts = opts.symmetric_finite_field(true);
        }
        if cfg.print_ring >= 0 {
            opts = opts.print_ring(cfg.print_ring != 0);
        }
        if cfg.explicit_rational_polynomial != 0 {
            opts = opts.explicit_rational_polynomial(true);
        }
        if cfg.hide_all_namespaces >= 0 {
            opts = opts.hide_all_namespaces(cfg.hide_all_namespaces != 0);
        }
        if cfg.include_attributes != 0 {
            opts = opts.include_attributes(true);
        }
        if cfg.precision > 0 {
            opts = opts.precision(Some(cfg.precision));
        }
        if cfg.multiplication_op != 0 {
            let ch = char::from_u32(cfg.multiplication_op)
                .ok_or_else(|| invalid("invalid Unicode scalar for multiplication_op"))?;
            opts = opts.multiplication_operator(ch);
        }
        opts = match cfg.printer_order {
            0 => opts.printer_order(PrinterOrder::ScopedFirst),
            1 => opts.printer_order(PrinterOrder::RegisteredFirst),
            o => return Err(invalid(format!("unknown printer_order {o}"))),
        };
        if cfg.hide_namespace_len > 0 {
            let ns = unsafe { text(cfg.hide_namespace, cfg.hide_namespace_len) }?.to_owned();
            opts = opts.hide_namespace(Cow::Owned(ns));
        }

        unsafe {
            write_handle(
                out,
                SymRenderOptions {
                    options: opts,
                    strict: cfg.strict != 0,
                },
            )
        }
    })
}

// ============================================================================================
// 2. PrintFragment constructors
// ============================================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fragment_free(f: *mut SymPrintFragment) {
    unsafe { free(f) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fragment_clone(
    f: *const SymPrintFragment,
    out: *mut *mut SymPrintFragment,
) -> i32 {
    unsafe { produce_fragment(out, || Ok(fragment(f)?.clone())) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fragment_text(
    s: *const c_char,
    len: usize,
    out: *mut *mut SymPrintFragment,
) -> i32 {
    unsafe { produce_fragment(out, || Ok(PrintFragment::text(text(s, len)?))) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fragment_styled(
    s: *const c_char,
    len: usize,
    style_bits: u8,
    out: *mut *mut SymPrintFragment,
) -> i32 {
    unsafe {
        produce_fragment(out, || {
            let style = decode_style(style_bits)?;
            let frag = PrintFragment::styled(text(s, len)?, style);
            frag.validate().map_err(invalid)?;
            Ok(frag)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fragment_raw(
    s: *const c_char,
    len: usize,
    out: *mut *mut SymPrintFragment,
) -> i32 {
    unsafe { produce_fragment(out, || Ok(PrintFragment::raw(text(s, len)?))) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fragment_arg(
    index: usize,
    out: *mut *mut SymPrintFragment,
) -> i32 {
    unsafe { produce_fragment(out, || Ok(PrintFragment::arg(index))) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fragment_index(
    index: usize,
    out: *mut *mut SymPrintFragment,
) -> i32 {
    unsafe { produce_fragment(out, || Ok(PrintFragment::index(index))) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fragment_arguments(out: *mut *mut SymPrintFragment) -> i32 {
    unsafe { produce_fragment(out, || Ok(PrintFragment::arguments())) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fragment_arg_range(
    start: usize,
    end: usize,
    has_end: i32,
    sep: i32,
    out: *mut *mut SymPrintFragment,
) -> i32 {
    unsafe {
        produce_fragment(out, || {
            let separator = match sep {
                0 => ArgumentSeparator::Comma,
                1 => ArgumentSeparator::Space,
                2 => ArgumentSeparator::Product,
                _ => return Err(invalid(format!("unknown argument separator {sep}"))),
            };
            if has_end != 0 {
                Ok(PrintFragment::join(start..end, separator))
            } else {
                Ok(PrintFragment::join(start.., separator))
            }
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fragment_accent(
    body: *const SymPrintFragment,
    accent: i32,
    out: *mut *mut SymPrintFragment,
) -> i32 {
    unsafe {
        produce_fragment(out, || {
            let accent = decode_accent(accent)?;
            Ok(fragment(body)?.clone().accent(accent))
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fragment_fenced(
    open: *const c_char,
    open_len: usize,
    body: *const SymPrintFragment,
    close: *const c_char,
    close_len: usize,
    out: *mut *mut SymPrintFragment,
) -> i32 {
    unsafe {
        produce_fragment(out, || {
            let open = text(open, open_len)?;
            let close = text(close, close_len)?;
            Ok(PrintFragment::fenced(open, fragment(body)?.clone(), close))
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fragment_infix(
    op: *const c_char,
    op_len: usize,
    out: *mut *mut SymPrintFragment,
) -> i32 {
    unsafe { produce_fragment(out, || Ok(PrintFragment::infix(text(op, op_len)?))) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fragment_infix_between(
    left: *const SymPrintFragment,
    op: *const c_char,
    op_len: usize,
    right: *const SymPrintFragment,
    out: *mut *mut SymPrintFragment,
) -> i32 {
    unsafe {
        produce_fragment(out, || {
            let op = text(op, op_len)?;
            Ok(PrintFragment::infix_between(
                fragment(left)?.clone(),
                op,
                fragment(right)?.clone(),
            ))
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fragment_fraction(
    num: *const SymPrintFragment,
    den: *const SymPrintFragment,
    out: *mut *mut SymPrintFragment,
) -> i32 {
    unsafe {
        produce_fragment(out, || {
            Ok(PrintFragment::fraction(
                fragment(num)?.clone(),
                fragment(den)?.clone(),
            ))
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fragment_root(
    radicand: *const SymPrintFragment,
    degree: *const SymPrintFragment,
    out: *mut *mut SymPrintFragment,
) -> i32 {
    unsafe {
        produce_fragment(out, || {
            let deg = if degree.is_null() {
                None
            } else {
                Some(fragment(degree)?.clone())
            };
            Ok(PrintFragment::root(fragment(radicand)?.clone(), deg))
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fragment_subscript(
    base: *const SymPrintFragment,
    sub: *const SymPrintFragment,
    out: *mut *mut SymPrintFragment,
) -> i32 {
    unsafe {
        produce_fragment(out, || {
            Ok(fragment(base)?.clone().subscript(fragment(sub)?.clone()))
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fragment_superscript(
    base: *const SymPrintFragment,
    sup: *const SymPrintFragment,
    out: *mut *mut SymPrintFragment,
) -> i32 {
    unsafe {
        produce_fragment(out, || {
            Ok(fragment(base)?.clone().superscript(fragment(sup)?.clone()))
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fragment_scripts(
    base: *const SymPrintFragment,
    sub: *const SymPrintFragment,
    sup: *const SymPrintFragment,
    out: *mut *mut SymPrintFragment,
) -> i32 {
    unsafe {
        produce_fragment(out, || {
            Ok(fragment(base)?
                .clone()
                .scripts(fragment(sub)?.clone(), fragment(sup)?.clone()))
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fragment_tensor(
    base: *const SymPrintFragment,
    positions: *const c_char,
    positions_len: usize,
    out: *mut *mut SymPrintFragment,
) -> i32 {
    unsafe {
        produce_fragment(out, || {
            let pos = text(positions, positions_len)?;
            PrintFragment::tensor(fragment(base)?.clone(), pos).map_err(invalid)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fragment_sequence(
    parts: *const *const SymPrintFragment,
    n: usize,
    out: *mut *mut SymPrintFragment,
) -> i32 {
    unsafe {
        produce_fragment(out, || {
            if n == 0 {
                return Ok(PrintFragment::sequence(std::iter::empty()));
            }
            if parts.is_null() {
                return Err(invalid("null fragment array pointer"));
            }
            let slice = std::slice::from_raw_parts(parts, n);
            let mut items = Vec::with_capacity(n);
            for &p in slice {
                items.push(fragment(p)?.clone());
            }
            Ok(PrintFragment::sequence(items))
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fragment_with_precedence(
    body: *const SymPrintFragment,
    prec: i32,
    out: *mut *mut SymPrintFragment,
) -> i32 {
    unsafe {
        produce_fragment(out, || {
            let prec = decode_precedence(prec)?;
            Ok(fragment(body)?.clone().with_precedence(prec))
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fragment_as_head(
    body: *const SymPrintFragment,
    out: *mut *mut SymPrintFragment,
) -> i32 {
    unsafe { produce_fragment(out, || Ok(fragment(body)?.clone().as_head())) }
}

/// Like `sym_fragment_tensor`, with one explicit index fragment per tensor position.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fragment_tensor_with_indices(
    base: *const SymPrintFragment,
    positions: *const c_char,
    positions_len: usize,
    indices: *const *const SymPrintFragment,
    n: usize,
    out: *mut *mut SymPrintFragment,
) -> i32 {
    unsafe {
        produce_fragment(out, || {
            let pos = text(positions, positions_len)?;
            if n > 0 && indices.is_null() {
                return Err(invalid("null fragment array pointer"));
            }
            let slice = if n == 0 {
                &[][..]
            } else {
                std::slice::from_raw_parts(indices, n)
            };
            let items = slice
                .iter()
                .map(|&p| fragment(p).cloned())
                .collect::<Result<Vec<_>>>()?;
            PrintFragment::tensor_with_indices(fragment(base)?.clone(), pos, items).map_err(invalid)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fragment_validate(f: *const SymPrintFragment) -> i32 {
    guard(|| unsafe { fragment(f) }?.validate().map_err(invalid))
}

/// Validate a template against a concrete atom, including all of its argument references.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_fragment_validate_for(
    f: *const SymPrintFragment,
    a: *const SymAtom,
) -> i32 {
    guard(|| {
        let frag = unsafe { fragment(f) }?;
        let target = unsafe { atom(a) }?;
        frag.validate_for(target.as_view()).map_err(invalid)
    })
}

// ============================================================================================
// 3. Symbol registration with live-updatable PrintFragment display template
// ============================================================================================

/// Live display templates for one symbol: `var` is used when the symbol is printed as a bare
/// variable (`AtomView::Var`), `call` for everything else (function applications).
struct DisplaySlotEntry {
    var: Option<Arc<PrintFragment>>,
    call: Arc<PrintFragment>,
}

type DisplaySlot = Arc<RwLock<DisplaySlotEntry>>;

/// Live display slots, keyed by the interned [`Symbol`] (compared by id), so that names that
/// resolve to different symbols (`julia::sin` and the built-in `sin`) never share a slot.
fn display_registry() -> &'static Mutex<HashMap<Symbol, DisplaySlot>> {
    static REGISTRY: OnceLock<Mutex<HashMap<Symbol, DisplaySlot>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Whether `frag` is a zero-arity label, i.e. it renders without referencing any function
/// argument and is therefore valid for a bare variable. Atom-dependent variants (`Native`,
/// `MapArg`, `At`) and any future variants are conservatively treated as non-labels.
fn is_label(frag: &PrintFragment) -> bool {
    use PrintFragment as P;
    match frag {
        P::Text(_) | P::Styled(..) | P::Raw(_) => true,
        P::Head(b)
        | P::WithPrecedence(_, b)
        | P::WithRole(_, b)
        | P::WithCustomRole(_, b)
        | P::Fenced(_, b, _)
        | P::Accent(_, b) => is_label(b),
        P::Infix(_, l, r) | P::Fraction(l, r) | P::Subscript(l, r) | P::Superscript(l, r) => {
            is_label(l) && is_label(r)
        }
        P::Scripts(b, lo, hi) => is_label(b) && is_label(lo) && is_label(hi),
        P::Root(r, d) => is_label(r) && d.as_deref().is_none_or(is_label),
        P::Sequence(items) => items.iter().all(is_label),
        P::MultiScripts { base, left, right } => {
            is_label(base)
                && left.iter().chain(right.iter()).all(|pair| match pair {
                    ScriptPair::Lower(f) | ScriptPair::Upper(f) => is_label(f),
                    ScriptPair::Both { lower, upper } => is_label(lower) && is_label(upper),
                })
        }
        _ => false,
    }
}

/// Derive the bare-variable display of a call template, or `None` when there is no sensible
/// label (the symbol then prints with its plain name as a variable).
///
/// - a label template is its own variable display (`a^†`, `bold("p")`, `x / y`);
/// - scripts and tensor slots are stripped down to their base (`tensor("g", "__")` -> `g`,
///   `bold("p")[index(1)]` -> `bold("p")`);
/// - accents, heads and precedence wrappers are kept around the derived base;
/// - a sequence uses its leading item (`cal("L") * parens(args())` -> `cal("L")`).
fn derive_var_fallback(frag: &PrintFragment) -> Option<PrintFragment> {
    use PrintFragment as P;
    if is_label(frag) {
        return Some(frag.clone());
    }
    match frag {
        P::MultiScripts { base, .. }
        | P::Subscript(base, _)
        | P::Superscript(base, _)
        | P::Scripts(base, _, _)
        | P::WithRole(_, base)
        | P::WithCustomRole(_, base) => derive_var_fallback(base),
        P::WithPrecedence(prec, b) => derive_var_fallback(b).map(|f| f.with_precedence(*prec)),
        P::Head(b) => derive_var_fallback(b).map(PrintFragment::as_head),
        P::Accent(accent, b) => derive_var_fallback(b).map(|f| f.accent(*accent)),
        P::Sequence(items) => items.first().and_then(derive_var_fallback),
        _ => None,
    }
}

/// Register (or live-update) the display templates of a symbol. `var = None` derives the
/// bare-variable display from `call` via [`derive_var_fallback`].
///
/// A symbol created here gets a live display slot, so registering it again swaps both
/// templates in place. Without a bare-variable template, a bare variable prints with its
/// native name, also when rendering strictly.
///
/// A symbol that already exists without a slot (used before any display was given) cannot
/// receive a print callback anymore. Symbolica then attaches a single static template, used
/// for calls and bare variables alike: this happens for `var = None` or an explicit `var`
/// equal to `call`, while any other explicit `var` is an error rather than silently dropped.
fn register_symbol_display(
    name: &str,
    attributes: u32,
    var: Option<PrintFragment>,
    call: PrintFragment,
) -> Result<symbolica::atom::Atom> {
    call.validate().map_err(invalid)?;
    let explicit_var = var.is_some();
    let var = match var {
        Some(v) => {
            v.validate().map_err(invalid)?;
            if !is_label(&v) {
                return Err(invalid(
                    "the bare-variable display fragment must not reference function arguments",
                ));
            }
            Some(v)
        }
        None => derive_var_fallback(&call),
    };
    let entry = DisplaySlotEntry {
        var: var.map(Arc::new),
        call: Arc::new(call),
    };

    let (var, call) = (entry.var.clone(), Arc::clone(&entry.call));
    let mut reg = display_registry().lock().unwrap_or_else(|e| e.into_inner());

    // A new symbol: install a pure-Rust PrintOutput slot via `with_print_output`. Symbolica
    // refuses a print callback for any existing symbol, without side effects.
    let slot: DisplaySlot = Arc::new(RwLock::new(entry));
    let cb_slot = Arc::clone(&slot);
    let builder = symbol_builder(name, attributes)?.with_print_output(move |atom, _ctx| {
        let entry = cb_slot.read().unwrap_or_else(|e| e.into_inner());
        if matches!(atom, AtomView::Var(_)) {
            // Without a bare-variable template the native name is printed (also when strict).
            return entry
                .var
                .as_ref()
                .map(|v| PrintOutput::Shared(Arc::clone(v)));
        }
        Some(PrintOutput::Shared(Arc::clone(&entry.call)))
    });
    if let Ok(sym) = builder.build() {
        reg.insert(sym, slot);
        return Ok(symbolica::atom::Atom::var(sym));
    }

    // An existing symbol; this also reports conflicting attributes.
    let sym = symbol_builder(name, attributes)?.build().map_err(failed)?;

    // It has a live display slot: swap both templates in place under one write lock so that
    // Pluto / REPL cell edits never fail.
    if let Some(existing) = reg.get(&sym) {
        *existing.write().unwrap_or_else(|e| e.into_inner()) = DisplaySlotEntry { var, call };
        return Ok(symbolica::atom::Atom::var(sym));
    }

    // It was created (used) before without a slot, so it can no longer get a print callback.
    // Symbolica can attach a single static template, used for calls and bare variables alike,
    // which cannot honor a different explicit bare-variable display.
    if explicit_var && var.as_deref() != Some(&*call) {
        return Err(failed(format!(
            "the symbol {name} was already used without a display, so it can only receive a \
             single static template for both calls and bare variables; give the display before \
             the first use of the symbol, or omit the separate bare-variable display `var`"
        )));
    }
    let sym = symbol_builder(name, attributes)?
        .with_display(PrintFragment::clone(&call))
        .build()
        .map_err(failed)?;
    Ok(symbolica::atom::Atom::var(sym))
}

/// Register a symbol displayed with `display` as a call; the bare-variable display is derived
/// automatically (see [`sym_symbol_with_display_pair`]).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_symbol_with_display(
    name: *const c_char,
    len: usize,
    attributes: u32,
    display: *const SymPrintFragment,
    out: *mut *mut SymAtom,
) -> i32 {
    unsafe {
        produce(out, || {
            let name = text(name, len)?;
            register_symbol_display(name, attributes, None, fragment(display)?.clone())
        })
    }
}

/// Register a symbol with separate bare-variable (`var_frag`, nullable) and call (`call_frag`)
/// display templates. With `var_frag == NULL` the variable display is derived from `call_frag`
/// (its leading label, e.g. the base of a tensor), falling back to the plain symbol name.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_symbol_with_display_pair(
    name: *const c_char,
    len: usize,
    attributes: u32,
    var_frag: *const SymPrintFragment,
    call_frag: *const SymPrintFragment,
    out: *mut *mut SymAtom,
) -> i32 {
    unsafe {
        produce(out, || {
            let name = text(name, len)?;
            let var = if var_frag.is_null() {
                None
            } else {
                Some(fragment(var_frag)?.clone())
            };
            register_symbol_display(name, attributes, var, fragment(call_frag)?.clone())
        })
    }
}

// ============================================================================================
// 4. Unified scoped rendering (Render + optional Julia callback)
// ============================================================================================

fn render_printable<T>(
    value: &T,
    opts_ptr: *const SymRenderOptions,
    cb: Option<SymPrintCallbackFn>,
    userdata: *mut c_void,
) -> Result<String>
where
    T: for<'r> symbolica::printer::Printable<symbolica::printer::RenderSession<'r, String>>,
    T: for<'r> symbolica::printer::Printable<
        symbolica::printer::RenderSession<'r, std::convert::Infallible>,
    >,
{
    let (options, strict) = if opts_ptr.is_null() {
        (crate::atom::plain_options(), false)
    } else {
        let ro = unsafe { borrow(opts_ptr) }?;
        (ro.options.clone(), ro.strict)
    };

    if let Some(callback) = cb {
        let mut renderer = Render::new(options)
            .strict(strict)
            .with_try_print(move |a: AtomView<'_>, ctx: PrintContext<'_>| {
                let (role, matrix_row, matrix_col) = encode_role(ctx.role());
                let info = SymPrintContextInfo {
                    mode: encode_mode(ctx.mode()),
                    role,
                    depth: ctx.depth(),
                    script_depth: ctx.script_depth(),
                    accent: encode_accent(ctx.accent()),
                    matrix_row,
                    matrix_col,
                };
                let atom_ptr = Box::into_raw(Box::new(SymAtom(a.to_owned())));
                let mut err_flag: i32 = 0;
                let frag_ptr = unsafe { callback(atom_ptr, &info, userdata, &mut err_flag) };
                if err_flag != 0 {
                    if !frag_ptr.is_null() {
                        drop(unsafe { Box::from_raw(frag_ptr) });
                    }
                    return Err("custom print callback threw an exception".to_string());
                }
                if frag_ptr.is_null() {
                    Ok(None)
                } else {
                    let owned = unsafe { Box::from_raw(frag_ptr) };
                    Ok(Some(PrintOutput::Owned(owned.0)))
                }
            });
        renderer.format(value).map_err(failed)
    } else {
        let mut renderer = Render::new(options).strict(strict);
        renderer.format(value).map_err(failed)
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_render_atom(
    a: *const SymAtom,
    opts: *const SymRenderOptions,
    cb: Option<SymPrintCallbackFn>,
    userdata: *mut c_void,
    out: *mut *mut c_char,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let rendered = render_printable(unsafe { atom(a) }?, opts, cb, userdata)?;
        unsafe { write_string(out, rendered) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_render_poly(
    p: *const SymPoly,
    opts: *const SymRenderOptions,
    cb: Option<SymPrintCallbackFn>,
    userdata: *mut c_void,
    out: *mut *mut c_char,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let rendered = render_printable(&unsafe { borrow(p) }?.0, opts, cb, userdata)?;
        unsafe { write_string(out, rendered) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_render_ffpoly(
    p: *const SymFFPoly,
    opts: *const SymRenderOptions,
    cb: Option<SymPrintCallbackFn>,
    userdata: *mut c_void,
    out: *mut *mut c_char,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let rendered = render_printable(&unsafe { borrow(p) }?.0, opts, cb, userdata)?;
        unsafe { write_string(out, rendered) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_render_ratpoly(
    p: *const SymRatPoly,
    opts: *const SymRenderOptions,
    cb: Option<SymPrintCallbackFn>,
    userdata: *mut c_void,
    out: *mut *mut c_char,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let rendered = render_printable(&unsafe { borrow(p) }?.0, opts, cb, userdata)?;
        unsafe { write_string(out, rendered) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_render_ffratpoly(
    p: *const SymFFRatPoly,
    opts: *const SymRenderOptions,
    cb: Option<SymPrintCallbackFn>,
    userdata: *mut c_void,
    out: *mut *mut c_char,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let rendered = render_printable(&unsafe { borrow(p) }?.0, opts, cb, userdata)?;
        unsafe { write_string(out, rendered) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_render_series(
    s: *const SymSeries,
    opts: *const SymRenderOptions,
    cb: Option<SymPrintCallbackFn>,
    userdata: *mut c_void,
    out: *mut *mut c_char,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let rendered = render_printable(&unsafe { borrow(s) }?.0, opts, cb, userdata)?;
        unsafe { write_string(out, rendered) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_render_matrix(
    m: *const SymMatrix,
    opts: *const SymRenderOptions,
    cb: Option<SymPrintCallbackFn>,
    userdata: *mut c_void,
    out: *mut *mut c_char,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let rendered = render_printable(&unsafe { borrow(m) }?.0, opts, cb, userdata)?;
        unsafe { write_string(out, rendered) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_render_ffmatrix(
    m: *const SymFFMatrix,
    opts: *const SymRenderOptions,
    cb: Option<SymPrintCallbackFn>,
    userdata: *mut c_void,
    out: *mut *mut c_char,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let rendered = render_printable(&unsafe { borrow(m) }?.0, opts, cb, userdata)?;
        unsafe { write_string(out, rendered) }
    })
}

#[cfg(test)]
mod tests {
    use super::{derive_var_fallback, is_label};
    use symbolica::printer::{Accent, PrintFragment as P};

    #[test]
    fn tensor_falls_back_to_base() {
        let call = P::tensor("g", "__").unwrap();
        assert!(!is_label(&call));
        assert_eq!(derive_var_fallback(&call), Some(P::text("g")));
    }

    #[test]
    fn label_is_its_own_fallback() {
        let dag = P::text("a").superscript(P::text("†"));
        assert!(is_label(&dag));
        assert_eq!(derive_var_fallback(&dag), Some(dag.clone()));
    }

    #[test]
    fn scripts_and_sequences_use_leading_label() {
        let bold_p = P::styled("p", symbolica::printer::MathStyle::Bold);
        let p = bold_p.clone().subscript(P::index(0));
        assert_eq!(derive_var_fallback(&p), Some(bold_p));

        let cal_l = P::styled("L", symbolica::printer::MathStyle::Calligraphic);
        let lag = P::sequence([cal_l.clone(), P::fenced("(", P::arguments(), ")")]);
        assert_eq!(derive_var_fallback(&lag), Some(cal_l));
    }

    #[test]
    fn accents_wrap_derived_base() {
        let hatted = P::tensor("T", "^_").unwrap().accent(Accent::Hat);
        assert_eq!(
            derive_var_fallback(&hatted),
            Some(P::text("T").accent(Accent::Hat))
        );
        assert_eq!(derive_var_fallback(&P::arg(0).accent(Accent::Hat)), None);
    }

    #[test]
    fn argument_templates_have_no_fallback() {
        assert_eq!(derive_var_fallback(&P::arg(0)), None);
        assert_eq!(derive_var_fallback(&P::arguments()), None);
        assert_eq!(derive_var_fallback(&P::infix("·")), None);
        assert_eq!(
            derive_var_fallback(&P::fraction(P::arg(0), P::arg(1))),
            None
        );
    }
}
