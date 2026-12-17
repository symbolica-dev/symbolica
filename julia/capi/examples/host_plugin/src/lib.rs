//! A minimal host crate for SymbolicaCAPI.
//!
//! The `cdylib` built from this crate exports every `sym_*` function of SymbolicaCAPI next to
//! the `demo_ext_*` functions below. Both use one Symbolica state, so that `SymbolicaCAPI.jl`
//! can load this library in place of `libsymbolica_capi` (through `SYMBOLICA_CAPI_LIB`) and
//! pass its expression handles to the functions below without copying.
//!
//! Every function follows the conventions of `symbolica_capi.h`: a status code is returned,
//! the message of a failure is read with `sym_last_error`, and returned handles are owned by
//! the caller, who frees them with `sym_atom_free`.
#![allow(clippy::missing_safety_doc)]

use std::ffi::c_char;

use symbolica_capi::{
    SymAtom, atom,
    ffi::write,
    guard, invalid, produce,
    symbolica::{
        atom::{Atom, AtomView, NamespacedSymbol, Symbol},
        symbol,
    },
    text,
};

symbolica_capi::export_symbolica_capi!();

/// Incremented on every incompatible change of the `demo_ext_*` functions.
const DEMO_EXT_ABI_VERSION: u32 = 1;

fn tag() -> Symbol {
    // Defined in the namespace of this crate: `symbolica_host_plugin::demo_tag`.
    symbol!("demo_tag"; Symmetric)
}

// Define the symbols of this crate, with their attributes, when the Symbolica state is created,
// before any other use. Otherwise a client could define `demo_tag` first without attributes,
// after which `symbol!("demo_tag"; Symmetric)` fails.
symbolica_capi::symbolica::initialize!(|| {
    tag();
});

fn variable(a: &Atom) -> symbolica_capi::Result<Symbol> {
    match a.as_view() {
        AtomView::Var(v) => Ok(v.get_symbol()),
        _ => Err(invalid("expected a variable")),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn demo_ext_abi_version() -> u32 {
    DEMO_EXT_ABI_VERSION
}

/// `demo_tag(arg, arg)`, with the symmetric symbol `symbolica_host_plugin::demo_tag`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn demo_ext_make_tagged(arg: *const SymAtom, out: *mut *mut SymAtom) -> i32 {
    unsafe {
        produce(out, || {
            let arg = atom(arg)?;
            Ok(tag().call((arg, arg)))
        })
    }
}

/// Whether the variables `a` and `b` have the same symbol ID.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn demo_ext_same_symbol_id(
    a: *const SymAtom,
    b: *const SymAtom,
    out: *mut i32,
) -> i32 {
    guard(|| unsafe {
        let same = variable(atom(a)?)?.get_id() == variable(atom(b)?)?.get_id();
        write(out, same.into())
    })
}

/// The raw ID of the symbol of the variable `a`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn demo_ext_symbol_id(a: *const SymAtom, out: *mut u32) -> i32 {
    guard(|| unsafe { write(out, variable(atom(a)?)?.get_id()) })
}

/// Look up the symbol with the fully qualified name `name` (such as `julia::x`) as a variable,
/// without defining it. Fails if it does not exist.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn demo_ext_lookup_symbol(
    name: *const c_char,
    len: usize,
    out: *mut *mut SymAtom,
) -> i32 {
    unsafe {
        produce(out, || {
            let name = text(name, len)?;
            let qualified = NamespacedSymbol::try_parse(name)
                .ok_or_else(|| invalid(format!("'{name}' is not a fully qualified symbol name")))?;
            let symbol = Symbol::get_symbol(qualified)
                .ok_or_else(|| invalid(format!("symbol '{name}' is not defined")))?;
            Ok(Atom::var(symbol))
        })
    }
}
