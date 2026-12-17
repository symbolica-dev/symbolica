//! Versioned, panic-safe C ABI for Symbolica.
//!
//! The contract is documented in `include/symbolica_capi.h`, which must be kept in sync with
//! the `extern "C"` functions in this crate. In short: handles are opaque heap pointers owned
//! by the caller, fallible functions return a status code and write results through
//! out-pointers, and no panic ever crosses the boundary.
//!
//! # Host crates
//!
//! Besides the `cdylib`, the crate is built as an `rlib`, so that a crate built on Symbolica
//! (a *host*) can link it into its own `cdylib`. That single library exports all `sym_*`
//! functions next to the host's own C functions, and both share one Symbolica state: symbols,
//! namespaces and the license. SymbolicaCAPI.jl loads it through `SYMBOLICA_CAPI_LIB`, and a
//! companion Julia package reaches the host's functions through `SymbolicaCAPI.Host`.
//!
//! ```ignore
//! symbolica_capi::export_symbolica_capi!();
//!
//! #[unsafe(no_mangle)]
//! pub unsafe extern "C" fn my_double(a: *const SymAtom, out: *mut *mut SymAtom) -> i32 {
//!     unsafe { symbolica_capi::produce(out, || Ok(symbolica_capi::atom(a)? * 2)) }
//! }
//! ```
//!
//! The host must depend on the same `symbolica` as this crate (re-exported as
//! [`symbolica`]), keep `panic = "unwind"` and apply the same `[patch]` section, since
//! profiles and patches of dependencies are ignored by Cargo.
#![allow(clippy::missing_safety_doc)] // The safety contract is stated once, in the C header.

use std::{
    ffi::{CString, c_char, c_void},
    sync::OnceLock,
};

use symbolica::license::LicenseManager;

pub use symbolica;

mod algebra_ext;
mod atom;
mod display;
mod eval;
pub mod ffi;
mod poly;
mod render;
mod workflow_ext;

pub use algebra_ext::{SymFFMatrix, SymFFPoly, SymFFRatPoly, SymMatrix, SymRatPoly, SymSeries};
pub use atom::{SymAtom, atom, atoms, produce};
pub use eval::{SymCompiledEvaluator, SymEvaluator};
pub use ffi::{
    Result, borrow, clear, failed, free, guard, invalid, text, write_handle, write_string,
};
pub use poly::SymPoly;
pub use render::{SymPrintFragment, SymRenderOptions};

use ffi::write;

/// Incremented on every incompatible change of the ABI.
pub const ABI_VERSION: u32 = 1;

/// Namespace of symbols given without an explicit one.
const NAMESPACE: &str = "julia";

#[unsafe(no_mangle)]
pub extern "C" fn sym_abi_version() -> u32 {
    ABI_VERSION
}

/// Symbolica version, as a static string.
#[unsafe(no_mangle)]
pub extern "C" fn sym_version() -> *const c_char {
    static VERSION: OnceLock<CString> = OnceLock::new();
    VERSION
        .get_or_init(|| CString::new(LicenseManager::get_version()).unwrap_or_default())
        .as_ptr()
}

/// Message of the last failing call on this thread; valid until the next failing call.
#[unsafe(no_mangle)]
pub extern "C" fn sym_last_error() -> *const c_char {
    ffi::last_error()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_string_free(s: *mut c_char) {
    if !s.is_null() {
        drop(unsafe { CString::from_raw(s) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_is_licensed(out: *mut i32) -> i32 {
    guard(|| unsafe { write(out, LicenseManager::is_licensed().into()) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_set_license_key(key: *const c_char, len: usize) -> i32 {
    guard(|| LicenseManager::set_license_key(unsafe { text(key, len) }?).map_err(failed))
}

/// An exported C function of this crate: its name and address.
pub struct CapiSymbol {
    pub name: &'static str,
    pub address: *const c_void,
}

// The addresses are those of functions, which are immutable and valid on every thread.
unsafe impl Sync for CapiSymbol {}

macro_rules! capi_symbols {
    ($($module:ident => [$($name:ident),* $(,)?],)*) => {
        /// Every exported `sym_*` function, in the order of `include/symbolica_capi.h`.
        ///
        /// Referencing this table forces the linker to keep all of them, also when this crate
        /// is linked as an `rlib`; see [`export_symbolica_capi!`].
        pub static CAPI_SYMBOLS: &[CapiSymbol] = &[
            $($(CapiSymbol { name: stringify!($name), address: $module::$name as *const c_void },)*)*
        ];
    };
}

// `tools/check_abi.jl` checks this table against the header.
capi_symbols! {
    crate => [
        sym_last_error, sym_abi_version, sym_version, sym_string_free, sym_is_licensed,
        sym_set_license_key,
    ],
    atom => [
        sym_atom_free, sym_symbol, sym_atom_parse, sym_atom_from_i64, sym_atom_from_ratio,
        sym_atom_from_f64, sym_atom_from_complex_f64, sym_atom_from_decimal, sym_atom_call,
        sym_atom_eq, sym_atom_hash, sym_atom_byte_size, sym_atom_to_string, sym_atom_number_kind,
        sym_atom_type, sym_atom_nargs, sym_atom_arg, sym_atom_head, sym_atom_to_ratio,
        sym_atom_to_complex_f64, sym_atom_neg, sym_atom_add, sym_atom_sub, sym_atom_mul,
        sym_atom_div, sym_atom_pow, sym_atom_sin, sym_atom_cos, sym_atom_tan, sym_atom_exp,
        sym_atom_log, sym_atom_sqrt, sym_atom_expand, sym_atom_expand_in, sym_atom_factor,
        sym_atom_together, sym_atom_cancel, sym_atom_derivative, sym_atom_collect,
        sym_atom_collect_symbol, sym_atom_apart, sym_atom_coefficient, sym_atom_series,
        sym_solve_linear_system, sym_atom_replace, sym_atom_matches, sym_matches_free,
        sym_matches_len, sym_matches_bindings, sym_matches_get, sym_atom_evaluate,
        sym_atom_evaluate_complex,
    ],
    poly => [
        sym_poly_free, sym_poly_from_atom, sym_poly_to_atom, sym_poly_to_string, sym_poly_eq,
        sym_poly_neg, sym_poly_add, sym_poly_sub, sym_poly_mul, sym_poly_div, sym_poly_rem,
        sym_poly_gcd, sym_poly_pow, sym_poly_content, sym_poly_nterms, sym_poly_nvars,
        sym_poly_variable, sym_poly_degree, sym_poly_factor, sym_factors_free, sym_factors_len,
        sym_factors_constant, sym_factors_get,
    ],
    eval => [
        sym_evaluator_new, sym_evaluator_free, sym_evaluator_shape, sym_evaluator_evaluate,
        sym_evaluator_evaluate_complex, sym_evaluator_compile, sym_compiled_free,
        sym_compiled_shape, sym_compiled_evaluate, sym_compiled_evaluate_complex,
    ],
    display => [
        sym_pager_javascript, sym_viewer_from_atom, sym_viewer_from_poly, sym_viewer_free,
        sym_viewer_is_compact, sym_viewer_initial_page, sym_viewer_handle_message,
        sym_viewer_static_html, sym_viewer_from_ffpoly, sym_viewer_from_ratpoly,
        sym_viewer_from_ffratpoly, sym_viewer_from_series, sym_viewer_from_matrix,
        sym_viewer_from_ffmatrix,
    ],
    algebra_ext => [
        sym_ffpoly_free, sym_ffpoly_from_atom, sym_ffpoly_to_atom, sym_ffpoly_to_string,
        sym_ffpoly_eq, sym_ffpoly_neg, sym_ffpoly_add, sym_ffpoly_sub, sym_ffpoly_mul,
        sym_ffpoly_div, sym_ffpoly_rem, sym_ffpoly_gcd, sym_ffpoly_pow, sym_ffpoly_nterms,
        sym_ffpoly_degree, sym_ffpoly_prime, sym_ffpoly_factor, sym_fffactors_free,
        sym_fffactors_len, sym_fffactors_constant, sym_fffactors_get, sym_ratpoly_free,
        sym_ratpoly_from_atom, sym_ratpoly_to_atom, sym_ratpoly_to_string, sym_ratpoly_eq,
        sym_ratpoly_neg, sym_ratpoly_add, sym_ratpoly_sub, sym_ratpoly_mul, sym_ratpoly_div,
        sym_ratpoly_pow, sym_ratpoly_numerator, sym_ratpoly_denominator, sym_ffratpoly_free,
        sym_ffratpoly_from_atom, sym_ffratpoly_to_atom, sym_ffratpoly_to_string, sym_ffratpoly_eq,
        sym_ffratpoly_neg, sym_ffratpoly_add, sym_ffratpoly_sub, sym_ffratpoly_mul,
        sym_ffratpoly_div, sym_ffratpoly_pow, sym_ffratpoly_numerator, sym_ffratpoly_denominator,
        sym_ffratpoly_prime, sym_series_free, sym_series_from_atom, sym_series_to_atom,
        sym_series_to_string, sym_series_eq, sym_series_neg, sym_series_add, sym_series_sub,
        sym_series_mul, sym_series_div, sym_series_pow, sym_series_rpow, sym_series_sin,
        sym_series_cos, sym_series_exp, sym_series_log, sym_series_derivative,
        sym_series_integrate, sym_series_coefficient, sym_series_relative_order,
        sym_series_absolute_order, sym_matrix_free, sym_matrix_new, sym_matrix_shape,
        sym_matrix_get, sym_matrix_add, sym_matrix_sub, sym_matrix_mul, sym_matrix_transpose,
        sym_matrix_det, sym_matrix_inv, sym_matrix_solve, sym_matrix_row_reduce,
        sym_matrix_from_ratpoly, sym_matrix_get_ratpoly, sym_matrix_det_ratpoly, sym_ffmatrix_free,
        sym_ffmatrix_new, sym_ffmatrix_shape, sym_ffmatrix_prime, sym_ffmatrix_get,
        sym_ffmatrix_add, sym_ffmatrix_sub, sym_ffmatrix_mul, sym_ffmatrix_transpose,
        sym_ffmatrix_det, sym_ffmatrix_inv, sym_ffmatrix_solve, sym_ffmatrix_row_reduce, sym_solve,
        sym_solutionset_free, sym_solutionset_len, sym_solutionset_is_complete,
        sym_solutionset_sol_len, sym_solutionset_sol_get, sym_solutionset_to_string,
    ],
    workflow_ext => [
        sym_condition_free, sym_condition_and, sym_condition_or, sym_condition_not,
        sym_condition_req_type, sym_condition_req_lit, sym_condition_req_len,
        sym_condition_relation, sym_atom_replace_cond, sym_transformer_new, sym_transformer_free,
        sym_transformer_push_expand, sym_transformer_push_collect,
        sym_transformer_push_collect_symbol, sym_transformer_push_factor,
        sym_transformer_push_together, sym_transformer_push_cancel, sym_transformer_push_apart,
        sym_transformer_push_derivative, sym_transformer_push_replace, sym_transformer_push_repeat,
        sym_transformer_concat, sym_transformer_execute, sym_integrator_continuous,
        sym_integrator_free, sym_integrator_dims, sym_integrator_integrate_cfunc,
        sym_integrator_integrate_compiled, sym_integrator_sample_batch, sym_integrator_update,
        sym_graph_new, sym_graph_free, sym_graph_add_node, sym_graph_add_edge, sym_graph_counts,
        sym_graph_is_connected, sym_graph_is_isomorphic, sym_graph_canonize, sym_graph_to_dot,
        sym_graph_to_mermaid, sym_atom_serialize, sym_atom_deserialize, sym_bytes_free,
    ],
    render => [
        sym_render_options_free, sym_render_options_from_config, sym_fragment_free,
        sym_fragment_clone, sym_fragment_text, sym_fragment_styled, sym_fragment_raw,
        sym_fragment_arg, sym_fragment_index, sym_fragment_arguments, sym_fragment_arg_range,
        sym_fragment_accent, sym_fragment_fenced, sym_fragment_infix, sym_fragment_infix_between,
        sym_fragment_fraction, sym_fragment_root, sym_fragment_subscript, sym_fragment_superscript,
        sym_fragment_scripts, sym_fragment_tensor, sym_fragment_sequence,
        sym_fragment_with_precedence, sym_fragment_as_head, sym_fragment_tensor_with_indices,
        sym_fragment_validate, sym_fragment_validate_for, sym_symbol_with_display,
        sym_symbol_with_display_pair, sym_render_atom, sym_render_poly, sym_render_ffpoly,
        sym_render_ratpoly, sym_render_ffratpoly, sym_render_series, sym_render_matrix,
        sym_render_ffmatrix,
    ],
}

/// Keep all `sym_*` functions of the C ABI in the library being linked, and return their
/// number. Calling this is equivalent to [`export_symbolica_capi!`].
#[inline(never)]
pub fn ensure_linked() -> usize {
    std::hint::black_box(CAPI_SYMBOLS).len()
}

/// Export the whole C ABI of SymbolicaCAPI from the `cdylib` of a host crate.
///
/// Rustc exports the `#[no_mangle]` functions of `rlib` dependencies from a `cdylib`, but a
/// linker only pulls in the object files of an archive that are referenced. This macro adds a
/// `#[used]` reference to [`CAPI_SYMBOLS`], so that every `sym_*` function is linked, and
/// hence exported, regardless of the linker, LTO and `--gc-sections`. Invoke it once, at
/// module level, in the host's `cdylib`.
#[macro_export]
macro_rules! export_symbolica_capi {
    () => {
        const _: () = {
            #[used]
            static SYMBOLICA_CAPI_SYMBOLS: &&[$crate::CapiSymbol] = &$crate::CAPI_SYMBOLS;
        };
    };
}
