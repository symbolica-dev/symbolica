//! Versioned, panic-safe C ABI for Symbolica.
//!
//! The contract is documented in `include/symbolica_capi.h`, which must be kept in sync with
//! the `extern "C"` functions in this crate. In short: handles are opaque heap pointers owned
//! by the caller, fallible functions return a status code and write results through
//! out-pointers, and no panic ever crosses the boundary.
#![allow(clippy::missing_safety_doc)] // The safety contract is stated once, in the C header.

use std::{
    ffi::{CString, c_char},
    sync::OnceLock,
};

use symbolica::license::LicenseManager;

mod atom;
mod display;
mod eval;
mod ffi;
mod poly;

use ffi::{failed, guard, text, write};

/// Incremented on every incompatible change of the ABI.
const ABI_VERSION: u32 = 1;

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
