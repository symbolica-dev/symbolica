//! Error reporting, panic containment and pointer validation shared by all entry points.

use std::{
    cell::{Cell, RefCell},
    ffi::{CString, c_char},
    panic::{AssertUnwindSafe, catch_unwind},
    ptr,
    sync::Once,
};

/// The call succeeded.
pub const SYM_OK: i32 = 0;
/// An argument was null, not UTF-8, out of range or of the wrong kind.
pub const SYM_ERR_INVALID_ARGUMENT: i32 = 1;
/// The arguments were well formed but Symbolica could not perform the operation.
pub const SYM_ERR_OPERATION: i32 = 2;
/// Symbolica panicked. The panic was contained.
pub const SYM_ERR_PANIC: i32 = 3;

pub struct Error {
    code: i32,
    pub(crate) message: String,
}

pub type Result<T> = std::result::Result<T, Error>;

pub fn invalid(message: impl Into<String>) -> Error {
    Error {
        code: SYM_ERR_INVALID_ARGUMENT,
        message: message.into(),
    }
}

pub fn failed(message: impl ToString) -> Error {
    Error {
        code: SYM_ERR_OPERATION,
        message: message.to_string(),
    }
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::default();
    static GUARD_DEPTH: Cell<usize> = const { Cell::new(0) };
    static PANIC_MESSAGE: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Record panics raised inside a guarded call instead of printing them to stderr.
/// Panics on other threads (e.g. license checks) keep the default behavior.
fn install_panic_hook() {
    static HOOK: Once = Once::new();
    HOOK.call_once(|| {
        let default_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if GUARD_DEPTH.try_with(|d| d.get() > 0).unwrap_or(false) {
                let _ = PANIC_MESSAGE.try_with(|m| *m.borrow_mut() = Some(info.to_string()));
            } else {
                default_hook(info);
            }
        }));
    });
}

/// Remove the terminal escape sequences that Symbolica puts in some messages.
fn strip_ansi(message: &str) -> String {
    let mut parts = message.split("\x1b[");
    let mut plain = parts.next().unwrap_or_default().to_owned();
    for part in parts {
        // A color sequence ends at its first letter.
        let end = part.find(|c: char| c.is_ascii_alphabetic());
        plain.push_str(end.map_or(part, |i| &part[i + 1..]));
    }
    plain
}

fn set_last_error(message: &str) {
    // Interior NULs cannot be represented in a C string.
    let message = strip_ansi(message).replace('\0', "\\0");
    let message = CString::new(message).unwrap_or_default();
    LAST_ERROR.with(|e| *e.borrow_mut() = message);
}

pub fn last_error() -> *const c_char {
    LAST_ERROR
        .try_with(|e| e.borrow().as_ptr())
        .unwrap_or(c"".as_ptr())
}

/// Run `f`, turning errors and panics into a status code and a thread-local message.
pub fn guard(f: impl FnOnce() -> Result<()>) -> i32 {
    install_panic_hook();
    GUARD_DEPTH.with(|d| d.set(d.get() + 1));
    let result = catch_unwind(AssertUnwindSafe(f));
    GUARD_DEPTH.with(|d| d.set(d.get() - 1));

    match result {
        Ok(Ok(())) => SYM_OK,
        Ok(Err(e)) => {
            set_last_error(&e.message);
            e.code
        }
        Err(payload) => {
            // Dropping an arbitrary payload may itself panic.
            let _ = catch_unwind(AssertUnwindSafe(move || drop(payload)));
            let message = PANIC_MESSAGE
                .with(|m| m.borrow_mut().take())
                .unwrap_or_else(|| "unknown panic".into());
            set_last_error(&format!("internal Symbolica panic: {message}"));
            SYM_ERR_PANIC
        }
    }
}

/// Free a handle. Null is ignored. The last error is deliberately left untouched, since
/// garbage collectors may free handles between a failing call and `sym_last_error`.
///
/// # Safety
/// `handle` must be null or a live pointer obtained from [`write_handle`].
pub unsafe fn free<T>(handle: *mut T) {
    if !handle.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(handle) })));
    }
}

/// # Safety
/// `p` must be null or point to a live `T` for the duration of `'a`.
pub unsafe fn borrow<'a, T>(p: *const T) -> Result<&'a T> {
    unsafe { p.as_ref() }.ok_or_else(|| invalid("null pointer argument"))
}

/// # Safety
/// `p` must be null or point to `len` readable values for the duration of `'a`.
pub unsafe fn slice<'a, T>(p: *const T, len: usize) -> Result<&'a [T]> {
    if len == 0 {
        Ok(&[])
    } else if p.is_null() {
        Err(invalid("null array argument"))
    } else {
        Ok(unsafe { std::slice::from_raw_parts(p, len) })
    }
}

/// # Safety
/// `p` must be null or point to `len` writable values, not aliased during `'a`.
pub unsafe fn slice_mut<'a, T>(p: *mut T, len: usize) -> Result<&'a mut [T]> {
    if len == 0 {
        Ok(&mut [])
    } else if p.is_null() {
        Err(invalid("null array argument"))
    } else {
        Ok(unsafe { std::slice::from_raw_parts_mut(p, len) })
    }
}

/// # Safety
/// `p` must be null or point to `len` readable bytes for the duration of `'a`.
pub unsafe fn text<'a>(p: *const c_char, len: usize) -> Result<&'a str> {
    std::str::from_utf8(unsafe { slice(p.cast::<u8>(), len) }?)
        .map_err(|e| invalid(format!("string is not valid UTF-8: {e}")))
}

/// # Safety
/// `out` must be null or writable.
pub unsafe fn write<T>(out: *mut T, value: T) -> Result<()> {
    if out.is_null() {
        return Err(invalid("null output pointer"));
    }
    unsafe { out.write(value) };
    Ok(())
}

/// Move `value` to the heap and hand ownership to the caller.
///
/// # Safety
/// `out` must be null or writable.
pub unsafe fn write_handle<T>(out: *mut *mut T, value: T) -> Result<()> {
    if out.is_null() {
        return Err(invalid("null output pointer"));
    }
    unsafe { out.write(Box::into_raw(Box::new(value))) };
    Ok(())
}

/// Hand ownership of a NUL-terminated copy of `value` to the caller.
///
/// # Safety
/// `out` must be null or writable.
pub unsafe fn write_string(out: *mut *mut c_char, value: String) -> Result<()> {
    if out.is_null() {
        return Err(invalid("null output pointer"));
    }
    let value = CString::new(value).map_err(|_| failed("output contains a NUL byte"))?;
    unsafe { out.write(value.into_raw()) };
    Ok(())
}

/// Null an output so that callers never see stale handles after a failure.
///
/// # Safety
/// `out` must be null or writable.
pub unsafe fn clear<T>(out: *mut *mut T) {
    if !out.is_null() {
        unsafe { out.write(ptr::null_mut()) };
    }
}
