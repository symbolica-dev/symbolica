//! Layouts returned by custom print callbacks.
use super::*;
use std::sync::Weak;

/// A layout returned by a custom printer.
///
/// Use this type when a callback sometimes builds a new [`PrintFragment`]
/// and sometimes reuses a saved layout. If the callback always returns the
/// same type of layout, you can return it directly.
pub enum PrintOutput {
    /// A layout created for this occurrence.
    Owned(PrintFragment),
    /// A layout borrowed without cloning or reference counting.
    Borrowed(&'static PrintFragment),
    /// A layout that can be reused across calls.
    Shared(Arc<PrintFragment>),
}

impl<T: Into<PrintFragment>> From<T> for PrintOutput {
    fn from(value: T) -> Self {
        Self::Owned(value.into())
    }
}

impl From<&'static PrintFragment> for PrintOutput {
    fn from(value: &'static PrintFragment) -> Self {
        Self::Borrowed(value)
    }
}

impl From<Arc<PrintFragment>> for PrintOutput {
    fn from(value: Arc<PrintFragment>) -> Self {
        Self::Shared(value)
    }
}

// Only reuse validation within one render. A weak reference prevents address
// reuse and makes Arc::make_mut detach before changing a checked fragment.
enum Key {
    Borrowed(&'static PrintFragment),
    Shared(Weak<PrintFragment>),
}

impl Key {
    fn as_ptr(&self) -> *const PrintFragment {
        match self {
            Self::Borrowed(p) => *p,
            Self::Shared(p) => p.as_ptr(),
        }
    }
}

#[derive(Default)]
pub(crate) struct LayoutChecks([Option<(Key, Arity)>; 4]);

impl LayoutChecks {
    fn arity(
        &mut self,
        part: &PrintFragment,
        key: impl FnOnce() -> Key,
    ) -> Result<Arity, &'static str> {
        for (key, arity) in self.0.iter().flatten() {
            if std::ptr::eq(key.as_ptr(), part) {
                return Ok(*arity);
            }
        }
        let arity = part.check()?.arity();
        self.0.rotate_right(1);
        self.0[0] = Some((key(), arity));
        Ok(arity)
    }
}

impl PrintOutput {
    pub(crate) fn resolve(
        &self,
        atom: AtomView<'_>,
        checks: &mut LayoutChecks,
    ) -> Result<&PrintFragment, &'static str> {
        let (part, arity) = match self {
            Self::Borrowed(p) => (*p, checks.arity(p, || Key::Borrowed(p))?),
            Self::Shared(p) if Arc::strong_count(p) > 1 => (
                p.as_ref(),
                checks.arity(p, || Key::Shared(Arc::downgrade(p)))?,
            ),
            Self::Owned(p) => return p.validate_for(atom).map(|()| p),
            Self::Shared(p) => return p.validate_for(atom).map(|()| p.as_ref()),
        };
        arity.check(atom, part)?;
        Ok(part)
    }
}
