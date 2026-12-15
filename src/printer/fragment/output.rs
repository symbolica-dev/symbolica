//! Layouts returned by custom print callbacks.
use super::*;
use std::{cell::RefCell, sync::Weak};

/// A layout returned by a custom printer.
///
/// Use this type when a callback sometimes builds a new [`PrintFragment`]
/// and sometimes reuses a saved layout. If the callback always returns the
/// same type of layout, you can return it directly.
pub enum PrintOutput {
    /// A layout created for this occurrence.
    Owned(PrintFragment),
    /// A reference to a static layout.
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

// Cache only validation, never the callback's choice or any rendered children.
// A weak reference prevents address reuse and makes Arc::make_mut detach on
// edits. It does not keep the fragment tree alive.
enum Key {
    Static(&'static PrintFragment),
    Shared(Weak<PrintFragment>),
}

impl Key {
    fn as_ptr(&self) -> *const PrintFragment {
        match self {
            Self::Static(p) => *p,
            Self::Shared(p) => p.as_ptr(),
        }
    }
}

fn cached_arity(
    fragment: &PrintFragment,
    key: impl FnOnce() -> Key,
) -> Result<Arity, &'static str> {
    thread_local! {
        static RECENT: RefCell<[Option<(Key, Arity)>; 4]> =
            const { RefCell::new([const { None }; 4]) };
    }
    RECENT
        .try_with(|recent| {
            let mut entries = recent.borrow_mut();
            for (k, arity) in entries.iter().flatten() {
                if std::ptr::eq(k.as_ptr(), fragment) {
                    return Ok(*arity);
                }
            }
            let arity = fragment.arity()?;
            entries.rotate_right(1);
            entries[0] = Some((key(), arity));
            Ok(arity)
        })
        .unwrap_or_else(|_| fragment.arity())
}

impl PrintOutput {
    pub(crate) fn resolve(&self, atom: AtomView<'_>) -> Result<&PrintFragment, &'static str> {
        let (fragment, arity) = match self {
            Self::Owned(p) => (p, p.arity()?),
            Self::Borrowed(p) => (*p, cached_arity(p, || Key::Static(p))?),
            // A freshly built Python result has no other owner to reuse it.
            Self::Shared(p) if Arc::strong_count(p) == 1 => (p.as_ref(), p.arity()?),
            Self::Shared(p) => (
                p.as_ref(),
                cached_arity(p, || Key::Shared(Arc::downgrade(p)))?,
            ),
        };
        arity.check(atom, fragment)?;
        Ok(fragment)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuse_validation_without_retaining_an_unbounded_set_of_keys() {
        let entries: Vec<_> = (0..5).map(|_| Arc::new(PrintFragment::arg(0))).collect();
        for p in &entries {
            assert!(matches!(
                cached_arity(p, || Key::Shared(Arc::downgrade(p))),
                Ok(Arity::AtLeast(1))
            ));
            assert!(matches!(
                cached_arity(p, || panic!("revalidated a cached layout")),
                Ok(Arity::AtLeast(1))
            ));
        }
        assert_eq!(Arc::weak_count(&entries[0]), 0);
        assert_eq!(Arc::weak_count(&entries[1]), 1);
        let last = Arc::downgrade(entries.last().unwrap());
        drop(entries);
        assert!(last.upgrade().is_none());
    }
}
