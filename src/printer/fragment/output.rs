//! Retain a callback's result until the enclosing printer finishes using it.
use super::*;
use std::{cell::RefCell, sync::Weak};

/// A layout returned by a scoped printer. Return a fragment, a static reference,
/// or an Arc directly when all branches use the same ownership model.
/// Use `PrintFragment::raw` for trusted source and `PrintFragment::text` for literals.
pub enum PrintOutput {
    Owned(PrintFragment),
    Borrowed(&'static PrintFragment),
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

fn cached_arity(fragment: &PrintFragment, key: impl FnOnce() -> Key) -> Option<Arity> {
    thread_local! {
        static RECENT: RefCell<[Option<(Key, Arity)>; 4]> =
            const { RefCell::new([const { None }; 4]) };
    }
    RECENT
        .try_with(|recent| {
            let mut entries = recent.borrow_mut();
            for (k, arity) in entries.iter().flatten() {
                if std::ptr::eq(k.as_ptr(), fragment) {
                    return Some(*arity);
                }
            }
            let arity = fragment.arity().ok()?;
            entries.rotate_right(1);
            entries[0] = Some((key(), arity));
            Some(arity)
        })
        .unwrap_or_else(|_| fragment.arity().ok())
}

impl PrintOutput {
    pub(crate) fn applicable(&self, atom: AtomView<'_>) -> Option<&PrintFragment> {
        let (fragment, arity) = match self {
            Self::Owned(p) => (p, p.arity().ok()?),
            Self::Borrowed(p) => (*p, cached_arity(p, || Key::Static(p))?),
            // A freshly built Python result has no other owner to reuse it.
            Self::Shared(p) if Arc::strong_count(p) == 1 => (p.as_ref(), p.arity().ok()?),
            Self::Shared(p) => (
                p.as_ref(),
                cached_arity(p, || Key::Shared(Arc::downgrade(p)))?,
            ),
        };
        arity.accepts(atom, fragment).then_some(fragment)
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
                Some(Arity::AtLeast(1))
            ));
            assert!(matches!(
                cached_arity(p, || panic!("revalidated a cached layout")),
                Some(Arity::AtLeast(1))
            ));
        }
        assert_eq!(Arc::weak_count(&entries[0]), 0);
        assert_eq!(Arc::weak_count(&entries[1]), 1);
        let last = Arc::downgrade(entries.last().unwrap());
        drop(entries);
        assert!(last.upgrade().is_none());
    }
}
