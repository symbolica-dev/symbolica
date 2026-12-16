//! Customize the notation for a single output.
use super::*;

/// The first requested layout that could not be applied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrintRejection {
    /// Zero-based child indices in the original expression.
    pub path: Vec<usize>,
    /// Why the printer could not use the requested layout.
    pub reason: &'static str,
}

impl fmt::Display for PrintRejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "rejected print layout at {:?}: {}",
            self.path, self.reason
        )
    }
}

impl std::error::Error for PrintRejection {}

/// Why formatting a value or exporting MathML failed.
#[derive(Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PrintError<E = std::convert::Infallible> {
    /// The custom printer returned this error.
    Callback(E),
    /// Strict printing stopped at a layout that could not be applied.
    Rejected(PrintRejection),
    /// MathML export exceeded the number of allowed nodes.
    NodeLimit,
    /// The MathML element would exceed the byte limit.
    ByteLimit,
    /// The expression is nested too deeply for the requested MathML export.
    DepthLimit,
    /// Writing to the output destination failed.
    Write,
}

impl<E: fmt::Display> fmt::Display for PrintError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Callback(err) => err.fmt(f),
            Self::Rejected(err) => err.fmt(f),
            Self::NodeLimit => f.write_str("MathML node limit exceeded"),
            Self::ByteLimit => f.write_str("MathML byte limit exceeded"),
            Self::DepthLimit => f.write_str("MathML depth limit exceeded"),
            Self::Write => f.write_str("Could not write formatted output"),
        }
    }
}

impl<E: std::error::Error> std::error::Error for PrintError<E> {}

impl<E> From<fmt::Error> for PrintError<E> {
    fn from(_: fmt::Error) -> Self {
        Self::Write
    }
}

#[derive(Default)]
pub(crate) struct PrintCache {
    checks: LayoutChecks,
    compat: LegacyOptions,
}

pub(super) struct PrintScope<'a, E> {
    cache: &'a mut PrintCache,
    callback: Option<&'a mut render::ContextCallback<'a, E>>,
}

impl PrintCache {
    pub(super) fn scope<'a, E>(
        &'a mut self,
        callback: Option<&'a mut render::ContextCallback<'a, E>>,
    ) -> PrintScope<'a, E> {
        PrintScope {
            cache: self,
            callback,
        }
    }
    pub(crate) fn flat(&mut self) -> FlatScope<'_> {
        FlatScope {
            printers: self.scope(None),
            reject: None,
        }
    }
}

pub(crate) struct FlatScope<'a> {
    pub(super) printers: PrintScope<'a, fmt::Error>,
    pub(crate) reject: Option<&'a mut dyn FnMut(AtomView<'_>, &'static str)>,
}

#[derive(Clone, Copy)]
enum PrintSource<'a> {
    Scoped,
    Callback(&'a CustomPrint),
    Template(&'a RegisteredDisplay),
}

impl<'a> PrintSource<'a> {
    #[inline]
    fn registered(data: &'a crate::state::SymbolData, opts: &RenderOptions) -> Option<Self> {
        if let Some(callback) = &data.custom_print {
            Some(Self::Callback(callback))
        } else if !opts.numbers.lossless_floats {
            data.display.get().map(|d| Self::Template(d))
        } else {
            None
        }
    }
}

// Both backends select and validate layouts in the same order. Release the
// callback borrow before descending so nested children can use it again.
pub(super) trait Dispatch<'r, E: 'r> {
    fn printers(&mut self) -> &mut PrintScope<'r, E>;
    fn reject_layout(&mut self, atom: AtomView<'_>, reason: &'static str) -> Result<(), E>;

    #[inline]
    fn dispatch<T>(
        &mut self,
        symbol: Option<Symbol>,
        atom: AtomView<'_>,
        opts: &RenderOptions,
        state: Frame,
        parent: Parent,
        transform: Option<&PrintTransform>,
        mut render: impl FnMut(&mut Self, &PrintFragment, bool) -> Result<Option<T>, E>,
    ) -> Result<Option<T>, E> {
        if let Some(symbol) = symbol {
            let registered = PrintSource::registered(symbol.get_global_data(), opts);
            let local = (self.printers().callback.is_some() && !opts.numbers.lossless_floats)
                .then_some(PrintSource::Scoped);
            let sources = match opts.printer_order {
                PrinterOrder::ScopedFirst => [local, registered],
                PrinterOrder::RegisteredFirst => [registered, local],
            };
            for source in sources.into_iter().flatten() {
                let output;
                let part = match source {
                    PrintSource::Template(display) => display.resolve(atom),
                    PrintSource::Scoped | PrintSource::Callback(_) => {
                        let ctx = PrintContext::at(opts, &state, parent);
                        let printers = self.printers();
                        let choice = if let PrintSource::Callback(c) = source {
                            c.call(atom, ctx, &printers.cache.compat)
                        } else {
                            (printers.callback.as_mut().unwrap())(atom, ctx)?
                        };
                        let Some(choice) = choice else {
                            continue;
                        };
                        output = choice;
                        output.resolve(atom, &mut printers.cache.checks)
                    }
                };
                let part = match part {
                    Ok(part) => part,
                    Err(reason) => {
                        self.reject_layout(atom, reason)?;
                        continue;
                    }
                };
                let scoped = matches!(source, PrintSource::Scoped);
                if let Some(edit) = transform {
                    match edit.apply(part.clone(), atom) {
                        Ok(edited) => {
                            if let Some(result) = render(self, &edited, scoped)? {
                                return Ok(Some(result));
                            }
                        }
                        Err(reason) => self.reject_layout(atom, reason)?,
                    }
                    return render(self, part, scoped);
                }
                if let Some(output) = render(self, part, scoped)? {
                    return Ok(Some(output));
                }
            }
        }
        if let Some(edit) = transform {
            match edit.apply(PrintFragment::Native, atom) {
                Ok(PrintFragment::Native) => (),
                Ok(edited) => return render(self, &edited, false),
                Err(reason) => self.reject_layout(atom, reason)?,
            }
        }
        Ok(None)
    }
}

impl<'r> Dispatch<'r, fmt::Error> for FlatScope<'r> {
    fn printers(&mut self) -> &mut PrintScope<'r, fmt::Error> {
        &mut self.printers
    }
    fn reject_layout(&mut self, atom: AtomView<'_>, reason: &'static str) -> fmt::Result {
        self.declined(atom, reason)
    }
}

impl Symbol {
    pub(crate) fn write_display<W: fmt::Write>(
        self,
        atom: AtomView<'_>,
        opts: &RenderOptions,
        state: Frame,
        parent: Parent,
        out: &mut W,
        scope: &mut FlatScope<'_>,
    ) -> Result<bool, fmt::Error> {
        Ok(scope
            .dispatch(
                Some(self),
                atom,
                opts,
                state.clone(),
                parent,
                None,
                |scope, part, _| {
                    part.write_to(atom, opts, state.clone(), parent, out, scope)
                        .map(Some)
                },
            )?
            .unwrap_or(false))
    }
}

impl FlatScope<'_> {
    pub(crate) fn declined(&mut self, atom: AtomView<'_>, reason: &'static str) -> fmt::Result {
        if let Some(reject) = &mut self.reject {
            reject(atom, reason);
            return Err(fmt::Error);
        }
        Ok(())
    }
}

impl AtomView<'_> {
    // Resolve the path only on failure. Children borrow their encoded bytes from
    // the parent, so this distinguishes repeated occurrences of the same symbol.
    pub(super) fn path_to(self, child: AtomView<'_>, path: &mut Vec<usize>) {
        let target = child.get_data().as_ptr();
        if self.get_data().as_ptr() != target {
            for (i, part) in self.children().enumerate() {
                if part.get_data().as_ptr_range().contains(&target) {
                    path.push(i);
                    part.path_to(child, path);
                    break;
                }
            }
        }
    }
}
