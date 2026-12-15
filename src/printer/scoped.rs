//! Per-render overrides. No callback is installed on the symbol or thread.
use super::*;

/// The first requested layout that could not be applied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrintRejection {
    /// Zero-based child indices in the original expression.
    pub path: Vec<usize>,
    /// Template validation error or fixed markup limit.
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

/// A scoped callback error, a strict layout rejection or a complete export limit.
#[derive(Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PrintError<E = std::convert::Infallible> {
    Callback(E),
    Rejected(PrintRejection),
    NodeLimit,
    ByteLimit,
    DepthLimit,
}

impl<E: fmt::Display> fmt::Display for PrintError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Callback(err) => err.fmt(f),
            Self::Rejected(err) => err.fmt(f),
            Self::NodeLimit => f.write_str("MathML node limit exceeded"),
            Self::ByteLimit => f.write_str("MathML byte limit exceeded"),
            Self::DepthLimit => f.write_str("MathML depth limit exceeded"),
        }
    }
}

impl<E: std::error::Error> std::error::Error for PrintError<E> {}

type Callback<'a> = dyn FnMut(AtomView<'_>, &PrintOptions, &PrintState) -> Result<Option<PrintOutput>, fmt::Error>
    + 'a;

#[derive(Default)]
pub(crate) struct FlatScope<'a> {
    pub(crate) printer: Option<&'a mut Callback<'a>>,
    pub(crate) reject: Option<&'a mut dyn FnMut(AtomView<'_>, &'static str)>,
}

// Select lazily. Borrow the scoped callback only for its invocation so
// structured children can dispatch through it again while rendering.
#[derive(Clone, Copy)]
pub(super) enum PrintSource {
    Scoped,
    Registered(Symbol),
}

pub(super) enum Layout {
    Callback(PrintOutput),
    Static(&'static RegisteredDisplay),
}

impl Layout {
    pub(super) fn resolve(&self, atom: AtomView<'_>) -> Result<&PrintFragment, &'static str> {
        match self {
            Self::Callback(output) => output.resolve(atom),
            Self::Static(display) => display.resolve(atom),
        }
    }
}

impl PrintSource {
    #[inline]
    pub(super) fn ordered(
        symbol: Symbol,
        opts: &PrintOptions,
        scoped: bool,
    ) -> impl Iterator<Item = Self> {
        let registered = Some(Self::Registered(symbol));
        let local = (scoped && !opts.lossless_floats).then_some(Self::Scoped);
        match opts.printer_order {
            PrinterOrder::ScopedFirst => [local, registered],
            PrinterOrder::RegisteredFirst => [registered, local],
        }
        .into_iter()
        .flatten()
    }

    pub(super) fn layout<E>(
        self,
        atom: AtomView<'_>,
        opts: &PrintOptions,
        state: &PrintState,
        scoped: impl FnOnce() -> Result<Option<PrintOutput>, E>,
    ) -> Result<Option<Layout>, E> {
        let Self::Registered(symbol) = self else {
            return scoped().map(|part| part.map(Layout::Callback));
        };
        let data = symbol.get_global_data();
        let output = if let Some(callback) = &data.custom_print {
            let part = match &callback.structured {
                Some(f) => f(atom, opts, state),
                None => (callback.flat)(atom, opts, state).map(|s| PrintFragment::raw(s).into()),
            };
            part.map(Layout::Callback)
        } else if !opts.lossless_floats {
            data.display.get().map(|d| Layout::Static(d))
        } else {
            None
        };
        Ok(output)
    }
}

impl Symbol {
    pub(crate) fn write_display<W: fmt::Write>(
        self,
        atom: AtomView<'_>,
        opts: &PrintOptions,
        state: PrintState,
        parent: Parent,
        out: &mut W,
        scope: &mut FlatScope<'_>,
    ) -> Result<bool, fmt::Error> {
        for source in PrintSource::ordered(self, opts, scope.printer.is_some()) {
            let Some(layout) = source.layout(atom, opts, &state, || {
                scope.printer.as_mut().unwrap()(atom, opts, &state)
            })?
            else {
                continue;
            };
            match layout.resolve(atom) {
                Ok(part) => return part.write_to(atom, opts, state, parent, out, scope),
                Err(reason) => scope.declined(atom, reason)?,
            }
        }
        Ok(false)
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

// Resolve the path only on failure. Children borrow their encoded bytes from
// the parent, so this distinguishes repeated occurrences of the same symbol.
fn path_to(root: AtomView<'_>, child: AtomView<'_>, path: &mut Vec<usize>) {
    let target = child.get_data().as_ptr();
    if root.get_data().as_ptr() != target {
        for (i, part) in root.children().enumerate() {
            if part.get_data().as_ptr_range().contains(&target) {
                path.push(i);
                path_to(part, child, path);
                break;
            }
        }
    }
}

impl AtomView<'_> {
    /// Override variable and function notation for one render. Returning
    /// `None` delegates to the registered printer, display or native notation.
    /// The callback also handles visible children of structured templates.
    /// MathML uses the usual bounded preview. Use [`Self::render_mathml`] for export.
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// let expr = parse!("f(x)");
    /// let x = symbol!("x");
    /// let local = expr.as_view().format_with_printer(&PrintOptions::new(), |a, _, _| {
    ///     (a.get_symbol() == Some(x)).then(|| PrintFragment::text("k"))
    /// });
    /// assert_eq!(local, "f(k)");
    /// assert_eq!(expr.to_string(), "f(x)");
    /// ```
    pub fn format_with_printer<R: Into<PrintOutput>>(
        self,
        opts: &PrintOptions,
        mut printer: impl FnMut(AtomView<'_>, &PrintOptions, &PrintState) -> Option<R>,
    ) -> String {
        self.try_format_with_printer(opts, false, |a, o, s| {
            Ok::<_, std::convert::Infallible>(printer(a, o, s))
        })
        .expect("infallible display printer")
    }

    /// Fallible scoped formatting. With `strict`, a supplied layout that
    /// would have fallen back to ordinary notation produces a rejection.
    pub fn try_format_with_printer<R: Into<PrintOutput>, E>(
        self,
        opts: &PrintOptions,
        strict: bool,
        mut printer: impl FnMut(AtomView<'_>, &PrintOptions, &PrintState) -> Result<Option<R>, E>,
    ) -> Result<String, PrintError<E>> {
        let mut error = None;
        if opts.mode.is_mathml() {
            let page = self
                .render_mathml_page_with_printer(
                    opts,
                    &mathml::MathMlPageOptions::new().limit(opts.max_terms.unwrap_or(usize::MAX)),
                    &mathml::MathMlCursorCache::new(self),
                    &mut |a, o, s| {
                        printer(a, o, s).map_err(|e| {
                            error = Some(PrintError::Callback(e));
                            mathml::MathMlAborted
                        })
                    },
                )
                .map_err(|_| error.expect("scoped callback aborted the page"))?;
            if strict {
                page.check_prints().map_err(PrintError::Rejected)?;
            }
            return Ok(page.fragment().into_owned());
        }
        let mut rejected = None;
        let mut reject = |atom: AtomView<'_>, reason| {
            let mut path = Vec::new();
            path_to(self, atom, &mut path);
            rejected = Some(PrintRejection { path, reason });
        };
        let mut callback = |a: AtomView<'_>, o: &PrintOptions, s: &PrintState| {
            printer(a, o, s).map(|r| r.map(Into::into)).map_err(|e| {
                error = Some(PrintError::Callback(e));
                fmt::Error
            })
        };
        let mut scope = FlatScope {
            printer: Some(&mut callback),
            reject: strict.then_some(&mut reject),
        };
        let mut out = String::new();
        self.format_scoped(&mut out, opts, PrintState::new(), &mut scope)
            .map_err(|_| {
                error
                    .or_else(|| rejected.map(PrintError::Rejected))
                    .expect("writing to a String")
            })?;
        Ok(out)
    }
}
