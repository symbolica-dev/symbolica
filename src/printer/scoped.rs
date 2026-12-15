//! Customize the notation for a single output.
use super::legacy::{PrintOptions, PrintState};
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

type Callback<'a> = dyn FnMut(AtomView<'_>, &PrintOptions, &PrintState) -> Result<Option<PrintOutput>, fmt::Error>
    + 'a;

#[derive(Default)]
pub(crate) struct FlatScope<'a> {
    pub(super) checks: LayoutChecks,
    pub(super) context: Option<PrintContext<'a>>,
    pub(super) contextual: Option<&'a mut render::ContextCallback<'a, fmt::Error>>,
    pub(crate) printer: Option<&'a mut Callback<'a>>,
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
    fn registered(data: &'a crate::state::SymbolData, opts: &PrintOptions) -> Option<Self> {
        if let Some(callback) = &data.custom_print {
            Some(Self::Callback(callback))
        } else if !opts.lossless_floats {
            data.display.get().map(|d| Self::Template(d))
        } else {
            None
        }
    }
}

// Both backends select and validate layouts in the same order. Release the
// callback borrow before descending so nested children can use it again.
pub(super) trait Dispatch {
    type Error;
    fn context(&self) -> Option<PrintContext<'_>>;
    fn checks(&mut self) -> &mut LayoutChecks;
    fn has_scoped(&self) -> bool;
    fn scoped(
        &mut self,
        atom: AtomView<'_>,
        opts: &PrintOptions,
        state: &PrintState,
        parent: Parent,
    ) -> Result<Option<PrintOutput>, Self::Error>;
    fn reject_layout(
        &mut self,
        atom: AtomView<'_>,
        reason: &'static str,
    ) -> Result<(), Self::Error>;

    #[inline]
    fn dispatch<T>(
        &mut self,
        symbol: Option<Symbol>,
        atom: AtomView<'_>,
        opts: &PrintOptions,
        state: PrintState,
        parent: Parent,
        transform: Option<&PrintTransform>,
        mut render: impl FnMut(&mut Self, &PrintFragment, bool) -> Result<Option<T>, Self::Error>,
    ) -> Result<Option<T>, Self::Error> {
        if let Some(symbol) = symbol {
            let registered = PrintSource::registered(symbol.get_global_data(), opts);
            let local = (self.has_scoped() && !opts.lossless_floats).then_some(PrintSource::Scoped);
            let sources = match opts.printer_order {
                PrinterOrder::ScopedFirst => [local, registered],
                PrinterOrder::RegisteredFirst => [registered, local],
            };
            for source in sources.into_iter().flatten() {
                let output;
                let part = match source {
                    PrintSource::Template(display) => display.resolve(atom),
                    PrintSource::Scoped => {
                        let Some(choice) = self.scoped(atom, opts, &state, parent)? else {
                            continue;
                        };
                        output = choice;
                        output.resolve(atom, self.checks())
                    }
                    PrintSource::Callback(c) => {
                        let choice = if let (Some(f), Some(ctx)) = (&c.contextual, self.context()) {
                            f(atom, ctx.at(state, parent))
                        } else {
                            match &c.structured {
                                Some(f) => f(atom, opts, &state),
                                None => (c.flat)(atom, opts, &state)
                                    .map(|s| PrintFragment::raw(s).into()),
                            }
                        };
                        let Some(choice) = choice else {
                            continue;
                        };
                        output = choice;
                        output.resolve(atom, self.checks())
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

impl Dispatch for FlatScope<'_> {
    type Error = fmt::Error;
    fn context(&self) -> Option<PrintContext<'_>> {
        self.context
    }
    fn checks(&mut self) -> &mut LayoutChecks {
        &mut self.checks
    }
    fn has_scoped(&self) -> bool {
        self.printer.is_some() || self.contextual.is_some()
    }
    fn scoped(
        &mut self,
        atom: AtomView<'_>,
        opts: &PrintOptions,
        state: &PrintState,
        parent: Parent,
    ) -> Result<Option<PrintOutput>, fmt::Error> {
        if let (Some(f), Some(ctx)) = (&mut self.contextual, self.context) {
            return f(atom, ctx.at(*state, parent));
        }
        self.printer.as_mut().unwrap()(atom, opts, state)
    }
    fn reject_layout(&mut self, atom: AtomView<'_>, reason: &'static str) -> fmt::Result {
        self.declined(atom, reason)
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
        Ok(scope
            .dispatch(
                Some(self),
                atom,
                opts,
                state,
                parent,
                None,
                |scope, part, _| {
                    part.write_to(atom, opts, state, parent, out, scope)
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

    /// Override variable and function notation for this call, including
    /// arguments shown by a display template. Return `None` to keep the
    /// symbol's usual notation. For a complete MathML export, use
    /// [`Self::render_mathml`].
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
            self.path_to(atom, &mut path);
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
            ..Default::default()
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
