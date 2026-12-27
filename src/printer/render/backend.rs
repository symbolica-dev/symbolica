use super::*;
use crate::{
    atom::{AliasedAtom, AtomOrView, Indeterminate, InlineNum},
    domains::atom::AtomField,
};

/// Extend a numeric printer with support for symbolic expressions.
pub trait SymbolicPrinter: Printer {
    /// The settings in effect for the current output.
    fn options(&self) -> &RenderOptions;
    /// Print an expression or subexpression.
    fn atom(&mut self, value: AtomView<'_>) -> PrintResult<Self>;
}

macro_rules! printable_atoms {
    ($($ty:ty),* $(,)?) => {
        $(
            impl<P: SymbolicPrinter> Printable<P> for $ty {
                fn print_to(&self, p: &mut P) -> PrintResult<P> {
                    p.atom(self.as_atom_view())
                }
            }
        )*
    };
}

printable_atoms!(
    Atom,
    AliasedAtom,
    AtomView<'_>,
    AtomOrView<'_>,
    InlineVar,
    InlineNum,
    Indeterminate
);

impl<P: SymbolicPrinter> Printable<P> for Symbol {
    fn print_to(&self, p: &mut P) -> PrintResult<P> {
        p.atom(InlineVar::new(*self).as_view())
    }
}

impl<P: SymbolicPrinter> PrintableRing<P> for AtomField {
    fn print_element(&self, e: &Atom, p: &mut P) -> PrintResult<P> {
        p.atom(e.as_view())
    }
}
impl<E> SymbolicPrinter for RenderSession<'_, E> {
    fn options(&self) -> &RenderOptions {
        self.options
    }
    fn atom(&mut self, atom: AtomView<'_>) -> PrintResult<Self> {
        self.expression(atom)
    }
}

impl<E> RenderSession<'_, E> {
    pub(super) fn plus(&mut self) -> fmt::Result {
        self.options.mode.write_plus(&mut self.out)
    }

    pub(super) fn fence(&mut self, open: bool) -> fmt::Result {
        self.out
            .write_str(match (self.options.mode.is_mathml(), open) {
                (true, true) => "<mrow><mo>(</mo>",
                (true, false) => "<mo>)</mo></mrow>",
                (false, true) => "(",
                (false, false) => ")",
            })
    }

    #[inline(always)]
    fn numeric(
        &mut self,
        write: impl FnOnce(&mut Output<'_>, &LegacyOptions) -> Result<Printed<()>, fmt::Error>,
    ) -> PrintResult<Self> {
        self.visit()?;
        if self.options.mode.is_mathml() {
            let mut text = String::new();
            let mut buffer = Output {
                writer: &mut text,
                remaining: self.out.remaining.min(if self.page.is_some() {
                    mathml::MAX_LEAF_BYTES
                } else {
                    usize::MAX
                }),
                exceeded: false,
            };
            let result = write(&mut buffer, &self.numeric_compat);
            if buffer.exceeded {
                if self.page.is_none() {
                    return Err(PrintError::ByteLimit);
                }
                if self.frame.position.signed {
                    self.plus()?;
                }
                self.omission("Number exceeds preview size", 0)?;
                return Ok(Printed::shown(()));
            }
            let printed = result?;
            self.frame
                .position
                .number_state()
                .write_mathml(&text, &mut self.out)?;
            Ok(printed)
        } else {
            Ok(write(&mut self.out, &self.numeric_compat)?)
        }
    }

    pub(super) fn expression(&mut self, atom: AtomView<'_>) -> PrintResult<Self> {
        self.expression_cached(atom, None)
    }

    pub(super) fn expression_cached(
        &mut self,
        atom: AtomView<'_>,
        cursors: Option<&mathml::MathMlCursorCache<'_>>,
    ) -> PrintResult<Self> {
        if !self.selection.is_empty() {
            let cache = mathml::MathMlCursorCache::new(atom);
            let Some(child) = cache.locate(self.selection) else {
                return Ok(Printed::shown(()));
            };
            self.selection = &[];
            return self.expression_cached(child, Some(&cache));
        }
        let state = self.frame.clone();
        let mut error = None;
        let has_callback = self.callback.is_some();
        if !self.options.mode.is_mathml() {
            let mut callback = |a: AtomView<'_>, ctx: PrintContext<'_>| {
                self.callback.as_mut().unwrap()(a, ctx).map_err(|e| {
                    error = Some(PrintError::Callback(e));
                    fmt::Error
                })
            };
            let mut rejected = None;
            let mut reject = |a: AtomView<'_>, reason| {
                let mut path = self.path.clone();
                atom.path_to(a, &mut path);
                rejected = Some(PrintError::Rejected(PrintRejection { path, reason }));
            };
            let mut scope = FlatScope {
                printers: self.printers.scope(has_callback.then_some(&mut callback)),
                reject: self.strict.then_some(&mut reject),
            };
            let result = atom.format_scoped(&mut self.out, self.options, state, &mut scope);
            let suppressed_unit =
                result.map_err(|_| error.or(rejected).unwrap_or(PrintError::Write))?;
            return Ok(Printed {
                part: (),
                suppressed_unit,
            });
        }
        if atom.suppress_mathml_unit(state.clone(), &mut self.out)? {
            self.visit()?;
            return Ok(Printed {
                part: (),
                suppressed_unit: true,
            });
        }
        let mut callback = |a: AtomView<'_>, ctx: PrintContext<'_>| {
            self.callback.as_mut().unwrap()(a, ctx).map_err(|e| {
                error = Some(PrintError::Callback(e));
                mathml::MathMlAborted
            })
        };
        let scoped = self.printers.scope(has_callback.then_some(&mut callback));
        let body = if let Some(mut limits) = self.limits {
            limits.max_nodes = self.nodes;
            limits.max_bytes = self.out.remaining;
            limits.max_depth = limits.max_depth.min(64).saturating_sub(self.path.len());
            limits.strict = self.strict;
            let result = atom.export_mathml_body(self.options, state.clone(), &mut limits, scoped);
            self.nodes = limits.max_nodes;
            result.map_err(|e| error.unwrap_or_else(|| self.prefixed_error(e)))?
        } else {
            let mut request = self.page.unwrap();
            let nested;
            if !self.path.is_empty() {
                nested = request
                    .expansions
                    .iter()
                    .filter_map(|x| {
                        Some(mathml::MathMlExpansion::new(
                            x.path.strip_prefix(self.path.as_slice())?.to_vec(),
                            x.count,
                        ))
                    })
                    .collect::<Vec<_>>();
                request = request
                    .start(0)
                    .limit(
                        request
                            .expansion(&self.path)
                            .unwrap_or(request.limit)
                            .max(request.limit),
                    )
                    .expansions(&nested);
                request.marker_prefix += mathml::marker_path_prefix(&self.path);
            }
            let page = atom
                .render_mathml_page_with_state(
                    self.options,
                    &request,
                    state.clone(),
                    cursors,
                    scoped,
                )
                .map_err(|_| error.unwrap_or(PrintError::Write))?;
            self.merge(page)?
        };
        atom.write_mathml_body(state, body, &mut self.out)?;
        Ok(Printed::shown(()))
    }

    fn prefixed_error(&self, mut e: PrintError<E>) -> PrintError<E> {
        if let PrintError::Rejected(r) = &mut e {
            r.path.splice(..0, self.path.iter().copied());
        }
        e
    }

    fn merge(&mut self, mut page: MathMlPage) -> Result<String, PrintError<E>> {
        if let Some(mut rejection) = page.rejection.take() {
            rejection.path.splice(..0, self.path.iter().copied());
            if self.strict {
                return Err(PrintError::Rejected(rejection));
            }
            self.result.rejection.get_or_insert(rejection);
        }
        if self.path.is_empty() {
            self.result.start = page.start;
            self.result.end = page.end;
            self.result.total = page.total;
            self.result.opaque = page.opaque;
            self.result.native_items = page.native_items;
        }
        let offset = self.result.markers.len();
        if offset != 0 {
            for i in (0..page.markers.len()).rev() {
                page.body = page
                    .body
                    .replace(&MathMlMarker::token(i), &MathMlMarker::token(offset + i));
            }
        }
        for mut marker in page.markers {
            marker.path.splice(..0, self.path.iter().copied());
            self.result.markers.push(marker);
        }
        Ok(page.body)
    }
}

impl<E> Printer for RenderSession<'_, E> {
    type Part = ();
    type Error = PrintError<E>;

    fn number_mode(&self) -> PrintMode {
        self.options.mode
    }

    fn number_layout(&self) -> NumberLayout {
        let power = self.frame.position.power_base() || self.frame.position.exponent;
        NumberLayout {
            group_sum: self.frame.position.product() || power,
            group_product: power,
            color: self.options.style.color_builtin_symbols
                && AnsiWrap::<&str>::should_colorize_with_mode(self.options.style.color_mode),
        }
    }

    #[inline(always)]
    fn write_number(
        &mut self,
        write: impl FnOnce(
            &NumberOptions,
            NumberState,
            &mut dyn fmt::Write,
        ) -> Result<Printed<()>, fmt::Error>,
    ) -> PrintResult<Self> {
        let options = &self.options.numbers;
        let state = self.frame.position.number_state();
        self.numeric(|out, _| write(options, state, out))
    }

    #[inline(always)]
    fn scalar<R: Ring>(&mut self, ring: &R, value: &R::Element) -> PrintResult<Self> {
        if self.frame.position.unit && ring.is_one(value) {
            self.visit()?;
            if self.frame.position.signed {
                self.plus()?;
            }
            return Ok(Printed {
                part: (),
                suppressed_unit: true,
            });
        }
        let s = self.frame.clone();
        let o = self.options;
        self.numeric(|w, compat| {
            Ok(Printed {
                part: (),
                suppressed_unit: compat.compat_scalar(o, ring, value, s, w)?,
            })
        })
    }
    fn number<T: SelfRing>(&mut self, value: &T) -> PrintResult<Self> {
        let s = self.frame.clone();
        let o = self.options;
        self.numeric(|w, compat| {
            Ok(Printed {
                part: (),
                suppressed_unit: compat.compat_number(o, value, s, w)?,
            })
        })
    }
}
