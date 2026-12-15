//! Export a complete MathML element with limits on size and nesting.
use super::*;

/// Limits for exporting a complete `<math>` element. An export that exceeds
/// a limit returns a [`PrintError`] so you can adjust the limit or request
/// a smaller preview.
#[derive(Clone, Copy, Debug)]
pub struct MathMlLimits {
    pub(in crate::printer) max_nodes: usize,
    pub(in crate::printer) max_bytes: usize,
    pub(in crate::printer) max_depth: usize,
    pub(in crate::printer) strict: bool,
    preserve_letters: bool,
    pub(in crate::printer) initial_state: PrintState,
}

impl Default for MathMlLimits {
    fn default() -> Self {
        Self::new()
    }
}

impl MathMlLimits {
    pub(in crate::printer) fn body_bytes<E>(&self) -> Result<usize, PrintError<E>> {
        self.max_bytes
            .checked_sub(MATH_OPEN.len() + MATH_CLOSE.len())
            .ok_or(PrintError::ByteLimit)
    }

    /// Allow up to one million visits, 16 MiB and 64 levels.
    pub const fn new() -> Self {
        Self {
            max_nodes: 1_000_000,
            max_bytes: 16 * 1024 * 1024,
            max_depth: 64,
            strict: false,
            preserve_letters: false,
            initial_state: PrintState::new(),
        }
    }

    /// Limit the number of values printed, including those selected by callbacks.
    pub const fn max_nodes(mut self, n: usize) -> Self {
        self.max_nodes = n;
        self
    }
    /// Limit the size in bytes, including the outer `<math>` element.
    pub const fn max_bytes(mut self, n: usize) -> Self {
        self.max_bytes = n;
        self
    }
    /// Limit nesting to at most `n` levels. The maximum supported value is 64.
    pub const fn max_depth(mut self, n: usize) -> Self {
        self.max_depth = n;
        self
    }
    /// Specify where the expression appears when embedding it in a larger formula.
    pub const fn initial_state(mut self, state: PrintState) -> Self {
        self.initial_state = state;
        self
    }
    /// Keep the original letters of styled identifiers and put the style
    /// in the MathML mathvariant attribute. This makes the text easier to
    /// search or copy. Some browsers ignore variants other than normal,
    /// so the default uses styled Unicode characters.
    pub const fn preserve_letters(mut self, enabled: bool) -> Self {
        self.preserve_letters = enabled;
        self
    }

    /// Return an error if a layout cannot be applied. A callback may still return `None`.
    pub const fn strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }
}

#[derive(Clone, Copy)]
pub(super) enum Limit {
    Nodes,
    Bytes,
    Depth,
}

pub(super) struct ExportBudget {
    pub nodes: usize,
    pub bytes: usize,
    pub depth: usize,
    pub strict: bool,
    pub preserve_letters: bool,
    pub error: Option<Limit>,
}

impl ExportBudget {
    pub(super) fn visit(&mut self, depth: usize) -> Result<(), Limit> {
        if depth >= self.depth {
            return Err(Limit::Depth);
        }
        self.nodes = self.nodes.checked_sub(1).ok_or(Limit::Nodes)?;
        Ok(())
    }
}

impl Renderer<'_, '_> {
    pub(super) fn exceed(&mut self, limit: Limit) {
        if let Some(export) = &mut self.export {
            export.error.get_or_insert(limit);
            self.failed = true;
        }
    }
}

impl AtomView<'_> {
    /// Export a complete MathML element, without viewer markers or truncation.
    #[deprecated(note = "use Render::mathml")]
    pub fn render_mathml(
        self,
        options: &PrintOptions,
        limits: &MathMlLimits,
    ) -> Result<String, PrintError> {
        Render::new(options.clone()).mathml(&self, limits)
    }

    /// Customize symbol notation for this export. Return `Ok(None)` to keep
    /// the usual notation or `Err(e)` to stop the export with [`PrintError::Callback`].
    #[deprecated(note = "use Render::with_try_print and Render::mathml")]
    pub fn render_mathml_with_printer<R: Into<PrintOutput>, E>(
        self,
        options: &PrintOptions,
        limits: &MathMlLimits,
        mut printer: impl FnMut(AtomView<'_>, &PrintOptions, &PrintState) -> Result<Option<R>, E>,
    ) -> Result<String, PrintError<E>> {
        let mut error = None;
        let mut callback = |a: AtomView<'_>, o: &PrintOptions, s: &PrintState| {
            printer(a, o, s).map(|v| v.map(Into::into)).map_err(|e| {
                error = Some(e);
                MathMlAborted
            })
        };
        let mut inner = *limits;
        inner.max_bytes = limits.body_bytes()?;
        let opts = RenderOptions::from(options.clone())
            .into_mathml()
            .into_legacy();
        self.export_mathml_body(&opts, &mut inner, Some(Scoped::Layout(&mut callback)))
            .map(|body| Renderer::surround(body, MATH_OPEN, MATH_CLOSE))
            .map_err(|err| match error {
                Some(e) => PrintError::Callback(e),
                None => err,
            })
    }

    pub(in crate::printer) fn export_mathml_body<E>(
        self,
        opts: &PrintOptions,
        limits: &mut MathMlLimits,
        printer: Option<Scoped<'_>>,
    ) -> Result<String, PrintError<E>> {
        let mut renderer = Renderer::new(
            opts,
            limits.initial_state,
            MathMlLayout::DETAILED,
            1,
            &[],
            None,
            printer,
        );
        // Interactive reservations and estimates do not apply to export.
        renderer.nodes = usize::MAX;
        renderer.bytes = usize::MAX;
        renderer.nested_limit = usize::MAX;
        renderer.depth_limit = usize::MAX;
        renderer.export = Some(ExportBudget {
            bytes: limits.max_bytes,
            nodes: limits.max_nodes,
            depth: limits.max_depth.min(64),
            strict: limits.strict,
            preserve_letters: limits.preserve_letters,
            error: None,
        });
        let body = renderer.render(self, &mut Vec::new(), 0);
        if limits.strict
            && let Some(rejection) = renderer.rejection
        {
            return Err(PrintError::Rejected(rejection));
        }
        let budget = renderer.export.unwrap();
        limits.max_nodes = budget.nodes;
        if let Some(error) = budget.error {
            return Err(match error {
                Limit::Nodes => PrintError::NodeLimit,
                Limit::Bytes => PrintError::ByteLimit,
                Limit::Depth => PrintError::DepthLimit,
            });
        }
        if renderer.failed || !renderer.markers.is_empty() {
            return Err(PrintError::ByteLimit);
        }
        Ok(body)
    }
}
