//! Complete export uses the native traversal without interactive page boundaries.
use super::*;

/// Limits for a complete `<math>` element. Bytes include the outer element.
/// Nodes count rendered expression visits, including those supplied by callbacks.
/// Depth starts at zero. The recursive renderer supports at most 64 levels.
#[derive(Clone, Copy, Debug)]
pub struct MathMlLimits {
    max_nodes: usize,
    max_bytes: usize,
    max_depth: usize,
    strict: bool,
    initial_state: PrintState,
}

impl Default for MathMlLimits {
    fn default() -> Self {
        Self::new()
    }
}

impl MathMlLimits {
    /// Allow up to one million visits, 16 MiB and 64 levels.
    pub const fn new() -> Self {
        Self {
            max_nodes: 1_000_000,
            max_bytes: 16 * 1024 * 1024,
            max_depth: 64,
            strict: false,
            initial_state: PrintState::new(),
        }
    }

    pub const fn max_nodes(mut self, n: usize) -> Self {
        self.max_nodes = n;
        self
    }
    pub const fn max_bytes(mut self, n: usize) -> Self {
        self.max_bytes = n;
        self
    }
    pub const fn max_depth(mut self, n: usize) -> Self {
        self.max_depth = n;
        self
    }
    /// Set the root print context when embedding this expression in a larger layout.
    /// Descendants inherit the level offset and get their own arithmetic context.
    pub const fn initial_state(mut self, state: PrintState) -> Self {
        self.initial_state = state;
        self
    }
    /// Fail on a rejected layout. Explicit delegation is always allowed.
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
    /// Page size and `max_terms` do not apply. Intentional argument selection
    /// in a template is respected. Use [`MathMlLimits::strict`] to reject fallback.
    ///
    /// ```
    /// use symbolica::{prelude::*, printer::mathml::MathMlLimits};
    /// let expr = parse!("1/x");
    /// let opts = PrintOptions::mathml();
    /// let limits = MathMlLimits::new().strict(true);
    /// let html = expr.as_view().render_mathml(&opts, &limits).unwrap();
    /// assert!(html.contains("<mfrac>"));
    /// assert_eq!(expr.as_view().render_mathml(&opts, &limits.max_bytes(10)), Err(PrintError::ByteLimit));
    /// ```
    pub fn render_mathml(
        self,
        options: &PrintOptions,
        limits: &MathMlLimits,
    ) -> Result<String, PrintError> {
        self.export_mathml(options, limits, None)
    }

    /// Export with a local structured printer. Errors preserve the callback's
    /// original error type. Returning `Ok(None)` delegates to native dispatch.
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
        self.export_mathml(options, limits, Some(Scoped::Layout(&mut callback)))
            .map_err(|err| match error {
                Some(e) => PrintError::Callback(e),
                None => err,
            })
    }

    fn export_mathml<E>(
        self,
        options: &PrintOptions,
        limits: &MathMlLimits,
        printer: Option<Scoped<'_>>,
    ) -> Result<String, PrintError<E>> {
        let opts = mathml_options(options);
        let mut renderer = Renderer::new(
            &opts,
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
            bytes: limits
                .max_bytes
                .checked_sub(MATH_OPEN.len() + MATH_CLOSE.len())
                .ok_or(PrintError::ByteLimit)?,
            nodes: limits.max_nodes,
            depth: limits.max_depth.min(64),
            strict: limits.strict,
            error: None,
        });
        let body = renderer.render(self, &mut Vec::new(), 0);
        if limits.strict
            && let Some(rejection) = renderer.rejection
        {
            return Err(PrintError::Rejected(rejection));
        }
        if let Some(error) = renderer.export.unwrap().error {
            return Err(match error {
                Limit::Nodes => PrintError::NodeLimit,
                Limit::Bytes => PrintError::ByteLimit,
                Limit::Depth => PrintError::DepthLimit,
            });
        }
        if renderer.failed || !renderer.markers.is_empty() {
            return Err(PrintError::ByteLimit);
        }
        Ok(format!("{MATH_OPEN}{body}{MATH_CLOSE}"))
    }
}
