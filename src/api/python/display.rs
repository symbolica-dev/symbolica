//! Lazy notebook paging shared by Expression and FormattedOutput.
use super::*;
use crate::printer::Frame;
use crate::printer::mathml::{
    self, MathMlCursorCache, MathMlExpansion, MathMlLayout, MathMlPage, MathMlPageOptions,
};

pub(super) mod algebraic;
mod html;
pub(super) mod matrix;
mod provider;
pub use provider::{MathMLMarker, MathMLPage};
#[cfg(feature = "python_export")]
pub use provider::{MathMLPageRequest, MathMLPageSource, MathMLViewer};
#[cfg(not(feature = "python_export"))]
pub(super) use provider::{MathMLPageRequest, MathMLPageSource, MathMLViewer};
mod paging;

pub(super) trait PythonDisplay: crate::printer::RenderExt {
    fn display_text(&self, options: &RenderOptions) -> String {
        self.render().with(options).to_string()
    }

    fn display_page(&self, options: &RenderOptions, page: &MathMlPageOptions<'_>) -> MathMlPage {
        Render::borrowed(options)
            .mathml_page(self, page)
            .expect("a non-strict preview has no fallible callback")
    }
}

impl<T: crate::printer::RenderExt> PythonDisplay for T {}

impl MathMLPageRequest<'_> {
    // The request and returned markers use absolute paths. The renderer sees
    // only the path below the provider's selected value (e.g. a matrix cell).
    fn terms(
        &self,
        value: &impl PythonDisplay,
        options: &RenderOptions,
        path: &[usize],
        kind: String,
    ) -> PyResult<MathMLPage> {
        let layout = if self.layout == 0 {
            MathMlLayout::DETAILED
        } else {
            let nested = (self.size >> self.layout).max(1);
            MathMlLayout::all()
                .find(|l| l.nested_limit() <= nested)
                .unwrap_or(MathMlLayout::COMPACT)
        };
        let expansions = native_expansions(self.expansions);
        let page = Render::borrowed(options)
            .mathml_page_at(
                value,
                path,
                &MathMlPageOptions::new()
                    .start(self.start)
                    .limit(self.size)
                    .layout(layout)
                    .expansions(&expansions),
            )
            .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?
            .ok_or_else(|| exceptions::PyValueError::new_err("Unknown algebraic subexpression"))?;
        let mut result = MathMLPage::new(page.html(), page.start, page.end, page.total);
        result.kind = kind;
        result.unit = "terms".into();
        result.markers = page
            .markers
            .into_iter()
            .map(|marker| {
                let mut path = self.path.to_vec();
                path.extend(marker.path);
                MathMLMarker::new(path, marker.label, marker.start)
            })
            .collect();
        Ok(result)
    }
}

/// Convert the stable provider expansions to the native representation.
pub(super) fn native_expansions(expansions: &[(Vec<usize>, usize)]) -> Vec<MathMlExpansion> {
    expansions
        .iter()
        .map(|(path, count)| MathMlExpansion::new(path.clone(), *count))
        .collect()
}

/// The CSS custom property that sets the MathML font size. Unset, the MathML
/// root falls back to [`DEFAULT_FONT_SIZE`], so notebook CSS may also set it.
const FONT_SIZE_PROPERTY: &str = "--symbolica-math-font-size";
const DEFAULT_FONT_SIZE: f64 = 21.;
/// The session-wide MathML font size in CSS pixels, set from Python.
static FONT_SIZE: std::sync::Mutex<Option<f64>> = std::sync::Mutex::new(None);

/// Validate a MathML font size in CSS pixels.
pub(super) fn font_size(size: Option<f64>) -> PyResult<Option<f64>> {
    match size {
        Some(size) if !(1. ..=1000.).contains(&size) => Err(exceptions::PyValueError::new_err(
            "font_size must be between 1 and 1000 pixels",
        )),
        size => Ok(size),
    }
}

/// The font size for one output: its own, else the session-wide one. `None`
/// keeps the default, or a size set by the notebook through CSS.
pub(super) fn resolved_font_size(size: Option<f64>) -> Option<f64> {
    size.or_else(|| *FONT_SIZE.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The inline declaration of the resolved font size, if any.
fn font_size_declaration(size: Option<f64>) -> String {
    resolved_font_size(size)
        .map(|size| format!("{FONT_SIZE_PROPERTY}:{size}px;"))
        .unwrap_or_default()
}

/// Apply the resolved font size to MathML without its own HTML container.
pub(super) fn sized_html(html: String, size: Option<f64>) -> String {
    let declaration = font_size_declaration(size);
    if declaration.is_empty() {
        html
    } else {
        format!("<span style=\"display:contents;{declaration}\">{html}</span>")
    }
}

/// Set the font size of all MathML output, in CSS pixels.
///
/// Applies to outputs displayed afterwards, unless they set their own
/// `font_size`. `None` restores the default of 21 pixels, which notebooks may
/// also override with the CSS custom property `--symbolica-math-font-size`.
#[cfg_attr(
    feature = "python_stubgen",
    gen_stub_pyfunction(module = "symbolica.core")
)]
#[pyfunction]
#[pyo3(signature = (size))]
pub(super) fn set_mathml_font_size(size: Option<f64>) -> PyResult<()> {
    *FONT_SIZE.lock().unwrap_or_else(|e| e.into_inner()) = font_size(size)?;
    Ok(())
}

/// Get the font size of MathML output in CSS pixels, or `None` for the default.
#[cfg_attr(
    feature = "python_stubgen",
    gen_stub_pyfunction(module = "symbolica.core")
)]
#[pyfunction]
pub(super) fn get_mathml_font_size() -> Option<f64> {
    *FONT_SIZE.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn default_options() -> RenderOptions {
    RenderOptions::new()
        .mode(PrintMode::MathML)
        .num_exp_as_superscript(true)
        .max_terms(Some(100))
}

/// Escape the surrounding prose, inserting only MathML generated by us.
pub(super) fn with_math(format: impl FnOnce(&dyn Fn(&Atom) -> String) -> String) -> String {
    let fragments = std::cell::RefCell::new(Vec::new());
    let text = format(&|atom| {
        let mut fragments = fragments.borrow_mut();
        let marker = format!("\u{e000}{}\u{e001}", fragments.len());
        fragments.push(preview(
            &atom
                .as_view()
                .display_page(&default_options(), &MathMlPageOptions::new()),
            None,
        ));
        marker
    });
    let fragments = fragments.into_inner();
    let mut html = String::new();
    let mut rest = text.as_str();
    while let Some((before, after)) = rest.split_once('\u{e000}') {
        html.push_str(&crate::printer::AnsiHtmlFormatter::escape_html(before));
        if let Some((index, tail)) = after.split_once('\u{e001}')
            && let Ok(index) = index.parse::<usize>()
            && let Some(fragment) = fragments.get(index)
        {
            html.push_str(fragment);
            rest = tail;
        } else {
            html.push('\u{e000}');
            rest = after;
        }
    }
    html.push_str(&crate::printer::AnsiHtmlFormatter::escape_html(rest));
    html
}

// The Python expression is frozen. Retain its original owner and borrow the
// storage for the cache's lifetime, without cloning the Atom or its byte buffer.
self_cell!(
    struct CachedExpression {
        owner: Py<PythonExpression>,
        #[covariant]
        dependent: MathMlCursorCache,
    }
);

type ExpressionRenderer =
    dyn FnMut(Python<'_>, AtomView<'_>, PrintContext<'_>) -> PyResult<Option<PrintOutput>> + Send;

struct PageSource {
    cursors: CachedExpression,
    options: RenderOptions,
    renderer: Option<Box<ExpressionRenderer>>,
    strict: bool,
}

impl PageSource {
    fn page(
        &mut self,
        py: Python<'_>,
        request: MathMLPageRequest<'_>,
        frame: &Frame,
    ) -> PyResult<(MathMLPage, Vec<Frame>)> {
        let MathMLPageRequest {
            path,
            start,
            size,
            layout,
            expansions,
        } = request;
        if !(1..=500).contains(&size) {
            return Err(exceptions::PyValueError::new_err(
                "page_size must be between 1 and 500",
            ));
        }
        let layout = MathMlLayout::new(layout)
            .ok_or_else(|| exceptions::PyValueError::new_err("Unknown layout"))?;
        let cursors = self.cursors.borrow_dependent();
        let atom = cursors
            .locate(path)
            .ok_or_else(|| exceptions::PyValueError::new_err("Unknown subexpression"))?;
        if expansions
            .iter()
            .any(|(path, count)| path.len() > 64 || !(1..=500).contains(count))
        {
            return Err(exceptions::PyValueError::new_err(
                "Invalid expansion budget",
            ));
        }
        let expansions = native_expansions(expansions);
        let request = MathMlPageOptions::new()
            .start(start)
            .limit(size)
            .layout(layout)
            .expansions(&expansions);
        let mut render = Render::borrowed(&self.options).strict(self.strict);
        render.initial = frame.clone();
        let page = if let Some(printer) = &mut self.renderer {
            render
                .with_try_print(|a, ctx| printer(py, a, ctx))
                .mathml_page_cached(atom, &request, cursors)
                .map_err(PythonExpression::print_error)?
        } else {
            render
                .mathml_page_cached(atom, &request, cursors)
                .map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?
        };
        let (kind, unit) = match atom {
            AtomView::Fun(_) if page.opaque => ("Function", "expressions"),
            AtomView::Add(_) => ("Sum", "terms"),
            AtomView::Mul(_) => ("Product", "factors"),
            AtomView::Fun(_) => ("Function", "arguments"),
            AtomView::Pow(_) => ("Power", "expressions"),
            _ => ("Value", "expressions"),
        };
        // A root omission at offset zero would open this very same page.
        // Keep the static ellipsis and remove the link together with its target.
        let root_hole = matches!(page.markers.as_slice(), [m] if m.path.is_empty() && m.start == 0);
        let html = if root_hole {
            page.static_html()
        } else {
            page.html()
        };
        let mut result = MathMLPage::new(html, page.start, page.end, page.total);
        result.kind = kind.into();
        result.unit = unit.into();
        if root_hole {
            return Ok((result, Vec::new()));
        }
        let (markers, frames) = page
            .markers
            .into_iter()
            .map(|hole| {
                let mut target = path.to_vec();
                target.extend(hole.path);
                (
                    MathMLMarker::new(target, hole.label, hole.start),
                    hole.frame,
                )
            })
            .unzip();
        result.markers = markers;
        Ok((result, frames))
    }
}

#[cfg_attr(not(any(feature = "python_export", test)), allow(dead_code))]
impl MathMLViewer {
    /// Retain an immutable Python expression and its bounded cursor cache.
    ///
    /// The optional renderer belongs only to this viewer and runs attached to
    /// Python for variables and functions, before soft layout abbreviation.
    /// `Ok(None)` delegates to symbol callbacks and native MathML; an error fails
    /// the page request and is not cached. Hard depth, name and output limits
    /// still apply. The renderer must bound its own work and return trusted
    /// MathML fragments without a `math` root. A fragment is one grouped atom,
    /// including when used as a power base or exponent.
    ///
    /// `data-symbolica-marker` and `data-symbolica-path` are reserved for the
    /// viewer. Do not emit them: the renderer supplies paths and omissions.
    /// The expression and callback captures live until `close()` or collection.
    /// Reentering the same source, including while Python is detached, fails
    /// with a busy-source error instead of blocking; other viewers are independent.
    pub fn expression(
        expression: Py<PythonExpression>,
        options: impl Into<RenderOptions>,
        renderer: Option<
            Box<
                dyn FnMut(
                        Python<'_>,
                        AtomView<'_>,
                        &PrintOptions,
                        &PrintState,
                    ) -> PyResult<Option<String>>
                    + Send
                    + 'static,
            >,
        >,
    ) -> Self {
        let options = options.into();
        match renderer {
            Some(mut render) => {
                let options = options.into_mathml();
                let compat = options.legacy();
                Self::expression_with_render(expression, options, move |py, a, ctx| {
                    Ok(render(py, a, &compat, &ctx.legacy_state())?.map(PrintFragment::raw))
                })
            }
            None => Self::from_expression(expression, options, None, false),
        }
    }

    /// Browse an expression with a contextual printer. Returning `None` tries
    /// the symbol's registered printer and then native notation.
    ///
    /// # Examples
    /// ```no_run
    /// use symbolica::{prelude::*, api::python::{MathMLViewer, PythonExpression}};
    /// use pyo3::Py;
    /// fn viewer(expr: Py<PythonExpression>) -> MathMLViewer {
    ///     MathMLViewer::expression_with_render(expr, RenderOptions::mathml(), |_, _, ctx| {
    ///         Ok(ctx.is_script().then(|| PrintFragment::text("i")))
    ///     })
    /// }
    /// ```
    pub fn expression_with_render<R: Into<PrintOutput>>(
        expression: Py<PythonExpression>,
        options: RenderOptions,
        mut printer: impl FnMut(Python<'_>, AtomView<'_>, PrintContext<'_>) -> PyResult<Option<R>>
        + Send
        + 'static,
    ) -> Self {
        Self::from_expression(
            expression,
            options,
            Some(Box::new(move |py, a, ctx| {
                Ok(printer(py, a, ctx)?.map(Into::into))
            })),
            false,
        )
    }

    fn from_expression(
        expression: Py<PythonExpression>,
        options: RenderOptions,
        renderer: Option<Box<ExpressionRenderer>>,
        strict: bool,
    ) -> Self {
        Self::with_context(PageSource {
            cursors: CachedExpression::new(expression, |owner| {
                MathMlCursorCache::new(owner.get().expr.as_view())
            }),
            options,
            renderer,
            strict,
        })
        .layout_count(MathMlLayout::COUNT)
        .supports_expansion(true)
    }
}

/// `size = None` lets a compact product extend the initial preview, as in
/// automatic notebook display. An explicit size is the maximum page size.
pub(super) fn viewer(
    py: Python<'_>,
    expression: Py<PythonExpression>,
    options: impl Into<RenderOptions>,
    size: Option<usize>,
    font_size: Option<f64>,
    print: Option<Py<PyAny>>,
    strict: bool,
) -> PyResult<Py<PyAny>> {
    let renderer = print.map(|function| -> Box<ExpressionRenderer> {
        let printer = PythonPrinter::new(py, &function);
        Box::new(move |py, a, ctx| printer.call(py, a, ctx))
    });
    let viewer = MathMLViewer::from_expression(expression, options.into(), renderer, strict);
    match size {
        Some(size) => viewer.page_size(size),
        None => viewer.automatic_product_preview(),
    }
    .font_size(font_size)
    .into_python(py)
}

/// Validate an optional page size, where `None` selects the default preview.
pub(super) fn page_size(size: Option<usize>) -> PyResult<Option<usize>> {
    match size {
        Some(size) if !(1..=500).contains(&size) => Err(exceptions::PyValueError::new_err(
            "page_size must be between 1 and 500",
        )),
        size => Ok(size),
    }
}

/// The print options shared by the `format` and `formatted` methods.
#[allow(clippy::too_many_arguments)]
pub(super) fn print_options(
    mode: PythonPrintMode,
    max_line_length: Option<usize>,
    indentation: usize,
    fill_indented_lines: bool,
    terms_on_new_line: bool,
    color_top_level_sum: bool,
    color_builtin_symbols: bool,
    bracket_level_colors: Option<[u8; 16]>,
    print_ring: bool,
    symmetric_representation_for_finite_field: bool,
    explicit_rational_polynomial: bool,
    number_thousands_separator: Option<char>,
    multiplication_operator: Option<char>,
    double_star_for_exponentiation: bool,
    function_brackets: (char, char),
    num_exp_as_superscript: bool,
    precision: Option<usize>,
    show_namespaces: bool,
    hide_namespace: Option<&str>,
    include_attributes: bool,
    max_terms: Option<usize>,
    custom_print_mode: Option<HashMap<String, PythonPrintUserData>>,
) -> RenderOptions {
    use crate::printer::IntegerFormat;
    let mode: PrintMode = mode.into();
    let mut options = RenderOptions::new()
        .mode(mode)
        .max_line_length(max_line_length)
        .indentation(indentation)
        .fill_indented_lines(fill_indented_lines)
        .terms_on_new_line(terms_on_new_line)
        .color_mode(ColorMode::Never)
        .color_top_level_sum(color_top_level_sum)
        .color_builtin_symbols(color_builtin_symbols)
        .bracket_level_colors(bracket_level_colors)
        .print_ring(print_ring)
        .symmetric_finite_field(symmetric_representation_for_finite_field)
        .explicit_rational_polynomial(explicit_rational_polynomial)
        .thousands_separator(number_thousands_separator)
        .multiplication_operator(multiplication_operator.or((!mode.is_mathml()).then_some('·')))
        .double_star_for_exponentiation(double_star_for_exponentiation)
        .function_brackets(function_brackets)
        .num_exp_as_superscript(num_exp_as_superscript)
        .num_sub_as_subscript(num_exp_as_superscript)
        .precision(precision)
        .hide_all_namespaces(!show_namespaces)
        .include_attributes(include_attributes)
        .max_terms(max_terms);
    if explicit_rational_polynomial {
        options.numbers.integer_format = IntegerFormat::HexLarge;
    }
    if show_namespaces {
        options.namespaces.hide_namespace = hide_namespace.map(|s| s.to_owned().into());
    }
    if let Some(settings) = custom_print_mode {
        options = options.custom_print_mode(settings.into_iter().map(|(k, v)| (k, v.0)));
    }
    options
}

impl PythonPrintMode {
    pub(super) fn for_display(self, mathml: bool) -> Self {
        if mathml && self == Self::Symbolica {
            Self::MathML
        } else {
            self
        }
    }
}

fn text_fallback(options: &RenderOptions) -> RenderOptions {
    options
        .clone()
        .mode(PrintMode::Symbolica)
        .multiplication_operator(options.style.multiplication_operator.unwrap_or('·'))
        .color_mode(ColorMode::Never)
}

/// The highlighted text output of `formatted`, for print modes other than
/// MathML. `format` renders the value with the options it is given.
pub(super) fn text_output(
    options: &RenderOptions,
    format: impl Fn(&RenderOptions) -> String,
) -> PythonFormattedOutput {
    let text = format(&options.clone().color_mode(ColorMode::Never));
    let colored = format(&options.clone().color_mode(ColorMode::Always));
    let mut latex_options = RenderOptions::latex()
        .max_line_length(options.layout.max_line_length)
        .precision(options.numbers.precision)
        .namespaces(options.namespaces.clone().color_namespace(false))
        .max_terms(options.layout.max_terms);
    latex_options
        .custom_print_mode
        .clone_from(&options.custom_print_mode);
    let latex = format(&latex_options);
    PythonFormattedOutput::new(
        text,
        Some(crate::printer::AnsiHtmlFormatter::new(&colored).to_string()),
        Some(format!("$${latex}$$")),
    )
}

pub(super) fn is_mathml_viewer(value: &Bound<'_, PyAny>) -> bool {
    value.is_instance_of::<paging::PythonMathMLViewer>()
}

pub(super) fn scrollable_html(html: &str, font_size: Option<f64>) -> String {
    boxed_mathml(html, true, font_size)
}

/// The font size of the HTML container, which also sizes its padding.
fn container_font_size(size: Option<f64>) -> String {
    format!(
        "{}font-size:var({FONT_SIZE_PROPERTY},{DEFAULT_FONT_SIZE}px)",
        font_size_declaration(size)
    )
}

fn boxed_mathml(html: &str, scroll: bool, font_size: Option<f64>) -> String {
    let overflow = if scroll { "overflow-x:auto;" } else { "" };
    let font_size = container_font_size(font_size);
    if let Some(html) = html::wrapping_mathml(html) {
        return format!(
            "<span style=\"display:block;width:100%;max-width:100%;min-width:0;{overflow}\"><span style=\"display:block;padding:.6em .1em;{font_size}\">{html}</span></span>"
        );
    }
    // Keep the MathML root unconstrained. The inner HTML box includes room for
    // glyph ink outside its line box; only the outer box handles scrolling.
    format!(
        "<span style=\"display:inline-block;max-width:100%;min-width:0;{overflow}vertical-align:middle\"><span style=\"display:block;width:max-content;padding:.3em .1em;{font_size}\">{html}</span></span>"
    )
}

/// Native MathML for algebraic containers, independent of notebook packages.
pub(super) fn algebraic_fragment_html(fragment: &str, font_size: Option<f64>) -> String {
    let html = mathml::document(fragment);
    let html = html::wrapping_mathml(&html).unwrap_or(html);
    let font_size = container_font_size(font_size);
    // Flex MathML can have ink below its line box. Include that ink inside the
    // HTML scrollport, and give wrapping rows the container's available width.
    format!(
        "<span style=\"display:block;width:100%;max-width:100%;min-width:0;overflow-x:auto\"><span style=\"display:block;padding:.6em .1em;{font_size}\">{html}</span></span>"
    )
}

pub(super) fn algebraic_html(value: &impl PythonDisplay) -> String {
    let page = value.display_page(&default_options(), &MathMlPageOptions::new());
    algebraic_fragment_html(&page.fragment(), None)
}

pub(super) fn preview(page: &MathMlPage, font_size: Option<f64>) -> String {
    preview_with_scroll(page, true, font_size)
}

/// A cell embedded in a larger result must not become its own scrollport.
/// The containing result owns horizontal overflow, including math glyph ink.
pub(super) fn embedded_preview(atom: AtomView<'_>) -> String {
    let page = atom.display_page(&default_options(), &MathMlPageOptions::new());
    preview_with_scroll(&page, false, None)
}

fn preview_with_scroll(page: &MathMlPage, scroll: bool, font_size: Option<f64>) -> String {
    let html = boxed_mathml(&page.html(), scroll, font_size);
    if page.is_partial() {
        format!(
            "<div>{}<p>Expression preview · items {}–{} of {}. Omitted subexpressions are marked ⋯. Use .formatted(page_size=25) in marimo or in Jupyter with symbolica[notebook] to navigate.</p></div>",
            html,
            page.start + 1,
            page.end,
            page.total
        )
    } else {
        html
    }
}

pub(super) fn formatted(
    py: Python<'_>,
    expression: Py<PythonExpression>,
    options: RenderOptions,
    size: Option<usize>,
    font_size: Option<f64>,
    print: Option<Py<PyAny>>,
    strict: bool,
) -> PyResult<PythonFormattedOutput> {
    let size = page_size(size)?;
    let font_size = self::font_size(font_size)?;
    let notebook_expression = expression.clone_ref(py);
    let notebook_options = options.clone();
    let notebook_print = print.as_ref().map(|f| f.clone_ref(py));
    Ok(PythonFormattedOutput::lazy(move |py, backend| {
        if backend == FormattedOutputBackend::Latex {
            return Ok(None);
        }
        let expression = expression.get();
        let request = MathMlPageOptions::new().limit(size.unwrap_or(mathml::DEFAULT_PAGE_SIZE));
        let atom = expression.expr.as_view();
        let page = if let Some(function) = &print {
            let printer = PythonPrinter::new(py, function);
            Render::borrowed(&options)
                .with_try_print(|a, ctx| printer.call(py, a, ctx))
                .mathml_page(&atom, &request)
                .map_err(PythonExpression::print_error)?
        } else {
            Render::borrowed(&options).mathml_page(&atom, &request).map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?
        };
        if strict {
            page.check_prints().map_err(|e| exceptions::PyValueError::new_err(e.to_string()))?;
        }
        Ok(Some(match backend {
            FormattedOutputBackend::Html => preview(&page, font_size),
            FormattedOutputBackend::Text if page.is_partial() => format!(
                "Symbolica expression preview (items 1–{} of {}; use .formatted(page_size=25) to navigate)",
                page.end, page.total
            ),
            FormattedOutputBackend::Text => expression.render_text(py,
                &text_fallback(&options),
                print.as_ref(), strict,
            )?,
            FormattedOutputBackend::Latex => unreachable!(),
        }))
    })
    // Static output never constructs the live provider. Small expressions also
    // use the shared viewer when displayed in a notebook, for keyboard zoom.
    .with_notebook(move |py| {
        viewer(
            py,
            notebook_expression.clone_ref(py),
            notebook_options.clone(),
            size,
            font_size,
            notebook_print.as_ref().map(|f| f.clone_ref(py)), strict,
        )
    }))
}

/// The automatic display of an expression, as `formatted()` with defaults.
pub(super) fn formatted_preview(
    py: Python<'_>,
    expression: Py<PythonExpression>,
    options: RenderOptions,
) -> PyResult<PythonFormattedOutput> {
    formatted(py, expression, options, None, None, None, false)
}

fn paging_module(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let modules = py.import("sys")?.getattr("modules")?;
    let name = "_symbolica_paging";
    let module = if let Ok(module) = modules.get_item(name) {
        module.cast_into::<PyModule>()?
    } else {
        let module = PyModule::new(py, name)?;
        module.add_class::<MathMLMarker>()?;
        module.add_class::<MathMLPage>()?;
        module.add_class::<paging::PythonMathMLViewer>()?;
        // Runtime structural protocol; the full provider signature lives in the stub.
        let typing = py.import("typing")?;
        let base = typing
            .getattr("Protocol")
            .or_else(|_| py.import("builtins")?.getattr("object"))?;
        let attributes = PyDict::new(py);
        attributes.set_item("__module__", name)?;
        attributes.set_item(
            "__doc__",
            "A provider implementing page(path, start, size, layout, expansions).",
        )?;
        let annotations = PyDict::new(py);
        annotations.set_item("page", typing.getattr("Callable")?)?;
        attributes.set_item("__annotations__", annotations)?;
        let protocol = py.import("builtins")?.getattr("type")?.call1((
            "MathMLPageSource",
            (base,),
            attributes,
        ))?;
        module.add("MathMLPageSource", protocol)?;
        modules.set_item(name, &module)?;
        module
    };
    Ok(module)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let module = paging_module(m.py())?;
    for name in [
        "MathMLViewer",
        "MathMLPage",
        "MathMLMarker",
        "MathMLPageSource",
    ] {
        let class = module.getattr(name)?;
        class.setattr("__module__", m.name()?)?;
        m.add(name, class)?;
    }
    m.add_function(wrap_pyfunction!(set_mathml_font_size, m)?)?;
    m.add_function(wrap_pyfunction!(get_mathml_font_size, m)?)?;
    Ok(())
}

/// Construct the shared notebook viewer for a community module's page source.
///
/// The source is a Python/PyO3 object implementing the MathMLPageSource protocol.
/// It retains the native expression and renders only bounded requested pages.
/// Use one layout and disable expansion for a minimal adapter. No notebook
/// dependencies are imported until the returned viewer is displayed.
#[cfg(feature = "python_export")]
pub fn mathml_viewer(
    py: Python<'_>,
    source: Py<PyAny>,
    page_size: usize,
    layout_count: usize,
    supports_expansion: bool,
) -> PyResult<Py<PyAny>> {
    mathml_viewer_with_preview(
        py,
        source,
        page_size,
        layout_count,
        supports_expansion,
        false,
        None,
    )
}

fn mathml_viewer_with_preview(
    py: Python<'_>,
    source: Py<PyAny>,
    page_size: usize,
    layout_count: usize,
    supports_expansion: bool,
    automatic_product_preview: bool,
    font_size: Option<f64>,
) -> PyResult<Py<PyAny>> {
    let kwargs = PyDict::new(py);
    kwargs.set_item("layout_count", layout_count)?;
    kwargs.set_item("supports_expansion", supports_expansion)?;
    kwargs.set_item("font_size", font_size)?;
    kwargs.set_item("_automatic_product_preview", automatic_product_preview)?;
    paging_module(py)?
        .getattr("MathMLViewer")?
        .call((source, page_size), Some(&kwargs))
        .map(Bound::unbind)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    #[test]
    fn expression_factory_without_renderer_preserves_pages_and_metadata() {
        let _ = crate::symbol!(
            "mathml_source_parity::oversized",
            print = |_, _, _| { Some(format!("<mi>{}</mi>", "x".repeat(5000))) }
        );
        Python::initialize();
        Python::attach(|py| -> PyResult<()> {
            for input in [
                "f()",
                "f(a,b,c)",
                "f(g(h(a,b,c,d,e)))",
                "x*(a+b)^2/y",
                "mathml_source_parity::oversized(a,b)",
            ] {
                let owner = Py::new(py, PythonExpression::from(crate::parse!(input)))?;
                let options = default_options();
                let viewer = MathMLViewer::expression(owner.clone_ref(py), options.clone(), None)
                    .page_size(2)
                    .into_python(py)?;
                for layout in MathMlLayout::all() {
                    let expected = owner
                        .get()
                        .expr
                        .as_view()
                        .display_page(&options, &MathMlPageOptions::new().limit(2).layout(layout));
                    let actual = viewer.call_method1(py, "_render_page", (layout.index(),))?;
                    let actual = actual.bind(py).cast::<PyDict>()?;
                    assert_eq!(
                        actual.get_item("html")?.unwrap().extract::<String>()?,
                        expected.html()
                    );
                    for (key, value) in [
                        ("start", expected.start),
                        ("end", expected.end),
                        ("total", expected.total),
                    ] {
                        assert_eq!(actual.get_item(key)?.unwrap().extract::<usize>()?, value);
                    }
                    let expected: Vec<_> = expected
                        .markers
                        .iter()
                        .enumerate()
                        .filter(|(_, marker)| !marker.path.is_empty() || marker.start != 0)
                        .collect();
                    assert_eq!(
                        actual
                            .get_item("marker_ids")?
                            .unwrap()
                            .extract::<Vec<usize>>()?,
                        expected.iter().map(|(i, _)| *i).collect::<Vec<_>>()
                    );
                    assert_eq!(
                        actual
                            .get_item("markers")?
                            .unwrap()
                            .extract::<Vec<(Vec<usize>, String)>>()?,
                        expected
                            .iter()
                            .map(|(_, m)| (m.path.clone(), m.label.clone()))
                            .collect::<Vec<_>>()
                    );
                    assert_eq!(
                        actual
                            .get_item("marker_starts")?
                            .unwrap()
                            .extract::<Vec<usize>>()?,
                        expected.iter().map(|(_, m)| m.start).collect::<Vec<_>>()
                    );
                }
                viewer.call_method0(py, "close")?;
            }
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn expression_renderer_is_lazy_scoped_mutable_and_retains_original_owner() {
        let _ = crate::symbol!(
            "mathml_source_scoped::head",
            print = |_, _, _| Some("<mi>global</mi>".into())
        );
        Python::initialize();
        Python::attach(|py| -> PyResult<()> {
            let owner = Py::new(
                py,
                PythonExpression::from(crate::parse!("mathml_source_scoped::head(a,b)")),
            )?;
            let refcount = || {
                py.import("sys")?
                    .call_method1("getrefcount", (owner.bind(py),))?
                    .extract::<usize>()
            };
            let before = refcount()?;
            let original = owner.get().expr.as_view().get_data().as_ptr() as usize;
            let calls = Arc::new(AtomicUsize::new(0));
            let observed = calls.clone();
            let lifetime = Arc::new(());
            let retained = lifetime.clone();
            let mut count = 0;
            let viewer = MathMLViewer::expression(
                owner.clone_ref(py),
                default_options(),
                Some(Box::new(move |_, atom, options, _| {
                    assert_eq!(atom.get_data().as_ptr() as usize, original);
                    assert!(options.mode.is_mathml());
                    let _ = &retained;
                    count += 1;
                    observed.store(count, Relaxed);
                    Ok(Some(format!("<mn>{count}</mn>")))
                })),
            );
            assert_eq!(calls.load(Relaxed), 0);
            assert_eq!(refcount()?, before + 1);
            let viewer = viewer.into_python(py)?;
            assert_eq!(calls.load(Relaxed), 0);
            // Identical requests reuse a validated page. Rendering another
            // layout invokes the same mutable callback with its state intact.
            for (layout, count) in [(0, 1), (0, 1), (1, 2), (0, 1)] {
                let page = viewer.call_method1(py, "_render_page", (layout,))?;
                let page = page.bind(py).cast::<PyDict>()?;
                assert!(
                    page.get_item("html")?
                        .unwrap()
                        .extract::<String>()?
                        .contains(&format!("<mn>{count}</mn>"))
                );
                assert_eq!(page.get_item("total")?.unwrap().extract::<usize>()?, 1);
                assert_eq!(
                    page.get_item("unit")?.unwrap().extract::<String>()?,
                    "expressions"
                );
            }
            assert_eq!(calls.load(Relaxed), 2);
            let ordinary = MathMLViewer::expression(owner.clone_ref(py), default_options(), None)
                .into_python(py)?;
            let page = ordinary.call_method1(py, "_render_page", (0,))?;
            assert!(
                page.bind(py)
                    .get_item("html")?
                    .extract::<String>()?
                    .contains("<mi>global</mi>")
            );
            ordinary.call_method0(py, "close")?;
            viewer.call_method0(py, "close")?;
            assert_eq!(refcount()?, before);
            assert_eq!(Arc::strong_count(&lifetime), 1);
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn expression_callback_errors_propagate_and_pages_remain_retryable() {
        Python::initialize();
        Python::attach(|py| -> PyResult<()> {
            let calls = Arc::new(AtomicUsize::new(0));
            let observed = calls.clone();
            let owner = Py::new(py, PythonExpression::from(crate::parse!("x")))?;
            let mut first = true;
            let viewer = MathMLViewer::expression(
                owner,
                default_options(),
                Some(Box::new(move |_, _, _, _| {
                    observed.fetch_add(1, Relaxed);
                    if std::mem::take(&mut first) {
                        return Err(exceptions::PyValueError::new_err("scoped renderer failed"));
                    }
                    Ok(Some("<mi>recovered</mi>".into()))
                })),
            )
            .into_python(py)?;
            let error = viewer.call_method0(py, "page").unwrap_err();
            assert!(error.is_instance_of::<exceptions::PyValueError>(py));
            assert!(error.to_string().contains("scoped renderer failed"));
            let page = viewer.call_method0(py, "page")?;
            assert!(
                page.bind(py)
                    .get_item("html")?
                    .extract::<String>()?
                    .contains("recovered")
            );
            let count = calls.load(Relaxed);
            viewer.call_method0(py, "page")?;
            assert_eq!(calls.load(Relaxed), count);
            viewer.call_method0(py, "close")?;
            Ok(())
        })
        .unwrap();
    }
}
