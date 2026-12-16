//! Native algebraic containers use the same frontend and bounded protocol as atoms.
use super::*;
use crate::printer::mathml::{AlgebraicMathMl, MathMlPageOptions};

struct Source<T> {
    value: T,
    options: RenderOptions,
}

impl<T: AlgebraicMathMl + PythonDisplay + Send> MathMLPageSource for Source<T> {
    fn page(&mut self, _: Python<'_>, request: MathMLPageRequest<'_>) -> PyResult<MathMLPage> {
        request.terms(
            &self.value,
            &self.options,
            request.path,
            self.value.kind().into(),
        )
    }
}

pub(in crate::api::python) fn viewer<T: AlgebraicMathMl + PythonDisplay + Send + 'static>(
    py: Python<'_>,
    value: T,
    options: RenderOptions,
    size: usize,
    font_size: Option<f64>,
) -> PyResult<Py<PyAny>> {
    MathMLViewer::new(Source { value, options })
        .page_size(size)
        .supports_expansion(true)
        .font_size(font_size)
        .into_python(py)
}

/// The `formatted` output of an algebraic value: native MathML when
/// [`super::uses_mathml`], else highlighted text in the requested print mode.
pub(in crate::api::python) fn formatted_with_options<
    T: AlgebraicMathMl + PythonDisplay + Send + Sync + 'static,
>(
    value: T,
    options: RenderOptions,
    mathml: bool,
    size: Option<usize>,
    font_size: Option<f64>,
) -> PyResult<PythonFormattedOutput> {
    let size = super::page_size(size)?;
    let font_size = super::font_size(font_size)?;
    if super::uses_mathml(&options, mathml) {
        let options = options.mode(PrintMode::MathML);
        return formatted(value, options, size, font_size);
    }
    Ok(super::text_output(&options, |options| {
        value.display_text(options)
    }))
}

/// `size = None` selects the default preview of 25 terms.
pub(in crate::api::python) fn formatted<
    T: AlgebraicMathMl + PythonDisplay + Send + Sync + 'static,
>(
    value: T,
    options: RenderOptions,
    size: Option<usize>,
    font_size: Option<f64>,
) -> PyResult<PythonFormattedOutput> {
    let size = super::page_size(size)?.unwrap_or(25);
    let font_size = super::font_size(font_size)?;
    let source = value.clone();
    let source_options = options.clone();
    Ok(PythonFormattedOutput::lazy(move |_, backend| {
        if backend == FormattedOutputBackend::Latex {
            return Ok(None);
        }
        let page = value.display_page(&options, &MathMlPageOptions::new().limit(size));
        Ok(Some(match backend {
            FormattedOutputBackend::Html => algebraic_fragment_html(&page.fragment(), font_size),
            FormattedOutputBackend::Text if page.is_partial() => format!(
                "{} preview ({}–{} of {}; use the MathML viewer to navigate)",
                value.kind(),
                page.start + 1,
                page.end,
                page.total
            ),
            FormattedOutputBackend::Text => value.display_text(
                &options
                    .clone()
                    .mode(PrintMode::Symbolica)
                    .color_mode(ColorMode::Never),
            ),
            FormattedOutputBackend::Latex => unreachable!(),
        }))
    })
    .with_notebook(move |py| viewer(py, source.clone(), source_options.clone(), size, font_size)))
}
