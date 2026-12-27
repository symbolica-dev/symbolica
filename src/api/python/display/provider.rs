//! Typed Rust adapters for the shared notebook viewer.
use crate::printer::Frame;
use pyo3::prelude::*;
use {pyo3::exceptions::PyRuntimeError, std::sync::Mutex};

/// A numbered link to an omitted part of the source. Paths may contain native
/// focus handles; only providers enabling inline expansion need tree paths.
#[pyclass(frozen, get_all, from_py_object, eq, module = "symbolica")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MathMLMarker {
    pub path: Vec<usize>,
    pub label: String,
    /// First omitted item offset, used for hover previews.
    pub start: usize,
}

impl MathMLMarker {
    pub fn new(path: Vec<usize>, label: impl Into<String>, start: usize) -> Self {
        Self {
            path,
            label: label.into(),
            start,
        }
    }

    /// Insert this at the marker's zero-based index in `MathMLPage::markers`.
    /// Operators and fences belong outside the returned MathML.
    pub fn marker(index: usize) -> String {
        crate::printer::mathml::MathMlMarker::token(index)
    }

    /// Construct the corresponding public Python object.
    pub fn into_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Py::new(py, self).map(Py::into_any)
    }
}

#[pymethods]
impl MathMLMarker {
    #[new]
    #[pyo3(signature = (path, label, start=0))]
    fn py_new(
        #[pyo3(from_py_with = super::paging::path)] path: Vec<usize>,
        label: String,
        #[pyo3(from_py_with = super::paging::index)] start: usize,
    ) -> Self {
        Self::new(path, label, start)
    }

    #[staticmethod]
    #[pyo3(name = "marker")]
    fn py_marker(index: &Bound<'_, PyAny>) -> PyResult<String> {
        super::paging::integer(index, "marker index must be a nonnegative integer")
            .map(Self::marker)
    }
}

/// A bounded MathML page. The range is half-open, and may be shorter than the
/// requested size when a rendering budget is reached. HTML must come from the
/// trusted renderer; no complete hidden expression should be serialized here.
#[pyclass(frozen, get_all, from_py_object, module = "symbolica")]
#[derive(Clone, Debug)]
pub struct MathMLPage {
    pub html: String,
    pub start: usize,
    pub end: usize,
    pub total: usize,
    pub kind: String,
    pub unit: String,
    pub markers: Vec<MathMLMarker>,
}

impl MathMLPage {
    pub fn new(html: impl Into<String>, start: usize, end: usize, total: usize) -> Self {
        Self {
            html: html.into(),
            start,
            end,
            total,
            kind: "Expression".into(),
            unit: "items".into(),
            markers: Vec::new(),
        }
    }

    /// Construct the public Python page. The shared viewer validates page ranges,
    /// marker metadata and transfer limits when it consumes this object.
    pub fn into_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Py::new(py, self).map(Py::into_any)
    }
}

#[pymethods]
impl MathMLPage {
    #[new]
    #[pyo3(signature = (html, start, end, total, kind="Expression", unit="items", markers=None))]
    fn py_new(
        html: String,
        #[pyo3(from_py_with = super::paging::index)] start: usize,
        #[pyo3(from_py_with = super::paging::index)] end: usize,
        #[pyo3(from_py_with = super::paging::index)] total: usize,
        kind: &str,
        unit: &str,
        markers: Option<Vec<MathMLMarker>>,
    ) -> Self {
        Self {
            html,
            start,
            end,
            total,
            kind: kind.into(),
            unit: unit.into(),
            markers: markers.unwrap_or_default(),
        }
    }
}

/// One requested page. `path` is absolute; expansion paths are relative to it.
/// `start` is an item offset, not a native continuation token. Cursor-based
/// sources should retain their offset-to-cursor mapping in the source.
pub struct MathMLPageRequest<'a> {
    pub path: &'a [usize],
    pub start: usize,
    pub size: usize,
    pub layout: usize,
    pub expansions: &'a [(Vec<usize>, usize)],
}

/// A native source owns its expression, handles, compiler and cursor cache.
/// It renders only requested bounded pages. Python is available for renderers
/// that call a Python compiler; purely native renderers can ignore it.
pub trait MathMLPageSource: Send {
    fn page(&mut self, py: Python<'_>, request: MathMLPageRequest<'_>) -> PyResult<MathMLPage>;
}

/// How the items of a native page relate to the children of its root. Only
/// pages that the native expression renderer laid out item by item declare
/// positional paths. Other providers own their path semantics: a matrix's
/// child path is a flattened cell index, while its page offsets count rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum ItemPaths {
    #[default]
    Opaque,
    /// Item `i` is child `i`, as for sums, products and function arguments.
    Children,
    /// A derivative with `n` orders: item `i` pairs order `i` with argument
    /// `n + 1 + i`, and child `n`, its function head, belongs to every page.
    Derivative(usize),
}

/// The item of a page that contains one of its root's children.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Item {
    /// The provider does not declare which item holds the child.
    Unknown,
    /// Every page shows the child, such as a derivative's function head.
    Shown,
    /// The child belongs to the item at this offset.
    At(usize),
}

impl ItemPaths {
    pub(super) fn item(self, child: usize) -> Item {
        match self {
            Self::Opaque => Item::Unknown,
            Self::Children => Item::At(child),
            Self::Derivative(n) if child < n => Item::At(child),
            Self::Derivative(n) if child == n => Item::Shown,
            Self::Derivative(n) => Item::At(child - n - 1),
        }
    }
}

/// A rendered native page, the printing frames of its omissions, and the
/// relation of its items to its root's children.
pub(super) struct NativePage {
    pub(super) page: MathMLPage,
    pub(super) frames: Vec<Frame>,
    pub(super) items: ItemPaths,
}

type NativeRenderer =
    dyn FnMut(Python<'_>, MathMLPageRequest<'_>, &Frame) -> PyResult<NativePage> + Send;

#[pyclass(frozen)]
pub(super) struct NativePageSource {
    source: Mutex<Box<NativeRenderer>>,
}

impl NativePageSource {
    pub(super) fn render(
        &self,
        py: Python<'_>,
        request: MathMLPageRequest<'_>,
        frame: &Frame,
    ) -> PyResult<NativePage> {
        // Never block with the GIL held: a compiler may temporarily release it.
        let mut source = self
            .source
            .try_lock()
            .map_err(|_| PyRuntimeError::new_err("MathML page source is busy or unavailable"))?;
        source(py, request, frame)
    }
}

/// Construct a notebook viewer directly from a Rust page source. Construction
/// is lazy: no pages or optional notebook dependencies are loaded until display.
/// The resulting Python viewer owns the source until `close()` or collection.
pub struct MathMLViewer {
    source: Box<NativeRenderer>,
    page_size: usize,
    automatic_product_preview: bool,
    layout_count: usize,
    supports_expansion: bool,
    font_size: Option<f64>,
}

impl MathMLViewer {
    pub fn new(mut source: impl MathMLPageSource + 'static) -> Self {
        Self::from_source(Box::new(move |py, request, _| {
            Ok(NativePage {
                page: source.page(py, request)?,
                frames: Vec::new(),
                items: ItemPaths::Opaque,
            })
        }))
    }

    pub(super) fn with_context(mut source: super::PageSource) -> Self {
        Self::from_source(Box::new(move |py, request, frame| {
            source.page(py, request, frame)
        }))
    }

    fn from_source(source: Box<NativeRenderer>) -> Self {
        Self {
            source,
            page_size: 25,
            automatic_product_preview: false,
            layout_count: 1,
            supports_expansion: false,
            font_size: None,
        }
    }

    /// Set the requested page size (1..=500), checked by `into_python`.
    pub fn page_size(mut self, size: usize) -> Self {
        self.page_size = size;
        self.automatic_product_preview = false;
        self
    }

    /// Let an automatic initial product preview include more compact factors.
    /// One bounded prefix of at most 500 factors is tried. A longer result is
    /// retained only when its visible content and markup fit the display limits,
    /// without hiding existing detail. Explicit sizes and later navigation keep
    /// their ordinary limits.
    pub fn automatic_product_preview(mut self) -> Self {
        self.page_size = 25;
        self.automatic_product_preview = true;
        self
    }

    /// Supply 1..=8 bounded alternatives, from most detailed to most compact.
    pub fn layout_count(mut self, count: usize) -> Self {
        self.layout_count = count;
        self
    }

    /// Enable only if the source honors tree-relative expansion requests.
    pub fn supports_expansion(mut self, enabled: bool) -> Self {
        self.supports_expansion = enabled;
        self
    }

    /// Set the MathML font size in CSS pixels (1..=1000), checked by
    /// `into_python`. `None` uses the session-wide size.
    pub fn font_size(mut self, size: Option<f64>) -> Self {
        self.font_size = size;
        self
    }

    pub fn into_python(self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let source = Py::new(
            py,
            NativePageSource {
                source: Mutex::new(self.source),
            },
        )?;
        super::mathml_viewer_with_preview(
            py,
            source.into_any(),
            self.page_size,
            self.layout_count,
            self.supports_expansion,
            self.automatic_product_preview,
            self.font_size,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derivative_items_pair_orders_with_their_arguments() {
        // der(1, 2, f, x, y) pages (1, x) and (2, y) together, with head f.
        let items = ItemPaths::Derivative(2);
        assert_eq!(
            [0, 1, 2, 3, 4].map(|child| items.item(child)),
            [
                Item::At(0),
                Item::At(1),
                Item::Shown,
                Item::At(0),
                Item::At(1)
            ]
        );
        assert_eq!(ItemPaths::Children.item(25), Item::At(25));
        assert_eq!(ItemPaths::Opaque.item(789), Item::Unknown);
    }
}
