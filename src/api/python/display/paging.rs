//! Kernel-side paging, bounded caches and validation for the shared MathML UI.
use super::{
    Frame, MathMLMarker, MathMLPage, MathMLPageRequest,
    provider::{Item, ItemPaths, NativePage, NativePageSource},
};
use pyo3::{
    PyTraverseError, PyVisit,
    exceptions::{PyImportError, PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    types::{
        PyAnyMethods, PyBool, PyDict, PyDictMethods, PyInt, PyList, PySet, PySetMethods, PyTuple,
    },
};
use std::{
    collections::{BTreeMap, HashSet, VecDeque},
    sync::Arc,
};

fn invalid(message: &str) -> PyErr {
    PyValueError::new_err(message.to_owned())
}

fn page_size(value: &Bound<'_, PyAny>) -> PyResult<usize> {
    integer(value, "page_size must be between 1 and 500")
}

fn layout_count(value: &Bound<'_, PyAny>) -> PyResult<usize> {
    integer(value, "layout_count must be between 1 and 8")
}

pub(super) fn integer(value: &Bound<'_, PyAny>, message: &str) -> PyResult<usize> {
    if !value.is_exact_instance_of::<PyInt>() || value.is_instance_of::<PyBool>() {
        return Err(invalid(message));
    }
    value.extract().map_err(|_| invalid(message))
}

fn field<'py>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    dict.get_item(key)?
        .ok_or_else(|| invalid(&format!("Missing page field: {key}")))
}

pub(super) fn path(value: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    if !value.is_instance_of::<PyList>() && !value.is_instance_of::<PyTuple>() {
        return Err(invalid("omission paths must contain nonnegative integers"));
    }
    value
        .try_iter()?
        .map(|item| integer(&item?, "omission paths must contain nonnegative integers"))
        .collect()
}

pub(super) fn index(value: &Bound<'_, PyAny>) -> PyResult<usize> {
    integer(value, "index must be a nonnegative integer")
}

fn size(message: &Bound<'_, PyDict>, key: &str, default: usize) -> PyResult<usize> {
    let value = message
        .get_item(key)?
        .map(|v| integer(&v, "page_size must be between 1 and 500"))
        .transpose()?
        .unwrap_or(default);
    if !(1..=500).contains(&value) {
        return Err(invalid("page_size must be between 1 and 500"));
    }
    Ok(value)
}

fn offset(message: &Bound<'_, PyDict>, default: usize) -> PyResult<usize> {
    let value = message
        .get_item("start")?
        .map(|v| integer(&v, "Invalid preview offset"))
        .transpose()?
        .unwrap_or(default);
    if value as u128 >= 1u128 << 63 {
        return Err(invalid("Invalid preview offset"));
    }
    Ok(value)
}

struct Page {
    frames: Vec<Frame>,
    value: MathMLPage,
    ids: Vec<usize>,
    layout: usize,
    items: ItemPaths,
}

impl Page {
    fn from_python(value: &Bound<'_, PyAny>, size: usize, layout: usize) -> PyResult<Self> {
        let (page, ids) = if let Ok(page) = value.extract::<MathMLPage>() {
            let ids = (0..page.markers.len()).collect();
            (page, ids)
        } else {
            let dict = value.cast::<PyDict>().map_err(|_| {
                PyTypeError::new_err("source.page must return MathMLPage or a page dictionary")
            })?;
            let markers = if let Some(items) = dict.get_item("markers")? {
                if items.len()? > 1000 {
                    return Err(invalid("invalid omission metadata"));
                }
                let mut markers = Vec::new();
                for item in items.try_iter()? {
                    let item = item?;
                    if item.len()? != 2 {
                        return Err(invalid("invalid omission metadata"));
                    }
                    markers.push(MathMLMarker::new(
                        path(&item.get_item(0)?)?,
                        item.get_item(1)?.extract::<String>()?,
                        0,
                    ));
                }
                markers
            } else {
                Vec::new()
            };
            let mut page = MathMLPage {
                html: field(dict, "html")?
                    .extract()
                    .map_err(|_| invalid("page MathML must be a string of at most 256 KiB"))?,
                start: integer(&field(dict, "start")?, "invalid page range")?,
                end: integer(&field(dict, "end")?, "invalid page range")?,
                total: integer(&field(dict, "total")?, "invalid page range")?,
                kind: dict
                    .get_item("kind")?
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or_else(|| "Expression".into()),
                unit: dict
                    .get_item("unit")?
                    .map(|v| v.extract())
                    .transpose()?
                    .unwrap_or_else(|| "items".into()),
                markers,
            };
            let indices = |key, default: Vec<usize>| -> PyResult<Vec<usize>> {
                match dict.get_item(key)? {
                    Some(items) => items
                        .try_iter()?
                        .map(|item| {
                            integer(
                                &item?,
                                "omission ids and offsets must be nonnegative integers",
                            )
                        })
                        .collect(),
                    None => Ok(default),
                }
            };
            let ids = indices("marker_ids", (0..page.markers.len()).collect())?;
            let starts = indices("marker_starts", vec![0; page.markers.len()])?;
            if starts.len() != page.markers.len() {
                return Err(invalid("invalid omission metadata"));
            }
            for (marker, start) in page.markers.iter_mut().zip(starts) {
                marker.start = start;
            }
            (page, ids)
        };
        Self::validated(
            value.py(),
            page,
            ids,
            layout,
            size,
            Vec::new(),
            ItemPaths::Opaque,
        )
    }

    fn validated(
        py: Python<'_>,
        page: MathMLPage,
        ids: Vec<usize>,
        layout: usize,
        size: usize,
        frames: Vec<Frame>,
        items: ItemPaths,
    ) -> PyResult<Self> {
        if page.html.len() > 256 * 1024 {
            return Err(invalid("page MathML must be a string of at most 256 KiB"));
        }
        if !((page.start == 0 && page.end == 0 && page.total == 0)
            || (page.start < page.end && page.end <= page.total))
        {
            return Err(invalid(
                "invalid page range: require 0 <= start < end <= total (or an empty page)",
            ));
        }
        if page.end - page.start > size {
            return Err(invalid("provider exceeded the requested page size"));
        }
        if page.markers.len() > 1000
            || (!frames.is_empty() && frames.len() != page.markers.len())
            || ids.len() != page.markers.len()
            || ids.iter().collect::<HashSet<_>>().len() != ids.len()
        {
            return Err(invalid("invalid omission metadata"));
        }
        let result = Self {
            frames,
            value: page,
            ids,
            layout,
            items,
        };
        // Serialize only whitelisted fields; private provider trees never enter widget state.
        let encoded: String = py
            .import("json")?
            .call_method1("dumps", (result.to_dict(py)?,))?
            .extract()?;
        if encoded.len() > 512 * 1024 {
            return Err(invalid(
                "page and omission metadata exceed the 512 KiB transfer budget",
            ));
        }
        Ok(result)
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        let page = &self.value;
        dict.set_item("html", &page.html)?;
        dict.set_item("start", page.start)?;
        dict.set_item("end", page.end)?;
        dict.set_item("total", page.total)?;
        dict.set_item("next", (page.end < page.total).then_some(page.end))?;
        dict.set_item("kind", &page.kind)?;
        dict.set_item("unit", &page.unit)?;
        dict.set_item("layout", self.layout)?;
        dict.set_item(
            "markers",
            page.markers
                .iter()
                .map(|m| (m.path.clone(), m.label.clone()))
                .collect::<Vec<_>>(),
        )?;
        dict.set_item("marker_ids", &self.ids)?;
        dict.set_item(
            "marker_starts",
            page.markers.iter().map(|m| m.start).collect::<Vec<_>>(),
        )?;
        Ok(dict)
    }

    fn capability(&self) -> Capability {
        Capability {
            markers: self
                .value
                .markers
                .iter()
                .enumerate()
                .map(|(i, marker)| Target {
                    path: marker.path.clone(),
                    start: marker.start,
                    frame: self.frames.get(i).cloned().unwrap_or(Frame::ROOT),
                })
                .collect(),
            layout: self.layout,
            next: (self.value.end < self.value.total).then_some(self.value.end),
        }
    }
}

#[derive(Clone)]
struct Pages {
    main: Arc<Page>,
    layouts: Vec<Arc<Page>>,
}
impl Pages {
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = self.main.to_dict(py)?;
        dict.set_item(
            "layouts",
            self.layouts
                .iter()
                .map(|p| p.to_dict(py))
                .collect::<PyResult<Vec<_>>>()?,
        )?;
        Ok(dict)
    }
}

#[derive(Clone)]
struct Target {
    path: Vec<usize>,
    start: usize,
    frame: Frame,
}

#[derive(Clone)]
struct Capability {
    markers: Vec<Target>,
    layout: usize,
    next: Option<usize>,
}
struct Popup {
    main: Capability,
    layouts: Vec<Capability>,
    origin: Option<String>,
    root_path: Vec<usize>,
    root_start: usize,
}

#[derive(Clone, Default, PartialEq, Eq)]
struct Position {
    frame: Frame,
    path: Vec<usize>,
    start: usize,
    previous: Vec<usize>,
    size: usize,
    compact_size: usize,
}
#[derive(Clone, PartialEq, Eq)]
struct Navigation {
    position: Position,
    parents: Vec<Position>,
    expanded: BTreeMap<Vec<usize>, usize>,
    automatic_product_preview: bool,
}
#[derive(PartialEq, Eq)]
struct CacheKey {
    frame: Frame,
    path: Vec<usize>,
    start: usize,
    size: usize,
    layout: usize,
    expansions: Vec<(Vec<usize>, usize)>,
}

/// Paging and notebook integration share one native owner.
#[pyclass(subclass, name = "MathMLViewer", module = "symbolica")]
pub(super) struct PythonMathMLViewer {
    source: Option<Py<PyAny>>,
    layout_count: usize,
    supports_expansion: bool,
    /// The viewer's own font size in CSS pixels, else the session-wide one.
    font_size: Option<f64>,
    navigation: Navigation,
    cache: VecDeque<(CacheKey, Arc<Page>, usize)>,
    cache_bytes: usize,
    popups: VecDeque<(String, Popup)>,
    serial: u64,
    views: HashSet<String>,
    last_page: Option<Py<PyDict>>,
    widget: Option<Py<PyAny>>,
    marimo_widgets: Option<Py<PySet>>,
}

impl PythonMathMLViewer {
    fn source_page(
        &mut self,
        py: Python<'_>,
        path: &[usize],
        frame: &Frame,
        start: usize,
        size: usize,
        layout: usize,
        expansions: &[(Vec<usize>, usize)],
    ) -> PyResult<Arc<Page>> {
        let key = CacheKey {
            frame: frame.clone(),
            path: path.to_vec(),
            start,
            size,
            layout,
            expansions: expansions.to_vec(),
        };
        if let Some(index) = self.cache.iter().position(|(k, _, _)| k == &key) {
            let entry = self.cache.remove(index).unwrap();
            let page = entry.1.clone();
            self.cache.push_back(entry);
            return Ok(page);
        }
        let source = self
            .source
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("This expression viewer is closed"))?;
        let page = Arc::new(
            if let Ok(native) = source.bind(py).cast::<NativePageSource>() {
                let request = MathMLPageRequest {
                    path,
                    start,
                    size,
                    layout,
                    expansions,
                };
                let NativePage {
                    page: value,
                    frames,
                    items,
                } = native.get().render(py, request, frame)?;
                let ids = (0..value.markers.len()).collect();
                Page::validated(py, value, ids, layout, size, frames, items)?
            } else {
                let value = source.call_method1(
                    py,
                    "page",
                    (path.to_vec(), start, size, layout, expansions.to_vec()),
                )?;
                Page::from_python(value.bind(py), size, layout)?
            },
        );
        // Main pages, hover previews and bounded Show all probes share the same
        // cache. Share immutable pages so hits do not copy their HTML/markers;
        // response dictionaries remain fresh mutable Python objects. Retain
        // only successful, validated renders, with both an entry limit and a
        // byte limit; a large popup cannot multiply retained HTML.
        let bytes = page.frames.len() * std::mem::size_of::<Frame>()
            + page.value.html.len()
            + page.value.kind.len()
            + page.value.unit.len()
            + page
                .value
                .markers
                .iter()
                .map(|m| m.label.len() + m.path.len() * std::mem::size_of::<usize>() + 64)
                .sum::<usize>()
            + page.ids.len() * std::mem::size_of::<usize>()
            + key.path.len() * std::mem::size_of::<usize>()
            + key
                .expansions
                .iter()
                .map(|(p, _)| (p.len() + 1) * std::mem::size_of::<usize>())
                .sum::<usize>();
        self.cache_bytes += bytes;
        self.cache.push_back((key, page.clone(), bytes));
        while self.cache.len() > 24 || self.cache_bytes > 2 * 1024 * 1024 {
            self.cache_bytes -= self.cache.pop_front().unwrap().2;
        }
        Ok(page)
    }

    fn pages(
        &mut self,
        py: Python<'_>,
        path: &[usize],
        frame: &Frame,
        start: usize,
        size: usize,
        expansions: &[(Vec<usize>, usize)],
    ) -> PyResult<Pages> {
        let main = self.source_page(py, path, frame, start, size, 0, expansions)?;
        let mut layouts: Vec<Arc<Page>> = Vec::new();
        for layout in 1..self.layout_count {
            let candidate = self.source_page(py, path, frame, start, size, layout, expansions)?;
            let previous = layouts.last().unwrap_or(&main);
            if candidate.value.html != previous.value.html {
                layouts.push(candidate);
            }
        }
        Ok(Pages { main, layouts })
    }

    fn current(&mut self, py: Python<'_>) -> PyResult<Pages> {
        if self.source.is_none() {
            return Err(PyRuntimeError::new_err("This expression viewer is closed"));
        }
        self.prepare_automatic_preview(py)?;
        let p = self.navigation.position.clone();
        self.pages(py, &p.path, &p.frame, p.start, p.size, &self.expansions())
    }

    fn current_page(&mut self, py: Python<'_>, layout: usize) -> PyResult<Arc<Page>> {
        self.prepare_automatic_preview(py)?;
        let navigation = self.navigation.clone();
        self.main_page(py, &navigation, layout)
    }

    /// The main page of `navigation`, which may be a snapshot that previews
    /// and capability probes use without changing the viewer's navigation.
    fn main_page(
        &mut self,
        py: Python<'_>,
        navigation: &Navigation,
        layout: usize,
    ) -> PyResult<Arc<Page>> {
        let p = &navigation.position;
        self.source_page(
            py,
            &p.path,
            &p.frame,
            p.start,
            p.size,
            layout,
            &Self::navigation_expansions(navigation),
        )
    }

    fn selected_current_page(&mut self, py: Python<'_>, layout: usize) -> PyResult<Arc<Page>> {
        if layout >= self.layout_count {
            return Err(invalid("Unknown layout"));
        }
        self.prepare_automatic_preview(py)?;
        let navigation = self.navigation.clone();
        self.selected_page_at(py, &navigation, layout)
    }

    fn selected_page_at(
        &mut self,
        py: Python<'_>,
        navigation: &Navigation,
        layout: usize,
    ) -> PyResult<Arc<Page>> {
        if layout >= self.layout_count {
            return Err(invalid("Unknown layout"));
        }
        let p = &navigation.position;
        let expansions = Self::navigation_expansions(navigation);
        // Preserve provider visitation order for a cold request: scoped
        // printers may allocate aliases while producing the earlier layouts.
        // Later alternatives need not be rendered just to obtain the selected
        // page's omission capabilities. Warm requests share these cached pages.
        let mut previous =
            self.source_page(py, &p.path, &p.frame, p.start, p.size, 0, &expansions)?;
        if layout == 0 {
            return Ok(previous);
        }
        for index in 1..layout {
            previous =
                self.source_page(py, &p.path, &p.frame, p.start, p.size, index, &expansions)?;
        }
        let page = self.source_page(py, &p.path, &p.frame, p.start, p.size, layout, &expansions)?;
        // pages() exposes an alternative only when its HTML differs from the
        // preceding layout, including runs of identical omitted alternatives.
        if page.value.html == previous.value.html {
            return Err(invalid("Unknown layout"));
        }
        Ok(page)
    }

    fn prepare_automatic_preview(&mut self, py: Python<'_>) -> PyResult<()> {
        if !self.navigation.automatic_product_preview {
            return Ok(());
        }
        let p = self.navigation.position.clone();
        if !p.path.is_empty()
            || p.start != 0
            || p.size != 25
            || !self.navigation.parents.is_empty()
            || !self.navigation.expanded.is_empty()
        {
            self.navigation.automatic_product_preview = false;
            return Ok(());
        }
        let initial = self.source_page(py, &[], &Frame::ROOT, 0, p.size, 0, &[])?;
        let total = initial.value.total;
        if initial.value.kind == "Product" && total > p.size && initial.value.end < total {
            // Factor count is not a display budget. Try one bounded larger
            // prefix, retaining interior omissions and the ordinary renderer's
            // allocation limits. Indexed factors can need substantial markup
            // while displaying little text, so judge those costs separately.
            let requested = total.min(500);
            let candidate = match self.source_page(py, &[], &Frame::ROOT, 0, requested, 0, &[]) {
                Ok(candidate) => candidate,
                // Optional probing must not break an otherwise valid preview.
                // Keep failures retryable, as with every uncached source error.
                Err(_) => return Ok(()),
            };
            let html = &candidate.value.html;
            let elements = html
                .as_bytes()
                .windows(2)
                .filter(|pair| pair[0] == b'<' && pair[1].is_ascii_alphabetic())
                .take(2001)
                .count();
            let mut omissions = BTreeMap::new();
            for marker in &initial.value.markers {
                omissions
                    .entry(marker.path.as_slice())
                    .and_modify(|start: &mut usize| *start = (*start).min(marker.start))
                    .or_insert(marker.start);
            }
            if candidate.value.kind == "Product"
                && candidate.value.start == 0
                && candidate.value.end > initial.value.end
                && candidate.value.total == total
                && html.matches("data-symbolica-marker=").count() == candidate.ids.len()
                // Page validation already enforces the 256 KiB transfer bound.
                // DOM work and visible content, not attribute bytes, determine
                // whether this is still a compact automatic preview.
                && elements <= 2000
                && crate::printer::mathml::visible_cost(html, 768) <= 768
                // More factors must not hide detail that was already visible.
                // Each remaining omission must stay inside a previously
                // omitted region, including the original root product tail.
                && candidate.value.markers.iter().all(|marker| {
                    (0..=marker.path.len()).any(|depth| {
                        omissions.get(&marker.path[..depth]).is_some_and(|start| {
                            marker.path.get(depth).copied().unwrap_or(marker.start) >= *start
                        })
                    })
                })
            {
                let p = &mut self.navigation.position;
                p.size = requested;
                p.compact_size = requested;
            }
        }
        // Successful renders, including rejected candidates, are shared with
        // the ordinary bounded page cache. Do not probe again after navigation
        // or after an explicit size selection restores the original 25 items.
        self.navigation.automatic_product_preview = false;
        Ok(())
    }

    fn expansions(&self) -> Vec<(Vec<usize>, usize)> {
        Self::navigation_expansions(&self.navigation)
    }

    fn navigation_expansions(navigation: &Navigation) -> Vec<(Vec<usize>, usize)> {
        let prefix = &navigation.position.path;
        navigation
            .expanded
            .iter()
            .filter_map(|(path, count)| {
                (path.len() > prefix.len() && path.starts_with(prefix))
                    .then(|| (path[prefix.len()..].to_vec(), *count))
            })
            .collect()
    }

    fn can_collapse(&self) -> bool {
        self.can_collapse_target(&self.navigation, &self.navigation.position.path)
    }

    fn can_collapse_target(&self, navigation: &Navigation, target: &[usize]) -> bool {
        let p = &navigation.position;
        self.supports_expansion
            && ((target == p.path && p.size > p.compact_size)
                || navigation
                    .expanded
                    .keys()
                    .any(|path| path.len() > p.path.len() && path.starts_with(target)))
    }

    /// The navigation after collapsing `target`: the page's own extra items
    /// when `target` is the page, and every expansion inside `target`.
    fn collapsed(navigation: &Navigation, target: &[usize]) -> Navigation {
        let mut navigation = navigation.clone();
        let p = &mut navigation.position;
        if target == p.path {
            p.size = p.compact_size;
        }
        navigation
            .expanded
            .retain(|path, _| path.len() <= p.path.len() || !path.starts_with(target));
        navigation
    }

    /// Whether collapsing a part changes the main view of `navigation`. A
    /// part that the main page does not show, such as a part inside the
    /// popup of the page's omitted suffix, may retain an expansion from an
    /// earlier page: collapsing it would not change the view.
    fn collapse_changes(
        &mut self,
        py: Python<'_>,
        navigation: &Navigation,
        target: &Target,
    ) -> PyResult<bool> {
        let current = self.main_page(py, navigation, 0)?;
        let p = &navigation.position;
        if target.path.len() > p.path.len() {
            match current.items.item(target.path[p.path.len()]) {
                Item::At(item) if (current.value.start..current.value.end).contains(&item) => {
                    return Ok(true);
                }
                Item::Shown => return Ok(true),
                Item::At(_) | Item::Unknown => {}
            }
        }
        self.view_changes(py, navigation, &Self::collapsed(navigation, &target.path))
    }

    /// Whether any layout of the main view of `after` differs from that of
    /// `before`. The browser may show a compact layout, whose omissions an
    /// expansion can change while the most detailed one already shows the
    /// whole part. Compare that most detailed layout first.
    fn view_changes(
        &mut self,
        py: Python<'_>,
        before: &Navigation,
        after: &Navigation,
    ) -> PyResult<bool> {
        for layout in 0..self.layout_count {
            if self.main_page(py, after, layout)?.value.html
                != self.main_page(py, before, layout)?.value.html
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn context(message: &Bound<'_, PyDict>) -> PyResult<Option<String>> {
        message
            .get_item("context")?
            .filter(|v| !v.is_none())
            .map(|v| v.extract().map_err(|_| invalid("Unknown or expired popup")))
            .transpose()
    }

    fn requested_layout(message: &Bound<'_, PyDict>) -> PyResult<usize> {
        Ok(message
            .get_item("layout")?
            .map(|v| integer(&v, "Unknown layout"))
            .transpose()?
            .unwrap_or(0))
    }

    fn selected(
        &mut self,
        py: Python<'_>,
        message: &Bound<'_, PyDict>,
        navigation: &Navigation,
    ) -> PyResult<Capability> {
        let layout = Self::requested_layout(message)?;
        if let Some(context) = Self::context(message)? {
            let index = self
                .popups
                .iter()
                .position(|(name, _)| name == &context)
                .ok_or_else(|| invalid("Unknown or expired popup"))?;
            let popup = &self.popups[index].1;
            if popup.root_path != navigation.position.path
                || popup.root_start != navigation.position.start
            {
                return Err(invalid("Unknown or expired popup"));
            }
            let selected = if layout == 0 {
                Some(&popup.main)
            } else {
                popup.layouts.iter().find(|p| p.layout == layout)
            }
            .cloned()
            .ok_or_else(|| invalid("Unknown layout"))?;
            // Keep every active ancestor live while paging inside a nested popup.
            let mut current = Some(context);
            let mut visited = HashSet::new();
            while let Some(context) = current {
                if !visited.insert(context.clone()) {
                    break;
                }
                let Some(index) = self.popups.iter().position(|(name, _)| name == &context) else {
                    break;
                };
                let entry = self.popups.remove(index).unwrap();
                current = entry.1.origin.clone();
                self.popups.push_back(entry);
            }
            Ok(selected)
        } else {
            Ok(self.selected_page_at(py, navigation, layout)?.capability())
        }
    }

    fn target(page: &Capability, message: &Bound<'_, PyDict>) -> PyResult<Target> {
        let requested = path(&field(message, "value")?)?;
        page.markers
            .iter()
            .find(|m| m.path == requested)
            .cloned()
            .ok_or_else(|| invalid("Unknown subexpression"))
    }

    fn expansion_target(&self, navigation: &Navigation, target: &Target) -> PyResult<()> {
        let prefix = &navigation.position.path;
        if !self.supports_expansion {
            return Err(invalid("this source does not support in-place expansion"));
        }
        if !target.path.starts_with(prefix) || target.path.len() - prefix.len() >= 64 {
            return Err(invalid(
                "subexpression is outside the current expansion range",
            ));
        }
        Ok(())
    }

    /// Extend the main page of `navigation` up to the item containing a nested
    /// `target`, and return that item. A popup can show parts of items beyond
    /// the main page, for example inside the popup of the page's omitted
    /// suffix: expanding such a part in place must also show its item. Only
    /// pages that declare positional item paths, as the native renderer does
    /// for the children of sums, products and functions, identify the item by
    /// the target's path. Other providers own their path semantics.
    fn reach(current: &Page, navigation: &mut Navigation, target: &Target) -> PyResult<Item> {
        let p = &mut navigation.position;
        if target.path.len() <= p.path.len() {
            return Ok(Item::Shown);
        }
        let item = current.items.item(target.path[p.path.len()]);
        if let Item::At(item) = item {
            // Neither expansion changes the page's start, nor exceeds 500 items.
            if item < p.start || item - p.start >= 500 {
                return Err(invalid(
                    "subexpression is outside the current expansion range",
                ));
            }
            p.size = p.size.max(item - p.start + 1);
        }
        Ok(item)
    }

    /// The navigation after "Show more" on `target`, which shows `size` more of
    /// its items in place, or `None` when that would not change the main view
    /// of `base`.
    fn expanded(
        &mut self,
        py: Python<'_>,
        base: &Navigation,
        target: &Target,
        size: usize,
    ) -> PyResult<Option<Navigation>> {
        self.expansion_target(base, target)?;
        // Neither the page nor a nested part shows more than 500 items: a
        // part whose shown items reach that limit cannot show more.
        let p = &base.position;
        let shown = if target.path == p.path {
            p.size
        } else {
            target
                .start
                .max(base.expanded.get(&target.path).copied().unwrap_or(0))
        };
        if shown >= 500 {
            return Ok(None);
        }
        let current = self.main_page(py, base, 0)?;
        let mut navigation = base.clone();
        let item = Self::reach(&current, &mut navigation, target)?;
        let p = &mut navigation.position;
        if target.path == p.path {
            p.size = 500.min(p.size + size);
        } else {
            let count = navigation.expanded.entry(target.path.clone()).or_default();
            *count = 500.min((*count).max(target.start).saturating_add(size));
        }
        if navigation == *base {
            return Ok(None);
        }
        // Each request for more items normally adds to the page's node and
        // text budgets. Without that, as at their fixed ceiling, or near any
        // fixed transport budget of a page, its markup, the JSON encoding of
        // that markup or its omissions, a page whose budget binds would
        // render the very same omissions again. Certify such a request with
        // the actual render, as well as one which must add the target's item
        // to the page, and one for a part whose item the page does not
        // identify: the main page may not show it at all. So is every
        // request for a nested part: a larger budget does not help a part
        // omitted for want of markers, such as a fixed template whose slots
        // need more than a page has. The page cache keeps that render for
        // the request.
        use crate::printer::mathml::{budget_pages, near_transport_limit};
        let requested = |expansions: &[(Vec<usize>, usize)]| {
            expansions
                .iter()
                .fold(0usize, |total, (_, count)| total.saturating_add(*count))
        };
        let expansions = Self::navigation_expansions(&navigation);
        let p = &navigation.position;
        let grows = budget_pages(p.size, requested(&expansions))
            > budget_pages(
                base.position.size,
                requested(&Self::navigation_expansions(base)),
            );
        let beyond = |end: usize| matches!(item, Item::At(item) if item >= end);
        if grows
            && target.path == p.path
            && !near_transport_limit(&current.value.html, current.value.markers.len())
            && !beyond(current.value.end)
            && item != Item::Unknown
        {
            return Ok(Some(navigation));
        }
        // The request makes progress in a layout that, after it, reaches the
        // target's item and differs from before. The most detailed layout
        // may already show all that the request adds, or may end before the
        // item, while a compact layout, which the browser may show instead,
        // still omits part of it: then compare every layout.
        for layout in 0..self.layout_count {
            let after = self.main_page(py, &navigation, layout)?;
            if !beyond(after.value.end)
                && after.value.html != self.main_page(py, base, layout)?.value.html
            {
                return Ok(Some(navigation));
            }
        }
        Ok(None)
    }

    fn show_all(
        &mut self,
        py: Python<'_>,
        base: &Navigation,
        target: &Target,
        total: Option<usize>,
    ) -> PyResult<Option<Navigation>> {
        self.expansion_target(base, target)?;
        let total = match total.or_else(|| {
            self.cache.iter().rev().find_map(|(key, page, _)| {
                (key.path == target.path
                    && key.frame == target.frame
                    && key.layout == 0
                    && key.expansions.is_empty())
                .then_some(page.value.total)
            })
        }) {
            Some(total) => total,
            None => {
                self.source_page(py, &target.path, &target.frame, 0, 1, 0, &[])?
                    .value
                    .total
            }
        };
        if !(1..=500).contains(&total) {
            return Ok(None);
        }
        let current = self.main_page(py, base, 0)?;
        let mut navigation = base.clone();
        let item = Self::reach(&current, &mut navigation, target)?;
        let p = &mut navigation.position;
        if target.path == p.path {
            p.start = 0;
            p.previous.clear();
            p.size = 500;
        } else {
            navigation.expanded.insert(target.path.clone(), 500);
            let complete = self.source_page(py, &target.path, &target.frame, 0, 500, 0, &[])?;
            if complete.value.start != 0
                || complete.value.end != total
                || !complete.value.markers.is_empty()
                // Native providers intentionally drop un-navigable root
                // capabilities; their omission remains visible in the HTML.
                || complete.value.html.contains("data-symbolica-marker=")
            {
                return Ok(None);
            }
        }
        if navigation == *base {
            return Ok(None);
        }
        // A subtree that fits by itself can still exhaust the enclosing page's
        // budget. Certify the actual in-place expansion using the existing
        // renderer limits, and keep that render in the ordinary page cache.
        let candidate = self.main_page(py, &navigation, 0)?;
        let p = &navigation.position;
        if target.path == p.path {
            if candidate.value.start != 0 || candidate.value.end != total {
                return Ok(None);
            }
        }
        if candidate
            .value
            .markers
            .iter()
            .any(|marker| marker.path.starts_with(&target.path))
            || candidate
                .value
                .html
                .matches("data-symbolica-marker=")
                .count()
                > candidate.value.markers.len()
        {
            return Ok(None);
        }
        let ancestors = candidate
            .value
            .markers
            .iter()
            .filter(|marker| {
                marker.path.len() < target.path.len() && target.path.starts_with(&marker.path)
            })
            .collect::<Vec<_>>();
        if !ancestors.is_empty() {
            let before = &current;
            // Providers own path semantics: a matrix's child ID is a flattened
            // cell index, while its page offsets count rows. An existing tail
            // is harmless only when the target was directly visible before
            // expansion and that tail has not grown to hide earlier items.
            // The page's own omitted suffix also follows a target whose item
            // the expansion added to the page.
            let page = &navigation.position.path;
            let follows = |marker: &&MathMLMarker| {
                marker.path == *page && matches!(item, Item::At(item) if marker.start > item)
            };
            if !(before
                .value
                .markers
                .iter()
                .any(|marker| marker.path == target.path)
                || ancestors.iter().all(follows))
                || ancestors.iter().any(|after| {
                    !before
                        .value
                        .markers
                        .iter()
                        .any(|before| before.path == after.path && before.start <= after.start)
                })
            {
                return Ok(None);
            }
        }
        Ok(Some(navigation))
    }

    fn action(&mut self, py: Python<'_>, message: &Bound<'_, PyDict>) -> PyResult<Py<PyDict>> {
        let action: Option<String> = message
            .get_item("action")?
            .map(|v| v.extract())
            .transpose()?;
        // Navigation acts on the page that the frontend shows. Do not adopt
        // a larger automatic preview while resolving its target.
        if matches!(
            action.as_deref(),
            Some(
                "next"
                    | "previous"
                    | "size"
                    | "expand"
                    | "expand_all"
                    | "collapse"
                    | "open"
                    | "back"
            )
        ) {
            self.navigation.automatic_product_preview = false;
        }
        if Self::context(message)?.is_none() {
            self.prepare_automatic_preview(py)?;
        }
        let navigation = self.navigation.clone();
        let page = self.selected(py, message, &navigation)?;
        match action.as_deref() {
            Some("next") => {
                if let Some(next) = page.next {
                    let p = &mut self.navigation.position;
                    p.previous.push(p.start);
                    p.start = next;
                }
            }
            Some("previous") => {
                if let Some(previous) = self.navigation.position.previous.pop() {
                    self.navigation.position.start = previous;
                }
            }
            Some("size") => {
                let size = size(message, "value", self.navigation.position.size)?;
                let p = &mut self.navigation.position;
                p.size = size;
                p.compact_size = size;
                p.start = 0;
                p.previous.clear();
            }
            Some("expand") => {
                let target = Self::target(&page, message)?;
                let size = size(message, "size", navigation.position.size)?;
                if let Some(navigation) = self.expanded(py, &navigation, &target, size)? {
                    self.navigation = navigation;
                }
            }
            Some("expand_all") => {
                let target = Self::target(&page, message)?;
                self.navigation = self.show_all(py, &navigation, &target, None)?.ok_or_else(
                    || {
                        invalid(
                            "this subexpression does not fit completely within the display limits",
                        )
                    },
                )?;
            }
            Some("collapse") => {
                if !self.supports_expansion {
                    return Err(invalid("this source does not support in-place expansion"));
                }
                if message.contains("value")? {
                    let target = Self::target(&page, message)?;
                    self.expansion_target(&navigation, &target)?;
                    self.navigation = Self::collapsed(&navigation, &target.path);
                } else {
                    let p = &mut self.navigation.position;
                    p.size = p.compact_size;
                    p.start = 0;
                    p.previous.clear();
                    self.navigation
                        .expanded
                        .retain(|path, _| path.len() <= p.path.len() || !path.starts_with(&p.path));
                }
            }
            Some("open") => {
                let target = Self::target(&page, message)?;
                let size = size(message, "size", self.navigation.position.size)?;
                let start = offset(message, target.start)?;
                self.navigation
                    .parents
                    .push(self.navigation.position.clone());
                self.navigation.position = Position {
                    path: target.path,
                    frame: target.frame,
                    start,
                    previous: if start > 0 { vec![0] } else { Vec::new() },
                    size,
                    compact_size: size,
                };
            }
            Some("back") => {
                if let Some(parent) = self.navigation.parents.pop() {
                    self.navigation.position = parent;
                }
            }
            _ => {}
        }
        self._page(py)
    }

    /// A hover preview or pinned popup of an omission. It describes the main
    /// view that the frontend shows: it neither adopts a larger automatic
    /// preview nor otherwise changes navigation, and its capability probes
    /// all use the same navigation snapshot.
    fn preview(&mut self, py: Python<'_>, message: &Bound<'_, PyDict>) -> PyResult<Py<PyDict>> {
        let navigation = self.navigation.clone();
        let page = self.selected(py, message, &navigation)?;
        let target = Self::target(&page, message)?;
        let popup = message
            .get_item("popup")?
            .map(|v| v.is_truthy())
            .transpose()?
            .unwrap_or(false);
        let shown = navigation.position.size;
        let (start, size) = if popup {
            let start = offset(message, target.start)?;
            (start, size(message, "size", shown)?)
        } else {
            (target.start, shown.min(5))
        };
        let pages = self.pages(py, &target.path, &target.frame, start, size, &[])?;
        let dict = pages.to_dict(py)?;
        // Collapse must change the main view, as Show more must: in a popup,
        // never offer it for a part that the main page does not show.
        let can_collapse = self.can_collapse_target(&navigation, &target.path)
            && (!popup || matches!(self.collapse_changes(py, &navigation, &target), Ok(true)));
        dict.set_item("can_collapse", can_collapse)?;
        dict.set_item(
            "can_show_all",
            popup
                && self.supports_expansion
                && self
                    .show_all(py, &navigation, &target, Some(pages.main.value.total))
                    .ok()
                    .flatten()
                    .is_some(),
        )?;
        // Show more must change the main view: never offer it for a part that
        // the page cannot reach, nor once neither its item limit nor its
        // budget can reveal more. Show more requests the popup's page size.
        // Hover previews have no controls: keep them to the cheap item limit
        // rather than certifying with another render.
        let can_expand = if popup {
            let expand = self::size(message, "size", shown).unwrap_or(shown);
            matches!(self.expanded(py, &navigation, &target, expand), Ok(Some(_)))
        } else {
            let p = &navigation.position;
            let shown = if target.path == p.path {
                p.size
            } else {
                target
                    .start
                    .max(*navigation.expanded.get(&target.path).unwrap_or(&0))
            };
            shown < 500 && self.expansion_target(&navigation, &target).is_ok()
        };
        dict.set_item("can_expand", self.supports_expansion && can_expand)?;
        self.serial += 1;
        let context = format!("preview-{}", self.serial);
        dict.set_item("context", &context)?;
        // Only omission capabilities are retained, never popup HTML or hidden trees.
        self.popups.push_back((
            context,
            Popup {
                main: pages.main.capability(),
                layouts: pages.layouts.iter().map(|p| p.capability()).collect(),
                origin: Self::context(message)?,
                root_path: navigation.position.path.clone(),
                root_start: navigation.position.start,
            },
        ));
        while self.popups.len() > 32 {
            self.popups.pop_front();
        }
        Ok(dict.unbind())
    }

    fn clear_pages(&mut self) {
        self.cache.clear();
        self.cache_bytes = 0;
        self.popups.clear();
        self.last_page = None;
    }

    fn widget_type(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        let base = py.import("anywidget")?.getattr("AnyWidget")?;
        let traits = py.import("traitlets")?;
        let module = super::paging_module(py)?;
        if let Ok(class) = module.getattr("_MathPages") {
            return Ok(class);
        }
        // Use the widget's Python metaclass through PyO3; no Python source is evaluated.
        let attributes = PyDict::new(py);
        attributes.set_item("__module__", "_symbolica_paging")?;
        attributes.set_item("_esm", include_str!("paging.js"))?;
        let metadata = PyDict::new(py);
        metadata.set_item("sync", true)?;
        for name in ["page", "preview"] {
            let field = traits
                .getattr("Dict")?
                .call0()?
                .call_method("tag", (), Some(&metadata))?;
            attributes.set_item(name, field)?;
        }
        let class =
            py.import("builtins")?
                .getattr("type")?
                .call1(("MathPages", (base,), attributes))?;
        module.setattr("_MathPages", &class)?;
        Ok(class)
    }

    fn close_widget(slf: &Py<Self>, py: Python<'_>) -> PyResult<()> {
        let widget = slf.borrow_mut(py).widget.take();
        if let Some(widget) = widget {
            let kwargs = PyDict::new(py);
            kwargs.set_item("remove", true)?;
            // Release the Rust borrow before calling framework code or callbacks.
            widget.call_method(
                py,
                "on_msg",
                (slf.getattr(py, "_on_message")?,),
                Some(&kwargs),
            )?;
            widget.call_method0(py, "close")?;
        }
        Ok(())
    }
}

#[pymethods]
impl PythonMathMLViewer {
    #[new]
    #[pyo3(signature = (source, page_size=25, *, layout_count=1, supports_expansion=false, font_size=None, _automatic_product_preview=false))]
    fn new(
        py: Python<'_>,
        source: Py<PyAny>,
        #[pyo3(from_py_with=page_size)] page_size: usize,
        #[pyo3(from_py_with=layout_count)] layout_count: usize,
        supports_expansion: bool,
        font_size: Option<f64>,
        _automatic_product_preview: bool,
    ) -> PyResult<Self> {
        if !source.bind(py).is_instance_of::<NativePageSource>()
            && !source
                .bind(py)
                .getattr("page")
                .map(|p| p.is_callable())
                .unwrap_or(false)
        {
            return Err(PyTypeError::new_err(
                "source must implement page(path, start, size, layout, expansions)",
            ));
        }
        if !(1..=500).contains(&page_size) {
            return Err(invalid("page_size must be between 1 and 500"));
        }
        if !(1..=8).contains(&layout_count) {
            return Err(invalid("layout_count must be between 1 and 8"));
        }
        let font_size = super::font_size(font_size)?;
        Ok(Self {
            source: Some(source),
            layout_count,
            supports_expansion,
            font_size,
            navigation: Navigation {
                position: Position {
                    size: page_size,
                    compact_size: page_size,
                    ..Position::default()
                },
                parents: Vec::new(),
                expanded: BTreeMap::new(),
                automatic_product_preview: _automatic_product_preview,
            },
            cache: VecDeque::new(),
            cache_bytes: 0,
            popups: VecDeque::new(),
            serial: 0,
            views: HashSet::new(),
            last_page: None,
            widget: None,
            marimo_widgets: None,
        })
    }

    #[getter]
    fn _widget(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.widget.as_ref().map(|widget| widget.clone_ref(py))
    }

    fn _get_widget(slf: Py<Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if let Some(widget) = &slf.borrow(py).widget {
            return Ok(widget.clone_ref(py));
        }
        let class = Self::widget_type(py)?;
        let page = slf.borrow_mut(py)._page(py)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("page", page)?;
        let widget = class.call((), Some(&kwargs))?.unbind();
        widget.call_method1(py, "on_msg", (slf.getattr(py, "_on_message")?,))?;
        slf.borrow_mut(py).widget = Some(widget.clone_ref(py));
        Ok(widget)
    }

    fn _on_message(
        slf: Py<Self>,
        py: Python<'_>,
        widget: &Bound<'_, PyAny>,
        content: &Bound<'_, PyDict>,
        _buffers: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let response = slf.borrow_mut(py)._message(py, content)?;
        if let Some((field, value)) = response {
            if field.is_empty() {
                Self::close_widget(&slf, py)?;
            } else {
                widget.setattr(field, value)?;
            }
        }
        Ok(())
    }

    /// Release the retained source, widget and bounded caches.
    fn close(slf: Py<Self>, py: Python<'_>) -> PyResult<()> {
        Self::close_widget(&slf, py)?;
        let widgets = slf.borrow_mut(py).marimo_widgets.take();
        if let Some(widgets) = widgets {
            while let Some(widget) = widgets.bind(py).pop() {
                widget.call_method0("close")?;
            }
        }
        slf.borrow_mut(py)._close();
        Ok(())
    }

    /// Return the bounded initial page and responsive layout alternatives.
    /// This is ordinary Python data suitable for JSON transport to a frontend.
    fn page(&mut self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        self._page(py)
    }

    /// Process a frontend request without a widget connection.
    /// Returns (field, payload), or None when no update is needed. An empty
    /// field acknowledges disposal. Pass responses to the JavaScript mount.
    fn handle_message(
        &mut self,
        py: Python<'_>,
        message: &Bound<'_, PyDict>,
    ) -> PyResult<Option<(String, Py<PyDict>)>> {
        self._message(py, message)
    }

    /// Return the pager ES module, including its dependency-free mount() API.
    /// Existing notebook adapters use the same module's default render export.
    #[staticmethod]
    fn javascript() -> &'static str {
        include_str!("paging.js")
    }

    #[pyo3(signature = (include=None, exclude=None))]
    fn _repr_mimebundle_(
        slf: Py<Self>,
        py: Python<'_>,
        include: Option<Vec<String>>,
        exclude: Option<Vec<String>>,
    ) -> PyResult<Py<PyDict>> {
        let wanted = |mime: &str| {
            include.as_ref().is_none_or(|v| v.iter().any(|s| s == mime))
                && !exclude
                    .as_ref()
                    .is_some_and(|v| v.iter().any(|s| s == mime))
        };
        let result = PyDict::new(py);
        if wanted("text/plain") {
            result.set_item("text/plain", slf.borrow(py).__repr__())?;
        }
        if wanted("text/html") {
            result.set_item("text/html", slf.borrow_mut(py)._repr_html_(py)?)?;
        }
        if wanted("application/vnd.jupyter.widget-view+json") {
            let bundle = (|| -> PyResult<Py<PyAny>> {
                let widget = Self::_get_widget(slf.clone_ref(py), py)?;
                let kwargs = PyDict::new(py);
                kwargs.set_item("include", &include)?;
                kwargs.set_item("exclude", &exclude)?;
                widget.call_method(py, "_repr_mimebundle_", (), Some(&kwargs))
            })();
            match bundle {
                Ok(bundle) if !bundle.is_none(py) => {
                    let value = bundle.bind(py);
                    let data = if value.is_instance_of::<PyTuple>() {
                        value.get_item(0)?
                    } else {
                        value.clone()
                    };
                    for (key, value) in data.cast::<PyDict>()?.iter() {
                        if wanted(&key.extract::<String>()?) {
                            result.set_item(key, value)?;
                        }
                    }
                    if wanted("text/plain") {
                        result.set_item("text/plain", slf.borrow(py).__repr__())?;
                    }
                }
                Ok(_) => {}
                Err(error) if error.is_instance_of::<PyImportError>(py) => {}
                Err(error) => return Err(error),
            }
        }
        Ok(result.unbind())
    }

    fn _display_(slf: Py<Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let module = super::paging_module(py)?;
        if !module.hasattr("_display_marimo")? {
            py.run(
                pyo3::ffi::c_str!(include_str!("paging_marimo.py")),
                Some(&module.dict()),
                None,
            )?;
        }
        let widgets = slf
            .borrow_mut(py)
            .marimo_widgets
            .get_or_insert(PySet::empty(py)?.unbind())
            .clone_ref(py);
        module
            .call_method1("_display_marimo", (slf, widgets))
            .map(Bound::unbind)
    }

    fn _page(&mut self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let dict = self.current(py)?.to_dict(py)?;
        dict.set_item("previous", !self.navigation.position.previous.is_empty())?;
        dict.set_item("back", !self.navigation.parents.is_empty())?;
        dict.set_item("page_size", self.navigation.position.size)?;
        dict.set_item("supports_expansion", self.supports_expansion)?;
        dict.set_item("can_collapse", self.can_collapse())?;
        dict.set_item("font_size", super::resolved_font_size(self.font_size))?;
        self.last_page = Some(dict.clone().unbind());
        Ok(dict.unbind())
    }

    fn _render_page(&mut self, py: Python<'_>, layout: usize) -> PyResult<Py<PyDict>> {
        self.current_page(py, layout)?
            .to_dict(py)
            .map(Bound::unbind)
    }

    fn _selected_page(
        &mut self,
        py: Python<'_>,
        message: &Bound<'_, PyDict>,
    ) -> PyResult<Py<PyDict>> {
        let layout = if Self::context(message)?.is_some() {
            let navigation = self.navigation.clone();
            self.selected(py, message, &navigation)?.layout
        } else {
            Self::requested_layout(message)?
        };
        if layout == 0 {
            return self._page(py);
        }
        self.selected_current_page(py, layout)?
            .to_dict(py)
            .map(Bound::unbind)
    }

    fn _action(&mut self, py: Python<'_>, message: &Bound<'_, PyDict>) -> PyResult<Py<PyDict>> {
        let state = self.navigation.clone();
        let result = self.action(py, message);
        if result.is_err() {
            self.navigation = state;
        }
        result
    }

    /// Return (trait name, payload); an empty trait name requests widget disposal.
    fn _message(
        &mut self,
        py: Python<'_>,
        message: &Bound<'_, PyDict>,
    ) -> PyResult<Option<(String, Py<PyDict>)>> {
        let action: Option<String> = message
            .get_item("action")?
            .map(|v| v.extract())
            .transpose()?;
        if action.as_deref() == Some("preview") {
            let result = match self.preview(py, message) {
                Ok(page) => page,
                Err(error) => {
                    let page = PyDict::new(py);
                    page.set_item(
                        "error",
                        error
                            .value(py)
                            .to_string()
                            .chars()
                            .take(1024)
                            .collect::<String>(),
                    )?;
                    page.unbind()
                }
            };
            result.bind(py).set_item(
                "request",
                message
                    .get_item("request")?
                    .unwrap_or_else(|| py.None().into_bound(py)),
            )?;
            return Ok(Some(("preview".into(), result)));
        }
        if action.as_deref() == Some("dispose") {
            let view = message
                .get_item("view")?
                .map(|v| v.extract::<String>())
                .transpose()?
                .unwrap_or_default();
            self.views.remove(&view);
            if self.views.is_empty() {
                self.clear_pages();
                return Ok(Some((String::new(), PyDict::new(py).unbind())));
            }
            return Ok(None);
        }
        if action.as_deref() == Some("attach") {
            let view = message
                .get_item("view")?
                .map(|v| v.extract::<String>())
                .transpose()?
                .unwrap_or_default();
            self.views.insert(view);
        }
        match self._action(py, message) {
            Ok(page) => Ok(Some(("page".into(), page))),
            Err(error) => {
                // Keep the last valid page; never call a failing provider again to report its error.
                let page = match &self.last_page {
                    Some(page) => page.bind(py).copy()?,
                    None => PyDict::new(py),
                };
                page.set_item(
                    "error",
                    error
                        .value(py)
                        .to_string()
                        .chars()
                        .take(1024)
                        .collect::<String>(),
                )?;
                Ok(Some(("page".into(), page.unbind())))
            }
        }
    }

    fn _clear_cache(&mut self) {
        self.clear_pages();
    }

    fn _close(&mut self) {
        self.source = None;
        self.clear_pages();
        self.views.clear();
        self.navigation.parents.clear();
        self.navigation.expanded.clear();
        self.navigation.position.previous.clear();
    }

    fn _repr_html_(&mut self, py: Python<'_>) -> PyResult<String> {
        let current = self.current_page(py, 0)?;
        let page = &current.value;
        let html = super::scrollable_html(&page.html, self.font_size);
        if page.start == 0 && page.end == page.total && page.markers.is_empty() {
            return Ok(html);
        }
        Ok(format!(
            "<div>{}<p>Expression preview · items {}–{} of {}. Numbered markers identify omitted subexpressions. Navigate in a live marimo notebook or in Jupyter with symbolica[notebook].</p></div>",
            html,
            page.start + 1,
            page.end,
            page.total
        ))
    }

    fn __repr__(&self) -> &'static str {
        "MathML viewer (use a live notebook to navigate)"
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(source) = &self.source {
            visit.call(source)?;
        }
        if let Some(page) = &self.last_page {
            visit.call(page)?;
        }
        if let Some(widget) = &self.widget {
            visit.call(widget)?;
        }
        if let Some(widgets) = &self.marimo_widgets {
            visit.call(widgets)?;
        }
        Ok(())
    }
    fn __clear__(&mut self) {
        self.widget = None;
        self.marimo_widgets = None;
        self._close();
    }
}
