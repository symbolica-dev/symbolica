//! Kernel-side MathML paged expression viewer implementing the shared `paging.js` protocol.

use std::{
    collections::{BTreeMap, HashSet, VecDeque},
    ffi::{CString, c_char},
    sync::{Arc, Mutex, OnceLock},
};

use self_cell::self_cell;
use serde_json::{Map, Value, json};
use symbolica::{
    atom::{Atom, AtomView},
    prelude::{AtomField, IntegerRing, Matrix, MultivariatePolynomial, RationalPolynomial, RationalPolynomialField, Series, Zp64},
    printer::{
        Printable, Render, RenderOptions, RenderSession,
        mathml::{MathMlCursorCache, MathMlExpansion, MathMlLayout, MathMlPageOptions},
    },
};

use crate::{
    NAMESPACE,
    algebra_ext::{SymFFMatrix, SymFFPoly, SymFFRatPoly, SymMatrix, SymRatPoly, SymSeries},
    atom::{SymAtom, atom},
    ffi::{Result, borrow, clear, failed, free, guard, invalid, text, write, write_handle, write_string},
    poly::{Polynomial, SymPoly},
};

const PAGING_JS: &str = include_str!("../../../../src/api/python/display/paging.js");

self_cell!(
    struct CachedAtom {
        owner: Atom,
        #[covariant]
        dependent: MathMlCursorCache,
    }
);

enum ViewerSource {
    Atom(CachedAtom),
    Poly(Polynomial),
    FFPoly(MultivariatePolynomial<Zp64, u16>),
    RatPoly(RationalPolynomial<IntegerRing, u16>),
    FFRatPoly(RationalPolynomial<Zp64, u16>),
    Series(Series<AtomField>),
    Matrix(Matrix<RationalPolynomialField<IntegerRing, u16>>),
    FFMatrix(Matrix<Zp64>),
}

#[derive(Clone)]
struct Marker {
    path: Vec<usize>,
    label: String,
    start: usize,
}

#[derive(Clone)]
struct Page {
    html: String,
    start: usize,
    end: usize,
    total: usize,
    kind: String,
    unit: String,
    markers: Vec<Marker>,
    ids: Vec<usize>,
    layout: usize,
}

impl Page {
    fn to_json(&self) -> Value {
        let mut obj = Map::new();
        obj.insert("html".into(), Value::String(self.html.clone()));
        obj.insert("start".into(), json!(self.start));
        obj.insert("end".into(), json!(self.end));
        obj.insert("total".into(), json!(self.total));
        obj.insert(
            "next".into(),
            if self.end < self.total {
                json!(self.end)
            } else {
                Value::Null
            },
        );
        obj.insert("kind".into(), Value::String(self.kind.clone()));
        obj.insert("unit".into(), Value::String(self.unit.clone()));
        obj.insert("layout".into(), json!(self.layout));
        obj.insert(
            "markers".into(),
            json!(
                self.markers
                    .iter()
                    .map(|m| (&m.path, &m.label))
                    .collect::<Vec<_>>()
            ),
        );
        obj.insert("marker_ids".into(), json!(self.ids));
        obj.insert(
            "marker_starts".into(),
            json!(self.markers.iter().map(|m| m.start).collect::<Vec<_>>()),
        );
        Value::Object(obj)
    }

    fn capability(&self) -> Capability {
        Capability {
            markers: self.markers.clone(),
            layout: self.layout,
            next: (self.end < self.total).then_some(self.end),
        }
    }
}

struct Pages {
    main: Arc<Page>,
    layouts: Vec<Arc<Page>>,
}

impl Pages {
    fn to_json_map(&self) -> Map<String, Value> {
        let mut map = match self.main.to_json() {
            Value::Object(m) => m,
            _ => unreachable!(),
        };
        map.insert(
            "layouts".into(),
            Value::Array(self.layouts.iter().map(|p| p.to_json()).collect()),
        );
        map
    }
}

#[derive(Clone)]
struct Capability {
    markers: Vec<Marker>,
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

#[derive(Clone, PartialEq, Eq)]
struct Position {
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
}

#[derive(Clone, PartialEq, Eq)]
struct CacheKey {
    path: Vec<usize>,
    start: usize,
    size: usize,
    layout: usize,
    expansions: Vec<(Vec<usize>, usize)>,
}

struct ViewerInner {
    source: Option<ViewerSource>,
    options: RenderOptions,
    layout_count: usize,
    font_size: Option<f64>,
    navigation: Navigation,
    cache: VecDeque<(CacheKey, Arc<Page>, usize)>,
    cache_bytes: usize,
    popups: VecDeque<(String, Popup)>,
    views: HashSet<String>,
    serial: u64,
    last_page: Option<Map<String, Value>>,
}

/// Thread-safe handle for an interactive MathML paged expression viewer.
pub struct SymViewer(Mutex<ViewerInner>);

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<SymViewer>();
};

fn default_mathml_options() -> RenderOptions {
    RenderOptions::mathml()
        .hide_namespace(NAMESPACE)
        .max_terms(Some(100))
}

fn render_structured_page<T>(
    options: &RenderOptions,
    value: &T,
    path: &[usize],
    page_opts: &MathMlPageOptions<'_>,
    kind: &str,
    unit: &str,
) -> Result<Page>
where
    T: for<'r> Printable<RenderSession<'r, std::convert::Infallible>>,
{
    let page = Render::new(options.clone())
        .mathml_page_at(value, path, page_opts)
        .map_err(|e| failed(e.to_string()))?
        .ok_or_else(|| invalid("Unknown algebraic subexpression"))?;
    let markers: Vec<Marker> = page
        .markers
        .iter()
        .map(|h| {
            let mut full = path.to_vec();
            full.extend(&h.path);
            Marker {
                path: full,
                label: h.label.clone(),
                start: h.start,
            }
        })
        .collect();
    let ids = (0..markers.len()).collect();
    Ok(Page {
        html: page.html(),
        start: page.start,
        end: page.end,
        total: page.total,
        kind: kind.into(),
        unit: unit.into(),
        markers,
        ids,
        layout: 0,
    })
}

fn json_usize(v: &Value, msg: &str) -> Result<usize> {
    v.as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| invalid(msg))
}

fn json_path(v: &Value) -> Result<Vec<usize>> {
    let arr = v
        .as_array()
        .ok_or_else(|| invalid("omission paths must contain nonnegative integers"))?;
    arr.iter()
        .map(|item| json_usize(item, "omission paths must contain nonnegative integers"))
        .collect()
}

fn json_size(msg: &Map<String, Value>, key: &str, default: usize) -> Result<usize> {
    let value = match msg.get(key) {
        Some(v) if !v.is_null() => json_usize(v, "page_size must be between 1 and 500")?,
        _ => default,
    };
    if !(1..=500).contains(&value) {
        return Err(invalid("page_size must be between 1 and 500"));
    }
    Ok(value)
}

fn json_offset(msg: &Map<String, Value>, default: usize) -> Result<usize> {
    let value = match msg.get("start") {
        Some(v) if !v.is_null() => json_usize(v, "Invalid preview offset")?,
        _ => default,
    };
    if (value as u128) >= (1u128 << 63) {
        return Err(invalid("Invalid preview offset"));
    }
    Ok(value)
}

fn json_context(msg: &Map<String, Value>) -> Result<Option<String>> {
    match msg.get("context") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        _ => Err(invalid("Unknown or expired popup")),
    }
}

fn json_layout(msg: &Map<String, Value>) -> Result<usize> {
    match msg.get("layout") {
        None | Some(Value::Null) => Ok(0),
        Some(v) => json_usize(v, "Unknown layout"),
    }
}

impl ViewerInner {
    fn new(source: ViewerSource, page_size: usize, font_size: Option<f64>) -> Result<Self> {
        if !(1..=500).contains(&page_size) {
            return Err(invalid("page_size must be between 1 and 500"));
        }
        if let Some(fs) = font_size
            && !(1.0..=1000.0).contains(&fs)
        {
            return Err(invalid("font_size must be between 1 and 1000 pixels"));
        }
        let layout_count = match source {
            ViewerSource::Atom(_) => MathMlLayout::COUNT,
            _ => 1,
        };
        Ok(Self {
            source: Some(source),
            options: default_mathml_options(),
            layout_count,
            font_size,
            navigation: Navigation {
                position: Position {
                    path: Vec::new(),
                    start: 0,
                    previous: Vec::new(),
                    size: page_size,
                    compact_size: page_size,
                },
                parents: Vec::new(),
                expanded: BTreeMap::new(),
            },
            cache: VecDeque::new(),
            cache_bytes: 0,
            popups: VecDeque::new(),
            views: HashSet::new(),
            serial: 0,
            last_page: None,
        })
    }

    fn source_page(
        &mut self,
        path: &[usize],
        start: usize,
        size: usize,
        layout: usize,
        expansions: &[(Vec<usize>, usize)],
    ) -> Result<Arc<Page>> {
        let key = CacheKey {
            path: path.to_vec(),
            start,
            size,
            layout,
            expansions: expansions.to_vec(),
        };
        if let Some(idx) = self.cache.iter().position(|(k, _, _)| k == &key) {
            let entry = self.cache.remove(idx).unwrap();
            let page = entry.1.clone();
            self.cache.push_back(entry);
            return Ok(page);
        }

        let source = self
            .source
            .as_ref()
            .ok_or_else(|| failed("This expression viewer is closed"))?;
        let native_exp: Vec<MathMlExpansion> = expansions
            .iter()
            .map(|(p, c)| MathMlExpansion::new(p.clone(), *c))
            .collect();

        let rendered = match source {
            ViewerSource::Atom(cached) => {
                let ml_layout = MathMlLayout::new(layout)
                    .ok_or_else(|| invalid("Unknown layout"))?;
                let cursors = cached.borrow_dependent();
                let target = cursors
                    .locate(path)
                    .ok_or_else(|| invalid("Unknown subexpression"))?;
                let page = Render::new(self.options.clone())
                    .mathml_page_cached(
                        target,
                        &MathMlPageOptions::new()
                            .start(start)
                            .limit(size)
                            .layout(ml_layout)
                            .expansions(&native_exp),
                        cursors,
                    )
                    .map_err(|_| failed("MathML rendering aborted"))?;
                let (kind, unit) = match target {
                    AtomView::Fun(_) if page.opaque => ("Function", "expressions"),
                    AtomView::Add(_) => ("Sum", "terms"),
                    AtomView::Mul(_) => ("Product", "factors"),
                    AtomView::Fun(_) => ("Function", "arguments"),
                    AtomView::Pow(_) => ("Power", "expressions"),
                    _ => ("Value", "expressions"),
                };
                let markers: Vec<Marker> = page
                    .markers
                    .iter()
                    .filter(|h| !h.path.is_empty() || h.start != 0)
                    .map(|h| {
                        let mut full = path.to_vec();
                        full.extend(&h.path);
                        Marker {
                            path: full,
                            label: h.label.clone(),
                            start: h.start,
                        }
                    })
                    .collect();
                let ids = (0..markers.len()).collect();
                Page {
                    html: page.html(),
                    start: page.start,
                    end: page.end,
                    total: page.total,
                    kind: kind.into(),
                    unit: unit.into(),
                    markers,
                    ids,
                    layout,
                }
            }
            other => {
                if layout != 0 {
                    return Err(invalid("Unknown layout"));
                }
                let page_opts = MathMlPageOptions::new()
                    .start(start)
                    .limit(size)
                    .expansions(&native_exp);
                match other {
                    ViewerSource::Poly(p) => render_structured_page(
                        &self.options,
                        p,
                        path,
                        &page_opts,
                        "Polynomial",
                        "terms",
                    )?,
                    ViewerSource::FFPoly(p) => render_structured_page(
                        &self.options,
                        p,
                        path,
                        &page_opts,
                        "Polynomial",
                        "terms",
                    )?,
                    ViewerSource::RatPoly(p) => render_structured_page(
                        &self.options,
                        p,
                        path,
                        &page_opts,
                        "Rational polynomial",
                        "terms",
                    )?,
                    ViewerSource::FFRatPoly(p) => render_structured_page(
                        &self.options,
                        p,
                        path,
                        &page_opts,
                        "Rational polynomial",
                        "terms",
                    )?,
                    ViewerSource::Series(s) => render_structured_page(
                        &self.options,
                        s,
                        path,
                        &page_opts,
                        "Series",
                        "terms",
                    )?,
                    ViewerSource::Matrix(m) => render_structured_page(
                        &self.options,
                        m,
                        path,
                        &page_opts,
                        "Matrix",
                        "rows",
                    )?,
                    ViewerSource::FFMatrix(m) => render_structured_page(
                        &self.options,
                        m,
                        path,
                        &page_opts,
                        "Matrix",
                        "rows",
                    )?,
                    ViewerSource::Atom(_) => unreachable!(),
                }
            }
        };

        let page = Arc::new(rendered);
        let bytes = page.html.len() + page.markers.len() * 96 + 128;
        self.cache_bytes += bytes;
        self.cache.push_back((key, page.clone(), bytes));
        while self.cache.len() > 24 || self.cache_bytes > 2 * 1024 * 1024 {
            if let Some((_, _, b)) = self.cache.pop_front() {
                self.cache_bytes = self.cache_bytes.saturating_sub(b);
            }
        }
        Ok(page)
    }

    fn pages(
        &mut self,
        path: &[usize],
        start: usize,
        size: usize,
        expansions: &[(Vec<usize>, usize)],
    ) -> Result<Pages> {
        let main = self.source_page(path, start, size, 0, expansions)?;
        let mut layouts = Vec::new();
        for layout in 1..self.layout_count {
            let candidate = self.source_page(path, start, size, layout, expansions)?;
            let prev = layouts.last().unwrap_or(&main);
            if candidate.html != prev.html {
                layouts.push(candidate);
            }
        }
        Ok(Pages { main, layouts })
    }

    fn expansions(&self) -> Vec<(Vec<usize>, usize)> {
        Self::nav_expansions(&self.navigation)
    }

    fn nav_expansions(nav: &Navigation) -> Vec<(Vec<usize>, usize)> {
        let prefix = &nav.position.path;
        nav.expanded
            .iter()
            .filter(|(path, _)| path.len() > prefix.len() && path.starts_with(prefix))
            .map(|(path, count)| (path[prefix.len()..].to_vec(), *count))
            .collect()
    }

    fn can_collapse_target(&self, target: &[usize]) -> bool {
        let p = &self.navigation.position;
        (target == p.path && p.size > p.compact_size)
            || self
                .navigation
                .expanded
                .keys()
                .any(|path| path.len() > p.path.len() && path.starts_with(target))
    }

    fn current_page_map(&mut self) -> Result<Map<String, Value>> {
        let p = self.navigation.position.clone();
        let exps = self.expansions();
        let mut map = self.pages(&p.path, p.start, p.size, &exps)?.to_json_map();
        map.insert("previous".into(), json!(!self.navigation.position.previous.is_empty()));
        map.insert("back".into(), json!(!self.navigation.parents.is_empty()));
        map.insert("page_size".into(), json!(self.navigation.position.size));
        map.insert("supports_expansion".into(), json!(true));
        map.insert("can_collapse".into(), json!(self.can_collapse_target(&p.path)));
        map.insert(
            "font_size".into(),
            self.font_size.map_or(Value::Null, |fs| json!(fs)),
        );
        self.last_page = Some(map.clone());
        Ok(map)
    }

    fn selected(&mut self, msg: &Map<String, Value>) -> Result<Capability> {
        let layout = json_layout(msg)?;
        if let Some(context) = json_context(msg)? {
            let idx = self
                .popups
                .iter()
                .position(|(name, _)| name == &context)
                .ok_or_else(|| invalid("Unknown or expired popup"))?;
            let popup = &self.popups[idx].1;
            if popup.root_path != self.navigation.position.path
                || popup.root_start != self.navigation.position.start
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

            let mut cur = Some(context);
            let mut seen = HashSet::new();
            while let Some(c) = cur {
                if !seen.insert(c.clone()) {
                    break;
                }
                let Some(i) = self.popups.iter().position(|(name, _)| name == &c) else {
                    break;
                };
                let entry = self.popups.remove(i).unwrap();
                cur = entry.1.origin.clone();
                self.popups.push_back(entry);
            }
            Ok(selected)
        } else {
            if layout >= self.layout_count {
                return Err(invalid("Unknown layout"));
            }
            let p = self.navigation.position.clone();
            let exps = self.expansions();
            Ok(self.source_page(&p.path, p.start, p.size, layout, &exps)?.capability())
        }
    }

    fn target(cap: &Capability, msg: &Map<String, Value>) -> Result<Marker> {
        let requested = json_path(
            msg.get("value")
                .ok_or_else(|| invalid("Missing target value"))?,
        )?;
        cap.markers
            .iter()
            .find(|m| m.path == requested)
            .cloned()
            .ok_or_else(|| invalid("Unknown subexpression"))
    }

    fn show_all(&mut self, target: &Marker, total: Option<usize>) -> Result<Option<Navigation>> {
        let prefix = &self.navigation.position.path;
        if !target.path.starts_with(prefix) || target.path.len() - prefix.len() >= 64 {
            return Ok(None);
        }
        let total = match total {
            Some(t) => t,
            None => self.source_page(&target.path, 0, 1, 0, &[])?.total,
        };
        if !(1..=500).contains(&total) {
            return Ok(None);
        }
        let mut nav = self.navigation.clone();
        if target.path == nav.position.path {
            nav.position.start = 0;
            nav.position.previous.clear();
            nav.position.size = 500;
        } else {
            nav.expanded.insert(target.path.clone(), 500);
            let complete = self.source_page(&target.path, 0, 500, 0, &[])?;
            if complete.start != 0
                || complete.end != total
                || !complete.markers.is_empty()
                || complete.html.contains("data-symbolica-marker=")
            {
                return Ok(None);
            }
        }
        if nav == self.navigation {
            return Ok(None);
        }
        let p = &nav.position;
        let cand = self.source_page(&p.path, p.start, p.size, 0, &Self::nav_expansions(&nav))?;
        if target.path == p.path && (cand.start != 0 || cand.end != total) {
            return Ok(None);
        }
        if cand.markers.iter().any(|m| m.path.starts_with(&target.path)) {
            return Ok(None);
        }
        Ok(Some(nav))
    }

    fn preview(&mut self, msg: &Map<String, Value>) -> Result<Map<String, Value>> {
        let cap = self.selected(msg)?;
        let target = Self::target(&cap, msg)?;
        let popup = msg.get("popup").and_then(Value::as_bool).unwrap_or(false);
        let (start, size) = if popup {
            (
                json_offset(msg, target.start)?,
                json_size(msg, "size", self.navigation.position.size)?,
            )
        } else {
            (target.start, self.navigation.position.size.min(5))
        };
        let pages = self.pages(&target.path, start, size, &[])?;
        let mut map = pages.to_json_map();
        map.insert(
            "can_collapse".into(),
            json!(self.can_collapse_target(&target.path)),
        );
        let can_show = popup
            && self
                .show_all(&target, Some(pages.main.total))
                .ok()
                .flatten()
                .is_some();
        map.insert("can_show_all".into(), json!(can_show));
        let p = &self.navigation.position;
        let shown = if target.path == p.path {
            p.size
        } else {
            target
                .start
                .max(*self.navigation.expanded.get(&target.path).unwrap_or(&0))
        };
        map.insert(
            "can_expand".into(),
            json!(shown < 500 && target.path.len().saturating_sub(p.path.len()) < 64),
        );
        self.serial += 1;
        let context = format!("preview-{}", self.serial);
        map.insert("context".into(), Value::String(context.clone()));
        self.popups.push_back((
            context,
            Popup {
                main: pages.main.capability(),
                layouts: pages.layouts.iter().map(|p| p.capability()).collect(),
                origin: json_context(msg)?,
                root_path: self.navigation.position.path.clone(),
                root_start: self.navigation.position.start,
            },
        ));
        while self.popups.len() > 32 {
            self.popups.pop_front();
        }
        Ok(map)
    }

    fn action(&mut self, msg: &Map<String, Value>) -> Result<Map<String, Value>> {
        let saved = self.navigation.clone();
        let res = self.run_action(msg);
        if res.is_err() {
            self.navigation = saved;
        }
        res
    }

    fn run_action(&mut self, msg: &Map<String, Value>) -> Result<Map<String, Value>> {
        let cap = self.selected(msg)?;
        let action = msg.get("action").and_then(Value::as_str);
        match action {
            Some("next") => {
                if let Some(next) = cap.next {
                    let p = &mut self.navigation.position;
                    p.previous.push(p.start);
                    p.start = next;
                }
            }
            Some("previous") => {
                if let Some(prev) = self.navigation.position.previous.pop() {
                    self.navigation.position.start = prev;
                }
            }
            Some("size") => {
                let sz = json_size(msg, "value", self.navigation.position.size)?;
                let p = &mut self.navigation.position;
                p.size = sz;
                p.compact_size = sz;
                p.start = 0;
                p.previous.clear();
            }
            Some("expand") => {
                let target = Self::target(&cap, msg)?;
                let sz = json_size(msg, "size", self.navigation.position.size)?;
                if target.path == self.navigation.position.path {
                    self.navigation.position.size = 500.min(self.navigation.position.size + sz);
                } else {
                    let count = self.navigation.expanded.entry(target.path).or_default();
                    *count = 500.min((*count).max(target.start).saturating_add(sz));
                }
            }
            Some("expand_all") => {
                let target = Self::target(&cap, msg)?;
                self.navigation = self.show_all(&target, None)?.ok_or_else(|| {
                    invalid("this subexpression does not fit completely within the display limits")
                })?;
            }
            Some("collapse") => {
                if msg.contains_key("value") {
                    let target = Self::target(&cap, msg)?;
                    let p = &mut self.navigation.position;
                    if target.path == p.path {
                        p.size = p.compact_size;
                    }
                    self.navigation.expanded.retain(|path, _| {
                        path.len() <= p.path.len() || !path.starts_with(&target.path)
                    });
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
                let target = Self::target(&cap, msg)?;
                let sz = json_size(msg, "size", self.navigation.position.size)?;
                let start = json_offset(msg, target.start)?;
                self.navigation
                    .parents
                    .push(self.navigation.position.clone());
                self.navigation.position = Position {
                    path: target.path,
                    start,
                    previous: if start > 0 { vec![0] } else { Vec::new() },
                    size: sz,
                    compact_size: sz,
                };
            }
            Some("back") => {
                if let Some(parent) = self.navigation.parents.pop() {
                    self.navigation.position = parent;
                }
            }
            _ => {}
        }
        self.current_page_map()
    }

    fn handle_message(&mut self, msg: &Map<String, Value>) -> Value {
        let action = msg.get("action").and_then(Value::as_str);
        if action == Some("preview") {
            let mut map = match self.preview(msg) {
                Ok(m) => m,
                Err(e) => {
                    let mut m = Map::new();
                    m.insert("error".into(), Value::String(e.message));
                    m
                }
            };
            map.insert(
                "request".into(),
                msg.get("request").cloned().unwrap_or(Value::Null),
            );
            return json!(["preview", Value::Object(map)]);
        }
        if action == Some("dispose") {
            let view = msg
                .get("view")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            self.views.remove(&view);
            if self.views.is_empty() {
                self.cache.clear();
                self.cache_bytes = 0;
                self.popups.clear();
                self.last_page = None;
                return json!(["", {}]);
            }
            return Value::Null;
        }
        if action == Some("attach")
            && let Some(view) = msg.get("view").and_then(Value::as_str)
        {
            self.views.insert(view.to_owned());
        }
        match self.action(msg) {
            Ok(page) => json!(["page", Value::Object(page)]),
            Err(e) => {
                let mut page = self.last_page.clone().unwrap_or_default();
                page.insert("error".into(), Value::String(e.message));
                json!(["page", Value::Object(page)])
            }
        }
    }

    fn static_html(&mut self) -> Result<String> {
        let p = self.navigation.position.clone();
        let exps = self.expansions();
        let page = self.source_page(&p.path, p.start, p.size, 0, &exps)?;
        let size_decl = self
            .font_size
            .map(|fs| format!("--symbolica-math-font-size:{fs}px;"))
            .unwrap_or_default();
        let style_attr = if size_decl.is_empty() {
            String::new()
        } else {
            format!(" style=\"{size_decl}\"")
        };
        Ok(format!(
            "<div class=\"symbolica-mathml-block\"{style_attr}>{}</div>",
            page.html
        ))
    }

    fn is_compact(&mut self) -> Result<bool> {
        let p = self.navigation.position.clone();
        let exps = self.expansions();
        let page = self.source_page(&p.path, p.start, p.size, 0, &exps)?;
        Ok(page.start == 0 && page.end == page.total && page.markers.is_empty())
    }
}

/// Static ES module source of Symbolica's shared MathML pager (`paging.js`).
#[unsafe(no_mangle)]
pub extern "C" fn sym_pager_javascript() -> *const c_char {
    static JS: OnceLock<CString> = OnceLock::new();
    JS.get_or_init(|| CString::new(PAGING_JS).expect("paging.js contains no NUL bytes"))
        .as_ptr()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_viewer_from_atom(
    a: *const SymAtom,
    page_size: usize,
    font_size: f64,
    out: *mut *mut SymViewer,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let owned = unsafe { atom(a) }?.clone();
        let cached = CachedAtom::new(owned, |a| MathMlCursorCache::new(a.as_view()));
        let fs = (font_size > 0.0).then_some(font_size);
        let viewer = ViewerInner::new(ViewerSource::Atom(cached), page_size, fs)?;
        unsafe { write_handle(out, SymViewer(Mutex::new(viewer))) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_viewer_from_poly(
    p: *const SymPoly,
    page_size: usize,
    font_size: f64,
    out: *mut *mut SymViewer,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let owned = unsafe { borrow(p) }?.0.clone();
        let fs = (font_size > 0.0).then_some(font_size);
        let viewer = ViewerInner::new(ViewerSource::Poly(owned), page_size, fs)?;
        unsafe { write_handle(out, SymViewer(Mutex::new(viewer))) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_viewer_from_ffpoly(
    p: *const SymFFPoly,
    page_size: usize,
    font_size: f64,
    out: *mut *mut SymViewer,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let owned = unsafe { borrow(p) }?.0.clone();
        let fs = (font_size > 0.0).then_some(font_size);
        let viewer = ViewerInner::new(ViewerSource::FFPoly(owned), page_size, fs)?;
        unsafe { write_handle(out, SymViewer(Mutex::new(viewer))) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_viewer_from_ratpoly(
    p: *const SymRatPoly,
    page_size: usize,
    font_size: f64,
    out: *mut *mut SymViewer,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let owned = unsafe { borrow(p) }?.0.clone();
        let fs = (font_size > 0.0).then_some(font_size);
        let viewer = ViewerInner::new(ViewerSource::RatPoly(owned), page_size, fs)?;
        unsafe { write_handle(out, SymViewer(Mutex::new(viewer))) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_viewer_from_ffratpoly(
    p: *const SymFFRatPoly,
    page_size: usize,
    font_size: f64,
    out: *mut *mut SymViewer,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let owned = unsafe { borrow(p) }?.0.clone();
        let fs = (font_size > 0.0).then_some(font_size);
        let viewer = ViewerInner::new(ViewerSource::FFRatPoly(owned), page_size, fs)?;
        unsafe { write_handle(out, SymViewer(Mutex::new(viewer))) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_viewer_from_series(
    s: *const SymSeries,
    page_size: usize,
    font_size: f64,
    out: *mut *mut SymViewer,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let owned = unsafe { borrow(s) }?.0.clone();
        let fs = (font_size > 0.0).then_some(font_size);
        let viewer = ViewerInner::new(ViewerSource::Series(owned), page_size, fs)?;
        unsafe { write_handle(out, SymViewer(Mutex::new(viewer))) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_viewer_from_matrix(
    m: *const SymMatrix,
    page_size: usize,
    font_size: f64,
    out: *mut *mut SymViewer,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let owned = unsafe { borrow(m) }?.0.clone();
        let fs = (font_size > 0.0).then_some(font_size);
        let viewer = ViewerInner::new(ViewerSource::Matrix(owned), page_size, fs)?;
        unsafe { write_handle(out, SymViewer(Mutex::new(viewer))) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_viewer_from_ffmatrix(
    m: *const SymFFMatrix,
    page_size: usize,
    font_size: f64,
    out: *mut *mut SymViewer,
) -> i32 {
    unsafe { clear(out) };
    guard(|| {
        let owned = unsafe { borrow(m) }?.0.clone();
        let fs = (font_size > 0.0).then_some(font_size);
        let viewer = ViewerInner::new(ViewerSource::FFMatrix(owned), page_size, fs)?;
        unsafe { write_handle(out, SymViewer(Mutex::new(viewer))) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_viewer_free(v: *mut SymViewer) {
    unsafe { free(v) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_viewer_is_compact(v: *const SymViewer, out: *mut i32) -> i32 {
    guard(|| {
        let viewer = unsafe { borrow(v) }?;
        let mut inner = viewer.0.lock().unwrap_or_else(|e| e.into_inner());
        let compact = inner.is_compact()?;
        unsafe { write(out, compact.into()) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_viewer_initial_page(
    v: *const SymViewer,
    out_json: *mut *mut c_char,
) -> i32 {
    unsafe { clear(out_json) };
    guard(|| {
        let viewer = unsafe { borrow(v) }?;
        let mut inner = viewer.0.lock().unwrap_or_else(|e| e.into_inner());
        let map = inner.current_page_map()?;
        let json = serde_json::to_string(&Value::Object(map)).map_err(failed)?;
        unsafe { write_string(out_json, json) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_viewer_handle_message(
    v: *const SymViewer,
    msg_json: *const c_char,
    msg_len: usize,
    out_json: *mut *mut c_char,
) -> i32 {
    unsafe { clear(out_json) };
    guard(|| {
        let viewer = unsafe { borrow(v) }?;
        let raw = unsafe { text(msg_json, msg_len) }?;
        let parsed: Value = serde_json::from_str(raw).map_err(|e| invalid(e.to_string()))?;
        let obj = parsed
            .as_object()
            .ok_or_else(|| invalid("pager message must be a JSON object"))?;
        let mut inner = viewer.0.lock().unwrap_or_else(|e| e.into_inner());
        let resp = inner.handle_message(obj);
        let json = serde_json::to_string(&resp).map_err(failed)?;
        unsafe { write_string(out_json, json) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn sym_viewer_static_html(
    v: *const SymViewer,
    out_html: *mut *mut c_char,
) -> i32 {
    unsafe { clear(out_html) };
    guard(|| {
        let viewer = unsafe { borrow(v) }?;
        let mut inner = viewer.0.lock().unwrap_or_else(|e| e.into_inner());
        let html = inner.static_html()?;
        unsafe { write_string(out_html, html) }
    })
}
