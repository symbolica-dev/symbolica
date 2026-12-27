//! Preview large expressions one page at a time or export complete MathML.
//!
//! Use [`Render::mathml_page`] to choose a range of terms. A [`MathMlPage`]
//! includes markers for parts you can expand. Use [`Render::mathml`] to
//! export the whole value with the same notation.
use super::legacy::{PrintOptions, PrintState};
use super::*;
pub(super) use numerica::printer::mathml::{MATH_CLOSE, MATH_OPEN};
mod compact;
mod export;
pub use export::MathMlLimits;
use export::{ExportBudget, Limit};
mod cursor;
mod fragment;
use fragment::Custom;
pub(crate) use fragment::format_fragment;
mod structured;
use super::notation::{self, Notation};
use cursor::MathMlChildren;
pub use cursor::MathMlCursorCache;
pub use structured::AlgebraicMathMl;

/// The default number of items rendered on one page.
pub const DEFAULT_PAGE_SIZE: usize = 25;
// Bounded alternatives let each notebook view fit locally without kernel traffic.
// Each entry is a (nested item limit, depth limit) pair.
const LAYOUTS: [(usize, usize); 8] = [
    (500, 32),
    (32, 24),
    (16, 20),
    (8, 16),
    (4, 12),
    (2, 8),
    (1, 4),
    (1, 2),
];
const MAX_NODES: usize = 1_000;
const MAX_DEPTH: usize = 32;
pub(super) const MAX_LEAF_BYTES: usize = 4_096;
pub(super) const MAX_TEXT_BYTES: usize = 16_384;
const MIN_BUDGET_PAGES: usize = 4;
const MAX_BUDGET_PAGES: usize = 16;
/// The largest page the notebook viewer transports, including its `<math>` root.
pub(crate) const MAX_PAGE_BYTES: usize = 256 * 1024;
/// The largest JSON encoding of a page and its omission metadata that the
/// notebook viewer transports. Python's encoder escapes every non-ASCII
/// character, so it can be several times larger than the UTF-8 markup.
pub(crate) const MAX_PAGE_JSON: usize = 512 * 1024;
/// The most omissions the notebook viewer transports with a page.
pub(crate) const MAX_MARKERS: usize = 1000;
// The node and text budgets bound the work and the visible content of a page.
// Its transport size is the assembled markup, including tags, paths, fences
// and table rows, and the JSON encoding of that markup and of the omission
// metadata. Loops and descents stop within three quarters of either limit.
// The remaining quarter is hard room for markup assembled after a check, such
// as a final leaf: a completed subtree that would exceed it is replaced by its
// own omission, so a page never exceeds either limit and renders in one pass.
const MAX_MARKUP_BYTES: usize = MAX_PAGE_BYTES / 4 * 3;
const MAX_JSON_BYTES: usize = MAX_PAGE_JSON / 4 * 3;
// Room for the `<math>` root, an enclosing fence or sign, and the page's
// fixed JSON fields, outside the rendered body.
const PAGE_WRAPPER: usize = 2048;
// The page's fixed JSON fields alone: its range, kind, unit and layout.
const PAGE_FIELDS: usize = 512;
// A gated leaf, such as a namespaced name that repeats its 4 KiB name in a
// tooltip, and the JSON encoding of such a leaf of escaped characters.
const LEAF_MARKUP: usize = 2 * MAX_LEAF_BYTES + 512;
const LEAF_JSON: usize = 3 * LEAF_MARKUP;
// Markup that a subtree adds around its children once they are rendered, and
// that it reserves before descending: a path tag, fences, scripts, table
// headers and an ellipsis, as well as at most two omissions, those of a
// rejected child and of its own remaining items.
const LEVEL_MARKUP: usize = 384;
const HOLE_MARKUP: usize = 160;
// The longest label of an omission, as `hole_at` writes it.
const OMISSION_LABEL: &str = "Inspect value exceeds display budget [1000]";
// An omission past the page's markers or its JSON, which has no marker.
const STATIC_OMISSION: &str = "<mtext>⋯</mtext>";
const TAG_MARKUP: usize = "<mrow data-symbolica-path=\"\"></mrow>".len();
// Markup that a loop adds around an item once it has been rendered: the cell
// of a function argument in a table, the row of a term or factor in a wrapped
// sum or product, and the table rows holding those.
const ARGUMENT_CELL_MARKUP: usize = "<mtr><mtd></mtd></mtr>".len();
const TERM_MARKUP: usize = "<mrow data-symbolica-term=\"\"></mrow>".len();
const FACTOR_MARKUP: usize = "<mrow data-symbolica-factor=\"\"></mrow>".len();
const COEFFICIENT_MARKUP: usize = " data-symbolica-coefficient=\"\"".len();
const ROW_MARKUP: usize = "<mtr><mtd style=\"padding:0.35em 0 0\"><mrow></mrow></mtd></mtr>".len();
const FENCE_MARKUP: usize =
    "<mrow><mo stretchy=\"false\">(</mo><mo stretchy=\"false\">)</mo></mrow>".len();
const PRODUCT_ROW_COST: usize = 48;

/// The node and text budget pages for a page of `limit` root items, with
/// expansion requests for `requested` further items. Each additional 25 items,
/// at the root or in an expanded part, adds a page up to a fixed ceiling, so
/// "Show more" can make progress on a page whose budget binds before its limit.
pub(crate) fn budget_pages(limit: usize, requested: usize) -> usize {
    MIN_BUDGET_PAGES
        .saturating_add(
            limit
                .saturating_sub(DEFAULT_PAGE_SIZE)
                .div_ceil(DEFAULT_PAGE_SIZE),
        )
        .saturating_add(requested.div_ceil(DEFAULT_PAGE_SIZE))
        .min(MAX_BUDGET_PAGES)
}

/// Whether a page of `bytes` may have used its markup budget, which, unlike
/// its node and text budgets, does not grow with the requested items.
pub(crate) fn near_markup_limit(bytes: usize) -> bool {
    bytes >= MAX_MARKUP_BYTES / 3 * 2
}

/// Whether a page with MathML `html` and `markers` omissions may have used
/// any of its transport budgets: its markup, the JSON encoding of that markup,
/// or its omissions. Unlike its node and text budgets, these do not grow with
/// the requested items, so a page that reaches them cannot show more.
pub(crate) fn near_transport_limit(html: &str, markers: usize) -> bool {
    near_markup_limit(html.len())
        || markers >= MAX_MARKERS / 3 * 2
        || json_escaped_len(html) >= MAX_JSON_BYTES / 3 * 2
}

/// The length of `text` as a JSON string body, as Python's `json.dumps`
/// encodes it by default: quotes, backslashes and control characters are
/// escaped, and every character outside printable ASCII, including DEL,
/// becomes one `\uXXXX` escape, or two for a character outside the Basic
/// Multilingual Plane.
pub(crate) fn json_escaped_len(text: &str) -> usize {
    text.bytes()
        .map(|byte| match byte {
            b'"' | b'\\' | b'\x08' | b'\x0c' | b'\n' | b'\r' | b'\t' => 2,
            0..0x20 | 0x7f => 6,
            0x20..0x7f => 1,
            // UTF-8 continuation bytes; the leading byte accounts for them.
            0x80..0xc0 => 0,
            // Leading bytes of two- and three-byte sequences: one escape.
            0xc0..0xf0 => 6,
            // Leading bytes of four-byte sequences: a surrogate pair.
            _ => 12,
        })
        .sum()
}

fn digits(n: usize) -> usize {
    n.checked_ilog10().map_or(1, |d| d as usize + 1)
}

/// The JSON bytes that a provider adds to the path of each marker of a page
/// at `path`: its indices and their separators.
pub(crate) fn marker_path_prefix(path: &[usize]) -> usize {
    path.iter().map(|&i| digits(i) + 2).sum()
}

// The JSON encoding of a marker, as the notebook viewer sends it: its path
// and label, `[[1, 2], "Inspect sum [3]"]`, its id and its start, each with
// a list separator. `prefix` covers the page's own path.
fn marker_json_len(prefix: usize, path: &[usize], label: &str, id: usize, start: usize) -> usize {
    prefix
        + marker_path_prefix(path)
        + "[[], \"\"], ".len()
        + json_escaped_len(label)
        + digits(id)
        + digits(start)
        + 2 * ", ".len()
}

// The length of the path attribute of a subtree at `path`, as `1/2/3`.
fn path_attribute_len(path: &[usize]) -> usize {
    path.iter().map(|&i| digits(i) + 1).sum::<usize>()
}

// The transport size of a page: its assembled markup, and the JSON encoding
// of that markup and of its omission metadata, as the notebook viewer sends
// them. Rendered subtrees charge exactly what they assembled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Transport {
    // Remaining budgets. Loops and descents stop before they run out.
    markup: usize,
    json: usize,
    // Additional hard room, spent only by a subtree that assembled more than
    // the remaining budget when it started. A subtree that would exceed it
    // is replaced by its own omission.
    markup_credit: usize,
    json_credit: usize,
    // JSON bytes of the omission metadata so far, and those that the
    // provider adds to each marker for the page's own path.
    metadata: usize,
    prefix: usize,
}

impl Transport {
    const UNBOUNDED: Self = Self {
        markup: usize::MAX,
        json: usize::MAX,
        markup_credit: 0,
        json_credit: 0,
        metadata: 0,
        prefix: 0,
    };

    // The budgets of a page of at most `max_bytes` of markup and `max_json`
    // bytes of JSON, including its root, fixed fields and metadata.
    fn page(max_bytes: usize, max_json: usize, prefix: usize) -> Self {
        let (bytes, json) = (
            max_bytes.saturating_sub(PAGE_WRAPPER),
            max_json.saturating_sub(PAGE_WRAPPER),
        );
        let (markup, json_budget) = (
            MAX_MARKUP_BYTES.min(max_bytes / 4 * 3),
            MAX_JSON_BYTES.min(max_json / 4 * 3),
        );
        Self {
            markup,
            json: json_budget,
            markup_credit: bytes.saturating_sub(markup),
            json_credit: json.saturating_sub(json_budget),
            metadata: 0,
            prefix,
        }
    }
}

/// How much detail to show inside nested expressions. Choose [`Self::COMPACT`]
/// to fit a page into less space or [`Self::DETAILED`] to show more terms.
/// This setting does not change the number of top-level items on a page.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MathMlLayout(u8);

impl MathMlLayout {
    /// The number of available layouts.
    pub const COUNT: usize = LAYOUTS.len();
    /// The most detailed layout, which is the default.
    pub const DETAILED: Self = Self(0);
    /// The least detailed layout.
    pub const COMPACT: Self = Self(LAYOUTS.len() as u8 - 1);

    /// The layout with the given index, or `None` if `index >= COUNT`.
    pub const fn new(index: usize) -> Option<Self> {
        if index < Self::COUNT {
            Some(Self(index as u8))
        } else {
            None
        }
    }

    /// The index of this layout, in `0..COUNT`.
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// All layouts, from most to least detailed.
    pub fn all() -> impl ExactSizeIterator<Item = Self> + DoubleEndedIterator {
        (0..Self::COUNT as u8).map(Self)
    }

    /// The maximum number of items shown in a nested expression.
    pub const fn nested_limit(self) -> usize {
        LAYOUTS[self.0 as usize].0
    }

    /// The maximum nesting depth shown before a subexpression is omitted.
    pub const fn depth_limit(self) -> usize {
        LAYOUTS[self.0 as usize].1
    }
}

/// A request to show more of an omitted subexpression.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MathMlExpansion {
    /// The child-index path of the subexpression, relative to the rendered root.
    pub path: Vec<usize>,
    /// The number of items to show for the subexpression.
    pub count: usize,
}

impl MathMlExpansion {
    /// Show `count` items of the subexpression at `path`.
    pub fn new(path: Vec<usize>, count: usize) -> Self {
        Self { path, count }
    }
}

impl From<(Vec<usize>, usize)> for MathMlExpansion {
    fn from((path, count): (Vec<usize>, usize)) -> Self {
        Self { path, count }
    }
}

/// Which part of an expression to render, and how.
///
/// ```
/// use symbolica::printer::mathml::{MathMlLayout, MathMlPageOptions};
///
/// let page = MathMlPageOptions::new().start(25).limit(10).layout(MathMlLayout::COMPACT);
/// assert_eq!(page.limit, 10);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct MathMlPageOptions<'a> {
    /// The index of the first top-level item.
    pub start: usize,
    /// The maximum number of top-level items.
    pub limit: usize,
    /// The layout used for nested expressions.
    pub layout: MathMlLayout,
    /// Omitted subexpressions to show in more detail.
    pub expansions: &'a [MathMlExpansion],
    // The JSON bytes that a notebook provider adds to each marker's path.
    pub(crate) marker_prefix: usize,
}

impl Default for MathMlPageOptions<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> MathMlPageOptions<'a> {
    /// The first [`DEFAULT_PAGE_SIZE`] items in the most detailed layout.
    pub const fn new() -> Self {
        Self {
            start: 0,
            limit: DEFAULT_PAGE_SIZE,
            layout: MathMlLayout::DETAILED,
            expansions: &[],
            marker_prefix: 0,
        }
    }

    /// Start at top-level item `start`.
    pub const fn start(mut self, start: usize) -> Self {
        self.start = start;
        self
    }

    /// Show at most `limit` top-level items.
    pub const fn limit(mut self, limit: usize) -> Self {
        self.limit = limit;
        self
    }

    /// Use `layout` for nested expressions.
    pub const fn layout(mut self, layout: MathMlLayout) -> Self {
        self.layout = layout;
        self
    }

    /// Show the listed omitted subexpressions in more detail.
    pub const fn expansions(mut self, expansions: &'a [MathMlExpansion]) -> Self {
        self.expansions = expansions;
        self
    }

    /// Budget the omission metadata of a page that a provider shows at `path`,
    /// which prefixes the path of each marker with its own.
    pub(crate) fn marker_path(mut self, path: &[usize]) -> Self {
        self.marker_prefix = marker_path_prefix(path);
        self
    }

    /// The requested number of items shown at `path`, if it is expanded.
    pub fn expansion(&self, path: &[usize]) -> Option<usize> {
        self.expansions
            .iter()
            .filter(|e| e.path == path)
            .map(|e| e.count)
            .max()
    }
}

/// A MathML preview of part of a value.
///
/// Use [`Self::html`] to show a numbered marker `[n]` for each omitted part.
/// Its path and starting index are in `markers[n - 1]`. Use [`Self::static_html`]
/// to show ellipses instead.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MathMlPage {
    pub(super) body: String,
    /// The index of the first top-level item on this page.
    pub start: usize,
    /// One past the index of the last top-level item on this page.
    pub end: usize,
    /// The total number of top-level items.
    pub total: usize,
    /// Omitted nested expressions, in the order of their `[n]` labels.
    pub markers: Vec<MathMlMarker>,
    /// Whether a custom printer, or a built-in notation such as `|z|`, rendered
    /// the root as a single item, so that its children are not paged.
    pub opaque: bool,
    /// First layout that fell back to ordinary notation on this page.
    /// Delegation (`None`) and paging omissions are not rejections.
    pub rejection: Option<PrintRejection>,
    // Whether the native renderer paged the root's own children, so that the
    // first index of a marker path below the root identifies its item.
    pub(crate) native_items: bool,
}

/// A reference to an omitted expression in a [`MathMlPage`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct MathMlMarker {
    pub(crate) frame: Frame,
    /// The child-index path from the root to the omitted expression.
    pub path: Vec<usize>,
    /// A human-readable label for the omission.
    pub label: String,
    /// The index of the first omitted item within the expression at `path`.
    pub start: usize,
}

impl MathMlMarker {
    /// An omission of the items from `start` onwards of the expression at `path`.
    pub fn new(path: Vec<usize>, label: impl Into<String>, start: usize) -> Self {
        Self {
            path,
            frame: Frame::ROOT,
            label: label.into(),
            start,
        }
    }

    /// The `<mtext>` token that shows the omission with index `index` in a page.
    pub fn token(index: usize) -> String {
        format!(
            "<mtext data-symbolica-marker=\"{index}\">[{}]</mtext>",
            index as u128 + 1
        )
    }
}

impl MathMlPage {
    /// A page with MathML `body`, without the enclosing `<math>` element,
    /// showing items `start..end` of `total`. Omissions in `body` must use
    /// [`MathMlMarker::token`] and be listed with [`MathMlPage::with_markers`].
    pub fn new(body: impl Into<String>, start: usize, end: usize, total: usize) -> Self {
        Self {
            body: body.into(),
            start,
            end,
            total,
            markers: vec![],
            opaque: false,
            rejection: None,
            native_items: false,
        }
    }

    /// Set the omissions listed in the body.
    pub fn with_markers(mut self, markers: Vec<MathMlMarker>) -> Self {
        self.markers = markers;
        self
    }

    /// The MathML body without the enclosing `<math>` element, including the
    /// numbered omission tokens.
    pub fn body(&self) -> &str {
        &self.body
    }

    /// The complete `<math>` element, including the numbered omission tokens.
    ///
    /// The font size is 21px unless an ancestor sets the CSS custom property
    /// `--symbolica-math-font-size`.
    pub fn html(&self) -> String {
        let mut html = String::with_capacity(MATH_OPEN.len() + self.body.len() + MATH_CLOSE.len());
        html.push_str(MATH_OPEN);
        html.push_str(&self.body);
        html.push_str(MATH_CLOSE);
        html
    }

    /// A complete static element with ellipses in place of interactive links.
    pub fn static_html(&self) -> String {
        Renderer::surround(self.fragment().into_owned(), MATH_OPEN, MATH_CLOSE)
    }

    /// The MathML body without the enclosing `<math>` element, with omission
    /// tokens replaced by an ellipsis. Use this for static output.
    pub fn fragment(&self) -> std::borrow::Cow<'_, str> {
        if self.markers.is_empty() {
            return std::borrow::Cow::Borrowed(&self.body);
        }
        // A plain formatter has no live page metadata. Keep omissions visible,
        // without creating marker links that cannot be resolved by its caller.
        std::borrow::Cow::Owned(without_markers(self.body.clone(), self.markers.len()))
    }

    /// Whether a requested layout fell back on the visible portion of the page.
    pub fn has_rejected_prints(&self) -> bool {
        self.rejection.is_some()
    }

    /// Require all supplied layouts on the rendered page to have been accepted.
    pub fn check_prints(&self) -> Result<(), PrintRejection> {
        self.rejection.clone().map_or(Ok(()), Err)
    }

    /// Whether anything was omitted from this page.
    pub fn is_partial(&self) -> bool {
        self.start != 0 || self.end < self.total || !self.markers.is_empty()
    }
}

fn without_markers(mut body: String, count: usize) -> String {
    for index in 0..count {
        body = body.replace(&MathMlMarker::token(index), "<mtext>⋯</mtext>");
    }
    body
}

/// The error returned when a [`SemanticPrinter`] aborts rendering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct MathMlAborted;

impl std::fmt::Display for MathMlAborted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MathML rendering was aborted by the semantic printer")
    }
}

impl std::error::Error for MathMlAborted {}

/// A custom printer that may override the MathML of variables and functions.
///
/// Return a MathML fragment without a `<math>` root, `Ok(None)` for the usual
/// notation or `Err(MathMlAborted)` to stop printing. To keep arguments
/// expandable, use [`Render::with_print`] and [`Render::mathml_page_cached`].
pub type SemanticPrinter<'a> = dyn FnMut(AtomView<'_>, &PrintOptions, &PrintState) -> Result<Option<String>, MathMlAborted>
    + 'a;

type MathMlScope<'r> = PrintScope<'r, MathMlAborted>;

// Output budgets, markers and rejections to restore after a discarded render.
type Checkpoint = (usize, usize, usize, bool, usize, bool, Transport, usize);

enum Separator {
    Standard(ArgumentSeparator),
    Infix(Box<InfixOperator>),
}

struct SelectedArguments {
    first: usize,
    total: usize,
    separator: Separator,
    marker_base: usize,
}

pub(super) struct Renderer<'a, 'r> {
    opts: &'a RenderOptions,
    state: Frame,
    cursors: Option<&'a MathMlCursorCache<'a>>,
    nodes: usize,
    bytes: usize,
    // The remaining transport size of the page, which also bounds `bytes`.
    // Rendered subtrees charge their assembled markup, not just leaf text.
    transport: Transport,
    // Markers reserved for the omitted suffixes of unfinished item lists. Any
    // other omission needs a free marker: without one, the enclosing list
    // discards the item, and its suffix stays navigable within the limit.
    marker_slots: usize,
    // Omissions shown as a static ellipsis, without a marker: past the
    // page's markers or its JSON. A fixed template slot with one becomes
    // a single navigable omission instead, when it can.
    static_omissions: usize,
    budget_exhausted: bool,
    // Direct budget refusals still present in the current fragment. Sequence
    // rollback restores this counter when it replaces a rejected atom with a
    // meaningful suffix omission after a complete prefix.
    budget_holes: usize,
    nested_limit: usize,
    // Inside the terms of a wrapped sum, products and calls stay complete,
    // but a nested sum keeps the layout's own item limit. `None` elsewhere.
    nested_sum_limit: Option<usize>,
    depth_limit: usize,
    expansions: &'a [MathMlExpansion],
    multiline_sums: bool,
    markers: Vec<MathMlMarker>,
    printers: MathMlScope<'r>,
    probing_compact_tail: bool,
    compact_probe_remaining: usize,
    failed: bool,
    rejection: Option<PrintRejection>,
    export: Option<ExportBudget>,
}

struct ProductFactor {
    html: String,
    needs_fence: bool,
    coefficient: bool,
}

struct FractionParts {
    numerator: String,
    denominator: ProductFactor,
}

// Estimate the visible token count, independently of the size of MathML markup.
// Stop as soon as the caller's budget is exceeded. Whitespace inside text tokens
// and character entities retain their existing row-packing cost.
pub(crate) fn visible_cost(fragment: &str, budget: usize) -> usize {
    let mut cost = 0;
    let mut tag = false;
    let mut tag_start = 0;
    let mut token_depth = 0usize;
    let mut entity = false;
    for (position, c) in fragment.char_indices() {
        match c {
            '<' => {
                tag = true;
                tag_start = position + 1;
            }
            '>' => {
                let markup = &fragment[tag_start..position];
                let name = markup
                    .trim_start_matches('/')
                    .split(|c: char| c.is_ascii_whitespace() || c == '/')
                    .next()
                    .unwrap_or_default();
                if matches!(name, "mi" | "mn" | "mo" | "mtext" | "ms") {
                    if markup.starts_with('/') {
                        token_depth = token_depth.saturating_sub(1);
                    } else if !markup.trim_end().ends_with('/') {
                        token_depth += 1;
                    }
                }
                tag = false;
            }
            _ if tag => (),
            '&' => entity = true,
            ';' if entity => {
                entity = false;
                cost += 1;
            }
            _ if entity => (),
            _ if token_depth == 0 && c.is_ascii_whitespace() => (),
            _ => cost += 1,
        }
        if cost > budget {
            break;
        }
    }
    cost
}

impl<'a, 'r> Renderer<'a, 'r> {
    fn new(
        opts: &'a RenderOptions,
        state: Frame,
        layout: MathMlLayout,
        limit: usize,
        expansions: &'a [MathMlExpansion],
        cursors: Option<&'a MathMlCursorCache<'a>>,
        printers: MathMlScope<'r>,
    ) -> Self {
        let (nested_limit, depth_limit) = (layout.nested_limit(), layout.depth_limit());
        // Scripted tensors and fractions can exceed 16 KiB of markup while
        // occupying only a few lines. Give the initial preview 64 KiB as well
        // as the corresponding node allowance. Larger pages and explicit
        // expansion requests add their budget on top of the page's own
        // allowance: otherwise a budget-limited "Show more" request, which
        // asks for one more page of items, would render the very same page.
        // Retain a fixed ceiling even for many expanded subexpressions.
        let requested = expansions
            .iter()
            .fold(0usize, |total, e| total.saturating_add(e.count));
        let budget_pages = budget_pages(limit, requested);
        let mut renderer = Self {
            opts,
            state,
            cursors,
            nodes: MAX_NODES * budget_pages,
            bytes: MAX_TEXT_BYTES * budget_pages,
            transport: Transport::page(MAX_PAGE_BYTES, MAX_PAGE_JSON, 0),
            marker_slots: 0,
            static_omissions: 0,
            budget_exhausted: false,
            budget_holes: 0,
            nested_limit,
            nested_sum_limit: None,
            depth_limit: depth_limit.min(MAX_DEPTH),
            expansions,
            multiline_sums: false,
            markers: vec![],
            printers,
            probing_compact_tail: false,
            compact_probe_remaining: MAX_NODES,
            failed: false,
            rejection: None,
            export: None,
        };
        renderer.clamp();
        renderer
    }
}

impl StyleOptions {
    pub(super) fn mathml_product(&self, numeric_pair: bool) -> std::borrow::Cow<'static, str> {
        match self.multiplication_operator {
            None if numeric_pair => "<mo>·</mo>".into(),
            None => "<mo>&#x2062;</mo><mspace width=\"0.167em\"/>".into(),
            Some(op) => Renderer::operator(op.encode_utf8(&mut [0; 4])),
        }
    }
}

impl Renderer<'_, '_> {
    pub(super) fn surround(mut body: String, open: &str, close: &str) -> String {
        // Reuse the buffer accumulated while rendering a long sequence.
        // Reserving exactly avoids doubling a nearly full export for one tag.
        body.reserve_exact(open.len() + close.len());
        body.insert_str(0, open);
        body.push_str(close);
        body
    }

    fn row(body: String) -> String {
        Self::surround(body, "<mrow>", "</mrow>")
    }
    fn fence(body: String) -> String {
        let mut html = String::new();
        Self::write_fence(&mut html, &body);
        html
    }

    fn write_fence(html: &mut String, body: &str) {
        // Natural-size parentheses avoid the extra advance reserved for
        // stretchy operators in browsers. Keep stretching for tall content
        // and omissions: browser refinement can replace a compact subtree
        // with a multiline one without replacing its surrounding fences.
        let tall = [
            "<mfrac",
            "<msqrt",
            "<mroot",
            "<msup",
            "<msub",
            "<munder",
            "<mover",
            "<mtable",
            "<mmultiscripts",
        ]
        .iter()
        .any(|tag| body.contains(tag))
            || body.contains("data-symbolica-marker=");
        let (open, close) = if tall {
            ("<mrow><mo>(</mo>", "<mo>)</mo></mrow>")
        } else {
            (
                "<mrow><mo stretchy=\"false\">(</mo>",
                "<mo stretchy=\"false\">)</mo></mrow>",
            )
        };
        html.reserve(open.len() + body.len() + close.len());
        html.push_str(open);
        html.push_str(body);
        html.push_str(close);
    }
    pub(super) fn token(tag: &str, text: &str) -> String {
        format!("<{tag}>{}</{tag}>", AnsiHtmlFormatter::escape_html(text))
    }

    fn real_number(&self, text: &str, parts: &mut Option<FractionParts>) -> String {
        let (sign, value) = text
            .strip_prefix('-')
            .map_or(("", text), |v| ("<mo>−</mo>", v));
        let body = if let Some((n, d)) = value.split_once('/')
            && n.chars()
                .all(|c| c.is_ascii_digit() || Some(c) == self.opts.numbers.thousands_separator)
            && d.chars()
                .all(|c| c.is_ascii_digit() || Some(c) == self.opts.numbers.thousands_separator)
        {
            *parts = Some(FractionParts {
                numerator: Self::row(format!("{sign}{}", Self::token("mn", n))),
                denominator: ProductFactor {
                    html: Self::token("mn", d),
                    needs_fence: false,
                    coefficient: false,
                },
            });
            format!(
                "<mfrac>{}{}</mfrac>",
                Self::token("mn", n),
                Self::token("mn", d)
            )
        } else if let Some(number) = numerica::printer::mathml::float(value) {
            number
        } else {
            // Exotic coefficient domains retain the existing exact notation.
            Self::token("mtext", value)
        };
        Self::row(format!("{sign}{body}"))
    }

    fn sqrt(body: &str) -> String {
        let d = Delimiters::root(PrintMode::MathML, false);
        [d.open, body, d.close].concat()
    }

    fn fraction(
        numerator: String,
        denominator: String,
        parts: &mut Option<FractionParts>,
    ) -> String {
        *parts = Some(FractionParts {
            numerator: numerator.clone(),
            denominator: ProductFactor {
                html: denominator.clone(),
                needs_fence: false,
                coefficient: false,
            },
        });
        let d = Delimiters::fraction(PrintMode::MathML);
        [d.open, &numerator, &denominator, d.close].concat()
    }

    fn sign_position(atom: AtomView<'_>, fragment: &str) -> Option<usize> {
        // A sum's first term can be negative without negating the whole sum.
        // Only our number and product renderers emit a sign for the whole atom.
        if !matches!(atom, AtomView::Num(_) | AtomView::Mul(_)) || atom.mathml_complex_coefficient()
        {
            return None;
        }
        let mut offset = 0;
        while fragment[offset..].starts_with("<mrow>") || fragment[offset..].starts_with("<mrow ") {
            offset += fragment[offset..].find('>')? + 1;
        }
        if fragment[offset..].starts_with("<mtable data-symbolica-product=\"\"") {
            // A wrapped product keeps its global sign in its first factor.
            // Follow only our table structure, not arbitrary nested content:
            // a custom factor can itself begin with a negative summand.
            for prefix in [
                "<mtable data-symbolica-product=\"\"",
                "<mtr>",
                "<mtd ",
                "<mrow>",
                "<mrow data-symbolica-factor=\"\"",
            ] {
                if !fragment[offset..].starts_with(prefix) {
                    return None;
                }
                offset += fragment[offset..].find('>')? + 1;
            }
        }
        Some(offset)
    }

    fn leading_minus(atom: AtomView<'_>, fragment: &str) -> Option<usize> {
        let offset = Self::sign_position(atom, fragment)?;
        fragment[offset..]
            .starts_with("<mo>−</mo>")
            .then_some(offset)
    }

    fn product_sign(atom: AtomView<'_>, mut fragment: String, negative: &mut bool) -> String {
        if let Some(offset) = Self::leading_minus(atom, &fragment) {
            *negative = !*negative;
            fragment.replace_range(offset..offset + "<mo>−</mo>".len(), "");
        }
        fragment
    }

    fn checkpoint(&self) -> Checkpoint {
        (
            self.nodes,
            self.bytes,
            self.markers.len(),
            self.budget_exhausted,
            self.budget_holes,
            self.rejection.is_some(),
            self.transport,
            self.static_omissions,
        )
    }

    // The remaining text budget never allows a leaf that the remaining
    // transport size could not hold: every check of the text budget, before
    // a leaf or a subtree, also checks the markup and its JSON encoding.
    fn clamp(&mut self) {
        let t = &self.transport;
        self.bytes = self
            .bytes
            .min(t.markup.saturating_sub(LEAF_MARKUP - MAX_LEAF_BYTES))
            .min(t.json.saturating_sub(LEAF_JSON - MAX_LEAF_BYTES));
    }

    // Charge `markup` bytes assembled around rendered items, such as
    // separators and table rows, whose JSON encoding has `json` bytes, against
    // the page's transport size. Loops charge it for each item, so they stop
    // before the assembled page, not just its leaf text, exceeds the budget.
    // Each rendered subtree is charged exactly once it is complete.
    fn charge(&mut self, markup: usize, json: usize) {
        if self.export.is_none() {
            let t = &mut self.transport;
            t.markup = t.markup.saturating_sub(markup);
            t.json = t.json.saturating_sub(json);
            self.clamp();
        }
    }

    // Charge fixed markup of the renderer's own ASCII templates, such as table
    // rows. Only their attribute quotes are escaped: their JSON encoding is at
    // most twice as long. Charge text that can hold other characters, such as
    // a custom operator, with its exact encoding.
    fn charge_ascii(&mut self, bytes: usize) {
        self.charge(bytes, 2 * bytes);
    }

    // The transport size, as (markup, JSON), of the omission of a subtree
    // whose path has `path_json` bytes in JSON and `path_attribute` bytes as
    // an attribute: its markup and the metadata of its marker.
    fn omission_cost(&self, path_json: usize, path_attribute: usize) -> (usize, usize) {
        let markup = HOLE_MARKUP + TAG_MARKUP + path_attribute;
        let metadata = self.transport.prefix
            + path_json
            + "[[], \"\"], ".len()
            + OMISSION_LABEL.len()
            + digits(MAX_MARKERS)
            + 2 * digits(usize::MAX)
            + 2 * ", ".len();
        (markup, 2 * markup + metadata)
    }

    // Charge markup that an unfinished subtree has already assembled, such as
    // a function name or a template, before rendering its children.
    fn spend(&mut self, html: &str) {
        if self.export.is_none() {
            let t = &mut self.transport;
            t.markup = t.markup.saturating_sub(html.len());
            t.json = t.json.saturating_sub(json_escaped_len(html));
            self.clamp();
        }
    }

    // Charge `body`, which a subtree assembled since `entry`, exactly: its
    // markup, its JSON encoding and the metadata of its omissions. Spend hard
    // room only on what exceeds the budgets at `entry`, and refuse to, unless
    // forced, if that is not enough.
    fn settle(&mut self, entry: Transport, body: &str, force: bool) -> bool {
        let markup = body.len();
        let json = json_escaped_len(body) + (self.transport.metadata - entry.metadata);
        let (over_markup, over_json) = (
            markup.saturating_sub(entry.markup),
            json.saturating_sub(entry.json),
        );
        if !force && (over_markup > entry.markup_credit || over_json > entry.json_credit) {
            return false;
        }
        let t = &mut self.transport;
        t.markup = entry.markup.saturating_sub(markup);
        t.json = entry.json.saturating_sub(json);
        t.markup_credit = entry.markup_credit.saturating_sub(over_markup);
        t.json_credit = entry.json_credit.saturating_sub(over_json);
        self.clamp();
        true
    }

    // Set aside part of the text budget and of the transport size while
    // `render` runs, then return it, together with any capacity the render
    // left unused. The text budget that `render` sees also respects the
    // transport size it has left, as `clamp` requires.
    fn with_reserve<T>(
        &mut self,
        bytes: usize,
        markup: usize,
        json: usize,
        render: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let markup = markup.min(self.transport.markup);
        let json = json.min(self.transport.json);
        self.bytes -= bytes;
        self.transport.markup -= markup;
        self.transport.json -= json;
        let unclamped = self.bytes;
        self.clamp();
        let clamped = unclamped - self.bytes;
        let value = render(self);
        self.bytes += bytes + clamped;
        self.transport.markup += markup;
        self.transport.json += json;
        self.clamp();
        value
    }

    fn restore(&mut self, state: Checkpoint) {
        self.nodes = state.0;
        self.bytes = state.1;
        self.markers.truncate(state.2);
        self.budget_exhausted = state.3;
        self.budget_holes = state.4;
        if !state.5 {
            self.rejection = None;
        }
        self.transport = state.6;
        self.static_omissions = state.7;
    }

    // Whether an omission other than a list's suffix can still have a marker.
    fn marker_room(&self) -> bool {
        self.markers.len() + self.marker_slots < MAX_MARKERS
    }

    // Whether the current item, which began with `since` markers, took a
    // marker reserved for an enclosing list. An item that took no marker
    // took none of theirs, even where the reservations alone exceed the
    // markers, as those of a page's template with many slots can.
    fn marker_overflow(&self, since: usize) -> bool {
        self.export.is_none()
            && self.markers.len() > since
            && self.markers.len() + self.marker_slots > MAX_MARKERS
    }

    // The omitted suffix of an item list, which uses the list's own marker.
    fn suffix_at(&mut self, atom: AtomView<'_>, path: &[usize], start: usize) -> String {
        let slots = self.marker_slots;
        self.marker_slots = slots.saturating_sub(1);
        let omission = self.hole_at(atom, path, start);
        self.marker_slots = slots;
        omission
    }

    // Write the path directly into the row. Most paths need only one
    // or two digits per index. Longer indices can grow the buffer normally.
    fn open_tagged(path: &[usize], body_len: usize) -> String {
        const OPEN: &str = "<mrow data-symbolica-path=\"";
        let mut html =
            String::with_capacity(OPEN.len() + path.len() * 3 + body_len + "\"></mrow>".len());
        html.push_str(OPEN);
        for (i, index) in path.iter().enumerate() {
            if i != 0 {
                html.push('/');
            }
            write!(html, "{index}").unwrap();
        }
        html.push_str("\">");
        html
    }

    fn tagged(body: String, path: &[usize]) -> String {
        let mut html = Self::open_tagged(path, body.len());
        html.push_str(&body);
        html.push_str("</mrow>");
        html
    }

    // A marker is roughly four short glyphs wide, including its padding. Probe
    // only that much structure: large trees and coefficients are never printed
    // just to decide whether abbreviating them would save space.
    fn compact_cost(&self, atom: AtomView<'_>, budget: usize) -> Option<usize> {
        if budget == 0 {
            return None;
        }
        let name_cost = |symbol: Symbol| {
            if symbol.get_name().len() > MAX_LEAF_BYTES {
                return None;
            }
            let mut name = String::new();
            symbol
                .format_with_custom(self.opts, Frame::ROOT, false, &mut name)
                .ok()?;
            // MathML symbol formatting includes tags and escaped entities.
            // Only its displayed text contributes to this cheap estimate.
            let cost = visible_cost(&name, budget).max(1);
            (cost <= budget).then_some(cost)
        };
        let mut cost = match atom {
            AtomView::Var(v) => return name_cost(v.get_symbol()),
            AtomView::Num(n) => {
                let CoefficientView::Natural(r, 1, 0, 1) = n.get_coeff_view() else {
                    return None;
                };
                let cost = r.to_string().len();
                return (cost <= budget).then_some(cost);
            }
            AtomView::Fun(f) => name_cost(f.get_symbol())? + 2,
            _ => 1,
        };
        if cost > budget || atom.mathml_child_count() > budget {
            return None;
        }
        for (i, child) in atom.children().enumerate() {
            if i > 0 && !matches!(atom, AtomView::Pow(_)) {
                cost += 1;
            }
            cost += self.compact_cost(child, budget.checked_sub(cost)?)?;
        }
        (cost <= budget).then_some(cost)
    }

    // Whether a native subtree likely needs more than `budget` glyphs. Unlike
    // compact_cost, every leaf has an estimated width, including rational,
    // float and complex numbers: this never decides to omit anything, only
    // whether a nested sum should expose its term boundaries for wrapping.
    // Every visited leaf costs a glyph, and a subtree deeper than the deepest
    // layout counts as wide: visit at most about `budget * MAX_DEPTH` atoms,
    // even along a chain such as a tower of powers, whose bases are free.
    fn wider_than(atom: AtomView<'_>, budget: usize) -> bool {
        fn glyphs(atom: AtomView<'_>, budget: usize, depth: usize) -> usize {
            if depth > MAX_DEPTH {
                return budget + 1;
            }
            let digits = |n: i64| n.unsigned_abs().checked_ilog10().unwrap_or(0) as usize + 1;
            let name = |symbol: Symbol| symbol.get_stripped_name().chars().take(budget + 1).count();
            let mut cost = match atom {
                AtomView::Var(v) => return name(v.get_symbol()).max(1),
                AtomView::Num(n) => {
                    return match n.get_coeff_view() {
                        CoefficientView::Natural(r, d, i, di) => {
                            digits(r)
                                + if d != 1 { digits(d) } else { 0 }
                                + if i != 0 {
                                    digits(i) + digits(di) + 2
                                } else {
                                    0
                                }
                        }
                        // Large values: the byte size bounds the digit count.
                        _ => atom.get_byte_size(),
                    };
                }
                AtomView::Fun(f) => name(f.get_symbol()) + 2,
                _ => 0,
            };
            if atom.mathml_child_count() > budget {
                return budget + 1;
            }
            for (i, child) in atom.children().enumerate() {
                cost += usize::from(i > 0 && !matches!(atom, AtomView::Pow(_)));
                if cost > budget {
                    return cost;
                }
                cost += glyphs(child, budget - cost, depth + 1);
            }
            cost
        }
        glyphs(atom, budget, 0) > budget
    }

    fn compact_tail_limit(&self, atom: AtomView<'_>, start: usize, limit: usize) -> usize {
        let total = atom.mathml_child_count();
        let end = start.saturating_add(limit);
        if total <= end || total - end > 4 || total - start > 500 {
            return limit;
        }
        let mut cost = 0;
        for (i, child) in MathMlChildren::new(atom, end, self.cursors).enumerate() {
            let (_, child) = child;
            if i > 0 {
                cost += 1;
            }
            let Some(child_cost) = self.compact_cost(child, 4_usize.saturating_sub(cost)) else {
                return limit;
            };
            cost += child_cost;
        }
        total - start
    }

    // Probe only after rendering the retained prefix: scoped formatters may
    // allocate index aliases in visitation order. Keep the rendered fragments
    // and their budget charges on success, so callbacks are never repeated.
    // The few-glyph allowance favors readable notation; the browser still
    // selects the responsive layout using actual measured widths.
    fn compact_tail(
        &mut self,
        atom: AtomView<'_>,
        path: &mut Vec<usize>,
        depth: usize,
        start: usize,
        state: Frame,
    ) -> Vec<(String, Option<FractionParts>)> {
        if depth == 0 {
            return vec![];
        }
        self.compact_rendered_tail(atom, path, depth, start..atom.mathml_child_count(), state)
    }

    fn compact_rendered_tail(
        &mut self,
        atom: AtomView<'_>,
        path: &mut Vec<usize>,
        depth: usize,
        range: std::ops::Range<usize>,
        state: Frame,
    ) -> Vec<(String, Option<FractionParts>)> {
        if self.probing_compact_tail
            || self.compact_probe_remaining == 0
            || self.failed
            || self.budget_exhausted
            || range.len() > 4
            || self.hard_limit(atom, depth)
        {
            return vec![];
        }
        let checkpoint = self.checkpoint();
        self.probing_compact_tail = true;
        let mut tail = Vec::new();
        let mut visible = String::new();
        // A product omission includes a cross, spacing and a numbered button.
        // Keep short powers visible when replacing them saves little width.
        let product = matches!(atom, AtomView::Mul(_));
        let glyph_budget = if product { 6 } else { 4 };
        for (i, child) in MathMlChildren::new(atom, range.start, self.cursors).take(range.len()) {
            path.push(i);
            let mut parts = None;
            let parent = if matches!(atom, AtomView::Add(_)) {
                Parent::Sum
            } else {
                state.position.binding()
            };
            let html =
                self.render_factor(child, path, depth + 1, &mut parts, state.clone(), parent);
            path.pop();
            if !tail.is_empty() {
                visible.push_str(if product {
                    "<mspace width=\"0.167em\"/>"
                } else {
                    "<mo>,</mo>"
                });
            }
            visible.push_str(&html);
            if self.failed
                || self.budget_exhausted
                || self.markers.len() != checkpoint.2
                || !compact::fits(&visible, glyph_budget)
            {
                self.restore(checkpoint);
                self.probing_compact_tail = false;
                return vec![];
            }
            tail.push((html, parts));
        }
        self.probing_compact_tail = false;
        tail
    }

    fn hole(&mut self, atom: AtomView<'_>, path: &[usize]) -> String {
        let marker = self.hole_at(atom, path, 0);
        // A collapsed call still exposes its head, while the marker opens its
        // arguments. Reserve the same name budget as an ordinary function.
        if let AtomView::Fun(f) = atom
            && f.get_symbol().get_name().len() <= MAX_LEAF_BYTES
            && self.bytes >= MAX_LEAF_BYTES
        {
            return Self::tagged(
                Self::row(format!(
                    "{}<mo>&#x2061;</mo>{}",
                    self.head(f.get_symbol()),
                    Self::fence(marker)
                )),
                path,
            );
        }
        marker
    }

    fn hole_at(&mut self, atom: AtomView<'_>, path: &[usize], start: usize) -> String {
        if self.export.is_some() {
            self.exceed(Limit::Bytes);
            return String::new();
        }
        // Every omission retains a path, including an oversized indivisible leaf.
        let label = match atom {
            AtomView::Add(_) => "sum",
            AtomView::Mul(_) => "product",
            AtomView::Fun(_) => "function",
            AtomView::Pow(_) => "power",
            _ => "value exceeds display budget",
        };
        let index = self.markers.len();
        let text = format!("Inspect {label} [{}]", index + 1);
        let metadata = marker_json_len(self.transport.prefix, path, &text, index, start);
        // A forced omission, such as that of a fixed template slot, which no
        // list can discard, must not take a marker past the page's JSON
        // ceiling either: like one past the marker limit, it stays static.
        let t = &self.transport;
        let fits = metadata + 2 * HOLE_MARKUP <= t.json.saturating_add(t.json_credit)
            && HOLE_MARKUP <= t.markup.saturating_add(t.markup_credit);
        if !self.marker_room() || !fits {
            // Without a free marker, the enclosing list must discard this
            // item and keep its own navigable suffix instead.
            self.budget_exhausted = true;
            self.budget_holes += 1;
        }
        let token = if index < MAX_MARKERS && fits {
            // Spend hard room on the part of the metadata that exceeds the
            // budget, as `settle` would: later omissions see what is left.
            let t = &mut self.transport;
            t.metadata += metadata;
            t.json_credit = t
                .json_credit
                .saturating_sub(metadata.saturating_sub(t.json));
            t.json = t.json.saturating_sub(metadata);
            self.clamp();
            self.markers.push(MathMlMarker {
                frame: self.state.clone(),
                path: path.to_vec(),
                label: text,
                start,
            });
            MathMlMarker::token(index)
        } else {
            // Not even an enclosing list could discard this omission, as for
            // the only item of a page: show it, but never exceed the limit.
            self.static_omissions += 1;
            STATIC_OMISSION.to_owned()
        };
        // The surrounding call supplies the function's type and name. An
        // abbreviated argument list reads F(x, [1]), without a generic label.
        if matches!(atom, AtomView::Fun(_))
            || (start == 0 && matches!(atom, AtomView::Add(_) | AtomView::Mul(_)))
        {
            return token;
        }
        let marker_type = match atom {
            AtomView::Add(_) => "+",
            AtomView::Mul(_) => "×",
            _ => {
                if atom.mathml_child_count() > 0 {
                    label
                } else {
                    "⋯"
                }
            }
        };
        // Leading MathML operators do not reliably honor rspace in browsers.
        // Use the same explicit gap as a product continuation in the viewer.
        let gap = if matches!(atom, AtomView::Mul(_)) {
            "<mspace width=\"0.25em\"/>"
        } else {
            ""
        };
        format!("<mrow><mo form=\"infix\">{marker_type}</mo>{gap}{token}</mrow>")
    }

    fn name(&mut self, symbol: Symbol) -> String {
        let name = if let Some(b) = &self.export {
            if symbol.get_stripped_name().len() > b.bytes {
                self.exceed(Limit::Bytes);
                return String::new();
            }
            symbol_markup(symbol, self.opts)
        } else {
            symbol_html(symbol, self.opts)
        };
        self.bytes = self.bytes.saturating_sub(name.len());
        name
    }

    /// The name of a function, using conventional notation for built-ins.
    fn head(&mut self, symbol: Symbol) -> String {
        let Some(head) = notation::notation(symbol).and_then(Notation::head) else {
            return self.name(symbol);
        };
        self.bytes = self.bytes.saturating_sub(head.mathml.len());
        head.mathml.to_owned()
    }

    fn render(&mut self, atom: AtomView<'_>, path: &mut Vec<usize>, depth: usize) -> String {
        let state = self.state_at(depth);
        self.render_factor(
            atom,
            path,
            depth,
            &mut None,
            state.clone(),
            state.position.binding(),
        )
    }

    fn state_at(&self, depth: usize) -> Frame {
        if depth == 0 {
            self.state.clone()
        } else {
            self.state.child(PrintRole::Argument)
        }
    }

    fn reject(&mut self, path: &[usize], reason: &'static str) {
        self.rejection.get_or_insert_with(|| PrintRejection {
            path: path.to_vec(),
            reason,
        });
        if self.export.as_ref().is_some_and(|b| b.strict) {
            self.failed = true;
        }
    }

    fn hard_limit(&self, atom: AtomView<'_>, depth: usize) -> bool {
        self.bytes < MAX_LEAF_BYTES || self.hard_semantic_limit(atom, depth)
    }

    fn hard_semantic_limit(&self, atom: AtomView<'_>, depth: usize) -> bool {
        if self.export.is_some() {
            return false;
        }
        depth >= 64
            || self.nodes == 0
            || self.bytes == 0
            || atom
                .get_symbol()
                .is_some_and(|s| s.get_name().len() > MAX_LEAF_BYTES)
            || (matches!(atom, AtomView::Num(_)) && atom.get_byte_size() > MAX_LEAF_BYTES)
    }

    fn render_factor(
        &mut self,
        atom: AtomView<'_>,
        path: &mut Vec<usize>,
        depth: usize,
        parts: &mut Option<FractionParts>,
        state: Frame,
        parent: Parent,
    ) -> String {
        self.render_operand(atom, path, depth, parts, state, parent, None)
    }

    fn render_operand(
        &mut self,
        atom: AtomView<'_>,
        path: &mut Vec<usize>,
        depth: usize,
        parts: &mut Option<FractionParts>,
        state: Frame,
        parent: Parent,
        edit: Option<&PrintTransform>,
    ) -> String {
        self.with_state(state.with_parent(parent), |renderer| {
            renderer.render_current(atom, path, depth, parts, edit)
        })
    }

    fn with_state<T>(&mut self, state: Frame, render: impl FnOnce(&mut Self) -> T) -> T {
        let prev = std::mem::replace(&mut self.state, state);
        let result = render(self);
        self.state = prev;
        result
    }

    fn render_current(
        &mut self,
        atom: AtomView<'_>,
        path: &mut Vec<usize>,
        depth: usize,
        parts: &mut Option<FractionParts>,
        edit: Option<&PrintTransform>,
    ) -> String {
        let Some(budget) = &mut self.export else {
            return self.render_settled(atom, path, depth, parts, edit);
        };
        if self.failed {
            return String::new();
        }
        if let Err(limit) = budget.visit(depth) {
            self.exceed(limit);
            return String::new();
        }
        let available = budget.bytes;
        let body = self.render_node(atom, path, depth, parts, edit);
        // Children temporarily borrow this subtree's allowance. Charge the
        // assembled result once, including native wrappers and escaped text.
        if let Some(remaining) = available.checked_sub(body.len()) {
            self.export.as_mut().unwrap().bytes = remaining;
            body
        } else {
            self.exceed(Limit::Bytes);
            String::new()
        }
    }

    // Render a subtree within the page's transport size. Reserve the markup
    // that it adds around its children before descending, so that they stop
    // in time, then charge exactly what it assembled, including tags, paths,
    // fences, table rows and omission metadata. Should it still exceed the
    // remaining hard room, show its own omission instead: the subtree is
    // discarded, never rendered again, so no printer sees an atom twice.
    fn render_settled(
        &mut self,
        atom: AtomView<'_>,
        path: &mut Vec<usize>,
        depth: usize,
        parts: &mut Option<FractionParts>,
        edit: Option<&PrintTransform>,
    ) -> String {
        let checkpoint = self.checkpoint();
        let entry = self.transport;
        if atom.mathml_child_count() > 0 {
            let markup = LEVEL_MARKUP + 2 * HOLE_MARKUP + TAG_MARKUP + path_attribute_len(path);
            let label = OMISSION_LABEL;
            let metadata = marker_json_len(entry.prefix, path, label, MAX_MARKERS, usize::MAX)
                + digits(usize::MAX);
            let t = &mut self.transport;
            t.markup = t.markup.saturating_sub(markup);
            t.json = t.json.saturating_sub(2 * markup + 2 * metadata);
            self.clamp();
        }
        let body = self.render_node(atom, path, depth, parts, edit);
        if self.failed || self.settle(entry, &body, false) {
            return body;
        }
        self.restore(checkpoint);
        self.budget_exhausted = true;
        self.budget_holes += 1;
        *parts = None;
        let entry = self.transport;
        let omission = self.hole(atom, path);
        self.settle(entry, &omission, true);
        omission
    }

    fn render_node(
        &mut self,
        atom: AtomView<'_>,
        path: &mut Vec<usize>,
        depth: usize,
        parts: &mut Option<FractionParts>,
        edit: Option<&PrintTransform>,
    ) -> String {
        if self.failed {
            return String::new();
        }
        if self.probing_compact_tail {
            // Rejected probes restore output budgets, but must not refund work.
            if self.compact_probe_remaining == 0 {
                return self.hole(atom, path);
            }
            self.compact_probe_remaining -= 1;
        }
        if self.hard_semantic_limit(atom, depth) {
            self.budget_exhausted |= self.nodes == 0 || self.bytes < MAX_LEAF_BYTES;
            if self.nodes == 0 || self.bytes == 0 {
                self.budget_holes += 1;
            }
            return self.hole(atom, path);
        }
        let state = self.state.clone();
        let parent = state.position.parent;
        if let Some(custom) = self.custom(atom, path, state, parent, (0, self.nested_limit), edit) {
            return custom.body;
        }
        if self.failed {
            return String::new();
        }
        if edit.is_some() {
            // Unlike ordinary argument slots, a mapped slot cannot decide
            // whether to fence its operand until the transformation runs.
            return self.native_operand(atom, path, parent);
        }
        self.render_native(atom, path, depth, parts, parent)
    }

    fn native_operand(
        &mut self,
        atom: AtomView<'_>,
        path: &mut Vec<usize>,
        parent: Parent,
    ) -> String {
        let body = self.render_native(atom, path, path.len(), &mut None, parent);
        if parent.groups_native(atom, PrintMode::MathML) {
            Self::fence(body)
        } else {
            body
        }
    }

    fn render_native(
        &mut self,
        atom: AtomView<'_>,
        path: &mut Vec<usize>,
        depth: usize,
        parts: &mut Option<FractionParts>,
        parent: Parent,
    ) -> String {
        // Explicit expansion reveals a little more depth along this branch.
        // Both the absolute depth and the existing node/text budgets still apply.
        let depth_limit = self
            .expansions
            .iter()
            .filter(|e| e.path.starts_with(path) || path.starts_with(&e.path))
            .fold(self.depth_limit, |limit, e| {
                limit.max((e.path.len() + 4).min(64))
            });
        // The native formatter reserves enough room for its largest leaf.
        // Custom notation already has an exact byte/node check, so a small
        // tensor or scalar product can still use the remaining space.
        if self.nodes == 0 || self.bytes < MAX_LEAF_BYTES {
            self.budget_exhausted = true;
            self.budget_holes += 1;
            return self.hole(atom, path);
        }
        // A tail probe may render an opaque semantic leaf or a small native
        // expression, including powers of semantic leaves. Never walk a large
        // native subtree merely to decide whether its marker saves space.
        if self.probing_compact_tail
            && !matches!(atom, AtomView::Pow(_))
            && self.compact_cost(atom, 4).is_none()
        {
            return self.hole(atom, path);
        }
        if depth >= depth_limit
            && (atom.mathml_child_count() > 0)
            && (if matches!(atom, AtomView::Fun(_)) {
                // F([1]) retains the head, so only the arguments count
                // toward the space saved, even for a long function name.
                self.compact_tail_limit(atom, 0, 0) < atom.mathml_child_count()
            } else {
                self.compact_cost(atom, 4).is_none()
            })
        {
            return self.hole(atom, path);
        }
        self.nodes -= 1;
        if let Some(builtin) = self.builtin(atom, path, depth) {
            return if depth > 0 && self.export.is_none() {
                Self::tagged(builtin, path)
            } else {
                builtin
            };
        }
        match atom {
            AtomView::Num(_) => {
                if self
                    .opts
                    .numbers
                    .precision
                    .is_some_and(|p| p > self.export.as_ref().map_or(MAX_LEAF_BYTES, |b| b.bytes))
                {
                    return self.hole(atom, path);
                }
                let plain = RenderOptions::new()
                    .numbers(self.opts.numbers)
                    .color_mode(ColorMode::Never)
                    .explicit_rational_polynomial(self.opts.explicit_rational_polynomial);
                let text = atom.render().with(&plain).to_string();
                if self.export.is_none() && text.len() > MAX_LEAF_BYTES {
                    return self.hole(atom, path);
                }
                self.bytes = self.bytes.saturating_sub(text.len());
                // Render the components separately: a leading real minus must
                // never negate the imaginary part, and signs need MathML spacing.
                let components = match atom {
                    AtomView::Num(n) => match n.get_coeff_view() {
                        CoefficientView::Natural(r, d, i, di) if i != 0 => Some((
                            Rational::from_int_unchecked(r, d).into(),
                            Rational::from_int_unchecked(i, di).into(),
                        )),
                        CoefficientView::Large(r, i) if !i.is_zero() => {
                            Some((r.to_rat().into(), i.to_rat().into()))
                        }
                        CoefficientView::Float(r, i) if !i.is_zero() => {
                            Some((r.to_float().into(), i.to_float().into()))
                        }
                        _ => None,
                    },
                    _ => unreachable!(),
                };
                if let Some((real, imag)) = components {
                    let real: crate::coefficient::Coefficient = real;
                    let imag: crate::coefficient::Coefficient = imag;
                    let real_zero = real.is_zero();
                    let negative = imag.is_negative();
                    let imag = if negative { -imag } else { imag };
                    let scalar = |coefficient| {
                        let scalar = Atom::num(coefficient);
                        let text = scalar.as_view().render().with(&plain).to_string();
                        self.real_number(&text, &mut None)
                    };
                    let real = (!real_zero).then(|| scalar(real));
                    let magnitude = (!imag.is_one()).then(|| scalar(imag));
                    return numerica::printer::mathml::complex(
                        real.as_deref(),
                        negative,
                        magnitude.as_deref(),
                    );
                }
                self.real_number(&text, parts)
            }
            AtomView::Var(v) if matches!(parent, Parent::DerivativeHead) => {
                self.head(v.get_symbol())
            }
            AtomView::Var(v) => self.name(v.get_symbol()),
            AtomView::Pow(p) => {
                let (base, exp) = p.get_base_exp();
                let role = if matches!(exp, AtomView::Num(n)
                    if matches!(n.get_coeff_view(), CoefficientView::Natural(-1, 1, 0, 1)))
                {
                    PrintRole::Denominator
                } else {
                    PrintRole::PowerBase
                };
                path.push(0);
                let mut b = self.render_factor(
                    base,
                    path,
                    depth + 1,
                    &mut None,
                    self.state.child(role),
                    Parent::Power,
                );
                path.pop();
                if let AtomView::Num(n) = exp {
                    if let CoefficientView::Natural(1, 2, 0, 1) = n.get_coeff_view() {
                        return Self::sqrt(&b);
                    }
                    if let CoefficientView::Natural(-1, 1, 0, 1) = n.get_coeff_view() {
                        let html = Self::fraction("<mn>1</mn>".to_owned(), b, parts);
                        parts.as_mut().unwrap().denominator.needs_fence =
                            matches!(base, AtomView::Add(_));
                        return html;
                    }
                    if let CoefficientView::Natural(-1, 2, 0, 1) = n.get_coeff_view() {
                        return Self::fraction("<mn>1</mn>".to_owned(), Self::sqrt(&b), parts);
                    }
                }
                if Parent::Script.groups_native(base, PrintMode::MathML) {
                    b = Self::fence(b);
                }
                path.push(1);
                let e = self.render_factor(
                    exp,
                    path,
                    depth + 1,
                    &mut None,
                    self.state.child(PrintRole::Exponent),
                    Parent::Product,
                );
                path.pop();
                let real_exponent = if let AtomView::Num(n) = exp {
                    match n.get_coeff_view() {
                        CoefficientView::Natural(_, _, i, _) => i == 0,
                        CoefficientView::Large(_, i) => i.is_zero(),
                        CoefficientView::Float(_, i) => i.is_zero(),
                        _ => false,
                    }
                } else {
                    false
                };
                if real_exponent && let Some(magnitude) = e.strip_prefix("<mrow><mo>−</mo>") {
                    return Self::fraction(
                        "<mn>1</mn>".to_owned(),
                        format!("<msup>{b}<mrow>{magnitude}</msup>"),
                        parts,
                    );
                }
                format!("<msup>{b}{e}</msup>")
            }
            AtomView::Add(_) if self.nested_sum_limit.is_some() => {
                let limit = self.nested_sum_limit.unwrap_or(self.nested_limit);
                // A sum inside a term of a wrapped sum: the enclosing terms
                // keep their factors complete, but this sum keeps the layout's
                // own term limit. Leave room for the enclosing sum's remaining
                // terms too: a single large inner sum must not exhaust the
                // page and remove the entire enclosing term. Its omitted
                // suffix stays navigable. Explicitly expanded detail may still
                // use the whole remaining page.
                if self.expansions.iter().any(|e| e.path.starts_with(path)) {
                    self.sequence(atom, path, depth, 0, limit, parent).0
                } else {
                    self.with_sibling_budget(1, false, |renderer| {
                        renderer.sequence(atom, path, depth, 0, limit, parent).0
                    })
                }
            }
            _ => {
                self.sequence(atom, path, depth, 0, self.nested_limit, parent)
                    .0
            }
        }
    }

    // Leave room for the other operands while rendering a large child.
    // Return any unused capacity before visiting the next sibling.
    fn with_sibling_budget<T>(
        &mut self,
        siblings: usize,
        chained: bool,
        render: impl FnOnce(&mut Self) -> T,
    ) -> T {
        self.with_shared_budget(siblings, chained, (0, 0), render)
    }

    // Like `with_sibling_budget`, for a slot of a template followed by
    // `siblings` more slots. Unlike the items of a list, which end in one
    // omission, each of those slots may need its own: a slot has no list to
    // discard it. Keep a marker for each, as well as at least the transport
    // size `omissions`, as (markup, JSON), that their omissions need.
    pub(super) fn with_slot_budget<T>(
        &mut self,
        siblings: usize,
        chained: bool,
        omissions: (usize, usize),
        render: impl FnOnce(&mut Self) -> T,
    ) -> T {
        if self.export.is_some() {
            return render(self);
        }
        self.marker_slots += siblings;
        let value = self.with_shared_budget(siblings, chained, omissions, render);
        self.marker_slots -= siblings;
        value
    }

    fn with_shared_budget<T>(
        &mut self,
        siblings: usize,
        chained: bool,
        (min_markup, min_json): (usize, usize),
        render: impl FnOnce(&mut Self) -> T,
    ) -> T {
        if self.export.is_some() || siblings == 0 {
            return render(self);
        }
        // A left-associated chain should not halve the remaining budget
        // at every operator. Reserve a bounded preview per pending sibling.
        // The child keeps room for a leaf in each budget, as `clamp` requires.
        let mut bytes = self.bytes.saturating_sub(MAX_LEAF_BYTES) / (siblings + 1);
        let mut markup = self.transport.markup.saturating_sub(LEAF_MARKUP) / (siblings + 1);
        let mut json = self.transport.json.saturating_sub(LEAF_JSON) / (siblings + 1);
        let mut nodes = self.nodes / (siblings + 1);
        if chained {
            bytes = bytes.min(1024);
            markup = markup.min(4096);
            json = json.min(2 * 4096);
            nodes = nodes.min(64);
        }
        let exhausted = self.budget_exhausted;
        self.nodes -= nodes * siblings;
        let value = self.with_reserve(
            bytes * siblings,
            (markup * siblings).max(min_markup),
            (json * siblings).max(min_json),
            render,
        );
        self.nodes += nodes * siblings;
        if self.bytes >= MAX_LEAF_BYTES && self.nodes > 0 {
            self.budget_exhausted = exhausted;
        }
        value
    }

    fn sequence(
        &mut self,
        atom: AtomView<'_>,
        path: &mut Vec<usize>,
        depth: usize,
        start: usize,
        limit: usize,
        parent: Parent,
    ) -> (String, usize) {
        let (body, end) = self.sequence_inner(atom, path, depth, start, limit, parent, None);
        (
            if depth > 0 && self.export.is_none() {
                Self::tagged(body, path)
            } else {
                body
            },
            end,
        )
    }

    // Render a list of items. Reserve a marker for its omitted suffix while
    // rendering the items: an item that needs that marker is discarded.
    fn sequence_inner(
        &mut self,
        atom: AtomView<'_>,
        path: &mut Vec<usize>,
        depth: usize,
        start: usize,
        limit: usize,
        parent: Parent,
        selection: Option<(&SelectedArguments, Frame)>,
    ) -> (String, usize) {
        self.marker_slots += 1;
        let result = self.sequence_items(atom, path, depth, start, limit, parent, selection);
        self.marker_slots -= 1;
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn sequence_items(
        &mut self,
        atom: AtomView<'_>,
        path: &mut Vec<usize>,
        depth: usize,
        start: usize,
        limit: usize,
        parent: Parent,
        selection: Option<(&SelectedArguments, Frame)>,
    ) -> (String, usize) {
        let operand = matches!(parent, Parent::Operand(..));
        let selected = selection.as_ref().map(|(s, _)| *s);
        let bare_arguments = selected.is_some();
        let first = selected.map_or(0, |s| s.first);
        let total = selected.map_or_else(|| atom.mathml_child_count(), |s| s.total);
        let separator = selected.map_or(&Separator::Standard(ArgumentSeparator::Comma), |s| {
            &s.separator
        });
        let infix = matches!(separator, Separator::Infix(_));
        // A tail probe must never visit arguments outside a selected slice,
        // or render a factor without its multiplicative context.
        let probe_tail = total == atom.mathml_child_count()
            && matches!(separator, Separator::Standard(ArgumentSeparator::Comma));
        let mut limit = self
            .expansions
            .iter()
            .find(|e| e.path == *path)
            .map_or(limit, |e| {
                // The expansion count uses the same coordinates as the marker.
                let offset = selected.map_or(0, |s| first - s.marker_base);
                e.count.saturating_sub(offset).max(1)
            });
        // A compact alternative must retain the ancestors of an expanded part.
        for MathMlExpansion { path: p, .. } in self.expansions {
            if depth > 0
                && p.starts_with(path)
                && p.len() > path.len()
                && (first..total).contains(&p[path.len()])
            {
                limit = limit.max((p[path.len()] + 1).saturating_sub(start));
            }
        }
        // Responsive abbreviation should not replace a short trailing argument
        // or factor with a wider marker. Explicit root page sizes stay exact.
        let limit = if self.export.is_some() {
            total - start
        } else if probe_tail && depth > 0 && atom.mathml_derivative_head().is_none() {
            self.compact_tail_limit(atom, start, limit.min(500))
        } else {
            limit.min(500)
        };
        if matches!(atom, AtomView::Mul(_)) {
            return self.product(atom, path, depth, start, limit, parent);
        }
        if !bare_arguments && let Some((count, head)) = atom.mathml_derivative_head() {
            let AtomView::Fun(f) = atom else {
                unreachable!()
            };
            path.push(count);
            let head = self.render_factor(
                head,
                path,
                depth + 1,
                &mut None,
                self.state_at(depth + 1),
                Parent::DerivativeHead,
            );
            path.pop();
            let mut orders = String::new();
            let mut arguments = String::new();
            let mut end = start;
            for i in start..count.min(start.saturating_add(limit)) {
                if self.failed {
                    break;
                }
                if end > start
                    && (self.nodes == 0 || self.bytes < MAX_LEAF_BYTES || !self.marker_room())
                {
                    self.budget_exhausted = true;
                    break;
                }
                let checkpoint = self.checkpoint();
                path.push(i);
                let mut order = self.render(f.get(i), path, depth + 1);
                path.pop();
                let ordered = self.checkpoint();
                path.push(count + 1 + i);
                let mut argument = self.render(f.get(count + 1 + i), path, depth + 1);
                path.pop();
                if self.marker_overflow(checkpoint.2) && (depth > 0 || end > start) {
                    self.restore(checkpoint);
                    self.budget_exhausted = true;
                    break;
                }
                if depth == 0 && self.budget_exhausted {
                    if end > start {
                        self.restore(checkpoint);
                        break;
                    }
                    // Keep a compact first order, without rendering it again,
                    // and omit its argument.
                    if self.compact_cost(f.get(i), 4).is_some() && ordered.2 == checkpoint.2 {
                        self.restore(ordered);
                    } else {
                        self.restore(checkpoint);
                        path.push(i);
                        order = self.hole(f.get(i), path);
                        path.pop();
                    }
                    path.push(count + 1 + i);
                    argument = self.hole(f.get(count + 1 + i), path);
                    path.pop();
                    self.nodes = 0;
                }
                if i > start {
                    orders.push_str("<mo>,</mo>");
                    arguments.push_str("<mo>,</mo>");
                    self.charge_ascii(2 * "<mo>,</mo>".len());
                }
                orders.push_str(&order);
                arguments.push_str(&argument);
                end = i + 1;
            }
            if start > 0 {
                orders.insert_str(0, "<mtext>⋯</mtext><mo>,</mo>");
                arguments.insert_str(0, "<mtext>⋯</mtext><mo>,</mo>");
            }
            if end < count {
                orders.push_str("<mo>,</mo><mtext>⋯</mtext>");
                arguments.push_str("<mo>,</mo>");
                arguments.push_str(&self.suffix_at(atom, path, end));
            }
            return (
                Self::row(format!(
                    "<msup>{head}{}</msup><mo>&#x2061;</mo>{}",
                    Self::fence(orders),
                    Self::fence(arguments)
                )),
                end,
            );
        }
        let mut body = String::new();
        let explicit = self.expansions.iter().any(|e| e.path == *path);
        let expanded_sum = depth > 0
            && matches!(atom, AtomView::Add(_))
            && (operand || self.multiline_sums || explicit);
        // A wide nested sum needs term boundaries for the browser to wrap it,
        // even when its enclosing product is a short inline term (for example
        // a term of a root sum): a single flat row can never wrap. Unlike an
        // expanded sum, it keeps the layout's detail within its terms.
        let wrapped_sum = expanded_sum
            || (depth > 0
                && matches!(atom, AtomView::Add(_))
                && self.export.is_none()
                && total - start > 1
                && Self::wider_than(atom, PRODUCT_ROW_COST / 2));
        let previous_nested_limit = self.nested_limit;
        let previous_nested_sum_limit = self.nested_sum_limit;
        let previous_depth_limit = self.depth_limit;
        if self.export.is_none() && matches!(atom, AtomView::Add(_)) && (depth == 0 || expanded_sum)
        {
            // Wrapped sums vary the number of complete terms, rather than
            // paying for additional rows by folding each term's factors.
            // Keep the ordinary node/text/depth bounds: if a term exhausts
            // them, the loop retains one navigable sum suffix. A nested sum
            // inside these terms is itself a list of terms: it keeps the
            // layout's limit, rather than spending the page on a single term.
            self.nested_sum_limit = Some(self.nested_sum_limit.unwrap_or(self.nested_limit));
            self.nested_limit = MathMlLayout::DETAILED.nested_limit();
            self.depth_limit = self.depth_limit.max((depth + 4).min(MAX_DEPTH));
        }
        let mut expanded_terms = Vec::new();
        // The larger child budget keeps each term complete; it must not
        // widen the compact layout's fallback rows and prevent mobile wraps.
        let columns = previous_nested_limit.clamp(2, if self.multiline_sums { 6 } else { 8 });
        let markers_before = self.markers.len();
        let mut arguments = Vec::new();
        let wrap = depth == 0 && matches!(atom, AtomView::Add(_));
        const SUM_OPEN: &str = r#"<mrow style="display:inline-flex;flex-wrap:wrap;align-items:baseline;max-width:var(--symbolica-wrap-width,min(650px,80vw));row-gap:.5em">"#;
        if wrap && self.export.is_some() {
            body.push_str(SUM_OPEN);
        }
        let ordered = matches!(separator, Separator::Standard(ArgumentSeparator::Product))
            && total - first > 1;
        let mut product_rows = Vec::new();
        let mut row_cost = 0;
        // Reserve the function head before rendering its arguments, so nested
        // long names cannot evade the text budget while unwinding recursion.
        let head = if !bare_arguments && let AtomView::Fun(f) = atom {
            let head = self.head(f.get_symbol());
            // A long name is markup of this unfinished call: its arguments
            // must leave room for it.
            self.spend(&head);
            Some(head)
        } else {
            None
        };
        let join = match separator {
            Separator::Standard(ArgumentSeparator::Comma) => "<mo>,</mo>".to_owned(),
            Separator::Standard(ArgumentSeparator::Space) => {
                "<mspace width=\"0.167em\"/>".to_owned()
            }
            Separator::Standard(ArgumentSeparator::Product) => {
                self.opts.style.mathml_product(false).into_owned()
            }
            Separator::Infix(op) => Self::operator(&op.symbol).into_owned(),
        };
        let mut previous_numeric = false;
        let mut end = start;
        let mut tail = vec![].into_iter();
        let mut child_state =
            selection.map_or_else(|| self.state_at(depth + 1), |(_, frame)| frame);
        child_state.position.signed = matches!(atom, AtomView::Add(_));
        if ordered {
            child_state.position.parent = Parent::Product;
            child_state.position.role = PrintRole::Factor;
        }
        if child_state.position.signed {
            child_state.position.role = PrintRole::Term;
            child_state.position.parent = Parent::Sum;
        }
        for (i, child) in MathMlChildren::new(atom, start, self.cursors)
            .take((total - start).min(limit + if probe_tail { 4 } else { 0 }))
        {
            if self.failed {
                break;
            }
            if i == start + limit {
                tail = self
                    .compact_tail(atom, path, depth, i, child_state.clone())
                    .into_iter();
            }
            let preview = if i >= start + limit {
                let Some((html, _)) = tail.next() else {
                    break;
                };
                Some(html)
            } else {
                None
            };
            // Stop a page before the budget runs out. Nested lists become one
            // navigable omission instead of emitting an unbounded set of markers.
            if preview.is_none()
                && end > start
                && (self.nodes == 0 || self.bytes < MAX_LEAF_BYTES || !self.marker_room())
            {
                self.budget_exhausted = true;
                break;
            }
            let checkpoint = self.checkpoint();
            // Reserve the escaped operator before visiting the child. It
            // will precede either the next operand or an omission marker.
            if infix && i + 1 < total {
                if let Some(b) = &mut self.export {
                    let Some(remaining) = b.bytes.checked_sub(join.len()) else {
                        self.exceed(Limit::Bytes);
                        break;
                    };
                    b.bytes = remaining;
                }
                if i > start && self.bytes < MAX_LEAF_BYTES + join.len() {
                    self.budget_exhausted = true;
                    break;
                }
                self.bytes = self.bytes.saturating_sub(join.len());
            }
            path.push(i);
            // The length of the item, and of its JSON encoding, as charged
            // when it was rendered.
            let mut settled = preview
                .as_ref()
                .map_or((0, 0), |html| (html.len(), json_escaped_len(html)));
            let mut fragment = preview.unwrap_or_else(|| {
                let parent = if let Separator::Infix(op) = separator {
                    op.operand(i, total)
                } else if matches!(atom, AtomView::Add(_)) {
                    Parent::Sum
                } else if bare_arguments {
                    parent
                } else {
                    Parent::Free
                };
                // Reserve one share for the remaining suffix, never one per operand.
                let more = (ordered || infix) && i + 1 < total.min(start + limit);
                let html = self.with_sibling_budget(usize::from(more), false, |renderer| {
                    renderer.render_factor(
                        child,
                        path,
                        depth + 1,
                        &mut None,
                        child_state.clone(),
                        parent,
                    )
                });
                settled = (html.len(), json_escaped_len(&html));
                if bare_arguments && parent.groups_native(child, PrintMode::MathML) {
                    Self::fence(html)
                } else {
                    html
                }
            });
            // Root pages keep their first bounded preview so opening an
            // oversized item always makes progress. A nested sum with no
            // complete first term should instead omit that whole sum, rather
            // than exposing a tiny tensor as g([n]). Native calls can likewise
            // retain complete arguments before a rejected atomic argument.
            // Explicitly expanded detail is never discarded: like a root page,
            // an expanded sum keeps a bounded preview of its first term, and
            // an item containing an expanded part keeps that part visible.
            // Otherwise "Show more" could reproduce the very same omission.
            let keep_complete_prefix = if self.export.is_none()
                && self.expansions.iter().any(|e| e.path.starts_with(path))
            {
                false
            } else if end > start {
                depth == 0 || matches!(atom, AtomView::Add(_)) || self.budget_holes > checkpoint.4
            } else {
                depth > 0 && matches!(atom, AtomView::Add(_)) && !explicit
            };
            // An item that took the marker of an enclosing list's suffix is
            // discarded, even the only item of a nested list: that list then
            // becomes one omission. A page keeps its first item.
            let overflow = self.marker_overflow(checkpoint.2) && (depth > 0 || end > start);
            if (self.budget_exhausted && keep_complete_prefix) || overflow {
                self.restore(checkpoint);
                self.budget_exhausted = true;
                path.pop();
                break;
            }
            path.pop();
            let mut term_start = body.len();
            let mut table = 0;
            let numeric = matches!(child, AtomView::Num(_));
            let between = match atom {
                AtomView::Add(_) if wrap || wrapped_sum => "<mo form=\"infix\">+</mo>",
                AtomView::Add(_) => "<mo>+</mo>",
                _ if ordered && numeric && previous_numeric => {
                    &self.opts.style.mathml_product(true)
                }
                _ => &join,
            };
            previous_numeric = numeric;
            if ordered {
                // Preserve the selected order, even for reciprocals. Only
                // the row packing and continuation notation are shared
                // with the native (commutative) product.
                let cost = visible_cost(&fragment, PRODUCT_ROW_COST) + usize::from(i > start);
                if !body.is_empty() && row_cost + cost > PRODUCT_ROW_COST {
                    product_rows.push(std::mem::take(&mut body));
                    row_cost = 0;
                    term_start = 0;
                }
                if body.is_empty() {
                    // Each packed row is a table row of its own.
                    table = ROW_MARKUP;
                }
                row_cost += cost;
                body.push_str(r#"<mrow data-symbolica-factor="">"#);
                if i == start && start > first {
                    body.push_str(r#"<mtext>⋯</mtext><mspace width="0.5em"/>"#);
                }
            } else if wrap {
                body.push_str("<mrow data-symbolica-term=\"\" style=\"flex:0 0 auto\">");
            }
            if i > start {
                if matches!(atom, AtomView::Add(_))
                    && let Some(offset) = Self::sign_position(child, &fragment)
                {
                    let minus = "<mo>−</mo>";
                    let negative = fragment[offset..].starts_with(minus);
                    let sign = if !negative {
                        between
                    } else if wrap || wrapped_sum {
                        "<mo form=\"infix\">−</mo>"
                    } else {
                        minus
                    };
                    let end = offset + if negative { minus.len() } else { 0 };
                    if fragment[..offset].contains("<mtable data-symbolica-product=") {
                        // Keep either sign beside the first factor even if the
                        // product later wraps onto several lines.
                        fragment.replace_range(offset..end, sign);
                    } else {
                        body.push_str(sign);
                        if negative {
                            fragment.replace_range(offset..end, "");
                        }
                    }
                } else if !body.ends_with("<mo>−</mo>") {
                    body.push_str(between);
                }
            }
            if infix && i == start && start > first {
                // Keep the prefix and first visible operand together when wrapping.
                body.push_str("<mrow><mtext>⋯</mtext><mspace width=\"0.5em\"/>");
                body.push_str(&fragment);
                body.push_str("</mrow>");
            } else {
                body.push_str(&fragment);
            }
            let cell =
                self.export.is_none() && !ordered && !infix && (bare_arguments || head.is_some());
            if cell {
                arguments.push(fragment);
            }
            if wrap || ordered {
                body.push_str("</mrow>");
            }
            if wrapped_sum {
                expanded_terms.push(body[term_start..].to_owned());
            }
            // The rendered item is already charged. Charge its separators,
            // which may be custom operators of any characters, its fences and
            // the table markup that will hold it, before rendering the next.
            if wrapped_sum {
                table = TERM_MARKUP + ROW_MARKUP.div_ceil(columns);
            } else if cell {
                table = ARGUMENT_CELL_MARKUP;
            }
            let assembled = &body[term_start..];
            self.charge(
                assembled.len().saturating_sub(settled.0) + table,
                json_escaped_len(assembled).saturating_sub(settled.1) + 2 * table,
            );
            end = i + 1;
        }
        if !ordered && !infix && start > first {
            body.insert_str(0, "<mtext>⋯</mtext><mspace width=\"0.5em\"/>");
            if bare_arguments || head.is_some() {
                arguments.insert(0, "<mtext>⋯</mtext>".to_owned());
            }
        }
        let nested_markers = self.markers.len() > markers_before;
        if end < total {
            // Root omissions also open a popup, so ordinary output needs no
            // global pager. The inspection view still offers Previous/Next.
            if ordered {
                body.push_str(r#"<mrow data-symbolica-factor="">"#);
            }
            if !matches!(atom, AtomView::Add(_)) {
                body.push_str(&join);
            }
            let omission = self.suffix_at(atom, path, end - selected.map_or(0, |s| s.marker_base));
            body.push_str(&omission);
            if wrapped_sum {
                expanded_terms.push(omission.clone());
            }
            if ordered {
                body.push_str("</mrow>");
            } else if !infix && (bare_arguments || head.is_some()) {
                arguments.push(omission);
            }
        }
        self.nested_limit = previous_nested_limit;
        self.nested_sum_limit = previous_nested_sum_limit;
        self.depth_limit = previous_depth_limit;
        // The template supplies the infix row. Keep the alternating
        // operands and operators as its direct children for measured wrapping.
        if infix {
            return (body, end);
        }
        // A few wide terms can overflow just as easily as a long sum. Keep
        // their boundaries available to the browser even when the static
        // fallback fits them on one row. Zero cell padding preserves inline
        // spacing; the row gap applies only when the sum actually wraps.
        if wrapped_sum && expanded_terms.len() > 1 {
            body = "<mtable data-symbolica-sum=\"\" data-symbolica-row-gap=\"0.35em\" columnalign=\"left\" rowspacing=\"0\">"
                .to_owned();
            for (row, terms) in expanded_terms.chunks(columns).enumerate() {
                let padding = if row == 0 { "0" } else { "0.35em 0 0" };
                body.push_str(&format!(
                    "<mtr><mtd style=\"padding:{padding}\">{}</mtd></mtr>",
                    Self::row(
                        terms
                            .iter()
                            .map(|term| { format!("<mrow data-symbolica-term=\"\">{term}</mrow>") })
                            .collect()
                    )
                ));
            }
            body.push_str("</mtable>");
        }
        if ordered {
            product_rows.push(body);
            body = Self::product_table(product_rows);
        } else if bare_arguments || head.is_some() {
            // Keep sibling arguments visible when one contains an omission.
            // Native MathML table rows preserve math layout inside each argument.
            if arguments.len() > 1 && (nested_markers || (end < total && arguments.len() > 3)) {
                let last = arguments.len() - 1;
                body = "<mtable columnalign=\"left\" rowspacing=\"0.45em\">".to_owned();
                for (index, argument) in arguments.into_iter().enumerate() {
                    let comma = if index < last { &join } else { "" };
                    body.push_str(&format!("<mtr><mtd>{argument}{comma}</mtd></mtr>"));
                }
                body.push_str("</mtable>");
            }
            if let Some(head) = head {
                body = format!("{}<mo>&#x2061;</mo>{}", head, Self::fence(body));
            }
        }
        if wrap {
            if self.export.is_none() {
                body.insert_str(0, SUM_OPEN);
            }
            body.push_str("</mrow>");
        } else {
            body = Self::row(body);
        }
        (body, end)
    }

    fn product_table(rows: Vec<String>) -> String {
        let rows = rows
            .into_iter()
            .enumerate()
            .map(|(index, r)| {
                // Table cells have browser-default padding on every
                // edge. Products need no outer space: add only the
                // intended gap above continuation rows.
                let padding = if index == 0 { "0" } else { "0.5em 0 0" };
                format!(
                    "<mtr><mtd style=\"padding:{padding}\">{}</mtd></mtr>",
                    Self::row(r)
                )
            })
            .collect::<String>();
        format!(
            "<mtable data-symbolica-product=\"\" data-symbolica-row-gap=\"0.5em\" columnalign=\"left\" rowspacing=\"0\">{rows}</mtable>"
        )
    }

    fn operator(text: &str) -> std::borrow::Cow<'static, str> {
        // ASCII '*' sits above the math axis. Use the centered asterisk operator.
        match text {
            "*" | "∗" => "<mo>∗</mo>".into(),
            "·" => "<mo>·</mo>".into(),
            "×" => "<mo>×</mo>".into(),
            _ => Self::token("mo", text).into(),
        }
    }

    fn product(
        &mut self,
        atom: AtomView<'_>,
        path: &mut Vec<usize>,
        depth: usize,
        start: usize,
        limit: usize,
        parent: Parent,
    ) -> (String, usize) {
        // Every root product needs factor boundaries: even two factors may be
        // wider than the available notebook cell. The browser repacks these
        // rows with the loaded font, while static output keeps a bounded fallback.
        let expanded = self.expansions.iter().any(|e| e.path == *path);
        let multiline = depth == 0 || expanded || matches!(parent, Parent::Operand(..));
        let previous_nested_limit = self.nested_limit;
        if expanded {
            // Reveal factors before spending the entire page budget inside the
            // first few sums. Detailed subexpressions remain independently
            // inspectable. All ordinary traversal limits still apply.
            let count = atom
                .mathml_child_count()
                .saturating_sub(start)
                .min(limit)
                .max(1);
            self.nested_limit = self.nested_limit.min((self.nodes / count / 8).max(1));
        }
        let mut numerator = Vec::new();
        let mut denominator = Vec::new();
        let mut negative = false;
        let mut end = start;
        let mut state = self
            .state
            .child(PrintRole::Factor)
            .with_parent(Parent::Product);
        state.position.unit = true;
        let mut tail = vec![].into_iter();
        let requested_end = start.saturating_add(limit).min(atom.mathml_child_count());
        let mut reserved_tail: Option<std::vec::IntoIter<(String, Option<FractionParts>)>> = None;
        for (i, child) in MathMlChildren::new(atom, start, self.cursors).take(limit + 4) {
            if self.failed {
                break;
            }
            if i == start + limit {
                tail = self
                    .compact_tail(atom, path, depth, i, state.clone())
                    .into_iter();
            }
            let preview = if let Some(tail) = &mut reserved_tail {
                let Some(fragment) = tail.next() else {
                    break;
                };
                Some(fragment)
            } else if i >= start + limit {
                let Some(fragment) = tail.next() else {
                    break;
                };
                Some(fragment)
            } else {
                None
            };
            if preview.is_none()
                && end > start
                && (self.nodes == 0 || self.bytes < MAX_LEAF_BYTES || !self.marker_room())
            {
                self.budget_exhausted = true;
                break;
            }
            let checkpoint = self.checkpoint();
            path.push(i);
            let requested_detail =
                self.export.is_none() && self.expansions.iter().any(|e| e.path.starts_with(path));
            let mut parts = None;
            let previous_multiline_sums = self.multiline_sums;
            self.multiline_sums |= multiline;
            // Keep a small part of the existing page budget for a few following
            // factors. A large sum must not spend the resources needed to show
            // an otherwise compact scalar, such as C_A^4. Defer its formatting
            // until after the prefix so scoped aliases retain visitation order.
            let remaining = requested_end.saturating_sub(i + 1);
            let reserve = if self.export.is_none()
                && depth == 0
                && preview.is_none()
                && (1..=4).contains(&remaining)
            {
                (
                    (64 * remaining).min(self.nodes / 4),
                    (MAX_LEAF_BYTES + 512 * remaining)
                        .min(self.bytes.saturating_sub(MAX_LEAF_BYTES)),
                )
            } else {
                (0, 0)
            };
            self.nodes -= reserve.0;
            // The reserved factors also need markup around their text.
            let mut html = self.with_reserve(reserve.1, 2 * reserve.1, 4 * reserve.1, |renderer| {
                if let Some((html, preview_parts)) = preview {
                    parts = preview_parts;
                    html
                } else {
                    renderer.render_factor(
                        child,
                        path,
                        depth + 1,
                        &mut parts,
                        state.clone(),
                        Parent::Product,
                    )
                }
            });
            self.nodes += reserve.0;
            self.multiline_sums = previous_multiline_sums;
            path.pop();
            // Keep useful prefixes of large sums, functions and denominators.
            // Only roll back a later factor when it still contains a direct
            // atom-level budget refusal; its enclosing product tail is the
            // meaningful omission. Do this before changing signs or fractions.
            // A factor with explicitly expanded detail keeps that detail. A
            // factor that took the marker of the product's suffix is always
            // discarded, unless it is the first factor of a page.
            if (end > start && self.budget_holes > checkpoint.4 && !requested_detail)
                || (self.marker_overflow(checkpoint.2) && (depth > 0 || end > start))
            {
                self.restore(checkpoint);
                self.budget_exhausted = true;
                break;
            }
            if let Some(parts) = parts {
                let n = Self::product_sign(child, parts.numerator, &mut negative);
                if n != "<mn>1</mn>" && n != "<mrow><mn>1</mn></mrow>" {
                    numerator.push(ProductFactor {
                        html: n,
                        needs_fence: false,
                        coefficient: matches!(child, AtomView::Num(_)),
                    });
                }
                denominator.push(parts.denominator);
            } else {
                html = Self::product_sign(child, html, &mut negative);
                if html != "<mrow><mn>1</mn></mrow>" {
                    numerator.push(ProductFactor {
                        html,
                        needs_fence: matches!(child, AtomView::Add(_))
                            || child.mathml_complex_coefficient(),
                        coefficient: matches!(child, AtomView::Num(n) if n.get_coeff_view().is_real()),
                    });
                }
            }
            end = i + 1;
            // The factor itself is charged. Charge the operator, fences and
            // packable row that join it to the others before the next factor:
            // at most one row per factor, which may be a coefficient. The
            // operator may be any character: charge its exact encoding.
            let (operator, operator_json) = [false, true]
                .map(|numeric| {
                    let op = self.opts.style.mathml_product(numeric);
                    (op.len(), json_escaped_len(&op))
                })
                .into_iter()
                .fold((0, 0), |(m, j), (len, json)| (m.max(len), j.max(json)));
            let wrapper =
                if multiline {
                    FACTOR_MARKUP + COEFFICIENT_MARKUP + ROW_MARKUP
                } else {
                    0
                } + if matches!(child, AtomView::Add(_)) || child.mathml_complex_coefficient() {
                    FENCE_MARKUP
                } else {
                    0
                };
            self.charge(operator + wrapper, operator_json + 2 * wrapper);
            // Spend the reserve only on complete, compact factors within the
            // requested page. A larger remainder keeps its navigable omission.
            if self.budget_exhausted {
                if depth > 0 {
                    break;
                }
                self.budget_exhausted = false;
                let retained = self.compact_rendered_tail(
                    atom,
                    path,
                    depth,
                    end..requested_end,
                    state.clone(),
                );
                if retained.is_empty() {
                    self.budget_exhausted = true;
                    break;
                }
                reserved_tail = Some(retained.into_iter());
            }
        }
        self.nested_limit = previous_nested_limit;
        let mut omission =
            (end < atom.mathml_child_count()).then(|| self.suffix_at(atom, path, end));
        let fraction = !denominator.is_empty();
        // A root sum normally wraps between complete terms. A single
        // long product can still be wider than the entire preview pane.
        // Keep compact terms inline and expose the factors of wide ones.
        let multiline = multiline
            || (depth == 1
                && matches!(parent, Parent::Sum)
                && numerator.len().max(denominator.len()) > 1
                && numerator
                    .iter()
                    .chain(&denominator)
                    .map(|factor| visible_cost(&factor.html, PRODUCT_ROW_COST / 2))
                    .sum::<usize>()
                    >= PRODUCT_ROW_COST / 2);
        let sign_in_factor = negative && multiline && !fraction;
        let join = |factors: Vec<ProductFactor>, tail: Option<String>, leading_sign: bool| {
            let mut result = String::new();
            let mut rows = Vec::new();
            let mut row_cost = 0;
            let mut previous_numeric = false;
            // A fraction bar already groups its numerator and denominator.
            // Fence a sum only when it is multiplied by another factor.
            let multiple = !fraction || factors.len() > 1 || tail.is_some();
            for (i, factor) in factors.into_iter().enumerate() {
                let coefficient = factor.coefficient;
                let factor = if multiple && factor.needs_fence {
                    Self::fence(factor.html)
                } else {
                    factor.html
                };
                if multiline {
                    let cost = visible_cost(&factor, PRODUCT_ROW_COST)
                        + usize::from(i > 0)
                        + usize::from(leading_sign && i == 0);
                    if !result.is_empty() && row_cost + cost > PRODUCT_ROW_COST {
                        rows.push(std::mem::take(&mut result));
                        row_cost = 0;
                    }
                    row_cost += cost;
                    result.push_str(if coefficient {
                        "<mrow data-symbolica-factor=\"\" data-symbolica-coefficient=\"\">"
                    } else {
                        "<mrow data-symbolica-factor=\"\">"
                    });
                }
                let mut leading = factor.as_str();
                while let Some(rest) = leading
                    .strip_prefix("<mrow>")
                    .or_else(|| leading.strip_prefix("<msup>"))
                {
                    leading = rest;
                }
                let numeric = leading.starts_with("<mn>");
                if i > 0 && !result.ends_with("<mo>−</mo>") {
                    result.push_str(&self.opts.style.mathml_product(previous_numeric && numeric));
                }
                if leading_sign && i == 0 {
                    result.push_str("<mo>−</mo>");
                }
                result.push_str(&factor);
                if multiline {
                    result.push_str("</mrow>");
                }
                previous_numeric = numeric;
            }
            if result.is_empty() {
                if multiline && (tail.is_some() || leading_sign) {
                    // A reciprocal-only prefix still needs a packable
                    // numerator: 1 and the omitted product share a row.
                    result.push_str("<mrow data-symbolica-factor=\"\">");
                    if leading_sign {
                        result.push_str("<mo>−</mo>");
                    }
                    result.push_str("<mn>1</mn></mrow>");
                } else {
                    result.push_str("<mn>1</mn>");
                }
            }
            if multiline {
                rows.push(result);
                if let Some(tail) = tail {
                    // The omitted suffix is a product factor too. Keep its
                    // leading operator directly inside the factor so browser
                    // packing can replace it with a continuation operator.
                    let tail = tail
                        .strip_prefix("<mrow>")
                        .and_then(|body| body.strip_suffix("</mrow>"))
                        .unwrap_or(&tail);
                    rows.push(format!("<mrow data-symbolica-factor=\"\">{tail}</mrow>"));
                }
                Self::product_table(rows)
            } else {
                Self::row(result)
            }
        };
        let n = join(
            numerator,
            if multiline {
                // The omitted product multiplies the known quotient. Keeping
                // it in the numerator also keeps it in the final visible row.
                omission.take()
            } else {
                None
            },
            sign_in_factor,
        );
        let mut body = if denominator.is_empty() {
            n
        } else {
            let denominator = join(denominator, None, false);
            if multiline {
                // WebKit mislays fractions with direct table arguments. Group
                // each table without changing the numerator or denominator.
                // The browser can move a small denominator into a prefactor
                // when this canonical stacked layout needs continuation rows.
                format!(
                    "<mfrac data-symbolica-product-fraction=\"\">{}{}</mfrac>",
                    Self::row(n),
                    Self::row(denominator)
                )
            } else {
                format!("<mfrac>{n}{denominator}</mfrac>")
            }
        };
        if negative && !sign_in_factor {
            body.insert_str(0, "<mo>−</mo>");
        }
        if start > 0 {
            body.insert_str(0, "<mtext>⋯</mtext><mspace width=\"0.5em\"/>");
        }
        if let Some(omission) = omission {
            body.push_str(&omission);
        }
        (Self::row(body), end)
    }
}

impl<'a> AtomView<'a> {
    fn mathml_children(self) -> crate::atom::ListIterator<'a> {
        match self {
            AtomView::Add(a) => a.iter(),
            AtomView::Mul(a) => a.iter(),
            AtomView::Fun(a) => a.iter(),
            AtomView::Pow(a) => a.iter(),
            _ => unreachable!("MathML sequence iterator requested for a leaf"),
        }
    }

    pub(super) fn format_mathml<W: std::fmt::Write>(
        self,
        f: &mut W,
        options: &RenderOptions,
        state: Frame,
    ) -> Result<bool, std::fmt::Error> {
        let page = self
            .render_mathml_page_with_state(
                options,
                &MathMlPageOptions::new().limit(options.layout.max_terms.unwrap_or(usize::MAX)),
                state,
                None,
                PrintCache::default().scope(None),
            )
            .unwrap();
        f.write_str(&page.fragment())?;
        Ok(false)
    }

    fn mathml_child_count(self) -> usize {
        match self {
            AtomView::Add(a) => a.get_nargs(),
            AtomView::Mul(a) => a.get_nargs(),
            AtomView::Fun(a) => a.get_nargs(),
            AtomView::Pow(_) => 2,
            _ => 0,
        }
    }

    fn mathml_complex_coefficient(self) -> bool {
        let AtomView::Num(n) = self else {
            return false;
        };
        match n.get_coeff_view() {
            CoefficientView::Natural(r, _, i, _) => r != 0 && i != 0,
            CoefficientView::Large(r, i) => !r.is_zero() && !i.is_zero(),
            CoefficientView::Float(r, i) => !r.is_zero() && !i.is_zero(),
            _ => false,
        }
    }

    // der(d1,...,dn,f,x1,...,xn) is displayed as f^(d1,...,dn)(x1,...,xn).
    // Page derivative orders and their corresponding arguments together.
    fn mathml_derivative_head(self) -> Option<(usize, AtomView<'a>)> {
        let AtomView::Fun(f) = self else { return None };
        f.derivative_head()
    }

    fn mathml_item_count(self) -> usize {
        self.mathml_derivative_head()
            .map_or_else(|| self.mathml_child_count(), |(n, _)| n)
    }

    /// Preview one page and keep the paths of omitted subexpressions for
    /// expansion. For repeated requests on the same expression, use
    /// [`Self::render_mathml_page_cached`].
    ///
    /// ```
    /// use symbolica::{parse, printer::{Render, mathml::MathMlPageOptions}};
    ///
    /// let e = parse!("a + b + c + d");
    /// let page = Render::default().mathml_page(&e, &MathMlPageOptions::new().limit(2)).unwrap();
    /// assert_eq!((page.start, page.end, page.total), (0, 2, 4));
    /// assert!(page.is_partial());
    /// ```
    #[deprecated(note = "use Render::mathml_page")]
    pub fn render_mathml_page(
        self,
        options: &PrintOptions,
        page: &MathMlPageOptions<'_>,
    ) -> MathMlPage {
        self.render_mathml_page_with_state(
            &RenderOptions::from(options.clone()).into_mathml(),
            page,
            Frame::ROOT,
            None,
            PrintCache::default().scope(None),
        )
        .unwrap()
    }

    /// Like [`AtomView::render_mathml_page`], reusing the bookmarks in `cursors`
    /// to resume deep pages quickly and optionally consulting a `semantic`
    /// printer for variables and functions.
    pub fn render_mathml_page_cached<'r>(
        self,
        options: &PrintOptions,
        page: &MathMlPageOptions<'_>,
        cursors: &MathMlCursorCache<'_>,
        semantic: Option<&'r mut SemanticPrinter<'r>>,
    ) -> Result<MathMlPage, MathMlAborted> {
        let options = RenderOptions::from(options.clone()).into_mathml();
        if let Some(printer) = semantic {
            let compat = options.legacy();
            Render::new(options)
                .with_try_print(|a, ctx| {
                    printer(a, &compat, &ctx.legacy_state()).map(|r| r.map(PrintFragment::raw))
                })
                .mathml_page_cached(self, page, cursors)
                .map_err(|_| MathMlAborted)
        } else {
            Render::new(options)
                .mathml_page_cached(self, page, cursors)
                .map_err(|_| MathMlAborted)
        }
    }

    pub(super) fn render_mathml_page_with_state<'r>(
        self,
        options: &RenderOptions,
        page: &MathMlPageOptions<'_>,
        state: Frame,
        cursors: Option<&MathMlCursorCache<'_>>,
        printers: MathMlScope<'r>,
    ) -> Result<MathMlPage, MathMlAborted> {
        self.render_mathml_page_within(options, page, state, cursors, printers, MAX_PAGE_BYTES)
    }

    // Render a page whose `<math>` element, including a possible enclosing
    // fence or sign, has at most `max_bytes` bytes, and whose JSON encoding,
    // with its omission metadata, has at most twice as many. The renderer
    // charges assembled markup as it goes and replaces a subtree that would
    // exceed either limit by its omission, so it renders each atom, and calls
    // each custom printer, at most once.
    fn render_mathml_page_within<'r>(
        self,
        options: &RenderOptions,
        page: &MathMlPageOptions<'_>,
        state: Frame,
        cursors: Option<&MathMlCursorCache<'_>>,
        printers: MathMlScope<'r>,
        max_bytes: usize,
    ) -> Result<MathMlPage, MathMlAborted> {
        let mut renderer = Renderer::new(
            options,
            state.clone(),
            page.layout,
            page.limit,
            page.expansions,
            cursors,
            printers,
        );
        renderer.transport = Transport::page(
            max_bytes,
            MAX_PAGE_JSON.min(max_bytes.saturating_mul(2)),
            page.marker_prefix,
        );
        renderer.clamp();
        let max_json = MAX_PAGE_JSON.min(max_bytes.saturating_mul(2));
        let (mut body, start, end, total, opaque, native_items) =
            renderer.page(self, page, &state)?;
        // The single pass above keeps the assembled page within its transport
        // size. Verify the result: a page past any limit is never sent, and
        // is not rendered again either, which would call custom printers a
        // second time. Show a static ellipsis, like an omission past them.
        let wrapper = MATH_OPEN.len() + MATH_CLOSE.len();
        if renderer.export.is_none()
            && (wrapper + body.len() > max_bytes
                || renderer.markers.len() > MAX_MARKERS
                || json_escaped_len(MATH_OPEN)
                    + json_escaped_len(&body)
                    + json_escaped_len(MATH_CLOSE)
                    + renderer.transport.metadata
                    + PAGE_FIELDS
                    > max_json)
        {
            body = STATIC_OMISSION.to_owned();
            renderer.markers.clear();
        }
        Ok(MathMlPage {
            body,
            start,
            end,
            total,
            markers: renderer.markers,
            opaque,
            native_items,
            rejection: renderer.rejection,
        })
    }
}

impl Renderer<'_, '_> {
    // Render the requested items of a page's root: its body, start, end and
    // total, whether a custom printer rendered the root as a single item, and
    // whether the items are the root's own children, which the native renderer
    // laid out.
    #[allow(clippy::type_complexity)]
    fn page(
        &mut self,
        atom: AtomView<'_>,
        page: &MathMlPageOptions<'_>,
        state: &Frame,
    ) -> Result<(String, usize, usize, usize, bool, bool), MathMlAborted> {
        let &MathMlPageOptions {
            start,
            limit,
            expansions,
            ..
        } = page;
        let renderer = self;
        let sequence = matches!(atom, AtomView::Add(_) | AtomView::Mul(_) | AtomView::Fun(_));
        let custom = if matches!(atom, AtomView::Fun(_)) {
            if renderer.hard_limit(atom, 0) {
                Some(Custom::single(renderer.hole(atom, &[])))
            } else {
                let layout = renderer.custom(
                    atom,
                    &mut vec![],
                    state.clone(),
                    state.position.binding(),
                    (start, limit),
                    None,
                );
                if renderer.failed {
                    return Err(MathMlAborted);
                }
                layout.or_else(|| renderer.builtin(atom, &mut vec![], 0).map(Custom::single))
            }
        } else {
            None
        };
        let total = if let Some((_, total)) = custom.as_ref().and_then(|c| c.page) {
            total
        } else if custom.is_none() && sequence {
            atom.mathml_item_count().max(1)
        } else {
            1
        };
        let has_custom = custom.as_ref().is_some_and(|c| c.page.is_none());
        let start = start.min(total - 1);
        let mut native_items = false;
        let (body, end) = if let Some(fragment) = custom {
            (fragment.body, fragment.page.map_or(1, |(end, _)| end))
        } else if sequence
            && atom.mathml_child_count() > 0
            && !atom
                .get_symbol()
                .is_some_and(|s| s.get_name().len() > MAX_LEAF_BYTES)
        {
            // Initial root sums need shorter complete prefixes for the
            // browser's height target. Explicit larger pages and expansions
            // retain their requested term counts in every alternative.
            let limit = if matches!(atom, AtomView::Add(_))
                && limit == DEFAULT_PAGE_SIZE
                && expansions.is_empty()
            {
                limit.min(renderer.nested_limit.max(4))
            } else {
                limit
            };
            native_items = true;
            renderer.sequence(atom, &mut vec![], 0, start, limit.max(1), Parent::Free)
        } else if matches!(atom, AtomView::Fun(_)) && !renderer.hard_limit(atom, 0) {
            // A zero-argument function has already tried custom dispatch above.
            // Do not call a stateful scoped renderer twice for the same atom.
            (
                renderer
                    .sequence(atom, &mut vec![], 0, 0, limit.max(1), Parent::Free)
                    .0,
                1,
            )
        } else {
            (renderer.render(atom, &mut vec![], 0), 1)
        };
        if renderer.failed {
            return Err(MathMlAborted);
        }
        Ok((body, start, end, total, has_custom, native_items))
    }
}

const _: () = {
    const fn shareable<T: Send + Sync>() {}
    shareable::<MathMlCursorCache<'static>>();
    shareable::<MathMlPage>();
};

#[cfg(test)]
#[allow(deprecated)]
mod tests {
    use super::*;
    use crate::parse;

    fn scoped_page<'r>(
        input: &str,
        layout: usize,
        semantic: &'r mut SemanticPrinter<'r>,
    ) -> Result<MathMlPage, MathMlAborted> {
        let expression = crate::parse!(input);
        let cursors = MathMlCursorCache::new(expression.as_view());
        expression.as_view().render_mathml_page_cached(
            &PrintOptions::new(),
            &MathMlPageOptions::new().layout(MathMlLayout::new(layout).unwrap()),
            &cursors,
            Some(semantic),
        )
    }

    #[test]
    fn native_polynomial_tails_use_rendered_script_width() {
        let expression = parse!("19380*x*y^3*z^16+q");
        for layout in 0..MathMlLayout::COUNT {
            let page = expression.as_view().render_mathml_page(
                &PrintOptions::new(),
                &MathMlPageOptions::new().layout(MathMlLayout::new(layout).unwrap()),
            );
            assert!(page.markers.is_empty(), "layout {layout}: {}", page.html());
            assert!(page.html().contains("<mn>16</mn>"));
        }
        let long = parse!("f(19380*x*long_variable_y^3*long_variable_z^16+q)");
        let page = long.as_view().render_mathml_page(
            &PrintOptions::new(),
            &MathMlPageOptions::new().layout(MathMlLayout::new(5).unwrap()),
        );
        assert!(!page.markers.is_empty());
    }

    #[test]
    fn expanded_sum_keeps_complete_terms_in_every_responsive_layout() {
        let sum = parse!("(x+y+z+w)^20").expand();
        let expression = &sum * parse!("1+a");
        let cursors = MathMlCursorCache::new(expression.as_view());
        let initial = expression.as_view().render_mathml_page(
            &PrintOptions::new(),
            &MathMlPageOptions::new().layout(MathMlLayout::new(1).unwrap()),
        );
        let omitted = initial
            .markers
            .iter()
            .find(|marker| matches!(cursors.locate(&marker.path), Some(AtomView::Add(_))))
            .unwrap();
        let count = omitted.start + 25;
        for layout in 0..MathMlLayout::COUNT {
            let page = expression.as_view().render_mathml_page(
                &PrintOptions::new(),
                &MathMlPageOptions::new()
                    .layout(MathMlLayout::new(layout).unwrap())
                    .expansions(&[MathMlExpansion::new(omitted.path.clone(), count)]),
            );
            assert!(
                page.markers
                    .iter()
                    .all(|marker| marker.path == omitted.path),
                "layout {layout}: {}",
                page.html()
            );
            assert_eq!(page.markers.len(), 1);
            assert_eq!(page.markers[0].start, count);
            assert!(page.html().contains("data-symbolica-sum"));
        }
    }

    #[test]
    fn short_nested_sums_retain_wrappable_terms() {
        for input in [
            "c*(a*b*d*e*f*g+h*i*j*k*l*m)",
            "c*(a*b*d*e*f*g+h*i*j*k*l*m+n*o*p*q*r*s)",
        ] {
            let html = page(input);
            assert!(html.contains("data-symbolica-sum=\"\""), "{html}");
            assert!(html.contains("data-symbolica-term=\"\""), "{html}");
            // Reflow can make these sums tall, so their fences must stretch.
            assert!(!html.contains("stretchy=\"false\""), "{html}");
            assert!(!html.contains("data-symbolica-marker="), "{html}");
        }
    }

    #[test]
    fn scoped_atoms_precede_soft_abbreviation_and_keep_power_groups() {
        let fragment = "<mi>u</mi><mi>v</mi>";
        let target = crate::symbol!("mathml_scoped::target");
        let mut semantic = |atom: AtomView<'_>, _: &PrintOptions, _: &PrintState| {
            Ok((atom.get_symbol() == Some(target)).then(|| fragment.to_owned()))
        };
        let root = scoped_page("mathml_scoped::target(a,b,c,d,e)", 7, &mut semantic).unwrap();
        assert_eq!((root.start, root.end, root.total), (0, 1, 1));
        assert!(root.opaque);
        assert!(root.markers.is_empty());
        let nested =
            scoped_page("f(g(mathml_scoped::target(a,b,c,d,e)))", 7, &mut semantic).unwrap();
        assert!(
            nested
                .html()
                .contains(&Renderer::tagged(fragment.into(), &[0, 0]))
        );
        assert!(nested.markers.is_empty(), "{}", nested.html());

        let mut states = Vec::new();
        let mut semantic = |atom: AtomView<'_>, _: &PrintOptions, state: &PrintState| {
            states.push((atom.get_symbol().unwrap(), *state));
            Ok(Some(fragment.to_owned()))
        };
        let power = scoped_page(
            "mathml_scoped::base^mathml_scoped::exponent",
            0,
            &mut semantic,
        )
        .unwrap();
        assert!(power.html().contains(&format!(
            "<msup>{}{}</msup>",
            Renderer::tagged(fragment.into(), &[0]),
            Renderer::tagged(fragment.into(), &[1])
        )));
        assert_eq!(states.len(), 2);
        assert!(states[0].1.in_exp_base);
        assert!(states[1].1.in_exp);
    }

    #[test]
    fn compact_tails_use_tensor_notation_and_preserve_callback_order() {
        let metric = crate::symbol!("mathml_compact::metric");
        let fragment = concat!(
            "<mmultiscripts><mi>g</mi><none/>",
            "<msub><mi>ρ</mi><mn>2</mn></msub><none/>",
            "<msub><mi>ν</mi><mn>2</mn></msub></mmultiscripts>"
        );
        for input in [
            "a*b*mathml_compact::metric(mink(4,rho),mink(4,nu)) + c*d*mathml_compact::metric(mink(4,rho),mink(4,nu))",
            "outer(inner(a,b,mathml_compact::metric(mink(4,rho),mink(4,nu))))",
            "outer(a+b+mathml_compact::metric(mink(4,rho),mink(4,nu)))",
        ] {
            let mut full_order = Vec::new();
            let mut full = |atom: AtomView<'_>, _: &PrintOptions, state: &PrintState| {
                full_order.push((atom.get_symbol().unwrap(), state.level, state.in_product));
                Ok((atom.get_symbol() == Some(metric)).then(|| fragment.to_owned()))
            };
            let expected = scoped_page(input, 0, &mut full).unwrap();
            assert!(expected.markers.is_empty());
            let mut compact_order = Vec::new();
            let mut semantic = |atom: AtomView<'_>, _: &PrintOptions, state: &PrintState| {
                compact_order.push((atom.get_symbol().unwrap(), state.level, state.in_product));
                Ok((atom.get_symbol() == Some(metric)).then(|| fragment.to_owned()))
            };
            let actual = scoped_page(input, 5, &mut semantic).unwrap();
            assert!(actual.markers.is_empty(), "{}", actual.html());
            assert!(actual.html().contains(fragment));
            assert_eq!(compact_order, full_order);
        }
    }

    #[test]
    fn compact_semantic_powers_keep_context_and_fraction_parts() {
        let casimir = crate::symbol!("mathml_compact_power::casimir");
        let fragment = "<msub><mi>C</mi><mi>A</mi></msub>";
        for exponent in ["2", "-1"] {
            let input = format!("outer(a*b*mathml_compact_power::casimir(adj(8))^{exponent})");
            let mut states = Vec::new();
            let mut semantic = |atom: AtomView<'_>, _: &PrintOptions, state: &PrintState| {
                if atom.get_symbol() == Some(casimir) {
                    states.push(*state);
                    Ok(Some(fragment.to_owned()))
                } else {
                    Ok(None)
                }
            };
            let actual = scoped_page(&input, 5, &mut semantic).unwrap();
            assert!(actual.markers.is_empty(), "{}", actual.html());
            assert!(actual.html().contains(fragment));
            assert_eq!(states.len(), 1);
            assert!(states[0].in_exp_base);
            if exponent == "-1" {
                assert_eq!(actual.html().matches("<mfrac>").count(), 1);
                assert!(!actual.html().contains("<mn>1</mn>"));
            }
        }
    }

    #[test]
    fn semantic_tail_probes_reject_wide_partial_and_oversized_fragments() {
        let target = crate::symbol!("mathml_compact_reject::target");
        for fragment in [
            "<mi>long_visible_name</mi>".to_owned(),
            format!("<mi>{}</mi>", "x".repeat(MAX_LEAF_BYTES)),
            format!(
                "{}<mi>g</mi>{}",
                "<mrow>".repeat(500),
                "</mrow>".repeat(500)
            ),
        ] {
            let mut semantic = |atom: AtomView<'_>, _: &PrintOptions, _: &PrintState| {
                Ok((atom.get_symbol() == Some(target)).then(|| fragment.clone()))
            };
            let actual = scoped_page(
                "outer(a*b*mathml_compact_reject::target(a,b,c,d,e))",
                5,
                &mut semantic,
            )
            .unwrap();
            assert_eq!(actual.markers.len(), 1);
            assert_eq!(actual.markers[0].start, 2);
            assert_eq!(actual.markers[0].path, [0]);
            assert!(!actual.html().contains(&fragment));
        }

        let mut calls = 0;
        let mut failing = |atom: AtomView<'_>, _: &PrintOptions, _: &PrintState| {
            if atom.get_symbol() == Some(target) {
                calls += 1;
                Err(MathMlAborted)
            } else {
                Ok(None)
            }
        };
        assert!(
            scoped_page(
                "outer(a*b*mathml_compact_reject::target(a,b,c,d,e))",
                5,
                &mut failing
            )
            .is_err()
        );
        assert_eq!(calls, 1);
    }

    #[test]
    fn semantic_tail_probes_restore_output_but_bound_speculative_work() {
        let target = crate::symbol!("mathml_compact_budget::target");
        let expression = parse!("f(mathml_compact_budget::target(a,b,c,d,e))");
        let options = PrintOptions::new();
        let mut calls = 0;
        let fragment = "<msup><mi>g</mi><mi>μ</mi></msup>";
        let mut semantic = |atom: AtomView<'_>, _: PrintContext<'_>| {
            assert_eq!(atom.get_symbol(), Some(target));
            calls += 1;
            Ok(Some(PrintFragment::raw(fragment).into()))
        };
        let mut cache = PrintCache::default();
        let mut renderer = Renderer {
            opts: &options.clone().into(),
            state: Frame::ROOT,
            cursors: None,
            nodes: 2,
            bytes: MAX_TEXT_BYTES,
            transport: Transport::UNBOUNDED,
            marker_slots: 0,
            static_omissions: 0,
            budget_exhausted: false,
            budget_holes: 0,
            nested_limit: 2,
            nested_sum_limit: None,
            depth_limit: MAX_DEPTH,
            expansions: &[],
            multiline_sums: false,
            markers: vec![],
            printers: cache.scope(Some(&mut semantic)),
            probing_compact_tail: false,
            compact_probe_remaining: 2,
            failed: false,
            rejection: None,
            export: None,
        };
        let before = renderer.checkpoint();
        for _ in 0..3 {
            assert!(
                renderer
                    .compact_tail(expression.as_view(), &mut vec![], 1, 0, Frame::ROOT,)
                    .is_empty()
            );
            assert_eq!(renderer.checkpoint(), before);
        }
        assert_eq!(renderer.compact_probe_remaining, 0);
        drop(renderer);
        assert_eq!(calls, 2);

        // If a later sibling is too wide, the earlier accepted fragment must
        // not consume output budget or leave a stray marker behind.
        let expression =
            parse!("f(mathml_compact_budget::target(a),mathml_compact_budget::target(b))");
        let mut calls = 0;
        let mut semantic = |_: AtomView<'_>, _: PrintContext<'_>| {
            calls += 1;
            Ok(Some(
                PrintFragment::raw(
                    if calls == 1 {
                        fragment
                    } else {
                        "<mi>very_wide</mi>"
                    }
                    .to_owned(),
                )
                .into(),
            ))
        };
        let mut cache = PrintCache::default();
        let mut renderer = Renderer {
            opts: &options.clone().into(),
            state: Frame::ROOT,
            cursors: None,
            nodes: MAX_NODES,
            bytes: MAX_TEXT_BYTES,
            transport: Transport::UNBOUNDED,
            marker_slots: 0,
            static_omissions: 0,
            budget_exhausted: false,
            budget_holes: 0,
            nested_limit: 2,
            nested_sum_limit: None,
            depth_limit: MAX_DEPTH,
            expansions: &[],
            multiline_sums: false,
            markers: vec![],
            printers: cache.scope(Some(&mut semantic)),
            probing_compact_tail: false,
            compact_probe_remaining: MAX_NODES,
            failed: false,
            rejection: None,
            export: None,
        };
        let before = renderer.checkpoint();
        assert!(
            renderer
                .compact_tail(expression.as_view(), &mut vec![], 1, 0, Frame::ROOT,)
                .is_empty()
        );
        assert_eq!(renderer.checkpoint(), before);
        assert_eq!(renderer.compact_probe_remaining, MAX_NODES - 2);
    }

    #[test]
    fn compact_semantic_tails_preserve_explicit_root_page_sizes() {
        let target = crate::symbol!("mathml_compact_root::target");
        let expression = parse!("a*b*mathml_compact_root::target(a,b,c,d,e)");
        let cursors = MathMlCursorCache::new(expression.as_view());
        let mut semantic = |atom: AtomView<'_>, _: &PrintOptions, _: &PrintState| {
            assert_ne!(atom.get_symbol(), Some(target));
            Ok(None)
        };
        for layout in 0..MathMlLayout::COUNT {
            let page = expression
                .as_view()
                .render_mathml_page_cached(
                    &PrintOptions::new(),
                    &MathMlPageOptions::new()
                        .limit(1)
                        .layout(MathMlLayout::new(layout).unwrap()),
                    &cursors,
                    Some(&mut semantic),
                )
                .unwrap();
            assert_eq!((page.start, page.end, page.total), (0, 1, 3));
            assert_eq!(page.markers.len(), 1);
            assert_eq!(page.markers[0].start, 1);
        }
    }

    #[test]
    fn compact_semantic_leaves_use_the_actual_remaining_byte_budget() {
        for fragment in [
            "<mmultiscripts><mi>g</mi><none/><msub><mi>μ</mi><mn>3</mn></msub><none/><msub><mi>ν</mi><mn>3</mn></msub></mmultiscripts>",
            "<mrow><mo>(</mo><msub><mi>k</mi><mn>0</mn></msub><mo>·</mo><msub><mi>k</mi><mn>1</mn></msub><mo>)</mo></mrow>",
        ] {
            let expression = parse!("mathml_compact_bytes::leaf(mink(4,mu),mink(4,nu))");
            let options = PrintOptions::new();
            let mut calls = 0;
            let mut semantic = |_: AtomView<'_>, _: PrintContext<'_>| {
                calls += 1;
                Ok(Some(PrintFragment::raw(fragment).into()))
            };
            let mut cache = PrintCache::default();
            let mut renderer = Renderer {
                opts: &options.clone().into(),
                state: Frame::ROOT,
                cursors: None,
                nodes: 100,
                bytes: 512,
                transport: Transport::UNBOUNDED,
                marker_slots: 0,
                static_omissions: 0,
                budget_exhausted: false,
                budget_holes: 0,
                nested_limit: 1,
                nested_sum_limit: None,
                depth_limit: 2,
                expansions: &[],
                multiline_sums: false,
                markers: vec![],
                printers: cache.scope(Some(&mut semantic)),
                probing_compact_tail: false,
                compact_probe_remaining: MAX_NODES,
                failed: false,
                rejection: None,
                export: None,
            };
            let html = renderer.render(expression.as_view(), &mut vec![0, 1], 3);
            assert!(html.contains(fragment), "{html}");
            assert!(renderer.markers.is_empty());
            assert!(!renderer.budget_exhausted);
            assert_eq!(renderer.bytes, 512 - html.len());
            assert_eq!(
                renderer.nodes,
                100 - html.bytes().filter(|c| *c == b'<').count()
            );
            drop(renderer);
            assert_eq!(calls, 1);
        }
    }

    #[test]
    fn semantic_node_exhaustion_keeps_complete_nested_sum_terms() {
        for (name, fragment) in [
            (
                "g",
                "<mmultiscripts><mi>g</mi><none/><msub><mi>μ</mi><mn>3</mn></msub><none/><msub><mi>ν</mi><mn>3</mn></msub></mmultiscripts>",
            ),
            (
                "dot",
                "<mrow><mo>(</mo><msub><mi>k</mi><mn>0</mn></msub><mo>·</mo><msub><mi>k</mi><mn>1</mn></msub><mo>)</mo></mrow>",
            ),
        ] {
            let expression = parse!(&format!(
                "{name}(mink(4,mu),mink(4,nu))+{name}(mink(4,rho),mink(4,sigma))"
            ));
            let leaf_cost = fragment.bytes().filter(|c| *c == b'<').count() + 2;
            let options = PrintOptions::new();
            let mut calls = 0;
            let mut semantic = |atom: AtomView<'_>, _: PrintContext<'_>| {
                assert!(
                    atom.get_symbol()
                        .unwrap()
                        .get_name()
                        .ends_with(&format!("::{name}"))
                );
                calls += 1;
                Ok(Some(PrintFragment::raw(fragment).into()))
            };
            let mut cache = PrintCache::default();
            let mut renderer = Renderer {
                opts: &options.clone().into(),
                state: Frame::ROOT,
                cursors: None,
                nodes: 2 * leaf_cost - 1,
                bytes: MAX_TEXT_BYTES,
                transport: Transport::UNBOUNDED,
                marker_slots: 0,
                static_omissions: 0,
                budget_exhausted: false,
                budget_holes: 0,
                nested_limit: 500,
                nested_sum_limit: None,
                depth_limit: 2,
                expansions: &[],
                multiline_sums: false,
                markers: vec![],
                printers: cache.scope(Some(&mut semantic)),
                probing_compact_tail: false,
                compact_probe_remaining: MAX_NODES,
                failed: false,
                rejection: None,
                export: None,
            };
            let (html, end) =
                renderer.sequence(expression.as_view(), &mut vec![0], 1, 0, 25, Parent::Free);
            assert_eq!(end, 1, "{html}");
            assert_eq!(html.matches(fragment).count(), 1, "{html}");
            assert!(!html.contains("&#x2061;"), "{html}");
            assert_eq!(renderer.markers.len(), 1);
            assert_eq!(renderer.markers[0].path, [0]);
            assert_eq!(renderer.markers[0].start, 1);
            assert_eq!(renderer.nodes, leaf_cost - 1);
            assert!(renderer.budget_exhausted);
            drop(renderer);
            assert_eq!(calls, 2);
        }
    }

    #[test]
    fn incomplete_first_nested_sum_term_becomes_one_sum_omission() {
        let expression = parse!("g(mink(4,mu),mink(4,nu))+g(mink(4,rho),mink(4,sigma))");
        let fragment = "<msup><mi>g</mi><mrow><mi>μ</mi><mi>ν</mi></mrow></msup>";
        let tagged = Renderer::tagged(fragment.to_owned(), &[0, 0]);
        let leaf_nodes = tagged.bytes().filter(|c| *c == b'<').count();
        for (nodes, bytes) in [
            (leaf_nodes - 1, MAX_TEXT_BYTES),
            (MAX_NODES, tagged.len() - 1),
        ] {
            let options = PrintOptions::new();
            let mut calls = 0;
            let mut semantic = |_: AtomView<'_>, _: PrintContext<'_>| {
                calls += 1;
                Ok(Some(PrintFragment::raw(fragment).into()))
            };
            let mut cache = PrintCache::default();
            let mut renderer = Renderer {
                opts: &options.clone().into(),
                state: Frame::ROOT,
                cursors: None,
                nodes,
                bytes,
                transport: Transport::UNBOUNDED,
                marker_slots: 0,
                static_omissions: 0,
                budget_exhausted: false,
                budget_holes: 0,
                nested_limit: 500,
                nested_sum_limit: None,
                depth_limit: 32,
                expansions: &[],
                multiline_sums: true,
                markers: vec![],
                printers: cache.scope(Some(&mut semantic)),
                probing_compact_tail: false,
                compact_probe_remaining: MAX_NODES,
                failed: false,
                rejection: None,
                export: None,
            };
            let (html, end) =
                renderer.sequence(expression.as_view(), &mut vec![0], 1, 0, 25, Parent::Free);
            assert_eq!(end, 0, "{html}");
            assert!(!html.contains("&#x2061;"), "{html}");
            assert_eq!(renderer.markers.len(), 1);
            assert_eq!(renderer.markers[0].path, [0]);
            assert_eq!(renderer.markers[0].start, 0);
            assert_eq!((renderer.nodes, renderer.bytes), (nodes, bytes));
            assert!(renderer.budget_exhausted);
            drop(renderer);
            assert_eq!(calls, 1);
        }
    }

    #[test]
    fn exhausted_atomic_product_factor_moves_to_the_product_tail() {
        let fragment = "<msup><mi>g</mi><mrow><mi>μ</mi><mi>ν</mi></mrow></msup>";
        let tagged = Renderer::tagged(fragment.to_owned(), &[0]);
        let leaf_nodes = tagged.bytes().filter(|c| *c == b'<').count();
        for power in [false, true] {
            let input = (0..7)
                .map(|i| format!("g(k{i}){}", if power { "^2" } else { "" }))
                .collect::<Vec<_>>()
                .join("*");
            let expression = parse!(&input);
            let cost = leaf_nodes + if power { 2 } else { 0 };
            let byte_limit = MAX_LEAF_BYTES + if power { tagged.len() + 16 } else { 1 };
            for (nodes, bytes) in [(2 * cost - 1, MAX_TEXT_BYTES), (MAX_NODES, byte_limit)] {
                let options = PrintOptions::new();
                let mut calls = 0;
                let mut semantic = |atom: AtomView<'_>, _: PrintContext<'_>| {
                    assert!(matches!(atom, AtomView::Fun(_)));
                    calls += 1;
                    Ok(Some(PrintFragment::raw(fragment).into()))
                };
                let mut cache = PrintCache::default();
                let mut renderer = Renderer {
                    opts: &options.clone().into(),
                    state: Frame::ROOT,
                    cursors: None,
                    nodes,
                    bytes,
                    transport: Transport::UNBOUNDED,
                    marker_slots: 0,
                    static_omissions: 0,
                    budget_exhausted: false,
                    budget_holes: 0,
                    nested_limit: 500,
                    nested_sum_limit: None,
                    depth_limit: 32,
                    expansions: &[],
                    multiline_sums: false,
                    markers: vec![],
                    printers: cache.scope(Some(&mut semantic)),
                    probing_compact_tail: false,
                    compact_probe_remaining: MAX_NODES,
                    failed: false,
                    rejection: None,
                    export: None,
                };
                let (html, end) =
                    renderer.product(expression.as_view(), &mut vec![], 0, 0, 25, Parent::Free);
                assert_eq!(end, 1, "{html}");
                assert_eq!(html.matches(fragment).count(), 1, "{html}");
                assert!(!html.contains("&#x2061;"), "{html}");
                assert_eq!(renderer.markers.len(), 1);
                assert!(renderer.markers[0].path.is_empty());
                assert_eq!(renderer.markers[0].start, 1);
                assert_eq!(renderer.nodes, nodes - cost);
                assert!(renderer.bytes <= bytes);
                assert!(renderer.budget_exhausted);
                drop(renderer);
                assert_eq!(
                    calls,
                    if bytes == MAX_TEXT_BYTES || power {
                        2
                    } else {
                        1
                    }
                );
            }
        }
    }

    #[test]
    fn native_function_keeps_complete_arguments_before_a_budget_refusal() {
        for count in [200, 400] {
            let arguments = (0..count)
                .map(|i| format!("g(k{i})"))
                .collect::<Vec<_>>()
                .join(",");
            let expression = parse!(&format!("a*f({arguments})"));
            let metric = crate::symbol!("g");
            let fragment = "<msup><mi>g</mi><mrow><mi>μ</mi><mi>ν</mi></mrow></msup>";
            let cursors = MathMlCursorCache::new(expression.as_view());
            let mut calls = 0;
            let mut semantic = |atom: AtomView<'_>, _: &PrintOptions, _: &PrintState| {
                Ok((atom.get_symbol() == Some(metric)).then(|| {
                    calls += 1;
                    fragment.to_owned()
                }))
            };
            let page = expression
                .as_view()
                .render_mathml_page_cached(
                    &PrintOptions::new(),
                    &MathMlPageOptions::new(),
                    &cursors,
                    Some(&mut semantic),
                )
                .unwrap();
            assert_eq!((page.end, page.total), (2, 2));
            assert_eq!(
                page.html().matches("&#x2061;").count(),
                1,
                "{}",
                page.html()
            );
            assert!(page.html().matches(fragment).count() > 1);
            if count == 200 {
                // Moderate scripted output fits the initial preview, although its
                // markup exceeded the old allowance.
                assert!(page.markers.is_empty());
                assert_eq!(page.html().matches(fragment).count(), count);
            } else {
                assert_eq!(page.markers.len(), 1);
                assert_eq!(page.markers[0].path, [1]);
                assert!(page.markers[0].start > 0);
            }
            assert!(calls <= count);
        }
    }

    #[test]
    fn compound_function_and_power_factors_keep_useful_sum_previews() {
        let sum = (0..1600)
            .map(|i| format!("x{i}^2"))
            .collect::<Vec<_>>()
            .join("+");
        for input in [
            format!("a*f({sum})"),
            format!("a*({sum})^2"),
            format!("a/({sum})"),
        ] {
            let expression = parse!(&input);
            let page = expression
                .as_view()
                .render_mathml_page(&PrintOptions::new(), &MathMlPageOptions::new());
            assert_eq!((page.end, page.total), (2, 2), "{}", page.html());
            assert!(page.html().contains("<mi>x"), "{}", page.html());
            assert!(page.markers.iter().any(|m| m.path == [1, 0] && m.start > 0));
            assert!(page.markers.iter().all(|m| !m.path.is_empty()));
        }
    }

    #[test]
    fn semantic_node_exhaustion_does_not_leave_raw_heads_in_polynomials() {
        let terms = (0..60)
            .map(|i| format!("dot(p,k{i})^2*dot(k{i},k{i})^2*dot(p,p)"))
            .collect::<Vec<_>>()
            .join("+");
        let expression = parse!(&format!("a*({terms})"));
        let dot = crate::symbol!("dot");
        let fragment = "<mrow><mo>(</mo><msub><mi>k</mi><mn>0</mn></msub><mo>·</mo><msub><mi>k</mi><mn>1</mn></msub><mo>)</mo></mrow>";
        let cursors = MathMlCursorCache::new(expression.as_view());
        let mut calls = 0;
        let mut semantic = |atom: AtomView<'_>, _: &PrintOptions, _: &PrintState| {
            calls += 1;
            Ok((atom.get_symbol() == Some(dot)).then(|| fragment.to_owned()))
        };
        let page = expression
            .as_view()
            .render_mathml_page_cached(
                &PrintOptions::new(),
                &MathMlPageOptions::new(),
                &cursors,
                Some(&mut semantic),
            )
            .unwrap();
        assert!(page.html().contains(fragment));
        assert!(!page.html().contains("&#x2061;"), "{}", page.html());
        assert_eq!(page.markers.len(), 1);
        assert_eq!(page.markers[0].path, [1]);
        assert!(page.markers[0].start > 0);
        assert_eq!((page.end, page.total), (2, 2));
        assert!(calls < MAX_NODES);
    }

    #[test]
    fn scoped_errors_stop_dispatch_and_hard_guards_precede_callbacks() {
        let mut calls = 0;
        let mut fail = |_: AtomView<'_>, _: &PrintOptions, _: &PrintState| {
            calls += 1;
            Err(MathMlAborted)
        };
        assert!(scoped_page("f(a,b,c)", 0, &mut fail).is_err());
        assert_eq!(calls, 1);

        let long_name = "x".repeat(MAX_LEAF_BYTES + 1);
        let mut forbidden = |_: AtomView<'_>,
                             _: &PrintOptions,
                             _: &PrintState|
         -> Result<Option<String>, MathMlAborted> {
            panic!("hard limit must run before scoped dispatch")
        };
        assert!(
            !scoped_page(&long_name, 0, &mut forbidden)
                .unwrap()
                .markers
                .is_empty()
        );

        let input = format!("{}x{}", "f(".repeat(64), ")".repeat(64));
        let expression = crate::parse!(&input);
        let cursors = MathMlCursorCache::new(expression.as_view());
        let mut semantic = |_: AtomView<'_>, _: &PrintOptions, state: &PrintState| {
            assert!(state.level < 64);
            Ok(None)
        };
        let page = expression
            .as_view()
            .render_mathml_page_cached(
                &PrintOptions::new(),
                &MathMlPageOptions::new().expansions(&[MathMlExpansion::new(vec![0; 64], 1)]),
                &cursors,
                Some(&mut semantic),
            )
            .unwrap();
        assert!(page.markers.iter().any(|marker| marker.path.len() == 64));
    }

    #[test]
    fn declining_scoped_printer_preserves_global_callback_abbreviation() {
        let _ = crate::symbol!(
            "mathml_scoped_decline::target",
            print = |_, _, _| { Some("<mi>global</mi>".into()) }
        );
        let input = "f(g(mathml_scoped_decline::target(a,b,c,d,e)))";
        let expression = crate::parse!(input);
        for layout in 0..MathMlLayout::COUNT {
            let expected = expression.as_view().render_mathml_page(
                &PrintOptions::new(),
                &MathMlPageOptions::new().layout(MathMlLayout::new(layout).unwrap()),
            );
            let mut decline = |_: AtomView<'_>, _: &PrintOptions, _: &PrintState| Ok(None);
            let actual = scoped_page(input, layout, &mut decline).unwrap();
            assert_eq!(actual.html(), expected.html());
            assert_eq!(
                (actual.start, actual.end, actual.total),
                (expected.start, expected.end, expected.total)
            );
            assert_eq!(actual.markers.len(), expected.markers.len());
            for (actual, expected) in actual.markers.iter().zip(&expected.markers) {
                assert_eq!(
                    (&actual.path, actual.start),
                    (&expected.path, expected.start)
                );
            }
        }
    }

    #[test]
    fn scoped_budget_rejection_restores_native_function_paging() {
        for fragment in [format!("<mi>{}</mi>", "μ".repeat(2040)), "<m/>".repeat(999)] {
            let mut semantic = |atom: AtomView<'_>, _: &PrintOptions, _: &PrintState| {
                Ok(matches!(atom, AtomView::Fun(_)).then(|| fragment.clone()))
            };
            let page = scoped_page("f(a,b,c)", 0, &mut semantic).unwrap();
            assert!(!page.opaque);
            assert_eq!((page.start, page.end, page.total), (0, 3, 3));
            assert!(page.markers.is_empty(), "{}", page.html());
            assert!(page.html().contains("<mi>a</mi>"));
            assert!(!page.html().contains("μ"));
        }
    }

    #[test]
    fn custom_output_accounts_for_utf8_elements_and_its_wrapper() {
        let options = PrintOptions::new();
        let atom = crate::parse!("x");
        let mut cache = PrintCache::default();
        let mut renderer = Renderer {
            opts: &options.clone().into(),
            state: Frame::ROOT,
            cursors: None,
            nodes: MAX_NODES,
            bytes: MAX_TEXT_BYTES,
            transport: Transport::UNBOUNDED,
            marker_slots: 0,
            static_omissions: 0,
            budget_exhausted: false,
            budget_holes: 0,
            nested_limit: 500,
            nested_sum_limit: None,
            depth_limit: MAX_DEPTH,
            expansions: &[],
            multiline_sums: false,
            markers: vec![],
            printers: cache.scope(None),
            probing_compact_tail: false,
            compact_probe_remaining: MAX_NODES,
            failed: false,
            rejection: None,
            export: None,
        };
        let raw_layout = |renderer: &mut Renderer<'_, '_>, mut path: Vec<usize>, raw: String| {
            renderer.render_layout(
                &PrintFragment::raw(raw),
                atom.as_view(),
                &mut path,
                Parent::Free,
                (0, 25),
                true,
            )
        };
        let before = renderer.checkpoint();
        let utf8 = format!("<mi>{}</mi>", "μ".repeat(2040));
        assert!(utf8.len() <= MAX_LEAF_BYTES);
        assert!(raw_layout(&mut renderer, vec![], utf8).is_none());
        assert!(renderer.rejection.take().is_some());
        assert_eq!(renderer.checkpoint(), before);
        assert!(raw_layout(&mut renderer, vec![], "<m/>".repeat(999)).is_none());
        assert!(renderer.rejection.take().is_some());
        assert_eq!(renderer.checkpoint(), before);
        let raw = format!("<mi>{}</mi>", "x".repeat(4000));
        assert!(raw_layout(&mut renderer, vec![usize::MAX; 64], raw.clone()).is_none());
        assert!(renderer.rejection.take().is_some());
        assert_eq!(renderer.checkpoint(), before);
        let accepted = raw_layout(&mut renderer, vec![1, 2], raw).unwrap().body;
        assert_eq!(renderer.bytes, MAX_TEXT_BYTES - accepted.len());
        assert_eq!(renderer.nodes, MAX_NODES - 4);
        assert!(!renderer.budget_exhausted);
    }

    fn page(input: &str) -> String {
        crate::parse!(input)
            .as_view()
            .render_mathml_page(&PrintOptions::new(), &MathMlPageOptions::new())
            .html()
    }

    #[test]
    fn builtin_functions_use_conventional_notation() {
        // Compare the visible structure: rows and attributes other than an
        // explicit upright variant do not change the notation.
        let shape = |input: &str| {
            let html = page(input);
            let mut shape = String::new();
            for part in html.split('<').skip(1) {
                let (tag, text) = part.split_once('>').unwrap();
                let name = tag.split(' ').next().unwrap();
                if !matches!(name, "math" | "/math" | "mrow" | "/mrow") {
                    let upright = tag.contains("mathvariant=\"normal\"");
                    let variant = if upright {
                        " mathvariant=\"normal\""
                    } else {
                        ""
                    };
                    shape.push_str(&format!("<{name}{variant}>{text}"));
                }
            }
            shape.replace("<mo>&#x2061;</mo>", "")
        };
        for (input, expected) in [
            (
                "gamma(x)",
                "<mi mathvariant=\"normal\">Γ</mi><mo>(</mo><mi>x</mi><mo>)</mo>",
            ),
            ("zeta(3)", "<mi>ζ</mi><mo>(</mo><mn>3</mn><mo>)</mo>"),
            ("asinh(x)", "<mi>arsinh</mi><mo>(</mo><mi>x</mi><mo>)</mo>"),
            ("polygamma(0,x)", "<mi>ψ</mi><mo>(</mo><mi>x</mi><mo>)</mo>"),
            (
                "polygamma(2,x)",
                "<msup><mi>ψ</mi><mo>(</mo><mn>2</mn><mo>)</mo></msup><mo>(</mo><mi>x</mi><mo>)</mo>",
            ),
            (
                "polylog(2,x)",
                "<msub><mi>Li</mi><mn>2</mn></msub><mo>(</mo><mi>x</mi><mo>)</mo>",
            ),
            (
                "bessel_j(n,x)",
                "<msub><mi>J</mi><mi>n</mi></msub><mo>(</mo><mi>x</mi><mo>)</mo>",
            ),
            ("abs(x)", "<mo>|</mo><mi>x</mi><mo>|</mo>"),
            ("conj(x)", "<msup><mi>x</mi><mo>*</mo></msup>"),
            (
                "conj(x)^2",
                "<msup><mo>(</mo><msup><mi>x</mi><mo>*</mo></msup><mo>)</mo><mn>2</mn></msup>",
            ),
            // Other argument counts keep the ordinary function layout.
            (
                "bessel_j(1,2,3)",
                "<mi>J</mi><mo>(</mo><mn>1</mn><mo>,</mo><mn>2</mn><mo>,</mo><mn>3</mn><mo>)</mo>",
            ),
        ] {
            assert_eq!(shape(input), expected, "{input}: {}", page(input));
        }
    }

    #[test]
    fn large_sum_after_small_factor_keeps_its_preview() {
        let sum = parse!("(x+y+z+w)^20").expand();
        let expression = &sum * parse!("1+x");
        let before = expression.clone();
        let cursors = MathMlCursorCache::new(expression.as_view());
        let page = expression
            .as_view()
            .render_mathml_page(&PrintOptions::new(), &MathMlPageOptions::new());

        assert_eq!((page.end, page.total), (2, 2));
        assert_eq!(page.html().matches("data-symbolica-factor").count(), 2);
        for name in ["x", "y", "z", "w"] {
            assert!(page.html().contains(&format!("<mi>{name}</mi>")));
        }
        assert!(page.markers.iter().all(|marker| !marker.path.is_empty()));
        let omission = page
            .markers
            .iter()
            .find(|marker| marker.path == [1])
            .expect("the omitted terms belong to the large sum, not the product");
        assert!(omission.start > 0);
        let target = cursors.locate(&omission.path).unwrap();
        assert_eq!(target, sum.as_view());
        let next = target.render_mathml_page(
            &PrintOptions::new(),
            &MathMlPageOptions::new().start(omission.start),
        );
        assert_eq!(next.start, omission.start);
        assert_eq!(next.end, omission.start + 25);
        assert_eq!(next.total, 1771);
        assert_eq!(expression, before);
    }

    #[test]
    fn compact_root_factor_after_large_sum_keeps_its_display_budget() {
        let casimir = crate::symbol!("mathml_root_reserve::casimir");
        // Short powers exhaust nodes; long names exhaust the text budget.
        for prefix in ["x".to_owned(), "long".repeat(20)] {
            let sum = (0..1600)
                .map(|i| format!("{prefix}{i}^2"))
                .collect::<Vec<_>>()
                .join("+");
            let expression = parse!(&format!(
                "a*({sum})*mathml_root_reserve::casimir(adjoint)^4"
            ));
            let cursors = MathMlCursorCache::new(expression.as_view());
            let mut calls = 0;
            let mut semantic = |atom: AtomView<'_>, _: &PrintOptions, state: &PrintState| {
                if atom.get_symbol() == Some(casimir) {
                    calls += 1;
                    assert!(state.in_exp_base);
                    Ok(Some("<msub><mi>C</mi><mi>A</mi></msub>".to_owned()))
                } else {
                    Ok(None)
                }
            };
            let page = expression
                .as_view()
                .render_mathml_page_cached(
                    &PrintOptions::new(),
                    &MathMlPageOptions::new(),
                    &cursors,
                    Some(&mut semantic),
                )
                .unwrap();
            assert_eq!((page.end, page.total), (3, 3));
            assert!(page.html().contains("<msub><mi>C</mi><mi>A</mi></msub>"));
            assert_eq!(calls, 1);
            assert!(page.markers.iter().all(|marker| !marker.path.is_empty()));
            assert!(page.markers.iter().any(|marker| marker.path == [1]));
        }
    }

    #[test]
    fn root_reserve_preserves_requested_pages_and_following_factors() {
        let casimir = crate::symbol!("mathml_root_reserve_limits::casimir");
        let sum = (0..1600)
            .map(|i| format!("x{i}^2"))
            .collect::<Vec<_>>()
            .join("+");
        let expression = parse!(&format!(
            "a*({sum})*mathml_root_reserve_limits::casimir(adjoint)^4"
        ));
        let cursors = MathMlCursorCache::new(expression.as_view());
        for (start, size, fragment, expected_end, expected_calls) in [
            (0, 2, "<msub><mi>C</mi><mi>A</mi></msub>", 2, 0),
            (1, 2, "<msub><mi>C</mi><mi>A</mi></msub>", 3, 1),
            (0, 25, "<mi>long_visible_casimir_name</mi>", 3, 1),
        ] {
            let mut calls = 0;
            let mut semantic = |atom: AtomView<'_>, _: &PrintOptions, _: &PrintState| {
                if atom.get_symbol() == Some(casimir) {
                    calls += 1;
                    Ok(Some(fragment.to_owned()))
                } else {
                    Ok(None)
                }
            };
            let page = expression
                .as_view()
                .render_mathml_page_cached(
                    &PrintOptions::new(),
                    &MathMlPageOptions::new().start(start).limit(size),
                    &cursors,
                    Some(&mut semantic),
                )
                .unwrap();
            assert_eq!((page.start, page.end, page.total), (start, expected_end, 3));
            assert_eq!(calls, expected_calls);
            if expected_end == 2 {
                assert!(
                    page.markers
                        .iter()
                        .any(|marker| marker.path.is_empty() && marker.start == 2)
                );
                assert!(!page.html().contains(fragment));
            } else {
                assert!(page.html().contains(fragment));
            }
        }
    }

    #[test]
    fn later_factor_previews_respect_budgets_and_keep_remaining_factors_navigable() {
        // Powers exhaust the node budget; long identifiers exhaust the text budget.
        for prefix in ["x".to_owned(), "long".repeat(20)] {
            let sum = (0..1600)
                .map(|i| format!("{prefix}{i}^2"))
                .collect::<Vec<_>>()
                .join("+");
            for (input, fraction) in [
                (format!("(a+b)*({sum})*({sum}+1)"), false),
                (format!("-2*(a+b)/({sum})"), true),
            ] {
                let expression = parse!(&input);
                let cursors = MathMlCursorCache::new(expression.as_view());
                let mut nodes = 0;
                let mut bytes = 0;
                let mut observe = |atom: AtomView<'_>, opts: &PrintOptions, _: &PrintState| {
                    nodes += 1;
                    bytes += symbol_html(atom.get_symbol().unwrap(), &opts.clone().into()).len();
                    Ok(None)
                };
                let page = expression
                    .as_view()
                    .render_mathml_page_cached(
                        &PrintOptions::new(),
                        &MathMlPageOptions::new(),
                        &cursors,
                        Some(&mut observe),
                    )
                    .unwrap();
                assert!(nodes <= MAX_NODES * MIN_BUDGET_PAGES);
                assert!(bytes <= MAX_TEXT_BYTES * MIN_BUDGET_PAGES);
                assert_eq!(page.total, 3);
                assert_eq!(page.end, 3);
                assert!(page.html().contains(&format!("<mi>{prefix}")));
                assert_eq!(page.html().contains("<mfrac"), fraction);
                if fraction {
                    assert!(page.html().contains("<mo>−</mo>"));
                }
                let path = if fraction { vec![2, 0] } else { vec![1] };
                assert!(page.markers.iter().any(|m| m.path == path && m.start > 0));
                for marker in &page.markers {
                    let target = cursors.locate(&marker.path).unwrap();
                    let next = target.render_mathml_page(
                        &PrintOptions::new(),
                        &MathMlPageOptions::new().start(marker.start),
                    );
                    assert!(next.end > next.start);
                    assert!(next.html().contains("<mi>") || next.html().contains("<mn>"));
                    assert!(
                        !next
                            .markers
                            .iter()
                            .any(|m| m.path.is_empty() && m.start == 0)
                    );
                }
            }
        }
    }

    const NESTED_TERMS: usize = 400;

    /// A coefficient times a sum whose first term multiplies a long nested sum
    /// of products of scalar products, as in a multi-loop numerator.
    fn nested_sum_in_product_term() -> Atom {
        let inner = (0..NESTED_TERMS)
            .map(|j| {
                format!(
                    "{}*dot(k{},p{j})*dot(k{},q{})*dot(p{},q{})",
                    j + 2,
                    j % 4,
                    j % 3,
                    j % 7,
                    j % 5,
                    j % 6
                )
            })
            .collect::<Vec<_>>()
            .join("+");
        let rest = (0..8)
            .map(|j| format!("{}*u{j}*v{j}*w{j}", j + 1))
            .collect::<Vec<_>>()
            .join("+");
        parse!(&format!("G^8*(({inner})*a0+{rest})"))
    }

    fn sum_markers(
        page: &MathMlPage,
        cursors: &MathMlCursorCache<'_>,
        terms: usize,
    ) -> Vec<MathMlMarker> {
        page.markers
            .iter()
            .filter(|marker| {
                matches!(cursors.locate(&marker.path),
                    Some(AtomView::Add(add)) if add.get_nargs() == terms)
            })
            .cloned()
            .collect()
    }

    #[test]
    fn resumed_parts_are_standalone_pages() {
        let sum = (0..200)
            .map(|i| format!("t{i}^2"))
            .collect::<Vec<_>>()
            .join("+");
        for input in [format!("x*({sum})"), format!("c+x*({sum})")] {
            let expression = parse!(&input);
            let cursors = MathMlCursorCache::new(expression.as_view());
            let mut opened = 0;
            for layout in MathMlLayout::all() {
                let page = Render::default()
                    .mathml_page_cached(
                        expression.as_view(),
                        &MathMlPageOptions::new().layout(layout),
                        &cursors,
                    )
                    .unwrap();
                for marker in sum_markers(&page, &cursors, 200) {
                    let target = cursors.locate(&marker.path).unwrap();
                    let html = Render::default()
                        .at_marker(&marker)
                        .mathml_page_cached(
                            target,
                            &MathMlPageOptions::new().start(marker.start),
                            &cursors,
                        )
                        .unwrap()
                        .html();
                    // The enclosing product's fences must not wrap the root
                    // flow of complete terms, and no term starts with a sign.
                    let body = &html[html.find('>').unwrap() + 1..];
                    assert!(
                        body.starts_with(r#"<mrow style="display:inline-flex"#),
                        "{input} layout {}: {html}",
                        layout.index()
                    );
                    opened += 1;
                }
            }
            assert!(opened > 0, "{input}");
        }
    }

    #[test]
    fn nested_sums_in_sum_terms_keep_their_layout_limit() {
        let expression = nested_sum_in_product_term();
        let cursors = MathMlCursorCache::new(expression.as_view());
        for layout in MathMlLayout::all().take(3) {
            let page = Render::default()
                .mathml_page_cached(
                    expression.as_view(),
                    &MathMlPageOptions::new().layout(layout),
                    &cursors,
                )
                .unwrap();
            let html = page.html();
            // The long nested sum is bounded by this layout's item limit, so
            // it leaves room for every remaining term of the enclosing sum.
            assert!(sum_markers(&page, &cursors, 9).is_empty(), "{html}");
            let inner = sum_markers(&page, &cursors, NESTED_TERMS);
            assert_eq!(inner.len(), 1, "layout {}: {html}", layout.index());
            assert!(
                (1..NESTED_TERMS).contains(&inner[0].start),
                "layout {}: {}",
                layout.index(),
                inner[0].start
            );
            assert!(html.contains("<mi>u7</mi>"), "{html}");
            // The nested sum is wide: its terms must be able to wrap.
            assert!(
                html.matches("data-symbolica-sum=\"\"").count() >= 2,
                "{html}"
            );
        }
    }

    #[test]
    fn explicit_nested_sum_expansion_makes_progress() {
        let expression = nested_sum_in_product_term();
        let cursors = MathMlCursorCache::new(expression.as_view());
        for layout in MathMlLayout::all() {
            // Show more on the first omission, as the viewer does: reveal 25
            // more items of that part, past those already shown.
            let mut counts = std::collections::BTreeMap::<Vec<usize>, usize>::new();
            let mut previous: Option<MathMlMarker> = None;
            let mut steps = 0;
            loop {
                let expansions = counts
                    .iter()
                    .map(|(path, count)| MathMlExpansion::new(path.clone(), *count))
                    .collect::<Vec<_>>();
                let page = Render::default()
                    .mathml_page_cached(
                        expression.as_view(),
                        &MathMlPageOptions::new()
                            .layout(layout)
                            .expansions(&expansions),
                        &cursors,
                    )
                    .unwrap();
                let bytes = page.html().len();
                assert!(
                    bytes <= MAX_PAGE_BYTES,
                    "layout {}: {bytes}",
                    layout.index()
                );
                if let Some(previous) = &previous
                    && let Some(marker) = page.markers.iter().find(|m| m.path == previous.path)
                {
                    // Only the fixed markup budget of the page can end the
                    // progress: the viewer certifies Show more near it.
                    if marker.start <= previous.start && near_markup_limit(bytes) {
                        break;
                    }
                    assert!(
                        marker.start > previous.start,
                        "layout {}: {:?} stays at {}",
                        layout.index(),
                        marker.path,
                        marker.start
                    );
                }
                let Some(marker) = page.markers.first() else {
                    break;
                };
                let count = counts.entry(marker.path.clone()).or_default();
                *count = (*count).max(marker.start).saturating_add(25).min(500);
                previous = Some(marker.clone());
                steps += 1;
                assert!(steps < 64, "layout {}", layout.index());
            }
        }
    }

    /// `sum(x_i * sum(a_j for j in 0..inner) for i in 0..outer)`
    fn sum_of_nested_sums(outer: usize, inner: usize) -> Atom {
        let inner = (0..inner)
            .map(|j| format!("a_{j}"))
            .collect::<Vec<_>>()
            .join("+");
        parse!(
            &(0..outer)
                .map(|i| format!("x_{i}*({inner})"))
                .collect::<Vec<_>>()
                .join("+")
        )
    }

    #[test]
    fn nested_sum_markup_stays_within_the_transport_limit() {
        // Table cells, term rows, paths and operators around each of the many
        // short nested terms used to exceed 256 KiB of markup on one page.
        for (outer, inner) in [(25, 150), (60, 400)] {
            let expression = sum_of_nested_sums(outer, inner);
            let cursors = MathMlCursorCache::new(expression.as_view());
            for layout in [0, 3, 7].map(|i| MathMlLayout::new(i).unwrap()) {
                // Show more on the root page and on its first omitted part, as
                // the viewer does, up to and including the budget ceilings.
                let mut counts = std::collections::BTreeMap::<Vec<usize>, usize>::new();
                let mut limit = DEFAULT_PAGE_SIZE;
                for step in 0..24 {
                    let expansions = counts
                        .iter()
                        .map(|(path, count)| MathMlExpansion::new(path.clone(), *count))
                        .collect::<Vec<_>>();
                    let page = Render::default()
                        .mathml_page_cached(
                            expression.as_view(),
                            &MathMlPageOptions::new()
                                .layout(layout)
                                .limit(limit)
                                .expansions(&expansions),
                            &cursors,
                        )
                        .unwrap();
                    let html = page.html();
                    // The renderer stops well before the transport limit: its
                    // final safeguard does not have to remove any detail.
                    assert!(
                        html.len() <= MAX_MARKUP_BYTES + MAX_TEXT_BYTES,
                        "{outer}x{inner} layout {} step {step}: {} bytes",
                        layout.index(),
                        html.len()
                    );
                    assert!(page.end > page.start);
                    // The omitted remainder stays navigable.
                    assert_eq!(
                        page.end < page.total,
                        page.markers
                            .iter()
                            .any(|m| m.path.is_empty() && m.start == page.end)
                    );
                    let Some(marker) = page.markers.iter().find(|m| !m.path.is_empty()) else {
                        break;
                    };
                    if step % 2 == 0 {
                        limit = (limit + DEFAULT_PAGE_SIZE).min(500);
                    } else {
                        let count = counts.entry(marker.path.clone()).or_default();
                        *count = (*count).max(marker.start).saturating_add(25).min(500);
                    }
                }
            }
        }
    }

    #[test]
    fn small_page_limits_hold_in_one_pass() {
        // A deliberately small limit exercises the hard room, which otherwise
        // only applies to markup assembled after a budget check. Subtrees that
        // would exceed it become omissions instead of rendering the page again.
        let expression = parse!(&format!("w({})", sum_of_nested_sums(25, 150)));
        let cursors = MathMlCursorCache::new(expression.as_view());
        for max_bytes in [256 * 1024, 24 * 1024, 4 * 1024] {
            let mut cache = PrintCache::default();
            let mut roots = 0;
            let mut count = |atom: AtomView<'_>, _: PrintContext<'_>| {
                roots += usize::from(atom.get_symbol() == expression.get_symbol());
                Ok::<Option<PrintOutput>, MathMlAborted>(None)
            };
            let page = expression
                .as_view()
                .render_mathml_page_within(
                    &RenderOptions::default().into_mathml(),
                    &MathMlPageOptions::new(),
                    Frame::ROOT,
                    Some(&cursors),
                    cache.scope(Some(&mut count)),
                    max_bytes,
                )
                .unwrap();
            // An empty budget omits the root without consulting the printer.
            assert_eq!(roots, usize::from(max_bytes > 4 * 1024), "{max_bytes}");
            let html = page.html();
            assert!(html.len() <= max_bytes, "{max_bytes}: {}", html.len());
            assert!(transport_json(&page) <= 2 * max_bytes - PAGE_WRAPPER);
            assert!(page.is_partial() && !page.markers.is_empty(), "{html}");
            for marker in &page.markers {
                // Each omission opens a page that makes progress within the
                // ordinary limit.
                let target = cursors.locate(&marker.path).unwrap();
                let opened = Render::default()
                    .at_marker(marker)
                    .mathml_page_cached(
                        target,
                        &MathMlPageOptions::new().start(marker.start),
                        &cursors,
                    )
                    .unwrap();
                assert!(opened.end > opened.start);
                assert!(opened.html().len() <= MAX_PAGE_BYTES);
                assert!(
                    !opened
                        .markers
                        .iter()
                        .any(|m| m.path.is_empty() && m.start == marker.start)
                );
            }
        }
    }

    // The JSON encoding of a page's markup and omission metadata, as the
    // notebook viewer sends them, apart from its fixed fields.
    fn transport_json(page: &MathMlPage) -> usize {
        transport_json_at(page, 0)
    }

    // The JSON size of a page that a provider shows at a path whose indices
    // take `prefix` bytes, which it adds to the path of each marker.
    fn transport_json_at(page: &MathMlPage, prefix: usize) -> usize {
        json_escaped_len(&page.html())
            + page
                .markers
                .iter()
                .enumerate()
                .map(|(i, m)| marker_json_len(prefix, &m.path, &m.label, i, m.start))
                .sum::<usize>()
    }

    fn assert_transport(page: &MathMlPage, context: &str) {
        assert_transport_at(page, 0, context);
    }

    fn assert_transport_at(page: &MathMlPage, prefix: usize, context: &str) {
        let html = page.html();
        assert!(
            html.len() <= MAX_PAGE_BYTES,
            "{context}: {} bytes",
            html.len()
        );
        let json = transport_json_at(page, prefix);
        assert!(
            json <= MAX_PAGE_JSON - PAGE_WRAPPER,
            "{context}: {json} JSON bytes"
        );
        assert!(
            page.markers.len() <= MAX_MARKERS,
            "{context}: {} markers",
            page.markers.len()
        );
        assert_eq!(
            html.matches("data-symbolica-marker=").count(),
            page.markers.len(),
            "{context}"
        );
        assert!(page.end > page.start, "{context}");
        // The omitted remainder stays navigable.
        assert_eq!(
            page.end < page.total,
            page.markers
                .iter()
                .any(|m| m.path.is_empty() && m.start == page.end),
            "{context}"
        );
    }

    fn escaped_identifiers(count: usize, length: usize) -> Atom {
        let alpha = "α".repeat(length);
        parse!(
            &(0..count)
                .map(|i| format!(
                    "{alpha}{}{}",
                    (b'a' + (i / 26) as u8) as char,
                    (b'a' + (i % 26) as u8) as char
                ))
                .collect::<Vec<_>>()
                .join("+")
        )
    }

    fn repeated_powers(count: usize) -> Atom {
        parse!(&format!("f({})", vec!["(x+y+z)^(x+y+z)"; count].join(",")))
    }

    #[test]
    fn escaped_markup_stays_within_the_json_limit() {
        // Python's JSON encoder writes each α as a six-byte escape: 50 such
        // names of 1850 letters fit 256 KiB of markup, but not 512 KiB of JSON.
        let expression = escaped_identifiers(50, 1850);
        let cursors = MathMlCursorCache::new(expression.as_view());
        for layout in [0, 7] {
            let page = Render::default()
                .mathml_page_cached(
                    expression.as_view(),
                    &MathMlPageOptions::new()
                        .layout(MathMlLayout::new(layout).unwrap())
                        .limit(200),
                    &cursors,
                )
                .unwrap();
            assert_transport(&page, &format!("layout {layout}"));
            assert!(page.end > 1 && page.end < page.total, "{}", page.end);
        }
        // Astral characters, quotes and backslashes are escaped as Python does.
        assert_eq!(json_escaped_len("α"), 6);
        assert_eq!(json_escaped_len("𝔸"), 12);
        assert_eq!(json_escaped_len("\"\\\n\u{1}a"), 2 + 2 + 2 + 6 + 1);
    }

    fn transport_page(
        expression: &Atom,
        layout: usize,
        limit: usize,
        path: &[usize],
    ) -> MathMlPage {
        let cursors = MathMlCursorCache::new(expression.as_view());
        Render::default()
            .mathml_page_cached(
                expression.as_view(),
                &MathMlPageOptions::new()
                    .layout(MathMlLayout::new(layout).unwrap())
                    .limit(limit)
                    .marker_path(path),
                &cursors,
            )
            .unwrap()
    }

    #[test]
    fn unicode_separators_are_charged_by_their_json_encoding() {
        // Each α of a custom operator is two bytes of markup but a six-byte
        // escape in JSON: 500 such separators exceed 512 KiB of JSON.
        let op = InfixOperator::new("α".repeat(256), Precedence::Sum, Associativity::Left);
        let f = crate::symbol!(
            "mathml_transport::alpha_infix",
            print = PrintFragment::infix(op)
        );
        let mut call = crate::atom::FunctionBuilder::new(f);
        for i in 0..500 {
            call = call.add_arg(Atom::num(i));
        }
        let expression = call.finish();
        for layout in [0, 7] {
            let page = transport_page(&expression, layout, 500, &[]);
            assert_transport(&page, &format!("layout {layout}"));
            assert!(page.end > 100 && page.end < page.total, "{}", page.end);
        }
    }

    #[test]
    fn delete_characters_are_charged_as_json_escapes() {
        // Python escapes DEL, like control characters, as \u007f.
        assert_eq!(json_escaped_len("\x7f"), 6);
        assert_eq!(json_escaped_len("~\x7f"), 1 + 6);
        let d = crate::symbol!(
            "mathml_transport::delete",
            print = PrintFragment::text("\x7f".repeat(3000))
        );
        let mut call =
            crate::atom::FunctionBuilder::new(crate::symbol!("mathml_transport::deletes"));
        for _ in 0..60 {
            call = call.add_arg(Atom::var(d));
        }
        let expression = call.finish();
        for layout in [0, 7] {
            let page = transport_page(&expression, layout, 250, &[]);
            assert_transport(&page, &format!("layout {layout}"));
            assert!(page.end > 1 && page.end < page.total, "{}", page.end);
        }
    }

    #[test]
    fn fixed_template_slots_keep_omissions_within_the_json_limit() {
        // Every fixed slot of a template may need an omission of its own, and
        // the page's path adds to the metadata of each: 1000 slots of a page
        // 160 levels deep would exceed 512 KiB of JSON.
        let f = crate::symbol!(
            "mathml_transport::slots",
            print = PrintFragment::sequence((0..1000).map(PrintFragment::arg))
        );
        let h = crate::symbol!("mathml_transport::slots_wrapper");
        let mut call = crate::atom::FunctionBuilder::new(f);
        for _ in 0..1000 {
            call = call.add_arg(crate::parse!("x+y+z"));
        }
        let template = call.finish();
        let wrapped = crate::function!(h, crate::function!(h, template.clone()));
        let deep = [0; 160];
        for layout in [0, 7] {
            // On its own page, the slots keep what they can; the others show
            // a static ellipsis rather than exceed the page's JSON.
            let page = transport_page(&template, layout, DEFAULT_PAGE_SIZE, &deep);
            let context = format!("template layout {layout}");
            assert_transport_at(&page, marker_path_prefix(&deep), &context);
            assert!(page.markers.len() > 100, "{context}");
            // Nested, the template is a single omission: its page opens it.
            let page = transport_page(&wrapped, layout, DEFAULT_PAGE_SIZE, &deep);
            let context = format!("wrapped layout {layout}");
            assert_transport_at(&page, marker_path_prefix(&deep), &context);
            assert_eq!(page.markers.len(), 1, "{context}");
            assert_eq!(page.markers[0].path, [0, 0], "{context}");
            assert!(!page.body.contains("<mtext>⋯</mtext>"), "{context}");
        }
    }

    #[test]
    fn slots_without_omissions_ignore_excess_marker_reservations() {
        // A page's template may have more slots than a page has markers: their
        // reservations alone then exceed the markers. A slot, or an item of a
        // list slot, that takes no marker took none of theirs: it stays.
        let fixed = crate::symbol!(
            "mathml_transport::many_fixed_slots",
            print = PrintFragment::sequence((0..1023).map(PrintFragment::arg))
        );
        let listed = crate::symbol!(
            "mathml_transport::many_slots_then_list",
            print = PrintFragment::sequence(
                (0..1010)
                    .map(PrintFragment::arg)
                    .chain([PrintFragment::args(1010..)])
            )
        );
        for (f, total, context) in [(fixed, 1023, "fixed"), (listed, 1030, "list")] {
            let mut call = crate::atom::FunctionBuilder::new(f);
            for i in 0..total {
                call = call.add_arg(Atom::num(i as i64));
            }
            let expression = call.finish();
            for layout in [0, MathMlLayout::COUNT - 1] {
                let page = transport_page(&expression, layout, DEFAULT_PAGE_SIZE, &[]);
                let context = format!("{context} layout {layout}");
                assert_transport(&page, &context);
                assert_eq!(page.markers.len(), 0, "{context}");
                assert!(!page.body.contains("<mtext>⋯</mtext>"), "{context}");
                assert_eq!(page.body.matches("<mn>").count(), total, "{context}");
                assert!(page.body.contains("<mn>1022</mn>"), "{context}");
            }
        }
    }

    #[test]
    fn template_list_slots_leave_markers_for_later_fixed_slots() {
        // The argument list of the template precedes a fixed slot. In compact
        // layouts, each power omits its base and its exponent: the list must
        // stop in time for the fixed slot to keep a navigable omission.
        let g = crate::symbol!(
            "mathml_transport::list_then_fixed",
            print = PrintFragment::sequence([PrintFragment::args(1..), PrintFragment::arg(0)])
        );
        let mut call = crate::atom::FunctionBuilder::new(g);
        for _ in 0..502 {
            call = call.add_arg(crate::parse!("(x+y+z)^(x+y+z)"));
        }
        let expression = call.finish();
        for layout in 0..MathMlLayout::COUNT {
            let page = transport_page(&expression, layout, 500, &[]);
            let context = format!("layout {layout}");
            assert_transport(&page, &context);
            assert!(!page.body.contains("<mtext>⋯</mtext>"), "{context}");
            // The most compact layout omits both parts of the fixed slot's
            // power, which stays navigable.
            if layout == MathMlLayout::COUNT - 1 {
                assert!(
                    page.markers.iter().any(|m| m.path.first() == Some(&0)),
                    "{context}"
                );
            }
        }
    }

    #[test]
    fn omission_count_stays_within_the_marker_limit() {
        // Compact layouts omit both the base and the exponent of each power,
        // which used to need 1001 markers in the most compact layout.
        let expression = repeated_powers(501);
        let cursors = MathMlCursorCache::new(expression.as_view());
        for layout in 0..MathMlLayout::COUNT {
            let page = Render::default()
                .mathml_page_cached(
                    expression.as_view(),
                    &MathMlPageOptions::new()
                        .layout(MathMlLayout::new(layout).unwrap())
                        .limit(500),
                    &cursors,
                )
                .unwrap();
            assert_transport(&page, &format!("layout {layout}"));
            assert!(page.end > 1, "layout {layout}");
        }
    }

    #[test]
    fn large_pages_stay_within_every_transport_limit_in_one_pass() {
        let cases = [
            ("25x150", sum_of_nested_sums(25, 150)),
            ("60x400", sum_of_nested_sums(60, 400)),
            ("100x1000", sum_of_nested_sums(100, 1000)),
            ("50x1850α", escaped_identifiers(50, 1850)),
            ("f(s^s, ...)", repeated_powers(501)),
        ];
        let root = crate::symbol!("mathml_transport::root");
        for (name, expression) in cases {
            // A custom printer sees the page's root once per render.
            let wrapped = crate::function!(root, expression);
            for (atom, wrapped) in [(&expression, false), (&wrapped, true)] {
                let cursors = MathMlCursorCache::new(atom.as_view());
                for layout in [0, 3, 7] {
                    for limit in [DEFAULT_PAGE_SIZE, 500] {
                        let mut roots = 0;
                        let page = Render::default()
                            .with_try_print(|a, _| {
                                roots += usize::from(a.get_symbol() == Some(root));
                                Ok::<Option<PrintFragment>, ()>(None)
                            })
                            .mathml_page_cached(
                                atom.as_view(),
                                &MathMlPageOptions::new()
                                    .layout(MathMlLayout::new(layout).unwrap())
                                    .limit(limit),
                                &cursors,
                            )
                            .unwrap();
                        let context =
                            format!("{name} wrapped {wrapped} layout {layout} limit {limit}");
                        assert_transport(&page, &context);
                        assert_eq!(roots, usize::from(wrapped), "{context}");
                    }
                }
            }
        }
    }

    #[test]
    fn custom_printers_see_each_atom_at_most_once_per_page() {
        // Long nested names exhaust the markup budget only while their
        // arguments render; the page used to be rendered again with less.
        let inner = (0..15)
            .map(|k| {
                let args = (0..500).map(|j| format!("v{k}x{j}")).collect::<Vec<_>>();
                format!("g{k}({})", args.join(","))
            })
            .collect::<Vec<_>>()
            .join(",");
        let mut text = inner;
        for i in (0..28).rev() {
            text = format!("{}{i:02}({text})", "h".repeat(3799));
        }
        let expression = parse!(&text);
        let cursors = MathMlCursorCache::new(expression.as_view());
        for layout in 0..MathMlLayout::COUNT {
            let mut visits = std::collections::HashMap::<String, usize>::new();
            let page = Render::default()
                .with_try_print(|a, _| {
                    if let Some(symbol) = a.get_symbol() {
                        let count = visits.entry(symbol.get_name().to_owned()).or_default();
                        *count += 1;
                        assert_eq!(*count, 1, "{}", symbol.get_name());
                    }
                    Ok::<Option<PrintFragment>, ()>(None)
                })
                .mathml_page_cached(
                    expression.as_view(),
                    &MathMlPageOptions::new()
                        .layout(MathMlLayout::new(layout).unwrap())
                        .limit(500),
                    &cursors,
                )
                .unwrap();
            assert_transport(&page, &format!("layout {layout}"));
            // The most detailed layout reaches the innermost arguments.
            assert!(
                visits.len() > if layout == 0 { 28 } else { 0 },
                "layout {layout}"
            );
        }
    }

    #[test]
    fn root_page_budgets_grow_with_requested_items() {
        assert_eq!(budget_pages(1, 0), MIN_BUDGET_PAGES);
        assert_eq!(budget_pages(DEFAULT_PAGE_SIZE, 0), MIN_BUDGET_PAGES);
        let mut previous = MIN_BUDGET_PAGES;
        for limit in (50..=300).step_by(DEFAULT_PAGE_SIZE) {
            let pages = budget_pages(limit, 0);
            assert!(pages > previous || pages == MAX_BUDGET_PAGES, "{limit}");
            assert_eq!(
                pages,
                budget_pages(DEFAULT_PAGE_SIZE, limit - DEFAULT_PAGE_SIZE)
            );
            previous = pages;
        }
        assert_eq!(budget_pages(500, 500), MAX_BUDGET_PAGES);

        // Forty distinct long names exhaust the text budget before the first
        // 25 items. Each larger root page, as requested by Show more on the
        // root's omitted remainder, must reveal more of them.
        let names = (0..40)
            .map(|i| format!("v{i:02}{}", "q".repeat(3100)))
            .collect::<Vec<_>>()
            .join("+");
        let expression = parse!(&names);
        let cursors = MathMlCursorCache::new(expression.as_view());
        let mut shown = 0;
        let mut limit = DEFAULT_PAGE_SIZE;
        while shown < 40 {
            let page = Render::default()
                .mathml_page_cached(
                    expression.as_view(),
                    &MathMlPageOptions::new().limit(limit),
                    &cursors,
                )
                .unwrap();
            assert_eq!(page.total, 40);
            if limit == DEFAULT_PAGE_SIZE {
                assert!(page.end < DEFAULT_PAGE_SIZE, "{}", page.end);
            }
            assert!(page.end > shown, "limit {limit} stays at {}", page.end);
            assert!(page.html().len() <= MAX_PAGE_BYTES);
            shown = page.end;
            limit += DEFAULT_PAGE_SIZE;
        }
    }

    #[test]
    fn wide_sum_detection_is_bounded_for_deep_power_towers() {
        // Each power visits its base for free: (((x^y)^y)^y)... used to
        // recurse once per level, regardless of the glyph budget.
        let (x, y) = (crate::symbol!("x"), crate::symbol!("y"));
        let mut tower = Atom::var(x);
        for _ in 0..2_000 {
            tower = tower.pow(Atom::var(y));
        }
        let sum = &tower + &Atom::var(crate::symbol!("z"));
        let wide = std::thread::scope(|scope| {
            std::thread::Builder::new()
                .stack_size(64 * 1024)
                .spawn_scoped(scope, || {
                    (
                        Renderer::wider_than(tower.as_view(), PRODUCT_ROW_COST / 2),
                        Renderer::wider_than(sum.as_view(), PRODUCT_ROW_COST / 2),
                    )
                })
                .unwrap()
                .join()
                .unwrap()
        });
        assert_eq!(wide, (true, true));

        // A page with the tower inside a call's sum argument stays bounded.
        let mut tower = Atom::var(x);
        for _ in 0..300 {
            tower = tower.pow(Atom::var(y));
        }
        let argument = &tower + &Atom::var(crate::symbol!("z"));
        let call = crate::function!(crate::symbol!("f"), argument);
        for layout in MathMlLayout::all() {
            let page = Render::default()
                .mathml_page(&call, &MathMlPageOptions::new().layout(layout))
                .unwrap();
            assert!(page.is_partial(), "{}", page.html());
            assert!(page.html().len() <= MAX_PAGE_BYTES);
        }
    }

    #[test]
    fn oversized_first_root_item_keeps_bounded_preview() {
        // Short names exhaust the node budget; long names exhaust the text budget.
        for prefix in ["x".to_owned(), "long".repeat(20)] {
            let sum = (0..1600)
                .map(|i| format!("{prefix}{i}"))
                .collect::<Vec<_>>()
                .join("+");
            let product = format!("({sum})*({sum}+a)*({sum}+b)");
            for input in [
                format!("{product}+c*({product})"),
                format!("1/(({product}+c)*({product}+d))"),
            ] {
                let expression = parse!(&input);
                let cursors = MathMlCursorCache::new(expression.as_view());
                for start in 0..2 {
                    let mut nodes = 0;
                    let mut bytes = 0;
                    let mut observe = |atom: AtomView<'_>, opts: &PrintOptions, _: &PrintState| {
                        nodes += 1;
                        bytes +=
                            symbol_html(atom.get_symbol().unwrap(), &opts.clone().into()).len();
                        Ok(None)
                    };
                    let page = expression
                        .as_view()
                        .render_mathml_page_cached(
                            &PrintOptions::new(),
                            &MathMlPageOptions::new().start(start),
                            &cursors,
                            Some(&mut observe),
                        )
                        .unwrap();
                    assert!(nodes <= MAX_NODES * MIN_BUDGET_PAGES);
                    assert!(bytes <= MAX_TEXT_BYTES * MIN_BUDGET_PAGES);
                    assert!(page.html().contains("<mi>"), "{}", page.html());
                    assert!(page.is_partial());
                    assert_eq!((page.start, page.total), (start, 2));
                    // The nested sums of the first item leave room for the
                    // second: each root item keeps a bounded preview.
                    assert_eq!(page.end, 2);
                    assert!(page.markers.iter().any(|marker| marker.path.len() > 1));
                    for marker in &page.markers {
                        let target = cursors.locate(&marker.path).unwrap();
                        assert!(!marker.path.is_empty() || marker.start > start);
                        let opened = target.render_mathml_page(
                            &PrintOptions::new(),
                            &MathMlPageOptions::new().start(marker.start),
                        );
                        assert!(opened.end > opened.start);
                        assert!(opened.html().contains("<mi>"));
                        assert!(
                            !opened
                                .markers
                                .iter()
                                .any(|m| m.path.is_empty() && m.start == 0)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn larger_pages_reveal_factors_past_the_compact_render_budget() {
        let factors = (0..34)
            .map(|i| {
                let arguments = (0..60)
                    .map(|j| format!("x{j}"))
                    .collect::<Vec<_>>()
                    .join(",");
                format!("f{i}({arguments})")
            })
            .collect::<Vec<_>>()
            .join("*");
        let expression = crate::parse!(&factors);
        let atom = expression.as_view();
        let compact = atom.render_mathml_page(&PrintOptions::new(), &MathMlPageOptions::new());
        assert!(compact.end < compact.total);
        let expanded =
            atom.render_mathml_page(&PrintOptions::new(), &MathMlPageOptions::new().limit(50));
        assert!(expanded.end > compact.end);
        let complete =
            atom.render_mathml_page(&PrintOptions::new(), &MathMlPageOptions::new().limit(100));
        assert_eq!(complete.end, complete.total);
        assert_eq!(complete.total, 34);
        assert!(complete.html().len() < 256 * 1024);
    }

    #[test]
    fn few_large_factors_keep_reflow_boundaries() {
        let left = (0..12)
            .map(|i| format!("x{i}"))
            .collect::<Vec<_>>()
            .join("+");
        let right = (0..12)
            .map(|i| format!("y{i}"))
            .collect::<Vec<_>>()
            .join("+");
        let expression = crate::parse!(&format!("({left})*({right})"));
        let before = expression.clone();
        let html = expression
            .as_view()
            .render_mathml_page(&PrintOptions::new(), &MathMlPageOptions::new());
        assert!(html.markers.is_empty(), "{}", html.html());
        assert!(
            html.html().contains("<mtable data-symbolica-product"),
            "{}",
            html.html()
        );
        assert_eq!(html.html().matches("data-symbolica-factor").count(), 2);
        assert_eq!(html.html().matches("data-symbolica-sum").count(), 2);
        assert_eq!(html.html().matches("data-symbolica-term").count(), 24);
        assert_eq!(expression, before);
        // Small products use the same scalar spacing as their inline form.
        let short = crate::parse!("x*y")
            .as_view()
            .render_mathml_page(&PrintOptions::new(), &MathMlPageOptions::new())
            .html();
        assert_eq!(short.matches("data-symbolica-factor").count(), 2);
        assert!(short.contains("<mo>&#x2062;</mo>"), "{short}");
        assert!(!short.contains("<mo>·</mo>"), "{short}");
    }

    #[test]
    fn product_tables_have_only_deliberate_internal_row_spacing() {
        for input in ["-2*sqrt(5)", "-sqrt(5)", "x*y", "x/(a*b)"] {
            let html = page(input);
            assert!(html.contains("data-symbolica-product"), "{input}: {html}");
            assert!(
                html.contains("rowspacing=\"0\"><mtr><mtd style=\"padding:0\">"),
                "{input}: {html}"
            );
            assert!(!html.contains("<mtd>"), "{input}: {html}");
            assert!(!html.contains("padding:0.5em"), "{input}: {html}");
        }
        let product = (0..40)
            .map(|i| format!("x{i}"))
            .collect::<Vec<_>>()
            .join("*");
        let html = page(&product);
        assert!(html.contains("<mtd style=\"padding:0.5em 0 0\">"), "{html}");
        assert_eq!(
            html.matches("<mtd style=\"padding:0\">").count(),
            1,
            "{html}"
        );
        assert!(!html.contains("<mtd>"), "{html}");
    }

    #[test]
    fn multiline_product_signs_stay_in_the_first_factor() {
        let product = (0..40)
            .map(|i| format!("x{i}"))
            .collect::<Vec<_>>()
            .join("*");
        for input in [
            "-2*x*y".to_owned(),
            "-sqrt(5)".to_owned(),
            format!("-1i/16*({product})"),
        ] {
            let expression = parse!(&input);
            let before = expression.clone();
            let page = expression
                .as_view()
                .render_mathml_page(&PrintOptions::new(), &MathMlPageOptions::new());
            let first = page.html().find("<mrow data-symbolica-factor=").unwrap();
            let content = first + page.html()[first..].find('>').unwrap() + 1;
            assert!(
                page.html()[content..].starts_with("<mo>−</mo>"),
                "{}",
                page.html()
            );
            assert_eq!(
                page.html().matches("<mo>−</mo>").count(),
                1,
                "{}",
                page.html()
            );
            assert!(
                Renderer::leading_minus(expression.as_view(), &page.fragment()).is_some(),
                "{}",
                page.html()
            );
            assert_eq!(expression, before);
        }
        // An explicit one-item page can contain just the negative unit and
        // the omitted suffix. Its sign must still belong to a packed factor.
        let tail = parse!("-x")
            .as_view()
            .render_mathml_page(&PrintOptions::new(), &MathMlPageOptions::new().limit(1));
        assert_eq!(tail.end, 1);
        assert_eq!(tail.markers.len(), 1);
        assert!(
            tail.html()
                .contains("<mrow data-symbolica-factor=\"\"><mo>−</mo><mn>1</mn></mrow>")
        );
    }

    #[test]
    fn expanded_negative_products_keep_their_sum_sign_in_the_first_factor() {
        // A constant sorts first regardless of the order in which symbols were registered.
        let expression = parse!("1-2*b*c");
        let product = expression
            .as_view()
            .children()
            .position(|term| matches!(term, AtomView::Mul(_)))
            .unwrap();
        let page = expression.as_view().render_mathml_page(
            &PrintOptions::new(),
            &MathMlPageOptions::new().expansions(&[MathMlExpansion::new(vec![product], 25)]),
        );
        let first = page.html().find("<mrow data-symbolica-factor=").unwrap();
        let content = first + page.html()[first..].find('>').unwrap() + 1;
        assert!(
            page.html()[content..].starts_with("<mo form=\"infix\">−</mo>"),
            "{}",
            page.html()
        );
        assert_eq!(page.html().matches("<mo form=\"infix\">−</mo>").count(), 1);
        assert!(
            !page.html().contains("<mo form=\"infix\">+</mo>"),
            "{}",
            page.html()
        );
    }

    #[test]
    fn product_sign_detection_does_not_enter_custom_factor_contents() {
        let target = crate::symbol!("mathml_product_sign::target");
        let mut semantic = |atom: AtomView<'_>, _: &PrintOptions, _: &PrintState| {
            Ok((atom.get_symbol() == Some(target))
                .then(|| "<mo>−</mo><mi>a</mi><mo>+</mo><mi>b</mi>".to_owned()))
        };
        let expression = parse!("mathml_product_sign::target(x)*y");
        let page = scoped_page("mathml_product_sign::target(x)*y", 0, &mut semantic).unwrap();
        assert!(page.html().contains("<mo>−</mo>"));
        assert!(Renderer::leading_minus(expression.as_view(), &page.fragment()).is_none());
    }

    #[test]
    fn complex_components_keep_their_own_signs() {
        for (input, real, sign, imag) in [
            ("-2-3i", "<mo>−</mo><mn>2</mn>", "−", "3"),
            ("-2+3i", "<mo>−</mo><mn>2</mn>", "+", "3"),
            ("2-3i", "<mn>2</mn>", "−", "3"),
            ("2+3i", "<mn>2</mn>", "+", "3"),
        ] {
            let html = page(input);
            assert!(
                html.contains(&format!("<mrow>{real}</mrow><mo>{sign}</mo>")),
                "{html}"
            );
            assert!(html.contains(&format!("<mn>{imag}</mn>")), "{html}");
            assert!(html.contains("<mi>𝑖</mi>"), "{html}");
            assert!(!html.contains("<mtext>"), "{html}");
        }
        let pure_imaginary = page("-81i/64");
        assert!(pure_imaginary.contains("<mo>−</mo>"), "{pure_imaginary}");
        assert!(
            pure_imaginary.contains("<mfrac><mn>81</mn><mn>64</mn></mfrac>"),
            "{pure_imaginary}"
        );
        assert!(pure_imaginary.contains("<mi>𝑖</mi>"), "{pure_imaginary}");
    }

    #[test]
    fn visible_cost_ignores_indentation_but_preserves_token_spaces() {
        let compact = "<msubsup><mi>k</mi><mn>0</mn><mi>μ</mi></msubsup>";
        let pretty = "<msubsup>\n    <mi>k</mi>\n    <mn>0</mn>\n    <mi>μ</mi>\n</msubsup>\n";
        assert_eq!(visible_cost(compact, PRODUCT_ROW_COST), 3);
        assert_eq!(visible_cost(pretty, PRODUCT_ROW_COST), 3);
        assert_eq!(visible_cost("<mtext>a b</mtext>", PRODUCT_ROW_COST), 3);
        assert_eq!(visible_cost("<mtext>a\u{a0}b</mtext>", PRODUCT_ROW_COST), 3);
        assert_eq!(
            visible_cost(
                "<mrow>\n<mi>x</mi>\n<mo>&#x2062;</mo>\n</mrow>",
                PRODUCT_ROW_COST
            ),
            2
        );
    }

    #[test]
    fn visible_cost_separates_markup_and_stops_at_the_requested_budget() {
        let token = format!("<mi data-label=\"{}\">μ</mi>", "x".repeat(16_384));
        assert_eq!(visible_cost(&token, 768), 1);
        assert_eq!(visible_cost(&token.repeat(50), 768), 50);
        assert_eq!(visible_cost(&"<mi>μ</mi>".repeat(1000), 768), 769);
        assert_eq!(
            visible_cost(&"<mi>μ</mi>".repeat(100), PRODUCT_ROW_COST),
            49
        );
    }

    #[test]
    fn pretty_custom_leaves_pack_the_same_product_rows() {
        let _ = crate::symbol!(
            "mathml_row_cost::compact",
            print = |_, options, _| {
                options
                    .mode
                    .is_mathml()
                    .then(|| "<msubsup><mi>k</mi><mn>0</mn><mi>μ</mi></msubsup>".into())
            }
        );
        let _ = crate::symbol!(
            "mathml_row_cost::pretty",
            print = |_, options, _| {
                options.mode.is_mathml().then(|| {
                    "<msubsup>\n    <mi>k</mi>\n    <mn>0</mn>\n    <mi>μ</mi>\n</msubsup>\n".into()
                })
            }
        );
        for head in ["mathml_row_cost::compact", "mathml_row_cost::pretty"] {
            let product = (0..10)
                .map(|i| format!("{head}({i})"))
                .collect::<Vec<_>>()
                .join("*");
            let html = page(&format!("({product})/8"));
            // Ten short factors share one numerator row; the denominator has
            // its own row. Pretty XML must not turn this into eleven rows.
            assert_eq!(html.matches("<mtr>").count(), 2, "{html}");
            assert!(!html.contains("data-symbolica-marker"), "{html}");
        }
    }

    #[test]
    fn multiline_fraction_tables_are_grouped_for_webkit() {
        let product = (0..10)
            .map(|i| format!("x{i}"))
            .collect::<Vec<_>>()
            .join("*");
        let html = page(&format!("({product})/8"));
        assert!(
            html.contains("<mfrac data-symbolica-product-fraction=\"\"><mrow><mtable"),
            "{html}"
        );
        assert!(html.contains("</mtable></mrow><mrow><mtable"), "{html}");
        assert!(html.contains("</mtable></mrow></mfrac>"), "{html}");
    }

    #[test]
    fn product_fractions_keep_canonical_layout_and_mark_numeric_coefficients() {
        for input in ["-3*x*y/8", "-3*x*y/z", "-x*y/8", "(x+5)*(x+6)/x"] {
            let html = page(input);
            assert!(
                html.contains("<mfrac data-symbolica-product-fraction=\"\"><mrow><mtable"),
                "{input}: {html}"
            );
            if input.starts_with('-') {
                assert!(
                    html.contains("<mo>−</mo><mfrac data-symbolica-product-fraction="),
                    "{html}"
                );
            }
            assert_eq!(html.matches("<mfrac").count(), 1, "{input}: {html}");
            assert_eq!(
                html.matches("data-symbolica-coefficient").count(),
                usize::from(input.contains("-3")),
                "{input}: {html}"
            );
        }
        // An imaginary or mixed complex factor must not be treated as a real
        // numeric numerator when the viewer forms a compact coefficient.
        for input in ["2i*x/y", "(2+3i)*x/y"] {
            assert!(!page(input).contains("data-symbolica-coefficient"));
        }
        // Inline products in sums keep their normal fraction; an explicitly
        // expanded product gets responsive rows and the opt-in marker.
        let input = "1-b*c/8";
        let expression = crate::parse!(input);
        let product = expression
            .as_view()
            .children()
            .position(|term| matches!(term, AtomView::Mul(_)))
            .unwrap();
        let inline = page(input);
        assert!(!inline.contains("data-symbolica-product-fraction"));
        let expanded = expression.as_view().render_mathml_page(
            &PrintOptions::new(),
            &MathMlPageOptions::new().expansions(&[MathMlExpansion::new(vec![product], 25)]),
        );
        assert!(expanded.html().contains("data-symbolica-product-fraction"));
        assert!(expanded.html().contains("<mo form=\"infix\">−</mo>"));
    }

    #[test]
    fn product_omissions_are_packed_factors_inside_fraction_numerators() {
        let product = (0..40)
            .map(|i| format!("x{i}"))
            .collect::<Vec<_>>()
            .join("*");
        let tail = "<mrow data-symbolica-factor=\"\"><mo form=\"infix\">×</mo><mspace width=\"0.25em\"/><mtext data-symbolica-marker=\"0\">[1]</mtext></mrow>";
        for (input, fraction, negative) in [
            (product.clone(), false, false),
            (format!("-3*({product})/8"), true, true),
            (format!("-3*({product})/12345678901"), true, true),
            (format!("1/({product})"), true, false),
        ] {
            let expression = parse!(&input);
            let before = expression.clone();
            let page = expression
                .as_view()
                .render_mathml_page(&PrintOptions::new(), &MathMlPageOptions::new());
            assert_eq!(page.end, 25);
            assert_eq!(page.markers.len(), 1);
            assert!(page.markers[0].path.is_empty());
            assert_eq!(page.markers[0].start, 25);
            assert_eq!(page.html().matches(tail).count(), 1, "{}", page.html());
            assert!(!page.html().contains("<mo form=\"infix\">·</mo>"));
            if fraction {
                // The omitted product multiplies the numerator. Leaving it
                // after the fraction places it beside the center of a wrapped
                // numerator instead of after the final visible factor.
                let numerator_end = page
                    .html()
                    .find("</mtable></mrow><mrow><mtable")
                    .expect("canonical numerator and denominator tables");
                assert!(
                    page.html().find(tail).unwrap() < numerator_end,
                    "{}",
                    page.html()
                );
                assert_eq!(page.html().matches("<mfrac").count(), 1);
                if !negative {
                    assert!(
                        page.html()
                            .contains("<mrow data-symbolica-factor=\"\"><mn>1</mn></mrow>"),
                        "{}",
                        page.html()
                    );
                }
            }
            assert_eq!(
                page.html().matches("<mo>−</mo>").count(),
                usize::from(negative)
            );
            let rest = expression.as_view().render_mathml_page(
                &PrintOptions::new(),
                &MathMlPageOptions::new().start(page.end),
            );
            assert_eq!(rest.start, 25);
            assert_eq!(rest.end, rest.total);
            assert!(rest.markers.is_empty());
            assert!(rest.html().contains("<mtext>⋯</mtext>"));
            assert_eq!(expression, before);
        }
    }

    #[test]
    fn inline_product_omissions_use_a_single_cross_after_the_fraction() {
        let product = (0..40)
            .map(|i| format!("x{i}"))
            .collect::<Vec<_>>()
            .join("*");
        let expression = parse!(&format!("outer(-3*({product})/8)"));
        let page = expression.as_view().render_mathml_page(
            &PrintOptions::new(),
            &MathMlPageOptions::new().layout(MathMlLayout::new(5).unwrap()),
        );
        assert!(!page.html().contains("data-symbolica-product"));
        assert_eq!(page.markers.len(), 1);
        assert_eq!(page.markers[0].path, [0]);
        assert_eq!(page.markers[0].start, 2);
        assert!(
            page.html()
                .contains("</mfrac><mrow><mo form=\"infix\">×</mo><mspace width=\"0.25em\"/>"),
            "{}",
            page.html()
        );
        assert_eq!(page.html().matches("<mo form=\"infix\">×</mo>").count(), 1);
        assert_eq!(page.html().matches("<mo>−</mo>").count(), 1);
    }

    #[test]
    fn fraction_bars_group_single_sums_without_parentheses() {
        for input in ["x/(1+z^2)", "(a+b)/(c+d)", "1/(a+b)"] {
            let html = page(input);
            assert!(html.contains("<mfrac"), "{input}: {html}");
            assert!(!html.contains(">(</mo>"), "{input}: {html}");
        }
    }

    #[test]
    fn products_and_power_bases_keep_required_parentheses() {
        for (input, pairs) in [
            ("x/((a+b)*(c+d))", 2),
            ("x/((a+b)*z)", 1),
            ("(a+b)*x/(c+d)", 1),
            ("(a+b)*(c+d)", 2),
            ("(a+b)^2/(c+d)", 1),
            ("(a+b)/(c+d)^2", 1),
        ] {
            let html = page(input);
            assert_eq!(html.matches(">(</mo>").count(), pairs, "{input}: {html}");
            assert_eq!(html.matches(">)</mo>").count(), pairs, "{input}: {html}");
        }
        let partial = crate::parse!("(a+b)*(c+d)")
            .as_view()
            .render_mathml_page(&PrintOptions::new(), &MathMlPageOptions::new().limit(1));
        assert_eq!(
            partial.html().matches(">(</mo>").count(),
            1,
            "{}",
            partial.html()
        );
        assert!(!partial.markers.is_empty());
    }

    #[test]
    fn function_delimiters_use_natural_glyphs_for_flat_arguments() {
        for input in ["sin(alpha)^2", "f(x+y,2)"] {
            let html = page(input);
            assert!(
                html.contains("<mo stretchy=\"false\">(</mo>"),
                "{input}: {html}"
            );
            assert!(
                html.contains("<mo stretchy=\"false\">)</mo>"),
                "{input}: {html}"
            );
        }
        for input in ["f(1/(1+x^2))", "f(sqrt(x))", "f(x^2)"] {
            let html = page(input);
            assert!(html.contains("<mo>(</mo>"), "{input}: {html}");
            assert!(html.contains("<mo>)</mo>"), "{input}: {html}");
        }
    }
}

/// A namespace qualifies the identifier, rather than becoming part of its glyph.
/// Keep it upright and subordinate, while retaining the complete name on hover.
pub(crate) fn symbol_html(symbol: Symbol, opts: &RenderOptions) -> String {
    if symbol.get_name().len() > MAX_LEAF_BYTES {
        return Renderer::token("mtext", "⋯");
    }
    symbol_markup(symbol, opts)
}

fn symbol_markup(symbol: Symbol, opts: &RenderOptions) -> String {
    let plain = RenderOptions::new()
        .namespaces(opts.namespaces.clone())
        .color_mode(ColorMode::Never);
    let mut text = String::new();
    symbol
        .format_with_custom(&plain, Frame::ROOT, false, &mut text)
        .unwrap();
    let name = symbol.get_stripped_name();
    let prefix = text
        .strip_suffix(name)
        .unwrap_or_default()
        .trim_end_matches("::");
    let identifier = Renderer::token("mi", name);
    if prefix.is_empty() {
        identifier
    } else {
        format!(
            "<msub title=\"{}\">{identifier}<mtext style=\"font-size:.85em\">{}</mtext></msub>",
            AnsiHtmlFormatter::escape_html(symbol.get_name()),
            AnsiHtmlFormatter::escape_html(prefix)
        )
    }
}

/// Wrap a MathML fragment, such as [`MathMlPage::fragment`], in a block-level
/// `<math>` element. Its font size follows [`MathMlPage::html`].
pub fn document(fragment: &str) -> String {
    numerica::printer::mathml::document(fragment)
}
