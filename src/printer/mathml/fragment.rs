//! Render the template's small, fixed markup and leave its arguments to the
//! same renderer. Reserve the markup budget before visiting any children.
use super::*;

pub(super) struct Custom {
    pub body: String,
    // An argument-list template participates in root paging. A fixed layout
    // such as a scripted head stays together but can have nested omissions.
    pub page: Option<(usize, usize)>, // (exclusive end, total) in the selected range
}

impl Custom {
    pub fn single(body: String) -> Self {
        Self { body, page: None }
    }
}

/// A built-in has a small fixed shell and renders its children immediately.
/// For a user template, stage just the markup and slots to check the budget
/// before asking the renderer for any children.
struct MathMl<'a, 'b, 'p, 'r> {
    child: Frame,
    atom: AtomView<'a>,
    path: &'b mut Vec<usize>,
    direct: Option<(&'b mut Renderer<'p, 'r>, usize)>,
    markup: String,
    // Viewer path attributes count against the page, not the template itself.
    path_bytes: usize,
    // Staged at() and named-index children bypass render_factor.
    // Account for these visits before dispatching the deferred slots.
    export: Option<&'b mut ExportBudget>,
    base_depth: usize,
    slots: Vec<Pending>,
}

// Store only the relative scope during staging. Typical nested paths
// fit inline without allocating per operand.
struct Pending {
    child: Frame,
    offset: usize,
    scope: smallvec::SmallVec<[u16; 4]>,
    target: Target,
    parent: Parent,
}

enum Target {
    Child(usize, Option<PrintTransform>),
    Native,
    List(SelectedArguments),
}

impl MathMl<'_, '_, '_, '_> {
    fn markup_limit(&self) -> usize {
        self.export.as_ref().map_or(
            (MAX_LEAF_BYTES + self.path_bytes).min(MAX_TEXT_BYTES),
            |b| b.bytes,
        )
    }

    fn visit_inline_child(&mut self) -> fmt::Result {
        let depth = self.path.len() + 1;
        if let Some(budget) = &mut self.export {
            if let Err(limit) = budget.visit(depth) {
                budget.error = Some(limit);
                return Err(fmt::Error);
            }
        } else if depth >= 64 {
            return Err(fmt::Error);
        }
        Ok(())
    }

    fn defer(&mut self, target: Target, parent: Parent) {
        self.slots.push(Pending {
            child: self.child.clone(),
            offset: self.markup.len(),
            scope: self.path[self.base_depth..]
                .iter()
                .map(|&i| i as u16)
                .collect(),
            target,
            parent,
        });
    }
}

impl Backend for MathMl<'_, '_, '_, '_> {
    const MATHML: bool = true;
    fn frame(&mut self) -> &mut Frame {
        &mut self.child
    }
    fn mode(&self) -> PrintMode {
        PrintMode::MathML
    }
    fn atom(&self) -> AtomView<'_> {
        self.atom
    }

    fn write(&mut self, s: &str) -> fmt::Result {
        if self.direct.is_some() {
            // Only allocate once a built-in has matched its special arity.
            if self.markup.is_empty() {
                self.markup.reserve(128);
            }
        } else if self.markup.len() + s.len() > self.markup_limit() {
            return Err(fmt::Error);
        }
        self.markup.push_str(s);
        Ok(())
    }

    fn text(&mut self, text: &str, style: Option<MathStyle>) -> fmt::Result {
        if text.len() > self.markup_limit() {
            return Err(fmt::Error);
        }
        if let Some(style) = style {
            let lettering = style.lettering();
            let export = self
                .export
                .as_deref()
                .or_else(|| self.direct.as_ref().and_then(|(r, _)| r.export.as_ref()));
            if export.is_some_and(|b| b.preserve_letters) {
                self.write("<mi mathvariant=\"")?;
                self.write(lettering.mathml_variant())?;
                self.write("\">")?;
                self.write(&AnsiHtmlFormatter::escape_html(text))?;
            } else {
                self.write("<mi mathvariant=\"normal\">")?;
                self.write(&AnsiHtmlFormatter::escape_html(&lettering.unicode(text)))?;
            }
            self.write("</mi>")
        } else {
            self.write(&Renderer::token("mi", text))
        }
    }

    fn operator(&mut self, text: &str) -> fmt::Result {
        if text.len() > self.markup_limit() {
            return Err(fmt::Error);
        }
        self.write(&Renderer::operator(text))
    }

    fn delimiter(&mut self, text: &str) -> fmt::Result {
        if text.len() > self.markup_limit() {
            return Err(fmt::Error);
        }
        self.write(&Renderer::token("mo", text))
    }

    fn argument(&mut self, i: usize, slot: view::Slot, parent: Parent) -> fmt::Result {
        let AtomView::Fun(f) = self.atom else {
            unreachable!()
        };
        let arg = f.get(i);
        let wrap = parent.groups_native(arg, PrintMode::MathML);
        if let Some((renderer, depth)) = &mut self.direct {
            self.path.push(i);
            let depth = *depth + 1;
            let body = renderer.render_factor(
                arg,
                self.path,
                depth,
                &mut None,
                self.child.clone(),
                parent,
            );
            self.path.pop();
            if wrap || matches!(slot, view::Slot::Fenced) {
                Renderer::write_fence(&mut self.markup, &body);
            } else {
                self.markup.push_str(&body);
            }
        } else if matches!(slot, view::Slot::Named)
            && let Some(name) = alphabet::index_name(arg)
        {
            self.visit_inline_child()?;
            self.path.push(i);
            let token = Renderer::token("mi", &name);
            let tag = if self.export.is_some() {
                token
            } else {
                let len = token.len();
                let tagged = Renderer::tagged(token, self.path);
                self.path_bytes += tagged.len() - len;
                tagged
            };
            self.path.pop();
            self.write(&tag)?;
        } else {
            if wrap {
                self.write("<mrow><mo>(</mo>")?;
            }
            self.defer(Target::Child(i, None), parent);
            if wrap {
                self.write("<mo>)</mo></mrow>")?;
            }
        }
        Ok(())
    }

    fn map_arg(&mut self, index: usize, edit: &PrintTransform, parent: Parent) -> fmt::Result {
        self.defer(Target::Child(index, Some(edit.clone())), parent);
        Ok(())
    }

    fn native(&mut self, parent: Parent) -> fmt::Result {
        self.defer(Target::Native, parent);
        Ok(())
    }

    fn at(&mut self, index: usize, layout: &PrintFragment, parent: Parent) -> fmt::Result {
        let AtomView::Fun(f) = self.atom else {
            unreachable!()
        };
        self.visit_inline_child()?;
        let outer = self.atom;
        self.atom = f.get(index);
        let prev = self.child.clone();
        self.child = self.child.child(PrintRole::Argument);
        self.path.push(index);
        let open = if self.export.is_some() {
            self.write("<mrow>")
        } else {
            let open = Renderer::open_tagged(self.path, 0);
            self.path_bytes += open.len() - "<mrow>".len();
            self.write(&open)
        };
        let result = open
            .and_then(|()| self.fragment(layout, parent))
            .and_then(|()| self.write("</mrow>"));
        // A failed staging pass must leave the path intact for native fallback.
        self.path.pop();
        self.atom = outer;
        self.child = prev;
        result
    }

    fn infix_arguments(&mut self, op: &InfixOperator, len: usize) -> fmt::Result {
        if op.symbol.len() > self.markup_limit() {
            return Err(fmt::Error);
        }
        // Defer one list, even for thousands of operands.
        self.defer(
            Target::List(SelectedArguments {
                first: 0,
                total: len,
                separator: Separator::Infix(Box::new(op.clone())),
                marker_base: 0,
            }),
            Parent::Free,
        );
        Ok(())
    }

    fn arguments(&mut self, list: view::Arguments, parent: Parent) -> fmt::Result {
        // Opening an at() child uses its own printer, so the marker
        // addresses the original call. Ordinary pages reopen this range.
        let marker_base = if self.path.len() == self.base_depth {
            list.start
        } else {
            0
        };
        self.defer(
            Target::List(SelectedArguments {
                first: list.start,
                total: list.end,
                separator: Separator::Standard(list.separator),
                marker_base,
            }),
            parent,
        );
        Ok(())
    }
}

impl<'r> Dispatch<'r, MathMlAborted> for (&mut Renderer<'_, 'r>, &mut Vec<usize>) {
    fn printers(&mut self) -> &mut MathMlScope<'r> {
        &mut self.0.printers
    }
    fn reject_layout(
        &mut self,
        _: AtomView<'_>,
        reason: &'static str,
    ) -> Result<(), MathMlAborted> {
        self.0.reject(self.1, reason);
        if self.0.failed {
            Err(MathMlAborted)
        } else {
            Ok(())
        }
    }
}

impl Renderer<'_, '_> {
    // The transport size, as (markup, JSON), of the omission of a template's
    // slot at `path`: that of its operand, or of its list's omitted suffix.
    fn slot_omission(&self, path: &[usize], slot: &Pending) -> (usize, usize) {
        let child = match slot.target {
            Target::Child(i, _) => Some(i),
            Target::Native | Target::List(_) => None,
        };
        let (json, attribute) = slot.scope.iter().map(|&i| i as usize).chain(child).fold(
            (marker_path_prefix(path), path_attribute_len(path)),
            |(json, attribute), i| (json + digits(i) + 2, attribute + digits(i) + 1),
        );
        self.omission_cost(json, attribute)
    }

    pub(super) fn builtin(
        &mut self,
        atom: AtomView<'_>,
        path: &mut Vec<usize>,
        depth: usize,
    ) -> Option<String> {
        let AtomView::Fun(f) = atom else {
            return None;
        };
        let notation = notation::notation(f.get_symbol())?;
        let mut output = MathMl {
            child: self.state.child(PrintRole::Argument),
            atom,
            path,
            export: None,
            direct: Some((self, depth)),
            markup: String::new(),
            base_depth: depth,
            path_bytes: 0,
            slots: Vec::new(),
        };
        output
            .builtin(notation, f, Parent::Free)?
            .expect("writing a built-in to a String");
        let body = output.markup;
        self.bytes = self.bytes.saturating_sub(64);
        Some(body)
    }

    pub(super) fn custom(
        &mut self,
        atom: AtomView<'_>,
        path: &mut Vec<usize>,
        state: Frame,
        parent: Parent,
        page: (usize, usize),
        edit: Option<&PrintTransform>,
    ) -> Option<Custom> {
        let opts = self.opts;
        let result = (&mut *self, path).dispatch(
            atom.get_symbol(),
            atom,
            opts,
            state,
            parent,
            edit,
            |(renderer, path), part, scoped| {
                let result = renderer.render_layout(part, atom, path, parent, page, scoped);
                if renderer.failed {
                    Err(MathMlAborted)
                } else {
                    Ok(result)
                }
            },
        );
        result.unwrap_or_else(|_| {
            self.failed = true;
            None
        })
    }

    pub(super) fn render_layout(
        &mut self,
        fragment: &PrintFragment,
        atom: AtomView<'_>,
        path: &mut Vec<usize>,
        parent: Parent,
        (start, limit): (usize, usize),
        scoped: bool,
    ) -> Option<Custom> {
        // Stage raw and structured markup under the same limits. Preserve
        // scoped raw paths and the enclosing row for structured operands.
        let depth = path.len();
        let mut fragment = fragment;
        while let PrintFragment::Head(inner) = fragment {
            fragment = inner;
        }
        let raw = matches!(fragment.content(), PrintFragment::Raw(_));
        let tagged = self.export.is_none() && if raw { scoped } else { depth != 0 };
        let mut template = MathMl {
            child: self.state.child(PrintRole::Argument),
            atom,
            markup: if tagged {
                Self::open_tagged(path, 0)
            } else {
                String::from("<mrow>")
            },
            path,
            export: self.export.as_mut(),
            direct: None,
            base_depth: depth,
            path_bytes: 0,
            slots: Vec::new(),
        };
        if tagged && !raw {
            template.markup.push_str("<mrow>");
        }
        let staged = match fragment.content() {
            PrintFragment::Raw(text) if text.len() > template.markup_limit() => Err(fmt::Error),
            PrintFragment::Raw(text) if !scoped && parent.groups_raw() => {
                Self::write_fence(&mut template.markup, text);
                Ok(())
            }
            PrintFragment::Raw(text) => template.write(text),
            _ => template.fragment(fragment, parent),
        };
        if staged.is_err() {
            if self.export.is_some() {
                self.exceed(Limit::Bytes);
                return Some(Custom::single(String::new()));
            }
            self.reject(path, "custom MathML exceeds the fixed markup budget");
            return None;
        }
        template.markup.push_str("</mrow>");
        if tagged && !raw {
            template.markup.push_str("</mrow>");
        }
        let markup_limit = template.markup_limit();
        let MathMl { markup, slots, .. } = template;
        let bytes = markup.len();
        let nodes = markup.bytes().filter(|&b| b == b'<').count();
        if let Some(b) = &mut self.export {
            let Some(remaining) = b.bytes.checked_sub(bytes) else {
                self.exceed(Limit::Bytes);
                return Some(Custom::single(String::new()));
            };
            b.bytes = remaining;
        } else if bytes > markup_limit || nodes > MAX_NODES {
            self.reject(path, "custom MathML exceeds the fixed markup budget");
            return None;
        }
        // Every slot may need an omission of its own: a fixed slot has no
        // enclosing list to discard it, and a list slot ends in its omitted
        // suffix. The transport size, as (markup, JSON), of each.
        // Export has no transport limits: its slots need no reservations.
        let omissions: Vec<_> = slots
            .iter()
            .map(|slot| {
                if self.export.is_none() {
                    self.slot_omission(path, slot)
                } else {
                    (0, 0)
                }
            })
            .collect();
        let (mut rest_markup, mut rest_json) = omissions
            .iter()
            .fold((0, 0), |(m, j), &(markup, json)| (m + markup, j + json));
        // The template is assembled before its operands: charge its markup
        // and JSON encoding now, so that they bound the operands' budgets.
        // Reserve a marker, and the transport size, for the omission of each
        // slot too. A nested template whose slots could not all have one is
        // a single omission of its enclosing list or template. On its own
        // page, its slots keep what they can, and a slot past the page's
        // markers or JSON shows a static ellipsis instead.
        let json = if self.export.is_none() {
            json_escaped_len(&markup)
        } else {
            0
        };
        let t = &self.transport;
        let room = self.export.is_some()
            || (self.markers.len() + self.marker_slots + slots.len() <= MAX_MARKERS
                && bytes + rest_markup <= t.markup
                && json + rest_json <= t.json);
        let transport =
            self.export.is_none() && (bytes > t.markup || json > t.json || (depth != 0 && !room));
        if bytes > self.bytes || nodes > self.nodes || transport {
            self.budget_exhausted = true;
            self.budget_holes += 1;
            return Some(Custom::single(self.hole(atom, path)));
        }
        self.bytes -= bytes;
        self.nodes -= nodes;
        self.spend(&markup);
        if slots.is_empty() {
            return Some(Custom::single(markup));
        }
        let mut body = String::with_capacity(bytes);
        let mut offset = 0;
        let mut page = None;
        let mut slots_left = slots.into_iter().zip(omissions);
        while let Some((slot, (own_markup, own_json))) = slots_left.next() {
            if self.failed {
                break;
            }
            body.push_str(&markup[offset..slot.offset]);
            offset = slot.offset;
            let mut local = atom;
            for &i in &slot.scope {
                let AtomView::Fun(f) = local else {
                    unreachable!()
                };
                path.push(i as usize);
                local = f.get(i as usize);
            }
            rest_markup -= own_markup;
            rest_json -= own_json;
            let siblings = slots_left.len();
            // Without room for every omission, the slots share the page as
            // ordinary siblings do, but keep room for the static ellipsis of
            // each: one past the page's markers or its JSON.
            let reserve = if room {
                (rest_markup, rest_json)
            } else {
                (
                    siblings * STATIC_OMISSION.len(),
                    siblings * json_escaped_len(STATIC_OMISSION),
                )
            };
            // The atom that a fixed slot omits, with its path.
            let fixed = match &slot.target {
                Target::Child(i, _) => {
                    let AtomView::Fun(f) = local else {
                        unreachable!()
                    };
                    Some((f.get(*i), Some(*i)))
                }
                Target::Native => Some((local, None)),
                Target::List(_) => None,
            };
            let chained =
                matches!(parent, Parent::Operand(..)) && matches!(slot.parent, Parent::Operand(..));
            self.with_slot_budget(siblings, chained, reserve, |renderer| {
                // Within the slot's own share: an omission that replaces it
                // must leave the later slots their reservations too.
                let checkpoint = renderer.checkpoint();
                let start_len = body.len();
                match slot.target {
                    Target::Native => {
                        let mut state = slot.child;
                        state.position.depth -= 1;
                        renderer.with_state(state, |r| {
                            body.push_str(&r.native_operand(local, path, slot.parent))
                        });
                    }
                    Target::Child(i, edit) => {
                        let AtomView::Fun(f) = local else {
                            unreachable!()
                        };
                        path.push(i);
                        let child_depth = path.len();
                        body.push_str(&renderer.render_operand(
                            f.get(i),
                            path,
                            child_depth,
                            &mut None,
                            slot.child,
                            slot.parent,
                            edit.as_ref(),
                        ));
                        path.pop();
                        if slot.scope.is_empty() && f.get_nargs() == 1 {
                            page = Some((1, 1));
                        }
                    }
                    Target::List(selection) => {
                        let first = selection.first;
                        let len = selection.total - first;
                        let (relative, limit) = if slot.scope.is_empty() {
                            (start.min(len.saturating_sub(1)), limit.max(1))
                        } else {
                            (0, renderer.nested_limit)
                        };
                        // A continuation inside at() reopens the selected
                        // function. Preserve the enclosing layout even when
                        // the slot itself supplied the subscript, accent or
                        // named role.
                        let owner = if slot.scope.is_empty() {
                            renderer.state.clone()
                        } else {
                            let mut frame = slot.child.clone();
                            frame.position.depth -= 1;
                            frame.position.role = PrintRole::Argument;
                            frame
                        };
                        let (args, next) = renderer.with_state(owner, |r| {
                            r.sequence_inner(
                                local,
                                path,
                                path.len(),
                                first + relative,
                                limit,
                                slot.parent,
                                Some((&selection, slot.child)),
                            )
                        });
                        body.push_str(&args);
                        if slot.scope.is_empty() {
                            page = Some(((next - first).max(1), len.max(1)));
                        }
                    }
                }
                // A fixed slot that took a marker kept for a later slot
                // becomes one omission, as an item of a list would. So does
                // one that showed a static ellipsis for want of a marker or
                // of JSON, if the slot as a whole can have a marker: its
                // parts then stay navigable. The slot is discarded, not
                // rendered again: no printer sees its atoms twice.
                let Some((omitted, index)) = fixed else {
                    return;
                };
                let t = checkpoint.6;
                let navigable = checkpoint.2 + renderer.marker_slots < MAX_MARKERS
                    && own_json <= t.json.saturating_add(t.json_credit);
                if !renderer.failed
                    && renderer.export.is_none()
                    && (renderer.marker_overflow(checkpoint.2)
                        || (navigable && renderer.static_omissions > checkpoint.7))
                {
                    renderer.restore(checkpoint);
                    renderer.budget_exhausted = true;
                    renderer.budget_holes += 1;
                    body.truncate(start_len);
                    path.extend(index);
                    let entry = renderer.transport;
                    let omission = renderer.hole(omitted, path);
                    renderer.settle(entry, &omission, true);
                    body.push_str(&omission);
                }
            });
            path.truncate(depth);
        }
        body.push_str(&markup[offset..]);
        Some(Custom { body, page })
    }
}

// String-only consumers of Symbol::get_print_function have no parent page.
pub(crate) fn format_fragment(
    fragment: &PrintFragment,
    atom: AtomView<'_>,
    opts: &RenderOptions,
    state: Frame,
) -> Option<String> {
    let limit = opts.layout.max_terms.unwrap_or(500);
    let mut cache = PrintCache::default();
    let mut renderer = Renderer::new(
        opts,
        state.clone(),
        MathMlLayout::DETAILED,
        limit,
        &[],
        None,
        cache.scope(None),
    );
    let body = renderer
        .render_layout(
            fragment,
            atom,
            &mut vec![],
            state.position.binding(),
            (0, limit),
            false,
        )?
        .body;
    Some(without_markers(body, renderer.markers.len()))
}
