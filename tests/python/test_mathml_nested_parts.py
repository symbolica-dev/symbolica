"""Previews of nested parts are standalone pages, and nested sums stay bounded."""

import itertools
import unittest
from xml.etree import ElementTree

from symbolica import E, S, Matrix, MathMLViewer, Print

FLOW = '<mrow style="display:inline-flex'
DOT = S("nested_parts_py::dot", print=Print.infix("·"))


def numerator(first=True):
    """A coefficient times a sum with one term that multiplies a long sum of
    products of scalar products. With first=False, that term sorts last."""
    vectors = [S(f"k{i}") for i in range(1, 5)] + [S("p1"), S("p2")]
    pairs = list(itertools.combinations_with_replacement(vectors, 2))
    dp = lambda i: DOT(*pairs[i % len(pairs)])
    triples = list(itertools.combinations(range(len(pairs)), 3))[:700:7]
    inner = sum(((-1) ** j * (j + 2) * dp(a) * dp(b) * dp(c)
                 for j, (a, b, c) in enumerate(triples)), E("0"))
    rest = sum((dp(j) * dp(j + 5) * dp(j + 11) * (j + 1) for j in range(8)), E("0"))
    other = S("a0") if first else DOT(vectors[0], vectors[0]) - S("m") ** 2
    return E("1/32") * E("1𝑖") * S("G") ** 8 * (inner * other + rest)


def scalar_products(count):
    """A sum of `count` distinct products of two scalar products."""
    vectors = [S(f"k{i}") for i in range(1, 5)] + [S("p1"), S("p2")]
    pairs = list(itertools.combinations_with_replacement(vectors, 2))
    duos = list(itertools.combinations(range(len(pairs)), 2))[:count]
    return sum(((j + 1) * DOT(*pairs[a]) * DOT(*pairs[b])
                for j, (a, b) in enumerate(duos)), E("0"))


def body(html):
    """The markup inside the root math element."""
    return html[html.index(">") + 1:]


def markers(page):
    return [(path, start, page.get("layout", 0))
            for (path, _), start in zip(page["markers"], page["marker_starts"])]


class OpaqueParts:
    """A provider whose one item holds a part with an opaque path, such as a
    matrix's flattened cell index. Its kind does not make the path positional."""

    def page(self, path, start, size, layout, expansions):
        if path:
            end = min(start + size, 50)
            return dict(html=f"<math><mi>part_{start}_{end}</mi></math>", start=start,
                        end=end, total=50, kind="Sum", unit="terms")
        shown = next((count for part, count in expansions if list(part) == [789]), 5)
        if shown >= 50:
            return dict(html="<math><mi>complete</mi></math>", start=0, end=1, total=1,
                        kind="Sum", unit="terms")
        return dict(html=(f"<math><mi>root_{shown}</mi>"
                          '<mtext data-symbolica-marker="0">[1]</mtext></math>'),
                    start=0, end=1, total=1, kind="Sum", unit="terms",
                    markers=[([789], "Inspect part")], marker_starts=[shown])


class NestedPartsTests(unittest.TestCase):
    def viewer(self, expression):
        viewer = expression.formatted().mathml_viewer()
        self.addCleanup(viewer.close)
        return viewer

    def test_previewed_and_opened_sum_factors_are_standalone(self):
        terms = sum((E(str(i + 1)) * S(f"t{i}") ** 2 for i in range(200)), E("0"))
        x, c = S("x", "c")
        for expression in (x * terms, c + x * terms):
            with self.subTest(expression=str(expression)[:12]):
                viewer = self.viewer(expression)
                initial = viewer.page()
                sums = []
                for path, start, layout in (m for page in [initial, *initial["layouts"]]
                                            for m in markers(page)):
                    field, preview = viewer.handle_message(dict(
                        action="preview", value=path, layout=layout, popup=True,
                        size=25, request="r"))
                    self.assertEqual(field, "preview")
                    self.assertNotIn("error", preview)
                    # Term order depends on symbol creation order: also other
                    # parts can be omitted. Check every previewed sum.
                    if preview["kind"] != "Sum" or preview["end"] - preview["start"] < 2:
                        continue
                    # Not fenced or signed for the enclosing product or sum.
                    self.assertTrue(body(preview["html"]).startswith(FLOW), preview["html"][:400])
                    sums.append((path, layout))
                self.assertTrue(sums)
                path, layout = sums[-1]
                _, opened = viewer.handle_message(dict(
                    action="open", value=path, layout=layout, size=25))
                self.assertTrue(body(opened["html"]).startswith(FLOW), opened["html"][:400])
                ElementTree.fromstring(opened["html"])

    def test_nested_sums_leave_room_for_the_enclosing_terms(self):
        viewer = self.viewer(numerator())
        initial = viewer.page()
        for page in [initial, *initial["layouts"]][:3]:
            with self.subTest(layout=page.get("layout", 0)):
                # All nine outer terms are shown; only the nested sum is omitted.
                self.assertEqual([path for path, _ in page["markers"]], [[2, 0, 1]])
                self.assertTrue(0 < page["marker_starts"][0] < 100)
                # The nested sum inside a product term can wrap its terms.
                self.assertGreaterEqual(page["html"].count('data-symbolica-sum=""'), 2)
                paths = {node.get("data-symbolica-path")
                         for node in ElementTree.fromstring(page["html"]).iter()}
                self.assertLessEqual({f"2/{i}" for i in range(9)}, paths)

    def test_show_more_on_nested_sums_makes_progress(self):
        for first in (True, False):
            with self.subTest(first=first):
                viewer = self.viewer(numerator(first))
                page = viewer.page()
                shown = {}
                for _ in range(16):
                    if not page["markers"]:
                        break
                    path, start, layout = markers(page)[0]
                    self.assertGreater(start, shown.get(tuple(path), -1), (path, start))
                    shown[tuple(path)] = start
                    field, page = viewer.handle_message(dict(
                        action="expand", value=path, layout=layout, size=25))
                    self.assertEqual(field, "page")
                    self.assertNotIn("error", page)
                else:
                    self.fail("Show more did not finish the expression")

    def test_outer_sum_popup_wraps_a_nested_sum_in_a_product_term(self):
        viewer = self.viewer(numerator(first=False))
        initial = viewer.page()
        outer = [m for page in [initial, *initial["layouts"]] for m in markers(page)
                 if m[0] == [2]]
        self.assertTrue(outer)
        path, start, layout = outer[0]
        _, preview = viewer.handle_message(dict(
            action="preview", value=path, layout=layout, popup=True, size=25,
            request="r", start=0))
        self.assertNotIn("error", preview)
        self.assertEqual((preview["start"], preview["end"], preview["total"]), (0, 9, 9))
        self.assertTrue(body(preview["html"]).startswith(FLOW), preview["html"][:400])
        self.assertIn('data-symbolica-sum=""', preview["html"])
        self.assertTrue(preview["can_expand"])

    def send(self, viewer, action, **message):
        field, page = viewer.handle_message(dict(action=action, request="r", **message))
        self.assertIn(field, ("page", "preview"))
        return page

    def test_root_show_more_grows_a_text_bound_page(self):
        # Every term is a distinct identifier of about 3,100 characters: the
        # text budget, not the item count, ends the page.
        for count in (40, 100):
            with self.subTest(count=count):
                viewer = self.viewer(sum((S(f"nested_parts_py::v{count}_{i:03}" + "q" * 3100)
                                          for i in range(count)), E("0")))
                page = viewer.page()
                self.assertLess(page["end"], 25)
                while page["markers"]:
                    self.assertEqual(markers(page), [([], page["end"], 0)])
                    preview = self.send(viewer, "preview", value=[], popup=True, size=25,
                                        start=page["end"])
                    if not preview["can_expand"]:
                        break
                    expanded = self.send(viewer, "expand", value=[], size=25)
                    self.assertNotIn("error", expanded)
                    self.assertGreater(expanded["end"], page["end"])
                    self.assertLessEqual(len(expanded["html"]), 256 * 1024)
                    page = expanded
                if count == 40:
                    self.assertEqual((page["start"], page["end"], page["total"]), (0, 40, 40))
                    self.assertFalse(page["markers"])
                else:
                    # At the page's fixed ceilings, Show more is not offered;
                    # requesting it anyway keeps the page.
                    self.assertTrue(page["markers"])
                    self.assertLess(page["end"], count)
                    again = self.send(viewer, "expand", value=[], size=25)
                    self.assertEqual(again["html"], page["html"])

    def nested_sum_term(self, name, before, after):
        """A sum of simple terms and, after `before` and before `after` of
        them, one product with a long sum. Terms sort by their encoding, so
        select the simple terms around the product from a larger pool."""
        for attempt in range(6):
            pool = [S(f"nested_parts_py::{name}{attempt}_{i:04}") for i in range(400 << attempt)]
            z = S(f"nested_parts_py::{name}{attempt}_z")
            product = z * scalar_products(150)
            terms = list(sum(pool, E("0")) + product)
            index = next(i for i, term in enumerate(terms) if term.contains(z))
            if index >= before and len(terms) - index - 1 >= after:
                break
        else:
            self.fail("no simple terms sort around the product")
        chosen = terms[index - before:index] + terms[index + 1:index + 1 + after]
        expression = sum(chosen, E("0")) + product
        self.assertTrue(list(expression)[before].contains(z))
        return expression, before

    def nested_popup(self, viewer, index):
        """The popup of the root's omitted suffix, opened at the product
        `index`, and the marker of the product's long sum in that popup."""
        popup = self.send(viewer, "preview", value=[], popup=True, size=25, start=index)
        self.assertNotIn("error", popup)
        self.assertEqual(popup["start"], index)
        nested = [m for m in markers(popup) if len(m[0]) == 2 and m[0][0] == index]
        self.assertTrue(nested, markers(popup))
        path, offset, _ = nested[0]
        sub = self.send(viewer, "preview", value=path, popup=True, size=25, start=offset,
                        context=popup["context"])
        self.assertNotIn("error", sub)
        self.assertEqual(sub["total"], 150)
        return popup, path, sub

    def test_nested_show_more_beyond_the_page_reveals_its_item(self):
        expression, index = self.nested_sum_term("reach", 25, 0)
        for action in ("expand", "expand_all"):
            with self.subTest(action=action):
                viewer = self.viewer(expression)
                initial = viewer.page()
                self.assertEqual((initial["end"], initial["total"]), (25, 26))
                self.assertEqual(markers(initial), [([], 25, 0)])
                popup, path, sub = self.nested_popup(viewer, index)
                self.assertTrue(sub["can_expand"])
                self.assertTrue(sub["can_show_all"])
                page = self.send(viewer, action, value=path, size=25, context=popup["context"])
                self.assertNotIn("error", page)
                # The product's item joins the page and shows its sum in place.
                self.assertEqual((page["start"], page["end"]), (0, 26))
                shown = "/".join(map(str, path))
                self.assertIn(f'data-symbolica-path="{shown}"', page["html"])
                self.assertIn(f'data-symbolica-path="{shown}/30"', page["html"])
                self.assertNotIn([], [p for p, _ in page["markers"]])
                rest = [start for p, start, _ in markers(page) if p == path]
                if action == "expand":
                    # Show more continues after the popup's items.
                    self.assertEqual(len(rest), 1)
                    self.assertGreater(rest[0], sub["start"])
                else:
                    self.assertEqual(rest, [])

    def test_nested_show_more_rejects_unreachable_items(self):
        cases = [("far", 520, 0, 0), ("early", 5, 60, 1)]
        for name, before, after, pages in cases:
            with self.subTest(name=name):
                expression, index = self.nested_sum_term(name, before, after)
                viewer = self.viewer(expression)
                page = viewer.page()
                for _ in range(pages):
                    page = self.send(viewer, "next")
                if pages:
                    # The item precedes the current page.
                    self.assertLess(index, page["start"])
                else:
                    # Expansion never shows more than 500 items of a page.
                    self.assertGreaterEqual(index - page["start"], 500)
                popup, path, sub = self.nested_popup(viewer, index)
                self.assertFalse(sub["can_expand"])
                self.assertFalse(sub["can_show_all"])
                for action in ("expand", "expand_all"):
                    _, failure = viewer.handle_message(dict(
                        action=action, value=path, size=25, context=popup["context"]))
                    self.assertIn("error", failure)
                    self.assertIn("outside the current expansion range", failure["error"])
                    self.assertEqual(viewer.page()["html"], page["html"])


    def test_opaque_part_paths_are_not_item_offsets(self):
        for action in ("expand", "expand_all"):
            with self.subTest(action=action):
                viewer = MathMLViewer(OpaqueParts(), supports_expansion=True)
                self.addCleanup(viewer.close)
                page = viewer.page()
                self.assertEqual(markers(page), [([789], 5, 0)])
                popup = self.send(viewer, "preview", value=[789], popup=True, size=25, start=5)
                self.assertNotIn("error", popup)
                self.assertTrue(popup["can_expand"])
                self.assertTrue(popup["can_show_all"])
                expanded = self.send(viewer, action, value=[789], size=25)
                self.assertNotIn("error", expanded)
                self.assertIn("root_30" if action == "expand" else "complete", expanded["html"])

    def test_show_more_stops_at_the_item_limit(self):
        # The most detailed layout shows 500 of the nested function's 600
        # arguments, the most that an expansion can show.
        g, w = S("nested_parts_py::cap_g", "nested_parts_py::cap_w")
        viewer = self.viewer(w(g(*[S(f"nested_parts_py::cap{i}") for i in range(600)])))
        page = viewer.page()
        self.assertEqual(markers(page), [([0], 500, 0)])
        popup = self.send(viewer, "preview", value=[0], popup=True, size=25, start=500)
        self.assertNotIn("error", popup)
        self.assertFalse(popup["can_expand"])
        expanded = self.send(viewer, "expand", value=[0], size=25)
        self.assertEqual(expanded["html"], page["html"])
        self.assertFalse(expanded["can_collapse"])

    def sized_viewer(self, expression, size):
        viewer = expression.formatted(page_size=size).mathml_viewer()
        self.addCleanup(viewer.close)
        return viewer

    def test_show_more_is_not_offered_at_the_json_ceiling(self):
        # Every α is a six-byte JSON escape: the page's fixed JSON budget, not
        # its growing node and text budgets, ends it after 33 arguments.
        a = S("nested_parts_py::json_" + "α" * 1850)
        viewer = self.sized_viewer(S("nested_parts_py::json_f")(*([a] * 100)), 125)
        page = viewer.page()
        self.assertEqual((page["end"], page["total"]), (33, 100))
        popup = self.send(viewer, "preview", value=[], popup=True, size=125, start=page["end"])
        self.assertNotIn("error", popup)
        self.assertFalse(popup["can_expand"])
        # Requesting it anyway keeps the page, without enabling Collapse.
        expanded = self.send(viewer, "expand", value=[], size=125)
        self.assertEqual(expanded["html"], page["html"])
        self.assertEqual([p["html"] for p in expanded["layouts"]],
                         [p["html"] for p in page["layouts"]])
        self.assertFalse(expanded["can_collapse"])

    def test_compact_layouts_keep_show_more(self):
        # The most detailed layout already shows 500 of g's 600 arguments, but
        # the compact layout 3 shows only 8: Show more from its popup reveals
        # more of them there.
        f, g = S("nested_parts_py::compact_f", "nested_parts_py::compact_g")
        viewer = self.sized_viewer(f(g(*range(600))), 500)
        page = viewer.page()
        self.assertEqual(markers(page), [([0], 500, 0)])
        compact = next(p for p in page["layouts"] if p["layout"] == 3)
        self.assertEqual(markers(compact), [([0], 8, 3)])
        popup = self.send(viewer, "preview", value=[0], layout=3, popup=True, size=500,
                          start=8)
        self.assertNotIn("error", popup)
        self.assertTrue(popup["can_expand"])
        expanded = self.send(viewer, "expand", value=[0], layout=3, size=500)
        self.assertNotIn("error", expanded)
        self.assertEqual(expanded["html"], page["html"])
        # Every layout, including the compact ones, now shows 500 arguments.
        for layout in [expanded, *expanded["layouts"]]:
            self.assertEqual(layout["html"].count("<mn>"), 500)
        self.assertTrue(expanded["can_collapse"])

    def test_show_more_is_not_offered_for_a_template_beyond_the_markers(self):
        # A nested fixed template whose 1000 slots need more markers than the
        # page has is one omission: a larger budget does not let it show.
        f = S("nested_parts_py::slots_f",
              print=Print.sequence([Print.arg(i) for i in range(1000)]))
        g = S("nested_parts_py::slots_g")
        viewer = self.sized_viewer(g(f(*range(1000))), 25)
        page = viewer.page()
        [(path, start, _)] = [m for m in markers(page) if m[0] == [0]]
        popup = self.send(viewer, "preview", value=path, popup=True, size=25, start=start)
        self.assertNotIn("error", popup)
        self.assertFalse(popup["can_expand"])
        # Requesting it anyway keeps every layout, without enabling Collapse.
        expanded = self.send(viewer, "expand", value=path, size=25)
        self.assertEqual(expanded["html"], page["html"])
        self.assertEqual([p["html"] for p in expanded["layouts"]],
                         [p["html"] for p in page["layouts"]])
        self.assertFalse(expanded["can_collapse"])

    def test_compact_layouts_keep_show_more_beyond_the_detailed_page(self):
        # The most detailed layout ends after f's first argument, whose 50
        # long names fill its JSON budget. The compact layout 3 shows 8
        # arguments of the second one: Show more from its popup reveals more.
        a = S("nested_parts_py::reach_" + "α" * 1850)
        f, g = S("nested_parts_py::reach_f", "nested_parts_py::reach_g")
        viewer = self.sized_viewer(f(g(*([a] * 50)), g(*range(60))), 500)
        page = viewer.page()
        self.assertEqual(page["end"], 1)
        compact = next(p for p in page["layouts"] if p["layout"] == 3)
        [(path, start, _)] = [m for m in markers(compact) if m[0] == [1]]
        self.assertEqual(start, 8)
        popup = self.send(viewer, "preview", value=path, layout=3, popup=True, size=25,
                          start=start)
        self.assertNotIn("error", popup)
        self.assertTrue(popup["can_expand"])
        partial = self.send(viewer, "expand", value=path, layout=3, size=25)
        self.assertNotIn("error", partial)
        compact = next(p for p in partial["layouts"] if p["layout"] == 3)
        [(path, partial_start, _)] = [m for m in markers(compact) if m[0] == [1]]
        self.assertEqual(partial_start, 33)
        self.assertEqual(compact["html"].count("<mn>"), 33)
        reopened = self.send(viewer, "preview", value=path, layout=3, popup=True, size=25,
                             start=partial_start)
        self.assertNotIn("error", reopened)
        self.assertTrue(reopened["can_expand"])
        self.assertTrue(reopened["can_collapse"])
        collapsed = self.send(viewer, "collapse", value=path, layout=3)
        self.assertNotIn("error", collapsed)
        compact = next(p for p in collapsed["layouts"] if p["layout"] == 3)
        self.assertEqual(compact["html"].count("<mn>"), 8)
        self.assertFalse(collapsed["can_collapse"])
        expanded = self.send(viewer, "expand", value=path, layout=3, size=500)
        self.assertNotIn("error", expanded)
        compact = next(p for p in expanded["layouts"] if p["layout"] == 3)
        self.assertNotIn([1], [p for p, _ in compact["markers"]])
        self.assertEqual(compact["html"].count("<mn>"), 60)
        self.assertTrue(expanded["can_collapse"])

    def test_nested_show_more_reveals_its_function_argument(self):
        # The popup of the page's omitted arguments shows part of a long sum
        # in the argument after the page: Show more must add that argument.
        f = S("nested_parts_py::args_f")
        long = sum((S(f"nested_parts_py::arg{i:03}" + "q" * 3100) for i in range(150)), E("0"))
        viewer = self.viewer(f(*[S(f"nested_parts_py::arg_b{i}") for i in range(25)], long))
        page = viewer.page()
        self.assertEqual((page["end"], page["total"]), (25, 26))
        popup = self.send(viewer, "preview", value=[], popup=True, size=25, start=25)
        [(path, start, _)] = [m for m in markers(popup) if m[0] == [25]]
        sub = self.send(viewer, "preview", value=path, popup=True, size=25, start=start,
                        context=popup["context"])
        self.assertTrue(sub["can_expand"])
        expanded = self.send(viewer, "expand", value=path, size=25, context=popup["context"])
        self.assertNotIn("error", expanded)
        self.assertEqual((expanded["start"], expanded["end"]), (0, 26))
        self.assertIn('data-symbolica-path="25"', expanded["html"])
        self.assertTrue(expanded["can_collapse"])

    def test_matrix_show_more_and_collapse_need_the_cell_on_the_main_page(self):
        large = E("(1+x)^100").expand()
        viewer = Matrix.from_nested([[large, large]] * 3).formatted(page_size=1).mathml_viewer()
        self.addCleanup(viewer.close)
        page = viewer.page()
        self.assertEqual((page["end"], page["total"]), (1, 3))

        def cell_popup(cell, rows_from):
            """The popup of a cell in the popup of the page's omitted rows."""
            popup = self.send(viewer, "preview", value=[], popup=True, size=25, start=rows_from)
            [(path, start, _)] = [m for m in markers(popup) if m[0] == [cell]]
            sub = self.send(viewer, "preview", value=path, popup=True, size=25, start=start,
                            context=popup["context"])
            self.assertNotIn("error", sub)
            return popup, sub

        # Cell 4 is in row 2, which the one-row main page does not show.
        popup, sub = cell_popup(4, 1)
        self.assertFalse(sub["can_expand"])
        self.assertFalse(sub["can_show_all"])
        self.assertFalse(sub["can_collapse"])
        expanded = self.send(viewer, "expand", value=[4], size=25, context=popup["context"])
        self.assertEqual(expanded["html"], page["html"])
        self.assertFalse(expanded["can_collapse"])
        # An expansion of cell 2 on the second page stays when paging back,
        # but collapsing it there would not change the first page.
        second = self.send(viewer, "next")
        self.assertEqual(second["start"], 1)
        [(path, start, _)] = [m for m in markers(second) if m[0] == [2]]
        shown = self.send(viewer, "preview", value=path, popup=True, size=25, start=start)
        self.assertTrue(shown["can_expand"])
        grown = self.send(viewer, "expand", value=path, size=25)
        self.assertNotEqual(grown["html"], second["html"])
        shown = self.send(viewer, "preview", value=path, popup=True, size=25,
                          start=next(s for p, s, _ in markers(grown) if p == path))
        self.assertTrue(shown["can_collapse"])
        self.assertEqual(self.send(viewer, "previous")["html"], page["html"])
        _, sub = cell_popup(2, 1)
        self.assertFalse(sub["can_collapse"])


if __name__ == "__main__":
    unittest.main()
