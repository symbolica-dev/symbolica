"""Pages stay within the viewer's transport limits, in one render per page."""

import json
import unittest

from symbolica import E, S, Print


def nested_sums(outer, inner):
    terms = sum((S(f"transport_py::a{j}") for j in range(inner)), E("0"))
    return sum((S(f"transport_py::x{i}") * terms for i in range(outer)), E("0"))


def escaped_identifiers(count=50, length=1850):
    """Identifiers whose every letter Python's JSON encoder escapes."""
    return sum((S(f"transport_py::e{i:02}" + "α" * length) for i in range(count)), E("0"))


def repeated_powers(count=501):
    s = E("x+y+z")
    return S("transport_py::f")(*([s**s] * count))


class TransportLimitTests(unittest.TestCase):
    def viewer(self, expression, **kwargs):
        viewer = expression.formatted(**kwargs).mathml_viewer()
        self.addCleanup(viewer.close)
        return viewer

    def assert_transportable(self, page):
        for layout in [page, *page["layouts"]]:
            single = {key: value for key, value in layout.items() if key != "layouts"}
            self.assertLessEqual(len(layout["html"].encode()), 256 * 1024)
            self.assertLessEqual(len(json.dumps(single)), 512 * 1024)
            self.assertLessEqual(len(layout["markers"]), 1000)
            self.assertLess(layout["start"], layout["end"])
            # The omitted remainder stays navigable.
            if layout["end"] < layout["total"]:
                self.assertIn(([], layout["end"]),
                              [(path, start) for (path, _), start
                               in zip(layout["markers"], layout["marker_starts"])])

    def test_escaped_markup_fits_the_json_budget(self):
        # 50 names of 1850 letters fit 256 KiB of UTF-8 markup, but each α is
        # a six-byte escape in JSON: the page must end within 512 KiB.
        page = self.viewer(escaped_identifiers(), page_size=200).page()
        self.assert_transportable(page)
        self.assertGreater(page["end"], 1)
        self.assertLess(page["end"], page["total"])

    def test_omissions_fit_the_marker_limit(self):
        # Compact layouts omit both the base and the exponent of each power.
        page = self.viewer(repeated_powers(), page_size=500).page()
        self.assert_transportable(page)
        # The compact alternative needs nearly every marker it may send.
        self.assertGreater(max(len(p["markers"]) for p in [page, *page["layouts"]]), 900)

    def send(self, viewer, action, **message):
        _, page = viewer.handle_message(dict(action=action, request="r", **message))
        self.assertNotIn("error", page)
        return page

    def test_unicode_infix_operators_fit_the_json_budget(self):
        # Each α of the operator is two bytes of markup but a six-byte JSON
        # escape: 500 such separators exceed 512 KiB of JSON.
        f = S("transport_py::alpha_infix", print=Print.infix("α" * 256))
        page = self.viewer(f(*range(500)), page_size=500).page()
        self.assert_transportable(page)
        self.assertGreater(page["end"], 100)
        self.assertLess(page["end"], page["total"])

    def test_delete_characters_fit_the_json_budget(self):
        # JSON escapes DEL as \u007f, like a control character.
        d = S("transport_py::delete", print=Print.text("\x7f" * 3000))
        f = S("transport_py::deletes")
        page = self.viewer(f(*([d] * 60)), page_size=250).page()
        self.assert_transportable(page)
        self.assertGreater(page["end"], 1)
        self.assertLess(page["end"], page["total"])

    def test_fixed_template_slots_fit_the_json_budget_on_deep_pages(self):
        # Every opened omission adds its path to the metadata of each marker
        # of its page. 1000 fixed slots each need an omission of their own.
        f = S("transport_py::slots", print=Print.sequence([Print.arg(i) for i in range(1000)]))
        h = S("transport_py::slots_wrapper")
        expression = f(*([E("x+y+z")] * 1000))
        for _ in range(160):
            expression = h(expression)
        viewer = self.viewer(expression)
        page = viewer.page()
        self.assert_transportable(page)
        opened = 0
        while page["markers"] and opened < 8:
            page = self.send(viewer, "open", value=page["markers"][0][0])
            self.assert_transportable(page)
            opened += 1
        # The template's own page, and the page of one of its slots.
        self.assertGreater(opened, 5)
        self.assertIn("<mi>x</mi>", page["html"])

    def test_slots_without_omissions_ignore_excess_marker_reservations(self):
        # The reservations of 1023 fixed slots alone exceed the page's 1000
        # markers, but a slot that shows an integer takes none of them.
        f = S("transport_py::many_slots",
              print=Print.sequence([Print.arg(i) for i in range(1023)]))
        page = self.viewer(f(*range(1023))).page()
        self.assert_transportable(page)
        for layout in [page, *page["layouts"]]:
            self.assertEqual(layout["markers"], [])
            self.assertNotIn("<mtext>⋯</mtext>", layout["html"])
            self.assertEqual(layout["html"].count("<mn>"), 1023)

    def test_list_slots_leave_markers_for_later_fixed_slots(self):
        # In the most compact layout, each power omits its base and exponent.
        # The argument list must stop in time for the fixed slot after it.
        g = S("transport_py::list_then_fixed",
              print=Print.sequence([Print.args(1), Print.arg(0)]))
        s = E("x+y+z")
        page = self.viewer(g(*([s**s] * 502)), page_size=500).page()
        self.assert_transportable(page)
        compact = next(p for p in [page, *page["layouts"]] if p["layout"] == 7)
        self.assertNotIn("<mtext>⋯</mtext>", compact["html"])
        self.assertEqual(compact["html"].count("data-symbolica-marker="),
                         len(compact["markers"]))
        self.assertTrue(any(path[:1] == [0] for path, _ in compact["markers"]))

    def test_large_pages_fit_every_limit(self):
        for name, expression in [("25x150", nested_sums(25, 150)),
                                 ("60x400", nested_sums(60, 400)),
                                 ("100x1000", nested_sums(100, 1000))]:
            for size in (25, 500):
                with self.subTest(name=name, size=size):
                    self.assert_transportable(self.viewer(expression, page_size=size).page())

    def test_custom_printers_see_each_atom_once_per_page(self):
        # Long nested names exhaust the markup budget only while their many
        # arguments render. Such a page used to be rendered again with less
        # markup, calling a stateful printer twice for the same atoms.
        calls = [S(f"transport_py::g{k}")(*[S(f"transport_py::v{k}_{j}") for j in range(500)])
                 for k in range(15)]
        heads = [S(f"transport_py::n{i:02}" + "h" * 3798) for i in range(28)]
        expression = heads[0](*calls)
        for head in heads[1:]:
            expression = head(expression)
        seen, repeated = set(), []

        def printer(atom, **kwargs):
            if atom in seen:
                repeated.append(atom)
            seen.add(atom)
            return None

        html = expression.formatted(print=printer, page_size=500)._repr_html_()
        self.assertEqual(repeated, [])
        self.assertGreater(len(seen), 28)
        self.assertLessEqual(len(html.encode()), 256 * 1024 + 4096)


if __name__ == "__main__":
    unittest.main()
