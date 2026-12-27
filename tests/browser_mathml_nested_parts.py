"""Viewer regressions for nested sums, standalone parts and short operations.

Requires a locally built Symbolica and Playwright. Run this file directly;
SYMBOLICA_TEST_BROWSER selects the engine (default chromium). The
corresponding *_EXECUTABLE and SYMBOLICA_TEST_FONT can select local files.
"""

import itertools
import os
from pathlib import Path
import unittest

from symbolica import E, S, MathMLViewer, Print

# Initialize the native allocator before the browser driver's TLS users.
DOT = S("nested_parts::dot", print=Print.infix("·"))


def d0114_like(first=True):
    """The shape of a four-loop numerator: a coefficient times a sum with a
    term that multiplies a long sum of products of scalar products. With
    first=False, that term sorts last and appears in the outer sum's popup."""
    vectors = [S(f"k{i}") for i in range(1, 5)] + [S("p1"), S("p2")]
    pairs = list(itertools.combinations_with_replacement(vectors, 2))
    dp = lambda i: DOT(*pairs[i % len(pairs)])
    triples = list(itertools.combinations(range(len(pairs)), 3))[:700:7]
    inner = sum(((-1) ** j * (j + 2) * dp(a) * dp(b) * dp(c)
                 for j, (a, b, c) in enumerate(triples)), E("0"))
    rest = sum((dp(j) * dp(j + 5) * dp(j + 11) * (j + 1) for j in range(8)), E("0"))
    other = S("a0") if first else DOT(vectors[0], vectors[0]) - S("m") ** 2
    return E("1/32") * E("1𝑖") * S("G") ** 8 * (inner * other + rest)


SUM_FACTOR = S("x") * sum((E(str(i + 1)) * S(f"t{i}") ** 2 for i in range(200)), E("0"))
D0114 = d0114_like()
D0114_LAST = d0114_like(first=False)


class NarrowRoot:
    """A main page of one short term and an omission, whose popup shows a
    long wrappable sum. The main view does not depend on the viewport width."""

    terms = sum((E(str(i + 1)) * S(f"t{i}") ** 2 for i in range(200)), E("0"))

    def page(self, path, start, size, layout, expansions):
        if path:
            # The sum's native page of the requested size, from its start.
            viewer = self.terms.formatted(page_size=size).mathml_viewer()
            pages = viewer.page()
            viewer.close()
            page = next((p for p in pages["layouts"] if p["layout"] == layout), pages)
            assert start == 0
            return dict({key: page[key] for key in
                         ("html", "start", "end", "total", "kind", "unit", "marker_starts")},
                        markers=[(path + part, label) for part, label in page["markers"]])
        return dict(html=('<math display="block"><mi>x</mi><mo>+</mo>'
                          '<mtext data-symbolica-marker="0">[1]</mtext></math>'),
                    start=0, end=1, total=1, kind="Expression", unit="terms",
                    markers=[([0], "Inspect sum")], marker_starts=[0])


from playwright.async_api import async_playwright

JAVASCRIPT = (Path(__file__).resolve().parents[1]
              / "src/api/python/display/paging.js").read_text()

ROOT_FLOW = ('<mrow style="display:inline-flex;flex-wrap:wrap;align-items:baseline;'
             'max-width:var(--symbolica-wrap-width,min(650px,80vw));row-gap:.5em">')
SCALAR = ('<mrow><mo>(</mo><mrow data-symbolica-infix="product" data-test-scalar="">'
          '<msub><mi>k</mi><mn>{0}</mn></msub><mo>·</mo>'
          '<msub><mi>k</mi><mn>{1}</mn></msub></mrow><mo>)</mo></mrow>')


def fixture(html):
    return dict(html=html, start=0, end=1, total=1, kind="Expression", unit="terms",
                markers=[], marker_ids=[], marker_starts=[], layout=0, previous=False,
                next=None, back=False, page_size=25, supports_expansion=True,
                can_collapse=False)


def indivisible_page():
    """A product, a squared scalar product and an indivisible wide term."""
    factors = ''.join(
        f'<mrow data-symbolica-factor="">'
        + ('' if i == 0 else '<mo>&#x2062;</mo><mspace width="0.167em"/>')
        + f'<msub><mi>x</mi><mn>{i}</mn></msub></mrow>' for i in range(16))
    product = ('<mtable data-symbolica-product="" data-symbolica-row-gap="0.5em" '
               'columnalign="left" rowspacing="0"><mtr><mtd style="padding:0"><mrow>'
               + factors + '</mrow></mtd></mtr></mtable>')
    power = f'<msup>{SCALAR.format(1, 2)}<mn>2</mn></msup>'
    terms = [product, '<mo form="infix">+</mo>' + power,
             '<mo form="infix">+</mo><mi>wide</mi><mspace width="1500px"/>']
    return fixture('<math display="block" style="font-size:21px">' + ROOT_FLOW
                   + ''.join(f'<mrow style="flex:0 0 auto">{t}</mrow>' for t in terms)
                   + '</mrow></math>')


def flat_scalar_products_page():
    """Scalar products in a long unbreakable term of a wrapped nested sum, and
    a squared scalar product next to a long unbreakable row."""
    products = '<mo>&#x2062;</mo>'.join(SCALAR.format(i, i + 1) for i in range(1, 15, 2))
    terms = (f'<mrow data-symbolica-term=""><mn>2</mn><mo>&#x2062;</mo>{products}</mrow>'
             '<mrow data-symbolica-term=""><mo form="infix">+</mo><mi>b</mi></mrow>')
    nested = ('<mtable data-symbolica-sum="" data-symbolica-row-gap="0.35em" columnalign="left" '
              'rowspacing="0"><mtr><mtd style="padding:0"><mrow>' + terms
              + '</mrow></mtd></mtr></mtable>')
    power = (f'<mrow><msup>{SCALAR.format(1, 2)}<mn>2</mn></msup><mo>&#x2062;</mo>'
             + '<mo>&#x2062;</mo>'.join(f'<msub><mi>long_symbol</mi><mn>{i}</mn></msub>'
                                        for i in range(8)) + '</mrow>')
    return fixture('<math display="block" style="font-size:21px">' + ROOT_FLOW
                   + f'<mrow style="flex:0 0 auto"><mi>a</mi><mo>&#x2062;</mo><mrow><mo>(</mo>'
                   + nested + '<mo>)</mo></mrow></mrow>'
                   + f'<mrow style="flex:0 0 auto"><mo form="infix">+</mo>{power}</mrow>'
                   + '</mrow></math>')


def wide_first_operand_page():
    """A user-defined sum whose first operand alone nearly fills the line."""
    return fixture('<math display="block" style="font-size:21px">'
                   '<mrow data-symbolica-infix="sum"><mrow><mspace width="300px" height="20px"/>'
                   '</mrow><mo>+</mo><mi>x</mi></mrow></math>')


# Whether the popup and its Close button lie within the browser viewport.
POPUP_IN_VIEW = r"""host => {
  const root = host.shadowRoot, inside = rect => rect.width > 0 && rect.height > 0
    && rect.left >= -.5 && rect.top >= -.5
    && rect.right <= innerWidth + .5 && rect.bottom <= innerHeight + .5;
  const popup = root.querySelector('.preview'), close = root.querySelector('.preview-close');
  const anchor = root.querySelector('.math-content button.omission').getBoundingClientRect();
  return { popup: inside(popup.getBoundingClientRect()), close: inside(close.getBoundingClientRect()),
           hidden: popup.hidden, anchorTop: anchor.top, height: innerHeight,
           rect: JSON.stringify(popup.getBoundingClientRect()) };
}"""


# Checks shared by the main view and the popup. A root sum must become an HTML
# flow of complete terms: an unconverted flex row inside MathML collapses to
# zero width, and the part must not carry its enclosing product's fences.
LAYOUT_STATE = r"""node => {
  const math = [...node.querySelectorAll('math')];
  const flows = node.querySelectorAll(':scope > .math-flow');
  const terms = [...node.querySelectorAll(':scope > .math-flow > math')];
  return {
    flows: flows.length,
    flexRows: math.flatMap(m => [...m.querySelectorAll('mrow')])
      .filter(n => ['flex', 'inline-flex'].includes(n.style.display)).length,
    emptyTerms: terms.filter(t => t.getBoundingClientRect().width < 1).length,
    first: (terms[0] || math[0])?.textContent.trim().slice(0, 1),
    sums: node.querySelectorAll('mtable[data-symbolica-sum]').length,
    splitInfixes: [...node.querySelectorAll('mtable[data-symbolica-infix]')]
      .filter(t => t.children.length > 1).map(t => t.textContent),
    stretchyScalars: [...node.querySelectorAll('[data-test-scalar], mtable[data-symbolica-infix]')]
      .filter(n => n.textContent.length < 12)
      .filter(n => n.previousElementSibling?.getAttribute('stretchy') !== 'false').length,
    overflow: node.scrollWidth - node.clientWidth,
  };
}"""


class NestedPartsBrowserTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.viewer = None
        self.playwright = await async_playwright().start()
        engine = os.environ.get("SYMBOLICA_TEST_BROWSER", "chromium")
        options = {"headless": True}
        if executable := os.environ.get(f"{engine.upper()}_EXECUTABLE"):
            options["executable_path"] = executable
        self.browser = await getattr(self.playwright, engine).launch(**options)
        self.page = await self.browser.new_page(viewport={"width": 1000, "height": 900})
        self.errors = []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        font = os.environ.get("SYMBOLICA_TEST_FONT")
        await self.page.route("https://cdn.jsdelivr.net/**", lambda route:
                              route.fulfill(path=font, content_type="font/woff2")
                              if font else route.abort())
        await self.page.expose_function(
            "backend", lambda message: self.viewer.handle_message(message))
        await self.page.set_content('<div id="host" style="width:900px"></div>')
        await self.page.evaluate("""async source => {
          const url=URL.createObjectURL(new Blob([source],{type:'text/javascript'}));
          window.mount=(await import(url)).mount;URL.revokeObjectURL(url);
        }""", JAVASCRIPT)

    async def asyncTearDown(self):
        await self.page.evaluate("window.pager?.close()")
        await self.browser.close()
        await self.playwright.stop()
        if self.viewer is not None:
            self.viewer.close()
        self.assertFalse(self.errors, self.errors)

    async def settle(self):
        await self.page.evaluate("""async () => {
          await document.fonts.ready;
          await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));
        }""")

    async def mount(self, expression=None, page=None, width=900, viewer=None):
        if expression is not None:
            viewer = expression.formatted().mathml_viewer()
        if viewer is not None:
            self.viewer = viewer
            page = self.viewer.page()
        await self.page.locator('#host').evaluate('(el,w)=>el.style.width=w+"px"', width)
        await self.page.evaluate("""({initial, native}) => {
          window.pager?.close();window.responses=[];
          window.pager=mount({el:document.querySelector('#host'),page:initial,send:async m=>{
            if(m.action==='dispose' || !native) return null;
            const result=await backend(m);responses.push(result);return result;
          }});
        }""", {"initial": page, "native": viewer is not None})
        await self.settle()

    async def main_state(self):
        return await self.page.locator('.math-content').evaluate(LAYOUT_STATE)

    async def open_popup(self, index=0):
        await self.page.locator('.math-content button.omission').nth(index).click()
        await self.page.wait_for_function("""() => {
          const popup=document.querySelector('#host').shadowRoot.querySelector('.preview');
          return !popup.hidden && !popup.hasAttribute('aria-busy');
        }""")
        await self.settle()
        return await self.page.locator('.preview-math').evaluate(LAYOUT_STATE)

    async def pages(self):
        return await self.page.evaluate("responses.filter(r=>r[0]==='page').length")

    async def inspect(self):
        count = await self.pages()
        await self.page.locator('.preview-inspect').click()
        await self.page.wait_for_function(
            "n=>responses.filter(r=>r[0]==='page').length>n", arg=count)
        await self.settle()
        return await self.main_state()

    def assert_standalone_flow(self, state):
        self.assertEqual(state['flows'], 1, state)
        self.assertEqual(state['flexRows'], 0, state)
        self.assertEqual(state['emptyTerms'], 0, state)
        self.assertNotIn(state['first'], ('(', '+'), state)

    async def test_previewed_sum_factor_is_a_standalone_flow(self):
        await self.mount(SUM_FACTOR, width=420)
        main = await self.main_state()
        self.assertEqual(main['flexRows'], 0, main)
        popup = await self.open_popup()
        self.assert_standalone_flow(popup)
        self.assert_standalone_flow(await self.inspect())

    async def test_indivisible_overflow_keeps_other_rows_packed(self):
        await self.mount(page=indivisible_page(), width=800)
        state = await self.page.locator('.math-content').evaluate("""node => ({
          rows: node.querySelector('mtable[data-symbolica-product]').children.length,
          infixRows: [...node.querySelectorAll('mtable[data-symbolica-infix]')].map(t=>t.children.length),
          fence: node.querySelector('[data-test-scalar], mtable[data-symbolica-infix]')
            .previousElementSibling.getAttribute('stretchy'),
          wrap: parseFloat(node.style.getPropertyValue('--symbolica-wrap-width')),
        })""")
        # Sixteen short factors fit on one 800px row. Crushing the budget to
        # zero for the indivisible term used to put every factor on its own row.
        self.assertEqual(state['rows'], 1, state)
        self.assertTrue(all(rows == 1 for rows in state['infixRows']), state)
        self.assertEqual(state['fence'], 'false', state)
        self.assertGreater(state['wrap'], 700, state)

    async def test_binary_scalar_products_stay_on_one_line(self):
        for width in (900, 420, 300):
            with self.subTest(width=width):
                await self.mount(page=flat_scalar_products_page(), width=width)
                state = await self.main_state()
                self.assertEqual(state['splitInfixes'], [], state)
                self.assertEqual(state['stretchyScalars'], 0, state)
                # Products of scalar products remain complete operands.
                scalars = await self.page.locator('.math-content').evaluate(
                    """node => [...node.querySelectorAll('mi')].filter(n=>n.textContent==='k').length""")
                self.assertEqual(scalars, 16)

    async def test_wide_first_operand_splits_off_short_operands(self):
        # Splitting saves the short "+ x" although the first operand remains
        # the widest row; the split rows fit, the unsplit line does not.
        await self.mount(page=wide_first_operand_page(), width=310)
        state = await self.page.locator('.math-content').evaluate("""node => ({
          rows: [...node.querySelectorAll('mtable[data-symbolica-infix]')].map(t=>t.children.length),
          overflow: node.scrollWidth - node.clientWidth,
          available: node.clientWidth,
        })""")
        self.assertEqual(state['rows'], [2], state)
        self.assertLessEqual(state['overflow'], 1, state)

    async def test_popup_stays_in_view_under_ancestor_zoom(self):
        await self.page.set_viewport_size({"width": 900, "height": 700})
        await self.page.evaluate("""() => {
          const host=document.querySelector('#host'), outer=document.createElement('div');
          outer.style.zoom='1.5';host.replaceWith(outer);outer.append(host);
          host.before(Object.assign(document.createElement('div'),{style:'height:1200px'}));
          document.body.style.height='5000px';
        }""")
        await self.mount(SUM_FACTOR, width=560)
        await self.page.locator('.math-content button.omission').first.scroll_into_view_if_needed()
        await self.open_popup()
        host = self.page.locator('#host')
        state = await host.evaluate(POPUP_IN_VIEW)
        self.assertTrue(state['popup'] and state['close'], state)
        # Scroll the anchor out of view below the viewport: the pinned popup
        # and its Close button must remain reachable.
        await self.page.evaluate("window.scrollBy(0, -900)")
        await self.settle()
        state = await host.evaluate(POPUP_IN_VIEW)
        self.assertGreater(state['anchorTop'], state['height'], state)
        self.assertFalse(state['hidden'], state)
        self.assertTrue(state['popup'] and state['close'], state)
        await self.page.locator('.preview-close').click()
        self.assertTrue(await host.evaluate("h=>h.shadowRoot.querySelector('.preview').hidden"))

    async def test_pinned_popup_refits_when_the_viewport_shrinks(self):
        # The host keeps its width and the main view is narrow, so only the
        # viewport's resize refits the popup. It must select and wrap its
        # layout within the new, narrower bounds, not within the maximum width
        # of its previous position.
        await self.mount(viewer=MathMLViewer(NarrowRoot()), width=900)
        await self.open_popup()
        popup = self.page.locator('.preview')
        before = await popup.evaluate("p => p.getBoundingClientRect().width")
        # Record each wrap width that the refit lays the popup's content out
        # with, including a repeated one.
        await self.page.locator('.preview-math').evaluate("""math => {
          const style = math.style, setProperty = CSSStyleDeclaration.prototype.setProperty;
          window.wraps = [];
          window.restoreSetProperty = () => {
            CSSStyleDeclaration.prototype.setProperty = setProperty;
          };
          CSSStyleDeclaration.prototype.setProperty = function (name, value, priority) {
            if (this === style && name === '--symbolica-wrap-width') wraps.push(parseFloat(value));
            return setProperty.call(this, name, value, priority);
          };
        }""")
        await self.page.set_viewport_size({"width": 420, "height": 900})
        await self.settle()
        await self.settle()
        wraps = await self.page.evaluate("restoreSetProperty(), wraps")
        state = await self.page.locator('#host').evaluate(POPUP_IN_VIEW)
        self.assertTrue(state['popup'] and state['close'], state)
        after = await popup.evaluate("p => p.getBoundingClientRect().width")
        self.assertLess(after, before)
        self.assertTrue(wraps)
        self.assertLessEqual(max(wraps), after, wraps)
        content = await self.page.locator('.preview-math').evaluate(LAYOUT_STATE)
        self.assertLessEqual(content['overflow'], 1, content)
        # Closing the popup clears its bounds and position for the next one.
        await self.page.locator('.preview-close').click()
        styles = await popup.evaluate(
            "p => [p.style.maxWidth, p.style.maxHeight, p.style.left, p.style.top]")
        self.assertEqual(styles, ['', '', '', ''])

    async def test_popup_continuation_keeps_focus_in_the_popup(self):
        await self.mount(SUM_FACTOR, width=560)
        await self.open_popup()
        host = self.page.locator('#host')
        heading = await self.page.locator('.preview-heading').text_content()
        continuation = self.page.locator('.preview-math button.omission').last
        await continuation.focus()
        await self.page.keyboard.press('Enter')
        await self.page.wait_for_function("""heading => {
          const root=document.querySelector('#host').shadowRoot;
          const popup=root.querySelector('.preview');
          return !popup.hasAttribute('aria-busy')
            && root.querySelector('.preview-heading').textContent !== heading;
        }""", arg=heading)
        await self.settle()
        # The response replaced the focused marker: focus stays in the popup,
        # so Escape still reaches the viewer and closes it.
        self.assertTrue(await host.evaluate("""h => {
          const popup=h.shadowRoot.querySelector('.preview');
          return document.activeElement===h && popup.contains(h.shadowRoot.activeElement);
        }"""))
        await self.page.keyboard.press('Escape')
        self.assertTrue(await host.evaluate("h=>h.shadowRoot.querySelector('.preview').hidden"))

    async def test_d0114_popups_keep_nested_sums_wrappable(self):
        nested = 0
        for name, expression in (('first', D0114), ('last', D0114_LAST)):
            for width in (900, 420):
                with self.subTest(term=name, width=width):
                    if self.viewer is not None:
                        self.viewer.close()
                    await self.mount(expression, width=width)
                    main = await self.main_state()
                    self.assertEqual(main['flexRows'], 0, main)
                    self.assertEqual(main['splitInfixes'], [], main)
                    self.assertLessEqual(main['overflow'], 1, main)
                    markers = await self.page.locator('.math-content button.omission').count()
                    self.assertGreater(markers, 0, main)
                    for index in range(markers):
                        popup = await self.open_popup(index)
                        self.assertEqual(popup['flows'], 1, popup)
                        self.assertEqual(popup['flexRows'], 0, popup)
                        self.assertEqual(popup['emptyTerms'], 0, popup)
                        self.assertEqual(popup['splitInfixes'], [], popup)
                        self.assertLessEqual(popup['overflow'], 1, popup)
                        nested += popup['sums']
                        await self.page.keyboard.press('Escape')
        # A product term of the popup's root sum contains the long nested sum.
        # It must be a wrappable table rather than one very long line.
        self.assertGreater(nested, 0)

    async def test_d0114_show_more_and_inspect(self):
        await self.mount(D0114, width=900)

        def revealed():
            return self.page.locator('.math-content').evaluate(r"""node =>
              [...node.querySelectorAll('[data-symbolica-path]')]
                .filter(n => /^2\/0\/1\/\d+$/.test(n.dataset.symbolicaPath)).length""")
        before = await revealed()
        self.assertGreater(before, 0)
        for step in range(2):
            with self.subTest(step=step):
                await self.open_popup(0)
                self.assertIn('of 100', await self.page.locator('.preview-heading').text_content())
                count = await self.pages()
                await self.page.locator('.preview-expand').click()
                await self.page.wait_for_function(
                    "n=>responses.filter(r=>r[0]==='page').length>n", arg=count)
                await self.settle()
                after = await revealed()
                self.assertGreater(after, before)
                before = after
                state = await self.main_state()
                self.assertEqual(state['splitInfixes'], [], state)
                self.assertLessEqual(state['overflow'], 1, state)

        await self.open_popup(0)
        opened = await self.inspect()
        self.assert_standalone_flow(opened)
        self.assertEqual(opened['splitInfixes'], [], opened)


if __name__ == "__main__":
    unittest.main()
