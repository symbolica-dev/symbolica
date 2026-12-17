"""Refit only nearby outputs, retaining dirty width/font changes until visible.

Run with Playwright; SYMBOLICA_TEST_ENGINES and *_EXECUTABLE select browsers.
"""

import os
import unittest
from pathlib import Path

from browser_mathml_wrapping import product_page, sum_page
from playwright.async_api import async_playwright

SOURCE = (
    Path(__file__).resolve().parents[1] / "src/api/python/display/paging.js"
).read_text()
ANCHOR = "  function update(preservePreview = false) {"
assert SOURCE.count(ANCHOR) == 1
SOURCE = SOURCE.replace(
    ANCHOR,
    ANCHOR + "\n    el.refits = (el.refits || 0) + (preservePreview === true ? 1 : 0);",
)
# Expose DOM measurements, not the visibility or scheduling implementation.
ANCHOR = "  let lastWidth = -1, frame;"
assert SOURCE.count(ANCHOR) == 1
SOURCE = SOURCE.replace(
    ANCHOR,
    """
  el.geometry = () => [...content.querySelectorAll('[data-test-factor]')].map(factor => {
    const rect = factor.getBoundingClientRect(), origin = math.getBoundingClientRect();
    return [rect.x - origin.x, rect.y - origin.y, rect.width, rect.height];
  });
"""
    + ANCHOR,
)
SETTLE = """async () => {
  for (let i = 0; i < 8; ++i) await new Promise(requestAnimationFrame);
}"""


class VisibilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_intrinsic_width_in_notebook_rows(self):
        fixture = dict(html="<math><mi>x</mi></math>", start=0, end=1, total=1,
                       unit="items", markers=[], previous=False, next=None,
                       back=False, can_collapse=False)
        async with async_playwright() as playwright:
            for engine in os.environ.get(
                "SYMBOLICA_TEST_ENGINES", "chromium,firefox,webkit"
            ).split(","):
                with self.subTest(engine=engine):
                    browser = await getattr(playwright, engine).launch(
                        executable_path=os.environ.get(f"{engine.upper()}_EXECUTABLE")
                    )
                    try:
                        page = await browser.new_page()
                        await page.route("https://cdn.jsdelivr.net/**", lambda route: route.abort())
                        await page.set_content("""
                          <div style="display:inline-block"><div id="item"></div></div>
                          <div style="display:flex;width:400px">
                            <div id="card" style="width:300px;overflow-x:auto"></div>
                            <div id="sibling"></div>
                          </div>
                          <div style="display:flex;width:0"><div id="zero"></div></div>
                        """)
                        await page.evaluate("""async ({source, fixture}) => {
                          const url = URL.createObjectURL(new Blob([source], {type:'text/javascript'}));
                          const {mount} = await import(url);
                          URL.revokeObjectURL(url);
                          window.viewers = [...document.querySelectorAll('#item, #sibling, #zero')]
                            .map(el => mount({el, page:fixture, send:()=>null}));
                        }""", {"source": SOURCE, "fixture": fixture})
                        await page.evaluate(SETTLE)
                        for selector in ("#item", "#sibling"):
                            with self.subTest(host=selector):
                                host = page.locator(selector)
                                self.assertEqual(await host.locator(".math-content").text_content(), "x")
                                self.assertTrue(await host.locator(".math").evaluate(
                                    "el => el.clientWidth > 0 && el.scrollWidth <= el.clientWidth + 1"
                                ))
                        card = page.locator("#card")
                        self.assertEqual(await card.evaluate("el => el.clientWidth"), 300)
                        visible = page.locator(".toolbar:not([hidden]), .status:not([hidden])")
                        self.assertEqual(await visible.count(), 0)

                        # A new page can need more space than the previous symbol.
                        await page.evaluate("""fixture => viewers[0].update(['page', {...fixture,
                          html:'<math><mi>longer</mi><mspace width="120px"/></math>',
                          layouts:[{layout:1, html:'<math><mi>short</mi></math>'}]
                        }])""", fixture)
                        await page.evaluate(SETTLE)
                        content = page.locator("#item .math-content")
                        self.assertEqual(await content.text_content(), "longer")

                        # An indivisible term wider than the row should scroll
                        # within the row, even if the fitter exhausted its budget.
                        await page.evaluate("""fixture => {
                          viewers[2].update(['page', fixture]);
                          document.querySelector('#zero').parentElement.style.width = '120px';
                        }""", sum_page())
                        await page.evaluate(SETTLE)
                        math = page.locator("#zero .math")
                        self.assertEqual(await math.evaluate("el => el.clientWidth"), 120)
                        self.assertGreater(await math.evaluate("el => el.scrollWidth"), 120)
                        await page.evaluate("Promise.all(viewers.map(viewer => viewer.close()))")
                    finally:
                        await browser.close()

    async def test_mount_and_update_inside_hidden_panel(self):
        fixture = product_page()
        fixture["html"] = '<math><mtext>initial</mtext><mspace width="500px"/></math>'
        fixture["layouts"] = [dict(layout=1, html="<math><mi>compact</mi></math>")]
        async with async_playwright() as playwright:
            for engine in os.environ.get(
                "SYMBOLICA_TEST_ENGINES", "chromium,firefox,webkit"
            ).split(","):
                with self.subTest(engine=engine):
                    browser = await getattr(playwright, engine).launch(
                        executable_path=os.environ.get(f"{engine.upper()}_EXECUTABLE")
                    )
                    try:
                        page = await browser.new_page()
                        await page.route("https://cdn.jsdelivr.net/**", lambda route: route.abort())
                        await page.set_content('<section hidden style="width:200px"><div id="host"></div></section>')
                        await page.evaluate("""async ({source, fixture}) => {
                          const url = URL.createObjectURL(new Blob([source], {type:'text/javascript'}));
                          const {mount} = await import(url);
                          URL.revokeObjectURL(url);
                          window.viewer = mount({el:host, page:fixture, send:()=>null});
                        }""", {"source": SOURCE, "fixture": fixture})
                        await page.evaluate(SETTLE)
                        panel = page.locator("section")
                        math = page.locator(".math-content")
                        await panel.evaluate("el => el.hidden = false")
                        await page.evaluate(SETTLE)
                        self.assertEqual(await math.text_content(), "compact")

                        # An update can arrive between hiding and reopening the panel,
                        # even before ResizeObserver has delivered the hidden size.
                        await panel.evaluate("""(el, fixture) => {
                          el.hidden = true;
                          viewer.update(['page', {...fixture, layouts:[{
                            layout:1, html:'<math><mi>updated</mi></math>'
                          }]}]);
                          el.hidden = false;
                        }""", fixture)
                        await page.evaluate(SETTLE)
                        self.assertEqual(await math.text_content(), "updated")
                        await panel.evaluate("el => el.style.width = '800px'")
                        await page.evaluate(SETTLE)
                        self.assertEqual(await math.text_content(), "initial")
                        await page.evaluate("() => viewer.close()")
                    finally:
                        await browser.close()

    async def test_deferred_refits_and_catchup(self):
        async with async_playwright() as playwright:
            for engine in os.environ.get(
                "SYMBOLICA_TEST_ENGINES", "chromium,firefox,webkit"
            ).split(","):
                browser = await getattr(playwright, engine).launch(
                    executable_path=os.environ.get(f"{engine.upper()}_EXECUTABLE")
                )
                try:
                    # Include ancestor clipping and an iframe-owned document.
                    for container in ("document", "scroller", "iframe", "fallback"):
                        with self.subTest(engine=engine, container=container):
                            page = await browser.new_page(
                                viewport={"width": 1100, "height": 600}
                            )
                            errors = []
                            page.on(
                                "pageerror",
                                lambda error, errors=errors: errors.append(str(error)),
                            )
                            await page.route(
                                "https://cdn.jsdelivr.net/**",
                                lambda route: route.abort(),
                            )
                            inner = '<style>body{margin:0}#host{width:900px}</style><div id="space" style="height:2000px"></div><div id="host"></div><div style="height:2000px"></div>'
                            if container == "iframe":
                                await page.set_content(
                                    '<iframe style="width:1000px;height:500px"></iframe>'
                                )
                                frame = page.frames[1]
                                await frame.set_content(inner)
                            else:
                                await page.set_content(
                                    inner
                                    if container != "scroller"
                                    else '<div id="scroller" style="height:500px;overflow:auto">'
                                    + inner
                                    + "</div>"
                                )
                                frame = page
                            await frame.evaluate(
                                """async ({source, fixture, fallback}) => {
                              if (fallback) window.IntersectionObserver = undefined;
                              const url = URL.createObjectURL(new Blob([source], {type:'text/javascript'}));
                              window.mount = (await import(url)).mount; URL.revokeObjectURL(url);
                              window.viewer = mount({el:host, page:fixture, send:()=>null});
                            }""",
                                {
                                    "source": SOURCE,
                                    "fixture": product_page(),
                                    "fallback": container == "fallback",
                                },
                            )
                            await frame.evaluate(SETTLE)
                            before = await frame.evaluate(
                                "({calls:host.refits, geometry:host.geometry(), height:host.offsetHeight})"
                            )
                            await frame.evaluate("""() => {
                              host.refits = 0; host.style.width = '400px';
                              document.fonts.dispatchEvent(new FontFaceSetLoadEvent('loadingdone', {
                                fontfaces:[new FontFace('STIX Two Math', 'local(serif)')]}));
                            }""")
                            await frame.evaluate(SETTLE)
                            after = await frame.evaluate(
                                "({calls:host.refits, geometry:host.geometry(), height:host.offsetHeight})"
                            )
                            if container == "fallback":
                                self.assertGreater(after["calls"], 0)
                            else:
                                self.assertEqual(after["calls"], 0)
                                # Cached rows and output height remain intact offscreen.
                                self.assertEqual(before["geometry"], after["geometry"])
                                self.assertEqual(before["height"], after["height"])
                            # Coalesce another width and a later font notification.
                            await frame.evaluate("""() => {
                              host.style.width = '300px';
                              document.fonts.dispatchEvent(new FontFaceSetLoadEvent('loadingdone', {
                                fontfaces:[new FontFace('STIX Two Math', 'local(serif)')]}));
                            }""")
                            await frame.evaluate(SETTLE)
                            await frame.evaluate("""() => {
                              const scroller = document.querySelector('#scroller');
                              if (scroller) scroller.scrollTop = 1800;
                              else window.scrollTo(0, 1800);
                            }""")
                            await frame.evaluate(SETTLE)
                            caught_up = await frame.evaluate("host.geometry()")
                            self.assertNotEqual(caught_up, before["geometry"])
                            if container != "fallback":
                                self.assertEqual(await frame.evaluate("host.refits"), 1)
                            # Compare with a newly mounted visible viewer at the latest width.
                            await frame.evaluate(
                                """fixture => {
                              const el = document.createElement('div');el.id='fresh';el.style.width='300px';
                              host.after(el);window.other=mount({el,page:fixture,send:()=>null});
                            }""",
                                product_page(),
                            )
                            await frame.evaluate(SETTLE)
                            self.assertEqual(
                                caught_up, await frame.evaluate("fresh.geometry()")
                            )
                            await frame.evaluate("""async () => {
                              await other.close();fresh.remove();host.refits=0;
                              if (document.querySelector('#scroller')) scroller.scrollTop=0;
                              else window.scrollTo(0,0);
                            }""")
                            await frame.evaluate(SETTLE)
                            # Scrolling out and back without a change needs no new fit.
                            await frame.evaluate("host.scrollIntoView()")
                            await frame.evaluate(SETTLE)
                            self.assertEqual(await frame.evaluate("host.refits"), 0)
                            await frame.evaluate("""() => {
                              if (document.querySelector('#scroller')) scroller.scrollTop=0;
                              else window.scrollTo(0,0);
                            }""")
                            await frame.evaluate(SETTLE)
                            # A late font alone must also be remembered offscreen.
                            await frame.evaluate("""() => {
                              document.fonts.dispatchEvent(new FontFaceSetLoadEvent('loadingdone', {
                                fontfaces:[new FontFace('STIX Two Math','local(serif)')]}));
                            }""")
                            await frame.evaluate(SETTLE)
                            if container != "fallback":
                                self.assertEqual(await frame.evaluate("host.refits"), 0)
                            await frame.evaluate("host.scrollIntoView()")
                            await frame.evaluate(SETTLE)
                            self.assertEqual(await frame.evaluate("host.refits"), 1)
                            # Incoming explicit pages still render while out of view.
                            await frame.evaluate("""() => {
                              if (document.querySelector('#scroller')) scroller.scrollTop=0;
                              else window.scrollTo(0,0);
                            }""")
                            await frame.evaluate(SETTLE)
                            updated = product_page()
                            updated["html"] = updated["html"].replace(
                                "<mi>x0</mi>", "<mi>changed</mi>"
                            )
                            await frame.evaluate(
                                'fixture=>viewer.update(["page", fixture])', updated
                            )
                            self.assertIn(
                                "changed",
                                await frame.evaluate("host.shadowRoot.textContent"),
                            )
                            await frame.evaluate("""async () => {
                              await viewer.close();host.refits=0;host.style.width='450px';
                              document.fonts.dispatchEvent(new FontFaceSetLoadEvent('loadingdone', {
                                fontfaces:[new FontFace('STIX Two Math','local(serif)')]}));
                              host.scrollIntoView();
                            }""")
                            await frame.evaluate(SETTLE)
                            self.assertEqual(await frame.evaluate("host.refits"), 0)
                            self.assertFalse(errors, errors)
                            await page.close()
                finally:
                    await browser.close()


if __name__ == "__main__":
    unittest.main()
