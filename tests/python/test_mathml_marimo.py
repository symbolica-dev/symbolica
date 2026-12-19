"""Marimo paging without installing a notebook stack in the test environment."""

import sys
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

from symbolica import E, MathMLViewer


class NoContext(Exception):
    pass


def send(widget, **content):
    receive = widget.comm.on_msg.call_args.args[0]
    receive({"content": {"data": {"method": "custom", "content": content}}})


class MarimoPagingTests(unittest.TestCase):
    def setUp(self):
        self.items = []
        self.context = Mock(return_value=SimpleNamespace(
            cell_lifecycle_registry=SimpleNamespace(add=self.items.append)))
        self.comm = Mock()
        self.wrap = Mock(side_effect=lambda widget: widget)
        self.marimo = SimpleNamespace(ui=SimpleNamespace(anywidget=self.wrap), Html=Mock())
        modules = {
            "marimo": self.marimo,
            "marimo._runtime.context": SimpleNamespace(
                get_context=self.context, ContextNotInitializedError=NoContext),
            "marimo._plugins.ui._impl.comm": SimpleNamespace(MarimoComm=self.comm),
            "marimo._plugins.ui._impl.anywidget.init": SimpleNamespace(
                WIDGET_COMM_MANAGER=object()),
            "anywidget": None, "ipywidgets": None, "IPython": None, "traitlets": None,
        }
        patcher = patch.dict(sys.modules, modules)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.output = E("(1+x)^100").expand().formatted(page_size=10)
        self.viewer = self.output.mathml_viewer()
        self.addCleanup(self.viewer.close)

    def test_native_open_navigation_and_preview(self):
        widget = self.output._display_()
        self.wrap.assert_called_once_with(widget)
        opening = self.comm.call_args.kwargs
        self.assertEqual(opening["comm_id"], widget._model_id)
        self.assertEqual(opening["data"], {
            "method": "open", "buffer_paths": [],
            "state": {"page": self.viewer.page(), "preview": {},
                      "_esm": MathMLViewer.javascript(), "_model_module": "anywidget"},
        })
        send(widget, action="attach", view="one")
        send(widget, action="attach", view="two")
        send(widget, action="next")
        page = widget.get_state()["page"]
        self.assertEqual(page["start"], 10)
        widget.comm.send.assert_called_with(
            data={"method": "update", "state": {"page": page}, "buffer_paths": []},
            buffers=[])
        send(widget, action="preview", value=[], popup=True, request=7)
        preview = widget.get_state()["preview"]
        self.assertEqual((preview["start"], preview["request"]), (20, 7))
        widget.comm.send.assert_called_with(
            data={"method": "update", "state": {"preview": preview}, "buffer_paths": []},
            buffers=[])

        widget.set_state({"page": {}})
        receive = widget.comm.on_msg.call_args.args[0]
        receive({"content": {"data": {"method": "update", "state": {"page": {}}}}})
        self.assertEqual(widget.get_state()["page"], page)
        send(widget, action="dispose", view="one")
        widget.comm.close.assert_not_called()
        send(widget, action="dispose", view="two")
        widget.comm.close.assert_called_once()
        self.items[0].dispose(context=None, deletion=True)
        widget.comm.close.assert_called_once()

    def test_cell_cleanup_releases_source_without_frontend_disposal(self):
        class Source:
            def page(self, *args):
                return dict(html="<math/>", start=0, end=1, total=2)

        source = Source()
        ref = weakref.ref(source)
        widget = MathMLViewer(source)._display_()
        del source
        self.assertIsNotNone(ref())
        self.assertTrue(self.items[0].dispose(context=None, deletion=False))
        widget.comm.close.assert_called_once()
        self.assertIsNone(ref())

    def test_two_cells_can_display_the_same_viewer(self):
        first = self.viewer._display_()
        self.comm.return_value = Mock()
        second = self.viewer._display_()
        self.assertNotEqual(first._model_id, second._model_id)

        send(first, action="attach", view="first")
        send(second, action="attach", view="second")
        send(first, action="dispose", view="first")
        first.comm.close.assert_called_once()
        second.comm.close.assert_not_called()
        send(second, action="next")
        self.assertEqual(second.get_state()["page"]["start"], 10)
        self.viewer.close()
        second.comm.close.assert_called_once()

    def test_failed_display_closes_the_comm(self):
        self.wrap.side_effect = RuntimeError("failed to render")
        with self.assertRaisesRegex(RuntimeError, "failed to render"):
            self.viewer._display_()
        self.comm.return_value.close.assert_called_once()

    def test_wrapper_missing_an_optional_dependency(self):
        self.wrap.side_effect = ImportError("ipywidgets")
        self.assertIs(self.viewer._display_(), self.marimo.Html.return_value)
        self.comm.return_value.close.assert_called_once()

    def test_legacy_marimo_can_use_a_jupyter_widget(self):
        with patch.dict(sys.modules, {"marimo._plugins.ui._impl.comm": None}):
            with patch.object(MathMLViewer, "_get_widget", return_value=object()) as get:
                self.assertIs(self.viewer._display_(), get.return_value)
                self.wrap.assert_called_once_with(get.return_value)
        self.comm.assert_not_called()

    def test_static_fallback_without_context_or_widget_support(self):
        self.context.side_effect = NoContext
        self.assertIs(self.viewer._display_(), self.marimo.Html.return_value)
        self.marimo.Html.assert_called_once_with(self.viewer._repr_html_())
        del self.marimo.ui
        self.assertIs(self.viewer._display_(), self.marimo.Html.return_value)
        self.comm.assert_not_called()
        self.wrap.assert_not_called()
