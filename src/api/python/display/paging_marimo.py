"""Marimo transport for the shared MathML pager, loaded only by _display_."""


def _display_marimo(viewer, widgets):
    import marimo

    wrap = getattr(getattr(marimo, "ui", None), "anywidget", None)
    if wrap is None:
        return marimo.Html(viewer._repr_html_())

    backend = _marimo_backend()
    if backend is None:
        # Older Marimo versions can still host a regular Jupyter widget.
        try:
            return wrap(viewer._get_widget())
        except ImportError:
            return marimo.Html(viewer._repr_html_())

    registry, comm_type, manager = backend
    pager = _MarimoPager(viewer, widgets, comm_type, manager)
    try:
        pager.comm.on_msg(pager._on_message)
        widgets.add(pager)
        registry.add(pager)
        return wrap(pager)
    except ImportError:
        # Some versions expose the UI wrapper but import ipywidgets when called.
        pager.close()
        return marimo.Html(viewer._repr_html_())
    except BaseException:
        pager.close()
        raise


def _marimo_backend():
    # Keep the private Marimo imports optional and local to live displays.
    try:
        from marimo._plugins.ui._impl.anywidget.init import WIDGET_COMM_MANAGER
        from marimo._plugins.ui._impl.comm import MarimoComm
        from marimo._runtime.context import ContextNotInitializedError, get_context
    except ImportError:
        return None

    try:
        context = get_context()
    except ContextNotInitializedError:
        return None
    registry = getattr(context, "cell_lifecycle_registry", None)
    if registry is None or getattr(context, "cell_id", ...) is None:
        return None
    return registry, MarimoComm, WIDGET_COMM_MANAGER


class _MarimoPager:
    """One cell-owned model. The same viewer can be displayed in several cells."""

    def __init__(self, viewer, widgets, comm_type, manager):
        from uuid import uuid4

        self._viewer = viewer
        self._widgets = widgets
        self._views = set()
        self._model_id = uuid4().hex
        self._esm = viewer.javascript()
        self._state = {"page": viewer.page(), "preview": {}}
        self.comm = comm_type(
            comm_id=self._model_id,
            comm_manager=manager,
            target_name="jupyter.widgets",
            data={
                "method": "open",
                "state": {**self._state, "_esm": self._esm, "_model_module": "anywidget"},
                "buffer_paths": [],
            },
            buffers=[],
        )

    def get_state(self):
        return self._state.copy()

    def set_state(self, state):
        # Only the viewer can produce page HTML. Navigation uses custom messages.
        pass

    def _on_message(self, msg):
        data = msg.get("content", {}).get("data", {})
        if self._viewer is None or data.get("method") != "custom":
            return
        content = data.get("content")
        if not isinstance(content, dict):
            return
        response = self._viewer.handle_message(content)
        # The viewer counts views across all connections. Track this model's
        # views too so removing one cell doesn't leave stale attachments.
        action = content.get("action")
        if action == "attach":
            self._views.add(content.get("view", ""))
        elif action == "dispose":
            self._views.discard(content.get("view", ""))
            if not self._views:
                self.close()
                return
        if response is None:
            return
        field, value = response
        if not field:
            self.close()
        elif field in ("page", "preview"):
            self._state[field] = value
            self.comm.send(
                data={"method": "update", "state": {field: value}, "buffer_paths": []},
                buffers=[],
            )

    # Marimo's cell lifecycle hooks also run when no frontend disposal arrives.
    def create(self, context):
        pass

    def dispose(self, context, deletion):
        self.close()
        return True

    def close(self):
        viewer, self._viewer = self._viewer, None
        if viewer is None:
            return
        self._widgets.discard(self)
        self._widgets = None
        for view in self._views:
            viewer.handle_message({"action": "dispose", "view": view})
        self._views.clear()
        self._state.clear()
        self._esm = None
        self.comm.close()
