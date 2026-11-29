"""A small, self-contained real-time preview of one in-memory material on a basic shape, for a material editor
(MDF2, MMTR) that has no mesh of its own open. See material_resolver.SHADEREDITOR_SHAPES."""

from __future__ import annotations

from contextlib import contextmanager
from functools import partial
from typing import Callable

from PySide6.QtCore import QT_TRANSLATE_NOOP, Qt, QTimer
from PySide6.QtWidgets import QComboBox, QVBoxLayout, QWidget

from ui.editor_widgets import editor_strip, styled_label

from .lit_preview import LitPreview
from .material_resolver import SHADEREDITOR_SHAPES, shadereditor_mesh_handler
from .material_session import MeshMaterialCollection, MeshMaterialSession
from .material_shader_preview import MaterialShaderControls
from .mesh_viewer import simple_mesh_viewport
from .textures_preview import TexturesPreview

_SHAPE_LABELS = {
    "sphere": QT_TRANSLATE_NOOP("MaterialMeshPreview", "Sphere"),
    "box": QT_TRANSLATE_NOOP("MaterialMeshPreview", "Box"),
    "cylinder": QT_TRANSLATE_NOOP("MaterialMeshPreview", "Cylinder"),
    "plane": QT_TRANSLATE_NOOP("MaterialMeshPreview", "Plane"),
}

# How often a visible panel checks whether its bound surface changed (an equality check on the dataclass, not a
# file read), to pick up edits without every material-editing code path needing to call into this panel directly.
_POLL_MS = 300


class MaterialMeshPreview(QWidget):
    """``handler`` is the material file's own handler (e.g. MdfHandler) - used only for its app/resource_context
    (which game, which project/PAK) to resolve the RE Engine's own preview meshes and the material's textures and
    master shader; its own file is never read as a mesh.

    ``surface_provider``, when given, is polled every ``_POLL_MS`` while the panel is visible (an equality check
    on the dataclass it returns, not a file read) - e.g. ``lambda: surface_profile(current_material(), version())``
    - so edits made anywhere in the host editor reach the preview with no further wiring. Call ``set_surface``
    directly instead (e.g. right after the user picks a different material, for instant feedback) when no
    provider is given, or to force an update between polls; either way, ``None`` clears the preview."""

    def __init__(self, handler, surface_provider: Callable[[], object | None] | None = None, parent=None):
        super().__init__(parent)
        self.setObjectName("materialMeshPreview")
        self._handler = handler
        self._surface_provider = surface_provider
        self._surface = None
        self._surface_error = ""
        self._preview_handler = None
        self.viewport = None
        self._materials = None
        self._material_session = None
        self.lit_preview = None
        self.textures_preview = None
        self.shader_preview = None
        self._available: dict[str, bool] = {}
        self._poll = QTimer(self)
        self._poll.setInterval(_POLL_MS)
        self._poll.timeout.connect(self.refresh)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        bar, row = editor_strip()
        row.addWidget(styled_label(self.tr("Preview mesh"), tone="muted"))
        self.shape_combo = QComboBox(self)
        for shape in SHADEREDITOR_SHAPES:
            self.shape_combo.addItem(self.tr(_SHAPE_LABELS[shape]), shape)
        self.shape_combo.currentIndexChanged.connect(self._on_shape_chosen)
        row.addWidget(self.shape_combo)
        row.addStretch(1)
        layout.addWidget(bar)
        self._body = QVBoxLayout()
        self._body.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(self._body, 1)
        self.status_label = styled_label("", tone="muted")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self._probe_availability()
        self._rebuild(self._first_available_shape())

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()
        self._poll.start()

    def hideEvent(self, event):
        self._poll.stop()
        super().hideEvent(event)

    def set_surface(self, surface) -> None:
        self._surface_error = ""
        self._surface = surface
        self._sync_surface()

    def cleanup(self) -> None:
        self._poll.stop()
        self._clear_body()

    def closeEvent(self, event):
        self.cleanup()
        super().closeEvent(event)

    def refresh(self) -> None:
        """Re-reads the bound material from ``surface_provider`` (if one was given; a no-op otherwise) and
        applies it. If the provider raises - e.g. a material mid-edit with a momentarily invalid parameter
        layout - keeps showing whatever was last bound successfully, with the reason in the status line, rather
        than blanking the preview on every transient invalid edit."""
        if self._surface_provider is None:
            return
        try:
            surface = self._surface_provider()
        except Exception as exc:
            self._surface_error = str(exc)
            if self.viewport is not None:
                self.status_label.setText(self._surface_error)
            return
        self._surface_error = ""
        self.set_surface(surface)

    def _sync_surface(self) -> None:
        if self._material_session is None:
            return
        session = self._material_session
        # resolved_mdf is None on a session that has never been reloaded - a just-built one (see _rebuild, which
        # adds it with start=False) still needs its first reload even when override_surface already matches.
        if self._surface != session.override_surface or session.resolved_mdf is None:
            session.override_surface = self._surface
            session.reload()
        if self.viewport is not None:
            # Only when _rebuild() didn't already set an explanatory status of its own (no mesh available, etc).
            self.status_label.setText(self._surface_error)

    def _on_material_reset(self) -> None:
        """``session.reset`` fires on every reload, including the session's very first one - which happens after
        MaterialShaderControls already activated LitPreview once (gathering with no binding yet, since the
        session had not been reloaded; see _rebuild), leaving it stuck refusing Game lighting/G-buffer with that
        stale failure. Mirrors MeshViewer's own ``_on_material_reset`` to recover from that the same way: re-gather
        now that bindings are real, then let the shader controls drop the now-stale refusal and retry the mode
        the user actually wants."""
        self.lit_preview.scene_changed()
        self.shader_preview.retry()
        self.textures_preview.scene_changed()

    def _probe_availability(self) -> None:
        for shape in SHADEREDITOR_SHAPES:
            try:
                self._available[shape] = shadereditor_mesh_handler(self._handler, shape) is not None
            except Exception:
                self._available[shape] = False
        model = self.shape_combo.model()
        for index, shape in enumerate(SHADEREDITOR_SHAPES):
            item = model.item(index)
            available = self._available[shape]
            item.setEnabled(available)
            if not available:
                item.setToolTip(self.tr("No {shape} preview mesh was found for this game.").format(
                    shape=self.shape_combo.itemText(index)))

    def _first_available_shape(self) -> str:
        return next((shape for shape in SHADEREDITOR_SHAPES if self._available.get(shape)), "")

    def _on_shape_chosen(self, _index: int) -> None:
        self._rebuild(self.shape_combo.currentData())

    def _clear_body(self) -> None:
        if self._materials is not None:
            self._materials.clear()
        for preview in (self.lit_preview, self.textures_preview):
            if preview is not None:
                preview.set_active(False)
        if self.viewport is not None:
            self.viewport.cleanup()
            self.viewport.setParent(None)
            self.viewport.deleteLater()
        self.viewport = self._materials = self._material_session = None
        self.lit_preview = self.textures_preview = self.shader_preview = None
        while self._body.count():
            item = self._body.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    def _rebuild(self, shape: str) -> None:
        self._clear_body()
        with self._blocked_combo():
            index = self.shape_combo.findData(shape)
            if index >= 0:
                self.shape_combo.setCurrentIndex(index)
        if not shape:
            self.status_label.setText(self.tr(
                "No RE Engine preview mesh was found for this game. The material can still be edited; "
                "it just has nothing to preview it on here."))
            return
        try:
            self._preview_handler = shadereditor_mesh_handler(self._handler, shape)
        except Exception as exc:
            self._preview_handler = None
            self.status_label.setText(self.tr("This shape could not be opened: {error}").format(error=exc))
            return
        if self._preview_handler is None:
            self.status_label.setText(self.tr("This shape could not be opened."))
            return
        try:
            self.viewport = simple_mesh_viewport(self._preview_handler.mesh)
            self.viewport.set_geometry("main", 0)
        except Exception as exc:
            self.viewport = None
            self.status_label.setText(self.tr("Failed to build the preview: {error}").format(error=exc))
            return
        self.status_label.setText("")
        self._body.addWidget(self.viewport, 1)
        self._materials = MeshMaterialCollection(self.viewport, parent=self)
        self._material_session = MeshMaterialSession(
            self._preview_handler, override_surface=self._surface, parse_in_subprocess=False, parent=self._materials,
        )
        self._material_session.reset.connect(self._on_material_reset)
        self._materials.add("preview", self._material_session, start=False)
        self.lit_preview = LitPreview(self._preview_handler, self._material_session,
                                      lambda: self.viewport.inspection, self)
        self.lit_preview.set_limit(self.viewport.fps_limit)
        self.viewport.fps_limit_changed.connect(self.lit_preview.set_limit)
        self.textures_preview = TexturesPreview(self._preview_handler, self._material_session,
                                                lambda: self.viewport.inspection,
                                                lambda: self.viewport._preview_scene, self)
        for shading, preview in (("lit", self.lit_preview), ("textures", self.textures_preview)):
            self.viewport.geometry_changed.connect(preview.geometry_changed)
            self.viewport.device_view_changed.connect(preview.view_changed, Qt.QueuedConnection)
            self.viewport.device_window_changed.connect(preview.set_window)
            self.viewport.device_image_wanted.connect(preview.read_image)
            preview.image_read.connect(self.viewport.show_device_image)
            self.viewport.shown_shading_changed.connect(
                lambda shown, preview=preview, shading=shading: preview.set_shown(shown in (None, shading)))
            preview.active_changed.connect(partial(self.viewport.set_device_shading, shading))
            preview.frame_changed.connect(partial(self.viewport.show_device_frame, shading))
        self.shader_preview = MaterialShaderControls(self.lit_preview, self.textures_preview, self,
                                                      game_lighting=True, chosen="game")
        self.shader_preview.shading_shown.connect(self.viewport.set_shading_controls)
        self.viewport.set_shading_controls(self.shader_preview.shading())
        self._body.addWidget(self.shader_preview)
        self._sync_surface()

    @contextmanager
    def _blocked_combo(self):
        self.shape_combo.blockSignals(True)
        try:
            yield
        finally:
            self.shape_combo.blockSignals(False)


__all__ = ["MaterialMeshPreview"]
