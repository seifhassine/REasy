"""A small, self-contained real-time preview of one in-memory material on a basic shape, for a material editor
(MDF2, MMTR) that has no mesh of its own open. See material_resolver.SHADEREDITOR_SHAPES.

Shaped after a familiar material-editor preview: a compact render area with a row of shape-switch icon buttons
docked at its bottom-right corner (the last of which previews with whatever mesh is currently selected in the
project browser instead of one of the RE Engine's own basic shapes), and - laid out by the host editor, not by
this widget - a persistent ``shading_container`` holding the shading-mode/light-intensity controls, meant to sit
beside the host's own material list rather than float over the render area.

A "Whole MDF2" toggle (off by default) switches from previewing just the material being edited - bound to every
material slot on the preview mesh - to previewing the host's whole in-memory MDF2, matching the preview mesh's own
material slot names against it, so a mesh with several slots (typically a "custom" one picked in the project
browser) shows every one of its materials together rather than a single material repeated everywhere. Only
meaningful on a custom mesh (a basic shape's one slot gains nothing from it, and rarely matches by name) - the
toggle is disabled outside that selection, and turns itself off on every mesh switch so it is never silently
carried over onto a mismatched one."""

from __future__ import annotations

from contextlib import contextmanager, suppress
from functools import partial
from typing import Callable

from PySide6.QtCore import QT_TRANSLATE_NOOP, Qt, QTimer
from PySide6.QtWidgets import QButtonGroup, QFrame, QGroupBox, QHBoxLayout, QMessageBox, QToolButton, QVBoxLayout, QWidget

from ui.asset_families import resource_extension
from ui.editor_widgets import styled_label, tool_button, toolbar_separator
from ui.scene.viewport_overlay import overlay_panel_stylesheet

from .lit_preview import LitPreview
from .material_resolver import SHADEREDITOR_SHAPES, custom_mesh_handler, shadereditor_mesh_handler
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
_SHAPE_ICONS = {"sphere": "sphere", "box": "cube", "cylinder": "cylinder", "plane": "plane"}
_CUSTOM = "custom"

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
    provider is given, or to force an update between polls; either way, ``None`` clears the preview.

    ``mdf_surfaces_provider``, when given, is polled the same way while the "Whole MDF2" toggle is on - e.g.
    ``lambda: {m.header.mat_name: surface_profile(m, version()) for m in mdf.materials}`` - one surface per
    material in the host's MDF2, keyed by name. Omit it (or leave it ``None``) where the host has no such
    concept (e.g. a single-material editor); the toggle is then disabled."""

    def __init__(
        self, handler, surface_provider: Callable[[], object | None] | None = None, *,
        mdf_surfaces_provider: Callable[[], dict[str, object]] | None = None, parent=None,
    ):
        super().__init__(parent)
        self.setObjectName("materialMeshPreview")
        self._handler = handler
        self._surface_provider = surface_provider
        self._mdf_surfaces_provider = mdf_surfaces_provider
        self._whole_mdf2 = False
        self._surfaces: dict[str, object] = {}
        self._surface = None
        self._surface_error = ""
        self._preview_handler = None
        self._selection: tuple[str, str] = ("", "")  # ("shape", name) or ("custom", resource_path)
        self._custom_path = ""
        self.viewport = None
        self._materials = None
        self._material_session = None
        self.lit_preview = None
        self.textures_preview = None
        self.shader_preview = None
        self._available: dict[str, bool] = {}
        self._shape_buttons: dict[str, QToolButton] = {}
        self._shape_group: QButtonGroup | None = None
        self._whole_mdf2_button: QToolButton | None = None
        self._poll = QTimer(self)
        self._poll.setInterval(_POLL_MS)
        self._poll.timeout.connect(self.refresh)

        # Owned by this widget but laid out by the host editor whereever its own material list lives (not inside
        # this widget's own layout, and not floating over the render area) - its content (shader_preview) is
        # swapped out on every _rebuild (each shape switch makes a new LitPreview/TexturesPreview pair), but the
        # container itself, and the host's reference to it, stay stable for the panel's whole lifetime.
        self.shading_container = QGroupBox(self.tr("Shading"))
        self._shading_layout = QVBoxLayout(self.shading_container)
        self._shading_layout.setContentsMargins(8, 4, 8, 6)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self._body = QVBoxLayout()
        self._body.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(self._body, 1)
        self.status_label = styled_label("", tone="muted")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self._probe_availability()
        self._rebuild(("shape", self._first_available_shape()))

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
        """Re-reads whichever provider is active right now - ``mdf_surfaces_provider`` while the "Whole MDF2"
        toggle is on, ``surface_provider`` otherwise - and applies it. If the provider raises - e.g. a material
        mid-edit with a momentarily invalid parameter layout - keeps showing whatever was last bound
        successfully, with the reason in the status line, rather than blanking the preview on every transient
        invalid edit."""
        provider = self._mdf_surfaces_provider if self._whole_mdf2 else self._surface_provider
        if provider is None:
            return
        try:
            value = provider()
        except Exception as exc:
            self._surface_error = str(exc)
            if self.viewport is not None:
                self.status_label.setText(self._surface_error)
            return
        self._surface_error = ""
        if self._whole_mdf2:
            self._surfaces = value or {}
            self._sync_surface()
        else:
            self.set_surface(value)

    def _sync_surface(self) -> None:
        if self._material_session is None:
            return
        session = self._material_session
        # resolved_mdf is None on a session that has never been reloaded - a just-built one (see _rebuild, which
        # adds it with start=False) still needs its first reload even when the desired state already matches.
        if self._whole_mdf2:
            if (session.override_surfaces != self._surfaces or session.override_surface is not None
                    or session.resolved_mdf is None):
                session.override_surface = None
                session.override_surfaces = self._surfaces
                session.reload()
        else:
            if (self._surface != session.override_surface or session.override_surfaces is not None
                    or session.resolved_mdf is None):
                session.override_surfaces = None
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

    # -- shape availability and selection ---------------------------------------------------------------------

    def _probe_availability(self) -> None:
        for shape in SHADEREDITOR_SHAPES:
            try:
                self._available[shape] = shadereditor_mesh_handler(self._handler, shape) is not None
            except Exception:
                self._available[shape] = False

    def _first_available_shape(self) -> str:
        return next((shape for shape in SHADEREDITOR_SHAPES if self._available.get(shape)), "")

    def _use_custom_mesh(self) -> None:
        dock = getattr(getattr(self._handler, "app", None), "proj_dock", None)
        get_path = getattr(dock, "current_resource_path", None)
        path = get_path() if callable(get_path) else ""
        if not path:
            QMessageBox.information(self, self.tr("Preview Mesh"), self.tr(
                "Select a mesh asset in the project browser first."))
            self._sync_shape_buttons()
            return
        if resource_extension(path) != "mesh":
            QMessageBox.warning(self, self.tr("Preview Mesh"), self.tr(
                "{path} is not a mesh asset.").format(path=path))
            self._sync_shape_buttons()
            return
        self._custom_path = path
        self._rebuild((_CUSTOM, path))

    def _sync_shape_buttons(self) -> None:
        kind, name = self._selection
        if self._shape_group is not None:
            self._shape_group.blockSignals(True)
        for key, button in self._shape_buttons.items():
            button.setChecked(key == name if kind == "shape" else key == _CUSTOM and kind == _CUSTOM)
        if self._shape_group is not None:
            self._shape_group.blockSignals(False)

    # -- "Whole MDF2" toggle -----------------------------------------------------------------------------------

    def _toggle_whole_mdf2(self, checked: bool) -> None:
        if checked and not self._confirm_whole_mdf2():
            if self._whole_mdf2_button is not None:
                self._whole_mdf2_button.blockSignals(True)
                self._whole_mdf2_button.setChecked(False)
                self._whole_mdf2_button.blockSignals(False)
            return
        self._whole_mdf2 = checked
        if checked and self._mdf_surfaces_provider is not None:
            try:
                self._surfaces = self._mdf_surfaces_provider() or {}
                self._surface_error = ""
            except Exception as exc:
                self._surface_error = str(exc)
        self._sync_surface()

    def _confirm_whole_mdf2(self) -> bool:
        """Asked right as the user turns the toggle on - never again on a later shape switch while it stays on,
        the way ``_use_custom_mesh`` only warns about a mismatch at the moment of choosing a mesh."""
        if self._mdf_surfaces_provider is None:
            return False
        try:
            surfaces = self._mdf_surfaces_provider() or {}
        except Exception:
            surfaces = {}
        mesh_names = list(getattr(getattr(self._preview_handler, "mesh", None), "material_names", []) or [])
        missing = [name for name in mesh_names if name not in surfaces]
        if not mesh_names or not missing:
            return True
        shown = "\n".join(missing[:10])
        if len(missing) > 10:
            shown += "\n" + self.tr("…and {more} more").format(more=len(missing) - 10)
        return QMessageBox.question(
            self, self.tr("Preview Whole MDF2"),
            self.tr(
                "{missing} of this preview mesh's {total} material slots have no matching material in this "
                "MDF2 (by name) and will show as unresolved:\n{names}\n\nPreview anyway?"
            ).format(missing=len(missing), total=len(mesh_names), names=shown),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes,
        ) == QMessageBox.Yes

    # -- body (viewport + overlays) ----------------------------------------------------------------------------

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
        self._shape_buttons = {}
        self._shape_group = None
        self._whole_mdf2_button = None
        self._clear_shading_container()
        while self._body.count():
            item = self._body.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    def _rebuild(self, selection: tuple[str, str]) -> None:
        # Any actual mesh switch (a different shape, or a different custom mesh - not just re-choosing the same
        # one) drops an active "Whole MDF2" preview rather than silently carrying it onto a mesh it was never
        # confirmed to match; re-enabling it for the new mesh re-runs that confirmation (see _toggle_whole_mdf2).
        if selection != self._selection:
            self._whole_mdf2 = False
        self._clear_body()
        self._selection = selection
        kind, name = selection
        if kind == "shape" and not name:
            self.status_label.setText(self.tr(
                "No RE Engine preview mesh was found for this game. The material can still be edited; "
                "it just has nothing to preview it on here."))
            return
        try:
            self._preview_handler = (
                custom_mesh_handler(self._handler, name) if kind == _CUSTOM
                else shadereditor_mesh_handler(self._handler, name)
            )
        except Exception as exc:
            self._preview_handler = None
            self.status_label.setText(self.tr("This mesh could not be opened: {error}").format(error=exc))
            return
        if self._preview_handler is None:
            self.status_label.setText(self.tr("This mesh could not be opened."))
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
        self._build_shading_controls()
        self._build_shape_bar()
        self.viewport.set_shading_controls(self.shader_preview.shading())
        if self._whole_mdf2 and self._mdf_surfaces_provider is not None:
            # Best-effort immediacy after a shape switch; if this raises, the next poll tick (refresh()) will
            # surface the error through the status line instead of this silently falling back to stale data.
            with suppress(Exception):
                self._surfaces = self._mdf_surfaces_provider() or {}
        self._sync_surface()

    # -- shading-mode/light-intensity controls, laid out by the host editor beside its material list ------------

    def _clear_shading_container(self) -> None:
        while self._shading_layout.count():
            item = self._shading_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    def _build_shading_controls(self) -> None:
        self._clear_shading_container()
        self.shader_preview = MaterialShaderControls(self.lit_preview, self.textures_preview, self.shading_container,
                                                      game_lighting=True, chosen="game")
        self._shading_layout.addWidget(self.shader_preview)

    # -- the shape-switch icon bar, docked at the bottom-right corner --------------------------------------------

    def _build_shape_bar(self) -> None:
        bar = QFrame(self.viewport)
        bar.setObjectName("materialPreviewShapes")
        bar.setStyleSheet(overlay_panel_stylesheet("materialPreviewShapes"))
        row = QHBoxLayout(bar)
        row.setContentsMargins(4, 4, 4, 4)
        row.setSpacing(2)
        group = QButtonGroup(bar)
        group.setExclusive(True)
        for shape in SHADEREDITOR_SHAPES:
            button = tool_button(
                _SHAPE_ICONS[shape], self.tr(_SHAPE_LABELS[shape]),
                partial(self._rebuild, ("shape", shape)), parent=bar,
            )
            button.setCheckable(True)
            available = self._available.get(shape, False)
            button.setEnabled(available)
            if not available:
                button.setToolTip(self.tr("No {shape} preview mesh was found for this game.").format(
                    shape=self.tr(_SHAPE_LABELS[shape])))
            row.addWidget(button)
            group.addButton(button)
            self._shape_buttons[shape] = button
        custom_button = tool_button(
            "target",
            self.tr("Preview with the mesh currently selected in the project browser."),
            self._use_custom_mesh, parent=bar,
        )
        custom_button.setCheckable(True)
        row.addWidget(custom_button)
        group.addButton(custom_button)
        self._shape_buttons[_CUSTOM] = custom_button
        self._shape_group = group
        self._sync_shape_buttons()
        row.addWidget(toolbar_separator(16))
        self._whole_mdf2_button = tool_button(
            "layers",
            self.tr("Preview the whole MDF2 (every material slot) instead of just the material being edited."),
            parent=bar,
        )
        self._whole_mdf2_button.setCheckable(True)
        is_custom = self._selection[0] == _CUSTOM
        self._whole_mdf2_button.setEnabled(is_custom and self._mdf_surfaces_provider is not None)
        if self._mdf_surfaces_provider is None:
            self._whole_mdf2_button.setToolTip(self.tr("Not available for this editor."))
        elif not is_custom:
            self._whole_mdf2_button.setToolTip(self.tr(
                "Select a custom preview mesh first, then preview the whole MDF2 on it."))
        self._whole_mdf2_button.blockSignals(True)
        self._whole_mdf2_button.setChecked(self._whole_mdf2)
        self._whole_mdf2_button.blockSignals(False)
        self._whole_mdf2_button.toggled.connect(self._toggle_whole_mdf2)
        row.addWidget(self._whole_mdf2_button)
        bar.viewport_anchor = "bottom-right"
        self.viewport.setup_viewport_overlay(bar)
        if grip := bar.findChild(QWidget, "overlayResizeGrip"):
            grip.setVisible(False)
        bar.adjustSize()
        self.viewport.place_viewport_overlays()


__all__ = ["MaterialMeshPreview"]
