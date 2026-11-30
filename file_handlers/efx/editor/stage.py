"""See docs/internals/efx-editor.md, Stage."""

from __future__ import annotations

import collections
import html
from dataclasses import replace
from weakref import WeakMethod, ref

from PySide6.QtCore import Qt
from PySide6.QtGui import QShortcut
from PySide6.QtWidgets import QDoubleSpinBox, QVBoxLayout, QWidget

lazy import fastparticles
lazy import numpy as np

lazy from file_handlers.clip.editor.transport import Transport
lazy from file_handlers.efx.playback.timeline import REFUSED
lazy from file_handlers.engine_math import camera_world
lazy from file_handlers.mesh.lit_preview import LitLines, LitPoints
lazy from file_handlers.mmtr.engine_buffers import camera_key
lazy from file_handlers.mesh.scene_effects import SceneEffectSource
lazy from file_handlers.motion.preview import CharacterMotions
lazy from file_handlers.skeleton.viewport import FACES, octahedra
lazy from ui.editor_widgets import editor_strip, styled_label, tool_button
lazy from ui.scene.scene_buffers import transform_points
lazy from ui.scene.scene_model import SceneDrawMesh
lazy from utils.resource_file_utils import resource_context_for_handler

from .owner import CastJoints, OwnerPath

_AXES = ((235, 80, 80, 255), (110, 205, 90, 255), (90, 140, 255, 255))
_LOCUS, _LIVE, _CHOSEN = (150, 155, 165, 110), (235, 238, 245, 255), (255, 226, 60, 255)
_REACH, _DOT, _GRAIN, _ROOM, _MARK = 0.05, 6.0, 2.0, 0.25, 0.012
_SOLID, _GROUND = (0.56, 0.6, 0.66), (120, 125, 135, 90)
_EFFECT = "stage"


def placed(points: np.ndarray, final: np.ndarray) -> np.ndarray:
    return points @ final[:3, :3] + final[3, :3]


def ground(extent: float, height: float) -> np.ndarray:
    steps, ends, level = np.linspace(-extent, extent, 21), np.full(21, extent), np.full(21, height)
    across = np.stack([np.stack([-ends, level, steps], 1), np.stack([ends, level, steps], 1)], 1)
    return np.concatenate([across, across[..., ::-1]]).astype(np.float32)


def origin(size: float) -> list[SceneDrawMesh]:
    corners = octahedra(np.array([[0.0, -size, 0.0]]), np.array([[0.0, size, 0.0]]), 0.5, np.full((1, 1), size))
    return [SceneDrawMesh("origin", corners.reshape(-1, 3).astype(np.float32), FACES.reshape(-1).astype(np.uint32),
                          _SOLID)]


class StageMarks:
    shown: tuple = ()

    def __init__(self, panel):
        self._panel = ref(panel)

    @property
    def panel(self):
        return self._panel()

    def marks(self) -> tuple:
        return self.shown

    def gizmo(self):
        return None if self.panel is None else self.panel.owner_gizmo()

    def gizmo_begin(self) -> None:
        self.panel.grabbed = self.panel.owner_rows()

    def gizmo_drag(self, matrix) -> None:
        self.panel.held = (self.panel.grabbed @ np.asarray(matrix, np.float64).T).astype(np.float32)
        self.panel.draw()

    def gizmo_end(self, commit: bool) -> None:
        self.panel.place_owner(commit)

    def leave(self) -> None:
        return None

    def press(self, *_) -> bool:
        return False

    move = release = wheel = key_press = takes_key = press


class StagePanel(QWidget):
    def __init__(self, state, parent: QWidget | None = None):
        super().__init__(parent)
        self.state, self.view, self.motions, self.tool, self.fitted = state, None, None, StageMarks(self), False
        self.grabbed = self.held = self.trail = None
        self.mark, self.posed, self.told = _ROOM * _MARK, (None, []), ""
        strip, row = editor_strip()
        self.note = styled_label("", strip, tone="subtle")
        self.note.setWordWrap(True)
        row.addWidget(tool_button("fit", self.tr("Fit the emitters and their particles (F)."), self.fit))
        self.owning = tool_button("move", self.tr(
            "Move the object the effect plays on with the gizmo. A move keys it at the current frame; keys at other "
            "frames make a path it follows, as a moving owner in game. The preview's own input, not saved in the "
            "file."), self.draw, text=self.tr("Owner"))
        self.owning.setCheckable(True)
        row.addWidget(self.owning)
        row.addWidget(tool_button("reset", self.tr("Put the owner back at the origin and drop its keys."),
                                  self._clear_owner))
        self.listing = tool_button("user", self.tr(
            "Show the motions of a character the effect plays on: pick the character above the view, then a motion "
            "in the list. Items that name a joint of it follow that joint."), self._list, text=self.tr("Character"))
        self.listing.setCheckable(True)
        row.addWidget(self.listing)
        self.mirroring = tool_button("mirror", self.tr(
            "Play the effect mirrored, as an effect player with MirrorX set does in game: ParentOptions mirrors the "
            "emitters across the X axis and joints are taken from the other side of the character. The preview's own "
            "input, not saved in the file."), self._mirror, text=self.tr("Mirror"))
        self.mirroring.setCheckable(True)
        row.addWidget(self.mirroring)
        self.grounding = tool_button("grid", self.tr(
            "Give the effect a ground to hit: a plane at the height beside it, solid below, that the particles of "
            "items hitting the scene collide with, as they do with the level in game. The preview's own input, not "
            "saved in the file."), self._ground, text=self.tr("Ground"))
        self.grounding.setCheckable(True)
        self.grounding.setChecked(state.world is not None)
        row.addWidget(self.grounding)
        self.height = QDoubleSpinBox(strip)
        self.height.setRange(-10000.0, 10000.0)
        self.height.setSingleStep(0.1)
        self.height.setProperty("scrub", True)
        self.height.setValue(state.world or 0.0)
        self.height.setEnabled(state.world is not None)
        self.height.setToolTip(self.tr("The ground's height."))
        self.height.valueChanged.connect(self._ground)
        row.addWidget(self.height)
        row.addWidget(self.note, 1)
        self.transport = Transport(state.playback, self)
        self.rows = QVBoxLayout(self)
        self.rows.setContentsMargins(0, 0, 0, 0)
        self.rows.setSpacing(0)
        self.rows.addWidget(strip)
        self.rows.addWidget(self.transport)
        for keys, slot in (("Space", self.transport.toggle), ("Home", self._rewind), ("End", self.transport.go_to_end),
                           ("F", self.fit)):
            QShortcut(keys, self, slot).setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        state.played.connect(self._played)
        state.selection_changed.connect(self.draw)
        state.playback.frame_changed.connect(self.draw)
        state.playback.frame_changed.connect(self._pose)

    def _mirror(self, on: bool) -> None:
        self.state.mirror = on
        self.state.staging.emit()

    def _ground(self, *_) -> None:
        self.height.setEnabled(self.grounding.isChecked())
        self.state.world = self.height.value() if self.grounding.isChecked() else None
        self.state.staging.emit()
        self.draw()

    def _solid(self) -> None:
        hidden, corners = self.view.hidden_keys, []
        for loaded in self.motions.preview.scene.loaded_meshes():
            mesh = loaded.drawn
            if loaded.key in hidden or mesh.bones is not None or not mesh.batches:
                continue
            points = np.asarray(mesh.vertices, np.float32).reshape(-1, 3)
            if mesh.transform_matrix is not None:
                points = transform_points(points, mesh.transform_matrix)
            corners.append(points[np.concatenate([batch.indices for batch in mesh.batches])])
        self.state.solid = fastparticles.Solid(np.concatenate(corners)) if corners else None
        self.state.staging.emit()

    def _rewind(self) -> None:
        self.state.playback.set_frame(0.0)

    def _looked(self, *_) -> None:
        self._tell()
        view = replace(self.view.view_camera()[0], jitter=(0.0, 0.0), previous=None)
        if self.state.view is not None and camera_key(view) == camera_key(self.state.view):
            return
        self.state.camera, self.state.view = camera_world(view.view), view
        if self.state.timeline is not None and self.state.timeline.viewed:
            self.state.staging.emit()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self.view is None:
            self.motions = CharacterMotions(self.state.library.host, self, own=False)
            self.motions.transport.hide()
            self.motions.widget(0).hide()
            self.motions.preview.scene.idle_scene = lambda: origin(self.mark)
            self.motions.preview.scene.renderables_changed.connect(self._solid)
            self.motions.preview.played.connect(self._cast)
            self.state.cast, self.state.owner_mesh = WeakMethod(self.cast), WeakMethod(self.owner_mesh)
            self.view = self.motions.preview.scene.preview
            self.rows.insertWidget(1, self.motions, 1)
            self.view.set_scene(origin(self.mark), reset_camera=True)
            self.view.set_edit_tool(self.tool)
            self.view.device_view_changed.connect(self._looked)
            self.view.component_sources["effects"] = self._effects
            self.state.view = replace(self.view.view_camera()[0], jitter=(0.0, 0.0), previous=None)
            self.state.camera = camera_world(self.state.view.view)
        if not self.state.staged:
            self.state.staged = True
            self.state.staging.emit()
        self._played()

    def shots(self) -> list:
        return [] if self.state.timeline is None else self.state.timeline.shots

    def _effects(self) -> tuple:
        timeline, host = self.state.timeline, self.state.library.host
        context = resource_context_for_handler(host)
        if timeline is None or timeline.packs is None or context is None or not any(
                timeline.draws) and not any(timeline.gpu_draws) and not any(timeline.mesh_draws):
            return ()
        return SceneEffectSource(_EFFECT, context.game, timeline.draws, timeline.packs.rule, host.resolve_resource,
                                 timeline.gpu_draws, timeline.mesh_draws, self.state.library.resource),

    def _played(self) -> None:
        timeline, shots = self.state.timeline, self.shots()
        owner = None if timeline is None else timeline.owner
        self.trail = None if owner is None or len(self.state.owner) < 2 else np.array(
            [owner(now)[12:15] for now in range(len(shots))], np.float32)
        self.state.playback.set_end_frame(float(max(len(shots) - 1, 0)))
        self.told = "" if timeline is None else self._report(timeline)
        if shots and not self.fitted:
            self.fit()
        if self.view is not None:
            self.motions.preview.scene.idle_lighting()
            self.view.materials_changed()
        self._tell()
        self.draw()

    def _tell(self) -> None:
        timeline = self.state.timeline
        hint = timeline is not None and self.view is not None and self.view.lighting_mode != "game" and (any(
            timeline.draws) or any(timeline.gpu_draws) or any(timeline.mesh_draws))
        text = self.told + (" " + html.escape(self.tr("The effects draw with Game lighting.")) if hint else "")
        if text != self.note.text():
            self.note.setText(text)

    def _report(self, timeline) -> str:
        codes = {"gpu": self.tr("GPU particles"), "lives": self.tr("no particle run"),
                 "gui": self.tr("GUI effects, which their GUI draws in game"),
                 REFUSED: self.tr("started by an emitter not built")}
        missing = collections.Counter(codes.get(name, name) for track in timeline.tracks for name in track.unbuilt)
        text = self.tr("Emitters shown: {0} of {1}.").format(
            sum(id(track) in timeline.loci for track in timeline.tracks), len(timeline.tracks))
        if missing:
            text += " " + self.tr("Not built yet: {0}.").format(", ".join(
                f"{name} ({count})" for name, count in missing.most_common()))
        if undrawn := collections.Counter(codes.get(name, name) for track in timeline.tracks for name in track.undrawn):
            text += " " + self.tr("Not drawn yet: {0}.").format(", ".join(
                f"{name} ({count})" for name, count in undrawn.most_common()))
        if unrun := collections.Counter(name for track in timeline.tracks for name in track.unrun):
            text += " " + self.tr("Scripts not run: {0}.").format(", ".join(
                f"{name} ({count})" for name, count in unrun.most_common()))
        if scene := collections.Counter(name for track in timeline.tracks for name in track.scene):
            text += " " + self.tr("No scene to hit: {0}.").format(", ".join(
                f"{name} ({count})" for name, count in scene.most_common()))
        if unfound := collections.Counter(path for track in timeline.tracks for path in track.unfound):
            text += " " + self.tr("Files not found: {0}.").format(", ".join(
                f"{path} ({count})" for path, count in unfound.most_common()))
        return html.escape(text)

    def fit(self, *_) -> None:
        timeline, shots = self.state.timeline, self.shots()
        if self.view is None or not shots:
            return
        loci = timeline.loci
        points = [placed(loci[id(track)], final) for shot in shots[::max(1, len(shots) // 30)]
                  for track, final, _points in shot]
        points += [held for shot in shots for _track, _final, held in shot if len(held)]
        if points:
            points = np.concatenate(points).astype(np.float64)
            low, high = points.min(axis=0), points.max(axis=0)
            spare = max(_ROOM - float((high - low).max()), 0.0) / 2
            self.mark = (float((high - low).max()) + 2 * spare) * _MARK
            if not self.motions.preview.scene.loaded_meshes():
                self.view.set_scene(origin(self.mark), reset_camera=False)
            self.view.fit_points(np.array((low - spare, high + spare)))
            self.fitted = True

    def draw(self, *_) -> None:
        shots = self.shots()
        if self.view is None:
            return
        now = min(int(self.state.playback.frame), len(shots) - 1)
        shot = shots[now] if shots else ()
        self.view.set_time_effects({_EFFECT: now} if shots else {})
        chosen, loci = self.state.container_of(self.state.current), self.state.timeline.loci if shots else {}
        reach, marks = self.view.extent * _REACH, []
        if self.state.world is not None:
            marks.append(LitLines(ground(self.view.extent, self.state.world), 1.0, _GROUND, False))
        for axis, colour in enumerate(_AXES):
            ends = [(final[3, :3], final[3, :3] + final[axis, :3] / max(float(np.linalg.norm(final[axis, :3])), 1e-9)
                     * reach) for _track, final, _points in shot]
            if ends:
                marks.append(LitLines(np.array(ends, np.float32), 2.0, colour, False))
        for track, final, points in shot:
            marks.append(LitPoints(placed(loci[id(track)], final), _GRAIN,
                                   _CHOSEN if track.container is chosen else _LOCUS, False))
            if len(points):
                marks.append(LitPoints(points, _DOT, _CHOSEN if track.container is chosen else _LIVE, False))
        if self.trail is not None and len(self.trail) > 1:
            marks.append(LitLines(np.stack([self.trail[:-1], self.trail[1:]], axis=1), 1.0, _LOCUS, False))
        if self.state.owner:
            marks.append(LitPoints(np.array([rows[3, :3] for rows in self.state.owner.values()], np.float32), _DOT,
                                   _LIVE, False))
        self.tool.shown = tuple(marks)
        self.view.edit_tool_changed()

    def owner_rows(self) -> np.ndarray:
        if self.held is not None:
            return self.held
        owner = self.state.owner
        return np.reshape(np.array(OwnerPath(owner)(int(self.state.playback.frame)), np.float32), (4, 4)) if (
            owner) else np.eye(4, dtype=np.float32)

    def owner_gizmo(self):
        if not self.owning.isChecked():
            return None
        rows = self.owner_rows()
        return rows[3, :3], 1.0, rows[:3, :3] / np.linalg.norm(rows[:3, :3], axis=1)[:, None]

    def place_owner(self, commit: bool) -> None:
        if commit and self.held is not None:
            self.state.owner[int(self.state.playback.frame)] = self.held
            self.state.staging.emit()
        self.grabbed = self.held = None
        self.draw()

    def _clear_owner(self) -> None:
        if self.state.owner:
            self.state.owner.clear()
            self.state.staging.emit()
        self.draw()

    def _list(self, shown: bool) -> None:
        self.motions.widget(0).setVisible(shown)

    def _cast(self) -> None:
        self._pose(self.state.playback.frame)
        self.state.staging.emit()

    def _moment(self, frame: float) -> float:
        moved, end = float(frame) * self.motions.transport.rate_spin.value() / 60, self.motions.playback.end_frame
        return moved % end if end else moved

    def _pose(self, frame: float) -> None:
        if self.motions is not None and self.motions.preview.sampler is not None:
            self.motions.preview.set_frame(self._moment(frame))

    def cast(self, frames: int) -> CastJoints | None:
        preview = self.motions.preview
        poser, sampler, rig = preview.poser, preview.sampler, preview.rig()
        if poser is None or sampler is None or rig is None:
            return None
        key = (id(sampler), id(rig), frames, self._moment(1.0), self.motions.playback.end_frame, preview.lock_root)
        if self.posed[0] != key:
            index, models = next(at for at, entry in enumerate(poser.rigs) if entry.rig is rig), []
            for now in range(frames):
                for _ in poser.poses(sampler, self._moment(now), preview.lock_root, True):
                    pass
                models.append(poser.joint_models(index).copy())
            self.posed = key, models
            self._pose(self.state.playback.frame)
        return CastJoints(rig.names, self.posed[1], OwnerPath(self.state.owner) if self.state.owner else None,
                          {rig.names[at]: rig.names[other] for at, other in enumerate(rig.symmetry)
                           if 0 <= other < len(rig.names)})

    def owner_mesh(self) -> tuple | None:
        preview = self.motions.preview
        rig = preview.rig()
        held = None if rig is None else next((handler.mesh for owner, handler in preview.shown_meshes()
                                              if owner is rig), None)
        return None if held is None else (held, set(rig.names))

    def cleanup(self) -> None:
        self.transport.stop()
        if self.motions is not None:
            self.motions.cleanup()
