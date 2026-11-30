"""See docs/internals/efx-editor.md, Workspace."""

from __future__ import annotations

import html

from PySide6.QtCore import QRect, QSignalBlocker, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QLabel, QLineEdit, QSplitter, QTabWidget, QVBoxLayout, QWidget

lazy import numpy as np

lazy from file_handlers.native_math import f32
lazy from ui.editor_widgets import EmbeddedPopupComboBox, editor_strip, set_invalid, styled_label, tool_button

from ui.curve_view import CurveView

from .. import curves, materials
from ..expression import number_text
from ..model import Item
from ..schema import label
from .clip_curves import CHANNELS, ClipCurves, Track
from .overview import Overview
from .stage import StagePanel
from .timeline import TimelinePanel

_MODES = ("Discrete", "Linear", "Hermite")
_STRIP = 12


def _text(value) -> str:
    return str(value) if isinstance(value, int) else number_text(value)


class ColorStrip(QWidget):
    def __init__(self, view: CurveView, parent: QWidget | None = None):
        super().__init__(parent)
        self.view, self.tracks, self._drawn = view, (), None
        self.setFixedHeight(_STRIP)
        self.setToolTip(self.tr("The colour these curves give over the frames; below it, the alpha"))

    def show_tracks(self, tracks: list[Track]) -> None:
        stems: dict[str, dict[str, Track]] = {}
        for track in tracks:
            stem, _, leaf = track.prop.get("name", "").rpartition(".")
            if stem and leaf in CHANNELS:
                stems.setdefault(stem, {})[leaf] = track
        self.tracks = next((tuple(found.get(leaf) for leaf in CHANNELS) for found in stems.values()
                            if {"r", "g", "b"} <= found.keys()), ())
        self.setVisible(bool(self.tracks))
        self.update()

    def paintEvent(self, _event) -> None:
        width, view = self.width(), self.view
        key = ([track and track.prop for track in self.tracks], view.frame_of(0), view.frame_of(width), width)
        if self._drawn is None or self._drawn[0] != key:
            frames = [view.frame_of(x + 0.5) for x in range(width)]
            rows = np.full((2, width, 4), 255, np.uint8)
            for channel, track in enumerate(self.tracks):
                if track is not None:
                    held = np.nan_to_num(np.clip(track.sample_many(frames)[:, 0], 0, 255))
                    rows[channel // 3, :, slice(channel, channel + 1) if channel < 3 else slice(3)] = held[:, None]
            self._drawn = (key, QImage(rows.tobytes(), width, 2, 4 * width, QImage.Format.Format_RGBA8888).copy())
        painter, top = QPainter(self), _STRIP * 2 // 3
        painter.drawImage(QRect(0, 0, width, top), self._drawn[1], QRect(0, 0, width, 1))
        painter.drawImage(QRect(0, top, width, _STRIP - top), self._drawn[1], QRect(0, 1, width, 1))
        painter.end()


class CurvePanel(QWidget):
    def __init__(self, state, parent: QWidget | None = None):
        super().__init__(parent)
        self.state = state
        self.source = ClipCurves(state, self)
        self.view = CurveView(self.source, self)
        self.colors = ColorStrip(self.view, self)
        strip, row = editor_strip()
        self.names, line = editor_strip(margins=(8, 0, 8, 4))
        self.legend = QLabel(self.names)
        self.legend.setTextFormat(Qt.TextFormat.RichText)
        self.legend.setWordWrap(True)
        line.addWidget(self.legend, 1)
        self.mode = EmbeddedPopupComboBox(strip)
        modes = curves.interpolations(state.rules)
        for name in _MODES:
            self.mode.addItem(name, modes[name])
        self.frame, self.value = QLineEdit(strip), QLineEdit(strip)
        for edit in (self.frame, self.value):
            edit.setFixedWidth(84)
        row.addWidget(tool_button("fit", self.tr("Fit the curves (F)"), self.view.fit))
        for title, widget in ((self.tr("Key"), self.mode), (self.tr("frame"), self.frame),
                              (self.tr("value"), self.value)):
            row.addWidget(styled_label(title, tone="subtle"))
            row.addWidget(widget)
        row.addStretch(1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        for widget in (strip, self.names, self.colors):
            layout.addWidget(widget)
        layout.addWidget(self.view, 1)
        self.mode.activated.connect(self._set_mode)
        self.frame.editingFinished.connect(lambda: self._typed(self.frame, "frame"))
        self.value.editingFinished.connect(lambda: self._typed(self.value, "value"))
        self.source.moved.connect(self._show_key)
        self.source.changed.connect(self._show_key)
        state.refused.connect(self._show_key)
        self.view.installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:
        if event.type() in (event.Type.MouseButtonRelease, event.Type.KeyRelease):
            self._show_key()
        elif event.type() == event.Type.Paint:
            self.colors.update()
        return False

    def show_item(self, holder: Item | None, titles: list[str]) -> None:
        self.source.show(holder, titles)
        self.colors.show_tracks(self.source.tracks)
        self.names.setVisible(bool(self.source.tracks))
        self._show_key()

    def _entry(self, track: Track, marked: bool) -> str:
        title = html.escape(track.title)
        return (f'<span style="white-space:nowrap"><span style="color:{track.colors[0]}">&#9632;</span> '
                f'{f"<u>{title}</u>" if marked else title}&nbsp;&nbsp;</span>')

    def _show_key(self, *_) -> None:
        picked = self.source.picked_keys()
        marked = {track for track, _, _ in picked}
        text = " ".join(self._entry(track, at in marked) for at, track in enumerate(self.source.tracks))
        if text != self.legend.text():
            self.legend.setText(text)
        for widget in (self.mode, self.frame, self.value):
            widget.setEnabled(bool(picked))
        single = picked[0][2] if len(picked) == 1 else None
        for edit, name in ((self.frame, "frame"), (self.value, "value")):
            edit.setEnabled(single is not None)
            set_invalid(edit, False)
            with QSignalBlocker(edit):
                edit.setText(_text(single[name]) if single else "")
        if picked:
            with QSignalBlocker(self.mode):
                self.mode.setCurrentIndex(self.mode.findData(picked[0][2]["interpolatorType"]))

    def _set_mode(self, _index: int) -> None:
        rules, mode = self.state.rules, self.mode.currentData()

        def changed(track: int, at: int, key: dict) -> dict:
            keys = self.source.tracks[track].prop["keys"]
            return curves.with_mode(rules, key, mode, *((keys[at + 1]["frame"] - key["frame"],
                                                         keys[at + 1]["value"] - key["value"])
                                                        if at + 1 < len(keys) else (1.0, 0.0)))
        self.source.set_picked(changed, self.tr("Set interpolation"))

    def _typed(self, edit: QLineEdit, name: str) -> None:
        picked = self.source.picked_keys()
        if len(picked) != 1 or edit.text() == _text(picked[0][2][name]):
            return
        try:
            value = float(edit.text())
        except ValueError:
            return set_invalid(edit, True)
        track = picked[0][0]
        value = self.source.value(track, value) if name == "value" else f32(max(value, 0.0))
        self.source.set_picked(lambda _track, _at, key: {**key, name: value}, self.tr("Set key"))


class Workbench(QSplitter):
    def __init__(self, state, parent: QWidget | None = None):
        super().__init__(Qt.Orientation.Vertical, parent)
        self.state = state
        self.upper, self.lower = QTabWidget(self), QTabWidget(self)
        self.upper.setDocumentMode(True)
        self.lower.setDocumentMode(True)
        self.overview, self.stage = Overview(state, self.upper), StagePanel(state, self.upper)
        self.upper.addTab(self.overview, self.tr("Overview"))
        self.upper.addTab(self.stage, self.tr("Stage"))
        self.timeline, self.curves = TimelinePanel(state, self.lower), CurvePanel(state, self.lower)
        self.lower.addTab(self.timeline, self.tr("Timeline"))
        self.lower.addTab(self.curves, self.tr("Curves"))
        self.addWidget(self.upper)
        self.addWidget(self.lower)
        self.setStretchFactor(0, 1)
        self.setSizes([400, 300])
        state.changed.connect(self._reload)
        state.selection_changed.connect(self._reload)
        self._reload()

    def holder(self) -> Item | None:
        node, structure = self.state.current, self.state.structure
        if not isinstance(node, Item) or not structure.alive(node):
            return None
        return node if "clip" in node.extras else structure.clip(node)

    def titles(self, holder: Item | None) -> list[str]:
        if holder is None:
            return []
        state = self.state
        base = state.structure.base.get(id(holder), holder)
        driven = iter(materials.curve_titles(state.rules, base, holder,
                                             state.library.names(materials.material_path(base))))
        return [label(prop["name"]) if "name" in prop else next(driven, f"#{number + 1}")
                for number, prop in enumerate(holder.extras["clip"])]

    def _reload(self, *_) -> None:
        holder = self.holder()
        if self.lower.isTabVisible(1) != (holder is not None):
            self.lower.setTabVisible(1, holder is not None)
            self.lower.setCurrentIndex(int(holder is not None))
        self.curves.show_item(holder, self.titles(holder))
