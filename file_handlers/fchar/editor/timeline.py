"""See docs/internals/fchar-editor.md, Action timeline."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QPoint, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QScrollBar, QWidget

lazy from ui.styles import current_colors, qcolor

from file_handlers.clip.editor.lanes import tick_step, ticks

from .. import edits
from ..edits import class_of
from ..format import Action, Track
from ..rules import rules
from .state import EditorState, Key

HEADER, RULER, ROW, EDGE = 220, 24, 22, 5
_copied: list = []


def tone(token: str) -> QColor:
    return qcolor(current_colors()[token])


class ActionTimeline(QWidget):
    menu_requested = Signal(object, QPoint)

    def __init__(self, state: EditorState, parent: QWidget | None = None):
        super().__init__(parent)
        self.state = state
        self.action: Action | None = None
        self.view_start, self.scale, self.top = 0.0, 12.0, 0
        self._drag: dict | None = None
        self.colors = {name: QColor(value) for name, value in rules(state.game)["key_colors"].items()}
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumHeight(140)
        self.rows = QScrollBar(Qt.Orientation.Vertical, self)
        self.rows.valueChanged.connect(self._scrolled)
        for signal in (state.changed, state.selection_changed, state.frame_changed):
            signal.connect(self._refresh)
        state.selection_changed.connect(self._reveal)

    def set_action(self, action: Action | None) -> None:
        self.action, self.top = action, 0
        self.rows.setValue(0)
        self.fit()
        self._refresh()

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.ShortcutOverride and event.key() in (
                Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Home, Qt.Key.Key_End, Qt.Key.Key_Delete):
            event.accept()
            return True
        return super().event(event)

    def tracks(self) -> list[Track]:
        return self.action.tracks if self.action is not None else []

    def x_of(self, frame: float) -> float:
        return HEADER + (frame - self.view_start) * self.scale

    def frame_of(self, x: float) -> float:
        return (x - HEADER) / self.scale + self.view_start

    def fit(self) -> None:
        frames = max(self.action.frames, 1) if self.action is not None else 60
        self.view_start, self.scale = 0.0, max(self.width() - HEADER - 28, 50) / frames

    def _reveal(self) -> None:
        keys = [key for key in self.state.keys() if key.track in self.tracks()]
        if not keys:
            return
        row, visible = self.tracks().index(keys[0].track), max((self.height() - RULER) // ROW, 1)
        if not self.top <= row < self.top + visible:
            self.rows.setValue(max(row - visible // 2, 0))
        start = keys[0].track.spans[keys[0].place][0]
        if not HEADER <= self.x_of(start) <= self.width() - 20:
            self.view_start = max(start - 5, 0)
        self.update()

    def _scrolled(self, value: int) -> None:
        self.top = value
        self.update()

    def _refresh(self) -> None:
        visible = max((self.height() - RULER) // ROW, 1)
        self.rows.setRange(0, max(len(self.tracks()) - visible, 0))
        self.rows.setPageStep(visible)
        self.rows.setVisible(len(self.tracks()) > visible)
        self.update()

    def resizeEvent(self, event) -> None:
        self.rows.setGeometry(self.width() - 14, RULER, 14, self.height() - RULER)
        if event.oldSize().width() <= 0:
            self.fit()
        self._refresh()

    def spans(self, track: Track) -> list[tuple[int, int]]:
        return self._drag["moved"].get(track, track.spans) if self._drag else track.spans

    def key_rect(self, row: int, span: tuple[int, int]) -> QRectF:
        top = RULER + (row - self.top) * ROW + 3
        left, right = self.x_of(span[0]), self.x_of(span[1])
        return QRectF(left, top, max(right - left, 3.0), ROW - 6)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), tone("canvas_bg"))
        if self.action is None:
            return
        width, height = self.width() - (14 if self.rows.isVisible() else 0), self.height()
        frames = self.action.frames
        step = tick_step(self.scale)
        marks = ticks(max(self.frame_of(HEADER), 0), self.frame_of(width), step)
        painter.setPen(QPen(tone("canvas_grid_minor"), 1))
        for frame in marks:
            painter.drawLine(int(self.x_of(frame)), RULER, int(self.x_of(frame)), height)
        end = self.x_of(frames)
        if end < width:
            painter.fillRect(QRectF(end, RULER, width - end, height - RULER), tone("view_alt"))
        selected = {id(key.fields) for key in self.state.keys()}
        chosen = {id(item) for item in self.state.selection if isinstance(item, Track)} | {
            id(key.track) for key in self.state.keys()}
        metrics = painter.fontMetrics()
        for row in range(self.top, len(self.tracks())):
            y = RULER + (row - self.top) * ROW
            if y > height:
                break
            track = self.tracks()[row]
            painter.fillRect(QRectF(0, y, HEADER, ROW), tone("surface_active" if id(track) in chosen else (
                "surface" if row % 2 else "surface_alt")))
            painter.setPen(tone("text" if id(track) in chosen else "text_muted"))
            painter.drawText(QRectF(8, y, HEADER - 40, ROW), Qt.AlignmentFlag.AlignVCenter,
                             metrics.elidedText(self.state.track_text(track), Qt.TextElideMode.ElideRight, HEADER - 44))
            painter.drawText(QRectF(HEADER - 36, y, 30, ROW), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                             str(len(track.spans)))
            painter.setPen(QPen(tone("canvas_grid_minor"), 1))
            painter.drawLine(HEADER, y + ROW, width, y + ROW)
            painter.setClipRect(QRectF(HEADER, RULER, width - HEADER, height - RULER))
            color = self.colors.get(class_of(track.keys, 0), tone("text_subtle")) if track.spans else tone("text_subtle")
            roots = edits.roots(track.keys)
            for place, span in enumerate(self.spans(track)):
                rect = self.key_rect(row, span)
                painter.setPen(QPen(tone("accent"), 2) if id(roots[place]) in selected else QPen(color.darker(140), 1))
                painter.setBrush(color)
                painter.drawRoundedRect(rect, 3, 3)
                if rect.width() > 28:
                    painter.setPen(tone("text_bright"))
                    painter.drawText(rect.adjusted(4, 0, -3, 0), Qt.AlignmentFlag.AlignVCenter, metrics.elidedText(
                        self.state.object_summary(track.keys, place, 2), Qt.TextElideMode.ElideRight,
                        int(rect.width()) - 7))
            painter.setClipping(False)
        painter.fillRect(QRectF(0, 0, width, RULER), tone("header_bg"))
        painter.setPen(tone("text_muted"))
        painter.drawText(QRectF(8, 0, HEADER - 16, RULER), Qt.AlignmentFlag.AlignVCenter,
                         self.tr("Frame {0} / {1}").format(self.state.frame, frames))
        for frame in marks:
            x = self.x_of(frame)
            painter.drawLine(int(x), RULER - 6, int(x), RULER)
            painter.drawText(QRectF(x + 3, 0, 60, RULER - 4), Qt.AlignmentFlag.AlignVCenter, str(int(frame)))
        x = self.x_of(self.state.frame)
        if x >= HEADER:
            painter.setPen(QPen(tone("accent"), 1))
            painter.drawLine(int(x), RULER, int(x), height)
            painter.setBrush(tone("accent"))
            painter.drawPolygon(QPolygonF([QPoint(int(x) - 5, RULER - 8), QPoint(int(x) + 5, RULER - 8),
                                           QPoint(int(x), RULER)]))

    def hit(self, point: QPoint) -> tuple[Key | None, str, Track | None]:
        row = self.top + (point.y() - RULER) // ROW if point.y() >= RULER else None
        if row is None or not 0 <= row < len(self.tracks()):
            return None, "", None
        track = self.tracks()[row]
        for place in reversed(range(len(track.spans)) if point.x() >= HEADER else ()):
            rect = self.key_rect(row, track.spans[place])
            if rect.adjusted(-EDGE, 0, EDGE, 0).contains(point):
                part = "start" if abs(point.x() - rect.left()) <= EDGE else \
                    "end" if abs(point.x() - rect.right()) <= EDGE else "body"
                return Key(track, edits.roots(track.keys)[place]), part, track
        return None, "", track

    def mousePressEvent(self, event) -> None:
        if self.action is None or event.button() not in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            return
        point, state = event.position().toPoint(), self.state
        if point.y() < RULER and point.x() >= HEADER:
            state.set_frame(round(self.frame_of(point.x())))
            self._drag = {"part": "scrub", "moved": {}}
            return
        key, part, track = self.hit(point)
        modifiers = event.modifiers()
        if key is None:
            if track is not None:
                state.select([track])
                if point.x() >= HEADER:
                    state.set_frame(round(self.frame_of(point.x())))
            if event.button() == Qt.MouseButton.RightButton:
                self.menu_requested.emit(track, event.globalPosition().toPoint())
            return
        keys = state.keys()
        held = any(item.fields is key.fields for item in keys)
        if modifiers & Qt.KeyboardModifier.ControlModifier:
            state.select([item for item in keys if item.fields is not key.fields] if held else [*keys, key])
            return
        if modifiers & Qt.KeyboardModifier.ShiftModifier:
            state.select([*keys, key] if not held else keys)
        elif not held:
            state.select([key])
        if event.button() == Qt.MouseButton.RightButton:
            self.menu_requested.emit(key, event.globalPosition().toPoint())
            return
        dragged = state.keys() if part == "body" else [key]
        self._drag = {"part": part, "origin": self.frame_of(point.x()), "keys": dragged, "moved": {}}

    def mouseMoveEvent(self, event) -> None:
        point = event.position().toPoint()
        drag = self._drag
        if drag is None:
            _key, part, _track = self.hit(point)
            self.setCursor(Qt.CursorShape.SizeHorCursor if part in ("start", "end") else Qt.CursorShape.ArrowCursor)
            return
        if drag["part"] == "scrub":
            self.state.set_frame(round(self.frame_of(point.x())))
            return
        delta = round(self.frame_of(point.x()) - drag["origin"])
        if drag["part"] == "body":
            delta = max(delta, -min(key.track.spans[key.place][0] for key in drag["keys"]))
        drag["moved"] = {}
        for key in drag["keys"]:
            spans = drag["moved"].setdefault(key.track, list(key.track.spans))
            start, end = spans[key.place]
            spans[key.place] = ((start + delta, end + delta) if drag["part"] == "body"
                                else (min(max(start + delta, 0), end - 1), end) if drag["part"] == "start"
                                else (start, max(end + delta, start + 1)))
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        drag, self._drag = self._drag, None
        if not drag or not drag["moved"]:
            self.update()
            return
        changes = [(track, {place: span for place, span in enumerate(spans) if span != track.spans[place]})
                   for track, spans in drag["moved"].items()]
        if changes := [(track, changed) for track, changed in changes if changed]:
            self.state.attempt(edits.set_spans, self.state.document, changes, self.tr("Move keys"))
        self.update()

    def nudge(self, delta: int) -> None:
        moved = {}
        for key in self.state.keys():
            start, end = key.track.spans[key.place]
            moved.setdefault(key.track, {})[key.place] = (start + delta, end + delta)
        self.state.attempt(edits.set_spans, self.state.document, list(moved.items()), self.tr("Nudge keys"))

    def grouped(self) -> dict[Track, list[int]]:
        groups: dict[Track, list[int]] = {}
        for key in self.state.keys():
            groups.setdefault(key.track, []).append(key.place)
        return groups

    def delete(self) -> None:
        if groups := self.grouped():
            self.state.select([])
            self.state.attempt(edits.remove_keys, self.state.document, {track: set(places) for track, places in
                                                                       groups.items()})
        elif tracks := [item for item in self.state.selection if isinstance(item, Track) and item in self.tracks()]:
            self.state.select([])
            edits.replace_list(self.state.document, self.action, "tracks",
                               [item for item in self.action.tracks if item not in tracks], self.tr("Delete track"))

    def duplicate(self) -> None:
        if groups := self.grouped():
            self.state.attempt(edits.duplicate_keys, self.state.document, self.action, groups)

    def copy(self) -> None:
        if groups := self.grouped():
            _copied[:] = [(track.kind, edits.copied_keys(track, sorted(places))) for track, places in groups.items()]

    def paste(self) -> None:
        if not _copied or self.action is None:
            return
        target = next((item for item in self.state.selection if isinstance(item, Track)), None) or next(
            (key.track for key in self.state.keys()), None) if len(_copied) == 1 else None
        first = min(span[0] for _kind, copies in _copied for _entry, span in copies)
        with self.state.document.macro(self.tr("Paste keys")):
            for kind, copies in _copied:
                self.state.attempt(edits.paste_keys, self.state.document, self.action, target, kind, copies,
                                   self.state.frame + min(span[0] for _entry, span in copies) - first)

    @staticmethod
    def can_paste() -> bool:
        return bool(_copied)

    def keyPressEvent(self, event) -> None:
        key, shift = event.key(), event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        frames = self.action.frames if self.action is not None else 0
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            step = -1 if key == Qt.Key.Key_Left else 1
            self.nudge(step) if shift and self.state.keys() else self.state.set_frame(self.state.frame + step)
        elif key == Qt.Key.Key_Home:
            self.state.set_frame(0)
        elif key == Qt.Key.Key_End:
            self.state.set_frame(frames)
        elif key == Qt.Key.Key_Delete:
            self.delete()
        else:
            super().keyPressEvent(event)

    def wheelEvent(self, event) -> None:
        modifiers, delta = event.modifiers(), event.angleDelta().y()
        if modifiers & Qt.KeyboardModifier.ControlModifier:
            anchor = self.frame_of(event.position().x())
            self.scale = min(max(self.scale * (1.2 if delta > 0 else 1 / 1.2), 0.5), 120.0)
            self.view_start = max(anchor - (event.position().x() - HEADER) / self.scale, 0.0)
        elif modifiers & Qt.KeyboardModifier.ShiftModifier:
            self.view_start = max(self.view_start - delta / 120 * 40 / self.scale, 0.0)
        else:
            self.rows.setValue(self.rows.value() - (1 if delta > 0 else -1) * 2)
        self.update()
