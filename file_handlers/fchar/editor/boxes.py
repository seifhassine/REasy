"""See docs/internals/fchar-editor.md, Boxes."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QToolTip, QWidget

from file_handlers.clip.editor.lanes import tick_step, ticks

from ..boxes import Box, boxes, sources
from ..format import Action, Fighter
from ..rules import rules
from .state import EditorState, Key
from .timeline import tone


class BoxView(QWidget):
    def __init__(self, state: EditorState, read, parent: QWidget | None = None):
        super().__init__(parent)
        self.state, self.read = state, read
        self.action: Action | None = None
        self.held: list | None = None
        self.files: dict[str, object] = {}
        self.failed: dict[str, str] = {}
        self.scale, self.middle = 1.0, QPointF()
        self._pan: tuple[QPointF, QPointF] | None = None
        self.colors = {int(key): QColor(value) for key, value in rules(state.game)["box_colors"].items()}
        self.setMinimumHeight(120)
        for signal in (state.changed, state.selection_changed, state.frame_changed):
            signal.connect(self.update)
        state.changed.connect(self._changed)

    def _changed(self) -> None:
        self.held = None

    def _file(self, path: str):
        if path not in self.files:
            try:
                self.files[path] = self.read(path)
            except Exception as error:
                self.files[path], self.failed[path] = None, str(error) or type(error).__name__
        return self.files[path]

    def set_action(self, action: Action | None) -> None:
        self.action = action
        self.fit()
        self.update()

    def sources(self) -> list:
        if self.held is None:
            self.held = sources(self.state.game, self.state.model, self._file) if isinstance(self.state.model, Fighter) else []
        return self.held

    def shown(self) -> list[Box]:
        return boxes(self.state.game, self.action, self.state.frame, self.sources()) if self.action is not None else []

    def fit(self) -> None:
        found = [box.rect for box in boxes(self.state.game, self.action, None, self.sources()) if box.rect] \
            if self.action is not None else []
        left, bottom = min([0, *(rect[0] for rect in found)]), min([0, *(rect[1] for rect in found)])
        right, top = max([1, *(rect[2] for rect in found)]), max([1, *(rect[3] for rect in found)])
        self.middle = QPointF((left + right) / 2, (bottom + top) / 2)
        self.scale = min(max(self.width() - 40, 40) / (right - left), max(self.height() - 40, 40) / (top - bottom))

    def to_view(self, x: float, y: float) -> QPointF:
        return QPointF(self.width() / 2 + (x - self.middle.x()) * self.scale,
                       self.height() / 2 - (y - self.middle.y()) * self.scale)

    def to_world(self, point: QPointF) -> QPointF:
        return QPointF((point.x() - self.width() / 2) / self.scale + self.middle.x(),
                       (self.height() / 2 - point.y()) / self.scale + self.middle.y())

    def view_rect(self, rect: tuple[int, int, int, int]) -> QRectF:
        return QRectF(self.to_view(rect[0], rect[3]), self.to_view(rect[2], rect[1]))

    def resizeEvent(self, event) -> None:
        if event.oldSize().width() <= 0:
            self.fit()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), tone("canvas_bg"))
        if self.action is None:
            return
        low, high = self.to_world(QPointF(0, self.height())), self.to_world(QPointF(self.width(), 0))
        step = tick_step(self.scale, 60)
        painter.setPen(QPen(tone("canvas_grid_minor"), 1))
        for x in ticks(low.x(), high.x(), step):
            painter.drawLine(QPointF(self.to_view(x, 0).x(), 0), QPointF(self.to_view(x, 0).x(), self.height()))
        for y in ticks(low.y(), high.y(), step):
            painter.drawLine(QPointF(0, self.to_view(0, y).y()), QPointF(self.width(), self.to_view(0, y).y()))
        origin = self.to_view(0, 0)
        painter.setPen(QPen(tone("canvas_grid_major"), 1))
        painter.drawLine(QPointF(0, origin.y()), QPointF(self.width(), origin.y()))
        painter.drawLine(QPointF(origin.x(), 0), QPointF(origin.x(), self.height()))
        selected = {id(key.fields) for key in self.state.keys()}
        shown, missing = self.shown(), 0
        for box in shown:
            if box.rect is None:
                missing += 1
                continue
            color = QColor(self.colors.get(box.list_id, tone("text_muted")))
            painter.setPen(QPen(color, 2 if id(box.fields) in selected else 1))
            color.setAlpha(110 if id(box.fields) in selected else 45)
            painter.setBrush(color)
            painter.drawRect(self.view_rect(box.rect))
        painter.setPen(tone("text_muted"))
        text = self.tr("Frame {0}  ·  {1} boxes").format(self.state.frame, len(shown) - missing)
        if missing:
            text += self.tr("  ·  {0} not found").format(missing)
        for path, reason in self.failed.items():
            text += self.tr("  ·  {0} could not be read: {1}").format(path.rsplit("/", 1)[-1], reason)
        painter.drawText(QRectF(8, 4, self.width() - 16, 18), Qt.AlignmentFlag.AlignLeft,
                         painter.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, self.width() - 16))

    def box_at(self, point: QPointF) -> Box | None:
        return next((box for box in reversed(self.shown()) if box.rect and self.view_rect(box.rect).contains(point)), None)

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.ToolTip:
            box = self.box_at(QPointF(event.pos()))
            if box is None:
                QToolTip.hideText()
            else:
                QToolTip.showText(event.globalPos(), self.tr("{0}  ·  {1} {2}  ·  {3}").format(
                    box.field, self.state.list_text(box.list_id), box.entry_id,
                    box.source.rsplit("/", 1)[-1] or self.tr("this file")), self)
            return True
        return super().event(event)

    def mousePressEvent(self, event) -> None:
        box = self.box_at(event.position())
        if box is not None and event.button() == Qt.MouseButton.LeftButton:
            self.state.select([Key(box.track, box.fields)])
        else:
            self._pan = (event.position(), QPointF(self.middle))

    def mouseMoveEvent(self, event) -> None:
        if self._pan is not None:
            moved = (event.position() - self._pan[0]) / self.scale
            self.middle = QPointF(self._pan[1].x() - moved.x(), self._pan[1].y() + moved.y())
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        self._pan = None

    def mouseDoubleClickEvent(self, event) -> None:
        self.fit()
        self.update()

    def wheelEvent(self, event) -> None:
        anchor = self.to_world(event.position())
        self.scale *= 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        moved = self.to_world(event.position())
        self.middle = QPointF(self.middle.x() + anchor.x() - moved.x(), self.middle.y() + anchor.y() - moved.y())
        self.update()
