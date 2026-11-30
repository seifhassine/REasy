"""See docs/internals/efx-editor.md, Workspace."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QPoint, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QScrollArea, QWidget

lazy from ui.curve_view import CURVE_COLORS
lazy from ui.icons import line_pixmap
lazy from ui.styles import current_colors, qcolor

from ..model import Container, Item
from ..schema import editor_table, label
from ..structure import CONTAINERS
from . import actions

_WIDTH, _HEAD, _ROW, _GAP, _PAD, _ICON = 236, 26, 20, 12, 8, 14
_ICONS = {"emitters": "dice", "actions": "play", "fields": "globe"}
_RIGHT = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter


@dataclass(slots=True)
class Row:
    item: Item
    rect: QRect
    title: str
    marks: str
    tint: QColor


@dataclass(slots=True)
class Card:
    container: Container
    kind: str
    rect: QRect
    note: str
    rows: list[Row]


class Board(QWidget):
    def __init__(self, state, parent: QWidget | None = None):
        super().__init__(parent)
        self.state, self.cards, self.effect, self.hovered = state, [], None, None
        self._icons: dict[tuple, object] = {}
        self._categories = [name for name, _ in editor_table()["categories"]]
        self.setMouseTracking(True)

    def show_effect(self, effect) -> None:
        self.effect = effect
        self._arrange()
        self.update()

    def _marks(self, item: Item) -> str:
        structure = self.state.structure
        formulas = len((structure.expression(item) or item).extras.get("solvers", ()))
        curves = len((structure.clip(item) or item).extras.get("clip", ()))
        return "  ".join(text for text in (f"fx {formulas}" if formulas else "", f"~ {curves}" if curves else "")
                         if text)

    def _tint(self, kind: str) -> QColor:
        return QColor(CURVE_COLORS[self._categories.index(actions.category(kind)) % len(CURVE_COLORS)])

    def _arrange(self) -> None:
        structure = self.state.structure
        columns = max(1, (self.width() - _GAP) // (_WIDTH + _GAP))
        heights, self.cards = [_GAP] * columns, []
        for kind in CONTAINERS:
            for container in getattr(self.effect, kind):
                pages = structure.pages(container)
                column = heights.index(min(heights))
                left, top = _GAP + column * (_WIDTH + _GAP), heights[column]
                rows = [Row(item, QRect(left, top + _HEAD + _ROW * at, _WIDTH, _ROW), label(item.type),
                            self._marks(item), self._tint(item.type)) for at, item in enumerate(pages)]
                self.cards.append(Card(container, kind, QRect(left, top, _WIDTH, _HEAD + _ROW * len(pages) + 4),
                                       self.tr("root") if container.header.get("root") else "", rows))
                heights[column] = self.cards[-1].rect.bottom() + _GAP
        self.setMinimumHeight(max(heights))

    def resizeEvent(self, event) -> None:
        if self.effect is not None:
            self._arrange()
        super().resizeEvent(event)

    def _icon(self, name: str, color: str):
        ratio = self.devicePixelRatioF()
        if (name, color, ratio) not in self._icons:
            pixmap = line_pixmap(name, color, round(_ICON * ratio))
            pixmap.setDevicePixelRatio(ratio)
            self._icons[name, color, ratio] = pixmap
        return self._icons[name, color, ratio]

    def paintEvent(self, event) -> None:
        colors, painter = current_colors(), QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(event.rect(), qcolor(colors["canvas_bg"]))
        chosen = {id(node) for node in self.state.selection}
        for card in self.cards:
            if card.rect.intersects(event.rect()):
                self._paint(painter, card, colors, chosen)
        painter.end()

    def _paint(self, painter: QPainter, card: Card, colors: dict, chosen: set[int]) -> None:
        rect, metrics = QRectF(card.rect), painter.fontMetrics()
        painter.setPen(QPen(qcolor(colors["accent" if id(card.container) in chosen else "node_border"]), 1))
        painter.setBrush(qcolor(colors["node_bg"]))
        painter.drawRoundedRect(rect, 4, 4)
        head = QRectF(rect.left(), rect.top(), rect.width(), _HEAD)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(qcolor(colors["row_hover" if self.hovered is card.container else "node_header"]))
        painter.drawRoundedRect(head.adjusted(1, 1, -1, 0), 3, 3)
        painter.drawPixmap(QPoint(card.rect.left() + _PAD, card.rect.top() + (_HEAD - _ICON) // 2),
                           self._icon(_ICONS[card.kind], colors["text_muted"]))
        painter.setPen(qcolor(colors["text_subtle"]))
        painter.drawText(head.adjusted(_PAD, 0, -_PAD, 0), _RIGHT, card.note)
        painter.setPen(qcolor(colors["text_bright"]))
        room = _WIDTH - 3 * _PAD - _ICON - metrics.horizontalAdvance(card.note)
        painter.drawText(head.adjusted(2 * _PAD + _ICON, 0, 0, 0), Qt.AlignmentFlag.AlignVCenter,
                         metrics.elidedText(card.container.name, Qt.TextElideMode.ElideRight, room))
        for row in card.rows:
            if id(row.item) in chosen or self.hovered is row.item:
                painter.fillRect(row.rect.adjusted(1, 0, -1, 0), qcolor(colors[
                    "selection" if id(row.item) in chosen else "row_hover"]))
            painter.fillRect(QRect(row.rect.left() + _PAD, row.rect.top() + 5, 3, _ROW - 10), row.tint)
            painter.setPen(qcolor(colors["text_subtle"]))
            painter.drawText(row.rect.adjusted(0, 0, -_PAD, 0), _RIGHT, row.marks)
            painter.setPen(qcolor(colors["text"]))
            room = _WIDTH - 3 * _PAD - 6 - metrics.horizontalAdvance(row.marks)
            painter.drawText(row.rect.adjusted(_PAD + 10, 0, 0, 0), Qt.AlignmentFlag.AlignVCenter,
                             metrics.elidedText(row.title, Qt.TextElideMode.ElideRight, room))

    def rect_of(self, node) -> QRect | None:
        for card in self.cards:
            if card.container is node:
                return card.rect
            if (row := next((row for row in card.rows if row.item is node), None)) is not None:
                return row.rect
        return None

    def node_at(self, point: QPoint):
        for card in self.cards:
            if card.rect.contains(point):
                return next((row.item for row in card.rows if row.rect.contains(point)), card.container)
        return None

    def mousePressEvent(self, event) -> None:
        node = self.node_at(event.position().toPoint())
        if event.button() == Qt.MouseButton.LeftButton and node is not None:
            held = event.modifiers() & Qt.KeyboardModifier.ControlModifier
            self.state.select([*self.state.selection, node] if held else [node])

    def mouseMoveEvent(self, event) -> None:
        self._hover(self.node_at(event.position().toPoint()))

    def leaveEvent(self, _event) -> None:
        self._hover(None)

    def _hover(self, node) -> None:
        if node is not self.hovered:
            self.hovered = node
            self.setToolTip(node.type if isinstance(node, Item) else "")
            self.update()


class Overview(QScrollArea):
    def __init__(self, state, parent: QWidget | None = None):
        super().__init__(parent)
        self.state = state
        self.board = Board(state, self)
        self.setWidget(self.board)
        self.setWidgetResizable(True)
        self.setFrameShape(QScrollArea.Shape.NoFrame)
        state.changed.connect(self._changed)
        state.selection_changed.connect(self._selected)
        self.board.show_effect(state.effect_of(None))

    def _effect(self):
        state, node = self.state, self.state.current
        return state.effect_of(node if node is not None and state.structure.alive(node) else None)

    def _changed(self, _reshaped: bool) -> None:
        self.board.show_effect(self._effect())

    def _selected(self) -> None:
        if (effect := self._effect()) is not self.board.effect:
            self.board.show_effect(effect)
        self.board.update()
        self.reveal()

    def reveal(self) -> None:
        if (rect := self.board.rect_of(self.state.current)) is not None:
            self.ensureVisible(rect.center().x(), rect.center().y(), 0, rect.height() // 2 + _GAP)
