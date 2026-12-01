"""See docs/internals/fchar-editor.md, Workspace."""

from __future__ import annotations

from PySide6.QtCore import QItemSelectionModel, Qt, Signal
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QLineEdit, QTreeView, QVBoxLayout, QWidget

lazy from ui.editor_widgets import search_field

from ui.outline_model import OutlineModel

from ..format import Action, CommonData, DataList, Style
from .state import PERSONAL, RESOURCES, EditorState


class Section:
    def __init__(self, title: str):
        self.title = title


class Outline(OutlineModel):
    def __init__(self, state: EditorState, parent=None):
        self.state, self.filter = state, ""
        self.top, self.data_section = Section(""), Section(self.tr("Data lists"))
        super().__init__(self.top, parent)

    def children_of(self, item) -> list:
        model = self.state.model
        if item is self.top:
            return [model] if isinstance(model, CommonData) else [*model.styles, self.data_section, RESOURCES, PERSONAL]
        if isinstance(item, Style):
            text = self.filter.casefold()
            return [action for action in item.actions if text in self.state.action_text(action).casefold()]
        if item is self.data_section:
            return list(self.state.model.data)
        return []

    def owner_of(self, item):
        if isinstance(item, Action):
            return self.state.style_of(item)
        if isinstance(item, DataList):
            return self.data_section
        return None if item is self.top else self.top

    def headerData(self, section: int, orientation, role: int = Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return (self.tr("Name"), "")[section]
        return None

    def display(self, item, row: int, column: int, role: int):
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if isinstance(item, CommonData):
            return (self.tr("Common data"), self.tr("{0} entries").format(len(item.ids)))[column]
        if isinstance(item, Style):
            return (self.tr("Style {0}").format(item.id), self.tr("{0} actions").format(len(item.actions)))[column]
        if isinstance(item, Action):
            return (self.state.action_text(item), self.tr("{0} frames").format(item.frames))[column]
        if isinstance(item, DataList):
            return (self.state.list_text(item.id), str(len(item.ids)))[column]
        if item == RESOURCES:
            return (self.tr("Resources"), str(len(self.state.model.resources)))[column]
        if item == PERSONAL:
            return (self.tr("Fighter"), "")[column]
        return (item.title, "")[column]


class Navigator(QWidget):
    menu_requested = Signal(object, object)

    def __init__(self, state: EditorState, parent: QWidget | None = None):
        super().__init__(parent)
        self.state = state
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        self.search = search_field(QLineEdit(self))
        self.search.setPlaceholderText(self.tr("Filter actions by id or name"))
        self.search.textChanged.connect(self._filter)
        self.view = QTreeView(self)
        self.view.setUniformRowHeights(True)
        self.view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.outline = Outline(state, self.view)
        self.view.setModel(self.outline)
        header = self.view.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        column.addWidget(self.search)
        column.addWidget(self.view, 1)
        self.view.selectionModel().currentChanged.connect(self._current)
        self.view.customContextMenuRequested.connect(self._menu)
        state.changed.connect(self._rebuild)
        state.page_changed.connect(self._show_page)
        self._rebuild()
        if isinstance(state.model, CommonData):
            self.search.hide()
        else:
            self.view.expand(self.outline.index_of(state.model.styles[0]))

    def _filter(self, text: str) -> None:
        self.outline.filter = text
        self._rebuild()
        if text:
            self.view.expandAll()

    def _rebuild(self) -> None:
        expanded = [row.item for row in self._expanded_rows()]
        self.outline.reset(self.outline.top)
        for item in expanded:
            self.view.expand(self.outline.index_of(item))
        self._show_page()

    def _expanded_rows(self) -> list:
        rows, outline = [], self.outline
        for item in outline.children_of(outline.top):
            index = outline.index_of(item)
            if index.isValid() and self.view.isExpanded(index):
                rows.append(index.internalPointer())
        return rows

    def _show_page(self) -> None:
        index = self.outline.index_of(self.state.page) if self.state.page is not None else None
        if index is not None and index.isValid():
            self.view.selectionModel().setCurrentIndex(
                index, QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows)
            self.view.scrollTo(index)

    def _current(self, index, _previous) -> None:
        item = self.outline.item(index) if index.isValid() else None
        if isinstance(item, (Action, DataList, Style, CommonData)) or item in (PERSONAL, RESOURCES):
            self.state.open(item)

    def _menu(self, position) -> None:
        index = self.view.indexAt(position)
        if index.isValid():
            self.menu_requested.emit(self.outline.item(index), self.view.viewport().mapToGlobal(position))
