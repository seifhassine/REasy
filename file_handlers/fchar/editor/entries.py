"""See docs/internals/fchar-editor.md, Data lists."""

from __future__ import annotations

import uuid

from PySide6.QtCore import QAbstractTableModel, QItemSelectionModel, QModelIndex, Qt, Signal
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTableView

lazy from file_handlers.bhvt.summaries import short_name

from .. import edits
from ..format import CommonData, DataList
from .state import EditorState, Entry


class EntryModel(QAbstractTableModel):
    def __init__(self, state: EditorState, parent=None):
        super().__init__(parent)
        self.state, self.data_list = state, None

    def set_list(self, data: DataList | CommonData | None) -> None:
        self.beginResetModel()
        self.data_list = data
        self.endResetModel()

    def columns(self) -> list[str]:
        common = isinstance(self.data_list, CommonData)
        return [self.tr("#"), self.tr("Id"), *([self.tr("GUID")] if common else []), self.tr("Class"), self.tr("Values")]

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() or self.data_list is None else len(self.data_list.ids)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.columns())

    def headerData(self, section: int, orientation, role: int = Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return self.columns()[section]
        return None

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if role != Qt.ItemDataRole.DisplayRole or not index.isValid():
            return None
        data, row = self.data_list, index.row()
        name = self.columns()[index.column()]
        if name == self.tr("#"):
            return row
        if name == self.tr("Id"):
            return data.ids[row]
        if name == self.tr("GUID"):
            return str(uuid.UUID(bytes_le=data.guids[row]))
        if name == self.tr("Class"):
            return short_name(edits.class_of(data.data, row))
        return self.state.object_summary(data.data, row, 4)


class EntryTable(QTableView):
    menu_requested = Signal(object, object)

    def __init__(self, state: EditorState, parent=None):
        super().__init__(parent)
        self.state, self._loading = state, False
        self.entries = EntryModel(state, self)
        self.setModel(self.entries)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.verticalHeader().hide()
        self.horizontalHeader().setStretchLastSection(True)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.selectionModel().selectionChanged.connect(self._selected)
        self.customContextMenuRequested.connect(self._menu)
        state.changed.connect(self._reload)
        state.selection_changed.connect(self._show_selection)

    def set_list(self, data: DataList | CommonData | None) -> None:
        self.entries.set_list(data)
        self.resizeColumnsToContents()

    def _reload(self) -> None:
        data = self.entries.data_list
        if data is None:
            return
        chosen = [item.fields for item in self.state.selection if isinstance(item, Entry) and item.data is data]
        self.entries.set_list(data)
        roots = edits.roots(data.data)
        self._loading = True
        for fields in chosen:
            row = next(place for place, held in enumerate(roots) if held is fields)
            self.selectionModel().select(self.entries.index(row, 0), QItemSelectionModel.SelectionFlag.Select |
                                         QItemSelectionModel.SelectionFlag.Rows)
        self._loading = False

    def _show_selection(self) -> None:
        data = self.entries.data_list
        chosen = [item.fields for item in self.state.selection if isinstance(item, Entry) and item.data is data]
        if data is None or [edits.roots(data.data)[row] for row in self.places()] == chosen:
            return
        self._loading = True
        self.clearSelection()
        roots = edits.roots(data.data)
        for fields in chosen:
            row = next(place for place, held in enumerate(roots) if held is fields)
            self.selectionModel().select(self.entries.index(row, 0), QItemSelectionModel.SelectionFlag.Select |
                                         QItemSelectionModel.SelectionFlag.Rows)
            self.scrollTo(self.entries.index(row, 0))
        self._loading = False

    def places(self) -> list[int]:
        return sorted({index.row() for index in self.selectionModel().selectedRows()})

    def _selected(self) -> None:
        data = self.entries.data_list
        if data is not None and not self._loading:
            roots = edits.roots(data.data)
            self.state.select([Entry(data, roots[row]) for row in self.places()])

    def _menu(self, position) -> None:
        self.menu_requested.emit(self.entries.data_list, self.viewport().mapToGlobal(position))
