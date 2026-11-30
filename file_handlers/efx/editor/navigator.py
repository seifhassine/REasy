"""See docs/internals/efx-editor.md, Workspace."""

from __future__ import annotations

from PySide6.QtCore import QItemSelectionModel, QModelIndex, Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QHeaderView, QLineEdit, QMenu, QTabWidget, QTreeView, QTreeWidget,
                               QTreeWidgetItem, QVBoxLayout, QWidget)

lazy from ui.editor_widgets import icon_action, search_field
lazy from ui.icons import line_icon
lazy from ui.styles import current_colors, qcolor

from ui.outline_model import OutlineModel
from ui.search_popup import below

from .. import edits
from ..model import Container, Group, Item, Parameter
from ..schema import label
from ..structure import CONTAINERS, Section
from ..validation import ERROR
from . import actions

_SELECT = QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows
_ICONS = {"settings": "wand", "parameters": "variable", "bindings": "link", "emitters": "layers", "actions": "play",
          "fields": "globe", "groups": "folder"}
_FOUND = 400


class Outline(OutlineModel):
    def __init__(self, state, parent=None):
        super().__init__(state, parent)
        self.state = state
        self.found: list | None = None

    def children_of(self, item) -> list:
        structure = self.state.structure
        if item is self.state:
            return self.found if self.found is not None else structure.children(None)
        return [] if self.found is not None else structure.children(item)

    def owner_of(self, item):
        structure = self.state.structure
        if self.found is not None or not structure.alive(item):
            return self.state if self.found is not None else None
        return structure.owner(item) or self.state

    def title(self, item) -> str:
        if isinstance(item, Section):
            return {"settings": self.tr("Effect"), "parameters": self.tr("Parameters"),
                    "bindings": self.tr("Bindings"), "emitters": self.tr("Emitters"), "actions": self.tr("Actions"),
                    "fields": self.tr("Fields"), "groups": self.tr("Groups")}[item.kind]
        return label(item.type) if isinstance(item, Item) else item.name

    def note(self, item) -> str:
        structure, rules = self.state.structure, self.state.rules
        if isinstance(item, Section):
            return "" if item.kind == "settings" else str(len(structure.rows(item)))
        if isinstance(item, Item):
            formulas = len((structure.expression(item) or item).extras.get("solvers", ()))
            curves = len((structure.clip(item) or item).extras.get("clip", ()))
            return "  ".join(text for text in (self.tr("{0} fx").format(formulas) if formulas else "",
                                               self.tr("{0} curves").format(curves) if curves else "") if text)
        if isinstance(item, Container):
            return self.tr("root") if item.header.get("root") else str(len(structure.pages(item)))
        if isinstance(item, Group):
            return str(len(item.children))
        kinds = rules.enums["via.effect.BindingType" if structure.parent[id(item)].kind == "bindings" else
                            "via.effect.detail.ExternType"]
        return next((member["name"] for member in kinds if member["value"] == item.values["type"]), "")

    def icon(self, item) -> str:
        if isinstance(item, Section):
            return _ICONS[item.kind]
        if isinstance(item, Item):
            return "component"
        if isinstance(item, Container):
            return {"emitters": "dice", "actions": "play", "fields": "globe"}[self.state.structure.kind_of(item)]
        return "folder" if isinstance(item, Group) else "variable"

    def display(self, item, row: int, column: int, role: int):
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
            return self.title(item) if column == 0 else self.note(item)
        if role == Qt.ItemDataRole.DecorationRole and column == 0:
            return line_icon(self.icon(item))
        if role == Qt.ItemDataRole.ForegroundRole and column == 1:
            return qcolor(current_colors()["text_subtle"])
        if role == Qt.ItemDataRole.ToolTipRole and isinstance(item, Item):
            return item.type
        return None

    def rename(self, item, name: str | None) -> bool:
        if not isinstance(item, (Container, Group, Parameter)):
            return False
        if name is None:
            return True
        state = self.state
        section = state.structure.parent[id(item)]
        if section.kind == "parameters":
            state.attempt(edits.rename_parameter, state.document, section.effect, item, name)
        else:
            state.attempt(edits.rename, state.document, item, name)
        return True


class Navigator(QTabWidget):
    checked = Signal(int)

    def __init__(self, state, popup, parent: QWidget | None = None):
        super().__init__(parent)
        self.state, self.popup, self._syncing = state, popup, False
        self.setDocumentMode(True)
        self.search = search_field(QLineEdit(self))
        self.search.setPlaceholderText(self.tr("Filter by name or item type"))
        self.tree = QTreeView(self)
        self.outline = Outline(state, self.tree)
        self.tree.setModel(self.outline)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tree.setEditTriggers(QAbstractItemView.EditTrigger.EditKeyPressed |
                                  QAbstractItemView.EditTrigger.SelectedClicked)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.setUniformRowHeights(True)
        self.tree.setHeaderHidden(True)
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        page = QWidget(self)
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 4, 0, 0)
        column.setSpacing(4)
        column.addWidget(self.search)
        column.addWidget(self.tree, 1)
        self.addTab(page, self.tr("Outline"))
        self.issues = QTreeWidget(self)
        self.issues.setHeaderHidden(True)
        self.issues.setRootIsDecorated(False)
        self.addTab(self.issues, self.tr("Problems"))
        self._problems: list = []
        self.search.textChanged.connect(self._filter)
        self.tree.selectionModel().selectionChanged.connect(self._picked)
        self.tree.customContextMenuRequested.connect(self._menu)
        self.issues.itemClicked.connect(self._open_problem)
        state.changed.connect(self._changed)
        state.selection_changed.connect(self._select)
        self._expand()
        self._check()

    def _expand(self) -> None:
        for section in self.state.structure.children(None):
            if section.kind in CONTAINERS or section.kind == "parameters":
                self.tree.expand(self.outline.index_of(section))

    def _filter(self, text: str) -> None:
        words, structure = text.casefold().split(), self.state.structure
        found = None
        if words:
            rows = [row for effect in structure.effects for section in structure.sections(effect)
                    for row in structure.rows(section)]
            rows += [item for row in rows if isinstance(row, Container) for item in structure.pages(row)]
            found = [row for row in rows if all(word in f"{self.outline.title(row)} {getattr(row, 'type', '')}"
                                                .casefold() for word in words)][:_FOUND]
        self.outline.found = found
        self.outline.reset(self.state)
        if found is None:
            self._expand()
        self._select()

    def _changed(self, reshaped: bool) -> None:
        if reshaped:
            open_rows = [self.outline.item(index) for index in self._open()]
            if self.outline.found is not None:
                return self._filter(self.search.text())
            self.outline.reset(self.state)
            for row in open_rows:
                self.tree.expand(self.outline.index_of(row))
            self._select()
        else:
            self.tree.viewport().update()
        self._check()

    def _open(self) -> list[QModelIndex]:
        out, pending = [], [QModelIndex()]
        while pending:
            parent = pending.pop()
            for row in range(self.outline.rowCount(parent)):
                index = self.outline.index(row, 0, parent)
                if self.tree.isExpanded(index):
                    out.append(index)
                    pending.append(index)
        return out

    def _picked(self) -> None:
        if not self._syncing:
            rows = self.tree.selectionModel().selectedRows()
            self.state.select([self.outline.item(index) for index in rows])

    def _select(self) -> None:
        self._syncing = True
        selection = self.tree.selectionModel()
        selection.clearSelection()
        for item in self.state.selection:
            index = self.outline.index_of(item)
            if index.isValid():
                selection.select(index, _SELECT)
                self.tree.scrollTo(index)
        self._syncing = False

    def _menu(self, point) -> None:
        state, node = self.state, self.outline.item(self.tree.indexAt(point))
        if node is state:
            return
        menu, kind = QMenu(self), actions.add_kind(node)
        if kind == "item":
            container = state.container_of(node)
            icon_action(menu, "add", self.tr("Add item...")).triggered.connect(
                lambda: self.pick_item(container, self.tree.viewport().mapToGlobal(point)))
        elif kind:
            icon_action(menu, "add", self.tr("Add")).triggered.connect(lambda: actions.add(state, node))
        if isinstance(node, Container):
            icon_action(menu, "copy", self.tr("Duplicate")).triggered.connect(
                lambda: actions.duplicate(state, state.selection))
            for by, icon, text in ((-1, "arrow_up", self.tr("Move up")), (1, "arrow_down", self.tr("Move down"))):
                icon_action(menu, icon, text).setEnabled(actions.can_move(state, node, by))
                menu.actions()[-1].triggered.connect(lambda _checked=False, by=by: actions.move(state, node, by))
        if isinstance(node, (Container, Item)):
            icon_action(menu, "copy", self.tr("Copy")).triggered.connect(lambda: actions.copy(state, state.selection))
            icon_action(menu, "paste", self.tr("Paste")).triggered.connect(lambda: actions.paste(state, node))
        if actions.removable([node]):
            menu.addSeparator()
            icon_action(menu, "delete", self.tr("Remove"), danger=True).triggered.connect(
                lambda: actions.remove(state, state.selection))
        if menu.actions():
            menu.exec(self.tree.viewport().mapToGlobal(point))
        menu.deleteLater()

    def pick_item(self, container: Container, at=None) -> None:
        self.popup.pick(actions.item_entries(self.state, container), at or below(self.tree),
                        self.tr("Add an item to {0}").format(container.name),
                        lambda kind: actions.add_item(self.state, container, kind))

    def _check(self) -> None:
        self._problems = self.state.problems
        self.issues.clear()
        colors = current_colors()
        for problem in self._problems:
            row = QTreeWidgetItem([problem.text])
            row.setIcon(0, line_icon(*(("error", colors["danger"]) if problem.level == ERROR else
                                       ("warning", colors["warning"]))))
            row.setToolTip(0, problem.text)
            self.issues.addTopLevelItem(row)
        self.setTabText(1, self.tr("Problems ({0})").format(len(self._problems)) if self._problems else
                        self.tr("Problems"))
        self.checked.emit(self.state.errors)

    def _open_problem(self, row: QTreeWidgetItem) -> None:
        target = self._problems[self.issues.indexOfTopLevelItem(row)].target
        if self.state.structure.alive(target):
            self.search.clear()
            self.setCurrentIndex(0)
            self.state.select([target])
