"""See docs/internals/efx-editor.md, Workspace."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QSplitter, QVBoxLayout, QWidget

lazy from ui.editor_widgets import ElidedLabel, editor_strip, tool_button, toolbar_separator
lazy from ui.icons import line_icon
lazy from ui.styles import current_colors, set_style_role

from ui.search_popup import SearchPopup, below

from ..document import EfxDocument
from ..model import Container, Item
from ..structure import Section
from . import actions
from .inspector import Inspector
from .library import Library
from .navigator import Navigator
from .state import EditorState
from .workbench import Workbench


class EfxEditor(QWidget):
    modified_changed = Signal(bool)

    def __init__(self, document: EfxDocument, host, parent: QWidget | None = None):
        super().__init__(parent)
        self.document, self.handler = document, host
        self.state = state = EditorState(document, Library(host), self)
        self.popup = SearchPopup(self, state.attempt)
        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.navigator = Navigator(state, self.popup, self.splitter)
        self.workbench = Workbench(state, self.splitter)
        self.inspector = Inspector(state, self.popup, self.navigator.pick_item, self.splitter)
        for widget in (self.navigator, self.workbench, self.inspector):
            self.splitter.addWidget(widget)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([280, 600, 480])
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._toolbar())
        layout.addWidget(self.splitter, 1)
        self._clear = QTimer(self)
        self._clear.setSingleShot(True)
        self._clear.setInterval(8000)
        self._clear.timeout.connect(self.status.clear)
        self._shortcuts()
        document.undo_stack.cleanChanged.connect(self._clean_changed)
        for signal in (state.changed, state.selection_changed):
            signal.connect(self._update)
        state.refused.connect(self._refused)
        self.navigator.checked.connect(self._checked)
        self._checked(state.errors)
        self._update()

    def _toolbar(self) -> QWidget:
        strip, row = editor_strip()
        stack, state = self.document.undo_stack, self.state
        self.undo = tool_button("undo", self.tr("Undo (Ctrl+Z)"), stack.undo)
        self.redo = tool_button("redo", self.tr("Redo (Ctrl+Y)"), stack.redo)
        self.add = tool_button("add", self.tr("Add to the selected part of the outline"), self._add,
                               text=self.tr("Add"))
        self.remove = tool_button("delete", self.tr("Remove (Del)"), lambda: actions.remove(state, state.selection))
        self.copy = tool_button("copy", self.tr("Copy (Ctrl+C)"), lambda: actions.copy(state, state.selection))
        self.paste = tool_button("paste", self.tr("Paste (Ctrl+V)"), lambda: actions.paste(state, state.current))
        self.find = tool_button("search", self.tr("Find in the outline (Ctrl+F)"), self._find)
        self.status = ElidedLabel()
        set_style_role(self.status, tone="danger")
        self.issues = tool_button("error", self.tr("Errors: the file cannot be saved until they are fixed"),
                                  lambda: self.navigator.setCurrentIndex(1), text="0")
        self.issues.setIcon(line_icon("error", current_colors()["danger"]))
        for widget in (self.undo, self.redo, toolbar_separator(), self.add, self.remove, toolbar_separator(),
                       self.copy, self.paste, toolbar_separator(), self.find):
            row.addWidget(widget)
        row.addWidget(self.status, 1)
        row.addWidget(self.issues)
        self.undo.setEnabled(stack.canUndo())
        self.redo.setEnabled(stack.canRedo())
        stack.canUndoChanged.connect(self.undo.setEnabled)
        stack.canRedoChanged.connect(self.redo.setEnabled)
        return strip

    def _shortcuts(self) -> None:
        stack, state = self.document.undo_stack, self.state
        for keys, slot in ((QKeySequence.StandardKey.Undo, stack.undo), (QKeySequence.StandardKey.Redo, stack.redo),
                           (QKeySequence.StandardKey.Find, self._find)):
            QShortcut(keys, self, slot).setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        tree = self.navigator.tree
        for keys, slot in ((QKeySequence.StandardKey.Delete, lambda: actions.remove(state, state.selection)),
                           (QKeySequence.StandardKey.Copy, lambda: actions.copy(state, state.selection)),
                           (QKeySequence.StandardKey.Paste, lambda: actions.paste(state, state.current)),
                           ("Ctrl+D", lambda: actions.duplicate(state, state.selection))):
            QShortcut(keys, tree, slot).setContext(Qt.ShortcutContext.WidgetShortcut)

    def _update(self) -> None:
        state = self.state
        node = state.current
        self.add.setEnabled(actions.add_kind(node) is not None)
        self.remove.setEnabled(bool(actions.removable(state.selection)))
        self.copy.setEnabled(any(isinstance(row, (Container, Item)) for row in state.selection))
        self.paste.setEnabled(node is not None)

    def _add(self) -> None:
        node = self.state.current
        if isinstance(node, Section):
            actions.add(self.state, node)
        elif (container := self.state.container_of(node)) is not None:
            self.navigator.pick_item(container, below(self.add))

    def _find(self) -> None:
        self.navigator.setCurrentIndex(0)
        self.navigator.search.setFocus()
        self.navigator.search.selectAll()

    def _clean_changed(self, clean: bool) -> None:
        self.modified_changed.emit(not clean)

    def _refused(self, text: str) -> None:
        self.status.setText(text)
        self._clear.start()

    def _checked(self, errors: int) -> None:
        self.issues.setText(str(errors))
        self.issues.setVisible(errors > 0)

    def cleanup(self) -> None:
        self.workbench.timeline.cleanup()
        self.workbench.stage.cleanup()
