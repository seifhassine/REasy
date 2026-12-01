"""See docs/internals/fchar-editor.md, Workspace."""

from __future__ import annotations

from collections import Counter
from functools import partial

from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtGui import QCursor, QKeySequence, QShortcut
from PySide6.QtWidgets import QMenu, QSplitter, QStackedWidget, QVBoxLayout, QWidget

lazy from file_handlers.bhvt.references import slot_types
lazy from file_handlers.bhvt.summaries import short_name
lazy from ui.editor_widgets import ElidedLabel, editor_strip, icon_action, styled_label, tool_button, toolbar_separator
lazy from ui.icons import line_icon
lazy from ui.styles import current_colors, set_style_role

from ui.search_popup import SearchPopup

from .. import edits
from ..document import FcharDocument
from ..format import Action, CommonData, DataList, Style, Track, read
from ..rules import list_class, rules
from .boxes import BoxView
from .entries import EntryTable
from .inspector import Inspector
from .navigator import Navigator
from .state import EditorState, Entry, Key
from .timeline import ActionTimeline

_actions: list[Action] = []


class FcharEditor(QWidget):
    modified_changed = Signal(bool)

    def __init__(self, document: FcharDocument, host, parent: QWidget | None = None):
        super().__init__(parent)
        self.document, self.handler = document, host
        self.state = state = EditorState(document, self)
        self.popup = SearchPopup(self, state.attempt)
        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.navigator = Navigator(state, self.splitter)
        self.center = QStackedWidget(self.splitter)
        self.blank = styled_label(self.tr("Choose an action or a data list"), self.center, tone="muted")
        self.blank.setAlignment(Qt.AlignmentFlag.AlignCenter)
        page = QWidget(self.center)
        column = QVBoxLayout(page)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        self.title = ElidedLabel(page)
        set_style_role(self.title, heading="panel")
        self.title.setContentsMargins(8, 4, 8, 4)
        rows = QSplitter(Qt.Orientation.Vertical, page)
        self.timeline = ActionTimeline(state, rows)
        self.boxes = BoxView(state, lambda path: None if (found := host.resolve_resource(path)) is None else
                             read(found[1], document.rsz), rows)
        rows.addWidget(self.timeline)
        rows.addWidget(self.boxes)
        rows.setSizes([420, 300])
        column.addWidget(self.title)
        column.addWidget(rows, 1)
        self.table = EntryTable(state, self.center)
        for widget in (self.blank, page, self.table):
            self.center.addWidget(widget)
        self.inspector = Inspector(state, self.popup, self.splitter)
        for widget in (self.navigator, self.center, self.inspector):
            self.splitter.addWidget(widget)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([280, 760, 360])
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
        state.page_changed.connect(self._show_page)
        state.changed.connect(self._update)
        state.selection_changed.connect(self._update)
        state.refused.connect(self._refused)
        self.navigator.menu_requested.connect(self._navigator_menu)
        self.timeline.menu_requested.connect(self._timeline_menu)
        self.table.menu_requested.connect(self._entries_menu)
        self._show_page()

    def _toolbar(self) -> QWidget:
        strip, row = editor_strip()
        stack = self.document.undo_stack
        self.undo = tool_button("undo", self.tr("Undo (Ctrl+Z)"), stack.undo)
        self.redo = tool_button("redo", self.tr("Redo (Ctrl+Y)"), stack.redo)
        self.add = tool_button("add", self.tr("Add a key, entry or action (Ins)"), self._add)
        self.duplicate = tool_button("layers", self.tr("Duplicate (Ctrl+D)"), self._duplicate)
        self.remove = tool_button("delete", self.tr("Delete (Del)"), self._delete)
        self.copy = tool_button("copy", self.tr("Copy (Ctrl+C)"), self._copy)
        self.paste = tool_button("paste", self.tr("Paste (Ctrl+V)"), self._paste)
        self.fit = tool_button("fit", self.tr("Fit the action"), self._fit)
        self.status = ElidedLabel()
        set_style_role(self.status, tone="danger")
        self.issues = tool_button("error", self.tr("Errors: the file cannot be saved until they are fixed"),
                                  self._show_problems, text="0")
        self.issues.setIcon(line_icon("error", current_colors()["danger"]))
        for widget in (self.undo, self.redo, toolbar_separator(), self.add, self.duplicate, self.remove, toolbar_separator(),
                       self.copy, self.paste, toolbar_separator(), self.fit):
            row.addWidget(widget)
        row.addWidget(self.status, 1)
        row.addWidget(self.issues)
        self.undo.setEnabled(stack.canUndo())
        self.redo.setEnabled(stack.canRedo())
        stack.canUndoChanged.connect(self.undo.setEnabled)
        stack.canRedoChanged.connect(self.redo.setEnabled)
        return strip

    def _shortcuts(self) -> None:
        stack = self.document.undo_stack
        for keys, slot in ((QKeySequence.StandardKey.Undo, stack.undo), (QKeySequence.StandardKey.Redo, stack.redo),
                           (QKeySequence.StandardKey.Copy, self._copy), (QKeySequence.StandardKey.Paste, self._paste),
                           ("Ctrl+D", self._duplicate), (QKeySequence(Qt.Key.Key_Insert), self._add)):
            QShortcut(keys, self.splitter, slot).setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        QShortcut(QKeySequence.StandardKey.Delete, self.navigator.view, lambda: self._delete(self._page_target())
                  ).setContext(Qt.ShortcutContext.WidgetShortcut)
        QShortcut(QKeySequence.StandardKey.Delete, self.table, self._delete).setContext(Qt.ShortcutContext.WidgetShortcut)

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.ShortcutOverride and event.matches(QKeySequence.StandardKey.Find) and \
                self.navigator.search.isVisibleTo(self):
            event.accept()
            self.navigator.search.setFocus()
            return True
        return super().event(event)

    def _show_page(self) -> None:
        page = self.state.page
        if isinstance(page, Action):
            self.title.setText(self.tr("Action {0}  ·  {1} frames").format(self.state.action_text(page), page.frames))
            self.timeline.set_action(page)
            self.center.setCurrentIndex(1)
        elif isinstance(page, (DataList, CommonData)):
            self.timeline.set_action(None)
            self.table.set_list(page)
            self.center.setCurrentIndex(2)
        else:
            self.timeline.set_action(None)
            self.center.setCurrentIndex(0)
        self.boxes.set_action(page if isinstance(page, Action) else None)
        self._update()

    def _target(self) -> str:
        state = self.state
        if state.keys():
            return "keys"
        if any(isinstance(item, Entry) for item in state.selection):
            return "entries"
        if any(isinstance(item, Track) for item in state.selection):
            return "track"
        return self._page_target()

    def _page_target(self) -> str:
        page = self.state.page
        return "action" if isinstance(page, Action) else "style" if isinstance(page, Style) else ""

    def _update(self) -> None:
        target = self._target()
        page = self.state.page
        self.add.setEnabled(isinstance(page, (Action, Style)) or isinstance(page, (DataList, CommonData)) and
                            bool(self._entry_classes(page)))
        self.duplicate.setEnabled(target in ("keys", "entries", "action", "style"))
        self.remove.setEnabled(target in ("keys", "entries", "track", "action", "style"))
        self.copy.setEnabled(target in ("keys", "action"))
        self.paste.setEnabled(isinstance(page, Action) and self.timeline.can_paste() or
                              isinstance(page, (Action, Style)) and bool(_actions))
        self.fit.setEnabled(isinstance(page, Action))
        if isinstance(page, Action):
            self.title.setText(self.tr("Action {0}  ·  {1} frames").format(self.state.action_text(page), page.frames))
        errors = sum(1 for problem in self.state.problems if problem.error)
        self.issues.setText(str(errors))
        self.issues.setVisible(errors > 0)

    def _add(self) -> None:
        page, state = self.state.page, self.state
        if isinstance(page, Action):
            track = next((item for item in state.selection if isinstance(item, Track)), None) or next(
                (key.track for key in state.keys()), None)
            if track is not None and track.spans:
                self._add_key(page, track, edits.class_of(track.keys, 0))
            else:
                self._pick_key_class(page, track)
        elif isinstance(page, (DataList, CommonData)) and (names := self._entry_classes(page)):
            if len(names) == 1:
                state.attempt(edits.add_entry, self.document, page, names[0])
            else:
                self.popup.pick([(short_name(name), name.rsplit(".", 1)[0], name) for name in names], QCursor.pos(),
                                self.tr("Search entry classes"), partial(edits.add_entry, self.document, page))
        elif (style := self._style()) is not None:
            state.open(state.attempt(edits.add_action, self.document, style) or page)

    def _add_key(self, action: Action, track: Track | None, type_name: str) -> None:
        old = {id(fields) for fields in edits.roots(track.keys)} if track is not None else set()
        if (track := self.state.attempt(edits.add_key, self.document, action, track, type_name, self.state.frame)):
            self.state.select([Key(track, fields) for fields in edits.roots(track.keys) if id(fields) not in old])

    def _pick_key_class(self, action: Action, track: Track | None) -> None:
        state = self.state
        used = Counter(edits.class_of(item.keys, 0) for held in state.all_actions() for item in held.tracks if item.spans)
        names = sorted(slot_types(action.data, rules(state.game)["authoring"]["key_base"]),
                       key=lambda name: (-used[name], name))
        self.popup.pick([(short_name(name), name.rsplit(".", 1)[0] + (f"   {used[name]:,}" if used[name] else ""), name)
                         for name in names], QCursor.pos(), self.tr("Search key classes"),
                        partial(self._add_key, action, track))

    def _entry_classes(self, data: DataList | CommonData) -> list[str]:
        block = data.data
        base = list_class(self.state.game, data.id) if isinstance(data, DataList) else None
        return slot_types(block, base) if base else sorted({edits.class_of(block, place)
                                                            for place in range(len(block.object_table))})

    def _style(self) -> Style | None:
        page = self.state.page
        return page if isinstance(page, Style) else self.state.style_of(page) if isinstance(page, Action) else None

    def _duplicate(self, target: str = "") -> None:
        target, state = target or self._target(), self.state
        if target == "keys":
            self.timeline.duplicate()
        elif target == "entries":
            state.attempt(edits.duplicate_entries, self.document, state.page, self.table.places())
        elif target == "action":
            state.open(state.attempt(edits.duplicate_action, self.document, self._style(), state.page) or state.page)
        elif target == "style":
            state.open(state.attempt(edits.duplicate_style, self.document, state.page) or state.page)

    def _delete(self, target: str = "") -> None:
        target, state = target or self._target(), self.state
        if target in ("keys", "track"):
            self.timeline.delete()
        elif target == "entries":
            places = set(self.table.places())
            state.select([])
            state.attempt(edits.remove_entries, self.document, state.page, places)
        elif target == "action":
            style, action = self._style(), state.page
            state.open(style)
            state.attempt(edits.replace_list, self.document, style, "actions",
                          [item for item in style.actions if item is not action], self.tr("Delete action"))
        elif target == "style" and len(self.document.model.styles) > 1:
            style = state.page
            state.open(None)
            state.attempt(edits.replace_list, self.document, self.document.model, "styles",
                          [item for item in self.document.model.styles if item is not style], self.tr("Delete style"))

    def _copy(self, target: str = "") -> None:
        target = target or self._target()
        if target == "keys":
            self.timeline.copy()
        elif target == "action":
            _actions[:] = [edits.pasted_action(self.document.rsz, self.state.page, set())]
        self._update()

    def _paste(self) -> None:
        page = self.state.page
        if isinstance(page, Action) and self.timeline.can_paste() and (self.state.keys() or not _actions or
                                                                       self.timeline.hasFocus()):
            self.timeline.paste()
        else:
            self._paste_actions()

    def _paste_actions(self) -> None:
        state = self.state
        if _actions and (style := self._style()) is not None:
            used = {action.id for action in style.actions}
            copies = [edits.pasted_action(self.document.rsz, action, used) for action in _actions]
            state.attempt(edits.replace_list, self.document, style, "actions", [*style.actions, *copies],
                          self.tr("Paste actions"))
            state.open(copies[-1])

    def _fit(self) -> None:
        self.timeline.fit()
        self.timeline.update()

    def _navigator_menu(self, item, position) -> None:
        if isinstance(item, Action):
            self.state.open(item)
        elif isinstance(item, Style):
            self.state.open(item)
        else:
            return
        menu = QMenu(self)
        if isinstance(item, Action):
            actions = self.state.style_of(item).actions
            for icon, text, step in (("arrow_up", self.tr("Move up"), -1), ("arrow_down", self.tr("Move down"), 1)):
                icon_action(menu, icon, text).triggered.connect(partial(self._move_action, item, step))
                menu.actions()[-1].setEnabled(0 <= actions.index(item) + step < len(actions))
        kind = self._page_target()
        icon_action(menu, "add", self.tr("Add action")).triggered.connect(
            lambda: self.state.open(self.state.attempt(edits.add_action, self.document, self._style()) or self.state.page))
        for icon, text, slot, enabled in (("layers", self.tr("Duplicate"), partial(self._duplicate, kind), True),
                                          ("copy", self.tr("Copy"), partial(self._copy, "action"), isinstance(item, Action)),
                                          ("paste", self.tr("Paste actions"), self._paste_actions, bool(_actions)),
                                          ("delete", self.tr("Delete"), partial(self._delete, kind), True)):
            icon_action(menu, icon, text, danger=icon == "delete").triggered.connect(slot)
            menu.actions()[-1].setEnabled(enabled)
        menu.exec(position)

    def _timeline_menu(self, item, position) -> None:
        menu = QMenu(self)
        keys, action = bool(self.state.keys()), self.timeline.action
        track = item if isinstance(item, Track) else item.track if isinstance(item, Key) else None
        if track is not None and track.spans:
            icon_action(menu, "add", self.tr("Add key at the playhead")).triggered.connect(
                partial(self._add_key, action, track, edits.class_of(track.keys, 0)))
        elif track is not None:
            icon_action(menu, "add", self.tr("Add key...")).triggered.connect(partial(self._pick_key_class, action, track))
        icon_action(menu, "add", self.tr("Add track...")).triggered.connect(partial(self._pick_key_class, action, None))
        menu.addSeparator()
        if isinstance(item, Track):
            tracks = self.timeline.action.tracks
            for icon, text, step in (("arrow_up", self.tr("Move track up"), -1), ("arrow_down", self.tr("Move track down"), 1)):
                icon_action(menu, icon, text).triggered.connect(partial(self._move_track, item, step))
                menu.actions()[-1].setEnabled(0 <= tracks.index(item) + step < len(tracks))
            icon_action(menu, "delete", self.tr("Delete track"), danger=True).triggered.connect(
                partial(self._delete_track, item))
            menu.addSeparator()
        for icon, text, slot, enabled in (("layers", self.tr("Duplicate keys"), self.timeline.duplicate, keys),
                                          ("copy", self.tr("Copy keys"), self.timeline.copy, keys),
                                          ("paste", self.tr("Paste keys at the playhead"), self.timeline.paste,
                                           self.timeline.can_paste()),
                                          ("delete", self.tr("Delete keys"), self.timeline.delete, keys)):
            icon_action(menu, icon, text, danger=icon == "delete").triggered.connect(slot)
            menu.actions()[-1].setEnabled(enabled)
        menu.exec(position)

    def _move_track(self, track: Track, step: int) -> None:
        action = self.timeline.action
        self.state.attempt(lambda: edits.replace_list(self.document, action, "tracks", edits.moved(action.tracks, track, step),
                                                      self.tr("Move track")))

    def _delete_track(self, track: Track) -> None:
        self.state.select([track])
        self.timeline.delete()

    def _move_action(self, action: Action, step: int) -> None:
        style = self.state.style_of(action)
        self.state.attempt(lambda: edits.replace_list(self.document, style, "actions", edits.moved(style.actions, action, step),
                                                      self.tr("Move action")))

    def _entries_menu(self, data, position) -> None:
        if data is None:
            return
        places = self.table.places()
        single = len(places) == 1
        menu = QMenu(self)
        for icon, text, slot, enabled in (
                ("add", self.tr("Add entry"), self._add, bool(self._entry_classes(data))),
                ("layers", self.tr("Duplicate entries"), self._duplicate, bool(places)),
                ("arrow_up", self.tr("Move up"), lambda: self._move_entry(-1), single and places[0] > 0),
                ("arrow_down", self.tr("Move down"), lambda: self._move_entry(1), single and places[0] < len(data.ids) - 1),
                ("delete", self.tr("Delete entries"), self._delete, bool(places))):
            icon_action(menu, icon, text, danger=icon == "delete").triggered.connect(slot)
            menu.actions()[-1].setEnabled(enabled)
        menu.exec(position)

    def _move_entry(self, step: int) -> None:
        place = self.table.places()[0]
        self.state.attempt(edits.move_entry, self.document, self.state.page, place, place + step)

    def _clean_changed(self, clean: bool) -> None:
        self.modified_changed.emit(not clean)

    def _refused(self, text: str) -> None:
        self.status.setText(text)
        self._clear.start()

    def _show_problems(self) -> None:
        problems = [problem for problem in self.state.problems if problem.error]
        if problems:
            self._refused("; ".join(problem.text for problem in problems[:3]))
