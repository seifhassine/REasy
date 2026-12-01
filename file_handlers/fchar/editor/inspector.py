"""See docs/internals/fchar-editor.md, Inspector."""

from __future__ import annotations

import uuid
from functools import partial

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QApplication, QFormLayout, QLabel, QLineEdit, QPushButton, QScrollArea, QSpinBox,
                               QVBoxLayout, QWidget)

lazy from file_handlers.bhvt.editor.object_form import ObjectForm
lazy from file_handlers.bhvt.summaries import short_name
lazy from ui.editor_widgets import pane_header, styled_label
lazy from ui.styles import set_style_role

from .. import edits
from ..format import NONE, Action, CommonData, DataList, Fighter, Style, Track
from ..references import entry_place, references_of, users
from ..rules import track_names
from .state import PERSONAL, RESOURCES, EditorState, Entry, Key


def _focusable(body: QWidget | None) -> list[QWidget]:
    return [] if body is None else [widget for widget in body.findChildren(QWidget)
                                    if widget.focusPolicy() & Qt.FocusPolicy.TabFocus]


class Inspector(QScrollArea):
    def __init__(self, state: EditorState, popup, parent: QWidget | None = None):
        super().__init__(parent)
        self.state, self.popup = state, popup
        self.expanded: set = set()
        self.forms: list[ObjectForm] = []
        self.inputs: list = []
        self._shown: tuple = ()
        self._scroll = 0
        self._restore = QTimer(self)
        self._restore.setSingleShot(True)
        self._restore.timeout.connect(self._scrolled)
        self.setWidgetResizable(True)
        self.setMinimumWidth(320)
        state.selection_changed.connect(self.rebuild)
        state.page_changed.connect(self.rebuild)
        state.changed.connect(self._changed)
        self.rebuild()

    def _scrolled(self) -> None:
        self.verticalScrollBar().setValue(self._scroll)

    def _subject(self) -> tuple:
        state = self.state
        if len(state.selection) == 1:
            return ("item", state.selection[0])
        if state.selection:
            return ("many", len(state.selection))
        return ("page", state.page)

    def _changed(self) -> None:
        if self.state.reshaped or self._subject() != self._shown or self._shown[1] == RESOURCES or \
                self._dynamic() != self._links:
            self.rebuild()
            return
        for form in self.forms:
            form.refresh()
        for refresh in self.inputs:
            refresh()

    def _dynamic(self) -> dict:
        subject = self._shown[1]
        if isinstance(subject, Key):
            return {"keys": len(subject.track.spans),
                    "references": self._reference_links(subject.track.keys, subject.place)}
        if isinstance(subject, Track):
            return {"keys": len(subject.spans)}
        if isinstance(subject, Entry):
            return {"references": self._reference_links(subject.data.data, subject.place),
                    "users": self._user_links(subject.data, subject.data.ids[subject.place])
                    if isinstance(subject.data, DataList) else []}
        if isinstance(subject, (Action, Style)):
            return {"references": self._reference_links(subject.data, 0)}
        if subject == PERSONAL:
            return {"references": self._reference_links(self.state.model.personal, 0)}
        return {}

    def rebuild(self) -> None:
        same, held = self._subject() == self._shown, _focusable(self.widget())
        focused = held.index(QApplication.focusWidget()) if same and QApplication.focusWidget() in held else None
        self._scroll = self.verticalScrollBar().value() if same else 0
        self._shown = self._subject()
        self._links = self._dynamic()
        body = QWidget(self)
        column = QVBoxLayout(body)
        column.setContentsMargins(8, 6, 8, 8)
        column.setSpacing(6)
        self.forms, self.inputs = [], []
        kind, subject = self._shown
        if kind == "many":
            column.addWidget(styled_label(self.tr("{0} items selected").format(subject), body, tone="muted"))
        elif isinstance(subject, Key):
            self._key(column, body, subject)
        elif isinstance(subject, Entry):
            self._entry(column, body, subject)
        elif isinstance(subject, Track):
            self._track_row(column, body, subject)
        elif isinstance(subject, Action):
            self._action(column, body, subject)
        elif isinstance(subject, Style):
            self._style(column, body, subject)
        elif subject == PERSONAL:
            self._fighter(column, body)
        elif subject == RESOURCES:
            self._resources(column, body)
        elif isinstance(subject, (DataList, CommonData)):
            column.addWidget(pane_header(self.tr("{0} entries").format(len(subject.ids))))
        column.addStretch(1)
        old = self.takeWidget()
        self.setWidget(body)
        if old is not None:
            old.deleteLater()
        if focused is not None and focused < len(held := _focusable(body)):
            held[focused].setFocus()
        self._restore.start()

    def _form(self, column: QVBoxLayout, body: QWidget, title: str) -> QFormLayout:
        column.addWidget(pane_header(title))
        holder = QWidget(body)
        form = QFormLayout(holder)
        form.setContentsMargins(0, 0, 0, 0)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        column.addWidget(holder)
        return form

    def _object(self, column: QVBoxLayout, body: QWidget, block, place: int, title: str) -> None:
        column.addWidget(pane_header(title))
        form = ObjectForm.of(self.state, self.popup, self.expanded, block, block.object_table[place], body)
        self.forms.append(form)
        column.addWidget(form)
        if self._links.get("references"):
            column.addWidget(pane_header(self.tr("References")))
        for text, target in self._links.get("references", []):
            self._link(column, body, text, None if target is None else partial(self._go, *target))

    def _link(self, column: QVBoxLayout, body: QWidget, text: str, slot) -> None:
        button = QPushButton(text, body)
        set_style_role(button, compact=True)
        button.setEnabled(slot is not None)
        if slot is not None:
            button.clicked.connect(slot)
        column.addWidget(button)

    def _reference_links(self, block, place: int) -> list[tuple[str, tuple | None]]:
        state, model, links = self.state, self.state.model, []
        if not isinstance(model, Fighter):
            return links
        style = state.style_of(state.page) if isinstance(state.page, Action) else None
        for reference in references_of(state.game, block, place):
            for value in reference.values:
                if reference.list_id is None:
                    action = next((item for item in style.actions if item.id == value), None) if style else None
                    links.append((self.tr("{0}: action {1}").format(
                        reference.field, value if action is None else state.action_text(action)),
                                  None if action is None else (action, None, 0)))
                    continue
                data = next((item for item in model.data if item.id == reference.list_id), None)
                held = None if data is None else entry_place(data, value)
                text = self.tr("{0}: {1} #{2}").format(reference.field, state.list_text(reference.list_id), value)
                links.append((text, (data, held)) if held is not None else
                             (self.tr("{0} (not in this file)").format(text), None))
        return links

    def _user_links(self, data: DataList, entry_id: int) -> list[tuple[str, tuple]]:
        links = []
        for action, track, place in users(self.state.game, self.state.model, data.id, entry_id):
            text = self.tr("Action {0}").format(self.state.action_text(action))
            if track is not None:
                start, end = track.spans[place]
                text = self.tr("{0} · {1} {2}-{3}").format(text, short_name(edits.class_of(track.keys, place)),
                                                           start, end)
            links.append((text, (action, track, place)))
        return links

    def _go(self, target, *rest) -> None:
        if isinstance(target, DataList):
            self.state.open(target)
            self.state.select([Entry(target, edits.roots(target.data)[rest[0]])])
            return
        track, place = rest
        self.state.open(target)
        if track is not None:
            self.state.select([Key(track, edits.roots(track.keys)[place])])

    def _users(self, column: QVBoxLayout, body: QWidget) -> None:
        column.addWidget(pane_header(self.tr("Used by {0}").format(len(self._links["users"]))))
        for text, target in self._links["users"]:
            self._link(column, body, text, partial(self._go, *target))

    def _number(self, form: QFormLayout, text: str, read, write, low: int = 0, high: int = 2**31 - 1) -> QSpinBox:
        box = QSpinBox(form.parentWidget())
        box.setRange(low, high)
        box.setValue(read())
        box.setKeyboardTracking(False)

        def changed(value: int) -> None:
            if value != read():
                self.state.attempt(write, value)
                if box.value() != read():
                    box.setValue(read())

        box.valueChanged.connect(changed)
        self.inputs.append(lambda: box.value() != read() and box.setValue(read()))
        form.addRow(text, box)
        return box

    def _text(self, form: QFormLayout, text: str, read, write) -> QLineEdit:
        edit = QLineEdit(read(), form.parentWidget())
        def finished() -> None:
            if edit.text() != read():
                self.state.attempt(write, edit.text())
                if edit.text() != read():
                    edit.setText(read())

        edit.editingFinished.connect(finished)
        self.inputs.append(lambda: edit.hasFocus() or edit.text() == read() or edit.setText(read()))
        form.addRow(text, edit)
        return edit

    def _set(self, target, text: str, field: str, value) -> None:
        edits.set_values(self.state.document, target, text, **{field: value})

    def _signed(self, value: int) -> int:
        return -1 if value == NONE else value

    def _action(self, column: QVBoxLayout, body: QWidget, action: Action) -> None:
        form = self._form(column, body, self.tr("Action"))
        self._number(form, self.tr("Id"), lambda: action.id, partial(self._set, action, self.tr("Set action id"), "id"))
        self._number(form, self.tr("Frames"), lambda: action.frames,
                     partial(self._set, action, self.tr("Set frames"), "frames"))
        self._number(form, self.tr("Reference action"), lambda: self._signed(action.ref),
                     lambda value: self._set(action, self.tr("Set reference action"), "ref", NONE if value < 0 else value),
                     -1)
        self._object(column, body, action.data, 0, short_name("CharacterAsset.Action"))

    def _track_row(self, column: QVBoxLayout, body: QWidget, track: Track) -> QFormLayout:
        form = self._form(column, body, self.tr("Track"))
        names = track_names(self.state.game)
        read = lambda: names.get(track.kind, f"#{track.kind:08x}" if track.kind else "")
        edit = self._text(form, self.tr("Name"), read, lambda text: edits.set_track_name(self.state.document, track, text))
        edit.setPlaceholderText(self.tr("No name"))
        edit.setToolTip(self.tr("The game stores the name's murmur3 hash"))
        form.addRow(self.tr("Keys"), QLabel(str(len(track.spans)), form.parentWidget()))
        return form

    def _key(self, column: QVBoxLayout, body: QWidget, key: Key) -> None:
        form = self._track_row(column, body, key.track)
        span = lambda index: key.track.spans[key.place][index]

        def frames(index: int, value: int) -> None:
            start, end = key.track.spans[key.place]
            edits.set_spans(self.state.document, [(key.track, {key.place: (value, end) if index == 0 else (start, value)})],
                            self.tr("Set key frames"))

        self._number(form, self.tr("Start frame"), partial(span, 0), partial(frames, 0))
        self._number(form, self.tr("End frame"), partial(span, 1), partial(frames, 1))
        self._object(column, body, key.track.keys, key.place, short_name(edits.class_of(key.track.keys, key.place)))

    def _entry(self, column: QVBoxLayout, body: QWidget, entry: Entry) -> None:
        data = entry.data
        form = self._form(column, body, self.tr("Entry"))

        def set_id(value: int) -> None:
            ids = list(data.ids)
            ids[entry.place] = value
            self._set(data, self.tr("Set entry id"), "ids", ids)

        self._number(form, self.tr("Id"), lambda: data.ids[entry.place], set_id)
        if isinstance(data, CommonData):
            def set_guid(text: str) -> None:
                guids = list(data.guids)
                guids[entry.place] = uuid.UUID(text).bytes_le
                self._set(data, self.tr("Set entry GUID"), "guids", guids)

            self._text(form, self.tr("GUID"), lambda: str(uuid.UUID(bytes_le=data.guids[entry.place])),
                       lambda text: self.state.attempt(set_guid, text) if _is_guid(text) else
                       self.state.refused.emit(self.tr("Not a GUID")))
        self._object(column, body, data.data, entry.place, short_name(edits.class_of(data.data, entry.place)))
        if isinstance(data, DataList):
            self._users(column, body)

    def _style(self, column: QVBoxLayout, body: QWidget, style: Style) -> None:
        form = self._form(column, body, self.tr("Style"))
        self._number(form, self.tr("Id"), lambda: style.id, partial(self._set, style, self.tr("Set style id"), "id"))
        self._number(form, self.tr("Parent style"), lambda: self._signed(style.parent),
                     lambda value: self._set(style, self.tr("Set parent style"), "parent", NONE if value < 0 else value),
                     -1)
        self._object(column, body, style.data, 0, short_name("CharacterAsset.StyleData"))

    def _fighter(self, column: QVBoxLayout, body: QWidget) -> None:
        model = self.state.model
        form = self._form(column, body, self.tr("Fighter"))
        edit = self._text(form, self.tr("Parent file"), lambda: model.parent,
                          lambda text: self._set(model, self.tr("Set parent file"), "parent", text))
        edit.setPlaceholderText(self.tr("None"))
        self._object(column, body, model.personal, 0, short_name("CharacterAsset.PersonalData"))

    def _resources(self, column: QVBoxLayout, body: QWidget) -> None:
        model = self.state.model
        form = self._form(column, body, self.tr("Resources"))

        def set_item(index: int, part: int, value) -> None:
            items = [list(item) for item in model.resources]
            items[index][part] = value
            self._set(model, self.tr("Set resource"), "resources", [tuple(item) for item in items])

        for index in range(len(model.resources)):
            self._number(form, self.tr("Id"), lambda index=index: model.resources[index][0], partial(set_item, index, 0))
            self._text(form, self.tr("Path"), lambda index=index: model.resources[index][1], partial(set_item, index, 1))
            self._link(column, body, self.tr("Remove resource {0}").format(model.resources[index][0]),
                       partial(self._resource, index))
        self._link(column, body, self.tr("Add resource"), partial(self._resource, None))

    def _resource(self, index: int | None) -> None:
        model = self.state.model
        items = list(model.resources)
        if index is None:
            items.append((edits.next_id({item[0] for item in items} or {100}), ""))
        else:
            del items[index]
        self._set(model, self.tr("Add resource") if index is None else self.tr("Remove resource"), "resources", items)


def _is_guid(text: str) -> bool:
    try:
        uuid.UUID(text)
    except ValueError:
        return False
    return True
