"""See docs/internals/fchar-editor.md, Workspace."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from PySide6.QtCore import QObject, Signal

lazy from file_handlers.bhvt.references import uses
lazy from file_handlers.bhvt.summaries import FieldText, label, short_name
lazy from file_handlers.rsz.rsz_data_types import ArrayData, StructData

from ..document import FcharDocument
from ..edits import class_of, place_of
from ..format import Action, CommonData, DataList, FcharFormatError, Fighter, Style, Track, read
from ..inputs import labels
from ..rules import action_names, base_of, list_names, rules, track_names
from ..validation import problems


@dataclass(frozen=True, eq=False)
class Key:
    track: Track
    fields: dict

    @property
    def place(self) -> int:
        return place_of(self.track.keys, self.fields)


@dataclass(frozen=True, eq=False)
class Entry:
    data: DataList | CommonData
    fields: dict

    @property
    def place(self) -> int:
        return place_of(self.data.data, self.fields)


PERSONAL, RESOURCES = "personal", "resources"


class EditorState(QObject):
    page_changed = Signal()
    selection_changed = Signal()
    frame_changed = Signal()
    changed = Signal()
    refused = Signal(str)

    def __init__(self, document: FcharDocument, handler, parent: QObject | None = None):
        super().__init__(parent)
        self.document, self.model, self.game, self.handler = document, document.model, "SF6", handler
        self.files: dict[str, object] = {}
        self.failed: dict[str, str] = {}
        self.summaries = FieldText(document.rsz.type_registry, self.game)
        self.actions, self.tracks, self.lists = action_names(self.game), track_names(self.game), list_names(self.game)
        self.summary_fields = rules(self.game)["summary_fields"]
        self.page: object = self.model if isinstance(self.model, CommonData) else None
        self.selection: list = []
        self.frame = 0
        self.reshaped = False
        self._problems: list | None = None
        self._labels: dict | None = None
        self._uses: dict = {}
        document.changed.connect(self._changed)

    def _changed(self, change) -> None:
        self._problems = self._labels = None
        self._uses.clear()
        self.reshaped = change.structural or isinstance(change.target, (ArrayData, StructData))
        self.selection = [item for item in self.selection if self.holds(item)]
        if not self.holds(self.page):
            self.open(None)
        self.changed.emit()

    def holds(self, item) -> bool:
        if isinstance(item, Key):
            return any(fields is item.fields for fields in self._roots(item.track.keys)) and any(
                item.track in action.tracks for action in self.all_actions())
        if isinstance(item, Entry):
            return any(fields is item.fields for fields in self._roots(item.data.data))
        if isinstance(item, Track):
            return any(item in action.tracks for action in self.all_actions())
        if isinstance(item, Action):
            return item in self.all_actions()
        if isinstance(item, (Style, DataList)):
            return isinstance(self.model, Fighter) and item in (
                self.model.styles if isinstance(item, Style) else self.model.data)
        return True

    @staticmethod
    def _roots(block) -> list:
        return [block.parsed_elements[root] for root in block.object_table]

    def all_actions(self) -> list[Action]:
        return [action for style in self.model.styles for action in style.actions] \
            if isinstance(self.model, Fighter) else []

    def style_of(self, action: Action) -> Style | None:
        return next((style for style in self.model.styles if action in style.actions), None)

    def uses(self, rsz) -> Counter:
        if id(rsz) not in self._uses:
            self._uses[id(rsz)] = uses(rsz)
        return self._uses[id(rsz)]

    @property
    def base(self) -> str:
        return base_of(self.game, self.handler.filepath)

    def file(self, path: str):
        if path not in self.files:
            try:
                found = self.handler.resolve_resource(path)
                self.files[path] = None if found is None else read(found[1], self.document.rsz)
            except Exception as error:
                self.files[path], self.failed[path] = None, str(error) or type(error).__name__
        return self.files[path]

    @property
    def problems(self) -> list:
        if self._problems is None:
            self._problems = problems(self.model)
        return self._problems

    def attempt(self, edit, *args, **kwargs):
        try:
            return edit(*args, **kwargs)
        except FcharFormatError as error:
            self.refused.emit(str(error))
            return None

    def open(self, page) -> None:
        if page is not self.page:
            self.page, self.selection = page, []
            self.frame = 0
            self.page_changed.emit()
            self.selection_changed.emit()

    def select(self, items: list) -> None:
        self.selection = list(items)
        self.selection_changed.emit()

    def set_frame(self, frame: int) -> None:
        frame = max(0, frame)
        if frame != self.frame:
            self.frame = frame
            self.frame_changed.emit()

    def keys(self) -> list[Key]:
        return [item for item in self.selection if isinstance(item, Key)]

    def action_text(self, action: Action) -> str:
        if self._labels is None:
            self._labels = labels(self.game, self.model, self.file, self.base) if isinstance(self.model, Fighter) else {}
        name = self.actions.get(action.id) or self._labels.get(action)
        return f"{action.id}  {name}" if name else str(action.id)

    def list_text(self, list_id: int) -> str:
        name = self.lists.get(list_id)
        return f"{list_id}  {name}" if name else str(list_id)

    def track_text(self, track: Track) -> str:
        name = self.tracks.get(track.kind, f"#{track.kind:08x}" if track.kind else "")
        kind = short_name(class_of(track.keys, 0)) if track.spans else self.tr("Empty")
        return f"{kind}  {name}" if name else kind

    def object_summary(self, block, place: int, limit: int = 3) -> str:
        fields = block.parsed_elements[block.object_table[place]]
        chosen = self.summary_fields.get(class_of(block, place))
        parts = []
        for key, field in fields.items():
            name = label(key)
            if chosen is not None:
                if name in chosen:
                    values = ", ".join(str(item.value) for item in field.values) if isinstance(field, ArrayData) else \
                        self.summaries.value_text(field, block)
                    parts.append(f"{name} {values}")
            elif hasattr(field, "value") and not isinstance(field.value, (list, dict)) and field.value \
                    and type(field).__name__ not in ("ObjectData", "UserDataData"):
                parts.append(f"{name} {self.summaries.value_text(field, block)}")
            if len(parts) == limit:
                break
        return ", ".join(parts)
