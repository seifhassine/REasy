"""See docs/internals/efx-editor.md, Document and edits."""

from __future__ import annotations

from PySide6.QtCore import QObject
from PySide6.QtGui import QUndoCommand

from file_handlers.document_commands import Change, EditDocument

from .codec import read_effect, write_effect
from .errors import EfxFormatError
from .model import Effect
from .rules import EffectRules, effect_rules
from .validation import errors

MISSING = object()
_SET_VALUES = 2


class EfxDocument(EditDocument):
    def __init__(self, effect: Effect, parent: QObject | None = None):
        super().__init__(parent)
        self.effect = effect
        self.rules: EffectRules = effect_rules(effect.version)

    @classmethod
    def read(cls, data: bytes, version: int, parent: QObject | None = None) -> EfxDocument:
        return cls(read_effect(data, version), parent)

    def write(self) -> bytes:
        if found := errors(self.effect):
            more = self.tr(" (and {0} more)").format(len(found) - 3) if len(found) > 3 else ""
            raise EfxFormatError("; ".join(problem.text for problem in found[:3]) + more)
        return write_effect(self.effect)


class SetValues(QUndoCommand):
    def __init__(self, document: EfxDocument, edits: list[tuple[object, dict, dict]], text: str, merge_key=None,
                 structural: bool = False):
        super().__init__(text)
        self.document, self.merge_key, self.structural = document, merge_key, structural
        self.edits = [(target, mapping, {key: mapping.get(key, MISSING) for key in values}, dict(values))
                      for target, mapping, values in edits]

    def id(self) -> int:
        return _SET_VALUES if self.merge_key is not None else -1

    def mergeWith(self, other: QUndoCommand) -> bool:
        if not isinstance(other, SetValues) or other.merge_key != self.merge_key or \
                [id(edit[1]) for edit in other.edits] != [id(edit[1]) for edit in self.edits]:
            return False
        self.edits = [(target, mapping, {**later[2], **before}, {**after, **later[3]})
                      for (target, mapping, before, after), later in zip(self.edits, other.edits)]
        return True

    def redo(self) -> None:
        self._apply(3)

    def undo(self) -> None:
        self._apply(2)

    def _apply(self, side: int) -> None:
        for edit in self.edits:
            mapping = edit[1]
            for key, value in edit[side].items():
                if value is MISSING:
                    mapping.pop(key, None)
                else:
                    mapping[key] = value
        for edit in self.edits:
            for key in edit[side]:
                self.document.changed.emit(Change(edit[0], key, self.structural))
