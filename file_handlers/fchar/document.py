"""See docs/internals/fchar-editor.md, Document and edits."""

from __future__ import annotations

from PySide6.QtCore import QObject

from file_handlers.document_commands import EditDocument

from .format import FcharFormatError, read, write
from .validation import errors


class FcharDocument(EditDocument):
    def __init__(self, model, rsz, parent: QObject | None = None):
        super().__init__(parent)
        self.model, self.rsz = model, rsz

    @classmethod
    def read(cls, data: bytes, rsz, parent: QObject | None = None) -> FcharDocument:
        return cls(read(data, rsz), rsz, parent)

    def write(self) -> bytes:
        if found := errors(self.model):
            more = self.tr(" (and {0} more)").format(len(found) - 3) if len(found) > 3 else ""
            raise FcharFormatError("; ".join(item.text for item in found[:3]) + more)
        return write(self.model, self.rsz)
