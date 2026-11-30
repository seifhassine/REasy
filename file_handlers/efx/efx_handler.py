"""See docs/internals/efx-editor.md."""

from __future__ import annotations

import re

from file_handlers.base_handler import DocumentHandler

lazy from utils.resource_file_utils import resolve_companion_resource

lazy from .document import EfxDocument
lazy from .editor import EfxEditor
lazy from .errors import EfxFormatError

_MAGIC = b"efxr"
_VERSION = re.compile(r"\.efx\.(\d+)(?:\.[^.]+)*$", re.IGNORECASE)


class EfxHandler(DocumentHandler):
    def __init__(self):
        super().__init__()
        self.document: EfxDocument | None = None

    @classmethod
    def can_handle(cls, data: bytes) -> bool:
        return data[:4] == _MAGIC

    def read(self, data: bytes) -> None:
        found = _VERSION.search(self.filepath or "")
        if found is None:
            raise EfxFormatError("an .efx file states its version in its name, as in name.efx.2621998")
        self.document = EfxDocument.read(data, int(found.group(1)), self)
        self.modified = False

    def resolve_resource(self, resource_path: str) -> tuple[str, bytes] | None:
        return resolve_companion_resource(self, resource_path)

    def create_viewer(self):
        editor = EfxEditor(self.document, self)
        editor.modified_changed.connect(self._set_modified)
        return editor
