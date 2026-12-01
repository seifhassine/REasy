"""See docs/internals/fchar-editor.md."""

from __future__ import annotations

from file_handlers.base_handler import DocumentHandler

from .format import COMMON, FIGHTER
lazy from file_handlers.bhvt.rsz_blocks import RszBlocks
lazy from file_handlers.rsz.game_registry import game_type_registry
lazy from utils.resource_file_utils import resolve_handler_resource_data
lazy from .document import FcharDocument
lazy from .editor import FcharEditor


class FcharHandler(DocumentHandler):
    def __init__(self):
        super().__init__()
        self.document: FcharDocument | None = None

    @classmethod
    def can_handle(cls, data: bytes) -> bool:
        return data[4:8] in (FIGHTER, COMMON)

    def read(self, data: bytes) -> None:
        self.document = FcharDocument.read(data, RszBlocks(game_type_registry("SF6"), "SF6"), self)
        self.modified = False

    def resolve_resource(self, resource_path: str) -> tuple[str, bytes] | None:
        return resolve_handler_resource_data(self, resource_path, allow_selection_dialog=False)

    def create_viewer(self):
        editor = FcharEditor(self.document, self)
        editor.modified_changed.connect(self._set_modified)
        return editor
