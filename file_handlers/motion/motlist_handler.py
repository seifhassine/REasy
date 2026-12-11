from __future__ import annotations

from file_handlers.base_handler import BaseFileHandler
from PySide6.QtCore import Signal

from .errors import MotionWriteError
from .format_registry import require_motion_format
from .motlist_file import MotListFile
from .format_codec import base_motion_codec


class MotListHandler(BaseFileHandler):
    """Application integration for registered semantic MOTLIST codecs."""
    document_changed = Signal()

    def __init__(self):
        super().__init__()
        self.motlist_file: MotListFile | None = None
        self.raw_data: bytes | bytearray = b""

    @classmethod
    def can_handle(cls, data: bytes) -> bool:
        return MotListFile.can_handle(data)

    def supports_editing(self) -> bool:
        from .wilds.codec import WILDS_MOTION_FORMAT_CODECS
        from .lmt.codec import LMT_MOTION_FORMAT_CODEC
        from .lmt.mhw_codec import MHW_LMT_MOTION_FORMAT_CODEC
        return self.motlist_file is not None and base_motion_codec(self.motlist_file.codec) not in (*WILDS_MOTION_FORMAT_CODECS, LMT_MOTION_FORMAT_CODEC, MHW_LMT_MOTION_FORMAT_CODEC)

    def read(self, data: bytes) -> None:
        settings = getattr(self.app, 'settings', {})
        game = getattr(self, 'game_version', None) or settings.get('game_version')
        facade = MotListFile(require_motion_format(data, game=game, label=self.filepath or 'MOTLIST'))
        facade.read(data, label=self.filepath or "MOTLIST")
        self.adopt_document(facade, data)

    def adopt_document(self, facade, data, *, notify=True):
        """Install an already parsed document on the handler's UI thread."""
        self.motlist_file = facade
        self.version_match = facade.version_match
        self.raw_data = data
        self.modified = False
        if notify:
            self.document_changed.emit()

    @property
    def model(self):
        if self.motlist_file is None:
            raise MotionWriteError("no MOTLIST file is loaded")
        return self.motlist_file.model

    def rebuild(self) -> bytes:
        if self.motlist_file is None:
            raise MotionWriteError("no MOTLIST file is loaded")
        result = self.motlist_file.write()
        reparsed = MotListFile(self.motlist_file.codec)
        reparsed.read(result, label="rebuilt MOTLIST")
        if reparsed.write() != result:
            raise MotionWriteError("MOTLIST serialization is not stable after reparsing")
        self.motlist_file = reparsed
        self.raw_data = result
        self.modified = False
        self.document_changed.emit()
        return result

    def create_viewer(self):
        from .lmt.mhw_codec import MHW_LMT_MOTION_FORMAT_CODEC
        if base_motion_codec(self.motlist_file.codec) is MHW_LMT_MOTION_FORMAT_CODEC:
            from .preview.mhw_lmt_preview import MhwLmtPreview
            return MhwLmtPreview(self)
        from .lmt.codec import LMT_MOTION_FORMAT_CODEC
        if base_motion_codec(self.motlist_file.codec) is LMT_MOTION_FORMAT_CODEC:
            from .preview.lmt_preview import LmtPreview
            return LmtPreview(self)
        from .wilds.codec import WILDS_MOTION_FORMAT_CODECS
        if base_motion_codec(self.motlist_file.codec) in WILDS_MOTION_FORMAT_CODECS:
            from .preview.wilds_preview import WildsPreview
            return WildsPreview(self)
        from .mhr.storage import MhrMotList
        if isinstance(self.model, MhrMotList):
            from .preview.mhr_editor import MhrMotListEditor
            viewer = MhrMotListEditor(self)
            viewer.modified_changed.connect(self.modified_changed.emit)
            return viewer
        from .preview.widget import MotListPreviewWidget

        viewer = MotListPreviewWidget(self)
        viewer.modified_changed.connect(self.modified_changed.emit)
        return viewer
