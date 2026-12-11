from __future__ import annotations

from dataclasses import dataclass, field

from file_handlers.font.sfnt import SfntFont

from .codec import resolve_oft, encode_oft
from .profiles import OFT_PROFILES
from utils.format_version import VersionMatch


@dataclass
class OftFile:
    version: int = 1
    sfnt_data: bytes = b""
    raw_data: bytes = field(default=b"", repr=False, compare=False)
    version_match: VersionMatch | None = field(default=None, repr=False, compare=False)

    @classmethod
    def from_bytes(cls, data: bytes, *, version: int | None = 1) -> "OftFile":
        result = cls()
        result.read(data, version=version)
        return result

    @staticmethod
    def can_handle(data: bytes) -> bool:
        return any(
            len(data) >= len(profile.magic)
            and data[: len(profile.magic)] == profile.magic
            for profile in OFT_PROFILES.values()
        )

    def read(self, data: bytes, *, version: int | None = 1) -> bool:
        self.raw_data = bytes(data)
        resolved = resolve_oft(self.raw_data, version=version)
        self.version = version if version is not None else resolved.match.layout
        self.sfnt_data = resolved.value
        self.version_match = resolved.match
        return True

    def font(self, *, face_index: int = 0) -> SfntFont:
        return SfntFont(self.sfnt_data, face_index=face_index)

    def write(self) -> bytes:
        layout = self.version_match.layout if self.version_match else self.version
        return encode_oft(self.sfnt_data, version=layout)
