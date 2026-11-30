"""See docs/internals/efx-format.md."""

from __future__ import annotations

import struct

from .errors import EfxFormatError


def terminated(data: bytes, encoding: str, what: str) -> str:
    try:
        text = data.decode(encoding)
    except UnicodeDecodeError as exc:
        raise EfxFormatError(f"{what}: {exc.reason}") from None
    if not text.endswith("\0") or "\0" in text[:-1]:
        raise EfxFormatError(f"{what} is not one NUL-terminated string")
    return text[:-1]


class Cursor:
    def __init__(self, data, at: int = 0, end: int | None = None):
        self.data, self.at, self.end = data, at, len(data) if end is None else end

    def take(self, size: int) -> bytes:
        if size < 0 or self.at + size > self.end:
            raise EfxFormatError(f"{size} bytes at 0x{self.at:X} leave the data")
        chunk = bytes(self.data[self.at:self.at + size])
        self.at += size
        return chunk

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def utf8(self) -> str:
        end = self.data.find(b"\0", self.at, self.end)
        if end < 0:
            raise EfxFormatError(f"unterminated string at 0x{self.at:X}")
        text = terminated(bytes(self.data[self.at:end + 1]), "utf-8", f"string at 0x{self.at:X}")
        self.at = end + 1
        return text

    def utf16(self) -> str:
        end = self.at
        while end + 1 < self.end and self.data[end:end + 2] != b"\0\0":
            end += 2
        if end + 1 >= self.end:
            raise EfxFormatError(f"unterminated UTF-16 string at 0x{self.at:X}")
        text = terminated(bytes(self.data[self.at:end + 2]), "utf-16-le", f"UTF-16 string at 0x{self.at:X}")
        self.at = end + 2
        return text
