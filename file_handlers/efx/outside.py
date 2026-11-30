"""See docs/internals/efx-format.md, Items."""

from __future__ import annotations

import functools
import struct

lazy from file_handlers.layout_codec import load_table

from .errors import EfxFormatError
from .rules import DATA_DIRECTORY

FILES = {"emitMask": "emitMask", "layers": "collisionDefinition", "masks": "collisionDefinition",
         "groups": "effectCollision"}


@functools.cache
def game_files() -> dict[str, dict[str, str]]:
    return load_table(DATA_DIRECTORY, "game_files", EfxFormatError)["games"]


def _text(data: bytes, at: int) -> tuple[str, int]:
    end = at
    while data[end:end + 2] != b"\0\0":
        if end + 2 > len(data):
            raise EfxFormatError("a name runs past the end of the file")
        end += 2
    return data[at:end].decode("utf-16-le"), end + 2


def emit_mask_names(data: bytes) -> list[str]:
    magic, version, size = struct.unpack_from("<4sII", data)
    if (magic, version) != (b"eemr", 0):
        raise EfxFormatError("not an emit mask resource of version 0")
    names, at = [], 12
    for _ in range(32):
        name, at = _text(data, at)
        names.append(name)
    if at != 12 + size:
        raise EfxFormatError("the emit mask names do not fill the size the file states")
    return names


def group_names(data: bytes) -> list[str]:
    magic, version, rows, links, groups, count, _size = struct.unpack_from("<4s6I", data)
    if (magic, version) != (b"FXCT", 4):
        raise EfxFormatError("not an effect collision table of version 4")
    names, at = [], 28 + 24 * rows + 8 * links + 4 * groups
    for _ in range(count):
        name, at = _text(data, at)
        names.append(name)
    return names


def collision_names(data: bytes, version: int) -> tuple[list[str], list[str]]:
    if data[:4] != b"CDEF" or version != 7:
        raise EfxFormatError("not a collision definition of version 7")
    layers, masks = struct.unpack_from("<II", data, 4)
    rows = struct.unpack_from("<Q", data, 0xE20)[0]
    return ([_text(data, struct.unpack_from("<Q", data, 0x30 + 0x30 * at)[0])[0] for at in range(layers)],
            [_text(data, struct.unpack_from("<Q", data, rows + 0x10 + 0x30 * at)[0])[0] for at in range(masks)])


def outside_names(kind: str, data: bytes, version: int) -> list[str]:
    if kind == "emitMask":
        return emit_mask_names(data)
    if kind == "groups":
        return group_names(data)
    return collision_names(data, version)[kind == "masks"]
