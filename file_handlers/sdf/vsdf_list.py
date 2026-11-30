"""See docs/internals/efx-motion.md, Drawing."""

from __future__ import annotations

import struct


def read_vsdf_list(data: bytes) -> dict[int, str]:
    if data[:4] != b"VSLI":
        raise ValueError("not a VSLI shader pack list")
    listed = {}
    for at in range(struct.unpack_from("<I", data, 4)[0]):
        key, offset = struct.unpack_from("<QQ", data, 8 + 16 * at)
        end = offset
        while data[end:end + 2] != b"\0\0":
            if end >= len(data):
                raise ValueError("a VSLI name has no end")
            end += 2
        listed[key] = data[offset:end].decode("utf-16-le")
    return listed
