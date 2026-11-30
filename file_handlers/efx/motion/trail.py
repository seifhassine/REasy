"""See docs/internals/efx-motion.md, GPU particles."""

from __future__ import annotations

import struct

import numpy as np

from ..playback.generator import member

F = np.float32
MASK = 0xFFFFFFFF
_EPSILON = F(1.1920928955078125e-07)


def trailed(fields: dict, mesh, rule: dict) -> dict:
    data, payload, vertices = mesh.meshes[0], mesh.mesh_buffer.buffer_payloads[0], mesh.mesh_buffer.vertex_buffer_size
    groups, capacity = data.lods[0].mesh_groups, fields[rule["count"]]
    heads = {int(head.type): (int(head.offset), int(head.size)) for head in payload.buffer_headers}
    total, most, first = int(payload.vertex_count), max(group.vertex_count for group in groups), groups[0].submeshes[0]
    out = {kind: offset // total * most * capacity & MASK for kind, (offset, _size) in heads.items()}
    offset, stride = ({kind: heads.get(kind, (0, rule["dummy"].get(str(kind), 0)))[at] for kind in range(6)}
                      for at in (0, 1))
    placed = {kind: out.get(kind, 0) for kind in range(6)}
    colored, uv, multi = 5 in heads, data.uv_count, len(groups) > 1
    lod = sum(group.vertex_count for group in groups)
    names, indexed = rule["vertex"], 4 * colored + {1: 2, 2: 3}.get(uv, 1)
    axis = fields[rule["axis"]] & 3
    low, high = (F(data.bounding_box[side][axis]) if axis < 3 else F(0) for side in (0, 1))
    extent = high - low
    words = [vertices, offset[0], stride[0], offset[1], stride[1], offset[2] if uv else 0, offset[3] if uv > 1 else 0,
             stride[2], offset[5], stride[5], placed[0], stride[0], placed[1], stride[1], placed[2] if uv else 0,
             placed[3] if uv > 1 else 0, stride[2], placed[5], stride[5], most, first.verts_index_offset, stride[0],
             lod, (axis << 30 | fields[rule["points"]] & 0x3FFFFFFF) & MASK]
    rows = [(first.indices_count, 1, 0, at * most, at) if multi else (
        first.indices_count, 1, first.faces_index_offset, first.verts_index_offset + at * groups[0].vertex_count, at)
        for at in range(capacity)]
    return {"@timed": int(F(fields[rule["stretch"]]) == 0),
            "@vertex": [names[indexed if multi else 4 * colored], names[indexed]],
            "@controls": capacity * fields[rule["points"]] * rule["controls"][0] + rule["controls"][1]
            & rule["controls"][2],
            "@output": most * capacity * (vertices // total), "@count": most * capacity,
            "@rows": len(groups[0].submeshes) * capacity if multi else capacity,
            "@streams": {kind: (placed[kind], stride[kind]) for kind in heads}, "@colored": colored,
            "@arguments": b"".join(struct.pack("<3IiI", *row) for row in rows),
            "@positions": bytes(next(stream.data for stream in payload.attribute_streams if stream.type == 0))[
                :12 * lod],
            "@vertices": bytes(payload.vertex_bytes),
            "@partition": b"".join(
                struct.pack("<4I", group.submeshes[0].verts_index_offset, group.submeshes[0].faces_index_offset,
                            group.vertex_count, group.face_count) for group in groups).ljust(rule["partition"], b"\0"),
            "@trail": struct.pack("<24I", *(word & MASK for word in words)) + bytes(40) + struct.pack(
                "<2f", low, F(rule["flat"]) if extent < _EPSILON else F(1) / extent) + bytes(16)}


def trail_data(fields: dict, rule: dict, mirror: bool) -> bytes:
    turn, size = F(member(fields, rule["turn"])), F(member(fields, rule["size"]))
    sign, flip = F(-1) if mirror else F(1), F(-1) if mirror and fields[rule["axis"]] & 3 else F(1)
    rolls = [(F(member(fields, name)) + turn) * sign for name in rule["rolls"]]
    scales = [F(member(fields, name)) * size for name in rule["scales"]]
    offsets = [F(member(fields, name)) * (flip if at % 2 == 0 else F(1)) for at, name in enumerate(rule["offsets"])]
    placed = _places(fields[rule["kind"]], rolls, scales, tuple(F(member(fields, name)) for name in rule["ratios"]))
    held = fields["@trail"]
    return held[:96] + struct.pack("<10f", *placed) + held[136:144] + struct.pack("<4f", *offsets)


def _mid(first: tuple, second: tuple) -> tuple:
    return (first[0] + second[0]) * F(0.5), (first[1] + second[1]) * F(0.5)


def _even(head: tuple, tail: tuple) -> tuple:
    centre = _mid(tail, head)
    return head, _mid(centre, head), centre, tail, F(0.75), F(0.5)


def _closing(head: tuple, place: tuple) -> tuple:
    first = _mid(place, head)
    return head, first, _mid(place, first), place, F(0.5), F(0.25)


def _single(head: tuple, place: tuple, tail: tuple, rate) -> tuple:
    if rate == 1:
        return _even(place, tail)
    if rate == 0:
        return _closing(head, place)
    return head, _mid(place, head), place, tail, (rate + F(1)) * F(0.5), rate


def _rate(ratio):
    rate = F(1) - ratio
    return F(0) if rate < 0 else rate if rate < 1 else F(1)


def _places(kind: int, rolls: list, scales: list, ratios: tuple) -> list:
    head, first, second, tail = zip(rolls, scales)
    if kind == 1:
        placed = _single(head, first, tail, _rate(ratios[0]))
    elif kind == 2:
        near, far = _rate(ratios[0]), _rate(ratios[1] if ratios[1] > ratios[0] else ratios[0])
        if far == 1:
            placed = _even(second, tail)
        elif near == 1:
            placed = _single(first, second, tail, far)
        elif near == 0:
            placed = _closing(head, first)
        elif far == 0:
            placed = head, first, _mid(second, first), second, near, F(0.5) * near
        else:
            placed = head, first, second, tail, near, far
    else:
        placed = _even(head, tail)
    *points, near, far = placed
    return [*(point[0] for point in points), *(point[1] for point in points),
            far + _EPSILON if far == near else near, far]


__all__ = ["trail_data", "trailed"]
