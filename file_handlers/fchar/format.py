"""See docs/internals/fchar-format.md."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

FIGHTER, COMMON = b"fchr", b"fcdt"
FIGHTER_VERSION, COMMON_VERSION = 18, 1
NONE = 0xFFFFFFFF
_HEADER = struct.Struct("<I4s10Q4I")
_COMMON = struct.Struct("<I4s4QI4x")
_LIST, _ACTION, _TRACK, _DATA = struct.Struct("<3Q2I"), struct.Struct("<3Q5I"), struct.Struct("<3Q2I"), struct.Struct("<3QI")


class FcharFormatError(ValueError):
    pass


@dataclass(eq=False)
class Track:
    kind: int
    spans: list[tuple[int, int]]
    keys: object


@dataclass(eq=False)
class Action:
    id: int
    frames: int
    ref: int
    data: object
    tracks: list[Track] = field(default_factory=list)


@dataclass(eq=False)
class Style:
    id: int
    parent: int
    data: object
    actions: list[Action] = field(default_factory=list)


@dataclass(eq=False)
class DataList:
    id: int
    ids: list[int]
    data: object


@dataclass(eq=False)
class Fighter:
    parent: str
    styles: list[Style]
    data: list[DataList]
    resources: list[tuple[int, str]]
    personal: object


@dataclass(eq=False)
class CommonData:
    guids: list[bytes]
    ids: list[int]
    data: object


def _text(data, at: int) -> str:
    end = at
    while data[end:end + 2] != b"\0\0":
        if end >= len(data):
            raise FcharFormatError(f"the text at {at:#x} runs past the end of the file")
        end += 2
    return bytes(data[at:end]).decode("utf-16-le")


def _counted(block, count: int, what: str):
    if len(block.object_table) != count:
        raise FcharFormatError(f"{what} names {count} objects, its RSZ block holds {len(block.object_table)}")
    return block


def read(data: bytes, rsz):
    view = memoryview(data)
    block = lambda start, end: rsz.read(view[:end], start)
    words = lambda at, count: list(struct.unpack_from(f"<{count}I", data, at))
    pointers = lambda at, count: struct.unpack_from(f"<{count}Q", data, at)
    if data[4:8] == COMMON:
        version, _, guids, ids, start, end, count = _COMMON.unpack_from(data)
        if version != COMMON_VERSION:
            raise FcharFormatError(f"fcdt version {version}: the game loads only version {COMMON_VERSION}")
        return CommonData([bytes(data[guids + 16 * i:guids + 16 * i + 16]) for i in range(count)], words(ids, count),
                          _counted(block(start, end), count, "The common data"))
    if data[4:8] != FIGHTER:
        raise FcharFormatError("not a fighter data file")
    (version, _, parent, ids, parents, lists, data_ids, data_lists, resource_ids, resource_paths, objects_start,
     objects_end, objects, styles, datas, resources) = _HEADER.unpack_from(data)
    if version != FIGHTER_VERSION:
        raise FcharFormatError(f"fchr version {version}: the game loads only version {FIGHTER_VERSION}")
    fighter = Fighter(_text(data, parent) if parent else "", [], [], [], None)
    for style_id, parent_id, record in zip(words(ids, styles), words(parents, styles), pointers(lists, styles)):
        table, start, end, count, held = _LIST.unpack_from(data, record)
        style = Style(style_id, parent_id, _counted(block(start, end), held, f"Style {style_id}"))
        for at in pointers(table, count):
            tracks, start, end, held, count, action_id, frames, ref = _ACTION.unpack_from(data, at)
            action = Action(action_id, frames, ref, _counted(block(start, end), held, f"Action {action_id}"))
            for track_at in pointers(tracks, count):
                spans, start, end, keys, kind = _TRACK.unpack_from(data, track_at)
                pairs = words(spans, 2 * keys)
                action.tracks.append(Track(kind, list(zip(pairs[::2], pairs[1::2])),
                                           _counted(block(start, end), keys, f"A track of action {action_id}")))
            style.actions.append(action)
        fighter.styles.append(style)
    for list_id, at in zip(words(data_ids, datas), pointers(data_lists, datas)):
        list_ids, start, end, count = _DATA.unpack_from(data, at)
        fighter.data.append(DataList(list_id, words(list_ids, count),
                                     _counted(block(start, end), count, f"Data list {list_id}")))
    fighter.resources = [(resource_id, _text(data, at)) for resource_id, at in
                         zip(words(resource_ids, resources), pointers(resource_paths, resources))]
    fighter.personal = _counted(block(objects_start, objects_end), objects, "The personal data")
    return fighter


def write(model, rsz) -> bytes:
    out = bytearray(_COMMON.size if isinstance(model, CommonData) else _HEADER.size)

    def pad(size: int) -> int:
        out.extend(bytes(-len(out) % size))
        return len(out)

    def put(raw: bytes) -> int:
        at = len(out)
        out.extend(raw)
        return at

    def words(values) -> int:
        return put(struct.pack(f"<{len(values)}I", *values))

    def block(rsz_file, count: int, what: str) -> tuple[int, int]:
        if len(rsz_file.object_table) != count:
            raise FcharFormatError(f"{what} names {count} objects, its RSZ block holds {len(rsz_file.object_table)}")
        at = len(out)
        out.extend(rsz.write(rsz_file, at))
        return at, len(out)

    if isinstance(model, CommonData):
        if len(model.guids) != len(model.ids):
            raise FcharFormatError(f"The common data holds {len(model.ids)} ids and {len(model.guids)} GUIDs")
        guids, ids = put(b"".join(model.guids)), words(model.ids)
        start, end = block(model.data, len(model.ids), "The common data")
        _COMMON.pack_into(out, 0, COMMON_VERSION, COMMON, guids, ids, start, end, len(model.ids))
        return bytes(out)
    parent = len(out) if model.parent else 0
    put(model.parent.encode("utf-16-le") + b"\0\0")
    pad(4)
    ids, parents = words([style.id for style in model.styles]), words([style.parent for style in model.styles])
    lists = pad(16)
    put(bytes(8 * len(model.styles)))
    for index, style in enumerate(model.styles):
        record = pad(16)
        struct.pack_into("<Q", out, lists + 8 * index, put(bytes(_LIST.size)))
        table = put(bytes(8 * len(style.actions)))
        for slot, action in enumerate(style.actions):
            at = pad(16)
            struct.pack_into("<Q", out, table + 8 * slot, put(bytes(_ACTION.size)))
            tracks = pad(8)
            put(bytes(8 * len(action.tracks)))
            for number, track in enumerate(action.tracks):
                track_at = pad(16)
                struct.pack_into("<Q", out, tracks + 8 * number, put(bytes(_TRACK.size)))
                spans = words([frame for span in track.spans for frame in span])
                start, end = block(track.keys, len(track.spans), f"A track of action {action.id}")
                _TRACK.pack_into(out, track_at, spans, start, end, len(track.spans), track.kind)
            start, end = block(action.data, 1, f"Action {action.id}")
            _ACTION.pack_into(out, at, tracks, start, end, 1, len(action.tracks), action.id, action.frames, action.ref)
        start, end = block(style.data, 1, f"Style {style.id}")
        _LIST.pack_into(out, record, table, start, end, len(style.actions), 1)
    pad(4)
    data_ids = words([data.id for data in model.data])
    data_lists = pad(16)
    put(bytes(8 * len(model.data)))
    for index, data in enumerate(model.data):
        at = pad(16)
        struct.pack_into("<Q", out, data_lists + 8 * index, put(bytes(_DATA.size)))
        list_ids = words(data.ids)
        start, end = block(data.data, len(data.ids), f"Data list {data.id}")
        _DATA.pack_into(out, at, list_ids, start, end, len(data.ids))
    pad(4)
    resource_ids = words([resource_id for resource_id, _ in model.resources])
    resource_paths = pad(16)
    put(bytes(8 * len(model.resources)))
    for index, (_, path) in enumerate(model.resources):
        struct.pack_into("<Q", out, resource_paths + 8 * index, put(path.encode("utf-16-le") + b"\0\0"))
    pad(16)
    start, end = block(model.personal, 1, "The personal data")
    _HEADER.pack_into(out, 0, FIGHTER_VERSION, FIGHTER, parent, ids, parents, lists, data_ids, data_lists, resource_ids,
                      resource_paths, start, end, 1, len(model.styles), len(model.data), len(model.resources))
    return bytes(out)
