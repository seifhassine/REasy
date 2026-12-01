"""See docs/internals/fchar-editor.md, Document and edits."""

from __future__ import annotations

import uuid

from PySide6.QtCore import QCoreApplication

from file_handlers.bhvt.edits import Objects
from file_handlers.bhvt.object_edits import copied_instances, instantiated
from file_handlers.bhvt.references import new_instances
from file_handlers.bhvt.rules import constructor_values
from file_handlers.document_commands import ReplaceContents, SetFields

from .format import NONE, Action, CommonData, DataList, FcharFormatError, Style, Track
from .rules import rules, track_hash

translate = QCoreApplication.translate


def roots(block) -> list[dict]:
    return [block.parsed_elements[root] for root in block.object_table]


def place_of(block, fields: dict) -> int:
    return next(place for place, root in enumerate(block.object_table) if block.parsed_elements[root] is fields)


def class_of(block, place: int) -> str:
    return block.type_registry.get_type_info(block.instance_infos[block.object_table[place]].type_id)["name"]


def copied_block(rsz, block):
    return rsz.read(rsz.write(block))


def created(block, type_name: str) -> list:
    return new_instances(block, type_name, constructor_values(block.game_version).get(type_name, {}))


def set_values(document, target, text: str, merge_key=None, **values) -> None:
    document.push(SetFields(document, [(target, values)], text, merge_key))


def set_track_name(document, track: Track, name: str) -> None:
    set_values(document, track, translate("FcharDocument", "Rename track"), kind=track_hash(name) if name else 0)


def _ordered(spans: list[tuple[int, int]]) -> list[int]:
    return sorted(range(len(spans)), key=lambda place: spans[place][0])


def _relay(document, track: Track, entries: list, spans: list[tuple[int, int]], text: str) -> None:
    order = _ordered(spans)
    document.push(Objects(document, document.model, track.keys, [entries[place] for place in order], text,
                          changes=[(track, "spans", [spans[place] for place in order])]))


def set_spans(document, changes: list[tuple[Track, dict[int, tuple[int, int]]]], text: str) -> None:
    lists = [(track, [changed.get(place, span) for place, span in enumerate(track.spans)]) for track, changed in changes]
    if any(start < 0 or start >= end for _, spans in lists for start, end in spans):
        raise FcharFormatError(translate("FcharDocument", "A key must start at frame 0 or later and end after it starts"))
    with document.macro(text):
        for track, spans in lists:
            if _ordered(spans) == list(range(len(spans))):
                set_values(document, track, text, spans=spans)
            else:
                _relay(document, track, list(range(len(spans))), spans, text)


def insert_keys(document, track: Track, copies: list[tuple[list, tuple[int, int]]], text: str) -> None:
    entries = list(range(len(track.spans))) + [instantiated(entry, track.keys) for entry, _ in copies]
    _relay(document, track, entries, track.spans + [span for _, span in copies], text)


def copied_keys(track: Track, places: list[int]) -> list[tuple[list, tuple[int, int]]]:
    return [(copied_instances(track.keys, track.keys.object_table[place]), track.spans[place]) for place in places]


def remove_keys(document, keys: dict[Track, set[int]]) -> None:
    text = translate("FcharDocument", "Delete keys")
    with document.macro(text):
        for track, places in keys.items():
            kept = [place for place in range(len(track.spans)) if place not in places]
            document.push(Objects(document, document.model, track.keys, kept, text,
                                  changes=[(track, "spans", [track.spans[place] for place in kept])]))


def _overlaps(spans, others) -> bool:
    return any(start < other_end and other_start < end for start, end in spans for other_start, other_end in others)


def duplicate_keys(document, action: Action, keys: dict[Track, list[int]]) -> None:
    with document.macro(translate("FcharDocument", "Duplicate keys")):
        for track, places in keys.items():
            paste_keys(document, action, None, track.kind, copied_keys(track, places),
                       min(track.spans[place][0] for place in places))


def paste_keys(document, action: Action, track: Track | None, kind: int, copies: list, frame: int) -> Track:
    if not copies:
        raise FcharFormatError(translate("FcharDocument", "Nothing to paste"))
    name = class_of_entry(document.rsz.type_registry, copies[0][0])
    shift = frame - min(span[0] for _, span in copies)
    moved = [(entry, (start + shift, end + shift)) for entry, (start, end) in copies]
    if any(start < 0 for _, (start, _end) in moved):
        raise FcharFormatError(translate("FcharDocument", "The keys would start before frame 0"))
    candidates = [*([track] if track is not None else []),
                  *(item for item in action.tracks if item.spans and item.kind == kind and class_of(item.keys, 0) == name)]
    track = next((item for item in candidates if (not item.spans or class_of(item.keys, 0) == name)
                  and not _overlaps([span for _, span in moved], item.spans)), None)
    text = translate("FcharDocument", "Paste keys")
    with document.macro(text):
        if track is None:
            track = Track(kind, [], document.rsz.blank(action.data))
            replace_list(document, action, "tracks", [*action.tracks, track], text)
        insert_keys(document, track, moved, text)
    return track


def class_of_entry(registry, entry: list) -> str:
    return registry.get_type_info(entry[-1][0].type_id)["name"]


def replace_list(document, owner, field: str, items: list, text: str) -> None:
    document.push(ReplaceContents(document, owner, field, items, text))


def moved(items: list, item, step: int) -> list:
    order = list(items)
    at = order.index(item)
    if not 0 <= at + step < len(order):
        raise FcharFormatError(translate("FcharDocument", "Nothing to move past"))
    order.insert(at + step, order.pop(at))
    return order


def next_id(used: set[int]) -> int:
    top = max(used, default=-1) + 1
    return top if top < 2**31 else min(set(range(len(used) + 1)) - used)


def duplicate_action(document, style: Style, action: Action) -> Action:
    rsz, new_id = document.rsz, next_id({item.id for item in style.actions})
    copy = Action(new_id, action.frames, action.ref if action.ref != action.id else new_id,
                  copied_block(rsz, action.data),
                  [Track(track.kind, list(track.spans), copied_block(rsz, track.keys)) for track in action.tracks])
    actions = list(style.actions)
    actions.insert(actions.index(action) + 1, copy)
    replace_list(document, style, "actions", actions, translate("FcharDocument", "Duplicate action"))
    return copy


def pasted_action(rsz, action: Action, used: set[int]) -> Action:
    new_id = action.id if action.id not in used else next_id(used)
    return Action(new_id, action.frames, new_id if action.ref == action.id else action.ref,
                  copied_block(rsz, action.data),
                  [Track(track.kind, list(track.spans), copied_block(rsz, track.keys)) for track in action.tracks])


def duplicate_style(document, style: Style) -> Style:
    rsz, model = document.rsz, document.model
    copy = Style(next_id({item.id for item in model.styles}), style.parent, copied_block(rsz, style.data),
                 [pasted_action(rsz, action, set()) for action in style.actions])
    styles = list(model.styles)
    styles.insert(styles.index(style) + 1, copy)
    replace_list(document, model, "styles", styles, translate("FcharDocument", "Duplicate style"))
    return copy


def _entry_ids(data: DataList | CommonData, count: int) -> list[int]:
    used, found = set(data.ids), []
    for _ in range(count):
        found.append(next_id(used))
        used.add(found[-1])
    return found


def _append_entries(document, data: DataList | CommonData, entries: list, text: str) -> None:
    changes = [(data, "ids", data.ids + _entry_ids(data, len(entries)))]
    if isinstance(data, CommonData):
        changes.append((data, "guids", data.guids + [uuid.uuid4().bytes_le for _ in entries]))
    document.push(Objects(document, document.model, data.data, list(range(len(data.ids))) + entries, text,
                          changes=changes))


def duplicate_entries(document, data: DataList | CommonData, places: list[int]) -> None:
    block = data.data
    _append_entries(document, data, [instantiated(copied_instances(block, block.object_table[place]), block)
                                     for place in places], translate("FcharDocument", "Duplicate entries"))


def add_entry(document, data: DataList | CommonData, type_name: str) -> None:
    _append_entries(document, data, [created(data.data, type_name)], translate("FcharDocument", "Add entry"))


def add_key(document, action: Action, track: Track | None, type_name: str, frame: int) -> Track:
    if track is not None and track.spans and class_of(track.keys, 0) != type_name:
        raise FcharFormatError(translate("FcharDocument", "A track holds keys of one class"))
    span = (max(frame, 0), max(frame, 0) + rules(document.rsz.game_version)["authoring"]["key_frames"])
    if track is not None and _overlaps([span], track.spans):
        raise FcharFormatError(translate("FcharDocument", "A key of this track already covers frame {0}: add the key "
                                                          "in another track").format(span[0]))
    text = translate("FcharDocument", "Add key")
    with document.macro(text):
        new = track is None
        track = Track(0, [], document.rsz.blank(action.data)) if new else track
        insert_keys(document, track, [(created(action.data, type_name), span)], text)
        if new:
            replace_list(document, action, "tracks", [*action.tracks, track], text)
    return track


def add_action(document, style: Style) -> Action:
    authoring = rules(document.rsz.game_version)["authoring"]
    action = Action(next_id({item.id for item in style.actions}), authoring["action_frames"], NONE,
                    document.rsz.blank(document.model.personal), [])
    text = translate("FcharDocument", "Add action")
    with document.macro(text):
        document.push(Objects(document, document.model, action.data, [created(action.data, authoring["action_class"])],
                              text))
        replace_list(document, style, "actions", [*style.actions, action], text)
    return action


def remove_entries(document, data: DataList | CommonData, places: set[int]) -> None:
    kept = [place for place in range(len(data.ids)) if place not in places]
    changes = [(data, "ids", [data.ids[place] for place in kept])]
    if isinstance(data, CommonData):
        changes.append((data, "guids", [data.guids[place] for place in kept]))
    document.push(Objects(document, document.model, data.data, kept, translate("FcharDocument", "Delete entries"),
                          changes=changes))


def move_entry(document, data: DataList | CommonData, place: int, to: int) -> None:
    order = list(range(len(data.ids)))
    order.insert(to, order.pop(place))
    changes = [(data, "ids", [data.ids[at] for at in order])]
    if isinstance(data, CommonData):
        changes.append((data, "guids", [data.guids[at] for at in order]))
    document.push(Objects(document, document.model, data.data, order, translate("FcharDocument", "Move entry"),
                          changes=changes))
