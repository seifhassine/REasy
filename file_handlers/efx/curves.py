"""See docs/internals/efx-editor.md, Animation."""

from __future__ import annotations

import bisect
import math

from PySide6.QtCore import QCoreApplication

lazy from file_handlers.clip.evaluation import hermite_parameter, hermite_value
lazy from file_handlers.clip.rules import PropertyType
lazy from file_handlers.native_math import f32

from . import edits
from .document import EfxDocument, SetValues
from .errors import EfxFormatError
from .items import CLIP
from .model import Container, Effect, Item
from .rules import timeline_rules
from .schema import editor_table, label
from .structure import extras_of

_HANDLES = ("startX", "startY", "endX", "endY")


translate = QCoreApplication.translate


def key_types(rules) -> dict[str, int]:
    kinds = {member["name"]: member["value"] for member in rules.enums["via.effect.detail.ClipKeyType"]}
    return {name: kinds[kind] for kind, names in editor_table()["clipKeyTypes"].items() for name in names}


def interpolations(rules) -> dict[str, int]:
    return {member["name"]: member["value"] for member in rules.enums["via.InterpolationType"]}


def is_integer(rules, prop: dict) -> bool:
    return isinstance(rules.clip_values[prop["type"]].blank()["value"], int)


def sample(rules, prop: dict, frame: float) -> float:
    keys, modes = prop["keys"], interpolations(rules)
    at = bisect.bisect_right([key["frame"] for key in keys], frame) - 1
    if at < 0 or at + 1 == len(keys):
        return keys[max(at, 0)]["value"]
    left, right = keys[at], keys[at + 1]
    if left["interpolatorType"] == modes["Linear"]:
        span = right["frame"] - left["frame"]
        ratio = (frame - left["frame"]) / span if span else 0.0
        value = (1.0 - ratio) * left["value"] + right["value"] * ratio
    elif left["interpolatorType"] == modes["Hermite"]:
        player = timeline_rules(rules.version)
        ratio = hermite_parameter(left["frame"], right["frame"], frame, left["startX"], left["endX"],
                                  player["hermite"])
        value = hermite_value(PropertyType.F32, left["value"], right["value"], ratio, left["startY"], left["endY"],
                              player)
    else:
        return left["value"]
    return math.floor(value + 0.5) if is_integer(rules, prop) else value


def with_mode(rules, key: dict, mode: int, span: float = 1.0, rise: float = 0.0) -> dict:
    out = {name: value for name, value in key.items() if name not in _HANDLES} | {"interpolatorType": mode}
    if mode == interpolations(rules)["Hermite"]:
        out.update({name: key.get(name, f32(value)) for name, value in zip(_HANDLES, (span, rise, -span, -rise))})
    return out


def _split(rules, left: dict, right: dict, frame: float) -> tuple[dict, dict]:
    at = hermite_parameter(left["frame"], right["frame"], frame, left["startX"], left["endX"],
                           timeline_rules(rules.version)["hermite"])

    def slope(start: float, end: float, out: float, into: float) -> float:
        cubic, square = 2 * start - 2 * end + out - into, 3 * end - 3 * start - 2 * out + into
        return 3 * cubic * at * at + 2 * square * at + out
    across = slope(left["frame"], right["frame"], left["startX"], left["endX"])
    up, rest = slope(left["value"], right["value"], left["startY"], left["endY"]), 1 - at
    return ({**left, **dict(zip(_HANDLES, map(f32, (at * left["startX"], at * left["startY"], -at * across,
                                                    -at * up))))},
            dict(zip(_HANDLES, map(f32, (rest * across, rest * up, rest * left["endX"], rest * left["endY"])))))


def with_key(rules, prop: dict, frame: float, value) -> list[dict]:
    keys, modes = prop["keys"], interpolations(rules)
    at = sum(key["frame"] < frame for key in keys)
    made = {"frame": frame, "value": value, "interpolatorType": keys[at - 1]["interpolatorType"] if at else
            modes["Linear"]}
    if not 0 < at < len(keys) or made["interpolatorType"] != modes["Hermite"]:
        span, rise = (keys[at]["frame"] - frame, keys[at]["value"] - value) if at < len(keys) else (1.0, 0.0)
        return [*keys[:at], with_mode(rules, made, made["interpolatorType"], span, rise), *keys[at:]]
    left, handles = _split(rules, keys[at - 1], keys[at], frame)
    return [*keys[:at - 1], left, {**made, **handles}, *keys[at:]]


def masks(rules, holder: Item) -> tuple[bool, list[str]]:
    counted = "flags" in holder.fields and any(
        extra["kind"] == "clip" and any(name == "flags" for name, _ in extra.get("if", ()))
        for extra in extras_of(rules.items[holder.type]))
    return counted, [name for name in editor_table()["materialRowMasks"] if name in holder.fields]


def store(document: EfxDocument, holder: Item, clip: list, text: str, merge=None, structural: bool = False,
          rows: dict | None = None) -> None:
    for prop in clip:
        frames = [key["frame"] for key in prop["keys"]]
        if any(later <= earlier for earlier, later in zip(frames, frames[1:])):
            raise EfxFormatError(translate("EfxCurves", "the keys of a curve stand at different frames, in order"))
    before = holder.extras.get("clip", ())
    held = [key["frame"] for prop in before for key in prop["keys"]]
    last = max((key["frame"] for prop in clip for key in prop["keys"]), default=0.0)
    fields = {"maxFrame": holder.fields["maxFrame"]}
    if fields["maxFrame"] == max(held, default=0.0) or fields["maxFrame"] < last:
        fields["maxFrame"] = last
    counted, row_masks = masks(document.rules, holder)
    if counted and len(clip) != len(before):
        fields["flags"] = (1 << len(clip)) - 1
    for name in row_masks if rows else ():
        fields[name] = (1 << len(next(iter(rows.values())))) - 1
    document.push(SetValues(document, [(holder, holder.extras, {"clip": clip, **(rows or {})}),
                                       (holder, holder.fields, fields)], text, merge, structural))


def set_keys(document: EfxDocument, holder: Item, track: int, keys: list[dict], text: str, merge=None) -> None:
    clip = holder.extras["clip"]
    store(document, holder, [*clip[:track], {**clip[track], "keys": keys}, *clip[track + 1:]], text, merge)


def add_property(document: EfxDocument, effect: Effect, container: Container, base: Item, name: str) -> None:
    rules = document.rules
    kind = key_types(rules).get(name)
    if kind is None:
        raise EfxFormatError(translate(
            "EfxCurves", "no shipped effect animates {0}, so the type of its keys is not known").format(label(name)))
    text = translate("EfxCurves", "Animate {0}").format(label(name))
    with document.macro(text):
        own = any(extra["kind"] == "clip" for extra in extras_of(rules.items[base.type]))
        holder = base if own else edits.companion(document, effect, container, base, CLIP)
        key = {"frame": 0.0, "interpolatorType": interpolations(rules)["Linear"],
               **rules.clip_values[kind].blank()}
        named = [prop for prop in holder.extras.get("clip", ()) if "name" in prop]
        store(document, holder, [*named, {"type": kind, "name": name, "keys": [key]},
                                 *(prop for prop in holder.extras.get("clip", ()) if "name" not in prop)], text,
              structural=True)


def remove_property(document: EfxDocument, container: Container, holder: Item, name: str) -> None:
    text = translate("EfxCurves", "Remove the animation of {0}").format(label(name))
    with document.macro(text):
        store(document, holder, [prop for prop in holder.extras["clip"] if prop.get("name") != name], text,
              structural=True)
        edits.prune(document, container, holder)
