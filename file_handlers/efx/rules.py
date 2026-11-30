"""See docs/internals/efx-format.md."""

from __future__ import annotations

import functools
from dataclasses import dataclass

lazy from file_handlers.clip.rules import profile
lazy from file_handlers.clip.rules import supported_versions as clip_versions
lazy from file_handlers.layout_codec import load_table
lazy from utils.enum_manager import FlagMembers, game_enum_definitions

from .errors import EfxFormatError
from .items import ItemCodec
from .records import Layout

DATA_DIRECTORY = "resources/data/efx"
_RECORDS = ("header", "extern_parameter", "binding_parameter", "action", "field", "emitter", "group", "solver_header",
            "solver_variable", "solver_token", "string_token", "clip_property", "clip_key", "hermite")


@dataclass(frozen=True, slots=True)
class EffectRules:
    version: int
    games: tuple[str, ...]
    records: dict[str, Layout]
    clip_values: tuple[Layout, ...]
    behavior_values: dict[int, Layout | tuple]
    behavior_elements: dict[int, int | None]
    hermite: int
    tokens: dict[str, int]
    string_tokens: dict[str, int]
    group_levels: int
    item_size: bool
    extern_types: frozenset[int]
    extern_text: int | None
    item_types: tuple[str, ...]
    item_numbers: dict[str, int]
    items: dict[str, ItemCodec]
    structs: dict[str, Layout]
    enums: dict[str, list]

    def item_codec(self, kind: int) -> ItemCodec:
        name = self.item_types[kind] if kind < len(self.item_types) else None
        if name not in self.items:
            raise EfxFormatError(f"item type {kind} ({name}) has no layout for version {self.version}")
        return self.items[name]


@functools.cache
def _table(name: str) -> dict:
    return load_table(DATA_DIRECTORY, name, EfxFormatError)


def _tables() -> tuple[dict, dict, dict, dict]:
    return tuple(map(_table, ("versions", "layouts", "items", "enums")))


def supported_versions() -> tuple[int, ...]:
    return tuple(sorted(map(int, _table("versions")["versions"])))


@functools.cache
def effect_rules(version: int) -> EffectRules:
    versions, layouts, items, table = _tables()
    entry = versions["versions"].get(str(version))
    if entry is None:
        raise EfxFormatError(f".efx version {version} is not supported")
    container = layouts["containers"][entry["container"]]
    enums = {**game_enum_definitions(entry["enums"], namespace="via."),
             **{name: spec["members"] for name, revisions in table["enums"].items() for spec in revisions.values()
                if version in spec["versions"]}}
    enums.update({name: FlagMembers(enums[name]) for name in table["masks"] if name in enums})
    item_types = tuple(entry["item_types"]) if "item_types" in entry else tuple(member["name"] for member in sorted(
        enums["via.effect.graph.ItemType"], key=lambda member: member["value"]))
    externs = {member["name"]: member["value"] for member in enums["via.effect.detail.ExternType"]}
    codecs = {name: ItemCodec(name, spec) for name, revisions in items["items"].items()
              for spec in revisions.values() if version in spec["versions"]}
    structs = {name: spec for name, revisions in items["structs"].items() for spec in revisions.values()
               if version in spec["versions"]}
    return EffectRules(version, tuple(entry["games"]),
                       {name: Layout(name, container[name]) for name in _RECORDS if name in container},
                       tuple(Layout("clip value", spec) for spec in container["clip_values"]),
                       *_behavior_values(container["behavior_values"], structs["PtBehaviorValue"], enums),
                       _values(enums["via.InterpolationType"])["Hermite"],
                       _values(enums["via.eq.Token.Type"]), _values(enums.get("via.eq.StringTokenType", ())),
                       container["group_levels"], container["item_size"],
                       frozenset(externs.values()), externs.get("String"), item_types,
                       {name: number for number, name in enumerate(item_types)}, codecs,
                       {name: Layout(name, spec) for name, spec in structs.items()}, enums)


@functools.cache
def timeline_rules(version: int) -> dict:
    games = set(effect_rules(version).games)
    return next(profile(clip).player for clip in clip_versions() if games & set(profile(clip).games))


def _values(members) -> dict[str, int]:
    return {member["name"]: member["value"] for member in members}


def _behavior_values(entries: list, header: dict, enums: dict) -> tuple[dict, dict]:
    table = {entry["name"]: entry for entry in entries}
    enum = next(field["enum"] for field in header["fields"] if field.get("name") == "type")
    kinds = [(member["value"], table[member["name"]]) for member in enums[enum] if member["name"] in table]
    return ({kind: tuple(map(tuple, entry["texts"])) if "texts" in entry else
             Layout(f"PtBehavior {entry['name']} value", entry) for kind, entry in kinds},
            {kind: None if entry.get("members") else entry.get("element", 1) for kind, entry in kinds})
