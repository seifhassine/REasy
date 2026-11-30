"""See docs/internals/efx-editor.md, Schema."""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass, replace
from types import MappingProxyType

lazy from file_handlers.layout_codec import load_table
lazy from file_handlers.native_math import f32
lazy from utils.enum_manager import FlagMembers
lazy from utils.hash_util import murmur3_hash

from .errors import EfxFormatError
from .expression import Grammar
from .items import EXPRESSION
from .rules import DATA_DIRECTORY, effect_rules


@functools.cache
def editor_table() -> dict:
    return load_table(DATA_DIRECTORY, "editor", EfxFormatError)


def name_hash(name: str) -> int:
    return int(name[1:], 16) if name.startswith("#") else murmur3_hash(name.encode("utf-8"))


def _members(rules, name: str) -> dict[str, int]:
    return {member["name"]: member["value"] for member in rules.enums[name]}


@functools.cache
def grammar(version: int) -> Grammar:
    rules, table = effect_rules(version), editor_table()
    identifiers = _members(rules, "via.eq.Var.Identifier")
    operators = _members(rules, "via.eq.Operator.Type")
    return Grammar(
        rules.tokens, {table["operators"][name]: value for name, value in operators.items()},
        next(iter(_members(rules, "via.eq.UnaryOperator.Type").values())),
        {name.casefold(): (value, name, len(table["functions"][name]))
         for name, value in _members(rules, "via.eq.Function.Type").items() if name in table["functions"]},
        {name: {"hashID": name_hash(name), "value": f32(entry["value"]), "identifier": identifiers[entry["identifier"]]}
         for name, entry in table["variables"].items() if version in entry["versions"]},
        identifiers["None"])


@functools.cache
def engine_names() -> dict[int, str]:
    return {name_hash(name): name for name in editor_table()["variables"] if not name.startswith("#")}


EXTERN = ".extern"
_RANGES = {f"{sign}{bits}": (-(1 << bits - 1), (1 << bits - 1) - 1) if sign == "i" else (0, (1 << bits) - 1)
           for sign in "iu" for bits in (8, 16, 32, 64)}
_SHAPES = {"f32": "float", "f16": "half", "f64": "double"}
_WORD = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z\d])(?=[A-Z][a-z])|(?<=[A-Za-z])(?=\d)")
_GROUPS = (("s", "r"), ("x", "y", "z", "w"), ("x", "y", "z"), ("x", "y"), ("min", "max"))
_BOUNDS = ("min", "max")


@dataclass(frozen=True, slots=True)
class Part:
    key: str
    index: int | None = None
    kind: str = "int"
    label: str = ""
    enum: str = ""
    low: int = 0
    high: int = 0
    mask: int = 0
    extern: str = ""


@dataclass(frozen=True, slots=True)
class Member:
    name: str
    parts: tuple[Part, ...]
    section: str = ""
    color: bool = False


def color_of(word: int) -> tuple[int, int, int, int]:
    return word & 0xFF, word >> 8 & 0xFF, word >> 16 & 0xFF, word >> 24 & 0xFF


def word_of(color: tuple[int, int, int, int]) -> int:
    return color[0] | color[1] << 8 | color[2] << 16 | color[3] << 24


def _axis(part: str) -> str:
    stem, _, index = part.rstrip("]").partition("[")
    return stem + "XYZ"[int(index)] if part.endswith("]") and stem in editor_table()["axes"] else part


def label(name: str) -> str:
    words = [word if word.isupper() else word.lower() for part in name.split(".")
             for word in _WORD.sub(" ", _axis(part).replace("]", "").replace("[", " ")).split()]
    return " ".join(words)[:1].upper() + " ".join(words)[1:]


def _shape(field: dict, kind: str) -> str:
    if field.get("bool"):
        return "bool"
    if field.get("enum"):
        return "enum"
    if kind == "u32" and field["name"].rpartition(".")[2] in editor_table()["colorWords"]:
        return "color"
    return _SHAPES.get(kind, "int")


def _field_parts(field: dict, externs: set[str], enums: dict) -> tuple[Part, ...]:
    kind, _, count = field["type"].partition("x")
    name, enum = field["name"], field.get("enum", "")
    low, high = _RANGES.get(kind, (0, 0))
    shape = _shape(field, kind)
    slots = [(None, f"{name}{EXTERN}")] if not count else [(at, f"{name}[{at}]{EXTERN}") for at in range(int(count))]
    if enum and isinstance(enums[enum], FlagMembers):
        return tuple(Part(name, at, "flag", member["name"], enum, mask=member["value"])
                     for at, _ in slots for member in enums[enum] if member["value"])
    return tuple(Part(name, at, shape, "", enum, low, high, extern=flag if flag in externs else "")
                 for at, flag in slots)


def _bit_rows(field: dict, skipped, externs: set[str]) -> list[Member]:
    bits = [(size, name) for _, size, name in field["bits"] if name not in skipped and not name.endswith(EXTERN)]
    stems = {name.rpartition(".")[0] for _, name in bits}
    if len(stems) == 1 and [(size, name.rpartition(".")[2]) for size, name in bits] == [(8, leaf) for leaf in "rgba"]:
        stem = stems.pop()
        return [Member(stem, tuple(Part(name, None, "int", name[-1].upper(), high=0xFF,
                                        extern=f"{stem}{EXTERN}" if f"{stem}{EXTERN}" in externs else "")
                                   for _, name in bits), color=True)]
    enums = field.get("enums", {})
    return [Member(name, (Part(name, None, "enum" if name in enums else "bool" if size == 1 else "int", "",
                               enums.get(name, ""), high=(1 << size) - 1),), field.get("name", ""))
            for size, name in bits]


def _grouped(rows: list[Member], leaves: dict[str, str], bounds: frozenset[str]) -> list[Member]:
    out, at = [], 0
    while at < len(rows):
        stem = rows[at].name.rpartition(".")[0]
        run = next((rows[at:at + len(group)] for group in _GROUPS if stem and tuple(
            row.name.rpartition(".")[2] for row in rows[at:at + len(group)] if len(row.parts) == 1 and
            row.name.rpartition(".")[0] == stem and not row.section) == group), None)
        if run is None:
            out.append(rows[at])
            at += 1
        else:
            names = _BOUNDS if rows[at].name in bounds else [row.name.rpartition(".")[2] for row in run]
            out.append(Member(stem, tuple(replace(row.parts[0], label=leaves[name]) for row, name in zip(run, names))))
            at += len(run)
    return out


@functools.cache
def range_names(version: int, kind: str) -> frozenset[str]:
    codec = effect_rules(version).items.get(kind + EXPRESSION)
    slots = {slot.rpartition(".")[2].casefold() for extra in codec.extras if extra["kind"] == "solvers"
             for slot in extra["slots"]} if codec else set()
    return frozenset(name for name in slots if name + "range" in slots)


def members(layout, record: dict, hidden=frozenset(), enums: dict = MappingProxyType({}),
            ranges: frozenset[str] = frozenset(), bounds: frozenset[str] = frozenset()) -> list[Member]:
    externs, skipped = {flag for flag, _ in layout.externs}, layout.filler.keys() | hidden
    rows, leaves = [], editor_table()["leaves"]
    for field in sorted(layout.members(record), key=lambda field: field["at"]):
        if "bits" in field:
            rows += _bit_rows(field, skipped, externs)
        elif field.get("name") and field["name"] not in skipped:
            parts = _field_parts(field, externs, enums)
            if len(parts) == 2 and f"{field['name']}[0]" in bounds:
                parts = tuple(replace(part, label=leaves[name]) for part, name in zip(parts, _BOUNDS))
            elif len(parts) == 2 and _axis(field["name"].rpartition(".")[2]).casefold() in ranges:
                parts = (parts[0], replace(parts[1], label=leaves["r"]))
            rows.append(Member(field["name"], parts))
    return _grouped(rows, leaves, bounds)
