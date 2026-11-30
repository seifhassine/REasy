"""See docs/internals/efx-motion.md, Mesh draws."""

from __future__ import annotations

import re
import struct
from collections.abc import Callable
from dataclasses import dataclass

from .dxil_metadata import native_float_literal

_TABLE = re.compile(r"^; (\w+)\s+(cbuffer|texture)\s+\S+\s+\S+\s+[A-Z]+(\d+)\s+[a-z]+(\d+)(?:,space(\d+))?\s+\d+\s*$",
                    re.M)
_BOUND = re.compile(r"(%\d+) = call %dx\.types\.Handle @dx\.op\.createHandleFromBinding\(i32 217, %dx\.types\.ResBind "
                    r"(?:zeroinitializer|\{ i32 (\d+), i32 -?\d+, i32 (\d+), i8 (\d) \})")
_RANGE = re.compile(r"(%\d+) = call %dx\.types\.Handle @dx\.op\.createHandle\(i32 57, i8 (\d), i32 (\d+),")
_ANNOTATE = re.compile(r"(%\d+) = call %dx\.types\.Handle @dx\.op\.annotateHandle\(i32 216, %dx\.types\.Handle (%\d+),")
_LOAD = re.compile(r"(%\d+) = call %dx\.types\.CBufRet\.(\w+)(\.8)? @dx\.op\.cbufferLoadLegacy\.\w+\(i32 59, "
                   r"%dx\.types\.Handle (%\d+), i32 (\d+)\)")
_LANE = re.compile(r"(%\d+) = extractvalue %dx\.types\.CBufRet\.[\w.]+ (%\d+), (\d)")
_NUMBER = re.compile(r"-?\d+(\.\d+e[+-]\d+)?|0x[0-9A-Fa-f]{16}")
_COMPARE = re.compile(r"(%\d+) = ([fi])cmp (?:fast )?(\w+) \w+ ([^,]+), (\S+)")
_LOGIC = re.compile(r"(%\d+) = (and|or|xor) i1 ([^,]+), (\S+)")
_SAMPLED = re.compile(r"@dx\.op\.(?:sample\w*|textureLoad|textureGather\w*)\.\w+\(i32 \d+, %dx\.types\.Handle (%\d+),")
_LABEL = re.compile(r"^; <label>:(\d+)")
_ORDER = {"eq": "__eq__", "ne": "__ne__", "gt": "__gt__", "ge": "__ge__", "lt": "__lt__", "le": "__le__"}


@dataclass(frozen=True, slots=True)
class TextureReach:
    targets: frozenset[str]
    edges: dict[str, tuple[str, ...]]
    branches: dict[str, tuple[str, str, str]]
    terms: dict[str, tuple]

    def reached(self, word: Callable[[str, int], bytes | None]) -> bool:
        seen, todo = set(), ["%0"]
        while todo:
            block = todo.pop()
            if block in seen:
                continue
            seen.add(block)
            if block in self.targets:
                return True
            if block in self.branches:
                condition, taken, other = self.branches[block]
                value = self._value(condition, word)
                todo += [taken] if value is True else [other] if value is False else [taken, other]
            else:
                todo += self.edges.get(block, ())
        return False

    def _value(self, name: str, word) -> bool | None:
        if name in ("true", "false"):
            return name == "true"
        term = self.terms.get(name)
        if term is None or term[0] == "word":
            return None
        if term[0] == "logic":
            left, right = self._value(term[2], word), self._value(term[3], word)
            if term[1] == "and":
                return False if False in (left, right) else None if None in (left, right) else True
            if term[1] == "or":
                return True if True in (left, right) else None if None in (left, right) else False
            return None if None in (left, right) else left != right
        _compare, kind, order, left, right = term
        signed = kind == "i" and order[0] == "s"
        order = order[1:] if order[0] in "ousu" and order[1:] in _ORDER else order
        if order not in _ORDER:
            return None
        values = [self._number(side, kind, signed, word) for side in (left, right)]
        return None if None in values else getattr(values[0], _ORDER[order])(values[1])

    def _number(self, side: str, kind: str, signed: bool, word) -> float | int | None:
        term = self.terms.get(side)
        if term is None and _NUMBER.fullmatch(side):
            return struct.unpack("<i" if signed else "<I", struct.pack("<I", int(side) & 0xFFFFFFFF))[0] \
                if kind == "i" else native_float_literal(side)
        if term is None or term[0] != "word":
            return None
        raw = word(term[1], term[2])
        return None if raw is None else struct.unpack(
            "<f" if term[3] == "f32" else "<i" if signed else "<I", raw)[0]


def _handles(text: str) -> tuple[set[str], dict[str, str | None]]:
    by_bind, by_range = {}, {}
    for name, kind, number, lower, space in _TABLE.findall(text):
        resource = 2 if kind == "cbuffer" else 0
        by_bind[resource, int(lower), int(space or 0)], by_range[resource, int(number)] = name, name
    handles = {value: by_bind.get((int(kind or 0), int(lower or 0), int(space or 0)))
               for value, lower, space, kind in _BOUND.findall(text)}
    handles.update((value, by_range.get((int(kind), int(number)))) for value, kind, number in _RANGE.findall(text))
    for value, parent in _ANNOTATE.findall(text):
        handles[value] = handles.get(parent)
    return set(by_bind.values()), handles


def constant_reads(text: str, buffer: str) -> frozenset[int]:
    handles = _handles(text)[1]
    loads = {value: (int(row) * 16, 2 if eight else 8 if scalar[1:] == "64" else 4)
             for value, scalar, eight, handle, row in _LOAD.findall(text) if handles.get(handle) == buffer}
    return frozenset(loads[source][0] + int(lane) * loads[source][1]
                     for _value, source, lane in _LANE.findall(text) if source in loads)


def texture_reach(text: str, texture: str) -> TextureReach | None:
    declared, handles = _handles(text)
    if texture not in declared:
        return None
    loads = {value: (handles.get(handle), int(row) * 16, scalar)
             for value, scalar, _eight, handle, row in _LOAD.findall(text) if scalar in ("f32", "i32")}
    terms = {value: ("word", loads[source][0], loads[source][1] + int(lane) * 4, loads[source][2])
             for value, source, lane in _LANE.findall(text) if source in loads}
    terms.update((value, ("compare", kind, order, left, right))
                 for value, kind, order, left, right in _COMPARE.findall(text))
    terms.update((value, ("logic", op, left, right)) for value, op, left, right in _LOGIC.findall(text))
    block, targets, edges, branches, switching = "%0", set(), {}, {}, None
    for line in text.split("\n"):
        stripped = line.strip()
        if label := _LABEL.match(line):
            block = f"%{label.group(1)}"
        elif switching is not None:
            switching += re.findall(r"label (%\d+)", stripped)
            if stripped.startswith("]"):
                edges[block], switching = tuple(switching), None
        elif stripped.startswith("switch "):
            switching = re.findall(r"label (%\d+)", stripped)
        elif stripped.startswith("br i1 "):
            condition, taken, other = re.match(r"br i1 ([^,]+), label (%\d+), label (%\d+)", stripped).groups()
            branches[block] = condition, taken, other
        elif stripped.startswith("br label "):
            edges[block] = (stripped.split()[2].rstrip(","),)
        elif stripped.startswith("ret "):
            edges[block] = ()
        for handle in _SAMPLED.findall(stripped):
            if handles.get(handle) in (texture, None):
                targets.add(block)
    return TextureReach(frozenset(targets), edges, branches, terms)


__all__ = ["TextureReach", "constant_reads", "texture_reach"]
