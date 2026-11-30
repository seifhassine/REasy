"""See docs/internals/efx-motion.md, Draw constant."""

from __future__ import annotations

import numpy as np

lazy import fastparticles

from .plan import resolved
from .words import passes

_LANED = {"float", "add", "unit", "scaled", "zero", "ssr", "negated", "color", "halves", "packed", "clock", "cosine",
          "inverse", "ratio", "most", "cycle", "exp2", "literal", "spin", "blur", "flipped"}


def _filled(ops, names: list[str]):
    if isinstance(ops, str):
        return ops.format(*names)
    return [_filled(op, names) for op in ops] if isinstance(ops, list) else ops


class Constant:
    def __init__(self, items: dict[str, dict], words: dict[str, int], inputs: dict, rules: dict, steps: dict, uvs,
                 parameters: dict):
        self.rules, self.items, self.words, self.inputs, self.uvs = rules, items, words, inputs, uvs
        self.parameters, self.states, self.loaded, self.registers, self.render = parameters, {}, False, {}, None
        self.places = {name: offset for name, offset, _ in rules["members"]}
        self.driven = {name: {field: key for key, field in steps[name]["members"].items()}
                       for name in items if name in steps and "members" in steps[name]}
        self.driven |= {name: {field: key for key, field in keys.items()} for name, keys in rules["driven"].items()
                        if name in items}
        self.engine = fastparticles.Constant()
        self.base = bytearray(bytes.fromhex("".join(rules["template"])))
        self.engine.load(*self._compiled([(rules["setup"].get(name, ()), name) for name in items], {}))
        self.engine.run(self.base, None, 0.0)
        self.data = bytearray(self.base)

    def value(self, name: str | None, field: str, instances: dict):
        if name is None or field in self.inputs:
            return self.inputs[field]
        base, _, lane = field.rpartition("[") if field.endswith("]") else (field, "", "")
        held, key = instances.get(name), base[1:] if base[0] == "@" else self.driven.get(name, {}).get(base)
        if held is not None and key is not None:
            return held.held[key][int(lane[:-1] or 0)]
        if lane:
            fields = self.items[name]
            return fields[base][int(lane[:-1])] if base in fields else fields[f"{base}.{'xyz'[int(lane[:-1])]}"]
        return resolved(self.items[name], {field: 0.0}, field, self.parameters)[0][0]

    def _source(self, out: tuple, name: str | None, field) -> int:
        values, slots, instances, lagged = out[1:]
        if isinstance(field, str) and (name, field) in self.registers:
            return self.registers[name, field]
        if isinstance(field, str) and name is not None and field not in self.inputs:
            base, _, lane = field.rpartition("[") if field.endswith("]") else (field, "", "")
            held, key = instances.get(name), base[1:] if base[0] == "@" else self.driven.get(name, {}).get(base)
            if held is not None and key is not None:
                slots.append((held.held, key, int(lane[:-1] or 0), self.value(name, field, {}) if lagged else None))
                return -len(slots)
        values.append(self.value(name, field, {}) if isinstance(field, str) else field)
        return len(values) - 1

    def _compiled(self, groups: list, instances: dict) -> tuple[list, list, list]:
        out = [], [], [], instances, False
        for ops, name in groups:
            self._emit(ops, name, out)
        return out[:3]

    def _emit(self, ops: list, name: str | None, out: tuple) -> None:
        program = out[0]

        def got(*fields) -> list[int]:
            return [self._source(out, name, field) for field in fields]
        for kind, *args in ops:
            if kind == "use":
                helper, *names = args
                self._emit(_filled(self.rules["helpers"][helper], names), name, out)
            elif kind == "when":
                test, held, *other = args
                fields = self.inputs if name is None else self.items[name] | self.inputs
                self._emit(held if passes(test, fields, self.words) else (other[0] if other else ()), name, out)
            elif kind in _LANED:
                member, lane, *fields = args
                state = [self.states.setdefault((member, lane), len(self.states))] if kind == "spin" else []
                program.append(("float" if kind == "literal" else kind, self.places[member] + 4 * lane, *state,
                                *got(*fields)))
            elif kind == "tinted":
                self._tinted(args, name, out)
            elif kind == "of":
                self._emit(args[1] if args[0] in self.items else (), args[0], out)
            elif kind == "lagging":
                order = list(self.items)
                later = args[0] in self.items and order.index(args[0]) > order.index(name)
                self._emit(args[1], name, (*out[:4], later))
            elif kind == "clip":
                self._clip(args, name, out)
            else:
                self._placed(kind, self.places[args[0]], args, got, out)

    def _placed(self, kind: str, at: int, args: list, got, out: tuple) -> None:
        program = out[0]
        if kind in ("byte", "or", "nonzero"):
            program.append((kind, at, args[1], *got(args[2])))
        elif kind in ("mark", "unmark"):
            program.append(("mark", at, args[1], int(kind == "mark")))
        elif kind in ("bits", "word"):
            _, low, field, width, start = (*args, *(1, 0)[len(args) - 3:])
            program.append(("bits", at, low, (1 << width) - 1, start,
                            *got(field if kind == "bits" else self.words[field])))
        elif kind == "copy":
            program.append(("copy", at, self.places[args[1]], args[2]))
        elif kind == "flag":
            _, low, source, start, width = args
            program.append(("flag", at, low, self.places[source], start, width))
        elif kind == "turned":
            _, field, least = args
            program.append(("turned", at, *got(*(f"{field}[{lane}]" for lane in range(3)), least)))
        elif kind == "corrected":
            _, mode, high, low, curve, scales, *rest = args
            program.append(("corrected", at, *got(mode, high, low, curve, *scales, *rest)))
        elif kind in ("times", "position"):
            program.append((kind, at, *got(*args[1:])))
        elif kind == "stretch":
            program.append((kind, at, self.places[args[1]], *got(*args[2:])))
        elif kind == "rect":
            _, word, low = args
            rows = [] if self.uvs is None else self.uvs.sequences
            patterns = rows[min(self.words[word] >> low & 0xFF, len(rows) - 1)].patterns if rows else []
            row = [np.float32(value) for value in ((patterns[0].left, patterns[0].top, patterns[0].right,
                                                    patterns[0].bottom) if patterns else (0, 0, 0, 0))]
            program += [("float", at, *got(row[2] - row[0])), ("float", at + 4, *got(row[3] - row[1]))]
        else:
            raise KeyError(kind)

    def _clip(self, args: list, name: str, out: tuple) -> None:
        owner, loop, last, speed, lanes = args
        program, values, slots = out[:3]
        fields, owned = self.items[name], self.items[owner]
        tracks = {track["name"]: track["keys"] for track in fields["clip"] if "name" in track}
        step = ["clip", 0, self.states.setdefault(name, len(self.states)), fields[loop],
                *(self._source(out, name, field) for field in (last, speed))]
        for track, *names in lanes:
            if track in tracks:
                slots.append((None, None, 0, self.value(owner, next(held for held in names if held in owned), {})))
                self.registers |= {(owner, held): -len(slots) for held in names}
                values.append(tuple(value for key in tracks[track] for value in (
                    key["frame"], key["interpolatorType"], key["value"],
                    *(key.get(handle, 0.0) for handle in ("startX", "startY", "endX", "endY")))))
                step += [len(values) - 1, -len(slots)]
        program.append(tuple(step))

    def _tinted(self, args: list, name: str | None, out: tuple) -> None:
        member, color, rate, word, low, *source = args
        program, values = out[:2]
        tint = self._source(out, *source[0][1:3]) if source else self._source(out, name, (255,) * 4)
        step = ("tinted", self.places[member], self._source(out, name, color), self._source(out, name, rate),
                self.words[word] >> low & 1, tint)
        if source and source[0][0] == "clip":
            lanes, loop, last, speed = source[0][3:]
            fields, handles = self.items[name], ("startX", "startY", "endX", "endY")
            tracks = {track["name"]: track["keys"] for track in fields["clip"] if "name" in track}
            values += [fields[last], speed, *(None if lane not in tracks else tuple(
                value for key in tracks[lane] for value in (
                    key["frame"], key["interpolatorType"], key["value"], *(key.get(handle, 0.0) for handle in handles)))
                for lane in lanes)]
            step += (self.states.setdefault(member, len(self.states)), fields[loop],
                     *range(len(values) - len(lanes) - 2, len(values)))
        program.append(step)

    def rendered(self) -> bytes:
        if self.render is None:
            self.render = fastparticles.Constant()
            self.render.load(*self._compiled([(self.rules["render"], None)], {}))
        held = bytearray(self.data)
        self.render.run(held, None, 0.0)
        return bytes(held)

    def current(self, instances: dict, final, delta) -> bytes:
        if not self.loaded:
            self.engine.load(*self._compiled([(self.rules["executor"], None), *(
                (self.rules["update"].get(name, ()), name) for name in self.items), *(
                (ops, name) for name, ops in self.rules["after"] if name is None or name in self.items)], instances))
            self.loaded = True
        self.engine.run(self.data, final, delta)
        return bytes(self.data)
