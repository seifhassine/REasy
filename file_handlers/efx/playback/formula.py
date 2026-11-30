"""See docs/internals/efx-playback.md, Formulas."""

from __future__ import annotations

from dataclasses import dataclass

lazy import fastparticles
lazy import numpy as np

lazy from file_handlers.engine_math import crt

from ..errors import EfxFormatError
from ..schema import name_hash
from .generator import MASK, UNIT, Generator, field, member, signed, truncated, xorshift

_HALF_TURN, _PI, _RADIAN, _TURN = 0.0055555556900799274, 3.1415927410125732, 0.01745329238474369, 57.2957763671875
_EPSILON, _BYTE = 1.1920928955078125e-07, 255.0
ITEMS = ("SpawnExpression", "LifeExpression", "UVSequenceExpression", "TypeMeshExpression",
         "EmitterShape3DExpression", "PtPathTranslateExpression")


class _Failed(Exception):
    pass


def whole(value) -> int:
    return int(value) if abs(value) < 2147483648 else -2147483648


def _wide(value) -> int:
    return signed(truncated(value))


def rebuilt(shape: dict, rules: dict) -> dict:
    floats = rules["members"] if rules["rebuilt"] else ()
    return shape | {name: _wide(np.float32(shape[name] & MASK)) for name in floats}


def _native(name: str, *values):
    return np.float32(crt(name)(*map(float, values)))


def _least(a, b):
    return a if a < b else b


def _most(a, b):
    return a if a > b else b


def _saturated(x):
    return _least(np.float32(1), _most(np.float32(0), _least(x, np.float32(1))))


def _unit(value):
    return np.float32(0) if value < 0 else np.float32(1) if value > 1 else value


def _quotient(a, b):
    if b == 0:
        raise _Failed
    return a / b


def _shaped(saturate) -> dict:
    def lerp(a, b, rate):
        return saturate(rate) * (b - a) + a

    def smoothstep(low, high, x):
        if low >= x:
            return np.float32(0)
        if x >= high:
            return np.float32(1)
        rate = saturate((x - low) / (high - low))
        return rate * rate * (np.float32(3) - (rate + rate))
    return {"saturate": saturate, "lerp": lerp, "smoothstep": smoothstep}


def _remapped(x, a, b, c, d):
    low, high, start, end = (b, a, d, c) if a > b else (a, b, c, d)
    if low >= x:
        return start
    if x >= high:
        return end
    return (end - start) * _saturated((x - low) / (high - low)) + start


def _lane_divide(a, b):
    scaled = _least(a * np.float32(_BYTE), np.float32(_BYTE))
    if scaled < 0 or not int(scaled) & 0xFF:
        return np.float32(0)
    return np.float32(0) if abs(b) <= np.float32(_EPSILON) else a / b


def lane_byte(lane) -> int:
    scaled = _least(lane * np.float32(_BYTE), np.float32(_BYTE))
    return 0 if scaled < 0 else int(scaled) & 0xFF


def _channel(operator: int, base: int, value: int) -> int:
    if operator == 0:
        return min(base + value, 255)
    if operator == 1:
        return max(base - value, 0)
    if operator == 2:
        return base * value // 255
    if operator == 4:
        return value
    if not value:
        return 0
    byte = np.float32(_BYTE)
    return int(_most(np.float32(0), _least(np.float32(base) / byte / (np.float32(value) / byte) * byte, byte)))


_SHARED = {
    "pow": lambda x, y: _native("powf", x, y),
    "multiply": lambda a, b: a * b,
    "modulo": lambda a, b: _native("fmodf", a, b),
    "add": lambda a, b: a + b,
    "subtract": lambda a, b: a - b,
    "negate": lambda x: -x,
    "sin": lambda x: _native("sinf", x),
    "cos": lambda x: _native("cosf", x),
    "asin": lambda x: _native("asinf", x),
    "acos": lambda x: _native("acosf", x),
    "floor": lambda x: np.floor(x),
    "ceil": lambda x: np.ceil(x),
    "log": lambda x: _native("logf", x),
    "log10": lambda x: _native("log10f", x),
    "exp": lambda x: _native("expf", x),
    "abs": lambda x: np.abs(x),
    "sin_degrees": lambda x: _native("sinf", x * np.float32(_RADIAN)),
    "cos_degrees": lambda x: _native("cosf", x * np.float32(_RADIAN)),
    "asin_degrees": lambda x: _native("asinf", x) * np.float32(_TURN),
    "acos_degrees": lambda x: _native("acosf", x) * np.float32(_TURN),
}
_RT = {**_SHARED, **_shaped(_saturated), "divide": _quotient, "min": _least, "max": lambda a, b: _most(b, a),
       "clamp": lambda x, low, high: low if x < low else _least(x, high)}
_FORMS = {
    "dmc5": {**_SHARED, "divide": lambda a, b: a / b if b != 0 else np.float32(0), "saturate": _unit},
    "re8": {**_RT, **_shaped(_unit), "min": lambda a, b: b if a > b else a,
            "clamp": lambda x, low, high: low if low > x else high if x > high else x},
    "rt": _RT,
    "dd2": {**_RT, "divide": lambda a, b: np.float32(0) if abs(b) <= np.float32(_EPSILON) else a / b,
            "sin_degrees": lambda x: _native("sinf", x * np.float32(_HALF_TURN) * np.float32(_PI)),
            "cos_degrees": lambda x: _native("cosf", x * np.float32(_HALF_TURN) * np.float32(_PI)),
            "remap": _remapped},
}
_LANES = {"dd2": {"negate": lambda x: np.float32(1) - x, "divide": _lane_divide,
                  "lerp": lambda a, b, rate: (b - a) * rate + a}}
_COMBINED = {0: lambda base, value: base + value, 1: lambda base, value: base - value,
             2: lambda base, value: base * value, 3: lambda base, value: base / value, 4: lambda base, value: value}


@dataclass(slots=True)
class Variable:
    hashed: int
    kind: int
    value: object
    lanes: tuple = ()

    def read(self):
        return self.value

    def shade(self):
        return self.lanes


class Readings:
    def __init__(self, rules: dict, seed: int, source: Generator, values: dict, index: int, fixed: bool,
                 pace: int = 1, lanes: dict | None = None):
        self.rules, self.source, self.values = rules, source, values
        self.lanes = {} if lanes is None else lanes
        self.names = {name_hash(name): kind for name, kind in rules["variables"].items()}
        self.step = self.speed = np.float32(pace)
        self.moving, self.delta, self.particle = None, np.float32(0), None
        own, placed = (self.unit(xorshift(xorshift(value & MASK))) for value in (seed, seed + index))
        self.start = placed if fixed or rules["indexed"] else own
        self.shared = placed if rules["indexed"] and not fixed else own

    @staticmethod
    def unit(value: int):
        return np.float32(value) * np.float32(UNIT)

    def refresh(self, variable: Variable, first: bool) -> None:
        kinds, name = self.rules["identifiers"], self.names.get(variable.hashed)
        if variable.kind == kinds["constant"]:
            return
        if variable.kind != kinds["override"]:
            variable.value = np.float32(self.values.get(variable.hashed, 0))
        elif name == "timer" and self.particle is not None:
            variable.value = np.float32(self.particle[3].engine.record(self.particle[0])["frame"])
        elif name == "timer":
            variable.value = (np.float32(0) if first else variable.value) + self.step
        elif name in ("first_random", "first_random_once") and self.particle is not None:
            scale, unit, stride, entry = self.rules["particle_hash"]
            slot, serial, ordinal, _ = self.particle
            self.particle[2] += 1
            seed = int(self.start * np.float32(scale)) + (slot * stride + ordinal * entry & 0xFFFF) + serial
            variable.value = np.float32(xorshift(xorshift(seed & MASK))) * np.float32(unit)
        elif name in ("first_random", "first_random_once"):
            variable.value = (self.unit(self.source.wide()) if first else
                              variable.value if name == "first_random" else np.float32(0))
        elif name == "random":
            variable.value = self.unit(self.source.wide())
        elif name == "signed_random":
            drawn = self.unit(self.source.wide())
            variable.value = drawn + drawn + np.float32(-1)
        elif name == "emitter_speed" and self.moving is not None:
            if (held := self.moving(self.delta)) is not None:
                variable.value = np.float32(held)
        else:
            variable.value = {"play_speed": self.speed, "start_random": self.start,
                              "shared_random": self.shared}.get(name, np.float32(0))

    def lanes_of(self, variable: Variable) -> tuple:
        kinds = self.rules["identifiers"]
        if variable.kind in (kinds["constant"], kinds["override"]):
            return (variable.value,) * 4
        held = self.lanes.get(variable.hashed)
        return (np.float32(0),) * 4 if held is None else held


class Solver:
    def __init__(self, solver: dict, rules: dict):
        kinds, calls, forms = rules["tokens"], rules["calls"], _FORMS[rules["solver"]]
        shades = _LANES[rules["solver"]] if "lanes" in rules else {}
        self.variables = [Variable(entry["hashID"], entry["identifier"], np.float32(entry["value"]))
                          for entry in solver["variables"]]
        places = {variable.hashed: variable for variable in self.variables}
        self.steps, self.shaded, depth = [], [], 0
        for token in solver["tokens"]:
            kind, value = kinds[token["type"]], token["value"]
            if kind == "constant":
                step, shade = (lambda held=np.float32(value): held, 0), (lambda held=np.float32(value): (held,) * 4, 0)
            elif kind == "variable":
                step, shade = (places[value].read, 0), (places[value].shade, 0)
            elif value < len(calls[kind]):
                call = forms[calls[kind][value]]
                step = (call, call.__code__.co_argcount)
                shade = (lambda *lanes, call=shades.get(calls[kind][value], call): tuple(
                    call(*lane) for lane in zip(*lanes)), step[1])
            else:
                raise EfxFormatError(f"{kind} {value} is not one the game's formulas have")
            if step[1] > depth:
                raise EfxFormatError("a formula that takes more values than it has makes the game step outside its "
                                     "stack")
            depth += 1 - step[1]
            self.steps.append(step)
            self.shaded.append(shade)

    def result(self, first: bool, readings: Readings):
        for variable in self.variables:
            readings.refresh(variable, first)
        return self.solved(self.steps, np.float32(0))

    def lanes(self, first: bool, readings: Readings):
        for variable in self.variables:
            readings.refresh(variable, first)
            variable.lanes = readings.lanes_of(variable)
        return self.solved(self.shaded, (np.float32(0),) * 4)

    @staticmethod
    def solved(steps: list, bottom):
        stack = [bottom]
        try:
            with np.errstate(all="ignore"):
                for call, count in steps:
                    cut = len(stack) - count
                    stack[cut:] = [call(*stack[cut:])]
        except _Failed:
            return None
        return stack[-1]


class Formulas:
    EMPTY, COPIES = False, 1

    def __init__(self, fields: dict, rules: dict, readings: Readings):
        unread = {slot for name in rules["uv"]["unread"] for slot in rules["uv"][name]}
        self.fields = {key: 0 if key in unread else value for key, value in fields.items()}
        self.rules, self.readings, self.taken = rules, readings, {}
        self.solvers = {slot: [Solver(solver, rules) for _ in range(self.COPIES)]
                        for slot, solver in fields["solvers"].items()
                        if (solver["tokens"] or self.EMPTY) and not solver.get("solverType")}

    def raw(self, slot: str, first: bool, copy: int = 0):
        if slot not in self.solvers:
            return None
        value = self.solvers[slot][copy].result(first, self.readings)
        if value is not None:
            self.taken.setdefault(slot, []).append(value)
        return value

    def value(self, slot: str, base, first: bool, copy: int = 0):
        value = self.raw(slot, first, copy)
        if value is None:
            return None
        with np.errstate(all="ignore"):
            return _COMBINED.get(self.fields[slot], lambda base, value: np.float32(0))(np.float32(base), value)

    def count(self, slot: str, base, first: bool):
        return self.value(slot, base, first)

    def mixed(self, name: str, slot: str, base, first: bool):
        if self.fields[slot] not in range(5):
            raise EfxFormatError(f"a {name} colour formula combined by operator {self.fields[slot]} makes the game "
                                 "write an undefined colour")
        lanes = self.solvers[slot][0].lanes(first, self.readings)
        if lanes is not None:
            self.taken.setdefault(slot, []).append(lanes)
        return None if lanes is None or base is None else [
            _channel(self.fields[slot], held, lane_byte(lane)) for held, lane in zip(base, lanes)]

    def uv(self, sequence, first: bool) -> None:
        rules = self.rules["uv"]
        for at, name in ((2, "speed"), (0, "sequence"), (1, "pattern")):
            if name in rules["once"] and not first:
                continue
            for side, slot in enumerate(rules[name]):
                value = self.value(slot, sequence.bases[at][side], first)
                if value is not None:
                    sequence.ranges[at][side] = value if at == 2 else whole(value)

    def parts(self, parts, first: bool) -> None:
        rules = self.rules["parts"]
        for name, pair in (("speed", parts.speeds), ("coef", parts.coefs)):
            for side, slot in enumerate(rules[name]):
                value = self.value(slot, parts.bases[name][side], first)
                if value is not None or rules["zeroed"] and slot in self.solvers:
                    pair[side] = np.float32(0) if value is None else value
        if rules["start"]:
            parts.start[:] = self.starts(parts, first)

    def typed(self, name: str, parts, instance, first: bool, owner: dict) -> None:
        if name not in passes(self.rules):
            self.parts(parts, first)
            return
        if instance is not None:
            instance.refresh()
        self.entries(name, self.rules["passes"][name]["slots"], parts, instance, first, owner)

    def entries(self, name: str, slots: list, parts, instance, first: bool, owner: dict) -> None:
        rules, degrees = self.rules["parts"], tuple(np.float32(value) for value in self.rules["degrees"])
        for kind, *entry in slots:
            if kind in ("if", "least"):
                held = field(owner, entry[0])
                if held in entry[1] if kind == "if" else held >= entry[1]:
                    self.entries(name, entry[2], parts, instance, first, owner)
                continue
            if kind == "unit":
                if field(owner, entry[1].format(field(owner, entry[0]))):
                    self.entries(name, entry[2], parts, instance, first, owner)
                continue
            if kind == "copy":
                if instance is not None:
                    instance.held[entry[0]] = list(instance.held[entry[1]])
                continue
            if kind == "reset":
                for member in entry[0] if instance is not None else ():
                    instance.held[member] = list(instance.items[member])
                continue
            if kind == "span":
                low_slot, high_slot, member, mode = entry
                start, reach = (0, 0) if instance is None else (instance.base(member, side, mode) for side in (0, 1))
                end = signed(start + reach & MASK)
                low = self.value(low_slot, np.float32(start), first)
                high = self.value(high_slot, np.float32(end), first)
                low = max(start if low is None else whole(low), 0)
                high = max(end if high is None else whole(high), low)
                if instance is not None:
                    instance.held[member] = [low, high - low]
                continue
            if kind == "stage":
                low_slot, high_slot, member, mode = entry
                start, span = (0, 0) if instance is None else (instance.base(member, side, mode) for side in (0, 1))
                low = self.value(low_slot, np.float32(start), first)
                high = self.value(high_slot, np.float32(signed(start + span & MASK)), first)
                if instance is not None:
                    held = instance.held[member]
                    low = np.float32(held[0]) if low is None else low
                    high = np.float32(signed(held[0] + held[1] & MASK)) if high is None else high
                    with np.errstate(all="ignore"):
                        instance.held[member] = [whole(low), whole((high if high > low else low) - low)]
                continue
            if kind == "raw":
                value = self.raw(entry[0], first)
                if instance is not None:
                    instance.held[entry[1]] = instance.items[entry[1]][:1] + ([] if value is None else [value])
                continue
            if kind == "start":
                for slot in rules["start"] if parts is None else ():
                    self.value(slot, np.float32(0), first)
                if parts is not None:
                    parts.start[:] = self.starts(parts, first)
                continue
            if kind == "capped":
                member, written, *pair_slots = entry
                file = (0, 0) if instance is None else instance.items[member]
                pair = [0, 0] if instance is None else list(instance.held[member])
                for side, slot in enumerate(pair_slots):
                    value = self.value(slot, np.float32(file[side]), first)
                    if value is not None:
                        pair[side] = whole(value) if written == "int" else int(np.float32(value).view(np.int32))
                if instance is not None:
                    top = 0 if pair[1] < 0 else min(file[1], pair[1])
                    instance.held[member] = [0 if pair[0] < 0 else min(top, pair[0]), top]
                continue
            if kind == "angles":
                slots, own, (axis, order), targets = entry
                angles = [[np.float32(side) for side in self.fields[field]] for field in own]
                ran = False
                for at, slot in enumerate(slots):
                    value = self.value(slot, angles[at // 2][at % 2], first)
                    if value is not None:
                        angles[at // 2][at % 2], ran = value, True
                if ran and instance is not None:
                    for key, pair in zip(targets, fastparticles.direction(self.fields[axis], self.fields[order],
                                                                          *angles)):
                        instance.held[key][:] = map(np.float32, pair)
                continue
            if kind == "type":
                slot, member, mode, kept = entry
                base = 0 if instance is None else instance.base(member, 0, mode)
                value = self.value(slot, np.float32(base), first)
                chosen = base if value is None else whole(value)
                if instance is not None and chosen in kept:
                    instance.held[member][0] = chosen
                continue
            self._entry(name, kind, entry, parts, instance, first, rules, degrees)

    def _entry(self, name: str, kind: str, entry: list, parts, instance, first: bool, rules: dict, degrees) -> None:
        turn, half, pi = degrees
        slot, member, side, mode, *source = entry
        if kind == "parts":
            value = self.value(slot, np.float32(0) if parts is None else parts.bases[member][side], first)
            if parts is not None and (value is not None or rules["zeroed"] and slot in self.solvers):
                pair = parts.speeds if member == "speed" else parts.coefs
                pair[side] = np.float32(0) if value is None else value
        elif kind in ("color", "alpha") and slot in self.solvers:
            mixed = self.mixed(name, slot, None if instance is None else instance.base(member, side, mode), first)
            if mixed is not None:
                held = instance.held[member][side]
                instance.held[member][side] = (*mixed[:3], held[3]) if kind == "color" else (*held[:3], mixed[3])
                instance.written.add((member, side, kind))
        elif kind in ("float", "rotation"):
            base = np.float32(0) if instance is None else instance.base((source or [member])[0], side, mode)
            value = self.value(slot, base * turn if kind == "rotation" else base, first)
            if instance is not None and value is not None:
                instance.held[member][side] = value * half * pi if kind == "rotation" else value
                instance.written.add((member, side))
        elif kind == "limited":
            value = self.value(slot, np.float32(0) if instance is None else instance.base(member, side, mode),
                               first)
            if instance is not None and value is not None:
                top = np.float32(source[0])
                instance.held[member][side] = np.float32(0) if value < 0 else value if value < top else top
                instance.written.add((member, side))
        elif kind == "scaled":
            base = np.float32(0) if instance is None else instance.base(member, side, mode)
            value = self.value(slot, base * np.float32(source[0]), first)
            if instance is not None and value is not None:
                instance.held[member][side] = value
                instance.written.add((member, side))
        elif kind in ("count", "int", "zeroed"):
            value = self.value(slot, np.float32(0 if instance is None else instance.base(member, side, mode)),
                               first)
            if instance is not None and (value is not None or kind == "zeroed"):
                instance.held[member][side] = whole(value) if kind == "int" else 0 if value is None else max(
                    whole(value), 0)

    def path(self, path, first: bool) -> None:
        for pair, base, slots in zip(path.pairs, path.bases, self.rules["path"]):
            for side, slot in enumerate(slots):
                value = self.value(slot, base[side], first)
                if value is not None:
                    pair[side] = value

    def divides(self, shape: dict, instance: dict, first: bool) -> dict:
        rules = self.rules["divides"]
        solved = dict(instance)
        bases = instance if rules["reads"] == "instance" else shape
        for name, slot in rules["members"].items():
            value = self.value(slot, np.float32(bases[name] & MASK) if rules["float"] else bases[name], first)
            if value is not None:
                solved[name] = (_wide(value) if value > 0 else 0) if rules["float"] else max(whole(value), 0)
            elif rules["zeroed"] and slot in self.solvers:
                solved[name] = 0
        return solved

    def channels(self, name: str, fields: dict, held: dict, first: bool) -> None:
        for stage, slots in self.rules["channels"][name]["slots"].items():
            start, span = (member(fields, f"{stage}.{part}") for part in "sr")
            low, high = (self.value(slot, np.float32(base), first)
                         for slot, base in zip(slots, (start, signed(start + span))))
            low = np.float32(held[f"{stage}.s"]) if low is None else low
            high = np.float32(signed(held[f"{stage}.s"] + held[f"{stage}.r"])) if high is None else high
            with np.errstate(all="ignore"):
                held[f"{stage}.s"], held[f"{stage}.r"] = whole(low), whole((low if high <= low else high) - low)

    def starts(self, parts, first: bool) -> list[int]:
        slots, last = self.rules["parts"]["start"], signed(parts.bases["count"] - 1)
        held, ends = [slot in self.fields["solvers"] for slot in slots], list(parts.bases["start"])
        for side, slot in enumerate(slots):
            if held[side]:
                value = whole(self.value(slot, ends[side], first) or np.float32(0))
                ends[side] = signed(min(value, last) + side) if value >= 0 else side
        low, high = ends
        if low >= high and any(held):
            high = signed(low + 1) if held[0] else max(high, 1)
            low = low if held[0] else high - 1
        return [low, high]

    def delay(self, spawn, slots: list[str], legacy: bool) -> None:
        delays, own = spawn.delays, spawn.words("delay")
        low = self.count(slots[0], own[legacy], True)
        if low is not None:
            delays[0] = max(whole(low), 0)
            delays[1] = signed(max(delays[0], delays[1] & MASK))
        high = self.count(slots[1], own[1], True)
        if high is not None:
            delays[1] = signed(max(max(whole(high), 0), delays[0] & MASK))


class Tokens(Formulas):
    def pair(self, slots: list[str], pair: list[int], own: list[int], held: list, first: bool) -> None:
        for side, slot in enumerate(slots):
            value = self.value(slot, own[side] if held[side] is None else pair[side], first)
            if value is not None:
                pair[side] = whole(value)

    def spawn(self, spawn, first: bool) -> None:
        slots = self.rules["spawn"]
        for name, pair in (("burst", spawn.bursts), ("interval", spawn.intervals)):
            self.pair(slots[name], pair, spawn.pair(name), spawn.hashes(name), first)
            pair[1] = max(pair)
        if first:
            self.delay(spawn, slots["delay"], spawn.options["LegacyEmitterDelayExpression"])
        if spawn.fields[spawn.rules["ratio"]]:
            value = self.value(slots["ratio"], 0, first)
            if value is not None:
                spawn.ratio = _unit(value)

    def life(self, life, first: bool) -> None:
        for name, pair in (("appear", life.appear), ("keep", life.keep), ("vanish", life.vanish)):
            self.pair(self.rules["life"][name], pair, life.pair(name), life.hashes(name), first)

    @staticmethod
    def alone() -> None:
        raise EfxFormatError("LifeExpression without a Life item before it makes the game read a null pointer")


class Nodes(Formulas):
    EMPTY, COPIES = True, 2

    def count(self, slot: str, base, first: bool):
        value = self.value(slot, base, first)
        return np.float32(0) if value is None and slot in self.solvers else value

    def spawn(self, spawn, first: bool) -> None:
        slots = self.rules["spawn"]
        for name, pair in (("burst", spawn.bursts), ("interval", spawn.intervals)):
            for side, (slot, base) in enumerate(zip(slots[name], spawn.pair(name))):
                value = self.count(slot, base, first)
                if value is not None:
                    pair[side] = whole(value)
                    pair[1] = max(pair)
        if first and "delay" in slots:
            self.delay(spawn, slots["delay"], True)
        if "ratio" in slots and spawn.fields[spawn.rules["ratio"]]:
            value = np.float32(0)
            if first and slots["ratio"] in self.solvers:
                value = self.solvers[slots["ratio"]][0].result(first, self.readings)
                if value is None:
                    return
                self.taken.setdefault(slots["ratio"], []).append(value)
            spawn.ratio = _unit(value)

    def life(self, life, first: bool) -> None:
        for name, pair in (("appear", life.appear), ("keep", life.keep), ("vanish", life.vanish)):
            for side, base in enumerate(life.pair(name)):
                value = self.value(self.rules["life"][name], base, first, side)
                if value is not None:
                    pair[side] = whole(value)

    @staticmethod
    def alone() -> None:
        return


MODELS = {"dmc5": Nodes, "re8": Nodes, "rt": Nodes, "dd2": Tokens}


def passes(rules: dict) -> dict:
    return rules["passes"] if "passes" in rules else {}


def lane_values(parameters: dict[int, dict], rules: dict) -> dict[int, tuple]:
    kinds, byte, out = rules["lanes"], np.float32(_BYTE), {}
    for hashed, values in parameters.items():
        kind = str(values["type"])
        if kind in kinds["color"]:
            out[hashed] = tuple(np.float32(values[f"color.{part}"]) / byte for part in "rgba")
        elif kind in kinds["plain"]:
            out[hashed] = (np.float32(values["value"]),) * 4
        elif kind in kinds["scaled"]:
            held = _most(np.float32(0), _least(byte * np.float32(values[kinds["scaled"][kind]]), byte))
            out[hashed] = (np.float32(int(held) & 0xFF) / byte,) * 4
    return out


def misplaced(items: dict, name: str, owner: str) -> bool:
    order = list(items)
    return name in items and (owner not in items or order.index(name) < order.index(owner))


def refuse(items: dict, rules: dict) -> None:
    if misplaced(items, ITEMS[0], "Spawn"):
        raise EfxFormatError("SpawnExpression without a Spawn item before it makes the game read a null pointer")
    if misplaced(items, ITEMS[1], "Life"):
        MODELS[rules["solver"]].alone()
    for name, entry in passes(rules).items():
        if entry.get("anywhere", False) and name in items and entry["owner"] not in items:
            raise EfxFormatError(f"{name} without a {entry['owner']} makes the game write into whatever item "
                                 "instance its owner's slot holds")


def scene_bound(fields: dict, rules: dict, slots=None, kinds=("scene",)) -> bool:
    scene = {name_hash(name) for name, kind in rules["variables"].items() if kind in kinds}
    return any(variable["identifier"] == rules["identifiers"]["override"] and variable["hashID"] in scene
               for slot, solver in fields["solvers"].items() if slots is None or slot in slots
               for variable in solver["variables"])


def externs_read(fields: dict, rules: dict, slots=None) -> set[int]:
    plain = (rules["identifiers"]["constant"], rules["identifiers"]["override"])
    return {variable["hashID"] for slot, solver in fields["solvers"].items() if slots is None or slot in slots
            for variable in solver["variables"] if variable["identifier"] not in plain}
