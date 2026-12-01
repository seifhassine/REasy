"""See docs/internals/efx-playback.md, GPU UV sequences."""

from __future__ import annotations

lazy import numpy as np

lazy from file_handlers.engine_math import half_bits
lazy from file_handlers.uvs.uvs_file import UvsFile

from ..errors import EfxFormatError
from .generator import FRAME, MASK, signed
from .gpu import holds, lesser, to_int, to_uint, unit
lazy from .gpu_parts import mapped

_STEP = 59.999996185302734


def half(value) -> np.float32:
    return np.uint16(half_bits(value)).view(np.float16).astype(np.float32)


def sequenced(fields: dict, rules: dict, kind: str, played: bool = True) -> bool:
    item, gate = fields.get(rules["item"]), rules["gpu"].get("when")
    return item is not None and (not played or item[rules["members"]["play"]] == rules["ending"]) and (
        gate is None or holds(fields[kind], gate))


def listed(sequence: int, uvs: UvsFile) -> int:
    if not uvs.sequences:
        raise EfxFormatError("a .uvs file without sequences makes the game read outside its sequence table")
    return signed(uvs.sequences[min(sequence & 0xFF, len(uvs.sequences) - 1)].pattern_count)


def rect(sequence: int, uvs: UvsFile | None, picked: bool):
    sequences = uvs.sequences if uvs is not None else ()
    patterns = sequences[min(sequence & 0xFF, len(sequences) - 1) if picked else 0].patterns if sequences else ()
    left, top, right, bottom = (np.float32(value) for value in (
        (patterns[0].left, patterns[0].top, patterns[0].right, patterns[0].bottom) if patterns else (0, 0, 0, 0)))
    with np.errstate(all="ignore"):
        return np.float32(1) / (right - left), np.float32(1) / (bottom - top)


def grid(sequence: int, uvs: UvsFile) -> int:
    with np.errstate(all="ignore"):
        value = float(np.multiply(*rect(sequence, uvs, False)))
    return 0 if np.isnan(value) else int(min(max(value, -2.0 ** 31), 2.0 ** 31 - 1))


def offsets(pattern, cols, rows, moving: bool):
    whole = to_int if moving else to_uint
    with np.errstate(all="ignore"):
        place = pattern.view(np.int32 if moving else np.uint32).astype(np.float32) / cols
        part = np.abs(place) - np.floor(np.abs(place))
        part = np.where(place >= -place, part, np.float32(-0.0) - part)
        return whole(part * cols).astype(np.float32) / cols, whole(place).astype(np.float32) / rows


COUNTS = {"sequence": listed, "grid": grid}


class GpuSequence:
    def __init__(self, fields: dict, rules: dict, uvs: UvsFile | None, capacity: int, shared: bool = False,
                 blank: bool = False):
        item, names, gpu = fields[rules["item"]], rules["members"], rules["gpu"]
        self.bases = tuple(item[names[name]] for name in ("sequence", "pattern", "speed"))
        self.ranges, self.number = [list(pair) for pair in self.bases], self.bases[0][0]
        self.uvs, self.counting, self.form, self.first = uvs, gpu["count"], gpu["start"], np.float32(gpu["first"])
        self.play, self.shared, self.blank, self.written = item[names["play"]], shared, blank, None
        self.repack()
        self.modes = [item[name] & 3 for name in gpu["attributes"]]
        self.order = gpu["attributes"].index(names["order"])
        modifier = rules["modifier"] if gpu["modifier"] else None
        self.modifier = fields.get(modifier["item"]) if modifier else None
        if self.modifier is not None and "use" in modifier["members"] and not self.modifier[modifier["members"]["use"]]:
            self.modifier = None
        if self.modifier is not None:
            members = modifier["members"]
            self.coef = bool(self.modifier[members["coef"]])
            self.pairs = [(half(low), half(np.float32(high) - np.float32(low)))
                          for low, high in (self.modifier[members[name]] for name in ("init", "final", "change"))]
        self.time, self.speed = np.zeros(capacity, np.float32), np.zeros(capacity, np.float32)
        self.pattern, self.reverse = np.zeros(capacity, np.uint32), np.zeros(capacity, bool)
        self.held = np.zeros((4, capacity), np.float32)

    def solve(self, formulas, first: bool) -> None:
        formulas.uv(self, first)
        if first:
            self.number = self.ranges[0][0]

    def repack(self) -> None:
        ranges = [[0, 0]] * 3 if self.blank else self.ranges
        self.count = 0 if self.uvs is None or self.blank else COUNTS[self.counting](self.number, self.uvs)
        self.cols, self.rows = (np.float32(0),) * 2 if self.blank else rect(self.number, self.uvs,
                                                                            self.counting == "sequence")
        self.low, self.high = (np.float32(value) for value in ranges[1])
        start, end = (np.float32(value) for value in ranges[2])
        self.start, self.span = start, np.float32(end - start)
        self.reach = self.high if self.form == "range" else np.float32(-1) - self.low + self.high

    def begin(self, index, draw) -> None:
        if self.modifier is not None:
            for row, (low, span) in enumerate(self.pairs):
                self.held[row, index] = unit(draw()) * span + low
            self.held[3, index] = np.float32(self.coef)
        if self.form == "clamp":
            moved = to_uint(unit(draw()) * (self.high - self.low))
            self.pattern[index] = to_uint(lesser(moved.astype(np.float32) + self.low, self.high - np.float32(1)))
        else:
            self.pattern[index] = to_uint(np.floor(unit(draw()) * self.reach + self.low))
        self.speed[index] = unit(draw()) * self.span + self.start
        for spot, mode in enumerate(self.modes):
            bit = unit(draw()) > np.float32(0.5) if mode == 2 else np.full(len(index), mode == 1)
            if spot == self.order:
                self.reverse[index] = bit
        self.time[index] = self.first

    def modify(self, index, delta) -> None:
        start, end, change, passed = self.held[:, index]
        frames = delta * np.float32(60)
        with np.errstate(all="ignore"):
            if self.coef:
                passed = mapped("exp2f", mapped("log2f", change) * frames) * passed
                ratio = np.float32(1) - passed
            else:
                passed = passed + frames
                ratio = lesser(passed / change, np.float32(1))
            self.speed[index] = (end - start) * ratio + start
        self.held[3, index] = passed

    def step(self, index, delta):
        delta = np.float32(delta)
        if not self.play:
            self.written = index, *offsets(self.pattern[index], self.cols, self.rows, False)
            return np.zeros(len(index), bool)
        if self.modifier is not None:
            self.modify(index, delta)
        time = self.time[index]
        with np.errstate(all="ignore"):
            value = np.where(time < 0, np.float32(FRAME), self.speed[index] * delta + time)
            moves = to_uint(value * np.float32(60))
            scaled = value * np.float32(_STEP)
            fraction = np.abs(scaled) - np.floor(np.abs(scaled))
            signed = np.where(scaled >= -scaled, fraction, np.float32(-0.0) - fraction)
            self.time[index] = signed * np.float32(FRAME)
        moved = self.pattern[index] + np.where(self.reverse[index], np.uint32(0) - moves, moves)
        low, high = moved.view(np.int32) < 0, moved.view(np.int32) >= self.count
        if self.play != 2:
            last, first = np.uint32(self.count - 1 & MASK), np.uint32(0)
            moved = np.where(low, *((last, np.where(high, first, moved)) if self.play == 1 else
                                    (first, np.where(high, last, moved))))
        stepped = moves != 0
        self.pattern[index] = np.where(stepped, moved, self.pattern[index])
        if self.shared:
            self.written = index[stepped], *offsets(self.pattern[index[stepped]], self.cols, self.rows, True)
        return stepped & (low | high) & (self.play == 2)
