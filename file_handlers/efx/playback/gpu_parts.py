"""See docs/internals/efx-playback.md, GPU mesh parts."""

from __future__ import annotations

lazy import fastefx
lazy import numpy as np

lazy from file_handlers.engine_math import crt

from .generator import MASK, UNIT, member, signed
from .gpu import draw, holds, lesser, to_uint, unit
from .gpu_sequence import sequenced

_LAST = 0.9999998807907104


def gpu_ending(items: dict[str, dict], rules: dict, kind: str | None) -> bool:
    return "gpu" in rules and kind in rules["gpu"] and member(
        items[kind], rules["members"]["play"]) & rules["gpu"][kind]["mask"] == rules["ending"] and all(
        holds(items[kind], condition) for condition in rules["gpu"][kind]["when"])


def rewritten(items: dict[str, dict], rules: dict, kind: str | None) -> bool:
    if not gpu_ending(items, rules["parts"], kind):
        return False
    entry = rules["parts"]["gpu"][kind]
    return entry["model"] == "trail" and entry["row"] and sequenced(items, rules["sequence"], kind, False)


def larger(first, second):
    return np.where(np.isnan(first), second, np.where(np.isnan(second) | ~(second > first), first, second))


def mapped(name: str, values):
    unique, inverse = np.unique(values, return_inverse=True)
    return np.array([crt(name)(float(value)) for value in unique], np.float32)[inverse]


class GpuParts:
    def __init__(self, item: dict, rules: dict, kind: str, capacity: int):
        names, gpu = rules["members"], rules["gpu"][kind]
        self.gpu, self.turn, self.epsilon = gpu, rules["turn"], np.float32(rules["epsilon"])
        self.start = [value & MASK for value in item[names["start"]]]
        self.low, self.high = (np.float32(value) for value in self.start)
        self.count, self.last = (np.float32(item[names["count"]] + at & MASK) for at in (0, -1))
        self.speeds, self.coefs = ([np.float32(value) for value in item[names[key]]] for key in ("speed", "coef"))
        self.order, self.in_order = item[names["order"]] & 3, bool(item[names["in_order"]])
        self.turned = self.order == 2 or gpu["direction"] == "always"
        self.drawn = gpu["skipped"] + (not self.in_order) + 2 + self.turned
        self.counter, self.most = self.start[0], 0
        self.part, self.speed, self.coef = (np.zeros(capacity, np.float32) for _ in range(3))

    def reset(self) -> None:
        self.counter = self.start[0]

    def counted(self, count: int):
        parts, self.most = np.zeros(count, np.float32), max(self.most, count)
        for at in range(count):
            parts[at], after = self.counter, np.float32(self.counter + 1 & MASK)
            self.counter = int(to_uint(self.low if after >= self.high else after))
        return parts

    def begin(self, index, h, c, serials) -> None:
        todo, span = np.arange(len(index)), self.high - self.low
        fastefx.draws(h, c, todo, self.gpu["skipped"])
        with np.errstate(all="ignore"):
            if not self.in_order:
                part = unit(draw(h, c, todo)) * span + self.low
                part = np.floor(part) if self.gpu["floor"] else part
            elif self.gpu["counter"]:
                part = self.counted(len(index))
            elif span > 0:
                part = np.fmod(np.asarray(serials, np.uint32).astype(np.float32), span) + self.low
            else:
                part = np.full(len(index), self.low)
            if self.gpu["capped"]:
                part = lesser(part, larger(np.float32(0), self.high - np.float32(1)))
            least, most = self.speeds
            if self.gpu["speed"] == "span":
                drawn = (most - least) * np.float32(UNIT) * draw(h, c, todo).astype(np.float32) + least
            else:
                drawn = unit(draw(h, c, todo)) * (most - least) + least
            base, spread = self.coefs
            coef = (draw(h, c, todo).astype(np.float32) * np.float32(2.0 ** -31) - np.float32(1)) * spread + base
            turns = unit(draw(h, c, todo)) > np.float32(0.5) if self.turned else np.zeros(len(index), bool)
            back = (self.order == 1) | (self.order == 2) & turns
            self.speed[index] = drawn * np.where(back, np.float32(-60), np.float32(60))
            self.part[index] = np.where(back, part + self.epsilon, part)
        self.coef[index] = coef

    def step(self, index, delta):
        part, speed, coef, one = self.part[index], self.speed[index], self.coef[index], np.float32(1)
        frames, moving = np.float32(delta) * np.float32(60), speed != 0
        with np.errstate(all="ignore"):
            change = mapped("exp2f", mapped("log2f", coef) * frames)
            scale = np.where((coef != one) & (frames > 0), (one - change) / ((one - coef) * frames), one)
            moved, after = scale * speed * np.float32(delta) + part, change * speed
            back = ~(speed >= 0) if self.turn == "before" else ~(after > 0)
            ended = moving & np.where(back, moved < 0, moved >= self.count)
            held = np.where(ended, np.where(back, np.float32(0), self.last), moved)
            if self.gpu["kept"]:
                held = lesser(held, self.count * np.float32(_LAST))
        self.part[index] = np.where(moving, held, part)
        self.speed[index] = np.where(moving, after, speed)
        return ended


class GpuTrail:
    most = 0

    def __init__(self, item: dict, rules: dict, kind: str, capacity: int):
        names, self.gpu = rules["members"], rules["gpu"][kind]
        first, second = item[names["start"]]
        self.least, most = (np.float32(value) for value in item[names["speed"]])
        if self.gpu["pairs"] == "range":
            self.low, self.span = np.float32(signed(first)), np.float32(signed(second)) + np.float32(1)
            self.range = most
        else:
            self.low = np.float32(first & MASK)
            self.span, self.range = np.float32(second & MASK) - self.low, most - self.least
        self.count, self.order = np.float32(item[names["count"]] & MASK), item[names["order"]]
        self.drawn = self.gpu["skipped"] + 2 + (self.order == 2)
        self.part, self.speed = (np.zeros(capacity, np.float32) for _ in range(2))
        self.sequence = None

    def reset(self) -> None:
        pass

    def begin(self, index, h, c, serials) -> None:
        todo = np.arange(len(index))
        fastefx.draws(h, c, todo, self.gpu["skipped"])
        with np.errstate(all="ignore"):
            if self.gpu["start"] == "span":
                part = self.span * np.float32(UNIT) * draw(h, c, todo).astype(np.float32) + self.low
            else:
                part = unit(draw(h, c, todo)) * self.span + self.low
            speed = unit(draw(h, c, todo)) * self.range + self.least
            if self.order == 2:
                speed = np.where(unit(draw(h, c, todo)) >= np.float32(0.5), -speed, speed)
            self.part[index] = lesser(np.floor(part), self.count - np.float32(1))
        self.speed[index] = -speed if self.order == 1 else speed

    def step(self, index, delta):
        if self.sequence is not None:
            slots, self.part[slots], self.speed[slots] = self.sequence.written
        with np.errstate(all="ignore"):
            moved = np.float32(delta) * np.float32(60) * self.speed[index] + self.part[index]
        self.part[index] = moved
        return moved >= self.count


GPU_PARTS = {"mesh": GpuParts, "trail": GpuTrail}
