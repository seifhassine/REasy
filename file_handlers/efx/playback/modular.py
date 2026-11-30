"""See docs/internals/efx-playback.md, Modular particles."""

from __future__ import annotations

lazy import numpy as np

from ..errors import EfxFormatError
from .generator import FRAME, MASK, member, signed, truncated, xorshift
from .gpu import to_int
from .gpu_sequence import rect

SPENT = 0xFF000000
UNIT = 1 / 65535


def shifted(value):
    value = value ^ value << np.uint32(13)
    value = value ^ value >> np.uint32(17)
    return value ^ value << np.uint32(5)


def scaled(word, low, high):
    return np.float32(np.float32(high) - np.float32(low)) * np.float32(UNIT) * (word & 0xFFFF).astype(np.float32)


def modulo(value: int, span: int) -> int:
    return value % span if span else MASK


def uv_play(items: dict, rules: dict, kind: str, uvs) -> tuple | None:
    sequence, modular = rules["sequence"], rules["modular"]
    names, item, attributes = sequence["members"], items.get(sequence["item"]), 0
    if item is None or not member(items[kind], modular["bits"]) >> modular["modules"][sequence["item"]] & 1:
        return None
    if not item[names["path"]]:
        raise EfxFormatError("a modular UVSequence without a .uvs file makes the game read a null resource")
    for at, name in enumerate([names["play"], *sequence["gpu"]["attributes"]]):
        attributes |= item[name] << 4 * at
    if attributes & 15 != sequence["ending"]:
        return None
    picked = sequence["gpu"]["count"] == "sequence"
    cols, rows = (truncated(side) for side in rect(item[names["sequence"]][0], uvs, picked))
    low, high = (np.float32(value & MASK) for value in item[names["pattern"]])
    modes = [attributes >> 4 * at & 15 for at in range(1, 5)]
    return signed(cols * rows & MASK), low, high, item[names["speed"]], modes


class Modular:
    def __init__(self, fields: dict, rules: dict, texture: tuple | None = None):
        modular, gpu = rules["modular"], rules["gpu"]
        bits, capacity = member(fields, modular["bits"]), max(signed(member(fields, gpu["capacity"])), 0)
        self.spawning, self.living = (bool(bits >> modular["modules"][name] & 1) for name in ("Spawn", "Life"))
        self.texture = texture
        self.second = np.float32(gpu["second"])
        self.alive, self.new, self.killed, self.reverse = (np.zeros(capacity, bool) for _ in range(4))
        self.time, self.clock, self.pace = (np.zeros(capacity, np.float32) for _ in range(3))
        self.ends, self.pattern = np.zeros((3, capacity), np.float32), np.zeros(capacity, np.int32)
        self.timer, self.loops, self.word = np.float32(0), 0, SPENT

    def seconds(self, pair):
        return [np.float32(np.float32(value) * self.second) for value in pair]

    def reset(self) -> None:
        self.alive[:] = self.new[:] = self.killed[:] = False
        self.time[:] = 0

    def schedule(self, seed: int, delta, first: bool, bursts, intervals, loops) -> int:
        timer, left = (np.float32(0), 0) if first else (self.timer, self.loops)
        self.timer, self.loops, self.word = np.float32(timer - delta), left, SPENT
        if self.timer > 0 or np.isnan(self.timer):
            return 0
        low, high = (value & MASK for value in bursts)
        start, span = (value & MASK for value in loops)
        drawn = xorshift(seed)
        asked = modulo(drawn, 1 - low + high & MASK) + low & MASK
        word, interval = SPENT - asked & MASK, self.seconds(intervals)
        drawn = xorshift(drawn)
        self.timer = np.float32(scaled(np.uint32(drawn), *interval) + interval[0])
        if first:
            last = start + span & MASK
            self.loops = MASK if not start | last else start + modulo(xorshift(drawn), 1 - start + last & MASK) & MASK
        elif left != MASK:
            self.loops, word = (left - 1, word) if left > 1 else (left, SPENT)
        self.word = word
        return asked if word != SPENT else 0

    def claim(self) -> int:
        free = np.flatnonzero(~self.alive)
        taken = free[(self.word + np.arange(len(free), dtype=np.int64)) & MASK < SPENT]
        self.alive[taken], self.new[taken], self.time[taken] = True, True, 0
        return len(taken)

    def live(self, seed: int, life) -> None:
        fresh = np.flatnonzero(self.alive & self.new)
        drawn = (fresh.astype(np.uint32) + np.uint32(2) + np.uint32(seed)).astype(np.uint32)
        (a0, a1), (k0, k1), (v0, v1) = (self.seconds(pair) for pair in (life.appear, life.keep, life.vanish))
        drawn = shifted(drawn)
        appear = scaled(drawn, a0, a1) + a0
        drawn = shifted(drawn)
        keep = appear + k0 + scaled(drawn, k0, k1)
        drawn = shifted(drawn)
        self.ends[:, fresh] = appear, keep, scaled(drawn, v0, v1) + v0 + keep
        self.killed |= self.alive & (self.time >= self.ends[2])

    def textured(self, seed: int, delta) -> None:
        total, low, high, speeds, modes = self.texture
        old, fresh = np.flatnonzero(self.alive & ~self.new), np.flatnonzero(self.alive & self.new)
        with np.errstate(all="ignore"):
            value = np.float32(delta) * self.pace[old] + self.clock[old]
            moved = to_int(value * np.float32(60))
            self.clock[old] = value - moved.astype(np.float32) * np.float32(FRAME)
        self.pattern[old] += np.where(self.reverse[old], -moved, moved)
        self.killed[old] |= (self.pattern[old] < 0) | (self.pattern[old] >= total)
        drawn = shifted((fresh.astype(np.uint32) + np.uint32(4) + np.uint32(seed)).astype(np.uint32))
        with np.errstate(all="ignore"):
            self.pattern[fresh] = to_int(np.floor(high * np.float32(UNIT) * (drawn & 0xFFFF).astype(np.float32) + low))
        drawn = shifted(drawn)
        self.pace[fresh], self.clock[fresh] = scaled(drawn, *speeds) + np.float32(speeds[0]), 0
        for mode in modes:
            drawn = shifted(drawn) if mode == 2 else drawn
        self.reverse[fresh] = drawn & 1 if modes[3] == 2 else modes[3] == 1

    def update(self, seed: int, delta, first: bool, spawn, life) -> tuple[int, int, list[int]]:
        if first:
            self.reset()
        if not self.spawning or not len(self.alive):
            return 0, 0, [0, 0, 0]
        asked = self.schedule(seed, delta, first, spawn.bursts, spawn.intervals, spawn.pair("loops"))
        self.alive &= ~self.killed
        self.killed[:] = self.new[:] = False
        self.time[self.alive] += np.float32(delta)
        spawned = self.claim()
        if self.living:
            self.live(seed, life)
        if self.texture is not None:
            self.textured(seed, delta)
        shown = self.alive & ~self.killed
        if not self.living:
            return asked, spawned, [0, int(shown.sum()), 0]
        late = shown & (self.time >= self.ends[1])
        early = shown & ~late & ~(self.time >= self.ends[0])
        return asked, spawned, [int(early.sum()), int((shown & ~late & ~early).sum()), int(late.sum())]
