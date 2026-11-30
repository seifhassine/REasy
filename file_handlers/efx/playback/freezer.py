"""See docs/internals/efx-playback.md, PtFreezer."""

from __future__ import annotations

lazy import numpy as np

from ..errors import EfxFormatError
from .generator import FRAME, MASK, Generator, Seeds, member, ranged, signed


class Freezer:
    def __init__(self, fields: dict, rules: dict, seeds: Seeds, count: int):
        self.fields, self.rules, self.seeds = fields, rules, seeds
        self.off = not any(member(fields, name) for key in ("run", "freeze") for name in rules[key])
        self.delay, self.left, self.whole, self.carry, self.run, self.rest, self.span = ([0] * count for _ in range(7))

    def start(self, slot: int, serial: int) -> None:
        fields, rules = self.fields, self.rules
        random, every = Generator.salted(rules["salt"], self.seeds, slot), fields[rules["every"]] & MASK
        drawn = [ranged(random.next() & (1 << rules["bits"]) - 1, low, span + 1) for low, span in (
            [member(fields, name) for name in rules[pair]] for pair in ("delay", "thaw", "run", "freeze"))]
        if not every:
            raise EfxFormatError("a PtFreezer that steps its delay every 0 particles makes the game divide by zero")
        self.delay[slot] = (drawn[0] + (serial & MASK) // every * fields[rules["step"]]) & MASK
        self.left[slot] = self.whole[slot] = np.float32(signed(drawn[1])) * np.float32(FRAME)
        self.run[slot], self.rest[slot] = drawn[2], np.float32(signed(drawn[3])) * np.float32(FRAME)
        self.span[slot], self.carry[slot] = self.rest[slot], np.float32(0)

    def step(self, slot: int, frames: int, delta):
        if frames < self.delay[slot]:
            self.delay[slot] -= frames
            return 0, np.float32(0)
        self.delay[slot], left, whole = 0, self.left[slot], self.whole[slot]
        if left > 0 and whole > 0:
            left = self.left[slot] = max(left - np.float32(delta), np.float32(0))
            frames, delta = self.slowed(slot, frames, delta, np.float32(1) - left / whole)
            if not left:
                self.carry[slot] = np.float32(0)
        return frames, delta

    def after(self, slot: int, frames: int, delta):
        if self.off or self.delay[slot] or not self.left[slot] <= 0:
            return frames, delta
        self.run[slot] = self.run[slot] - frames if frames < self.run[slot] else 0
        rest, span = self.rest[slot], self.span[slot]
        if self.run[slot]:
            return frames, delta
        if not (rest > 0 and span > 0):
            return 0, np.float32(0)
        rest = rest - np.float32(delta)
        self.rest[slot] = rest = rest if rest >= 0 else np.float32(0)
        return self.slowed(slot, frames, delta, rest / span)

    def slowed(self, slot: int, frames: int, delta, part):
        if part == 1:
            return frames, delta
        moved = np.float32(frames) * part + self.carry[slot]
        frames = int(moved)
        self.carry[slot] = moved - np.float32(frames)
        return frames, part * np.float32(delta)
