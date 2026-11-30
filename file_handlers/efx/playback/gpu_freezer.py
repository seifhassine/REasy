"""See docs/internals/efx-playback.md, GPU PtFreezer."""

from __future__ import annotations

lazy import numpy as np

from .generator import FRAME, MASK, member
from .gpu import draw, near, to_uint


def slowed(where, part, frames, delta, carry):
    where = where & (part != 1)
    moved = part * frames.astype(np.float32) + carry
    return where, to_uint(moved), np.where(where, moved - frames.astype(np.float32), carry), part * delta


class GpuFreezer:
    def __init__(self, fields: dict, rules: dict, capacity: int, written: bool):
        names = [name for key in ("delay", "thaw", "run", "freeze") for name in rules[key]] + [rules["step"],
                                                                                             rules["every"]]
        words = [member(fields, name) & 0xFFFF if written else 0 for name in names]
        self.record, (self.increment, self.every) = list(zip(words[0:8:2], words[1:8:2])), words[8:]
        self.off = not any(any(pair) for pair in self.record[2:])
        self.delay, self.run, self.frames = (np.zeros(capacity, np.uint32) for _ in range(3))
        self.left, self.whole, self.rest, self.span, self.carry, self.delta = (
            np.zeros(capacity, np.float32) for _ in range(6))

    def begin(self, index, h, c, serials, todo) -> None:
        delay, thaw, run, freeze = (near(draw(h, c, todo), *pair) for pair in self.record)
        steps = serials // self.every if self.every else MASK
        self.delay[index] = delay + steps * self.increment & MASK
        self.left[index] = self.whole[index] = thaw.astype(np.float32) * np.float32(FRAME)
        self.rest[index] = self.span[index] = freeze.astype(np.float32) * np.float32(FRAME)
        self.run[index], self.carry[index], self.delta[index], self.frames[index] = run, 0, 0, MASK

    def step(self, index, frames, delta):
        delay, left, whole, carry, run = (held[index] for held in (
            self.delay, self.left, self.whole, self.carry, self.run))
        waiting = delay > frames
        self.delay[index] = np.where(waiting, delay - frames, 0)
        thawing = ~waiting & (left > 0) & (whole > 0)
        with np.errstate(all="ignore"):
            left = np.where(thawing, np.maximum(left - delta, np.float32(0)), left)
            moving, moved, carry, eased = slowed(thawing, np.float32(1) - left / whole, frames, delta, carry)
            carry = np.where(thawing & (left == 0), np.float32(0), carry)
            out = [np.where(moving, moved, np.where(waiting, 0, MASK)),
                   np.where(moving, eased, np.where(waiting, np.float32(0), self.delta[index]))]
            frames, delta = (np.where(waiting, 0, np.where(moving, now, then))
                             for now, then in zip(out, (frames, delta)))
            second = ~waiting & ~(left > 0) & (not self.off)
            frozen = second & (run <= frames)
            self.run[index] = np.where(second, run - np.minimum(run, frames), run)
            rest, span = self.rest[index], self.span[index]
            easing = frozen & (rest > 0) & (span > 0)
            rest = np.where(easing, np.maximum(rest - delta, np.float32(0)), rest)
            moving, moved, carry, eased = slowed(easing, rest / span, frames, delta, carry)
            out = [np.where(moving, now, np.where(frozen & ~easing, 0, then)) for now, then in zip((moved, eased), out)]
        self.left[index], self.rest[index], self.carry[index] = left, rest, carry
        self.frames[index], self.delta[index] = out
        kept = out[0] == MASK
        return (frames, delta), (np.where(kept, frames, out[0]), np.where(kept, delta, out[1]))
