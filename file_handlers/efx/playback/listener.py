"""See docs/internals/efx-playback.md, GPU Listener."""

from __future__ import annotations

lazy import numpy as np

from .generator import MASK, UNIT, member
from .gpu import draw, to_uint


def word(fields: dict, pair: list[str]) -> int:
    low, high = (member(fields, name) & 0xFFFF for name in pair)
    return high << 16 | low


def ranged(h, c, index, packed: int):
    base, span = packed & 0xFFFF, packed >> 16
    scale = np.float32(np.float32(np.float32(base + span) - np.float32(base)) * np.float32(UNIT))
    return to_uint(np.float32(np.float32(base) + np.float32(0.5)) + scale * draw(h, c, index).astype(np.float32))


class Listener:
    def __init__(self, items: dict[str, dict], rules: dict, capacity: int):
        spawn, names, own = items["Spawn"], rules["spawn"], rules["listener"]
        self.rules, self.capacity = own, capacity
        self.index, self.action = (member(items[own["item"]], own[key]) for key in ("target", "action"))
        self.burst, self.interval, self.delay = (word(spawn, names[key]) for key in ("burst", "interval", "delay"))
        loops, frames = word(spawn, names["loops"]), word(spawn, names["frames"])
        self.loops, self.frames = (0, frames or MASK) if member(spawn, names["by_frames"]) else (loops or MASK, 0)

    def bind(self, target) -> None:
        self.target, listened = target, len(target.alive)
        self.per = self.capacity // listened
        self.counter, self.left, self.frames_left = (np.zeros(listened, np.uint32) for _ in range(3))
        self.was, self.carry = np.zeros(listened, bool), np.zeros(listened, np.float32)

    def counts(self, delta):
        source, action, rules = self.target, self.action & 15, self.rules
        alive, born, h, c = source.alive, source.born, source.h.copy(), source.c.copy()
        if action == rules["births"]:
            event, idle = born, ~born & ~alive
            self.left[idle] = self.frames_left[idle] = 0
        else:
            event = ~alive & self.was if action == rules["deaths"] else np.zeros(len(alive), bool)
        hit = np.flatnonzero(event)
        self.counter[hit] = ranged(h, c, hit, self.delay)
        self.left[hit] = MASK if self.loops == MASK else ranged(h, c, hit, self.loops)
        self.frames_left[hit] = MASK if self.frames == MASK else ranged(h, c, hit, self.frames)
        self.carry[hit] = 0
        steps = np.float32(np.float32(delta) * np.float32(60)) + self.carry
        whole = to_uint(np.floor(steps))
        self.carry = (steps - whole.astype(np.float32)).astype(np.float16).astype(np.float32)
        counts, ready = np.zeros(len(alive), np.uint32), self.counter == 0
        bursts = np.flatnonzero(ready & ((self.left | self.frames_left) != 0))
        counts[bursts] = ranged(h, c, bursts, self.burst)
        frames, loops = self.frames_left[bursts], self.left[bursts]
        timed = frames + np.uint32(1) > 1
        self.frames_left[bursts[timed]] = frames[timed] - np.minimum(frames[timed], whole[bursts[timed]])
        self.left[bursts[~timed & (loops + np.uint32(1) > 1)]] -= np.uint32(1)
        self.counter[bursts] = ranged(h, c, bursts, self.interval)
        waits = np.flatnonzero(~ready)
        self.counter[waits] -= np.minimum(self.counter[waits], whole[waits])
        self.counter &= np.uint32(0x7FFFFFFF)
        self.was = alive.copy()
        return counts.view(np.int32).astype(np.int64)

    def grant(self, particles, delta) -> None:
        counts = self.counts(delta)
        dead = np.flatnonzero(~(particles.alive | particles.stuck))
        owners = dead // self.per if self.per else np.full(len(dead), MASK)
        listed = owners < len(counts)
        rank = (np.arange(len(dead)) - np.searchsorted(owners, owners))[listed]
        particles.blocked[:] = False
        particles.blocked[dead[listed][rank >= counts[owners[listed]]]] = True


class Reaction:
    def __init__(self, items: dict[str, dict], rules: dict):
        own = rules["listener"]
        self.reacts = member(items[own["item"]], own["reaction"]) == own["reacts"]
        self.finish, self.pending, self.spawn, self.mute = np.float32(0), None, None, False

    def bind(self, target, ahead: bool) -> None:
        self.pending, self.mute = target, self.reacts
        if ahead:
            self.resolve()

    def resolve(self) -> None:
        held, self.pending = self.pending, None
        self.spawn = held.spawn
        self.finish = held.finish.timer if held.life is not None else np.finfo(np.float32).max
