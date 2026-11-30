"""See docs/internals/efx-playback.md, Particle groups."""

from __future__ import annotations

from ..errors import EfxFormatError
from .generator import MASK, member


def group_size(spawn: dict, rule) -> int:
    if isinstance(rule, str):
        return member(spawn, rule) & MASK
    raw, most = (member(spawn, name) & MASK for name in rule)
    return most // raw if raw else 1


class Groups:
    def __init__(self, items: dict[str, dict], rules: dict, size: int, count: int, flat: bool, fresh: int):
        ribbon = next(((items[name], names) for name, names in rules["ribbon"].items() if name in items), None)
        self.size, self.counted, self.marks, self.fresh = size, rules["form"] == "count", "held" in rules, fresh
        self.kills = not flat and any(name in items for name in rules["kills"])
        self.step, self.ring, self.ignore = (0, False, False) if ribbon is None else (
            member(ribbon[0], ribbon[1]["interval"]) & 0xFF, *(bool(member(ribbon[0], ribbon[1][key]))
                                                               for key in ("ring", "ignore")))
        self.sums, self.carry, self.index, self.killed = [0] * count, [0] * count, [0] * count, [False] * count

    def start(self) -> None:
        self.index = [0] * len(self.index)
        self.killed = [False] * len(self.killed)

    def spawned(self, slot: int) -> None:
        self.sums[slot] = self.index[slot] = 0

    def decide(self, slot: int, particles: list, frames: int, asked: int) -> tuple[bool, bool]:
        taken, change = self.reserve(slot, particles, frames, asked, False)
        return taken, change < 0

    def reserve(self, slot: int, particles: list, frames: int, asked: int, pending: bool) -> tuple[bool, int]:
        if self.ring and self.rung(slot, particles, frames):
            return True, int(pending)
        if particles[slot].alive:
            return False, 0
        if pending:
            return True, 1
        if not slot % self.size:
            return asked != 0, -(asked != 0)
        taken = (self.follows if self.counted else self.paces)(slot, slot % self.size, particles, frames)
        particles[slot].held |= taken and self.marks
        return taken, 0

    def follows(self, slot: int, rank: int, particles: list, frames: int) -> bool:
        head, before, size = slot - rank, particles[slot - 1], self.size
        if not frames or self.sums[head] >= size - rank or not before.alive or before.state == self.fresh:
            return False
        self.sums[head] = min(frames - 1 + self.sums[head], size - rank - 1) & 0xFF
        return True

    def paces(self, slot: int, rank: int, particles: list, frames: int, ringed: bool = False) -> bool:
        head, size, step = slot - rank, self.size, self.step
        if not frames or not (self.ignore or self.sums[head] < step * (size - rank) & MASK):
            return False
        before = particles[head + (rank - 1) % size if ringed else slot - 1]
        if not before.alive or before.state == self.fresh:
            return False
        if not ringed and not self.ignore:
            self.sums[head] = min(self.sums[head] + max(frames - step, 0), (size - rank - 1) * step & MASK) & 0xFFFF
        total = self.carry[head] + frames
        self.carry[head] = total if total < step else min(total - step, 0xFF)
        return total >= step

    def rung(self, slot: int, particles: list, frames: int) -> bool:
        size = self.size
        rank, head = slot % size, slot - slot % size
        if rank == 1 and particles[head].alive and particles[head].state == self.fresh:
            particles[slot].held |= self.marks
            return True
        if head + size > len(particles):
            raise EfxFormatError("a ring-buffer ribbon particle group past the last particle makes the game read "
                                 "outside its particles")
        if not particles[head + size - 1].alive or rank != self.index[head] + 1 or not self.paces(
                slot, rank, particles, frames, True):
            return False
        self.index[head] = self.index[head] + 1 & 0xFF if self.index[head] + 1 < size - 1 else 0
        return True

    def released(self, slot: int, particles: list) -> None:
        if self.marks and self.kills and not slot % self.size:
            for follower in range(slot + 1, min(slot + self.size, len(particles))):
                self.killed[follower] |= particles[follower].alive
                particles[follower].held &= not particles[follower].alive

    def after(self, particles: list) -> None:
        if not self.kills:
            return
        size = self.size
        for head in range(0, len(particles) // size * size, size):
            if not particles[head].alive:
                for slot in range(head + 1, head + size):
                    self.killed[slot] |= particles[slot].alive
                    particles[slot].held &= not particles[slot].alive
