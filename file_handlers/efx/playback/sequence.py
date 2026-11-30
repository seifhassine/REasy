"""See docs/internals/efx-playback.md, UV sequences."""

from __future__ import annotations

from dataclasses import dataclass

lazy import numpy as np

lazy from file_handlers.engine_math import crt

from ..errors import EfxFormatError
from .generator import FRAME, MASK, UNIT, Generator, Seeds, signed, truncated

RANDOM = 2


def linked(fields: dict, rules: dict, played: bool = True) -> str | None:
    item, names = fields.get(rules["item"]), rules["members"]
    if item is None or played and item[names["play"]] != rules["ending"]:
        return None
    return item[names["path"]] or None


@dataclass(slots=True)
class Run:
    sequence: int
    pattern: int
    duration: object
    timer: object
    start: object = 0.0
    end: object = 0.0
    change: object = 0.0
    passed: object = 0.0


class Sequence:
    def __init__(self, fields: dict, rules: dict, seeds: Seeds, uvs, slots: int):
        if not uvs.sequences:
            raise EfxFormatError("a .uvs file without sequences makes the game read outside its sequence table")
        item, names = fields[rules["item"]], rules["members"]
        self.counts = [sequence.pattern_count & MASK for sequence in uvs.sequences]
        self.rules, self.seeds, self.salt = rules, seeds, rules["salt"]
        rows = [row for sequence in uvs.sequences for row in sequence.patterns]
        self.table = np.array([(row.left, row.top, row.right, row.bottom) for row in rows] + [(0, 0, 0, 0)],
                              np.float32)
        self.sizes, self.firsts = np.array(self.counts, np.int64), np.cumsum([0, *self.counts[:-1]], dtype=np.int64)
        starts = np.cumsum([0, *(len(row.cutout_uvs) for row in rows)])
        self.cutouts = np.array([start if row.cutout_uvs else -1 for start, row in zip(starts, rows)], np.int64)
        self.bases = tuple(item[names[name]] for name in ("sequence", "pattern", "speed"))
        self.ranges = [list(pair) for pair in self.bases]
        self.play, self.attributes = item[names["play"]], [item[name] for name in rules["attributes"]]
        self.order = rules["attributes"].index(names["order"])
        modifier = rules.get("modifier")
        self.modifier = fields.get(modifier["item"]) if modifier else None
        if self.modifier is not None and "use" in modifier["members"] and not self.modifier[modifier["members"]["use"]]:
            self.modifier = None
        self.early = False
        self.runs: list[Run | None] = [None] * slots
        self.reverse, self.ended, self.fresh = [False] * slots, [False] * slots, [False] * slots
        self.marks, self.blends = [0] * slots, [np.float32(0)] * slots

    def count(self, run: Run) -> int:
        return self.counts[min(run.sequence, len(self.counts) - 1)]

    @staticmethod
    def draw(random: Generator, pair: list[int], clamp: bool) -> int:
        low, high = pair
        if low == high:
            return low & 0xFF
        span = max(signed(high - low), 1) if clamp else (high - low) & MASK
        return (low + random.next() % span) & 0xFF

    @staticmethod
    def drawn(random: Generator, pair: list[float]):
        low, high = np.float32(pair[0]), np.float32(pair[1])
        return np.float32(random.next()) * np.float32(UNIT) * (high - low) + low

    @staticmethod
    def lasting(speed):
        return np.float32(FRAME) / speed if speed > 0 else np.float32(0)

    def flip(self, slot: int, random: Generator) -> None:
        marks = self.marks[slot]
        for at, value in enumerate(self.attributes):
            bit = random.next() & 1 if value == RANDOM else value
            if value <= RANDOM:
                marks = marks & ~(1 << at) | bit << at
        self.marks[slot], self.reverse[slot] = marks, bool(marks >> self.order & 1)

    def flipped(self, slot: int) -> None:
        self.marks[slot] |= sum(1 << self.rules["attributes"].index(name) for name in self.rules["flips"])

    def start(self, slot: int, serial: int, delta, ratio) -> None:
        before = self.runs[slot] or Run(0, 0, np.float32(0), np.float32(0))
        self.runs[slot] = run = Run(before.sequence, before.pattern, before.duration, before.timer)
        self.ended[slot] = False
        if self.early:
            self.retimed(run, serial)
        self.begin(slot, serial, delta, ratio, run)
        self.blended(slot, run, True)
        if self.modifier is not None and not self.early:
            self.retimed(run, serial)

    def step(self, slot: int, delta, ratio) -> None:
        run = self.runs[slot]
        if self.early:
            self.modify(run, delta * np.float32(60))
        self.advance(slot, run, delta, ratio)
        self.blended(slot, run, False)
        if self.modifier is not None and not self.early:
            self.modify(run, delta * np.float32(60))

    def blended(self, slot: int, run: Run, fresh: bool) -> None:
        self.fresh[slot] = fresh
        self.blends[slot] = run.timer / run.duration if run.duration > 0 else np.float32(1)

    def begin(self, slot: int, serial: int, delta, ratio, run: Run) -> None:
        random, clamp = Generator.salted(self.salt, self.seeds, serial), self.rules["clamp"]
        run.sequence, run.pattern = self.draw(random, self.ranges[0], clamp), self.draw(random, self.ranges[1], clamp)
        run.duration, run.timer = self.lasting(self.drawn(random, self.ranges[2])), np.float32(0)
        self.flip(slot, random)

    def moved(self, run: Run, delta, strict: bool) -> int | None:
        run.timer = timer = run.timer + delta
        if not (run.duration < timer if strict else run.duration <= timer):
            return None
        quotient = timer / run.duration
        whole = truncated(quotient)
        run.timer = (quotient - np.float32(whole)) * np.float32(FRAME)
        return whole

    def advance(self, slot: int, run: Run, delta, ratio) -> None:
        if not self.play or not run.duration > 0 or (whole := self.moved(run, delta, self.rules["strict"])) is None:
            return
        count, ending = self.count(run), self.play == self.rules["ending"]
        looping = not ending and self.play != self.rules["hold"]
        if self.reverse[slot]:
            if whole <= run.pattern:
                run.pattern = (run.pattern - whole) & 0xFF
            elif looping and not count:
                raise EfxFormatError("a looping UV sequence of no patterns makes the game divide by zero")
            elif looping:
                run.pattern = (count - (whole % count if count < whole else whole)) & 0xFF
            else:
                run.pattern, self.ended[slot] = 0, self.ended[slot] or ending
            run.pattern = min(run.pattern, (count - 1) & MASK) & 0xFF
        elif (run.pattern + whole) & (MASK if self.rules["wide"] else 0xFF) < count:
            run.pattern = (run.pattern + whole) & 0xFF
        else:
            run.pattern, self.ended[slot] = 0 if looping else (count - 1) & 0xFF, self.ended[slot] or ending

    def tail(self, slots: list[int], cutting: bool) -> tuple:
        names, runs = self.rules["attributes"], [self.runs[slot] for slot in slots]
        held = np.array([run.sequence for run in runs], np.int64)
        sequence, pattern = np.minimum(held, len(self.counts) - 1), np.array([run.pattern for run in runs], np.int64)
        marks = np.array([self.marks[slot] for slot in slots], np.int64)
        u, v, rotate = (marks >> names.index(name) & 1 for name in (*self.rules["flips"], self.rules["rotate"]))
        count, reverse = self.sizes[sequence], np.array([self.reverse[slot] for slot in slots], np.int64)
        with np.errstate(all="ignore"):
            before = np.where(reverse, (pattern + 1) % count, np.where(pattern != 0, pattern, count) - 1)
        lanes = np.stack([2 * u, 1 + 2 * v, 2 - 2 * u, 3 - 2 * v], 1)
        first, second = (np.take_along_axis(self.table[np.where(
            count > 0, self.firsts[sequence] + np.minimum(at, count - 1), -1)], lanes, 1) for at in (pattern, before))
        ended = np.array([self.ended[slot] for slot in slots], np.int64)
        at = self.rules["tail"]
        word1 = reverse << at["reverse"] | rotate << at["rotate"] | ended << at["ended"]
        if cutting:
            if (self.firsts[sequence] + pattern >= len(self.cutouts)).any():
                raise EfxFormatError("a pattern past its .uvs file's cutout table makes the game read outside it")
            cut, (low, size) = self.cutouts[self.firsts[sequence] + pattern], at["cutout"]
            word1 |= np.where(cut < 0, (1 << size) - 1, cut) << low
        return (first, np.where(np.array([self.fresh[slot] for slot in slots])[:, None], first, second),
                np.array([self.blends[slot] for slot in slots], np.float32),
                held << at["sequence"] | pattern << at["pattern"] | u << at["u"] | v << at["v"], word1)

    def retimed(self, run: Run, serial: int) -> None:
        rules, item = self.rules["modifier"], self.modifier
        random, names = Generator.salted(rules["salt"], self.seeds, serial), rules["members"]
        run.start, run.end, run.change = (self.drawn(random, item[names[name]]) for name in ("init", "final", "change"))
        run.passed = np.float32(1 if item[names["coef"]] else 0)
        self.modify(run, np.float32(0))

    def modify(self, run: Run, frames) -> None:
        rules, one = self.rules["modifier"], np.float32(1)
        if not self.play & rules["playing"]:
            return
        with np.errstate(all="ignore"):
            if self.modifier[rules["members"]["coef"]]:
                run.passed = np.float32(crt("powf")(float(run.change), float(frames))) * run.passed
                ratio = one - run.passed
            else:
                run.passed = frames + run.passed
                ratio = run.passed / run.change
                if not (ratio < one or rules["keep_nan"] and np.isnan(ratio)):
                    ratio = one
            speed = (one - ratio) * run.start + ratio * run.end
            run.duration = np.float32(FRAME) / speed if speed > 0 else np.float32(0)
