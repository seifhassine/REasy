"""See docs/internals/efx-playback.md, Spawn."""

from __future__ import annotations

lazy import numpy as np

from .formula import Formulas, whole
from .generator import FRAME, MASK, Generator, Pairs, Seeds, signed, xorshift

ENDLESS = [0, 0]


class Spawn(Pairs):
    def __init__(self, fields: dict, rules: dict, options: dict, seeds: Seeds, externs: dict | None = None,
                 fixed: bool = False, formulas: Formulas | None = None, cloud: bool = False):
        self.fields, self.rules, self.options, self.seeds, self.cloud = fields, rules, options, seeds, cloud
        self.externs, self.formulas, self.ratio = externs or {}, formulas, None
        self.fixed = fixed and "resync" in rules and not options["LegacyFixRandomGeneration"]
        self.bursts, self.intervals, self.delays = (self.words(name) for name in ("burst", "interval", "delay"))
        self.by_frames = "by_frames" in rules and bool(fields[rules["by_frames"]])
        self.span = self.pair("frames" if self.by_frames else "loops")
        self.endless = self.span == ENDLESS
        self.loop = -1 if self.endless else 0
        self.try_all = bool(fields[rules["try_all"]]) if "try_all" in rules else False
        self.ring = "ring" in rules and bool(fields[rules["ring"]])
        self.by_time = "by_time" in rules and bool(fields[rules["by_time"]])
        self.waiting = self.in_delay = self.starting = self.restarted = self.full = self.listening = False
        self.chance = self.wait = self.interval = self.burst = self.count = self.revival_wait = 0
        self.revival = self.revivals()

    def external(self, name: str, pair: list[int], own: bool = False) -> None:
        if self.bound(name, pair) is None:
            return
        low, high = self.words(name) if own else pair
        if high < low:
            pair[:] = high, high

    @property
    def chancing(self) -> bool:
        return self.try_all and self.chance >= 1

    def revivals(self) -> int:
        rules = self.rules
        if "revive" not in rules or not self.fields[rules["revive"]]:
            return 0
        low, span = self.pair("revivals")
        if [low, span] == ENDLESS:
            return -1
        return signed(Generator.salted(rules["revival_salt"], self.seeds).pick(low, span + 1))

    def loops(self, random: Generator) -> int:
        low, high = self.span
        if self.endless:
            return -1
        if self.ratio is not None and not self.by_frames:
            return whole(np.float32(high) * self.ratio + np.float32(low))
        return signed(random.pick(low, high - low + 1 if "bounds" in self.rules else high + 1))

    def revive(self, random: Generator) -> None:
        if self.loop != 0 or self.revival == 0:
            return
        low, span = self.pair("revival_wait")
        self.loop = self.loops(random)
        self.revival_wait = random.pick(low, span + 1)
        self.wait = 0
        if self.revival != -1:
            self.revival -= 1

    def draw(self, random: Generator, pair: list[int]) -> int:
        return random.pick(pair[0], pair[1] - pair[0] + 1)

    def start(self, random: Generator) -> None:
        if not self.endless:
            self.loop = self.loops(random)
        self.wait = self.draw(random, self.delays) & 0xFFFF
        self.waiting, self.in_delay, self.starting = False, self.wait != 0, True
        if "prime" in self.rules:
            self.interval = self.draw(random, self.intervals) & 0xFFFF
            self.burst = self.draw(random, self.bursts)
        self.revival, self.revival_wait = self.revivals(), 0

    def emit(self, frames: int, delta, random: Generator, late: bool) -> bool:
        frame = np.float32(FRAME)
        self.burst = self.draw(random, self.bursts)
        self.interval = self.draw(random, self.intervals) & 0xFFFF
        self.restarted = self.wait == 0
        if self.restarted or "reload" in self.rules:
            self.wait = self.interval
        steps = self.wait + 1
        if self.chancing:
            self.chance, steps = max(self.chance - frames, 0), 1
        elif self.restarted and "chance" in self.rules:
            self.chance = self.fields[self.rules["chance"]]
        scale = max(np.floor(np.float32(delta) / (np.float32(steps) * frame)), np.float32(1))
        self.count = int(scale * np.float32(self.burst)) & MASK
        if self.options["FixedSpawnNum"]:
            self.count = min(self.count, self.burst)
        raised, self.waiting, self.in_delay = self.in_delay and "quiet_delay" not in self.rules, False, False
        if not self.by_frames and not late and not self.endless:
            self.loop = signed(self.loop - (self.loop != 0))
            self.revive(random)
        return raised

    def run(self, first: bool, frames: int, delta, random: Generator) -> tuple[bool, bool]:
        rules, self.restarted, eager = self.rules, False, "eager" in self.rules
        if self.options["LegacyMode2018"]:
            spawn = frames > self.wait or (eager and not self.wait)
            self.wait -= 0 if spawn else frames
        else:
            self.wait = self.wait - frames if frames < self.wait else 0
            spawn = self.wait == 0
        held = late = raised = False
        if not spawn:
            self.count, self.waiting, held = 0, True, self.in_delay
            spawn = late = self.chancing
        if spawn and not self.listening and (first or eager or (not delta <= 0 if self.by_time else frames)):
            raised = self.emit(frames, delta, random, late)
        if spawn and first and "full" in rules and self.fields[rules["full"]]:
            self.count, self.full = self.fields[rules["full_count"]] & MASK, True
        if (not held or "frames_held" in rules) and self.by_frames and not self.endless:
            self.loop = signed(self.loop - frames) if self.loop & MASK >= frames else 0
            self.revive(random)
        return held, raised

    def update(self, first: bool, frames: int, delta, stop: bool = False,
               pause: bool = False) -> tuple[int, bool, bool]:
        self.full = held = raised = False
        if first and not self.options["LegacyMode2018"]:
            self.seeds.state = xorshift(self.seeds.seed)
        if first:
            self.bursts, self.intervals = self.words("burst"), self.words("interval")
            self.external("delay", self.delays, own=True)
        self.external("burst", self.bursts)
        self.external("interval", self.intervals)
        if self.formulas is not None:
            self.formulas.spawn(self, first)
            if self.cloud:
                _, held, raised = self.step(first, frames, delta, stop, pause)
        if held:
            return self.count, held, raised
        if self.cloud:
            self.bursts = [0, 0]
        count, held, again = self.step(first or raised, frames, delta, stop, pause)
        return count, held, raised or again

    def step(self, first: bool, frames: int, delta, stop: bool, pause: bool) -> tuple[int, bool, bool]:
        legacy, seeds, held, raised = self.options["LegacyMode2018"], self.seeds, False, False
        random = Generator.salted(self.rules["salt"], seeds)
        if first:
            self.start(random)
        if stop:
            self.count = self.revival = self.revival_wait = self.chance = 0
            self.waiting = self.restarted = False
        elif (self.loop == 0 and not self.chancing) or pause or self.revival_wait:
            self.count, self.restarted, self.try_all = 0, False, False
        else:
            held, raised = self.run(first, frames, delta, random)
        resynced = self.fixed and self.starting
        if not held and self.starting:
            raised, self.starting = True, False
        if not first and not legacy and self.count:
            seeds.state = xorshift(seeds.seed if resynced else seeds.state)
        self.revival_wait = max(self.revival_wait - frames, 0)
        return self.count, held, raised
