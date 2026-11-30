"""See docs/internals/efx-playback.md, Life."""

from __future__ import annotations

from dataclasses import dataclass

lazy import fastefx
lazy import numpy as np

from .generator import Generator, Pairs, Seeds, member, ranged, short

_CLEAR, OPAQUE = (0, 1, 255), (1, 1, 255)


@dataclass(slots=True)
class Particle:
    serial: int = 0
    remaining: int = 0
    appear: int = 0
    keep: int = 0
    total: int = 0
    hold: int = 0
    linger: int = 0
    state: int = 0
    event: int = 0
    shown: tuple[int, int, int] = _CLEAR
    aged: bool = False
    alive: bool = False
    release: bool = False
    fade: bool = False
    held: bool = False
    marked: bool = False
    fresh: bool = False

    @property
    def alpha(self) -> int:
        part, whole, scale = map(np.float32, self.shown)
        with np.errstate(invalid="ignore", divide="ignore"):
            value = part / whole * scale
        return int(value) & 0xFF if abs(value) < 1 << 31 else 0

    @property
    def ratio(self):
        if not self.aged:
            return np.float32(0)
        total = np.float32(self.total & 0xFFFF)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (total - np.float32(self.remaining)) / total


@dataclass(slots=True)
class States:
    initialize: int
    appear: int
    keep: int
    holding: int
    vanish: int
    terminate: int


class Life(Pairs):
    def __init__(self, fields: dict, rules: dict, seeds: Seeds, externs: dict | None = None, items: dict | tuple = ()):
        self.fields, self.rules, self.seeds, self.externs = fields, rules, seeds, externs or {}
        self.kind, self.states, self.forever = fields[rules["event"]], States(**rules["states"]), rules["forever"]
        self.self_timer, self.keep_hold = (rules["kinds"][name] for name in ("self_timer", "keep_hold"))
        self.appear, self.keep, self.vanish = (self.words(name) for name in ("appear", "keep", "vanish"))
        self.hold = self.pair("hold")
        self.opaque = {state for name, member, value, state in rules.get("opaque", ())
                       if name in items and items[name][member] == value}
        node = rules.get("node")
        held = items[node["item"]] if node is not None and node["item"] in items else None
        self.node = None if held is None or not held[node["flag"]] else (
            [abs(np.float32(member(held, part))) for part in node["speed"]], member(held, node["loops"]))
        self.native = fastefx.Life(Particle, rules, self.kind, self.opaque, self.node is not None)
        self.step, self.enter, self.settle = self.native.step, self.native.enter, self.native.settle

    @property
    def waiting(self) -> bool:
        return self.native.waiting

    def update(self) -> None:
        for name, pair in (("appear", self.appear), ("keep", self.keep), ("vanish", self.vanish)):
            if (held := self.bound(name, pair)) is None:
                continue
            low, high = (own if mark is None else value for own, mark, value in zip(self.words(name), held, pair))
            if high < low:
                pair[:] = high, high

    def spawn(self, particle: Particle) -> None:
        random = Generator.salted(self.rules["salt"], self.seeds, particle.serial)
        first, second, third = random.next(), random.next(), random.next()
        particle.appear = short(ranged(first, self.appear[0], self.appear[1] - self.appear[0] + 1))
        particle.keep = short(ranged(second, self.keep[0], self.keep[1] - self.keep[0] + 1) + particle.appear)
        particle.total = short(ranged(third, self.vanish[0], self.vanish[1] - self.vanish[0] + 1) + particle.keep)
        particle.remaining = particle.total
        if self.kind == self.self_timer and not particle.held:
            particle.hold = 0
        elif not self.hold[0] if "low_hold" in self.rules else self.hold == [0, 0]:
            particle.hold = self.forever
        else:
            particle.hold = short(ranged(second, self.hold[0], self.hold[1] - self.hold[0] + 1))
        particle.shown, particle.aged, particle.fresh = _CLEAR if particle.appear else OPAQUE, False, True
        self.enter(particle, self.states.initialize)
        self.native.waiting = False
        if self.node is not None:
            self.native.timer = self.timed()
        self.settle(particle)

    def timed(self):
        (first, second), loops = self.node
        gap = first - second
        if not gap > 0:
            return np.float32(0)
        scale = self.rules["node"]["scale"]
        with np.errstate(all="ignore"):
            span = np.float32(1) / gap * (np.float32(loops - 1) if loops >= 3 else np.float32(1))
            rounds = np.ceil(np.float32(self.vanish[1]) / np.float32(scale[0]) / (span / np.float32(scale[1])))
            whole = int(rounds) if abs(rounds) < 1 << 31 else -1 << 31
            return span * np.float32(whole if whole >= 2 else 1)

    def age(self, particle: Particle, passed) -> int:
        total, appear, keep = (value & 0xFFFF for value in (particle.total, particle.appear, particle.keep))
        elapsed = int(passed * np.float32(total))
        particle.remaining = short(total - elapsed)
        if elapsed < appear:
            particle.shown = elapsed * 255, appear, 1
        elif elapsed < keep:
            particle.shown = OPAQUE
        elif elapsed >= total:
            particle.shown = _CLEAR
        else:
            particle.shown = (total - elapsed) * 255, total - keep & 0xFFFF, 1
        return elapsed

    def restore(self, particle: Particle, left: int, span: int, stage: int) -> None:
        states = self.states
        if stage == 0:
            particle.remaining = short(particle.total - particle.appear + left)
            particle.appear, particle.state, particle.shown = short(span), states.appear, (left, span, 255)
        elif stage == 1:
            particle.remaining = short(particle.total - particle.keep + left)
            particle.keep, particle.state, particle.shown = short(particle.appear + span), states.keep, OPAQUE
        elif stage == 2 and self.kind & 3 == self.keep_hold:
            particle.hold, particle.state, particle.shown = short(left), states.holding, OPAQUE
        elif stage == 3:
            particle.total = short(particle.keep + span)
            particle.remaining, particle.state, particle.shown = short(left), states.vanish, (left, span, 255)
