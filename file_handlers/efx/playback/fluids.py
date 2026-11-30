"""See docs/internals/efx-playback.md, Fluids."""

from __future__ import annotations

lazy import numpy as np

from .generator import Generator, Seeds, member, ranged


class Fluids:
    def __init__(self, items: dict[str, dict], rules: dict, seeds: Seeds):
        self.rules, self.seeds, self.timed = rules, seeds, rules["timed"]
        self.kinds = [name for name in rules["kinds"] if name in items]
        self.delay = [member(items[self.timed], name) for name in rules["delay"]] if self.timed in items else None
        self.once = {name for name in rules.get("once", ()) if name in self.kinds}
        self.held, self.undone = ([name for name in rules.get(key, ()) if name in self.kinds]
                                  for key in ("held", "undone"))
        self.armed, self.left, self.timer = set(), dict.fromkeys(self.once, 1), np.float32(-1)

    @property
    def ended(self) -> bool:
        return any(kind in self.rules["ends"] for kind in self.kinds) or self.delay is not None and bool(self.timer < 0)

    def start(self) -> None:
        self.armed = set(self.kinds) - self.once

    def ready(self, kind: str) -> bool:
        return self.left[kind] != 0 if kind in self.left else kind in self.armed

    def turn(self, kind: str, back: bool) -> None:
        if kind in self.left:
            self.left[kind] += 1 if back else -1
        else:
            self.armed ^= {kind}

    def take(self, serial: int, starting: bool, delta) -> tuple[bool, int]:
        counted = 0
        for kind in self.kinds:
            if not self.ready(kind):
                continue
            counted += kind in self.rules["counted"]
            if kind == self.timed and self.waits(serial, delta):
                if starting:
                    break
                continue
            self.turn(kind, False)
            return True, counted
        return False, counted

    def hold(self, pending: bool, serial: int, delta) -> tuple[bool, int]:
        if pending and self.held:
            self.turn(self.held[0], True)
            return True, 0
        counted = 0
        for kind in self.held:
            if not self.ready(kind):
                continue
            counted += kind in self.rules["counted"]
            if kind != self.timed or self.due(serial, delta):
                self.turn(kind, False)
                return True, counted
        return False, counted

    def undo(self) -> None:
        for kind in self.undone:
            self.turn(kind, False)

    def waits(self, serial: int, delta) -> bool:
        if self.timer >= 0:
            self.timer = np.float32(self.timer - np.float32(delta))
            if self.timer > 0:
                return True
        elif self.delayed(serial):
            return True
        self.timer = np.float32(-1)
        return False

    def due(self, serial: int, delta) -> bool:
        if self.timer >= 0:
            if self.timer > np.float32(delta):
                return False
        elif self.delayed(serial):
            return False
        self.timer = np.float32(0)
        return True

    def delayed(self, serial: int) -> bool:
        frames = ranged(Generator.salted(self.rules["salt"], self.seeds, serial).next(), self.delay[0],
                        self.delay[1] - self.delay[0] + 1)
        if frames:
            self.timer = np.float32(np.float32(frames) * np.float32(self.rules["second"]))
        return bool(frames)
