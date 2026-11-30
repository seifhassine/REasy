"""See docs/internals/efx-playback.md, Path translation."""

from __future__ import annotations

lazy import numpy as np

lazy from file_handlers.engine_math import crt

from ..errors import EfxFormatError
from .generator import UNIT, Generator, Seeds


def ends(fields: dict, rules: dict | None) -> bool:
    item = None if rules is None else fields.get(rules["item"])
    names = None if rules is None else rules["members"]
    return item is not None and str(item[names["type"]]) in rules["ends"] and (
        item[names["length"]] != 0 or item[names["placing"]] == 1)


class Path:
    def __init__(self, fields: dict, rules: dict, seeds: Seeds, slots: int):
        item, names = fields[rules["item"]], rules["members"]
        self.seeds, self.salt, self.end = seeds, rules["salt"], rules["ends"][str(item[names["type"]])]
        self.item = rules["item"]
        if len(item[names["points"]]) < 2 and item[names["placing"]] != 1:
            raise EfxFormatError("a path with fewer than two points makes the game read outside its point table")
        self.length = np.float32(item[names["length"]])
        self.bases = [tuple(np.float32(item[f"{names[name]}.{part}"]) for part in rules["parts"][name])
                      for name in ("speed", "coef", "start")]
        self.pairs = [list(pair) for pair in self.bases]
        self.runs = [[np.float32(0), np.float32(0), np.float32(0), False] for _ in range(slots)]

    def begin(self, slot: int) -> None:
        if not self.length:
            return
        random, one = Generator.salted(self.salt, self.seeds, slot), np.float32(1)
        (speed, spread), (coef, swing), (low, high) = self.pairs
        drawn = [np.float32(random.next()) * np.float32(UNIT) for _ in range(3)]
        run = [(drawn[0] + drawn[0] - one) * spread + speed, (drawn[1] + drawn[1] - one) * swing + coef]
        self.runs[slot] = [*run, self.length * ((high - low) * drawn[2] + low), False]

    def step(self, slot: int, delta) -> str | None:
        run = self.runs[slot]
        if not self.length:
            return None
        if not run[3] and delta > 0:
            run[0] = np.float32(crt("powf")(float(run[1]), float(delta * np.float32(60)))) * run[0]
            run[2] = run[0] * delta + run[2]
            run[3] = run[2] >= self.length or np.float32(0) >= run[2]
        return self.end if run[3] else None
