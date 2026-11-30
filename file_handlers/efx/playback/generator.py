"""See docs/internals/efx-playback.md, Random numbers."""

from __future__ import annotations

from dataclasses import dataclass

from ..errors import EfxFormatError
from ..model import Item

MASK, UNIT, FRAME = 0xFFFFFFFF, 2.0 ** -32, 1 / 60


def xorshift(value: int) -> int:
    value ^= (value << 13) & MASK
    value ^= value >> 17
    value ^= (value << 5) & MASK
    return value


def signed(value: int) -> int:
    value &= MASK
    return value - (1 << 32) if value & 0x80000000 else value


def short(value: int) -> int:
    value &= 0xFFFF
    return value - 0x10000 if value & 0x8000 else value


def truncated(value) -> int:
    return int(value) & MASK if abs(value) < 2.0 ** 63 else 0


@dataclass(slots=True)
class Seeds:
    seed: int
    state: int = 1


class Generator:
    __slots__ = ("state",)

    def __init__(self, state: int):
        self.state = state & MASK

    @classmethod
    def salted(cls, salt: int, seeds: Seeds, extra: int = 0) -> Generator:
        return cls(xorshift((seeds.seed + xorshift((seeds.state + salt + extra) & MASK)) & MASK))

    def next(self) -> int:
        self.state = xorshift(self.state)
        return self.state

    def wide(self) -> int:
        return Generator.next(self)

    def pick(self, low: int, span: int) -> int:
        return ranged(self.next(), low, span)


class Stream(Generator):
    __slots__ = ("mask",)

    def __init__(self, state: int, bits: int):
        super().__init__(state)
        self.mask = (1 << bits) - 1

    def next(self) -> int:
        return super().next() & self.mask


def ranged(value: int, low: int, span: int) -> int:
    if not span & MASK:
        raise EfxFormatError("a range whose maximum is one below its minimum makes the game divide by zero")
    return (value % (span & MASK) + low) & MASK


def field(fields: dict, name: str):
    head, dot, tail = name.partition(".")
    held = fields.get(head) if dot else None
    return field(held.fields | held.extras, tail) if isinstance(held, Item) else fields[name]


def member(fields: dict, name: str):
    if name in fields:
        return fields[name]
    stem, _, index = name.rstrip("]").rpartition("[")
    return fields[stem][int(index)]


class Pairs:
    def pair(self, name: str) -> list[int]:
        return [member(self.fields, part) for part in self.rules[name]]

    def hashes(self, name: str) -> list[int | None]:
        if not self.rules["externs"]:
            return [None, None]
        return [self.fields[f"{part}.extern"] for part in self.rules[name]]

    def words(self, name: str) -> list[int]:
        return [value if held is None else signed(held) for value, held in zip(self.pair(name), self.hashes(name))]

    def bound(self, name: str, pair: list[int]) -> list | None:
        if not self.rules["externs"] or (held := self.hashes(name)) == [None, None]:
            return None
        for side in (0, 1):
            if held[side] in self.externs:
                pair[side] = signed(int(self.externs[held[side]]))
        return held
