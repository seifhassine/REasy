"""See docs/internals/efx-motion.md, Engine."""

from __future__ import annotations

import functools
import struct

import numpy as np

from ..model import Item
from ..playback.generator import member, signed
from ..records import EXTERN
from ..rules import effect_rules

F = np.float32


def bits(word: int) -> float:
    return struct.unpack("<f", struct.pack("<I", word))[0]


@functools.cache
def zeros(version: int, name: str) -> dict:
    return effect_rules(version).items[name].record.zeros


def flat(fields: dict, zero: dict, version: int) -> tuple[dict, dict]:
    for key, held in [(key, held) for key, held in fields.items() if isinstance(held, Item)]:
        inner, low = flat(held.fields | held.extras, zeros(version, held.type), version)
        fields = fields | {f"{key}.{name}": value for name, value in inner.items()}
        zero = zero | {f"{key}.{name}": value for name, value in low.items()}
    return fields, zero


def places(fields: dict, name: str) -> list[str]:
    if name in fields:
        held = fields[name]
        return [f"{name}[{at}]" for at in range(len(held))] if isinstance(held, (list, tuple)) else [name]
    return [f"{name}.{tail}" for tail in ("sr" if f"{name}.x" not in fields else "xyz" if f"{name}.z" in fields
                                          else "xy")]


def value(held, word, real: bool, parameters: dict):
    if real:
        return F(held if word is None else parameters[word][0] if word in parameters else bits(word))
    return held if word is None else int(parameters[word][0] if word in parameters else signed(word))


def resolved(fields: dict, zero: dict, name: str, parameters: dict) -> tuple[tuple, list]:
    if f"{name}.g" in fields:
        word = fields.get(f"{name}{EXTERN}")
        tone = (tuple(fields[f"{name}.{part}"] for part in "rgba") if word is None else parameters[word][1]
                if word in parameters else tuple(word.to_bytes(4, "little")))
        return (tone,), [word]
    spots = places(fields, name)
    words = [fields.get(f"{spot}{EXTERN}") for spot in spots]
    return tuple(value(member(fields, spot), word, isinstance(member(zero, spot), float), parameters)
                 for spot, word in zip(spots, words)), words


def named(rule: dict, fields: dict) -> dict:
    return rule.get("members", {}) | {key: name for field, modes in rule.get("modes", {}).items()
                                      for key, name in modes[str(fields[field])].items()}


def members(rule: dict, fields: dict, zero: dict, parameters: dict) -> tuple[dict, dict]:
    values, words = {}, {}
    for key, name in named(rule, fields).items():
        values[key], held = resolved(fields, zero, name, parameters)
        words |= {(key, side): word for side, word in enumerate(held) if word is not None}
    return values, words


def written(rule: dict, fields: dict, held: dict) -> dict:
    out = dict(fields)
    for key, name in named(rule, fields).items():
        if f"{name}.g" in fields:
            out |= {f"{name}.{part}": value for part, value in zip("rgba", held[key][0])}
        elif isinstance(fields.get(name), (list, tuple)):
            out[name] = type(fields[name])(held[key])
        else:
            out |= dict(zip(places(fields, name), held[key]))
    return out


class Instance:
    def __init__(self, values: dict, words: dict, parameters: dict):
        self.items = {key: list(held) for key, held in values.items()}
        self.held = {key: list(held) for key, held in values.items()}
        self.found = {place for place, word in words.items() if word in parameters}
        self.written = set()
        self.raw = {(key, side): tuple(word.to_bytes(4, "little")) if isinstance(values[key][side], tuple)
                    else F(bits(word)) for (key, side), word in words.items()}

    def refresh(self) -> None:
        self.written.clear()
        for key, side in self.found:
            self.held[key][side] = self.items[key][side]

    def base(self, key: str, side: int, mode: str):
        if mode == "held" or mode == "current" and (key, side) in self.written:
            return self.held[key][side]
        if (key, side) not in self.raw or mode == "resolved":
            return self.items[key][side]
        return self.held[key][side] if mode == "bound" else self.raw[key, side]
