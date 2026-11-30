"""See docs/internals/efx-format.md."""

from __future__ import annotations

import re
import struct

lazy from file_handlers.layout_codec import RecordCodec

from .errors import EfxFormatError

FILLER = re.compile(r"(^|\.)(unused|reserve[rd]?|padding)\d*$")
EXTERN = ".extern"


def _fields(entries) -> list[dict]:
    return [entry if isinstance(entry, dict) else dict(zip(("at", "type", "name"), entry)) for entry in entries]


def _zeros(fields):
    for field in fields:
        if "bits" in field:
            yield from ((bit, 0) for _, _, bit in field["bits"])
        elif field.get("name"):
            kind, _, count = field["type"].partition("x")
            zero = 0.0 if kind.startswith("f") else 0
            yield field["name"], (zero,) * int(count) if count else zero


def _externs(fields):
    named = {field["name"]: field["at"] for field in fields if field.get("name")}
    for field in fields:
        for _, _, bit in field.get("bits", ()):
            if bit.endswith(EXTERN):
                target = bit[:-len(EXTERN)]
                base, _, index = target[:-1].rpartition("[")
                if target in named:
                    yield bit, named[target]
                elif target.endswith("]") and base in named:
                    yield bit, named[base] + 4 * int(index)
                else:
                    yield bit, next(word["at"] for word in fields if "bits" in word and all(
                        name.startswith(target + ".") for _, _, name in word["bits"]))


class Layout:
    def __init__(self, name: str, spec: dict):
        self.name, self.size, self.fields = name, spec["size"], _fields(spec["fields"])
        self.groups = tuple((group["by"], {int(value): {**case, "fields": _fields(case["fields"])}
                                           for value, case in group["cases"].items()})
                            for group in spec.get("variants", ()))
        self.codecs = {(): RecordCodec(name, self.size, self.fields, EfxFormatError)}
        members = [*self.fields, *(field for _, cases in self.groups for case in cases.values()
                                   for field in case["fields"])]
        self.zeros = dict(_zeros(members))
        self.filler = {name: zero for name, zero in self.zeros.items() if FILLER.search(name)}
        self.externs = tuple(_externs(members))
        self.words = {field["name"]: [(low, bit) for low, _, bit in field["bits"] if bit not in self.filler]
                      for field in self.fields if "bits" in field and field.get("name")}
        self.offsets = self.codecs[()].offsets
        cases = [((index, value),) for index, (_, cases) in enumerate(self.groups) for value in cases]
        self.names = frozenset().union(*(self._codec(chosen).names for chosen in [(), *cases])) - self.filler.keys()

    def members(self, record: dict) -> list[dict]:
        fields = self.fields
        for index, value in self._chosen(record):
            case = self.groups[index][1][value]
            fields = [*(field for field in fields if not case["at"] <= field["at"] < case["at"] + case["size"]),
                      *case["fields"]]
        return fields

    def active(self, record: dict) -> frozenset[str]:
        return self._codec(self._chosen(record)).names - self.filler.keys()

    def _codec(self, chosen: tuple) -> RecordCodec:
        if chosen not in self.codecs:
            self.codecs[chosen] = RecordCodec(self.name, self.size, self.members(dict(
                (self.groups[index][0], value) for index, value in chosen)), EfxFormatError)
        return self.codecs[chosen]

    def _chosen(self, record: dict) -> tuple:
        return tuple((index, record[by]) for index, (by, cases) in enumerate(self.groups) if record.get(by) in cases)

    def _values(self, data, offset: int) -> dict:
        record = self.codecs[()].decode(data, offset)
        chosen = self._chosen(record)
        return self._codec(chosen).decode(data, offset) if chosen else record

    def word(self, record: dict, name: str) -> int:
        return sum((record[bit] is not None if bit.endswith(EXTERN) else record[bit]) << low
                   for low, bit in self.words[name])

    def decode(self, data, offset: int) -> dict:
        record = self._values(data, offset)
        if bound := [(flag, at) for flag, at in self.externs if record[flag]]:
            raw = bytearray(data[offset:offset + self.size])
            hashes = [struct.unpack_from("<I", raw, at)[0] for _, at in bound]
            for _, at in bound:
                raw[at:at + 4] = bytes(4)
            record = self._values(raw, 0) | dict(zip((flag for flag, _ in bound), hashes))
        record.update((flag, None) for flag, _ in self.externs if flag not in dict(bound))
        return {name: value for name, value in record.items() if name not in self.filler} if self.filler else record

    def decode_table(self, data, offset: int, count: int) -> list[dict]:
        if self.groups or self.externs or self.filler:
            return [self.decode(data, offset + index * self.size) for index in range(count)]
        return self.codecs[()].decode_table(data, offset, count)

    def encode(self, record: dict) -> bytes:
        bound = [(flag, at) for flag, at in self.externs if record[flag] is not None]
        flags = {flag: int(record[flag] is not None) for flag, _ in self.externs}
        data = self._codec(self._chosen(record)).encode({**self.filler, **record, **flags})
        if not bound:
            return data
        data = bytearray(data)
        for flag, at in bound:
            struct.pack_into("<I", data, at, record[flag])
        return bytes(data)

    def blank(self) -> dict:
        return {name: None if name.endswith(EXTERN) else zero for name, zero in dict(_zeros(self.fields)).items()
                if name not in self.filler}
