"""See docs/internals/efx-playback.md, Rules."""

from __future__ import annotations

import functools

lazy from file_handlers.layout_codec import load_table, merged

from ..errors import EfxFormatError
from ..rules import DATA_DIRECTORY

_PARTS = ("options", "player", "seed", "spawn", "life", "formula", "sequence", "parts", "launch", "draws", "gpu",
          "chain", "notes", "fluids")
_BOUNDED = {"Spawn": ("burst", "interval", "delay"), "Life": ("appear", "keep", "vanish", "hold")}


@functools.cache
def playback_rules(version: int) -> dict:
    table = load_table(DATA_DIRECTORY, "playback", EfxFormatError)
    return merged(table["families"], table["versions"][str(version)], _PARTS) | {"version": version}


@functools.cache
def bounded(version: int, kind: str) -> frozenset[str]:
    if kind not in _BOUNDED:
        return frozenset()
    part = playback_rules(version)[kind.lower()]
    pairs = _BOUNDED[kind] + (("loops",) if "bounds" in part else ())
    return frozenset(name for pair in pairs for name in part[pair])
