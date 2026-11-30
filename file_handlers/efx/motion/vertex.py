"""See docs/internals/efx-motion.md, Vertex columns."""

from __future__ import annotations

import numpy as np

from .words import passes, value_of


def _source(source: list, fields: dict, words: dict[str, int], form: int):
    kind, *args = source
    if kind == "word":
        return words[args[0]]
    if kind == "bits":
        return words[args[0]] >> args[1] & (1 << args[2]) - 1
    if kind == "value":
        return args[0]
    return form if kind == "form" else value_of(fields, args[0])


def columns(items: dict[str, dict], words: dict[str, int], inputs: dict, keys: list[str], rule: dict) -> tuple:
    out, stride, headers = [], 0, bytearray(b"\xff" * 32)
    for name, item in items.items():
        column, fields = rule["columns"].get(name), item | inputs
        if column is None or not passes(column.get("when", ["all"]), fields, words):
            continue
        form, size, number = next((form, size, *place, column["column"])[:3] for test, form, size, *place
                                  in column.get("forms", [[["all"], 0, column.get("size")]])
                                  if passes(test, fields, words))
        step = column.get("step", name)
        out.append((column["writer"], stride, keys.index(step) if step in keys else -1,
                    [int(_source(source, fields, words, form)) for source in column.get("ints", ())],
                    [float(_source(source, fields, words, form)) for source in column.get("reals", ())]))
        headers[number] = stride >> 2 & 0xFF
        stride += size
    return out, stride, bytes(headers)


def unported(items: dict[str, dict], rule: dict) -> list[str]:
    return [name for name in items if name in rule["unported"]] + [
        f"{name}: {', '.join(f'{member} {items[name][member]}' for member in when)}"
        for name, when in rule["unbuilt"] if name in items and all(items[name][member] in held
                                                                    for member, held in when.items())]


def uv_words(tail: tuple) -> bytes:
    first, second, blends, word0, word1 = tail
    packed = np.empty((len(blends), 11), np.uint32)
    packed[:, :4] = np.asarray(first, np.float32).view(np.uint32)
    packed[:, 4:8] = np.asarray(second, np.float32).view(np.uint32)
    packed[:, 8] = np.asarray(blends, np.float32).view(np.uint32)
    packed[:, 9], packed[:, 10] = word0 & 0xFFFFFFFF, word1 & 0xFFFFFFFF
    return packed.tobytes()
