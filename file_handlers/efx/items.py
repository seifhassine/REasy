"""See docs/internals/efx-format.md."""

from __future__ import annotations

import itertools
import math
import struct

lazy from utils.hash_util import murmur3_hash

lazy from .codec import read_effect, write_effect

from .equation import read_solver, write_solver
from .errors import EfxFormatError
from .model import Item
from .records import Layout
from .stream import Cursor, terminated


def _utf16(text: str) -> bytes:
    return (text + "\0").encode("utf-16-le")


def _read_string(cursor, item, extra, rules):
    data = cursor.take(extra.get("unit", 1) * cursor.u32())
    item.extras[extra["name"]] = terminated(data, "utf-16-le", f"{item.type}.{extra['name']}")


def _write_string(item, extra, fields, rules):
    data = _utf16(item.extras[extra["name"]])
    if len(data) >= extra.get("max", 1 << 32):
        raise EfxFormatError(f"{item.type}.{extra['name']} takes {len(data)} bytes; the engine reads under "
                             f"{extra['max']}")
    return struct.pack("<I", len(data) // extra.get("unit", 1)) + data


def _read_chars(cursor, item, extra, rules):
    data = cursor.take(extra.get("unit", 2) * item.fields[extra["length"]])
    item.extras[extra["name"]] = terminated(data, "utf-16-le", f"{item.type}.{extra['name']}") if data else None


def _write_chars(item, extra, fields, rules):
    data = b"" if item.extras[extra["name"]] is None else _utf16(item.extras[extra["name"]])
    fields[extra["length"]] = len(data) // extra.get("unit", 2)
    return data


def _read_paths(cursor, item, extra, rules):
    raw, count = cursor.take(2 * item.fields[extra["length"]]), item.fields[extra["count"]] + extra["plus"]
    ends = [0, *itertools.accumulate(struct.unpack(f"<{count}I", cursor.take(4 * count)))]
    if 2 * ends[-1] != len(raw):
        raise EfxFormatError(f"{item.type}.{extra['name']}: lengths cover {ends[-1]} of {len(raw) // 2} characters")
    item.extras[extra["name"]] = [terminated(raw[2 * start:2 * end], "utf-16-le", f"{item.type}.{extra['name']}")
                                  for start, end in zip(ends, ends[1:])]


def _write_paths(item, extra, fields, rules):
    data = [_utf16(path) for path in item.extras[extra["name"]]]
    fields[extra["length"]], fields[extra["count"]] = sum(map(len, data)) // 2, len(data) - extra["plus"]
    return b"".join(data) + struct.pack(f"<{len(data)}I", *(len(path) // 2 for path in data))


def _text_words(kind: str, text: dict, path: str | None, number: int, count: int) -> tuple[int, ...]:
    words = [0] * count
    words[text["index"]] = 0 if path is None else len(_utf16(path)) // 2
    words[text["slot"]] = number
    if path is not None and "kinds" in text:
        found = text["kinds"].get(path.rpartition(".")[2].lower())
        if found is None:
            raise EfxFormatError(f"{kind}: a texture row names a {' or '.join(text['kinds'])} file, not {path!r}")
        words[text["resource"]] = found
    return tuple(words)


def _read_texts(cursor, item, extra, rules):
    raw = cursor.take(2 * item.fields[extra["length"]] if "length" in extra else cursor.u32())
    text, at, number = extra["text"], 0, 0
    for row in item.extras[extra["rows"]]:
        if text["field"] not in row:
            continue
        words = tuple(row.pop(text["field"]))
        size = 2 * words[text["index"]]
        row[text["name"]] = terminated(raw[at:at + size], "utf-16-le", f"{item.type}.{text['name']}") if size else None
        if words != _text_words(item.type, text, row[text["name"]], number, len(words)):
            raise EfxFormatError(f"{item.type}: texture row {number} holds the words {words}, not its path's "
                                 f"length, its number and its file's kind")
        at, number = at + size, number + 1
    if at != len(raw):
        raise EfxFormatError(f"{item.type}: {extra['rows']} paths cover {at} of {len(raw)} bytes")


def _write_texts(item, extra, fields, rules):
    name = extra["text"]["name"]
    data = b"".join(_utf16(row[name]) for row in item.extras[extra["rows"]] if row.get(name) is not None)
    if "length" not in extra:
        return struct.pack("<I", len(data)) + data
    fields[extra["length"]] = len(data) // 2
    return data


def row_words(shape: dict, value, size: int) -> tuple[int, tuple | None]:
    if value is None:
        return shape["elements"], None
    words = [0.0] * size
    first = shape["floats"][0] if "floats" in shape else 0
    words[first:first + len(value)] = value
    if shape.get("mirror") and len(value) == 1:
        words[1] = value[0]
    return shape.get("elements", len(value)), tuple(words)


def _shaped(kind: str, item, extra) -> None:
    rows, shapes = item.extras[extra["name"]], extra.get("shapes")
    for row in rows if shapes else ():
        shape = shapes["kinds"].get(str(row["type"]))
        if shape is None:
            continue
        elements, words = row.pop(shapes["elements"]), row.get(shapes["value"])
        fixed = {name: row.pop(name) for name in shape.get("fixed", ())}
        if words is not None:
            first, count = shape.get("floats", (0, elements))
            row[shapes["value"]] = words[first:first + count]
        if (elements, words) != row_words(shape, row.get(shapes["value"]), len(words or ())) or \
                fixed != shape.get("fixed", {}):
            raise EfxFormatError(f"{kind}.{extra['name']}: a row of type {row['type']} holds more than its value: "
                                 f"{elements} elements, {words}, {fixed}")
    for name, wanted in extra.get("tally", ()):
        if item.fields[name] != sum(wanted in (None, row["type"]) for row in rows):
            raise EfxFormatError(f"{kind}.{name} is {item.fields[name]}, not the number of its rows")


def _worded(kind: str, rows, extra, codec, fields) -> list[dict]:
    text, shapes, out, number = extra.get("text"), extra.get("shapes"), [], 0
    for row in rows if text else ():
        if (text["name"] in row) != (text["field"] in codec.active(row)):
            raise EfxFormatError(f"{kind}.{extra['name']}: a row has a {text['name']} exactly when its type reads one")
        if text["name"] in row:
            row = {**row, text["field"]: _text_words(kind, text, row[text["name"]], number,
                                                     len(codec.zeros[text["field"]]))}
            number += 1
        if shape := shapes["kinds"].get(str(row["type"])) if shapes else None:
            value, size = row.get(shapes["value"]), len(codec.zeros[shapes["value"]])
            if value is not None and len(value) != (shape["floats"][1] if "floats" in shape else min(
                    max(len(value), 1), size)):
                raise EfxFormatError(f"{kind}.{extra['name']}: a row of type {row['type']} holds {len(value)} values")
            elements, words = row_words(shape, value, size)
            row = {**row, **shape.get("fixed", {}), shapes["elements"]: elements,
                   **({} if words is None else {shapes["value"]: words})}
        out.append(row)
    fields.update((name, sum(wanted in (None, row["type"]) for row in rows)) for name, wanted in extra.get("tally", ()))
    return out if text else rows


def _read_item(cursor, item, extra, rules):
    item.extras[extra["name"]] = rules.items[extra["type"]].read(cursor, cursor.u32(), rules)


def _write_item(item, extra, fields, rules):
    inner = item.extras[extra["name"]]
    return struct.pack("<I", inner.item_id) + rules.items[extra["type"]].write(inner, rules)


def _read_fields(cursor, item, extra, rules):
    codec = rules.structs[extra["struct"]]
    values = codec.decode(cursor.take(codec.size), 0)
    item.fields.update((extra["prefix"] + name, value) for name, value in values.items())


def _write_fields(item, extra, fields, rules):
    codec, prefix = rules.structs[extra["struct"]], extra["prefix"]
    return lambda: codec.encode({name[len(prefix):]: value for name, value in fields.items()
                                 if name.startswith(prefix)})


def _read_effect(cursor, item, extra, rules):
    item.extras[extra["name"]] = read_effect(cursor.take(item.fields[extra["length"]]), rules.version)


def _write_effect(item, extra, fields, rules):
    data = write_effect(item.extras[extra["name"]])
    fields[extra["length"]] = len(data)
    return data


def _read_table(cursor, item, extra, rules):
    codec, size = rules.structs[extra["struct"]], cursor.u32()
    if size % codec.size:
        raise EfxFormatError(f"{item.type}.{extra['name']}: {size} bytes is not a whole number of {extra['struct']}")
    item.extras[extra["name"]] = codec.decode_table(cursor.take(size), 0, size // codec.size)
    _shaped(item.type, item, extra)


def _write_table(item, extra, fields, rules):
    codec = rules.structs[extra["struct"]]
    rows = _worded(item.type, item.extras[extra["name"]], extra, codec, fields)
    return struct.pack("<I", codec.size * len(rows)) + b"".join(map(codec.encode, rows))


def _read_rows(cursor, item, extra, rules):
    codec, count = rules.structs[extra["struct"]], extra.get("count")
    if isinstance(count, list):
        count = math.prod(item.fields[name] for name in count)
    elif count is not None:
        count = item.fields[count]
    elif extra.get("prefix") == "count":
        count = cursor.u32()
    else:
        count, rest = divmod(cursor.u32(), codec.size)
        if rest:
            raise EfxFormatError(f"{item.type}.{extra['name']}: its size is not a whole number of {codec.size}-byte "
                                 f"rows")
    item.extras[extra["name"]] = codec.decode_table(cursor.take(codec.size * count), 0, count)
    _shaped(item.type, item, extra)


def _write_rows(item, extra, fields, rules):
    codec, count = rules.structs[extra["struct"]], extra.get("count")
    rows = _worded(item.type, item.extras[extra["name"]], extra, codec, fields)
    data = b"".join(map(codec.encode, rows))
    if isinstance(count, list):
        if len(rows) != math.prod(fields[name] for name in count):
            raise EfxFormatError(f"{item.type}.{extra['name']} holds {len(rows)} rows, not {' x '.join(count)}")
        return data
    if count is None:
        return struct.pack("<I", len(rows) if extra.get("prefix") == "count" else len(data)) + data
    fields[count] = len(rows)
    return data


def _read_blob(cursor, item, extra, rules):
    blob = Cursor(cursor.take(cursor.u32()))
    for part in extra["parts"]:
        if _present(item.fields, part, rules.items[item.type].record):
            EXTRAS[part["kind"]][0](blob, item, part, rules)
    if blob.at != blob.end:
        raise EfxFormatError(f"{item.type}.{extra['name']}: its parts cover {blob.at} of {blob.end} bytes")


def _write_blob(item, extra, fields, rules):
    data = b"".join(_written(item, extra["parts"], fields, rules))
    return struct.pack("<I", len(data)) + data


def _read_row_strings(cursor, item, extra, rules):
    for row in item.extras[extra["rows"]]:
        row[extra["name"]] = terminated(cursor.take(cursor.u32()), "utf-16-le", f"{item.type}.{extra['name']}")


def _write_row_strings(item, extra, fields, rules):
    out = []
    for row in item.extras[extra["rows"]]:
        data = _utf16(row[extra["name"]])
        if len(data) >= extra["max"]:
            raise EfxFormatError(f"{item.type}.{extra['name']} {row[extra['name']]!r} takes {len(data)} bytes; "
                                 f"the engine reads names under {extra['max']}")
        out.append(struct.pack("<I", len(data)) + data)
    return b"".join(out)


_VALUES = {"u8": "B", "u32": "I"}


def _read_values(cursor, item, extra, rules):
    code = f"<{item.fields[extra['count']] if 'count' in extra else cursor.u32()}{_VALUES[extra['type']]}"
    item.extras[extra["name"]] = list(struct.unpack(code, cursor.take(struct.calcsize(code))))


def _write_values(item, extra, fields, rules):
    values = item.extras[extra["name"]]
    data = struct.pack(f"<{len(values)}{_VALUES[extra['type']]}", *values)
    if "count" not in extra:
        return struct.pack("<I", len(values)) + data
    fields[extra["count"]] = len(values)
    return data


def _read_parameters(cursor, item, extra, rules):
    codec, blob = rules.structs[extra["struct"]], Cursor(cursor.take(item.fields[extra["size"]]))
    entries = item.extras[extra["name"]] = []
    for _ in range(item.fields[extra["count"]]):
        if blob.at < blob.end:
            entries.append({**codec.decode(blob.take(codec.size), 0),
                            "solver": read_solver(blob, rules)})
    if blob.at != blob.end or len(entries) != item.fields[extra["count"]]:
        raise EfxFormatError(f"{item.type}: {extra['name']} holds {len(entries)} of {item.fields[extra['count']]} "
                             f"entries and {blob.end - blob.at} more bytes")


def _write_parameters(item, extra, fields, rules):
    codec, entries = rules.structs[extra["struct"]], item.extras[extra["name"]]
    data = b"".join(codec.encode(entry) + write_solver(entry["solver"], rules) for entry in entries)
    fields[extra["count"]], fields[extra["size"]] = len(entries), len(data)
    return data


def _read_behavior(cursor, item, extra, rules):
    header = rules.structs["PtBehaviorValue"]
    item.extras["className"] = terminated(cursor.take(item.fields["classNameLength"]), "utf-8",
                                          f"{item.type}.className")
    properties = []
    for _ in range(cursor.u32() if extra.get("inlineCount") else item.fields["propertyNum"]):
        blob = Cursor(cursor.take(cursor.u32()))
        value = header.decode(blob.take(header.size), 0)
        value.update(_behavior_value(rules, value["type"], blob.take(value.pop("valueSize"))))
        hashed = blob.u32() if extra.get("nameHash") else None
        value["name"] = terminated(blob.take(blob.end - blob.at), "utf-8", f"{item.type} property name")
        if hashed not in (None, murmur3_hash(value["name"].encode())):
            raise EfxFormatError(f"{item.type} property {value['name']!r}: hash is not the name's murmur3")
        properties.append(value)
    item.extras["properties"] = _nested(item.type, properties, rules)


def _nested(kind: str, properties: list[dict], rules) -> list[dict]:
    roots, held = [], []
    for at, value in enumerate(properties):
        while held and not held[-1][2]:
            held.pop()
        parent, siblings = held[-1][:2] if held else (-1, roots)
        count, element = rules.behavior_elements[value["type"]], value.pop("element")
        place = (value.pop("parentId", parent), value.pop("elementId", len(siblings)))
        if place != (parent, len(siblings)) or element != (element if count is None else count):
            raise EfxFormatError(f"{kind} property {value['name']!r}: its element count or its place among the "
                                 f"properties is not what its type and its parent give")
        siblings.append(value)
        if held:
            held[-1][2] -= 1
        if count is None:
            value["members"] = []
            held.append([at, value["members"], element])
    if any(left for _, _, left in held):
        raise EfxFormatError(f"{kind}: an object's members run past the property list")
    return roots


def _flat(kind: str, properties: list[dict], rules, parent: int, out: list[dict]) -> list[dict]:
    for number, value in enumerate(properties):
        _behavior_codec(rules, value["type"])
        count = rules.behavior_elements[value["type"]]
        if (count is None) != ("members" in value):
            raise EfxFormatError(f"{kind} property {value['name']!r}: only objects and arrays hold members")
        out.append({**value, "parentId": parent, "elementId": number,
                    "element": len(value["members"]) if count is None else count})
        _flat(kind, value.get("members", ()), rules, len(out) - 1, out)
    return out


def _write_behavior(item, extra, fields, rules):
    header, out = rules.structs["PtBehaviorValue"], []
    name = (item.extras["className"] + "\0").encode("utf-8")
    properties = _flat(item.type, item.extras["properties"], rules, -1, [])
    count, fields["classNameLength"] = len(properties), len(name)
    if not extra.get("inlineCount"):
        fields["propertyNum"] = count
    for value in properties:
        text, data = value["name"].encode(), _behavior_bytes(rules, value)
        blob = header.encode({**value, "valueSize": len(data)}) + data + (
            struct.pack("<I", murmur3_hash(text)) if extra.get("nameHash") else b"") + text + b"\0"
        out.append(struct.pack("<I", len(blob)) + blob)
    return name + (struct.pack("<I", count) if extra.get("inlineCount") else b"") + b"".join(out)


def _behavior_codec(rules, kind: int):
    if kind not in rules.behavior_values:
        raise EfxFormatError(f"PtBehavior property type {kind} is not a PtBehaviorPropType of {rules.version}")
    return rules.behavior_values[kind]


def _behavior_value(rules, kind: int, data: bytes) -> dict:
    codec = _behavior_codec(rules, kind)
    if not isinstance(codec, tuple):
        if len(data) != codec.size:
            raise EfxFormatError(f"{codec.name} of {len(data)} bytes, not {codec.size}")
        return codec.decode(data, 0)
    blob = Cursor(data)
    texts = {name: blob.utf16() if encoding == "utf-16" else blob.utf8() for encoding, name in codec}
    if blob.at != blob.end:
        raise EfxFormatError(f"PtBehavior property type {kind}: {blob.end - blob.at} bytes after its texts")
    return texts


def _behavior_bytes(rules, value: dict) -> bytes:
    codec = _behavior_codec(rules, value["type"])
    if not isinstance(codec, tuple):
        return codec.encode(value)
    return b"".join(value[name].encode("utf-16-le") + b"\0\0" if encoding == "utf-16" else
                    value[name].encode("utf-8") + b"\0" for encoding, name in codec)


def _enabled(fields, extra) -> list[bool]:
    return [bool(fields[name] >> bit & 1) for name, bit in extra["enable"]]


def _read_solvers(cursor, item, extra, rules):
    blob = Cursor(cursor.take(item.fields[extra["size"]]))
    solvers = item.extras["solvers"] = {}
    for slot, enabled in zip(extra["slots"], _enabled(item.fields, extra)):
        if enabled and blob.at < blob.end:
            solvers[slot] = read_solver(blob, rules)
    if blob.at != blob.end:
        raise EfxFormatError(f"{item.type}: {blob.end - blob.at} solver bytes no enabled slot reads")


def _write_solvers(item, extra, fields, rules):
    solvers = item.extras["solvers"]
    if unknown := solvers.keys() - set(extra["slots"]):
        raise EfxFormatError(f"{item.type} has no expression slot {min(unknown)}")
    fields.update((name, int(slot in solvers)) for (name, _), slot in zip(extra["enable"], extra["slots"]))
    data = b"".join(write_solver(solvers[slot], rules) for slot in extra["slots"] if slot in solvers)
    fields[extra["size"]] = len(data)
    return data


def _read_clip(cursor, item, extra, rules):
    fields, records = item.fields, rules.records
    head, key, hermite = records["clip_property"], records["clip_key"], records["hermite"]
    blob = Cursor(cursor.take(fields["propertySize"] + fields["keySize"] + fields["interpolatorSize"]))
    properties = head.decode_table(blob.take(head.size * fields["propertyNum"]), 0, fields["propertyNum"])
    for prop in properties:
        if prop["type"] >= len(rules.clip_values):
            raise EfxFormatError(f"{item.type}: clip key type {prop['type']} is not a ClipKeyType")
        value = rules.clip_values[prop["type"]]
        prop["keys"] = [{**key.decode(blob.take(key.size), 0), **value.decode(blob.take(value.size), 0)}
                        for _ in range(prop.pop("keyNum"))]
    curved = [entry for prop in properties for entry in prop["keys"] if entry["interpolatorType"] == rules.hermite]
    count = fields["interpolatorNum"]
    for entry, handles in zip(curved, hermite.decode_table(blob.take(hermite.size * count), 0, count)):
        entry.update(handles)
    named = [name for name in rules.items[item.type].clip_names if fields[name]]
    if blob.at != blob.end or head.size * len(properties) != fields["propertySize"] or hermite.size * count != fields[
            "interpolatorSize"] or sum(len(prop["keys"]) for prop in properties) != fields["keyNum"] or count < len(
            curved) or len(named) > len(properties):
        raise EfxFormatError(f"{item.type}: clip counts, sizes and flags disagree with its data")
    for name, prop in zip(named, properties):
        prop["name"] = name
    item.extras["clip"] = properties


def _write_clip(item, extra, fields, rules):
    records, order = rules.records, {name: at for at, name in enumerate(rules.items[item.type].clip_names)}
    named = [prop for prop in item.extras["clip"] if "name" in prop]
    if len({prop["name"] for prop in named} & order.keys()) != len(named):
        raise EfxFormatError(f"{item.type}: a clip property is named twice, or by a name its flags lack")
    clip = [*sorted(named, key=lambda prop: order[prop["name"]]),
            *(prop for prop in item.extras["clip"] if "name" not in prop)]
    fields.update((prop["name"], 1) for prop in named)
    head, key, hermite = records["clip_property"], records["clip_key"], records["hermite"]
    keys = [key.encode(entry) + rules.clip_values[prop["type"]].encode(entry)
            for prop in clip for entry in prop["keys"]]
    interpolators = [hermite.encode(entry) for prop in clip for entry in prop["keys"]
                     if entry["interpolatorType"] == rules.hermite]
    fields.update(propertyNum=len(clip), keyNum=len(keys), interpolatorNum=len(interpolators),
                  propertySize=head.size * len(clip), keySize=sum(map(len, keys)),
                  interpolatorSize=hermite.size * len(interpolators))
    return b"".join([*(head.encode({**prop, "keyNum": len(prop["keys"])}) for prop in clip), *keys, *interpolators])


EXTRAS = {"string": (_read_string, _write_string), "chars": (_read_chars, _write_chars),
          "clip": (_read_clip, _write_clip),
          "solvers": (_read_solvers, _write_solvers), "parameters": (_read_parameters, _write_parameters),
          "rows": (_read_rows, _write_rows), "values": (_read_values, _write_values),
          "paths": (_read_paths, _write_paths), "texts": (_read_texts, _write_texts),
          "item": (_read_item, _write_item), "fields": (_read_fields, _write_fields),
          "effect": (_read_effect, _write_effect), "table": (_read_table, _write_table),
          "behavior": (_read_behavior, _write_behavior), "rowStrings": (_read_row_strings, _write_row_strings),
          "blob": (_read_blob, _write_blob)}


_CLIP_COUNTS = ("propertyNum", "keyNum", "interpolatorNum", "propertySize", "keySize", "interpolatorSize")
EXPRESSION, CLIP = "Expression", "Clip"
_OVERRIDES = "MaterialParameter"


def base_type(kind: str, types) -> tuple[str, str] | None:
    for suffix in (EXPRESSION, CLIP):
        if kind.endswith(suffix) and kind[:-len(suffix)] in types:
            return kind[:-len(suffix)], suffix
    return None


def _parts(extras):
    return (part for extra in extras for part in extra.get("parts", (extra,)))


def updated_rows(held: list[dict], rows: list[dict]) -> list[int]:
    hashes = [row["hash"] for row in held]
    return sorted({hashes.index(row["hashID"]) for row in rows if row["hashID"] in hashes})


def update_table(rules, item: Item, base: Item | None) -> list[int]:
    held = base.extras.get(rules.items[base.type].overrides, ()) if base else ()
    return updated_rows(held, item.extras[rules.items[item.type].update[1]])


def _kinds(extras) -> set[str]:
    return {part["kind"] for part in _parts(extras)}


def _derived(extras) -> set[str]:
    names = set()
    for extra in extras:
        if extra["kind"] == "blob":
            names |= _derived(extra["parts"])
        elif extra["kind"] == "clip":
            names.update(_CLIP_COUNTS)
        elif extra["kind"] == "solvers":
            names.update((extra["size"], *(name for name, _ in extra["enable"])))
        elif extra["kind"] == "behavior":
            names.update(("classNameLength",) if extra.get("inlineCount") else ("classNameLength", "propertyNum"))
        else:
            names.update(extra[key] for key in ("length", "count", "size") if isinstance(extra.get(key), str))
            names.update(name for name, _ in extra.get("tally", ()))
    return names


class ItemCodec:
    def __init__(self, name: str, spec: dict):
        self.name = name
        self.record = Layout(name, spec)
        self.binding_indices = spec.get("bindingIndices", 0)
        named = {extra.get("name"): extra for extra in spec.get("extras", ())}
        self.extras = tuple({**extra, "text": named[extra["rows"]]["text"]} if extra["kind"] == "texts" else extra
                            for extra in spec.get("extras", ()))
        flags = next((field for field in self.record.fields if field.get("name") == "flags"), {})
        self.clip_names = tuple(name for _, size, name in flags.get("bits", ()) if size == 1
                                and name not in self.record.filler) if "clip" in _kinds(self.extras) else ()
        self.derived = frozenset(_derived(self.extras)).union(self.clip_names)
        self.update = next(((part["name"], part["drives"]) for part in _parts(self.extras) if part.get("drives")), None)
        self.overrides = next((part["name"] for part in _parts(self.extras) if part.get("struct") == _OVERRIDES
                               and part["kind"] in ("rows", "table")), None)

    def read(self, cursor: Cursor, item_id: int, rules) -> Item:
        item = Item(self.name, item_id, self.record.decode(cursor.take(self.record.size), 0))
        for extra in self.extras:
            if _present(item.fields, extra, self.record):
                EXTRAS[extra["kind"]][0](cursor, item, extra, rules)
        for name in self.derived:
            del item.fields[name]
        return item

    def write(self, item: Item, rules) -> bytes:
        fields = {**dict.fromkeys(self.derived, 0), **item.fields}
        tail = _written(item, self.extras, fields, rules)
        return self.record.encode(fields) + b"".join(tail)


def _present(fields, extra, record: Layout) -> bool:
    return all((fields[name] if name in fields else record.word(fields, name)) & mask
               for name, mask in extra.get("if", ()))


def _held(item, extra) -> bool:
    kind = extra["kind"]
    if kind in ("texts", "rowStrings"):
        return extra["rows"] in item.extras
    if kind == "fields":
        return True
    if kind == "blob":
        return any(_held(item, part) for part in extra["parts"])
    return {"solvers": "solvers", "clip": "clip", "behavior": "className"}.get(kind, extra.get("name")) in item.extras


def _written(item, extras, fields, rules) -> list[bytes]:
    parts = [(extra, EXTRAS[extra["kind"]][1](item, extra, fields, rules) if _held(item, extra) else None)
             for extra in extras]
    out = []
    for extra, part in parts:
        if _present(fields, extra, rules.items[item.type].record):
            if part is None:
                raise EfxFormatError(f"{item.type}.{extra.get('name', extra['kind'])} is missing")
            out.append(part() if callable(part) else part)
        elif callable(part) or part:
            condition = " and ".join(f"{name} & 0x{mask:X}" for name, mask in extra["if"])
            raise EfxFormatError(f"{item.type}.{extra.get('name', extra['kind'])} is set, but the engine reads it only "
                                 f"when {condition}")
    return out
