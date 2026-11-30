"""See docs/internals/efx-format.md."""

from __future__ import annotations

import struct

lazy from utils.hash_util import murmur3_hash

from .errors import EfxFormatError
from .items import base_type, update_table
from .model import Container, Effect, GroupLevel, Group, Item, Parameter
from .rules import effect_rules
from .stream import Cursor, terminated

HEADER_COUNTS = {"emitterNum", "stringTableSize", "actionNum", "fieldNum", "externParamNum", "groupNum",
                 "groupDataSize", "bindingParamNum", "propertyBindingIndexNum"}
_KINDS = (("action", "actionNum"), ("field", "fieldNum"), ("emitter", "emitterNum"))


def _hashes(name: str, text: str | None = None) -> dict:
    hashes = {"hash": murmur3_hash(name.encode("utf-16-le")), "hashMB": murmur3_hash(name.encode("utf-8"))}
    return hashes if text is None else {**hashes, "stringValueHash": murmur3_hash(text.encode("utf-16-le"))}


def _parameter(rules, codec, cursor, strings, extern: bool) -> Parameter:
    values = codec.decode(cursor.take(codec.size), 0)
    name = strings.utf8()
    if strings.utf16() != name:
        raise EfxFormatError(f"parameter {name!r}: UTF-16 name differs from the UTF-8 one")
    if extern and values["type"] not in rules.extern_types:
        raise EfxFormatError(f"parameter {name!r}: extern type {values['type']} is not one version {rules.version} has")
    text = strings.utf16() if extern and values["type"] == rules.extern_text else None
    expected = _hashes(name, text) if extern else {"hash": _hashes(name)["hash"]}
    if any(values.pop(key) != value for key, value in expected.items()):
        raise EfxFormatError(f"parameter {name!r}: a hash is not the murmur3 of its name or text")
    return Parameter(name, values, text)


def _items(rules, cursor, count) -> list[Item]:
    items = []
    for _ in range(count):
        kind = cursor.u32()
        size = cursor.u32() if rules.item_size else None
        start = cursor.at
        items.append(rules.item_codec(kind).read(cursor, cursor.u32(), rules))
        if size is not None and cursor.at - start != size:
            raise EfxFormatError(f"{items[-1].type} at 0x{start:X}: its reader takes {cursor.at - start} of {size} "
                                 f"bytes")
    for item, base in _driven(rules, items):
        if item.extras.pop(rules.items[item.type].update[0], []) != update_table(rules, item, base):
            raise EfxFormatError(f"{item.type}: its update index table is not the positions of the material "
                                 f"parameters it drives")
    return items


def _driven(rules, items: list[Item]) -> list[tuple[Item, Item | None]]:
    held = {}
    for item in items:
        held.setdefault(item.type, item)
    return [(item, held.get(base_type(item.type, rules.items)[0])) for item in items
            if (update := rules.items[item.type].update) and update[1] in item.extras]


def _level_text(cursor, what: str) -> str | None:
    data = cursor.take(cursor.u32())
    return terminated(data, "utf-16-le", what) if data else None


def read_effect(data, version: int) -> Effect:
    rules = effect_rules(version)
    records = rules.records
    cursor = Cursor(data)
    header = records["header"].decode(cursor.take(records["header"].size), 0)
    strings = Cursor(cursor.take(header["stringTableSize"]))
    externs = [_parameter(rules, records["extern_parameter"], cursor, strings, True)
               for _ in range(header["externParamNum"])]
    bindings = [_parameter(rules, records["binding_parameter"], cursor, strings, False)
                for _ in range(header.get("bindingParamNum", 0))]
    count = header.get("propertyBindingIndexNum", 0)
    indices = list(struct.unpack(f"<{count}H", cursor.take(2 * count)))
    containers = {}
    for kind, number in _KINDS:
        codec, rows = records[kind], []
        for _ in range(header[number]):
            fields = codec.decode(cursor.take(codec.size), 0)
            name = strings.utf8()
            if fields.pop("hashID") != _hashes(name)["hashMB"]:
                raise EfxFormatError(f"{kind} {name!r}: hashID is not the name's murmur3")
            rows.append(Container(name, fields, _items(rules, cursor, fields.pop("itemNum"))))
        containers[kind] = rows
    taken = 0
    for item in (item for rows in containers.values() for row in rows for item in row.items):
        size = rules.items[item.type].binding_indices
        item.binding_indices, taken = indices[taken:taken + size], taken + size
    if taken != count:
        raise EfxFormatError(f"{count} property binding indices, the items take {taken}")
    blob, groups = Cursor(cursor.take(header["groupDataSize"])), []
    for _ in range(header["groupNum"]):
        name = strings.utf8()
        fields = records["group"].decode(blob.take(records["group"].size), 0)
        if (fields["hash"], fields["hashMB"]) != tuple(_hashes(name).values()):
            raise EfxFormatError(f"group {name!r}: hash is not the name's murmur3")
        groups.append(Group(name, list(struct.unpack(f"<{fields['childNum']}I", blob.take(4 * fields["childNum"])))))
    if blob.at != blob.end or strings.at != strings.end:
        raise EfxFormatError("group data or string table has bytes no record names")
    kinds = struct.unpack(f"<{rules.group_levels}I", cursor.take(4 * rules.group_levels))
    levels = [GroupLevel(kind) for kind in kinds]
    for level in levels:
        if level.type == 2:
            level.path = _level_text(cursor, "group level path")
        if level.type in (2, 3):
            level.name = _level_text(cursor, "group level name")
    if cursor.at != len(data):
        raise EfxFormatError(f"{len(data) - cursor.at} bytes follow the effect")
    for name in HEADER_COUNTS & header.keys():
        header.pop(name)
    return Effect(version, header, externs, bindings, containers["action"], containers["field"], containers["emitter"],
                  groups, levels)


def _utf16(text: str) -> bytes:
    return text.encode("utf-16-le") + b"\0\0"


def _ordered(rules, container: Container) -> list[Item]:
    if (unknown := next((item.type for item in container.items if item.type not in rules.items), None)) is not None:
        raise EfxFormatError(f"{container.name!r}: version {rules.version} has no item type {unknown}")
    return sorted(container.items, key=lambda item: rules.item_numbers[item.type])


def write_effect(effect: Effect) -> bytes:
    rules = effect_rules(effect.version)
    records = rules.records
    names = records["header"].names
    kinds = [(kind, [(row, _ordered(rules, row)) for row in rows]) for kind, rows in (
        ("action", effect.actions), ("field", effect.fields), ("emitter", effect.emitters))]
    indices = []
    for item in (item for _, rows in kinds for _, items in rows for item in items):
        if len(item.binding_indices) != rules.items[item.type].binding_indices:
            raise EfxFormatError(f"{item.type} takes {rules.items[item.type].binding_indices} property binding "
                                 f"indices, not {len(item.binding_indices)}")
        indices += item.binding_indices
    if (effect.binding_parameters and "bindingParamNum" not in names or indices and
            "propertyBindingIndexNum" not in names or len(effect.group_levels) != rules.group_levels):
        raise EfxFormatError(f"version {effect.version} has no room for binding parameters, property binding "
                             f"indices or other than {rules.group_levels} group levels")
    strings, body = [], []
    for parameter in effect.extern_parameters:
        kind = parameter.values["type"]
        if kind not in rules.extern_types or (parameter.text is not None) != (kind == rules.extern_text):
            raise EfxFormatError(f"parameter {parameter.name!r}: extern type {kind} is not one version "
                                 f"{effect.version} has, or its text does not match the type")
        strings += [parameter.name.encode("utf-8") + b"\0", _utf16(parameter.name)]
        if parameter.text is not None:
            strings.append(_utf16(parameter.text))
        body.append(records["extern_parameter"].encode({**parameter.values, **_hashes(parameter.name, parameter.text)}))
    for parameter in effect.binding_parameters:
        strings += [parameter.name.encode("utf-8") + b"\0", _utf16(parameter.name)]
        body.append(records["binding_parameter"].encode({**parameter.values, "hash": _hashes(parameter.name)["hash"]}))
    body.append(struct.pack(f"<{len(indices)}H", *indices))
    for kind, rows in kinds:
        for container, items in rows:
            strings.append(container.name.encode("utf-8") + b"\0")
            body.append(records[kind].encode({**container.header, "hashID": _hashes(container.name)["hashMB"],
                                              "itemNum": len(items)}))
            tables = {id(item): update_table(rules, item, base) for item, base in _driven(rules, items)}
            for item in items:
                codec = rules.items[item.type]
                if id(item) in tables:
                    extras = {**item.extras, codec.update[0]: tables[id(item)]}
                    item = Item(item.type, item.item_id, item.fields, extras)
                data = struct.pack("<I", item.item_id) + codec.write(item, rules)
                body.append(struct.pack("<I", rules.item_numbers[item.type]) +
                            (struct.pack("<I", len(data)) if rules.item_size else b"") + data)
    groups = []
    for group in effect.groups:
        strings.append(group.name.encode("utf-8") + b"\0")
        groups.append(records["group"].encode({**_hashes(group.name), "childNum": len(group.children)}) +
                      struct.pack(f"<{len(group.children)}I", *group.children))
    body.append(b"".join(groups))
    body.append(struct.pack(f"<{len(effect.group_levels)}I", *(level.type for level in effect.group_levels)))
    for level in effect.group_levels:
        for text in ((level.path, level.name) if level.type == 2 else (level.name,) if level.type == 3 else ()):
            data = b"" if text is None else _utf16(text)
            body.append(struct.pack("<I", len(data)) + data)
    table = b"".join(strings)
    counts = {"emitterNum": len(effect.emitters), "stringTableSize": len(table), "actionNum": len(effect.actions),
              "fieldNum": len(effect.fields), "externParamNum": len(effect.extern_parameters),
              "groupNum": len(effect.groups), "groupDataSize": sum(map(len, groups)),
              "bindingParamNum": len(effect.binding_parameters),
              "propertyBindingIndexNum": len(indices)}
    return records["header"].encode({**effect.header, **counts}) + table + b"".join(body)
