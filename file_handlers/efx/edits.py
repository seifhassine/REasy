"""See docs/internals/efx-editor.md, Document and edits."""

from __future__ import annotations

import itertools
import math
import operator
import struct

from PySide6.QtCore import QCoreApplication

from file_handlers.document_commands import ReplaceContents, SetFields
lazy from file_handlers.native_math import f32

from .codec import HEADER_COUNTS
from .document import EfxDocument, SetValues
from .errors import EfxFormatError
from .expression import parse, parse_string, variables
from .items import EXPRESSION, base_type
from .model import Container, Effect, Group, GroupLevel, Item, Parameter
from .schema import EXTERN, Part, editor_table, grammar, label, name_hash
from .structure import CONTAINERS, RECORDS, extras_of
from .validation import NOWHERE, references, solvers

_HEADER_DERIVED = ("hashID", "itemNum")
_UNBOUND = 0xFFFF
_WORDS = {"u8": 0xFF, "u32": 0xFFFFFFFF}


translate = QCoreApplication.translate


def _unique(name: str, taken) -> str:
    taken, number = set(taken), 1
    while f"{name}{number}" in taken:
        number += 1
    return f"{name}{number}"


def _containers(effect: Effect) -> list[Container]:
    return [container for kind in CONTAINERS for container in getattr(effect, kind)]


def _wanted(codec, fields: dict, extra: dict) -> bool:
    record = codec.record
    return all((fields[name] if name in fields else record.word(fields, name)) & mask
               for name, mask in extra.get("if", ()) if name not in codec.derived and
               (name in fields or not any(bit in codec.derived for _, bit in record.words[name])))


def blank_effect(rules) -> Effect:
    header = {name: value for name, value in rules.records["header"].blank().items() if name not in HEADER_COUNTS}
    return Effect(rules.version, header, [], [], [], [], [], [], [GroupLevel(0) for _ in range(rules.group_levels)])


def _struct_fields(rules, codec, extra: dict) -> dict:
    return {extra["prefix"] + key: value for key, value in rules.structs[extra["struct"]].blank().items()
            if extra["prefix"] + key not in codec.derived}


def _blank_extra(rules, codec, fields: dict, extras: dict, extra: dict) -> None:
    kind, name = extra["kind"], extra.get("name")
    if kind == "fields":
        fields.update(_struct_fields(rules, codec, extra))
    elif kind == "behavior":
        extras.update(className="", properties=[])
    elif kind == "item":
        extras[name] = blank_item(rules, extra["type"], 0)
        extras[name].binding_indices.clear()
    elif kind == "effect":
        extras[name] = blank_effect(rules)
    elif kind not in ("texts", "rowStrings") and not extra.get("drives"):
        extras[kind if kind in ("solvers", "clip") else name] = {
            "string": "", "chars": None, "solvers": {}, "paths": [""] * extra.get("plus", 0)}.get(kind, [])


def blank_item(rules, kind: str, item_id: int) -> Item:
    codec = rules.items[kind]
    item = Item(kind, item_id, {name: value for name, value in codec.record.blank().items()
                                if name not in codec.derived}, {}, [_UNBOUND] * codec.binding_indices)
    for extra in extras_of(codec):
        if "if" not in extra:
            _blank_extra(rules, codec, item.fields, item.extras, extra)
    item.fields.update((name, NOWHERE) for name, _ in references(item))
    return item


def _number(part: Part, value):
    if part.kind == "float":
        if not math.isfinite(value := f32(value)):
            raise EfxFormatError(translate("EfxEdits", "the value is beyond a 32-bit float"))
        return value
    if part.kind == "half":
        try:
            return struct.unpack("<e", struct.pack("<e", value))[0]
        except OverflowError:
            raise EfxFormatError(translate("EfxEdits", "the value is beyond a 16-bit float")) from None
    if part.kind == "double":
        return float(value)
    if part.kind in ("int", "enum") and not part.low <= value <= part.high:
        raise EfxFormatError(translate("EfxEdits", "the value must be from {0} to {1}").format(part.low, part.high))
    return int(value)


def _resized(rows: list, before: list[int], after: list[int], blank: dict) -> list:
    strides = [math.prod(before[at + 1:]) for at in range(len(before))]
    return [rows[sum(map(operator.mul, index, strides))] if all(map(operator.lt, index, before)) else dict(blank)
            for index in itertools.product(*map(range, after))]


def _reconciled(rules, item: Item, fields: dict) -> tuple[dict, dict]:
    codec, extras = rules.items[item.type], dict(item.extras)
    for extra in extras_of(codec):
        if "if" not in extra or extra["kind"] in ("texts", "rowStrings") or extra.get("drives"):
            continue
        key = {"solvers": "solvers", "clip": "clip", "behavior": "className"}.get(extra["kind"], extra.get("name"))
        wanted = _wanted(codec, fields, extra)
        if extra["kind"] == "fields":
            blank = _struct_fields(rules, codec, extra)
            if wanted:
                fields.update((name, value) for name, value in blank.items() if name not in fields)
            else:
                for name in blank:
                    fields.pop(name, None)
        elif not wanted:
            extras.pop(key, None)
            if extra["kind"] == "behavior":
                extras.pop("properties", None)
        elif key not in extras and not any(name in codec.derived for name, _ in extra["if"]):
            _blank_extra(rules, codec, fields, extras, extra)
    for extra in extras_of(codec):
        if isinstance(extra.get("count"), list) and extra["name"] in extras:
            held, after = extras[extra["name"]], [fields[name] for name in extra["count"]]
            before = [item.fields[name] for name in extra["count"]]
            if len(held) != math.prod(after):
                extras[extra["name"]] = _resized(held, before if len(held) == math.prod(before) else [0] * len(after),
                                                 after, rules.structs[extra["struct"]].blank())
    return fields, extras


def set_fields(document: EfxDocument, item: Item, values: dict, text: str, merge=None) -> None:
    layout = document.rules.items[item.type].record
    fields = {**item.fields, **values}
    if any(name == by for name in values for by, _ in layout.groups):
        active, zeros = layout.active(fields), layout.zeros
        fields = {name: value for name, value in fields.items() if name not in zeros or name in active}
        fields.update((name, None if name.endswith(EXTERN) else zeros[name]) for name in active
                      if name not in fields and name not in document.rules.items[item.type].derived)
    fields, extras = _reconciled(document.rules, item, fields)
    if fields.keys() == item.fields.keys() and extras.keys() == item.extras.keys() and all(
            value is item.extras[name] for name, value in extras.items()):
        document.push(SetValues(document, [(item, item.fields, values)], text, merge))
        return
    with document.macro(text):
        document.push(ReplaceContents(document, item, "fields", fields, text))
        document.push(ReplaceContents(document, item, "extras", extras, text))


def part_value(held, part: Part, value):
    one = held if part.index is None else held[part.index]
    made = (one | part.mask if value else one & ~part.mask) if part.kind == "flag" else _number(part, value)
    return made if part.index is None else (*held[:part.index], made, *held[part.index + 1:])


def set_part(document: EfxDocument, item: Item, part: Part, value, merge=None) -> None:
    set_fields(document, item, {part.key: part_value(item.fields[part.key], part, value)},
               translate("EfxEdits", "Set {0}").format(label(part.key)), merge)


def bind(document: EfxDocument, item: Item, parts: tuple[Part, ...], name: str | None) -> None:
    values = {parts[0].extern: None if name is None else name_hash(name)}
    for part in parts if name is not None else ():
        held = values.get(part.key, item.fields[part.key])
        values[part.key] = 0 if part.index is None else (*held[:part.index], 0, *held[part.index + 1:])
    text = translate("EfxEdits", "Unbind {0}") if name is None else translate("EfxEdits", "Bind {0}")
    document.push(SetValues(document, [(item, item.fields, values)], text.format(label(parts[0].key)),
                            structural=True))


def set_values(document: EfxDocument, target, mapping: dict, values: dict, text: str, merge=None,
               structural: bool = False) -> None:
    document.push(SetValues(document, [(target, mapping, values)], text, merge, structural))


def set_extra(document: EfxDocument, item: Item, name: str, value, text: str, merge=None,
              structural: bool = False) -> None:
    set_values(document, item, item.extras, {name: value}, text, merge, structural)


def set_words(document: EfxDocument, item: Item, extra: dict, values: list[int], text: str) -> None:
    limit = _WORDS[extra["type"]]
    if not all(0 <= value <= limit for value in values):
        raise EfxFormatError(translate("EfxEdits", "each value must be from 0 to {0}").format(limit))
    set_extra(document, item, extra["name"], values, text, structural=len(values) != len(item.extras[extra["name"]]))


def _next_id(effect: Effect) -> int:
    return max((item.item_id for container in _containers(effect) for item in container.items), default=0) + 1


def add_item(document: EfxDocument, effect: Effect, container: Container, kind: str) -> Item:
    if kind not in editor_table()["repeatable"] and any(item.type == kind for item in container.items):
        raise EfxFormatError(translate("EfxEdits", "{0} already holds {1}").format(container.name, label(kind)))
    item = blank_item(document.rules, kind, _next_id(effect))
    for nested in (extra for extra in item.extras.values() if isinstance(extra, Effect)):
        nested.header["rootDimension"] = effect.header["rootDimension"]
    document.push(ReplaceContents(document, container, "items", [*container.items, item],
                                  translate("EfxEdits", "Add {0}").format(label(kind))))
    return item


def remove_items(document: EfxDocument, container: Container, items: list[Item]) -> None:
    types, gone = document.rules.items, {item.type for item in items}
    kept = [item for item in container.items if not any(item is other for other in items)
            and not ((found := base_type(item.type, types)) and found[0] in gone)]
    document.push(ReplaceContents(document, container, "items", kept, translate("EfxEdits", "Remove {0}").format(
        ", ".join(label(item.type) for item in items))))


def companion(document: EfxDocument, effect: Effect, container: Container, base: Item, suffix: str) -> Item:
    if base.type + suffix not in document.rules.items:
        raise EfxFormatError(translate("EfxEdits", "this version has no {0}").format(label(base.type + suffix)))
    held = next((item for item in container.items if item.type == base.type + suffix), None)
    return held or add_item(document, effect, container, base.type + suffix)


def prune(document: EfxDocument, container: Container, holder: Item) -> None:
    rules = document.rules
    names = {"solvers", "clip"} | {extra["name"] for extra in extras_of(rules.items[holder.type])
                                    if extra["kind"] in ("parameters", "rows")}
    if base_type(holder.type, rules.items) and not any(holder.extras.get(name) for name in names):
        remove_items(document, container, [holder])


def _blank_solver(rules, text_solver: bool = False) -> dict:
    names = rules.records["solver_header"].names - {"varNum", "tokenNum"}
    return {name: int(text_solver and name == "solverType") for name in names}


def text_slot(slot: str) -> bool:
    return slot.rpartition(".")[2] in editor_table()["textSlots"]


def blank_formula(slot: str) -> str:
    return '""' if text_slot(slot) else "0"


def solver_from(document: EfxDocument, text: str, previous: dict | None, textual: bool = False) -> dict:
    rules = document.rules
    if previous.get("solverType") if previous else textual:
        return {**(previous or _blank_solver(rules, True)),
                "tokens": parse_string(text, rules.string_tokens, name_hash)}
    rule = grammar(rules.version)
    tokens = parse(text, rule, name_hash)
    return {**(_blank_solver(rules) if previous is None else previous), "tokens": tokens,
            "variables": variables(tokens, rule, previous["variables"] if previous else ())}


def set_formula(document: EfxDocument, effect: Effect, container: Container, base: Item, slot: str,
                text: str | None) -> None:
    with document.macro(translate("EfxEdits", "Set formula of {0}").format(label(slot.rpartition(".")[2]))):
        item = base if "solvers" in base.extras else companion(document, effect, container, base, EXPRESSION)
        solvers = dict(item.extras["solvers"])
        if text is None:
            del solvers[slot]
        else:
            solvers[slot] = solver_from(document, text, solvers.get(slot), text_slot(slot))
        set_extra(document, item, "solvers", solvers, translate("EfxEdits", "Set formula"), structural=True)
        prune(document, container, item)


def _reorder(document: EfxDocument, effect: Effect, kind: str, rows: list[Container], text: str) -> None:
    before, target = getattr(effect, kind), RECORDS[kind]
    moved = {at: next((new for new, row in enumerate(rows) if row is old), None) for at, old in enumerate(before)}
    edits = []
    for container in _containers(effect):
        for item in container.items:
            for name, what in references(item):
                if what == target and item.fields[name] in moved and (
                        new := moved[item.fields[name]]) != item.fields[name]:
                    if new is None:
                        raise EfxFormatError(translate(
                            "EfxEdits", "{0} of {1} points at {2}; point it elsewhere first").format(
                            label(item.type), container.name, before[item.fields[name]].name))
                    edits.append((item, item.fields, {name: new}))
    if rows and "root" in rows[0].header and any(row.header["root"] for row in rows[1:]):
        raise EfxFormatError(translate("EfxEdits", "the root emitter stays first"))
    if "order" in document.rules.records[target].names:
        orders = sorted(row.header["order"] for row in rows)
        edits += [(row, row.header, {"order": order}) for row, order in zip(rows, orders)
                  if row.header["order"] != order]
    with document.macro(text):
        document.push(ReplaceContents(document, effect, kind, rows, text))
        if edits:
            document.push(SetValues(document, edits, text))
        for group in effect.groups if kind == "emitters" else ():
            children = [moved[child] for child in group.children if moved.get(child) is not None]
            if children != group.children:
                document.push(ReplaceContents(document, group, "children", children, text))


def add_container(document: EfxDocument, effect: Effect, kind: str, name: str | None = None) -> Container:
    record = document.rules.records[RECORDS[kind]]
    header = {key: value for key, value in record.blank().items() if key not in _HEADER_DERIVED}
    every = _containers(effect)
    header["uniqueID"] = max((row.header["uniqueID"] for row in every), default=0) + 1
    if "order" in header:
        header["order"] = max((row.header["order"] for row in every if "order" in row.header), default=-1) + 1
    if "ungrouped" in header:
        header["ungrouped"] = 1
    stem = {"emitters": translate("EfxEdits", "Emitter"), "actions": translate("EfxEdits", "Action"),
            "fields": translate("EfxEdits", "Field")}[kind]
    container = Container(name or _unique(stem, (row.name for row in getattr(effect, kind))), header, [])
    _reorder(document, effect, kind, [*getattr(effect, kind), container],
             translate("EfxEdits", "Add {0}").format(container.name))
    return container


def remove_containers(document: EfxDocument, effect: Effect, kind: str, containers: list[Container]) -> None:
    kept = [row for row in getattr(effect, kind) if not any(row is other for other in containers)]
    _reorder(document, effect, kind, kept, translate("EfxEdits", "Remove {0}").format(
        ", ".join(row.name for row in containers)))


def move_container(document: EfxDocument, effect: Effect, kind: str, container: Container, to: int) -> None:
    rows = [row for row in getattr(effect, kind) if row is not container]
    rows.insert(to, container)
    _reorder(document, effect, kind, rows, translate("EfxEdits", "Move {0}").format(container.name))


def rename(document: EfxDocument, target, name: str) -> None:
    if not name or "\0" in name:
        raise EfxFormatError(translate("EfxEdits", "a name cannot be empty"))
    if name != target.name:
        document.push(SetFields(document, [(target, {"name": name})],
                                translate("EfxEdits", "Rename {0}").format(target.name)))


def _renamed_solver(solver: dict, old: int, new: int, kind: int) -> dict:
    if not any(token["type"] == kind and token["value"] == old for token in solver["tokens"]):
        return solver
    out = {**solver, "tokens": [{**token, "value": new} if token["type"] == kind and token["value"] == old
                                else token for token in solver["tokens"]]}
    if "variables" in solver:
        out["variables"] = [{**entry, "hashID": new} if entry["hashID"] == old else entry
                            for entry in solver["variables"]]
    return out


def _renamed(rules, item: Item, old: int, new: int) -> list[tuple]:
    edits = [(item, item.fields, {name: new}) for name, value in item.fields.items()
             if name.endswith(EXTERN) and value == old]
    for extra in extras_of(rules.items[item.type]):
        if extra["kind"] == "solvers" and "solvers" in item.extras:
            held = item.extras["solvers"]
            made = {slot: _renamed_solver(solver, old, new, rules.string_tokens["Variable"] if solver.get(
                "solverType") else rules.tokens["Variable"]) for slot, solver in held.items()}
            if any(made[slot] is not held[slot] for slot in held):
                edits.append((item, item.extras, {"solvers": made}))
        elif extra["kind"] == "parameters" and extra["name"] in item.extras:
            held = item.extras[extra["name"]]
            made = [{**entry, "solver": _renamed_solver(entry["solver"], old, new, rules.tokens["Variable"])}
                    for entry in held]
            if any(new_entry["solver"] is not entry["solver"] for new_entry, entry in zip(made, held)):
                edits.append((item, item.extras, {extra["name"]: made}))
    return edits


def rename_parameter(document: EfxDocument, effect: Effect, parameter: Parameter, name: str) -> None:
    if not name or "\0" in name:
        raise EfxFormatError(translate("EfxEdits", "a name cannot be empty"))
    if name == parameter.name:
        return
    if any(other.name == name for other in effect.extern_parameters):
        raise EfxFormatError(translate("EfxEdits", "this effect already has a parameter {0}").format(name))
    old, new = name_hash(parameter.name), name_hash(name)
    edits = [edit for container in _containers(effect) for item in container.items
             for edit in _renamed(document.rules, item, old, new)]
    with document.macro(translate("EfxEdits", "Rename {0}").format(parameter.name)):
        document.push(SetFields(document, [(parameter, {"name": name})], translate("EfxEdits", "Rename")))
        if edits:
            document.push(SetValues(document, edits, translate("EfxEdits", "Rename"), structural=True))


def parameter_values(rules, kind: int, held: dict | None = None) -> dict:
    record = rules.records["extern_parameter"]
    active = record.active({"type": kind}) - {"hash", "hashMB", "stringValueHash"}
    return {name: kind if name == "type" else (held or {}).get(name, record.zeros[name]) for name in sorted(
        active, key=list(record.zeros).index)}


def add_parameter(document: EfxDocument, effect: Effect, extern: bool = True, name: str | None = None) -> Parameter:
    rows = effect.extern_parameters if extern else effect.binding_parameters
    name = name or _unique(translate("EfxEdits", "Parameter") if extern else translate("EfxEdits", "Binding"),
                           (row.name for row in rows))
    if any(row.name == name for row in rows):
        raise EfxFormatError(translate("EfxEdits", "this effect already has a parameter {0}").format(name))
    values = parameter_values(document.rules, 0) if extern else {"type": 0}
    parameter = Parameter(name, values, None)
    document.push(ReplaceContents(document, effect, "extern_parameters" if extern else "binding_parameters",
                                  [*rows, parameter], translate("EfxEdits", "Add {0}").format(name)))
    return parameter


def set_parameter_type(document: EfxDocument, parameter: Parameter, kind: int) -> None:
    rules = document.rules
    with document.macro(translate("EfxEdits", "Set type of {0}").format(parameter.name)):
        document.push(ReplaceContents(document, parameter, "values", parameter_values(rules, kind, parameter.values),
                                      translate("EfxEdits", "Set type")))
        text = "" if kind == rules.extern_text else None
        if (parameter.text is None) != (text is None):
            document.push(SetFields(document, [(parameter, {"text": text})], translate("EfxEdits", "Set type")))


def set_parameter_value(document: EfxDocument, parameter: Parameter, name: str, value, merge=None) -> None:
    document.push(SetValues(document, [(parameter, parameter.values, {name: value})],
                            translate("EfxEdits", "Set {0} of {1}").format(label(name), parameter.name), merge))


def remove_parameters(document: EfxDocument, effect: Effect, parameters: list[Parameter]) -> None:
    text = translate("EfxEdits", "Remove {0}").format(", ".join(parameter.name for parameter in parameters))
    with document.macro(text):
        for field in ("extern_parameters", "binding_parameters"):
            rows = getattr(effect, field)
            kept = [row for row in rows if not any(row is other for other in parameters)]
            if len(kept) == len(rows):
                continue
            moved = {at: next((new for new, row in enumerate(kept) if row is old), _UNBOUND)
                     for at, old in enumerate(rows)}
            document.push(ReplaceContents(document, effect, field, kept, text))
            if field == "binding_parameters":
                for item in (item for container in _containers(effect) for item in container.items):
                    indices = [moved.get(index, index) for index in item.binding_indices]
                    if indices != item.binding_indices:
                        document.push(ReplaceContents(document, item, "binding_indices", indices, text))


def set_binding(document: EfxDocument, item: Item, slot: int, index: int) -> None:
    indices = [*item.binding_indices[:slot], index, *item.binding_indices[slot + 1:]]
    document.push(ReplaceContents(document, item, "binding_indices", indices, translate("EfxEdits", "Set binding")))


def _grouping(effect: Effect, groups: list[Group]) -> list[tuple]:
    held = {child for group in groups for child in group.children}
    return [(emitter, emitter.header, {"ungrouped": flag}) for at, emitter in enumerate(effect.emitters)
            if "ungrouped" in emitter.header and emitter.header["ungrouped"] != (
                flag := int(at not in held and not emitter.header["root"]))]


def set_groups(document: EfxDocument, effect: Effect, groups: list[Group], children: dict[int, list[int]],
               text: str) -> None:
    with document.macro(text):
        if len(groups) != len(effect.groups) or any(new is not old for new, old in zip(groups, effect.groups)):
            document.push(ReplaceContents(document, effect, "groups", groups, text))
        for group in groups:
            if (wanted := children.get(id(group))) is not None and wanted != group.children:
                document.push(ReplaceContents(document, group, "children", sorted(set(wanted)), text))
        if edits := _grouping(effect, groups):
            document.push(SetValues(document, edits, text))


def add_group(document: EfxDocument, effect: Effect) -> Group:
    group = Group(_unique(translate("EfxEdits", "Group"), (row.name for row in effect.groups)), [])
    set_groups(document, effect, [*effect.groups, group], {}, translate("EfxEdits", "Add {0}").format(group.name))
    return group


def remove_groups(document: EfxDocument, effect: Effect, groups: list[Group]) -> None:
    kept = [group for group in effect.groups if not any(group is other for other in groups)]
    set_groups(document, effect, kept, {}, translate("EfxEdits", "Remove {0}").format(
        ", ".join(group.name for group in groups)))


def set_membership(document: EfxDocument, effect: Effect, group: Group, emitter: int, member: bool) -> None:
    children = [child for child in group.children if child != emitter] + ([emitter] if member else [])
    set_groups(document, effect, effect.groups, {id(group): children},
               translate("EfxEdits", "Set members of {0}").format(group.name))


def insert_containers(document: EfxDocument, effect: Effect, kind: str, containers: list[Container],
                      text: str) -> list[Container]:
    every, rows = _containers(effect), getattr(effect, kind)
    number = max((row.header["uniqueID"] for row in every), default=0)
    order = max((row.header["order"] for row in every if "order" in row.header), default=-1)
    names, next_id = {row.name for row in rows}, _next_id(effect)
    for container in containers:
        number, order = number + 1, order + 1
        container.header.update((key, value) for key, value in (
            ("uniqueID", number), ("order", order), ("root", 0), ("ungrouped", 1)) if key in container.header)
        if container.name in names:
            container.name = _unique(container.name, names)
        names.add(container.name)
        for item in container.items:
            item.item_id, next_id = next_id, next_id + 1
    _reorder(document, effect, kind, [*rows, *containers], text)
    return containers


def insert_items(document: EfxDocument, effect: Effect, container: Container, kind: str, items: list[Item],
                 text: str) -> list[Item]:
    table, rules = editor_table(), document.rules
    allowed = table["containers"].get(RECORDS[kind])
    elsewhere = {name for names in table["containers"].values() for name in names}
    held, next_id = {item.type for item in container.items} - set(table["repeatable"]), _next_id(effect)
    for item in items:
        if item.type not in rules.items or (item.type in elsewhere if allowed is None else item.type not in allowed):
            raise EfxFormatError(translate("EfxEdits", "{0} does not belong in {1}").format(
                label(item.type), container.name))
        if item.type in held:
            raise EfxFormatError(translate("EfxEdits", "{0} already holds {1}").format(
                container.name, label(item.type)))
        item.item_id, next_id = next_id, next_id + 1
    document.push(ReplaceContents(document, container, "items", [*container.items, *items], text))
    return items


def set_level(document: EfxDocument, level: GroupLevel, kind: int) -> None:
    document.push(SetFields(document, [(level, {"type": kind, "path": level.path if kind == 2 else None,
                                                "name": level.name if kind in (2, 3) else None})],
                            translate("EfxEdits", "Set group level")))


def set_level_text(document: EfxDocument, level: GroupLevel, name: str, text: str) -> None:
    document.push(SetFields(document, [(level, {name: text or None})], translate("EfxEdits", "Set group level")))


def set_parameter_text(document: EfxDocument, parameter: Parameter, text: str) -> None:
    document.push(SetFields(document, [(parameter, {"text": text})],
                            translate("EfxEdits", "Set text of {0}").format(parameter.name)))


def users(rules, effect: Effect, hashed: int) -> list[Item]:
    def named(solver: dict) -> bool:
        kind = (rules.string_tokens if solver.get("solverType") else rules.tokens)["Variable"]
        return any(token["type"] == kind and token["value"] == hashed for token in solver["tokens"])
    return [item for container in _containers(effect) for item in container.items
            if any(name.endswith(EXTERN) and value == hashed for name, value in item.fields.items())
            or any(named(solver) for _, solver in solvers(item, rules))]
