"""See docs/internals/efx-editor.md, Materials."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

from PySide6.QtCore import QCoreApplication

lazy from file_handlers.mdf.mdf_file import MdfFile
lazy from file_handlers.native_math import f32

from . import curves, edits
from .document import EfxDocument
from .errors import EfxFormatError
from .items import CLIP, EXPRESSION
from .model import Container, Effect, Item
from .rules import effect_rules
from .schema import editor_table, label, name_hash
from .structure import extras_of

OVERRIDE, FORMULA, CURVE = "MaterialParameter", "MaterialParameterExpression", "MaterialClipParameter"


translate = QCoreApplication.translate


@dataclass(frozen=True, slots=True)
class Entry:
    name: str
    hashed: int
    position: int
    elements: int
    values: tuple[float, ...] = ()
    path: str | None = None


@dataclass(frozen=True, slots=True)
class Part:
    label: str
    index: int
    kind: str = "Float"
    ranged: int = 0


def signed(value: int) -> int:
    return value - (1 << 32) if value >= 1 << 31 else value


def name_key(name: str) -> int:
    return signed(name_hash(name))


def read_material(data: bytes, path: str) -> list[Entry]:
    file = MdfFile()
    file.read(data, path)
    if not file.materials:
        return []
    first = file.materials[0]
    return [*(Entry(row.name, signed(row.ascii_hash), at, row.component_count, tuple(row.parameter))
              for at, row in enumerate(first.parameters)),
            *(Entry(row.tex_type, signed(row.ascii_hash), -1, 1, (), row.tex_path) for row in first.textures)]


def material_sizes(data: bytes, path: str) -> dict[str, int] | None:
    file = MdfFile()
    file.read(data, path)
    if not file.materials:
        return None
    head = file.materials[0].header
    return {"parameterBytes": head.params_size, "parameters": head.param_count, "textures": head.tex_count}


def resized(version: int, item: Item, sizes: dict[str, int]) -> dict[str, int]:
    rule, unread = editor_table()["materialSizes"], editor_table()["materialSizesUnread"].get(str(version), ())
    return {name: sizes[rule[leaf]] for name, value in item.fields.items()
            if (leaf := name.rpartition(".")[2]) in rule and leaf not in unread and value != sizes[rule[leaf]]}


def set_material_path(document: EfxDocument, item: Item, name: str, path: str | None,
                      sizes: dict[str, int] | None) -> None:
    text = translate("EfxMaterials", "Set {0}").format(label(name))
    with document.macro(text):
        edits.set_extra(document, item, name, path, text)
        if sizes is not None and (changed := resized(document.rules.version, item, sizes)):
            edits.set_fields(document, item, changed, text)


def update_sizes(document: EfxDocument, item: Item, sizes: dict[str, int]) -> None:
    edits.set_fields(document, item, resized(document.rules.version, item, sizes),
                     translate("EfxMaterials", "Update the sizes from the material"))


def _values(rules, struct: str, name: str) -> dict[str, int]:
    enum = next(field["enum"] for field in rules.structs[struct].fields if field.get("name") == name)
    return {member["name"]: member["value"] for member in rules.enums[enum]}


@functools.cache
def kinds(version: int) -> dict[str, int]:
    return _values(effect_rules(version), OVERRIDE, "type")


def kind_name(rules, row: dict) -> str:
    return next((name for name, value in kinds(rules.version).items() if value == row["type"]), "")


def extra_of(rules, kind: str, struct: str) -> dict | None:
    codec = rules.items.get(kind)
    return next((extra for extra in extras_of(codec) if extra.get("struct") == struct), None) if codec else None


def rows_name(rules, item: Item) -> str | None:
    extra = extra_of(rules, item.type, OVERRIDE)
    return extra["name"] if extra and extra["name"] in item.extras else None


def material_path(item: Item) -> str:
    return next((item.extras[name] for name in editor_table()["material"] if item.extras.get(name)), "")


def companion_of(container: Container, base: Item, suffix: str) -> Item | None:
    return next((item for item in container.items if item.type == base.type + suffix), None)


def value_parts(rules, row: dict) -> list[Part]:
    labels = editor_table()["materialParts"].get(kind_name(rules, row), ())
    return [Part(text, at) for at, text in enumerate(labels[:len(row.get("value", ()))])]


def _driven_parts(rules, row: dict, parts: list[Part]) -> list[Part]:
    if kind_name(rules, row) != "Float":
        return parts
    return [part for part in parts if part.index < len(row["value"]) and (part.kind == "Float" or
                                                                         len(row["value"]) == 4)]


def curve_parts(rules, row: dict) -> list[Part]:
    table = editor_table()["materialCurves"].get(kind_name(rules, row), {})
    return _driven_parts(rules, row, [Part(text, index) for text, index in table.get("parts", ())])


def formula_parts(rules, row: dict) -> list[Part]:
    table, ranged = editor_table()["materialFormulaParts"], "isRangeResult" in rules.structs[FORMULA].names
    return _driven_parts(rules, row, [Part(text, index, of, flag) for text, of, index, flag in table.get(
        kind_name(rules, row), ()) if ranged or not flag])


def part_label(rules, row: dict | None, entry: dict) -> str:
    row = row or {"type": kinds(rules.version)["Float"], "value": (0.0,) * 4}
    types = {value: name for name, value in _values(rules, FORMULA, "type").items()} if "operator" in entry else {}
    found = next((part.label for part in (formula_parts(rules, row) if types else curve_parts(rules, row))
                  if part.index == entry["index"] and (not types or (types.get(entry["type"]) == part.kind and
                                                                     part.ranged == entry.get("isRangeResult", 0)))),
                 None)
    if found is not None:
        return found
    return f"{types[entry['type']]} {entry['index']}" if entry.get("type") in types else str(entry["index"])


def name_of(names: dict[int, Entry], hashed: int) -> str:
    return names[hashed].name if hashed in names else f"#{hashed & 0xFFFFFFFF:08X}"


def overridden(rules, base: Item, hashed: int) -> dict | None:
    name = rows_name(rules, base)
    return next((row for row in base.extras[name] if row["hash"] == hashed), None) if name else None


def driver_title(rules, base: Item, entry: dict, names: dict[int, Entry]) -> str:
    return f"{name_of(names, entry['hashID'])} {part_label(rules, overridden(rules, base, entry['hashID']), entry)}"


def curve_titles(rules, base: Item, holder: Item, names: dict[int, Entry]) -> list[str]:
    extra = extra_of(rules, holder.type, CURVE)
    rows = holder.extras.get(extra["name"], ()) if extra else ()
    return [driver_title(rules, base, entry, names) for entry in rows]


def with_value(row: dict, index: int, value: float) -> dict:
    if not math.isfinite(value := f32(value)):
        raise EfxFormatError(translate("EfxMaterials", "the value is beyond a 32-bit float"))
    return {**row, "value": (*row["value"][:index], value, *row["value"][index + 1:])}


def blank_override(rules, item: Item, entry: Entry, kind: str) -> dict:
    shapes, number = extra_of(rules, item.type, OVERRIDE)["shapes"], kinds(rules.version)[kind]
    settled = {shapes["elements"], shapes["value"], *shapes["kinds"][str(number)].get("fixed", ())}
    row = {name: value for name, value in rules.structs[OVERRIDE].blank().items() if name not in settled}
    row.update(hash=entry.hashed, type=number, **({"index": entry.position} if "index" in row else {}))
    if kind == "Texture":
        return {**row, "path": entry.path or None}
    held = tuple(f32(value) for value in entry.values[:entry.elements]) or (0.0,) * entry.elements
    return {**row, "value": held[:1] * 2 if kind == "Range" else held}


def set_row(document: EfxDocument, item: Item, name: str, at: int, row: dict, text: str, merge=None,
            structural: bool = False) -> None:
    rows = item.extras[name]
    edits.set_extra(document, item, name, [*rows[:at], row, *rows[at + 1:]], text, merge, structural)


def add_override(document: EfxDocument, item: Item, row: dict, title: str) -> None:
    name = rows_name(document.rules, item)
    if any(held["hash"] == row["hash"] for held in item.extras[name]):
        raise EfxFormatError(translate("EfxMaterials", "{0} is already overridden").format(title))
    edits.set_extra(document, item, name, [*item.extras[name], row],
                    translate("EfxMaterials", "Override {0}").format(title), structural=True)


def _driving(rules, holder: Item | None, struct: str, hashed: int) -> list[int]:
    extra = extra_of(rules, holder.type, struct) if holder else None
    return [at for at, row in enumerate(holder.extras.get(extra["name"], ())) if row["hashID"] == hashed] if extra \
        else []


def remove_override(document: EfxDocument, container: Container, base: Item, at: int, title: str) -> None:
    rules, name = document.rules, rows_name(document.rules, base)
    hashed = base.extras[name][at]["hash"]
    with document.macro(translate("EfxMaterials", "Remove the override of {0}").format(title)):
        formulas = companion_of(container, base, EXPRESSION)
        for row in reversed(_driving(rules, formulas, FORMULA, hashed)):
            remove_formula(document, container, formulas, row)
        clip = companion_of(container, base, CLIP)
        for row in reversed(_driving(rules, clip, CURVE, hashed)):
            remove_curve(document, container, clip, row)
        rows = base.extras[name]
        edits.set_extra(document, base, name, [*rows[:at], *rows[at + 1:]], translate("EfxMaterials", "Remove"),
                        structural=True)


def add_formula(document: EfxDocument, effect: Effect, container: Container, base: Item, hashed: int, part: Part,
                title: str) -> None:
    rules = document.rules
    with document.macro(translate("EfxMaterials", "Drive {0} by a formula").format(title)):
        holder = edits.companion(document, effect, container, base, EXPRESSION)
        extra = extra_of(rules, holder.type, FORMULA)
        if extra is None:
            raise EfxFormatError(translate("EfxMaterials", "{0} takes no material formulas").format(label(base.type)))
        row = {**rules.structs[FORMULA].blank(), "hashID": hashed, "index": part.index,
               "type": _values(rules, FORMULA, "type")[part.kind], "solver": edits.solver_from(document, "0", None)}
        if "isRangeResult" in row:
            row["isRangeResult"] = part.ranged
        edits.set_extra(document, holder, extra["name"], [*holder.extras[extra["name"]], row],
                        translate("EfxMaterials", "Add formula"), structural=True)


def set_formula(document: EfxDocument, holder: Item, at: int, text: str) -> None:
    name = extra_of(document.rules, holder.type, FORMULA)["name"]
    row = holder.extras[name][at]
    set_row(document, holder, name, at, {**row, "solver": edits.solver_from(document, text, row["solver"])},
            translate("EfxMaterials", "Set material formula"))


def remove_formula(document: EfxDocument, container: Container, holder: Item, at: int) -> None:
    name = extra_of(document.rules, holder.type, FORMULA)["name"]
    rows = holder.extras[name]
    with document.macro(translate("EfxMaterials", "Remove material formula")):
        edits.set_extra(document, holder, name, [*rows[:at], *rows[at + 1:]], translate("EfxMaterials", "Remove"),
                        structural=True)
        edits.prune(document, container, holder)


def add_curve(document: EfxDocument, effect: Effect, container: Container, base: Item, row: dict, part: Part,
              title: str) -> None:
    rules = document.rules
    with document.macro(translate("EfxMaterials", "Animate {0}").format(title)):
        holder = edits.companion(document, effect, container, base, CLIP)
        extra = extra_of(rules, holder.type, CURVE)
        if extra is None:
            raise EfxFormatError(translate("EfxMaterials", "{0} takes no material curves").format(label(base.type)))
        kind = {member["name"]: member["value"] for member in rules.enums["via.effect.detail.ClipKeyType"]}["Float"]
        entry = {**rules.structs[CURVE].blank(), "hashID": row["hash"], "index": part.index, "type": kind,
                 "propertyType": editor_table()["materialCurves"][kind_name(rules, row)]["propertyType"]}
        key = {"frame": 0.0, "interpolatorType": curves.interpolations(rules)["Linear"],
               "value": row["value"][part.index] if kind_name(rules, row) == "Float" else 0.0}
        curves.store(document, holder, [*holder.extras.get("clip", ()), {"type": kind, "keys": [key]}],
                     translate("EfxMaterials", "Add curve"), structural=True,
                     rows={extra["name"]: [*holder.extras.get(extra["name"], ()), entry]})


def remove_curve(document: EfxDocument, container: Container, holder: Item, at: int) -> None:
    name = extra_of(document.rules, holder.type, CURVE)["name"]
    clip, rows = holder.extras.get("clip", []), holder.extras[name]
    unnamed = [prop for prop in clip if "name" not in prop]
    kept = [prop for prop in clip if at >= len(unnamed) or prop is not unnamed[at]]
    with document.macro(translate("EfxMaterials", "Remove material curve")):
        curves.store(document, holder, kept, translate("EfxMaterials", "Remove"), structural=True,
                     rows={name: [*rows[:at], *rows[at + 1:]]})
        edits.prune(document, container, holder)
