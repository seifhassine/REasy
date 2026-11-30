"""See docs/internals/efx-editor.md, Behaviour properties."""

from __future__ import annotations

from PySide6.QtCore import QCoreApplication

from . import edits
from .document import EfxDocument
from .errors import EfxFormatError
from .model import Item

Path = tuple[int, ...]


translate = QCoreApplication.translate


def at_path(properties: list[dict], path: Path) -> dict:
    value = properties[path[0]]
    for index in path[1:]:
        value = value["members"][index]
    return value


def _rebuilt(properties: list[dict], path: Path, change) -> list[dict]:
    at = path[0]
    if len(path) == 1:
        return change(properties, at)
    head = properties[at]
    return [*properties[:at], {**head, "members": _rebuilt(head["members"], path[1:], change)}, *properties[at + 1:]]


def set_values(document: EfxDocument, item: Item, path: Path, values: dict, text: str) -> None:
    made = _rebuilt(item.extras["properties"], path,
                    lambda rows, at: [*rows[:at], {**rows[at], **values}, *rows[at + 1:]])
    edits.set_extra(document, item, "properties", made, text)


def remove(document: EfxDocument, item: Item, path: Path) -> None:
    name = at_path(item.extras["properties"], path)["name"]
    made = _rebuilt(item.extras["properties"], path, lambda rows, at: [*rows[:at], *rows[at + 1:]])
    edits.set_extra(document, item, "properties", made, translate("EfxBehavior", "Remove {0}").format(name),
                    structural=True)


def blank(rules, kind: int, name: str) -> dict:
    codec = rules.behavior_values[kind]
    values = dict.fromkeys((key for _, key in codec), "") if isinstance(codec, tuple) else codec.blank()
    return {"type": kind, **values, "name": name, **({"members": []} if rules.behavior_elements[kind] is None else {})}


def add(document: EfxDocument, item: Item, owner: Path, kind: int, name: str) -> None:
    made, rows = blank(document.rules, kind, name), item.extras["properties"]
    if not name or "\0" in name or any(row["name"] == name for row in (
            at_path(rows, owner)["members"] if owner else rows)):
        raise EfxFormatError(translate("EfxBehavior", "a property needs a name of its own"))
    rows = _rebuilt(rows, owner, lambda held, at: [*held[:at], {**held[at], "members": [*held[at]["members"], made]},
                                                   *held[at + 1:]]) if owner else [*rows, made]
    edits.set_extra(document, item, "properties", rows, translate("EfxBehavior", "Add {0}").format(name),
                    structural=True)
