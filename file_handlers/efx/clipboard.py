"""See docs/internals/efx-editor.md, Clipboard."""

from __future__ import annotations

import copy as copies
import json
from dataclasses import fields as members

from PySide6.QtCore import QCoreApplication, QMimeData
from PySide6.QtGui import QGuiApplication

from . import edits
from .errors import EfxFormatError
from .items import base_type
from .model import Container, Effect, Group, GroupLevel, Item, Parameter

MIME = "application/x-reasy-efx"
_TYPES = {kind.__name__: kind for kind in (Container, Effect, Group, GroupLevel, Item, Parameter)}


translate = QCoreApplication.translate


def _plain(value):
    if type(value) in _TYPES.values():
        return {"$": type(value).__name__, **{field.name: _plain(getattr(value, field.name))
                                              for field in members(value)}}
    if isinstance(value, tuple):
        return {"$": "tuple", "items": [_plain(item) for item in value]}
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return [_plain(item) for item in value] if isinstance(value, list) else value


def _revived(value):
    if isinstance(value, list):
        return [_revived(item) for item in value]
    if not isinstance(value, dict):
        return value
    kind = value.get("$")
    if kind == "tuple":
        return tuple(_revived(item) for item in value["items"])
    held = {key: _revived(item) for key, item in value.items() if key != "$"}
    return held if kind is None else _TYPES[kind](**held)


def copy(rules, structure, nodes: list) -> None:
    first = nodes[0]
    kind = "items" if isinstance(first, Item) else structure.kind_of(first)
    rows = [node for node in nodes if isinstance(node, Item) == (kind == "items") and
            (kind == "items" or structure.kind_of(node) == kind)]
    for row in [row for row in rows if isinstance(row, Item)]:
        rows += [other for other in structure.companions.get(id(row), {}).values()
                 if not any(other is held for held in rows)]
    data = QMimeData()
    data.setData(MIME, json.dumps({"version": rules.version, "kind": kind, "rows": _plain(rows)}).encode())
    QGuiApplication.clipboard().setMimeData(data)


def held(version: int) -> dict | None:
    data = QGuiApplication.clipboard().mimeData()
    if data is None or not data.hasFormat(MIME):
        return None
    payload = json.loads(bytes(data.data(MIME)).decode())
    if payload["version"] != version:
        raise EfxFormatError(translate(
            "EfxClipboard", "the copied items are of .efx version {0}, this effect is version {1}").format(
            payload["version"], version))
    return payload


def paste(document, structure, node) -> list:
    payload = held(document.rules.version)
    if payload is None:
        return []
    rows, effect = _revived(payload["rows"]), structure.effect_of(node)
    if payload["kind"] != "items":
        return edits.insert_containers(document, effect, payload["kind"], rows, translate("EfxClipboard", "Paste"))
    container = node if isinstance(node, Container) else structure.container_of(node) if isinstance(node, Item) else \
        None
    if container is None:
        raise EfxFormatError(translate("EfxClipboard", "items are pasted into an emitter, an action or a field"))
    made = edits.insert_items(document, effect, container, structure.kind_of(container), rows,
                              translate("EfxClipboard", "Paste"))
    return [item for item in made if base_type(item.type, document.rules.items) is None] or made


def duplicate(document, structure, containers: list[Container]) -> list[Container]:
    made = []
    with document.macro(translate("EfxClipboard", "Duplicate")):
        for container in containers:
            made += edits.insert_containers(document, structure.effect_of(container), structure.kind_of(container),
                                            [copies.deepcopy(container)], translate("EfxClipboard", "Duplicate"))
    return made
