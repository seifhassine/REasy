"""See docs/internals/efx-editor.md, Workspace."""

from __future__ import annotations

import re

from PySide6.QtCore import QCoreApplication

from .. import clipboard, edits
from ..items import base_type
from ..model import Container, Group, Item, Parameter
from ..schema import editor_table, label
from ..structure import CONTAINERS, RECORDS, Section


translate = QCoreApplication.translate


def category(kind: str) -> str:
    return next(name for name, pattern in editor_table()["categories"] if re.match(pattern, kind))


def item_entries(state, container: Container) -> list[tuple]:
    rules, table = state.rules, editor_table()
    allowed = table["containers"].get(RECORDS[state.structure.kind_of(container)])
    elsewhere = {kind for kinds in table["containers"].values() for kind in kinds}
    held = {item.type for item in container.items} - set(table["repeatable"])
    return [(label(kind), category(kind), kind) for kind in rules.item_types
            if kind in rules.items and kind not in held and base_type(kind, rules.items) is None
            and (kind not in elsewhere if allowed is None else kind in allowed)]


def add_kind(node) -> str | None:
    if isinstance(node, Section):
        return node.kind if node.kind != "settings" else None
    return "item" if isinstance(node, (Container, Item)) else None


def add(state, section: Section):
    document, effect = state.document, section.effect
    if section.kind in CONTAINERS:
        made = state.attempt(edits.add_container, document, effect, section.kind)
    elif section.kind == "groups":
        made = state.attempt(edits.add_group, document, effect)
    else:
        made = state.attempt(edits.add_parameter, document, effect, section.kind == "parameters")
    if made is not None:
        state.select([made])
    return made


def add_item(state, container: Container, kind: str) -> None:
    made = state.attempt(edits.add_item, state.document, state.effect_of(container), container, kind)
    if made is not None:
        state.select([made])


def removable(nodes: list) -> list:
    return [node for node in nodes if isinstance(node, (Container, Item, Parameter, Group))]


def remove(state, nodes: list) -> None:
    document, structure = state.document, state.structure
    by_owner: dict[int, tuple[object, list]] = {}
    for node in removable(nodes):
        owner = structure.parent[id(node)]
        by_owner.setdefault(id(owner), (owner, []))[1].append(node)
    if not by_owner:
        return

    def run() -> None:
        with document.macro(translate("EfxActions", "Remove")):
            for owner, rows in by_owner.values():
                if isinstance(owner, Container):
                    edits.remove_items(document, owner, rows)
                elif owner.kind in CONTAINERS:
                    edits.remove_containers(document, owner.effect, owner.kind, rows)
                elif owner.kind == "groups":
                    edits.remove_groups(document, owner.effect, rows)
                else:
                    edits.remove_parameters(document, owner.effect, rows)
    state.attempt(run)


def can_move(state, node, by: int) -> bool:
    if not isinstance(node, Container):
        return False
    section = state.structure.parent[id(node)]
    rows = state.structure.rows(section)
    at = state.structure.position(node)
    first = 1 if rows and rows[0].header.get("root") else 0
    return not node.header.get("root") and first <= at + by < len(rows)


def move(state, node: Container, by: int) -> None:
    section = state.structure.parent[id(node)]
    state.attempt(edits.move_container, state.document, section.effect, section.kind, node,
                  state.structure.position(node) + by)


def copy(state, nodes: list) -> bool:
    rows = [node for node in nodes if isinstance(node, (Container, Item))]
    if rows:
        clipboard.copy(state.rules, state.structure, rows)
    return bool(rows)


def paste(state, node) -> None:
    def run():
        return clipboard.paste(state.document, state.structure, node)
    made = state.attempt(run)
    if made:
        state.select(made)


def duplicate(state, nodes: list) -> None:
    def run():
        return clipboard.duplicate(state.document, state.structure,
                                   [node for node in nodes if isinstance(node, Container)])
    made = state.attempt(run)
    if made:
        state.select(made)
