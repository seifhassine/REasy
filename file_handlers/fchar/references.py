"""See docs/internals/fchar-editor.md, References."""

from __future__ import annotations

from dataclasses import dataclass

lazy from file_handlers.bhvt.references import base_name, references
lazy from file_handlers.rsz.rsz_data_types import ArrayData

from .edits import class_of
from .format import Action, DataList, Fighter, Track
from .rules import rules


@dataclass(frozen=True, slots=True)
class Reference:
    field: str
    list_id: int | None
    values: tuple[int, ...]


def _values(field) -> list[int]:
    return [item.value for item in field.values] if isinstance(field, ArrayData) else [field.value]


def _subtree(block, root: int) -> list[int]:
    order, stack = [], [root]
    while stack:
        index = stack.pop()
        if index not in order:
            order.append(index)
            stack.extend(ref.value for ref in references(block.parsed_elements[index]) if ref.value > 0)
    return order


def references_of(game: str, block, place: int) -> list[Reference]:
    table, found = rules(game)["references"], []
    for index in _subtree(block, block.object_table[place]):
        name = block.type_registry.get_type_info(block.instance_infos[index].type_id)["name"]
        fields = {base_name(key): field for key, field in block.parsed_elements[index].items()}
        for field, rule in table.get(name, {}).items():
            values = tuple(value for value in _values(fields[field]) if value >= 0)
            if values:
                list_id = None if rule.get("action") else rule["list"] + (fields[rule["plus"]].value if "plus" in rule else 0)
                found.append(Reference(field, list_id, values))
    return found


def entry_place(data: DataList, entry_id: int) -> int | None:
    return next((place for place, held in enumerate(data.ids) if held == entry_id), None)


def users(game: str, model: Fighter, list_id: int | None, entry_id: int) -> list[tuple[Action, Track | None, int]]:
    found, table = [], rules(game)["references"]
    for style in model.styles:
        for action in style.actions:
            blocks = [(None, action.data)] + [(track, track.keys) for track in action.tracks if track.spans and
                                              class_of(track.keys, 0) in table]
            for track, block in blocks:
                for place in range(len(block.object_table)):
                    if any(reference.list_id == list_id and entry_id in reference.values
                           for reference in references_of(game, block, place)):
                        found.append((action, track, place))
    return found
