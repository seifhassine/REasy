"""See docs/internals/fchar-editor.md, Boxes."""

from __future__ import annotations

from dataclasses import dataclass

from .edits import roots
from .format import Action, CommonData, Fighter, Track
from .references import references_of
from .rules import rules


@dataclass(frozen=True, slots=True, eq=False)
class Box:
    track: Track
    fields: dict
    field: str
    list_id: int
    entry_id: int
    rect: tuple[int, int, int, int] | None
    source: str


def rects(game: str, model: Fighter | CommonData) -> dict[int, dict[int, tuple[int, int, int, int]]]:
    table = rules(game)["boxes"]
    entries = lambda ids, block: {entry: tuple(fields[name].value for name in table["rect"])
                                  for entry, fields in zip(ids, roots(block))}
    if isinstance(model, CommonData):
        return {table["common"]: entries(model.ids, model.data)}
    return {data.id: entries(data.ids, data.data) for data in model.data if data.id in table["lists"]}


def sources(game: str, model: Fighter, read) -> list[tuple[str, dict]]:
    table, found = rules(game)["boxes"], []
    for name, owner in (("", model), (table["base"], read(table["base"]))):
        if owner is not None:
            path = dict(owner.resources).get(table["common"])
            common = read(path) if path else None
            found += [(name, rects(game, owner))] + ([(path, rects(game, common))] if common is not None else [])
    return found


def boxes(game: str, action: Action, frame: int | None, held: list[tuple[str, dict]]) -> list[Box]:
    table = rules(game)["boxes"]
    lists, (across, up) = set(table["lists"]), table["offset"]
    found = []
    for track in action.tracks:
        for place, (start, end) in enumerate(track.spans):
            if frame is None or start <= frame < end:
                for reference in references_of(game, track.keys, place):
                    if reference.list_id not in lists:
                        continue
                    fields = roots(track.keys)[place]
                    x, y = fields[across].value, fields[up].value
                    for entry in reference.values:
                        source, rect = next(((name, lists_of[reference.list_id][entry]) for name, lists_of in held
                                             if entry in lists_of.get(reference.list_id, ())), (None, None))
                        found.append(Box(track, fields, reference.field, reference.list_id, entry, None if rect is None
                                         else (x + rect[0] - rect[2], y + rect[1] - rect[3], x + rect[0] + rect[2],
                                               y + rect[1] + rect[3]), source))
    return found
