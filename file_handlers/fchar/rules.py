"""See docs/internals/fchar-editor.md, Names."""

from __future__ import annotations

import json
from functools import cache

lazy from utils.app_paths import resource_path
lazy from utils.enum_manager import game_enum_definitions
lazy from utils.hash_util import murmur3_hash


@cache
def rules(game: str) -> dict:
    with open(resource_path(f"resources/data/fchar/{game.lower()}.json"), encoding="utf-8") as stream:
        return json.load(stream)


def track_hash(name: str) -> int:
    return murmur3_hash(name.encode("utf-16-le"))


@cache
def track_names(game: str) -> dict[int, str]:
    return {track_hash(name): name for name in rules(game)["track_names"]}


@cache
def action_names(game: str) -> dict[int, str]:
    names = {}
    for member in game_enum_definitions(game).get(rules(game)["action_names"], ()):
        names.setdefault(member["value"], member["name"])
    return names


def base_of(game: str, path: str) -> str:
    table, path = rules(game)["base"], path.replace("\\", "/").lower()
    return table[max((part for part in table if part in path), key=len)]


def list_class(game: str, list_id: int) -> str | None:
    return rules(game)["data_lists"].get(str(list_id))


@cache
def list_names(game: str) -> dict[int, str]:
    return {member["value"]: member["name"] for member in game_enum_definitions(game).get(rules(game)["data_list_names"], ())}
