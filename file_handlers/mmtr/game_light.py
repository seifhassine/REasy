"""See docs/internals/engine-buffers.md, Game lighting's light."""
from __future__ import annotations

import struct
from collections.abc import Mapping
from dataclasses import dataclass, replace

from file_handlers.build_catalog import catalog_reader
lazy from file_handlers.mmtr.view_fields import view_field_catalog_for

CATALOG_FORMAT = 1
CATALOG_DIRECTORY = "resources/data/game_light"
RESPONSE_DIRECTORY = "resources/data/display_response"
VIEWER_LIGHT = (3.0, 1.0)


class GameLightCatalogError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Sky:
    texture: str
    size: tuple[int, int, int]
    colors: tuple[tuple[float, float, float], ...]
    buffer: str
    boost: str
    words: Mapping[str, tuple[int, ...]]


@dataclass(frozen=True, slots=True)
class GameLightCatalog:
    game: str
    resource_version: int
    sun: float
    exposure: float
    sky: Sky | None


@dataclass(frozen=True, slots=True)
class DisplayResponse:
    game: str
    resource_version: int
    levels: tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]


@dataclass(frozen=True, slots=True)
class GameLight:
    sun: float
    exposure: float | None
    sky: float | None


def word_float(word: int) -> float:
    return struct.unpack("<f", struct.pack("<I", word))[0]


def float_word(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def catalog_from_dict(data: Mapping) -> GameLightCatalog:
    if data.get("format") != CATALOG_FORMAT:
        raise GameLightCatalogError(f"game light catalog format {data.get('format')!r} is not {CATALOG_FORMAT}")
    sky = data.get("sky")
    if sky is not None:
        sky = Sky(str(sky["texture"]), tuple(map(int, sky["size"])), tuple(tuple(map(float, color))
                                                                            for color in sky["colors"]),
                  str(sky["buffer"]), str(sky["boost"]),
                  {str(name): tuple(map(int, words)) for name, words in sky["words"].items()})
        width, height, depth = sky.size
        if [len(color) for color in sky.colors] != [3] * 6 or depth % 6 or sky.boost not in sky.words \
                or min(width, height, depth) <= 0:
            raise GameLightCatalogError("the sky needs six direction colours of three numbers, a depth of six blocks "
                                        "and its boost among its words")
    return GameLightCatalog(str(data["game"]), int(data["resource_version"]), float(data["sun"]),
                            float(data["exposure"]), sky)


def response_from_dict(data: Mapping) -> DisplayResponse:
    if data.get("format") != CATALOG_FORMAT:
        raise GameLightCatalogError(f"display response format {data.get('format')!r} is not {CATALOG_FORMAT}")
    levels = tuple(tuple(map(float, data["levels"][lane])) for lane in "rgb")
    if any(len(lane) != 256 or any(b < a for a, b in zip(lane, lane[1:])) for lane in levels):
        raise GameLightCatalogError("a display response holds 256 rising levels a channel")
    return DisplayResponse(str(data["game"]), int(data["resource_version"]), levels)


game_light_catalog_for = catalog_reader(CATALOG_DIRECTORY, catalog_from_dict, GameLightCatalogError, "game light")
display_response_catalog_for = catalog_reader(RESPONSE_DIRECTORY, response_from_dict, GameLightCatalogError,
                                              "display response")


def viewer_light_for(profile) -> GameLight:
    fields, catalog = view_field_catalog_for(profile), game_light_catalog_for(profile)
    given = fields is not None and "exposureAdjustment" in fields.buffers.get("Tonemap", {})
    sky = None if catalog is None else catalog.sky
    return GameLight(VIEWER_LIGHT[0], None if given else VIEWER_LIGHT[1],
                     None if sky is None else word_float(sky.words[sky.boost][0]))


def game_light_for(profile) -> GameLight:
    catalog, light = game_light_catalog_for(profile), viewer_light_for(profile)
    return light if catalog is None else replace(light, sun=catalog.sun, exposure=catalog.exposure)


__all__ = ["DisplayResponse", "GameLight", "GameLightCatalog", "GameLightCatalogError", "Sky", "VIEWER_LIGHT",
           "display_response_catalog_for", "float_word", "game_light_catalog_for", "game_light_for",
           "viewer_light_for", "word_float"]
