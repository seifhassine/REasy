"""See docs/internals/efx-motion.md, Engine."""

from __future__ import annotations

import copy
import functools

lazy import numpy as np

lazy from file_handlers.engine_math import camera_view
lazy from file_handlers.layout_codec import load_table, merged

from ..errors import EfxFormatError
from ..rules import DATA_DIRECTORY
from ..schema import name_hash

_PARTS = ("constants", "doubles", "options", "steps", "types", "engine")


@functools.cache
def motion_rules(version: int) -> dict | None:
    table = load_table(DATA_DIRECTORY, "motion", EfxFormatError)
    family = table["versions"].get(str(version))
    return None if family is None else merged(table["families"], family, _PARTS)


@functools.cache
def gpu_rules(version: int) -> dict | None:
    table = load_table(DATA_DIRECTORY, "gpu_motion", EfxFormatError)
    family = table["versions"].get(str(version))
    return None if family is None else merged(table["families"], family, ())


class Staged:
    def __init__(self, rules: dict, effect, camera: np.ndarray | None = None, device=None, resources=None,
                 mirror: bool = False, partners: dict | None = None, world: float | None = None, solid=None,
                 uvs=None, view=None, mesh=None):
        self.rules, self.version, self.device, self.resources, self.uvs = rules, effect.version, device, resources, uvs
        self.view, self.mesh = view, mesh
        self.mirror, self.partners, self.world, self.solid = mirror, {} if partners is None else partners, world, solid
        self.parameters = {name_hash(parameter.name): (parameter.values.get("value", 0.0), tuple(
            parameter.values.get(f"color.{part}", 0) for part in "rgba")) for parameter in effect.extern_parameters}
        self.camera = None if camera is None else tuple(
            tuple(float(value) for value in np.asarray(matrix, np.float32).reshape(16))
            for matrix in (camera, camera_view(camera)))
        self.prioritized = any(item.type == rules["draw"]["priority"]["owner"] for emitter in effect.emitters
                               for item in emitter.items)

    @functools.cached_property
    def flat(self) -> Staged:
        staged, flat = copy.copy(self), self.rules["flat"]
        staged.rules = self.rules | flat | {"steps": {name: self.rules["steps"][name] for name in flat["shared"]}
                                            | flat["steps"]}
        return staged
