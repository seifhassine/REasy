"""See docs/internals/efx-motion.md, Haze."""

from __future__ import annotations

lazy import numpy as np

lazy from file_handlers.mmtr.mesh_render import DEPTH_VIEWS
lazy from file_handlers.mmtr.resident import DEPTH_STENCIL, RENDER_TARGET


class HazeFrames:
    def _haze_sizes(self) -> tuple:
        held, f = self.rule["haze"], np.float32
        full = np.array(self.lit.scene.size, f)
        levels = [full * f(held["half"])]
        for _ in range(held["levels"] - 1):
            levels.append(np.maximum(levels[-1] * f(held["half"]), f(held["least"])))
        return full, levels, full * f(held["resolution"])

    def _hazes(self) -> dict:
        if not self._haze:
            lit, held = self.lit, self.rule["haze"]
            full, levels, size = self._haze_sizes()
            depth, shown = DEPTH_VIEWS[held["depth"]], lit.phase_targets(self.number)[0][0]
            sizes = {"target": (held["format"], size), "half": (held["format"], levels[0]), "scene": (shown, full)} | {
                (lane, level): (held["format"], side) for level, side in enumerate(levels) for lane in "vh"}
            self._haze = {name: (form, lit.sized((self.number, "haze", name), form, tuple(map(int, side)),
                                                 RENDER_TARGET)) for name, (form, side) in sizes.items()}
            self._haze |= {name: (depth[1], lit.sized((self.number, "haze", name), depth[0], tuple(map(int, size)),
                                                      DEPTH_STENCIL)) for name in ("depth", "read")}
        return self._haze

    def _hazed(self, part: str) -> list[tuple[int, list[int]]]:
        self._sized()
        if not any(draw.haze and not draw.layer for draw in self._current().values()):
            return []
        if part not in self._hazing:
            self._hazing[part] = self._haze_start() if part == "start" else self._haze_composite()
        return [(self.rule["haze"]["last"], self._hazing[part])]

    def _haze_start(self) -> list[int]:
        held, made, scene, device = self.rule["haze"], self._hazes(), self.lit.scene, self.lit.device
        seen = DEPTH_VIEWS[scene.depth_format][1], scene.depth_before
        return [device.copy(scene.depth_before, scene.depth),
                *self._screen_steps(held, held["start"], {}, {held["depth_image"]: seen}, [made["target"]],
                                    tuple(map(int, self._haze_sizes()[2])), made["depth"][1], held["depth"]),
                device.copy(made["read"][1], made["depth"][1])]

    def _haze_composite(self) -> list[int]:
        held, made, f = self.rule["haze"], self._hazes(), np.float32
        full, levels, size = self._haze_sizes()
        one, half, shown = f(1), f(held["half"]), self.lit.phase_targets(self.number)[0]
        told = np.array([held["level"], 0, f(held["top"]) - f(held["detail"]), held["intensity"]], f)

        def step(name: str, target: tuple, side, reads: dict, sizes: tuple, values=told) -> list[int]:
            words = {held["size"]: np.concatenate(sizes).astype(f).view(np.uint32),
                     held["values"]: values.view(np.uint32)}
            return self._screen_steps(held, name, words, reads, [target], tuple(map(int, side)))
        image = held["scene_image"]
        steps = [self.lit.device.copy(made["scene"][1], shown[1]),
                 *step(held["down"][0], made["half"], levels[0], {image: made["scene"]}, (one / levels[0], one / full)),
                 *step(held["down"][1], made["h", 0], levels[0], {image: made["half"]},
                       (one / levels[0], one / levels[0]))]
        for level, side in enumerate(levels):
            wide = (half / f(level) if level else one) * f(held["ratio"])
            values = np.array([wide * half, wide, told[2], told[3]], f)
            steps += step(held["blur"][0], made["v", level], side, {image: made["h", max(level - 1, 0)]},
                          (side, one / side), values)
            steps += step(held["blur"][1], made["h", level], side, {image: made["v", level]}, (side, one / side),
                          values)
        return steps + step(held["composite"], shown, full, {image: made["h", len(levels) - 1],
                                                              held["haze_image"]: made["target"]},
                            (one / size, one / levels[-1]))


__all__ = ["HazeFrames"]
