"""See docs/internals/efx-editor.md, Stage."""

from __future__ import annotations

import bisect

lazy import numpy as np

lazy from file_handlers.engine_math import make_trs_matrix, matrix_rotation, transform_product


class OwnerPath:
    __slots__ = ("frames", "keys")

    def __init__(self, keys: dict[int, np.ndarray]):
        self.frames, self.keys = sorted(keys), []
        for frame in self.frames:
            rows = np.asarray(keys[frame], np.float64)
            scale = np.linalg.norm(rows[:3, :3], axis=1)
            self.keys.append((rows[3, :3], np.array(matrix_rotation(rows[:3, :3] / scale[:, None])), scale))

    def __call__(self, now: int) -> tuple[float, ...]:
        at = bisect.bisect_right(self.frames, now)
        low, high = max(at - 1, 0), min(at, len(self.frames) - 1)
        (position, rotation, scale), end = self.keys[low], self.keys[high]
        rate = 0.0 if low == high else (now - self.frames[low]) / (self.frames[high] - self.frames[low])
        turn = end[1] if float(np.dot(rotation, end[1])) >= 0 else -end[1]
        angle = float(np.arccos(min(float(np.dot(rotation, turn)), 1.0)))
        turn = (np.sin((1 - rate) * angle) * rotation + np.sin(rate * angle) * turn) / np.sin(angle) if (
            angle > 1e-6) else rotation + (turn - rotation) * rate
        return tuple(make_trs_matrix(tuple(position + (end[0] - position) * rate), tuple(turn),
                                     tuple(scale + (end[2] - scale) * rate)).T.ravel().tolist())


class CastJoints:
    __slots__ = ("names", "models", "owner", "partners")

    def __init__(self, names: tuple[str, ...], models: list[np.ndarray], owner: OwnerPath | None,
                 partners: dict[str, str]):
        self.names, self.models, self.owner, self.partners = names, models, owner, partners

    def __call__(self, now: int) -> dict[str, tuple[float, ...]]:
        rows = np.swapaxes(self.models[now], 1, 2).astype(np.float32)
        if self.owner is not None:
            rows = transform_product(rows, np.reshape(np.array(self.owner(now), np.float32), (4, 4)))
        return dict(zip(self.names, map(tuple, rows.reshape(-1, 16).tolist())))
