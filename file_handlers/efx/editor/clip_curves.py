"""See docs/internals/efx-editor.md, Animation."""

from __future__ import annotations

lazy import numpy as np

lazy from file_handlers.native_math import f32
from ui.curve_view import COMPONENT_COLORS, CURVE_COLORS, CurveSource

from .. import curves
from ..model import Item

_GAP, _SPAN = 1e-3, 60.0
CHANNELS = {"r": 0, "g": 1, "b": 2, "a": 3}


class Track:
    def __init__(self, rules, prop: dict, number: int, title: str):
        self.rules, self.prop, self.title = rules, prop, title
        name = prop.get("name", "")
        channel = CHANNELS.get(name.rpartition(".")[2]) if "." in name else None
        self.colors = (COMPONENT_COLORS[channel] if channel is not None else CURVE_COLORS[number % len(CURVE_COLORS)],)
        self.frames = np.array([key["frame"] for key in prop["keys"]], dtype=np.float64)
        self.values = np.array([[key["value"]] for key in prop["keys"]], dtype=np.float64)

    def sample_many(self, frames):
        if not self.prop["keys"]:
            return np.full((len(frames), 1), np.nan)
        return np.array([[curves.sample(self.rules, self.prop, float(frame))] for frame in np.asarray(frames)],
                        dtype=np.float64)

    def handles(self, key: int) -> list[tuple[float, float, float, float]]:
        keys = self.prop["keys"]
        if key + 1 >= len(keys) or keys[key]["interpolatorType"] != curves.interpolations(self.rules)["Hermite"]:
            return []
        left, right = keys[key], keys[key + 1]
        return [(left["frame"], left["value"], left["frame"] + left["startX"] / 3, left["value"] + left["startY"] / 3),
                (right["frame"], right["value"], right["frame"] + left["endX"] / 3,
                 right["value"] + left["endY"] / 3)]


class ClipCurves(CurveSource):
    def __init__(self, state, parent=None):
        super().__init__(parent)
        self.state, self.holder = state, None
        self.tracks: list[Track] = []

    def show(self, holder: Item | None, titles: list[str]) -> None:
        fit = holder is not self.holder
        self.holder = holder
        self.tracks = [Track(self.state.rules, prop, number, titles[number])
                       for number, prop in enumerate(holder.extras.get("clip", ()) if holder else ())]
        self.reload(fit)

    def curves(self) -> list[Track]:
        return self.tracks

    def extent(self) -> tuple[float, float]:
        return 0.0, (float(self.holder.fields["maxFrame"]) if self.holder else 0.0) or _SPAN

    def value(self, track: int, value: float):
        if curves.is_integer(self.state.rules, self.tracks[track].prop):
            return min(max(round(value), 0), 0xFFFFFFFF)
        return f32(value)

    def _set(self, track: int, keys: list[dict], text: str, merge=None) -> None:
        state = self.state
        state.attempt(curves.set_keys, state.document, self.holder, track, keys, text, merge)

    def move_keys(self, track, keys, frames, values, dx, dy, component, merge):
        held, moved, by = self.tracks[track].prop["keys"], set(keys), float(round(dx))
        for key in keys:
            if key and key - 1 not in moved:
                by = max(by, float(frames[key - 1]) - float(frames[key]) + _GAP)
            if key + 1 < len(held) and key + 1 not in moved:
                by = min(by, float(frames[key + 1]) - float(frames[key]) - _GAP)
        by = max(by, -float(frames[keys[0]]))
        made = [{**entry, "frame": f32(float(frames[key]) + by), "value": self.value(
            track, float(values[key, 0]) + dy)} if key in moved else entry for key, entry in enumerate(held)]
        self._set(track, made, self.tr("Move keys"), ("keys", merge))
        return list(keys)

    def move_handle(self, track, key, handle, x, y, merge) -> None:
        held = self.tracks[track].prop["keys"]
        left, anchor = held[key], held[key + handle]
        across, up = 3 * (x - anchor["frame"]), 3 * (y - anchor["value"])
        changed = {"startX": f32(max(across, 0.0)), "startY": f32(up)} if handle == 0 else {
            "endX": f32(min(across, 0.0)), "endY": f32(up)}
        self._set(track, [*held[:key], {**left, **changed}, *held[key + 1:]], self.tr("Shape curve"),
                  ("handle", merge))

    def add_key(self, track: int, frame: float) -> None:
        rules, prop = self.state.rules, self.tracks[track].prop
        frame = f32(max(round(frame), 0))
        if all(key["frame"] != frame for key in prop["keys"]):
            self._set(track, curves.with_key(rules, prop, frame, self.value(track, curves.sample(rules, prop, frame))),
                      self.tr("Add key"))

    def delete_keys(self, picked: dict[int, list[int]]) -> None:
        state, clip = self.state, list(self.holder.extras["clip"])
        for track, keys in picked.items():
            clip[track] = {**clip[track], "keys": [key for at, key in enumerate(clip[track]["keys"])
                                                   if at not in keys]}
        state.attempt(curves.store, state.document, self.holder, clip, self.tr("Delete keys"))

    def picked_keys(self) -> list[tuple[int, int, dict]]:
        return [(track, key, self.tracks[track].prop["keys"][key]) for track, key in sorted(self.picks)
                if track < len(self.tracks) and key < len(self.tracks[track].prop["keys"])]

    def set_picked(self, changed, text: str) -> None:
        state, clip = self.state, list(self.holder.extras["clip"])
        for track, at, key in self.picked_keys():
            keys = list(clip[track]["keys"])
            keys[at] = changed(track, at, key)
            clip[track] = {**clip[track], "keys": keys}
        state.attempt(curves.store, state.document, self.holder, clip, text)
