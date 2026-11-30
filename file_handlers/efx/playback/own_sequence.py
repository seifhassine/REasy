"""See docs/internals/efx-playback.md, UV sequence companions."""

from __future__ import annotations

lazy import numpy as np

lazy from file_handlers.clip.evaluation import sample
lazy from file_handlers.clip.model import Key, Property
lazy from file_handlers.clip.rules import PropertyType

from ..errors import EfxFormatError
from ..rules import timeline_rules
from .formula import whole
from .generator import FRAME, Generator, Seeds
from .sequence import Run, Sequence

_HANDLES = ("startX", "startY", "endX", "endY")


def _track(track: dict, kind: str) -> Property:
    return Property(type=PropertyType[kind], keys=[
        Key(key["frame"], key["value"], key["interpolatorType"],
            control=tuple(key[name] for name in _HANDLES) if _HANDLES[0] in key else None) for key in track["keys"]])


class Own(Sequence):
    def __init__(self, fields: dict, rules: dict, seeds: Seeds, uvs, slots: int):
        super().__init__(fields, rules, seeds, uvs, slots)
        self.own = rules["own"]
        held = fields[self.own["item"]]
        self.salt = self.own["salt"]
        self.fixed = {name: held[value] for name, (flag, value) in self.own["members"].items() if held[flag]}
        if "speed" in self.fixed:
            self.modifier = None
        self.early = self.modifier is not None

    def chosen(self, name: str, random: Generator, pair: list[int], clamp: bool) -> int:
        return self.fixed[name] & 0xFF if name in self.fixed else self.draw(random, pair, clamp)

    def held(self, run: Run, timer: bool) -> None:
        speed = np.float32(self.fixed["speed"])
        if speed == 0:
            run.duration = run.timer = np.float32(0)
            return
        with np.errstate(all="ignore"):
            run.duration = np.float32(FRAME) / speed
        if timer:
            run.timer = np.float32(0)

    def begin(self, slot: int, serial: int, delta, ratio, run: Run) -> None:
        random = Generator.salted(self.salt, self.seeds, serial)
        run.sequence = self.chosen("sequence", random, self.ranges[0], self.rules["clamp"])
        run.pattern = self.chosen("pattern", random, self.ranges[1], False)
        if "speed" in self.fixed:
            self.held(run, True)
        else:
            run.duration, run.timer = self.lasting(self.drawn(random, self.ranges[2])), np.float32(0)
        self.flip(slot, random)
        self.kept(run)

    def advance(self, slot: int, run: Run, delta, ratio) -> None:
        if self.play:
            run.sequence = min(run.sequence, len(self.counts) - 1)
            if not run.duration > 0:
                if "speed" in self.fixed:
                    self.held(run, True)
            elif self.shifted(slot, run, delta) and "speed" in self.fixed:
                self.held(run, False)
        self.kept(run)

    def shifted(self, slot: int, run: Run, delta) -> bool:
        whole = self.moved(run, delta, True)
        if whole is None:
            return False
        count, ending = self.count(run), self.play == self.rules["ending"]
        looping = not ending and self.play != self.rules["hold"]
        if self.reverse[slot]:
            if whole <= run.pattern:
                run.pattern = (run.pattern - whole) & 0xFF
            elif looping and not count:
                raise EfxFormatError("a looping UV sequence of no patterns makes the game loop forever")
            elif looping:
                run.pattern = -whole % count & 0xFF
            else:
                run.pattern, self.ended[slot] = 0, self.ended[slot] or ending
        elif (run.pattern + whole) & 0xFF < count:
            run.pattern = (run.pattern + whole) & 0xFF
        else:
            run.pattern, self.ended[slot] = 0 if looping else (count - 1) & 0xFF, self.ended[slot] or ending
        return True

    def kept(self, run: Run) -> None:
        count = self.count(run)
        if self.own["clamped"] and count <= run.pattern:
            run.pattern = (count - 1) & 0xFF


class ClipClock:
    def clocked(self, clip: dict, members: dict, player: dict, slots: int) -> None:
        named = {track["name"]: track for track in clip["clip"] if "name" in track}
        self.tracks = {name: _track(named[member], kind) for name, (member, kind) in members.items()
                       if member in named}
        self.player, self.loop, self.last = player, clip["loop"], np.float32(clip["maxFrame"])
        self.bound, self.clocks = bool(clip["bindToLife"]), [[0, np.float32(0), np.float32(0)] for _ in range(slots)]

    def restart(self, slot: int) -> None:
        self.clocks[slot] = [self.loop, np.float32(0), np.float32(0)]

    def value(self, name: str, slot: int, current):
        track, (_, before, now) = self.tracks.get(name), self.clocks[slot]
        if track is None or not track.keys:
            return current
        first, last = np.float32(track.keys[0].frame), np.float32(track.keys[-1].frame)
        if before < first and now < first or last < before and last < now and before <= now:
            return current
        value = sample(track, float(now), self.player)
        return current if value is None else value

    def tick(self, slot: int, delta, ratio) -> None:
        clock = self.clocks[slot]
        if clock[0] == -1 and self.bound:
            clock[1], clock[2] = clock[2], np.float32(ratio) * self.last
        elif clock[0] in (0, 1):
            clock[0] = 0
            return
        else:
            clock[1], clock[2] = clock[2], np.float32(delta) * np.float32(60) + clock[2]
        if clock[2] > self.last:
            clock[0] -= clock[0] != -1
            clock[1] = clock[2] = self.last if clock[0] == 1 else np.float32(0)


class Clipped(Own, ClipClock):
    def __init__(self, fields: dict, rules: dict, seeds: Seeds, uvs, slots: int, player: dict, legacy: bool):
        super().__init__(fields, rules, seeds, uvs, slots)
        clip_rules = self.own["clip"]
        self.clocked(fields[clip_rules["item"]], clip_rules["members"], player, slots)
        self.salt, self.legacy = clip_rules["salt"], legacy

    def paced(self, slot: int, run: Run, timer: bool) -> None:
        with np.errstate(all="ignore"):
            current = np.float32(FRAME) / run.duration if run.duration > 0 else np.float32(0)
            speed = np.float32(self.value("speed", slot, current))
            if not speed >= 0 or speed == 0:
                run.duration = run.timer = np.float32(0)
                return
            run.duration = np.float32(FRAME) / speed
        if timer:
            run.timer = np.float32(0)

    def begin(self, slot: int, serial: int, delta, ratio, run: Run) -> None:
        random = Generator.salted(self.salt, self.seeds, serial)
        self.restart(slot)
        if self.legacy:
            run.sequence = self.draw(random, self.ranges[0], False)
        if "pattern" not in self.fixed:
            run.pattern = self.draw(random, self.ranges[1], False)
        else:
            run.pattern = (self.value("pattern", slot, run.pattern) if "pattern" in self.tracks else
                           self.fixed["pattern"]) & 0xFF
        if "speed" not in self.fixed:
            run.duration, run.timer = self.lasting(self.drawn(random, self.ranges[2])), np.float32(0)
        elif "speed" in self.tracks:
            self.paced(slot, run, True)
        else:
            self.held(run, True)
        self.flip(slot, random)
        self.kept(run)
        self.tick(slot, delta, ratio)

    def advance(self, slot: int, run: Run, delta, ratio) -> None:
        if self.play and "pattern" in self.fixed:
            run.pattern = self.value("pattern", slot, run.pattern) & 0xFF
        if self.play and run.duration > 0:
            if self.shifted(slot, run, delta) and "speed" in self.fixed:
                self.paced(slot, run, False)
        elif self.play and "speed" in self.fixed:
            self.paced(slot, run, True)
        self.kept(run)
        self.tick(slot, delta, ratio)


class Tracked(Clipped):
    def picked(self, name: str, slot: int, random: Generator, pair: list[int], clamp: bool) -> int:
        if name not in self.fixed:
            return self.draw(random, pair, clamp)
        return (whole(self.value(name, slot, 0)) if name in self.tracks else self.fixed[name]) & 0xFF

    def sped(self, slot: int, run: Run, base, timer: bool) -> None:
        speed = np.float32(self.value("speed", slot, base) if "speed" in self.tracks else base)
        if speed < 0 or speed == 0:
            run.duration = run.timer = np.float32(0)
            return
        with np.errstate(all="ignore"):
            run.duration = np.float32(FRAME) / speed
        if timer:
            run.timer = np.float32(0)

    def begin(self, slot: int, serial: int, delta, ratio, run: Run) -> None:
        random = Generator.salted(self.salt, self.seeds, serial)
        self.restart(slot)
        run.sequence = self.picked("sequence", slot, random, self.ranges[0], self.rules["clamp"])
        run.pattern = self.picked("pattern", slot, random, self.ranges[1], False)
        if "speed" not in self.fixed:
            run.duration, run.timer = self.lasting(self.drawn(random, self.ranges[2])), np.float32(0)
        elif "speed" in self.tracks:
            self.sped(slot, run, np.float32(0), True)
        else:
            self.held(run, True)
        self.flip(slot, random)
        self.kept(run)
        self.tick(slot, delta, ratio)

    def advance(self, slot: int, run: Run, delta, ratio) -> None:
        if "sequence" in self.fixed and "sequence" in self.tracks:
            run.sequence = whole(self.value("sequence", slot, 0)) & 0xFF
        if "pattern" in self.fixed and "pattern" in self.tracks:
            run.pattern = whole(self.value("pattern", slot, 0)) & 0xFF
        if not run.duration > 0:
            if "speed" in self.fixed:
                self.sped(slot, run, self.fixed["speed"], True)
        elif self.shifted(slot, run, delta) and "speed" in self.fixed:
            self.sped(slot, run, self.fixed["speed"], False)
        self.kept(run)
        self.tick(slot, delta, ratio)


class Still(Sequence):
    def start(self, slot: int, serial: int, delta, ratio) -> None:
        pass

    def step(self, slot: int, delta, ratio) -> None:
        pass

    def tail(self, slots: list[int], cutting: bool) -> tuple:
        names, marks = self.rules["attributes"], np.array([self.marks[slot] for slot in slots], np.int64)
        u, v = (marks >> names.index(name) & 1 for name in self.rules["flips"])
        rects = np.zeros((len(slots), 4), np.float32)
        return rects, rects, np.zeros(len(slots), np.float32), u << 26 | v << 27, np.zeros(len(slots), np.int64)


CLIPS = {"current": Clipped, "track": Tracked}


def uv_sequence(fields: dict, rules: dict, seeds: Seeds, uvs, slots: int) -> Sequence:
    own = rules["sequence"]["own"]
    if own["item"] not in fields:
        kind = Still if any(name in fields for name in rules["sequence"]["stills"]) else Sequence
        return kind(fields, rules["sequence"], seeds, uvs, slots)
    if own["clip"]["item"] not in fields:
        return Own(fields, rules["sequence"], seeds, uvs, slots)
    return CLIPS[own["clip"]["form"]](fields, rules["sequence"], seeds, uvs, slots,
                                      timeline_rules(rules["version"]), rules["options"]["LegacyMode2018"])
