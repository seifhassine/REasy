"""See docs/internals/efx-playback.md, Timeline."""

from __future__ import annotations

from dataclasses import dataclass, field

lazy import numpy as np

lazy from file_handlers.efcsv import EfcsvFile
lazy from file_handlers.uvs.uvs_file import UvsFile

from ..expression import name_text
from ..model import Container, Effect, Item
from ..schema import name_hash

lazy from ..motion.capture import locus, resolved, shot
lazy from ..motion.draws import frame_draws
lazy from ..motion.engine import unbuilt
lazy from ..motion.fluid import FluidRecord
lazy from ..motion.rules import Staged, gpu_rules
lazy from ..motion.words import resources_loaded
from .actions import IDLE, KILL, START, STOP, Branch, Collider, EffectRun, EmitterRun, Launcher, Tick, holds
from .emitter import Step, binds_last, gpu_kind, late, slots
from .formula import ITEMS, externs_read, lane_values, refuse, scene_bound
from .generator import MASK, Stream, member, signed
from .gpu import PARTS, field_kind, frozen, ranged, shader, unported
from .gpu_parts import gpu_ending, rewritten
from .gpu_sequence import sequenced
from .parts import ending, moving, tabled, unfollowed
from .sequence import linked

SPAWNS, LIVES, REFUSED = "spawns", "lives", "refused"
STARTS = ("start", "pause_start")
HELD, COPY = (1 << 20, 1 << 22), 16


@dataclass(slots=True, eq=False)
class Launch:
    item: Item
    action: Container | None
    plays: list[tuple[Effect, list[Track], bool]] = field(default_factory=list)
    files: list[tuple[str, str]] = field(default_factory=list)
    per: int = 1


@dataclass(slots=True, eq=False)
class Track:
    container: Container
    index: int
    limits: dict[str, list[tuple[str, str]]]
    notes: list[tuple[str, str]]
    launch: Launch | None = None
    branch: Launch | None = None
    collide: Launch | None = None
    uvs: UvsFile | None = None
    tables: dict[str, EfcsvFile] = field(default_factory=dict)
    running: list[int] = field(default_factory=list)
    waiting: list[int] = field(default_factory=list)
    asked: list[int] = field(default_factory=list)
    spawned: list[int] = field(default_factory=list)
    stages: tuple[list[int], list[int], list[int]] = field(default_factory=lambda: ([], [], []))
    ends: list[int] = field(default_factory=list)
    endless: bool = False
    holding: bool = False
    field_kind: str | None = None
    referenced: dict[str, dict] = field(default_factory=dict)
    flat: bool = False
    held: tuple[int, int] = (0, 0)
    values: dict[tuple[str, str], dict[int, list]] = field(default_factory=dict)
    unbuilt: list[str] = field(default_factory=list)
    unrun: list[str] = field(default_factory=list)
    scene: list[str] = field(default_factory=list)
    unfound: list[str] = field(default_factory=list)
    undrawn: list[str] = field(default_factory=list)
    covered: list[tuple[str, str]] = field(default_factory=list)
    setup: dict = field(default_factory=dict)

    def shows(self, part: str) -> bool:
        return not self.limits[SPAWNS] and (part == SPAWNS or not self.limits[LIVES])

    def weigh(self, own: int, cpu: bool) -> tuple[str, str] | None:
        if not self.shows(LIVES):
            self.held = COPY * self.shows(SPAWNS), 0
            return None
        alone = (max(own, COPY), 0) if cpu else (COPY, own)
        inner = [(launch.per, track.held) for launch in self.launches() if cpu
                 for _, tracks, _ in launch.plays for track in tracks]
        pool = 2 * own * self.branch.per if cpu and self.branch is not None else 0
        self.held = tuple(part + 2 * own * sum(per * row[at] for per, row in inner) + pool * (not at)
                          for at, part in enumerate(alone))
        if all(part <= most for part, most in zip(self.held, HELD)):
            return None
        self.held = COPY, 0
        return ("slots", str(own)) if any(part > most for part, most in zip(alone, HELD)) else ("started", "")

    def launches(self) -> list[Launch]:
        return [launch for launch in (self.launch, self.branch, self.collide) if launch is not None]

    @property
    def open(self) -> int:
        return self.running[-1] - self.ends.count(len(self.running) - 1) if self.running else 0

    def record(self, now: int, step: Step, live: bool, solved: dict) -> None:
        for name, held in solved.items():
            for slot, values in held.taken.items():
                self.values.setdefault((name, slot), {}).setdefault(now, []).extend(values)
            held.taken.clear()
        for row in (self.running, self.waiting, self.asked, self.spawned, *self.stages):
            row.extend([0] * (now + 1 - len(row)))
        self.running[now] += 1
        self.waiting[now] += step.held
        self.asked[now] += step.asked
        self.spawned[now] += step.spawned
        for row, count in zip(self.stages, step.stages):
            row[now] += count
        if not live:
            self.ends.append(now)

    def hold(self, now: int) -> None:
        if len(self.running) == now and (count := self.open):
            for row, value in zip((self.running, self.waiting, self.asked, self.spawned, *self.stages),
                                  (count, self.waiting[-1], 0, 0, *(stage[-1] for stage in self.stages))):
                row.append(value)


def tracked(tracks: list[Track]):
    for track in tracks:
        yield track
        for _, nested, _ in (play for launch in track.launches() for play in launch.plays):
            yield from tracked(nested)


def idle(items: dict[str, dict], rules: dict) -> bool:
    return not any(name in items for name in ("Spawn", *rules["fluids"]["kinds"], *rules["fluids"]["slotted"]))


def limits(items: dict[str, dict], rules: dict, field: str | None = None, flat: bool = False,
           moved: bool = False) -> tuple[dict[str, list[tuple[str, str]]], list[tuple[str, str]]]:
    kind = gpu_kind(items, rules)
    unread = idle(items, rules) and (kind is not None or "Layout" in items)
    found, covered = {SPAWNS: [("none", "Spawn")] if unread else [], LIVES: []}, []
    found[SPAWNS] += [("flat", name) for name in rules["draws"]["spatial"] if flat and name in items]
    order, redrawn = list(items), rules["seed"].get("redrawn")
    if redrawn in items and "FixRandomGenerator" in items and order.index(redrawn) < order.index("FixRandomGenerator"):
        found[SPAWNS].append(("unpicked", redrawn))
    found[SPAWNS] += [("later", name) for name in rules["fluids"]["unbuilt"] if name in items and not flat]
    modular = "modular" in rules and kind in rules["modular"]["types"]
    for rule in rules["limits"]:
        if "claims" in rule or not {rule["item"], rule.get("with", rule["item"])} <= items.keys() or (
                rule.get("gpu") and kind is None) or (rule.get("cpu") and kind is not None) or rule.get(
                "modular", False) != modular or rule.get("moved") and moved:
            continue
        if "shares" in rule and not binds_last(items, rules, kind, rule["item"], rule["shares"]):
            continue
        if rule.get("sequenced") and not (sequenced(items, rules["sequence"], kind) or rewritten(items, rules, kind)):
            continue
        if "bound" in rule and rule["bound"] in late(items, rules, kind):
            continue
        if "when" in rule and not ((held := items.get(rule["when"][0])) is not None and member(
                held, rule["when"][1]) == rule["when"][2]):
            continue
        if rule.get("held") and not holds(items, rules):
            continue
        if "member" in rule and "range" not in rule and not any(member(items[rule["item"]], rule["member"])):
            continue
        if "range" in rule:
            low, high = rule["range"]
            value = member(items[rule["item"]], rule["member"])
            if "into" in rule:
                value = member(items[rule["item"]], rule["into"]) // value if value else 1
            if value < low or (high is not None and value > high):
                continue
        row = (rule["why"], ".".join(filter(None, (rule["item"], rule.get("member")))))
        found[rule["part"]].append(row)
        covered += [row] * bool(rule.get("device") and kind is not None)
    found[LIVES] += [] if flat else branching(items, rules)
    if kind is not None and not modular and (path := shader(items, rules)):
        found[LIVES].append(("program", path))
    if modular:
        found[SPAWNS] += unmodelled(items, rules, kind)
    elif kind is not None:
        parts = None if ranged(items.get("Life"), rules) else (*PARTS[:2], PARTS[3]) if sequenced(
            items, rules["sequence"], kind) or rewritten(items, rules, kind) else PARTS[:2] if gpu_ending(
            items, rules["parts"], kind) else ()
        if frozen(items, rules["gpu"]["frozen"], kind, late(items, rules, kind), field):
            parts = parts and (*parts, PARTS[2])
        elif parts is None and rules["gpu"]["model"] == "time":
            parts = (*PARTS[:2], PARTS[3])
        randoms = [("random", name) for name in unported(items, rules, parts)]
        found[LIVES] += randoms
        covered += [row for row in randoms if rules["chain"][row[1]].get("device")]
    return found, covered


def unmodelled(items: dict[str, dict], rules: dict, kind: str) -> list[tuple[str, str]]:
    modular, capacity, after = rules["modular"], rules["gpu"]["capacity"], late(items, rules, kind)
    group, bits = modular["group"], member(items[kind], modular["bits"])
    aligned = (member(items[kind], capacity) + group - 1) & MASK & -group
    found = [("later", f"{kind}.{capacity}")] if aligned > group else []
    for name, bit in modular["modules"].items():
        if bits >> bit & 1 and (name not in items and name != "Spawn" or name in after):
            found.append(("later", name))
    return found


def branching(items: dict[str, dict], rules: dict) -> list[tuple[str, str]]:
    rule = rules.get("branch")
    if rule is None or not {rule["item"], rule["type"]} <= items.keys() or items[rule["type"]][rule["mode"]] not in (
            *rule["strikes"], *rules.get("bolt", {}).get("starts", ())):
        return []
    fields, blink = items[rule["item"]], rule["blink"]
    fewest, extra = (items[rule["type"]][name] for name in rule["points"])
    found = [("bolt", rule["item"])] if not fields[rule["threshold"]] <= 0 or lowest(fields, rule) < rule[
        "least"] or fewest < rule["fewest"] or extra < 0 else []
    if (held := items.get(blink["item"])) is not None:
        mode = held[blink["mode"]] if "mode" in blink else None
        bounded = all(0 <= held[name] <= blink["most"] for name in blink["rates"])
        if mode in blink.get("adds", ()) or mode in blink.get("clamps", (None,)) and not bounded:
            found.append(("later", blink["item"]))
    return found


def lowest(fields: dict, rule: dict):
    start, extent = (np.float32(fields[name]) for name in rule["range"])
    return start if not extent < 0 else (start + extent) - np.float32(rule["margin"]) * np.spacing(
        max(abs(start), abs(extent)))


def off(items: dict[str, dict], rules: dict) -> bool:
    if "masked" not in rules["draws"]:
        return False
    item, name = rules["draws"]["masked"]
    return item in items and not items[item][name]


def notes(items: dict[str, dict], rules: dict, names: dict[int, str], moved: bool) -> list[tuple[str, str]]:
    if off(items, rules):
        return [("off", rules["draws"]["masked"][0])]
    found = [(why, key) for key, why in rules["notes"].items() if not (moved and why == "moving")
             and (parts := key.partition("."))[0] in items and (not parts[2] or items[parts[0]][parts[2]])]
    if idle(items, rules) and gpu_kind(items, rules) is None and "Layout" not in items:
        found.append(("none", "Spawn"))
    if not any(name in items for name in rules["draws"]["typed"]):
        found.append(("untyped", ""))
    kinds = ("scene",) if moved else ("scene", "emitter_speed")
    found += [("scene", name) for name in ITEMS if name in items and scene_bound(items[name], rules["formula"], None,
                                                                                   kinds)]
    channels = {name: {slot for pair in entry["slots"].values() for slot in pair}
                for name, entry in rules["formula"].get("channels", {}).items()
                if name in items and gpu_kind(items, rules) is not None}
    found += [("scene", name) for name, slots in channels.items()
              if scene_bound(items[name], rules["formula"], slots, kinds)]
    solved = {name: None for name in (*ITEMS, rules["seed"].get("redrawn")) if name in items} | channels
    read = {hashed for name, slots in solved.items() for hashed in externs_read(items[name], rules["formula"], slots)}
    read |= {value for kind in ("Spawn", "Life") if kind in items for key, value in items[kind].items()
             if key.endswith(".extern") and value is not None}
    if read:
        found.append(("extern", ", ".join(sorted(name_text(hashed, names) for hashed in read))))
    return found


def walk(play: EffectRun):
    for run in play.runs:
        yield run
        for launcher in (held for held in (run.launcher, run.brancher, run.collider) if held is not None):
            for nested in (play for instance in launcher.pool for play in instance.plays):
                yield from walk(nested)


def fluids(play: EffectRun, camera: tuple) -> None:
    motions = [(run, run.emitter.motion) for run in play.runs if run.emitter.motion is not None]
    rows = b"".join(motion.engine.fluid_rows(motion.source, run.track.index) for run, motion in motions
                    if motion.source is not None)
    for run, motion in motions:
        if isinstance(motion.fluid, FluidRecord):
            motion.fluid.record(motion.engine, rows, camera, run.emitter.stepped)
    for run in play.runs:
        for launcher in (held for held in (run.launcher, run.brancher, run.collider) if held is not None):
            for nested in (play for instance in launcher.pool for play in instance.plays):
                fluids(nested, camera)


class Timeline:
    def __init__(self, effect: Effect, rules: dict, sample: int = 0, limit: int = 600,
                 actions: dict[int, str] | None = None, *, uvs=None, found=None, files=None, tables=None,
                 stop=None, motion: dict | None = None, camera: np.ndarray | None = None, device=None, owner=None,
                 joints=None, resources=None, mirror: bool = False, world: float | None = None, solid=None,
                 packs=None, view=None, mesh=None):
        self.rules, self.source, self.owner = rules, Stream((sample + 1) * 0x9E3779B1, rules["seed"]["bits"]), owner
        self.motion = None if motion is None else Staged(motion, effect, camera, device, resources, mirror,
                                                         None if joints is None else joints.partners, world, solid,
                                                         uvs, view, mesh)
        self.joints = joints
        self.uvs, self.found, self.files, self.tables, self.packs = uvs, found, files, tables, packs
        self.player = self.source.next() & 0xFFF
        self.names = {name_hash(parameter.name): parameter.name for parameter in effect.extern_parameters}
        self.tracks = self.describe(effect)
        self.externs = {name_hash(parameter.name): parameter.values["value"] for parameter in effect.extern_parameters
                        if "value" in parameter.values}
        self.values = self.externs | {name_hash(parameter.name): parameter.values["boolValue"]
                                      for parameter in effect.extern_parameters if "boolValue" in parameter.values}
        held = {name_hash(parameter.name): parameter.values for parameter in effect.extern_parameters}
        self.lanes = lane_values(held, rules["formula"]) if "lanes" in rules["formula"] else {}
        play = self.effect_run = self.play(self.tracks)
        self.direct(actions)
        waking = (*STARTS, "step") if rules["player"]["step_starts"] else STARTS
        last = max((frame for frame, name in self.actions.items() if name in waking and frame < limit), default=0)
        self.shots, self.loci, self.draws, self.gpu_draws, self.mesh_draws, refused, emitters = (
            [], {}, [], [], [], {}, {})
        for now in range(limit):
            if stop is not None and stop():
                break
            self.advance(now)
            if self.motion is not None:
                self.shots.append(shot(walk(play)))
                if packs is not None:
                    if self.motion.camera is not None:
                        fluids(play, self.motion.camera)
                    drawn, gpus, meshes = frame_draws(walk(play), packs, refused, emitters, now)
                    self.draws.append(drawn)
                    self.gpu_draws.append(gpus)
                    self.mesh_draws.append(meshes)
                self.loci |= {id(run.track): locus(run.emitter.motion) for run in walk(play)
                              if run.emitter.drawn and id(run.track) not in self.loci}
            if play.state == IDLE and play.request != START and now >= last:
                break
        self.shots = resolved(self.shots)
        for run in play.runs if self.motion is not None else ():
            why = "gpu" if run.emitter.gpu is not None else "lives"
            run.track.unbuilt = run.emitter.unbuilt or [why] * (run.emitter.motion is None)
            run.track.unrun = [] if run.emitter.motion is None else run.emitter.motion.unrun
            run.track.scene = [] if run.emitter.motion is None else run.emitter.motion.scene
            run.track.unfound = run.emitter.unfound
            run.track.undrawn = refused.get(id(run.emitter.motion), [])
        self.viewed = any(run.emitter.motion is not None and run.emitter.motion.viewed for run in walk(play))
        self.cut, self.finishing = play.state != IDLE or play.request == START, self.ending
        for run in walk(play):
            run.track.endless |= run.emitter.spawn is not None and run.emitter.spawn.endless
            run.track.holding |= any(
                particle.alive and particle.hold == self.rules["life"]["forever"] and not particle.held
                for particle in run.emitter.particles) or (
                run.emitter.gpu is not None and run.track.shows(LIVES) and run.emitter.gpu.holding)
            parts = run.emitter.gpu and run.emitter.gpu.parts
            for rule in (rule for rule in rules["limits"] if "claims" in rule and parts):
                held, row = run.track.limits[rule["part"]], (rule["why"], f"{rule['item']}.{rule['member']}")
                if parts.most >= rule["claims"] and row not in held:
                    held.append(row)

    def direct(self, actions: dict[int, str] | None) -> None:
        self.actions, self.length, self.paused = actions or {}, 0, []
        self.asked, self.pausing, self.ending, self.enabled = "start", False, False, False

    def advance(self, now: int) -> bool:
        play, asked = self.effect_run, self.actions.get(now, self.asked)
        still, told = asked in STARTS and self.rules["player"]["still_start"], asked == "finish"
        if asked in STARTS:
            play.request, self.pausing, self.ending, self.enabled = START, asked == "pause_start", False, True
        elif asked in ("finish", "kill"):
            play.request, self.pausing, self.ending = KILL if told else STOP, False, told
        elif asked == "step" and self.enabled and (self.ending or play.state == IDLE and not self.pausing
                                                   and self.rules["player"]["step_starts"]):
            play.request, self.pausing, self.ending = START, False, False
        elif asked is not None:
            self.pausing = asked == "pause"
        self.asked, self.length = "pause" if asked == "step" else None, now + 1
        if self.pausing:
            self.paused.append(now)
            for track in tracked(self.tracks):
                track.hold(now)
            return True
        tick = Tick(now, int(not still), self.ending, told, joints=None if self.joints is None else self.joints(now))
        if self.owner is not None:
            play.owner = self.owner(now)
        live = play.update(tick, True)
        for run in tick.queue:
            run.resume(tick)
        self.ending &= live
        return live

    @property
    def end(self) -> int:
        return max((len(track.running) for track in self.tracks), default=0)

    def describe(self, effect: Effect, unseen: Container | None = None, chain: tuple[str, ...] = (),
                 launched: str | None = None, starter: str | None = None) -> list[Track]:
        tracks = []
        for index, container in enumerate(effect.emitters):
            if container.header.get("root"):
                continue
            items = {item.type: item for item in container.items}
            fields = {kind: item.fields | item.extras for kind, item in items.items()}
            refuse(fields, self.rules["formula"])
            kind = gpu_kind(fields, self.rules)
            loaded = None if kind is None else field_kind(fields, effect.fields, self.rules["gpu"]["frozen"],
                                                           late(fields, self.rules, kind))
            rule = None if self.motion is None or (packing := gpu_rules(effect.version)) is None else packing["field"]
            at = fields[rule["item"]][rule["index"]] if rule is not None and rule["item"] in fields else -1
            referenced = {item.type: item.fields | item.extras for item in effect.fields[at].items[::-1]} if (
                0 <= at < len(effect.fields)) else {}
            flat = not effect.header["rootDimension"] & 1
            moved = self.motion is not None and launched not in self.motion.rules["unplaced"] and not flat and (
                kind is None) and not unbuilt(
                fields, self.motion, self.rules, tabled(fields, self.rules["parts"], self.tables)[0])
            held, covered = limits(fields, self.rules, loaded, flat, moved)
            track = Track(container, index, held, notes(fields, self.rules, self.names, moved), field_kind=loaded,
                          referenced=referenced, flat=flat, covered=covered, setup={
                              **container.header, "dimension": effect.header["rootDimension"],
                              "launcher": starter, "actions": len(effect.actions),
                              "rooted": {item.type: item.fields for row in effect.emitters if row.header.get("root")
                                         for item in row.items},
                              "loaded": {} if self.motion is None else resources_loaded(
                                  fields, self.found, self.motion.rules["words"]),
                              "bound": set() if self.motion is None else {item.type for item in container.items if any(
                                  index != self.motion.rules["bound"]["unbound"] for index in item.binding_indices)}})
            if unseen is not None:
                track.limits[SPAWNS].append(("parent", unseen.name))
            played = not rewritten(fields, self.rules, kind)
            if track.shows(LIVES) and (path := linked(fields, self.rules["sequence"], played)):
                track.uvs = self.uvs(path) if self.uvs is not None else None
                if track.uvs is None:
                    whole = "modular" in self.rules and kind in self.rules["modular"]["types"]
                    track.limits[SPAWNS if whole else LIVES].append(self.lacked(path, "missing", "unread"))
            if self.motion is not None and track.uvs is None and (
                    self.uvs is not None and (path := linked(fields, self.rules["sequence"], False))):
                track.uvs = self.uvs(path)
            if track.shows(LIVES) and not flat and ending(fields, self.rules["parts"]) and (
                    held := unfollowed(fields, self.rules["parts"], self.found)):
                track.limits[LIVES].append(held)
            if track.shows(LIVES) and not flat:
                track.tables, path = tabled(fields, self.rules["parts"], self.tables)
                if path and moving(fields, self.rules["parts"]):
                    track.limits[LIVES].append(self.lacked(path, "table", "untabled"))
            self.started(track, effect, items, None if track.shows(LIVES) else container, chain)
            if (why := track.weigh(slots(fields, self.rules), kind is None)) is not None:
                track.limits[LIVES].append(why)
                self.started(track, effect, items, container, chain)
            elif track.shows(LIVES) and any(not nested.shows(LIVES) for launch in track.launches()
                                            for _, tracks, _ in launch.plays for nested in tracked(tracks)):
                track.notes.append(("outlived", ""))
            tracks.append(track)
        self.listen(tracks)
        return tracks

    def started(self, track: Track, effect: Effect, items: dict[str, Item], unseen: Container | None,
                chain: tuple[str, ...]) -> None:
        if "PtLife" in items:
            track.launch = self.launch(effect, items["PtLife"], unseen, chain)
        rule = self.rules.get("branch")
        if rule is not None and rule["item"] in items and (
                per := signed(sum(items[rule["item"]].fields[name] for name in rule["count"]))) >= 1:
            track.branch = self.launch(effect, items[rule["item"]], unseen, chain, per)
        rule = self.rules.get("collider")
        if rule is not None and rule["item"] in items:
            track.collide = self.launch(effect, items[rule["item"]], unseen, chain)

    def listen(self, tracks: list[Track]) -> None:
        if "listener" not in self.rules:
            return
        name, found = self.rules["listener"], {track.index: track for track in tracks}
        if "reaction" in name:
            return self.react(tracks, name, found)
        for track in tracks:
            fields = {item.type: item.fields for item in track.container.items}
            if name["item"] not in fields or not track.shows(SPAWNS):
                continue
            target = found.get(fields[name["item"]][name["target"]])
            items = {item.type: item.fields for item in target.container.items} if target is not None else {}
            kind = gpu_kind(fields, self.rules)
            if kind is not None and name["item"] in late(fields, self.rules, kind):
                if target is None:
                    track.limits[SPAWNS].append(("later", name["item"]))
            elif (kind is None or gpu_kind(items, self.rules) is None
                    or not slots(items, self.rules) or name["item"] in items):
                track.limits[SPAWNS].append(("later", name["item"]))
            elif not target.shows(LIVES):
                track.limits[SPAWNS].append(("parent", target.container.name))

    def react(self, tracks: list[Track], name: dict, found: dict[int, Track]) -> None:
        pending = True
        while pending:
            pending = False
            for track in tracks:
                fields = {item.type: item.fields for item in track.container.items}
                if not track.shows(SPAWNS) or (target := self.heard(fields, found)) is None:
                    continue
                held, collide = fields[name["item"]], ("collide", name["item"])
                if "Spawn" not in {item.type for item in target.container.items}:
                    track.limits[SPAWNS].append(("later", name["item"]))
                    pending = True
                elif not target.shows(SPAWNS):
                    track.limits[SPAWNS].append(("parent", target.container.name))
                    pending = True
                elif (member(held, name["reaction"]), member(held, name["action"])) == (
                        name["reacts"], name["collides"]) and collide not in track.limits[LIVES]:
                    track.limits[LIVES].append(collide)

    def heard(self, fields: dict, found: dict[int, Track]) -> Track | None:
        name, kind = self.rules["listener"], gpu_kind(fields, self.rules)
        if name["item"] not in fields or kind not in name["targets"] or name["item"] in late(fields, self.rules, kind):
            return None
        target = found.get(member(fields[name["item"]], name["target"]))
        items = {item.type: item.fields for item in target.container.items} if target is not None else {}
        return target if gpu_kind(items, self.rules) in name["targets"] else None

    def lacked(self, path: str, missing: str, unread: str) -> tuple[str, str]:
        return unread if self.found is not None and self.found(path) else missing, path

    def launch(self, effect: Effect, item: Item, unseen: Container | None, chain: tuple[str, ...],
               per: int = 1) -> Launch:
        names, index = self.rules["launch"], item.fields[self.rules["launch"]["action"]]
        launch = Launch(item, effect.actions[index] if 0 <= index < len(effect.actions) else None, per=per)
        for held in launch.action.items if launch.action is not None else ():
            if (nested := held.extras.get(names["nested"])) is not None:
                launch.plays.append((nested, self.describe(nested, unseen, chain, item.type, held.type), False))
            if path := held.extras.get(names["file"]):
                key = path.lstrip("@").casefold()
                read = self.files(path) if self.files is not None and key not in chain else None
                if read is not None and read.version == effect.version:
                    launch.plays.append((read, self.describe(read, unseen, (*chain, key), item.type, held.type),
                                         True))
                else:
                    launch.files.append(("again", path) if key in chain else self.lacked(path, "file", "unplayed"))
        return launch

    def play(self, tracks: list[Track], file: bool = False, launched: str | None = None) -> EffectRun:
        runs = [self.run(track, launched, not file) for track in tracks
                if track.shows(SPAWNS) and all(why != "off" for why, _ in track.notes)]
        found = {run.track.index: at for at, run in enumerate(runs)}
        shown, name = {run.track.index: run.track for run in runs}, self.rules.get("listener")
        for at, run in enumerate(runs):
            run.emitter.deferred = run.emitter.gpu is not None
            if (listener := run.emitter.listener) is not None:
                target = runs[found[listener.index]]
                listener.bind(target.emitter.gpu)
                if found[listener.index] > at:
                    run.led = True
                    target.followers.append(run)
            if run.emitter.gated and (target := found.get(member(
                    next(item.fields for item in run.track.container.items if item.type == name["item"]),
                    name["target"]))) is not None and runs[target].emitter.gpu is not None:
                run.listened = runs[target]
            if run.emitter.reaction is not None and (target := self.heard(
                    {item.type: item.fields for item in run.track.container.items}, shown)) is not None:
                run.emitter.reaction.bind(runs[found[target.index]].emitter, target.index < run.track.index)
        return EffectRun(runs, file)

    def run(self, track: Track, launched: str | None = None, embedded: bool = True) -> EmitterRun:
        rules, launch, branch, launcher, brancher, refused = self.rules, track.launch, track.branch, None, None, []
        items = {item.type: item.fields | item.extras for item in track.container.items}
        drawn = self.motion is not None and self.motion.device is not None and not track.limits[SPAWNS] and set(
            track.limits[LIVES]) <= set(track.covered)
        count = slots(items, rules) if track.shows(LIVES) or drawn or rules["options"]["LegacyMode2018"] and gpu_kind(
            items, rules) is None else 0
        if launch is not None and track.shows(LIVES):
            launcher = Launcher(launch.item.fields, rules["launch"], rules["options"], 2 * count, holds(items, rules),
                                lambda: [self.play(tracks, file, REFUSED if refused else launch.item.type)
                                         for _, tracks, file in launch.plays])
        if branch is not None and track.shows(LIVES):
            every = launch is not None and bool(launch.item.fields[rules["launch"]["finish"]])
            brancher = Branch(branch.item.fields, rules["branch"], every, 2 * count * branch.per,
                              lambda: [self.play(tracks, file, REFUSED if refused else branch.item.type)
                                       for _, tracks, file in branch.plays])
        collide, collider = track.collide, None
        if collide is not None and collide.action is None:
            del items[collide.item.type]
        elif collide is not None and track.shows(LIVES):
            collider = Collider(2 * count, collide.item.type, lambda: [self.play(
                tracks, file, REFUSED if refused else collide.item.type) for _, tracks, file in collide.plays])
        unplaced = self.motion is not None and launched in (*self.motion.rules["unplaced"], REFUSED)
        made = EmitterRun(items, rules, self.source, count, self.player, self.externs, self.values, track,
                          launcher, brancher, collider, None if unplaced else self.motion, self.lanes,
                          launched is not None and embedded)
        if unplaced:
            made.emitter.unbuilt = [launched]
        refused += made.emitter.unbuilt
        return made
