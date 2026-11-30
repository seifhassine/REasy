"""See docs/internals/efx-playback.md, Emitter."""

from __future__ import annotations

from dataclasses import dataclass, field

lazy import numpy as np

lazy from file_handlers.efcsv import EfcsvFile
lazy from file_handlers.uvs.uvs_file import UvsFile

lazy from ..motion.engine import Motion
lazy from ..motion.gpu import Items
lazy from ..motion.node import NodeChain
lazy from ..motion.rules import gpu_rules
lazy from ..motion.words import first_material

from ..errors import EfxFormatError
from ..rules import timeline_rules
from .formula import ITEMS, MODELS, Readings, misplaced, passes, rebuilt, whole
from .fluids import Fluids
from .freezer import Freezer
from .generator import MASK, Generator, Seeds, member, signed, xorshift
from .gpu import PARTICLES, Finish, extent, plan, shader
from .gpu_freezer import GpuFreezer
from .gpu_parts import GPU_PARTS, gpu_ending, rewritten
from .gpu_sequence import GpuSequence, sequenced
from .groups import Groups, group_size
from .listener import Listener, Reaction
from .life import OPAQUE, Life, Particle, States
from .modular import Modular, uv_play
from .materials import GpuMaterials, Materials, gpu_flags, mesh_flags, primitive_rule
from .parts import Parts, mesh_drawn, mesh_groups, moving
from .own_sequence import uv_sequence
from .path import Path, ends
from .spawn import Spawn

INITIALIZE, APPEARED, KEPT, VANISHED, TERMINATED, SPAWNED, ENDED, BOLT = range(8)
_ENTERED = {"appear": APPEARED, "keep": KEPT, "holding": KEPT, "vanish": VANISHED}
_STRAYS = {"always": "{0} in the writer slot it shares with {1} makes the game read outside its item table",
           "alone": "{0} in the writer slot of a missing {1} makes the game write outside its item buffer"}


@dataclass(slots=True)
class Step:
    held: bool = False
    asked: int = 0
    spawned: int = 0
    events: list[tuple[int, Particle]] = field(default_factory=list)
    stages: list[int] = field(default_factory=lambda: [0, 0, 0])
    finished: bool = False
    started: bool = False
    lingers: bool = False


def fixed_seed(fields: dict, rules: dict, source: Generator, player: int) -> int:
    count, table = fields[rules["count"]], fields[rules["table"]]
    group = fields[rules["group"]] if "group" in rules else -1
    count = abs(count) if group == -1 and "signed" in rules else count & MASK
    if not count:
        raise EfxFormatError("a random seed table of no entries makes the game divide by zero")
    if count > len(table):
        raise EfxFormatError("a random seed table count above its entries makes the game read outside the table")
    if group == -1:
        picked = table[source.next() % count] & MASK
        return source.next() if picked >= rules["random_from"] else picked
    value = xorshift(xorshift(player + group & MASK))
    picked = table[value % count] & MASK
    return xorshift(value) if picked >= rules["random_from"] else picked


def picked_seed(seed: int, items: dict, rules: dict, source: Generator, player: int, values: dict, index: int,
                kept: dict) -> int:
    fixed, own, formula = items["FixRandomGenerator"], rules["seed"], rules["formula"]
    solved = kept[own["redrawn"]] = MODELS[formula["solver"]](items[own["redrawn"]], formula,
                                                              Readings(formula, seed, source, values, index, True, 0))
    table = [entry if (value := solved.value(f"{own['member']}{at}", np.float32(signed(entry)), True)) is None
             else whole(value) for at, entry in enumerate(fixed[own["table"]])]
    return fixed_seed({**fixed, own["table"]: table}, own, source, player)


def gpu_kind(items: dict[str, dict], rules: dict) -> str | None:
    return next((name for name in rules["draws"]["gpu"] if name in items), None)


def late(items: dict[str, dict], rules: dict, kind: str) -> list[str]:
    order = list(items)
    return [name for name in order[order.index(kind) + 1:]
            if name not in rules["gpu"]["first"] and not name.endswith(("Expression", "Clip"))]


def binds_last(items: dict[str, dict], rules: dict, kind: str, name: str, other: str) -> bool:
    order, after = list(items), late(items, rules, kind)
    return name in items and name not in after and (
            other not in items or other in after or order.index(other) < order.index(name))


def fault(items: dict[str, dict], rules: dict, kind: str | None, after: set[str], gpu: bool) -> str:
    for name in after:
        if name in rules["gpu"]["unguarded"]:
            return f"{name} after the GPU type makes the game read a null pointer"
    for name, (other, stray) in rules["gpu"]["shared"].items() if gpu else ():
        if binds_last(items, rules, kind, name, other) and (stray == "always" or other not in items):
            return _STRAYS[stray].format(name, other)
    order, sequence = list(items), rules["sequence"]
    reader = next((name for name in sequence["unguarded"] if name in items), None)
    if reader and sequence["item"] in order[:order.index(reader)] and not items[sequence["item"]][
            sequence["members"]["path"]]:
        return f"a UVSequence without a .uvs file makes {reader} read a null resource"
    return ""


def zeroed(value):
    if isinstance(value, dict):
        return {key: zeroed(held) for key, held in value.items()}
    return [zeroed(held) for held in value] if isinstance(value, (list, tuple)) else type(value)()


def slots(items: dict[str, dict], rules: dict) -> int:
    givers = ("Spawn", *rules["fluids"]["kinds"], *rules["fluids"]["slotted"])
    held = next((name for name in items if name in givers), None)
    if held != "Spawn":
        return int(held is not None and gpu_kind(items, rules) is None)
    if (kind := gpu_kind(items, rules)) is not None:
        return member(items[kind], rules["gpu"]["capacity"]) & MASK
    return member(items["Spawn"], rules["spawn"]["slots"])


class Emitter:
    def __init__(self, items: dict[str, dict], rules: dict, source: Generator, count: int, player: int = 0,
                 externs: dict | None = None, values: dict | None = None, index: int = 0, uvs: UvsFile | None = None,
                 tables: dict[str, EfcsvFile] | None = None, field: str | None = None, flat: bool = False,
                 motion=None, lanes: dict | None = None, referenced: dict[str, dict] | None = None,
                 started: bool = False, setup: dict | None = None):
        self.source, options, self.flat, self.stepped = source, rules["options"], flat, False
        self.legacy, self.by_slot = options["LegacyMode2018"], "by_slot" in rules["life"]
        states = rules["life"]["states"]
        self.states, self.counted = States(**states), rules["life"]["counted"]
        self.entered = {states[name]: kind for name, kind in _ENTERED.items()}
        fixed, spawn, life, self.freeze = (items.get(name) for name in (
            "FixRandomGenerator", "Spawn", "Life", "PtFreezer"))
        kind = gpu_kind(items, rules)
        modular = "modular" in rules and kind in rules["modular"]["types"]
        uv = modular and rules["sequence"]["item"] not in late(items, rules, kind)
        texture = uv_play(items, rules, kind, uvs) if uv else None
        self.modular = Modular(items[kind], rules, texture) if modular else None
        gpu, count = (False, 0) if self.modular is not None else (kind is not None, count)
        self.after = set(late(items, rules, kind)) if gpu else set()
        seen = {name: zeroed(fields) if name in self.after else fields for name, fields in items.items()
                if name not in self.after or name not in rules["gpu"]["absent"]}
        layout = seen.get("Layout")
        self.fault = fault(items, rules, kind, self.after, gpu)
        capacity, count = (count * (shader(items, rules) != ""), 0) if gpu else (0, count)
        readings, owners, solved = self._seeded(items, rules, source, player, values, index, lanes, fixed, capacity)
        formula = rules["formula"]
        cloud = rules["spawn"].get("cloud")
        self.spawn = (Spawn(spawn, rules["spawn"], options, self.seeds, externs, self.fixed, solved.get(ITEMS[0]),
                            cloud is not None and cloud[0] in items and bool(member(items[cloud[0]], cloud[1])))
                      if spawn is not None else None)
        listening = "listener" in rules and rules["listener"]["item"] in items
        reacting = listening and "reaction" in rules["listener"]
        heard = listening and rules["listener"]["item"] not in self.after
        self.gated, self.hearing = listening and not reacting, heard and not reacting
        self.listener = Listener(items, rules, capacity) if capacity and heard and not reacting else None
        self.reaction = Reaction(items, rules) if gpu and heard and reacting else None
        self.deferred, self.pending, self.owner, self.joints = False, None, None, None
        self.life = Life(life, rules["life"], self.seeds, externs, () if flat else items) if life is not None else None
        self.packed = Life(seen["Life"], rules["life"], self.seeds, externs) if "Life" in self.after else self.life
        self.aging = solved.get(ITEMS[1]) if life is not None else None
        self.lagging = (gpu or modular) and self.aging is not None and not misplaced(items, ITEMS[1], kind)
        self.freezer = Freezer(self.freeze, rules["freeze"], self.seeds, count) if self.freeze is not None else None
        self.sequence = uv_sequence(items, rules, self.seeds, uvs, count) if uvs is not None and not gpu else None
        self.shaping = solved.get(ITEMS[2]) if self.sequence is not None else None
        self.ending = self.sequence is not None and (not flat or rules["sequence"]["flat_ends"])
        self.killed = [False] * count if self.sequence is not None and not self.ending else None
        self.parts = (Parts(items, rules["parts"], options["FixTypeMeshPlayspeedCoef"], self.seeds, count,
                            timeline_rules(rules["version"]), tables, mesh_groups(items, rules["parts"], motion))
                      if (moving(items, rules["parts"]) or mesh_drawn(items, rules["parts"])) and not flat
                      else None)
        self.meshing = [(name, solved[name], owners[name], items[owners[name]])
                        for name in dict.fromkeys((ITEMS[3], *passes(formula)))
                        if name in solved and (name in passes(formula) or self.parts is not None and self.parts.ends)
                        and not (gpu and motion is None and passes(formula).get(name, {}).get("cpu", False))
                        and "node" not in passes(formula).get(name, {})]
        self.path = (Path(items, rules["path"], self.seeds, count) if ends(items, rules.get("path")) and not flat
                     else None)
        self.requests, self.projected = [False] * count, [False] * count
        self.pathing = solved.get(ITEMS[5]) if self.path is not None else None
        endless = spawn is not None and self.spawn.endless
        timed = {name: held for name, held in items.items() if name not in self.after or not rules["gpu"]["bound_time"]}
        self.finish = Finish(timed, rules, endless, self.reaction) if gpu else None
        size = group_size(spawn, rules["groups"]["size"]) if spawn is not None and "groups" in rules else 1
        if not size and any(name in items for name in rules["groups"]["kills"]):
            raise EfxFormatError("a ribbon particle group of no particles makes the game divide by zero")
        self.groups = Groups(items, rules["groups"], size, count, flat,
                             self.states.initialize) if size > 1 and count else None
        if flat and count and spawn is None:
            raise EfxFormatError("a 2D emitter with particle slots and no Spawn item makes the game read a null "
                                 "pointer")
        fluid = count and not flat and any(name in items for name in rules["fluids"]["kinds"])
        self.fluids = Fluids(items, rules["fluids"], self.seeds) if fluid else None
        self.placed, self.lives = 0, ()
        if layout is not None:
            names = rules["layout"]
            self.placed = layout[names["count"]]
            if self.placed and layout[names["saved"]] and not flat:
                rows = ([row[name] for name in names["record"]] for row in layout[names["lives"]])
                self.lives = [row if 0 <= row[2] <= 3 else None for row in rows]
        patterns = self._pooled(items, rules, seen, kind, capacity, uvs, layout, field, solved)
        self.particles = [Particle() for _ in range(count)]
        self.serial = 0
        bolt = rules.get("bolt")
        mode = items[bolt["item"]][bolt["member"]] if bolt is not None and bolt["item"] in items and not flat else None
        self.waits = None if mode is None or mode not in bolt["waits"] else mode not in bolt["starts"]
        branch = rules.get("branch")
        kind = items.get(branch["type"]) if branch is not None and branch["item"] in items and not flat else None
        self.branched, self.strikes = kind is not None, kind is not None and kind[branch["mode"]] in branch["strikes"]
        self.restart, self.ran, self.quits = [False] * count, 0, "mute_ends" in rules["launch"]
        self.staged, self.untested = "staged" in rules["launch"], "untested" in rules["launch"]
        self.slotless, self.lasting = not slots(items, rules), any(name in items for name in rules["draws"]["lasting"])
        self._fitted(items, rules, motion, tables, readings, setup, uvs, started, flat, seen, referenced,
                     patterns, solved)

    def _seeded(self, items: dict[str, dict], rules: dict, source: Generator, player: int, values: dict | None,
                index: int, lanes: dict | None, fixed: dict | None, capacity: int) -> tuple:
        self.fixed, seed, self.solved = fixed is not None, None, {}
        for name in items:
            if name == "FixRandomGenerator":
                seed = fixed_seed(fixed, rules["seed"], source, player)
            elif name == rules["seed"].get("redrawn") and seed is not None:
                seed = picked_seed(seed, items, rules, source, player, values or {}, index, self.solved)
            elif name in rules["draws"]["setup"]:
                source.next()
        self.seeds = Seeds(source.next() if seed is None else seed)
        formula = rules["formula"]
        readings = Readings(formula, self.seeds.seed, source, values or {}, index, self.fixed, lanes=lanes)
        owners = {ITEMS[1]: "Life", ITEMS[2]: rules["sequence"]["item"], ITEMS[3]: rules["parts"]["item"],
                  ITEMS[4]: "EmitterShape3D", ITEMS[5]: "PtPathTranslate"} | {
            name: entry["owner"] for name, entry in passes(formula).items()}
        solved = {name: MODELS[formula["solver"]](items[name], formula, readings)
                  for name in dict.fromkeys((*ITEMS, *passes(formula)))
                  if name in items and not (name in owners and misplaced(items, name, owners[name])
                                            and not passes(formula).get(name, {}).get("anywhere", False))}
        self.held = {name: dict(items[entry["item"]]) for name, entry in formula.get("channels", {}).items()
                     if capacity and name in items and not misplaced(items, name, entry["item"])
                     and entry["item"] not in self.after}
        solved |= {name: MODELS[formula["solver"]](items[name], formula, readings) for name in self.held}
        self.solved |= solved
        return readings, owners, solved

    def _pooled(self, items: dict[str, dict], rules: dict, seen: dict, kind: str | None, capacity: int, uvs,
                layout: dict | None, field: str | None, solved: dict):
        formula = rules["formula"]
        size = extent(rules["gpu"], capacity) if capacity else 0
        rowed = bool(capacity) and rewritten(seen, rules, kind)
        patterns = (GpuSequence(seen, rules["sequence"], uvs, size, rowed, rules["sequence"]["item"] in self.after)
                    if capacity and (rowed or sequenced(seen, rules["sequence"], kind)) else None)
        rows = self.lives if layout is not None and "saved" in rules["gpu"] and layout[rules["layout"]["gpu"]] else ()
        drawn = seen | ({"EmitterShape3D": rebuilt(seen["EmitterShape3D"], formula["divides"])}
                        if "EmitterShape3D" in seen else {})
        self.gpu = (PARTICLES[rules["gpu"]["model"]](rules["gpu"], capacity, plan(drawn, rules, self.after, field),
                                                     patterns, rows, kind) if capacity else None)
        if capacity and gpu_ending(items, rules["parts"], kind):
            self.gpu.parts = GPU_PARTS[rules["parts"]["gpu"][kind]["model"]](items[kind], rules["parts"], kind,
                                                                             size)
        if rowed:
            self.gpu.parts.sequence = patterns
        shaped = capacity and ITEMS[4] in solved and "EmitterShape3D" not in self.after
        self.shape = drawn["EmitterShape3D"] if shaped else None
        driven = [*self.held, *[ITEMS[2]] * (patterns is not None and ITEMS[2] in solved), *[ITEMS[4]] * shaped]
        drives = [(name, misplaced(items, name, kind)) for name in driven]
        self.reshaping = (solved, items, drawn, rules, drives) if drives else None
        if capacity and self.freeze is not None and rules["gpu"]["freezer"]:
            self.gpu.freezer = GpuFreezer(seen["PtFreezer"], rules["freeze"], size, rules["gpu"]["freeze_record"])
        return patterns

    def _fitted(self, items: dict[str, dict], rules: dict, motion, tables: dict | None, readings, setup,
                uvs, started: bool, flat: bool, seen: dict, referenced, patterns, solved: dict) -> None:
        count, gpu, options, formula = len(self.particles), self.finish is not None, rules["options"], rules[
            "formula"]
        self.motion, self.unbuilt, self.readings, self.leading = None, [], readings, set()
        if motion is not None and (count or gpu):
            built = Motion(items, motion, rules, self.seeds, count, self.spawn, tables or {}, readings, setup,
                           uvs, started, flat)
            self.motion, self.unbuilt = None if built.unbuilt else built, built.unbuilt
        draw = rules["parts"]["draw"]
        rule = None if draw is None or self.motion is None else next(
            (held for name, held in draw["gpu"].items() if name in items), None) if gpu else (
            draw["material"] if self.parts is not None else primitive_rule(draw["primitive"], items))
        held = None if rule is None else first_material(items, motion.resources, rule)
        self.materials = None if held is None else (GpuMaterials if gpu else Materials)(
            items, rule, count, rules["version"], held, gpu_flags(items, rule) if gpu else mesh_flags(
                items, rule, self.motion.words, options), options, formula)
        if self.materials is not None and (refused := self.materials.unbuilt()):
            self.motion, self.materials, self.unbuilt = None, None, [*self.unbuilt, *refused]
        packing = gpu_rules(rules["version"]) if self.motion is not None and gpu else None
        self.item_buffer = None if packing is None else Items(seen, packing, rules, self.after, self.motion, member(
            items[gpu_kind(items, rules)], rules["gpu"]["capacity"]) & MASK, referenced, motion.device, uvs,
            motion.resources, motion.world, motion.solid, motion.view, tables or {}, motion.mesh)
        self.solving = None if self.item_buffer is None or ITEMS[2] not in solved else patterns or GpuSequence(
            seen, rules["sequence"], uvs, 0, blank=rules["sequence"]["item"] in self.after)
        programs = [] if packing is None else list(dict.fromkeys(
            [*(name for name in packing["device"]["unbuilt"] if name in items), *self.item_buffer.unwritten]))
        self.unbuilt = [*self.unbuilt, *programs]
        self.unfound = [] if packing is None or programs else [packing["device"]["pack"]] if motion.device is None \
            else motion.device.missing(self.item_buffer)
        self.device = None if packing is None or programs or self.unfound else motion.device.run(self.item_buffer)
        self.drawn = self.motion is not None and (packing is None or self.device is not None)
        node = None if self.motion is None else self.motion.rules["draw"]["node"]
        self.node = NodeChain(self.motion, node, gpu_rules(rules["version"])["device"]["random"], self.life,
                              self.solved.get(node["expression"]["item"])) if (
            node is not None and node["item"] in items) else None
        self.projects = self.motion is not None and self.motion.projects
        if self.motion is not None:
            readings.moving = self.motion.engine.speed
            self.leading = {name for name, _, owner, _ in self.meshing if owner in self.motion.composing}
            if self.path is not None and self.path.item in self.motion.owned:
                self.path.pairs[:2] = (held := self.motion.instances[self.path.item].held)["speed"], held["coef"]
                self.pathing = None
        if self.motion is not None and self.motion.life:
            self.life.opaque = self.packed.opaque = set()

    def spend(self, consume: bool) -> None:
        self.spawn.count -= consume
        if self.legacy:
            self.seeds.state = xorshift(self.seeds.state)

    def take(self, particle: Particle, slot: int, step: Step, saved: list | None = None,
             kept: bool = False) -> tuple[bool, int | None]:
        particle.alive, particle.marked = True, False
        if not kept:
            particle.serial, self.serial = slot if self.by_slot else self.serial, self.serial + 1
        step.spawned += 1
        if self.freezer is not None:
            self.freezer.start(slot, particle.serial)
        if self.groups is not None:
            self.groups.spawned(slot)
        if self.life is not None:
            self.life.spawn(particle)
        elif saved is not None or self.spawn is not None and self.spawn.full:
            raise EfxFormatError("a full first burst or a saved life without a Life item makes the game read a "
                                 "null pointer")
        else:
            particle.state, particle.shown = self.states.initialize, OPAQUE
        if not particle.alive:
            return False, None
        if self.path is not None:
            self.path.begin(slot)
        aged = self.life.age(particle, self.passed(slot)) if self.spawn is not None and self.spawn.full else None
        return True, aged

    def moved(self, slot: int, frames: int, delta):
        return (frames, delta) if self.freezer is None else self.freezer.step(slot, frames, delta)

    def later(self, particle: Particle, slot: int, frames: int, delta):
        return (frames, delta) if self.freezer is None or not particle.alive else self.freezer.after(slot, frames,
                                                                                                    delta)

    def move(self, slot: int, particle: Particle, start: bool, first: bool, frames: int, delta,
             ahead: int | None = None, parted: bool = False, halt: str | None = None, aged: int | None = None) -> None:
        ran = self.motion.run(slot, particle, start, first, frames, delta, ahead, parted, halt, aged)
        if ran & 1:
            particle.shown = OPAQUE
        if ran & 2:
            particle.alive, self.requests[slot] = particle.alive and not ran & 4, True
        if ran & 8 and self.sequence is not None:
            self.sequence.flipped(slot)

    def travel(self, particle: Particle, slot: int, delta) -> str | None:
        end = self.path.step(slot, delta)
        particle.fade |= end == "fade"
        if end != "kill":
            return None
        particle.alive, self.requests[slot] = False, True
        return self.path.item

    def passed(self, slot: int):
        most, both = len(self.particles), signed(sum(self.spawn.bursts))
        group = min(both // 2, most) if both > 1 else 1
        steps = most // group
        return np.float32(0) if steps == 1 else np.float32(1) - np.float32(slot // group) / np.float32(steps)

    def advance(self, particle: Particle, frames: int, delta, finishing: bool, ending: bool, step: Step,
                killed: bool) -> None:
        before = particle.state
        if self.life is not None:
            self.life.step(particle, frames, delta, finishing, ending)
        elif particle.state == self.states.initialize:
            particle.state = self.states.keep
        if not particle.alive:
            step.events.append((ENDED if killed and not self.untested else TERMINATED, particle))
        elif particle.state != before and particle.state in self.entered and (before, particle.state) != (
                self.states.keep, self.states.holding):
            step.events.append((self.entered[particle.state], particle))

    def strike(self, slot: int, particle: Particle, fresh: bool, finishing: bool) -> None:
        if not particle.alive:
            self.restart[slot] = self.motion is not None and self.motion.restart(slot, True)
        elif not self.restart[slot]:
            self.restart[slot] = fresh
        elif finishing:
            particle.alive = False
        else:
            self.restart[slot] = self.waits if self.motion is None else self.motion.restart(slot)
        particle.marked = self.restart[slot]

    def renew(self, slot: int, particle: Particle, step: Step, frames: int, delta, finishing: bool) -> None:
        alive, before = particle.alive, particle.state
        particle.serial, self.serial = self.serial, self.serial + 1
        if self.freezer is not None:
            self.freezer.start(slot, particle.serial)
        if self.life is not None:
            self.life.spawn(particle)
        else:
            particle.state, particle.shown = self.states.initialize, OPAQUE
        if particle.state == self.states.terminate:
            step.events.append((TERMINATED if alive else ENDED, particle))
            particle.alive = particle.marked = False
            return
        if self.path is not None:
            self.path.begin(slot)
        if particle.alive:
            stepped, passed = self.later(particle, slot, *self.moved(slot, frames, delta))
            if self.sequence is not None:
                self.sequence.start(slot, particle.serial, passed, particle.ratio)
            if self.motion is not None:
                self.move(slot, particle, True, False, stepped, passed)
        self.ran += 1
        self.strike(slot, particle, True, finishing)
        if self.branched and particle.alive and not particle.marked:
            step.events.append((BOLT, particle))
        self.signal(step, particle, before != self.states.initialize, not alive or particle.alive)

    def signal(self, step: Step, particle: Particle, initialize: bool, spawned: bool) -> None:
        step.events += [(name, particle) for name, held in ((SPAWNED, spawned), (INITIALIZE, initialize))
                        if held or not self.staged]

    def salted(self, slot: int, particle: Particle) -> int:
        return {"slot": slot, "counter": self.serial, "particle": particle.serial}[self.fluids.rules["by"]]

    def decide(self, slot: int, particle: Particle, frames: int) -> tuple[bool, bool]:
        if self.groups is None:
            return not particle.alive and self.spawn is not None and self.spawn.count != 0, True
        return self.groups.decide(slot, self.particles, frames, self.spawn.count)

    def reserve(self, slot: int, particle: Particle, frames: int, delta, pending: bool) -> bool:
        taken = False
        if self.spawn is not None:
            if self.groups is None:
                taken = not particle.alive and (pending or self.spawn.count != 0)
                change = (1 if pending else -1) * taken
            else:
                taken, change = self.groups.reserve(slot, self.particles, frames, self.spawn.count, pending)
            self.spawn.count += change
        if not taken and not particle.alive and self.fluids is not None:
            taken, counted = self.fluids.hold(pending, self.salted(slot, particle), delta)
            self.serial += counted
        return taken

    def undo(self) -> None:
        if self.spawn is not None:
            self.spawn.count -= 1
        if self.fluids is not None:
            self.fluids.undo()

    def stop(self, lingers: bool = False) -> Step:
        for particle in self.particles:
            particle.alive = False
        if self.gpu is not None:
            self.gpu.stop()
        if self.device is not None:
            self.device.stop()
        if self.modular is not None:
            self.modular.reset()
        return Step(finished=True, lingers=lingers)

    def flow(self, step: Step, first: bool, frames: int, delta, finishing: bool, holding: bool, quiet: bool) -> Step:
        if not self.fixed:
            self.seeds.seed = self.source.next()
        if self.reaction is not None and self.reaction.pending is not None:
            self.reaction.resolve()
        step.finished = self.timed(first, finishing or quiet, delta, holding) and not self.flat
        if self.motion is not None:
            self.motion.update()
        if self.item_buffer is not None and self.gpu is None and not step.finished:
            self.buffered(first, frames, delta, finishing)
        if self.gpu is None or step.finished:
            if self.gpu is not None:
                if first:
                    self.reseed()
                self.gpu.stop()
            if self.device is not None:
                self.device.stop()
            return self.aged(step, first)
        self.pending = (step, first, frames, delta, finishing)
        return step if self.deferred else self.particles_step()

    def timed(self, first: bool, finishing: bool, delta, holding: bool) -> bool:
        life, freeze = (None if name in self.after else held for name, held in (("Life", self.life),
                                                                                ("PtFreezer", self.freeze)))
        spawn = self.spawn
        return self.finish.update(life, freeze, first, finishing, spawn.loop if spawn is not None else 0, delta,
                                  holding, spawn is not None and spawn.waiting)

    def modulate(self, step: Step, first: bool, delta) -> Step:
        seed = xorshift(self.seeds.seed)
        if not self.fixed:
            self.seeds.seed = self.source.next()
        step.asked, step.spawned, step.stages = self.modular.update(seed, delta, first, self.spawn, self.life)
        return step

    def reseed(self) -> int:
        seed = self.source.next()
        self.gpu.reset(seed)
        return seed

    def particles_step(self) -> Step:
        (step, first, frames, delta, finishing), self.pending = self.pending, None
        seed = self.reseed() if first else None
        if self.reshaping is not None:
            self.reshape(first)
        if self.item_buffer is not None:
            self.buffered(first, frames, delta, finishing)
        self.gpu.pack(self.packed)
        self.gpu.common(self.spawn, None if "Life" in self.after else self.life, first)
        count = self.spawn.count
        if self.listener is not None:
            count = len(self.gpu.alive)
            if not finishing:
                self.listener.grant(self.gpu, delta)
        elif self.reaction is not None and self.reaction.mute:
            count = 0
        step.spawned, step.stages = self.gpu.update(count, frames, delta, not finishing, finishing)
        if self.device is not None:
            self.device.update(self.item_buffer.buffer(), self.item_buffer.constants, seed,
                               0 < count < 1 << 31 and not finishing, self.item_buffer.coprocess,
                               None if self.materials is None else self.materials.block(), self.item_buffer.trail,
                               self.item_buffer.deformed)
        return self.aged(step, first)

    def buffered(self, first: bool, frames: int, delta, finishing: bool) -> None:
        if self.item_buffer.unfound:
            return
        if self.solving is not None and (self.gpu is None or self.solving is not self.gpu.sequence):
            self.solving.solve(self.solved[ITEMS[2]], first)
        self.item_buffer.update(self.motion, self.packed, self.owner, self.joints, self.solving, first, delta)
        self.item_buffer.pack(self.spawn, self.packed, first, frames, delta, finishing)

    def aged(self, step: Step, first: bool) -> Step:
        if self.lagging:
            self.aging.life(self.life, first)
        return step

    def mesh(self, first: bool, early: set, before: bool) -> None:
        for name, formulas, owner, fields in self.meshing:
            if (name in early) == before:
                formulas.typed(name, self.parts, None if self.motion is None else self.motion.instances.get(owner),
                               first, fields)
                if self.materials is not None and name == self.materials.rule["expression"]["item"]:
                    self.materials.solve(formulas.readings, first)

    def reshape(self, first: bool) -> None:
        solved, items, drawn, rules, drives = self.reshaping
        channels, divides = rules["formula"].get("channels", {}), rules["formula"]["divides"]
        if self.shape is not None:
            fresh = rebuilt(items["EmitterShape3D"], divides)
            self.shape = self.shape | {name: fresh[name] for name in divides["members"] if name not in divides["kept"]}
        self.drive([name for name, ahead in drives if ahead], first)
        shaped = drawn | {channels[name]["item"]: held for name, held in self.held.items()}
        if self.shape is not None:
            shaped["EmitterShape3D"] = self.shape
        planned = plan(shaped, rules, self.after)
        self.gpu.first = sum(count for count, _ in planned["first"])
        if self.held:
            self.gpu.relive(planned["saved"])
        if self.gpu.sequence is not None:
            self.gpu.sequence.repack()
        self.drive([name for name, ahead in drives if not ahead], first)

    def drive(self, names: list[str], first: bool) -> None:
        solved, items, _, rules, _ = self.reshaping
        for name in names:
            if name in self.held:
                solved[name].channels(name, items[rules["formula"]["channels"][name]["item"]], self.held[name], first)
            elif name == ITEMS[4]:
                self.shape = solved[name].divides(items["EmitterShape3D"], self.shape, first)
            else:
                self.gpu.sequence.solve(solved[name], first)

    def sweep(self, step: Step, first: bool, frames: int, delta, finishing: bool, ending: bool, lives) -> None:
        for slot, particle in enumerate(self.particles):
            killed = None
            if particle.alive and not particle.held and self.ending and self.sequence.ended[slot]:
                particle.alive, particle.state, killed = False, self.states.terminate, True
            if not particle.held and self.requests[slot]:
                self.requests[slot], particle.alive, particle.state, killed = (
                    False, False, self.states.terminate, False)
            if self.groups is not None and self.groups.killed[slot]:
                self.groups.killed[slot] = False
                if particle.alive:
                    particle.alive, particle.state, killed = False, self.states.terminate, True
            if killed is not None and self.groups is not None:
                self.groups.released(slot, self.particles)
            held, primed, found = self.projected[slot], False, 0
            if self.projects and self.reserve(slot, particle, frames, delta, held):
                primed, found = not held, held and self.motion.project(slot, self.serial)
                self.serial += found == 1
                if held and not found:
                    self.undo()
            missed = held and not found
            taken, consume = (primed, False) if primed or missed else self.decide(slot, particle, frames)
            self.projected[slot] = held and not missed and not taken
            ahead = self.spawn.count if taken else None
            if not taken and not missed and not particle.alive and self.fluids is not None and not (
                    first and self.spawn is None and self.fluids.rules["spawnless_late"]):
                taken, counted = self.fluids.take(self.salted(slot, particle), first, delta)
                self.serial += counted
            elif taken and not primed:
                self.spend(consume)
            if killed is not None:
                particle.fade = False
                if self.motion is not None:
                    self.motion.end(slot)
                step.events += [(TERMINATED, particle)] * (1 + (killed and self.untested and not taken))
            if primed:
                particle.alive, particle.serial, self.serial = False, self.serial, self.serial + 1
                self.motion.prime(slot, particle, first, frames, delta)
                self.projected[slot], self.ran = True, self.ran + 1
            elif taken:
                self.born(step, slot, particle, first, frames, delta, finishing, lives, held, killed, ahead)
            elif particle.marked:
                self.renew(slot, particle, step, frames, delta, finishing)
            elif particle.alive:
                if self.motion is not None:
                    particle.release = self.motion.released(slot)
                moved, passed = self.moved(slot, frames, delta)
                self.advance(particle, moved, passed, finishing, ending, step,
                             self.killed is not None and self.killed[slot])
                (stepped, passed), lived = self.later(particle, slot, moved, passed), particle.alive
                if not lived and self.motion is not None:
                    self.motion.end(slot)
                    self.motion.rest(slot, stepped, passed, self.projected[slot])
                halt = self.travel(particle, slot, passed) if particle.alive and self.path is not None else None
                typed = particle.alive and self.parts is not None
                parted = typed and self.parts.step(slot, passed, particle.ratio)
                stepping = particle.alive and self.materials is not None
                if particle.alive and not parted and self.sequence is not None:
                    self.sequence.step(slot, passed, particle.ratio)
                if (particle.alive or halt) and self.motion is not None:
                    self.move(slot, particle, False, False, stepped, passed, None, parted, halt)
                if stepping:
                    self.materials.update(slot, False, particle.ratio, delta, self.seeds, particle.serial, self.motion)
                particle.alive = particle.alive and not parted
                self.ran += lived
                if lived and self.waits is not None:
                    self.strike(slot, particle, False, finishing)
            elif self.motion is not None and not first and not missed:
                self.motion.rest(slot, frames, delta, self.projected[slot])
            if particle.alive:
                step.stages[self.counted[particle.state]] += 1
                if self.killed is not None:
                    self.killed[slot] |= self.sequence.ended[slot]

    def born(self, step: Step, slot: int, particle: Particle, first: bool, frames: int, delta, finishing: bool,
             lives, held: bool, killed: bool | None, ahead: int | None) -> None:
        before = particle.state
        saved = lives[slot] if slot < len(lives) else None
        started, aged = self.take(particle, slot, step, saved, held)
        if not started and self.motion is not None and not first:
            self.motion.rest(slot, frames, delta, self.projected[slot])
        stepped, passed = self.later(particle, slot, *self.moved(slot, frames, delta))
        if started and self.parts is not None:
            self.parts.begin(slot, particle.serial, passed, particle.ratio)
        if first and not started and self.path is not None:
            particle.fade |= self.path.step(slot, passed) == "fade"
        if self.sequence is not None:
            self.sequence.start(slot, particle.serial, passed, particle.ratio)
        if started and self.motion is not None:
            self.move(slot, particle, True, first, stepped, passed, ahead, aged=aged)
        if started and self.materials is not None:
            self.materials.update(slot, True, particle.ratio, delta, self.seeds, particle.serial, self.motion)
        if started and saved is not None:
            self.life.restore(particle, *saved)
        if first or particle.alive:
            self.ran += 1
            if self.waits is not None:
                self.strike(slot, particle, True, finishing)
        if self.strikes and particle.alive:
            step.events.append((BOLT, particle))
        if started:
            self.signal(step, particle, first or before != self.states.initialize, particle.alive)
        elif self.staged:
            step.events.append((TERMINATED if killed and self.untested else ENDED, particle))

    def update(self, first: bool, frames: int, delta, finishing: bool = False, ending: bool = False,
               muted: bool = False, stopping: bool = False, holding: bool = True) -> Step:
        step = self.updated(first, frames, delta, finishing, ending, muted, stopping, holding)
        if self.node is not None and not step.held:
            self.node.update()
        return step

    def updated(self, first: bool, frames: int, delta, finishing: bool, ending: bool, muted: bool, stopping: bool,
                holding: bool) -> Step:
        step = Step()
        self.readings.delta = delta
        if self.spawn is not None and not muted:
            self.spawn.listening = self.gated and holding
            step.asked, step.held, raised = self.spawn.update(first, frames, delta, finishing, stopping)
            first |= raised and not step.held
        holding &= self.hearing
        self.stepped = not step.held
        if step.held:
            if first and self.motion is not None and self.motion.leads:
                self.motion.begin(self.owner, self.joints)
            return step
        if self.fault:
            raise EfxFormatError(self.fault)
        if first and self.placed:
            step.asked = self.spawn.count = self.placed
        composing = self.motion is not None and not stopping and self.modular is None
        early = self.leading if composing else set()
        if composing:
            self.mesh(first, early, True)
            self.motion.compose(first, frames, delta, self.spawn is not None and self.spawn.full, finishing,
                                self.seeds.seed, self.owner, self.joints)
        if self.life is not None:
            self.life.update()
        if self.aging is not None and not self.lagging:
            self.aging.life(self.life, first)
        if self.shaping is not None:
            self.shaping.uv(self.sequence, first)
        self.mesh(first, early, False)
        if self.materials is not None:
            self.materials.start(first, delta, self.seeds)
        if self.pathing is not None:
            self.pathing.path(self.path, first)
        if self.node is not None:
            self.node.resource(delta, first)
        if stopping:
            lingers = self.finish is not None and (not self.timed(first, muted and self.quits, delta, holding)
                                                   or self.flat)
            if not self.fixed:
                self.seeds.seed = self.source.next()
            return self.aged(self.stop(lingers), first)
        if self.finish is not None:
            return self.flow(step, first, frames, delta, finishing, holding, muted and self.quits)
        if self.modular is not None:
            return self.aged(self.modulate(step, first, delta), first)
        if not self.fixed:
            self.seeds.seed = self.source.next()
        if first:
            self.serial, step.started = 0, True
            for particle in self.particles:
                particle.alive, particle.marked, particle.fade, particle.state = False, False, False, 0
            if self.groups is not None:
                self.groups.start()
            self.requests, self.projected = [False] * len(self.particles), [False] * len(self.particles)
            if self.fluids is not None:
                self.fluids.start()
            if self.killed is not None:
                self.killed = [False] * len(self.particles)
        if self.motion is not None:
            self.motion.update()
            if self.path is not None:
                self.path.length = np.float32(self.motion.length(self.path.item))
        lives, self.ran = (self.lives if first else ()), 0
        if self.parts is not None:
            self.parts.state.reset()
        self.sweep(step, first, frames, delta, finishing, ending, lives)
        if self.groups is not None:
            self.groups.after(self.particles)
        if self.parts is not None:
            self.parts.state.scatter([slot for slot, particle in enumerate(self.particles) if particle.alive])
        if self.motion is not None and self.motion.grouped:
            self.motion.group(self.groups, self.particles)
        ended = finishing or muted and self.quits or self.spawn is not None and self.spawn.loop == 0 or (
            self.fluids is not None and self.fluids.ended)
        step.finished = not self.lasting if self.slotless else not first and not self.ran and ended
        return step
