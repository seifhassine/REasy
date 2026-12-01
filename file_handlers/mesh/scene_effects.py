"""See docs/internals/efx-motion.md, Drawing."""

from __future__ import annotations

import struct
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import NamedTuple

from PySide6.QtCore import QT_TRANSLATE_NOOP

lazy from file_handlers.efx.motion.device import Device, Programs as MotionPrograms
lazy from file_handlers.efx.motion.draws import (flat_priority, flat_stretch, light_indices, ordered, ribbon_indices,
                                                    sort_priorities)
lazy from file_handlers.efx.motion.fluid import FluidRecord, FluidRun
from file_handlers.mesh.scene_haze import HazeFrames
lazy from file_handlers.mesh.scene_mesh_effects import master_document, master_program, material_surface, mesh_surface
lazy from file_handlers.mmtr.engine_buffers import with_words
lazy from file_handlers.mmtr.light_passes import PassRead, Source, keyed_steps
lazy import numpy as np

lazy from file_handlers.mmtr.material_preview import (
    _UAV_DIMENSIONS, RANGE_CBV, RANGE_SAMPLER, RANGE_SRV, RANGE_UAV, SHADER_VISIBILITY, VIEW_DIMENSIONS,
    MaterialPreviewError)
lazy from file_handlers.mmtr.mesh_draw import input_elements, program_states
lazy from file_handlers.mmtr.pretransform import SystemProgram
lazy from file_handlers.mmtr.profiles.base import same_mmtr_profile
lazy from file_handlers.mmtr.frame_clock import FrameClock, clock_words, frame_clock_catalog_for
lazy from file_handlers.mmtr.profiles.base import mmtr_profile_for_game
lazy from file_handlers.mmtr.resident import TEXTURE_2D, UNORDERED_ACCESS
lazy from file_handlers.mmtr.surface_meaning import GBUFFER_PURPOSE
lazy from file_handlers.sdf.models import program_names
lazy from file_handlers.tex.qt_image_utils import parse_tex_bytes
lazy from utils.hash_util import murmur3_hash_ascii


@dataclass(frozen=True, slots=True, eq=False)
class SceneEffectSource:
    key: str
    game: str
    frames: Sequence[Sequence]
    rule: Mapping
    resolve: Callable[[str], tuple[str, bytes] | None]
    gpu: Sequence[Sequence] = ()
    meshes: Sequence[Sequence] = ()
    resource: Callable[[str], object] | None = None


@dataclass(frozen=True, slots=True, eq=False)
class SceneLitEffect:
    source: SceneEffectSource
    kinds: Mapping[tuple, tuple[int, int, int]]
    lights: int
    temporal: bool
    meshes: Mapping[tuple, tuple | str]
    materials: Mapping[tuple, object]


class Kind(NamedTuple):
    number: int
    track: int
    pack: str
    program: int
    textures: tuple[tuple[str, str], ...]
    precalc: int
    lit_target: bool
    stride: int
    material: str
    seen: int


def kinds_of(draws: Sequence, number: int = 0) -> dict[Kind, object]:
    seen, out = Counter(), {}
    for draw in draws:
        kind = (number, draw.track, draw.pack, draw.program, draw.textures, draw.precalc, draw.lit_target,
                draw.stride, draw.material)
        out[Kind(*kind, seen[kind])] = draw
        seen[kind] += 1
    return out


def sized_words(names: Sequence[str] | None, size: tuple[int, int]) -> dict[str, tuple[int, ...]]:
    if not names:
        return {}
    held = np.array(size, np.float64)
    return {name: tuple(np.asarray(values, np.float32).view(np.uint32).tolist())
            for name, values in zip(names, (held, 1 / held))}


def gather_effects(sources: Sequence[SceneEffectSource], game: str, files: dict) -> tuple[tuple[SceneLitEffect, ...],
                                                                                            str]:
    gathered, other = [], 0
    for source in sources:
        if not same_mmtr_profile(source.game, game):
            other += 1
            continue
        kinds: dict[tuple, tuple[int, int, int]] = {}
        for draws in source.frames:
            for kind, draw in kinds_of(draws).items():
                most = kinds.get(kind, (0, 0, 0))
                kinds[kind] = (max(most[0], len(draw.instances)), max(most[1], len(draw.columns)),
                               max(most[2], len(draw.indices)))
        lights = max((sum(len(draw.lights) for draw in draws) for draws in source.frames), default=0)
        temporal = any(draw.temporal is not None for draws in source.frames for draw in draws)
        meshed = [draw for draws in source.meshes for draw in draws]
        timed = temporal or any(draw.temporal is not None for draw in meshed)
        packs = [source.rule["lighting"]["compute"]["pack"]] * (bool(lights) or any(draw.lights for draw in meshed)) + [
            source.rule["temporal"]["feedback"]["pack"]] * timed + [source.rule["events"]["clear"][0]] * any(
            draw.run is not None and draw.run.screen is not None
            for draw in (*meshed, *(draw for draws in source.gpu for draw in draws)))
        packs += [source.rule["flat"]["down"]["pack"]] * any(draw.flat for draws in source.frames for draw in draws)
        packs += [source.rule["haze"]["pack"]] * any(draw.haze and not draw.layer for draws in source.frames
                                                     for draw in draws)
        gpus = {path for draws in source.gpu for draw in draws for path in (draw.pack, *dict(draw.textures).values())
                + (source.rule["gpu"]["lighting"]["pack"],) * bool(draw.lighting)
                + (source.rule["gpu"]["sort"]["pack"],) * bool(draw.sort)} | {
            source.rule["gpu"]["lighting"]["pack"] for draw in meshed if draw.lighting}
        white = [source.rule["mesh"]["precalc"]["white"]] * bool(kinds)
        dissolve = [source.rule["dissolve"]["texture"]] * any(draw.prepass for draws in source.frames for draw in draws)
        for path in dict.fromkeys([*(path for kind in kinds for path in (
                kind.pack, *(path for _name, path in kind.textures))), *white, *dissolve, *sorted(gpus)]):
            found = None if path in files else source.resolve(path)
            if found is not None:
                files[path] = found[1]
        for path in packs:
            if path not in files and (found := source.resolve(path)) is not None:
                files[path] = found[1]
        meshes: dict[tuple, tuple | str] = {}
        for draw in (draw for draws in source.meshes for draw in draws):
            if (key := (draw.mesh, draw.material, draw.textures)) not in meshes:
                meshes[key] = mesh_surface(source, draw, files)
        materials = {}
        for draw in (draw for draws in source.frames for draw in draws if draw.material):
            if (key := (draw.material, draw.rows)) not in materials:
                materials[key] = material_surface(source, draw.material, draw.rows, files)
        gathered.append(SceneLitEffect(source, kinds, lights, temporal, meshes, materials))
    return tuple(gathered), "" if not other else str(MaterialPreviewError(QT_TRANSLATE_NOOP(
        "MaterialPreview", "{count} effects of another game build than the meshes."), {"count": other}))


def engine_read(lit, bound: str, name: str):
    if bound == "engine":
        path = lit.scene.catalog.engine_texture(GBUFFER_PURPOSE, name)
        return Source("file", path) if path else None
    sources = {read.source for item in (*lit.catalog.phases, *lit.catalog.passes) for read in item.reads
               if read.name == name}
    return sources.pop() if len(sources) == 1 else None


def lighting_dispatch(lit, programs, rule: Mapping, capacity: int, owner: int) -> tuple[list[int], int, int, int]:
    device = lit.device
    payload, contract = programs.get(rule["target"], SystemProgram(rule["pack"], rule["program"]))
    records = rule["record"]
    held, count = device.scene.buffer(bytes(capacity), 0, 0), device.scene.buffer(bytes(4), 0, 0)
    results = device.scene.buffer(bytes(capacity // records * rule["result"]), UNORDERED_ACCESS, 0)
    tables, visibility = [], SHADER_VISIBILITY["compute"]
    for resource in contract.resources:
        place, name = (resource.bind_point, resource.register_space, resource.bind_count), resource.name
        if resource.register_class == "s" and name in lit.samplers.states:
            state = lit.samplers.states[name].descriptor()
            tables.append((RANGE_SAMPLER, *place, 0, visibility, ((0, *state),)))
        elif resource.register_class == "b":
            layout = contract.buffer(name)
            bound = count if name == rule["count"] else device.following(
                (owner, name, layout.byte_size, layout.variables), partial(lit.engine_block, name, layout)
            ) if lit.gives(name) or name in rule["sky"] else device.buffer(bytes(layout.byte_size), 1) if name in rule[
                "zero"] else None
            if bound is None:
                raise MaterialPreviewError(QT_TRANSLATE_NOOP(
                    "MaterialPreview", "The particle lighting program reads a buffer {buffer} REasy does not fill."),
                    {"buffer": name})
            tables.append((RANGE_CBV, *place, 0, visibility, ((0, bound),)))
        elif resource.register_class == "t" and name in rule["sky"]:
            sky = lit.sky_entry(name)
            tables.append((RANGE_SRV, *place, VIEW_DIMENSIONS[resource.dimension], visibility, () if sky is None else (
                sky,)))
        elif resource.register_class == "t" and (name == rule["records"] or name in rule["none"]):
            dimension = resource.dimension if resource.input_type == "texture" else "buffer"
            tables.append((RANGE_SRV, *place, VIEW_DIMENSIONS[dimension], visibility, () if name != rule[
                "records"] else ((0, 0, lit.stride(resource, contract), held),)))
        elif resource.register_class == "u" and name == rule["results"]:
            tables.append((RANGE_UAV, *place, _UAV_DIMENSIONS["buffer"], visibility,
                           ((0, 0, lit.stride(resource, contract), results),)))
        else:
            raise MaterialPreviewError(QT_TRANSLATE_NOOP(
                "MaterialPreview", "The particle lighting program binds {resource}, which REasy does not give."),
                {"resource": name})
    return [device.scene.dispatch({"compute_shader": payload, "tables": tables, "heap": [],
                                   "groups": (-(-capacity // records // rule["group"]), 1, 1)})], held, count, results


UNGIVEN = object()


class EffectPhase:
    def __init__(self, lit, effects: Sequence, programs, values, refuse: Callable[[str], None]):
        self.lit, self.effects, self.programs, self.values, self.refuse = lit, tuple(effects), programs, values, refuse
        self.rule = rule = effects[0].source.rule
        number = lit.purpose_phase(rule["phase"], QT_TRANSLATE_NOOP(
            "MaterialPreview", "The light pass catalog has no {phase} phase to draw the effects after."))
        self.number, self.at = number, (lit.catalog.phases[number].after, number)
        self.forms = [row.format for row in sorted(lit.scene.catalog.formats, key=lambda row: row.target)
                      if row.purpose == rule["phase"] and row.blending]
        self._steps: dict[tuple, list[int] | None] = {}
        self._size: tuple | None = None

    def _entry(self, stage: str, resource, contract, before: list[int], source) -> tuple:
        return self.lit.entry(PassRead(stage, resource.name, source, 0), resource, contract, self.at,
                              self.lit.scene.depth, before)

    def _events(self, resource) -> tuple | None:
        if resource.name not in self.rule["events"]["buffers"]:
            return None
        return ((0, 0, 0, self.lit.scene.uavs[resource.name]),) if self.lit.scene.uavs else ()

    def _bound(self, name: str, contracts: Mapping, bindings: Mapping, buffer: Callable, texture: Callable,
               written: Callable | None = None) -> list:
        lit, tables = self.lit, []
        for stage, contract in contracts.items():
            visibility = SHADER_VISIBILITY[stage]
            for resource in contract.resources:
                register, place = resource.register_class, (resource.bind_point, resource.register_space,
                                                            resource.bind_count)
                bound = bindings.get(resource.name)
                if register == "s" and resource.name in lit.samplers.states:
                    state = lit.samplers.states[resource.name].descriptor()
                    tables.append((RANGE_SAMPLER, *place, 0, visibility,
                                   tuple((slot, *state) for slot in range(max(1, resource.bind_count)))))
                elif register == "b":
                    held = buffer(resource, bound, contract.buffer(resource.name))
                    if held is None:
                        raise MaterialPreviewError(QT_TRANSLATE_NOOP(
                            "MaterialPreview", "The effect program {name} reads a buffer {buffer} REasy does not "
                                               "fill."), {"name": name, "buffer": resource.name})
                    tables.append((RANGE_CBV, *place, 0, visibility, ((0, held),)))
                elif register == "t":
                    dimension = resource.dimension if resource.input_type == "texture" else "buffer"
                    entry = texture(stage, resource, contract, bound)
                    if entry is UNGIVEN:
                        raise MaterialPreviewError(QT_TRANSLATE_NOOP(
                            "MaterialPreview", "The effect program {name} reads {texture}, which REasy does not "
                                               "give."), {"name": name, "texture": resource.name})
                    tables.append((RANGE_SRV, *place, VIEW_DIMENSIONS[dimension], visibility,
                                   () if entry is None else (entry,)))
                elif register == "u" and written is not None and (entries := written(resource)) is not None:
                    tables.append((RANGE_UAV, *place, _UAV_DIMENSIONS["buffer"], visibility, entries))
                else:
                    raise MaterialPreviewError(QT_TRANSLATE_NOOP(
                        "MaterialPreview", "The effect program {name} binds {resource}, which REasy does not give."),
                        {"name": name, "resource": resource.name})
        return tables


class LitFrames:
    def _lit(self) -> list[int]:
        if self._lighting is None:
            self._lighting, self.records, self.count, self.results = lighting_dispatch(
                self.lit, self.programs, self.rule["lighting"]["compute"], self.capacity, id(self))
        return self._lighting

    def _lighting_frame(self) -> list[int]:
        lighting = self._lit()
        for number, frame in enumerate(self._now[0]):
            last = self._last.get(number)
            if frame < 0 or not self._temporal[number] or last is not None and last <= frame <= last + 1:
                continue
            if last is None or frame < last:
                self._born = {identity for identity in self._born if identity[0] != number}
            for at in range(0 if last is None or frame < last else last + 1, frame):
                if fed := self._fed(self._gathered(tuple(at if index == number else -1
                                                         for index in range(len(self.effects))))):
                    self.lit.device.scene.run(lighting + fed, [])
        steps = lighting + self._fed(self._now)
        self._last.update((number, frame) for number, frame in enumerate(self._now[0]) if frame >= 0)
        return steps

    def _fed(self, gathered: tuple) -> list[int]:
        lights, feeds = gathered[3], gathered[4]
        scene, rule = self.lit.device.scene, self.rule["temporal"]["feedback"]
        scene.write(self.records, lights + bytes(self.capacity - len(lights)))
        scene.write(self.count, struct.pack("<I", len(lights) // self.rule["lighting"]["compute"]["record"]))
        steps = []
        for identity, count, delays, entries in feeds:
            step, indices, constant, layout = self._feed(identity, count)
            scene.write(indices, entries)
            scene.write(constant, bytes(with_words(bytearray(layout.byte_size), layout, {
                **{name: (word,) for name, word in zip(rule["delays"], struct.unpack("<4I", delays))},
                rule["flags"]: (int(identity not in self._born),)})))
            self._born.add(identity)
            steps.append(step)
        return steps

    def _feed(self, identity: tuple, count: int) -> tuple:
        if identity not in self._feeds:
            lit, device, rule = self.lit, self.lit.device, self.rule["temporal"]["feedback"]
            payload, contract = self.programs.get(rule["target"], SystemProgram(rule["pack"], rule["program"]))
            indices, layout = device.scene.buffer(bytes(4 * count), 0, 0), contract.buffer(rule["constant"])
            constant = device.scene.buffer(bytes(layout.byte_size), 0, 0)
            held = {rule["indices"]: indices, rule["results"]: self.results,
                    rule["history"]: device.scene.buffer(bytes(count * rule["entry"]), UNORDERED_ACCESS, 0)}
            tables, visibility = [], SHADER_VISIBILITY["compute"]
            for resource in contract.resources:
                place, name = (resource.bind_point, resource.register_space, resource.bind_count), resource.name
                if resource.register_class == "b" and (name in (rule["constant"], rule["count"]) or lit.gives(name)):
                    block = contract.buffer(name)
                    tables.append((RANGE_CBV, *place, 0, visibility, ((0, constant if name == rule["constant"] else
                                   device.buffer(struct.pack("<I", count), 1) if name == rule["count"] else
                                   device.following((id(self), name, block.byte_size, block.variables),
                                                    partial(lit.engine_block, name, block))),)))
                elif resource.register_class in ("t", "u") and name in held:
                    tables.append((RANGE_SRV if resource.register_class == "t" else RANGE_UAV, *place,
                                   VIEW_DIMENSIONS["buffer"] if resource.register_class == "t" else
                                   _UAV_DIMENSIONS["buffer"], visibility,
                                   ((0, 0, lit.stride(resource, contract), held[name]),)))
                else:
                    raise MaterialPreviewError(QT_TRANSLATE_NOOP(
                        "MaterialPreview", "The effect program {name} binds {resource}, which REasy does not give."),
                        {"name": rule["program"], "resource": name})
            self._feeds[identity] = device.scene.dispatch({
                "compute_shader": payload, "tables": tables, "heap": [],
                "groups": (-(-count // rule["group"]), 1, 1)}), indices, constant, layout
        return self._feeds[identity]


class EffectDraws(EffectPhase, LitFrames, HazeFrames):
    def __init__(self, lit, effects: Sequence[SceneLitEffect], programs, values, refuse: Callable[[str], None]):
        super().__init__(lit, effects, programs, values, refuse)
        rule, number = self.rule, self.number
        self._now: tuple | None = None
        self.capacity = sum(effect.lights for effect in self.effects)
        self._lighting: list[int] | None = None
        self._temporal = [effect.temporal for effect in self.effects]
        self._feeds: dict[tuple, tuple] = {}
        self._born: set[tuple] = set()
        self._last: dict[int, int] = {}
        self._masters: dict[str, object] = {}
        self._fluids: dict[int, list] = {}
        order = rule["order"]
        lit.colour_copy(number, order["copy"])
        lit.depth_copy(number, order["depth"])
        subs = sorted({sub for *_, sub in rule["subs"]["order"]} | set(rule["flat"]["segments"]))
        self._first = subs[0]
        for sub in subs:
            lit.add(self.at, partial(self._frame, sub), segment=sub, keyed=True)
        layer = rule["mesh"]["precalc"]
        self._layer = number, order["cleared"], layer["format"], layer["scales"][layer["resolution"]]
        self._passes: dict[tuple, list[int] | None] = {}
        self._depths: dict[tuple, list[int] | None] = {}
        if any(draw.precalc or draw.lit_target for effect in self.effects for frame in effect.source.frames
               for draw in frame):
            lit.scaled_target(*self._layer)
            lit.add(self.at, self._precalcs, segment=order["precalc"][1], keyed=True)
        layers = {draw.layer for effect in self.effects for frame in effect.source.frames for draw in frame}
        if "gbuffer" in layers:
            lit.add_start(partial(self._frame, None, "gbuffer"), keyed=True)
        if "solid" in layers:
            lit.add(self.at, lambda: keyed_steps([(True, self._frame(None, "solid"))]), inside=True)
        if "under" in layers:
            before = next(index for index, item in enumerate(lit.catalog.passes)
                          if item.role == rule["under"]["before"])
            lit.add((before - 1, -1), lambda: keyed_steps([(True, self._frame(None, "under"))]))
        if any(draw.prepass for effect in self.effects for frame in effect.source.frames for draw in frame):
            lit.add_prepass(self._prepasses, keyed=True)
        self._down: list[int] = []
        if any(draw.flat for effect in self.effects for frame in effect.source.frames for draw in frame):
            self._down_target()
            lit.add(self.at, self._sampled, segment=rule["flat"]["down"]["segment"])
        self._haze: dict = {}
        self._hazing: dict[str, list[int]] = {}
        haze = rule["haze"]
        if any(draw.haze and not draw.layer for effect in self.effects for frame in effect.source.frames
               for draw in frame):
            for part, segment in (("start", haze["before"]), ("composite", haze["segment"])):
                lit.add(self.at, partial(self._hazed, part), segment=segment, keyed=True)

    def _current(self) -> dict[tuple, object]:
        now = tuple(self.values.now.get(effect.source.key, -1) for effect in self.effects)
        if self._now is None or self._now[0] != now:
            self._now = self._gathered(now)
        return self._now[1]

    def _gathered(self, now: tuple) -> tuple:
        frames = [effect.source.frames for effect in self.effects]
        drawn = {kind: draw for number, frame in enumerate(now) for kind, draw in kinds_of(
            frames[number][frame] if 0 <= frame < len(frames[number]) else (), number).items()}
        starts = dict(zip(drawn, np.cumsum([0, *(len(draw.lights) // self.rule["lighting"]["compute"]["record"]
                                                 for draw in drawn.values())]).tolist()))
        feeds = [((kind.number, draw.temporal[0]), draw.temporal[1], draw.temporal[3],
                  ribbon_indices(draw.temporal, starts[kind]) if draw.indices else
                  light_indices(draw.instances, draw.temporal, starts[kind], self.rule["stride"]))
                 for kind, draw in drawn.items() if draw.temporal is not None]
        return now, drawn, starts, b"".join(draw.lights for draw in drawn.values()), feeds

    def _frame(self, sub: int | None, layer: str = "") -> list[tuple[int, list[int]]]:
        self._sized()
        self._flowed()
        made = []
        for kind, draw in self._current().items():
            if draw.layer != layer:
                continue
            if kind not in self._steps:
                try:
                    self._steps[kind] = self._made(kind)
                except MaterialPreviewError as exc:
                    self._steps[kind] = None
                    self.refuse(str(exc))
            if sub in (None, draw.sub) and self._passes.get(kind, ()) is not None:
                made.append((draw, self._steps[kind] or []))
        drawn = [draw for draw, _ in made]
        steps = [(flat_priority(self.rule, draw) if draw.flat else priority, held) for draw, priority, (_, held)
                 in zip(drawn, sort_priorities(self.rule, self.lit.scene.camera, drawn), made)]
        held = {draw.layer for draw in self._now[1].values()}
        first = next((name for name in ("under", "solid") if name in held), "")
        if (layer == first if first else sub == self._first and not layer) and self._now[3] and any(
                self._steps.get(kind, True) for kind, draw in self._now[1].items() if draw.layer != "gbuffer"):
            try:
                steps.insert(0, (-1, self._lighting_frame()))
            except MaterialPreviewError as exc:
                self.refuse(str(exc))
                return []
        return steps

    def _sized(self) -> None:
        if self._size != tuple(self.lit.scene.size):
            self._size, self._steps, self._passes = tuple(self.lit.scene.size), {}, {}
            self._depths, self._down, self._haze, self._hazing = {}, [], {}, {}

    def _precalcs(self) -> list[tuple[int, list[int]]]:
        self._sized()
        self._flowed()
        made = [(replace(draw, bias=0.0, front=False), self._precalc(kind)) for kind, draw in self._current().items()
                if draw.precalc]
        return list(zip(sort_priorities(self.rule, self.lit.scene.camera, [draw for draw, _ in made]),
                        [steps for _, steps in made]))

    def _dissolver(self) -> bytes:
        held = self.rule["dissolve"]
        tex = parse_tex_bytes(self.lit.scene.load_file(held["texture"]))
        width, height = np.float32(tex.header.width), np.float32(tex.header.height)
        return struct.pack("<4f", width * np.float32(held["scale"]), height, np.float32(1) / width,
                           np.float32(1) / height)

    def _prepasses(self) -> list[tuple[int, list[int]]]:
        self._sized()
        made = [(draw, self._prepass(kind)) for kind, draw in self._current().items() if draw.prepass]
        return list(zip(sort_priorities(self.rule, self.lit.scene.camera, [draw for draw, _ in made]),
                        [steps for _, steps in made]))

    def _prepass(self, kind: tuple) -> list[int]:
        if kind not in self._depths:
            try:
                self._depths[kind] = self._made(kind, prepass=True)
            except MaterialPreviewError as exc:
                self._depths[kind] = self._passes[kind] = None
                self.refuse(str(exc))
        return self._depths[kind] or []

    def _precalc(self, kind: tuple) -> list[int]:
        if kind not in self._passes:
            try:
                self._passes[kind] = self._made(kind, True)
            except MaterialPreviewError as exc:
                self._passes[kind] = None
                self.refuse(str(exc))
        return self._passes[kind] or []

    def _flowed(self) -> None:
        for kind, draw in self._current().items():
            if draw.fluid is not None and isinstance(draw.fluid[0], FluidRecord):
                self._fluid(kind.number, draw)

    def _fluid(self, number: int, draw) -> FluidRun:
        record, count, _made = draw.fluid
        game = self.effects[number].source.game
        if id(record) not in self._fluids:
            device = Device(game, self.effects[number].source.resolve, resident=self.lit.device)
            self._fluids[id(record)] = [FluidRun(
                self.lit.device.scene, MotionPrograms(game, device.load), record.rules, record.args,
                partial(self._viewed, device), lambda name, layout, clock: self.lit.engine_block(
                    name, layout, clock_words(clock, name, layout))), 0, None, record]
        held = self._fluids[id(record)]
        run, done, clock = held[:3]
        if clock is None or count < done:
            run.restart()
            clock, done = FrameClock(frame_clock_catalog_for(mmtr_profile_for_game(game))), 0
        for inputs in record.inputs[done:count]:
            clock.step(record.rules["frame"])
            run.update(inputs, clock)
        if run.steps:
            run.flush()
        held[1:3] = count, clock
        return run

    def _viewed(self, device: Device, path: str) -> tuple | None:
        held = device.texture(path)
        return None if held is None else (held[0], self.lit.device.read(TEXTURE_2D, (
            0, held[0], *held[1][:2], 1, 1, held[2]))[2], held[1][:2])

    def _layer_size(self) -> tuple[int, int]:
        return int(self.lit.scene.size[0] * self._layer[3]), int(self.lit.scene.size[1] * self._layer[3])

    def _bytes(self, kind: tuple, part: str, size: int) -> bytes:
        draw, strip = self._current().get(kind), kind.stride
        if part == "arguments":
            return bytes(size) if draw is None else struct.pack("<5I", len(draw.indices) // 2, 1, 0, 0, 0) if strip \
                else struct.pack("<4I", draw.vertices, len(draw.instances) // (
                    self.rule["flat"]["stride"] if draw.flat else self.rule["stride"]), 0, 0)
        data = b"" if draw is None else ordered(draw, part, self.rule, self.lit.scene.camera.view) if (
            draw.sorting and part == ("indices" if strip else "instances")) else getattr(draw, part)
        if part == "instances" and data and draw.lights:
            held = np.frombuffer(data, np.uint32).reshape(-1, (strip or self.rule["stride"]) // 4).copy()
            held[:, 6] = held[:, 6] & 0xFFFF0000 | held[:, 6] + self._now[2][kind] & 0xFFFF
            data = held.tobytes()
        return data + bytes(size - len(data))

    def _made(self, kind: tuple, precalc: bool = False, prepass: bool = False) -> list[int]:
        lit, rule, device = self.lit, self.rule, self.lit.device
        number, _track, pack, shown, textures, drawn, _lit, strip, material, _seen = kind
        draw = self._current()[kind]
        hashed = draw.prepass if prepass else drawn if precalc else shown
        textures, surface = dict(textures), self.effects[number].materials.get((draw.material, draw.rows))
        if material and surface is None:
            raise MaterialPreviewError(QT_TRANSLATE_NOOP(
                "MaterialPreview", "The effect material {path} was not found."), {"path": draw.material})
        if material:
            textures = {texture.texture_type: texture.texture_path for texture in surface.textures} | textures
            pack = surface.mmtr_path
        document = master_document(lit, self._masters, pack) if material else None
        names = {murmur3_hash_ascii(name): name for name in (
            document.sdf.targets[lit.scene.shader_target].program_indices if material else
            program_names(self.programs.document(pack).targets[rule["target"]]))}
        if hashed not in names:
            raise MaterialPreviewError(QT_TRANSLATE_NOOP(
                "MaterialPreview", "The game's shader file {path} has no program of hash {hash}."),
                {"path": pack, "hash": hashed})
        program, contracts = master_program(document, lit.scene.shader_target, names[hashed], pack) if material else \
            self.programs.graphics(rule["target"], SystemProgram(pack, names[hashed]))
        instances, columns, indices = self.effects[number].kinds[kind._replace(number=0)]
        buffers = {part: (device.following((id(self), kind, part), partial(self._bytes, kind, part, size)), size)
                   for part, size in (("instances", instances), ("columns", columns), ("indices", indices),
                                      ("arguments", 20 if strip else 16),
                                      ("constant", 0 if draw.flat else len(draw.constant)),
                                      ("vertex_constant", len(draw.vertex_constant)), ("user", len(draw.user)))
                   if size}
        before: list[int] = []
        tables = self._tables(kind, names[hashed], contracts, buffers, before, textures, precalc)
        given, spare = lit.phase_targets(self.number), lit.scene.scratch(self.forms)
        hazed = not (prepass or precalc or draw.layer) and draw.haze
        targets = [] if prepass else [lit.scaled_target(*self._layer)] if precalc else [
            self._hazes()["target"]] if hazed else (
            lit.scene.gbuffer_targets()) if draw.layer == "gbuffer" else given[:next(
                (slot for slot, (form, _texture) in enumerate(given) if not form), len(given))] if (
            draw.layer == "solid") else [given[slot] if slot < len(given) and given[slot][0] == form else spare[slot]
                                         for slot, form in enumerate(self.forms)]
        strips = rule["ribbons"]
        job = {"vertex_shader": bytes(program.shader("vertex").payload),
               "pixel_shader": bytes(program.shader("pixel").payload),
               "vertex_buffers": [(buffers["instances"][0],
                                   strip or (rule["flat"]["stride"] if draw.flat else rule["stride"]))],
               "elements": input_elements(program), "indices": None, "indirect": (buffers["arguments"][0], 0),
               "tables": tables, "heap": [], **program_states(program, len(targets), 0)}
        if strip:
            job |= {"indices": buffers["indices"][0], "index_format": strips["index_format"],
                    "strip_cut": strips["strip_cut"]}
        if precalc:
            return [*before, *lit.scene.target_steps(job, targets, self._layer_size())]
        if hazed:
            return [*before, *lit.scene.target_steps(job, targets, tuple(map(int, self._haze_sizes()[2])),
                                                     self._hazes()["depth"][1], rule["haze"]["depth"])]
        order = rule["order"]
        depth = lit.depth_copy(self.number, order["depth"]) if not (draw.layer or material) and (
            draw.over or order["over"][0] <= draw.sub <= order["over"][1]) else None
        return [*before, *lit.scene.drawn_steps(program, job, targets, depth)]

    def _flat(self, kind: tuple, layout) -> bytes:
        draw, held = self._current().get(kind), self.rule["flat"]["stretch"]
        if draw is None:
            return bytes(layout.byte_size)
        at = next(variable.byte_offset for variable in layout.variables if variable.name == held["scale"])
        return bytes(with_words(bytearray(draw.constant), layout, {held["member"]: flat_stretch(
            held, self.lit.scene.size, np.frombuffer(draw.constant, np.float32, 1, at)[0])}))

    def _down_target(self) -> tuple[int, int]:
        held, lit = self.rule["flat"]["down"], self.lit
        return lit.scaled_target(self.number, held["segment"], lit.phase_targets(self.number)[0][0], held["scale"])

    def _sampled(self) -> list[int]:
        self._sized()
        if not self._down:
            self._down = self._down_sample()
        return self._down

    def _down_sample(self) -> list[int]:
        lit, held = self.lit, self.rule["flat"]["down"]
        size = np.float32(lit.scene.size) * np.float32(held["scale"])
        words = held["words"] | {held["size"]: np.concatenate([size, np.float32(1) / size]).view(np.uint32)}
        return self._screen_steps(held, held["program"], words, defaultdict(lambda: lit.phase_targets(self.number)[0]),
                                  [self._down_target()], tuple(int(side * held["scale"]) for side in lit.scene.size))

    def _screen_steps(self, held: Mapping, name: str, words: Mapping, reads: Mapping[str, tuple],
                      targets: Sequence[tuple[int, int]], size: tuple[int, int], depth: int | None = None,
                      depth_format: int | None = None) -> list[int]:
        lit, device = self.lit, self.lit.device
        program, contracts = self.programs.graphics(held["target"], SystemProgram(held["pack"], name))
        tables = []
        for stage, contract in contracts.items():
            visibility = SHADER_VISIBILITY[stage]
            for resource in contract.resources:
                place = (resource.bind_point, resource.register_space, resource.bind_count)
                if resource.register_class == "s":
                    tables.append((RANGE_SAMPLER, *place, 0, visibility,
                                   ((0, *lit.samplers.states[resource.name].descriptor()),)))
                elif resource.register_class == "b":
                    layout = contract.buffer(resource.name)
                    tables.append((RANGE_CBV, *place, 0, visibility, ((0, device.buffer(bytes(with_words(
                        bytearray(layout.byte_size), layout, words)), 1)),)))
                else:
                    tables.append((RANGE_SRV, *place, VIEW_DIMENSIONS[resource.dimension], visibility,
                                   ((0, *reads[resource.name]),)))
        points = np.array(held["triangle"], np.float32)
        job = {"vertex_shader": bytes(program.shader("vertex").payload),
               "pixel_shader": bytes(program.shader("pixel").payload),
               "vertex_buffers": [(device.buffer(points.tobytes()), points[0].nbytes)],
               "elements": input_elements(program), "indices": None, "draw": (len(points), 1, 0, 0, 0),
               "tables": tables, "heap": [], **program_states(program, len(targets), 0)}
        return lit.scene.target_steps(job, targets, size, depth, depth_format)

    def _tables(self, kind: Kind, name: str, contracts: Mapping, buffers: dict, before: list[int],
                textures: Mapping[str, str], precalc: bool = False) -> list:
        draw = self._current()[kind]
        made = {} if draw.fluid is None else dict(draw.fluid[2])
        return self._bound(name, contracts, self.rule["bindings"], partial(self._buffer, kind, buffers, precalc),
                           partial(self._texture, kind, draw, buffers, before, textures, made), self._events)

    def _buffer(self, kind: Kind, buffers: dict, precalc: bool, resource, bound, layout) -> int | None:
        lit, rule, device = self.lit, self.rule, self.lit.device
        if bound in buffers and buffers[bound][1] == layout.byte_size:
            return buffers[bound][0]
        if bound == "words":
            return device.buffer(bytes(with_words(bytearray(layout.byte_size), layout,
                                                  rule["words"][resource.name])), 1)
        if bound == "zero":
            return device.buffer(bytes(layout.byte_size), 1)
        if bound == "dissolve":
            return device.buffer(self._dissolver(), 1)
        if bound == "flat":
            return device.following((id(self), kind, resource.name), partial(self._flat, kind, layout))
        if bound == "target":
            target = rule["flat"]["target"]
            return device.buffer(bytes(with_words(bytearray(layout.byte_size), layout, target["words"] | (
                sized_words([target["size"]], lit.scene.size)))), 1)
        if bound == "sky" or bound is None and lit.gives(resource.name):
            given = sized_words(rule["mesh"]["precalc"]["sized"].get(resource.name) if precalc else None,
                                self._layer_size())
            return device.following(
                (id(self), resource.name, layout.byte_size, layout.variables, *given.items()),
                partial(lit.engine_block, resource.name, layout, given))
        return None

    def _texture(self, kind: Kind, draw, buffers: dict, before: list[int], textures: Mapping[str, str],
                 made: Mapping[str, str], stage: str, resource, contract, bound):
        lit, rule, device, name = self.lit, self.rule, self.lit.device, resource.name
        if bound in ("columns", "user"):
            return (0, 0, lit.stride(resource, contract), buffers[bound][0]) if bound in buffers else None
        if bound == "cutouts":
            return (0, 0, lit.stride(resource, contract), device.buffer(draw.cutouts)) if draw.cutouts else None
        if bound == "lighting":
            self._lit()
            return 0, 0, lit.stride(resource, contract), self.results
        if bound == "scene":
            return 0, *lit.colour_copy(self.number, rule["order"]["copy"])
        if bound == "intermediate":
            return (0, *lit.scaled_target(*self._layer)) if kind.lit_target else self._entry(
                stage, resource, contract, before, Source("file", rule["mesh"]["precalc"]["white"]))
        if bound in ("engine", "catalog") and (read := engine_read(lit, bound, name)):
            return self._entry(stage, resource, contract, before, read)
        if name == rule["haze"]["read"] and draw.haze and not draw.layer:
            return 0, *self._hazes()["read"]
        if bound == "depth" or name in textures:
            return self._entry(stage, resource, contract, before,
                               Source("file", textures[name]) if name in textures else Source("depth"))
        if made.get(name) == "ramp":
            held = draw.fluid[0].rules["ramp"]
            return device.read(TEXTURE_2D, (0, held["format"], held["width"], 1, 1, 1, draw.fluid[0].ramp))
        if made.get(name) == "zero":
            form, width, height, texel = draw.fluid[0].zero
            return 0, form, device.zeros(form, (width, height), 0, width * height * texel)
        if name in made:
            return 0, *self._fluids[id(draw.fluid[0])][0].textures[made[name]]
        if bound == "sky":
            return lit.sky_entry(name)
        if bound == "dissolve":
            return self._entry(stage, resource, contract, before, Source("file", rule["dissolve"]["texture"]))
        if bound == "down":
            return 0, *self._down_target()
        return None if bound == "none" else UNGIVEN


__all__ = ["UNGIVEN", "EffectDraws", "EffectPhase", "Kind", "LitFrames", "SceneEffectSource", "SceneLitEffect",
           "engine_read", "gather_effects", "kinds_of", "lighting_dispatch", "sized_words"]
