"""See docs/internals/efx-motion.md, Drawing."""

from __future__ import annotations

import struct
from collections.abc import Callable, Mapping, Sequence
from functools import partial

from PySide6.QtCore import QT_TRANSLATE_NOOP

lazy from file_handlers.efx.motion.device import Device
lazy from file_handlers.efx.motion.draws import sort_priorities
from file_handlers.mesh.scene_effects import UNGIVEN, EffectPhase
lazy from file_handlers.mmtr.engine_buffers import with_words
lazy from file_handlers.mmtr.light_passes import Source
lazy from file_handlers.mmtr.material_preview import (
    _UAV_DIMENSIONS, RANGE_CBV, RANGE_SAMPLER, RANGE_SRV, RANGE_UAV, SHADER_VISIBILITY, VIEW_DIMENSIONS,
    MaterialPreviewError)
lazy from file_handlers.mmtr.mesh_draw import program_states
lazy from file_handlers.mmtr.mesh_render import DEPTH_VIEWS
lazy from file_handlers.mmtr.pretransform import SystemProgram
lazy from file_handlers.mmtr.resident import UNORDERED_ACCESS


class DeviceReplays:
    def _replay(self, number: int, draw) -> list:
        if id(draw.run) not in self._replays:
            self._replays[id(draw.run)] = [draw.run.replay(self._devices[number], draw.packed), 0, True]
        return self._replays[id(draw.run)]

    def _replayed(self, draw, after: Callable | None = None) -> bool:
        held = self._replays[id(draw.run)]
        replay, done, exact = held
        if draw.updates < done:
            replay.reset()
            done, exact = 0, True
        for inputs in draw.run.inputs[done:draw.updates]:
            replay.update(*inputs)
            if after is not None:
                after(replay)
        if replay.steps:
            scene = self.lit.device.scene
            scene.run(replay.steps, [])
            scene.release(sorted(set(replay.spent)))
            replay.steps, replay.spent = [], []
        if replay.screen is not None:
            exact = exact and draw.updates - done <= 1
            if exact and draw.updates > done:
                self._preparing[id(draw.run)] = None
            elif not exact:
                self.refuse(str(MaterialPreviewError(QT_TRANSLATE_NOOP(
                    "MaterialPreview", "Screen-space emitters spawn from each frame's scene; the Stage skipped frames "
                                       "of this effect, which REasy does not draw. Play it from the start."))))
        held[1:] = draw.updates, exact
        return exact

    def _screened(self, runs) -> None:
        self._preparing, self._prepares = {}, {}
        if not any(run.screen is not None for run in runs):
            return
        lit, rule, scene = self.lit, self.rule["events"], self.lit.device.scene
        if not lit.scene.uavs:
            lit.scene.uavs |= {name: scene.buffer(bytes(size), UNORDERED_ACCESS, 0)
                               for name, size in rule["buffers"].items()}
            pack, name, groups = rule["clear"]
            payload, contract = self.programs.get(self.rule["target"], SystemProgram(pack, name))
            tables = [(RANGE_UAV, resource.bind_point, resource.register_space, resource.bind_count,
                       _UAV_DIMENSIONS["buffer"], SHADER_VISIBILITY["compute"],
                       ((0, 0, 0, lit.scene.uavs[resource.name]),)) for resource in contract.resources]
            lit.scene.first.append(scene.dispatch({"compute_shader": payload, "tables": tables, "heap": [],
                                                   "groups": tuple(groups)}))
        lit.add((len(lit.catalog.passes) - 1, -1), self._prepared)

    def _prepared(self) -> list[int]:
        lit, rule, steps = self.lit, self.rule["events"], []
        camera = rule["camera"]
        for key in self._preparing:
            replay = self._replays[key][0]
            made = key, replay.turn, lit.scene.depth
            if made not in self._prepares:
                given = {name: lit.scene.uavs[held] for name, held in rule["read"].items()}
                self._prepares[made] = replay.prepare(given | {
                    rule["depth"]: (DEPTH_VIEWS[lit.scene.depth_format][1], lit.scene.depth),
                    camera: lambda layout: lit.device.following((id(self), camera, layout.byte_size, layout.variables),
                                                                partial(lit.engine_block, camera, layout))})
            steps.append(self._prepares[made])
        self._preparing.clear()
        return steps

    def _lighted(self, lighting: str, replay) -> None:
        payload, plan = self._plans[lighting]
        replay.steps.append(self.lit.device.scene.dispatch({
            "compute_shader": payload, "heap": [], **replay.lit,
            "tables": [(*head, ((*held, replay.bound[name]),) if name else held) for head, name, held in plan]}))

    def _plan(self, program: str, rule: dict) -> None:
        lit, device = self.lit, self.lit.device
        payload, contract = self.programs.get(rule["target"], SystemProgram(rule["pack"], program))
        plan, visibility = [], SHADER_VISIBILITY["compute"]
        for resource in contract.resources:
            register, name = resource.register_class, resource.name
            place = resource.bind_point, resource.register_space, resource.bind_count
            if name in rule["run"] and register == "b":
                plan.append(((RANGE_CBV, *place, 0, visibility), name, (0,)))
            elif name in rule["run"]:
                plan.append(((RANGE_SRV, *place, VIEW_DIMENSIONS["buffer"], visibility) if register == "t" else (
                    RANGE_UAV, *place, _UAV_DIMENSIONS["buffer"], visibility), name,
                    (0, 0, lit.stride(resource, contract))))
            elif register == "s" and name in lit.samplers.states:
                plan.append(((RANGE_SAMPLER, *place, 0, visibility), None,
                             ((0, *lit.samplers.states[name].descriptor()),)))
            elif register == "b" and (lit.gives(name) or name in rule["zero"] or name in rule["sky"]):
                layout = contract.buffer(name)
                plan.append(((RANGE_CBV, *place, 0, visibility), None, ((0, device.following(
                    (id(self), name, layout.byte_size, layout.variables), partial(lit.engine_block, name, layout))
                    if lit.gives(name) or name in rule["sky"] else device.buffer(bytes(layout.byte_size), 1)),)))
            elif register == "t" and name in rule["sky"]:
                sky = lit.sky_entry(name)
                plan.append(((RANGE_SRV, *place, VIEW_DIMENSIONS[resource.dimension], visibility), None,
                             () if sky is None else (sky,)))
            elif register == "t" and name in rule["none"]:
                plan.append(((RANGE_SRV, *place, VIEW_DIMENSIONS[
                    resource.dimension if resource.input_type == "texture" else "buffer"], visibility), None, ()))
            else:
                raise MaterialPreviewError(QT_TRANSLATE_NOOP(
                    "MaterialPreview", "The particle lighting program {name} binds {resource}, which REasy does "
                                       "not give."), {"name": program, "resource": name})
        self._plans[program] = payload, plan


class GpuEffectDraws(EffectPhase, DeviceReplays):
    def __init__(self, lit, effects: Sequence, programs, values, refuse: Callable[[str], None]):
        super().__init__(lit, effects, programs, values, refuse)
        self._replays: dict[int, list] = {}
        self._plans: dict[str, tuple] = {}
        self._sized: dict[tuple, int] = {}
        self._devices = [Device(effect.source.game, effect.source.resolve, resident=lit.device)
                         for effect in self.effects]
        self._screened([draw.run for effect in self.effects for frame in effect.source.gpu for draw in frame])
        for sub in sorted({sub for *_, sub in self.rule["gpu"]["subs"]}):
            lit.add(self.at, partial(self._frame, sub), segment=sub, keyed=True)

    def _current(self) -> dict[tuple, object]:
        now = tuple(self.values.now.get(effect.source.key, -1) for effect in self.effects)
        frames = [effect.source.gpu for effect in self.effects]
        return {(number, draw.track, draw.program, draw.textures, id(draw.run)): draw
                for number, frame in enumerate(now) if 0 <= frame < len(frames[number])
                for draw in frames[number][frame]}

    def _frame(self, sub: int) -> list[tuple[int, list[int]]]:
        if self._size != tuple(self.lit.scene.size):
            self._size, self._steps = tuple(self.lit.scene.size), {}
        made = []
        for kind, draw in self._current().items():
            if draw.sub != sub:
                continue
            try:
                if kind not in self._steps:
                    self._steps[kind] = self._made(kind, draw)
                if self._steps[kind] is not None and self._replayed(
                        draw, partial(self._lighted, draw.lighting) if draw.lighting else None):
                    made.append((draw, self._steps[kind]))
            except MaterialPreviewError as exc:
                self._steps[kind] = None
                self.refuse(str(exc))
        return list(zip(sort_priorities(self.rule, self.lit.scene.camera, [draw for draw, _ in made]),
                        [held for _, held in made]))

    def _bytes(self, kind: tuple, part: str) -> bytes:
        draw = self._current().get(kind)
        if part == "arguments":
            return struct.pack("<4I", 0, 0, 0, 0) if draw is None else struct.pack(
                "<4I", draw.vertices, draw.instances, 0, 0)
        return bytes(self._sized[kind]) if draw is None else draw.vs

    def _sorted(self, draw, before: list[int]) -> int:
        lit, device, rule = self.lit, self.lit.device, self.rule["gpu"]["sort"]
        replay, visibility = self._replays[id(draw.run)][0], SHADER_VISIBILITY["compute"]
        count = max(rule["least"], 1 << (max(draw.sort, 2) - 1).bit_length())
        entries = device.scene.buffer(bytes(count * rule["entry"]), UNORDERED_ACCESS, 0)
        passes = [(rule["initialize"], count // rule["group"], 0), (rule["bitonic"], count // rule["group"], 0)]
        for program, size, most, number in rule["merges"]:
            while size <= min(count, most):
                passes.append((program, max(count // size, 1), number))
                size, number = size * 2, number * 2
        for program, groups, number in passes:
            payload, contract = self.programs.get(self.rule["target"], SystemProgram(rule["pack"], program))
            tables = []
            for resource in contract.resources:
                name, place = resource.name, (resource.bind_point, resource.register_space, resource.bind_count)
                if name == rule["constant"]:
                    held = device.buffer(struct.pack("<4I", draw.sort, count, number, rule["flags"]), 1)
                    tables.append((RANGE_CBV, *place, 0, visibility, ((0, held),)))
                elif resource.register_class == "b" and lit.gives(name):
                    layout = contract.buffer(name)
                    held = device.following((id(self), name, layout.byte_size, layout.variables),
                                            partial(lit.engine_block, name, layout))
                    tables.append((RANGE_CBV, *place, 0, visibility, ((0, held),)))
                elif name == rule["entries"]:
                    tables.append((RANGE_UAV, *place, _UAV_DIMENSIONS["buffer"], visibility,
                                   ((0, 0, lit.stride(resource, contract), entries),)))
                elif name in rule["run"]:
                    tables.append((RANGE_SRV, *place, VIEW_DIMENSIONS["buffer"], visibility,
                                   ((0, 0, lit.stride(resource, contract), replay.buffers[rule["run"][name]]),)))
                else:
                    raise MaterialPreviewError(QT_TRANSLATE_NOOP(
                        "MaterialPreview", "The particle sort program {name} binds {resource}, which REasy does not "
                                           "give."), {"name": program, "resource": name})
            before.append(device.scene.dispatch({"compute_shader": payload, "heap": [], "groups": (groups, 1, 1),
                                                 "tables": tables}))
        return entries

    def _made(self, kind: tuple, draw) -> list[int]:
        lit, device = self.lit, self.lit.device
        self._replay(kind[0], draw)
        if draw.lighting and draw.lighting not in self._plans:
            self._plan(draw.lighting, self.rule[draw.family]["lighting"])
        self._sized[kind] = len(draw.vs)
        program, contracts = self.programs.graphics(self.rule["target"], SystemProgram(draw.pack, draw.program))
        buffers = {part: device.following((id(self), kind, part), partial(self._bytes, kind, part))
                   for part in ("vs", "arguments")}
        before: list[int] = []
        tables = self._tables(draw, contracts, buffers, before)
        given, spare = lit.phase_targets(self.number), lit.scene.scratch(self.forms)
        targets = [given[slot] if slot < len(given) and given[slot][0] == form else spare[slot]
                   for slot, form in enumerate(self.forms)]
        job = {"vertex_shader": bytes(program.shader("vertex").payload),
               "pixel_shader": bytes(program.shader("pixel").payload), "vertex_buffers": [],
               "elements": [], "indices": None, "indirect": (buffers["arguments"], 0),
               "tables": tables, "heap": [], **program_states(program, len(targets), 0)}
        return [*before, *lit.scene.drawn_steps(program, job, targets)]

    def _tables(self, draw, contracts, buffers: dict, before: list[int]) -> list:
        replay = self._replays[id(draw.run)][0]
        return self._bound(draw.program, contracts, self.rule[draw.family]["bindings"],
                           partial(self._buffer, draw, buffers, replay),
                           partial(self._texture, draw, dict(draw.textures), before, replay))

    def _buffer(self, draw, buffers: dict, replay, resource, bound, layout) -> int | None:
        lit, device, name = self.lit, self.lit.device, resource.name
        run = bound["run"] if isinstance(bound, dict) else None
        if bound == "vs" and len(draw.vs) == layout.byte_size:
            return buffers["vs"]
        if run is not None:
            return replay.buffers[run]
        if bound == "words":
            return device.buffer(bytes(with_words(bytearray(layout.byte_size), layout, self.rule["words"][name])), 1)
        if bound is None and lit.gives(name):
            return device.following((id(self), name, layout.byte_size, layout.variables),
                                    partial(lit.engine_block, name, layout))
        return None

    def _texture(self, draw, textures: Mapping[str, str], before: list[int], replay, stage: str, resource, contract,
                 bound):
        lit, name = self.lit, resource.name
        run = bound["run"] if isinstance(bound, dict) else None
        if run is not None:
            return 0, 0, lit.stride(resource, contract), replay.buffers[run]
        if bound == "depth" or name in textures:
            return self._entry(stage, resource, contract, before,
                               Source("depth") if bound == "depth" else Source("file", textures[name]))
        if bound == "table":
            return 0, 0, lit.stride(resource, contract), lit.device.buffer(dict(draw.tables)[name])
        if bound == "sort":
            return (0, 0, lit.stride(resource, contract), self._sorted(draw, before)) if draw.sort else None
        return None if bound == "none" else UNGIVEN


__all__ = ["DeviceReplays", "GpuEffectDraws"]
