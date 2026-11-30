"""See docs/internals/efx-motion.md, Mesh draws."""

from __future__ import annotations

import dataclasses
import struct
from collections import Counter
from collections.abc import Mapping, Sequence
from functools import partial
from itertools import accumulate

from PySide6.QtCore import QT_TRANSLATE_NOOP

lazy from file_handlers.mesh.material_resolver import surface_profile
from file_handlers.mesh.scene_effects import UNGIVEN, EffectPhase, LitFrames, engine_read, sized_words
from file_handlers.mesh.scene_gpu_effects import DeviceReplays
lazy from file_handlers.efx.motion.device import Device
lazy from file_handlers.efx.motion.draws import mesh_priorities, sort_priorities
lazy import numpy as np
lazy from file_handlers.mmtr.draw_rules import MESH_COMPONENT, drawing_rules
lazy from file_handlers.mmtr.light_passes import Source
lazy from file_handlers.mmtr.material_preview import MaterialPreviewError
lazy from file_handlers.mmtr.mesh_draw import MeshBuffer, SubmeshRange, program_states, submesh_geometry
lazy from file_handlers.mmtr.mmtr_file import parse_drawn_master
lazy from file_handlers.mmtr.pretransform import (
    CHAIN_BUFFERS, Deformation, Destination, chain_level, constant_buffer, pretransform_catalog_for)
lazy from file_handlers.mmtr.pretransform_passes import ChainPasses, check_threads, dispatch_compute, written_entry
lazy from file_handlers.mmtr.profiles.base import mmtr_profile_for_game
lazy from file_handlers.mmtr.surface_meaning import GBUFFER_PURPOSE
lazy from file_handlers.sdf.dxc import disassemble_dxil
lazy from file_handlers.sdf.dxil_reach import constant_reads, texture_reach
lazy from utils.hash_util import murmur3_hash_ascii


def mesh_kinds(draws: Sequence) -> dict[tuple, object]:
    seen, out = Counter(), {}
    for draw in draws:
        kind = draw.track, draw.mesh, draw.material, draw.program, draw.part, draw.count, draw.textures
        out[*kind, seen[kind]] = draw
        seen[kind] += 1
    return out


def master_document(lit, masters: dict, path: str):
    if path not in masters:
        data = lit.scene.load_file(path)
        if data is None:
            raise MaterialPreviewError(QT_TRANSLATE_NOOP(
                "MaterialPreview", "The material master {path} was not found."), {"path": path})
        masters[path] = parse_drawn_master(data, lit.scene.profile.game, path)
    return masters[path]


def master_program(document, target: int, name: str, path: str) -> tuple:
    found = document.sdf.targets[target].program_indices.get(name, ())
    if len(found) != 1:
        raise MaterialPreviewError(QT_TRANSLATE_NOOP(
            "MaterialPreview", "The material master {path} has no program {name}."), {"path": path, "name": name})
    program = document.sdf.targets[target].programs[found[0]]
    return program, {shader.role: document.profile.shader_graph_profile.shader_contract(document, program, shader.role)
                     for shader in program.shaders if shader.present}


def material_surface(source, path: str, rows: tuple, files: dict):
    mdf = source.resource(path)
    if mdf is None or not mdf.materials:
        return None
    held = dict(rows)
    surface = surface_profile(mdf.materials[0], mdf.file_version)
    surface = dataclasses.replace(surface, textures=tuple(texture if texture.locked else dataclasses.replace(
        texture, texture_path=held.get(murmur3_hash_ascii(texture.texture_type) & 0xFFFFFFFF, texture.texture_path))
        for texture in surface.textures))
    for read in (surface.mmtr_path, *(texture.texture_path for texture in surface.textures)):
        if read not in files and (found := source.resolve(read)) is not None:
            files[read] = found[1]
    return surface


def mesh_surface(source, draw, files: dict) -> tuple | str:
    mesh, surface = source.resource(draw.mesh), material_surface(source, draw.material, draw.textures, files)
    if mesh is None or surface is None:
        return str(MaterialPreviewError(QT_TRANSLATE_NOOP(
            "MaterialPreview", "The effect mesh {path} or its material was not found."), {"path": draw.mesh}))
    precalc = source.rule["mesh"]["precalc"]
    chains = pretransform_catalog_for(mmtr_profile_for_game(source.game)) if mesh.header.normal_recalc_offset else None
    for path in (precalc["white"], precalc["black"], *((chains.calculate.file, chains.write.file) if chains else ())):
        if path not in files and (found := source.resolve(path)) is not None:
            files[path] = found[1]
    return mesh, surface


class MeshEffectDraws(EffectPhase, LitFrames, DeviceReplays):
    def __init__(self, lit, effects: Sequence, programs, values, refuse):
        super().__init__(lit, effects, programs, values, refuse)
        rule, number = self.rule, self.number
        self.record = rule["lighting"]["compute"]["record"]
        self.capacity = sum(max((sum(len(lights) for lights in {draw.track: draw.lights for draw in frame
                                                                if draw.lights}.values())
                                 for frame in effect.source.meshes), default=0) for effect in self.effects)
        self._lighting: list[int] | None = None
        self._temporal = [any(draw.temporal is not None for frame in effect.source.meshes for draw in frame)
                          for effect in self.effects]
        self._feeds: dict[tuple, tuple] = {}
        self._born: set[tuple] = set()
        self._last: dict[int, int] = {}
        self._now: tuple | None = None
        self._masters: dict[str, object] = {}
        self._reaches: dict[tuple, list[tuple]] = {}
        self._passes: dict[tuple, list[int] | None] = {}
        self._computes: dict[tuple, tuple[dict, int, int]] = {}
        self._chains: ChainPasses | None = None
        self._shown: dict[tuple, int] = {}
        self._replays: dict[int, list] = {}
        self._plans: dict[str, tuple] = {}
        self._trails: dict[tuple, dict] = {}
        self._devices = [Device(effect.source.game, effect.source.resolve, resident=lit.device)
                         for effect in self.effects]
        self._screened([draw.run for effect in self.effects for frame in effect.source.meshes for draw in frame
                        if draw.run is not None])
        segments, order = rule["mesh"]["segments"]["transparent"], rule["order"]
        self._first = min(map(int, segments))
        lit.colour_copy(number, order["copy"])
        lit.depth_copy(number, order["depth"])
        for stage, phase in segments.items():
            lit.add(self.at, partial(self._frame, phase, int(stage)), segment=int(stage), keyed=True)
        lit.add(self.at, self._written, segment=order["written"])
        if any(draw.precalc is not None for effect in self.effects for frame in effect.source.meshes for draw in frame):
            self._target()
            lit.add(self.at, self._precalcs, segment=order["precalc"][0], keyed=True)
        lit.add_start(partial(self._frame, GBUFFER_PURPOSE, None), keyed=True)

    def _current(self) -> dict[tuple, object]:
        now = tuple(self.values.now.get(effect.source.key, -1) for effect in self.effects)
        if self._now is None or self._now[0] != now:
            self._now = self._gathered(now)
        return self._now[1]

    def _gathered(self, now: tuple) -> tuple:
        frames = [effect.source.meshes for effect in self.effects]
        drawn = {(number, *kind): draw for number, frame in enumerate(now) for kind, draw in mesh_kinds(
            frames[number][frame] if 0 <= frame < len(frames[number]) else ()).items()}
        held = {(key[0], draw.track): draw for key, draw in drawn.items() if draw.lights}
        starts = dict(zip(held, accumulate((len(draw.lights) // self.record for draw in held.values()), initial=0)))
        feeds = []
        for key, draw in held.items():
            if draw.temporal is not None:
                entries = np.frombuffer(draw.temporal[4], np.uint32)
                feeds.append(((key[0], draw.temporal[0]), draw.temporal[1], draw.temporal[3], np.where(
                    entries == 0xFFFFFFFF, entries, entries + starts[key]).astype(np.uint32).tobytes()))
        return now, drawn, starts, b"".join(draw.lights for draw in held.values()), feeds

    def _sized(self) -> None:
        if self._size != tuple(self.lit.scene.size):
            self._size, self._steps, self._passes = tuple(self.lit.scene.size), {}, {}

    def _frame(self, phase: str, stage: int | None) -> list[tuple[int, list[int]]]:
        self._sized()
        made = []
        for kind, draw in self._current().items():
            if draw.phase != phase:
                continue
            if kind not in self._steps:
                try:
                    self._steps[kind] = self._made(kind)
                except MaterialPreviewError as exc:
                    self._steps[kind] = None
                    self.refuse(str(exc))
            if stage is not None and draw.stage != stage or self._read(kind, draw):
                continue
            if draw.run is not None and self._steps[kind] and not self._replayed(
                    draw, partial(self._lighted, draw.lighting) if draw.lighting else None):
                continue
            frame = self._now[0][kind[0]]
            made.append((draw, list((self._steps[kind] or {}).get((draw.ring, draw.ring >= 0 and (
                draw.previous or self._shown.get(kind) != frame - 1)), ()))))
            if draw.ring >= 0:
                self._shown[kind] = frame
        steps = list(zip(mesh_priorities(self.rule, self.lit.scene.camera, [draw for draw, _ in made]),
                         [held for _, held in made]))
        if stage == self._first and self._now[3] and any(
                draw.phase == phase and self._steps.get(kind) for kind, draw in self._now[1].items()):
            try:
                steps.insert(0, (-1, self._lighting_frame()))
            except MaterialPreviewError as exc:
                self.refuse(str(exc))
                return []
        return steps

    def _written(self) -> list[int]:
        return [step for kind, draw in self._current().items() if draw.prepass and draw.phase != GBUFFER_PURPOSE
                and self._steps.get(kind) and not self._read(kind, draw) for step in self._pass(kind, "prepass")]

    def _precalcs(self) -> list[tuple[int, list[int]]]:
        self._sized()
        made = [(dataclasses.replace(draw, bias=0.0, front=False), self._pass(kind, "precalc"))
                for kind, draw in self._current().items() if draw.precalc]
        return list(zip(sort_priorities(self.rule, self.lit.scene.camera, [draw for draw, _ in made]),
                        [steps for _, steps in made]))

    def _pass(self, kind: tuple, which: str) -> list[int]:
        if (kind, which) not in self._passes:
            try:
                self._passes[kind, which] = self._made(kind, which)[-1, False]
            except MaterialPreviewError as exc:
                self._passes[kind, which] = None
                self.refuse(str(exc))
        return self._passes[kind, which] or []

    def _target_size(self) -> tuple[int, int]:
        rule = self.rule["mesh"]["precalc"]
        scale = rule["scales"][rule["resolution"]]
        return int(self.lit.scene.size[0] * scale), int(self.lit.scene.size[1] * scale)

    def _target(self) -> tuple[int, int]:
        rule = self.rule["mesh"]["precalc"]
        return self.lit.scaled_target(self.number, self.rule["order"]["cleared"], rule["format"],
                                      rule["scales"][rule["resolution"]])

    def _read(self, kind: tuple, draw) -> bool:
        read = next((name for name, reach in self._reaches.get(kind, ()) if reach.reached(partial(self._word, draw))),
                    None)
        if read is not None:
            self.refuse(str(MaterialPreviewError(QT_TRANSLATE_NOOP(
                "MaterialPreview", "The effect program {name} reads {texture}, which REasy does not give."),
                {"name": draw.program, "texture": read})))
        return read is not None

    def _word(self, draw, buffer: str, offset: int) -> bytes | None:
        bound = self.rule["mesh"]["bindings"].get(buffer)
        return getattr(draw, bound)[offset:offset + 4].ljust(4, b"\0") if bound in ("world", "constant", "user") \
            else None

    def _bytes(self, kind: tuple, part: str, size: int) -> bytes:
        draw, still = self._current().get(kind), self.rule["mesh"]["precalc"]["still"]
        data = b"" if draw is None else (draw.world[:still] * 2 if part == "still" else getattr(draw, part))[:size]
        if part == "constant" and draw is not None and draw.lights:
            at, held = self.rule["mesh"]["light_index"][0], bytearray(data)
            struct.pack_into("<I", held, at, struct.unpack_from("<I", held, at)[0] + self._now[2][kind[0], draw.track])
            data = bytes(held)
        return data + bytes(size - len(data))

    def _made(self, kind: tuple, which: str = "") -> dict[tuple[int, bool], list[int]]:
        lit, draw = self.lit, self._current()[kind]
        name = getattr(draw, which) if which else draw.program
        held = self.effects[kind[0]].meshes[draw.mesh, draw.material, draw.textures]
        if isinstance(held, str):
            raise MaterialPreviewError(held)
        mesh, surface = held
        document = master_document(lit, self._masters, surface.mmtr_path)
        program, contracts = master_program(document, lit.scene.shader_target, name, surface.mmtr_path)
        arguments = None if draw.run is None else self._arguments(kind, draw, program, contracts)
        if draw.lighting and draw.lighting not in self._plans:
            self._plan(draw.lighting, self.rule["gpu"]["lighting"])
        groups = mesh.meshes[0].lods[0].mesh_groups
        if not 0 <= draw.part < len(groups):
            return {(-1, False): []}
        before: list[int] = []
        tables = self._tables(kind, draw, name, which, {texture.texture_type: texture.texture_path
                                                        for texture in surface.textures}, contracts, before)
        if not which:
            self._reaches[kind] = [(resource.name, reach) for role, contract in contracts.items()
                                   for resource in contract.resources
                                   if self.rule["mesh"]["bindings"].get(resource.name) == "ibl"
                                   and (reach := texture_reach(disassemble_dxil(bytes(program.shader(role).payload)),
                                                               resource.name)) is not None]
        order = self.rule["order"]
        depth = lit.depth_copy(self.number, order["depth"]) if which == "prepass" or not which and \
            draw.phase != GBUFFER_PURPOSE and order["over"][0] <= draw.stage <= order["over"][1] else None
        if which:
            targets = [self._target()] if which == "precalc" else []
        elif draw.phase == GBUFFER_PURPOSE:
            targets = lit.scene.gbuffer_targets()
        else:
            given, spare = lit.phase_targets(self.number), lit.scene.scratch(self.forms)
            targets = [given[slot] if slot < len(given) and given[slot][0] == form else spare[slot]
                       for slot, form in enumerate(self.forms)]
        stencil = self.rule["mesh"]["stencils"][draw.phase]
        if stencil == "mesh":
            stencil = drawing_rules(lit.scene.profile).stencil_reference(
                MESH_COMPONENT, frozendict(), ((surface.material_flags, surface.flag_version),))
        computes, destination, count = self._computed(kind, mesh, document, surface.mmtr_path) \
            if draw.ring >= 0 and not which else ({(-1, False): []}, None, 0)
        drawn, trailed = {}, draw.run is not None and self.rule["gpu_mesh"]["trail"] in draw.run.mesh["fields"]
        for ring in {ring for ring, _previous in computes}:
            drawn[ring] = []
            for at, submesh in enumerate(groups[draw.part].submeshes[:1] if trailed else groups[draw.part].submeshes):
                held = MeshBuffer.from_payload(mesh.mesh_buffer.buffer_payloads[submesh.buffer_index])
                geometry = self._trailed(draw, name, held, program, contracts) if trailed else submesh_geometry(
                    program, contracts["vertex"], held, SubmeshRange.from_submesh(submesh) if arguments is None else
                    SubmeshRange(0, len(held.indices) // (4 if held.wide else 2), 0),
                    None if destination is None else Destination(count, bool(ring), True))
                job = lit.device.held({"vertex_shader": bytes(program.shader("vertex").payload),
                                       "pixel_shader": bytes(program.shader("pixel").payload) if "pixel" in contracts
                                       else b"", "tables": tables, "heap": [], **geometry,
                                       "vertex_buffers": [(destination, *entry[1:]) if entry[0] is None else entry
                                                          for entry in geometry["vertex_buffers"]],
                                       **program_states(program, len(targets), stencil),
                                       "draw": (geometry["draw"][0], draw.count, *geometry["draw"][2:])} | (
                    {} if arguments is None else {"indirect": (arguments[0], arguments[1] + at * arguments[2])}))
                drawn[ring] += lit.scene.target_steps(job, targets, self._target_size()) if which == "precalc" else \
                    lit.scene.drawn_steps(program, job, targets, depth)
        return {key: [*before, *steps, *drawn[key[0]]] for key, steps in computes.items()}

    def _arguments(self, kind: tuple, draw, program, contracts: Mapping) -> tuple[int, int, int]:
        rule, replay = self.rule["gpu_mesh"], self._replay(kind[0], draw)[0]
        (name, most, size), (block, members) = next(held for item, held in rule["arguments"].items()
                                                    if item in draw.packed.fields), rule["unwritten"]
        read = [variable.name for role, contract in contracts.items()
                if any(resource.name == block for resource in contract.resources)
                for variable in contract.buffer(block).variables if variable.name in members and variable.byte_offset
                in constant_reads(disassemble_dxil(bytes(program.shader(role).payload)), block)]
        if read:
            raise MaterialPreviewError(QT_TRANSLATE_NOOP(
                "MaterialPreview", "The effect program {name} reads {member}, which the game leaves unwritten for GPU "
                                   "meshes."), {"name": draw.program, "member": read[0]})
        return replay.buffers[name], (draw.part * replay.mesh["fields"][most] if most else draw.root) * size, size

    def _trailed(self, draw, name: str, held: MeshBuffer, program, contracts: Mapping) -> dict:
        key = id(draw.run), name
        if key not in self._trails:
            fields, replay = draw.run.mesh["fields"], self._replays[id(draw.run)][0]
            output = replay.buffers[self.rule["gpu_mesh"]["output"]]
            geometry = submesh_geometry(program, contracts["vertex"], MeshBuffer(
                {kind: (output, stride, offset) for kind, (offset, stride) in fields["@streams"].items()},
                fields["@count"], held.indices, held.wide), SubmeshRange(
                0, len(held.indices) // (4 if held.wide else 2), 0))
            self._trails[key] = geometry | {"vertex_buffers": [
                (self.lit.device.buffer(entry[0], 1), *entry[1:]) if isinstance(entry[0], bytes) else entry
                for entry in geometry["vertex_buffers"]]}
        return self._trails[key]

    def _computed(self, kind: tuple, mesh, document, path: str) -> tuple[dict, int, int]:
        if kind in self._computes:
            return self._computes[kind]
        lit, rule = self.lit, self.rule["mesh"]["normals"]
        catalog = pretransform_catalog_for(lit.scene.profile)
        level = chain_level(mesh, 0, catalog)
        target = document.sdf.targets[lit.scene.shader_target]
        found = target.program_indices.get(rule["program"], ())
        program = target.programs[found[0]] if len(found) == 1 else None
        if program is None or program.shader("compute") is None:
            raise MaterialPreviewError(QT_TRANSLATE_NOOP(
                "MaterialPreview", "The material master {path} has no program {name}."),
                {"path": path, "name": rule["program"]})
        if level is None or level.skinned or any(submesh.reserve for group in mesh.meshes[0].lods[0].mesh_groups
                                                 for submesh in group.submeshes):
            raise MaterialPreviewError(QT_TRANSLATE_NOOP(
                "MaterialPreview", "The game recomputes the normals of the effect mesh {path} with a program REasy "
                                   "does not run."), {"path": self._current()[kind].mesh})
        contract = document.profile.shader_graph_profile.shader_contract(document, program, "compute")
        check_threads(contract, rule["program"])
        if self._chains is None:
            self._chains = ChainPasses(lit.device, lit.scene.profile, lit.scene.load_file)
        chains, owner, enabled = self._chains, len(self._computes), frozenset(item.group for item in level.submeshes)
        shader, made = bytes(program.shader("compute").payload), {}
        for ring in range(rule["ring"]):
            skins: list[int] = []
            skin = partial(self._skin, kind, shader, contract, owner, False, skins)
            deformation = Deformation(level, catalog, enabled, swapped=bool(ring), master=rule["program"])
            if ring:
                steps = chains.made(owner, deformation, skin)
            else:
                chains.add(owner, deformation, skin, lambda _contract, _resource: None)
                steps = chains.steps(owner)
            fills = [self._skin(kind, shader, contract, owner, True, [], step, chains.held(owner)) for step in
                     Deformation(level, catalog, enabled, swapped=not ring, master=rule["program"]).steps()
                     if step.material is not None]
            at = steps.index(skins[-1]) + 1
            made[ring, False], made[ring, True] = steps, [*steps[:at], *fills, *steps[at:]]
        self._computes[kind] = made, chains.destination(owner), level.vertex_count
        return self._computes[kind]

    def _skin(self, kind: tuple, shader: bytes, contract, owner: int, previous: bool, skins: list[int], step,
              held: Mapping[str, int]) -> int:
        constants = self._chains.constants(owner, step) | {"cBuildPrev": np.array([previous], "<u4")}
        tables = self._tables(kind, self._current()[kind], step.program, "normals", {}, {"compute": contract}, [],
                              (step, held, constants))
        skins.append(dispatch_compute(self.lit.device.scene, shader, tables, (step.groups, 1, 1), step.program))
        return skins[-1]

    def _tables(self, kind: tuple, draw, program: str, which: str, textures: Mapping[str, str], contracts: Mapping,
                before: list[int], chain: tuple | None = None) -> list:
        mesh = self.rule["mesh"]
        bindings = mesh["bindings"] | {"precalc": mesh["precalc"]["bindings"],
                                       "normals": mesh["normals"]["bindings"]}.get(which, {})
        return self._bound(program, contracts, bindings, partial(self._buffer, kind, draw, which == "precalc", chain),
                           partial(self._texture, kind, draw, textures, before, chain), partial(self._stored, chain))

    def _buffer(self, kind: tuple, draw, own: bool, chain: tuple | None, resource, bound, layout) -> int | None:
        lit, device, mesh, name = self.lit, self.lit.device, self.rule["mesh"], resource.name
        if draw.run is not None and bound == "world":
            return None
        if chain is not None and name in CHAIN_BUFFERS:
            return device.buffer(constant_buffer(layout, chain[2]))
        if bound in ("world", "constant", "user", "still", "template"):
            return device.following((id(self), kind, bound, layout.byte_size),
                                    partial(self._bytes, kind, bound, layout.byte_size))
        if bound == "zero":
            return device.following((id(self), name, layout.byte_size), partial(bytes, layout.byte_size))
        if bound in ("root", "submesh"):
            value = draw.root if bound == "root" else (chain[0].material << mesh["normals"]["root"]) + draw.slot
            return device.following((id(self), name, value, layout.byte_size),
                                    partial(int.to_bytes, value, layout.byte_size, "little"))
        if bound == "sky" or bound is None and lit.gives(name):
            given = sized_words(mesh["precalc"]["sized"].get(name) if own else None, self._target_size())
            return device.following((id(self), name, layout.byte_size, layout.variables, *given.items()),
                                    partial(lit.engine_block, name, layout, given))
        return None

    def _texture(self, kind: tuple, draw, textures: Mapping[str, str], before: list[int], chain: tuple | None,
                 stage: str, resource, contract, bound):
        lit, name, precalc = self.lit, resource.name, self.rule["mesh"]["precalc"]
        files = {"intermediate": precalc["white"], "black": precalc["black"]}
        if chain is not None and name in chain[0].buffers:
            return 0, 0, 0, chain[1][chain[0].buffers[name]]
        if draw.run is not None and bound in ("rows", "world", "user", "offsets") and (
                name in self._replays[id(draw.run)][0].buffers):
            return 0, 0, lit.stride(resource, contract), self._replays[id(draw.run)][0].buffers[name]
        if bound in ("rows", "world", "user", "offsets"):
            size = len(getattr(draw, bound))
            return (0, 0, lit.stride(resource, contract), lit.device.following(
                (id(self), kind, bound), partial(self._bytes, kind, bound, size))) if size else None
        if draw.run is not None and isinstance(bound, dict):
            return 0, 0, lit.stride(resource, contract), self._replays[id(draw.run)][0].buffers[bound["run"]]
        if bound == "lighting":
            self._lit()
            return 0, 0, lit.stride(resource, contract), self.results
        if bound == "copy":
            return 0, *lit.colour_copy(self.number, self.rule["order"]["copy"])
        if bound in ("engine", "catalog") and (read := engine_read(lit, bound, name)):
            return self._entry(stage, resource, contract, before, read)
        if bound == "intermediate" and draw.precalc is not None:
            return 0, *self._target()
        if bound == "depth" or bound in files or name in textures:
            return self._entry(stage, resource, contract, before, Source("depth") if bound == "depth" else
                               Source("file", files.get(bound) or textures[name]))
        if bound == "sky":
            return lit.sky_entry(name)
        return None if bound in ("none", "ibl") else UNGIVEN

    def _stored(self, chain: tuple | None, resource) -> tuple | None:
        return (written_entry(resource, *chain[:2]),) if chain is not None else self._events(resource)


__all__ = ["MeshEffectDraws", "master_document", "master_program", "material_surface", "mesh_kinds",
           "mesh_surface"]
