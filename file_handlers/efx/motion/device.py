"""See docs/internals/efx-motion.md, GPU particles."""

from __future__ import annotations

import functools
import math
import struct
import threading

import numpy as np

lazy from file_handlers.engine_math import crt
lazy from file_handlers.mmtr.engine_buffers import camera_key, laid_out, scene_values
lazy from file_handlers.mmtr.material_preview import (
    _RASTERIZER, _TRIANGLE_LIST, _UNBLENDED, RANGE_CBV, RANGE_SAMPLER, RANGE_SRV, RANGE_UAV, SHADER_VISIBILITY,
    VIEW_DIMENSIONS)
lazy from file_handlers.mmtr.pretransform import SystemProgram
lazy from file_handlers.mmtr.pretransform_passes import SystemPrograms
lazy from file_handlers.mmtr.profiles.base import mmtr_profile_for_game
lazy from file_handlers.mmtr.resident import BUFFER, DEPTH_STENCIL, RENDER_TARGET, UNORDERED_ACCESS, Resident
lazy from file_handlers.mmtr.sampler_states import sampler_catalog_for
lazy from file_handlers.sdf.hlsl import compile_hlsl_source
lazy from file_handlers.tex.dxgi import DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32G32B32_FLOAT
lazy from file_handlers.tex.tex_file import TexFile
lazy from utils.resource_file_utils import resource_version_from_path

from ..playback.generator import truncated

MASK, CHUNK = 0xFFFFFFFF, 64
WORLD_DEPTH = {"vs_5_0": "cbuffer View : register(b0) { row_major float4x4 view_projection; };\n"
                         "float4 main(float3 position : POSITION) : SV_Position\n"
                         "{ return mul(float4(position, 1.0), view_projection); }\n",
               "ps_5_0": "float main(float4 position : SV_Position) : SV_Target { return position.z; }\n"}
NEAREST = (1, 1, 5, 0, 0xFF, 0xFF, (1, 1, 1, 8), (1, 1, 1, 8), 0)
DRAWS: dict[tuple, list[int]] = {}
DRAWING = threading.Lock()


@functools.cache
def world_program(target: str) -> bytes:
    return bytes(compile_hlsl_source(WORLD_DEPTH[target], entry_point="main", target=target))


def drawn(rule: dict) -> int:
    (a, b, c, d), wide = rule["turns"], (1 << 64) - 1

    def rol(value: int, by: int) -> int:
        return (value << by | value >> 64 - by) & wide
    with DRAWING:
        low, high = held = DRAWS.setdefault((*rule["turns"], *rule["state"]), list(rule["state"]))
        value, high = (rol(low + high & wide, a) + low) & MASK, high ^ low
        held[:] = rol(low, b) ^ high ^ high << c & wide, rol(high, d)
    return value


def resolved(resolve, path: str) -> bytes | None:
    found = resolve(path)
    return None if found is None else found[1]


class Device:
    def __init__(self, game: str, resolve, resident=None):
        self.game, self.resolve, self.resident, self.textures, self.files = game, resolve, resident, {}, {}

    @functools.cached_property
    def made(self) -> tuple:
        return self.resident or Resident(True), Programs(self.game, functools.partial(resolved, self.resolve)), {}

    def file(self, path: str) -> tuple[str, bytes] | None:
        if path not in self.files:
            self.files[path] = self.resolve(path)
        return self.files[path]

    def load(self, path: str) -> bytes | None:
        return resolved(self.file, path)

    def texture(self, path: str) -> tuple | None:
        if path not in self.textures:
            found, read = self.file(path), TexFile()
            version = None if found is None else resource_version_from_path(found[0], "tex")
            self.textures[path] = (read.header.format, (read.header.width, read.header.height, read.header.depth),
                                   read.read_mip_level(0)) if version is not None and read.read(found[1], version) \
                else None
        return self.textures[path]

    def size(self, path: str) -> tuple[int, int]:
        held = self.texture(path)
        return (0, 0) if held is None else held[1][:2]

    def missing(self, packed) -> list[str]:
        rules = packed.rules["device"]
        needed = [rules["pack"], *(spec["pack"] for name, spec in (rules["ribbons"] | rules["meshes"]).items()
                                   if name in packed.fields)] + [
            rules[name]["pack"] for name in ("terrain", "depth", "screen") if rules[name]["item"] in packed.fields] + [
            rules["contour"]["skinning"]["pack"]] * (rules["contour"]["item"] in packed.fields)
        if packed.field is not None:
            spec, path = rules["fields"][packed.field[0]], packed.field[1]
            needed += [spec["pack"], spec["default"], *[path] * ("texture" in spec)]
        return [*packed.unfound, *(path for path in needed if self.file(path) is None)]

    def run(self, packed, shots: bool = True) -> Run:
        rules = packed.rules["device"]
        resident, programs, views = self.made

        def view(path):
            if path not in views:
                form, size, texels = self.texture(path)
                views[path] = form, resident.texture(form, size, 0, texels)
            return views[path]
        aligned = -(-packed.capacity // rules["group"]) * rules["group"]
        extend, particles = packed.extension(aligned)
        skipped = {name for name, items in rules["gated"].items() if not set(items) & set(packed.fields)}
        field = None
        if packed.field is not None:
            spec, path = rules["fields"][packed.field[0]], packed.field[1]
            held = {name: view(spec["default"]) for name in spec["globals"]}
            field = spec | {"views": held | ({spec["texture"]: view(path)} if "texture" in spec else {})}
        rule = rules["collider"]
        collider = rule["programs"][packed.fields[rule["item"]][rule["by"]]] if rule["item"] in packed.fields else None
        rule, height, owner = rules["terrain"], packed.world, packed.rules["field"]["item"]
        if rule["item"] in packed.fields and height is not None and height not in views:
            words = bytearray(rule["size"])
            for at, value in [*rule["words"], [rule["height"], height]]:
                struct.pack_into("<f", words, at, value)
            name, size = rule["sectors"]
            views[height] = {rule["constants"]: resident.scene.buffer(bytes(words), 0, 1),
                             name: resident.scene.buffer(bytes(size), 0, 0)} | {
                name: (form, resident.texture(form, (1, 1), 0, struct.pack(f"<{len(texel)}f", *texel)))
                for name, form, texel in rule["textures"]}
        coprocessors = [field if name == owner else {
            "programs": rule["programs"][height is not None], "pack": rule["pack"],
            "views": {} if height is None else views[height]} for name in packed.fields
            if name == rule["item"] or field is not None and name == owner]
        rule = rules["depth"]
        program = rule["programs"][packed.fields[rule["item"]][rule["by"]]] if rule["item"] in packed.fields else None
        depth = None if program is None or packed.view is None else (program, self.seen(rule, program, packed))

        def sized(spec: dict, fields: dict) -> dict:
            return {**spec, "fields": fields, "sizes": {
                name: -(-math.prod(fields[count] for count in counts) * (aligned if scaled else 1)
                        // rules["group"]) * rules["group"] * size
                for name, (counts, size, scaled) in spec["buffers"].items()} | {
                name: -(-len(fields[key]) // rules["group"]) * rules["group"] for name, key in spec["data"].items()
                if name not in spec["buffers"]}}
        ribbon = next((sized(spec, packed.fields[kind]) | {"count": packed.fields[kind][spec["per"]]}
                       for kind, spec in rules["ribbons"].items() if kind in packed.fields), None)
        mesh = next((sized(spec, packed.fields[kind]) for kind, spec in rules["meshes"].items()
                     if kind in packed.fields), None)
        rule = rules["screen"]
        screen = rule | {"mask": packed.fields[rule["item"]][rule["by"]]} if rule["item"] in packed.fields else None
        return Run(resident.scene, programs, rules, packed.capacity, extend, particles, packed.unified,
                   skipped, field, collider, shots, ribbon, mesh, coprocessors, depth, self.contour(packed, view),
                   screen)

    def node(self, chain) -> NodeRun:
        return NodeRun(self.made[0].scene, self.made[1], chain)

    def contour(self, packed, view) -> dict | None:
        held, rule = packed.contoured, packed.rules["device"]["contour"]
        if held is None:
            return None
        fields = packed.fields[rule["item"]]
        pick = {"MeshContourEmissionMaskUVs": fields[rule["sets"][1]] & 1,
                "TriangleAreas": fields[rule["geometry"]["item"]] & 1}
        return {"emit": held.emit, "mesh": held.mesh, "rule": rule,
                "areas": held.areas(fields) if pick["TriangleAreas"] else 0,
                "views": {name: store if isinstance(store, str) else store[pick[name]]
                          for name, store in rule["views"].items()},
                "map": view(fields[rule["mask"][1]]) if held.masked else None}

    def seen(self, rule: dict, program: str, packed) -> dict:
        resident, programs, views = self.made
        camera, scene = packed.view, resident.scene
        key = (rule["item"], packed.world, packed.solid, camera_key(camera))
        if key in views:
            return views[key]
        (name, form, depth_form), (stencil, stencil_form, texel) = rule["depth"], rule["stencil"]
        values, (width, height), far = scene_values(camera), camera.size, camera.far
        view = np.asarray(camera.view, np.float64).reshape(3, 4)
        x, _, z = -view[:, :3].T @ view[:, 3]
        corners = [np.frombuffer(packed.solid.corners(), np.float32).reshape(-1, 3)] if packed.solid else []
        if packed.world is not None:
            (a, b), (c, d), h = (x - far, x + far), (z - far, z + far), packed.world
            corners.append(np.array([[a, h, c], [b, h, c], [b, h, d], [a, h, c], [b, h, d], [a, h, d]], np.float32))
        target = resident.texture(form, (width, height), RENDER_TARGET)
        steps = [scene.clear(form, target)]
        if corners:
            whole = np.concatenate(corners)
            zbuffer = resident.texture(depth_form, (width, height), DEPTH_STENCIL)
            placed = scene.buffer(np.asarray(values["viewProjMat"], np.float32).tobytes(), 0, 1)
            steps += [scene.clear(depth_form, zbuffer), scene.draw({
                "vertex_shader": world_program("vs_5_0"), "pixel_shader": world_program("ps_5_0"),
                "vertex_buffers": [(scene.buffer(whole.tobytes(), 0, 1), 12)],
                "elements": [("POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, 0, 0)], "indices": None,
                "index_format": DXGI_FORMAT_R32_UINT, "topology": _TRIANGLE_LIST, "draw": (len(whole), 1, 0, 0, 0),
                "rasterizer": _RASTERIZER, "depth_stencil": NEAREST, "blend": (0, 0, [_UNBLENDED]),
                "tables": [(RANGE_CBV, 0, 0, 1, 0, 0, ((0, placed),))], "heap": [], "size": (width, height),
                "viewport": (0.0, 0.0, float(width), float(height), 0.0, 1.0), "scissor": (0, 0, width, height),
                "targets": [(form, target)], "depth": (depth_form, zbuffer)})]
        scene.run(steps, [])
        layout = programs.get(packed.rules["device"]["target"], rule["pack"], program)[1].buffer(rule["scene"])
        views[key] = {rule["scene"]: scene.buffer(bytes(laid_out(layout, values, True)), 0, 1), name: (form, target),
                      stencil: (stencil_form, resident.zeros(stencil_form, (width, height), 0,
                                                             width * height * texel))}
        return views[key]


def bound_tables(programs, strides: dict, contract, bound: dict) -> list:
    out, seen = [], SHADER_VISIBILITY["compute"]
    for resource in contract.resources:
        place, held = (resource.bind_point, resource.register_space, resource.bind_count), bound.get(resource.name)
        if resource.register_class == "s":
            state = programs.samplers.states[resource.name].descriptor()
            out.append((RANGE_SAMPLER, *place, 0, seen, ((0, *state),)))
        elif resource.register_class == "b":
            out.append((RANGE_CBV, *place, 0, seen, ((0, held),)))
        elif resource.register_class == "t" and isinstance(held, tuple):
            out.append((RANGE_SRV, *place, VIEW_DIMENSIONS[resource.dimension], seen, ((0, *held),)))
        elif resource.register_class == "t":
            out.append((RANGE_SRV, *place, BUFFER, seen, ((0, 0, strides.get(resource.name, 0), held),)))
        else:
            out.append((RANGE_UAV, *place, BUFFER, seen, ((0, 0, strides.get(resource.name, 0), held),)))
    return out


class NodeRun:

    def __init__(self, scene, programs: Programs, chain):
        rule = chain.rule
        self.scene, self.programs, self.rule, self.chain = scene, programs, rule, chain
        self.size, self.groups = chain.aligned * rule["stride"], (chain.aligned // rule["group"], 1, 1)
        self.buffers = {rule["particles"]: scene.buffer(bytes(self.size), UNORDERED_ACCESS, 0)}
        self.initial = scene.buffer(bytes(chain.initial), 0, 1)
        self.steps, self.spent, self.bound, self.screen, self.started = [], [], {}, None, False
        self.lit = {"groups": self.groups}

    def dispatch(self, name: str, bound: dict) -> None:
        payload, contract = self.programs.get(self.rule["target"], self.rule["pack"], name)
        tables = bound_tables(self.programs, {self.rule["particles"]: self.rule["stride"]}, contract, bound)
        self.steps.append(self.scene.dispatch({"compute_shader": payload, "tables": tables, "heap": [],
                                               "groups": self.groups}))

    def reset(self) -> None:
        self.scene.write(self.buffers[self.rule["particles"]], bytes(self.size))
        self.started = False

    def update(self, constant: bytes) -> None:
        held = self.scene.buffer(constant, 0, 1)
        self.spent.append(held)
        self.bound = self.buffers | {self.rule["constant"]: held}
        if not self.started:
            self.dispatch(self.chain.programs["initialize"], self.buffers | {self.rule["initial"][0]: self.initial})
            self.started = True
        self.dispatch(self.chain.program, self.bound)


class Programs:
    def __init__(self, game: str, load):
        profile = mmtr_profile_for_game(game)
        self.source, self.samplers = SystemPrograms(profile, load), sampler_catalog_for(profile)

    def get(self, target: int, pack: str, name: str) -> tuple[bytes, object]:
        return self.source.get(target, SystemProgram(pack, name))


class Run:
    def __init__(self, scene, programs: Programs, rules: dict, capacity: int, extend: bytes, particles: int,
                 unified: bytes, skipped: set[str] = frozenset(), field: dict | None = None,
                 collider: str | None = None, shots: bool = True, ribbon: dict | None = None,
                 mesh: dict | None = None, coprocessors: tuple | list = (), depth: tuple | None = None,
                 contour: dict | None = None, screen: dict | None = None):
        self.scene, self.programs, self.rules, self.capacity, self.skipped = scene, programs, rules, capacity, skipped
        self.aligned, self.field = (capacity + rules["group"] - 1) // rules["group"] * rules["group"], field
        self.coprocessors, self.depth = coprocessors, depth
        self.collider, self.taking, self.inputs, self.ribbon, self.mesh = collider, shots, [], ribbon, mesh
        self.per = 1 if ribbon is None else ribbon["count"]
        specs = [spec for spec in (ribbon, mesh) if spec is not None]
        self.initial = {} if mesh is None else {name: mesh["fields"][key] for name, key in mesh["data"].items()}
        self.waiting = False
        self.buffers = {
            "EmitterInstances": scene.buffer(bytes(rules["instance"]), UNORDERED_ACCESS, 0),
            "ParticleStructures": scene.buffer(bytes(self.aligned * rules["structures"]), UNORDERED_ACCESS, 0),
            "GpuParticleBuffer": scene.buffer(bytes(particles), UNORDERED_ACCESS, 0),
            "UpdateIndirectArgs": scene.buffer(bytes(rules["indirect"]), UNORDERED_ACCESS, 0),
            "ExtendParticleVertexConstant": scene.buffer(extend, 0, 1),
            "UnifiedResourceBuffer": scene.buffer(unified, 0, 0)}
        if field is not None:
            self.buffers[field["attributes"]] = scene.buffer(bytes(self.aligned * rules["attributes"]),
                                                             UNORDERED_ACCESS, 0)
        for spec in specs:
            for name, size in spec["sizes"].items():
                self.buffers[name] = scene.buffer(self.initial.get(name, b"").ljust(size, b"\0"), UNORDERED_ACCESS, 0)
            self.buffers |= {view: self.buffers[name] for view, name in spec["views"].items()}
        self.bounding = None if mesh is None or "bounding" not in mesh else scene.buffer(
            mesh["fields"][mesh["bounding"][1]], 0, 1)
        self.trail, self.seeded = None, False
        self.sizes = {"EmitterInstances": rules["instance"], "ParticleStructures": self.aligned * rules["structures"],
                      "GpuParticleBuffer": particles, "UpdateIndirectArgs": rules["indirect"]} | (
            {} if field is None else {field["attributes"]: self.aligned * rules["attributes"]}) | {
            name: size for spec in specs for name, size in spec["sizes"].items()}
        self.steps, self.shots, self.spent, self.done = [], [], [], []
        self.contour, self.drawn, self.stored, self.screen, self.turn = contour, {}, {}, screen, 0
        self.renamed = {rules["emit"][1]: held["emit"] for held in (screen, contour) if held is not None}
        if screen is not None:
            (name, _view, size), (counter, words) = screen["structures"], screen["counter"]
            made = {(key, turn): length for key, length in ((name, size), (counter, words)) for turn in (0, 1)}
            self.buffers |= {key: scene.buffer(bytes(length), UNORDERED_ACCESS, 0) for key, length in made.items()} | {
                "zero": scene.buffer(bytes(words), 0, 0),
                screen["constants"][1]: scene.buffer(struct.pack("<4I", screen["mask"], 0, 0, 0), 0, 1)}
            self.sizes |= made
            self.seeds = [drawn(rules["random"]), 0]
        if contour is not None:
            held = contour["mesh"]
            stores = {name: scene.buffer(bytes(-(-size // 4) * 4 or 4), UNORDERED_ACCESS, 0)
                      for name, size in held["stores"].items()}
            stores |= {"areas": scene.buffer(bytes(contour["areas"] or 4), UNORDERED_ACCESS, 0),
                       "vertices": scene.buffer(held["vertices"], 0, 0),
                       "indices": scene.buffer(held["indices"].ljust(-(-len(held["indices"]) // 4) * 4, b"\0"),
                                               0, 0)}
            self.drawn = {view: stores[name] for view, name in contour["views"].items()} | (
                {} if contour["map"] is None else {contour["rule"]["map"]: contour["map"]})
            self.stored = stores
        self.items, self.item_buffer, self.shown, self.bound = None, None, None, {}
        self.lit = {"indirect": (self.buffers["UpdateIndirectArgs"], 0)}

    def tables(self, contract, bound: dict) -> list:
        return bound_tables(self.programs, self.rules["strides"], contract, bound)

    def replay(self, device, packed) -> Run:
        return device.run(packed, False)

    def dispatch(self, name: str, bound: dict, groups=None, pack: str | None = None) -> None:
        payload, contract = self.programs.get(self.rules["target"], pack or self.rules["pack"], name)
        job = {"compute_shader": payload, "tables": self.tables(contract, bound), "heap": []}
        job |= {"groups": groups} if groups is not None else {"indirect": (self.buffers["UpdateIndirectArgs"], 0)}
        self.steps.append(self.scene.dispatch(job))

    def reset(self) -> None:
        for name, size in self.sizes.items():
            self.scene.write(self.buffers[name], self.initial.get(name, b"").ljust(size, b"\0"))
        self.spent += [self.item_buffer] if self.item_buffer is not None else []
        self.items = self.item_buffer = None
        if self.screen is not None:
            self.turn, self.seeds = 0, [drawn(self.rules["random"]), 0]

    def update(self, items: bytes, constants: bytes, seed: int | None, spawning: bool, coprocess: str | None,
               source: bytes | None = None, trail: bytes | None = None, deform: dict | None = None,
               vs: bytes | None = None) -> None:
        scene, rules, field, mesh = self.scene, self.rules, self.field, self.mesh
        if self.taking:
            self.inputs.append((items, constants, seed, spawning, coprocess, source, trail, deform))
        self.trail, self.seeded = trail, seed is not None
        if items != self.items:
            self.spent += [self.item_buffer] if self.item_buffer is not None else []
            self.items, self.item_buffer = items, scene.buffer(items, 0, 0)
        bound = self.buffers | {"ItemBuffer": self.item_buffer, "GpuEmitter": scene.buffer(constants, 0, 1)}
        if self.contour is not None:
            self.deform(deform)
            bound |= self.drawn
        self.spent.append(bound["GpuEmitter"])
        if self.screen is not None:
            bound |= self.screened(constants)
        self.bound = bound
        if source is not None:
            held = scene.buffer(source, 0, 0)
            self.spent.append(held)
            self.steps.append(scene.copy_bytes(self.buffers[mesh["source"]], 0, held, 0, len(source)))
        if seed is not None:
            size = 0 if mesh is None else mesh["fields"][mesh["size"]]
            fresh = scene.buffer(struct.pack("<4i2I5i", self.capacity, 0, self.per, size, seed & MASK, 0, 0, 0, 0, 0,
                                             0), 0, 0)
            self.spent.append(fresh)
            self.steps.append(scene.copy_bytes(self.buffers["EmitterInstances"], 0, fresh, 0, rules["instance"]))
            self.dispatch(rules["initialize"], bound, (self.aligned // rules["group"], 1, 1))
            for spec in (self.ribbon, mesh):
                if spec is not None:
                    self.dispatch(spec["initialize"], bound, (self.aligned // rules["group"], 1, 1), spec["pack"])
        if self.screen is not None:
            self.dispatch(self.screen["randomize"], bound, (1, 1, 1), self.screen["pack"])
        if spawning:
            self.dispatch(rules["emit"][0], bound, (1, 1, 1))
        slots = {rules["emit"][1]: 0, rules["update"][0]: 1}
        for name in (*rules["emit"][1:], *rules["update"]) if spawning else rules["update"]:
            if name in self.skipped:
                continue
            self.dispatch(field["update"] if field is not None and name == rules["update"][0] else
                          self.renamed.get(name, name), bound)
            for spec in self.coprocessors if name in slots else ():
                program = (None, coprocess)[slots[name]] if spec is field else spec["programs"][slots[name]]
                if program is not None:
                    self.dispatch(program, bound | spec["views"], (self.aligned // rules["group"], 1, 1), spec["pack"])
            if name == rules["update"][0] and self.collider is not None:
                self.dispatch(self.collider, bound, pack=rules["collider"]["pack"])
        if self.ribbon is not None and self.ribbon["update"] is not None:
            self.dispatch(self.ribbon["update"], bound, pack=self.ribbon["pack"])
        if self.ribbon is not None:
            self.dispatch(self.ribbon["construct"], bound, (self.aligned // rules["group"], 1, 1), self.ribbon["pack"])
        if self.depth is not None and mesh is None:
            self.dispatch(self.depth[0], bound | self.depth[1], pack=rules["depth"]["pack"])
        self.waiting = mesh is not None
        if vs is not None:
            self.construct(vs)
        if not self.taking:
            return
        self.shown = len(self.done) + len(self.shots)
        shot = scene.buffer(bytes(self.capacity * sum(size for _, size in rules["rows"].values())), UNORDERED_ACCESS, 0)
        at = 0
        for row, size in rules["rows"].values():
            self.steps.append(scene.copy_bytes(shot, at, self.buffers["ParticleStructures"], self.aligned * row,
                                               self.capacity * size))
            at += self.capacity * size
        self.shots.append(shot)
        self.spent.append(shot)
        if len(self.shots) == CHUNK and not self.waiting:
            self.flush()

    def screened(self, constants: bytes) -> dict:
        screen, scene = self.screen, self.scene
        (name, view, _size), (counter, words), (ln2, bias, most) = screen["structures"], screen["counter"], screen[
            "shift"]
        self.turn ^= 1
        (count,), (at, bit) = struct.unpack_from("<I", constants, screen["count"]), screen["starting"]
        for turn in (self.turn ^ 1, self.turn)[:1 + (struct.unpack_from("<I", constants, at)[0] >> bit & 1)]:
            self.steps.append(scene.copy_bytes(self.buffers[counter, turn], 0, self.buffers["zero"], 0, words))
        value = float(np.floor(np.float32(crt("logf")(float(np.float32(count)))) / np.float32(ln2)) + np.float32(bias))
        shift = min(truncated(value), most)
        held = scene.buffer(struct.pack("<4I", shift, count, *self.seeds), 0, 1)
        self.spent.append(held)
        self.seeds[1] = self.seeds[1] + bool(count) & MASK
        return {screen["constants"][0]: held, name: self.buffers[name, self.turn], view: self.buffers[name, self.turn],
                counter: self.buffers[counter, self.turn]}

    def prepare(self, given: dict) -> int:
        screen = self.screen
        (name, _view, _size), (counter, _words) = screen["structures"], screen["counter"]
        payload, contract = self.programs.get(self.rules["target"], screen["pack"], screen["prepare"])
        bound = self.buffers | {key: held(contract.buffer(key)) if callable(held) else held
                                for key, held in given.items()} | {
            name: self.buffers[name, self.turn ^ 1], counter: self.buffers[counter, self.turn ^ 1]}
        return self.scene.dispatch({"compute_shader": payload, "tables": self.tables(contract, bound), "heap": [],
                                    "groups": tuple(screen["groups"])})

    def deform(self, deform: dict) -> None:
        scene, contour = self.scene, self.contour
        pack, made = contour["rule"]["skinning"]["pack"], {
            name: scene.buffer(deform[key], 0, int(name != "SkinningMatrices"))
            for name, key in (("World", "world"), ("SkinningMatrices", "matrices"))}
        self.spent += list(made.values())
        for program, cs, offsets, groups in contour["mesh"]["skins"]:
            held = {"cbCSSkinning": scene.buffer(cs, 0, 1), "cbStoreOffset": scene.buffer(offsets, 0, 1)}
            self.spent += list(held.values())
            self.dispatch(program, self.stored | self.drawn | made | held, (groups, 1, 1), pack)
        if deform["triangles"] is None:
            return
        info, first, rest = deform["triangles"]
        held = self.stored | self.drawn | {"cbTriangleInfo": scene.buffer(info, 0, 1)}
        self.spent.append(held["cbTriangleInfo"])
        programs = contour["rule"]["geometry"]["programs"]
        self.dispatch(programs[0], held, (first, 1, 1), pack)
        for program in programs[1:] if rest else ():
            self.dispatch(program, held, (struct.unpack_from("<I", info, 20)[0], 1, 1), pack)

    def construct(self, vs: bytes) -> None:
        mesh, scene, self.waiting = self.mesh, self.scene, False
        if self.taking:
            self.inputs[-1] = (*self.inputs[-1], vs)
        held = scene.buffer(vs, 0, 1)
        self.spent.append(held)
        bound = self.bound | {mesh["vs"]: held}
        if "instance" in mesh:
            bound |= {mesh["bounding"][0]: self.bounding}
            self.dispatch(mesh["instance"][mesh["fields"][mesh["program"]]], bound, (1, 1, 1), mesh["pack"])
        self.dispatch(mesh["construct"][mesh["fields"][mesh["timed"]] if "timed" in mesh else 0], bound,
                      (self.aligned // self.rules["group"], 1, 1), mesh["pack"])
        if "vertex" in mesh:
            data = scene.buffer(self.trail, 0, 1)
            self.spent.append(data)
            self.dispatch(mesh["fields"][mesh["vertex"]][self.seeded], bound | {mesh["trail"]: data},
                          (self.capacity, 1, 1), mesh["pack"])
        if self.depth is not None:
            self.dispatch(self.depth[0], self.bound | self.depth[1], pack=self.rules["depth"]["pack"])
        if len(self.shots) == CHUNK:
            self.flush()

    def stop(self) -> None:
        self.shown = None

    def flush(self) -> None:
        rows, capacity, (mask, alive) = self.rules["rows"], self.capacity, self.rules["alive"]
        for data in self.scene.run(self.steps, self.shots):
            state = np.frombuffer(data, np.uint32, capacity, 0)
            position = np.frombuffer(data, np.float32, 3 * capacity, capacity * rows["state"][1]).reshape(-1, 3)
            offset = np.frombuffer(data, np.float32, 3 * capacity,
                                   capacity * (rows["state"][1] + rows["position"][1])).reshape(-1, 3)
            self.done.append((position + offset)[state & mask == alive])
        self.scene.release(sorted(set(self.spent)))
        self.steps, self.shots, self.spent = [], [], []

    def finish(self) -> list[np.ndarray]:
        self.flush()
        self.scene.release(sorted({*self.buffers.values(), *[self.item_buffer] * (self.item_buffer is not None),
                                   *[self.bounding] * (self.bounding is not None), *self.stored.values()}))
        self.scene = None
        return self.done
