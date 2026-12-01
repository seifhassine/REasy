"""See docs/internals/efx-motion.md, Drawing."""

from __future__ import annotations

import struct
from dataclasses import dataclass, replace
from functools import partial

lazy import numpy as np

lazy from file_handlers.engine_math import EPSILON, camera_view, camera_world, half_bits, transform_product
lazy from file_handlers.sdf.vsdf_list import read_vsdf_list
lazy from utils.hash_util import murmur3_hash_ascii

from ..errors import EfxFormatError
from ..playback.generator import truncated
from ..rules import effect_rules
from .vertex import unported
lazy from .node import gray_byte, node_drawn, node_refusals, sequence_texture
from .words import passes, value_of


@dataclass(frozen=True, slots=True)
class EffectDraw:
    track: int
    pack: str
    program: int
    vertices: int
    instances: bytes
    constant: bytes
    columns: bytes
    vertex_constant: bytes
    textures: tuple[tuple[str, str], ...]
    cutouts: bytes
    lights: bytes
    temporal: tuple | None
    precalc: int = 0
    lit_target: bool = False
    indices: bytes = b""
    material: str = ""
    rows: tuple[tuple[int, str], ...] = ()
    user: bytes = b""
    layer: str = ""
    stride: int = 0
    sorting: int = 0
    order: bytes = b""
    fluid: tuple | None = None
    place: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bias: float = 0.0
    front: bool = False
    sub: int = 0
    prepass: int = 0
    flat: bool = False
    over: bool = False
    haze: bool = False


@dataclass(frozen=True, slots=True)
class GpuDraw:
    track: int
    pack: str
    program: str
    vertices: int
    instances: int
    vs: bytes
    textures: tuple[tuple[str, str], ...]
    tables: tuple[tuple[str, bytes], ...]
    lighting: str
    sort: int
    run: object
    packed: object
    updates: int
    family: str = "gpu"
    place: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bias: float = 0.0
    front: bool = False
    sub: int = 0


@dataclass(frozen=True, slots=True)
class MeshDraw:
    track: int
    mesh: str
    material: str
    phase: str
    program: str
    part: int
    world: bytes
    constant: bytes
    user: bytes
    rows: bytes
    textures: tuple[tuple[int, str], ...]
    offsets: bytes = b""
    root: int = 0
    count: int = 1
    lights: bytes = b""
    temporal: tuple | None = None
    stage: int = 0
    prepass: str = ""
    precalc: str | None = None
    template: bytes = b""
    slot: int = 0
    ring: int = -1
    previous: bool = False
    run: object = None
    packed: object = None
    updates: int = 0
    lighting: str = ""
    place: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bias: float = 0.0
    front: bool = False
    stencil: int = 0


class Packs:
    def __init__(self, rule: dict, load):
        listed = load(rule["list"])
        self.rule = rule
        self.paths = {} if listed is None else {key: rule["root"] + path.lower() + rule["suffix"]
                                                for key, path in read_vsdf_list(listed).items()}
        self._cutouts: dict[int, tuple[object, bytes, bytes]] = {}

    def cutouts(self, uvs) -> tuple[bytes, bytes]:
        if id(uvs) not in self._cutouts:
            self._cutouts[id(uvs)] = uvs, cutout_table(uvs), cutout_indices(uvs, self.rule["cutless"])
        return self._cutouts[id(uvs)][1:]


def cutout_table(uvs) -> bytes:
    if not uvs.header.attributes & 1:
        return b""
    patterns = [pattern for sequence in uvs.sequences for pattern in sequence.patterns for _ in pattern.cutout_uvs]
    rect = np.array([(row.left, row.top, row.right, row.bottom) for row in patterns], np.float32).reshape(-1, 4)
    uv = np.array([point for sequence in uvs.sequences for row in sequence.patterns for point in row.cutout_uvs],
                  np.float32).reshape(-1, 2)
    one = np.float32(1)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        across, down = one / (rect[:, 2] - rect[:, 0]), one / (rect[:, 3] - rect[:, 1])
        x = (uv[:, 0] - rect[:, 0]) * (across + across) - one
        y = one - (uv[:, 1] - rect[:, 1]) * (down + down)
    return np.column_stack([x, y, uv]).astype(np.float32).tobytes()


def cutout_indices(uvs, none: int) -> bytes:
    counts = np.array([len(row.cutout_uvs) for sequence in uvs.sequences for row in sequence.patterns], np.uint32)
    return np.where(counts > 0, np.cumsum(counts) - counts, none).astype(np.uint32).tobytes()


def drawable(emitter, rule: dict) -> list[tuple[int, int]]:
    alive = [(slot, particle.alpha) for slot, particle in enumerate(emitter.particles) if particle.alive]
    if alive and passes(rule["cut"], {}, emitter.motion.words):
        cut, (low, size) = emitter.sequence.tail([slot for slot, _ in alive], True)[4].tolist(), (
            emitter.sequence.rules["tail"]["cutout"])
        alive = [pair for pair, word in zip(alive, cut) if word >> low & (1 << size) - 1 != (1 << size) - 1]
    return alive


def flat_segment(motion) -> int:
    inputs = motion.constant.inputs
    value = next(value for test, value in motion.rules["draw2d"]["segments"] if passes(test, inputs, motion.words))
    return inputs[value] if isinstance(value, str) else value


def lit_values(motion, rule: dict) -> tuple[tuple, int, tuple, int]:
    constant, shader, coef = motion.constant, rule["item"], rule["coef"]
    tone = gray_byte(np.float32(constant.value(shader, rule["tone"], motion.instances)))
    pair = [np.float32(constant.value(shader, name, motion.instances)) for name in coef["items"]]
    if not all(value >= 0 for value in pair):
        pair = [constant.inputs[name] for name in coef["renderer"]]
    return (tuple(np.float32(0) if gate and constant.inputs[gate[0]] else np.float32(
        constant.value(shader, name, motion.instances)) * np.float32(scale) for name, scale, *gate in rule["ratios"]),
            tone, tuple(np.float32(constant.value(shader, name, motion.instances)) for name in rule["offset"]),
            half_bits(pair[0]) | half_bits(pair[1]) << 16)


def lit_head(motion, material: bytes, rule: dict) -> tuple | None:
    key, beauty = struct.unpack_from("<QI", material)
    if not key >> rule["bit"] & 1:
        return None
    words, items = motion.words, motion.constant.items
    (ratios, tone, offset, coef), mark = lit_values(motion, rule), rule["mark"]
    roll = next((value_of(items[holder], name) for holder, name in mark["roll"] if holder in items), 0)
    word, low, size = rule["level"]
    return (words[word] >> low & (1 << size) - 1, key >> mark["key"] & 3 | roll << 2
            | (beauty & 0xF) << mark["beauty"], *ratios, tone, coef, *offset)


def lighting(motion, material: bytes, rule: dict) -> tuple | None:
    head = lit_head(motion, material, rule)
    if head is None:
        return None
    items = motion.constant.items
    item, member = next(pair for pair in rule["pivot"] if pair[0] in items)
    across = value_of(items[item], f"{member}[0]")
    return (*head[:7], -across if passes(rule["mirror"], {}, motion.words) else across,
            value_of(items[item], f"{member}[1]"), 0, *head[7:])


def mesh_tested(motion, item: str | None, test: list) -> bool:
    items = motion.constant.items
    return (item is None or item in items) and passes(
        test, items.get(item, {}) | motion.constant.inputs | motion.options, motion.words)


def mesh_stage(motion, rule: dict) -> tuple[str, int]:
    return (next(layer for item, test, layer in rule["layers"] if mesh_tested(motion, item, test)),
            next(stage for item, test, stage in rule["stages"] if mesh_tested(motion, item, test)))


def mesh_options(motion, rule: dict) -> int:
    return sum(mesh_tested(motion, item, test) << at for at, (item, test) in enumerate(rule["options"]))


def mesh_lit(motion, rule: dict) -> bool:
    return mesh_tested(motion, *rule["lit"])


def mesh_lighting(motion, rule: dict, light: dict) -> tuple:
    (ratios, tone, offset, coef), marks = lit_values(motion, light), rule["lighting"]
    fields = motion.constant.items[light["item"]]
    use, channel = (fields[name] for name in marks["beauty"])
    mark = sum(bool(fields[name]) << at for at, name in enumerate(marks["mark"])) | (
        bool(use) | channel << 1) << marks["beauty_bit"]
    return mark, *ratios, tone, coef, marks["head"], *offset


def mesh_program(motion, rule: dict, instanced: int, slot: int | None = None) -> tuple[str, str] | None:
    (layer, stage), inputs = mesh_stage(motion, rule), motion.constant.inputs
    phase, slots = rule["segments"][layer].get(str(stage)), rule["slots"][layer]
    if slot is None:
        slot = slots["perpixel"] if "perpixel" in slots and mesh_tested(motion, *rule["perpixel"]) else slots[
            "lit"] if mesh_lit(motion, rule) and "lit" in slots else next(
            slot for test, slot in slots["unlit"] if mesh_tested(motion, rule["item"], test))
    names = phase and rule["pipelines"].get(str(inputs[rule["shading"]]), {}).get(str(slot))
    flags = sum(value for name, value in rule["flags"].items() if inputs[name])
    return (phase, names[str(flags)][instanced]) if names else None


def mesh_refusals(motion, rule: dict) -> list[str]:
    (layer, stage), texture = mesh_stage(motion, rule), rule["textures"]
    items, lit = motion.constant.items, mesh_lit(motion, rule) and "lit" in rule["slots"][layer]
    perpixel = "perpixel" in rule["slots"][layer] and mesh_tested(motion, *rule["perpixel"])
    rows = items[rule["item"]][texture["rows"]]
    unbuilt = mesh_program(motion, rule, 0) is None or mesh_tested(motion, rule["item"], rule["prepass"]["test"]) and \
        mesh_program(motion, rule, 0, rule["prepass"]["slot"]) is None
    return [f"{rule['item']}: render stage {stage} of the {layer} layer, shading "
            f"{motion.constant.inputs[rule['shading']]}"] * unbuilt + [
        f"{rule['item']}: {reason}" for item, test, reason, *layers in rule["refused"]
        if (not layers or layer in layers[0]) and mesh_tested(motion, item, test)] + [
        f"{rule['item']}: {reason}" for reason, found in (
            ("instanced particle lighting", lit and items[rule["item"]]["instantiable"]),
            ("instanced per-pixel lighting", perpixel and items[rule["item"]]["instantiable"]),
            ("material buffer rows", any(row["type"] == texture["buffers"] for row in rows)),
            ("render texture rows", any(row["type"] == texture["type"] and not row["path"].endswith(
                texture["suffix"]) for row in rows))) if found]


def mesh_drawn(run, rule: dict, light: dict, timed: dict, emitters: dict, frame: int) -> list[MeshDraw]:
    emitter = run.emitter
    motion, materials, parts = emitter.motion, emitter.materials, emitter.parts
    fields = motion.constant.items[rule["item"]]
    word = effect_rules(motion.version).items[rule["item"]].record.word(fields, rule["word"])
    lit = mesh_lit(motion, rule) and not word >> rule["instanced"] & 1
    alive = [(slot, particle.alpha) for slot, particle in enumerate(emitter.particles) if particle.alive]
    made, rows, starts, lights = motion.engine.meshes(
        [slot for slot, _ in alive], [alpha for _, alpha in alive], parts.state if word >> rule["rowed"] & 1 else None,
        word, mesh_options(motion, rule), struct.unpack("<I", motion.tint.data)[0],
        mesh_lighting(motion, rule, light) if lit else None)
    held = np.frombuffer(made, np.uint32).reshape(-1, rule["lanes"] + 1)
    if not len(held) or materials is None:
        return []
    slots, lanes = held[:, 0].tolist(), held[:, 1:]
    worlds = np.zeros((len(held), rule["world_size"] // 4), np.uint32)
    worlds[:, :len(rule["world"]) * 4] = lanes[:, np.array(rule["world"]).ravel()]
    constant = np.frombuffer(motion.constant.data, np.uint8)[rule["constant"]:]
    blocks = np.tile(constant, (len(held), 1))
    index, (light, base) = rule["instance_index"], rule["light_index"]
    blocks[:, index:index + 4] = np.array(slots, np.int32).view(np.uint8).reshape(-1, 4)
    blocks[:, light:light + 4] = (np.array(slots, np.uint64) + base * (not lit) & 0xFFFFFFFF).astype(
        np.uint32).view(np.uint8).reshape(-1, 4)
    lighted, feed = np.zeros((len(emitter.particles) * lit, rule["lighting"]["record"]), np.uint8), None
    if lit:
        lighted[slots] = np.frombuffer(lights, np.uint8).reshape(-1, rule["lighting"]["record"])
        number, firsts = first_drawn(emitter, emitters, slots)
        feed = temporal(motion, timed, number, len(emitter.particles), firsts)
    if feed is not None:
        entries = np.full(feed[1], 0xFFFFFFFF, np.uint32)
        entries[np.array(slots) * feed[2]] = np.array(slots, np.uint32) | np.array(firsts, np.uint32) << 31
        feed = *feed[:4], entries.tobytes()
    lighted = lighted.tobytes()
    users = materials.state.compose(slots, lanes[:, rule["colour"]].tolist(), materials.item[materials.rule[
        "intensity"]], materials.emissive())
    size = len(users) // len(slots)
    table = np.zeros((len(emitter.particles), rule["row"]), np.uint8)
    if rows:
        table[slots] = np.frombuffer(rows, np.uint8).reshape(-1, rule["row"])
    choice, part, texture = rule["parts"]["cases"].get(str(fields[rule["parts"]["field"]])), 0, rule["textures"]
    textures = tuple((row["hash"] & 0xFFFFFFFF, row["path"]) for row in fields[texture["rows"]]
                     if row["type"] == texture["type"])
    (phase, program), stage = mesh_program(motion, rule, word >> rule["instanced"] & 1), mesh_stage(motion, rule)[1]
    prepass = mesh_program(motion, rule, word >> rule["instanced"] & 1, rule["prepass"]["slot"])[1] if mesh_tested(
        motion, rule["item"], rule["prepass"]["test"]) else ""
    precalc = (mesh_program(motion, rule, 0, rule["precalc"]["slot"]) or ("", ""))[1] if mesh_tested(
        motion, *rule["precalc"]["test"]) else None
    normals, ring, previous = rule["normals"], -1, False
    recomputed = mesh_tested(motion, *normals["test"])
    if word >> rule["instanced"] & 1 or recomputed:
        capacity = len(emitter.particles)
        before = motion.instanced if motion.instanced is not None and len(motion.instanced) == capacity else np.zeros(
            (capacity, rule["world_size"] // 4), np.uint32)
        placed = np.zeros_like(before)
        placed[slots, 12:24] = np.where(np.frombuffer(starts, np.uint8)[:, None] != 0, worlds[:, :12],
                                        before[slots, :12])
        placed[slots, :12] = worlds[:, :12]
        motion.instanced = placed
    if word >> rule["instanced"] & 1:
        return mesh_instanced(run, rule, (slots, placed, users, table), (phase, program, textures, stage, prepass))
    template = b""
    if recomputed:
        template = bytes(constant[:index]) + struct.pack("<i", normals["instance"]) + bytes(constant[index + 4:])
        if motion.computed is None:
            motion.computed = [False] * normals["ring"]
        ring = frame % normals["ring"]
        motion.computed[ring], previous = True, not motion.computed[(frame - 1) % normals["ring"]]
    out = []
    for at, slot in enumerate(slots):
        value = parts.state.get(slot)[0] if choice == "part" else choice
        if value is not None:
            number = truncated(value)
            part = number if number < parts.groups else part
        out.append(MeshDraw(run.track.index, fields[rule["mesh"]], fields[rule["material"]], phase, program, part,
                            (placed if recomputed else worlds[at]).tobytes(), blocks[at].tobytes(),
                            users[at * size:at * size + size], table.tobytes() if rows else b"", textures,
                            lights=lighted, temporal=feed, stage=stage, prepass=prepass, precalc=precalc,
                            template=template, slot=slot, ring=ring, previous=previous,
                            place=tuple(lanes[at, :3].view(np.float32).tolist())))
    return out


def mesh_instanced(run, rule: dict, held: tuple, drawn: tuple) -> list[MeshDraw]:
    (slots, placed, users, table), motion = held, run.emitter.motion
    capacity, fields, parts = len(run.emitter.particles), motion.constant.items[rule["item"]], run.emitter.parts
    size = len(users) // len(slots)
    user = np.zeros((capacity, size), np.uint8)
    user[slots] = np.frombuffer(users, np.uint8).reshape(-1, size)
    table[:, rule["row_instance"]:rule["row_instance"] + 4] = np.frombuffer(parts.state.instances(), np.uint8).reshape(
        -1, 4)
    offsets = parts.state.offsets()
    ends = np.frombuffer(offsets, np.uint32).astype(np.int64)
    counts = np.diff(ends, prepend=0)
    constant = bytes(motion.constant.data[rule["constant"]:])
    return [MeshDraw(run.track.index, fields[rule["mesh"]], fields[rule["material"]], drawn[0], drawn[1], part,
                     placed.tobytes(), constant, user.tobytes(), table.tobytes(), drawn[2], offsets, part, int(count),
                     stage=drawn[3], prepass=drawn[4])
            for part, count in enumerate(counts) if count]


def gpu_mesh_item(motion, rule: dict) -> str:
    return next(name for name in rule["items"] if name in motion.constant.items)


def gpu_mesh_fields(motion, rule: dict) -> dict:
    return motion.constant.items[gpu_mesh_item(motion, rule)] | motion.constant.inputs | motion.options | {
        name: word(motion.vs, name) for name in rule["members"]}


def gpu_mesh_program(motion, rule: dict, mesh: dict) -> tuple[str, int, int, str | None]:
    fields, words, inputs = gpu_mesh_fields(motion, rule), motion.words, motion.constant.inputs
    layer = next(layer for test, layer in rule["layers"] if passes(test, fields, words))
    stage = next(stage for test, stage in rule["stages"][layer] if passes(test, fields, words))
    slot = next(pair[bool(inputs[rule["ssr"]])] for test, *pair in rule["slots"][layer] if passes(test, fields, words))
    names = rule["segments"][layer].get(str(stage)) and mesh["pipelines"].get(str(inputs[mesh["shading"]]), {}).get(
        str(slot))
    flags = sum(value for name, value in mesh["flags"].items() if inputs[name])
    return layer, stage, slot, names[str(flags)][rule["instanced"]] if names else None


def gpu_mesh_refusals(motion, rules: dict) -> list[str]:
    rule, texture = rules["gpu_mesh"], rules["mesh"]["textures"]
    fields = gpu_mesh_fields(motion, rule)
    layer, stage, _slot, program = gpu_mesh_program(motion, rule, rules["mesh"])
    rows, item = fields[texture["rows"]], gpu_mesh_item(motion, rule)
    return [f"{item}: render stage {stage} of the {layer} layer, shading "
            f"{motion.constant.inputs[rules['mesh']['shading']]}"] * (program is None) + [
        f"{item}: {reason}" for test, reason in rule["refused"] if passes(test, fields, motion.words)] + [
        f"{item}: {reason}" for reason, found in (
            ("material buffer rows", any(row["type"] == texture["buffers"] for row in rows)),
            ("render texture rows", any(row["type"] == texture["type"] and not row["path"].endswith(
                texture["suffix"]) for row in rows))) if found]


def gpu_mesh_drawn(run, rules: dict) -> list[MeshDraw]:
    emitter, rule, texture = run.emitter, rules["gpu_mesh"], rules["mesh"]["textures"]
    motion, device = emitter.motion, emitter.device
    if not device.inputs:
        return []
    fields = motion.constant.items[gpu_mesh_item(motion, rule)]
    layer, stage, _slot, program = gpu_mesh_program(motion, rule, rules["mesh"])
    textures = tuple((row["hash"] & 0xFFFFFFFF, row["path"]) for row in fields[texture["rows"]]
                     if row["type"] == texture["type"])
    constant, held = bytes(motion.constant.data[rule["constant"]:]), device.mesh["fields"]
    roots = [(0, slot) for slot in range(fields[rule["particles"]])] if rule["trail"] in held else [
        (part, part) for part in range(held[rule["parts"]])]
    light, (gate, bit) = rules["gpu"]["lighting"], rules["gpu"]["lighting"]["gate"]
    lighting = rule["lighting"][bool(motion.vs.inputs[light["fog"]])] if word(motion.vs, gate) >> bit & 1 and (
        motion.constant.inputs[rule["switch"]]) else ""
    return [MeshDraw(run.track.index, fields[rule["mesh"]], fields[rule["material"]], rule["segments"][layer][
        str(stage)], program, part, b"", constant, device.inputs[-1][rule["source"]], b"", textures, root=root,
        stage=stage, run=device, packed=emitter.item_buffer, updates=len(device.inputs), lighting=lighting)
        for part, root in roots]


def refusals(emitter, packs: Packs) -> list[str]:
    motion, rule = emitter.motion, packs.rule
    items, gpu = motion.constant.items, rule["gpu"]
    if emitter.flat:
        held = rule["flat"]
        if passes(held["gui"][0], motion.constant.inputs, motion.words):
            return [held["gui"][1]]
        return [held["segment"]] * (flat_segment(motion) not in held["segments"]) + packed(motion, packs)
    if passes(gpu["kinds"], {}, motion.words):
        return [reason for member, low, reason in gpu["unbuilt"] if word(motion.vs, member) >> low & 1] + [
            reason for item, test, reason in gpu["refused"] if held_test(motion, item, test)]
    if passes(rule["node"]["kinds"], {}, motion.words):
        return node_refusals(emitter, rule["node"])
    if passes(rule["gpu_mesh"]["kinds"], {}, motion.words):
        return motion.unported + gpu_mesh_refusals(motion, rule)
    if passes(rule["mesh"]["kinds"], {}, motion.words):
        return motion.unported + mesh_refusals(motion, rule["mesh"])
    if passes(rule["material"]["kinds"], {}, motion.words):
        return sub_refusals(motion, rule, False) + material_refusals(emitter, rule)
    part = strip_part(rule, motion.words)
    if part is not None:
        material = passes(rule["material"][part], {}, motion.words)
        return [reason for test, reason in rule[part]["refused"] if passes(test, {}, motion.words)] + sub_refusals(
            motion, rule, not material) + (material_refusals(emitter, rule) if material else packed(motion, packs))
    if not passes(rule["kinds"], {}, motion.words):
        return [] if passes(rule["none"], {}, motion.words) else [name for name in items
                                                                  if name in motion.rules["types"]]
    return sub_refusals(motion, rule, True) + packed(motion, packs)


def dissolved(motion, rule: dict) -> dict:
    held, shader = rule["dissolve"], rule["shader"]
    return {"layer": held["layer"], "prepass": motion.constant.items[shader["item"]][shader["programs"]][
        held["prepass"]]} if held_test(motion, *held["test"]) else {}


def held_test(motion, item: str | None, test: list) -> bool:
    items = motion.constant.items
    return (item is None or item in items) and passes(test, items.get(item, {}) | motion.constant.inputs, motion.words)


def sub_refusals(motion, rule: dict, plain: bool) -> list[str]:
    held = rule["subs"]
    return [reason for item, test, reason in (*held["refused"], *[held["plain"]] * plain)
            if held_test(motion, item, test)]


def sub_of(motion, subs: list) -> dict:
    return {"sub": next(sub for item, test, sub in subs if held_test(motion, item, test))} if subs else {}


def material_refusals(emitter, rule: dict) -> list[str]:
    motion, held = emitter.motion, rule["material"]
    item, items, (name, field, stencil) = material_item(motion, held), motion.constant.items, held["solid"]["stencil"]
    return ([reason for test, reason in held["refused"] if passes(test, item, motion.words)]
            + [stencil] * bool(solid_layer(motion, held) and name in items and items[name][field])
            + [item[held["path"]]] * (emitter.materials is None) + motion.unported
            + unported(motion.constant.items, rule))


def solid_layer(motion, held: dict) -> str:
    solid = held["solid"]
    return "" if not passes(solid["test"], {}, motion.words) else "gbuffer" if passes(
        solid["gbuffer"][0], {}, motion.words) else "solid"


def material_item(motion, held: dict) -> dict:
    return motion.constant.items[next(name for name in held["types"] if name in motion.constant.items)]


def material_program(motion, held: dict, key: int, instanced: bool) -> str:
    rule, inputs, solid, layer = held["program"], motion.constant.inputs, held["solid"], solid_layer(motion, held)
    shape = next((name for bit, name in rule["shapes"] if key >> bit & 1), rule["shape"])
    if layer:
        variant = solid["gbuffer"][1] if layer == "gbuffer" else solid["plain"][1 + (not inputs[solid["plain"][0]])]
        return (shape + variant + (solid["ts"][1] if key >> solid["ts"][0] & 1 else "")
                + (held["instancing"][0] if instanced else ""))
    lit = next((name for bit, name in rule["lit"] if key >> bit & 1), "")
    fog, (depth, ignored), (ssr, screen), (sided, two, polygons) = rule["fog"], rule["depth"], rule["ssr"], rule["ts"]
    return (shape + lit + (fog[1] if inputs[fog[0]] and (lit or shape in fog[2]) else "")
            + ("" if key >> depth & 1 else ignored) + (screen if inputs[ssr] else "")
            + (two if key >> sided & 1 and shape in polygons else "") + (held["instancing"][0] if instanced else ""))


def material_parts(emitter, rule: dict, key: int, slots: list[int]) -> tuple[str, int, tuple, tuple, bytes]:
    motion, held, texture = emitter.motion, rule["material"], rule["texture"]
    item, path = material_item(motion, held), None
    if texture["item"] in motion.constant.items:
        found = sequence_texture(motion.constant.uvs, motion.words[texture["word"]] >> texture["low"] & 0xFF)
        path = found and getattr(found, texture["slots"]["primTex"])
    rows = tuple((row["hash"] & 0xFFFFFFFF, row["path"]) for row in item[held["rows"]["rows"]]
                 if row["type"] == held["rows"]["type"])
    instanced = bool(item[held["instancing"][1]] and item[held["rows"]["rows"]])
    user = emitter.materials.state.compose([0], [0], 0.0, None)
    if instanced:
        blocks = emitter.materials.state.compose(slots, [0] * len(slots), 0.0, None)
        table = np.zeros((len(emitter.particles), len(blocks) // len(slots)), np.uint8)
        table[slots] = np.frombuffer(blocks, np.uint8).reshape(len(slots), -1)
        user = table.tobytes()
    return (item[held["path"]], murmur3_hash_ascii(material_program(motion, held, key, instanced)),
            ((held["texture"], path or texture["unit"]["default"]),), rows, user)


def first_drawn(emitter, emitters: dict, slots: list[int]) -> tuple[int, list[bool]]:
    firsts = []
    for slot in slots:
        firsts.append(emitter.particles[slot].fresh)
        emitter.particles[slot].fresh = False
    return emitters.setdefault(id(emitter), (emitter, len(emitters)))[1], firsts


def material_drawn(run, packs: Packs, emitters: dict) -> EffectDraw | None:
    emitter, rule = run.emitter, packs.rule
    motion, held = emitter.motion, rule["material"]
    words, item = motion.words, material_item(motion, held)
    slots = [(slot, particle.alpha) for slot, particle in enumerate(emitter.particles) if particle.alive]
    key = motion.material.current(motion.instances, motion.engine.final(), 0)
    instances, lights = motion.engine.billboards([slot for slot, _ in slots], [alpha for _, alpha in slots],
                                                 sum(passes(test, {}, words) << bit for bit, test in held["flags"]),
                                                 lighting(motion, key, rule["lighting"]))
    if not instances:
        return None
    number, firsts = first_drawn(emitter, emitters,
                                 np.frombuffer(instances, np.uint32)[::rule["stride"] // 4].tolist())
    slots_, mode = [slot for slot, _ in slots], sorting(rule, struct.unpack_from("<Q", key)[0])
    material, program, textures, rows, user = material_parts(emitter, rule, struct.unpack_from("<Q", key)[0], slots_)
    return EffectDraw(run.track.index, material, program, held["vertices"], instances, bytes(motion.constant.data),
                      motion.vertices(slots_, [alpha for _, alpha in slots], emitter.sequence),
                      struct.pack("<IIQ", 0, len(emitter.particles), 0) + motion.headers, textures, b"", lights,
                      temporal(motion, rule["temporal"], number, len(emitter.particles), firsts) if lights else None,
                      material=material, rows=rows, user=user, layer=solid_layer(motion, held), sorting=mode,
                      order=instance_order(instances, mode, rule["stride"]) if mode else b"")


def packed(motion, packs: Packs) -> list[str]:
    rule, items = packs.rule, motion.constant.items
    shader = items.get(rule["shader"]["item"])
    return ([] if shader is not None and shader[rule["shader"]["pack"]] in packs.paths else [rule["shader"]["item"]]
            ) + motion.unported + unported(items, rule)


def drawn(run, packs: Packs, emitters: dict) -> EffectDraw | None:
    emitter, rule = run.emitter, packs.rule
    motion = emitter.motion
    words = motion.words
    slots = drawable(emitter, rule)
    flip = next(test for kind, test in rule["flips"] if passes(kind, {}, words))
    flags = (passes(rule["life"], {}, words) | passes(flip, {}, words) << 1 | passes(rule["mirror"], {}, words) << 2
             | passes(rule["oriented"], {}, words) << 3)
    material = motion.material.current(motion.instances, motion.engine.final(), 0)
    instances, lights = motion.engine.billboards([slot for slot, _ in slots], [alpha for _, alpha in slots], flags,
                                                 lighting(motion, material, rule["lighting"]))
    if not instances:
        return None
    number, firsts = first_drawn(emitter, emitters,
                                 np.frombuffer(instances, np.uint32)[::rule["stride"] // 4].tolist())
    key = struct.unpack_from("<Q", material)[0]
    pack, program, textures, precalc, lit_target = programmed(motion, packs, key)
    files, made = ((), ()) if motion.fluid is None else motion.fluid.bound(words, textures)
    uvs, mode = motion.constant.uvs, sorting(rule, key)
    return EffectDraw(run.track.index, pack, program, rule["vertices"][str(int(passes(rule["cut"], {}, words)))],
                      instances, bytes(motion.constant.data),
                      motion.vertices([slot for slot, _ in slots], [alpha for _, alpha in slots], emitter.sequence),
                      struct.pack("<IIQ", 0, len(emitter.particles), 0) + motion.headers, textures + files,
                      packs.cutouts(uvs)[0] if uvs is not None and passes(rule["cut"], {}, words) else b"", lights,
                      temporal(motion, rule["temporal"], number, len(emitter.particles), firsts) if lights else None,
                      precalc, lit_target, sorting=mode,
                      order=instance_order(instances, mode, rule["stride"]) if mode else b"",
                      fluid=None if motion.fluid is None else (motion.fluid, len(motion.fluid.inputs), made),
                      **dissolved(motion, rule))


def flat_drawn(run, packs: Packs) -> EffectDraw | None:
    emitter, rule = run.emitter, packs.rule
    motion = emitter.motion
    words, held = motion.words, motion.rules["draw2d"]
    slots, cut = drawable(emitter, held), passes(held["cut"], {}, words)
    alive, alphas = [slot for slot, _ in slots], [alpha for _, alpha in slots]
    instances = motion.engine.billboards2d(alive, alphas, passes(held["life"], {}, words) | cut << 1)
    if not instances:
        return None
    shader, texture, uvs = motion.constant.items[rule["shader"]["item"]], rule["texture"], motion.constant.uvs
    found = sequence_texture(uvs, words[texture["word"]] >> texture["low"] & 0xFF)
    return EffectDraw(run.track.index, packs.paths[shader[rule["shader"]["pack"]]],
                      shader[rule["shader"]["programs"]][rule["flat"]["slot"]], rule["vertices"][str(int(cut))],
                      instances, motion.constant.rendered(), motion.vertices(alive, alphas, emitter.sequence, True),
                      struct.pack("<IIQ", 0, len(emitter.particles), 0) + motion.headers,
                      tuple((name, getattr(found, part)) for name, part in texture["slots"].items()
                            if found is not None and getattr(found, part)),
                      packs.cutouts(uvs)[0] if uvs is not None and cut else b"", b"", None,
                      sub=flat_segment(motion), flat=True)


def flat_stretch(held: dict, size: tuple[int, int], scale) -> np.ndarray:
    f, mode = np.float32, held["mode"]
    width, height, scale = f(size[0]), f(size[1]), f(scale)
    if mode == 0 or held["flag"]:
        row = (scale, 1, 0, 0)
    elif mode not in (1, 2, 4):
        row = (width / f(held["width"]), height / f(held["height"]), 0, 0)
    elif (width / (height * scale) < f(held["wide"])) == (mode == 1) and mode != 4:
        across = width / (scale * f(held["width"]))
        row = (across * scale, across, 0, (width / (scale * height) * f(held["tall"]) + f(1)) * f(0.5))
    else:
        down = height / f(held["height"])
        row = (down * scale, down, (scale * height / width * f(held["narrow"]) + f(1)) * f(0.5), 0)
    return np.array(row, f).view(np.uint32)


def strip_part(rule: dict, words: dict) -> str | None:
    return next((part for part in rule["strips"] if passes(rule[part]["kinds"], {}, words)), None)


def sorting(rule: dict, key: int) -> int:
    return next((mode for bit, mode in rule["sorting"]["modes"] if key >> bit & 1), 0)


def instance_order(instances: bytes, mode: int, stride: int) -> bytes:
    rows = np.frombuffer(instances, np.uint32).reshape(-1, stride // 4)
    out = np.zeros((len(rows), 6), np.uint32)
    out[:, :3], out[:, 3], out[:, 5] = rows[:, 1:4], rows[:, 4] >> 8 & 0xFF0000, np.arange(len(rows))
    return finite_order(out, mode)


def strip_order(sorts: bytes, mode: int) -> bytes:
    rows = np.frombuffer(sorts, np.uint32).reshape(-1, 5)
    return finite_order(np.column_stack([rows, np.zeros(len(rows), np.uint32)]), mode)


def finite_order(rows: np.ndarray, mode: int) -> bytes:
    if mode == 1 and not np.isfinite(rows[:, :3].view(np.float32)).all():
        raise EfxFormatError("a depth-sorted particle at a non-finite position makes the game's sort read past the "
                             "draw")
    return rows.tobytes()


def particle_order(draw: EffectDraw, rule: dict, view) -> np.ndarray:
    held = np.frombuffer(draw.order, np.uint32).reshape(-1, 6)
    rules, count = rule["sorting"], len(held)
    size = 1 << max(count - 1, 0).bit_length()
    bits = np.full(size, rules["padding"][0], np.uint32)
    words = np.full((size, 2), rules["padding"][1:], np.uint32)
    words[:count] = held[:, 4:]
    if draw.sorting == 1:
        c = -np.asarray(view, np.float32).reshape(3, 4)[2]
        x, y, z = (np.ascontiguousarray(held[:, lane]).view(np.float32) for lane in range(3))
        bits[:count] = ((y * c[1] + x * c[0]) + z * c[2] + c[3]).view(np.uint32) ^ np.uint32(0x80000000)
    else:
        bits[:count] = (held[:, 3].astype(np.float32) / np.float32(rules["divisor"])).view(np.uint32)
    keys, every = bits.view(np.float32), np.arange(size)
    for stage in range(size.bit_length() - 1):
        for step in range(stage, -1, -1):
            low = every[every & 1 << step == 0]
            high = low | 1 << step
            a, b = keys[low], keys[high]
            swap = ((b <= a) & (a != b)) == ((low >> stage >> 1 & 1) == 0)
            low, high = low[swap], high[swap]
            keys[low], keys[high] = keys[high], keys[low]
            words[low], words[high] = words[high], words[low]
    return words[:count]


def ordered(draw: EffectDraw, part: str, rule: dict, view) -> bytes:
    words = particle_order(draw, rule, view)
    if part == "instances":
        return np.frombuffer(draw.instances, np.uint32).reshape(-1, rule["stride"] // 4)[words[:, 1]].tobytes()
    held = np.frombuffer(draw.indices, np.uint16)
    return b"".join(held[start:start + span].tobytes() for start, span in zip(
        (words[:, 0] & 0xFFFF).tolist(), (words[:, 0] >> 16).tolist()))


def sort_priorities(rule: dict, camera, draws) -> list[int]:
    held, f = rule["priority"], np.float32
    world, near, far = camera_world(camera.view), f(camera.near), f(camera.far)
    projection = np.zeros((4, 4), f)
    if camera.orthographic:
        projection[2, 2], projection[3, 2], projection[3, 3] = f(1) / (near - far), near / (near - far), f(1)
    else:
        projection[2, 2], projection[2, 3] = -far / (far - near), f(-1)
        projection[3, 2] = near * projection[2, 2]
    rows = transform_product(camera_view(world), projection)
    toward = (world[3, :3] - world[2, :3] * f(held["look"])) - world[3, :3]
    length = np.sqrt((toward[0] * toward[0] + toward[1] * toward[1]) + toward[2] * toward[2])
    unit = toward * (f(1) if length < f(EPSILON) else f(1) / length)
    place, bias = np.array([draw.place for draw in draws], f).reshape(-1, 3), np.array([draw.bias for draw in draws], f)
    place = np.where(((bias != 0) | np.isnan(bias))[:, None], place + unit * bias[:, None], place)
    z, w = (((place[:, 0] * rows[0, lane] + place[:, 1] * rows[1, lane]) + place[:, 2] * rows[2, lane]) + rows[3, lane]
            for lane in (2, 3))
    seen, full = (z > 0) & (w > 0), (1 << held["word"]) - 1
    ratio = np.minimum(z / np.where(seen, w, f(1)), f(1)).astype(np.float64)
    depth = np.where(seen, ratio * float(full), 0.0).astype(np.uint64)
    flipped = np.where([draw.front for draw in draws], depth, depth ^ np.uint64(full)) >> np.uint64(held["low"])
    low = np.array([draw.track for draw in draws], np.uint64) & np.uint64((1 << held["low"]) - 1)
    return (flipped << np.uint64(held["low"]) | low).tolist()


def flat_priority(rule: dict, draw: EffectDraw) -> int:
    low = rule["priority"]["low"]
    return min(draw.track, rule["flat"]["most"]) << low | draw.track & (1 << low) - 1


def mesh_sort(motion, rule: dict, made: MeshDraw) -> dict:
    blend, held = rule["priority"]["front"]["blend"], rule["priority"]["stencil"]
    shading = motion.constant.inputs[rule["mesh"]["shading"]] & (1 << blend["size"]) - 1
    if not made.offsets:
        return {"front": shading in blend["in"], "place": made.place}
    items = motion.constant.items
    stencil = int(motion.constant.value(held["item"], held["target"], motion.instances)) & 0xFF if (
        held["item"] in items and items[held["item"]][held["use"]]) else held["renderer"] * (shading in held["in"])
    return {"front": shading in blend["in"], "stencil": stencil}


def mesh_priorities(rule: dict, camera, draws) -> list[int]:
    held = rule["priority"]
    return [draw.stencil << held["word"] - held["low"] | priority >> held["low"] if draw.stencil else priority
            for draw, priority in zip(draws, sort_priorities(rule, camera, draws))]


def sort_inputs(motion, rule: dict, record: bytes, owner) -> dict:
    held = rule["priority"]
    (item, field), front = held["bias"], held["front"]
    blend = front["blend"]
    word = int.from_bytes(record[blend["at"]:blend["at"] + 4], "little") >> blend["low"] & (1 << blend["size"]) - 1
    place = (0.0, 0.0, 0.0) if owner is None else owner[12:15]
    return {"place": tuple(float(value) for value in (place if motion.prioritized else motion.engine.final()[12:15])),
            "bias": float(motion.constant.value(item, field, motion.instances)) if item in motion.constant.items
            else 0.0, "front": bool(record) and record[0] >> front["key"] & 1 == 1 and word in blend["in"]}


def _strips(emitter) -> tuple[list[int], list[int], list[int], list[bool]]:
    slots = [slot for slot, particle in enumerate(emitter.particles) if particle.alive]
    turns = (emitter.sequence.tail(slots, False)[4] >> emitter.sequence.rules["tail"]["rotate"] & 1).tolist() \
        if emitter.motion.worded and slots else [0] * len(slots)
    return (slots, [emitter.particles[slot].alpha for slot in slots], turns,
            [emitter.particles[slot].fresh for slot in slots])


def _stripped(emitter, made: tuple) -> tuple[bytes, bytes, bytes, list[int], bytes, bytes]:
    vertices, indices, lights, drawn, entries, sorts = made
    drawn = np.frombuffer(drawn, np.uint32).tolist()
    for slot in drawn:
        emitter.particles[slot].fresh = False
    return vertices, indices, lights, drawn, entries, sorts


def trail_geometry(emitter, rule: dict, material: bytes, per: int) -> tuple[bytes, bytes, bytes, list[int], bytes,
                                                                            bytes]:
    motion, trails = emitter.motion, rule["trails"]
    flags = sum(passes(test, motion.constant.inputs, motion.words) << bit for bit, test in trails["flags"])
    return _stripped(emitter, motion.engine.trails(
        *_strips(emitter), flags, lit_head(motion, material, rule["lighting"]),
        motion.keys.index(trails["scroll"]) if trails["scroll"] in motion.keys else -1, per))


def ribbon_geometry(emitter, rule: dict, material: bytes, per: int) -> tuple[bytes, bytes, bytes, list[int], bytes,
                                                                             bytes]:
    motion, ribbons = emitter.motion, rule["ribbons"]
    flags = sum(passes(test, {}, motion.words) << bit for bit, test in ribbons["flags"]) | (
        struct.unpack_from("<Q", material)[0] >> ribbons["quad"] & 1) << 4
    scroll, unit = (motion.keys.index(name) if name in motion.keys else -1 for name in ribbons["steps"])
    return _stripped(emitter, motion.engine.ribbons(
        *_strips(emitter), flags, lit_head(motion, material, rule["lighting"]), scroll, unit, ribbons["basing"],
        per))


def ribbon_feed(motion, rule: dict, part: str, number: int, capacity: int) -> tuple | None:
    if passes(rule["temporal"]["apart"], {}, motion.words):
        return None
    item = next(name for name in motion.constant.items if name in rule[part]["grid"])
    grid, fields = rule[part]["grid"][item], motion.constant.items[item]
    count = fields[grid["points"]] + grid.get("add", 0)
    if "range" in grid:
        count = max(grid["range"][0], min(count & 0xFFFFFFFF, grid["range"][1]))
    rows = (count - 1) * fields[grid["spline"]] + count if "spline" in grid else count
    return temporal(motion, rule["temporal"], number, capacity, [],
                    rows * (fields[grid["across"][0]] + grid["across"][1]) if "across" in grid else rows,
                    grid.get("sided", True))


def ribbon_drawn(run, packs: Packs, emitters: dict, part: str) -> EffectDraw | None:
    emitter, rule = run.emitter, packs.rule
    motion = emitter.motion
    material = motion.material.current(motion.instances, motion.engine.final(), 0)
    feed = ribbon_feed(motion, rule, part, emitters.setdefault(id(emitter), (emitter, len(emitters)))[1],
                       len(emitter.particles))
    geometry = {"ribbons": ribbon_geometry, "trails": trail_geometry}[part]
    vertices, indices, lights, slots, entries, sorts = geometry(emitter, rule, material, feed[2] if feed else 0)
    if not vertices:
        return None
    key, stride = struct.unpack_from("<Q", material)[0], rule[part]["stride"]
    mode = sorting(rule, key)
    order = strip_order(sorts, mode) if mode else b""
    columns = motion.vertices(slots, [emitter.particles[slot].alpha for slot in slots], emitter.sequence, True)
    header = struct.pack("<IIQ", 0, len(emitter.particles), 0) + motion.headers
    temporal_ = (*feed[:4], entries) if feed and lights else None
    if passes(rule["material"][part], {}, motion.words):
        mdf, program, textures, rows, user = material_parts(emitter, rule, key, slots)
        return EffectDraw(run.track.index, mdf, program, 0, vertices, bytes(motion.constant.data), columns, header,
                          textures, b"", lights, temporal_, indices=indices, material=mdf, rows=rows, user=user,
                          layer=solid_layer(motion, rule["material"]), stride=stride, sorting=mode, order=order)
    pack, program, textures, precalc, lit_target = programmed(motion, packs, key)
    return EffectDraw(run.track.index, pack, program, 0, vertices, bytes(motion.constant.data), columns, header,
                      textures, b"", lights, temporal_, precalc, lit_target, indices, stride=stride, sorting=mode,
                      order=order, **dissolved(motion, rule))


def programmed(motion, packs: Packs, key: int) -> tuple[str, int, tuple, int, bool]:
    rule, words, items, held = packs.rule, motion.words, motion.constant.items, packs.rule["dissolve"]
    shader, perpixel = items[rule["shader"]["item"]], rule["perpixel"]
    picked = perpixel["slots"][bool(motion.constant.inputs[perpixel["switch"]])]
    slot = (picked if key >> held["perpixel"] & 1 else held["slot"]) if held_test(motion, *held["test"]) else (
        0 if key & 1 else 2 * rule["ssr"] + (not key >> rule["soft"] & 1))
    precalc = shader[rule["shader"]["programs"]][picked] if all(key >> bit & 1 for bit in perpixel["bits"]) else 0
    texture, uvs = rule["texture"], motion.constant.uvs
    index, unit = words[texture["word"]] >> texture["low"] & 0xFF, texture["unit"]
    textures, fluid = (), passes(texture["fluid"], {}, words)
    if texture["item"] in items and not fluid:
        held = sequence_texture(uvs, index)
        textures = tuple((name, getattr(held, part)) for name, part in texture["slots"].items()
                         if held is not None and getattr(held, part))
    elif not fluid and passes(unit["test"], {}, words) and any(motion.units):
        textures = tuple((name, getattr(held, unit["part"])) for name, layer in zip(unit["slots"], unit["layers"])
                         if (held := sequence_texture(motion.units[items[unit["item"]][layer]], index)) is not None
                         and getattr(held, unit["part"]))
    if key >> unit["key"] & 1:
        textures += tuple((name, unit["default"]) for name in unit["slots"] if name not in dict(textures))
    return (packs.paths[shader[rule["shader"]["pack"]]], shader[rule["shader"]["programs"]][slot], textures, precalc,
            bool(key >> perpixel["lit"] & 1))


def word(constant, member: str) -> int:
    return struct.unpack_from("<I", constant.data, constant.places[member])[0]


def gpu_drawn(run, packs: Packs) -> GpuDraw:
    emitter, rule = run.emitter, packs.rule["gpu"]
    motion, device = emitter.motion, emitter.device
    vs, texture, light = motion.vs, rule["texture"], rule["lighting"]
    kind = next(kind for owner, kind in rule["types"].items() if owner in motion.constant.items)
    cut, held = kind["cutout"], emitter.item_buffer.current
    cutting = cut is not None and cut["item"] in held and held[cut["item"]][cut["flag"]]
    case = next(case for case in rule["cases"] if all(word(vs, member) >> low & 1 for member, low in case["when"]))
    index = case["depth"] if word(vs, rule["depth"][0]) >> rule["depth"][1] & 1 else case["flat"]
    index += case["blend"] * (word(vs, rule["blend"][0]) >> rule["blend"][1] & 1)
    name, early, low, high = rule["ssr"]
    index += (low if index < early else high) * bool(vs.inputs[name])
    held = sequence_texture(vs.uvs, motion.words[texture["word"]] >> texture["low"] & 0xFF)
    path = getattr(held, texture["part"]) if held is not None and getattr(held, texture["part"]) else \
        texture["default"]
    gate, bit = light["gate"]
    lighting = kind["lighting"][bool(vs.inputs[light["fog"]])] if word(vs, gate) >> bit & 1 else ""
    flag, low = rule["sort"]["flag"]
    return GpuDraw(run.track.index, cut["pack"] if cutting else kind["pack"], kind["names"][index],
                   cut["vertices"] if cutting else rule["vertices"], min(device.capacity * device.per, kind["most"]),
                   bytes(vs.data[:rule["size"]]), ((texture["slot"], path),),
                   tuple(zip(cut["tables"], packs.cutouts(vs.uvs))) if cutting else (), lighting,
                   device.capacity if word(vs, flag) >> low & 1 else 0, device,
                   emitter.item_buffer, len(device.inputs))


def temporal(motion, rule: dict, number: int, capacity: int, firsts: list[bool], points: int = 0,
             sided: bool = True) -> tuple | None:
    shader = motion.constant.items.get(rule["item"])
    side = None if shader is None else rule["sides"].get(str(shader[rule["lighting"]]))
    if side is None or not shader[rule["flag"]] or passes(rule["apart"], {}, motion.words):
        return None
    delays = [np.float32(motion.constant.value(rule["item"], name, motion.instances)) for name in rule["delays"]]
    per = side * side if not points else points if not sided else points - 1 if side == 1 else (
        (points - 1) * (side - 1) + 1) * side
    return number, capacity * per, per, np.array(delays, np.float32).tobytes(), bytes(firsts)


def ribbon_indices(temporal: tuple, start: int) -> bytes:
    held = np.frombuffer(temporal[4], np.uint32)
    return np.where(held == 0xFFFFFFFF, held, held + np.uint32(start)).astype(np.uint32).tobytes()


def light_indices(instances: bytes, temporal: tuple, start: int, stride: int) -> bytes:
    _number, count, per, _delays, firsts = temporal
    held, words = np.full(count, 0xFFFFFFFF, np.uint32), np.frombuffer(instances, np.uint32).reshape(-1, stride // 4)
    steps, first = np.arange(per, dtype=np.uint32), np.frombuffer(firsts, np.uint8).astype(np.uint32) << 31
    held[(words[:, :1] * per + steps).ravel()] = ((words[:, 6:] + start + steps) | first[:, None]).ravel()
    return held.tobytes()


def frame_draws(runs, packs: Packs, refused: dict, emitters: dict,
                frame: int) -> tuple[list[EffectDraw], list[GpuDraw], list[MeshDraw]]:
    out, gpus, meshes, rule = [], [], [], packs.rule
    for run in runs:
        emitter = run.emitter
        motion = emitter.motion
        if motion is None or motion.unbuilt:
            continue
        gpu = passes(rule["gpu"]["kinds"], {}, motion.words) and emitter.device is not None
        if emitter.stepped:
            (motion.vs if gpu else motion.constant).current(motion.instances, motion.engine.final(),
                                                            emitter.readings.delta)
            if motion.tint is not None:
                motion.tint.current(motion.instances, motion.engine.final(), emitter.readings.delta)
            if emitter.device is not None and emitter.device.waiting:
                motion.vs.current(motion.instances, motion.engine.final(), emitter.readings.delta)
                emitter.device.construct(bytes(motion.vs.data[:rule["gpu"]["size"]]))
        if id(motion) not in refused and (emitter.stepped or emitter.device is None):
            refused[id(motion)] = refusals(emitter, packs)
        if not emitter.drawn or not motion.visible or refused.get(id(motion), True):
            continue
        counts, own = (len(out), len(gpus), len(meshes)), None
        if emitter.flat:
            if (made := flat_drawn(run, packs)) is not None:
                out.append(made)
        elif gpu:
            gpus.append(gpu_drawn(run, packs))
        elif passes(rule["node"]["kinds"], {}, motion.words):
            gpus.append(node_drawn(run, rule["node"], GpuDraw))
        elif passes(rule["gpu_mesh"]["kinds"], {}, motion.words):
            meshes += gpu_mesh_drawn(run, rule)
        elif passes(rule["mesh"]["kinds"], {}, motion.words):
            meshes += mesh_drawn(run, rule["mesh"], rule["lighting"], rule["temporal"], emitters, frame)
            own = partial(mesh_sort, motion, rule)
        elif (part := strip_part(rule, motion.words)) is not None and (
                made := ribbon_drawn(run, packs, emitters, part)) is not None:
            out.append(made)
        elif passes(rule["material"]["kinds"], {}, motion.words) and (
                made := material_drawn(run, packs, emitters)) is not None:
            out.append(made)
        elif passes(rule["kinds"], {}, motion.words) and (made := drawn(run, packs, emitters)) is not None:
            under = rule["under"]
            out.append(replace(made, layer=under["layer"], textures=made.textures + tuple(under["textures"].items()))
                       if passes(under["test"], {}, motion.words) else made)
        record = bytes(motion.material.data) if len(out) > counts[0] else b""
        sort = sort_inputs(motion, rule, record, emitter.owner)
        for held, start, subs in zip((out, gpus), counts, (() if emitter.flat else rule["subs"]["order"],
                                                           rule["gpu"]["subs"])):
            held[start:] = [replace(made, **sort, **sub_of(motion, subs)) for made in held[start:]]
        if record:
            key = int.from_bytes(record[:8], "little")
            marks = {name: bool(key >> bit & 1) for name, bit in rule["order"]["keys"].items()}
            out[counts[0]:] = [made if made.material else replace(made, **marks) for made in out[counts[0]:]]
        meshes[counts[2]:] = [replace(made, **sort | (own(made) if own else {})) for made in meshes[counts[2]:]]
    return out, gpus, meshes
