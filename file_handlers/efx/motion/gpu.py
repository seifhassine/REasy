"""See docs/internals/efx-motion.md, GPU particles."""

from __future__ import annotations

import struct

import numpy as np

lazy import fastparticles

lazy from file_handlers.mdf.mdf_file import material_flag

from ...engine_math import affine_inverse, euler_quaternion, euler_rotation, transform_product
from ..playback.generator import member, truncated
from ..playback.gpu import spawn_words, stage_life, stage_record
lazy from ..playback.gpu_sequence import listed, rect
lazy from ..playback.materials import material_values
from ..records import EXTERN
from .plan import Instance, members, written, zeros
from .contour import Contour, flagged
from .trail import trail_data, trailed

F = np.float32
MASK = 0xFFFFFFFF
_ROWS: dict[int, tuple] = {}


def real(value) -> int:
    return struct.unpack("<I", struct.pack("<f", F(value)))[0]


def scale(matrix) -> F:
    rows = np.asarray(matrix, F).reshape(4, 4)[:3, :3]
    return max(np.sqrt((row[0] * row[0] + row[1] * row[1]) + row[2] * row[2]) for row in rows)


def writer_rows(held: list, wholes=()):
    found = _ROWS.get(id(held))
    if found is None:
        found = _ROWS[id(held)] = held, fastparticles.Rows(held, tuple(wholes))
    return found[1]


def record(fields: dict, writer: dict) -> bytes:
    words = [0] * (writer["size"] // 4)
    writer_rows(writer["fields"]).apply(words, fields, False)
    for name, held, cased in writer.get("cases", ()):
        if fields[name] in held:
            writer_rows(cased).apply(words, fields, True)
    return struct.pack(f"<{len(words)}I", *words)


def unbuilt(items: dict[str, dict], rules: dict) -> list[str]:
    found = [f"{name}: {member} {items[name][member]}" for name, member, held in rules["unbuilt"]
             if name in items and items[name][member] in held]
    rule = rules["velocity"]
    fields = items.get(rule["item"])
    if fields is not None and fields[rule["type"]] == 1 and rule["shape"] not in items and rule["meshed"] in items and (
            any(value != 1.0 for value in fields[rule["sized"]])) and any(
            items[rule["meshed"]][name] != value for name, value in rules["device"]["contour"]["local"]):
        found.append(f"{rule['item']}: {rule['type']} 1 turns by {rule['meshed']}'s local scale and rotation, "
                     "which no shipped file sets")
    return found


def derived(items: dict[str, dict], rules: dict, inputs: dict) -> dict[str, dict]:
    rule, out, field = rules["velocity"], {name: dict(fields) for name, fields in items.items()}, rules["field"]
    if field["item"] in out:
        out[field["item"]]["@turn"] = euler_rotation(out[field["item"]][field["turn"]])
    lit = rules["coefficients"]
    if lit["item"] in out:
        pair = [out[lit["item"]][name] for name in lit["items"]]
        out[lit["item"]]["@coefficients"] = pair if all(value >= 0 for value in pair) else [
            inputs[name] for name in lit["renderer"]]
    fields = items.get(rule["item"])
    if fields is None:
        return out
    kind, shape = fields[rule["type"]], items.get(rule["shape"])
    spin = shape["@spin"] if kind == 1 and shape is not None else (0.0, 0.0, 0.0, 1.0)
    code = rule["codes"][kind] if kind != 1 else rule["shaped"] if shape is not None or rule["meshed"] in items and any(
        value != 1.0 for value in fields[rule["sized"]]) else 0
    if code is None:
        code = int(any(name in items for name in rule["bound"]) or any(fields[name] for name in rule["delays"]))
    out[rule["item"]] |= {"@frame": spin, "@code": code}
    return out


def typed(items: dict[str, dict], rules: dict, scale, rewritten: set[str]) -> dict[str, dict]:
    out = dict(items)
    for name, rule in rules["types"].items():
        if name in items:
            fields, source = items[name], rule["range" if items[name][rule["ranged"]] else "color"]
            unscaled = fields[rule["unscaled"]] and name not in rewritten
            out[name] = fields | {"@scale": F(1) if unscaled else F(scale)} | {
                f"@second.{part}": member(fields, f"{source}.{part}") for part in "rgba"}
    rule = rules["lightning"]
    if rule["item"] in out:
        out[rule["item"]] = out[rule["item"]] | lightning(out[rule["item"]], rule)
    rule = rules["path"]
    if rule["item"] in out:
        out[rule["item"]] = out[rule["item"]] | path(out, rule)
    if rules["inverse"] in out:
        out[rules["inverse"]] = out[rules["inverse"]] | {
            "@inverse": fastparticles.inverse(tuple(map(float, out[rules["inverse"]]["@final"])))}
    rule = rules["plane"]
    if rule["item"] in out:
        out[rule["item"]] = out[rule["item"]] | plane(out[rule["item"]], rule)
    return out


def turned(angles, order: int) -> np.ndarray:
    r = [F(value) for value in fastparticles.rotation(tuple(float(angle) for angle in angles), int(order))]
    return np.array([[*r[0:3], 0], [*r[3:6], 0], [*r[6:9], 0], [0, 0, 0, 1]], F)


def plane(fields: dict, rule: dict) -> dict:
    final, order, zero = np.asarray(fields["@final"], F).reshape(4, 4), fields[rule["order"]], F(0)
    at, turn = [F(value) for value in fields[rule["position"]]], [F(value) for value in fields[rule["rotation"]]]
    if fields[rule["space"]]:
        at = list(((at[0] * final[0, :3] + at[1] * final[1, :3]) + at[2] * final[2, :3]) + final[3, :3])
        turn = fastparticles.angles(tuple(map(float, transform_product(turned(turn, order), final).reshape(16))),
                                    int(order), rule["quarter"])
    rows, face = turned(turn, order), turned(fields[rule["face"]], order)
    normal = list((zero * rows[0, :3] + rows[1, :3]) + zero * rows[2, :3])
    if fields["@mirror"]:
        at[0], normal[0] = -at[0], -normal[0]
    return {"@at": at, "@normal": normal, "@face": list((zero * face[0, :3] + zero * face[1, :3]) + face[2, :3])}


def lightning(fields: dict, rule: dict) -> dict:
    final = np.asarray(fields["@final"], F).reshape(4, 4)
    rows = [np.sqrt((row[0] * row[0] + row[1] * row[1]) + row[2] * row[2]) for row in final[:3]]
    undo, joints = affine_inverse(final), fields["@joints"]
    out = {f"@point{at}": [F(value) for value in transform_product(
        final if joint is None else np.asarray(joint, F).reshape(4, 4), undo).reshape(16)]
        for at, joint in enumerate(joints)}
    out["@width"] = [F(value) * F(fields["@scale"]) * F(rule["half"]) for value in fields[rule["width"]]]
    for name, loose, joint in zip(rule["points"], rule["loose"], joints):
        at = [F(fields[f"{name}.{axis}"]) for axis in "xyz"]
        out[f"@{name}"] = [F(0)] * 3 if joint is not None else [value / row for value, row in zip(at, rows)] if \
            fields[loose] else at
    words, divided = [], 0
    for shape, used, loose in zip(rule["shapes"], rule["used"], rule["loose"]):
        if not fields[used]:
            words += [0] * rule["block"]
            continue
        matrix = [F(value) for value in fastparticles.rotation(
            tuple(fields[f"{shape}.localRotation.{axis}"] for axis in "xyz"), fields[f"{shape}.rotationOrder"])]
        if fields[loose]:
            matrix = [value * (F(1) / rows[at // 3]) for at, value in enumerate(matrix)]
        kind = fields[f"{shape}.initialShapeType"]
        first, second, code = (fields[f"{shape}.{held}"] if isinstance(held, str) else held
                               for held in rule["kinds"].get(str(kind), rule["kinds"]["other"]))
        divided |= kind == 0 and first != 0
        words += [real(value) for value in matrix] + [
            real(fields[f"{shape}.range{axis}.{part}"]) for axis in "XYZ" for part in "sr"] + [
            first & MASK, second & MASK, code]
    return out | {"@shapes": words, "@divided": int(divided) << rule["divided"], "@twigs": twigs(fields, rule),
                  "@steps": sum(int(member(fields, name)) for name in rule["steps"]) & MASK,
                  "@aligned": fields[rule["capacity"]] + rule["group"] - 1 & -rule["group"] & MASK}


def twigs(fields: dict, rule: dict) -> int:
    count = fields[rule["twigs"]]
    return (1 << count) + 1 & MASK if 0 <= count < 32 else 1


def path(items: dict[str, dict], rule: dict) -> dict:
    fields, other = items[rule["item"]], rule["other"]
    x, y, z, w = (F(value) for value in euler_quaternion([fields[f"{rule['rotation']}.{axis}"] for axis in "xyz"]))
    x2, y2, z2, one = x + x, y + y, z + z, F(1)
    d = [(one - y * y2) - z * z2, (one - x * x2) - z * z2, (one - x * x2) - y * y2]
    a, b = [x * z2 + w * y2, x * y2 + w * z2, y * z2 + w * x2], [x * z2 - w * y2, x * y2 - w * z2, y * z2 - w * x2]
    sx, sy, sz = (F(fields[f"{rule['scale']}.{axis}"]) for axis in "xyz")
    rows = [[sx * d[0], sx * a[1], sx * b[0]], [sy * b[1], sy * d[1], sy * a[2]], [sz * a[0], sz * b[2], sz * d[2]]]
    at = [F(fields[f"{rule['position']}.{axis}"]) for axis in "xyz"]
    return {"@frame": [value for column in range(3) for value in (*(row[column] for row in rows), at[column])],
            "@points": [F(point[name]) for point in fields[rule["points"]] for name in rule["point"]],
            "@count": (len(fields[rule["points"]]) & 0xFF) << rule["count"],
            "@other": (items[other["item"]][other["flag"]] & 1) << other["at"] if other["item"] in items else 0}


def meshed(name: str, fields: dict, items: dict[str, dict], rule: dict, resources, options: dict) -> dict | str:
    mesh, mdf = resources(fields[rule["mesh"]]), resources(fields[rule["material"]])
    if mesh is None or mdf is None:
        return f"{fields[rule['mesh' if mesh is None else 'material']]} not found"
    head, deformable = mesh.header, fields[rule["deformable"]]
    if head.magic != rule["magic"] or head.buffer_count != 1 or deformable:
        return f"mesh {head.magic:#x} with {head.buffer_count} streams, deformable {deformable}"
    groups = mesh.meshes[0].lods[0].mesh_groups
    counts = [len(group.submeshes) for group in groups]
    material, count = mdf.materials[0], fields[rule["count"]] if fields[rule["recalc"]] & 1 else 0
    offsets = [next((row.param_rel_offset for row in material.parameters if row.ascii_hash == rule[key]), -1) & MASK
               for key in ("color", "intensity")]
    most, pick, capacity = max(counts, default=0), rule["instance"], fields[rule["count"]]
    single = capacity <= pick["warp"] or material.header.shader_type in pick["single"] or material_flag(
        material.header.material_flags, mdf.file_version, pick["rough"])
    return {"@color": offsets[0], "@intensity": offsets[1], "@draws": len(counts) * most,
            "@shaded": int(material.header.shader_type == rule["shaded"]), "@most": most,
            "@recalc": int(bool(head.normal_recalc_offset) and count != 0),
            "@animated": int(any(len(items.get(name, {}).get(key, ())) for name, key in rule["animated"])),
            "@fixed": int(options[rule["speed"]]), "@cbsize": len(material_values(material)[0]), "@parts": len(groups),
            "@instance": 0 if single else 1 if capacity <= pick["split"] else 2,
            "@bounding": struct.pack("<3fi", 0.0, 0.0, mesh.meshes[0].bounding_sphere[3], len(groups)),
            "@template": b"".join(struct.pack("<3IiI", *(
                (group.submeshes[at].indices_count, 0, group.submeshes[at].faces_index_offset,
                 group.submeshes[at].verts_index_offset, 0) if at < len(group.submeshes) else (0,) * 5))
                for group in groups for at in range(most))} | (
        trailed(fields, mesh, rule["trail"]) if name == rule["trail"]["item"] else {})


def layout(items: dict[str, dict], rules: dict) -> tuple[bytes, dict[str, tuple[int, int]], int, int]:
    table, particles, at, unit, offsets = [MASK] * 22, bytearray(b"\xff" * 64), rules["start"], 0, {}
    for name in items:
        if name not in rules["layout"]:
            continue
        row = list(rules["layout"][name])
        for conditions, factor, step, place in rules["terms"].get(name, ()):
            if all(items[name][held] in values for held, values in conditions):
                row[place] += step * (1 if factor is None else int(member(items[name], factor)))
        kind, size, per = row
        table[kind // 3] = table[kind // 3] & ~(1023 << 10 * (kind % 3)) | (at >> 2) << 10 * (kind % 3)
        offsets[name], at = (at, size), at + size
        if per:
            particles[kind], unit = unit >> 2, unit + per
    return struct.pack("<22I", *table) + bytes(particles), offsets, unit, at


def vertex(items: dict[str, dict], rules: dict) -> tuple[bytes, int]:
    offsets, total = [0xFFFF] * 32, 0
    for name, fields in items.items():
        attribute, size, _ = next(case for case in rules["vertex"].get(name, [[-1, 0, []]])
                                  if all(fields[held] in values for held, values in case[2]))
        if attribute >= 0:
            offsets[attribute], total = total, total + size
    return bytes(offset >> 2 & 0xFF for offset in offsets), total


def lives(fields: dict, entry: dict) -> list[int]:
    out = []
    for life in entry["lives"]:
        held = stage_record(fields, life)
        out += [MASK] * 4 if held is None else [span << 16 | base for base, span in held[0][:3]] + [held[1] << 29]
    return out


def life_words(life, rules: dict) -> list[int] | None:
    if life is None:
        return None
    record, kind = stage_life(life, rules)
    (base, span), held = record[3], [length << 16 | start for start, length in record[:3]]
    return held + [kind << 29 | span << 16 | base]


def exported(items: dict[str, dict], motion) -> dict[str, dict]:
    return {name: fields if name not in motion.keys else fields | {
        f"@{key}": value for key, value in motion.engine.instance(motion.keys.index(name)).items()}
        for name, fields in items.items()}


def contour_refusal(rule: dict, held: dict, animated: list[str], own: str, mirrored: str, mesh) -> str | None:
    if animated:
        return f"{animated[0]}: its changes to the emitter's properties are not read"
    if mirrored:
        return "a mirror mesh (meshMirrorPath): no shipped holder"
    if own and mesh[0] is None:
        return f"{own} not found"
    if own and (flagged(mesh[0], rule["skinned"]) or any(held[name] != value for name, value in rule["local"])):
        return "an assigned mesh skinned or turned: no shipped holder"
    if mesh is None:
        return "no owner mesh: the game skips the emitter's whole update"
    return "a static colour map: no shipped holder" if held[rule["colour"]] else None


class Items:
    def __init__(self, items: dict[str, dict], rules: dict, playback: dict, after: set[str], motion, capacity: int,
                 field: dict[str, dict] | None = None, device=None, uvs=None, resources=None,
                 world: float | None = None, solid=None, view=None, tables=None, mesh=None):
        self.rules, self.playback, self.timed, self.capacity = rules, playback, "Life" not in after, capacity
        self.world, self.solid, self.view = world, solid, view
        self.flagged = {f"@{name}": int(held) for name, held in motion.flags.items()} | {"@mirror": int(motion.mirror)}
        self.rewritten = {name for name, later in rules["rewritten"].items() if later in items}
        self.fields = {name: fields for name, fields in items.items() if name in rules["layout"] and name not in after}
        self.fields |= {name: self.fields[name] | {f"{key}.{part}": member(self.fields[name], f"{field}.{part}")
                                                   for key, field in rule["kept"].items() for part in "rgba"}
                        for name, rule in rules["types"].items() if name in self.fields and "kept" in rule}
        rule, self.field, self.coprocess, field = rules["field"], None, None, field or {}
        if rule["item"] in self.fields:
            kind = next((kind for kind in rule["kinds"] if kind in field), rule["none"])
            held, found = self.fields[rule["item"]], field.get(kind, {})
            path = found.get(rule["path"])
            width = max(device.size(path)) if device is not None and path else 0
            self.fields[rule["item"]] = held | {name: found[name] for flag, name in rule["replaced"]
                                                if name in found and not held[flag]} | {
                "@field": kind, "@texel": F(1) / F(width) if width else F(np.inf)}
            self.field = kind, path
        rule = rules["mesh"]
        meshes = {name: meshed(name, self.fields[name], items, rule, resources, playback["options"])
                  for name in set(self.fields) & set(rule["types"])}
        self.fields = {name: fields | meshes.get(name, {}) for name, fields in self.fields.items()
                       if not isinstance(meshes.get(name), str)}
        rule = rules["lightning"]
        if rule["item"] in self.fields:
            self.fields[rule["item"]] = self.fields[rule["item"]] | {"@twigs": twigs(self.fields[rule["item"]], rule)}
        rule, self.uvs = rules["sequence"], uvs
        self.unfound = [self.fields[rule["item"]][rule["path"]]] if rule["item"] in self.fields and uvs is None else []
        self.cutout = any(items[name][held] for name, held in rule["cutout"] if name in items)
        whole = exported(items, motion)
        self.header, self.offsets, self.unit, self.end = layout(whole, rules)
        self.vertex, self.total = vertex(whole, rules)
        kind = next((rules["types"][name] for name in items if name in rules["types"]), {})
        self.unwritten = [name for name in self.fields if self.offsets[name][1] and name != rules["life"]
                          and name not in rules["writers"] | kind.get("writers", {})] + [
            f"{name}: {held}" for name, held in meshes.items() if isinstance(held, str)] + unbuilt(items, rules)
        rule = rules["device"]["depth"]
        self.unwritten += [f"{rule['item']}: no view"] * (rule["item"] in self.fields and view is None)
        self._contour(items, rules["device"], device, resources, mesh)
        rule, unified = rules["device"]["unified"], bytearray()
        for name, lists in rule["tables"].items():
            for listed_name in lists if name in self.fields else ():
                table = tables.get((name, listed_name))
                rows = [] if table is None else table.rows
                self.fields[name] = self.fields[name] | {f"@{listed_name}": 0 if table is None else len(unified),
                                                         f"@{listed_name}.rows": len(rows)}
                unified += struct.pack(f"<{sum(map(len, rows))}f", *(value for row in rows for value in row))
        self.unified = bytes(unified).ljust(rule["least"], b"\0")
        rule = rules["clip"]
        held = items.get(rule["item"]) if rule["owner"] in self.fields else None
        handles = ("startX", "startY", "endX", "endY")
        self.clip, self.clock = None if held is None else (held[rule["loop"]], F(held[rule["last"]]), {
            track["name"]: tuple(value for key in track["keys"] for value in (
                key["frame"], key["interpolatorType"], key["value"], *(key.get(handle, 0.0) for handle in handles)))
            for track in held["clip"] if "name" in track}), None
        if held is not None:
            self.unwritten += sorted({f"{rule['item']}: clip {reason}" for track in held["clip"] if "name" in track
                                      for reason in [f"type {track['type']}"] * (track["type"] != rule["kind"])
                                      + [f"mode {key['interpolatorType']}" for key in track["keys"]
                                         if key["interpolatorType"] in rule["unread"]]})
            self.unwritten += [f"{rule['item']} with {name}" for name in rule["with"] if name in items]
        self.inputs = self.context = self.packed_records = self.packed_constants = self.previous = None
        self.velocity = np.zeros(3, F)
        self.head = MASK
        for name in set(self.fields) & set(rules["members"]):
            if name not in motion.owned and not any(key.endswith(EXTERN) and value is not None
                                                    for key, value in self.fields[name].items()):
                continue
            rule = {"members": rules["members"][name]}
            motion.instances[name] = Instance(*members(rule, self.fields[name], zeros(motion.version, name),
                                                       motion.parameters), motion.parameters)

    def _contour(self, items: dict, rules: dict, device, resources, mesh) -> None:
        rule, self.contoured, self.deformed, self.posed = rules["contour"], None, None, (None, None)
        if rule["item"] not in self.fields:
            self.assigned = False
            return
        held, animated = self.fields[rule["item"]], [name for name in rule["animated"] if name in items]
        path, (own, mirrored) = held[rule["mask"][1]] if held[rule["mask"][0]] else "", (
            held[name] for name in rule["assigned"])
        self.assigned, mesh = bool(own), (resources(own), ()) if own else mesh
        why = contour_refusal(rule, held, animated, own, mirrored, mesh)
        made = None if why is not None else Contour(held, *mesh, rule, rules["random"], device.texture(
            path) if device is not None and path else None)
        why = made.held if made is not None and isinstance(made.held, str) else why
        self.unwritten += [f"{rule['item']}: {why}"] * (why is not None)
        self.contoured = None if why is not None else made
        if self.contoured is None:
            del self.fields[rule["item"]]
        else:
            self.fields[rule["item"]] = held | made.words | {key: F(1.0) if (value := F(held[name])) != value
                                                             else min(max(value, F(0)), F(1))
                                                             for key, name in rule["clamped"].items()}

    def update(self, motion, life, owner, joints, sequence, starting: bool, delta) -> None:
        final, steps = motion.engine.final(), motion.rules["steps"]
        current = {name: held if name not in motion.instances else written(
            {"members": self.rules["members"][name]} if name in self.rules["members"] else steps[name], held,
            motion.instances[name].held) for name, held in self.fields.items()}
        rule = self.rules["lightning"]
        if rule["item"] in current:
            names = [motion.partners.get(name, name) for name in (current[rule["item"]][key] for key in rule["joints"])]
            current[rule["item"]] |= {"@joints": [joints.get(name) if joints is not None and name else None
                                                  for name in names]}
        if self.clip is not None:
            current[self.rules["clip"]["owner"]] = self.clipped(current[self.rules["clip"]["owner"]], starting, delta)
        rule = self.rules["sequence"]
        if rule["item"] in current:
            solved = {} if sequence is None else dict(zip(rule["solved"], map(tuple, sequence.ranges)))
            held = current[rule["item"]] | solved
            number, sequences = member(held, rule["number"]), self.uvs.sequences
            patterns = sequences[min(number & 0xFF, len(sequences) - 1)].patterns if sequences else ()
            left, top, right, bottom = (F(value) for value in (
                (patterns[0].left, patterns[0].top, patterns[0].right, patterns[0].bottom) if patterns else (0,) * 4))
            cols, rows = rect(number, self.uvs, True)
            with np.errstate(all="ignore"):
                start = top / (bottom - top) * cols + left / (right - left)
            cutout = self.cutout and self.uvs.header.attributes & 1 and not held[rule["blend"]]
            first = sum(entry.pattern_count for entry in sequences[:min(number & 0xFF, len(sequences) - 1)])
            current[rule["item"]] = held | {
                "@cell": (cols, rows), "@patterns": listed(number, self.uvs), "@cutout": int(bool(cutout)),
                "@start": truncated(start), "@first": first if cutout else 0}
        fields = {name: held | {"@final": final, "@mirror": int(motion.mirror and name not in self.rewritten)}
                  for name, held in derived(exported(current, motion), self.rules, motion.constant.inputs).items()}
        rule = self.rules["inherit"]
        if rule["item"] in fields:
            held, at = fields[rule["item"]], np.asarray(final, F).reshape(4, 4)[3, :3]
            if held[rule["local"]] and owner is not None:
                at = at - np.asarray(owner, F).reshape(4, 4)[3, :3]
            if held[rule["flag"]] and self.previous is not None:
                moved, (low, high) = at - self.previous, (F(value) for value in held[rule["range"]])
                length = np.sqrt(moved[2] * moved[2] + (moved[0] * moved[0] + moved[1] * moved[1]))
                self.velocity = moved * (F(1) / length) * (low if length < low else length if length < high else high) \
                    if length > F(rule["epsilon"]) else np.zeros(3, F)
            if held[rule["flag"]]:
                self.previous = at
            fields[rule["item"]] = held | {"@inherit": tuple(self.velocity)}
        self.inputs, self.packed_records = (typed(fields, self.rules, scale(final), self.rewritten),
                                            life_words(life, self.playback["gpu"]) if self.timed else None), None
        if self.field is not None:
            spec, item = self.rules["device"]["fields"][self.field[0]], self.rules["field"]["item"]
            smooth = struct.unpack_from("<f", self.records[item], spec["smoothing"])[0] > 0
            self.coprocess = spec["programs"][int(member(fields[item], spec["fractal"]))][smooth]
        self.current, self.final, self.posed = fields, final, (transform_product(np.eye(4, dtype=F), np.asarray(
            final, F).reshape(4, 4)).ravel() if self.assigned else owner, joints)

    def clipped(self, fields: dict, first: bool, delta) -> dict:
        (loop, last, tracks), rule = self.clip, self.rules["clip"]
        names = self.rules["members"][rule["owner"]]
        held = {key: list(value) if isinstance(value := fields[name], (list, tuple)) else [value]
                for key, name in names.items()}
        self.clock = [loop, F(0), F(0)] if first else self.clock
        loop, before, now = self.clock
        for track, key, side in rule["kinds"][fields["@field"]] + rule["lanes"]:
            value = None if track not in tracks else fastparticles.sample(tracks[track], before, now, held[key][side])
            held[key][side] = held[key][side] if value is None else F(value)
        for flag, key, lanes, (into, back) in rule["vectors"]:
            if fields[flag] and any(track in tracks for track in lanes):
                for side, track in enumerate(lanes):
                    value = None if track not in tracks else fastparticles.sample(tracks[track], before, now, 0.0)
                    held[key][side] = (F(held[key][side]) * F(into) if value is None else F(value)) * F(back)
        if loop in (0, 1):
            self.clock[0] = 0
        else:
            later = F(delta) * F(rule["rate"]) + now
            if later > last:
                loop -= loop != -1
                now = later = last if loop == 1 else F(0)
            self.clock = [loop, now, later]
        return written({"members": names}, fields, held)

    def pack(self, spawn, life, first: bool, frames: int, delta, finishing: bool) -> None:
        final = self.final
        if spawn is not None:
            self.head, full = spawn_words(self.head, spawn, life if self.timed else None, first,
                                          self.playback["gpu"], self.capacity)
        context = {"@final": final, "@scale": scale(final), "@frames": frames, "@delta": delta,
                   "@finishing": int(finishing), "@count": 0 if spawn is None else spawn.count,
                   "@try_all": int(spawn is not None and spawn.try_all),
                   "@restart": int(spawn is not None and spawn.restarted), "@head": self.head, "@starting": int(first),
                   "@full": 0 if spawn is None else full} | self.flagged
        self.context, self.packed_constants = (self.current, context), None
        held, rule = self.contoured, self.rules["device"]["contour"]
        self.deformed = None if held is None else held.deform(*self.posed, 0 if spawn is None else spawn.count,
                                                             self.current[rule["item"]])

    @property
    def records(self) -> dict[str, bytes] | None:
        if self.packed_records is None and self.inputs is not None:
            self.packed_records = records(self.inputs[0], self.rules, self.playback, self.inputs[1])
        return self.packed_records

    @property
    def trail(self) -> bytes | None:
        rule = self.rules["mesh"]["trail"]
        held = self.current.get(rule["item"])
        return None if held is None else trail_data(held, rule, bool(self.flagged["@mirror"]))

    @property
    def constants(self) -> bytes | None:
        if self.packed_constants is None and self.context is not None:
            self.packed_constants = constants(*self.context, self.rules["constants"])
        return self.packed_constants

    def buffer(self) -> bytes:
        body, start = bytearray(self.end), self.rules["start"]
        for name, (at, size) in self.offsets.items():
            if name in self.records:
                body[at:at + size] = self.records[name][:size].ljust(size, b"\0")
        return self.header + bytes(body[start:])

    def extension(self, aligned: int) -> tuple[bytes, int]:
        size = (self.total + self.unit) * aligned
        return struct.pack("<4I", self.unit * aligned, aligned, 0, 0) + self.vertex, size + 15 & ~15 if size else 16


def constants(items: dict[str, dict], context: dict, spec: dict) -> bytes:
    def joined(group):
        return context | {key: value for name in group.split("+") for key, value in items[name].items()}

    def present(group):
        return all(name in items for name in group.split("+"))
    words = [0] * (spec["size"] // 4)
    groups = [(context, spec["fields"]), *((joined(group), rows) for group, rows in spec["items"].items()
                                           if present(group)),
              *((joined(group), rows) for group, name, held, rows in spec["cases"]
                if present(group) and joined(group)[name] in held)]
    for fields, held in groups:
        writer_rows(held, spec["whole"]).apply(words, fields, False)
    return struct.pack(f"<{len(words)}I", *words)


def records(items: dict[str, dict], rules: dict, playback: dict, life: list[int] | None) -> dict[str, bytes]:
    kind = next((rules["types"][name] for name in items if name in rules["types"]), {})
    writers = rules["writers"] | kind.get("writers", {})
    out = {name: record(items[name], writer) for name, writer in writers.items() if name in items}
    for name in rules["lives"]:
        if name in items:
            words = lives(items[name], playback["chain"][name])
            out[name] = struct.pack(f"<{len(words)}I", *words) + out[name][4 * len(words):]
    if life is not None:
        out[rules["life"]] = struct.pack("<4I", *life)
    return out
