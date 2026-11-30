"""See docs/internals/efx-motion.md, GPU particles."""

from __future__ import annotations

import struct

import numpy as np

lazy from file_handlers.efx.motion.device import drawn
lazy from file_handlers.mesh.mesh_file import joint_name

F = np.float32
MASK = 0xFFFFFFFF


def murmur(data: bytes, seed: int) -> int:
    h, end = seed, len(data) & ~3
    for at in range(0, end, 4):
        k = struct.unpack_from("<I", data, at)[0] * 0xCC9E2D51 & MASK
        h ^= ((k << 15 | k >> 17) & MASK) * 0x1B873593 & MASK
        h = ((h << 13 | h >> 19) & MASK) * 5 + 0xE6546B64 & MASK
    if end < len(data):
        k = int.from_bytes(data[end:], "little") * 0xCC9E2D51 & MASK
        h ^= ((k << 15 | k >> 17) & MASK) * 0x1B873593 & MASK
    h ^= len(data)
    for shift, factor in ((16, 0x85EBCA6B), (13, 0xC2B2AE35)):
        h = (h ^ h >> shift) * factor & MASK
    h ^= h >> 16
    return h - (h >> 31 << 32)


def flagged(mesh, rule: list) -> bool:
    return bool(getattr(mesh.header, rule[0]) & rule[1])


def selected(fields: dict, mesh, rule: dict) -> tuple[int, int, int] | str:
    if mesh.header.magic in rule["refused"]:
        return f"{mesh.header.magic.to_bytes(4, 'little').decode('latin1')} meshes emit nothing in game"
    if flagged(mesh, rule["streaming"]) and not rule["streamed"]:
        return "streaming mesh: the game emits only from loaded meshes (EnableMeshStreamingSupport off)"
    (by_part, part_id, part_no), (by_name, name_hash, cluster_no) = rule["parts"], rule["clusters"]
    material = None
    if fields[by_name]:
        hashes = [murmur(name.encode("utf-16-le"), rule["seed"]) for name in mesh.material_names]
        if fields[name_hash] not in hashes:
            return f"no material hashes to {fields[name_hash]}"
        material = hashes.index(fields[name_hash])
    lods = mesh.meshes[0].lods

    def found(lod: int) -> tuple[int, int, int] | None:
        groups = lods[lod].mesh_groups
        part = next((at for at, group in enumerate(groups) if group.part_id == fields[part_id] & MASK), None) if (
            fields[by_part]) else fields[part_no] & MASK if fields[part_no] & MASK < len(groups) else None
        if part is None:
            return None
        subs = groups[part].submeshes
        cluster = next((at for at, sub in enumerate(subs) if sub.material_index == material), None) if (
            material is not None) else fields[cluster_no] & MASK if fields[cluster_no] & MASK < len(subs) else None
        return None if cluster is None else (lod, part, cluster)
    lod = fields[rule["lod"]] & MASK
    held = found(lod) if lod < len(lods) else None
    if held is None and rule["search"]:
        held = next((hit for lod in reversed(range(len(lods))) if (hit := found(lod)) is not None), None)
    if held is None:
        return "no LOD holds the part and cluster"
    group = lods[held[0]].mesh_groups[held[1]]
    if not group.vertex_count or not group.face_count or group.submeshes[held[2]].indices_count < rule["least"]:
        return "the cluster has no triangle"
    return held


def channels(texture, table: list) -> int:
    return next((bits for first, last, bits in table if first <= texture[0] <= last), 0)


def turned(matrix) -> list:
    return np.asarray(matrix, F).reshape(4, 4).T[:3].reshape(12).tolist()


class Contour:

    def __init__(self, fields: dict, mesh, names, rule: dict, random: dict, texture=None):
        self.rule, self.random, self.held = rule, random, selected(fields, mesh, rule)
        if isinstance(self.held, str):
            return
        lod, part, cluster = self.held
        data, payload = mesh.meshes[0], mesh.mesh_buffer.buffer_payloads[0]
        groups = data.lods[lod].mesh_groups
        base = min(sub.verts_index_offset for group in groups for sub in group.submeshes)
        group, sub = groups[part], groups[part].submeshes[cluster]
        size, first = 4 if data.has_32bit_index_buffer else 2, min(one.verts_index_offset for one in group.submeshes)
        self.skinned, colored = flagged(mesh, rule["skinned"]), flagged(mesh, rule["colors"])
        sets = [fields[name] & 1 for name in rule["sets"]]
        primary, secondary = 0 in sets, 1 in sets
        skin = rule["skinning"]
        kind = skin["weights"].get(str(data.skin_weight_count_code), 0) if self.skinned else 0
        streams = {int(entry.type): int(entry.offset) for entry in payload.buffer_headers}
        off = [streams.get(at, 0) for at in range(8)]
        uv, code = data.uv_count, data.skin_weight_count_code
        tex = off[2] + first * 4
        cs = [group.vertex_count, uv, off[0] + first * 12, off[1] + first * 8, tex,
              tex if uv < 2 else off[3] + first * 4, tex if uv <= 2 else off[6] + first * 4, off[4] + first * 16,
              off[7] + first * 16 if code == 3 else off[4] + first * 16, off[5] + first * 4, off[0] + first * 12,
              first * 12 + off[4], first * 8 + off[1], off[5] + first * 4, tex, off[3] + first * 4,
              first * 4 + off[6], 0, 0, 0]
        count = sum(one.vertex_count for one in groups)
        self.masked = bool(fields[rule["mask"][0]] and texture is not None)
        self.words = {"@contour": [sub.verts_index_offset - base & MASK, sub.faces_index_offset, sub.indices_count,
                                   size],
                      "@triangles": mesh.mesh_buffer.index_buffer_size // size // 3, "@offset": 0,
                      "@vertex_colors": int(colored),
                      "@channels": channels(texture, rule["channels"]) if self.masked else 15}
        self.program = skin["names"][20 * colored + 4 * kind + primary + 2 * secondary]
        self.emit = rule["emit"][fields[rule["normal"]] & 1] + rule["suffixes"][0] * self.masked + rule["suffixes"][
            1] * bool(fields[rule["vertex"]] & 1 and colored)
        self.mesh = {"vertices": bytes(payload.vertex_bytes), "indices": bytes(payload.face_bytes),
                     "stores": {"positions": count * 12, "primary": count * 4 * primary,
                                "secondary": count * 4 * secondary, "colors": count * 4 * colored},
                     "skins": [(self.program, struct.pack("<20I", *(word & MASK for word in cs)),
                                struct.pack("<4i", (first - base) * 12, *[(first - base) * 4] * 3),
                                -(-group.vertex_count // skin["threads"]))],
                     "triangle": struct.pack("<4I", sub.faces_index_offset, sub.indices_count, size,
                                             sub.verts_index_offset - base & MASK)}
        self.groups = max(1, -(-(sub.indices_count // 3) // rule["geometry"]["group"]))
        self.bones = [] if not self.skinned else [(joint, np.asarray(mesh.inverse_bind_matrices[joint], F).reshape(
            4, 4), joint_name(mesh, joint)) for joint in mesh.bone_remap_indices]
        missing = [name for _, _, name in self.bones if name not in names]
        self.held = f"the Stage's character has no joint {missing[0]}" if missing else self.held
        self.previous = self.offset = None

    def deform(self, owner, joints: dict | None, spawned: int, fields: dict) -> dict:
        world = np.eye(4, dtype=F) if owner is None else np.asarray(owner, F).reshape(4, 4)
        rows = []
        for _, bind, name in self.bones:
            pose = np.asarray(joints[name], F).reshape(4, 4)
            made = (((bind[:, 0, None] * pose[0]) + bind[:, 1, None] * pose[1]) + bind[:, 2, None] * pose[2]) + (
                bind[:, 3, None] * pose[3])
            rows.append(made.T[:3])
        previous, self.previous = self.previous if self.previous is not None else world, world
        offset, self.offset = 0 if self.skinned else MASK, self.offset if self.offset is not None else 0
        out = {"matrices": np.ascontiguousarray(np.asarray(rows, F)).tobytes() if rows else bytes(48),
               "world": struct.pack("<24f2I6I", *turned(world), *turned(previous), offset, self.offset, *[0] * 6),
               "triangles": None}
        self.offset = offset
        rule = self.rule["geometry"]
        spawn = min(spawned, fields[rule["spawn"]])
        if fields[rule["item"]] and spawn:
            out["triangles"] = (self.mesh["triangle"] + struct.pack(
                "<fII", F(fields[rule["filter"]]) / F(rule["divisor"]), self.groups, drawn(self.random)) + struct.pack(
                "<I3II", spawn, 0, 0, 0, 0), -(-spawn // rule["group"]), self.groups <= spawn)
        return out

    def areas(self, fields: dict) -> int:
        tri = self.words["@triangles"]
        return (fields[self.rule["geometry"]["spawn"]] + ((tri + 63 >> 6) + (tri + 63 & ~63)) * 3) * 4
