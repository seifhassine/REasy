"""Extract one unskinned beta VFX LOD into a resident Rise MESH."""
import math
import struct

import numpy as np

from file_handlers.mesh.mesh_file import (MeshBuffer, MeshBufferItemHeader, MeshData, MeshFile,
                                          MeshMainVersion, MeshStreamingInfo, VertexBufferType)
from utils.binary_handler import BinaryHandler


def beta_static_mesh(raw, *, streaming=None, lod_index=0):
    def q(at):
        return struct.unpack_from('<Q', raw, at)[0]

    if len(raw) < 184 or struct.unpack_from('<3I', raw) != (0x4853454d, 240704828, len(raw)):
        raise ValueError('Not the verified Ascendance resident MESH layout')
    # This beta moved the vertex/LOD pointers ahead of the optional-section table.
    # The stock released-Wilds header parser places them eight bytes earlier.
    if any(q(at) for at in (0x40, 0x48, 0x50, 0x58, 0x68, 0x78, 0x80, 0x90, 0x98, 0xb0)):
        raise ValueError('Static VFX MESH has skeletal/unsupported sections')
    if not all(184 <= q(at) < len(raw) for at in (0x30, 0x38, 0x60, 0x88, 0xa0)):
        raise ValueError('Invalid beta static MESH section pointer')
    h = BinaryHandler(raw)
    info = MeshStreamingInfo()
    if q(0xa8):
        offset = q(0xa8)
        if not 184 <= offset <= len(raw) - 16:
            raise ValueError('Invalid VFX streaming info offset')
        count, table = struct.unpack_from('<I4xQ', raw, offset)
        if count and (table < 184 or table + 8 * count > len(raw)):
            raise ValueError('Invalid VFX streaming table')
        h.seek(offset)
        info.read(h)
    if info.entries:
        if streaming is None:
            raise ValueError('Supply the matching streaming MESH companion with --mesh-stream')
        if any(row.start + row.size > len(streaming) for row in info.entries):
            raise ValueError('Truncated VFX streaming companion')
    elif streaming is not None:
        raise ValueError('Unexpected streaming companion for a resident MESH')
    h.seek(q(0x60))
    buffer = MeshBuffer(MeshMainVersion.MHWILDS)
    buffer.read(h, streaming_info=info, streaming_data=streaming)
    if buffer.vertex_buffer_offset != q(0x30):
        raise ValueError('Inconsistent VFX vertex buffer pointer')
    h.seek(q(0x38))
    data = MeshData(buffer, MeshMainVersion.MHWILDS)
    data.read(h, read_all_lods=True)
    if (data.material_count, data.uv_count, data.integer_faces) != (1, 1, 0):
        raise ValueError('Only one-material, UV0, 16-bit static VFX meshes are supported')
    if not 0 <= lod_index < len(data.lods):
        raise ValueError(f'MESH has no LOD {lod_index}')
    select_lod(buffer, data, lod_index)
    material_index = struct.unpack_from('<H', raw, q(0x88))[0]
    name_ptr = struct.unpack_from('<Q', raw, q(0xa0) + material_index*8)[0]
    if name_ptr < 184 or name_ptr >= len(raw):
        raise ValueError('Invalid MESH material name pointer')
    name = raw[name_ptr:raw.index(b'\0', name_ptr)].decode('utf8')
    if not name:
        raise ValueError("Missing static mesh material name")
    validate_static(buffer, data)
    return buffer, data, name


def select_lod(buffer, data, lod_index):
    lod = data.lods[lod_index]
    draws = [s for g in lod.mesh_groups for s in g.submeshes]
    indices = {s.buffer_index for s in draws}
    if len(indices) != 1:
        raise ValueError('A static effect LOD must use a single vertex/index buffer')
    payload = buffer.buffer_payloads[indices.pop()]
    streams = [(int(x.type), x.size) for x in payload.buffer_headers]
    base = [(0, 12), (1, 8), (2, 4)]
    if sorted(streams) not in (base, base + [(5, 4)]):
        raise ValueError('Unsupported static VFX vertex streams')
    vertices = len(payload.positions) // 3
    if any(x.offset < 0 or x.offset + vertices * x.size > len(payload.vertex_bytes)
           for x in payload.buffer_headers):
        raise ValueError('Truncated VFX vertex stream')
    if (5, 4) not in streams:
        # The native effect layout expects RGBA. White is the multiplicative identity.
        color = b'\xff' * (vertices * 4)
        end = max(h.offset + vertices * h.size for h in payload.buffer_headers)
        payload.buffer_headers.append(MeshBufferItemHeader(VertexBufferType.Colors, 4, end))
        payload.vertex_bytes = payload.vertex_bytes[:end] + color + bytes(-(end + len(color)) % 16)
    for draw in draws:
        draw.buffer_index = 0
    data.lods = [lod]
    buffer.buffer_headers = payload.buffer_headers
    buffer.buffer_payloads = {0: payload}
    buffer.streaming_buffer_headers.clear()
    buffer.streaming_buffer_count = 0
    buffer.index_counts_by_buffer = {0: len(payload.faces)}
    buffer.vertex_buffer_size = len(payload.vertex_bytes)
    buffer.index_buffer_size = len(payload.face_bytes)
    buffer.total_buffer_size = buffer.vertex_buffer_size + buffer.index_buffer_size
    buffer.element_count = buffer.total_element_count = len(buffer.buffer_headers)
    buffer.finalize_payloads()


def validate_static(buffer, data):
    p = buffer.buffer_payloads[0]
    vertices = len(p.positions)//3
    if not vertices or any(len(stream) != vertices * width for stream, width in (
            (p.positions, 3), (p.uv0, 2), (p.colors, 4), (p.normals, 3), (p.tangents, 3))):
        raise ValueError('Inconsistent static MESH vertex stream counts')
    if not np.isfinite(p.positions).all() or not np.isfinite(p.uv0).all():
        raise ValueError('Non-finite static MESH position or UV')
    if sum(g.vertex_count for g in data.lods[0].mesh_groups) != vertices:
        raise ValueError('MESH group vertex totals disagree with vertex streams')
    for group in data.lods[0].mesh_groups:
        for sub in group.submeshes:
            if any((sub.material_index, sub.buffer_index, sub.is_quad, sub.reserve, sub.streaming_offset,
                    sub.streaming_offset2, sub.ukn1, sub.ukn2)):
                raise ValueError('Unsupported static MESH draw flags or stream selection')
            if sub.indices_count <= 0 or sub.indices_count % 3:
                raise ValueError('Expected a nonempty triangle index list')
            faces = p.faces[sub.faces_index_offset:sub.faces_index_offset + sub.indices_count]
            if len(faces) != sub.indices_count or max(faces) >= sub.vert_count:
                raise ValueError('Out-of-bounds static MESH triangle index')
            if sub.verts_index_offset + sub.vert_count > vertices:
                raise ValueError('MESH draw extends beyond vertex buffer')


def validate_rise_buffers(raw, document=None):
    """Check GPU allocation lengths independently of REasy's decoded indices.

    REasy's RE_RT reader skips the on-disk index byte count at buffer+0x24
    and derives the CPU index span from draw calls. Reopening alone therefore
    cannot detect an empty/undersized allocation in an otherwise readable file.
    """
    if document is None:
        document = MeshFile()
        document.read(raw, file_version=2109148288, read_extras=True, game='MHRise')
    if document.header.format_version != MeshMainVersion.RE_RT:
        raise ValueError('Buffer validation requires the Rise RE_RT MESH layout')
    buffer = document.mesh_buffer
    declared_vertex_bytes, declared_index_bytes = struct.unpack_from('<2I',raw,document.header.mesh_offset+0x20)
    required_index_bytes = len(buffer.buffer_payloads[0].face_bytes)
    if declared_vertex_bytes != buffer.vertex_buffer_size:
        raise ValueError(f'MESH vertex buffer declares {declared_vertex_bytes} bytes; pointer span is {buffer.vertex_buffer_size}')
    if declared_index_bytes < required_index_bytes:
        raise ValueError(f'MESH index buffer declares {declared_index_bytes} bytes; draw calls require {required_index_bytes}')
    if (declared_index_bytes % (4 if buffer.has_32bit_indices else 2) or
            buffer.index_buffer_offset+declared_index_bytes > len(raw)):
        raise ValueError('MESH index allocation is unaligned or extends beyond the file')
    if buffer.index_buffer_offset != buffer.vertex_buffer_offset+declared_vertex_bytes:
        raise ValueError('MESH index data does not follow its declared vertex buffer')
    return declared_vertex_bytes, declared_index_bytes


def build_rise_static_mesh(raw, native, *, streaming=None, lod_index=0):
    buffer, data, name = beta_static_mesh(raw, streaming=streaming, lod_index=lod_index)
    sample = MeshFile()
    if not sample.read(native, file_version=2109148288, read_extras=True, game='MHRise'):
        raise ValueError('Invalid donor MESH')
    validate_rise_buffers(native, sample)
    if not (sample.header.version == 21061800 and sample.header.flags == 128):
        raise ValueError('Unsupported native MESH template')
    if not (sample.meshes[0].uv_count == 1 and sample.meshes[0].skin_weight_count == 18):
        raise ValueError('Unsupported native MESH template')
    if not ({(int(x.type), x.size) for x in sample.mesh_buffer.buffer_headers} == {(0, 12), (1, 8), (2, 4), (5, 4)}):
        raise ValueError('Unsupported native MESH template')
    lod = data.lods[0]
    p = buffer.buffer_payloads[0]
    out = bytearray(128)

    def align(n=16):
        out.extend(bytes(-len(out) % n))

    def reserve(size, alignment=16):
        align(alignment)
        at = len(out)
        out.extend(bytes(size))
        return at

    lod_header = reserve(64)
    lod_table = reserve(8)
    lod_offset = reserve(16)
    groups_table = reserve(8*len(lod.mesh_groups))
    groups = [reserve(16 + 24*len(g.submeshes)) for g in lod.mesh_groups]
    material_indices = reserve(2)
    names_table = reserve(8)
    name_offset = reserve(len(name.encode('utf8'))+1)
    out[name_offset:name_offset+len(name.encode('utf8'))] = name.encode('utf8')
    mesh_header = reserve(64)
    elements = reserve(8*len(p.buffer_headers))
    # Native streams are four-byte aligned, while the section headers are 16-aligned.
    align(4)
    vertex = len(out)
    out.extend(p.vertex_bytes)
    indices = len(out)
    out.extend(p.face_bytes)
    align(16)
    points = np.asarray(p.positions).reshape(-1, 3)
    lo, hi = points.min(axis=0), points.max(axis=0)
    center = (lo+hi)/2
    radius = math.sqrt(float(((points-center)**2).sum(axis=1).max()))
    struct.pack_into('<4I2HI13Q', out, 0, 0x4853454d, sample.header.version, len(out), 0,
                     sample.header.flags, 1, 0, lod_header, 0, 0, 0, 0, 0, 0,
                     mesh_header, 0, material_indices, 0, 0, names_table)
    struct.pack_into('<4BH2B12fQ', out, lod_header, 1, 1, 1, sample.meshes[0].skin_weight_count,
                     len(lod.mesh_groups), 0, 0, *center, radius, *lo, 1.0, *hi, 1.0, lod_table)
    struct.pack_into('<Q', out, lod_table, lod_offset)
    struct.pack_into('<BBHfQ', out, lod_offset, len(groups), lod.vertex_format, 0, lod.lod_factor, groups_table)
    for i, (g, at) in enumerate(zip(lod.mesh_groups, groups, strict=True)):
        struct.pack_into('<Q', out, groups_table+i*8, at)
        struct.pack_into('<BB6xII', out, at, g.group_id, len(g.submeshes), g.vertex_count, g.face_count)
        for j, sub in enumerate(g.submeshes):
            struct.pack_into('<HH5I', out, at+16+j*24, sub.material_index, 0, sub.indices_count,
                             sub.faces_index_offset, sub.verts_index_offset, 0, 0)
    struct.pack_into('<Q', out, names_table, name_offset)
    struct.pack_into('<4Q2I2H2Ii', out, mesh_header, elements, vertex, indices, 0,
                     len(p.vertex_bytes), len(p.face_bytes), len(p.buffer_headers), len(p.buffer_headers), 0, 0, -vertex)
    for i, h in enumerate(p.buffer_headers):
        struct.pack_into('<HHI', out, elements+i*8, int(h.type), h.size, h.offset)
    result = bytes(out)
    check = MeshFile()
    if not check.read(result, file_version=2109148288, read_extras=True, game='MHRise'):
        raise ValueError('Cannot reopen generated MESH')
    validate_rise_buffers(result,check)
    validate_static(check.mesh_buffer, check.meshes[0])
    actual = check.mesh_buffer.buffer_payloads[0]
    if not (actual.vertex_bytes == p.vertex_bytes and actual.face_bytes == p.face_bytes):
        raise ValueError('MESH round-trip mismatch')
    if not (check.material_names == [name]):
        raise ValueError('MESH round-trip mismatch')
    for before, after in zip(lod.mesh_groups, check.meshes[0].lods[0].mesh_groups, strict=True):
        if not ((before.group_id, before.vertex_count, before.face_count) == (after.group_id, after.vertex_count, after.face_count)):
            raise ValueError('MESH round-trip mismatch')
        def draws(group):
            return [(sub.material_index, sub.indices_count, sub.faces_index_offset,
                     sub.verts_index_offset, sub.vert_count) for sub in group.submeshes]
        if draws(before) != draws(after):
            raise ValueError('MESH draw ranges changed')
    return result
