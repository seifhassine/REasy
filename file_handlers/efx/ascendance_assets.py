"""Lossless repacking of resident effect textures and UV atlases for Rise."""
import struct
from pathlib import PureWindowsPath

from file_handlers.tex.tex_file import TexFile, TEX_MAGIC
from file_handlers.uvs.uvs_file import UvsFile


class EffectPaths:
    """Use the same optional mount for the provider, EFX and UVS references."""
    def __init__(self, root=None):
        self.root = None
        self.links = {}
        if root is not None:
            root = PureWindowsPath(root)
            if root.anchor or '..' in root.parts or ':' in str(root) or not root.parts:
                raise ValueError(f'Expected a relative VFX directory, got {root}')
            self.root = root.as_posix()

    def __call__(self, value):
        if self.root is None or not value:
            return value
        path = PureWindowsPath(value.removeprefix('@'))
        if tuple(p.lower() for p in path.parts[:2]) != ('art', 'vfx'):
            return value
        if '..' in path.parts or ':' in value or len(path.parts) < 3:
            raise ValueError(f'Invalid VFX reference: {value}')
        mapped = self.root + '/' + '/'.join(path.parts[2:]).lower()
        self.links[value] = mapped
        return mapped

    def rebase(self, document):
        from .graph import records, scopes
        if self.root is None:
            return
        for _, doc, _ in scopes(document):
            for group in doc.uvar_groups:
                if 'path' in group.fields:
                    group['path'] = self(group['path'])
            for attr in doc.all_attributes():
                for _, record in records(attr.body):
                    for key, field in record.fields.items():
                        if not key.lower().endswith(('path', 'paths')):
                            continue
                        if isinstance(field.value, str):
                            record[key] = self(field.value)
                        elif isinstance(field.value, list) and all(isinstance(v, str) for v in field.value):
                            record[key] = [self(v) for v in field.value]
                            field.elements = None


def preserve_uvar(raw):
    """Both games use UVAR v3 here. Preserve the external variable table verbatim."""
    from file_handlers.uvar.uvar_file import UVarFile
    if raw[:8] != b'\x03\x00\x00\x00uvar':
        raise ValueError('Expected an effect UVAR version 3')
    group = UVarFile(raw)
    if group.write() != raw:
        raise ValueError('UVAR changed on round trip')
    return raw


def convert_tex(raw):
    tex = TexFile()
    if len(raw) < 40 or not tex.read(raw, 241106027) or tex.header.version != 241106027:
        raise ValueError('Expected an Ascendance TEX 241106027')
    h = tex.header
    if h.image_count != 1 or h.depth != 1 or h.cubemap_marker:
        raise ValueError('Only single-image 2D effect textures are supported')
    if min(h.width, h.height) <= 0 or not h.bits_per_pixel:
        raise ValueError('Invalid TEX dimensions or format')
    if not 1 <= h.mip_count <= 15 or h.mip_header_size != 16 * h.mip_count:
        raise ValueError('Invalid mip count or table size')
    offset = 40 + 16 * h.mip_count
    if tex.mips[0].offset != offset or not (tex.packed_mips or tex._has_unpacked_mip_payload()):
        raise ValueError('Incomplete or nonresident TEX payload')
    chunks, table = [], []
    for level, entry in enumerate(tex.mips):
        mip = tex.get_mip_map_data(level)
        size, pitch, _ = tex._expected_mip_layout(mip.width, mip.height)
        if len(mip.data) != size or entry.pitch < pitch:
            raise ValueError(f'Incomplete texture mip {level}')
        table.append(struct.pack('<qii', offset, pitch, size))
        chunks.append(mip.data)
        offset += size
    header = struct.pack('<IihhhBBiiIi', TEX_MAGIC, 28, h.width, h.height, 1, 1,
                         h.mip_count * 16, h.format, -1, 0, 256)
    result = header + bytes(8) + b''.join(table + chunks)
    check = TexFile()
    if not check.read(result, 28) or not check._has_unpacked_mip_payload():
        raise ValueError('Invalid Rise TEX payload')
    for level, chunk in enumerate(chunks):
        if check.get_mip_map_data(level).data != chunk:
            raise ValueError(f'Changed pixels in texture mip {level}')
    return result


def convert_uvs(raw, remap=None):
    atlas = UvsFile()
    atlas.read(raw, 8)
    h = atlas.header
    if min(h.texture_count, h.sequence_count, h.pattern_count) < 0 or any(
            n and (offset < 56 or offset >= len(raw)) for n, offset in (
                (h.texture_count, h.tex_offset), (h.sequence_count, h.sequence_offset),
                (h.pattern_count, h.pattern_offset))):
        raise ValueError('Invalid UVS count or table offset')
    if h.pattern_count != sum(len(s.patterns) for s in atlas.sequences):
        raise ValueError('UVS sequence count disagrees with pattern table')
    from .sequence_project import validate_atlas
    validate_atlas(atlas)
    slots = ('path', 'normal_path', 'specular_path', 'alpha_path')
    for tex in atlas.textures:
        if not tex.path:
            raise ValueError('Missing primary UVS texture path')
        if remap:
            for field in slots:
                value = getattr(tex, field)
                if value:
                    setattr(tex, field, remap(value))

    def signature(doc):
        return (doc.header.attributes,
                [(t.state_holder, *(getattr(t, f) for f in slots)) for t in doc.textures],
                [s.patterns for s in doc.sequences])

    before = signature(atlas)
    atlas.version = 7
    result = atlas.write()
    check = UvsFile()
    check.read(result, 7)
    if before != signature(check) or check.write() != result:
        raise ValueError('Rise UVS changed texture links or patterns on round trip')
    return result


def audit_render_assets(document, read):
    """Verify linked UV frames, resident texture data and Rise mesh allocations."""
    from file_handlers.mdf.mdf_file import MdfFile
    from file_handlers.mesh.mesh_file import MeshFile
    from .ascendance_mesh import validate_rise_buffers
    from .graph import scopes
    from .sequence_project import selection, validate_atlas

    def load(path, suffix):
        key = PureWindowsPath(path.lstrip('@'))
        if key.anchor or '..' in key.parts or ':' in path or not key.parts:
            raise ValueError(f'Invalid effect resource path {path}')
        return read(key.as_posix() + suffix)

    variables = {group['path'] for _, doc, _ in scopes(document) for group in doc.uvar_groups
                 if group['type'] == 2 and 'path' in group.fields and group['path']}
    for path in sorted(variables):
        preserve_uvar(load(path, '.3'))
    atlases, textures, meshes, materials = {}, set(), {}, {}
    for attr in document.all_attributes(recursive=True):
        body = attr.body
        if attr.name == 'UVSequence':
            path = body['UVSPath']
            if path not in atlases:
                atlas = UvsFile()
                atlas.read(load(path, '.7'), 7)
                validate_atlas(atlas)
                for tex in atlas.textures:
                    if not tex.path:
                        raise ValueError(f'{path}: missing primary texture')
                    textures.update(t for t in (tex.path, tex.normal_path, tex.specular_path, tex.alpha_path) if t)
                atlases[path] = atlas
            seqs = atlases[path].sequences
            for index in selection(body['SequenceNo'], len(seqs)):
                selection(body['PatternNo'], len(seqs[index].patterns))
        if attr.name in ('TypeMesh', 'TypeGpuMesh'):
            mesh, mat = body['MeshPath'], body['MaterialPath']
            for name in (mesh, body['MirrorMeshPath']):
                if name and name not in meshes:
                    raw = load(name, '.2109148288')
                    obj = MeshFile()
                    if not obj.read(raw, file_version=2109148288, read_extras=True, game='MHRise'):
                        raise ValueError(f'Invalid Rise mesh {name}')
                    validate_rise_buffers(raw, obj)
                    meshes[name] = obj.material_names
            if mat not in materials:
                mdf = MdfFile()
                if not mdf.read(load(mat, '.23'), mat + '.23'):
                    raise ValueError(f'Invalid Rise material {mat}')
                materials[mat] = {item.header.mat_name: item.header.params_size for item in mdf.materials}
                textures.update(t.tex_path for item in mdf.materials for t in item.textures if t.tex_path)
            if not mesh or not meshes[mesh] or any(n not in materials[mat] for n in meshes[mesh]):
                raise ValueError(f'Material names do not match for {mesh} and {mat}')
            if attr.name == 'TypeMesh':
                if len(materials[mat]) == 1 and body['cbSize'] != next(iter(materials[mat].values())):
                    raise ValueError(f'{mat}: effect constant buffer length differs from MDF')
                textures.update(t for t in body['texPaths'] if t)
            else:
                textures.update(t for t in body['texturePaths'] if t)
    for path in sorted(textures):
        raw = load(path, '.28')
        tex = TexFile()
        if not tex.read(raw, 28) or tex.header.version != 28 or not tex.mips:
            raise ValueError(f'Invalid Rise texture {path}')
        for index, entry in enumerate(tex.mips):
            if entry.offset < 40 + 16 * len(tex.mips) or entry.offset + entry.size > len(raw):
                raise ValueError(f'{path}: invalid texture mip offset')
            image, level = divmod(index, tex.header.mip_count)
            mip = tex.get_mip_map_data(level, image)
            if len(mip.data) != tex._expected_mip_layout(mip.width, mip.height)[0]:
                raise ValueError(f'{path}: incomplete texture mip {level}')
    return {'uvs': len(atlases), 'tex': len(textures), 'mesh': len(meshes), 'mdf': len(materials),
            'uvar': len(variables)}
