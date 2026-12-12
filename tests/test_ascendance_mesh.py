"""Static effect geometry and material binding contracts without game assets."""
import struct
from types import SimpleNamespace
import unittest

from file_handlers.efx.ascendance_mesh import beta_static_mesh
from file_handlers.efx.ascendance_materials import check_bindings, resource_name, slots, vector_override
from utils.hash_util import murmur3_hash_ascii


def triangle_mesh():
    # Independent beta fixture. Two LODs in separate buffers, no color stream.
    raw = bytearray(0x300 + 96)
    struct.pack_into('<III', raw, 0, 0x4853454d, 240704828, len(raw))
    for at, ptr in ((0x30, 0x300), (0x38, 0xb8), (0x60, 0x200), (0x88, 0x1c0),
                    (0xa0, 0x1c8), (0xa8, 0x2c0)):
        struct.pack_into('<Q', raw, at, ptr)
    struct.pack_into('<4BH2B12fQ', raw, 0xb8, 2, 1, 1, 18, 2, 0, 0, *([0.]*12), 0x100)
    struct.pack_into('<QQ', raw, 0x100, 0x110, 0x120)
    for lod, buffer in enumerate((1, 0)):
        struct.pack_into('<4BfQ', raw, 0x110+16*lod, 1, 0, lod, 0, 1., 0x130+8*lod)
        group = 0x140 + lod*0x40
        struct.pack_into('<Q', raw, 0x130+8*lod, group)
        struct.pack_into('<BB6xii', raw, group, 0, 1, 3, 3)
        struct.pack_into('<4B7i', raw, group+16, 0, 0, buffer, 0, 0, 3, 0, 0, 0, 0, 0)
    struct.pack_into('<Q', raw, 0x1c8, 0x1e0)
    raw[0x1e0:0x1e5] = b'mask\0'
    for buffer in (0, 1):
        at = 0x200 + buffer*64
        struct.pack_into('<QQQiiHH', raw, at, 0x280, 0x300 if not buffer else 0, 0, 86, 80, 3, 3)
        struct.pack_into('<I', raw, at+60, buffer)
    for i, (size, offset) in enumerate(((12, 0), (8, 36), (4, 60))):
        struct.pack_into('<HHi', raw, 0x280+8*i, i, size, offset)
    struct.pack_into('<IIQII', raw, 0x2c0, 1, 0, 0x2d0, 0, 96)
    stream = bytearray(96)
    for data, offset, scale in ((raw, 0x300, 1.), (stream, 0, 2.)):
        struct.pack_into('<9f', data, offset, 0., 0., 0., scale, 0., 0., 0., scale, 0.)
        struct.pack_into('<3H', data, offset+80, 0, 1, 2)
    return bytes(raw), bytes(stream)


class EffectMeshTests(unittest.TestCase):
    def test_selects_exact_lod_and_preserves_vertex_streams(self):
        raw, stream = triangle_mesh()
        for lod, source in ((0, stream), (1, raw[0x300:])):
            buffer, data, name = beta_static_mesh(raw, streaming=stream, lod_index=lod)
            self.assertEqual(name, 'mask')
            self.assertEqual(len(data.lods), 1)
            self.assertEqual(data.lods[0].mesh_groups[0].submeshes[0].buffer_index, 0)
            self.assertEqual(list(buffer.buffer_payloads), [0])
            p = buffer.buffer_payloads[0]
            self.assertEqual(buffer.positions, p.positions)
            self.assertEqual(buffer.colors, p.colors)
            self.assertEqual(buffer.vertex_buffer_size, len(p.vertex_bytes))
            self.assertEqual(p.vertex_bytes[:72], source[:72])
            self.assertEqual(p.vertex_bytes[72:84], b'\xff'*12)
            self.assertEqual(p.face_bytes, source[80:86])
            self.assertEqual(p.buffer_headers[-1].offset, 72)

    def test_rejects_missing_truncated_and_invalid_streams(self):
        raw, stream = triangle_mesh()
        with self.assertRaisesRegex(ValueError, 'mesh-stream'):
            beta_static_mesh(raw)
        with self.assertRaisesRegex(ValueError, 'Truncated'):
            beta_static_mesh(raw, streaming=stream[:-1])
        with self.assertRaisesRegex(ValueError, 'no LOD'):
            beta_static_mesh(raw, streaming=stream, lod_index=2)
        invalid = bytearray(stream)
        struct.pack_into('<H', invalid, 80, 3)
        with self.assertRaisesRegex(ValueError, 'triangle index'):
            beta_static_mesh(raw, streaming=invalid)

    def test_slot_translation_uses_name_and_width_instead_of_source_index(self):
        def field(name, width):
            return SimpleNamespace(name=name, component_count=width)
        source = [field('Tint', 4), field('Gain', 1), field('Unmatched', 1)]
        dest = [field('Power', 1), field('Tint', 4)]
        matched, missing = slots(source, dest, {'Gain': 'Power'}, 'name')
        self.assertEqual(matched[murmur3_hash_ascii('Tint')][1], 1)
        self.assertEqual(matched[murmur3_hash_ascii('Gain')][1], 0)
        self.assertEqual(missing, ['Unmatched'])
        with self.assertRaisesRegex(ValueError, 'Incompatible component'):
            slots(source, dest, {'Tint': 'Power'}, 'name')
        with self.assertRaisesRegex(ValueError, 'multiply assigned'):
            slots(source, dest, {'Gain': 'Power', 'Unmatched': 'Power'}, 'name')
        with self.assertRaisesRegex(ValueError, 'Unknown material'):
            slots(source, dest, {'Typo': 'Power'}, 'name')

    def test_solver_indices_reference_override_positions(self):
        key = murmur3_hash_ascii('Power')
        mat = SimpleNamespace(header=SimpleNamespace(params_size=32), textures=[],
                              parameters=[SimpleNamespace(name='Tint', component_count=4),
                                          SimpleNamespace(name='Power', component_count=1)])
        mesh = dict(cbSize=32, texCount=0, texPaths=[], properties=[
            dict(parameterType=2, mdfPropertyIndex=1, mdfParameterValueCount=1, PropertyNameUTF8Hash=key)])
        solver = dict(materialIndices=[0, 0], materialExpressionsList=[
            dict(mdfPropertyHash=key, propertyComponentIndex=i) for i in (2, 3)])
        check_bindings(mesh, mat, solver)
        solver['materialIndices'][0] = 1
        with self.assertRaisesRegex(ValueError, 'animation binding'):
            check_bindings(mesh, mat, solver)
        mesh['properties'][0]['mdfPropertyIndex'] = 0
        with self.assertRaisesRegex(ValueError, 'parameter binding'):
            check_bindings(mesh, mat, None)

    def test_scalar_mapping_changes_only_the_requested_component(self):
        src = SimpleNamespace(name='Strength', component_count=1)
        dst = SimpleNamespace(name='Packed', component_count=4, parameter=(1., 2., 3., 4.))
        mapping = {'Strength': {'name': 'Packed', 'component': 1}}
        components = {}
        slots([src], [dst], mapping, 'name', components=components)
        self.assertEqual(components, {murmur3_hash_ascii('Strength'): 1})
        item = dict(parameterType=2, rawValue=list(struct.pack('<4f', 0, 0, .5, .5)))
        vector_override(item, dst, 1)
        self.assertEqual(struct.unpack('<4f', bytes(item['rawValue'])), (1., .5, 3., 4.))
        self.assertEqual((item['parameterType'], item['mdfParameterValueCount']), (1, 4))
        with self.assertRaisesRegex(ValueError, 'experimental'):
            slots([src], [dst], mapping, 'name')
        with self.assertRaisesRegex(ValueError, 'randomized'):
            vector_override(dict(parameterType=2, rawValue=struct.pack('<4f', 0., 0., .25, .75)), dst, 1)
        mapping['Strength']['component'] = 4
        with self.assertRaisesRegex(ValueError, 'component'):
            slots([src], [dst], mapping, 'name', components={})

    def test_rejects_paths_outside_asset_roots(self):
        self.assertEqual(resource_name('@Art/VFX/Fx.mesh'), 'art/vfx/fx.mesh')
        for path in ('', 'C:/export.mesh', '../a', 'folder/..\\a', '/root/file', '//host/a'):
            with self.subTest(path=path), self.assertRaises(ValueError):
                resource_name(path)
