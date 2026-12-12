"""Wire fixtures independent of the generated EFX schema and serializer."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest

from file_handlers.efx.ascendance_assets import convert_tex, convert_uvs
from file_handlers.efx.ascendance_conversion import Converter
from file_handlers.efx.ascendance_mesh import validate_rise_buffers
from file_handlers.efx.efx_file import EfxFile
from file_handlers.efx.sunbreak_validation import audit_sunbreak, payload_size
from file_handlers.mesh.mesh_file import MeshMainVersion
from file_handlers.tex.tex_file import TEX_MAGIC
from file_handlers.uvs.uvs_file import UvsFile, UvsTexture, UvsSequence, UvsPattern
from tools.cli.main import main


def effect(*attributes, beta=False):
    header = struct.pack('<4s11i', b'efxr', 1, 1, 6, *([0] * 8))
    data = header + b'flare\0' + struct.pack('<iIii', 0, 13, 1, len(attributes))
    for uid, (tag, body) in enumerate(attributes, 1):
        data += struct.pack('<i', tag)
        if beta:
            data += struct.pack('<I', len(body) + 4)
        data += struct.pack('<i', uid) + body
    return data + bytes(8)


def depth(mode, extra=0):
    return effect((192, struct.pack('<I14f', mode, 1, 2, 3, .5, 45, 6, 7, 8, 9, 10,
                                    extra, 0, 13, 14)), beta=True)


def ribbon(capacity, interval):
    return effect((3, struct.pack('<II', capacity, interval) + bytes(52)), (29, bytes(132)))


class SunbreakWireTests(unittest.TestCase):
    def test_depth_union_and_target_layout(self):
        for mode, values in enumerate(((.5, 2**-.5, 0), (1, 2, 3), (1, 2, 0))):
            source = EfxFile.from_bytes(depth(mode), version=6227468)
            target = Converter([]).document(source)
            expected = struct.pack('<I10f', mode, *values, 7, 8, 9, 10, 13, 14, 6)
            self.assertEqual(target.build_validated(), effect((169, expected)))
        with self.assertRaisesRegex(ValueError, 'mode 4'):
            Converter([], allow_approximations=True).document(EfxFile.from_bytes(depth(4), version=6227468))

    def test_expression_id_168_is_not_depth(self):
        raw = effect((168, struct.pack('<I12iI', 0, *([2] * 12), 0)), (169, bytes(44)))
        self.assertEqual(audit_sunbreak(raw)['types'], {168: 1, 169: 1})
        doc = EfxFile.from_bytes(raw, version=2818730)
        self.assertEqual(doc.entries[0].attributes[0].name, 'DirectionalFieldParameterExpression')
        with self.assertRaises(ValueError):
            audit_sunbreak(effect((168, bytes(16)), (169, bytes(44))))
        doc.entries[0].attributes[1].type_id = 168
        with self.assertRaisesRegex(ValueError, 'does not match'):
            doc.build_validated()

    def test_gpu_billboard_semantic_offsets(self):
        raw = effect((221, bytes(32) + struct.pack('<5f', 1, 2, 3, 4, 5) + bytes(24)))
        doc = EfxFile.from_bytes(raw, version=2818730)
        body = doc.entries[0].attributes[0].body
        self.assertEqual((body['Rotation'], body['SizeScalar'], body['AlphaRate']), ((1, 2), (3, 4), 5))
        body['AlphaRate'] = .25
        expected = bytearray(raw)
        struct.pack_into('<f', expected, 48 + 6 + 16 + 8 + 48, .25)
        self.assertEqual(doc.build_validated(), expected)

    def test_gpu_mesh_playback_and_texture_lengths(self):
        texture = 'mask.tex\0'.encode('utf-16le')
        body = (bytes(32) + struct.pack('<2i4f3i', 1, 2, 3, 4, 5, 6, 7, 8, 9) + bytes(56)
                + struct.pack('<i', 1) + bytes(12)
                + struct.pack('<II', 0, len(texture)) + texture)
        raw = effect((229, body), (169, bytes(44)))
        self.assertEqual(audit_sunbreak(raw)['attributes'], 2)
        doc = EfxFile.from_bytes(raw, version=2818730)
        mesh = doc.entries[0].attributes[0].body
        self.assertEqual((mesh['PartsStartNo'], mesh['PlaySpeed'], mesh['RotationOrder']), ((1, 2), (3, 4), 9))
        mesh['texturePaths'] = ['longer_mask.tex']
        result = doc.build_validated()
        self.assertEqual(audit_sunbreak(result)['attributes'], 2)
        self.assertEqual(mesh['texBlockLength'], len('longer_mask.tex\0'.encode('utf-16le')))

    def test_zero_group_in_nested_effect_is_blocked_even_when_it_roundtrips(self):
        inner = ribbon(3, 10)
        raw = effect((141, struct.pack('<I', len(inner)) + inner))
        self.assertEqual(EfxFile.from_bytes(raw, version=2818730).write(), raw)
        with self.assertRaisesRegex(ValueError, '3 // 10'):
            audit_sunbreak(raw)
        for valid in (ribbon(30, 10), ribbon(3, 0)):
            self.assertEqual(audit_sunbreak(valid)['attributes'], 2)

    def test_refuse_unverified_and_malformed_boundaries(self):
        for tag, payload in [(999, bytes(4)), (121, bytes(16)), (168, bytes(20)),
                             (13, bytes(20) + struct.pack('<I', 4) + bytes(20))]:
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                payload_size(tag, payload)
        with self.assertRaisesRegex(ValueError, 'misaligned ribbon'):
            raw = bytearray(ribbon(30, 10))
            doc = EfxFile.from_bytes(raw, version=2818730)
            doc.entries[0].attributes[1].body['FollowFlags'] = 0xbf800000
            audit_sunbreak(doc.write())


class ConversionCliTests(unittest.TestCase):
    def run_cli(self, *args):
        stream = io.StringIO()
        with redirect_stdout(stream):
            status = main(['efx', *map(str, args), '--json'])
        return status, json.loads(stream.getvalue())

    def test_strict_conversion_dry_run_and_verified_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            src = Path(directory) / 'beta.efx.6227468'
            dst = Path(directory) / 'rise.efx.2818730'
            src.write_bytes(depth(0, extra=1))
            cmd = ['convert-sunbreak', src, '-o', dst]
            status, error = self.run_cli(*cmd)
            self.assertEqual(status, 2)
            self.assertIn('DepthOperator', error['error'])
            self.assertFalse(dst.exists())
            status, report = self.run_cli(*cmd, '--allow-approximations', '--dry-run')
            self.assertEqual(status, 0, report)
            self.assertTrue(report['details']['issues'])
            self.assertFalse(dst.exists())
            src.write_bytes(depth(2))
            status, report = self.run_cli(*cmd)
            self.assertEqual(status, 0, report)
            self.assertFalse(report['details']['issues'])
            self.assertEqual(src.read_bytes(), depth(2))
            status, result = self.run_cli('audit-sunbreak', dst)
            self.assertEqual(status, 0, result)
            self.assertEqual(result['types'], {'169': 1})
            saved = dst.read_bytes()
            src.write_bytes(depth(4))
            self.assertEqual(self.run_cli(*cmd, '--allow-approximations')[0], 2)
            self.assertEqual(dst.read_bytes(), saved)

    def test_protect_template_and_reject_wrong_suffix(self):
        with tempfile.TemporaryDirectory() as directory:
            src = Path(directory) / 'beta.efx.6227468'
            donor = Path(directory) / 'native.efx.2818730'
            src.write_bytes(depth(1))
            donor.write_bytes(ribbon(30, 10))
            self.assertEqual(self.run_cli('convert-sunbreak', src, '--template', donor, '-o', donor)[0], 2)
            self.assertEqual(donor.read_bytes(), ribbon(30, 10))
            self.assertEqual(self.run_cli('convert-sunbreak', src, '-o', src.with_suffix('.99'))[0], 2)

    def test_linked_audit_rejects_missing_and_truncated_texture(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            assets = root / 'natives/STM/vfx'
            assets.mkdir(parents=True)
            source = assets / 'test.efx.2818730'
            path = 'vfx/test.uvs\0'
            body = struct.pack('<4i2fII', 0, 1, 0, 1, 1, 1, 0, len(path))
            source.write_bytes(effect((88, body + path.encode('utf-16le'))))
            atlas = UvsFile()
            atlas.version = 7
            atlas.textures = [UvsTexture(path='vfx/test.tex')]
            atlas.sequences = [UvsSequence(patterns=[UvsPattern()])]
            (assets / 'test.uvs.7').write_bytes(atlas.write())
            cmd = ('audit-sunbreak', source, '--game-dir', root)
            status, report = self.run_cli(*cmd)
            self.assertEqual(status, 2)
            self.assertIn('test.tex.28', report['error'])
            tex = assets / 'test.tex.28'
            raw = (struct.pack('<IihhhBBiiIi', TEX_MAGIC, 28, 4, 4, 1, 1, 16, 99, -1, 0, 256)
                   + bytes(8) + struct.pack('<qii', 56, 16, 16) + bytes(range(16)))
            tex.write_bytes(raw[:-1])
            self.assertEqual(self.run_cli(*cmd)[0], 2)
            tex.write_bytes(raw)
            status, report = self.run_cli(*cmd)
            self.assertEqual(status, 0, report)
            self.assertEqual(report['render_assets']['tex'], 1)


class EffectAssetTests(unittest.TestCase):
    def test_index_allocation_cannot_be_inferred_from_draws(self):
        # The failing airwave file had all draw data but a zero GPU allocation.
        header = SimpleNamespace(format_version=MeshMainVersion.RE_RT, mesh_offset=128)
        buffer = SimpleNamespace(vertex_buffer_size=89520, vertex_buffer_offset=256,
                                 index_buffer_offset=89776, has_32bit_indices=False,
                                 buffer_payloads={0: SimpleNamespace(face_bytes=bytes(30644))})
        doc = SimpleNamespace(header=header, mesh_buffer=buffer)
        raw = bytearray(89776 + 30644)
        for size in (0, 30642, 30645, 30646):
            struct.pack_into('<2I', raw, 128 + 0x20, 89520, size)
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, 'index'):
                validate_rise_buffers(raw, doc)
        struct.pack_into('<2I', raw, 128 + 0x20, 89520, 30644)
        self.assertEqual(validate_rise_buffers(raw, doc), (89520, 30644))

    def test_atlas_preserves_cutouts_and_rejects_dangling_texture(self):
        atlas = UvsFile()
        atlas.version = 8
        atlas.textures = [UvsTexture(path='art/vfx/test.tex')]
        p = UvsPattern(cutout_uvs=[(0, 0), (.5, .25), (1, 1)], cutout_uv_count=3)
        atlas.sequences = [UvsSequence(patterns=[p])]
        result = UvsFile()
        result.read(convert_uvs(atlas.write()), 7)
        self.assertEqual(result.sequences[0].patterns, [p])
        p.texture_index = 2
        with self.assertRaisesRegex(ValueError, 'texture index'):
            convert_uvs(atlas.write())

    def test_mip_bytes_and_truncation(self):
        raw = (struct.pack('<IihhhBBiiIi', TEX_MAGIC, 241106027, 4, 4, 1, 1, 16, 99, -1, 0, 256)
               + bytes(8) + struct.pack('<qii', 56, 16, 16) + bytes(range(16)))
        result = convert_tex(raw)
        self.assertEqual(struct.unpack_from('<I', result, 4)[0], 28)
        self.assertEqual(result[40:], raw[40:])
        with self.assertRaises(ValueError):
            convert_tex(raw[:-1])
