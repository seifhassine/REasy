"""Sized EFX attributes, binding-table fields and native Ascendance round trips."""
import os
from pathlib import Path
import struct
import unittest

from file_handlers.efx.efx_file import EfxFile, EfxParseError
from file_handlers.efx.format_registry import read_efx


CORPUS = Path(os.environ.get('REASY_ASCENDANCE_CORPUS', Path(__file__).parent / 'TESTFILE/WildsAscendance'))


def sized_effect():
    strings = b'effect\0'
    header = struct.pack('<4s11i', b'efxr', 1, 1, len(strings), 0, 0, 0, 0, 0, 0, 0, 0)
    entry = struct.pack('<iIii', 0, 1234, 1, 1)
    # UnitCulling: the length includes the unique ID, followed by its typed body.
    attribute = struct.pack('<iIiI10f', 134, 48, 123, 37, 0, 1, 2, 3, 4, 5, 0, 0, 0, -1)
    return header + strings + entry + attribute + bytes(8)


class SizedAttributeTests(unittest.TestCase):
    def test_conditional_field_tracks_flags_and_variable_attribute_length(self):
        text = 'Target\0'.encode('utf-16le')
        body = struct.pack('<I6f', 2, 0, 0, 0, 0, 0, 0) + struct.pack('<i', len(text)) + text
        raw = sized_effect()
        prefix = raw[:48 + len(b'effect\0') + 16]
        raw = prefix + struct.pack('<iIi', 169, len(body) + 4, 123) + body + bytes(8)
        document = read_efx(raw, 'effect.efx.6227468')
        self.assertEqual(document.build_validated(), raw)
        record = document.entries[0].attributes[0].body
        record['unknString0'] = 'LongerTarget'
        changed = read_efx(document.build_validated(), 'effect.efx.6227468')
        self.assertEqual(changed.entries[0].attributes[0].body['unknString0'], 'LongerTarget')
        record['flags'] = 0
        disabled = read_efx(document.build_validated(), 'effect.efx.6227468')
        self.assertNotIn('unknString0', disabled.entries[0].attributes[0].body.fields)
        disabled.entries[0].attributes[0].body['flags'] = 2
        with self.assertRaisesRegex(EfxParseError, 'Missing enabled EFX fields'):
            disabled.build_validated()

    def test_roundtrip_and_typed_edit(self):
        raw = sized_effect()
        document = read_efx(raw, 'effect.efx.6227468')
        self.assertEqual(document.build_validated(), raw)
        attribute = document.entries[0].attributes[0]
        self.assertEqual(attribute.unique_id, 123)
        center = attribute.body.fields['Center']
        attribute.body['Center'] = (0, 9, 2)
        expected = bytearray(raw)
        struct.pack_into('<f', expected, center.offset + 4, 9)
        self.assertEqual(document.build_validated(), expected)

    def test_attribute_boundary_cannot_consume_the_following_section(self):
        raw = bytearray(sized_effect())
        size_offset = 48 + len(b'effect\0') + 16 + 4
        for size, message in ((3, 'Invalid EFX attribute size'), (44, 'read outside file'), (52, 'size mismatch')):
            with self.subTest(size=size):
                struct.pack_into('<I', raw, size_offset, size)
                with self.assertRaisesRegex(EfxParseError, message):
                    read_efx(raw, 'effect.efx.6227468')

    def test_unknown_type_remains_an_error_even_with_a_valid_length(self):
        raw = bytearray(sized_effect())
        struct.pack_into('<i', raw, 48 + len(b'effect\0') + 16, 99999)
        with self.assertRaisesRegex(EfxParseError, 'attribute ID 99999'):
            read_efx(raw, 'effect.efx.6227468')


@unittest.skipUnless(CORPUS.is_dir(), 'Ascendance native corpus absent')
class AscendanceEfxCorpusTests(unittest.TestCase):
    def test_all_effects_roundtrip_byte_identically(self):
        paths = sorted((CORPUS / 'art/vfx/effecteditor').rglob('*.efx.6227468'))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(path=path):
                raw = path.read_bytes()
                self.assertEqual(read_efx(raw, str(path)).build_validated(), raw)

    def test_table_binding_edit_changes_the_table_without_serializing_an_inline_string(self):
        path = CORPUS / 'art/vfx/effecteditor/player/pl_cm/pl_ground/11_pl_pfluid_000.efx.6227468'
        document = read_efx(path.read_bytes(), str(path))
        attribute = next(a for a in document.all_attributes() if a.name == 'FluidParticle2DSimulator')
        self.assertEqual(attribute.body['TableBinding'], 'FlowMap')
        self.assertIs(attribute.parent_bone, document.bones[0])
        document.bones[0].name = 'RenamedFlowMap'
        output = document.build_validated()
        reopened = EfxFile.from_bytes(output, version=6227468)
        changed = next(a for a in reopened.all_attributes() if a.name == 'FluidParticle2DSimulator')
        self.assertEqual(changed.body['TableBinding'], 'RenamedFlowMap')
        self.assertEqual(changed.parent_bone.value, attribute.parent_bone.value)


if __name__ == '__main__':
    unittest.main()
