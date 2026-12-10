"""Native Sunbreak ribbon records: sizes must not overlap the render scalar."""
import unittest

from file_handlers.efx.efx_file import Reader, read_record, schema_for_version, write_record


class SunbreakRibbonLayoutTests(unittest.TestCase):
    def check_native(self, kind, hex_payload, size, width, length):
        payload = bytes.fromhex(hex_payload)
        definition = schema_for_version(2818730)['AttributeTypes'][kind]
        reader = Reader(payload, 2818730)
        body = read_record(reader, definition['Classname'], definition=definition)
        self.assertEqual(reader.pos, len(payload))
        self.assertEqual(write_record(body), payload)
        self.assertAlmostEqual(body['SizeScalar'][0], size)
        self.assertEqual(body['SizeScalar'][1], 0)
        self.assertAlmostEqual(body['Width'][0], width)
        self.assertEqual(body['Width'][1], 0)
        self.assertEqual(body['Length'], length)
        self.assertEqual(body['TextureRepeatNum'], 1)

    def test_native_common_small_slash(self):
        # efd_0004_cm_00_0000, emitter 14, extracted from the original archives.
        self.check_native('TypeRibbonLength',
            '000000004c1a0fffffffffff0000a04200000000000000000000003f000000000000803f000000000000803f000000000000803f000000000000004100000000020000000000003f0000003f0000000000000000000000000000000000000000000000000000803f000000004c1a0f004c1a0fff4c1a0fff000000000000803f0000803f0000803f0000803f0000003f0000803f0000803f00000000',
            .5, 1, (8, 0))

    def test_native_palamute_gpu_spark(self):
        # efd_0004_ninken_00_0090, emitter 2, original GPU ribbon payload.
        self.check_native('TypeGpuRibbonLength',
            '0000000001000000ffffffffffffffff0000004000000000000000000ad7a33d000000009a99993e000000000000803f00000000280000000000a0400000c03f010000000000003f0000803f000000000000000000000000000000000000803f00000000',
            .08, .3, (5, 1.5))


if __name__ == '__main__':
    unittest.main()
