"""Stock Sunbreak billboard sizes and rotations, verified against native reader 0x431af30."""
import unittest

from file_handlers.efx.efx_file import Reader, read_record, schema_for_version, write_record


class SunbreakBillboardLayoutTests(unittest.TestCase):
    def parse(self, hex_payload):
        payload = bytes.fromhex(hex_payload)
        definition = schema_for_version(2818730)['AttributeTypes']['TypeBillboard3D']
        reader = Reader(payload, 2818730)
        body = read_record(reader, definition['Classname'], definition=definition)
        self.assertEqual(reader.pos, 76)
        self.assertEqual(write_record(body), payload)
        return body

    def test_native_common_impact_distortion(self):
        # efd_0004_cm_00_0000, original emitter 16.
        body = self.parse('00000000999999ffffffffff0000803f0000000000000000000000000000000000004040000000000000803f000000000000803f00000000000000000000803f000000000000000000000000')
        self.assertEqual(body['Rotation'], (0, 0))
        self.assertEqual(body['SizeScalar'], (3, 0))
        self.assertEqual(body['SizeX'], (1, 0))
        self.assertEqual(body['SizeY'], (1, 0))
        self.assertEqual(body['AlphaRate'], 0)

    def test_native_common_flash_keeps_angle_and_aspect(self):
        # efd_0004_cm_00_0000, original emitter 1.
        body = self.parse('0300000033000099030000ff0000803f6f12833b0000003f00000000920a063f0000c03f000000000000004000000000cdcc4c3f00000000000000000000803f000000000000000000000000')
        self.assertEqual(body['EdgeBlendRange'], .5)
        self.assertEqual(body['Rotation'][0], 0)
        self.assertAlmostEqual(body['Rotation'][1], 0.5235987901687622)
        self.assertEqual(body['SizeScalar'], (1.5, 0))
        self.assertEqual(body['SizeX'], (2, 0))
        self.assertAlmostEqual(body['SizeY'][0], .8)
        self.assertEqual(body['SizeY'][1], 0)


if __name__ == '__main__':
    unittest.main()
