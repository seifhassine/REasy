"""Sunbreak shader meanings must preserve native bytes and legacy edit paths."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import struct
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtWidgets import QApplication, QCheckBox, QDialog, QTreeWidgetItemIterator

from file_handlers.efx.efx_file import EfxFile, Reader, read_record, write_record, schema_for_version
from file_handlers.efx.efx_handler import EfxHandler
from file_handlers.efx.editing import EfxEditor, data, record_from_data
from file_handlers.efx.efx_viewer import EfxViewer, PATH_ROLE
from file_handlers.efx.value_widgets import ParameterDialog, ValueWidget
from file_handlers.efx.hit_preview import Camera, HitEmitter, render_hit
from tests.test_efx import golden
from tests.test_efx_graph import simple_values


# Original efd_0004_cm_00_0000, entry 14, ShaderSettings body (UID excluded).
SHADER_BYTES = bytes.fromhex(
    '00000000000000000000000000000000000080bf040e0000000000ff9a99193e9a99193e'
    '0000803f0000803f0000803f0000c842000000000000000000000000cdcc4c3ef9f8f83d'
    'cdcc4c3e00000000000000000000000000000000010000000000803f0000000000000000'
    '0000a0400000803f00000000ff00000000000000ff000000ff000000ff000000ff000000'
    'ff000000'
)


def native_shader():
    definition = schema_for_version(2818730)['AttributeTypes']['ShaderSettings']
    return read_record(Reader(SHADER_BYTES, 2818730), definition['Classname'], definition=definition)


def preview_document():
    editor = EfxEditor(EfxFile.from_bytes(golden(), version=2818730))
    values = simple_values('TypeRibbonLength')
    values.update(BlendFlags=0x32, Color=0xffffffff, ColorRange=0xffffffff, ColorRate=1.,
                  AlphaRate=1., SizeScalar=[1., 0.], Width=[1., 0.], Length=[4., 0.],
                  ShapeDivision=2, BasingPoint=[.5, .5], DirectionZ=[1., 0.])
    for kind, fields in [('TypeRibbonLength', values), ('ShaderSettings', data(native_shader()))]:
        editor.apply({'op': 'insert', 'path': 'entries/0/attributes', 'value': {'type': kind, 'fields': fields}})
    return EfxFile.from_bytes(editor.document.build_validated(), version=2818730)


class SunbreakShaderSemanticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_native_labels_leave_layout_and_legacy_json_intact(self):
        record = native_shader()
        self.assertEqual(len(SHADER_BYTES), 148)
        self.assertEqual(write_record(record), SHADER_BYTES)
        for key, label, offset, value in [('Saturation', 'SoftParticleDistance', 0, 0.),
                                         ('LayerNegative', 'DepthBias', 16, -1.)]:
            field = record.fields[key]
            self.assertEqual((field.display_name, field.offset, field.value), (label, offset, value))
            self.assertTrue(field.definition['Description'])
            self.assertIn(key, data(record))
            self.assertNotIn(label, data(record))
        restored = record_from_data(2818730, record.classname, data(record), record.definition)
        self.assertEqual(write_record(restored), SHADER_BYTES)
        for key, offset, value in [('Saturation', 0, .75), ('LayerNegative', 16, -2.5)]:
            record[key] = value
            expected = bytearray(SHADER_BYTES)
            struct.pack_into('<f', expected, 0, record['Saturation'])
            struct.pack_into('<f', expected, 16, record['LayerNegative'])
            self.assertEqual(write_record(record), expected)

    def test_unverified_versions_do_not_get_sunbreak_labels_or_bit_names(self):
        schema = schema_for_version(2621987)
        for kind in ('ShaderSettings', 'TypeRibbonLength'):
            for descriptor in schema['AttributeTypes'][kind]['Fields']:
                self.assertNotIn('DisplayName', descriptor)
                self.assertNotIn('BitNames', descriptor)

    def test_tree_and_parameter_dialog_use_native_names_with_legacy_paths(self):
        doc = preview_document()
        handler = EfxHandler()
        handler.filepath = 'effect.efx.2818730'
        handler.read(doc.write())
        viewer = EfxViewer(handler)
        dialog = ParameterDialog(handler.efx.entries[0], ('entries', '0'), 2818730)
        try:
            rows = {}
            iterator = QTreeWidgetItemIterator(viewer.tree)
            while iterator.value():
                row = iterator.value()
                path = row.data(0, PATH_ROLE)
                if path and path[-1] in ('Saturation', 'LayerNegative'):
                    rows[path[-1]] = row
                iterator += 1
            self.assertEqual(rows['Saturation'].text(0), 'SoftParticleDistance')
            self.assertEqual(rows['LayerNegative'].text(0), 'DepthBias')
            self.assertIn('rendered depth', rows['LayerNegative'].toolTip(0))
            controls = {path[-1]: (path, widget) for path, widget in dialog.controls}
            for key, label, value in [('Saturation', 'SoftParticleDistance', '.75'),
                                      ('LayerNegative', 'DepthBias', '-2.5')]:
                path, widget = controls[key]
                self.assertEqual(widget.parentWidget().layout().labelForField(widget).text(), label)
                self.assertEqual(path[-1], key)
                self.assertTrue(widget.toolTip())
                widget.control.setText(value)
            dialog._accept()
            viewer.editor.apply({'op': 'transaction', 'operations': dialog.operations})
            shader = next(a.body for a in viewer.editor.document.entries[0].attributes if a.name == 'ShaderSettings')
            expected = bytearray(SHADER_BYTES)
            struct.pack_into('<f', expected, 0, .75)
            struct.pack_into('<f', expected, 16, -2.5)
            self.assertEqual(write_record(shader), expected)
        finally:
            dialog.close()
            viewer.close()

    def test_named_front_direction_bit_preserves_repeat_and_blend(self):
        field = next(a.body.fields['BlendFlags'] for a in preview_document().entries[0].attributes
                     if a.name == 'TypeRibbonLength')
        widget = ValueWidget(field.kind, field.value, field.definition)

        def choose_parallel(dialog):
            boxes = dialog.findChildren(QCheckBox)
            facing = next(b for b in boxes if b.text().startswith('5 (0x20)'))
            repeat = next(b for b in boxes if b.text().startswith('4 (0x10)'))
            self.assertIn('ToCamera', facing.text())
            self.assertIn('ParallelCamera', facing.text())
            self.assertIn('TextureRepeatNum', repeat.text())
            self.assertTrue(facing.isChecked())
            self.assertTrue(repeat.isChecked())
            facing.setChecked(False)
            return QDialog.DialogCode.Accepted

        with patch.object(QDialog, 'exec', choose_parallel):
            widget._flags()
        self.assertEqual(widget.value(), 0x12)
        widget.close()

    def test_soft_particle_distance_does_not_desaturate_depthless_preview(self):
        entry = preview_document().entries[0]
        shader = next(a.body for a in entry.attributes if a.name == 'ShaderSettings')
        texture = np.full((4, 4, 4), [255, 16, 4, 255], np.uint8)
        options = dict(size=(160, 120), camera=Camera(yaw=90, pitch=0, span=8), bloom=False)
        images = []
        for distance in (0., .25, 1., 4., -1.):
            shader['Saturation'] = distance
            images.append(render_hit([HitEmitter(entry, [texture])], 1, **options))
        background = render_hit([], 1, **options)
        self.assertTrue(np.any(images[0] != background))
        self.assertGreater(np.max(images[0][:, :, 0].astype(int) - images[0][:, :, 1].astype(int)), 100)
        for image in images[1:]:
            np.testing.assert_array_equal(image, images[0])


if __name__ == '__main__':
    unittest.main()
