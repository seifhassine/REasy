"""Unknown resource tags must preserve data and still reject invalid layouts."""
import io
import os
from pathlib import Path
import struct
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

def retag(data, version, offset=0):
    result = bytearray(data)
    struct.pack_into('<I', result, offset, version)
    return bytes(result)


class ResourceVersionTests(unittest.TestCase):
    def test_motfsm_transition_stride_uses_unknown_version_payload(self):
        from types import SimpleNamespace
        from file_handlers.motfsm.transitions import TransitionTables
        for version, stride in ((31, 24), (43, 36)):
            source = struct.pack('<Ii', 7, 0) + bytes(stride)
            document = SimpleNamespace(version=999, source=source,
                transition_map_count=1, transition_map_tbl_offset=0,
                transition_data_count=1, transition_data_tbl_offset=8)
            tables = TransitionTables(document)
            self.assertEqual((tables.stride, tables.resolve(7)), (stride, 0))
            self.assertEqual(tables.version_match.layout, version)
            self.assertEqual(tables.record(0), bytes(stride))
            document.source = source[:-1]
            with self.assertRaises(ValueError):
                TransitionTables(document)

    def test_motion_outer_and_embedded_unknown_tags_roundtrip(self):
        from file_handlers.motion.dmc5_codec import DMC5_MOTION_FORMAT_CODEC as codec
        from file_handlers.motion.mot_list.model import MotList, MotionSlot, MotionSlotType, EmbeddedPayload
        from file_handlers.motion.mot.model import Motion
        from file_handlers.motion.mot_clip.model import CompactMotClip
        from file_handlers.motion.sequence.model import SequenceData, SequenceCategory
        from file_handlers.motion.motlist_file import MotListFile
        from file_handlers.motion.format_registry import require_motion_format
        from file_handlers.motion.preview.support_registry import entity_motion_support_for_format
        clip = SequenceData(SequenceCategory.VFX, CompactMotClip(total_frame=10))
        motion = Motion('attack', end_frame=10, raw_end_frame=10, sequences=[clip])
        model = MotList('player', [MotionSlot(1, MotionSlotType.MOT, EmbeddedPayload(motion), overrides=[clip])])
        raw = bytearray(retag(codec.write(model), 7777))
        table = struct.unpack_from('<Q', raw, 16)[0]
        base = struct.unpack_from('<Q', raw, table)[0]
        struct.pack_into('<I', raw, base, 8888)
        marker = b'CLIP' + struct.pack('<I', 27)
        self.assertEqual(raw.count(marker), 2)
        for _ in range(2):
            offset = raw.index(marker)
            struct.pack_into('<I', raw, offset + 4, 9999)
        document = MotListFile()
        document.read(raw)
        self.assertEqual(document.version_match.layout, 85)
        self.assertEqual(document.profile.mot.version, 8888)
        self.assertEqual(document.profile.mot_clip.version, 9999)
        self.assertIsNotNone(entity_motion_support_for_format(document.codec))
        self.assertEqual(document.write(), raw)
        document.model.slots[0].payload.value.name = 'changed'
        output = document.write()
        reopened = MotListFile()
        reopened.read(output)
        self.assertEqual(reopened.model.slots[0].payload.value.name, 'changed')
        self.assertEqual(reopened.profile.mot_clip.version, 9999)
        with self.assertRaises(ValueError):
            require_motion_format(raw[:-1])
        with self.assertRaises(ValueError):
            require_motion_format(retag(raw, 528))

    def test_lmt_unknown_tag_still_requires_a_valid_layout(self):
        from file_handlers.motion.format_registry import require_motion_format
        from file_handlers.motion.motlist_file import MotListFile
        raw = struct.pack('<4sHH', b'LMT\0', 123, 0)
        codec = require_motion_format(raw)
        self.assertEqual(codec.version_match.layout, 67)
        facade = MotListFile(codec)
        facade.read(raw)
        self.assertEqual(facade.version_match.declared_version, 123)
        with self.assertRaises(ValueError):
            require_motion_format(struct.pack('<4sHH', b'LMT\0', 123, 1))

    def test_font_tables_preserve_unknown_tag_when_edited(self):
        from file_handlers.gcf.model import GcfData, FontSlotMapping
        from file_handlers.gcf.codec import encode_gcf, decode_gcf
        from file_handlers.ift.model import IftData, IftEntry
        from file_handlers.ift.codec import encode_ift, decode_ift
        gcf = GcfData(15, 0, 1, 1, 1, .5, 0, None,
            [FontSlotMapping(0, '', 0, '', ('font/a.oft',), (1., 1.))])
        ift = IftData(1, 2., 16., 0, 'gui/icons.uvs', [IftEntry('Attack', 0, 0, 12., 14.)])
        for model, encode, decode in ((gcf, encode_gcf, lambda raw: decode_gcf(raw)[0]),
                                      (ift, encode_ift, decode_ift)):
            raw = retag(encode(model), 987654)
            parsed = decode(raw)
            self.assertEqual(parsed.version, 987654)
            self.assertEqual(parsed.version_match.method, 'probe')
            self.assertEqual(encode(parsed), raw)
            if hasattr(parsed, 'font_slots'):
                parsed.font_slots[0].asset_paths = ('font/changed.oft',)
                self.assertEqual(decode(encode(parsed)).font_slots[0].asset_paths, ('font/changed.oft',))
            else:
                parsed.entries[0].width = 24.
                self.assertEqual(decode(encode(parsed)).entries[0].width, 24.)
            self.assertEqual(struct.unpack_from('<I', encode(parsed))[0], 987654)
            with self.assertRaises(ValueError):
                decode(raw[:20])

    def test_oft_unknown_wrapper_tag(self):
        from file_handlers.oft.codec import encode_oft
        from file_handlers.oft.oft_file import OftFile
        sfnt = b'OTTO' + bytes(24)
        raw = encode_oft(sfnt)
        document = OftFile.from_bytes(raw, version=99)
        self.assertEqual(document.sfnt_data, sfnt)
        self.assertEqual(document.version_match.layout, 1)
        self.assertEqual(document.write(), raw)
        with self.assertRaises(ValueError):
            OftFile.from_bytes(raw[:5], version=99)

    def test_gui_unknown_tag_roundtrip(self):
        import uuid
        from file_handlers.gui.model import GuiDocument, GuiSymbol, GuiAnimation
        from file_handlers.motion.mot_clip.model import CompactMotClip
        from file_handlers.gui.codec import parse_gui
        from file_handlers.gui.serializer import serialize_gui
        animation = GuiAnimation(uuid.UUID(int=1), 'Attack', False, CompactMotClip(total_frame=10))
        symbol = GuiSymbol(uuid.UUID(int=2), 'Player', 'via.gui.Control', animations=[animation])
        raw = bytearray(retag(serialize_gui(GuiDocument(270020, None, [symbol])), 987654))
        offset = raw.index(b'CLIP')
        struct.pack_into('<I', raw, offset + 4, 8888)
        document = parse_gui(raw)
        self.assertEqual(document.version, 987654)
        self.assertEqual(document.version_match.layout, 270020)
        self.assertEqual(document.clip_version_match.declared_version, 8888)
        self.assertEqual(serialize_gui(document), raw)
        with self.assertRaises(ValueError):
            parse_gui(raw[:12])
        with self.assertRaises(ValueError):
            parse_gui(retag(raw, 43, offset + 4))

    def test_lightprobes_probe_unknown_suffix(self):
        from file_handlers.lightprobe.lprb_parser import parse_lprb
        from file_handlers.lightprobe.prb_parser import parse_prb
        raw = struct.pack('<4sIII6I', b'NPRB', 1, 24, 0, *([0x12345678] * 6))
        document = parse_lprb(raw, version=999)
        self.assertEqual(document.version_match.layout, 3)
        self.assertEqual(document.version, 999)
        self.assertEqual(document.terms_rgb.shape, (1, 6, 3))
        with self.assertRaises(ValueError):
            parse_lprb(raw[:-1], version=999)
        bsp = struct.pack('<3fI3fHHI', 0, 0, 0, 1, 1, 1, 1, 1, 1, 0xFFFFFFFF)
        raw = struct.pack('<III', 0, 0, len(bsp)) + bsp
        document = parse_prb(raw, version=999)
        self.assertEqual(document.version, 999)
        self.assertEqual(document.grid_indices.tolist(), [0xFFFFFFFF])
        with self.assertRaises(ValueError):
            parse_prb(raw[:-1], version=999)

    def test_ucurvelist_unknown_tag_and_edit(self):
        from file_handlers.ucurvelist.ucurvelist_file import UCurveListFile
        raw = retag(UCurveListFile(paths=['curve/a.ucurve'], ids=[7], lookup=[0]).write(), 999, 4)
        document = UCurveListFile().read(raw)
        self.assertEqual(document.write(), raw)
        document.paths[0] = 'curve/changed.ucurve'
        reopened = UCurveListFile().read(document.write())
        self.assertEqual((reopened.version, reopened.paths), (999, ['curve/changed.ucurve']))
        with self.assertRaises(ValueError):
            UCurveListFile().read(raw[:-1])

    def test_wel_unknown_suffix_without_selected_game(self):
        from file_handlers.wel.wel_file import WELFile, WELEventEntry
        from file_handlers.wel.wel_handler import WelHandler
        raw = WELFile(events=[WELEventEntry(mEventId=123)]).write()
        handler = WelHandler()
        handler.filepath = 'effect.wel.999'
        handler.read(raw)
        self.assertEqual(handler.version_match.method, 'probe')
        self.assertEqual(handler.wel.events[0].mEventId, 123)
        self.assertEqual(handler.rebuild(), raw)
        with self.assertRaises(ValueError):
            handler.read(raw[:-1])

    def test_pak_unknown_version_selects_entry_stride(self):
        from file_handlers.pak.pakfile import PakFile, MAGIC
        for layout in (2, 4):
            size = 24 if layout == 2 else 48
            table = (struct.pack('<qqII', 16 + size, 3, 2, 1) if layout == 2 else
                     struct.pack('<IIqqqqq', 1, 2, 16 + size, 3, 3, 0, 0))
            raw = struct.pack('<IBBHII', MAGIC, 9, 9, 0, 1, 0) + table + b'abc'
            document = PakFile()
            stream = io.BytesIO(raw)
            document.read_contents(stream, expected_paths={(2 << 32) | 1: 'test'})
            self.assertEqual(stream.read(), b'abc')
            self.assertEqual(document.version_match.layout, layout)
            self.assertEqual((document.header.major, document.header.minor), (9, 9))
            self.assertEqual((document.entries[0].path, document.entries[0].stored_size), ('test', 3))
            with self.assertRaises(ValueError):
                PakFile().read_contents(io.BytesIO(raw[:-1]))

    def test_mesh_new_suffix_uses_internal_identity_and_validates_offsets(self):
        from file_handlers.mesh.mesh_file import MeshFile, MeshMainVersion, MESH_MAGIC
        raw = bytearray(128)
        struct.pack_into('<4I', raw, 0, MESH_MAGIC, 386270720, len(raw), 0)
        document = MeshFile()
        document.read(raw, file_version=999)
        self.assertEqual(document.header.format_version, MeshMainVersion.DMC5)
        self.assertEqual(document.version_match.declared_version, (386270720, 999))
        struct.pack_into('<q', raw, 24, 99999)
        with self.assertRaises(ValueError):
            MeshFile().read(raw, file_version=999)


@unittest.skipUnless(os.environ.get('REASY_WILDS_PAK_DIR'), 'Set REASY_WILDS_PAK_DIR to a Wilds PAK directory')
class WildsRcolVersionTests(unittest.TestCase):
    def test_native_mesh_without_suffix_uses_game_context(self):
        from file_handlers.pak.reader import CachedPakReader
        from file_handlers.mesh.mesh_file import MeshFile, MeshMainVersion
        reader = CachedPakReader.from_paks([str(path) for path in Path(os.environ['REASY_WILDS_PAK_DIR']).glob('*.pak')], game='mhwilds')
        reader.prepare(full=True)
        raw = reader.get_file('natives/stm/art/library/light/lightpostlibrary/lp_assets/mesh/check/cube_a.mesh.241111606').getvalue()
        document = MeshFile()
        document.read(raw, file_version=None, game='MHWilds')
        self.assertEqual(document.header.vertices_offset, -1)
        self.assertEqual(document.header.format_version, MeshMainVersion.MHWILDS)
        self.assertEqual(document.version_match.method, 'probe')
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            MeshFile().read(raw, file_version=None)

    def test_attack_rcol_known_and_unknown_tags_preserve_rsz(self):
        from file_handlers.pak.reader import CachedPakReader
        from file_handlers.rcol.rcol_file import RcolFile
        from file_handlers.rsz.inspection import graph_value
        from utils.type_registry import TypeRegistry
        root = Path(__file__).resolve().parents[1]
        registry = TypeRegistry(str(root / 'resources/data/dumps/rszmhwilds_obt.json'))
        reader = CachedPakReader.from_paks([str(path) for path in Path(os.environ['REASY_WILDS_PAK_DIR']).glob('*.pak')], game='mhwilds')
        reader.prepare(full=True)
        for name, count in (('attack', 75), ('physicalattack', 2), ('subattack', 26)):
            raw = reader.get_file(f'natives/stm/gamedesign/player/actiondata/wp01/collision/collider/wp01_{name}.rcol.38').getvalue()
            for version in (38, 9001, 5):
                document = RcolFile()
                document.type_registry = registry
                document.read(raw, file_version=version)
                self.assertEqual((document.file_version, document.layout_version), (version, 27))
                before = [graph_value(document.rsz, index) for index in document.rsz.object_table]
                attacks = [info for info in document.rsz.instance_infos
                           if (registry.get_type_info(info.type_id) or {}).get('name', '').endswith('AttackParamPl')]
                self.assertEqual(len(attacks), count)
                output = document.write()
                reopened = RcolFile()
                reopened.type_registry = registry
                reopened.read(output, file_version=version)
                self.assertEqual([graph_value(reopened.rsz, index) for index in reopened.rsz.object_table], before)
                self.assertEqual(reopened.write(), output)


@unittest.skipUnless(os.environ.get('REASY_ASCENDANCE_CORPUS'), 'Set REASY_ASCENDANCE_CORPUS to extracted natives/stm')
class WildsMotionVersionTests(unittest.TestCase):
    def test_unknown_clip_tags_use_wilds_preview_and_inspection(self):
        from file_handlers.motion.motlist_handler import MotListHandler
        from file_handlers.motion.inspection import describe_motion_list
        from file_handlers.motion.preview.support_registry import entity_motion_support_for_format
        root = Path(os.environ['REASY_ASCENDANCE_CORPUS'])
        path = next(root.rglob('wpg00_04.motlist.1296'))
        raw = bytearray(retag(path.read_bytes(), 7777))
        marker = b'CLIP' + struct.pack('<I', 95)
        count = raw.count(marker)
        self.assertGreater(count, 0)
        for _ in range(count):
            offset = raw.index(marker)
            struct.pack_into('<I', raw, offset + 4, 8888)
        handler = MotListHandler()
        handler.read(raw)
        self.assertFalse(handler.supports_editing())
        self.assertEqual(handler.version_match.layout, 1296)
        self.assertEqual(handler.motlist_file.profile.mot_clip.structural_version, 95)
        self.assertEqual(handler.motlist_file.profile.mot_clip.version, 8888)
        self.assertIsNotNone(entity_motion_support_for_format(handler.motlist_file.codec))
        self.assertTrue(describe_motion_list(raw, path.name, detail='dump'))


if __name__ == '__main__':
    unittest.main()
