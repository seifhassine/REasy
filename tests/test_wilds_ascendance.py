"""Ascendance format isolation, preview capabilities and native animation decoding."""
import os
from pathlib import Path
import struct
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np

from file_handlers.motion.errors import MotionParseError, MotionWriteError, MotionValidationError
from file_handlers.motion.format_registry import require_motion_format
from file_handlers.motion.motlist_file import MotListFile
from file_handlers.motion.motlist_handler import MotListHandler
from file_handlers.motion.mot_list.model import MotionSlotType, MotList, MotionSlot
from file_handlers.motion.mot_list.validator import MotListV85Validator
from file_handlers.motion.profiles import DMC5_PROFILE
from file_handlers.motion.preview.support_registry import entity_motion_support_for_format
from file_handlers.motion.wilds.codec import (
    WILDS_MOTION_FORMAT_CODEC, WILDS_ASCENDANCE_MOTION_FORMAT_CODEC,
)
from file_handlers.motion.evaluation.binding import bind_motion
from file_handlers.motion.evaluation.mhr import MHR_EVALUATION_PROFILE
from file_handlers.motion.evaluation.sampling import MotionEvaluator
from file_handlers.motion.evaluation.source_adapter import rig_from_motion_skeleton


CORPUS = Path(os.environ.get('REASY_ASCENDANCE_CORPUS', Path(__file__).parent / 'TESTFILE/WildsAscendance'))


def empty_list(version):
    header = struct.pack('<I4sQQQQQI', version, b'mlst', 0, 80, 80, 52, 0, 0)
    return (header + 'empty\0'.encode('utf-16le')).ljust(80, b'\0')


class AscendanceDispatchTests(unittest.TestCase):
    def test_empty_slot_does_not_expand_the_dmc5_writer_contract(self):
        with self.assertRaisesRegex(MotionValidationError, 'slot payload type'):
            MotListV85Validator(DMC5_PROFILE).validate(
                MotList('empty', [MotionSlot(7, MotionSlotType.EMPTY, None)]))

    def test_empty_slot_sentinel_is_preserved(self):
        data = bytearray(empty_list(1296))
        struct.pack_into('<Q', data, 24, 88)
        struct.pack_into('<I', data, 48, 1)
        data.extend(bytes(8 + 72))
        struct.pack_into('<H', data, 88 + 8, 7)
        data[88 + 20] = 255
        document = WILDS_ASCENDANCE_MOTION_FORMAT_CODEC.parse(data)
        self.assertEqual(document.slots[0].motion_id, 7)
        self.assertIs(document.slots[0].slot_type, MotionSlotType.EMPTY)
        self.assertIsNone(document.slots[0].payload)

    def test_versions_select_distinct_read_only_profiles_and_preview_support(self):
        for version, codec, mot, clip in (
            (992, WILDS_MOTION_FORMAT_CODEC, 932, 85),
            (1296, WILDS_ASCENDANCE_MOTION_FORMAT_CODEC, 1134, 95),
        ):
            with self.subTest(version=version):
                raw = empty_list(version)
                self.assertIs(require_motion_format(raw), codec)
                facade = MotListFile()
                facade.read(raw)
                self.assertEqual(facade.profile.mot.version, mot)
                self.assertEqual(facade.profile.mot_clip.version, clip)
                self.assertIsNotNone(entity_motion_support_for_format(codec))
                handler = MotListHandler()
                handler.adopt_document(facade, raw, notify=False)
                self.assertFalse(handler.supports_editing())
                with self.assertRaisesRegex(MotionWriteError, f'CLIP {clip}'):
                    facade.write()

    def test_legacy_reader_does_not_accept_new_container(self):
        raw = empty_list(1296)
        self.assertFalse(WILDS_MOTION_FORMAT_CODEC.matches(raw))
        with self.assertRaisesRegex(MotionParseError, 'expected MOTLIST 992'):
            WILDS_MOTION_FORMAT_CODEC.parse(raw)


@unittest.skipUnless(CORPUS.is_dir(), 'Ascendance native corpus absent')
class AscendanceCorpusTests(unittest.TestCase):
    def test_external_mot_links_report_the_resource_dependency(self):
        path = CORPUS / 'motion/player/common/plc_comms/plc_comms.motlist.1296'
        with self.assertRaisesRegex(MotionParseError, 'external MOT reference requires resolution: Motion/Player/'):
            WILDS_ASCENDANCE_MOTION_FORMAT_CODEC.parse(path.read_bytes(), label=path.name)

    def test_native_empty_slots_do_not_hide_valid_weapon_gimmick_motions(self):
        paths = sorted((CORPUS / 'motion/player/weapongimmick').rglob('*.motlist.1296'))
        self.assertTrue(paths)
        empty_count = 0
        for path in paths:
            with self.subTest(path=path.name):
                raw = path.read_bytes()
                document = require_motion_format(raw).parse(raw, label=path.name)
                for slot in document.slots:
                    if slot.slot_type is MotionSlotType.EMPTY:
                        empty_count += 1
                        self.assertIsNone(slot.payload)
        self.assertGreater(empty_count, 0)

    def test_all_fourteen_weapon_animation_lists_decode(self):
        root = CORPUS / 'motion/player/weapon'
        paths = sorted(root.glob('wp*/wp*_00/wp*_00.motlist.1296'))
        self.assertEqual({p.parts[-3] for p in paths}, {f'wp{i:02}' for i in range(14)})
        for path in paths:
            with self.subTest(path=path.name):
                codec = require_motion_format(path.read_bytes())
                self.assertIs(codec, WILDS_ASCENDANCE_MOTION_FORMAT_CODEC)
                document = codec.parse(path.read_bytes(), label=path.name)
                self.assertTrue(document.tracks)
                self.assertTrue(all(np.isfinite(t.track.values).all() for t in document.tracks))
                self.assertTrue(any(s.payload and s.payload.value.sequences for s in document.slots))
                self.assertFalse(any('CLIP' in s.kind for s in document.deferred_sections))
                motion = next(s.payload.value for s in document.slots
                              if s.payload and s.payload.value.end_frame > 1)
                profile = MHR_EVALUATION_PROFILE
                rig = rig_from_motion_skeleton(motion, scale=(1, 1, 1), joint_binding=profile.joint_binding)
                evaluator = MotionEvaluator(bind_motion(motion, rig, profile.joint_binding),
                                            profile.sampling_policy, profile.pose_composition_policy)
                for frame in (0, motion.end_frame / 2, motion.end_frame):
                    self.assertTrue(np.isfinite(evaluator.sample_frame(frame).world_matrices).all())

    def test_tree_is_explicitly_unsupported(self):
        paths = sorted((CORPUS / 'motion/player/weapon').glob('wp*/wp*_tree/*.motlist.1296'))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(path=path.name), self.assertRaisesRegex(MotionParseError, 'Motion Tree 23'):
                WILDS_ASCENDANCE_MOTION_FORMAT_CODEC.parse(path.read_bytes(), label=path.name)


if __name__ == '__main__':
    unittest.main()
