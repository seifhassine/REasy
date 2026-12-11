"""Wilds mount semantics and native CLIP -> 528 holding regressions."""
import os
from pathlib import Path
import unittest

from file_handlers.motion.errors import MotionWriteError
from file_handlers.motion.mhr.storage import MhrMotion, MhrSequenceTrack
from file_handlers.motion.mot_clip.model import (ClipNode, ClipProperty, ClipKey, ClipPropertyType,
                                                ClipInterpolation, CompactMotClip)
from file_handlers.motion.sequence.model import SequenceData, SequenceCategory
from file_handlers.motion.wilds.events import weapon_hold_keys, sampled_hold_keys


def sequence(role, values, *, end=80):
    prop = ClipProperty('_OverwriteWpConstType', ClipPropertyType.ENUM, 0, end,
                        set_after_end_frame=True,
                        keys=[ClipKey(frame, value=value, interpolation=ClipInterpolation.DISCRETE_TO_END)
                              for frame, value in values])
    node = ClipNode('app.motion_track.' + ('WeaponVisual' if role == 'main' else 'SubWeaponVisual'), properties=[prop])
    return SequenceData(SequenceCategory.EXTRA_2, CompactMotClip(end, ClipNode('Root', children=[node])),
                        [MhrSequenceTrack()])


def defaults(left=2, right=3):
    return {hand: ClipProperty(f'_{hand}Wp', ClipPropertyType.S32, keys=[ClipKey(value=value)])
            for hand, value in (('left', left), ('right', right))}


class WildsHoldTests(unittest.TestCase):
    def test_mounts_preserve_subweapon_and_restore_none(self):
        motion = MhrMotion('mount_test', end_frame=80, sequences=[sequence('main', [(0, 'R_WEP'), (20, 'OFF'), (40, 'NONE')])])
        keys = weapon_hold_keys(motion, defaults())
        self.assertEqual(keys, {'_leftWp': [(0, 1), (40, 2), (80, 2)],
                                '_rightWp': [(0, 4), (20, 3), (80, 3)]})

    def test_main_and_sub_can_move_together_and_override_per_slot(self):
        motion = MhrMotion('mount_test', end_frame=80, sequences=[sequence('main', [(0, 'R_WEP'), (78, 'L_WEP')]),
                                                  sequence('sub', [(0, 'R_WEP_SUB'), (78, 'L_WEP_SUB')])])
        keys = weapon_hold_keys(motion, defaults())
        self.assertEqual(keys['_rightWp'], [(0, 4), (78, 1), (80, 1)])
        self.assertEqual(keys['_leftWp'], [(0, 1), (78, 4), (80, 4)])
        override = sequence('main', [(0, 'OFF')])
        changed = weapon_hold_keys(motion, defaults(), overrides=[override])
        self.assertEqual(changed['_rightWp'][0], (0, 3))
        self.assertEqual(changed['_leftWp'][-1], (80, 3))

    def test_segment_sampling_clips_and_remaps_switches(self):
        motion = MhrMotion('mount_test', end_frame=80, sequences=[sequence('main', [(0, 'R_WEP'), (78, 'L_WEP')])])
        keys = weapon_hold_keys(motion, defaults(2, 1))
        samples = [(motion, f) for f in (76., 77.5, 79., 80.)]
        actual = sampled_hold_keys(samples, [keys]*4, {})
        self.assertEqual(actual, {'_leftWp': [(0, 1), (2, 2), (3, 2)],
                                 '_rightWp': [(0, 2), (2, 1), (3, 1)]})

    def test_unrepresentable_and_conditional_mounts_fail_visibly(self):
        for mutate, message in ((lambda s: setattr(s.clip.root.children[0].properties[0].keys[0], 'value', 'PORTER'), 'no Rise'),
                                (lambda s: setattr(s.tracks[0], 'filter_page0', 1), 'Conditional'),
                                (lambda s: setattr(s.clip.root.children[0].properties[0].keys[0], 'offset_frame', True), 'timing')):
            item = sequence('main', [(0, 'R_WEP')])
            mutate(item)
            with self.assertRaisesRegex(MotionWriteError, message):
                weapon_hold_keys(MhrMotion('mount_test', end_frame=80, sequences=[item]), defaults())


CORPUS = Path(os.environ.get('REASY_ASCENDANCE_CORPUS', Path(__file__).parent/'TESTFILE/WildsAscendance'))


@unittest.skipUnless(CORPUS.is_dir(), 'Ascendance corpus absent')
class NativeWildsClipTests(unittest.TestCase):
    def test_dump_and_layout_include_native_overrides(self):
        from file_handlers.motion.inspection import describe_motion_list
        path = next((CORPUS/'motion/player/weapon/wp03').glob('wpex*_00/*.1296'))
        raw = path.read_bytes()
        dumped = describe_motion_list(raw, path.name, motion_ids=[0], detail='dump')['motions'][0]
        properties = [p for s in dumped['sequences'] for n in s['tree']['children']
                      if n['name'] == 'app.motion_track.WeaponVisual' for p in n['properties']
                      if p['name'] == '_OverwriteWpConstType']
        self.assertEqual(properties[0]['keys'][0]['value'], 'R_WEP')
        # Use a slot with physical overrides for layout, not only MOT sequences.
        from file_handlers.motion.wilds.codec import WILDS_ASCENDANCE_MOTION_FORMAT_CODEC as CODEC
        doc = CODEC.parse(raw)
        slot = next(s for s in doc.slots if s.overrides)
        layout = describe_motion_list(raw, path.name, motion_ids=[slot.motion_id], detail='layout')['motions'][0]
        self.assertTrue(layout['overrides'])
        for record in layout['overrides']:
            self.assertLess(record['wrapper'][0], record['clip'][0])
            self.assertLessEqual(record['clip'][1], record['track_span'][0])

    def test_native_ex_mount_tracks_decode_named_enums_and_both_weapon_roles(self):
        from file_handlers.motion.wilds.codec import WILDS_ASCENDANCE_MOTION_FORMAT_CODEC as CODEC
        for family, switch in ((3, 78), (9, 80)):
            path = next((CORPUS/f'motion/player/weapon/wp{family:02}').glob('wpex*_00/*.1296'))
            doc = CODEC.parse(path.read_bytes())
            motion = next(s.payload.value for s in doc.slots if s.motion_id == 0)
            self.assertTrue(any(s.overrides for s in doc.slots))
            keys = weapon_hold_keys(motion, defaults(2, 1 if family == 3 else 3))
            self.assertEqual(keys['_leftWp'][:2], [(0, 1), (switch, 2 if family == 3 else 4)])
            self.assertEqual(keys['_rightWp'][:2], [(0, 2 if family == 3 else 4), (switch, 1)])
            nodes = [node for seq in motion.sequences for node in seq.clip.root.children]
            prop = next(p for n in nodes if n.name == 'app.motion_track.WeaponVisual'
                        for p in n.properties if p.name == '_OverwriteWpConstType')
            self.assertEqual([(k.frame, k.value) for k in prop.keys][:2], [(0, 'R_WEP'), (switch, 'L_WEP')])
            self.assertNotEqual(prop.name_hash, 0)
