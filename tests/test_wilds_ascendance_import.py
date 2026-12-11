"""EX weapon selection and native 1296 -> 528 import/bake integration."""
from contextlib import redirect_stdout, redirect_stderr
import io
import json
import copy
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from file_handlers.motion.format_registry import require_motion_format
from file_handlers.motion.mhr.codec import MHR_MOTION_FORMAT_CODEC as RISE
from file_handlers.motion.mhr.editing import next_motion_id
from file_handlers.motion.mhr.importing import verify_imported_motion, verify_native_contract
from file_handlers.motion.motlist_handler import MotListHandler
from file_handlers.motion.preview.controller import MotionPreviewController
from file_handlers.motion.preview.mhr_assets import MhrPreviewAssets, preview_context, find_rise_installation, WEAPON_PRESETS
from file_handlers.motion.evaluation.mhr import MHR_EVALUATION_PROFILE
from file_handlers.motion.evaluation.wilds_retarget import wilds_to_rise
from file_handlers.motion.wilds.weapons import wilds_weapon_family
from tools.cli.main import main


CORPUS = Path(os.environ.get('REASY_ASCENDANCE_CORPUS', Path(__file__).parent / 'TESTFILE/WildsAscendance'))
FAMILIES = ('greatsword', 'shortsword', 'dualblades', 'longsword', 'hammer', 'horn', 'lance',
            'gunlance', 'slashaxe', 'chargeaxe', 'insectglaive', 'bow', 'heavybowgun', 'lightbowgun')


class ExWeaponFamilyTests(unittest.TestCase):
    def test_main_and_ex_lists_select_the_same_weapon(self):
        for index, family in enumerate(FAMILIES):
            for name in (f'wp{index:02}_00', f'wpEX{index:02}_00', f' WPEX{index:02}_00.motlist.1296 '):
                with self.subTest(name=name):
                    self.assertEqual(wilds_weapon_family(name), family)
        for name in ('plc_BaseMove', 'wpEX14_00', 'wpEX03other', 'wpEX3_00', 'wpother03_00'):
            with self.subTest(name=name):
                self.assertIsNone(wilds_weapon_family(name))


@unittest.skipUnless(CORPUS.is_dir() and find_rise_installation(), 'Ascendance corpus/Rise assets absent')
class AscendanceImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assets = MhrPreviewAssets(preview_context(MotListHandler()))
        cls.sources = {}

    @classmethod
    def donor(cls, index):
        if index not in cls.sources:
            path = next((CORPUS / f'motion/player/weapon/wp{index:02}').glob('wpex*_00/*.motlist.1296'))
            raw = path.read_bytes()
            cls.sources[index] = path, require_motion_format(raw).parse(raw, label=path.name)
        return cls.sources[index]

    def run_cli(self, args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main([*args, '--json'])
        self.assertEqual(code, 0, stdout.getvalue() + stderr.getvalue())
        return json.loads(stdout.getvalue())['details']

    def test_all_ex_lists_bind_corresponding_weapon_meshes(self):
        for index, family in enumerate(FAMILIES):
            with self.subTest(family=family):
                _, source = self.donor(index)
                inferred = wilds_weapon_family(source.name)
                target = self.assets.load(inferred)
                self.assertEqual(inferred, family)
                weapons = [part for part in target.parts if part.key.startswith('weapon:')]
                self.assertEqual([p.key for p in weapons], ['weapon:' + name for name, _ in WEAPON_PRESETS[family]])
                self.assertTrue(all(p.mesh is not None and p.mdf_path and p.parent_joint for p in weapons))
                motions = [slot.payload.value for slot in source.slots
                           if slot.payload is not None and slot.payload.value.end_frame > 1]
                motion = next((motion for motion in motions
                               if any(not np.isfinite(j.translation).all() for j in motion.skeleton.joints)), motions[0])
                controller = MotionPreviewController(MHR_EVALUATION_PROFILE)
                self.assertTrue(controller.load(motion, target.rig, retarget=wilds_to_rise(inferred)), controller.error_message)
                controller.set_frame(motion.end_frame / 2)
                self.assertTrue(np.isfinite(controller.sample().pose.world_matrices).all())

    def test_missing_required_ancestor_rest_transform_is_not_substituted(self):
        _, source = self.donor(3)
        motion = copy.deepcopy(next(s.payload.value for s in source.slots if s.motion_id == 60))
        ancestor = next(j for j in motion.skeleton.joints if j.name == 'Spine_1')
        ancestor.translation = (float('nan'), 0, 0)
        target = self.assets.load('longsword')
        retarget = wilds_to_rise('longsword')
        profile = MHR_EVALUATION_PROFILE
        with self.assertRaisesRegex(ValueError, 'Spine_1.*finite default translation'):
            retarget.evaluator(retarget.bind(motion, target.rig), profile.sampling_policy,
                               profile.pose_composition_policy, profile.joint_binding)

    def test_cli_transfers_native_ex_hand_switches_and_retimes_cut(self):
        from file_handlers.motion.mhr.attachments import weapon_hold_properties
        for index, switch in ((3, 78), (9, 80)):
            donor_path, donor = self.donor(index)
            family = FAMILIES[index]
            raw = self.assets.resource(f'player/mot/plw_{family}_100.motlist.528')[1]
            target = RISE.parse(raw)
            new_id = next_motion_id(target)
            with self.subTest(family=family), tempfile.TemporaryDirectory() as directory:
                directory = Path(directory)
                target_path = directory / f'{target.name}.motlist.528'
                target_path.write_bytes(raw)
                options = ['--donor', str(donor_path), '--hold-template', str(target_path)]
                out = directory / 'held.motlist.528'
                self.run_cli(['motion', 'import-wilds', str(target_path), *options,
                              '--motion', f'0:{new_id}', '-o', str(out)])
                result = RISE.parse(out.read_bytes())
                actual = next(s.payload.value for s in result.slots if s.motion_id == new_id)
                holds = weapon_hold_properties(actual)
                self.assertEqual([(k.frame, k.value) for k in holds['left'].keys][:2],
                                 [(0, 1), (switch, 2 if index == 3 else 4)])
                self.assertEqual([(k.frame, k.value) for k in holds['right'].keys][:2],
                                 [(0, 2 if index == 3 else 4), (switch, 1)])
                baked = directory / 'retimed.motlist.528'
                self.run_cli(['motion', 'bake', str(target_path), *options, '--target', str(new_id),
                              '--segment', '0', str(switch-2), str(switch+2), '2', '-o', str(baked)])
                actual = next(s.payload.value for s in RISE.parse(baked.read_bytes()).slots if s.motion_id == new_id)
                holds = weapon_hold_properties(actual)
                self.assertEqual([(k.frame, k.value) for k in holds['left'].keys][:2],
                                 [(0, 1), (1, 2 if index == 3 else 4)])
                omitted = directory / 'idle.motlist.528'
                self.run_cli(['motion', 'import-wilds', str(target_path), *options, '--events', 'none',
                              '--motion', f'0:{new_id}', '-o', str(omitted)])
                actual = next(s.payload.value for s in RISE.parse(omitted.read_bytes()).slots if s.motion_id == new_id)
                for prop in weapon_hold_properties(actual).values():
                    self.assertEqual(len({k.value for k in prop.keys}), 1)
                self.assertEqual(target_path.read_bytes(), raw)

    def test_ex_cli_append_replace_and_segmented_bake(self):
        from tests.test_wilds_import import motion_value
        for index in (3, 9):
            family = FAMILIES[index]
            donor_path, donor = self.donor(index)
            slot = min((s for s in donor.slots if s.payload and s.payload.value.end_frame > 0
                        and not s.payload.value.looping), key=lambda s: s.payload.value.end_frame)
            raw = self.assets.resource(f'player/mot/plw_{family}_100.motlist.528')[1]
            target = RISE.parse(raw)
            _, rig = self.assets.mesh('player/mod/m/bone/m_shadow.mesh.2109148288')
            new_id = next_motion_id(target)
            with self.subTest(family=family), tempfile.TemporaryDirectory() as directory:
                directory = Path(directory)
                target_path = directory / f'{target.name}.motlist.528'
                target_path.write_bytes(raw)
                output = directory / 'imported.motlist.528'
                options = ['--donor', str(donor_path), '--hold-template', str(target_path)]
                details = self.run_cli(['motion', 'import-wilds', str(target_path), *options,
                                        '--motion', f'{slot.motion_id}:{new_id}', '-o', str(output)])
                self.assertEqual(details['imported'][0]['attach_family'], family)
                result = RISE.parse(output.read_bytes())
                self.assertEqual(RISE.write(result), output.read_bytes())
                self.assertEqual(len(result.slots), len(target.slots) + 1)
                by_id = {s.motion_id: s for s in result.slots}
                for before in target.slots:
                    if before.payload:
                        self.assertEqual(motion_value(before.payload.value), motion_value(by_id[before.motion_id].payload.value))
                imported = by_id[new_id].payload.value
                self.assertLess(verify_imported_motion(slot.payload.value, imported, rig, family=family,
                                                       hold_document=target, source_overrides=slot.overrides), 2e-5)
                self.assertLess(verify_native_contract(result, new_id, imported, rig), 1e-4)
                replacement = directory / 'replaced.motlist.528'
                self.run_cli(['motion', 'import-wilds', str(output), *options,
                              '--motion', f'{slot.motion_id}:{new_id}', '--replace', '-o', str(replacement)])
                self.assertEqual(len(RISE.parse(replacement.read_bytes()).slots), len(result.slots))
                baked = directory / 'baked.motlist.528'
                details = self.run_cli(['motion', 'bake', str(target_path), *options, '--target', str(new_id),
                                       '--segment', str(slot.motion_id), '0', '4', '1.5',
                                       '--segment', str(slot.motion_id), '4', 'end', '1', '-o', str(baked)])
                self.assertEqual(details['attach_family'], family)
                baked_doc = RISE.parse(baked.read_bytes())
                imported = next(s.payload.value for s in baked_doc.slots if s.motion_id == new_id)
                self.assertLess(verify_native_contract(baked_doc, new_id, imported, rig), 1e-4)
                self.assertEqual(target_path.read_bytes(), raw)


if __name__ == '__main__':
    unittest.main()
