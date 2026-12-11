"""OBT EPV catalogs keep IDs, physical positions and stripped field identities."""
from collections import Counter
from contextlib import redirect_stdout, redirect_stderr
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock, sentinel

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from file_handlers.rsz.effect_inspection import effect_catalog, resource_references
from file_handlers.rsz.inspection import load_rsz
from file_handlers.rsz.rsz_data_types import ArrayData, ObjectData, StringData, U32Data
from file_handlers.rsz.rsz_file import TypeRegistryValidationError
from utils.type_registry import TypeRegistry


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT/'resources/data/dumps/rszmhwilds_obt.json'
CORPUS = Path(os.environ.get('REASY_ASCENDANCE_CORPUS', ROOT/'tests/TESTFILE/WildsAscendance'))


class EffectGraphTests(unittest.TestCase):
    def fixture(self):
        definitions = {1: {'name': 'app.EPVExpertHitData', 'fields': [
            {'name': 'v1', 'original_type': 'System.Collections.Generic.List`1<app.EPVExpertHitData.Element>'}]},
                       2: {'name': 'app.EPVExpertHitData.Element', 'fields': []}}
        registry = SimpleNamespace(json_path='rszmhwilds_obt.json', get_type_info=definitions.get)
        rsz = SimpleNamespace(type_registry=registry,
            instance_infos=[SimpleNamespace(type_id=i) for i in (0, 1, 2, 1, 2)],
            parsed_elements={0: {}, 1: {'v1': ArrayData([ObjectData(2), ObjectData(0)], ObjectData)},
                             2: {'ID': U32Data(7), 'v0': ArrayData([StringData('Art/test.efx')], StringData),
                                 'Cycle': ObjectData(2)},
                             3: {'v1': ArrayData([ObjectData(4)], ObjectData)},
                             4: {'ID': U32Data(7), 'Path': StringData('Art/other.efx.6227468')}},
            _rsz_userdata_dict={}, _resource_str_map={})
        return rsz

    def test_stripped_arrays_duplicate_ids_and_null_positions_are_preserved(self):
        rsz = self.fixture()
        catalog = effect_catalog(rsz)
        self.assertEqual([(e['container'], e['position'], e['instance'], e['id']) for e in catalog['elements']],
                         [(1, 0, 2, 7), (1, 1, 0, None), (3, 0, 4, 7)])
        selected = effect_catalog(rsz, root=3, element_id=7)
        self.assertEqual(len(selected['elements']), 1)
        self.assertEqual(selected['elements'][0]['references'][0]['path'], 'Art/other.efx.6227468')
        self.assertEqual(catalog['elements'][0]['references'],
                         [{'instance': 2, 'field': 'v0[0]', 'path': 'Art/test.efx', 'kind': 'efx'}])

    def test_unrelated_arrays_are_not_epv_and_dangling_graphs_fail(self):
        rsz = self.fixture()
        with self.assertRaisesRegex(ValueError, 'not an EPV'):
            effect_catalog(rsz, root=2)
        rsz.parsed_elements[2]['Cycle'].value = 999
        with self.assertRaisesRegex(ValueError, 'Invalid effect graph reference'):
            resource_references(rsz, [2])

    def test_external_userdata_resource_path_is_retained(self):
        rsz = self.fixture()
        rsz._rsz_userdata_dict[4] = object()
        rsz.get_rsz_userdata_string = lambda _: 'GameDesign/common.user'
        self.assertIn({'instance': 4, 'field': '$userdata', 'path': 'GameDesign/common.user', 'kind': 'user'},
                      resource_references(rsz, [4]))


@unittest.skipUnless(REGISTRY.is_file() and CORPUS.is_dir(), 'OBT registry/native corpus absent')
class NativeWildsEffectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with redirect_stdout(io.StringIO()):
            cls.registry = TypeRegistry(str(REGISTRY))
        cls.path = CORPUS/'art/vfx/effectprovider/weapon/it03/epvr_it03.pfb.18'
        cls.rsz = load_rsz(cls.path, cls.registry)

    def test_weapon_provider_has_multiple_expert_and_standard_containers(self):
        catalog = effect_catalog(self.rsz)
        self.assertEqual(self.rsz.game_version, 'MHWilds')
        self.assertEqual(len(catalog['containers']), 9)
        self.assertEqual(len(catalog['elements']), 175)
        self.assertGreater(len([e for e in catalog['elements'] if e['id'] == 0]), 1)
        row = catalog['elements'][0]
        self.assertEqual((row['container'], row['position'], row['id']), (74, 0, 0))
        self.assertEqual(row['references'][0]['path'], 'Art/VFX/EffectEditor/Common/hit/11_hit_kan_000.efx')
        full = effect_catalog(self.rsz, root=74, fixed_id=6, include_fields=True)
        self.assertEqual(full['elements'][0]['fields']['v0']['value'], [row['references'][0]['path']])
        self.assertEqual(full['enums'], {})

    def test_all_extracted_rsz_resources_and_epv_catalogs_parse_strictly(self):
        counts = Counter()
        paths = sorted(p for p in CORPUS.rglob('*') if p.is_file() and ('.pfb.' in p.name or '.user.' in p.name))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(path=path.name):
                rsz = load_rsz(path, self.registry)
                catalog = effect_catalog(rsz)
                counts['PFB' if '.pfb.' in path.name else 'USER'] += 1
                counts['elements'] += len(catalog['elements'])
                self.assertEqual(len(rsz.parsed_elements), len(rsz.instance_infos))
        self.assertEqual(counts['PFB'], 226)
        self.assertEqual(counts['USER'], 779)
        self.assertGreater(counts['elements'], 1000)

    def test_retail_registry_is_still_rejected(self):
        with redirect_stdout(io.StringIO()):
            retail = TypeRegistry(str(ROOT/'resources/data/dumps/rszmhwilds.json'))
        with self.assertRaises(TypeRegistryValidationError):
            load_rsz(self.path, retail)

    def test_cli_can_select_duplicate_ids_by_container(self):
        from tools.cli.main import main
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(['rsz', 'effects', str(self.path), '--registry', str(REGISTRY), '--root', '74', '--fixed-id', '6', '--json'])
        self.assertEqual(code, 0, stderr.getvalue()+stdout.getvalue())
        result = json.loads(stdout.getvalue())
        self.assertEqual(result['element_count'], 1)
        self.assertEqual(result['files'][0]['elements'][0]['instance'], 7)
        raw = effect_catalog(self.rsz, root=74, element_id=0)
        self.assertEqual(len(raw['elements']), 25)
        self.assertEqual(raw['elements'][0]['fixed_id'], 6)

    def test_obt_preset_keeps_the_retail_project_default(self):
        from ui.project_manager.rsz_jsons import builtin_rsz_json_presets, find_default_rsz_json_path
        preset = next(row for row in builtin_rsz_json_presets() if row[0] == 'MHWilds OBT')
        self.assertEqual(preset[1], 'MHWilds')
        self.assertEqual(preset[2], REGISTRY)
        self.assertEqual(find_default_rsz_json_path('MHWilds', ROOT).name, 'rszmhwilds.json')

    def test_native_handler_and_read_only_effects_tab(self):
        from PySide6.QtWidgets import QApplication
        from file_handlers.rsz.rsz_handler import RszHandler
        from file_handlers.rsz.effect_browser import EffectBrowser
        app = QApplication.instance() or QApplication([])
        handler = RszHandler()
        handler.app = SimpleNamespace(settings={'rcol_json_path': str(REGISTRY)},
                                      _rsz_type_registry_override=self.registry, add_tab=Mock())
        handler.game_version = 'MHWilds'
        handler.filepath = str(self.path)
        with redirect_stdout(io.StringIO()):
            handler.read(self.path.read_bytes(), validate_type_registry=True)
        with patch('file_handlers.motion.preview.integration.create_pfb_motion_preview', return_value=None):
            viewer = handler.create_viewer()
        browser = next(w for w in viewer._preview_widgets if isinstance(w, EffectBrowser))
        self.assertEqual(browser.elements.topLevelItemCount(), 175)
        browser.filter.setText('11_hit_kan_000.efx')
        self.assertTrue(any(not browser.elements.topLevelItem(i).isHidden() for i in range(175)))
        self.assertGreater(browser.details.topLevelItemCount(), 0)
        with (patch('file_handlers.rsz.effect_browser.resolve_handler_resource_data',
                    return_value=('hit.efx.6227468', b'efx-bytes')) as resolver,
              patch('file_handlers.rsz.effect_browser.resource_context_for_handler', return_value=sentinel.context)):
            browser.open_resource('@Art/VFX/EffectEditor/Common/hit/11_hit_kan_000.efx')
            resolver.assert_called_once_with(handler, '@Art/VFX/EffectEditor/Common/hit/11_hit_kan_000.efx', browser)
            handler.app.add_tab.assert_called_once_with('hit.efx.6227468', b'efx-bytes',
                                                       resource_context=sentinel.context)
        handler.rsz_file.parsed_elements[7]['ID'].value = 777
        browser.refresh()
        self.assertEqual(browser.elements.topLevelItem(0).text(1), '777')
        viewer.cleanup()
        viewer.deleteLater()
