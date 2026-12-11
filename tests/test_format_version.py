"""Version tags select layouts; only validated structures establish compatibility."""
import unittest

from utils.format_version import LayoutCandidate, VersionResolutionError, resolve_layout


class VersionResolutionTests(unittest.TestCase):
    def setUp(self):
        self.old = LayoutCandidate('old', 1, ('OldGame',))
        self.new = LayoutCandidate('new', 2, ('NewGame',))
        self.known = {10: self.old, 100: self.new, 38: self.old}

    def test_known_alias_is_direct_and_not_numeric_ordering(self):
        calls = []
        result = resolve_layout('fixture', 38, self.known, (self.old, self.new),
                                lambda profile: calls.append(profile) or profile)
        self.assertEqual(calls, [1])
        self.assertEqual((result.value, result.match.declared_version, result.match.layout), (1, 38, 'old'))
        self.assertEqual(result.match.games, ('OldGame',))

    def test_invalid_known_data_does_not_become_a_different_format(self):
        def read(profile):
            if profile == 1:
                raise ValueError('bad count')
            self.fail('known malformed data must not fall through')
        with self.assertRaisesRegex(ValueError, 'bad count'):
            resolve_layout('fixture', 10, self.known, (self.old, self.new), read)

    def test_unknown_uses_structural_validation_and_keeps_declared_tag(self):
        def read(profile):
            if profile == 1:
                raise ValueError('pointer outside data')
            return {'value': 7}
        result = resolve_layout('fixture', 9001, self.known, (self.old, self.new), read)
        self.assertEqual(result.value, {'value': 7})
        self.assertEqual((result.match.declared_version, result.match.layout, result.match.method), (9001, 'new', 'probe'))

    def test_multiple_valid_layouts_need_context_or_equal_semantics(self):
        with self.assertRaisesRegex(VersionResolutionError, 'ambiguous'):
            resolve_layout('fixture', None, {}, (self.old, self.new), lambda profile: profile)
        selected = resolve_layout('fixture', None, {}, (self.old, self.new),
                                  lambda profile: profile, game='NewGame')
        self.assertEqual(selected.value, 2)
        equivalent = resolve_layout('fixture', None, {}, (self.old, self.new),
                                    lambda profile: {'data': 7}, equivalent=lambda value: value['data'])
        self.assertEqual(equivalent.value, {'data': 7})
        self.assertEqual(equivalent.match.games, ('OldGame', 'NewGame'))

    def test_all_failed_probes_keep_their_errors(self):
        def read(profile):
            raise ValueError(f'bad table {profile}')
        with self.assertRaisesRegex(VersionResolutionError, 'old: bad table 1; new: bad table 2'):
            resolve_layout('fixture', 9001, {}, (self.old, self.new), read)

    def test_parser_bugs_are_not_hidden_as_unsupported_versions(self):
        def read(profile):
            raise AttributeError('reader bug')
        with self.assertRaisesRegex(AttributeError, 'reader bug'):
            resolve_layout('fixture', 9001, {}, (self.old, self.new), read)


if __name__ == '__main__':
    unittest.main()
