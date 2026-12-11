"""RCOL tags mapped to layout families, rather than numeric thresholds."""
from utils.format_version import LayoutCandidate


_GAMES = {20: ('MHRise',), 27: ('MHWilds',)}
RCOL_LAYOUTS = tuple(LayoutCandidate(version, version, _GAMES.get(version, ())) for version in
                     (10, 11, 12, 18, 20, 25, 27, 28))
_BY_LAYOUT = {candidate.key: candidate for candidate in RCOL_LAYOUTS}
RCOL_VERSIONS = {10: _BY_LAYOUT[10], 11: _BY_LAYOUT[11], 18: _BY_LAYOUT[18],
                 19: _BY_LAYOUT[18], 27: _BY_LAYOUT[27], 28: _BY_LAYOUT[28]}
RCOL_VERSIONS.update({version: _BY_LAYOUT[12] for version in range(12, 18)})
RCOL_VERSIONS.update({version: _BY_LAYOUT[20] for version in range(20, 25)})
RCOL_VERSIONS.update({version: _BY_LAYOUT[25] for version in (25, 26)})
RCOL_VERSIONS[38] = _BY_LAYOUT[27]
