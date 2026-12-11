"""Game context inferred from the selected registry's conventional filename."""
from pathlib import Path


REGISTRY_GAME_ALIASES = (
    ('re2rt', 'RE2RT'), ('re3rt', 'RE3RT'), ('re7rt', 'RE7RT'),
    ('reresistance', 'REResistance'), ('mhws', 'MHWilds'), ('mhwilds', 'MHWilds'),
    ('mhrise', 'MHRise'), ('mhst3', 'MHST3'), ('pragmata', 'Pragmata'),
    ('kunitsugami', 'KunitsuGami'), ('dmc5', 'DMC5'), ('sf6', 'SF6'),
    ('dd2', 'DD2'), ('o2', 'O2'), ('oniwots', 'OnimushaWOTS'),
    ('re8', 'RE8'), ('re7', 'RE7'), ('re4', 'RE4'), ('re3', 'RE3'),
    ('re2', 'RE2'), ('re9', 'RE9'),
)


def infer_registry_game(path):
    key = Path(path).stem.lower().replace('_', '')
    return next((game for token, game in REGISTRY_GAME_ALIASES if token in key), None)
