"""Export the motion-track name dictionary used by stripped Wilds CLIP 95."""
import argparse
import hashlib
import json
from pathlib import Path
import mmh3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('registry', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    raw = args.registry.read_bytes()
    registry = json.loads(raw)
    names = {'Root'}
    for definition in registry.values():
        name = definition.get('name', '')
        if (name.startswith(('app.motion_track.', 'app.snd_mot_track.', 'via.effect.script.'))
                or name.startswith('app.EPV') and 'Track' in name) and not name.endswith('[]'):
            names.add(name)
            names.update(f['name'] for f in definition.get('fields', []))
    hashes = {}
    for name in sorted(names):
        value = mmh3.hash(name.encode('utf-16le'), 0xFFFFFFFF, signed=False)
        hashes.setdefault(f'{value:08X}', []).append(name)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'source': args.registry.name,
        'sha256': hashlib.sha256(raw).hexdigest(), 'names': hashes}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
