"""Independent Sunbreak stream bounds and runtime checks for EFX candidates."""
from collections import Counter
import struct

from .efx_file import EfxFile, EfxParseError
from .graph import pointer, references, scopes


VERSION = 2818730

# Counts include the UID but exclude the type ID. Keep these independent of the
# schema. In particular, 168 consumes a solver, while 169 is always 48 bytes.
_FIXED = {
    1:44, 3:64, 5:24, 7:128, 10:44, 11:12, 12:224, 16:16, 18:8, 19:68,
    21:80, 29:136, 30:160, 31:228, 32:132, 33:64, 34:140, 59:96, 66:88,
    70:68, 73:56, 75:12, 76:108, 78:12, 79:56, 81:12, 82:68, 86:40, 89:32,
    91:56, 94:16, 95:36, 97:85, 99:20, 100:28, 101:28, 102:44, 103:36,
    105:72, 113:152, 115:24, 120:16, 124:32, 126:28, 127:20, 129:20,
    133:32, 134:252, 136:48, 142:40, 146:20, 152:16, 154:16, 160:84,
    169:48, 182:4, 187:12, 188:84, 189:36, 192:64, 196:4, 198:12, 199:80,
    208:96, 213:8, 221:80, 223:88, 225:64, 227:104,
}
_SOLVER = {
    4:40, 14:48, 22:60, 53:48, 54:72, 61:84, 71:76, 77:104, 83:44, 85:68,
    87:24, 90:36, 98:48, 104:44, 109:72, 111:128, 116:32, 128:28, 135:184,
    162:92, 168:60, 179:52, 201:84, 222:64,
}
_TAIL = {2:(16,1), 15:(69,1), 84:(52,1), 88:(32,2), 108:(257,1), 110:(312,1),
         118:(8,1), 123:(4,1), 141:(4,1), 177:(36,1)}
_CLIPS = {13, 17, 27, 60, 106, 143, 147, 153, 155, 161, 178, 200}


def payload_size(tag, data):
    def word(at):
        if at + 4 > len(data):
            raise ValueError(f'truncated length at +{at}')
        return struct.unpack_from('<I', data, at)[0]

    if tag in _FIXED:
        return _FIXED[tag]
    if tag in _SOLVER:
        header = _SOLVER[tag]
        return header + word(header - 4)
    if tag in _TAIL:
        offset, unit = _TAIL[tag]
        return offset + 4 + unit * word(offset)
    if tag in _CLIPS:
        sizes = [word(20 + i * 4) * unit for i, unit in enumerate((8, 12, 16))]
        if sizes != [word(32 + i * 4) for i in range(3)]:
            raise ValueError('clip element counts disagree with byte lengths')
        extra = 4 + word(20) * 16 + word(44) * 4 if tag == 27 else 0
        return 44 + sum(sizes) + extra
    if tag in (26, 229):
        offset = 136 if tag == 26 else 132
        count = word(offset - 4)
        for _ in range(3):
            size = word(offset)
            if size % 2:
                raise ValueError('odd UTF-16 mesh path length')
            offset += 4 + size
        size = word(offset)
        if size % 32:
            raise ValueError('misaligned mesh properties')
        offset += 4 + size
        size = word(offset)
        if size % 2 or size > len(data) - offset - 4:
            raise ValueError('invalid mesh texture block')
        end = offset + 4 + size
        paths = bytes(data[offset + 4:end]).decode('utf-16le')
        if paths.count(chr(0)) != count or (paths and not paths.endswith(chr(0))):
            raise ValueError('mesh texture count mismatch')
        return end
    if tag == 28:
        return 116 + word(112) + word(8) + 4 * word(12)
    if tag == 121:
        length, count = word(8), word(12)
        if not length or 16 + length > len(data):
            raise ValueError('invalid behavior class length')
        offset = 16 + length
        for _ in range(count):
            size = word(offset)
            if size < 17 or offset + 4 + size > len(data):
                raise ValueError('invalid behavior property length')
            offset += 4 + size
        return offset
    if tag in (92, 156):
        start, count = (476, 3) if tag == 92 else (84, 5)
        return start + 4 * count + 2 * sum(word(start + i * 4) for i in range(count))
    if tag == 195:
        return 76 + 28 * word(12)
    if tag == 234:
        offset = 352
        for _ in range(3):
            while offset + 2 <= len(data) and data[offset:offset + 2] != bytes(2):
                offset += 2
            offset += 2
        return offset
    raise ValueError(f'no verified Sunbreak boundary rule for type {tag}')


def check_spawn_groups(root):
    # Spawn stores capacity / interval (or 1 for interval zero). RibbonFollow
    # consumes that quotient as a divisor, including in particle actions.
    for prefix, doc, _ in scopes(root):
        for entry in (*doc.entries, *doc.actions):
            if not any(a.name == 'TypeRibbonFollow' for a in entry.attributes):
                continue
            for attr in entry.attributes:
                if attr.name != 'Spawn':
                    continue
                capacity, interval = attr.body['MaxParticles'], attr.body['ParticleInterval']
                if interval and capacity // interval == 0:
                    raise EfxParseError(f'{pointer(prefix + (entry.name,))}: zero RibbonFollow spawn group '
                                        f'({capacity} // {interval})')


def audit_sunbreak(raw):
    """Read the actual candidate bytes, including all embedded EFX scopes."""
    root = EfxFile.from_bytes(raw, version=VERSION)
    if root.build_validated() != raw:
        raise ValueError('Sunbreak EFX changed on round trip')
    for ref in references(root):
        if not ref['valid']:
            raise ValueError(f"Invalid {ref['kind']} reference {ref['source']} -> {ref['target']}")
    counts = Counter()
    for prefix, doc, _ in scopes(root):
        data = memoryview(doc.write() if prefix else raw)
        for entry in (*doc.entries, *doc.actions):
            for attr in entry.attributes:
                start, end = attr.source_span
                payload = data[start + 4:end]
                try:
                    size = payload_size(attr.type_id, payload)
                    if size != len(payload):
                        raise ValueError(f'expected {size} bytes, found {len(payload)}')
                    if attr.type_id == 169 and attr.body['Flags'] & 7 > 2:
                        raise ValueError('unsupported depth mode')
                    flag = {'TypeRibbonLength': 'LengthFlags', 'TypeRibbonFollow': 'FollowFlags'}.get(attr.name)
                    if flag and attr.body[flag] == 0xbf800000:
                        raise ValueError('misaligned ribbon geometry (-1.0 in flags)')
                except ValueError as error:
                    path = pointer(prefix + (entry.name, attr.name))
                    raise ValueError(f'{path} (type {attr.type_id}, offset {start:#x}): {error}') from error
                counts[attr.type_id] += 1
    return {'version': VERSION, 'attributes': sum(counts.values()), 'types': dict(sorted(counts.items()))}
