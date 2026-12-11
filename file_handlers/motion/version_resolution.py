"""Bind observed MOTLIST/MOT/CLIP tags to a candidate's existing layouts."""
from copy import copy
from dataclasses import replace
import struct

from .errors import MotionParseError


def bind_motion_codec(codec, data, codecs):
    profile = codec.profile
    observed = {'mot': set(), 'mot_tree': set(), 'mot_clip': set()}

    def number(offset, fmt='I'):
        size = struct.calcsize('<' + fmt)
        if offset < 0 or offset + size > len(data):
            raise MotionParseError(f'MOTLIST version probe: invalid offset {offset}')
        return struct.unpack_from('<' + fmt, data, offset)[0]

    declared = number(0)
    count, table = number(48), number(16, 'Q')
    if table + count * 8 > len(data):
        raise MotionParseError('MOTLIST version probe: invalid payload table')

    def clip_version(wrapper, base):
        clip = base + number(wrapper + 8, 'Q')
        if bytes(data[clip:clip + 4]) == b'CLIP':
            observed['mot_clip'].add(number(clip + 4))

    for index in range(count):
        base = number(table + index * 8, 'Q')
        if not base:
            continue
        magic = bytes(data[base + 4:base + 8])
        if magic == b'mtre':
            observed['mot_tree'].add(number(base))
        if magic != b'mot ':
            continue
        observed['mot'].add(number(base))
        count_offset = 108 if profile.mot.structural_version == 65 else 116
        sequence_count = number(base + count_offset, 'B')
        sequences = base + number(base + 48, 'Q')
        for sequence in range(sequence_count):
            wrapper = base + number(sequences + sequence * 8, 'Q')
            clip_version(wrapper, base)

    rows = number(24, 'Q')
    stride = profile.motlist.row_size
    if rows + count * stride > len(data):
        raise MotionParseError('MOTLIST version probe: invalid slot table')
    for index in range(count):
        row = rows + index * stride
        override_table = number(row, 'Q')
        override_count = number(row + (17 if stride == 24 else 23), 'B')
        if override_table + override_count * 8 > len(data):
            raise MotionParseError('MOTLIST version probe: invalid override table')
        for override in range(override_count):
            wrapper = number(override_table + override * 8, 'Q')
            clip_version(wrapper, wrapper if profile.mot_clip.structural_version in (85, 95) else 0)

    changes = {}
    if declared != profile.motlist.version:
        changes['motlist'] = replace(profile.motlist, version=declared,
                                     layout_version=profile.motlist.structural_version)
    for kind, versions in observed.items():
        if len(versions) > 1:
            raise MotionParseError(f'MOTLIST layout has mixed {kind} versions: {sorted(versions)}')
        if not versions:
            continue
        value = next(iter(versions))
        layout = getattr(profile, kind)
        if value == layout.version:
            continue
        known = {getattr(entry.profile, kind).version for entry in codecs}
        if value in known:
            raise MotionParseError(f'{kind} {value} belongs to a different motion layout')
        changes[kind] = replace(layout, version=value, layout_version=layout.structural_version)
    if not changes:
        return codec
    bound = copy(codec)
    bound.base_codec = codec
    bound.profile = replace(profile, **changes)
    return bound
