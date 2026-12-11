"""Versioned Wilds skeletons and CLIP graphs; auxiliary sections remain opaque.

The original bytes and the locations of deferred sections remain in the model.
Writing is deliberately unavailable until those sections have relocation support.
"""
from dataclasses import dataclass, field, replace
import struct

from ..mhr.codec import MhrParser, MHR_PROFILE
from ..mhr.storage import MhrMotList
from ..mhr.storage import Group, MhrSequenceTrack
from ..mot_clip.parser_wilds import CompactWildsClipParser
from ..sequence.model import SequenceData, SequenceCategory
from .tracks import decode_track
from ..errors import MotionParseError, MotionWriteError


WILDS_PROFILE = replace(MHR_PROFILE, name='Monster Hunter Wilds',
                       motlist=replace(MHR_PROFILE.motlist, version=992),
                       mot=replace(MHR_PROFILE.mot, version=932),
                       mot_clip=replace(MHR_PROFILE.mot_clip, version=85))
WILDS_ASCENDANCE_PROFILE = replace(WILDS_PROFILE, name='Monster Hunter Wilds: Ascendance',
    motlist=replace(WILDS_PROFILE.motlist, version=1296),
    mot=replace(WILDS_PROFILE.mot, version=1134),
    mot_clip=replace(WILDS_PROFILE.mot_clip, version=95),
    mot_tree=replace(WILDS_PROFILE.mot_tree, version=23))


@dataclass(frozen=True)
class DeferredSection:
    kind: str
    offset: int
    count: int


@dataclass(slots=True)
class WildsMotList(MhrMotList):
    deferred_sections: list[DeferredSection] = field(default_factory=list)


class WildsParser(MhrParser):
    container_version = 992
    motion_version = 932
    decode_track = staticmethod(decode_track)
    clip_parser_type = CompactWildsClipParser

    def __init__(self, data, label, profile=WILDS_PROFILE):
        super().__init__(data, label, profile)
        self.container_version = profile.motlist.version
        self.motion_version = profile.mot.version
        self.clip_version = profile.mot_clip.version
        self.model = WildsMotList('', source=bytes(data))

    def motion(self, c, base, end, group):
        if c.u32(base) == 1:
            path = c.utf16_z(base+4, 'external MOT path')[0]
            raise MotionParseError(f'{c.label}: external MOT reference requires resolution: {path}')
        if c.bytes(base+4, 4) == b'mtre':
            raise MotionParseError(f'{c.label}: Motion Tree {c.u32(base)} is not supported for Wilds')
        return super().motion(c, base, end, group)

    def check_auxiliary(self, c, base, pointers):
        for i in (2, 3, 5, 6, 7):
            if pointers[i]:
                c.require(base+pointers[i], 0, f'MOT {self.motion_version} auxiliary section')
                self.model.deferred_sections.append(DeferredSection(f'Auxiliary {i}', base+pointers[i], 1))

    def read_sequences(self, c, base, table, count, motion, group):
        if count:
            c.require(base+table, count*8, f'MOT {self.motion_version} sequence pointers')
            sequences = Group(f'CLIP {self.clip_version} sequences')
            group.children.append(sequences)
            for i in range(count):
                wrapper = base+c.u64(base+table+i*8)
                motion.sequences.append(self.sequence(c, wrapper, base, sequences))

    def read_overrides(self, c, table, count, slot, group):
        if count:
            for i in range(count):
                wrapper = c.u64(table+i*8)
                slot.overrides.append(self.sequence(c, wrapper, wrapper, group))

    def sequence(self, c, wrapper, base, group):
        identity = (wrapper, base)
        if identity in self.sequence_cache:
            return self.sequence_cache[identity]
        c.require(wrapper, 64, 'Wilds sequence wrapper')
        clip_offset = base+c.u64(wrapper+8)
        tracks = base+c.u64(wrapper+16)
        count = c.u32(wrapper+28)
        parsed = self.clip_parser.parse_result(c, clip_offset, tracks, pointer_base=base)
        if count != len(parsed.nodes)-1:
            raise MotionParseError(f'{c.label}: Wilds sequence metadata count differs from its tracks')
        c.require(tracks, count*28, 'Wilds sequence track metadata')
        sequence = SequenceData(SequenceCategory(c.u32(wrapper+36)), parsed.clip,
            [MhrSequenceTrack(*(c.u32(tracks+i*28+j*4) for j in range(7))) for i in range(count)])
        self.sequence_cache[identity] = sequence
        self.clip_cache[(clip_offset, base)] = parsed
        return sequence


class WildsMotionFormatCodec:
    def __init__(self, profile=WILDS_PROFILE):
        self.profile = profile

    def matches(self, data):
        return (len(data) >= 52 and struct.unpack_from('<I', data)[0] == self.profile.motlist.version
                and bytes(data[4:8]) == b'mlst')

    def parse(self, data, *, label='MOTLIST'):
        return WildsParser(data, label, self.profile).parse()

    def write(self, model):
        raise MotionWriteError(f'MOTLIST {self.profile.motlist.version} is read-only: '
                               f'CLIP {self.profile.mot_clip.version} writing and auxiliary relocation are not implemented')


WILDS_MOTION_FORMAT_CODEC = WildsMotionFormatCodec()
WILDS_ASCENDANCE_MOTION_FORMAT_CODEC = WildsMotionFormatCodec(WILDS_ASCENDANCE_PROFILE)
WILDS_MOTION_FORMAT_CODECS = (WILDS_MOTION_FORMAT_CODEC, WILDS_ASCENDANCE_MOTION_FORMAT_CODEC)
