"""Read-only compact CLIP 85/95 graphs and their typed key tables."""
import json
import struct
from functools import lru_cache

from utils.app_paths import resource_path
from ..binary import align_up
from ..errors import MotionParseError
from .model import (ClipNode, ClipProperty, ClipPropertyType, ClipKey, ClipInterpolation,
                    CompactMotClip, ClipExtraRange, ClipInterval, CONTAINER_PROPERTY_TYPES,
                    HermiteCurve, Bezier3DCurve)
from .parser import (CLIP_MAGIC, CompactClipNodeRecord, CompactClipPropertyRecord,
                     CompactClipKeyRecord, CompactClipV27ParseResult)
from .parser_v43 import CompactClipV43Parser


@lru_cache(maxsize=1)
def _names():
    return json.loads(resource_path('resources/data/motion/wilds_clip_names.json').read_text(encoding='utf-8'))['names']


def hash_name(value):
    names = _names().get(f'{value:08X}', [])
    return names[0] if len(names) == 1 else f'Unresolved_0x{value:08X}'


class CompactWildsClipParser(CompactClipV43Parser):
    def __init__(self, profile):
        if profile.mot_clip.structural_version not in (85, 95):
            raise ValueError('Wilds compact CLIP must be version 85 or 95')
        self.profile = profile

    def parse_result(self, c, clip_offset, following_data_offset=None, *, pointer_base=0, **_):
        h, version = clip_offset, self.profile.mot_clip.structural_version
        c.require(h, 160 if version == 95 else 152, f'compact CLIP {version} header')
        if c.u32(h) != CLIP_MAGIC or c.u32(h+4) != self.profile.mot_clip.version:
            raise MotionParseError(f'{c.label}: expected compact CLIP {self.profile.mot_clip.version}')
        counts = [c.u32(h+12+i*4) for i in range(6)]
        short_count = c.u32(h+36)
        if version == 85 and short_count:
            raise MotionParseError(f'{c.label}: unsupported compact CLIP auxiliary key table')
        names = ('nodes', 'properties', 'keys', 'bool_keys', 'action_keys', 'no_hermite_keys',
                 'speed_points', 'hermite_curves', 'bezier3d_curves', 'clip_infos',
                 'ascii_strings', 'unicode_strings', 'owords', 'extra_ranges')
        if version == 95:
            names = names[:6] + ('short_keys',) + names[6:]
        raw = [c.u64(h+40+i*8) for i in range(len(names))]
        offsets = {name: pointer_base+value for name, value in zip(names, raw)}
        for offset in offsets.values():
            c.require(offset, 0, 'compact CLIP section')
        a, u = offsets['ascii_strings'], offsets['unicode_strings']
        nodes = []
        c.require(offsets['nodes'], counts[0]*40, 'compact CLIP nodes')
        for i in range(counts[0]):
            r = offsets['nodes']+i*40
            key = c.u32(r+12)
            name = hash_name(key) if version == 95 else c.utf16_z(u+c.u64(r+16)*2)[0]
            node = ClipNode(name, name_hash=key)
            nodes.append(CompactClipNodeRecord(r, i, node, c.u64(r+24), c.u16(r),
                                                c.u64(r+32), c.u16(r+2), 0, c.u64(r+16)))
        props, kinds, extras = [], [], []
        c.require(offsets['properties'], counts[1]*56, 'compact CLIP properties')
        for i in range(counts[1]):
            r = offsets['properties']+i*56
            key, state, flags = c.u32(r+12), c.u8(r+46), c.u8(r+47)
            normalized = flags >> 1 if version == 95 else flags
            name = hash_name(key) if version == 95 else c.ascii_z(a+c.u64(r+16))[0]
            try:
                kind = ClipPropertyType(c.u8(r+45))
            except ValueError as exc:
                raise MotionParseError(f'{c.label}: unknown CLIP property type {c.u8(r+45)}') from exc
            prop = ClipProperty(name, kind, c.f32(r), c.f32(r+4), c.i16(r+42),
                bool(state&1), bool(state&2), False, bool(state&4), bool(state&8), bool(state&16), bool(state&32),
                name_hash=key)
            props.append(CompactClipPropertyRecord(r, i, prop, c.u64(r+32), c.u16(r+40),
                False, 0, c.u64(r+48), c.u8(r+44), c.u64(r+16), 0, flags))
            kinds.append((normalized >> 4) & (7 if version == 95 else 3))
            extras.append(int(bool(normalized & 8)))
        tables = [self._read_keys(c, offsets['keys'], counts[2])]
        for record in tables[0]:
            record.key.frame_span = c.u32(record.offset+12)
        for name, count, width in (('bool_keys', counts[3], 8), ('action_keys', counts[4], 8),
                                   ('no_hermite_keys', counts[5], 16)):
            start = offsets[name]
            c.require(start, count*width, name)
            records = []
            for i in range(count):
                r = start+i*width
                packed = c.u32(r+4)
                if name == 'bool_keys':
                    payload, mode, shift = packed&1, (packed >> 1)&255, 9
                else:
                    payload = 1 if name == 'action_keys' else c.u64(r+8)
                    mode, shift = packed&255, 8
                try:
                    interpolation = ClipInterpolation(mode)
                except ValueError as exc:
                    raise MotionParseError(f'{c.label}: unknown CLIP interpolation {mode}') from exc
                key = ClipKey(c.f32(r), interpolation=interpolation, offset_frame=bool(packed & (1 << shift)),
                              frame_span=0 if name == 'action_keys' else (packed >> (shift+1)) & 65535)
                records.append(CompactClipKeyRecord(r, i, key, payload, 0, packed))
            tables.append(records)
        if version == 95:
            start = offsets['short_keys']
            c.require(start, short_count*8, 'compact 32-bit CLIP keys')
            records = []
            for i in range(short_count):
                r = start+i*8
                packed = c.u16(r+2)
                try:
                    interpolation = ClipInterpolation(packed&255)
                except ValueError as exc:
                    raise MotionParseError(f'{c.label}: unknown compact CLIP interpolation {packed&255}') from exc
                key = ClipKey(float(c.u16(r)), interpolation=interpolation, offset_frame=bool(packed&256),
                              frame_span=packed >> 9)
                records.append(CompactClipKeyRecord(r, i, key, c.u32(r+4), 0, packed))
            tables.append(records)
        speed_count = sum(r.speed_count for r in props)
        speeds = self._read_speed_points(c, offsets['speed_points'], speed_count)
        hs, bs, ce = offsets['hermite_curves'], offsets['bezier3d_curves'], offsets['clip_infos']
        if bs < hs or (bs-hs)%16 or ce < bs or (ce-bs)%32:
            raise MotionParseError(f'{c.label}: invalid compact CLIP curve table bounds')
        hermite = [HermiteCurve(tuple(c.f32(i+j*4) for j in range(4))) for i in range(hs, bs, 16)]
        bezier = [Bezier3DCurve(tuple(c.f32(i+j*4) for j in range(8))) for i in range(bs, ce, 32)]
        # Reuse ownership validation after translating four key indexes to one graph index.
        flattened = [r for table in tables for r in table]
        starts = [sum(len(t) for t in tables[:i]) for i in range(len(tables))]
        originals = []
        for record, kind, extra in zip(props, kinds, extras):
            if record.prop.property_type in CONTAINER_PROPERTY_TYPES:
                if extra:
                    raise MotionParseError(f'{c.label}: container property owns extra keys')
                continue
            start, count = record.member_index, record.member_count
            if kind >= len(tables):
                raise MotionParseError(f'{c.label}: unsupported CLIP key table {kind}')
            if start+count+extra > len(tables[kind]):
                raise MotionParseError(f'{c.label}: compact CLIP key range exceeds typed table')
            originals.append((record, start, count, extra, kind))
            record.member_index = starts[kind]+start
            record.member_count += extra
        self._attach_graph(c, nodes, props, flattened, [], speeds)
        self._attach_curves(c, flattened, [], speeds, hermite, bezier)
        for record, start, count, extra, kind in originals:
            record.member_index, record.member_count = start, count
            if extra:
                record.prop.extra_keys = record.prop.keys[count:]
                record.prop.keys = record.prop.keys[:count]
            for key_record in tables[kind][start:start+count+extra]:
                if kind == 4 and record.prop.property_type == ClipPropertyType.F32:
                    key_record.key.value = struct.unpack('<f', struct.pack('<I', key_record.payload))[0]
                else:
                    key_record.key.value = self._decode_value(c, record.prop.property_type, key_record.payload, a, u, offsets['owords'])
        ranges, end = self._extra_ranges(c, offsets['extra_ranges'], nodes, pointer_base)
        if following_data_offset is not None and following_data_offset != align_up(end, 16):
            raise MotionParseError(f'{c.label}: compact CLIP boundary differs from track metadata')
        if not nodes:
            raise MotionParseError(f'{c.label}: compact CLIP has no root')
        result = CompactClipV27ParseResult(CompactMotClip(c.f32(h+8), nodes[0].node, ranges), h,
            pointer_base, bytes(16), dict(zip(names, raw)), offsets, nodes, props, flattened,
            speeds, [], hermite, bezier, align_up(end, 16))
        return result

    def _extra_ranges(self, c, offset, nodes, base):
        c.require(offset, 24, 'Wilds extra-property header')
        counts = (c.u32(offset), c.u32(offset+4))
        tables = (base+c.u64(offset+8), base+c.u64(offset+16))
        end, ranges = offset+24, []
        for list_index, (table, count) in enumerate(zip(tables, counts)):
            c.require(table, count*16, 'Wilds extra-property records')
            end = max(end, table+count*16)
            for i in range(count):
                r = table+i*16
                name_hash, track, count = c.u32(r), c.i16(r+4), c.i16(r+6)
                if count < 0 or not 0 <= track+1 < len(nodes):
                    raise MotionParseError(f'{c.label}: invalid Wilds extra-property owner')
                node = nodes[track+1].node
                if list_index == 0:
                    if node.name_hash != name_hash:
                        raise MotionParseError(f'{c.label}: extra track hash differs from its owner')
                    owner = node
                else:
                    candidates, pending = [], list(node.properties)
                    while pending:
                        prop = pending.pop()
                        if prop.name_hash == name_hash:
                            candidates.append(prop)
                        pending.extend(prop.children)
                    owner = candidates[0] if len(candidates) == 1 else None
                values = base+c.u64(r+8)
                c.require(values, count*8, 'Wilds extra-property values')
                intervals = [ClipInterval(None if c.u32(values+j*8) == 0xFFFFFFFF else c.f32(values+j*8),
                                          c.u32(values+j*8+4)) for j in range(count)]
                ranges.append(ClipExtraRange(owner, intervals, list_index, name_hash, track))
                end = max(end, values+count*8)
        return ranges, end
