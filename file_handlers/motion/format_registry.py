from __future__ import annotations

from .dmc5_codec import DMC5_MOTION_FORMAT_CODEC
from .mhr.codec import MHR_MOTION_FORMAT_CODEC
from .wilds.codec import WILDS_MOTION_FORMAT_CODECS
from .lmt.codec import LMT_MOTION_FORMAT_CODEC
from .lmt.mhw_codec import MHW_LMT_MOTION_FORMAT_CODEC
from .errors import MotionParseError
from .format_codec import MotionFormatCodec
from .version_resolution import bind_motion_codec
from utils.format_version import LayoutCandidate, VersionResolutionError, resolve_layout
import struct
from copy import copy
from dataclasses import replace


MOTION_FORMAT_CODECS: tuple[MotionFormatCodec, ...] = (
    DMC5_MOTION_FORMAT_CODEC,
    MHR_MOTION_FORMAT_CODEC,
    *WILDS_MOTION_FORMAT_CODECS,
    LMT_MOTION_FORMAT_CODEC,
    MHW_LMT_MOTION_FORMAT_CODEC,
)


def find_motion_format(
    data: bytes | bytearray | memoryview,
    *, game: str | None = None, label: str = 'MOTLIST',
) -> MotionFormatCodec | None:
    codec = next((codec for codec in MOTION_FORMAT_CODECS if codec.matches(data)), None)
    if codec is None and len(data) >= 8 and bytes(data[:4]) == b'LMT\0':
        declared = struct.unpack_from('<H', data, 4)[0]
        candidates = [LayoutCandidate(entry.profile.motlist.version, entry, (game_name,))
                      for entry, game_name in ((LMT_MOTION_FORMAT_CODEC, 'MHXX'),
                                                (MHW_LMT_MOTION_FORMAT_CODEC, 'MHWorld'))]
        def read_lmt(entry):
            bound = copy(entry)
            bound.base_codec = entry
            bound.profile = replace(entry.profile, motlist=replace(entry.profile.motlist,
                version=declared, layout_version=entry.profile.motlist.version))
            bound.parse(data, label=label)
            return bound
        try:
            resolved = resolve_layout('LMT', declared, {}, candidates, read_lmt, game=game)
        except VersionResolutionError as exc:
            raise MotionParseError(str(exc)) from exc
        resolved.value.version_match = resolved.match
        return resolved.value
    if len(data) < 8 or bytes(data[4:8]) != b'mlst':
        return codec
    candidates = [entry for entry in MOTION_FORMAT_CODECS if entry in
                  (DMC5_MOTION_FORMAT_CODEC, MHR_MOTION_FORMAT_CODEC, *WILDS_MOTION_FORMAT_CODECS)]
    if codec is not None:
        return bind_motion_codec(codec, data, candidates)
    declared = struct.unpack_from('<I', data)[0]
    games = {85: ('DMC5',), 528: ('MHRise',), 992: ('MHWilds',), 1296: ('MHWilds',)}
    layouts = [LayoutCandidate(entry.profile.motlist.version, entry,
                               games.get(entry.profile.motlist.version, ())) for entry in candidates]
    def read(entry):
        bound = bind_motion_codec(entry, data, candidates)
        bound.parse(data, label=label)
        return bound
    try:
        resolved = resolve_layout('MOTLIST', declared, {}, layouts, read, game=game)
    except VersionResolutionError as exc:
        raise MotionParseError(str(exc)) from exc
    resolved.value.version_match = resolved.match
    return resolved.value


def require_motion_format(
    data: bytes | bytearray | memoryview,
    *, game: str | None = None, label: str = 'MOTLIST',
) -> MotionFormatCodec:
    codec = find_motion_format(data, game=game, label=label)
    if codec is None:
        raise MotionParseError("unsupported MOTLIST format")
    return codec
