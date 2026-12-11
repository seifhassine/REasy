

from __future__ import annotations

from pathlib import Path

from .errors import GuiFormatError
from .model import GuiDocument
from .profiles import GUI_PROFILES, GuiFormatProfile, bind_gui_profile
from utils.format_version import LayoutCandidate, VersionMatch, resolve_layout
import struct


def parse_gui(
    data: bytes,
    source: str = "<bytes>",
    *,
    profile: GuiFormatProfile | None = None,
) -> GuiDocument:
    payload = bytes(data)
    if len(payload) < 8:
        raise GuiFormatError(f'{source}: truncated GUIR header')
    declared = struct.unpack_from('<I', payload)[0]
    if profile is not None:
        bound = bind_gui_profile(profile, declared)
        document = bound.adapter.parse(payload, source, bound)
        document.version_match = VersionMatch(declared, profile.structural_version,
                                              'known' if declared == profile.version else 'explicit', (profile.name,))
        return document
    candidates = [LayoutCandidate(version, bind_gui_profile(entry, declared), (entry.name,))
                  for version, entry in GUI_PROFILES.items()]
    try:
        resolved = resolve_layout('GUIR', declared, {entry.key: entry for entry in candidates}, candidates,
                                  lambda entry: entry.adapter.parse(payload, source, entry))
    except ValueError as exc:
        raise GuiFormatError(f'{source}: {exc}') from exc
    document = resolved.value
    document.version_match = resolved.match
    return document


def parse_gui_file(
    path: str | Path,
    *,
    profile: GuiFormatProfile | None = None,
) -> GuiDocument:
    source = Path(path)
    return parse_gui(source.read_bytes(), str(source), profile=profile)
