"""Version profiles for RE Engine GUIR resources.

The outer tag selects a known profile or a structurally validated layout.
Embedded compact-CLIP versions remain part of that layout.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, replace

from file_handlers.motion.profiles import MotionFormatProfile

from .adapter import GuiFormatAdapter


@dataclass(frozen=True, slots=True)
class GuiFormatProfile:
    name: str
    version: int
    adapter: GuiFormatAdapter
    runtime_target: str
    motion: MotionFormatProfile
    default_uvs_version: int
    default_tex_version: int
    default_mesh_version: int
    default_mdf_version: int
    default_gcf_version: int
    mesh_pixels_per_unit: float
    config_resource_paths: tuple[str, ...]
    controller_index_path: str | None = None
    preview_scenario_catalog_path: str | None = None
    layout_version: int | None = None

    @property
    def structural_version(self):
        return self.version if self.layout_version is None else self.layout_version


GUI_PROFILES: dict[int, GuiFormatProfile] = {}


def register_gui_profile(profile: GuiFormatProfile) -> None:
    """Register one exact serialized version; duplicate claims are errors."""

    version = int(profile.version)
    if version in GUI_PROFILES:
        raise ValueError(f"GUIR version {version} is already registered")
    GUI_PROFILES[version] = profile


def gui_profile(version: int) -> GuiFormatProfile:
    try:
        return GUI_PROFILES[int(version)]
    except KeyError as exc:
        supported = ", ".join(map(str, sorted(GUI_PROFILES)))
        raise ValueError(
            f"unsupported GUIR version {version}; supported versions: {supported}"
        ) from exc


def gui_profile_from_data(
    data: bytes | bytearray | memoryview,
) -> GuiFormatProfile:

    if len(data) < 4:
        raise ValueError("file is too small for a GUIR version")
    version = struct.unpack_from("<I", data, 0)[0]
    if version in GUI_PROFILES:
        return GUI_PROFILES[version]
    from .codec import parse_gui
    return gui_profile_for_document(parse_gui(data))


def bind_gui_profile(profile, declared_version):
    if profile.version == declared_version:
        return profile
    return replace(profile, version=declared_version, layout_version=profile.structural_version)


def gui_profile_for_document(document):
    match = document.version_match
    selected = gui_profile(match.layout if match else document.version)
    selected = bind_gui_profile(selected, document.version)
    clip = document.clip_version_match
    if clip is not None and clip.declared_version != selected.motion.mot_clip.version:
        motion = replace(selected.motion, mot_clip=replace(selected.motion.mot_clip,
            version=clip.declared_version, layout_version=clip.layout))
        selected = replace(selected, motion=motion)
    return selected


from .dmc5.profile import DMC5_GUI_PROFILE

register_gui_profile(DMC5_GUI_PROFILE)
