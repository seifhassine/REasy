"""See docs/internals/efx-editor.md, Workspace."""

from __future__ import annotations

import os
import struct

from PySide6.QtCore import QBuffer, QByteArray, QCoreApplication, QIODevice

lazy from PySide6.QtGui import QPixmap

lazy from file_handlers.efcsv import EfcsvFile, table_file
lazy from file_handlers.mdf.mdf_file import MdfFile
lazy from file_handlers.mesh import MeshFile
lazy from file_handlers.tex.qt_image_utils import decode_tex_bytes_to_qpixmap
lazy from file_handlers.tex.texture_quality import mip_for_largest_side
lazy from file_handlers.uvs.uvs_file import UvsFile
lazy from utils.resource_file_utils import resource_context_for_handler, resource_version_from_path

lazy from ..motion.device import Device
lazy from ..motion.draws import Packs

from ..codec import read_effect
from ..errors import EfxFormatError
from ..materials import Entry, material_sizes, read_material
from ..model import Effect
from ..outside import FILES, game_files, outside_names

_SIDE = 128
_UNREADABLE = (OSError, ValueError, struct.error)


class Library:
    def __init__(self, host):
        self.host = host
        self._materials: dict[str, dict[int, Entry] | str | None] = {}
        self._sizes: dict[str, dict[str, int] | None] = {}
        self._outside: dict[str, list[str] | None] = {}
        self._pixmaps: dict[str, QPixmap | None] = {}
        self._previews: dict[str, str] = {}
        self._uvs: dict[str, UvsFile | None] = {}
        self._resources: dict[str, MeshFile | MdfFile | None] = {}
        self._effects: dict[str, Effect | None] = {}
        self._tables: dict[str, tuple[int, int] | None] = {}
        self._found: dict[str, bool] = {}
        self._packs: dict[str, Packs] = {}

    def material(self, path: str) -> dict[int, Entry] | str | None:
        key = path.casefold()
        if key not in self._materials:
            found = self.host.resolve_resource(path) if path else None
            try:
                self._materials[key] = {entry.hashed: entry for entry in read_material(found[1], found[0])} \
                    if found else None
            except _UNREADABLE as error:
                self._materials[key] = str(error)
        return self._materials[key]

    def sizes(self, path: str) -> dict[str, int] | None:
        key = path.casefold()
        if key not in self._sizes:
            found = self.host.resolve_resource(path) if path else None
            try:
                self._sizes[key] = material_sizes(found[1], found[0]) if found else None
            except _UNREADABLE:
                self._sizes[key] = None
        return self._sizes[key]

    def outside(self, kind: str) -> list[str] | None:
        if kind not in self._outside:
            context = resource_context_for_handler(self.host)
            path = game_files().get(context.game if context is not None else "", {}).get(FILES[kind])
            found = self.host.resolve_resource(path) if path else None
            version = resource_version_from_path(found[0], path.rpartition(".")[2]) if found else None
            try:
                self._outside[kind] = outside_names(kind, found[1], version) if version is not None else None
            except (*_UNREADABLE, EfxFormatError):
                self._outside[kind] = None
        return self._outside[kind]

    def uvs(self, path: str) -> UvsFile | None:
        key = path.casefold()
        if key not in self._uvs:
            found, uvs = self.host.resolve_resource(path), UvsFile()
            version = resource_version_from_path(found[0], "uvs") if found else None
            try:
                self._uvs[key] = uvs if version is not None and uvs.read(found[1], version) else None
            except _UNREADABLE:
                self._uvs[key] = None
        return self._uvs[key]

    def resource(self, path: str) -> MeshFile | MdfFile | None:
        key = path.casefold()
        if key not in self._resources:
            found = self.host.resolve_resource(path.lstrip("@"))
            version = resource_version_from_path(found[0], "mesh") if found else None
            try:
                if version is not None:
                    held = MeshFile()
                    held.read(found[1], file_version=version)
                else:
                    held = MdfFile() if found else None
                    held = held if held is not None and held.read(found[1], found[0]) else None
                self._resources[key] = held
            except _UNREADABLE:
                self._resources[key] = None
        return self._resources[key]

    def effect(self, path: str) -> Effect | None:
        key = path.casefold()
        if key not in self._effects:
            found = self.host.resolve_resource(path)
            version = resource_version_from_path(found[0], "efx") if found else None
            try:
                self._effects[key] = read_effect(found[1], version) if version is not None else None
            except (*_UNREADABLE, EfxFormatError):
                self._effects[key] = None
        return self._effects[key]

    def table(self, path: str) -> EfcsvFile | None:
        key = path.casefold()
        if key not in self._tables:
            found = self.host.resolve_resource(path)
            self._tables[key] = table_file(found[1]) if found else None
        return self._tables[key]

    def device(self) -> Device | None:
        context = resource_context_for_handler(self.host)
        return None if context is None else Device(context.game, self.host.resolve_resource)

    def packs(self, rule: dict) -> Packs:
        if rule["list"] not in self._packs:
            self._packs[rule["list"]] = Packs(rule, self.load)
        return self._packs[rule["list"]]

    def load(self, path: str) -> bytes | None:
        found = self.host.resolve_resource(path)
        return None if found is None else found[1]

    def found(self, path: str) -> bool:
        key = path.casefold()
        if key not in self._found:
            self._found[key] = self.host.resolve_resource(path) is not None
        return self._found[key]

    def names(self, path: str) -> dict[int, Entry]:
        found = self.material(path)
        return found if isinstance(found, dict) else {}

    def thumbnail(self, path: str) -> QPixmap | None:
        key = path.casefold()
        if key not in self._pixmaps:
            found = self.host.resolve_resource(path) if key.endswith(".tex") else None
            try:
                self._pixmaps[key] = decode_tex_bytes_to_qpixmap(
                    found[1], mip_selector=lambda tex: mip_for_largest_side(tex.header, _SIDE)) if found else None
            except _UNREADABLE:
                self._pixmaps[key] = None
        return self._pixmaps[key]

    def preview(self, path: str) -> str:
        key = path.casefold()
        if key not in self._previews:
            pixmap, data = self.thumbnail(path), QByteArray()
            if pixmap is not None:
                buffer = QBuffer(data)
                buffer.open(QIODevice.OpenModeFlag.WriteOnly)
                pixmap.save(buffer, "PNG")
            self._previews[key] = f'<img src="data:image/png;base64,{bytes(data.toBase64()).decode()}">' if data \
                else ""
        return self._previews[key]

    def forget(self) -> None:
        self._materials.clear()
        self._sizes.clear()
        self._outside.clear()
        self._pixmaps.clear()
        self._previews.clear()
        self._uvs.clear()
        self._effects.clear()
        self._tables.clear()
        self._found.clear()
        self._packs.clear()

    def can_open(self, path: str) -> bool:
        return "." in path.rpartition("/")[2]

    def open(self, path: str) -> None:
        found = self.host.resolve_resource(path)
        if found is None:
            raise EfxFormatError(QCoreApplication.translate("EfxLibrary", "{0} was not found beside this file or in "
                                                                          "the game's files").format(path))
        app, context = self.host.app, resource_context_for_handler(self.host)
        if os.path.isabs(found[0]):
            app.add_tab(*found)
        else:
            app.attach_pak_source_tab(app.add_tab(
                *found, pak_source_path=found[0], pak_project_dir=context.project_dir, resource_context=context),
                found[0], context.project_dir)
