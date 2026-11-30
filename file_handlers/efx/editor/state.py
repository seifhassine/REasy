"""See docs/internals/efx-editor.md, Workspace."""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

lazy from file_handlers.clip.editor.transport import Playback

from .. import materials
from ..document import EfxDocument
from ..errors import EfxFormatError
from ..model import Container, Effect, Item
from ..structure import Structure
from ..validation import ERROR, WARNING, Problem, problems


class EditorState(QObject):
    changed = Signal(bool)
    selection_changed = Signal()
    relaid = Signal()
    refused = Signal(str)
    played = Signal()
    staging = Signal()

    def __init__(self, document: EfxDocument, library, parent: QObject | None = None):
        super().__init__(parent)
        self.document, self.rules, self.library, self.timeline = document, document.rules, library, None
        self.selection: list = []
        self.staged, self.playback, self.camera, self.owner, self.cast = False, Playback(self), None, {}, None
        self.owner_mesh = None
        self.mirror, self.world, self.solid, self.view = False, 0.0, None, None
        self._sections: dict = {}
        self._cache: dict = {}
        self._stale = self._reshaped = False
        document.changed.connect(self._invalidate)
        document.undo_stack.indexChanged.connect(self._settled)

    def _cached(self, name, make):
        if name not in self._cache:
            self._cache[name] = make()
        return self._cache[name]

    @property
    def structure(self) -> Structure:
        return self._cached("structure", lambda: Structure(self.document.effect, self.rules, self._sections))

    @property
    def problems(self) -> list[Problem]:
        return self._cached("problems", lambda: [*problems(self.document.effect), *self._resized()])

    def _resized(self) -> list[Problem]:
        out = []
        for container in (container for effect in self.structure.effects for container in effect.emitters):
            for item in container.items:
                path = materials.material_path(item)
                sizes = self.library.sizes(path) if path else None
                if sizes is not None and materials.resized(self.rules.version, item, sizes):
                    text = self.tr("{0}: {1} keeps sizes that differ from its material {2}")
                    out.append(Problem(WARNING, text.format(container.name, item.type, path), item))
        return out

    @property
    def errors(self) -> int:
        return sum(problem.level == ERROR for problem in self.problems)

    @property
    def current(self):
        return self.selection[-1] if self.selection else None

    def effect_of(self, node) -> Effect:
        return self.document.effect if node is None else self.structure.effect_of(node)

    def container_of(self, node) -> Container | None:
        if isinstance(node, Container):
            return node
        return self.structure.container_of(node) if isinstance(node, Item) else None

    def attempt(self, edit, *arguments):
        try:
            return edit(*arguments)
        except EfxFormatError as error:
            self.refused.emit(str(error))

    def select(self, items: list) -> None:
        items = list({id(item): item for item in items}.values())
        if len(items) != len(self.selection) or any(new is not old for new, old in zip(items, self.selection)):
            self.selection = items
            self.selection_changed.emit()

    def _invalidate(self, change) -> None:
        self._reshaped |= change.structural or change.field == "name"
        self._stale, self.timeline = True, None
        self._cache.clear()

    def _settled(self, _index: int) -> None:
        if not self._stale:
            return
        structure = self.structure
        live = [item for item in self.selection if structure.alive(item)]
        pruned, reshaped = len(live) != len(self.selection), self._reshaped
        self.selection, self._stale, self._reshaped = live, False, False
        self.changed.emit(reshaped)
        if pruned:
            self.selection_changed.emit()
