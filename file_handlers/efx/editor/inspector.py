"""See docs/internals/efx-editor.md, Workspace."""

from __future__ import annotations

from PySide6.QtWidgets import QLineEdit, QVBoxLayout, QWidget

lazy from ui.editor_widgets import search_field
from ui.field_form import Field, FieldPanel

from .pages import Pages


class Inspector(QWidget):
    def __init__(self, state, popup, pick_item, parent: QWidget | None = None):
        super().__init__(parent)
        self.state, self.pages = state, Pages(state, popup, pick_item)
        state.relaid.connect(self.reload)
        self.search = search_field(QLineEdit(self))
        self.search.setPlaceholderText(self.tr("Filter members"))
        self.panel = FieldPanel(self, wrap=True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.search)
        layout.addWidget(self.panel, 1)
        self.search.textChanged.connect(self.reload)
        state.changed.connect(self.reload)
        state.selection_changed.connect(self._selected)
        state.refused.connect(self._refused)
        state.played.connect(self._played)
        self.reload()

    def _selected(self) -> None:
        self.search.clear()
        self.reload()

    def reload(self, *_) -> None:
        node = self.state.current
        title, fields = self.pages.page(node)
        self.search.setVisible(len(fields) > 12 or bool(self.search.text()))
        self.panel.show_fields((id(node), self.search.text()), title, self._filtered(fields))

    def _filtered(self, fields: list[Field]) -> list[Field]:
        words = self.search.text().casefold().split()
        if not words:
            return fields
        out, section = [], None
        for field in fields:
            if field.kind == "section":
                section = field
            elif all(word in f"{field.label} {field.tooltip}".casefold() for word in words):
                if section is not None:
                    out.append(section)
                    section = None
                out.append(field)
        return out

    def _refused(self, _text: str) -> None:
        if (form := self.panel.scroll.widget()) is not None:
            form.refresh()

    def _played(self) -> None:
        if (form := self.panel.scroll.widget()) is not None:
            form.relabel()
