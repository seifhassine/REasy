"""See docs/internals/efx-editor.md, Behaviour properties."""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import QCoreApplication
from PySide6.QtGui import QCursor

from ui.field_form import Field

from .. import behavior, edits
from ..model import Item
from ..schema import label, members
from .forms import button, row, section

_INLINE = 4


class BehaviorPages:
    def __init__(self, state, popup, forms):
        self.state, self.popup, self.forms = state, popup, forms

    def tr(self, text: str) -> str:
        return QCoreApplication.translate("BehaviorPages", text)

    def kinds(self) -> dict[int, str]:
        rules = self.state.rules
        header = rules.structs["PtBehaviorValue"]
        names = self.forms.enum_options(next(field["enum"] for field in header.fields if field.get("name") == "type"))
        return {kind: name for kind, name in names.items() if kind in rules.behavior_values}

    def fields(self, item: Item) -> list[Field]:
        state = self.state
        return [Field(self.tr("Class name"), "text", lambda: item.extras["className"], lambda text: state.attempt(
                    edits.set_extra, state.document, item, "className", text, self.tr("Set class name"))),
                section(self.tr("Properties ({0})").format(len(item.extras["properties"]))),
                *self.rows(item, item.extras["properties"], (), self.kinds()),
                button(self.tr("Add property..."), "add", lambda: self.pick_name(item, ()))]

    def rows(self, item: Item, properties: list[dict], owner: behavior.Path, kinds: dict) -> list[Field]:
        out = []
        for at, entry in enumerate(properties):
            out += self.property(item, (*owner, at), entry, kinds)
            out += self.rows(item, entry.get("members", ()), (*owner, at), kinds)
        return out

    def property(self, item: Item, path: behavior.Path, entry: dict, kinds: dict) -> list[Field]:
        state, rules, document = self.state, self.state.rules, self.state.document
        codec, text = rules.behavior_values[entry["type"]], self.tr("Set {0}").format(entry["name"])

        def held() -> dict:
            return behavior.at_path(item.extras["properties"], path)

        def apply(part, value) -> None:
            behavior.set_values(document, item, path, {part.key: edits.part_value(held()[part.key], part, value)},
                                text)
        if isinstance(codec, tuple):
            fields = [replace(part, label=label(key) if len(codec) > 1 and not at else part.label)
                      for _, key in codec for at, part in enumerate(self.forms.path_parts(
                          lambda key=key: held()[key], lambda typed, key=key: state.attempt(
                              behavior.set_values, document, item, path, {key: typed}, text)))]
        else:
            fields = self.forms.member_fields(held, members(codec, held(), frozenset(), rules.enums),
                                              lambda part, value: state.attempt(apply, part, value))
        tail = [button("", "delete", lambda: state.attempt(behavior.remove, document, item, path),
                       self.tr("Remove the property"))]
        if "members" in entry:
            tail.insert(0, button("", "add", lambda: self.pick_name(item, path), self.tr("Add a member")))
        title = "› " * (len(path) - 1) + entry["name"]
        if len(fields) > _INLINE or any(field.kind == "row" for field in fields):
            return [row(title, tail, kinds[entry["type"]]), *fields]
        if len(fields) == 1:
            fields = [replace(fields[0], label="")]
        return [row(title, [*fields, *tail], kinds[entry["type"]])]

    def pick_name(self, item: Item, owner: behavior.Path) -> None:
        self.popup.pick([], QCursor.pos(), self.tr("Type the new property's name"),
                        lambda name: self.pick_kind(item, owner, name),
                        lambda text: (text, self.tr("new property"), text))

    def pick_kind(self, item: Item, owner: behavior.Path, name: str) -> None:
        state = self.state
        self.popup.pick([(text, "", kind) for kind, text in self.kinds().items()], QCursor.pos(),
                        self.tr("What {0} holds").format(name),
                        lambda kind: behavior.add(state.document, item, owner, kind, name))
