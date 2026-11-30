"""See docs/internals/efx-editor.md, Workspace."""

from __future__ import annotations

from PySide6.QtCore import QCoreApplication

from ui.field_form import Field

from .. import edits
from ..codec import HEADER_COUNTS
from ..model import Container, Group, Item, Parameter
from ..schema import label, name_hash
from ..structure import RECORDS, Section
from .forms import Forms, button, section
from .item_pages import ItemPages

_ROWS = 64
_DERIVED = {"emitter": ("hashID", "itemNum"), "extern_parameter": ("type", "hash", "hashMB", "stringValueHash")}


class Pages:
    def __init__(self, state, popup, pick_item):
        self.state, self.pick_item = state, pick_item
        self.forms = Forms(state, popup)
        self.items = ItemPages(state, popup, self.forms)

    def tr(self, text: str) -> str:
        return QCoreApplication.translate("Pages", text)

    def page(self, node) -> tuple[str, list[Field]]:
        if isinstance(node, Item):
            return label(node.type), self.items.page(node)
        if isinstance(node, Container):
            return node.name, self.container_page(node)
        if isinstance(node, Parameter):
            return node.name, self.parameter_page(node)
        if isinstance(node, Group):
            return node.name, self.group_page(node)
        if isinstance(node, Section) and node.kind == "settings":
            return self.tr("Effect"), self.effect_page(node)
        return "", []

    def effect_page(self, node: Section) -> list[Field]:
        state, effect = self.state, node.effect
        record = (effect, state.rules.records["header"], lambda: effect.header, self.tr("Set effect"),
                  frozenset(HEADER_COUNTS))
        out = self.forms.record_fields(*record)
        for number, level in enumerate(effect.group_levels, 1):
            out.append(section(self.tr("Group level {0}").format(number)))
            out.append(Field(self.tr("Type"), "int", lambda level=level: level.type,
                             lambda value, level=level: state.attempt(edits.set_level, state.document, level, value)))
            for name in ("path", "name")[level.type != 2:] if level.type in (2, 3) else ():
                out.append(Field(label(name), "text", lambda level=level, name=name: getattr(level, name) or "",
                                 lambda text, level=level, name=name: state.attempt(
                                     edits.set_level_text, state.document, level, name, text)))
        return out + self.forms.advanced_fields(*record)

    def parameter_page(self, parameter: Parameter) -> list[Field]:
        state, structure = self.state, self.state.structure
        owner = structure.parent[id(parameter)]
        document, effect, rules = state.document, owner.effect, state.rules
        if owner.kind == "bindings":
            return [Field(self.tr("Name"), "text", lambda: parameter.name,
                          lambda text: state.attempt(edits.rename, document, parameter, text)),
                    Field(self.tr("Type"), "enum", lambda: parameter.values["type"], lambda value: state.attempt(
                        edits.set_parameter_value, document, parameter, "type", value),
                          self.forms.enum_options("via.effect.BindingType"))]
        out = [Field(self.tr("Name"), "text", lambda: parameter.name,
                     lambda text: state.attempt(edits.rename_parameter, document, effect, parameter, text)),
               Field(self.tr("Type"), "enum", lambda: parameter.values["type"],
                     lambda value: state.attempt(edits.set_parameter_type, document, parameter, value),
                     self.forms.enum_options("via.effect.detail.ExternType"))]
        out += self.forms.record_fields(parameter, rules.records["extern_parameter"], lambda: parameter.values,
                                        self.tr("Set {0}").format(parameter.name),
                                        frozenset(_DERIVED["extern_parameter"]))
        if parameter.text is not None:
            out.append(Field(self.tr("Text"), "text", lambda: parameter.text, lambda text: state.attempt(
                edits.set_parameter_text, document, parameter, text)))
        users = edits.users(rules, effect, name_hash(parameter.name))
        out.append(section(self.tr("Used by {0}").format(len(users))))
        for item in users[:_ROWS]:
            out.append(Field(structure.container_of(item).name, "button", lambda item=item: label(item.type),
                             lambda _=None, item=item: state.select([structure.base.get(id(item), item)]),
                             {"icon": "component"}))
        return out

    def container_page(self, container: Container) -> list[Field]:
        state, structure = self.state, self.state.structure
        owner, document = structure.parent[id(container)], state.document
        record = (container, state.rules.records[RECORDS[owner.kind]], lambda: container.header,
                  self.tr("Set {0}").format(container.name), frozenset(_DERIVED["emitter"]))
        out = [Field(self.tr("Name"), "text", lambda: container.name,
                     lambda text: state.attempt(edits.rename, document, container, text)),
               *self.forms.record_fields(*record),
               button(self.tr("Add item..."), "add", lambda: self.pick_item(container))]
        if owner.kind == "emitters" and owner.effect.groups:
            at = structure.position(container)
            out.append(section(self.tr("Groups")))
            for group in owner.effect.groups:
                out.append(Field(group.name, "bool", lambda group=group: at in group.children,
                                 lambda on, group=group: state.attempt(
                                     edits.set_membership, document, owner.effect, group, at, on)))
        return out + self.forms.advanced_fields(*record)

    def group_page(self, group: Group) -> list[Field]:
        state = self.state
        effect, document = state.structure.effect_of(group), state.document
        out = [Field(self.tr("Name"), "text", lambda: group.name,
                     lambda text: state.attempt(edits.rename, document, group, text)),
               section(self.tr("Emitters"))]
        for at, emitter in enumerate(effect.emitters):
            out.append(Field(emitter.name, "bool", lambda at=at: at in group.children,
                             lambda on, at=at: state.attempt(edits.set_membership, document, effect, group, at, on)))
        return out
