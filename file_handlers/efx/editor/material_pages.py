"""See docs/internals/efx-editor.md, Materials."""

from __future__ import annotations

from PySide6.QtCore import QCoreApplication
from PySide6.QtGui import QCursor

from ui.field_form import Field

from .. import materials
from ..expression import formula
from ..items import CLIP, EXPRESSION
from ..model import Container, Item
from ..schema import grammar, members
from .forms import button, row, section

_KINDS = (("Float", 1), ("Float", 4), ("Range", 1), ("Texture", 1))


class MaterialPages:
    def __init__(self, state, popup, forms):
        self.state, self.popup, self.forms = state, popup, forms

    def tr(self, text: str) -> str:
        return QCoreApplication.translate("MaterialPages", text)

    def names(self, base: Item) -> dict[int, materials.Entry]:
        return self.state.library.names(materials.material_path(base))

    def fields(self, container: Container, base: Item) -> list[Field]:
        name = materials.rows_name(self.state.rules, base)
        if name is None:
            return []
        rows, path = base.extras[name], materials.material_path(base)
        found = self.state.library.material(path)
        out = [section(self.tr("Material parameters ({0})").format(len(rows)))]
        if path and not isinstance(found, dict):
            text = self.tr("the material cannot be read ({0}); parameters show by hash").format(found) if found else \
                self.tr("the material file was not found; parameters show by hash")
            out.append(Field(self.tr("Names"), "readonly", lambda: text))
        names = self.names(base)
        for at in range(len(rows)):
            out += self.override(container, base, name, at, names)
        out.append(button(self.tr("Override a parameter..."), "add", lambda: self.pick_override(base)))
        return out

    def override(self, container: Container, base: Item, name: str, at: int, names: dict) -> list[Field]:
        state, rules, document = self.state, self.state.rules, self.state.document
        entry = base.extras[name][at]
        title, kind = materials.name_of(names, entry["hash"]), materials.kind_name(rules, entry)
        text = self.tr("Set {0}").format(title)

        def held() -> dict:
            return base.extras[name][at]

        def put(changes: dict) -> None:
            state.attempt(materials.set_row, document, base, name, at, {**held(), **changes}, text)

        def store(index: int, value: float) -> None:
            materials.set_row(document, base, name, at, materials.with_value(held(), index, value), text)
        remove = button("", "delete", lambda: state.attempt(materials.remove_override, document, container, base, at,
                                                            title), self.tr("Remove the override"))
        tip = self.tr("{0} override of #{1:08X}").format(kind or entry["type"], entry["hash"] & 0xFFFFFFFF)
        if "path" in entry:
            return [row(title, [*self.forms.path_parts(lambda: held()["path"] or "",
                                                       lambda path: put({"path": path or None})), remove], tip)]
        parts = [self.forms.number(part.label, lambda part=part: held()["value"][part.index],
                                   lambda value, part=part: state.attempt(store, part.index, value))
                 for part in materials.value_parts(rules, entry)]
        if not parts:
            return [row(title, [Field("", "readonly", lambda: kind), remove], tip)]
        saturate = Field(self.tr("0-1"), "bool", lambda: bool(held()["saturate"]),
                         lambda on: put({"saturate": int(on)}), tooltip=self.tr("Clamp the value to 0..1"))
        return [row(title, [*parts, saturate, remove], tip if kind != "Range" else self.tr(
            "{0}: each particle draws a value between min and max").format(tip))]

    def pick_override(self, base: Item) -> None:
        state, rules = self.state, self.state.rules
        taken = {entry["hash"] for entry in base.extras[materials.rows_name(rules, base)]}
        entries = []
        for entry in self.names(base).values():
            if entry.hashed in taken:
                continue
            if entry.path is not None:
                entries.append((entry.name, "Texture", (entry, "Texture")))
                continue
            entries.append((entry.name, f"Float x{entry.elements}", (entry, "Float")))
            if entry.elements == 1:
                entries.append((entry.name, self.tr("Range: random between min and max"), (entry, "Range")))

        def add(choice) -> None:
            if isinstance(choice, str):
                return self.pick_kind(base, choice)
            entry, kind = choice
            materials.add_override(state.document, base, materials.blank_override(rules, base, entry, kind),
                                   entry.name)
        self.popup.pick(entries, QCursor.pos(), self.tr("Override a parameter of the material, or type its name"),
                        add, lambda text: (text, self.tr("by name"), text))

    def pick_kind(self, base: Item, name: str) -> None:
        state, rules = self.state, self.state.rules

        def add(kind) -> None:
            entry = materials.Entry(name, materials.name_key(name), -1, kind[1], (0.0,) * kind[1],
                                    "" if kind[0] == "Texture" else None)
            materials.add_override(state.document, base, materials.blank_override(rules, base, entry, kind[0]),
                                   name)
        self.popup.pick([(f"{kind[0]} x{kind[1]}" if kind[0] == "Float" else kind[0], "", kind) for kind in _KINDS],
                        QCursor.pos(), self.tr("What {0} holds").format(name), add)

    def formulas(self, effect, container: Container, base: Item) -> tuple[list[Field], Field | None]:
        state, rules, document = self.state, self.state.rules, self.state.document
        extra = materials.extra_of(rules, base.type + EXPRESSION, materials.FORMULA)
        if extra is None or materials.rows_name(rules, base) is None:
            return [], None
        name, holder = extra["name"], materials.companion_of(container, base, EXPRESSION)
        layout, rule, known = rules.structs[materials.FORMULA], grammar(rules.version), state.structure.names
        operator = next(part for member in members(layout, layout.blank(), frozenset(), rules.enums)
                        for part in member.parts if part.key == "operator")
        names, out = self.names(base), []
        for at, entry in enumerate(holder.extras.get(name, ()) if holder else ()):
            def put(value, at=at) -> None:
                state.attempt(materials.set_row, document, holder, name, at,
                              {**holder.extras[name][at], "operator": value}, self.tr("Set operator"))
            out.append(row(materials.driver_title(rules, base, entry, names), [
                self.forms.value_field(operator, lambda at=at: holder.extras[name][at]["operator"], put, ""),
                Field("", "text", lambda at=at: formula(holder.extras[name][at]["solver"]["tokens"], rule, known),
                      lambda typed, at=at: state.attempt(materials.set_formula, document, holder, at, typed)),
                button("", "delete", lambda at=at: state.attempt(materials.remove_formula, document, container,
                                                                 holder, at), self.tr("Remove the formula"))]))
        return out, button(self.tr("Material formula..."), "add", lambda: self.pick_part(
            base, self.tr("Drive a material parameter by a formula"), materials.formula_parts,
            lambda entry, part, title: materials.add_formula(document, effect, container, base, entry["hash"], part,
                                                             title)))

    def pick_part(self, base: Item, hint: str, parts, add) -> None:
        rules, names = self.state.rules, self.names(base)
        entries = [(f"{materials.name_of(names, entry['hash'])} {part.label}", materials.kind_name(rules, entry),
                    (entry, part)) for entry in base.extras[materials.rows_name(rules, base)]
                   for part in parts(rules, entry)]
        self.popup.pick(entries, QCursor.pos(), hint, lambda choice: add(
            *choice, f"{materials.name_of(names, choice[0]['hash'])} {choice[1].label}"))

    def curves(self, effect, container: Container, base: Item) -> tuple[list[Field], Field | None]:
        state, rules, document = self.state, self.state.rules, self.state.document
        extra = materials.extra_of(rules, base.type + CLIP, materials.CURVE)
        if extra is None or materials.rows_name(rules, base) is None:
            return [], None
        holder = materials.companion_of(container, base, CLIP)
        out = []

        def keys(at: int) -> str:
            unnamed = [prop for prop in holder.extras.get("clip", ()) if "name" not in prop]
            return self.tr("{0} keys").format(len(unnamed[at]["keys"])) if at < len(unnamed) else self.tr("no curve")
        for at, title in enumerate(materials.curve_titles(rules, base, holder, self.names(base)) if holder else ()):
            out.append(row(title, [Field("", "readonly", lambda at=at: keys(at)), button(
                "", "delete", lambda at=at: state.attempt(materials.remove_curve, document, container, holder, at),
                self.tr("Remove the curve"))]))
        return out, button(self.tr("Material parameter..."), "add", lambda: self.pick_part(
            base, self.tr("Animate a material parameter over time"), materials.curve_parts,
            lambda entry, part, title: materials.add_curve(document, effect, container, base, entry, part, title)))
