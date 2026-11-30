"""See docs/internals/efx-editor.md, Workspace."""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import QCoreApplication
from PySide6.QtGui import QCursor

from ui.field_form import Field

from .. import curves, edits, materials
from ..expression import formula, string_formula
from ..items import CLIP, EXPRESSION
from ..model import Container, Item
from ..playback.rules import bounded
from ..playback.timeline import tracked
from ..schema import Member, editor_table, grammar, label, members, range_names
from ..structure import extras_of
from .behavior_pages import BehaviorPages
from .forms import button, packed, row, section
from .material_pages import MaterialPages
from .timeline import spread

_ROWS, _INLINE, _TITLES = 64, 4, 24
_UNBOUND = 0xFFFF
_MATERIAL = (materials.OVERRIDE, materials.FORMULA, materials.CURVE)
_QUIET = "advancedMembers"


def _split(fields: list[Field]) -> tuple[list[Field], list[Field]]:
    cut = next((at for at, field in enumerate(fields) if field.kind == "section"), len(fields))
    return fields[:cut], fields[cut:]


class ItemPages:
    def __init__(self, state, popup, forms):
        self.state, self.popup, self.forms = state, popup, forms
        self.materials = MaterialPages(state, popup, forms)
        self.behavior = BehaviorPages(state, popup, forms)
        self.first: dict[tuple[int, str], int] = {}

    def tr(self, text: str) -> str:
        return QCoreApplication.translate("ItemPages", text)

    def page(self, item: Item) -> list[Field]:
        structure, forms = self.state.structure, self.forms
        container, effect = structure.container_of(item), structure.effect_of(item)
        quiet = forms.quiet(item.fields, _QUIET)
        shown = self.state.rules.items[item.type].derived | item.fields.keys() - quiet
        return [*self.item_fields(item), *self.materials.fields(container, item),
                *self.formulas(effect, container, item), *self.animation(effect, container, item),
                *([forms.toggle(), *(self.member_fields(item, shown) if forms.advanced else ())] if quiet else ())]

    def member_fields(self, item: Item, hidden) -> list[Field]:
        state, rules = self.state, self.state.rules
        codec, document = rules.items[item.type], state.document

        def put(part, value) -> None:
            if isinstance(part, tuple):
                state.attempt(edits.set_fields, document, item, dict(zip((channel.key for channel in part), value)),
                              self.tr("Set colour"))
            else:
                state.attempt(edits.set_part, document, item, part, value)

        def bind(parts, name) -> None:
            state.attempt(edits.bind, document, item, parts, name)
        rows = members(codec.record, item.fields, hidden, rules.enums, range_names(rules.version, item.type),
                       bounded(rules.version, item.type))
        for extra in extras_of(codec):
            if extra["kind"] == "fields":
                rows += self.struct_rows(item, extra, hidden)
        return self.forms.member_fields(lambda: item.fields, rows, put, bind)

    def item_fields(self, item: Item, masked=frozenset()) -> list[Field]:
        plain, headed = self.item_parts(item, masked)
        return [*plain, *headed]

    def companion_parts(self, holder: Item | None, base: Item, title: str,
                        masked=frozenset()) -> tuple[list[Field], list[Field]]:
        if holder is None or holder is base:
            return [], []
        plain, headed = self.item_parts(holder, masked)
        return plain, [replace(field, label=f"{title}: {field.label}") if field.kind == "section" else field
                       for field in headed]

    def item_parts(self, item: Item, masked=frozenset()) -> tuple[list[Field], list[Field]]:
        codec = self.state.rules.items[item.type]
        hidden = codec.derived | masked | self.forms.quiet(item.fields, _QUIET) | {
            slot for extra in extras_of(codec) if extra["kind"] == "solvers" for slot in extra["slots"]}
        plain, headed = _split(self.member_fields(item, hidden))
        for extra in extras_of(codec):
            first, rest = _split(self.extra_fields(item, codec, extra))
            plain += first
            headed += rest
        return plain, [*headed, *self.bindings(item, codec)]

    def extra_fields(self, item: Item, codec, extra: dict) -> list[Field]:
        state, kind, name = self.state, extra["kind"], extra.get("name")
        if kind == "behavior":
            return self.behavior.fields(item) if "className" in item.extras else []
        if name not in item.extras or extra.get("drives") or extra.get("struct") in _MATERIAL:
            return []
        title = label(name)
        if kind in ("string", "chars"):
            empty = None if kind == "chars" else ""
            if name in editor_table()["material"]:
                return [packed(title, self.material_path_parts(item, name, empty))]
            return [packed(title, self.forms.path_parts(lambda: item.extras[name] or "", lambda path: state.attempt(
                edits.set_extra, state.document, item, name, path or empty, self.tr("Set {0}").format(title))))]
        if kind == "values":
            return self.value_fields(item, extra)
        if kind == "paths":
            return self.path_fields(item, extra)
        if kind in ("rows", "table"):
            return self.row_fields(item, codec, extra)
        if kind == "item":
            return [section(title), *self.item_fields(item.extras[name])]
        if kind == "effect":
            return [Field(title, "readonly", lambda: self.tr("{0} emitters, in the outline under this item").format(
                len(item.extras[name].emitters)))]
        return []

    def struct_rows(self, item: Item, extra: dict, hidden) -> list[Member]:
        rules, prefix = self.state.rules, extra["prefix"]
        layout = rules.structs[extra["struct"]]
        view = {key[len(prefix):]: value for key, value in item.fields.items() if key.startswith(prefix)}
        skipped = {key[len(prefix):] for key in hidden if key.startswith(prefix)}
        if not layout.active(view) <= view.keys() | skipped:
            return []
        return [Member(prefix + entry.name, tuple(replace(
            part, key=prefix + part.key, extern=prefix + part.extern if part.extern else "") for part in entry.parts),
            entry.section, entry.color) for entry in members(layout, view, skipped, rules.enums)]

    def bindings(self, item: Item, codec) -> list[Field]:
        if not codec.binding_indices or not item.binding_indices:
            return []
        state = self.state
        names = {_UNBOUND: self.tr("none"), **{at: parameter.name for at, parameter in enumerate(
            state.structure.effect_of(item).binding_parameters)}}
        return [section(self.tr("Bindings")), *(Field(
            self.tr("Slot {0}").format(slot + 1), "enum", lambda slot=slot: item.binding_indices[slot],
            lambda value, slot=slot: state.attempt(edits.set_binding, state.document, item, slot, value), names)
            for slot in range(codec.binding_indices))]

    def value_fields(self, item: Item, extra: dict) -> list[Field]:
        state, name = self.state, extra["name"]
        title = label(name)

        def put(values: list[int]) -> None:
            state.attempt(edits.set_words, state.document, item, extra, values, self.tr("Set {0}").format(title))
        if name not in editor_table()["colorWords"]:
            return [Field(title, "text", lambda: ", ".join(map(str, item.extras[name])),
                          lambda text: put([int(word, 0) for word in text.replace(",", " ").split()]))]

        def changed(at: int, word: int | None) -> list[int]:
            held = item.extras[name]
            return [*held[:at], *(() if word is None else (word,)), *held[at + 1:]]
        return [section(f"{title} ({len(item.extras[name])})"), *(row(str(at + 1), [
            self.forms.color_word("", lambda at=at: item.extras[name][at], lambda word, at=at: put(changed(at, word))),
            button("", "delete", lambda at=at: put(changed(at, None)), self.tr("Remove"))])
            for at in range(len(item.extras[name]))),
            button(self.tr("Add colour"), "add", lambda: put([*item.extras[name], 0xFFFFFFFF]))]

    def material_path_parts(self, item: Item, name: str, empty) -> list[Field]:
        state, library = self.state, self.state.library
        out = self.forms.path_parts(lambda: item.extras[name] or "", lambda path: state.attempt(
            materials.set_material_path, state.document, item, name, path or empty,
            library.sizes(path) if path else None))
        sizes = library.sizes(item.extras[name] or "")
        if sizes is not None and materials.resized(state.rules.version, item, sizes):
            out.append(button("", "refresh", lambda: state.attempt(materials.update_sizes, state.document, item, sizes),
                              self.tr("Update the sizes this item keeps from its material")))
        return out

    def path_fields(self, item: Item, extra: dict) -> list[Field]:
        state, name = self.state, extra["name"]
        count, title = len(item.extras[name]), self.tr("Set {0}").format(label(name))

        def put(values: list[str]) -> None:
            state.attempt(edits.set_extra, state.document, item, name, values, title, None,
                          len(values) != len(item.extras[name]))

        def changed(at: int, path: str | None) -> list[str]:
            held = item.extras[name]
            return [*held[:at], *(() if path is None else (path,)), *held[at + 1:]]
        out = [section(f"{label(name)} ({count})")]
        for at in range(count):
            parts = self.forms.path_parts(lambda at=at: item.extras[name][at],
                                          lambda path, at=at: put(changed(at, path)))
            if count > extra["plus"]:
                parts.append(button("", "delete", lambda at=at: put(changed(at, None)), self.tr("Remove")))
            out.append(packed(str(at + 1), parts))
        out.append(button(self.tr("Add"), "add", lambda: put([*item.extras[name], ""])))
        return out

    def row_fields(self, item: Item, codec, extra: dict) -> list[Field]:
        state, rules, name = self.state, self.state.rules, extra["name"]
        layout, total = rules.structs[extra["struct"]], len(item.extras[name])
        strings = [other["name"] for other in extras_of(codec)
                   if other["kind"] == "rowStrings" and other["rows"] == name]
        fixed = isinstance(extra.get("count"), list)

        def store(values: list[dict]) -> None:
            edits.set_extra(state.document, item, name, values, self.tr("Set {0}").format(label(name)), None,
                            len(values) != len(item.extras[name]))
        first = min(self.first.get((id(item), name), 0), max(total - 1, 0) // _ROWS * _ROWS)
        out = [section(f"{label(name)} ({total})")]
        if total > _ROWS:
            out.append(self.pager(item, name, first, total))
        for at in range(first, min(first + _ROWS, total)):
            out += self.row_entry(item, name, at, layout, strings, store, fixed)
        if not fixed:
            blank = {**layout.blank(), **dict.fromkeys(strings, "")}
            out.append(button(self.tr("Add"), "add", lambda: state.attempt(store, [*item.extras[name], blank])))
        return out

    def pager(self, item: Item, name: str, first: int, total: int) -> Field:
        def turn(by: int) -> None:
            self.first[id(item), name] = min(max(first + by * _ROWS, 0), (total - 1) // _ROWS * _ROWS)
            self.state.relaid.emit()
        return row("", [button("", "arrow_up", lambda: turn(-1), self.tr("Previous rows")),
                        Field("", "readonly", lambda: self.tr("{0}-{1} of {2}").format(
                            first + 1, min(first + _ROWS, total), total)),
                        button("", "arrow_down", lambda: turn(1), self.tr("Next rows"))])

    def row_entry(self, item: Item, name: str, at: int, layout, strings: list[str], store, fixed: bool) -> list[Field]:
        state, rules = self.state, self.state.rules

        def held() -> dict:
            return item.extras[name][at]

        def change(values: dict) -> None:
            rows = item.extras[name]
            store([*rows[:at], {**rows[at], **values}, *rows[at + 1:]])

        def apply(part, value) -> None:
            change(dict(zip((channel.key for channel in part), value)) if isinstance(part, tuple) else {
                part.key: edits.part_value(held()[part.key], part, value)})
        fields = self.forms.member_fields(held, members(layout, held(), frozenset(), rules.enums),
                                          lambda part, value: state.attempt(apply, part, value))
        fields += [Field(label(key), "text", lambda key=key: held()[key],
                         lambda text, key=key: state.attempt(change, {key: text})) for key in strings]
        remove = [] if fixed else [button("", "delete", lambda: state.attempt(store, [
            entry for index, entry in enumerate(item.extras[name]) if index != at]), self.tr("Remove"))]
        if len(fields) <= _INLINE and sum(len(field.label) for field in fields) <= _TITLES and all(
                field.kind not in ("row", "section") for field in fields):
            return [row(str(at + 1), [*fields, *remove])]
        return [row(self.tr("Row {0}").format(at + 1), remove or [Field("", "readonly", lambda: "")]), *fields]

    def formula_help(self, rule, textual: bool) -> str:
        if textual:
            return self.tr("Text in quotes and parameters by name; [name] for a name with spaces")
        hints = editor_table()["functions"]
        functions = ", ".join(f"{name}({', '.join(hints[name]) if all(hints[name]) else len(hints[name])})"
                              for _, name, _ in rule.functions.values())
        variables = ", ".join(name for name in rule.variables if not name.startswith("#"))
        return self.tr("Operators: + - * / % ^\nFunctions: {0}\nEngine values: {1}\nParameters by name; "
                       "[name] for a name with spaces").format(functions, variables)

    def formulas(self, effect, container: Container, base: Item) -> list[Field]:
        state, rules, structure = self.state, self.state.rules, self.state.structure
        holder = base if "solvers" in base.extras else structure.expression(base)
        codec = rules.items.get(holder.type if holder else base.type + EXPRESSION)
        extra = next((extra for extra in extras_of(codec) if extra["kind"] == "solvers"), None) if codec else None
        driven, more = self.materials.formulas(effect, container, base)
        if extra is None and more is None:
            return []
        document, names, rule = state.document, structure.names, grammar(rules.version)
        slots = extra["slots"] if extra else ()
        solvers = holder.extras.get("solvers", {}) if holder else {}
        own, headed = self.companion_parts(holder, base, self.tr("Formulas"))
        out = [section(self.tr("Formulas ({0})").format(len(solvers) + len(driven))), *own]
        operators = {part.key: part for entry in members(codec.record, holder.fields, codec.derived, rules.enums)
                     for part in entry.parts if part.key in slots} if holder else {}
        for slot in (slot for slot in slots if slot in solvers):
            def text(slot=slot) -> str:
                solver = holder.extras["solvers"][slot]
                return string_formula(solver["tokens"], rules.string_tokens, names) if solver.get("solverType") else \
                    formula(solver["tokens"], rule, names)

            def gave(slot=slot) -> str:
                values = [value for track in tracked(state.timeline.tracks) if track.container is container
                          for found in track.values.get((holder.type, slot), {}).values() for value in found
                          ] if state.timeline is not None else []
                return self.tr("= {0}").format(spread(values)) if values else ""
            out.append(row(label(slot), [
                self.forms.value_field(operators[slot], lambda slot=slot: holder.fields[slot],
                                       lambda value, slot=slot: state.attempt(
                                           edits.set_part, document, holder, operators[slot], value), ""),
                Field("", "text", text, lambda typed, slot=slot: state.attempt(
                    edits.set_formula, document, effect, container, base, slot, typed)),
                Field("", "readonly", gave, tooltip=self.tr(
                    "What this formula gave in the Timeline tab's run: its sample, player and shown frames.")),
                button("", "delete", lambda slot=slot: state.attempt(
                    edits.set_formula, document, effect, container, base, slot, None), self.tr("Remove the formula"))],
                self.formula_help(rule, bool(solvers[slot].get("solverType")))))
        free = [(label(slot), "", slot) for slot in slots if slot not in solvers]
        adds = [button(self.tr("Add formula..."), "add", lambda: self.popup.pick(
            free, QCursor.pos(), self.tr("Drive a member by a formula"), lambda slot: edits.set_formula(
                document, effect, container, base, slot, edits.blank_formula(slot))))] if free else []
        return [*out, *driven, *([row("", [*adds, *([more] if more else [])])] if adds or more else []), *headed]

    def animation(self, effect, container: Container, base: Item) -> list[Field]:
        state, rules, structure = self.state, self.state.rules, self.state.structure
        holder = base if "clip" in base.extras else structure.clip(base)
        codec = rules.items.get(holder.type if holder else base.type + CLIP)
        if codec is None or not any(extra["kind"] == "clip" for extra in extras_of(codec)):
            return []
        document = state.document
        named = [prop["name"] for prop in holder.extras.get("clip", ()) if "name" in prop] if holder else []
        driven, more = self.materials.curves(effect, container, base)
        counted, masks = curves.masks(rules, holder) if holder is not None else (False, ())
        own, headed = self.companion_parts(holder, base, self.tr("Animation"),
                                           frozenset((*masks, *(("flags",) if counted else ()))))
        out = [section(self.tr("Animation ({0})").format(len(named) + len(driven))), *own]

        def keys(name: str) -> str:
            return self.tr("{0} keys").format(len(next(prop for prop in holder.extras["clip"]
                                                        if prop.get("name") == name)["keys"]))
        for name in named:
            out.append(row(label(name), [
                Field("", "readonly", lambda name=name: keys(name)),
                button("", "delete", lambda name=name: state.attempt(
                    curves.remove_property, document, container, holder, name), self.tr("Remove the animation"))]))
        known = curves.key_types(rules)
        free = [(label(name), "", name) for name in codec.clip_names if name not in named and name in known]
        adds = [button(self.tr("Animate..."), "add", lambda: self.popup.pick(
            free, QCursor.pos(), self.tr("Animate a member over time"), lambda name: curves.add_property(
                document, effect, container, base, name)))] if free else []
        return [*out, *driven, *([row("", [*adds, *([more] if more else [])])] if adds or more else []), *headed]
