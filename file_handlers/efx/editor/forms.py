"""See docs/internals/efx-editor.md, Workspace."""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import QCoreApplication
from PySide6.QtGui import QCursor

from ui.field_form import Field
from utils.hash_util import murmur3_hash_utf16le

from .. import edits
from ..expression import name_text, number_text
from ..schema import Member, Part, color_of, editor_table, label, members, word_of
from ..validation import NOWHERE

_COMBO, _ACROSS = 48, 4


def section(title: str) -> Field:
    return Field(title, "section", lambda: None)


def button(text: str, icon: str, run, tip: str = "") -> Field:
    return Field("", "button", lambda: text, lambda _=None: run(), {"icon": icon}, tip)


def row(title: str, fields: list[Field], tip: str = "", breaks: tuple[int, ...] = ()) -> Field:
    return Field(title, "row", lambda: None, options={"fields": fields, "breaks": breaks}, tooltip=tip)


def packed(title: str, fields: list[Field], tip: str = "", breaks: tuple[int, ...] = ()) -> Field:
    if len(fields) == 1 and not fields[0].label:
        return replace(fields[0], label=title, tooltip=tip)
    return row(title, fields, tip, breaks)


class Forms:
    def __init__(self, state, popup):
        self.state, self.popup, self.advanced = state, popup, False

    def tr(self, text: str) -> str:
        return QCoreApplication.translate("Forms", text)

    def enum_options(self, name: str) -> dict[int, str]:
        hidden = editor_table()["enumSentinels"]
        return {member["value"]: member["name"] for member in self.state.rules.enums[name]
                if member["name"] not in hidden}

    def pick_parameter(self, bound, bind, held: bool) -> None:
        state = self.state
        kinds = self.enum_options("via.effect.detail.ExternType")
        entries = [(parameter.name, kinds.get(parameter.values["type"], ""), parameter.name)
                   for parameter in state.effect_of(state.current).extern_parameters]
        if held:
            entries.insert(0, (self.tr("Unbind"), "", None))
        self.popup.pick(entries, QCursor.pos(), self.tr("Bind to a parameter, or type a new name"),
                        lambda name: bind(bound, name), lambda text: (text, self.tr("undeclared name"), text))

    def number(self, title: str, get, put) -> Field:
        return Field(title, "text", lambda: number_text(get()), lambda text: put(float(text.strip())))

    def color_word(self, title: str, get, put) -> Field:
        return Field(title, "color", lambda: color_of(get()), lambda color: put(word_of(color)))

    def path_parts(self, get, put) -> list[Field]:
        library, path = self.state.library, get()
        out = [Field("", "text", get, put)]
        if library.thumbnail(path) is not None:
            out.append(Field("", "image", lambda: library.thumbnail(get()), options={"tip": lambda: library.preview(
                get())}))
        if library.can_open(path):
            out.append(button("", "external", lambda: self.state.attempt(library.open, get()),
                              self.tr("Open the file in a tab")))
        return out

    def value_field(self, part: Part, get, put, caption: str | None = None) -> Field:
        def held():
            value = get()
            return value if part.index is None else value[part.index]
        title = part.label if caption is None else caption
        if part.kind in ("float", "half"):
            return self.number(title, held, put)
        if part.kind == "double":
            return Field(title, "float", held, put)
        if part.kind == "bool":
            return Field(title, "bool", lambda: bool(held()), lambda on: put(int(on)))
        if part.kind == "flag":
            return Field(title, "bool", lambda: bool(held() & part.mask), put)
        if part.kind == "color":
            return self.color_word(title, held, put)
        options = self.enum_options(part.enum) if part.kind == "enum" else self.targets(part)
        if len(options) > _COMBO and held() not in options:
            options = {**options, held(): f"0x{held():X}"}
        if options:
            return Field(title, "enum" if len(options) <= _COMBO else "choice", held, put, options)
        return Field(title, "int", held, put)

    def targets(self, part: Part) -> dict[int, str]:
        state, leaf = self.state, part.key.rpartition(".")[2]
        kind = editor_table()["references"].get(leaf)
        if kind is None:
            names = state.library.outside(editor_table()["namedHashes"][leaf]) \
                if leaf in editor_table()["namedHashes"] else None
            return {0: self.tr("none"), **{murmur3_hash_utf16le(name): name for name in names if name}} if names else {}
        effect = state.effect_of(state.current)
        return {NOWHERE: self.tr("none"), **{at: row.name for at, row in enumerate(
            effect.actions if kind == "action" else effect.emitters)}}

    def member_fields(self, held, rows: list[Member], put, bind=None, prefix: str = "") -> list[Field]:
        stems = [entry.name.partition(".")[0] if "." in entry.name else "" for entry in rows]
        headed = [entry.section or (stem if stem and stems.count(stem) > 1 else "")
                  for entry, stem in zip(rows, stems)]
        out = []
        for heading in dict.fromkeys(sorted(headed, key=bool)):
            if heading:
                out.append(section(label(heading)))
            for entry in (entry for entry, stem in zip(rows, headed) if stem == heading):
                name = entry.name[len(heading) + 1:] if heading and entry.name.startswith(heading + ".") else \
                    entry.name
                out.append(self.member_field(held, entry, label(name) or label(entry.name), put, bind,
                                             prefix + entry.name))
        return out

    def member_field(self, held, entry: Member, title: str, put, bind, tip: str) -> Field:
        parts, breaks, slots, names = [], [], 0, self.state.structure.names
        free = not any(part.extern and held()[part.extern] is not None for part in entry.parts)
        for part in entry.parts:
            bound = tuple(other for other in entry.parts if other.extern == part.extern) if part.extern else ()
            taken = bool(bound) and held()[part.extern] is not None
            if taken and part is not bound[0]:
                continue
            flags = [] if taken else self.named_bits(part, held, put)
            for flag in flags or [None]:
                if slots and slots % _ACROSS == 0:
                    breaks.append(len(parts))
                slots += 1
                parts += [flag] if flag else []
            if flags:
                continue
            if taken:
                parts.append(Field("", "button", lambda key=part.extern: name_text(held()[key], names),
                                   lambda _=None, bound=bound: self.pick_parameter(bound, bind, True),
                                   {"icon": "link"}, self.tr("Bound to a parameter: click to change")))
                continue
            parts.append(self.value_field(part, lambda key=part.key: held()[key],
                                          lambda value, part=part: put(part, value)))
            if bind and bound and part is bound[-1]:
                parts.append(button("", "link", lambda bound=bound: self.pick_parameter(bound, bind, False),
                                    self.tr("Bind to a parameter")))
        if entry.color and free:
            keys = [part.key for part in entry.parts]
            parts.insert(0, Field("", "color", lambda: tuple(held()[key] for key in keys),
                                  lambda color: put(entry.parts, color)))
        return packed(title, parts, tip, tuple(at + bool(entry.color and free) for at in breaks))

    def named_bits(self, part: Part, held, put) -> list[Field]:
        kind = editor_table()["namedBits"].get(part.key.rpartition(".")[2])
        names = self.state.library.outside(kind) if kind and part.index is None else None
        if not names:
            return []

        def flip(bit: int, on: bool) -> None:
            word = held()[part.key] & 0xFFFFFFFF
            word = word | 1 << bit if on else word & ~(1 << bit)
            put(part, word - (1 << 32) if part.low < 0 and word >> 31 else word)
        return [Field(name or self.tr("Bit {0}").format(bit), "bool",
                      lambda bit=bit: bool(held()[part.key] >> bit & 1), lambda on, bit=bit: flip(bit, on))
                for bit, name in enumerate(names) if name or held()[part.key] >> bit & 1]

    def _record(self, target, layout, held, text: str, hidden) -> list[Field]:
        state = self.state

        def apply(part, value) -> None:
            record = held()
            values = dict(zip((channel.key for channel in part), value)) if isinstance(part, tuple) else {
                part.key: edits.part_value(record[part.key], part, value)}
            edits.set_values(state.document, target, record, values, text)
        return self.member_fields(held, members(layout, held(), hidden, state.rules.enums),
                                  lambda part, value: state.attempt(apply, part, value))

    def quiet(self, names, table: str = "advanced") -> frozenset[str]:
        leaves = editor_table()[table]
        return frozenset(name for name in names if name.rpartition(".")[2] in leaves)

    def toggle(self) -> Field:
        return Field(self.tr("Advanced"), "toggle", lambda: self.advanced, self.set_advanced)

    def record_fields(self, target, layout, held, text: str, hidden=frozenset()) -> list[Field]:
        return self._record(target, layout, held, text, hidden | self.quiet(held()))

    def advanced_fields(self, target, layout, held, text: str, hidden=frozenset()) -> list[Field]:
        names = self.quiet(held())
        if not names:
            return []
        return [self.toggle(), *(self._record(target, layout, held, text, hidden | held().keys() - names)
                                 if self.advanced else ())]

    def set_advanced(self, on: bool) -> None:
        self.advanced = on
        self.state.relaid.emit()
