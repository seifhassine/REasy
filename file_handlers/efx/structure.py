"""See docs/internals/efx-editor.md, Structure."""

from __future__ import annotations

import functools
from dataclasses import dataclass

from .items import CLIP, EXPRESSION, base_type
from .model import Container, Effect, Item, Parameter
from .schema import engine_names, name_hash

CONTAINERS = ("emitters", "actions", "fields")
RECORDS = {"emitters": "emitter", "actions": "action", "fields": "field"}


@dataclass(frozen=True, slots=True, eq=False)
class Section:
    effect: Effect
    kind: str


@functools.cache
def extras_of(codec) -> tuple[dict, ...]:
    return tuple({**part, "if": [*extra["if"], *part.get("if", ())]} if "if" in extra and part is not extra else part
                 for extra in codec.extras for part in extra.get("parts", (extra,)))


class Structure:
    def __init__(self, effect: Effect, rules, sections: dict):
        self.effect, self.rules, self._sections = effect, rules, sections
        self.parent: dict[int, object] = {}
        self.companions: dict[int, dict[str, Item]] = {}
        self.base: dict[int, Item] = {}
        self.names: dict[int, str] = dict(engine_names())
        self.effects: list[Effect] = []
        self._walk(effect, None)

    def section(self, effect: Effect, kind: str) -> Section:
        return self._sections.setdefault((id(effect), kind), Section(effect, kind))

    def sections(self, effect: Effect) -> list[Section]:
        records = self.rules.records
        kinds = ("settings", "parameters", *(("bindings",) if "binding_parameter" in records else ()), *CONTAINERS,
                 "groups")
        return [self.section(effect, kind) for kind in kinds]

    def _walk(self, effect: Effect, owner: Item | None) -> None:
        self.effects.append(effect)
        self.parent[id(effect)] = owner
        self.names.update((name_hash(parameter.name), parameter.name) for parameter in effect.extern_parameters)
        for section in self.sections(effect):
            self.parent[id(section)] = effect
            for row in self.rows(section):
                self.parent[id(row)] = section
        for kind in CONTAINERS:
            for container in getattr(effect, kind):
                held = {item.type: item for item in container.items}
                for item in container.items:
                    self.parent[id(item)] = container
                    found = base_type(item.type, self.rules.items)
                    if found and found[0] in held and held[item.type] is item:
                        self.base[id(item)] = held[found[0]]
                        self.companions.setdefault(id(held[found[0]]), {})[found[1]] = item
                    self._nested(item)

    def _nested(self, item: Item) -> None:
        for extra in extras_of(self.rules.items[item.type]):
            inner = item.extras.get(extra.get("name"))
            if extra["kind"] == "effect" and inner is not None:
                self._walk(inner, item)
            elif extra["kind"] == "item" and inner is not None:
                self.parent[id(inner)] = item
                self._nested(inner)

    def rows(self, section: Section) -> list:
        effect, kind = section.effect, section.kind
        if kind in CONTAINERS:
            return getattr(effect, kind)
        return {"parameters": effect.extern_parameters, "bindings": effect.binding_parameters,
                "groups": effect.groups}.get(kind, [])

    def pages(self, container: Container) -> list[Item]:
        numbers = self.rules.item_numbers
        return sorted((item for item in container.items if id(item) not in self.base),
                      key=lambda item: numbers[item.type])

    def children(self, node) -> list:
        if node is None:
            return self.sections(self.effect)
        if isinstance(node, Section):
            return list(self.rows(node))
        if isinstance(node, Container):
            return self.pages(node)
        if isinstance(node, Item):
            return [section for extra in extras_of(self.rules.items[node.type]) if extra["kind"] == "effect"
                    and node.extras.get(extra["name"]) is not None
                    for section in self.sections(node.extras[extra["name"]])]
        return []

    def owner(self, node):
        owner = self.parent.get(id(node))
        return self.parent.get(id(owner)) if isinstance(owner, Effect) else owner

    def alive(self, node) -> bool:
        return id(node) in self.parent

    def effect_of(self, node) -> Effect:
        while not isinstance(node, Effect):
            node = self.parent[id(node)]
        return node

    def container_of(self, item: Item) -> Container:
        node = self.parent[id(item)]
        while not isinstance(node, Container):
            node = self.parent[id(node)]
        return node

    def kind_of(self, container: Container) -> str:
        return self.parent[id(container)].kind

    def companion(self, item: Item, suffix: str) -> Item | None:
        return self.companions.get(id(item), {}).get(suffix)

    def expression(self, item: Item) -> Item | None:
        return self.companion(item, EXPRESSION)

    def clip(self, item: Item) -> Item | None:
        return self.companion(item, CLIP)

    def position(self, container: Container) -> int:
        return next(at for at, row in enumerate(self.rows(self.parent[id(container)])) if row is container)

    def parameter(self, effect: Effect, hashed: int) -> Parameter | None:
        return next((parameter for parameter in effect.extern_parameters if name_hash(parameter.name) == hashed),
                    None)
