"""See docs/internals/efx-format.md."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(eq=False)
class Item:
    type: str
    item_id: int
    fields: dict
    extras: dict = field(default_factory=dict)
    binding_indices: list[int] = field(default_factory=list)


@dataclass(eq=False)
class Container:
    name: str
    header: dict
    items: list[Item]


@dataclass(eq=False)
class Parameter:
    name: str
    values: dict
    text: str | None = None


@dataclass(eq=False)
class Group:
    name: str
    children: list[int]


@dataclass(eq=False)
class GroupLevel:
    type: int
    path: str | None = None
    name: str | None = None


@dataclass(eq=False)
class Effect:
    version: int
    header: dict
    extern_parameters: list[Parameter]
    binding_parameters: list[Parameter]
    actions: list[Container]
    fields: list[Container]
    emitters: list[Container]
    groups: list[Group]
    group_levels: list[GroupLevel]
