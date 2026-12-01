"""See docs/internals/fchar-editor.md, Inputs."""

from __future__ import annotations

from functools import reduce
from operator import or_

from .edits import roots
from .format import Action, Fighter
from .rules import rules


def labels(game: str, model: Fighter, read, base: str) -> dict[Action, str]:
    table = rules(game)["inputs"]
    levers, buttons = reduce(or_, map(int, table["lever"])), reduce(or_, map(int, table["buttons"]))

    def entry(list_id: int, number: int):
        for owner in (model, read(base)):
            data = next((data for data in owner.data if data.id == list_id), None) if owner is not None else None
            if data is not None and number in data.ids:
                return data.data, data.data.parsed_elements[data.data.object_table[data.ids.index(number)]]
        return None, None

    def keys(bits: int, mode: int) -> str:
        lever, pressed = bits & levers, bits & buttons
        group = table["groups"].get(str(pressed))
        names = ("/" if mode == 0 else "+").join(name for bit, name in table["buttons"].items() if pressed & int(bit))
        return table["lever"].get(str(lever), f"{lever:#x}" if lever else "") + (group[mode] if group else names)

    def step(block, fields: dict) -> str:
        params = block.parsed_elements[fields["Parameters"].value]
        if fields["Type"].value == table["rotate"]:
            return str(360 * params["Count"].value)
        if fields["Type"].value == table["charge"]:
            charges, charge = entry(table["charges"], fields["ChargeID"].value)
            return f"[{keys(charges.parsed_elements[charge['Parameters'].value]['OKKey'].value, 0)}]" if charge else "[?]"
        return keys(params["OKKey"].value, table["modes"].get(str(params["STRUCT_OKPara__KeyCond"].value), 0))

    def command(number: int) -> str:
        block, fields = entry(table["commands"], number)
        if fields is None:
            return f"cmd{number} "
        return "".join(step(block, block.parsed_elements[sub.value]) for first in fields["Commands"].values[:1]
                       for sub in block.parsed_elements[first.value]["CommandSub"].values)

    found: dict[tuple[int, int], dict[str, None]] = {}
    block = next((data.data for data in model.data if data.id == table["triggers"]), None)
    for trigger in roots(block) if block is not None else ():
        normal = block.parsed_elements[trigger["Normal"].value]
        mode = table["modes"].get(str(block.parsed_elements[normal["Button"].value]["Cond"].value), 0)
        air = block.parsed_elements[trigger["Condition"].value]["State"].value == table["air"]
        key, held, number = normal["Key"].value, normal["KeyD"].value, normal["CommandNo"].value
        if not normal["Valid"].value or not (key | held) & (levers | buttons) and number < 0:
            continue
        motion = command(number) if number >= 0 else keys((key | held) & levers, 0) or ("" if air else "5")
        hold = f"[{keys(held & buttons, 2)}]" if held & buttons else ""
        found.setdefault((trigger["ActionList"].value, trigger["Action"].value), {})[
            ("j." if air else "") + hold + motion + keys(key & buttons, mode)] = None
    return {action: ", ".join(texts) for style in model.styles for action in style.actions
            if (texts := found.get((style.id, action.id)))}
