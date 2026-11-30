"""See docs/internals/efx-motion.md, Emitter words."""

from __future__ import annotations

import numpy as np

lazy from file_handlers.mdf.mdf_file import material_flag


class Words(dict):
    def __init__(self, rules: dict):
        super().__init__(dict.fromkeys(rules["names"], 0))
        self.fields = rules["fields"]

    def field(self, name: str) -> int:
        word, low, size = self.fields[name]
        return self[word] >> low & (1 << size) - 1


def value_of(fields: dict, name: str):
    held, _, member = name.partition("/")
    if member:
        return value_of(fields[held].fields, member)
    base, _, index = name.partition("[")
    return fields[base][int(index[:-1])] if index else fields[name]


def passes(test: list, fields: dict, words: Words) -> bool:
    kind, *args = test
    if kind == "field":
        return bool(value_of(fields, args[0]))
    if kind == "in":
        return value_of(fields, args[0]) in args[1]
    if kind == "mask":
        return bool(int(value_of(fields, args[0])) & int(args[1], 16))
    if kind == "atleast":
        return value_of(fields, args[0]) >= args[1]
    if kind == "below":
        return 0 <= value_of(fields, args[0]) < value_of(fields, args[1])
    if kind == "solved":
        return args[0] in fields["solvers"] and bool(fields["solvers"][args[0]]["tokens"])
    if kind == "differ":
        return value_of(fields, args[0]) != value_of(fields, args[1])
    if kind == "bit":
        return bool(words[args[0]] >> args[1] & 1)
    if kind == "word":
        return bool(words[args[0]] & int(args[1], 16))
    if kind in ("mode", "kind"):
        return words.field(kind) in args[0]
    if kind == "not":
        return not passes(args[0], fields, words)
    if kind == "any":
        return any(passes(part, fields, words) for part in args)
    return all(passes(part, fields, words) for part in args)


def apply(ops: list, fields: dict, words: Words) -> None:
    for kind, *args in ops:
        if kind == "set":
            words[args[0]] |= int(args[1], 16)
        elif kind == "clear":
            words[args[0]] &= ~int(args[1], 16)
        elif kind == "copy":
            word, low, name, width, start = (*args, *(1, 0)[len(args) - 3:])
            mask = (1 << width) - 1
            words[word] = words[word] & ~(mask << low) | (int(value_of(fields, name)) >> start & mask) << low
        elif kind == "switch":
            apply(args[1].get(str(value_of(fields, args[0])), args[1]["default"]), fields, words)
        else:
            apply(args[1] if passes(args[0], fields, words) else args[2] if len(args) > 2 else [], fields, words)


def uv_bytes(items: dict[str, dict], root: dict[str, dict], rule: dict) -> dict[str, bool]:
    order = list(items)
    if rule["item"] not in items:
        return {"uv_nocut": False, "uv_noblend": False}
    at = order.index(rule["item"])

    def found(listed):
        return any(name == want and (not bits or any(items[name][bit] for bit in bits))
                   for name in order[at + 1:] for want, bits in listed)
    return {"uv_nocut": not any(name in rule["before"] for name in order[:at]) or bool(root.keys() & set(rule["root"]))
            or found(rule["cut"]), "uv_noblend": found(rule["blend"])}


def material_file(items: dict[str, dict], resources, rule: dict):
    name = next((name for name in items if name in rule["types"]), None)
    return None if name is None or resources is None else resources(items[name][rule["path"]])


def first_material(items: dict[str, dict], resources, rule: dict):
    file = material_file(items, resources, rule)
    return file.materials[0] if file is not None and file.materials else None


def mesh_inputs(items: dict[str, dict], resources, rule: dict) -> dict[str, int]:
    file, mesh = material_file(items, resources, rule), material_file(items, resources, rule | {"path": rule["mesh"]})
    normals = {rule["normals"]: int(mesh is not None and mesh.header.normal_recalc_offset != 0)}
    if file is None or not file.materials:
        return {rule["key"]: 0, rule["shading"]: -1} | dict.fromkeys(rule["flags"], 0) | normals
    header = file.materials[0].header
    return {rule["key"]: material_textures(file.materials[0], rule), rule["shading"]: header.shader_type, **normals} | {
        key: material_flag(header.material_flags, file.file_version, flag) for key, flag in rule["flags"].items()}


def material_textures(material, rule: dict) -> int:
    names = set() if material is None else {texture.tex_type for texture in material.textures}
    return sum(1 << at for at, texture in enumerate(rule["textures"]) if texture in names)


def material_state(items: dict[str, dict], resources, rule: dict) -> dict[str, int]:
    material = first_material(items, resources, rule)
    if material is None or material.header.shader_type not in rule["set_up"]:
        return {"material_solid": 0, "material_textures": 0}
    return {"material_solid": int(material.header.shader_type == rule["solid"]),
            "material_textures": material_textures(material, rule)}


def resources_loaded(fields: dict[str, dict], found, rules: dict) -> dict[str, bool]:
    rule = rules["visibility"]
    named = {item: [*names] for branch in rule["branches"] for item, names in branch["files"].items()}
    named[rule["flow"][1]] = [rule["flow"][2]]
    for item, name in rules["loaded"].values():
        named.setdefault(item, []).append(name)
    return {f"{item}/{name}": bool(fields[item][name]) and found is not None and found(fields[item][name])
            for item, names in named.items() if item in fields for name in names}


def visible(words: Words, items: dict[str, dict], loaded: dict[str, bool], rule: dict) -> bool:
    if passes(rule["hidden"], {}, words):
        return False
    if words.field("kind") in rule["kinds"] or any(name in items for name in rule["shown"]):
        return True
    test, item, name = rule["flow"]
    ready = not passes(test, {}, words) or loaded[f"{item}/{name}"]
    branch = next((branch for branch in rule["branches"] if passes(branch["test"], {}, words)), None)
    if branch is None:
        return ready
    holder = next((name for name in reversed(list(items)) if name in rule["holders"]), None)
    if holder is None:
        return False
    if holder in branch["files"]:
        return ready and any(loaded[f"{holder}/{name}"] for name in branch["files"][holder])
    return ready and bool(np.asarray(items[holder][branch["values"][holder]], np.float32).view(np.uint32).any())


def emitter_words(items: dict[str, dict], state: dict, rules: dict) -> Words:
    words = Words(rules)
    state = {**rules["inputs"], **state, "players": int(any(name in items for name in rules["players"])),
             "player": rules["launchers"].get(state["launcher"],
                                              rules["inputs"]["player"] | state["mirrored"] << rules["mirror"]),
             "flags": state["root"] | state["ungrouped"] << 1 | sum(
                 1 << at for at, name in enumerate(rules["present"], 2) if name in items)}
    apply(rules["setup"], state, words)
    for name, fields in items.items():
        apply(rules["items"].get(name, ()), state | fields, words)
    apply(rules["finish"], state, words)
    for name, fields in items.items():
        apply(rules["binds"].get(name, ()), state | fields, words)
    return words
