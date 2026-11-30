"""See docs/internals/efx-playback.md, Mesh parts."""

from __future__ import annotations

lazy import numpy as np

lazy from file_handlers.efcsv import EfcsvFile
lazy import fastparticles

from ..errors import EfxFormatError
from .generator import MASK, Seeds, truncated
from .own_sequence import ClipClock


def ending(fields: dict, rules: dict) -> bool:
    item = fields.get(rules["item"])
    return item is not None and item[rules["members"]["play"]] == rules["ending"]


def mesh_drawn(fields: dict, rules: dict) -> bool:
    return rules["draw"] is not None and fields.get(rules["item"]) is not None


def mesh_groups(fields: dict, rules: dict, motion) -> int:
    draw = rules["draw"]
    mesh = None if draw is None or motion is None or motion.resources is None else motion.resources(
        fields[rules["item"]][draw["mesh"]])
    return len(mesh.meshes[0].lods[0].mesh_groups) if mesh is not None else 0


def moving(fields: dict, rules: dict) -> bool:
    names = rules["members"]
    return ending(fields, rules) and ("mesh" not in names or bool(fields[rules["item"]][names["mesh"]]))


def unfollowed(fields: dict, rules: dict, found) -> tuple[str, str] | None:
    mesh, names = fields[rules["item"]], rules["members"]
    path = mesh[names["mesh"]] if "mesh" in names else ""
    return ("mesh", path) if path and not (found is not None and found(path)) else None


def tabled(fields: dict, rules: dict, tables) -> tuple[dict[tuple[str, str], EfcsvFile], str]:
    read = {}
    for key in ("assign", "destination"):
        rule = rules.get(key)
        held = fields.get(rule["item"]) if rule is not None else None
        for name in rule["lists"] if held is not None else ():
            if not (path := held[name]):
                continue
            if (table := tables(path) if tables is not None else None) is None:
                if key == "assign":
                    return {}, path
                continue
            read[rule["item"], name] = table
    return read, ""


def assigned(held: dict, rules: dict, tables: dict[str, EfcsvFile]) -> tuple[bool, str]:
    start, ranged = held[rules["start"]] & MASK, held[rules["range"]]
    for name, table in tables.items():
        rows, columns = len(table.rows), table.columns
        top = rows - 1 & MASK
        if not ranged and not rows:
            return False, "an AssignCSV table of no rows makes the game divide by zero"
        if ranged and not min(start + held[rules["count"]] & MASK, top) - min(start, top) + 1 & MASK:
            return False, "an AssignCSV tableRange that ends one row before it starts makes the game divide by zero"
        if ranged and not rows and columns >= rules["lists"][name]:
            return False, "an AssignCSV table of no rows makes the game read outside it"
    color = tables.get(rules["color"])
    return color is not None and color.columns >= rules["lists"][rules["color"]], ""


class Anim(ClipClock):
    def __init__(self, fields: dict, rules: dict, count: int, slots: int, player: dict):
        item, clip = fields[rules["item"]], fields.get(rules["clip"]["item"])
        self.pin, self.keep, self.clipped = bool(item[rules["pin"]]), bool(item[rules["keep"]]), clip is not None
        self.top, speed = count - 1 & MASK, np.float32(item[rules["speed"]])
        self.pinned = np.float32(min(item[rules["part"]] & MASK, self.top))
        self.paced = speed * np.float32(60) if speed != 0 or np.isnan(speed) else None
        if self.clipped:
            self.clocked(clip, rules["clip"]["members"], player, slots)

    def drive(self, parts: Parts, slot: int, first: bool, delta, ratio) -> None:
        part, speed, _, _ = parts.state.get(slot)
        if not self.clipped:
            parts.state.put(slot, self.pinned if self.pin else part, self.paced if self.paced is not None else speed)
            return
        if first:
            self.restart(slot)
            part, speed = np.float32(0), np.float32(60)
        if self.pin:
            current = truncated(part)
            part = np.float32(min(self.value("part", slot, current), self.top))
        if self.keep:
            with np.errstate(all="ignore"):
                speed = np.float32(self.value("speed", slot, np.float32(speed) / np.float32(60))) * np.float32(60)
        parts.state.put(slot, part, speed)
        self.tick(slot, delta, ratio)


class Parts:
    def __init__(self, fields: dict, rules: dict, fixed: bool, seeds: Seeds, slots: int, player: dict,
                 tables: dict[str, EfcsvFile] | None = None, groups: int = 0):
        item, names, anim = fields[rules["item"]], rules["members"], rules.get("anim")
        listed = {name: table for (owner, name), table in (tables or {}).items() if owner == rules["assign"]["item"]}
        color, self.fault = assigned(fields[rules["assign"]["item"]], rules["assign"], listed) if listed else (
            False, "")
        self.rules, self.seeds, self.fixed, self.groups = rules, seeds, fixed, groups
        self.count, self.start, self.order = (np.float32(item[names["count"]] & MASK), list(item[names["start"]]),
                                              item[names["order"]])
        self.play = item[names["play"]]
        self.ends = self.play == rules["ending"]
        self.speeds = [np.float32(value) for value in item[names["speed"]]]
        self.coefs = [np.float32(value) for value in item[names["coef"]]] if "coef" in names else None
        self.bases = {"start": tuple(self.start), "speed": tuple(self.speeds), "coef": tuple(self.coefs or ()),
                      "count": item[names["count"]]}
        self.in_order = "in_order" in names and item[names["in_order"]]
        self.skipped = rules["skipped"] + (bool(item[names["color"]]) and not color)
        drawn = rules["draw"]
        draw = drawn or {"still": -1, "clamp": -1, "wrap": 0}
        counted = drawn is not None and any(item[name] for name in drawn["counted"]) and not item[drawn["uncounted"]]
        typed = drawn is not None and item[drawn["typed"][0]] == drawn["typed"][1]
        held = anim is not None and anim["item"] in fields
        if not self.fault and anim is not None and not held and anim["clip"]["item"] in fields and rules[
                "lone_clip_faults"]:
            self.fault = "a PtMeshPartsAnimClip without PtMeshPartsAnim makes the game read a null pointer"
        self.anim = Anim(fields, anim, item[names["count"]], slots, player) if held else None
        self.pin, self.keep = (self.anim.pin, self.anim.keep) if held else (False, False)
        self.state = fastparticles.Parts(
            slots, rules["salt"], self.skipped, self.order, self.play, draw["still"], draw["clamp"], rules["epsilon"],
            float(self.count), draw["wrap"], bool(self.in_order), self.ends, fixed, rules["turn"] == "before", self.pin,
            self.keep, self.start[0] & MASK, counted, typed, groups)

    def begin(self, slot: int, serial: int, delta, ratio) -> None:
        if self.fault:
            raise EfxFormatError(self.fault)
        if self.anim is not None:
            self.anim.drive(self, slot, True, delta, ratio)
        low, high = (value & MASK for value in self.start)
        if not self.in_order and not self.pin and low == high:
            raise EfxFormatError("a TypeMesh whose two start parts are equal makes the game divide by zero")
        self.state.begin(slot, serial, self.seeds.seed, self.seeds.state, low, high, *map(float, self.speeds),
                         None if self.coefs is None else tuple(map(float, self.coefs)))

    def step(self, slot: int, delta, ratio) -> bool:
        if self.anim is not None:
            self.anim.drive(self, slot, False, delta, ratio)
        return self.state.step(slot, float(delta))
