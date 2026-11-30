"""See docs/internals/efx-motion.md, Engine."""

from __future__ import annotations

lazy import fastparticles

from ..errors import EfxFormatError
from ..playback.formula import Solver, Variable, passes
from ..schema import name_hash
from .constant import Constant
from .fluid import FluidParticles, FluidRecord
from .node import texture_inputs
from .plan import F, Instance, flat, members, resolved, zeros
from .rules import gpu_rules
from .vertex import columns, unported, uv_words
from .words import emitter_words, material_state, mesh_inputs, passes as word_passes, uv_bytes, visible


def unbuilt(items: dict[str, dict], staged, playback: dict, tables: dict) -> list[str]:
    rules = staged.rules
    shadowed = {name for name, holder in rules["shadowed"].items() if holder in items}
    skipped = {*rules["apart"], *rules["unrun"], *rules["scene"], *playback["draws"]["gpu"], *shadowed}
    found = [name for name in items if name not in rules["steps"] and name not in rules["types"]
             and name not in skipped and name not in rules["faults"]]
    found += [f"{name}: {reason}" for name, reason in rules["faults"].items() if name in items and name not in shadowed
              and rules["steps"].get(name, {}).get("transform") not in items]
    found += [rule["refused"] for name, rule in rules["steps"].items() if "refused" in rule and name in items
              and any(other in items for other in rule["onto"]) and (
                  bool(members(rule, items[name], zeros(staged.version, name), staged.parameters)[1])
                  if rule["model"] == "transform" else not any(other in items for other in rule["slow"]))]
    found += [f"{name}{''.join(f' with {other}' for other in others)}: "
              f"{', '.join(f'{member} {items[name][member]}' for member in when)}"
              for name, when, *others in rules["unbuilt"]
              if name in items and all(other in items for other in others)
              and all(items[name][member] in held for member, held in when.items())]
    found += [f"{name}: {field} unread" for name, rule in rules["steps"].items()
              if name in items and "tables" in rule
              for field in rule["tables"].values() if items[name][field] and (name, field) not in tables]
    clips = [(name, rule) for name, rule in [*rules["steps"].items(), *rules["clips"].items()]
             if "tracks" in rule and name in items]
    found += [f"{name}: no {rule['needs']}" for name, rule in clips if rule["needs"] not in items]
    found += sorted({f"{name}: clip {reason}" for name, rule in clips for track in items[name]["clip"]
                     for reason in [f"type {track['type']}"] * (
                         track["type"] != rule.get("key_types", {}).get(track.get("name"), rule["kind"]))
                     + ["property unnamed"] * ("name" not in track)
                     + [f"mode {key['interpolatorType']}" for key in track["keys"]
                        if key["interpolatorType"] in rule["unread_modes"]]})
    found += sorted({f"{name}: clip property {track['name']} unread" for name, rule in clips
                     for track in items[name]["clip"]
                     if "name" in track and track["name"] not in rule["tracks"].values()})
    found += [f"{name}: {slot} unread" for name, slots in rules["unread_slots"].items() if name in items
              for slot in slots if slot in items[name]["solvers"]]
    options = playback["options"] | rules["options"]
    return found + [f"{name}: {'' if held else 'no '}{option}" for name in items
                    if (rule := rules["types"].get(name) or rules["steps"].get(name)) is not None
                    for held, key in ((True, "refuses"), (False, "requires"))
                    for option in rule.get(key, ()) if options[option] == held]


def layers(units: list) -> dict:
    out = {}
    for at, held in enumerate(units):
        rows = () if held is None else [row for sequence in held.sequences for row in sequence.patterns]
        out |= {f"loaded{at}": (held is not None,),
                f"counts{at}": () if held is None else tuple(len(sequence.patterns) for sequence in held.sequences),
                f"rects{at}": tuple(value for row in rows for value in (row.left, row.top, row.right, row.bottom))}
    return out


class Motion:
    def __init__(self, items: dict[str, dict], staged, playback: dict, seeds, count: int, spawn, tables: dict,
                 readings, setup: dict, uvs, started: bool = False, flattened: bool = False):
        staged = staged.flat if flattened else staged
        self.rules, self.seeds, self.spawn, self.instances = (rules := staged.rules), seeds, spawn, {}
        self.started = started
        self.version, self.parameters = staged.version, staged.parameters
        self.camera, self.prioritized = staged.camera, staged.prioritized
        self.tables, self.readings, self.formulas, self.units = tables, readings, {}, []
        self.fluid = self.source = self.rect = None
        self.degrees = tuple(playback["formula"]["degrees"])
        skipped = {*rules["apart"], *rules["unrun"], *rules["scene"], *playback["draws"]["gpu"],
                   *(name for name, holder in rules["shadowed"].items() if holder in items)}
        self.unrun = [name for name in items if name in rules["unrun"]]
        self.scene = [name for name in items if name in rules["scene"]] + [
            name for name, when in rules["hits"] if name in items and staged.world is staged.solid is None
            and all(items[name][member] in held for member, held in when.items())]
        self.viewed = any(member is None or items[name][member] for name, member in rules["viewers"]
                          if name in items)
        state = {**playback["options"], **setup, "endless": int(spawn is not None and spawn.endless),
                 "mirrored": int(staged.mirror),
                 "uv_cutout": int(uvs is not None and uvs.header.attributes & 1),
                 **uv_bytes(items, setup["rooted"], rules["words"]["uv"]),
                 **material_state(items, staged.resources, rules["words"]["material"])}
        self.words = emitter_words(items, state, rules["words"])
        self.visible = visible(self.words, items, setup["loaded"], rules["words"]["visibility"])
        drawn, ruled = self._constants(items, staged, setup, uvs, count)
        self.instanced = None
        self.computed: list[bool] | None = None
        self.unbuilt = unbuilt(items, staged, playback, tables) + [
            f"{name}: {reason}" for name, reason in staged.rules["bound"]["items"].items() if name in setup["bound"]]
        self.unbuilt += [rules["launched"]] if flattened and setup["launcher"] is not None else []
        if self.unbuilt:
            return
        self.options = options = playback["options"] | rules["options"]
        self.flags = {name: (any(items[item][member] for item, member in rule["any"] if item in items)
                             or any(slot in items[item]["solvers"] and bool(items[item]["solvers"][slot]["tokens"])
                                    for item, slot in rule["solved"] if item in items))
                      and not any(items[item][member] for item, member in rule["none"] if item in items)
                      for name, rule in rules["flags"].items()}
        typed = any(name in items for name in playback["draws"]["typed"])
        held = {name: None for name in rules["always"]} | {name: fields for name, fields in items.items()
                                                           if name not in skipped}
        steps = {"type" if name in rules["types"] else name: (rules["steps"].get(name) or rules["types"][name], name,
                                                              fields) for name, fields in held.items()}
        steps |= {name: (rule, name, None) for name, rule in rules["engine"].items() if name != "type" or not typed}
        self.keys, self.present, self.order = list(steps), set(items), list(items)
        self.life = any(rules["types"][name].get("life", False) for name in items if name in rules["types"])
        self.grouped = any(rules["types"][name]["model"] == "grouped" for name in items if name in rules["types"])
        step, gate = rules["held_start"]["step"], rules["held_start"]["gate"]
        self.leads = {step, gate} <= self.present and self.order.index(step) < self.order.index(gate)
        parent = next((name for name in self.order if rules["steps"].get(name, {}).get("model") == "parent"), None)
        self.composing = set() if parent is None else set(self.order[:self.order.index(parent) + 1])
        self.mirror, self.partners = staged.mirror, staged.partners if staged.mirror else {}
        self.named = {at: staged.partners.get(name, name) if staged.mirror else name
                      for at, (rule, _, fields) in enumerate(steps.values()) if (name := self.joint_of(rule, fields))}
        self.named |= {(at, point): staged.partners.get(name, name) if staged.mirror else name
                       for at, (rule, _, fields) in enumerate(steps.values())
                       for point, name in enumerate(self.points_of(rule, fields)) if name}
        self.owned = {entry["owner"]: name for name, entry in passes(playback["formula"]).items() if name in items}
        driven = set(self.owned)
        plans = [self.planned(key, *step, steps, staged, self.flags | options, driven) for key, step in steps.items()]
        self.instances |= {name: Instance(*members({"members": keys}, items[name], zeros(staged.version, name),
                                                   staged.parameters), staged.parameters)
                           for part in (drawn, "vs") if word_passes(ruled[part]["driving"], {}, self.words)
                           for name, keys in ruled[part]["driven"].items() if name in driven & items.keys()}
        self.helds = [None if (kept := self.instances.get(name)) is None else kept.held
                      for _, name, _ in steps.values()]
        self.exported = [(self.keys.index(key), self.instances[name].held) for key, (rule, name, _) in steps.items()
                         if "exported" in rule]
        self.yields = [(self.keys.index(key), self.instances[rule["needs"]], tuple(map(tuple, rule["lanes"])),
                        (later := self.owned.get(rule["needs"])) is not None
                        and self.order.index(later) > self.order.index(name))
                       for key, (rule, name, _) in steps.items()
                       if "lanes" in rule and rule["needs"] in self.instances]
        lists = ([self.keys.index(key) for name in items
                  if (key := "type" if name in rules["types"] else name) in steps],
                 [self.keys.index(name) for name in rules["early"] if name in steps],
                 [self.keys.index(name) for name, *gate in rules["order"]
                  if name in steps and all((options | steps[name][0].get("options", {}))[option] == value
                                           for option, value in gate)],
                 [self.keys.index(name) for name in rules["after"] if name in steps],
                 *([self.keys.index(name) for name in rules["prestart"][part] if name in steps]
                   for part in ("first", "later")))
        self.projects = any(rule["model"] == "project" for rule, _, _ in steps.values())
        self.engine = fastparticles.Motion(plans, lists, self.keys.index("type") if "type" in steps else -1,
                                           rules["constants"], rules["doubles"], count, EfxFormatError, flattened)
        self.engine.ground(staged.world, staged.solid)
        vertex = rules["vertex"]
        self.columns, self.stride, self.headers = columns(
            self.constant.items, self.words, state | rules["words"]["inputs"], self.keys, vertex) if word_passes(
            vertex["families"], {}, self.words) else ([], 0, b"\xff" * 32)
        self.unported, self.worded = unported(items, vertex), vertex["words"] in items
        self.cutting = word_passes(vertex["cutting"], {}, self.words)

    def _constants(self, items: dict[str, dict], staged, setup: dict, uvs, count: int) -> tuple[str, dict]:
        rules = self.rules
        drawn = next((part for part in rules["drawn_constants"]
                      if word_passes(rules[part]["driving"], {}, self.words)), "constant")
        inputs = rules["words"]["inputs"] | mesh_inputs(items, staged.resources, rules["words"]["mesh_material"]) | {
            rules["words"]["capacity"]: count} | {key: int(setup["loaded"][f"{item}/{name}"])
                                                   for key, (item, name) in rules["words"]["loaded"].items()
                                                   if item in items}
        inputs |= texture_inputs(uvs, self.words, staged.device, rules["words"]["texture"])
        overlay = rules["words"]["overlay"]
        inputs |= {key: setup["rooted"][overlay["item"]][value] if isinstance(value, str) else value
                   for key, value in overlay["inputs"].items()} if overlay["item"] in setup["rooted"] else {}
        ruled = {part: rules[rules[part]["over"]] | rules[part] if "over" in rules[part] else rules[part]
                 for part in (drawn, "material", "vs")}
        flats = {name: flat(fields, {}, staged.version)[0] if rules["types"].get(name, {}).get("nested") else fields
                 for name, fields in items.items()}
        self.constant, self.material, self.vs = (Constant(flats, self.words, inputs, ruled[part], rules["steps"], uvs,
                                                          staged.parameters) for part in (drawn, "material", "vs"))
        self.tint = Constant(items, self.words, inputs, rules["mesh_tint"], rules["steps"], uvs,
                             staged.parameters) if drawn == "mesh_constant" else None
        return drawn, ruled

    def planned(self, key: str, rule: dict, name: str, fields: dict | None, steps: dict, staged, named: dict,
                driven: set) -> tuple:
        zero = None if fields is None else zeros(staged.version, name)
        if fields is not None and rule.get("nested"):
            fields, zero = flat(fields, zero, staged.version)
        values, words = ({}, {}) if fields is None else members(rule, fields, zero, staged.parameters)
        held = (key, rule, name, fields, zero, values, words, steps, staged, named)
        extras = next((found for part in (self._placed, self._forced, self._dressed)
                       if (found := part(*held)) is not None), {})
        if fields is not None and (key == "type" or name in driven):
            self.instances[name] = Instance(values, words, staged.parameters)
        return rule["model"], rule.get("salt", 0), None if fields is None else values, extras

    def _placed(self, key: str, rule: dict, name: str, fields: dict | None, zero, values: dict, words: dict,
                steps: dict, staged, named: dict) -> dict | None:
        if rule["model"] == "transform":
            extras = {"slow": (bool(words) or any(item in steps for item in rule["slow"]),),
                      "builds": (bool(words) and rule["expression"] not in steps,),
                      "found": tuple(int((key, side) in words and words[key, side] in staged.parameters)
                                     for key in ("position", "rotation", "scale") for side in range(3))}
        elif rule["model"] == "velocity":
            extras = {"condition": (named[rule["condition"]],), "shape": (self.keys.index(rule["shape"]),),
                      "unturned": (named[rule["unturned"]],)}
        elif rule["model"] == "transform2d":
            extras = {"slow": (any(item in steps for item in rule["slow"]),)}
        elif rule["model"] in ("modifier", "reform", "modifier2d", "reform2d"):
            if rule["transform"] not in steps:
                raise EfxFormatError(f"a {name} without a {rule['transform']} makes the game read a null pointer")
            extras = {"transform": (self.keys.index(rule["transform"]),)} | (
                {"builds": (not any(item in steps for item in rule["deferred"]),)}
                if rule["model"] in ("modifier", "modifier2d") else {"degrees": self.degrees})
        elif rule["model"] == "parent":
            extras = {"infinite": tuple(rule["endless"]), "started": (self.started,),
                      "spawn": (self.keys.index(rule["spawn"]) if rule["spawn"] in steps else -1,)}
        elif rule["model"] == "launch":
            extras = {key: (bool(self.present.intersection(rule[key])),) for key in ("deep", "oriented")}
        elif rule["model"] == "layout":
            life = self.constant.items.get(rule["life"]["item"])
            extras = {key: tuple(F(row[lane]) for row in fields.get(name) or () for lane in row)
                      for key, name in rule["rows"].items()} | {
                "keeps": (life is not None and life[rule["life"]["kind"]] & 3 == rule["life"]["hold"],),
                "counts": tuple(row["value"] for row in fields.get(rule["counts"]) or ()),
                "family": (next((name for name, test in rule["families"] if word_passes(test, {}, self.words)), ""),)}
        elif rule["model"] in ("collider", "flow"):
            extras = {key: (value,) for key, value in rule["constants"].items()}
        elif rule["model"] == "point_cloud":
            extras = {"legacy": (named[rule["legacy"]],)}
        elif rule["model"] == "collide":
            extras = {key: (value,) for key, value in rule["constants"].items()} | {
                "kind": (next((kind for item, kind in rule["kinds"].items() if item in self.present), 0),)}
        elif rule["model"] == "project":
            extras = {key: (value,) for key, value in rule["constants"].items()} | {
                "writes": (named[rule["legacy"]] or bool(self.present.intersection(rule["written"])),),
                "legacy": (named[rule["legacy"]],)}
        elif rule["model"] == "mesh":
            extras = {key: (value,) for key, value in rule["constants"].items()} | {
                key: (self.keys.index(rule[key]) if rule[key] in steps else -1,) for key in ("orbit", "path")}
        elif rule["model"] == "shape" and fields is not None:
            shape = rule["shapes"].get(str(values["kind"][0]))
            pairs = ([] if shape is None else [resolved(fields, zero, held, staged.parameters)[0]
                                               for held in rule["extension"][shape]] if values["extended"][0]
                     else rule["plain"][shape])
            extras = ({"shape": (shape,)} | {key: (value,) for key, value in rule["constants"].items()}
                      | {side: tuple(map(F, pair)) for side, pair in zip(("first", "second"), pairs)})
        elif rule["model"] == "polygon":
            extras = {key: (value,) for key, value in rule["constants"].items()} | {
                key: (named[rule[key]],) for key in ("local", "legacy", "ignoring")} | {
                key: (self.keys.index(rule[key]) if rule[key] in steps else -1,) for key in ("orbit", "path")} | {
                "constrains": (rule["constrain"] is not None and bool(fields[rule["constrain"]]),)}
        else:
            return None
        return extras

    def _forced(self, key: str, rule: dict, name: str, fields: dict | None, zero, values: dict, words: dict,
                steps: dict, staged, named: dict) -> dict | None:
        if rule["model"] == "noise":
            extras = {"hides": (named[rule["hide"]],)}
        elif rule["model"] == "mechanics":
            extras = {"launched": (steps[rule["velocity"]][2] is not None,), "hides": (named[rule["hide"]],),
                      "regist": (named[rule["regist"]],), "wind": (self.keys.index(rule["wind"]),)} | {
                key: (self.keys.index(rule[key]) if rule[key] in steps else -1,) for key in ("orbit", "attractor")}
        elif rule["model"] == "vanish":
            extras = {"lagged": (name in self.owned and self.order.index(self.owned[name]) > self.order.index(name),),
                      "joint": (bool(fields[rule["joint"]]),)}
        elif rule["model"] == "formula":
            programs, fixed = self.programmed(rule, fields)
            self.formulas[name] = (self.keys.index(key), fixed, rule["slots"])
            extras = {"formulas": programs, "turned": (named[rule["turned"]],), "degrees": tuple(rule["degrees"]),
                      "hash": tuple(rule["hash"]), "epsilon": (rule["epsilon"],)}
        elif rule["model"] == "pt_velocity":
            extras = {"clipped": (rule["clip"] in steps,)} | {
                key: (value,) for key, value in rule["constants"].items()}
        elif rule["model"] == "attractor":
            extras = {"joint": (bool(fields[rule["joint"]]),),
                      "path": (self.keys.index(rule["path"]) if rule["path"] in steps else -1,),
                      "lagged": (name in self.owned and self.order.index(self.owned[name]) > self.order.index(name),)}
        elif rule["model"] == "scale":
            extras = {"legacy": (named[rule["legacy"]],)}
        elif rule["model"] == "offsets":
            extras = {"clipped": (rule["clip"] in steps,)}
        elif rule["model"] == "local_orbit":
            extras = {"hides": (named[rule["hide"]],)} | {
                key: (self.keys.index(rule[key]) if rule[key] in steps else -1,) for key in ("orbit", "path")}
        elif rule["model"] == "orbit":
            extras = {"hides": (named[rule["hide"]],), "skipped": (bool(self.present.intersection(rule["skip"])),),
                      "wrap": tuple(rule["wrap"])}
        elif rule["model"] == "pt_orbit":
            extras = {"orbit": (self.keys.index(rule["orbit"]) if rule["orbit"] in steps else -1,)}
        elif rule["model"] in ("shape2d", "velocity2d", "orbit2d", "pt_orbit2d", "mechanics2d", "billboard2d"):
            extras = {key: tuple(value) if isinstance(value, list) else (value,)
                      for key, value in rule["constants"].items()} | {
                key: (self.keys.index(rule[key]) if rule[key] in steps else -1,) for key in rule["links"]}
        elif rule["model"] == "scroll":
            extras = {"skipped": (bool(self.present.intersection(rule["skip"])),), "bounds": tuple(rule["bounds"])}
        else:
            return None
        return extras

    def _dressed(self, key: str, rule: dict, name: str, fields: dict | None, zero, values: dict, words: dict,
                 steps: dict, staged, named: dict) -> dict | None:
        if rule["model"] == "texture":
            self.units = [staged.uvs(fields[path]) if staged.uvs is not None and fields[path] else None
                          for path in rule["files"]]
            extras = {"legacy": (named[rule["legacy"]],), "skipped": (word_passes(rule["skip"], {}, self.words),),
                      "none": tuple(rule["none"])} | layers(self.units)
        elif rule["model"] == "fluid":
            extras = {"none": tuple(rule["none"])} | {key: (value,) for key, value in rule["constants"].items()} | (
                layers([staged.uvs(fields[path]) if staged.uvs is not None and fields[path] else None
                        for path in rule["files"]])) | {
                key: (word_passes(test, {}, self.words),) for key, test in rule["gates"].items()} | {
                "children": tuple(fields["children"])}
            self.instances[name] = Instance(rule["exported"], {}, staged.parameters)
            self.rect = rule["rect"] if extras["running"][0] else None
            self.fluid = FluidRecord(gpu_rules(staged.version)["fluid"], fields, staged.uvs, self.keys.index(key),
                                     self.words.field("kind"))
        elif rule["model"] == "fluid_source":
            extras = {key: (value,) for key, value in rule["constants"].items()}
            self.source = self.keys.index(key)
        elif rule["model"] == "fluid_particles":
            family = next((name for name, test in rule["families"] if word_passes(test, {}, self.words)), "")
            extras = {key: (int(held == family and self.constant.items[item][member]),)
                      for key, (held, item, member) in rule["frames"].items()} | {
                "family": (family,), "targets": (any(self.constant.inputs[name] for name in rule["targets"]),)}
            self.fluid = FluidParticles(gpu_rules(staged.version)["fluid"], fields)
            self.rect = rule["rect"] if family else None
        elif rule["model"] == "recolor":
            extras = {"locked": (rule["clip"] in steps,)}
        elif rule["model"] == "delay":
            extras = {"bit": (rule["bit"],)}
        elif rule["model"] == "path":
            extras = {"points": tuple(point[part] for point in fields[rule["points"]] for part in rule["point"]),
                      "hides": (named[rule["hide"]],), "up": tuple(rule["up"])} | {
                key: (value,) for key, value in rule["constants"].items()}
        elif "tracks" in rule:
            keyed = {track["name"]: track["keys"] for track in fields["clip"]}
            extras = {"needs": (self.keys.index("type" if rule["needs"] in self.rules["types"] else rule["needs"]),),
                      "degrees": tuple(rule.get("degrees", ())),
                      "builds": (rule.get("expression") not in steps,)} | {
                key: (value,) for key, value in rule.get("constants", {}).items()} | {
                lane: tuple(value for key in keyed.get(track, ()) for value in (
                    key["frame"], key["interpolatorType"], key["value"],
                    *(key.get(handle, 0.0) for handle in ("startX", "startY", "endX", "endY"))))
                for lane, track in rule["tracks"].items()}
        elif rule["model"] in ("ribbon_follow", "ribbon_chain", "trail", "trail_material", "grouped"):
            extras = {key: (value,) for key, value in rule["constants"].items()}
        elif rule["model"] == "ribbon_fixend":
            extras = {"marked": (word_passes(rule["marked"], {}, self.words),)}
        elif rule["model"] == "lightning_expensive":
            extras = {key: tuple(value) if isinstance(value, list) else (value,)
                      for key, value in rule["constants"].items()} | {
                "orbit": (self.keys.index(rule["orbit"]) if rule["orbit"] in steps else -1,)}
        elif rule["model"] in ("lightning", "ribbon_strain"):
            extras = {key: tuple(value) if isinstance(value, list) else (value,)
                      for key, value in rule["constants"].items()} | self.embedded(rule["initial"], fields, zero,
                                                                                  staged)
            if "squared" in rule:
                extras["squared"] = (named[rule["squared"]],)
        elif rule["model"] == "mixer":
            extras = {"colors": tuple(fields[rule["list"]])}
        elif rule["model"] in ("assign", "destination"):
            extras = {key: () if (table := self.tables.get((name, field))) is None else (
                len(table.rows), table.columns, *(value for row in table.rows for value in row))
                for key, field in rule["tables"].items()} | {
                key: (value,) for key, value in rule.get("constants", {}).items()}
        else:
            return None
        return extras

    def joint_of(self, rule: dict, fields: dict | None) -> str:
        if fields is None or "joint" not in rule:
            return ""
        return (flat(fields, {}, self.version)[0] if rule.get("nested") else fields)[rule["joint"]]

    def embedded(self, initial: dict, fields: dict, zero: dict, staged) -> dict:
        held = members(initial, fields, zero, staged.parameters)[0]
        like = self.rules["steps"][initial["like"]]
        shape = like["shapes"].get(str(held["kind"][0]))
        held = {key: (value,) for key, value in initial["fixed"].items()} | held | members(
            {"members": initial["kinds"].get(shape, {})}, fields, zero, staged.parameters)[0]
        pairs = (() if shape is None else like["plain"][shape] if not held["extended"][0] else
                 [resolved(fields, zero, initial["prefix"] + part, staged.parameters)[0]
                  for part in like["extension"][shape]])
        return {"initial": held, "shape": (shape,)} | {side: tuple(map(F, pair))
                                                      for side, pair in zip(("first", "second"), pairs)} | {
            key: (value,) for key, value in like["constants"].items()}

    def programmed(self, rule: dict, fields: dict) -> tuple[tuple, list]:
        formula = self.readings.rules
        kinds, ids = formula["tokens"], formula["identifiers"]
        names = {name_hash(name): role for name, role in formula["variables"].items()}
        programs, fixed = [], []
        for slot in rule["slots"]:
            solver = fields["solvers"].get(slot)
            if solver is None or not solver["tokens"] or solver["solverType"]:
                programs.append(None)
                continue
            Solver(solver, formula)
            entries = solver["variables"]
            roles = [1 if entry["identifier"] == ids["constant"] else rule["roles"].get(names.get(entry["hashID"]), 0)
                     if entry["identifier"] == ids["override"] else 0 for entry in entries]
            fixed += [Variable(entry["hashID"], entry["identifier"], F(0)) for entry, role in zip(entries, roles)
                      if not role]
            places = {entry["hashID"]: at for at, entry in enumerate(entries)}
            tokens = tuple(float(F(token["value"])) if kinds[token["type"]] == "constant" else places[token["value"]]
                           if kinds[token["type"]] == "variable" else formula["calls"][kinds[token["type"]]][
                               token["value"]] for token in solver["tokens"])
            programs.append((fields[slot], tokens, tuple((role, float(F(entry["value"])))
                                                         for entry, role in zip(entries, roles))))
        return tuple(programs), fixed

    def yielded(self) -> None:
        for index, instance, lanes, after in self.yields:
            self.helds[index] = tuple((2 if after else 1) if lane in instance.written
                                      else int(lane[:2] in instance.found) for lane in lanes)

    def compose(self, first: bool, frames: int, delta, full: bool, ending: bool, seed: int, owner, joints) -> None:
        self.yielded()
        spawn = self.spawn
        self.engine.compose(first, frames, delta, full, ending, self.helds, 0 if spawn is None else spawn.count,
                            spawn is not None and bool(spawn.loop) and not spawn.revival_wait, seed, self.seeds.state,
                            self.camera, owner, self.found(joints), self.mirror)

    @staticmethod
    def points_of(rule: dict, fields: dict | None) -> list[str]:
        held = rule.get("joints")
        if fields is None or held is None or fields[rule["members"][held["when"][0]]] != held["when"][1]:
            return []
        return [point[held["name"]] for point in fields[rule["points"]]]

    def found(self, joints) -> dict:
        return {} if joints is None else {at: joints.get(name) for at, name in self.named.items()}

    def update(self) -> None:
        self.yielded()
        for index, fixed, _ in self.formulas.values():
            for variable in fixed:
                self.readings.refresh(variable, False)
            self.helds[index] = (self.readings.source.wide, float(self.readings.start),
                                 *(float(variable.value) for variable in fixed))
        count = self.engine.update(self.helds)
        for index, held in self.exported:
            held.update(self.engine.instance(index))
        if self.spawn is not None:
            self.spawn.count = count

    def begin(self, owner, joints) -> None:
        self.engine.begin(owner, self.found(joints), self.mirror)

    def run(self, slot: int, particle, start: bool, first: bool, frames: int, delta, ahead: int | None,
            parted: bool, halt: str | None, aged: int | None) -> int:
        stop = self.keys.index("type") if parted else -1 if halt is None else self.keys.index(halt)
        return self.engine.run(slot, particle.serial, start, first, frames, delta, ahead, stop, particle.ratio,
                               particle.hold, particle.state, particle.alpha if self.life else 0, self.seeds.seed,
                               self.seeds.state, particle.held, aged)

    def prime(self, slot: int, particle, first: bool, frames: int, delta) -> None:
        self.engine.prime(slot, particle.serial, first, frames, delta, self.seeds.seed, self.seeds.state)

    def project(self, slot: int, counter: int) -> int:
        return self.engine.project(slot, counter, self.seeds.seed, self.seeds.state)

    def end(self, slot: int) -> None:
        self.engine.end(slot)

    def group(self, groups, particles: list) -> None:
        none = (0,) * len(particles)
        self.engine.group(1 if groups is None else groups.size,
                          tuple(particle.state << 1 | particle.alive for particle in particles),
                          none if groups is None else tuple(groups.sums),
                          none if groups is None else tuple(groups.index))

    def rest(self, slot: int, frames: int, delta, pending: bool) -> None:
        self.engine.rest(slot, frames, delta, pending)

    def released(self, slot: int) -> bool:
        return self.engine.released(slot)

    def restart(self, slot: int, clear: bool = False) -> bool:
        return self.engine.restart(slot, clear)

    def hits(self, item: str) -> tuple:
        return self.engine.hits(self.keys.index(item))

    def length(self, item: str) -> float:
        return self.engine.length(self.keys.index(item))

    def vertices(self, slots: list[int], alphas: list[int], sequence, every: bool = False) -> bytes:
        tail = sequence.tail(slots, self.cutting) if self.worded else None
        if tail is not None and self.rect is not None:
            tail = ([self.rect] * len(slots), *tail[1:])
        uv = b"" if tail is None else uv_words(tail)
        return self.engine.vertices(slots, alphas, self.columns, self.stride, uv, every)
