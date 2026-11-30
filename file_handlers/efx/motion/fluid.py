"""See docs/internals/efx-motion.md, Fluid simulation."""

from __future__ import annotations

import struct

lazy import fastparticles
lazy import numpy as np

lazy from file_handlers.mmtr.material_preview import (
    _UAV_DIMENSIONS, RANGE_CBV, RANGE_SAMPLER, RANGE_SRV, RANGE_UAV, SHADER_VISIBILITY)
lazy from file_handlers.mmtr.resident import BUFFER, TEXTURE_2D, UNORDERED_ACCESS
lazy from file_handlers.mmtr.sampler_states import state_from_dict

F = np.float32

class FluidPlan:
    def __init__(self, rules: dict, programs: dict[str, frozenset[str]]):
        self.rules, self.programs = rules, programs
        self.store, self.caches, self.plan = {}, {}, []
        self.slots = {name: name for name in rules["sets"]}

    def reset(self) -> None:
        self.caches.clear()

    def resource(self, source: str, externals: dict[str, str]) -> str:
        kind, _, name = source.partition(":")
        if kind in ("cb", "list") or not name and "." not in source:
            return source
        if kind == "ext":
            return externals[name] if name in externals else self.resource(self.rules["fallback"], externals)
        base, _, view = source.partition(".")
        outside = self.rules["externals"].get(base)
        return f"{externals[outside]}.{view}" if outside in externals else f"{self.slots[base]}.{view}"

    def bound(self, rule: dict, pipeline: str, externals: dict[str, str]) -> dict[str, str]:
        self.store |= {name: self.resource(source, externals) for name, source in rule["bind"].items()}
        return {name: self.store[name] for name in sorted(self.programs[pipeline]) if name in self.store}

    def run(self, name: str, pipeline: str, externals: dict, groups: tuple, cache: str | None = None) -> None:
        rule = self.rules["passes"][name]
        cache = rule.get("cache") if cache is None else cache
        if cache is None or rule.get("made") or cache not in self.caches:
            table = self.bound(rule, pipeline, externals)
            if cache is not None:
                self.caches[cache] = table
        else:
            table = self.caches[cache]
        self.plan.append((pipeline, table, groups))

    def given(self, args: dict, given: dict[str, dict]) -> None:
        rect = tuple(self.rules["rect"])
        if (held := given.get("potential")) is not None:
            args["turbulence_size"] = held["size"]
            args["turbulence_rect"], args["turbulence_uv"] = (held["rect"], held["uv"]) if held["flag"] else (rect, 1.0)
        if (held := given.get("source")) is not None:
            args["source_size"], args["source_rect"] = held["size"], held["rect"] if held["flag"] else rect
        if (held := given.get("mask")) is not None:
            args["mask_rect"], args["mask_uv"] = held["rect"] if held["flag"] else rect, held["uv"]
        if (held := given.get("target")) is not None:
            args["target_rect"] = held["rect"] if held["flag"] else rect
        args |= {key: int(name in given) for key, name in (("mask_present", "mask"),
                                                           ("source_velocity_present", "velocity_source"),
                                                           ("obstacle_present", "obstacle"))}

    def swap(self, first: str, second: str) -> None:
        self.slots[first], self.slots[second] = self.slots[second], self.slots[first]

    def step(self, flags: dict, iterations: int, externals: dict[str, str], sizes: dict[str, tuple]) -> list:
        passes, self.plan = self.rules["passes"], []
        groups = {key: tuple((side + (side & 7)) >> 3 for side in size) + (1,) for key, size in sizes.items()}
        four = int(flags["four"] and "density" in externals)
        if flags["wsd"] or flags["wsv"]:
            self.store[self.rules["constants"]["ext"]] = "cb:ext"
        for at in range(iterations):
            wsd, wsv, held = int(flags["wsd"] and not at), int(flags["wsv"] and not at), int(flags["obstacle"])
            for name in ("element_first", "element_second", "element_third") if flags["element"] else (
                    "element_only",):
                self.run(name, passes[name]["pipelines"][four][wsd], externals, groups["visual"])
            for name in ("advection", "backstep", "maccormack") if flags["velocity"] else ("velocity_only",):
                self.run(name, passes[name]["pipelines"], externals, groups["grid"])
            if self.rules["swirl"] < flags["swirl"]:
                self.run("rotation", passes["rotation"]["pipelines"], externals, groups["grid"])
            self.run("obstacle", passes["obstacle"]["pipelines"], externals, groups["grid"])
            rule = passes["emit"]
            self.run("emit", rule["pipelines"]["continuous"] if flags["continuous"] else
                     rule["pipelines"]["plain"][four][wsd], externals, groups["visual"])
            self.swap(*rule["swap"])
            if "alpha" in externals:
                self.run("info", passes["info"]["pipelines"], externals, groups["grid"])
            self.run("divergence", passes["divergence"]["pipelines"][held], externals, groups["grid"])
            self.pressure(passes["pressure"], passes["pressure"]["pipelines"][held], flags, externals, groups["grid"])
            rule = passes["projection"]
            self.run("projection", rule["pipelines"][held][wsv], externals, groups["grid"], rule["caches"][wsv])
        if flags["wsv"] and flags["offset"]:
            self.run("translate", passes["translate"]["pipelines"], externals, groups["grid"])
        return self.plan

    def pressure(self, rule: dict, pipeline: str, flags: dict, externals: dict, groups: tuple) -> None:
        first, second = rule["caches"]
        if first not in self.caches or second not in self.caches:
            self.caches[first] = self.bound(rule, pipeline, externals)
            self.swap(*rule["swap"])
            self.caches[second] = self.bound(rule, pipeline, externals)
            self.swap(*rule["swap"])
        for _ in range(flags["jacobi"] + 1 >> 1 if flags["jacobi"] > 0 else 0):
            self.plan += [(pipeline, self.caches[first], groups), (pipeline, self.caches[second], groups)]


def constants(rule: dict, args: dict, dt: float, plane: tuple, motion: tuple, offset: tuple,
              counts: tuple) -> dict[str, bytes]:
    words = np.zeros(rule["size"], np.uint32)
    values, cell = words.view(np.float32), F(args["cell"])
    width, height, scale = args["width"], args["height"], args["scale"]
    values[rule["grid"]:rule["grid"] + 4] = F(width), F(height), F(np.int32(scale * width)), F(np.int32(scale * height))
    values[rule["world"]:rule["world"] + 4] = (F(width) * cell, F(height) * cell, cell,
                                               np.sqrt(cell * cell + cell * cell))
    for name, at in rule["floats"].items():
        values[at] = F(args[name])
    values[rule["dt"]], values[rule["limit"][0]] = F(dt), F(args["limit"] if args["limited"] else rule["limit"][1])
    for name, at in rule["rects"].items():
        values[at:at + 4] = [F(value) for value in args[name]]
    for name, at in rule["pairs"].items():
        words[at:at + 2] = args[name]
    words[rule["flags"][0]] = sum(args[name] << bit for bit, name in enumerate(rule["flags"][1]))
    words[rule["debug"]:rule["debug"] + 4] = args["debug"]
    physics = struct.pack("<4f", *(F(args[name]) for name in ("swirl", "gravity", "dissipation", "temperature")))
    ext = struct.pack("<2f2i", F(scale), F(scale), *offset)
    capacity = (args["emitter_capacity"], args["sphere_capacity"], args["pressure_capacity"])
    obstacle = struct.pack("<32f3if4f", *plane, *(min(held, most) for held, most in zip(counts, capacity)),
                           F(args["restore"]), *(F(value) / cell for value in motion))
    return {"settings": words.tobytes(), "physics": physics, "ext": ext, "obstacle": obstacle}



def simulator(rule: dict, fields: dict) -> dict:
    def read(parts: list):
        held = [fields[part] if isinstance(part, str) else fields[part[0]][part[1]] for part in parts]
        return held[0] if len(held) == 1 else tuple(held)
    args = rule["values"] | {name: read(parts) for name, parts in rule["fields"].items()}
    name, least = rule["limit"]
    limited = not fields[name] < least
    return args | {"limited": int(limited), "limit": fields[name] if limited else args["limit"]}


def ramp(rule: dict, keys: list) -> bytes:
    if not keys:
        return bytes([255]) * 4 * rule["width"]
    out = []
    for at in range(rule["width"]):
        place = F(at) * F(rule["step"])
        found = next((index for index, key in enumerate(keys) if place < F(key["position"])), len(keys))
        first, second = keys[max(found, 1) - 1], keys[min(found, len(keys) - 1)]
        span = F(second["position"]) - F(first["position"])
        part = F(0) if span < F(rule["least"]) else (place - F(first["position"])) / span
        out += [int(F(first[name]) * (F(1) - part) + part * F(second[name])) & 0xFF for name in rule["channels"]]
    return bytes(out)


class FluidRecord:
    def __init__(self, rules: dict, fields: dict, uvs, index: int, kind: int):
        self.rules, self.index, self.kind, self.args = rules, index, kind, simulator(rules["simulator"], fields)
        self.files = {name: (uvs(fields[path]) if uvs is not None and fields[path] else None, rect, pattern,
                             None if uv is None else fields[uv])
                      for name, (path, rect, pattern, uv) in rules["simulator"]["files"].items()}
        self.inputs, self.pending = [], True
        draw, held = rules["draw"], rules["ramp"]
        self.colour, self.ramp = fields[draw["colour"]], ramp(held, fields[held["keys"]]) if fields[draw["ramp"]] \
            else None
        self.projection = uvs(fields[draw["projection"]]) if uvs is not None and fields[draw["projection"]] else None
        self.blurred = fields[draw["blur"][0]] > draw["blur"][1]

    def bound(self, words: dict, textures: tuple) -> tuple[tuple, tuple]:
        draw, uvs = self.rules["draw"], self.projection
        names, default, (word, low) = draw["names"], draw["default"], draw["sequence"]
        sequences = [] if uvs is None else uvs.sequences
        patterns = sequences[min(words[word] >> low & 0xFF, len(sequences) - 1)].patterns if sequences else []
        made = {names["density"]: "density"} if names["density"] not in dict(textures) else {}
        made |= {names["colour"]: "ramp"} if self.ramp is not None else {}
        made |= {names["velocity"]: "velocity"} if uvs is not None or self.blurred else {}
        made |= {names["alpha"]: "alpha"} if self.args["alpha"] else {}
        files = {names["colour"]: self.colour or default, names["projection"]: patterns and uvs.textures[
            patterns[0].texture_index].path or default} | dict.fromkeys((names["velocity"], names["alpha"]), default)
        return tuple((name, path) for name, path in files.items() if name not in made), tuple(made.items())

    def record(self, engine, rows: bytes, camera: tuple, stepped: bool) -> None:
        steps, scale, reset = engine.held(0, self.index)[:3]
        self.pending |= stepped and bool(reset)
        if not engine.fluid(self.index, self.kind):
            return
        cell, frame, view, motion, emitters = engine.fluid_dispatch(self.index, self.kind, rows, *camera)
        shown, files = engine.instance(self.index), {}
        for name, (uvs, rect, pattern, uv) in self.files.items():
            sequences = [] if uvs is None else uvs.sequences
            first, second = (int(value) for value in shown["patterns"][2 * pattern:2 * pattern + 2])
            patterns = sequences[min(first, len(sequences) - 1)].patterns if sequences else []
            held = patterns[min(second, len(patterns) - 1)] if patterns else None
            if held is not None and uvs.textures[held.texture_index].path:
                files[name] = uvs.textures[held.texture_index].path, shown[rect], uv
        self.inputs.append((self.pending, steps + (steps == 0),
                            struct.unpack("<f", struct.pack("<I", scale))[0] if steps else self.rules["idle"], cell,
                            fastparticles.fluid_plane(frame, view, 0.0, 0.0, self.kind in self.rules["billboards"]),
                            motion, emitters, files))
        self.pending = False


class FluidParticles:
    def __init__(self, rules: dict, fields: dict):
        draw, held, particles = rules["draw"], rules["ramp"], rules["particles"]
        width, height, scale = (fields[name] for name in particles["size"])
        self.rules, self.inputs, self.colour = rules, (), fields[draw["colour"]]
        self.ramp = ramp(held, fields[held["keys"]]) if fields[draw["ramp"]] else None
        self.zero = rules["attribute"]["density"][0], width * scale, height * scale, particles["texel"]

    def bound(self, words: dict, textures: tuple) -> tuple[tuple, tuple]:
        names, default = self.rules["draw"]["names"], self.rules["draw"]["default"]
        made = {names["density"]: "zero"} if names["density"] not in dict(textures) else {}
        made |= {names["colour"]: "ramp"} if self.ramp is not None else {}
        files = {names["colour"]: self.colour or default} | dict.fromkeys(
            (names["projection"], names["velocity"], names["alpha"]), default)
        return tuple((name, path) for name, path in files.items() if name not in made), tuple(made.items())


class FluidRun:
    def __init__(self, scene, programs, rules: dict, args: dict, view, engine):
        self.scene, self.programs, self.rules, self.initial, self.view, self.engine = (
            scene, programs, rules, args, view, engine)
        self.plan = FluidPlan(rules, {name: frozenset(resource.name for resource in programs.get(
            rules["target"], rules["pack"], name)[1].resources) for name in rules["pipelines"]})
        width, height, scale = args["width"], args["height"], args["scale"]
        self.sizes = {"grid": (width, height), "visual": (width * scale, height * scale)}
        forms = rules["formats"]
        made = {name: (forms[2 * args["four"] if form is None else form], size)
                for name, (size, form) in rules["sets"].items()} | {
            name: (form, size) for name, (form, size, *gate) in rules["attribute"].items()
            if all(args[key] for key in gate)}
        self.textures = {name: (form, scene.texture(form, *self.sizes[size], 1, 1, TEXTURE_2D, UNORDERED_ACCESS, None))
                         for name, (form, size) in made.items()}
        self.sampler = state_from_dict(rules["sampler"]).descriptor()
        self.steps, self.spent, self.buffers = [], [], {}
        self.restart()

    def restart(self) -> None:
        self.plan, self.args = FluidPlan(self.rules, self.plan.programs), dict(self.initial)

    def held(self, data: bytes, packing: int) -> int:
        self.spent.append(self.scene.buffer(data, 0, packing))
        return self.spent[-1]

    def clear(self, clears: list) -> None:
        for programs, bindings, targets, size in clears:
            name = programs if isinstance(programs, str) else programs[self.args["four"]]
            for target in targets:
                self.dispatch(name, dict.fromkeys(bindings, target), (*(side + 7 >> 3 for side in self.sizes[size]), 1))

    def update(self, inputs: tuple, clock: dict) -> None:
        reset, iterations, dt, cell, plane, motion, emitters, files = inputs
        rules, args = self.rules, self.args
        args["cell"] = cell
        if reset:
            self.plan.reset()
            self.clear(rules["clears"])
            self.clear(rules["resets"])
        if dt < rules["least"]:
            return
        given = {}
        for name, (path, rect, uv) in files.items():
            if (held := self.view(path)) is not None:
                form, texture, size = held
                self.textures[name] = form, texture
                given[name] = {"flag": True, "rect": rect, "uv": uv,
                               "size": struct.unpack("<2I", struct.pack("<2f", *size))}
        self.plan.given(args, given)
        lists = {name: emitters if name == "emitters" else b"" for name in rules["lists"]}
        blocks = constants(rules["block"], args, dt, plane, motion, (0, 0), tuple(
            len(lists[name]) // stride for name, (_binding, stride, _most) in rules["lists"].items()))
        self.buffers = {f"cb:{name}": self.held(data, 1) for name, data in blocks.items()} | {
            f"list:{name}": self.held(lists[name][:args[most] * stride].ljust(args[most] * stride, b"\0"), 0)
            for name, (_binding, stride, most) in rules["lists"].items()} | {"clock": clock}
        externals = {"velocity": "velocity", "density": "density"} | {name: f"{name}.srv" for name in given} | (
            {"alpha": "alpha.uav"} if "alpha" in self.textures else {})
        for pipeline, table, groups in self.plan.step(args | {"offset": 0}, iterations, externals, self.sizes):
            self.dispatch(pipeline, table, groups)

    def dispatch(self, name: str, table: dict, groups: tuple) -> None:
        payload, contract = self.programs.get(self.rules["target"], self.rules["pack"], name)
        self.steps.append(self.scene.dispatch({"compute_shader": payload, "groups": groups, "heap": [], "tables": [
            self.entry(resource, table.get(resource.name), contract) for resource in contract.resources]}))

    def entry(self, resource, held: str | None, contract) -> tuple:
        place, seen = (resource.bind_point, resource.register_space, resource.bind_count), SHADER_VISIBILITY["compute"]
        if resource.register_class == "s":
            state = self.sampler if held == "sampler" else self.programs.samplers.states[resource.name].descriptor()
            return RANGE_SAMPLER, *place, 0, seen, ((0, *state),)
        if resource.register_class == "b":
            if held is None and resource.name not in self.buffers:
                self.buffers[resource.name] = self.held(self.engine(resource.name, contract.buffer(resource.name),
                                                                    self.buffers["clock"]), 1)
            return RANGE_CBV, *place, 0, seen, ((0, self.buffers[held or resource.name]),)
        if held.startswith("list:"):
            return RANGE_SRV, *place, BUFFER, seen, ((0, 0, self.rules["lists"][held[5:]][1], self.buffers[held]),)
        texture, _, view = held.rpartition(".")
        form, made = self.textures[texture]
        return ((RANGE_SRV, *place, TEXTURE_2D, seen, ((0, form, made),)) if view == "srv" else
                (RANGE_UAV, *place, _UAV_DIMENSIONS["texture2d"], seen, ((0, form, made),)))

    def flush(self, read: tuple = ()) -> list[bytes]:
        out = self.scene.run(self.steps, [self.textures[name][1] for name in read])
        self.scene.release(sorted(set(self.spent)))
        self.steps, self.spent = [], []
        return out
