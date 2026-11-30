"""See docs/internals/efx-motion.md, Node billboards."""

from __future__ import annotations

import struct

import numpy as np

lazy from file_handlers.engine_math import half_bits
lazy from file_handlers.tex.flags import EV_MASK, EV_SHIFT, TYPE_MASK, TYPE_SHIFT

from ..errors import EfxFormatError
from ..playback.formula import whole
from ..playback.generator import Generator, signed
from .device import drawn
from .plan import resolved, zeros

F = np.float32


def rgba(fields: dict, name: str) -> int:
    return sum(fields[f"{name}.{part}"] << 8 * lane for lane, part in enumerate("rgba"))


def sequence_texture(uvs, index: int):
    if uvs is None or not uvs.sequences:
        return None
    sequence = uvs.sequences[min(index, len(uvs.sequences) - 1)]
    return uvs.textures[sequence.patterns[0].texture_index] if sequence.patterns else None


def gray_byte(gray) -> int:
    level = F(0.5) if gray < 0.0 else gray * F(255.0) + F(0.5) if gray < 1.0 else F(255.5)
    return int(np.floor(level))


def texture_inputs(uvs, words: dict, device, rule: dict) -> dict:
    held = sequence_texture(uvs, words[rule["word"]] >> rule["low"] & 0xFF)
    found = None if held is None or not held.path or device is None else device.file(held.path)
    flags = None if found is None else struct.unpack_from("<I", found[1], rule["flags"])[0]
    return {rule["ev"]: 0 if flags is None else flags >> EV_SHIFT & EV_MASK,
            rule["type"]: -1 if flags is None else flags >> TYPE_SHIFT & TYPE_MASK}


class NodeChain:

    def __init__(self, motion, rule: dict, random: dict, life, formulas):
        self.motion, self.rule, self.screen, self.life, self.formulas = motion, rule, None, life, formulas
        fields, names, self.places = motion.constant.items[rule["item"]], rule["fields"], {
            name: at // 4 for name, at in rule["places"].items()}
        self.fields, flags, group = fields, rule["flags"], rule["group"]
        if fields[flags["final"]] and life is None:
            raise EfxFormatError("a TypeNodeBillboard finishing in its final node without a Life item makes the game "
                                 "read a null Life instance")
        self.programs = rule["programs"][fields[flags["stretch"]]]
        self.program = self.programs["update"][2 * fields[flags["turn"]] + fields[flags["shape"]]]
        self.count = fields[names["count"]]
        self.aligned = -(-self.count // group) * group
        self.initial = bytearray(rule["initial"][1])
        struct.pack_into("<I", self.initial, rule["initial"][2], drawn(random) & 0xFFFFFFFF)
        self.step, self.written, self.inputs = motion.keys.index("type"), 0.0, []
        self.data = np.zeros(rule["size"] // 4, F)
        self.words = self.data.view(np.uint32)
        self.flags, self.interval = [False] * 4, [F(value) for value in fields[names["interval"]]]
        self._initialized()

    def put(self, member: str, *values, lane: int = 0) -> None:
        at = self.places[member] + lane
        self.data[at:at + len(values)] = values

    def _initialized(self) -> None:
        fields, names, places = self.fields, self.rule["fields"], self.places
        for k in range(4):
            self.put("particlePath", *fields[names["position"].format(k)], 1.0, lane=4 * k)
            self.put("boundingBox", *fields[names["size"].format(k)], 1.0, lane=4 * k)
            self.words[places["color"] + k] = rgba(fields, names["color"].format(k))
            self.words[places["blendColor"] + k] = rgba(fields, names["blend"].format(k))
            self.data[places["blendParam"] + k:places["blendParam"] + 12:4] = fields[names["param"].format(k)]
        self.put("rotate", *fields[names["rotation"]])
        self.put("size", *fields[names["particle"]])
        self.put("stretchSize", *fields[names["stretched"]])
        speed, step = fields[names["speed"]]
        self.put("velocityCoef", speed if 0.0 <= speed else -speed, step)
        self.put("pathDirection", 1.0 if 0.0 <= speed else -1.0)
        self._lights()

    def _lights(self) -> None:
        rule = self.rule["settings"]
        settings = self.motion.constant.items.get(rule["item"])
        if settings is None:
            ratios, coefs = rule["absent"]
        else:
            shadow, (backface, scale) = settings[rule["shadow"]], rule["backface"]
            ratios, coefs = (shadow, F(settings[backface]) * F(scale), shadow), [
                settings[name] for name in rule["coefs"]]
            coefs = coefs if all(value >= 0 for value in coefs) else [
                self.motion.constant.inputs[name] for name in rule["renderer"]]
        self.put("lightShadowRatio", *ratios)
        self.words[self.places["lightingCoef"]] = half_bits(coefs[0]) | half_bits(coefs[1]) << 16

    def replay(self, device, _packed):
        return device.node(self)

    def resource(self, delta, first: bool) -> None:
        self._attributes()
        self.put("time", delta)
        frame, (low, high) = F(self.rule["frame"]), self.interval
        self.put("birthOffset", frame * low, frame * low - frame * high)
        self._lights()
        self._sized()
        if self.formulas is not None:
            self._expressed(first)

    def update(self) -> None:
        motion, places, fields = self.motion, self.places, self.fields
        held = motion.engine.instance(self.step)
        if held["written"][0] != self.written:
            self.written, alpha = held["written"][0], F(held["alpha"][0])
            word, bit = self.rule["level"]
            level = F(255.0) if motion.words[word] >> bit & 1 else alpha
            for k in range(4):
                at = places["color"] + k
                value = (level * F(self.words[at] >> 24) / F(255.0) if self.flags[k] else
                         level * (F(fields[self.rule["fields"]["color"].format(k) + ".a"]) / F(255.0)))
                self.words[at] = self.words[at] & 0xFFFFFF | int(value) << 24
            self.put("lifeAlpha", alpha * F(self.rule["alpha"]))
            self.put("world", *held["world"])
        self.inputs.append((self.data.tobytes(),))

    def _expressed(self, first: bool) -> None:
        formulas, rule, fields = self.formulas, self.rule["expression"], self.fields
        turn, half, pi = (F(value) for value in self.motion.degrees)
        stretched, alpha, stale = rule["stretched"] if fields[self.rule["flags"]["stretch"]] else [], None, False
        for kind, slot, name, side, *place in rule["slots"] + stretched:
            if kind in ("color", "alpha"):
                mixed = formulas.mixed(rule["item"], slot, [fields[f"{name}.{part}"] for part in "rgba"], first) if (
                    slot in formulas.solvers) else None
                at = self.places[place[0]] + place[1]
                if kind == "color":
                    stale = mixed is not None and alpha is None
                elif stale and mixed is None:
                    raise EfxFormatError(rule["stale"])
                else:
                    self.flags[place[1]] = mixed is not None
                if mixed is not None:
                    alpha = mixed[3] if kind == "alpha" else alpha
                    rgb = self.words[at] & 0xFFFFFF if kind == "alpha" else mixed[0] | mixed[1] << 8 | mixed[2] << 16
                    self.words[at] = rgb | (alpha or 0) << 24
                continue
            base = F(fields[name][side])
            value = formulas.value(slot, base * turn if kind == "rotation" else base, first)
            if value is None:
                continue
            if kind == "interval":
                got, now = whole(value), whole(self.interval[0])
                self.interval = [F(max(0, min(now, got))), F(max(0, got if side == 0 else now))]
            elif kind == "speed":
                self.put("pathDirection", 1.0 if value >= 0 else -1.0)
                self.put(place[0], value if value >= 0 else -value, lane=place[1])
            else:
                self.put(place[0], value * half * pi if kind == "rotation" else value, lane=place[1])

    def _attributes(self) -> None:
        motion, fields, rule, places = self.motion, self.fields, self.rule, self.places
        flags, names, held = rule["flags"], rule["fields"], rule["sequence"]
        settings = motion.constant.items.get(rule["settings"]["item"])
        sequence = motion.constant.items.get(held["item"])
        word, mask, modes = rule["modes"]
        bits = (fields[flags["kinds"]] & 1 | (motion.words[word] & mask in modes) << 3 | fields[flags["loop"]] << 6
                | fields[flags["final"]] << 7 | fields[flags["kill"]] << 9)
        for member, item, field, *flag in rule["anims"]:
            if (anim := motion.constant.items.get(item)) is not None:
                self.put(member, *resolved(anim, zeros(motion.version, item), field, motion.parameters)[0])
                bits |= anim[flag[0]] << flag[1] if flag else 0
        if fields[flags["final"]]:
            (low, high), final = self.life.vanish, rule["final"]
            frame = signed(Generator.salted(final["salt"], motion.seeds).pick(low, high - low + 1))
            self.words[places["vanishFrame"]] = max(final["least"], frame) & 0xFFFFFFFF
            bits |= self.life.waiting << final["waiting"]
        if settings is not None:
            spec = rule["settings"]
            bits |= (settings[spec["lit"]] << 4 | settings[spec["fog"]] << 5
                     | gray_byte(F(settings[spec["gray"]])) << 10 | settings[spec["beauty"]] << 18
                     | settings[spec["channel"]] << 19)
        self.words[places["particleNum"]] = self.count
        self.words[places["loopCountRange"]:places["loopCountRange"] + 2] = [
            value & 0xFFFFFFFF for value in fields[names["loops"]]]
        if sequence is None:
            self.put("texDimension", 1.0, 1.0)
            self.put("texAnimSpeed", 1.0, 0.0)
            self.words[places["patternNum"]] = self.words[places["uvSequenceAttribute"]] = 0
        else:
            bits |= (sequence["playType"] != 0) << 2
            self._sequenced(sequence, held)
        self.words[places["attribute"]] = bits

    def _sequenced(self, sequence: dict, held: dict) -> None:
        uvs, places = self.motion.constant.uvs, self.places
        rows, index = [] if uvs is None else uvs.sequences, self.motion.words[held["word"]] >> held["low"] & 0xFF
        patterns = rows[min(index, len(rows) - 1)].patterns if rows else []
        left, top, right, bottom = (F(value) for value in ((patterns[0].left, patterns[0].top, patterns[0].right,
                                                             patterns[0].bottom) if patterns else (0, 0, 0, 0)))
        with np.errstate(divide="ignore"):
            self.put("texDimension", F(1.0) / (right - left), F(1.0) / (bottom - top))
        speed = sequence[held["speed"]]
        self.put("texAnimSpeed", speed[0], F(speed[1]) - F(speed[0]))
        first, count = sequence[held["patterns"]]
        self.words[places["patternNum"]] = (first << 16 | count & 0xFFFF) & 0xFFFFFFFF
        play = sequence["playType"]
        bits = held["playType"][play - 1] if play else 0
        for name, values in held["bits"]:
            bits |= values[sequence[name] - 1] if sequence[name] in (1, 2) else 0
        self.words[places["uvSequenceAttribute"]] = bits

    def _sized(self) -> None:
        fields, names, flags = self.fields, self.rule["fields"], self.rule["flags"]
        rows = np.asarray(self.motion.engine.final(), F).reshape(4, 4)[:3]
        lengths = [np.sqrt(row[2] * row[2] + (row[0] * row[0] + row[1] * row[1])) for row in rows]
        across = lengths[0] if lengths[0] > lengths[1] else lengths[1]
        most = lengths[2] if lengths[2] > across else across
        scales = [F(1.0)] * 3 if fields[flags["turn"]] else lengths
        for k in range(4):
            self.put("boundingBox", *(scale * F(size) for scale, size in zip(
                scales, fields[names["size"].format(k)])), lane=4 * k)
        scale = F(1.0) if fields[flags["unscaled"]] else most
        self.put("size", *(scale * F(size) for size in fields[names["particle"]]))
        stretched = fields[flags["stretch"]]
        self.put("stretchSize", *(scale * F(size) if stretched else 0.0 for size in fields[names["stretched"]]))


def node_refusals(emitter, rule: dict) -> list[str]:
    motion = emitter.motion
    items = motion.constant.items
    return ([rule["unbuilt_reason"].format(name) for name in rule["unbuilt"] if name in items]
            + [reason for name, reason in rule["undrawn"] if name in items] + motion.unported)


def node_drawn(run, rule: dict, draw_type):
    emitter = run.emitter
    motion, chain = emitter.motion, emitter.node
    inputs, words, settings, items = motion.constant.inputs, motion.words, rule["settings"], motion.constant.items
    (word, bit), (switch, step) = rule["depth"], rule["ssr"]
    case = next(case for case in rule["cases"] if "item" not in case or case["item"] in items and (
        "field" not in case or items[case["item"]][case["field"]] in case["in"]))
    index = case["depth" if words[word] >> bit & 1 else "flat"] + step * bool(inputs[switch])
    held = motion.constant.items.get(settings["item"])
    lit = held is not None and held[settings["lighting"]] != 0 and not inputs[settings["off"]]
    sequence = rule["sequence"]["item"] in motion.constant.items
    texture = sequence_texture(motion.constant.uvs, words[rule["sequence"]["word"]] >> rule["sequence"]["low"] & 0xFF)
    path = texture.path if sequence and texture is not None and texture.path else rule["texture"]["default"]
    return draw_type(run.track.index, rule["pack"], chain.programs["draws"][index], 4, min(chain.count, rule["most"]),
                     bytes(motion.constant.data), ((rule["texture"]["slot"], path),), (),
                     chain.programs["lighting"][bool(inputs[rule["outdoor"]])][bool(inputs[rule["fog"]])] if lit
                     else "", 0, chain, None, len(chain.inputs), "node")


__all__ = ["NodeChain", "node_drawn", "node_refusals", "texture_inputs"]
