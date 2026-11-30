"""See docs/internals/efx-playback.md, GPU particles."""

from __future__ import annotations

lazy import fastefx
lazy import numpy as np

from ..errors import EfxFormatError
from .generator import MASK, UNIT, member, signed

APPEAR, ENDLESS, KEEP, HOLD, LATE, VANISH, DEAD = range(1, 8)
PARTS = ("first", "local", "saved", "late")


def wang(value):
    value = (value ^ 61) ^ (value >> 16)
    value = value * 9 & MASK
    value ^= value >> 4
    value = value * 0x27D4EB2D & MASK
    return value ^ (value >> 15)


def near(word, base: int, span: int):
    scaled = unit(word) * np.float32(span)
    return (np.float32(np.float32(base) + np.float32(0.5)) + scaled).astype(np.int64)


def ranged(life, rules: dict) -> bool:
    return life is not None and any(member(life, low) != member(life, high) for low, high in (
        rules["life"][key] for key in ("appear", "keep", "vanish", "hold")))


def draw(h, c, index):
    fastefx.draws(h, c, index, 1)
    return h[index]


def to_uint(values):
    values = np.asarray(values, np.float32)
    with np.errstate(invalid="ignore"):
        whole = np.where(values >= np.float32(4294967296.0), np.float32(0), np.trunc(values))
        held = np.where(np.isnan(values) | (values <= 0), 0, whole).astype(np.uint32)
    return np.where(values >= np.float32(4294967296.0), np.uint32(0xFFFFFFFF), held)


def to_int(values):
    values = np.asarray(values, np.float64)
    return np.where(np.isnan(values), 0, np.clip(np.trunc(values), -2.0 ** 31, 2.0 ** 31 - 1)).astype(np.int32)


def lesser(first, second):
    return np.where(np.isnan(first), second, np.where(np.isnan(second) | ~(second < first), first, second))


def unit(word):
    return word.astype(np.float32) * np.float32(UNIT)


def holds(fields: dict, condition: str) -> bool:
    name, sign, value = condition.partition("!=" if "!=" in condition else "=")
    name, _, mask = name.lstrip("!").partition("&")
    held = member(fields, name) & int(mask) if mask else member(fields, name)
    if sign:
        return (held == int(value)) != (sign == "!=")
    return bool(held) != condition.startswith("!")


def counted(fields: dict, entry: dict) -> int:
    terms = entry["cases"].get(str(member(fields, entry["by"])), []) if "by" in entry else entry.get("terms", [])
    return sum(count for count, *conditions in terms if all(holds(fields, condition) for condition in conditions))


def met(items: dict[str, dict], name: str, condition: str) -> bool:
    held = condition.lstrip("!")
    return (held[1:] in items) != (held != condition) if held[0] == "+" else holds(items[name], condition)


def waited(items: dict[str, dict], name: str, entry: dict) -> tuple:
    fields = items[name]
    waits = [tuple(np.float32(member(fields, held)) for held in pair) for pair in entry.get("waits", ())]
    terms = [(count, [int(condition[1:]) for condition in conditions if condition[0] == "@"])
             for count, *conditions in entry["terms"]
             if all(met(items, name, condition) for condition in conditions if condition[0] != "@")]
    return waits, terms


def stage_record(fields: dict, life: dict, zero: bool = False):
    if "ranges" in life:
        pairs = [member(fields, name) for name in life["ranges"]]
        record = [(min(low, high) & 0xFFFF, abs(low - high) & 0xFFFF) for low, high in pairs]
    else:
        record = [(member(fields, f"{name}.s") & 0xFFFF, member(fields, f"{name}.r") & span)
                  for name, span in zip(life["stages"], life.get("spans", [0xFFFF] * len(life["stages"])))]
    raw = member(fields, life["kind"]) if "kind" in life else 0
    kind = life["kinds"].get(str(raw & 3), 0) if "kinds" in life else raw & 7
    word = record[0][0] | record[0][1] << 16 | raw << life.get("shift", 32) & MASK
    off = word == MASK if life["off"] == "ones" else record == [(0, 0)] * len(record) and not kind
    return None if off or not (zero or member(fields, life["use"])) else ([*record, (0, 0)], kind)


def unported(items: dict[str, dict], rules: dict, parts=None) -> list[str]:
    return [name for name, entry in rules["chain"].items() if name in items and (
            not entry.keys() - {"part", "solves"} or any(holds(items[name], held) for held in entry.get("unbuilt", ())))
            and (parts is None or entry["part"] in parts)
            and ("solves" not in entry or any(held in items[name]["solvers"] for held in entry["solves"]))]


def stage_life(life, rules: dict) -> tuple[list[tuple[int, int]], int]:
    return [(min(low, high) & 0xFFFF, abs(low - high) & span) for (low, high), span in zip(
        (life.appear, life.keep, life.vanish, life.hold), rules["spans"])], rules["kinds"].get(str(life.kind & 3), 0)


def shader(items: dict[str, dict], rules: dict) -> str | None:
    custom = rules["gpu"].get("custom")
    if custom is None or custom["item"] not in items:
        return None
    if not (paths := items[custom["item"]][custom["paths"]]):
        raise EfxFormatError(f"{custom['item']} has no shader entry in its path table, which the game reads")
    return paths[0]


def field_kind(items: dict[str, dict], fields: list, rule: dict | None, late: list[str]) -> str | None:
    held = None if rule is None else rule["field"]
    if held is None or held["item"] not in items or held["item"] in late:
        return None
    index = member(items[held["item"]], held["index"])
    found = fields[index].items if 0 <= index < len(fields) else []
    kind = next((name for name in held["kinds"] if any(item.type == name for item in found)), None)
    if kind == held["kinds"][0] and not next(item for item in found if item.type == kind).extras[held["path"]]:
        raise EfxFormatError(f"{held['item']} names a {kind} without a path, so the game reads a null pointer")
    return kind


def frozen(items: dict[str, dict], rule: dict | None, kind: str | None, late: frozenset, field: str | None) -> bool:
    if rule is None or kind not in rule["types"]:
        return False
    held = rule["field"]["item"]
    return any(name in items and name not in late for name in rule["bound"]) or (
        held in items and held not in late and field is not None)


def plan(items: dict[str, dict], rules: dict, late: frozenset = frozenset(), field: str | None = None) -> dict:
    found, chain = {part: [] for part in PARTS}, rules["chain"]
    kind = next((name for name in rules["draws"]["gpu"] if name in items), None)
    items = items | {row["item"]: {} for row in rules["gpu"].get("implied", ())
                     if kind in row["types"] and holds(items[kind], row["when"])}
    skipped = {held for name, entry in chain.items() if name in items for held in entry.get("replaces", ())}
    skipped |= {held for entry in chain.values() for held in entry.get("inner", ())}
    found["steps"], saved = [], []
    for name, entry in chain.items():
        if name not in items or name in skipped:
            continue
        if "steps" in entry:
            lives = sum(len(held) for _, held in found["saved"])
            found["steps"].append((lives, counted(items[name], {"terms": entry["steps"]})))
        if entry["part"] == "late":
            found["late"] += steps(items, name, chain, late)
        elif entry["part"] in found:
            lives = [stage_record(items[name], life, name in late) for life in entry.get("lives", ())]
            found[entry["part"]].append((counted(items[name], entry), lives))
            saved += [name] * (entry["part"] == "saved")
    found["overrun"] = overran(items, rules["gpu"], saved)
    found["frozen"] = frozen(items, rules["gpu"]["frozen"], kind, late, field)
    return found


def overran(items: dict[str, dict], gpu: dict, saved: list[str]) -> tuple:
    spill = gpu["overflow"]
    held = items.get(spill["item"]) if spill is not None else None
    if held is None or not spill["range"][0] <= member(held, spill["member"]) <= spill["range"][1] or member(
            held, spill["when"][0]) != spill["when"][1]:
        return ()
    order, at, found = list(items), 0, []
    begin, width = spill["row"][0] - spill["block"], spill["row"][1]
    for name in order[order.index(spill["item"]) + 1:]:
        if at >= begin + width:
            break
        if name in gpu["overrun"]:
            owner, rows = gpu["overrun"][name]
            found.append((at, saved.index(name) if owner == "lives" else owner, rows))
        at += gpu["blocks"].get(name, 0)
    return begin, width, found


def steps(items: dict[str, dict], name: str, chain: dict, late: frozenset) -> list[tuple]:
    entry = chain[name]
    entry = {"waits": entry.get("waits", ()), "terms": entry["zero"]} if name in late and "zero" in entry else entry
    held = [step for inner in entry.get("inner", ()) if inner in items for step in steps(items, inner, chain, late)]
    after = [waited(items, name, {"terms": entry["after"]})] if "after" in entry else []
    return [waited(items, name, entry), *held, *after]


def ahead(head: int, spawn, first: bool, rules: dict, capacity: int) -> int:
    if not spawn.ring:
        return MASK
    return ((MASK if first and rules["ring"]["restart"] else head) + spawn.count & MASK) % capacity


def spawn_words(head: int, spawn, life, first: bool, rules: dict, capacity: int) -> tuple[int, int]:
    if spawn.full and life is None:
        raise EfxFormatError("a full first burst without a Life item before the GPU type makes the game read a null "
                             "pointer")
    pairs = (spawn.bursts, *((life.appear, life.keep, life.vanish) if spawn.full else ()))
    halves = [int(signed(low + high & MASK) / 2) for low, high in pairs]
    return (ahead(head, spawn, first, rules, capacity),
            halves[0] & 0xFFFF | (sum(halves[1:]) & 0xFFFF) << 16 if spawn.full else 0)


def bound(alive, count: int, capacity: int) -> int:
    live = np.flatnonzero(alive)
    return min(capacity, max(count + len(live) & MASK, int(live[-1]) + 1 if len(live) else 0))


def extent(rules: dict, capacity: int) -> int:
    return capacity + 63 & -64 if rules["spill"] else capacity


class Stages:
    def __init__(self, rules: dict, capacity: int, record=None, kind: int = 0):
        self.rules, self.record, self.kind = rules, record, kind
        self.stage, self.length, self.left = (np.zeros(capacity, np.int64) for _ in range(3))

    def enter(self, index, stage: int, frames) -> None:
        self.stage[index], self.length[index], self.left[index] = stage, frames, frames

    def begin(self, index, h, c) -> None:
        if self.record is None:
            self.enter(index, 0, 0)
        else:
            fastefx.begin(self, index, h, c)

    def aged(self, index, h, c, rest) -> None:
        appear, keep, vanish, hold = self.record
        todo = np.arange(len(index))

        def drawn(pair, stage):
            nonlocal todo
            frames = near(draw(h, c, todo), *pair)
            hit, at, left = frames > rest[todo], index[todo], frames - rest[todo]
            self.stage[at[hit]], self.length[at[hit]], self.left[at[hit]] = stage, frames[hit], left[hit]
            rest[todo] -= frames
            todo = todo[~hit]

        drawn(appear, APPEAR)
        drawn(keep, KEEP)
        if self.kind in (3, 4) and hold == (0, 0):
            self.enter(index[todo], HOLD, self.rules["endless"])
            todo = todo[:0]
        elif self.kind in (3, 4):
            drawn(hold, HOLD)
        drawn(vanish, VANISH)
        self.enter(index[todo], DEAD, 0)
        self.length[index], self.left[index] = self.length[index] & 0x3FFF, self.left[index] & 0x3FFF

    def restore(self, index, rows, h, c, rules: dict) -> None:
        left, length, saved = (np.array(column, np.int64) for column in zip(*rows))
        stage = np.array(rules["stages"], np.int64)[saved]
        drawn = (stage == HOLD) & (self.kind != rules["hold"])
        frames = near(wang(h + c), *self.record[1])
        self.stage[index] = np.where(drawn, KEEP, stage)
        self.length[index] = np.where(drawn, frames, length) & 0x3FFF
        self.left[index] = np.where(drawn, frames, left) & 0x3FFF

    def step(self, index, h, c, frames, released) -> None:
        if self.record is not None:
            fastefx.step(self, index, h, c, frames, released)


class Draws:
    def __init__(self, count: int):
        self.count = count

    def step(self, index, h, c, frames, released) -> None:
        fastefx.draws(h, c, index, self.count)


class Particles:
    def __init__(self, rules: dict, capacity: int, drawn: dict, sequence=None, rows=(), kind=None):
        self.rules, self.rows, self.kind = rules, rows, kind
        self.alive, self.new = np.zeros(capacity, bool), np.zeros(capacity, bool)
        self.h, self.c = np.zeros(capacity, np.uint32), np.zeros(capacity, np.uint32)
        self.life = Stages(rules, capacity)
        self.first, self.local = (sum(count for count, _ in drawn[part]) for part in PARTS[:2])
        self.saved = [(count, [Stages(rules, capacity, *(held or (None,))) for held in lives])
                      for count, lives in drawn["saved"]]
        self.lives = [stages for _, group in self.saved for stages in group]
        for at, count in reversed(drawn["steps"]):
            self.lives.insert(at, Draws(count))
        self.late, self.sequence, self.overrun, self.frozen = drawn["late"], sequence, drawn["overrun"], drawn["frozen"]
        self.chain, self.active, self.reach, self.total, self.claims = (0, 0), 0, 0, 0, 0
        self.head, self.try_all, self.restart, self.full, self.finished, self.success = MASK, False, False, 0, 0, 0
        self.starting, self.parts, self.freezer, self.stuck = False, None, None, np.zeros(capacity, bool)
        self.born, self.blocked = np.zeros(capacity, bool), np.zeros(capacity, bool)
        self.serials = np.zeros(capacity, np.int64)

    def reset(self, seed: int) -> None:
        self.stop()
        self.chain, self.active, self.reach, self.total, self.claims = (seed & MASK, 0), 0, 0, 0, 0
        self.starting, self.stuck[:] = True, False
        if self.parts is not None:
            self.parts.reset()

    def pack(self, life) -> None:
        if life is None:
            self.life.record = None
            return
        self.life.record, self.life.kind = stage_life(life, self.rules)

    def relive(self, saved: list) -> None:
        for (_, lives), (_, group) in zip(saved, self.saved):
            for held, stages in zip(lives, group):
                stages.record, stages.kind = held or (None, 0)

    def common(self, spawn, life, first: bool) -> None:
        self.head, self.full = spawn_words(self.head, spawn, life, first, self.rules, len(self.alive))
        self.try_all, self.restart = spawn.try_all, spawn.restarted

    def aging(self, order, count: int):
        each = self.full & 0xFFFF
        groups, steps = (count // each, order // each) if each else (MASK, np.full(len(order), MASK))
        part = (np.float32(1) - steps.astype(np.float32) / np.float32(groups) if groups > 1
                else np.zeros(len(order), np.float32))
        return (part * np.float32(self.full >> 16)).astype(np.int64)

    def begin(self, index, order, count: int, first: bool = True) -> None:
        todo, serials = np.arange(len(index)), (self.total + order) & MASK if first else self.serials[index]
        self.serials[index] = serials
        fastefx.draws(self.h, self.c, index, self.first * first)
        h, c, local = self.h[index], self.c[index], self.local
        if self.parts is not None:
            self.parts.begin(index, h, c, serials)
            local -= self.parts.drawn
        fastefx.draws(h, c, todo, local)
        if self.full:
            self.life.aged(index, h, c, self.aging(order, count))
        elif self.life.record is not None:
            self.life.begin(index, h, c)
        if self.sequence is not None:
            fastefx.lately(h, c, self.late)
            self.sequence.begin(index, lambda: draw(h, c, todo))
        h, c = self.h[index], self.c[index]
        for count, group in self.saved:
            for stages in group:
                stages.begin(index, h, c)
            fastefx.draws(h, c, todo, count)
        if self.freezer is not None:
            self.freezer.begin(index, h, c, serials, todo)
        self.h[index], self.c[index] = h, c
        if self.starting and self.life.record is not None:
            placed = [at for at, serial in enumerate(serials) if serial < len(self.rows) and self.rows[serial]]
            if placed:
                self.life.restore(index[placed], [self.rows[serials[at]] for at in placed], self.h[index[placed]],
                                  self.c[index[placed]], self.rules["saved"])

    def zero(self, free) -> None:
        (begin, width, victims), capacity = self.overrun, len(self.alive)
        owners = {"life": [self.life], "sequence": self.sequence, "freezer": self.freezer, "parts": self.parts}
        starts = begin * capacity + width * free
        for at, owner, rows in victims:
            model = self.saved[owner][1] if isinstance(owner, int) else owners[owner]
            for offset, size, words in rows if model is not None else ():
                for word, field in enumerate(words):
                    base = (at + offset) * capacity + 4 * word
                    slots = -((base - starts) // size)[:, None] + np.arange(width // 4)
                    slots = slots[(slots * size + base <= starts[:, None] + width - 4) & (slots >= 0)
                                  & (slots < capacity)]
                    if isinstance(field, int):
                        stages = model[field]
                        stages.stage[slots] = stages.length[slots] = stages.left[slots] = 0
                    elif field is not None:
                        name, _, row = field.partition(".")
                        getattr(model, name)[(int(row), slots) if row else slots] = 0

    def update(self, count: int, frames: int, delta, emitting: bool, released: bool) -> tuple[int, list[int]]:
        capacity, group, spawned = len(self.alive), self.rules["group"], 0
        self.born[:] = False
        if emitting and (self.kind in self.rules["idle_emits"] or 0 < count < 1 << 31):
            trying = self.try_all and not self.restart
            kept = self.finished if trying else 0
            booked = min(self.success, count - kept) if self.try_all else min(self.claims, signed(count))
            self.finished = kept + booked if trying else 0
            remaining, ring = count - self.finished, self.head != MASK
            either = ring and self.rules["ring"]["claim"] == "dead"
            wiped = self.rules["wipe"] and ring and not self.try_all and max(
                signed(self.active + count & MASK), signed(self.head + count & MASK)) < 0
            if self.kind in self.rules["bounded"]:
                self.reach = bound(self.alive, count, capacity)
            elif self.try_all or either or self.rules["whole"]:
                self.reach = capacity
            else:
                self.reach = min(capacity, (min(capacity, self.active + count) + group - 1) // group * group)
            h, c = self.chain
            self.chain, self.active = (wang(h + c & MASK), c + 1 & MASK), 0
            self.total = self.total + booked & MASK
            most = remaining & MASK if self.try_all else count
            free, order, self.claims = fastefx.claim(self.alive, self.stuck, self.blocked, self.head, remaining,
                                                     capacity, self.reach, not ring or either, most)
            self.success, spawned = self.claims * self.try_all, len(free)
            self.alive[free] = self.new[free] = self.born[free] = True
            self.h[free], self.c[free], self.stuck[free] = self.chain[0], (self.chain[1] + free) & MASK, False
            self.begin(free, order, count)
            if self.frozen:
                kept = np.flatnonzero(self.alive & ~self.born)
                self.begin(kept, np.zeros(len(kept), np.int64), count, False)
            if self.overrun:
                self.zero(free)
            if wiped:
                self.alive[:] = self.stuck[:] = False
        self.starting = False
        if self.frozen:
            self.active, *stages = fastefx.tally(self.alive, self.life.stage, np.zeros(0, np.int64), self.reach,
                                                 self.active, self.life.record is None)
            return spawned, stages
        live, old = fastefx.olds(self.alive, self.new, self.reach)
        held = later = np.full(len(old), min(frames, self.rules["frames"])), np.full(len(old), np.float32(delta))
        if self.freezer is not None:
            held, later = self.freezer.step(old, *held)
        if self.life.record is not None:
            self.life.step(old, self.h, self.c, held[0], released)
        for stages in self.lives:
            stages.step(old, self.h, self.c, later[0], self.life.stage[old] >= LATE)
        ended = self.life.stage[old] == DEAD
        if self.sequence is not None:
            ended |= self.sequence.step(old, later[1])
        dying = old[ended]
        if self.parts is not None:
            moving, times = ((live, np.full(len(live), np.float32(delta))) if self.parts.gpu["fresh"]
                             else (old, later[1]))
            parted = moving[self.parts.step(moving, times)]
            self.stuck[np.intersect1d(parted, dying)] = self.parts.gpu["kill"] == "alive"
            dying = np.union1d(dying, parted)
        self.active, *stages = fastefx.tally(self.alive, self.life.stage, dying, self.reach, self.active,
                                             self.life.record is None)
        return spawned, stages

    def stop(self) -> None:
        self.alive[:] = False

    @property
    def holding(self) -> bool:
        return bool(np.any(self.alive & (self.life.left >= self.rules["endless"])))


class Clock:
    holding = False

    def __init__(self, rules: dict, capacity: int, drawn: dict, sequence=None, rows=(), kind=None):
        self.rules, self.record, self.chain, self.sequence, self.kind = rules, [], (0, 0), sequence, kind
        size, self.capacity = extent(rules, capacity), capacity
        self.alive, self.new, self.stuck = (np.zeros(size, bool) for _ in range(3))
        self.h, self.c = np.zeros(size, np.uint32), np.zeros(size, np.uint32)
        self.time = np.zeros(size, np.float32)
        self.ends = np.tile(np.float32([[-np.inf], [np.inf], [np.inf]]), size)
        self.first, self.local = (sum(count for count, _ in drawn[part]) for part in PARTS[:2])
        self.saved = [(count, [Stages(rules, size, *(held or (None,))) for held in lives])
                      for count, lives in drawn["saved"]]
        self.late, self.frozen = drawn["late"], drawn["frozen"]
        self.head, self.parts = MASK, None

    def reset(self, seed: int) -> None:
        self.stop()
        self.chain, self.stuck[:] = (seed & MASK, 0), False
        if self.parts is not None:
            self.parts.reset()

    def pack(self, life) -> None:
        stages = () if life is None else (life.appear, life.keep, life.vanish)
        second = np.float32(self.rules["second"])
        self.record = [(np.float32(low) * second, np.float32(high) * second) for low, high in stages]

    def common(self, spawn, life, first: bool) -> None:
        self.head = ahead(self.head, spawn, first, self.rules, self.capacity)

    def begin(self, index, first: bool = True) -> None:
        todo, local = np.arange(len(index)), self.local
        fastefx.draws(self.h, self.c, index, self.first * first)
        h, c = self.h[index], self.c[index]
        if self.parts is not None:
            self.parts.begin(index, h, c, None)
            local -= self.parts.drawn
        fastefx.draws(h, c, todo, local)
        fastefx.ends(self.ends, index, h, c, self.record)
        if self.sequence is not None:
            fastefx.lately(h, c, self.late)
            self.sequence.begin(index, lambda: draw(h, c, todo))
        h, c = self.h[index], self.c[index]
        for count, group in self.saved:
            for stages in group:
                stages.begin(index, h, c)
            fastefx.draws(h, c, todo, count)
        self.h[index], self.c[index] = h, c

    def update(self, count: int, frames: int, delta, emitting: bool, released: bool) -> tuple[int, list[int]]:
        spawned = 0
        if emitting and (self.kind in self.rules["idle_emits"] or signed(count) > 0):
            h, c = self.chain
            self.chain = (wang(h + c & MASK), c + 1 & MASK)
            size, ring = len(self.alive), self.head != MASK
            reach = bound(self.alive, count, size) if self.kind in self.rules["bounded"] else size
            counted = not ring or self.rules["ring"]["claim"] == "dead"
            limit = count if self.rules["unsigned"] else max(signed(count), 0)
            free = fastefx.claim(self.alive, self.stuck, None, self.head, signed(count), self.capacity, reach, True,
                                 limit if counted else 0)[0]
            spawned = len(free)
            self.alive[free] = self.new[free] = True
            self.time[free], self.stuck[free] = 0, False
            self.h[free], self.c[free] = self.chain[0], (self.chain[1] + free) & MASK
            self.begin(free)
            if self.frozen:
                self.begin(np.setdiff1d(np.flatnonzero(self.alive), free), False)
        if self.frozen:
            return spawned, fastefx.aged(self.alive, self.new, np.zeros(len(self.alive), bool), self.time, self.ends)
        moving, ended = fastefx.age(self.alive, self.new, self.time, self.ends, delta)
        if self.sequence is not None:
            ended[moving] |= self.sequence.step(moving, delta)
        if self.parts is not None:
            parted = self.parts.step(moving, delta)
            self.stuck[moving[parted & ended[moving]]] = self.parts.gpu["kill"] == "alive"
            ended[moving] |= parted
        return spawned, fastefx.aged(self.alive, self.new, ended, self.time, self.ends)

    def stop(self) -> None:
        self.alive[:] = False


PARTICLES = {"stages": Particles, "time": Clock}


class Finish:
    def __init__(self, items: dict[str, dict], rules: dict, endless: bool, heard=None):
        life, freeze, names, gpu = items.get("Life"), items.get("PtFreezer"), rules["life"], rules["gpu"]
        self.looped, self.armed, self.endless, self.rules, self.heard = endless, False, False, rules, heard
        self.waiting = False
        self.time = np.float32(gpu["lifeless"])
        if life is not None:
            ends = [member(life, names[key][1]) for key in ("appear", "keep", "vanish", "hold")]
            spawn, timing = items.get("Spawn"), rules["spawn"]
            if gpu["spawn_time"] and spawn is not None and not endless:
                ends += [(member(spawn, timing["interval"][1]) + 1) * member(spawn, timing["loops"][1]),
                         member(spawn, timing["delay"][1])]
            self.time = self.seconds(sum(ends))
            hold = [member(life, name) for name in names["hold"]]
            self.endless = gpu["holds"] and life[names["event"]] & 3 in (1, 2) and hold == [0, 0]
            if freeze is not None and gpu["freezer"]:
                self.time = np.float32(self.time + self.frozen(freeze))
        self.timer = self.time

    def seconds(self, frames: int):
        return np.float32(np.float32(frames & MASK) * np.float32(self.rules["gpu"]["second"]))

    def frozen(self, freeze: dict):
        names = self.rules["freeze"]
        thaw = np.ceil(np.float32(np.float32(sum(member(freeze, name) for name in names["thaw"])) * np.float32(0.5)))
        return self.seconds(int(thaw) + sum(member(freeze, name) for name in names["delay"]))

    def limit(self, life, freeze: dict | None):
        limit = self.seconds(life.appear[1] + life.keep[1] + life.vanish[1])
        if freeze is not None:
            limit = np.float32(limit + self.frozen(freeze))
        return limit if self.heard is None else np.float32(limit + self.heard.finish)

    def update(self, life, freeze: dict | None, first: bool, finishing: bool, loop: int, delta,
               holding: bool = False, waiting: bool = False) -> bool:
        if life is None:
            return False
        heard, gpu = self.heard, self.rules["gpu"]
        if first:
            self.armed, self.timer, self.waiting = False, self.time, False
        elif not finishing:
            if not self.looped:
                self.armed, self.waiting = not self.endless and not holding, False
            elif heard is not None and heard.finish > 0 and heard.spawn.loop == 0:
                self.timer = np.float32(self.timer + heard.finish)
                if not self.armed:
                    self.timer, self.armed = min(self.timer, self.limit(life, freeze)), True
                heard.finish = np.float32(0)
        else:
            self.waiting = False
            if not self.armed:
                if gpu["rearm"]:
                    self.timer = min(self.timer, self.limit(life, freeze))
                self.armed = True
        if self.armed and (finishing or not gpu["last_loop"] or loop + 1 & MASK <= 1):
            self.timer = np.float32(self.timer - delta)
        if not self.timer < 0:
            self.waiting = waiting
        return not self.waiting and (self.timer <= 0 if gpu["positive"] else self.timer < 0)
