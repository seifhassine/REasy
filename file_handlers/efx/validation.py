"""See docs/internals/efx-editor.md, Validation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from PySide6.QtCore import QCoreApplication

from .codec import write_effect
from .errors import EfxFormatError
from .items import base_type
from .model import Effect
from .rules import effect_rules
from .schema import EXTERN, editor_table, grammar, name_hash
from .structure import CONTAINERS, Structure, extras_of

ERROR, WARNING = "error", "warning"
NOWHERE = -1


@dataclass(frozen=True, slots=True)
class Problem:
    level: str
    text: str
    target: object


translate = QCoreApplication.translate


def references(item) -> list[tuple[str, str]]:
    table = editor_table()["references"]
    return [(name, table[leaf]) for name in item.fields if (leaf := name.rpartition(".")[2]) in table]


def solvers(item, rules):
    for extra in extras_of(rules.items[item.type]):
        if extra["kind"] == "solvers":
            yield from item.extras.get("solvers", {}).items()
        elif extra["kind"] == "parameters":
            yield from ((extra["name"], entry["solver"]) for entry in item.extras.get(extra["name"], ()))


def _formulas(item, rules, declared, out) -> None:
    rule = grammar(rules.version)
    known = declared | {entry["hashID"] for entry in rule.variables.values()}
    arity, kinds = rule.function_names, rules.tokens
    for slot, solver in solvers(item, rules):
        if solver.get("solverType"):
            continue
        depth = 0
        for token in solver["tokens"]:
            taken = {kinds["Operator"]: 2, kinds["UnaryOperator"]: 1}.get(token["type"], 0) if \
                token["type"] != kinds["Function"] else arity.get(token["value"], (None, 0))[1]
            if depth < taken:
                out.append(Problem(ERROR, translate(
                    "EfxValidation", "{0}: the formula of {1} takes a value that is not there").format(
                    item.type, slot), item))
                break
            depth += 1 - taken
        else:
            if depth > 1:
                out.append(Problem(WARNING, translate(
                    "EfxValidation", "{0}: the formula of {1} leaves {2} values; the engine uses the last").format(
                    item.type, slot, depth), item))
        if any(entry["hashID"] not in known and entry["identifier"] == rule.extern for entry in solver["variables"]):
            out.append(Problem(WARNING, translate(
                "EfxValidation", "{0}: the formula of {1} names a parameter this effect does not declare").format(
                item.type, slot), item))


def _items(structure: Structure, effect: Effect, out: list[Problem]) -> None:
    rules = structure.rules
    declared = {name_hash(parameter.name) for parameter in effect.extern_parameters}
    counts = {"action": len(effect.actions), "emitter": len(effect.emitters)}
    for kind in CONTAINERS:
        for container in getattr(effect, kind):
            held = Counter(item.type for item in container.items)
            for name, count in held.items():
                if count > 1 and name not in editor_table()["repeatable"]:
                    out.append(Problem(WARNING, translate("EfxValidation", "{0} holds {1} twice").format(
                        container.name, name), container))
            for item in container.items:
                found = base_type(item.type, rules.items)
                if found and found[0] not in held:
                    out.append(Problem(WARNING, translate("EfxValidation", "{0}: {1} has no {2} to drive").format(
                        container.name, item.type, found[0]), item))
                for name, target in references(item):
                    if not NOWHERE <= item.fields[name] < counts[target]:
                        out.append(Problem(ERROR, translate(
                            "EfxValidation", "{0}: {1} points at {2} {3}, which this effect lacks").format(
                            container.name, item.type, target, item.fields[name]), item))
                if any(name.endswith(EXTERN) and value is not None and value not in declared
                       for name, value in item.fields.items()):
                    out.append(Problem(WARNING, translate(
                        "EfxValidation", "{0}: {1} is bound to a parameter this effect does not declare").format(
                        container.name, item.type), item))
                for prop in item.extras.get("clip", ()):
                    frames = [key["frame"] for key in prop["keys"]]
                    if any(later <= earlier for earlier, later in zip(frames, frames[1:])):
                        out.append(Problem(ERROR, translate(
                            "EfxValidation", "{0}: the keys of a {1} curve are not in frame order").format(
                            container.name, item.type), item))
                _formulas(item, rules, declared, out)


def problems(effect: Effect) -> list[Problem]:
    out: list[Problem] = []
    structure = Structure(effect, effect_rules(effect.version), {})
    for inner in structure.effects:
        roots = [at for at, emitter in enumerate(inner.emitters) if emitter.header["root"]]
        if roots not in ([], [0]):
            out.append(Problem(WARNING, translate(
                "EfxValidation", "the root emitter is not the first emitter, or there are several"),
                inner.emitters[roots[-1]]))
        for group in inner.groups:
            if any(not 0 <= child < len(inner.emitters) for child in group.children):
                out.append(Problem(ERROR, translate(
                    "EfxValidation", "group {0} holds an emitter this effect lacks").format(group.name), group))
        _items(structure, inner, out)
    if not any(problem.level == ERROR for problem in out):
        try:
            write_effect(effect)
        except EfxFormatError as error:
            out.append(Problem(ERROR, str(error), effect))
    return out


def errors(effect: Effect) -> list[Problem]:
    return [problem for problem in problems(effect) if problem.level == ERROR]
