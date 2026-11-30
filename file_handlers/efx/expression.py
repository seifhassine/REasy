"""See docs/internals/efx-editor.md, Formulas."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

lazy from file_handlers.native_math import f32
lazy from utils.number_format import format_full_float

from .equation import used_variables
from .errors import EfxFormatError

_SUM, _PRODUCT, _NEGATED, _POWER, _ATOM, _CONSTANT = range(1, 7)
_LEVELS = {"+": _SUM, "-": _SUM, "*": _PRODUCT, "/": _PRODUCT, "%": _PRODUCT, "^": _POWER}
_NAME = re.compile(r"[^\W\d]\w*")
_TOKEN = re.compile(r"\s*(?:(?P<number>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)|(?P<name>[^\W\d]\w*)"
                    r"|\[(?P<quoted>[^\]]+)\]|#(?P<hash>[0-9A-Fa-f]{8})|\"(?P<text>(?:[^\"\\]|\\.)*)\""
                    r"|(?P<symbol>[-+*/%^(),;]))")


@dataclass(frozen=True, slots=True)
class Grammar:
    kinds: dict[str, int]
    operators: dict[str, int]
    negate: int
    functions: dict[str, tuple[int, str, int]]
    variables: dict[str, dict]
    extern: int

    @property
    def symbols(self) -> dict[int, str]:
        return {value: symbol for symbol, value in self.operators.items()}

    @property
    def function_names(self) -> dict[int, tuple[str, int]]:
        return {value: (name, count) for value, name, count in self.functions.values()}


def number_text(value: float) -> str:
    text = next((text for digits in range(1, 10) if f32(float(text := f"{value:.{digits}g}")) == value), None)
    return format_full_float(float(text)) if text else repr(value)


def name_text(hashed: int, names: dict[int, str]) -> str:
    name = names.get(hashed)
    if name is None:
        return f"#{hashed:08X}"
    return name if _NAME.fullmatch(name) else f"[{name}]"


def _wrapped(entry: tuple[int, str], bare: bool) -> str:
    return entry[1] if bare else f"({entry[1]})"


def formula(tokens: list[dict], grammar: Grammar, names: dict[int, str]) -> str:
    kinds, symbols, functions, stack = grammar.kinds, grammar.symbols, grammar.function_names, []
    for token in tokens:
        kind, value = token["type"], token["value"]
        if kind == kinds["Constant"]:
            stack.append((_CONSTANT if value >= 0 else _NEGATED, number_text(value)))
        elif kind == kinds["Variable"]:
            stack.append((_ATOM, name_text(value, names)))
        elif kind == kinds["UnaryOperator"]:
            if value != grammar.negate or not stack:
                raise EfxFormatError("a formula negates nothing, or uses an unknown unary operator")
            stack.append((_NEGATED, "-" + _wrapped(operand := stack.pop(), operand[0] in (_POWER, _ATOM))))
        elif kind == kinds["Operator"]:
            if value not in symbols or len(stack) < 2:
                raise EfxFormatError("a formula operator lacks an operand, or is not one the engine has")
            right, left = stack.pop(), stack.pop()
            level = _LEVELS[symbol := symbols[value]]
            stack.append((level, f"{_wrapped(left, left[0] >= _ATOM)} ^ {_wrapped(right, right[0] >= _NEGATED)}"
                          if level == _POWER else
                          f"{_wrapped(left, left[0] >= level)} {symbol} {_wrapped(right, right[0] > level)}"))
        else:
            name, count = functions.get(value, (None, 0))
            if name is None or len(stack) < count:
                raise EfxFormatError("a formula function lacks an argument, or is not one the engine has")
            taken = stack[len(stack) - count:]
            del stack[len(stack) - count:]
            stack.append((_ATOM, f"{name}({', '.join(text for _, text in taken)})"))
    return "; ".join(text for _, text in stack)


class _Parser:
    def __init__(self, text: str, grammar: Grammar, hashed: Callable[[str], int]):
        self.grammar, self.hashed, self.items, self.at, self.out = grammar, hashed, [], 0, []
        at = 0
        while at < len(text.rstrip()):
            if (match := _TOKEN.match(text, at)) is None:
                raise EfxFormatError(f"the formula cannot be read from {text[at:].strip()[:12]!r}")
            self.items.append((match.lastgroup, match.group(match.lastgroup)))
            at = match.end()

    def peek(self, ahead: int = 0) -> tuple:
        return self.items[self.at + ahead] if self.at + ahead < len(self.items) else (None, None)

    def take(self, *symbols: str) -> str | None:
        kind, value = self.peek()
        if kind == "symbol" and value in symbols:
            self.at += 1
            return value
        return None

    def emit(self, kind: str, value) -> None:
        self.out.append({"type": self.grammar.kinds[kind], "value": value})

    def formula(self) -> list[dict]:
        self.expression()
        while self.take(";"):
            self.expression()
        if self.at != len(self.items):
            raise EfxFormatError(f"the formula has {self.peek()[1]!r} where an operator belongs")
        return self.out

    def expression(self) -> None:
        self.product()
        while symbol := self.take("+", "-"):
            self.product()
            self.emit("Operator", self.grammar.operators[symbol])

    def product(self) -> None:
        self.unary()
        while symbol := self.take("*", "/", "%"):
            self.unary()
            self.emit("Operator", self.grammar.operators[symbol])

    def unary(self) -> None:
        if not self.take("-"):
            return self.power()
        if self.peek()[0] == "number" and self.peek(1) != ("symbol", "^"):
            self.emit("Constant", self.number(-1))
        else:
            self.unary()
            self.emit("UnaryOperator", self.grammar.negate)

    def power(self) -> None:
        self.atom()
        if self.take("^"):
            self.unary()
            self.emit("Operator", self.grammar.operators["^"])

    def number(self, sign: int) -> float:
        value = f32(sign * float(self.peek()[1]))
        self.at += 1
        if value in (float("inf"), float("-inf")):
            raise EfxFormatError("a formula number is beyond a 32-bit float")
        return value

    def atom(self) -> None:
        kind, value = self.peek()
        if kind == "number":
            return self.emit("Constant", self.number(1))
        self.at += 1
        if kind == "symbol" and value == "(":
            self.expression()
            if not self.take(")"):
                raise EfxFormatError("the formula lacks a closing parenthesis")
        elif kind == "name" and self.take("("):
            self.call(value)
        elif kind in ("name", "quoted"):
            self.emit("Variable", self.hashed(value))
        elif kind == "hash":
            self.emit("Variable", int(value, 16))
        else:
            raise EfxFormatError("the formula ends where a value belongs" if kind is None else
                                 f"the formula has {value!r} where a value belongs")

    def call(self, name: str) -> None:
        if name.casefold() not in self.grammar.functions:
            raise EfxFormatError(f"{name} is not a function this game's formulas have")
        number, name, count = self.grammar.functions[name.casefold()]
        given = 0
        if not self.take(")"):
            given = 1
            self.expression()
            while self.take(","):
                self.expression()
                given += 1
            if not self.take(")"):
                raise EfxFormatError(f"{name}( lacks a closing parenthesis")
        if given != count:
            raise EfxFormatError(f"{name} takes {count} values, not {given}")
        self.emit("Function", number)


def parse(text: str, grammar: Grammar, hashed: Callable[[str], int]) -> list[dict]:
    if not text.strip():
        raise EfxFormatError("the formula is empty")
    return _Parser(text, grammar, hashed).formula()


def variables(tokens: list[dict], grammar: Grammar, previous: list[dict] = ()) -> list[dict]:
    held = {entry["hashID"]: entry for entry in previous}
    engine = {entry["hashID"]: entry for entry in grammar.variables.values()}
    return [held.get(hashed) or engine.get(hashed) or {"hashID": hashed, "value": 0.0, "identifier": grammar.extern}
            for hashed in used_variables(tokens, grammar.kinds["Variable"])]


def string_formula(tokens: list[dict], kinds: dict[str, int], names: dict[int, str]) -> str:
    return " ".join(name_text(token["value"], names) if token["type"] == kinds["Variable"] else
                    '"' + token["text"].replace("\\", "\\\\").replace('"', '\\"') + '"' for token in tokens)


def parse_string(text: str, kinds: dict[str, int], hashed: Callable[[str], int]) -> list[dict]:
    out, at = [], 0
    while at < len(text.rstrip()):
        match = _TOKEN.match(text, at)
        kind = match.lastgroup if match else None
        if kind == "text":
            out.append({"type": kinds["Constant"], "text": re.sub(r"\\(.)", r"\1", match.group("text"))})
        elif kind in ("name", "quoted"):
            out.append({"type": kinds["Variable"], "value": hashed(match.group(kind))})
        elif kind == "hash":
            out.append({"type": kinds["Variable"], "value": int(match.group("hash"), 16)})
        else:
            raise EfxFormatError("a text formula holds quoted text and parameter names, not "
                                 f"{text[at:].strip()[:12]!r}")
        at = match.end()
    if not out:
        raise EfxFormatError("the formula is empty")
    return out
