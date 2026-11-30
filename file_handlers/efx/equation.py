"""See docs/internals/efx-format.md."""

from __future__ import annotations

import struct

from .errors import EfxFormatError
from .stream import Cursor, terminated


def used_variables(tokens: list[dict], kind: int) -> list[int]:
    return list(dict.fromkeys(token["value"] for token in tokens if token["type"] == kind))


def read_solver(cursor: Cursor, rules) -> dict:
    records = rules.records
    head = records["solver_header"]
    solver = head.decode(cursor.take(head.size), 0)
    variables, count = solver.pop("varNum"), solver.pop("tokenNum")
    if solver.get("solverType"):
        solver["tokens"] = [_read_string_token(cursor, records, rules.string_tokens) for _ in range(count)]
        if variables != len(used_variables(solver["tokens"], rules.string_tokens["Variable"])):
            raise EfxFormatError(f"a string solver declares {variables} variables, its tokens use another number")
        return solver
    token, variable = records["solver_token"], records["solver_variable"]
    solver["variables"] = variable.decode_table(cursor.take(variable.size * variables), 0, variables)
    solver["tokens"] = token.decode_table(cursor.take(token.size * count), 0, count)
    if not {entry["type"] for entry in solver["tokens"]} <= set(rules.tokens.values()):
        raise EfxFormatError("an equation token type is not a via.eq.Token.Type")
    if [entry["hashID"] for entry in solver["variables"]] != used_variables(solver["tokens"], rules.tokens["Variable"]):
        raise EfxFormatError("a solver's variables are not the ones its tokens use, in the order of first use")
    return solver


def _read_string_token(cursor: Cursor, records, kinds: dict[str, int]) -> dict:
    head = records["string_token"]
    token = head.decode(cursor.take(head.size), 0)
    if token["type"] == kinds["Constant"]:
        return {**token, "text": terminated(cursor.take(cursor.u32()), "utf-16-le", "string solver constant")}
    if token["type"] == kinds["Variable"]:
        return {**token, "value": cursor.u32()}
    raise EfxFormatError(f"string solver token type {token['type']} is neither Constant nor Variable")


def write_solver(solver: dict, rules) -> bytes:
    records = rules.records
    head, tokens = records["solver_header"], solver["tokens"]
    fields = {key: value for key, value in solver.items() if key not in ("variables", "tokens")}
    if set(fields) != head.names - {"varNum", "tokenNum"}:
        raise EfxFormatError("a solver's header fields must be those of its version's solver header")
    if solver.get("solverType"):
        kinds = rules.string_tokens
        out = [head.encode({**fields, "varNum": len(used_variables(tokens, kinds["Variable"])),
                            "tokenNum": len(tokens)})]
        for token in tokens:
            out.append(records["string_token"].encode({"type": token["type"]}))
            if token["type"] == kinds["Constant"]:
                data = (token["text"] + "\0").encode("utf-16-le")
                out.append(struct.pack("<I", len(data)) + data)
            else:
                out.append(struct.pack("<I", token["value"]))
        return b"".join(out)
    held = {variable["hashID"]: variable for variable in solver["variables"]}
    used = used_variables(tokens, rules.tokens["Variable"])
    if (missing := next((hashed for hashed in used if hashed not in held), None)) is not None:
        raise EfxFormatError(f"a solver uses variable 0x{missing:08X} without declaring it")
    return b"".join([head.encode({**fields, "varNum": len(used), "tokenNum": len(tokens)}),
                     *(records["solver_variable"].encode(held[hashed]) for hashed in used),
                     *map(records["solver_token"].encode, tokens)])
