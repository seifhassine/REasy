"""Resolve resource version tags to validated binary layouts.

Version numbers identify formats; they are not an ordering of compatible
layouts. Unknown tags are accepted only when an existing reader proves a match.
"""
from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import Callable, Generic, Hashable, Iterable, Mapping, TypeVar


P = TypeVar('P')
T = TypeVar('T')


class VersionResolutionError(ValueError):
    pass


@dataclass(frozen=True)
class LayoutCandidate(Generic[P]):
    key: Hashable
    profile: P
    games: tuple[str, ...] = ()


@dataclass(frozen=True)
class VersionMatch:
    declared_version: Hashable | None
    layout: Hashable
    method: str
    games: tuple[str, ...] = ()


@dataclass(frozen=True)
class ResolvedLayout(Generic[T]):
    value: T
    match: VersionMatch


def resolve_layout(
    format_name: str,
    declared_version: Hashable | None,
    known: Mapping[Hashable, LayoutCandidate[P]],
    candidates: Iterable[LayoutCandidate[P]],
    read: Callable[[P], T],
    *,
    game: str | None = None,
    equivalent: Callable[[T], Hashable] | None = None,
    errors: tuple[type[Exception], ...] = (ValueError, EOFError, struct.error, IndexError, OverflowError),
) -> ResolvedLayout[T]:
    """Use a known identity directly, or probe distinct candidate layouts.

    Each probe must parse and validate a fresh document. Parser bugs outside
    ``errors`` remain visible. An ambiguous parse needs game context or equal
    semantic fingerprints; candidate order never decides between different data.
    """
    selected = known.get(declared_version)
    if selected is not None:
        return ResolvedLayout(read(selected.profile), VersionMatch(
            declared_version, selected.key, 'known', selected.games))

    unique = {candidate.key: candidate for candidate in candidates}
    matches = []
    failures = []
    for candidate in unique.values():
        try:
            value = read(candidate.profile)
        except errors as exc:
            failures.append(f'{candidate.key}: {exc}')
        else:
            matches.append((candidate, value))

    if game and len(matches) > 1:
        preferred = [item for item in matches if game.casefold() in
                     {name.casefold() for name in item[0].games}]
        if preferred:
            matches = preferred
    if len(matches) > 1 and equivalent is not None:
        fingerprints = [equivalent(value) for _, value in matches]
        if all(fingerprint == fingerprints[0] for fingerprint in fingerprints[1:]):
            # The readers agree on the complete serialized/semantic result.
            candidate, value = matches[0]
            games = tuple(dict.fromkeys(name for entry, _ in matches for name in entry.games))
            return ResolvedLayout(value, VersionMatch(declared_version, candidate.key, 'probe', games))
    if len(matches) == 1:
        candidate, value = matches[0]
        return ResolvedLayout(value, VersionMatch(declared_version, candidate.key, 'probe', candidate.games))
    if matches:
        layouts = ', '.join(str(candidate.key) for candidate, _ in matches)
        raise VersionResolutionError(
            f'{format_name} version {declared_version}: ambiguous layouts ({layouts})')
    detail = '; '.join(failures) or 'no implemented layouts'
    raise VersionResolutionError(
        f'{format_name} version {declared_version}: no matching layout ({detail})')
