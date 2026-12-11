"""Exact-profile dispatch for semantic GUI serializers."""

from __future__ import annotations

from .errors import GuiWriteError
from .model import GuiDocument
from .profiles import GuiFormatProfile, gui_profile_for_document


def serialize_gui(
    document: GuiDocument,
    *,
    profile: GuiFormatProfile | None = None,
) -> bytes:
    try:
        selected = profile or gui_profile_for_document(document)
    except ValueError as exc:
        raise GuiWriteError(str(exc)) from exc
    return selected.adapter.serialize(document, selected)
