"""See docs/internals/fchar-editor.md, Validation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from PySide6.QtCore import QCoreApplication

from .format import NONE, CommonData, Fighter

translate = QCoreApplication.translate


@dataclass(frozen=True, slots=True)
class Problem:
    text: str
    target: object
    error: bool = True


def _doubled(values) -> list:
    return [value for value, count in Counter(values).items() if count > 1]


def problems(model: Fighter | CommonData) -> list[Problem]:
    found = []
    tr = lambda text: translate("FcharValidation", text)
    if isinstance(model, CommonData):
        found += [Problem(tr("Id {0} is used twice").format(value), model) for value in _doubled(model.ids)]
        found += [Problem(tr("A GUID is used twice"), model) for _ in _doubled(model.guids)]
        return found
    found += [Problem(tr("Style id {0} is used twice").format(value), model)
              for value in _doubled(style.id for style in model.styles)]
    styles = {style.id for style in model.styles}
    for style in model.styles:
        if style.parent != NONE and style.parent not in styles:
            found.append(Problem(tr("Style {0}: parent style {1} does not exist").format(style.id, style.parent), style))
        ids = {action.id for action in style.actions}
        found += [Problem(tr("Style {0}: action id {1} is used twice").format(style.id, value), style)
                  for value in _doubled(action.id for action in style.actions)]
        for action in style.actions:
            if action.ref != NONE and action.ref not in ids:
                found.append(Problem(tr("Action {0}: reference action {1} is not in its style").format(
                    action.id, action.ref), action, False))
            for track in action.tracks:
                for start, end in track.spans:
                    if start >= end:
                        found.append(Problem(tr("Action {0}: a key does not end after it starts ({1} >= {2})").format(
                            action.id, start, end), track))
                    elif end > action.frames:
                        found.append(Problem(tr("Action {0}: a key ends after the action ({1} > {2} frames)").format(
                            action.id, end, action.frames), track, False))
                if [start for start, _ in track.spans] != sorted(start for start, _ in track.spans):
                    found.append(Problem(tr("Action {0}: a track's keys are not in start order").format(action.id),
                                         track, False))
                ordered = sorted(track.spans)
                if any(later[0] < earlier[1] for earlier, later in zip(ordered, ordered[1:])):
                    found.append(Problem(tr("Action {0}: keys of one track overlap").format(action.id), track, False))
    found += [Problem(tr("Data list id {0} is used twice").format(value), model)
              for value in _doubled(data.id for data in model.data)]
    for data in model.data:
        found += [Problem(tr("Data list {0}: id {1} is used twice").format(data.id, value), data)
                  for value in _doubled(data.ids)]
    found += [Problem(tr("Resource id {0} is used twice").format(value), model)
              for value in _doubled(resource_id for resource_id, _ in model.resources)]
    return found


def errors(model: Fighter | CommonData) -> list[Problem]:
    return [problem for problem in problems(model) if problem.error]
