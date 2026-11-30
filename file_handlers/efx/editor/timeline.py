"""See docs/internals/efx-editor.md, Timeline."""

from __future__ import annotations

import html
import traceback
from dataclasses import dataclass, field
from functools import partial
from threading import Event

from PySide6.QtCore import QCoreApplication, QEvent, QPointF, QRectF, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPolygonF
from PySide6.QtWidgets import (QAbstractScrollArea, QComboBox, QFrame, QHBoxLayout, QLabel, QSpinBox, QToolTip,
                               QVBoxLayout, QWidget)

lazy import numpy as np

lazy from file_handlers.clip.editor.lanes import tick_step, ticks, tone
lazy from ui.background_jobs import BackgroundJobs
lazy from ui.curve_view import CURVE_COLORS
lazy from ui.editor_widgets import editor_strip, set_invalid, styled_label, tool_button
lazy from ui.search_popup import below

from ..errors import EfxFormatError
from ..motion import motion_rules
from ..playback import playback_rules
from ..playback.timeline import LIVES, SPAWNS, Timeline, Track
from ..schema import label
from .owner import OwnerPath

_NAMES, _HEAD, _ROW, _PAD, _INDENT, _RATE = 220, 22, 26, 8, 14, 60
_TINTS = (2, 1, 0)
_ORDER = (2, 1, 0)
_LEFT = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
_RIGHT = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
_PATHS = ("missing", "unread", "mesh", "table", "untabled", "program", "slots", "started", "extern")
_MARKS = {"start": "success", "pause_start": "success", "pause": "info", "resume": "info", "step": "info",
          "finish": "warning", "kill": "danger"}


translate = QCoreApplication.translate


@dataclass(slots=True, eq=False)
class Row:
    track: Track | None
    depth: int
    title: str
    peak: int = 0
    counts: list[int] = field(default_factory=list)
    bands: list[tuple[QPainterPath, QColor | None]] = field(default_factory=list)
    marks: list[tuple[int, int]] = field(default_factory=list)
    spans: list[tuple[int, int]] = field(default_factory=list)
    waits: list[tuple[int, int]] = field(default_factory=list)
    why: str = ""


def _runs(flags) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate(([0], np.asarray(flags, bool), [0]))))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _outline(values) -> list[QPointF]:
    edges = np.flatnonzero(np.diff(values)) + 1
    starts, ends = np.concatenate(([0], edges)), np.concatenate((edges, [len(values)]))
    return [QPointF(x, y) for x, y in zip(np.column_stack((starts, ends)).ravel().tolist(),
                                          np.repeat(values[starts], 2).tolist())]


def _band(low, high) -> QPainterPath:
    path = QPainterPath()
    path.addPolygon(QPolygonF(_outline(high) + _outline(low)[::-1]))
    path.closeSubpath()
    return path


def _row(track: Track, depth: int) -> Row:
    row = Row(track, depth, track.container.name)
    if not track.running:
        return row
    running, waiting = np.array(track.running), np.array(track.waiting)
    row.spans, row.waits = _runs(running > waiting), _runs(waiting)
    if not track.shows(LIVES):
        row.counts, row.peak = track.asked, max(track.asked)
        row.bands.append((_band(np.zeros(len(running)), np.array(track.asked) / max(row.peak, 1)), None))
        return row
    stages = np.array(track.stages)
    row.counts = stages.sum(0).tolist()
    row.peak, floor = max(row.counts), np.zeros(len(running))
    for at, top in zip(_ORDER, np.cumsum(stages[list(_ORDER)], 0) / max(row.peak, 1)):
        row.bands.append((_band(floor, top), QColor(CURVE_COLORS[_TINTS[at]])))
        floor = top
    row.marks = _runs(track.spawned)
    return row


def rows_of(tracks: list[Track], depth: int = 0) -> list[Row]:
    rows = []
    for track in tracks:
        rows.append(_row(track, depth))
        for launch in track.launches():
            for _, nested, _ in launch.plays:
                rows += rows_of(nested, depth + 1)
            rows += [Row(None, depth + 1, path, why=why) for why, path in launch.files]
    return rows


def _why(code: str, name: str) -> str:
    return {
        "none": translate("EfxTimeline", "It has no Spawn item, so it has no spawn schedule."),
        "untyped": translate("EfxTimeline", "It has no particle type item, so the game never runs it."),
        "later": translate("EfxTimeline", "{0} is not part of this preview yet."),
        "flat": translate("EfxTimeline", "{0} is not part of this preview in a 2D effect yet."),
        "unpicked": translate(
            "EfxTimeline", "Its {0} item stands before its FixRandomGenerator item, and how the game picks the seed "
                           "in that order was not read, so this preview does not show it."),
        "parent": translate("EfxTimeline", "It starts with the particles of {0}, whose lifetimes are not shown."),
        "mask": translate("EfxTimeline", "The game can switch it off through its emit mask. It is shown switched on."),
        "extern": translate(
            "EfxTimeline", "The game can set {0} while the effect plays. The preview uses the file's parameter list."),
        "off": translate(
            "EfxTimeline", "The maskBit of its {0} item is 0, which no emit mask switches on, so the game never "
                           "starts it."),
        "collide": translate("EfxTimeline", "{0} needs the scene, so collisions are not shown."),
        "bolt": translate(
            "EfxTimeline", "{0} starts effects where the alpha along its lightning bolt passes a threshold, and the "
                           "bolt's shape comes from how the particle moves in the update it spawns in, which this "
                           "preview does not follow."),
        "moving": translate("EfxTimeline", "It also spawns by the distance it moves, which is not shown."),
        "cloud": translate(
            "EfxTimeline", "{0} spawns as many particles as the owner's point cloud has points. This preview has no "
                           "owner with a point cloud, so it spawns none."),
        "scene": translate(
            "EfxTimeline", "{0} reads the wind or the emitter's speed. Here there is no wind and nothing moves, so "
                           "both are 0."),
        "motion": translate(
            "EfxTimeline", "{0} ends particles by how they move, which this preview does not follow yet."),
        "table": translate(
            "EfxTimeline", "How its particles run through the mesh parts depends on the AssignCSV table {0}, which "
                           "was not found beside this file or in the game's files."),
        "untabled": translate(
            "EfxTimeline", "How its particles run through the mesh parts depends on the AssignCSV table {0}, which "
                           "could not be read."),
        "missing": translate(
            "EfxTimeline", "Its particles end with the pattern sequence of {0}, which was not found beside this file "
                           "or in the game's files."),
        "unread": translate(
            "EfxTimeline", "Its particles end with the pattern sequence of {0}, which could not be read."),
        "mesh": translate(
            "EfxTimeline", "Its particles end after the last part of the mesh {0}, which was not found beside this "
                           "file or in the game's files."),
        "random": translate(
            "EfxTimeline", "Its GPU particles draw their life lengths from random numbers that this preview does not "
                           "follow yet."),
        "surface": translate(
            "EfxTimeline", "{0} ends particles where they meet the scene, which this preview does not have."),
        "projected": translate(
            "EfxTimeline", "{0} starts each particle only when a ray through the scene finds a surface for it, which "
                           "this preview does not have."),
        "program": translate(
            "EfxTimeline", "Its GPU particles run the shader {0} in place of the game's own programs, or stop where "
                           "the game cannot load it; this preview follows neither."),
        "slots": translate("EfxTimeline", "It can hold {0} particles at once, more than this preview can follow."),
        "started": translate(
            "EfxTimeline", "With the effects its particles start, it can hold more particles at once than this "
                           "preview can follow."),
        "outlived": translate(
            "EfxTimeline", "It can run on past the end shown while an effect it started lives: that effect has "
                           "particles whose lifetimes are not shown."),
        "file": translate(
            "EfxTimeline", "The action plays the file {0}, which was not found beside this file or in the game's "
                           "files."),
        "unplayed": translate(
            "EfxTimeline", "The action plays the file {0}, which could not be read as an effect of this file's "
                           "version."),
        "again": translate(
            "EfxTimeline", "The action plays the file {0} inside itself, which this preview does not follow again."),
    }[code].format(name)


def _player(code: str) -> tuple[str, str]:
    return {
        "start": (translate("EfxTimeline", "Start"), translate(
            "EfxTimeline", "Start the effect, as the game does to play it. A running effect starts over; in a "
                           "finishing one the emitters still running start spawning again.")),
        "pause_start": (translate("EfxTimeline", "Start paused"), translate(
            "EfxTimeline", "Start the effect paused: it waits until it is resumed or stepped.")),
        "pause": (translate("EfxTimeline", "Pause"), translate(
            "EfxTimeline", "Pause the effect: nothing in it moves until it is resumed, stepped, started, finished "
                           "or killed.")),
        "resume": (translate("EfxTimeline", "Resume"), translate("EfxTimeline", "Resume a paused effect.")),
        "step": (translate("EfxTimeline", "Step"), translate(
            "EfxTimeline", "Run one frame of the effect, then pause it. A finishing effect goes back to running, "
                           "and one that has ended starts again.")),
        "finish": (translate("EfxTimeline", "Finish"), translate(
            "EfxTimeline", "Finish the effect, as the game does to let it end: emitters stop spawning and held "
                           "particles are released.")),
        "kill": (translate("EfxTimeline", "Kill"), translate(
            "EfxTimeline", "Kill the effect, as the game does to remove it at once: every particle is gone, with "
                           "the effects its particles started.")),
    }[code]


def _played(row: Row, timeline: Timeline) -> list[str]:
    track = row.track
    if not track.running:
        return [translate("EfxTimeline", "It does not start in the shown frames.")]
    text = []
    if not row.depth and any(track.waiting):
        text.append(translate("EfxTimeline", "It starts to spawn at frame {0}.").format(sum(map(bool, track.waiting))))
    if track.shows(LIVES):
        text.append(translate(
            "EfxTimeline", "Particles spawned in the shown frames: {0}. Most alive at once: {1}.").format(
            sum(track.spawned), row.peak))
    else:
        text.append(translate(
            "EfxTimeline", "Only its spawn schedule is shown. Particles asked for in the shown frames: {0}.").format(
            sum(track.asked)))
        text += [_why(why, name if why in _PATHS else label(name)) for why, name in track.limits[LIVES]]
    if not (timeline.cut and len(track.running) == timeline.length and track.open):
        text.append(translate("EfxTimeline", "It ends at frame {0}.").format(track.ends[-1] + 1))
    elif track.endless and not timeline.finishing:
        text.append(translate("EfxTimeline", "It spawns without end until the effect is told to finish."))
    elif track.holding and not timeline.finishing:
        text.append(translate("EfxTimeline", "Its particles hold until the effect is told to finish."))
    else:
        text.append(translate("EfxTimeline", "It is still running at the end of the shown frames."))
    return text


def spread(values: list) -> str:
    held = np.asarray(values, np.float32)
    if held.ndim > 1:
        return "({0})".format(", ".join(spread(lane) for lane in held.T))
    real = held[~np.isnan(held)]
    if not real.size:
        return "NaN"
    low, high = (f"{value:.4g}" for value in (float(real.min()), float(real.max())))
    text = low if low == high else translate("EfxTimeline", "{0} to {1}").format(low, high)
    return text if real.size == held.size else translate("EfxTimeline", "{0}, or NaN").format(text)


def _timeline(*given, **named) -> Timeline:
    try:
        return Timeline(*given, **named)
    except EfxFormatError:
        raise
    except Exception as error:
        traceback.print_exc()
        raise RuntimeError(f"{type(error).__name__}: {error}") from None


def sentences(row: Row, timeline: Timeline) -> list[str]:
    track = row.track
    if track is None:
        return [_why(row.why, row.title)]
    text = [_why(why, name if why in ("parent", *_PATHS) else label(name)) for why, name in track.limits[SPAWNS]]
    text = text or _played(row, timeline)
    text += [_why(why, name if why in _PATHS else label(name)) for why, name in track.notes]
    if track.launch is not None and track.launch.action is not None:
        text.append(translate("EfxTimeline", "Its particles start the action {0}.").format(track.launch.action.name))
    if track.branch is not None and track.branch.action is not None:
        text.append(translate("EfxTimeline", "Its lightning bolts start the action {0}.").format(
            track.branch.action.name))
    return text


def summary(rows: list[Row], timeline: Timeline) -> str:
    tracks = [row.track for row in rows if row.track is not None and not row.depth]
    full = sum(track.shows(LIVES) for track in tracks)
    part = sum(track.shows(SPAWNS) for track in tracks) - full
    still = [track for track in tracks if len(track.running) == timeline.length and track.open]
    if not timeline.cut:
        ending = translate("EfxTimeline", "The effect ends at frame {0}.").format(timeline.end)
    elif any(track.endless or track.holding for track in still) and not timeline.finishing:
        ending = translate("EfxTimeline", "The effect does not end on its own: it runs until it is told to finish.")
    else:
        ending = translate("EfxTimeline", "The effect is still running after {0} frames.").format(timeline.length)
    return " ".join((translate(
        "EfxTimeline", "Emitters: {0}. Shown in full: {1}. Spawn schedule only: {2}. Not shown: {3}.").format(
        len(tracks), full, part, len(tracks) - full - part), ending))


class TimelineView(QAbstractScrollArea):
    def __init__(self, state, parent: QWidget | None = None):
        super().__init__(parent)
        self.state, self.timeline, self.actions, self.held, self.rows = state, None, {}, [], []
        self.span, self.zoomed, self.over, self.frame = (0.0, 1.0), False, None, -1
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.viewport().setMouseTracking(True)
        state.playback.frame_changed.connect(self._scrubbed)

    def _scrubbed(self, _frame: float) -> None:
        self.viewport().update()

    def _scrub(self, event) -> None:
        if event.buttons() & Qt.MouseButton.LeftButton and event.position().x() >= _NAMES and self.timeline is not None:
            self.state.playback.set_frame(int(self.span[0] + (event.position().x() - _NAMES) / self.scale()))

    def show_timeline(self, timeline: Timeline | None, actions: dict[int, str] | None = None) -> None:
        self.timeline, self.actions = timeline, actions or {}
        self.held = _runs(np.isin(np.arange(timeline.length), timeline.paused)) if timeline is not None else []
        self.rows = rows_of(timeline.tracks) if timeline is not None else []
        self.over, self.frame = None, -1
        self._set_span(*self.span) if self.zoomed else self.fit()
        self._ranges()

    def fit(self) -> None:
        self.zoomed = False
        self._set_span(0.0, float("inf"))

    def _set_span(self, low: float, high: float) -> None:
        length = max(self.timeline.length, 1) if self.timeline is not None else 1
        width = min(max(high - low, min(8, length)), length)
        low = min(max(low, 0.0), length - width)
        self.span, bar = (low, low + width), self.horizontalScrollBar()
        with QSignalBlocker(bar):
            bar.setRange(0, round(length - width))
            bar.setPageStep(round(width))
            bar.setValue(round(low))
        self.viewport().update()

    def _ranges(self) -> None:
        bar, room = self.verticalScrollBar(), self.viewport().height()
        bar.setRange(0, max(0, _HEAD + _ROW * len(self.rows) - room))
        bar.setPageStep(room)
        bar.setSingleStep(_ROW)

    def scrollContentsBy(self, _dx: int, _dy: int) -> None:
        low = self.horizontalScrollBar().value()
        if round(self.span[0]) != low:
            self.span = (low, low + self.span[1] - self.span[0])
        self.viewport().update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._ranges()

    def scale(self) -> float:
        return max(self.viewport().width() - _NAMES, 1) / (self.span[1] - self.span[0])

    def x_of(self, frame: float) -> float:
        return _NAMES + (frame - self.span[0]) * self.scale()

    def row_at(self, y: float) -> Row | None:
        at = int(y - _HEAD + self.verticalScrollBar().value()) // _ROW
        return self.rows[at] if y >= _HEAD and 0 <= at < len(self.rows) else None

    def reveal(self, row: Row) -> None:
        bar, top = self.verticalScrollBar(), self.rows.index(row) * _ROW
        bar.setValue(min(max(bar.value(), top + _ROW + _HEAD - self.viewport().height()), top))

    def chosen(self) -> set[int]:
        return {id(self.state.container_of(node)) for node in self.state.selection}

    def paintEvent(self, _event) -> None:
        painter, view = QPainter(self.viewport()), QRectF(self.viewport().rect())
        painter.fillRect(view, tone("canvas_bg"))
        if self.timeline is None:
            return painter.end()
        marks = [(frame, self.x_of(frame)) for frame in ticks(*self.span, tick_step(self.scale()))]
        painter.setPen(tone("canvas_grid_major"))
        for _, x in marks:
            painter.drawLine(QPointF(x, _HEAD), QPointF(x, view.bottom()))
        for start, end in self.held:
            painter.fillRect(QRectF(self.x_of(start), _HEAD, (end - start) * self.scale(), view.height()),
                             tone("info_soft"))
        chosen, top = self.chosen(), _HEAD - self.verticalScrollBar().value()
        for at, row in enumerate(self.rows):
            if -_ROW < top + at * _ROW - _HEAD and top + at * _ROW < view.bottom():
                self._paint_row(painter, row, QRectF(0, top + at * _ROW, view.width(), _ROW), chosen)
        self._paint_head(painter, view, marks)
        painter.end()

    def _paint_row(self, painter: QPainter, row: Row, rect: QRectF, chosen: set[int]) -> None:
        track, lane = row.track, rect.adjusted(_NAMES, 0, 0, 0)
        shown = track is not None and track.shows(SPAWNS)
        painter.save()
        painter.setClipRect(lane)
        if shown:
            self._paint_lane(painter, row, lane)
        else:
            painter.fillRect(lane.adjusted(0, 7, 0, -7), QBrush(tone("node_border"), Qt.BrushStyle.BDiagPattern))
        painter.restore()
        cell = QRectF(rect.left(), rect.top(), _NAMES, _ROW)
        painter.fillRect(cell, tone("node_bg"))
        if track is not None and id(track.container) in chosen:
            painter.fillRect(cell, tone("selection"))
        elif row is self.over:
            painter.fillRect(cell, tone("row_hover"))
        painter.setPen(tone("canvas_grid_major"))
        painter.drawLine(rect.bottomLeft(), rect.bottomRight())
        note = ""
        if shown and row.counts:
            note = str(row.counts[self.frame] if 0 <= self.frame < len(row.counts) else 0 if self.frame >= 0
                       else row.peak)
        text = cell.adjusted(_PAD + _INDENT * row.depth, 0, -_PAD, 0)
        painter.setPen(tone("text_muted" if self.frame >= 0 else "text_subtle"))
        painter.drawText(text, _RIGHT, note)
        painter.setPen(tone("text" if shown else "text_subtle"))
        room = text.width() - painter.fontMetrics().horizontalAdvance(note) - _PAD
        painter.drawText(text, _LEFT, painter.fontMetrics().elidedText(row.title, Qt.TextElideMode.ElideMiddle, room))

    def _paint_lane(self, painter: QPainter, row: Row, lane: QRectF) -> None:
        scale, chart, track = self.scale(), lane.adjusted(0, 7, 0, -6), row.track
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.translate(self.x_of(0), chart.bottom())
        painter.scale(scale, -chart.height())
        for path, color in row.bands:
            painter.fillPath(path, color or tone("text_subtle"))
        painter.restore()
        for runs, top, height, color in ((row.marks, lane.top() + 3, 2, "text_muted"),
                                         (row.waits, lane.bottom() - 4, 1, "node_border"),
                                         (row.spans, lane.bottom() - 5, 2, "text_subtle")):
            for start, end in runs:
                painter.fillRect(QRectF(self.x_of(start), top, max((end - start) * scale, 1), height), tone(color))
        if self.timeline.cut and len(track.running) == self.timeline.length and track.open:
            edge, middle = self.x_of(self.timeline.length), lane.center().y()
            painter.setBrush(tone("text_muted"))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawPolygon(QPolygonF([QPointF(edge - 7, middle - 4), QPointF(edge - 1, middle),
                                           QPointF(edge - 7, middle + 4)]))

    def _paint_head(self, painter: QPainter, view: QRectF, marks: list[tuple[float, float]]) -> None:
        painter.fillRect(QRectF(0, 0, view.width(), _HEAD), tone("node_header"))
        cell = QRectF(_PAD, 0, _NAMES - 2 * _PAD, _HEAD)
        painter.setPen(tone("text_subtle"))
        painter.drawText(cell, _LEFT, translate("EfxTimeline", "Emitter"))
        painter.drawText(cell, _RIGHT, translate("EfxTimeline", "most particles") if self.frame < 0 else translate(
            "EfxTimeline", "frame {0}, {1} s").format(self.frame, f"{self.frame / _RATE:.2f}"))
        painter.setClipRect(view.adjusted(_NAMES, 0, 0, 0))
        for frame, x in marks:
            painter.drawLine(QPointF(x, _HEAD - 5), QPointF(x, _HEAD))
            painter.drawText(QRectF(x + 4, 0, 90, _HEAD), _LEFT, f"{frame:g}")
        for frame, code in self.actions.items():
            painter.fillRect(QRectF(self.x_of(frame), 0, 1, view.height()), tone(_MARKS[code]))
        later = [code for frame, code in sorted(self.actions.items()) if frame >= self.timeline.length]
        if later:
            edge, middle = self.x_of(self.timeline.length), _HEAD / 2
            painter.setBrush(tone(_MARKS[later[0]]))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawPolygon(QPolygonF([QPointF(edge - 7, middle - 4), QPointF(edge - 1, middle),
                                           QPointF(edge - 7, middle + 4)]))
        if self.frame >= 0:
            painter.fillRect(QRectF(self.x_of(self.frame), 0, 1, view.height()), tone("text_muted"))
        if self.state.staged:
            painter.fillRect(QRectF(self.x_of(int(self.state.playback.frame)), 0, 2, view.height()), tone("accent"))
        painter.setClipping(False)
        painter.fillRect(QRectF(_NAMES - 1, 0, 1, view.height()), tone("node_border"))

    def _point(self, row: Row | None, frame: int) -> None:
        if row is not self.over or frame != self.frame:
            self.over, self.frame = row, frame
            self.viewport().update()

    def viewportEvent(self, event) -> bool:
        if event.type() != QEvent.Type.ToolTip:
            return super().viewportEvent(event)
        if event.pos().y() < _HEAD and event.pos().x() >= _NAMES:
            last = self.x_of(self.timeline.length) - 4
            QToolTip.showText(event.globalPos(), "<br>".join("<b>{0}</b>&nbsp; {1}<br>{2}".format(
                *map(html.escape, (_player(code)[0], translate("EfxTimeline", "frame {0}, {1} s").format(
                    frame, f"{frame / _RATE:.2f}"), _player(code)[1]))) for frame, code in sorted(self.actions.items())
                if abs(min(self.x_of(frame), last) - event.pos().x()) < 4), self.viewport())
            return True
        row = self.row_at(event.pos().y())
        if event.pos().x() >= _NAMES:
            frame = int(self.span[0] + (event.pos().x() - _NAMES) / self.scale())
            lines = [] if row is None or row.track is None else [
                html.escape(f"{label(slot)}: {spread(found[frame])}")
                for (_, slot), found in row.track.values.items() if frame in found]
            QToolTip.showText(event.globalPos(), "<b>{0}</b>&nbsp; {1}<br>{2}".format(
                html.escape(row.title), html.escape(translate("EfxTimeline", "frame {0}, {1} s").format(
                    frame, f"{frame / _RATE:.2f}")), "<br>".join(lines)) if lines else "", self.viewport())
            return True
        QToolTip.showText(event.globalPos(), "" if row is None else "<b>{0}</b><br>{1}".format(
            html.escape(row.title), html.escape(" ".join(sentences(row, self.timeline)))), self.viewport())
        return True

    def mouseMoveEvent(self, event) -> None:
        if self.timeline is None:
            return
        self._scrub(event)
        point = event.position()
        frame = int(self.span[0] + (point.x() - _NAMES) / self.scale()) if point.x() >= _NAMES else -1
        self._point(self.row_at(point.y()), frame if frame < self.timeline.length else -1)

    def leaveEvent(self, _event) -> None:
        self._point(None, -1)

    def mousePressEvent(self, event) -> None:
        self._scrub(event)
        row = self.row_at(event.position().y())
        if event.button() == Qt.MouseButton.LeftButton and row is not None and row.track is not None:
            self.state.select([row.track.container])

    def wheelEvent(self, event) -> None:
        if not event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            return super().wheelEvent(event)
        factor, (low, high) = 1.15 ** (-event.angleDelta().y() / 120), self.span
        anchor = low + (event.position().x() - _NAMES) / self.scale()
        self.zoomed = True
        self._set_span(anchor + (low - anchor) * factor, anchor + (high - anchor) * factor)
        event.accept()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_F:
            self.fit()
        else:
            super().keyPressEvent(event)


class PlayerList(QFrame):
    changed = Signal()

    def __init__(self, codes: tuple[str, ...], parent: QWidget):
        super().__init__(parent, Qt.WindowType.Popup)
        self.codes, self.lines = codes, []
        self.setFrameShape(QFrame.Shape.StyledPanel)
        column = QVBoxLayout(self)
        column.setContentsMargins(6, 6, 6, 6)
        column.addWidget(tool_button("add", "", self.add, text=self.tr("Add action")))

    def add(self, *_) -> None:
        line = QWidget(self)
        row, kind, frame = QHBoxLayout(line), QComboBox(line), QSpinBox(line)
        row.setContentsMargins(0, 0, 0, 0)
        for code in self.codes:
            kind.addItem(_player(code)[0], code)
            kind.setItemData(kind.count() - 1, _player(code)[1], Qt.ItemDataRole.ToolTipRole)
        kind.setCurrentIndex(self.codes.index("pause"))
        frame.setRange(0, 60 * _RATE - 1)
        frame.setValue(max((spin.value() for _, _, spin in self.lines), default=0) + _RATE)
        for widget in (kind, styled_label(self.tr("at frame"), tone="subtle"), frame,
                       tool_button("close", self.tr("Remove the action"), self.remove)):
            row.addWidget(widget)
        kind.currentIndexChanged.connect(self.changed)
        frame.valueChanged.connect(self.changed)
        self.layout().insertWidget(len(self.lines), line)
        self.lines.append((line, kind, frame))
        self.adjustSize()
        self.changed.emit()

    def remove(self, *_) -> None:
        line = self.sender().parentWidget()
        self.lines = [entry for entry in self.lines if entry[0] is not line]
        line.hide()
        line.deleteLater()
        self.adjustSize()
        self.changed.emit()

    def actions(self) -> dict[int, str]:
        return {frame.value(): kind.currentData() for _, kind, frame in self.lines}

    def mark(self, length: int, shown: int) -> None:
        past = self.tr("This frame is past the shown frames, so the action is not played.")
        ended = self.tr("The effect has ended before this frame, so the action does nothing.")
        for _, _, frame in self.lines:
            note = past if frame.value() >= shown else ended if frame.value() >= length else ""
            set_invalid(frame, bool(note))
            frame.setToolTip(note)


class TimelinePanel(QWidget):
    def __init__(self, state, parent: QWidget | None = None):
        super().__init__(parent)
        self.state, self.rules, self.stale = state, playback_rules(state.rules.version), True
        self.view = TimelineView(state, self)
        strip, row = editor_strip()
        self.sample, self.frames = QSpinBox(strip), QSpinBox(strip)
        self.player = PlayerList(tuple(code for code in _MARKS if code != "pause_start" or self.rules["player"][
            "pause_start"]), self)
        self.opener = tool_button("play", self.tr("What the game tells the effect to do, and at which frame: start, "
                                                  "pause, resume, step, finish or kill it."), self._open_player,
                                  text=self.tr("Player"))
        self.jobs, self.stopping = BackgroundJobs(self), Event()
        self.busy = styled_label(self.tr("Building the timeline…"), tone="subtle")
        self.busy.hide()
        self.sample.setRange(0, 999)
        self.frames.setRange(_RATE, 60 * _RATE)
        self.frames.setSingleStep(_RATE)
        self.frames.setValue(10 * _RATE)
        self.sample.setToolTip(self.tr("The game draws new random numbers each time it plays the effect. "
                                       "Each sample is one such run."))
        self.frames.setToolTip(self.tr("How many frames to show, at 60 frames per second."))
        row.addWidget(tool_button("fit", self.tr("Fit the shown frames (F). Ctrl+wheel zooms."), self.view.fit))
        for title, box in ((self.tr("Sample"), self.sample), (self.tr("Frames"), self.frames)):
            row.addWidget(styled_label(title, tone="subtle"))
            row.addWidget(box)
        row.addWidget(self.opener)
        row.addWidget(self.busy)
        row.addStretch(1)
        row.addWidget(QLabel("&nbsp;&nbsp;".join(
            f'<span style="color:{CURVE_COLORS[tint]}">&#9632;</span> {html.escape(title)}' for tint, title in zip(
                _TINTS, (self.tr("appearing"), self.tr("kept"), self.tr("vanishing")))), strip))
        foot, line = editor_strip(margins=(8, 4, 8, 4))
        self.details = QLabel(foot)
        self.details.setTextFormat(Qt.TextFormat.RichText)
        self.details.setWordWrap(True)
        line.addWidget(self.details, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        for widget, stretch in ((strip, 0), (self.view, 1), (foot, 0)):
            layout.addWidget(widget, stretch)
        self.timer, self.waiting = QTimer(self), QTimer(self)
        for timer, delay, slot in ((self.timer, 120, self.rebuild), (self.waiting, 300, self.busy.show)):
            timer.setSingleShot(True)
            timer.setInterval(delay)
            timer.timeout.connect(slot)
        state.changed.connect(self._changed)
        state.staging.connect(self._changed)
        state.selection_changed.connect(self._selected)
        for box in (self.sample, self.frames):
            box.valueChanged.connect(self._changed)
        self.player.changed.connect(self._changed)

    def _open_player(self, *_) -> None:
        self.player.move(below(self.opener))
        self.player.show()

    def _changed(self, *_) -> None:
        self.stale = True
        if self.isVisible() or self.state.staged:
            self.timer.start()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self.stale:
            self.rebuild()

    def rebuild(self) -> None:
        self.stale, actions, shown, library = False, self.player.actions(), self.frames.value(), self.state.library
        motion = motion_rules(self.state.rules.version) if self.state.staged else None
        self.stopping.set()
        self.stopping = Event()
        self.waiting.start()
        staged = self.state.staged
        self.jobs.start(partial(
            _timeline, self.state.document.effect, self.rules, self.sample.value(), shown, actions, uvs=library.uvs,
            found=library.found, files=library.effect, tables=library.table, stop=self.stopping.is_set, motion=motion,
            camera=self.state.camera, device=library.device() if staged else None,
            owner=OwnerPath(self.state.owner) if staged and self.state.owner else None,
            joints=self.state.cast()(shown) if staged and self.state.cast is not None else None,
            resources=library.resource if staged else None, mirror=staged and self.state.mirror,
            world=self.state.world, solid=self.state.solid,
            packs=library.packs(motion["draw"]) if motion is not None and "draw" in motion else None,
            view=self.state.view if staged else None,
            mesh=self.state.owner_mesh()() if staged and self.state.owner_mesh else None),
            partial(self._built, actions, shown), self._failed)

    def _built(self, actions: dict[int, str], shown: int, timeline: Timeline) -> None:
        self.waiting.stop()
        self.busy.hide()
        self.view.show_timeline(timeline, actions)
        self.player.mark(timeline.length, shown)
        self.state.timeline = None if self.stale else timeline
        self.state.played.emit()
        self._selected()

    def _failed(self, error: str) -> None:
        self.waiting.stop()
        self.busy.hide()
        self.view.show_timeline(None)
        self.state.timeline = None
        self.state.played.emit()
        self.details.setText(html.escape(self.tr("The timeline cannot be shown. {0}").format(error)))

    def cleanup(self) -> None:
        self.stopping.set()
        self.jobs.close()

    def _selected(self) -> None:
        view, container = self.view, self.state.container_of(self.state.current)
        if view.timeline is None:
            return
        row = next((row for row in view.rows if row.track is not None and row.track.container is container), None)
        if row is None:
            self.details.setText(html.escape(summary(view.rows, view.timeline)))
        else:
            self.details.setText("<b>{0}</b>&nbsp; {1}".format(
                html.escape(row.title), html.escape(" ".join(sentences(row, view.timeline)))))
            view.reveal(row)
        view.viewport().update()
