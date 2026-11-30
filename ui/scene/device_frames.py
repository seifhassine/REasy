from __future__ import annotations

import threading
from collections.abc import Callable
lazy from ctypes import wintypes

lazy import numpy as np
from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QWidget

# Also the strand step rate when uncapped: each step is an image, so steps need a rate to pace them.
LIMIT_MOST = 240

_WM_NCHITTEST, _WM_DESTROY, _HTTRANSPARENT = 0x0084, 0x0002, -1
_PREVIEW_MOST = 640


def preview_image(pixels) -> QImage | None:
    if not isinstance(pixels, np.ndarray):
        return None
    height, width = pixels.shape[:2]
    image = QImage(pixels, width, height, width * 4, QImage.Format.Format_RGBX8888)
    if max(width, height) <= _PREVIEW_MOST:
        return image.copy()
    return image.scaled(_PREVIEW_MOST, _PREVIEW_MOST, Qt.KeepAspectRatio, Qt.SmoothTransformation)


class FrameWindow(QWidget):
    window_changed = Signal(int)
    image_wanted = Signal()

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        for attribute in (Qt.WA_NativeWindow, Qt.WA_PaintOnScreen, Qt.WA_NoSystemBackground,
                          Qt.WA_TransparentForMouseEvents, Qt.WA_DontCreateNativeAncestors):
            self.setAttribute(attribute)
        self.setFocusPolicy(Qt.NoFocus)
        self.last_frame: QImage | None = None

    def paintEngine(self):
        return None

    def paintEvent(self, _event):
        if self.last_frame is not None and not self.isVisible():
            painter = QPainter(self)
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            painter.drawImage(self.rect(), self.last_frame)

    def pixels(self) -> tuple[int, int]:
        size = self.size() * self.devicePixelRatioF()
        return size.width(), size.height()

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.WinIdChange:
            self.window_changed.emit(int(self.effectiveWinId() or 0))
        return super().event(event)

    def nativeEvent(self, kind, message):
        if bytes(kind) == b"windows_generic_MSG":
            sent = wintypes.MSG.from_address(int(message))
            if sent.message == _WM_NCHITTEST:
                return True, _HTTRANSPARENT
            if sent.message == _WM_DESTROY:
                self.window_changed.emit(0)
        return super().nativeEvent(kind, message)


class Presenter:
    def __init__(self):
        self._lock = threading.Lock()
        self._window: int | None = None
        self._showing: tuple[object, int] | None = None

    def place(self, window: int | None) -> None:
        with self._lock:
            if window != self._window:
                self._hide()
                self._window = window

    def show(self, scene, image) -> None:
        """``image`` is a texture of the device's ``scene``."""
        with self._lock:
            if self._window is None:
                return
            if self._showing != (scene, self._window):
                self._hide()
            scene.show(self._window, image)
            self._showing = (scene, self._window)

    def hide(self) -> None:
        """Needed before a shown scene leaves the device."""
        with self._lock:
            self._hide()

    def _hide(self) -> None:
        if self._showing is not None:
            scene, window = self._showing
            scene.hide(window)
            self._showing = None


class RenderThread(threading.Thread):
    def __init__(self, drawer, finished: Callable[[RenderThread, tuple, object], None],
                 read: Callable[[RenderThread, object], None]):
        super().__init__(name="Viewport frames", daemon=True)
        self._drawer, self._finished, self._read = drawer, finished, read
        self._condition = threading.Condition()
        self._wanted: tuple | None = None
        self._reading = False
        self._stopping = False

    def ask(self, request: tuple) -> None:
        with self._condition:
            self._wanted = request
            self._condition.notify()

    def read_back(self) -> None:
        with self._condition:
            self._reading = True
            self._condition.notify()

    def stop(self) -> None:
        with self._condition:
            self._stopping = True
            self._condition.notify()

    def run(self) -> None:
        while True:
            with self._condition:
                while self._wanted is None and not self._reading and not self._stopping:
                    self._condition.wait()
                if self._stopping:
                    break
                request, self._wanted = self._wanted, None
                reading, self._reading = self._reading, False
            if request is not None:
                try:
                    result = self._drawer.draw(*request)
                    self._drawer.show()
                except Exception as exc:  # noqa: BLE001
                    result = exc.with_traceback(None)
            if reading:
                try:
                    image = self._drawer.image()
                except Exception as exc:  # noqa: BLE001
                    image = exc.with_traceback(None)
            # Once stopped, the receiver may be gone.
            with self._condition:
                if self._stopping:
                    break
                if request is not None:
                    self._finished(self, request, result)
                if reading:
                    self._read(self, image)
        self._drawer.close()


__all__ = ["LIMIT_MOST", "FrameWindow", "Presenter", "RenderThread", "preview_image"]
