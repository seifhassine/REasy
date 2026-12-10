"""Read-only hit effect preview for Monster Hunter Rise / Sunbreak."""

import argparse
from dataclasses import replace
from pathlib import Path, PurePosixPath
import sys

from PySide6.QtCore import QElapsedTimer, QRectF, Qt, QTimer
from PySide6.QtGui import QFont, QFontDatabase, QImage, QPainter
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QHBoxLayout,
    QLabel, QListWidget, QListWidgetItem, QMessageBox, QPushButton, QSlider,
    QSplitter, QVBoxLayout, QWidget,
)

from utils.resource_file_utils import ResourceResolutionContext, normalize_resource_path, resource_path_with_version
from .efx_file import EfxFile
from .format_registry import read_efx
from .hit_preview import Camera, FPS, HitEmitter, SUPPORTED_TYPES, emitter_type, render_hit
from .preview import load_uv_frames


DEFAULT_EFFECT = Path("natives/stm/vfx/editor/efd_cm/efd_0004_cm_00_0000.efx.2818730")
RISE_VERSIONS = {2621987, 2818730}


class RisePreviewFiles:
    def __init__(self, game_dir, effect):
        roots = [match.parent for match in effect.parents if match.name.casefold() == "natives"]
        if game_dir is not None and game_dir not in roots:
            roots.append(game_dir)
        self.loose = [ResourceResolutionContext(project_dir=str(root)) for root in roots]
        self.reader = None
        if game_dir is not None:
            paks = sorted(str(path) for path in game_dir.glob("*.pak"))
            if paks:
                from file_handlers.pak.reader import CachedPakReader
                self.reader = CachedPakReader.from_paks(paks, game="MHRise")

    def __call__(self, path):
        normalized = normalize_resource_path(path).casefold()
        if ".." in PurePosixPath(normalized).parts or ":" in normalized:
            raise ValueError(f"资源路径无效：{path}")
        for context in self.loose:
            loose = context.resolve(normalized, allow_selection_dialog=False)
            if loose is not None:
                return loose
        if self.reader is None:
            return None
        kind = next((k for k in ("uvs", "tex", "efx") if f".{k}" in normalized.rsplit("/", 1)[-1]), None)
        if kind is None:
            return None
        virtual = normalized if normalized.startswith("natives/stm/") else "natives/stm/" + normalized
        if kind != "efx":
            virtual = resource_path_with_version(virtual, kind, 7 if kind == "uvs" else 28)
        self.reader.prepare([virtual])
        stream = self.reader.get_file(virtual)
        return (virtual, stream.read()) if stream is not None else None


class HitCanvas(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 300)
        self.setToolTip("拖动旋转视角，滚轮缩放")
        self.camera = Camera()
        self.drag = None
        self.emitters = ()
        self.frame = 4
        self.exposure = 0.0
        self.bright = False
        self.bloom = True
        self.ribbon_uv = "v"
        self.ribbon_width = 1.0

    def paintEvent(self, event):
        ratio = min(1.0, 1100 / self.width(), 680 / self.height())
        size = (max(1, round(self.width() * ratio)), max(1, round(self.height() * ratio)))
        data = render_hit(self.emitters, self.frame, size=size, camera=self.camera,
                          exposure=self.exposure, bright=self.bright, bloom=self.bloom,
                          ribbon_uv=self.ribbon_uv, ribbon_width=self.ribbon_width)
        image = QImage(data.data, size[0], size[1], data.strides[0], QImage.Format.Format_RGB888)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(QRectF(self.rect()), image)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drag = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self.drag is not None:
            delta = event.position() - self.drag
            self.drag = event.position()
            self.camera = replace(self.camera, yaw=(self.camera.yaw - delta.x() * .45) % 360,
                                  pitch=max(-87, min(87, self.camera.pitch + delta.y() * .45)))
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.drag = None
            self.unsetCursor()

    def wheelEvent(self, event):
        self.camera = replace(self.camera, span=max(2, min(100, self.camera.span * .82 ** (event.angleDelta().y() / 120))))
        self.update()


class HitPreviewWindow(QWidget):
    def __init__(self, document, resolve, *, source=None, reload_document=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("崛起命中特效离线预览")
        self.resize(1060, 610)
        self.document = document
        self.resolve = resolve
        self.source = source
        self.reload_document = reload_document
        self.emitter_cache = {}
        self.texture_cache = {}
        self.canvas = HitCanvas()
        self.clock = QElapsedTimer()
        self.start_frame = 0
        self.timer = QTimer(self, interval=33)
        self.timer.timeout.connect(self._tick)

        layout = QVBoxLayout(self)
        bar = QHBoxLayout()
        if reload_document is not None:
            self._button(bar, "打开 EFX", self._open)
            self._button(bar, "重新读取", self._reload)
        self.layer_set = QComboBox()
        self.layer_set.setMinimumContentsLength(22)
        bar.addWidget(self.layer_set, 1)
        self._button(bar, "正看", lambda: self._set_camera(90, 0))
        self._button(bar, "斜看", lambda: self._set_camera(28, 12))
        self._button(bar, "重置视角", self._reset_camera)
        layout.addLayout(bar)

        center = QSplitter()
        center.addWidget(self.canvas)
        side = QWidget()
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(5, 0, 0, 0)
        side_layout.addWidget(QLabel("发射器"))
        self.layers = QListWidget()
        self.layers.setMinimumWidth(220)
        side_layout.addWidget(self.layers, 1)
        self.coverage = QLabel()
        self.coverage.setWordWrap(True)
        side_layout.addWidget(self.coverage)
        center.addWidget(side)
        center.setStretchFactor(0, 1)
        center.setSizes([795, 245])
        layout.addWidget(center, 1)

        play_bar = QHBoxLayout()
        self.play = QPushButton("播放")
        self.play.setCheckable(True)
        play_bar.addWidget(self.play)
        self._button(play_bar, "上一帧", lambda: self._step(-1))
        self._button(play_bar, "下一帧", lambda: self._step(1))
        self.speed = QComboBox()
        for label, speed in (("0.1×", .1), ("0.25×", .25), ("0.5×", .5), ("1×", 1.0)):
            self.speed.addItem(label, speed)
        self.speed.setCurrentIndex(3)
        play_bar.addWidget(self.speed)
        self.timeline = QSlider(Qt.Orientation.Horizontal)
        play_bar.addWidget(self.timeline, 1)
        self.frame_label = QLabel()
        self.frame_label.setMinimumWidth(110)
        play_bar.addWidget(self.frame_label)
        layout.addLayout(play_bar)

        light = QHBoxLayout()
        light.addWidget(QLabel("曝光"))
        self.exposure = QDoubleSpinBox()
        self.exposure.setRange(-4.0, 4.0)
        self.exposure.setSingleStep(.25)
        self.exposure.setSuffix(" EV")
        light.addWidget(self.exposure)
        self.bloom = QCheckBox("泛光")
        self.bloom.setChecked(True)
        self.bright = QCheckBox("亮背景")
        light.addWidget(self.bloom)
        light.addWidget(self.bright)
        self.ribbon_uv = QComboBox()
        self.ribbon_uv.addItem("条带 V 轴纵向", "v")
        self.ribbon_uv.addItem("条带 U 轴纵向", "u")
        self.ribbon_uv.setToolTip("按录制画面校准条带 UV 朝向，仅用于预览。")
        light.addWidget(self.ribbon_uv)
        self.ribbon_width = QDoubleSpinBox()
        self.ribbon_width.setRange(.1, 8.)
        self.ribbon_width.setValue(1.)
        self.ribbon_width.setSingleStep(.1)
        self.ribbon_width.setPrefix("条带宽度 ")
        self.ribbon_width.setSuffix("×")
        self.ribbon_width.setToolTip("校准屏幕上条带粗细，仅用于预览。")
        light.addWidget(self.ribbon_width)
        light.addStretch()
        self.file_label = QLabel()
        light.addWidget(self.file_label)
        layout.addLayout(light)

        self.layer_set.currentIndexChanged.connect(self._select)
        self.layers.itemChanged.connect(self._visible_layers)
        self.play.toggled.connect(self._play)
        self.timeline.valueChanged.connect(self._seek)
        self.speed.currentIndexChanged.connect(lambda: self._seek(self.timeline.value()))
        self.exposure.valueChanged.connect(self._lighting)
        self.bloom.toggled.connect(self._lighting)
        self.bright.toggled.connect(self._lighting)
        self.ribbon_uv.currentIndexChanged.connect(self._lighting)
        self.ribbon_width.valueChanged.connect(self._lighting)
        self._set_choices()

    def _button(self, layout, title, slot):
        button = QPushButton(title)
        button.clicked.connect(slot)
        layout.addWidget(button)

    def _set_choices(self, retain=None):
        self.layer_set.blockSignals(True)
        self.layer_set.clear()
        groups = {group.name: tuple(group["indices"]) for group in self.document.groups if group.name}
        large = next((indices for name, indices in groups.items() if name == "0:Slash_L"), ())
        critical = next((indices for name, indices in groups.items() if name.startswith("50:")), ())
        if large and critical:
            self.layer_set.addItem("斩击＋正会心", tuple(dict.fromkeys((*large, *critical))))
        for name, indices in groups.items():
            self.layer_set.addItem(f"组 · {name}", indices)
        for i, entry in enumerate(self.document.entries):
            if emitter_type(entry) in SUPPORTED_TYPES:
                self.layer_set.addItem(f"发射器 · {entry.name}", (i,))
        self.layer_set.setCurrentIndex(max(0, self.layer_set.findText(retain or "")))
        self.layer_set.blockSignals(False)
        self.file_label.setText(self.source.name if self.source else "REasy 编辑中的 EFX")
        if self.source:
            self.file_label.setToolTip(str(self.source))
        self._select()

    def _emitter(self, index, entry):
        if index not in self.emitter_cache:
            uv = next((a.body for a in entry.attributes if a.name == "UVSequence"), None)
            try:
                frames, rate = load_uv_frames(uv, self.resolve, textures=self.texture_cache)
                if not frames:
                    raise ValueError("无 UVS 纹理，程序化图形暂未预览")
                self.emitter_cache[index] = HitEmitter(entry, frames, rate), ""
            except (ValueError, OSError, IndexError, KeyError) as error:
                self.emitter_cache[index] = None, str(error)
        return self.emitter_cache[index]

    def _select(self):
        self.play.setChecked(False)
        self.layers.blockSignals(True)
        self.layers.clear()
        rendered, unavailable = [], []
        for index in self.layer_set.currentData() or ():
            if not 0 <= index < len(self.document.entries):
                unavailable.append(f"发射器索引 {index} 超出范围")
                continue
            entry = self.document.entries[index]
            kind = emitter_type(entry)
            item = QListWidgetItem(f"{index} · {entry.name}")
            if kind in SUPPORTED_TYPES:
                emitter, error = self._emitter(index, entry)
            else:
                emitter, error = None, kind or "无可绘制属性"
            if emitter is not None:
                item.setData(Qt.ItemDataRole.UserRole, index)
                item.setCheckState(Qt.CheckState.Checked)
                rendered.append(emitter)
            else:
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
                unavailable.append(f"{entry.name} · {error}")
            item.setToolTip(kind if not error else error)
            self.layers.addItem(item)
        self.layers.blockSignals(False)
        state = f"可预览 {len(rendered)} 层"
        if unavailable:
            state += f" · 跳过 {len(unavailable)} 层"
        self.coverage.setText(state + "\n使用近似的光照和混合；不模拟场景深度与遮挡")
        self.coverage.setToolTip("\n".join(unavailable))
        self.timeline.setRange(0, min(3600, max((round(e.last_frame) + 10 for e in rendered), default=40)))
        self.timeline.setValue(min(4, self.timeline.maximum()))
        self._seek(self.timeline.value())
        self._visible_layers()

    def _visible_layers(self):
        items = (self.layers.item(i) for i in range(self.layers.count()))
        self.canvas.emitters = tuple(self.emitter_cache[item.data(Qt.ItemDataRole.UserRole)][0]
                                     for item in items if item.checkState() == Qt.CheckState.Checked)
        self.canvas.update()

    def _lighting(self):
        self.canvas.exposure = self.exposure.value()
        self.canvas.bloom = self.bloom.isChecked()
        self.canvas.bright = self.bright.isChecked()
        self.canvas.ribbon_uv = self.ribbon_uv.currentData()
        self.canvas.ribbon_width = self.ribbon_width.value()
        self.canvas.update()

    def _set_camera(self, yaw, pitch):
        self.canvas.camera = replace(self.canvas.camera, yaw=yaw, pitch=pitch)
        self.canvas.update()

    def _reset_camera(self):
        self.canvas.camera = Camera()
        self.canvas.update()

    def _show_frame(self, value):
        self.canvas.frame = value
        self.frame_label.setText(f"{value:d} 帧 · {value / FPS:.2f} 秒")
        self.canvas.update()

    def _seek(self, value):
        self.start_frame = value
        self.clock.restart()
        self._show_frame(value)

    def _step(self, delta):
        self.play.setChecked(False)
        self.timeline.setValue(self.timeline.value() + delta)

    def _play(self, on):
        self.play.setText("暂停" if on else "播放")
        if on:
            self._seek(self.timeline.value())
            self.timer.start()
        else:
            self.timer.stop()

    def _tick(self):
        frame = int(self.start_frame + self.clock.elapsed() * FPS * self.speed.currentData() / 1000)
        frame %= self.timeline.maximum() + 1
        self.timeline.blockSignals(True)
        self.timeline.setValue(frame)
        self.timeline.blockSignals(False)
        self._show_frame(frame)

    def _load(self, path):
        try:
            document, resolver = self.reload_document(path)
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, "读取 EFX", str(error))
            return
        self.document, self.resolve, self.source = document, resolver, path
        self.emitter_cache.clear()
        self.texture_cache.clear()
        self._set_choices(retain=self.layer_set.currentText())

    def _open(self):
        path, _ = QFileDialog.getOpenFileName(self, "打开崛起 EFX", str(self.source.parent), "Rise EFX (*.efx.2818730 *.efx.2621987)")
        if path:
            self._load(Path(path))

    def _reload(self):
        self._load(self.source)


def open_document(path, game_dir):
    path = path.resolve()
    resolver = RisePreviewFiles(game_dir, path)
    if game_dir is not None and path == game_dir / DEFAULT_EFFECT and not path.is_file():
        packed = resolver(DEFAULT_EFFECT.as_posix())
        if packed is None:
            raise ValueError(f"游戏目录缺少命中特效资源：{path}")
        _, data = packed
    else:
        data = path.read_bytes()
    document = read_efx(data, str(path))
    if not isinstance(document, EfxFile) or document.version not in RISE_VERSIONS:
        raise ValueError("离线窗口支持 Rise / Sunbreak 的 EFX 资源。")
    return document, resolver


def use_chinese_font(app):
    if sys.platform != "win32":
        return
    import os
    font_path = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "msyh.ttc"
    if font_path.is_file():
        families = QFontDatabase.applicationFontFamilies(QFontDatabase.addApplicationFont(str(font_path)))
        if families:
            app.setFont(QFont(families[0], app.font().pointSize()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("effect", nargs="?", type=Path)
    parser.add_argument("--game-dir", type=Path)
    args = parser.parse_args(argv)
    game_dir = args.game_dir.resolve() if args.game_dir is not None else None
    if args.effect is None and game_dir is None:
        parser.error("specify an EFX path or --game-dir")
    path = args.effect.resolve() if args.effect else game_dir / DEFAULT_EFFECT
    app = QApplication(sys.argv[:1])
    app.setApplicationName("崛起命中特效离线预览")
    use_chinese_font(app)

    def load(source):
        return open_document(source, game_dir)

    try:
        document, resolver = load(path)
    except (ValueError, OSError) as error:
        QMessageBox.critical(None, "读取 EFX", str(error))
        return 1
    window = HitPreviewWindow(document, resolver, source=path, reload_document=load)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
