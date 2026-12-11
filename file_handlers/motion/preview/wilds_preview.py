"""Wilds source-rig playback and an explicit Rise hunter retarget target."""
from dataclasses import replace

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QPushButton, QTreeWidget, QTreeWidgetItem

from .widget import MotListPreviewWidget
from .mhr_assets import MhrAssetLoader
from .assembly_renderer import MotionAssemblyRenderer
from ..evaluation.wilds_retarget import wilds_to_rise
from ..wilds.weapons import WILDS_WEAPONS, wilds_weapon_family  # WILDS_WEAPONS stays importable here
from ..wilds.events import weapon_hold_keys
from ..mhr.attachments import weapon_attachment
from ..mot_clip.model import ClipProperty, ClipPropertyType, ClipKey


class WildsPreview(MotListPreviewWidget):
    weapon_family = staticmethod(wilds_weapon_family)
    def __init__(self, handler, *, viewport_factory=None):
        self._asset_loader = None
        self._assets = None
        self._family = None
        self._mount_cache = None
        super().__init__(handler, **({'viewport_factory': viewport_factory} if viewport_factory is not None else {}))
        self._scene_renderer = MotionAssemblyRenderer(self.viewport, attachment_resolver=self.attachment_resolver)
        self.motion_changed.connect(lambda motion: self._scene_renderer.set_motion(motion))
        self._scene_renderer.set_motion(self.current_motion)
        self.retarget_button = QPushButton(self.tr('Retarget to Rise hunter'), self)
        self.retarget_button.clicked.connect(self.load_rise_target)
        self.rig_pane.add_widget(self.retarget_button)
        from ..wilds.codec import WILDS_MOTION_FORMAT_CODECS
        from ..format_codec import base_motion_codec
        if base_motion_codec(handler.motlist_file.codec) in WILDS_MOTION_FORMAT_CODECS:
            self.clip_tree = QTreeWidget(self)
            self.clip_tree.setHeaderLabels([self.tr('CLIP (read only)'), self.tr('Value')])
            self.clip_tree.itemDoubleClicked.connect(self._seek_clip_key)
            self.rig_pane.add_widget(self.clip_tree, 1)
            self.motion_changed.connect(self._show_clips)
            self._show_clips(self.current_motion)
        QTimer.singleShot(0, self.load_rise_target)

    def _overrides(self, motion):
        entry = self.current_entry
        if entry is not None and 0 <= entry.slot_index < len(self.handler.model.slots):
            slot = self.handler.model.slots[entry.slot_index]
            if slot.payload is not None and slot.payload.value is motion:
                return slot.overrides
        return ()

    def attachment_resolver(self, part, motion, frame, *, default_properties):
        overrides = self._overrides(motion)
        identity = id(motion), tuple(id(p) for _, p in default_properties), tuple(id(s) for s in overrides)
        if self._mount_cache is None or self._mount_cache[0] != identity:
            keys = weapon_hold_keys(motion, dict(default_properties), overrides=overrides)
            properties = {} if keys is None else {
                hand: ClipProperty(f'_{hand}Wp', ClipPropertyType.S32,
                                   keys=[ClipKey(time, value=value) for time, value in keys[f'_{hand}Wp']])
                for hand in ('left', 'right')}
            self._mount_cache = identity, properties
        return weapon_attachment(part, self._mount_cache[1], frame, default_properties=default_properties)

    def _show_clips(self, motion):
        self.clip_tree.clear()
        if motion is None:
            return
        def add_node(parent, node):
            row = QTreeWidgetItem(parent, [node.name])
            def add_property(parent, prop):
                item = QTreeWidgetItem(parent, [prop.name, prop.property_type.name])
                for key in [*prop.keys, *prop.extra_keys]:
                    key_row = QTreeWidgetItem(item, [f'{key.frame:g}', str(key.value)])
                    key_row.setData(0, Qt.ItemDataRole.UserRole, key.frame)
                    key_row.setToolTip(0, key.interpolation.name)
                for child in prop.children:
                    add_property(item, child)
            for prop in node.properties:
                add_property(row, prop)
            for child in node.children:
                add_node(row, child)
        for scope, sequences in (('Motion', motion.sequences), ('Override', self._overrides(motion))):
            for index, seq in enumerate(sequences):
                parent = QTreeWidgetItem(self.clip_tree, [f'{scope} {index}: {seq.category.name}'])
                for node in seq.clip.root.children:
                    add_node(parent, node)

    def _seek_clip_key(self, item, _column):
        frame = item.data(0, Qt.ItemDataRole.UserRole)
        if frame is not None:
            self.playback._on_frame_changed(frame)

    def load_rise_target(self):
        if self._cleaned or self._asset_loader is not None:
            return
        family = self.weapon_family(self.handler.model.name)
        if family is None:
            self._show_error(self.tr('Select a hunter weapon animation list for Rise retargeting.'))
            return
        self._family = family
        self.retarget_button.setEnabled(False)
        loader = MhrAssetLoader(self.handler, family, assets=self._assets, parent=self)
        self._asset_loader = loader
        loader.loaded.connect(self._rise_loaded)
        loader.failed.connect(self._rise_failed)
        loader.finished.connect(lambda: self._release_loader(loader))
        loader.start()

    def _rise_loaded(self, assets, target):
        if not self._cleaned:
            self._assets = assets
            self.set_target(replace(target, label='Wilds → '+target.label),
                            retarget=wilds_to_rise(self._family))

    def _rise_failed(self, message):
        if not self._cleaned:
            self._show_error(message)

    def _release_loader(self, loader):
        if self._asset_loader is loader:
            self._asset_loader = None
        self.retarget_button.setEnabled(True)
        loader.deleteLater()

    def _status_text(self, snapshot):
        version = self.handler.motlist_file.profile.mot_clip.version
        return super()._status_text(snapshot) + self.tr(' · Read only · CLIP {version}').format(version=version)

    def cleanup(self):
        if self._asset_loader is not None and self._asset_loader.isRunning():
            self._asset_loader.wait()
        super().cleanup()
