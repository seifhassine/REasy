"""Read-only view of native EPV IDs, mount controls and effect resources."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QLineEdit, QSplitter, QTreeWidget,
                               QTreeWidgetItem, QMenu, QApplication, QMessageBox)

from utils.resource_file_utils import resolve_handler_resource_data, resource_context_for_handler

from .effect_inspection import effect_catalog, resource_references, element_arrays
from .inspection import scalar, type_name
from .rsz_data_types import ArrayData, StructData, ObjectData, UserDataData


class EffectBrowser(QWidget):
    def __init__(self, rsz, catalog, parent=None, *, handler=None):
        super().__init__(parent)
        self.rsz = rsz
        self.catalog = catalog
        self.handler = handler
        layout = QVBoxLayout(self)
        self.filter = QLineEdit(self)
        self.filter.setPlaceholderText(self.tr('Filter ID, container, joint or resource path'))
        layout.addWidget(self.filter)
        splitter = QSplitter(Qt.Orientation.Vertical, self)
        layout.addWidget(splitter)
        self.elements = QTreeWidget(splitter)
        self.elements.setHeaderLabels([self.tr('Container'), self.tr('ID'), self.tr('Fixed ID'), self.tr('Position'),
                                       self.tr('Joint'), self.tr('Resources')])
        self.elements.setRootIsDecorated(False)
        self.elements.setUniformRowHeights(True)
        self.elements.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.elements.customContextMenuRequested.connect(self._resource_menu)
        self.details = QTreeWidget(splitter)
        self.details.setHeaderLabels([self.tr('Field'), self.tr('Value')])
        self.details.setUniformRowHeights(True)
        splitter.setSizes([260, 360])
        self.filter.textChanged.connect(self._filter)
        self.elements.currentItemChanged.connect(self._select)
        self.refresh(catalog)

    def refresh(self, catalog=None):
        self.catalog = catalog = effect_catalog(self.rsz) if catalog is None else catalog
        rsz = self.rsz
        self.elements.clear()
        self.details.clear()
        rows = list(catalog['elements'])
        if not rows:
            roots = [c['instance'] for c in catalog['containers']] or list(dict.fromkeys(rsz.object_table))
            rows = [{'container': i, 'container_class': type_name(rsz, i), 'instance': i,
                     'position': None, 'id': None, 'fixed_id': None, 'controls': {}, 'references': resource_references(rsz, [i])}
                    for i in roots if i]
        for row in rows:
            item = QTreeWidgetItem(self.elements, [
                f"{row['container']}: {row['container_class']}",
                '' if row['id'] is None else str(row['id']),
                '' if row['fixed_id'] is None else str(row['fixed_id']),
                '' if row['position'] is None else str(row['position']),
                str(row['controls'].get('JointName', '')),
                '\n'.join(dict.fromkeys(ref['path'] for ref in row['references']))])
            item.setData(0, Qt.ItemDataRole.UserRole, row)
            selectors = next((c['selectors'] for c in catalog['containers'] if c['instance'] == row['container']), {})
            item.setToolTip(0, '\n'.join(f'{key}: {value}' for key, value in selectors.items()))
        self._filter(self.filter.text())
        first = next((self.elements.topLevelItem(i) for i in range(self.elements.topLevelItemCount())
                      if not self.elements.topLevelItem(i).isHidden()), None)
        self.elements.setCurrentItem(first)

    def _filter(self, text):
        text = text.casefold().strip()
        for i in range(self.elements.topLevelItemCount()):
            item = self.elements.topLevelItem(i)
            item.setHidden(text not in ' '.join(item.text(c) for c in range(self.elements.columnCount())).casefold())

    def _select(self, item, _previous):
        self.details.clear()
        if item is None:
            return
        row = item.data(0, Qt.ItemDataRole.UserRole)
        self._instance(self.details, row['instance'], set())

    def _resource_menu(self, position):
        item = self.elements.itemAt(position)
        if item is None:
            return
        row = item.data(0, Qt.ItemDataRole.UserRole)
        paths = list(dict.fromkeys(ref['path'] for ref in row['references']))
        if not paths:
            return
        menu = QMenu(self)
        copy = menu.addAction(self.tr('Copy resource paths'))
        copy.triggered.connect(lambda: QApplication.clipboard().setText('\n'.join(paths)))
        app = getattr(self.handler, 'app', None)
        if callable(getattr(app, 'add_tab', None)):
            for path in paths:
                action = menu.addAction(self.tr('Open {path}').format(path=path))
                action.triggered.connect(lambda _checked=False, p=path: self.open_resource(p))
        menu.exec(self.elements.viewport().mapToGlobal(position))

    def open_resource(self, path):
        result = resolve_handler_resource_data(self.handler, path, self)
        if result is None:
            QMessageBox.warning(self, self.tr('Resource not found'), path)
            return
        source, data = result
        self.handler.app.add_tab(source, data, resource_context=resource_context_for_handler(self.handler))

    def _instance(self, parent, index, seen):
        if not index:
            return
        if not 0 < index < len(self.rsz.instance_infos):
            raise ValueError(f'Invalid RSZ reference: {index}')
        node = QTreeWidgetItem(parent, [type_name(self.rsz, index), f'Instance {index}'])
        if index in seen:
            return
        seen.add(index)
        external = self.rsz._rsz_userdata_dict.get(index)
        if external is not None:
            QTreeWidgetItem(node, [self.tr('UserData'), self.rsz.get_rsz_userdata_string(external)])
        for name, field in self.rsz.parsed_elements.get(index, {}).items():
            self._field(node, name, field, seen)
        node.setExpanded(True)

    def _field(self, parent, name, field, seen):
        if isinstance(field, (ArrayData, StructData)):
            node = QTreeWidgetItem(parent, [name, f'[{len(field.values)}]'])
            for index, value in enumerate(field.values):
                self._field(node, str(index), value, seen)
        elif isinstance(field, dict):
            node = QTreeWidgetItem(parent, [name, ''])
            for key, value in field.items():
                self._field(node, key, value, seen)
        else:
            node = QTreeWidgetItem(parent, [name, str(scalar(field))])
            if isinstance(field, (ObjectData, UserDataData)):
                self._instance(node, field.value, seen)
        node.setToolTip(0, getattr(field, 'orig_type', ''))


def create_effect_browser(rsz, parent=None, *, handler=None):
    roots = [type_name(rsz, i) for i in rsz.object_table if i]
    if not next(element_arrays(rsz), None) and not any('EffectParam' in name for name in roots):
        return None
    return EffectBrowser(rsz, effect_catalog(rsz), parent, handler=handler)
