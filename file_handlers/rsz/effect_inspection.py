"""Read-only EPV catalogs and resource references, including stripped field names."""
import re
from collections import deque

from .inspection import fields_record, scalar, type_name
from .rsz_data_types import ArrayData, StructData, ObjectData, UserDataData


RESOURCE_PATH = re.compile(r'\.(efx|pfb|user)(?:\.\d+)?(?:\.(?:stm|x64))?$', re.IGNORECASE)
CONTROLS = ('JointName', 'RelationType', 'ParentDegree', 'UnparentFrame', 'Offset',
            'Rotation', 'Scale', 'LifeFrame', 'DelayFrame', 'LoopFrame', 'PlaySpeed')


def _element_type(native):
    prefix = 'System.Collections.Generic.List`1<'
    if native.startswith(prefix) and native.endswith('>'):
        return native[len(prefix):-1]
    return native[:-2] if native.endswith('[]') else native


def element_arrays(rsz):
    """Use declared element types; OBT calls the Elements field ``v1``."""
    for index, fields in rsz.parsed_elements.items():
        name = type_name(rsz, index)
        if '.EPV' not in name:
            continue
        definition = rsz.type_registry.get_type_info(rsz.instance_infos[index].type_id)
        for field_def in definition.get('fields', []):
            native = _element_type(field_def.get('original_type', ''))
            field = fields.get(field_def['name'])
            if ('.EPV' in native and native.endswith('.Element') and isinstance(field, ArrayData)
                    and field.element_class is ObjectData):
                yield index, name, field_def['name'], field, native


def resource_references(rsz, roots=None):
    """Keep the physical instance and field path for each resource reference."""
    pending = deque(rsz.parsed_elements if roots is None else roots)
    seen, result = set(), []

    def record(value, instance, field):
        if isinstance(value, str) and (match := RESOURCE_PATH.search(value.rstrip('\0'))):
            result.append({'instance': instance, 'field': field, 'path': value.rstrip('\0'),
                           'kind': match.group(1).lower()})

    def visit(value, instance, field):
        if isinstance(value, (ObjectData, UserDataData)):
            if value.value:
                if not 0 < value.value < len(rsz.instance_infos):
                    raise ValueError(f'Invalid effect graph reference {instance}.{field}: {value.value}')
                pending.append(value.value)
        elif isinstance(value, (ArrayData, StructData)):
            for position, item in enumerate(value.values):
                visit(item, instance, f'{field}[{position}]')
        elif isinstance(value, dict):
            for name, item in value.items():
                visit(item, instance, f'{field}.{name}')
        else:
            record(getattr(value, 'value', None), instance, field)

    while pending:
        index = pending.popleft()
        if index in seen or not index:
            continue
        if not 0 < index < len(rsz.instance_infos):
            raise ValueError(f'Invalid effect graph root: {index}')
        seen.add(index)
        external = rsz._rsz_userdata_dict.get(index)
        if external is not None:
            record(rsz.get_rsz_userdata_string(external), index, '$userdata')
        for name, field in rsz.parsed_elements.get(index, {}).items():
            visit(field, index, name)
    return result


def effect_catalog(rsz, *, root=None, element_id=None, fixed_id=None, include_fields=False):
    containers, elements, enums = [], [], {}
    for index, name, field_name, array, native in element_arrays(rsz):
        if root is not None and index != root:
            continue
        fields = rsz.parsed_elements[index]
        container = {'instance': index, 'class': name, 'field': field_name,
                     'element_type': native, 'count': len(array.values),
                     'selectors': {key: scalar(fields[key]) for key in ('TypeID_Fixed', 'CategoryID_Fixed', 'TagNameHash')
                                   if key in fields}}
        containers.append(container)
        for position, item in enumerate(array.values):
            instance = item.value
            if instance and not 0 < instance < len(rsz.instance_infos):
                raise ValueError(f'Invalid EPV element reference: {index}.{field_name}[{position}]={instance}')
            values = rsz.parsed_elements.get(instance, {})
            identity = scalar(values['ID']) if 'ID' in values else None
            fixed = scalar(values['ElementID_Fixed']) if 'ElementID_Fixed' in values else None
            if element_id is not None and identity != element_id:
                continue
            if fixed_id is not None and fixed != fixed_id:
                continue
            row = {'container': index, 'container_class': name, 'position': position,
                   'instance': instance, 'class': type_name(rsz, instance) if instance else None,
                   'id': identity, 'fixed_id': fixed,
                   'controls': {key: scalar(values[key]) for key in CONTROLS if key in values},
                   'references': resource_references(rsz, [instance]) if instance else []}
            if include_fields:
                row['fields'] = fields_record(values, rsz.type_registry, enums)
            elements.append(row)
    if root is not None and not containers:
        raise ValueError(f'Instance {root} is not an EPV element container')
    return {'containers': containers, 'elements': elements,
            'references': resource_references(rsz),
            'resource_table': list(rsz._resource_str_map.values()), 'enums': enums}
