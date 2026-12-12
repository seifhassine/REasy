"""Translate one Ascendance EPV element into the native Rise provider graph."""
from copy import deepcopy
import math
import struct
import uuid

from .effect_elements import ROOT_TYPE, find_root
from .effect_inspection import element_arrays
from .graph_copy import copy_graph
from .inspection import scalar, type_name
from .rsz_data_types import ArrayData, GuidData, ObjectData, RawBytesData, StringData
from .rsz_file import RszFile, RszInstanceInfo, RszResourceInfo
from .utils.rsz_field_utils import create_field_value_from_definition

ELEMENT = ROOT_TYPE + '.Element'
EXTERN = 'via.effect.script.EffectCustomExternParameter'
CHILDREN = {'GroupInfoList': 'via.effect.script.EPVDataElement.GroupInfo',
            'GroupNameParameters': 'via.effect.script.GroupNameParameter',
            'ExternParameters': EXTERN, 'LODLevels': 'via.effect.script.EffectManager.LODInfo'}


def _fields(graph, name):
    definition, type_id = graph.type_registry.find_type_by_name(name)
    if not definition:
        raise ValueError(f'No Rise definition for {name}')
    info = RszInstanceInfo()
    info.type_id = type_id
    info.crc = int(definition['crc'], 16)
    fields = {f['name']: create_field_value_from_definition(f)[1] for f in definition['fields']}
    return info, fields


def _extern_word(field, fmt):
    # OBT DATA words that happen to match earlier instance IDs may be
    # classified as references. They represent scalar bits in this structure.
    if isinstance(field, RawBytesData):
        raw = field.raw_bytes
    elif isinstance(field, ObjectData):
        raw = struct.pack('<I', field.value)
    else:
        raise ValueError('Unexpected EPV external parameter storage')
    if len(raw) != 4:
        raise ValueError('Invalid EPV external parameter size')
    return struct.unpack('<' + fmt, raw)


def _external(src, dst):
    if 'Name' in src:
        return set()
    dst['Name'].value = src['v0'].value
    for key, index, fmt in [('Type', 'v1', 'i'), ('Value', 'v2', 'f'), ('MaxValue(?)', 'v3', 'f')]:
        value, = _extern_word(src[index], fmt)
        if not math.isfinite(value):
            raise ValueError(f'Non-finite external {key}')
        dst[key].value = value
    color = dst['Color']
    color.r, color.g, color.b, color.a = _extern_word(src['v5'], '4B')
    return {'v0', 'v1', 'v2', 'v3', 'v5'}


def import_element(source, target, instance, new_id, *, remap=None, joint=None, child=None,
                   parent_degree=None, allow_approximations=False):
    """Stage a typed graph before mutating the target. Never import Wilds type IDs."""
    root = find_root(target)
    elements = target.parsed_elements[root]['Elements']
    if not 0 <= new_id <= 0xffffffff or any(
            x.value and target.parsed_elements[x.value]['ID'].value == new_id for x in elements.values):
        raise ValueError(f'Invalid or duplicate Rise element ID {new_id}')
    if not 0 < instance < len(source.instance_infos) or not any(
            x.value == instance for _, _, _, arr, _ in element_arrays(source) for x in arr.values):
        raise ValueError(f'Instance {instance} is not a referenced EPV element')
    graph = RszFile()
    graph.type_registry = target.type_registry
    graph.instance_infos.append(RszInstanceInfo())
    copied, omitted = {}, {}
    paths = []
    src = source.parsed_elements[instance]
    info, fields = _fields(graph, ELEMENT)
    # In the OBT dump the GUID and group list have misleading field names.
    aliases = {}
    guid_key = 'GUID'
    if isinstance(src.get('GroupInfoList'), GuidData):
        guid_key = 'GroupInfoList'
        aliases = {'GroupInfoList': 'v8', 'TriggerId': 'v1', 'StopTriggerId': 'v2', 'EffectCache': 'v4'}
    if not isinstance(src.get(guid_key), GuidData):
        raise ValueError('Unknown EPV identity layout')

    def transfer(values, out, skip, used, index):
        for key, field in out.items():
            if key in skip:
                continue
            original = aliases.get(key, key) if index == instance else key
            value = values.get(original)
            if type(value) is not type(field) or isinstance(value, (ObjectData, ArrayData)):
                raise ValueError(f'Incompatible EPV field {index}.{original} for {key}')
            out[key] = deepcopy(value)
            used.add(original)
        for key in sorted(values.keys() - used):
            omitted[f'{index}.{key}'] = scalar(values[key])

    def add_child(index, name):
        if not 0 < index < len(source.instance_infos) or type_name(source, index) != name:
            raise ValueError(f'Invalid EPV child {index} for {name}')
        if index not in copied:
            child_info, out = _fields(graph, name)
            values = source.parsed_elements[index]
            used = _external(values, out) if name == EXTERN else set()
            skip = {'Name', 'Type', 'Value', 'MaxValue(?)', 'Color'} if used else set()
            transfer(values, out, skip, used, index)
            copied[index] = len(graph.instance_infos)
            graph.instance_infos.append(child_info)
            graph.parsed_elements[copied[index]] = out
        return copied[index]

    used = {'ID', guid_key, 'v0'}
    for key, name in CHILDREN.items():
        original = aliases.get(key, key)
        used.add(original)
        for item in src[original].values:
            ref = add_child(item.value, name) if item.value else 0
            fields[key].add_element(ObjectData(ref, fields[key].orig_type))
    transfer(src, fields, {'ID', 'GUID', 'v0', *CHILDREN}, used, instance)
    if omitted and not allow_approximations:
        raise ValueError('Unmapped EPV fields: ' + ', '.join(omitted) + '. Review with --allow-approximations --dry-run --json')
    for resource in src['v0'].values:
        value = resource.value.rstrip('\0')
        if value and remap:
            value = remap(value)
        if value:
            paths.append(value)
        fields['v0'].add_element(StringData(value + '\0', fields['v0'].orig_type))
    fields['ID'].value = new_id
    guid = uuid.uuid5(uuid.UUID(bytes_le=bytes(src[guid_key].raw_bytes)), f'Rise/EPV/{new_id}')
    fields['GUID'].guid_str, fields['GUID'].raw_bytes = str(guid), guid.bytes_le
    if joint is not None:
        fields['JointName'].value = joint.rstrip('\0') + '\0'
    if child is not None:
        fields['RelationChildId'].value = child
    if parent_degree is not None:
        fields['ParentDegree'].value = parent_degree

    index = len(graph.instance_infos)
    graph.instance_infos.append(info)
    graph.parsed_elements[index] = fields
    result = copy_graph(graph, target, [index], insertion=root)
    target.parsed_elements[result.shifted[root]]['Elements'].add_element(
        ObjectData(result.roots[0], elements.orig_type))
    for path in paths:
        if path not in target._resource_str_map.values():
            resource = RszResourceInfo()
            resource.string_offset = resource.reserved = 0
            target.resource_infos.append(resource)
            target.set_resource_string(resource, path)
    attachment = {k: {'source': scalar(src[k]), 'target': scalar(fields[k])}
                  for k in ('JointName', 'RelationChildId', 'ParentDegree')}
    return {'instance': result.roots[0], 'id': new_id, 'source_instance': instance,
            'source_id': src['ID'].value, 'guid': str(guid), 'resources': paths,
            'attachment': attachment, 'children': len(copied), 'unmapped': omitted}
