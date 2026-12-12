"""Ascendance EFX 6227468 to Sunbreak 2818730, using audited native templates."""
from collections import Counter
from copy import deepcopy
import math
import struct

from .efx_file import (EfxFile, EfxRecord, EfxField, EfxAttribute, EfxEntry,
                       schema_for_version, condition_enabled, field_class, write_record)
from .editing import empty_file
from .sunbreak_schema import DEPTH_SCALARS
from .sunbreak_validation import VERSION as TARGET_VERSION, audit_sunbreak

SOURCE_VERSION = 6227468


class ConversionError(ValueError):
    pass


class MissingPrimitiveShader(ConversionError):
    pass


def shader_signature(shader):
    return shader['shaderCRCHash0'], shader['shaderCRCHash1'], shader['shaderPath']


GEOMETRY_FIELDS = {
    'TypeRibbonLength': ('TextureRepeatNum', 'ShadowMultiplier', 'AlphaRate',
                         'LengthFlags', 'Length', 'ShapeDivision', 'BasingPoint',
                         'ReleaseFixEnd', 'DirectionX', 'DirectionY', 'DirectionZ'),
    'TypeRibbonFollow': ('TextureRepeatNum', 'FadeSide', 'FollowFlags',
                         'StretchDistance', 'Unkn', 'ShapeDivision', 'SplineDivision'),
}


def has_misaligned_geometry(kind, body):
    flag = {'TypeRibbonLength': 'LengthFlags', 'TypeRibbonFollow': 'FollowFlags'}.get(kind)
    return bool(flag and flag in body.fields and body[flag] == 0xbf800000)


def native_ribbon_geometry(documents):
    examples = {}
    for document in documents:
        for entry in document.entries:
            shader = next((a.body for a in entry.attributes if a.name == 'EffectShader'), None)
            if shader is None:
                continue
            for attr in entry.attributes:
                if attr.name in GEOMETRY_FIELDS and not has_misaligned_geometry(attr.name, attr.body):
                    key = (attr.name, shader_signature(shader))
                    examples.setdefault(key, (entry.name, attr.body))
    return examples


def geometry_overrides(examples, kind, shader):
    name, native = examples[kind, shader_signature(shader)]
    return name, {field: deepcopy(native[field]) for field in GEOMETRY_FIELDS[kind]}


def depth_values(source):
    flags, *v = struct.unpack('<I14f', write_record(source))
    mode = flags & 7
    if mode == 0:
        operands = (v[3], math.cos(math.radians(v[4])), 0.0)
    elif mode == 1:
        operands = tuple(v[:3])
    elif mode == 2:
        operands = (v[0], v[1], 0.0)
    else:
        raise ConversionError(f'Unsupported Ascendance DepthOperator mode {mode}')
    scalars = (*operands, *v[6:10], *v[12:14], v[5])
    if not all(math.isfinite(value) for value in scalars):
        raise ConversionError('Non-finite DepthOperator parameter')
    return {'Flags': mode, **dict(zip(DEPTH_SCALARS, scalars, strict=True))}


class Converter:
    def __init__(self, native_documents, *, allow_approximations=False):
        self.schema = schema_for_version(TARGET_VERSION)
        self.allow_approximations = allow_approximations
        self.issues = []
        self.records = {}
        self.attributes = {}
        self.shaders = {}
        self.ribbon_shaders = {}
        self.family_shaders = {}
        native_documents = tuple(native_documents)
        for document in native_documents:
            if document.resource_version != TARGET_VERSION or document.version != TARGET_VERSION:
                raise ConversionError('Native templates must be Sunbreak EFX')
            audit_sunbreak(document.build_validated())
        self.ribbon_examples = native_ribbon_geometry(native_documents)
        for document in native_documents:
            for entry in document.entries:
                types = {a.name for a in entry.attributes}
                shader = next((a.body for a in entry.attributes if a.name == 'EffectShader'), None)
                if shader:
                    for kind in types:
                        if kind.startswith('Type') and not kind.endswith(('Expression', 'Clip')):
                            self.shaders.setdefault((kind, shader['shaderCRCHash0']), shader)
                            self.family_shaders.setdefault((kind, 'RgbCommon' in types, 'Distortion' in types), shader)
                            if (kind in GEOMETRY_FIELDS and shader['shaderPath'].lower() == 'vfx/effect_shader/ribbonac.vsdf'
                                    and (kind, shader_signature(shader)) in self.ribbon_examples):
                                self.ribbon_shaders.setdefault(kind, shader)
                for attribute in entry.attributes:
                    self.attributes.setdefault(attribute.name, attribute.body)
                    self._collect(attribute.body)

    def _collect(self, value):
        if isinstance(value, EfxRecord):
            self.records.setdefault(value.classname, value)
            for item in value.fields.values():
                self._collect(item.value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                self._collect(item)

    def issue(self, path, feature, handling):
        row = {'path': path, 'feature': feature, 'handling': handling}
        self.issues.append(row)
        if not self.allow_approximations:
            raise ConversionError(f'{path}: {feature}: {handling}')

    def record(self, source, definition=None, *, overrides=None, path='', bones=None):
        definition = definition or self.schema['Structs'].get(source.classname)
        if definition is None:
            raise ConversionError(f'{path}: No target structure {source.classname}')
        classname = definition.get('Classname', source.classname)
        simple = classname.rsplit('.', 1)[-1]
        if simple in ('EFXExpressionList', 'EFXMaterialExpressionList'):
            fields = {'expressions': EfxField('expressions', 'Array',
                [self.record(x, path=path + '/expression') for x in source['expressions']],
                deepcopy(source.fields['expressions'].definition))}
            if simple == 'EFXMaterialExpressionList':
                fields['indices'] = deepcopy(source.fields['indices'])
            return EfxRecord(classname, fields, definition, TARGET_VERSION)
        supplied = dict(source.fields)
        supplied.update(overrides or {})
        descriptors = list(definition.get('Fields', []))
        if simple.startswith('PtBehaviorVariable') and simple not in ('PtBehaviorVariable', 'PtBehaviorVariableDataBase'):
            descriptors = self.schema['Structs']['ReeLib.Efx.Structs.Pt.PtBehaviorVariableDataBase']['Fields'] + descriptors
        template = self.records.get(classname)
        fields, scope = {}, {'Version': TARGET_VERSION}
        for desc in descriptors:
            if not condition_enabled(desc, scope):
                continue
            name = desc['Name']
            item = supplied.get(name)
            if item is None:
                if template is None or name not in template.fields:
                    raise ConversionError(f'{path}: No proven target value for {simple}.{name}')
                item = template.fields[name]
                self.issue(path, f'{simple}.{name}', 'Used a native default for a target-only field')
            value = item.value if isinstance(item, EfxField) else item
            if desc.get('Flag') == 'EmbeddedEFX':
                value = self._document(value, path + '/' + name, False, bones)
            elif desc.get('IsArray'):
                if desc.get('FieldType') in ('Object', 'Struct'):
                    value = [self.record(x, self.schema['Structs'][field_class(desc, scope)], path=path + '/' + name) for x in value]
                else:
                    value = deepcopy(list(value))
                    if desc.get('FixedLength') is not None:
                        if len(value) != desc['FixedLength']:
                            raise ConversionError(f'{path}: Array dimension changed: {name}')
                    if desc.get('Flag') == 'BitSet' and str(desc.get('FlagTarget', '')).isdigit():
                        count = int(desc['FlagTarget'])
                        for i in range(len(value)):
                            if value[i] >> min(32, max(0, count - 32*i)):
                                raise ConversionError(f'{path}: Unmapped channel bit in {name}')
            elif desc['FieldType'] in ('Object', 'Struct'):
                value = self.record(value, self.schema['Structs'][field_class(desc, scope)], path=path + '/' + name)
            else:
                value = deepcopy(value)
            kind = 'Array' if desc.get('IsArray') and desc.get('Flag') != 'EmbeddedEFX' else desc['FieldType']
            fields[name] = EfxField(name, kind, value, deepcopy(desc))
            scope[name] = value
        if simple not in ('EFXAttributeSpawn', 'EFXAttributeTypeNoDraw', 'DepthOperator',
                          'EFXAttributeTypeGpuBillboard', 'EFXAttributeTypeGpuRibbonLength'):
            dropped = sorted(source.fields.keys() - fields.keys())
            if dropped:
                self.issue(path, simple, 'No target fields for ' + ', '.join(dropped))
        result = EfxRecord(classname, fields, deepcopy(definition), TARGET_VERSION)
        result.name = source.name
        result.original_name = source.original_name
        return result

    def attribute(self, attr, entry, path, bones=None):
        name, source = attr.name, attr.body
        if name not in self.schema['AttributeTypes']:
            self.issue(path, name, 'Omitted: no Sunbreak attribute implementation; feature recorded in the report')
            return None
        if name == 'PtBehavior':
            self.issue(path, name, 'Omitted: Wilds behavior prefabs/variables cannot execute in Rise')
            return None
        if name in ('TypeMesh', 'TypeGpuMesh', 'TypeBillboard3DMaterial', 'TypeBillboard3DMaterialExpression', 'TypeMeshExpression'):
            self.issue(path, name, 'Emitter excluded: native MESH/MDF conversion and material validation required')
            return None
        definition = self.schema['AttributeTypes'][name]
        if name in ('RgbCommon', 'TypeGpuRibbonLength', 'TypeGpuBillboard', 'TypeGpuPolygon') and name not in self.attributes:
            raise ConversionError(f'{path}: Missing native template for {name}')
        overrides = {}
        if name == 'Spawn':
            overrides['UseSpawnFrameInt'] = int(source['UseSpawnFrame'])
            for key in ('UseRevival', 'RingBufferMode', 'Interpolate', 'InitializeFull',
                        'UseLoopNumRatio', 'TrySpawnAllParticles', 'mhws_unkn_toggle'):
                if source[key]:
                    self.issue(path, key, 'Not represented by the Rise Spawn layout')
        elif name == 'DepthOperator':
            overrides = depth_values(source)
            if source['unkn0'] & ~7 or source['radians10'] or source['mhws_unkn2']:
                self.issue(path, name, 'Only the verified Rise mode and payload are transferred; beta-only flag bits and speed coefficients are omitted')
        elif name == 'TypeNoDraw':
            for key in ('Rotation', 'RotationRandom', 'Size', 'SizeRandom'):
                for i, axis in enumerate('XYZ'):
                    prefix = 'Rotation' if key.startswith('Rotation') else 'Size'
                    suffix = 'Random' if key.endswith('Random') else ''
                    overrides[prefix + axis + suffix] = source[key][i]
        elif name == 'EffectShader':
            shader, substituted = self.target_shader(entry, path)
            if substituted:
                self.issue(path, 'EffectShader', f'Native shader backend: {shader["shaderPath"]}')
            return EfxAttribute(definition['TypeID'], name, attr.unique_id, deepcopy(shader))
        elif has_misaligned_geometry(name, source):
            shader, _ = self.target_shader(entry, path)
            try:
                donor, overrides = geometry_overrides(self.ribbon_examples, name, shader)
            except KeyError as error:
                raise ConversionError(f'{path}: No matching Rise ribbon geometry') from error
            self.issue(path, name, f'Ascendance geometry layout unresolved; using Rise geometry from {donor}')
        elif name == 'RgbCommon':
            self.issue(path, name, 'Target RGB layout uses native lifecycle defaults; channel tint/intensity transferred')
            template = deepcopy(self.attributes[name])
            for key, source_key in (('Color','GreenChColor'),('unknown0','GreenChIntensity'),
                                    ('unknown1','GreenChSaturate'),('unknown2','GreenChCurve'),
                                    ('unknown3','RedChColor'),('unknown4','RedChIntensity'),
                                    ('unknown5','RedChAlphaToB'),('unknown6','Alpha')):
                template[key] = source[source_key]
            return EfxAttribute(definition['TypeID'], name, attr.unique_id, template)
        elif name == 'TypeGpuRibbonLength':
            self.issue(path, name, 'Native ribbon control word unkn1 from template')
            overrides['unkn1'] = self.attributes[name]['unkn1']
            overrides['BlendFlags'] = source['BlendFlags'] | (source['Flags'] << 8)
        elif name == 'TypeGpuBillboard':
            self.issue(path, name, 'Native billboard control word unkn3 from template')
            overrides.update(instanceCount=source['ParticleNum'], unkn3=self.attributes[name]['unkn3'])
            overrides['BlendFlags'] = source['BlendFlags'] | (source['Flags'] << 8)
        elif name == 'TypeGpuPolygon':
            native = self.attributes[name]
            overrides.update({field: native[field] for field in ('BlendFlags', 'unkn1', 'unkn2')})
            self.issue(path, name, 'Using native Rise GPU polygon control words; beta control mapping unresolved')
        body = self.record(source, definition, overrides=overrides, path=path, bones=bones)
        return EfxAttribute(definition['TypeID'], name, attr.unique_id, body)

    def target_shader(self, entry, path):
        source = next((a.body for a in entry.attributes if a.name == 'EffectShader'), None)
        if source is None:
            raise ConversionError(f'{path}: Missing source shader')
        types = {a.name for a in entry.attributes}
        kind = next((a.name for a in entry.attributes if a.name.startswith('Type') and
                     not a.name.endswith(('Expression', 'Clip'))), None)
        shader = self.shaders.get((kind, source['unknShaderCRCHash0']))
        if shader is not None:
            return shader, False
        shader = self.family_shaders.get((kind, 'RgbCommon' in types, 'Distortion' in types))
        if shader is None:
            raise MissingPrimitiveShader(f'{path}: No native shader for {kind}')
        return shader, True

    def document(self, source, *, path='effect', direction=False):
        target = self._document(source, path, direction, None)
        raw = target.build_validated()
        audit_sunbreak(raw)
        return EfxFile.from_bytes(raw, version=TARGET_VERSION)

    def _cpu_ribbon(self, entry, path, shader_uid):
        attrs = {a.name: a for a in entry.attributes}
        source_name = next(n for n in ('TypeRibbonParticle', 'TypeGpuRibbonFollow',
                                       'TypeGpuRibbonLength') if n in attrs)
        kind = 'TypeRibbonLength' if source_name == 'TypeGpuRibbonLength' else 'TypeRibbonFollow'
        self.issue(path, source_name, f'Use {kind} with native RibbonAc controls and static tint')
        shader = self.ribbon_shaders.get(kind)
        if shader is None:
            raise ConversionError(f'{path}: Need a native {kind} with RibbonAc.vsdf')
        original = attrs[source_name]
        old = original.body
        _, donor = self.ribbon_examples[kind, shader_signature(shader)]
        geometry = deepcopy(donor)
        for key in ('Color', 'ColorRange', 'ColorRate', 'Intensity', 'EdgeBlendRange',
                    'SizeScalar', 'Width', 'Length', 'BasingPoint', 'DirectionX', 'DirectionY', 'DirectionZ'):
            if key in old.fields and key in geometry.fields:
                geometry[key] = deepcopy(old[key])
        if source_name == 'TypeRibbonParticle':
            raw = write_record(old)
            geometry['SizeScalar'] = struct.unpack_from('<2f', raw, 0x20)
            geometry['Width'] = struct.unpack_from('<2f', raw, 0x28)
        if 'RgbCommon' in attrs:
            color = attrs['RgbCommon'].body
            for key, src in (('Color', 'GreenChColor'), ('ColorRange', 'GreenChColorRange'),
                             ('ColorRate', 'GreenChIntensity')):
                geometry[key] = color[src]
        if 'EffectShader' in attrs:
            shader_uid = attrs['EffectShader'].unique_id
        # GPU bits address different channels on a CPU ribbon. Never forward
        # them by bit position (e.g. a packed tint as a scalar alpha).
        removed = {source_name, 'EffectShader', 'RgbCommon', 'RgbCommonExpression',
                   source_name + 'Expression', source_name + 'Clip'}
        for name in sorted(removed.intersection(attrs)):
            if name.endswith(('Clip', 'Expression')):
                self.issue(path, name, 'Unmapped ribbon animation omitted')
        entry.attributes = [a for a in entry.attributes if a.name not in removed]
        return [EfxAttribute(self.schema['AttributeTypes']['EffectShader']['TypeID'], 'EffectShader',
                             shader_uid, deepcopy(shader)),
                EfxAttribute(self.schema['AttributeTypes'][kind]['TypeID'], kind, original.unique_id, geometry)]

    def _document(self, source, path, direction, parent_bones):
        if source.version != SOURCE_VERSION:
            raise ConversionError(f'Expected source EFX {SOURCE_VERSION}, got {source.version}')
        if source.resource_version != SOURCE_VERSION:
            raise ConversionError('An inferred source version cannot be used for conversion')
        target = empty_file(TARGET_VERSION, source.dimension)
        if parent_bones is not None:
            target.parent_bones = parent_bones
            target.inherits_bones = True
        if source.header_flags:
            self.issue(path, 'header flags', f'Cleared source flags {source.header_flags:#x}')
        if source.field_parameters:
            raise ConversionError(f'{path}: Field parameter type mapping is not verified')
        target.expression_parameters = deepcopy(source.expression_parameters)
        target.bones = deepcopy(source.bones)
        target.groups = deepcopy(source.groups)
        target.uvar_groups = deepcopy(source.uvar_groups)
        for record in (*target.expression_parameters, *target.groups, *target.uvar_groups):
            record.version = TARGET_VERSION
        next_uid = max((a.unique_id for a in source.all_attributes()), default=0) + 1
        for category in ('actions', 'entries'):
            output = []
            for i, original in enumerate(getattr(source, category)):
                entry = deepcopy(original)
                names = {a.name for a in entry.attributes}
                if 'TypeGpuPolygon' in names and 'EffectShader' not in names and 'TypeGpuPolygon' not in self.attributes:
                    self.issue(f'{path}/{category}/{i}', 'TypeGpuPolygon',
                               'Emitter excluded: no Rise GPU polygon template or CPU polygon shader binding')
                    output.append(EfxEntry(entry.index, entry.name, entry.assignment, entry.name_hash, [], entry.original_name))
                    continue
                attributes = []
                if names.intersection({'TypeRibbonParticle', 'TypeGpuRibbonFollow', 'TypeGpuRibbonLengthExpression'}):
                    attributes = self._cpu_ribbon(entry, f'{path}/{category}/{i}', next_uid)
                    next_uid += 1
                    names = {a.name for a in entry.attributes}
                if 'TypeGpuPolygon' in names and 'TypeGpuPolygon' not in self.attributes:
                    self.issue(f'{path}/{category}/{i}', 'TypeGpuPolygon', 'Use CPU polygon with native shader')
                    for attr in entry.attributes:
                        if attr.name == 'TypeGpuPolygon':
                            attr.name = 'TypePolygon'
                unsupported = [a.name for a in entry.attributes
                               if a.name in ('TypeMesh', 'TypeGpuMesh', 'TypeBillboard3DMaterial')
                               or (a.name.startswith('Type') and a.name not in self.schema['AttributeTypes'])]
                if unsupported:
                    self.issue(f'{path}/{category}/{i}', 'unsupported render emitter',
                               f'Excluded {entry.name} from groups: {", ".join(unsupported)}')
                    output.append(EfxEntry(entry.index, entry.name, entry.assignment, entry.name_hash, [], entry.original_name))
                    continue
                if 'EffectShader' in names:
                    try:
                        self.target_shader(entry, path)
                    except MissingPrimitiveShader as error:
                        self.issue(f'{path}/{category}/{i}', 'unsupported shader emitter', str(error))
                        output.append(EfxEntry(entry.index, entry.name, entry.assignment, entry.name_hash, [], entry.original_name))
                        continue
                for attr in entry.attributes:
                    converted = self.attribute(attr, entry, f'{path}/{category}/{i}/{attr.name}', target.effective_bones)
                    if converted is not None:
                        attributes.append(converted)
                converted_names = {a.name for a in attributes}
                if any(a.name.startswith('Type') and a.name.endswith(('Expression', 'Clip')) and
                       a.name.removesuffix('Expression').removesuffix('Clip') not in converted_names
                       for a in attributes):
                    raise ConversionError(f'{path}/{category}/{i}: orphan primitive channel')
                # Bindings are rebuilt against the copied target bone table.
                for attr in attributes:
                    for slot, field in enumerate(attr.bone_fields):
                        value = attr.body[field]
                        bone = next((b for b in target.effective_bones if b.name == value), None)
                        if value and bone is None:
                            raise ConversionError(f'{path}/{category}/{i}: Unresolved binding {value}')
                        attr.set_bone_reference(slot, bone, value)
                if direction:
                    for attr in attributes:
                        if attr.name in ('Transform3D','EmitterShape3D'):
                            rotation = list(attr.body['LocalRotation'])
                            rotation[1] += math.pi
                            attr.body['LocalRotation'] = tuple(rotation)
                attributes.sort(key=lambda a:a.type_id)
                output.append(EfxEntry(entry.index, entry.name, entry.assignment, entry.name_hash, attributes, entry.original_name))
            setattr(target, category, output)
        excluded = {i for i, e in enumerate(target.entries) if not e.attributes and source.entries[i].attributes}
        for group in target.groups:
            group['indices'] = [i for i in group['indices'] if i not in excluded]
        if source.entries and not any(e.attributes for e in target.entries):
            raise ConversionError(f'{path}: No convertible entries')
        def has_renderer(doc):
            return any(a.name.startswith('Type') and not a.name.startswith('TypeNoDraw')
                       and not a.name.endswith(('Expression', 'Clip')) for e in doc.entries for a in e.attributes)

        if has_renderer(source) and not has_renderer(target):
            raise ConversionError(f'{path}: All rendering layers would be lost')
        for before, after in zip(source.groups, target.groups, strict=True):
            if before['indices'] and not after['indices']:
                raise ConversionError(f'{path}: Empty converted group {before.name}')
        return target

    def summary(self):
        return dict(Counter(row['feature'] for row in self.issues))
