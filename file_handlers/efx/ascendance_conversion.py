"""Ascendance EFX 6227468 to Sunbreak 2818730, using audited native templates."""
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import math
import struct

from .efx_file import (EfxFile, EfxRecord, EfxField, EfxAttribute, EfxEntry,
                       schema_for_version, condition_enabled, field_class, write_record)
from .editing import empty_file
from .graph import scopes
from .inspection import record_data
from .sunbreak_schema import DEPTH_SCALARS
from .sunbreak_validation import VERSION as TARGET_VERSION, audit_sunbreak

SOURCE_VERSION = 6227468


class ConversionError(ValueError):
    pass


class MissingPrimitiveShader(ConversionError):
    pass


def shader_signature(shader):
    return shader['shaderCRCHash0'], shader['shaderCRCHash1'], shader['shaderPath']


RENDER_FEATURES = frozenset({
    'AlphaCorrection', 'ColorGrading', 'TextureFilter', 'ProceduralDistortion',
    'TextureUnit', 'TexelChannelOperator', 'UVSequence', 'UVScroll', 'UVSequenceModifier',
})
REQUIRED_INPUTS = frozenset({'TextureUnit', 'ProceduralDistortion', 'TexelChannelOperator'})
SINGLE_TINT = ('TypeBillboard3D', 'TypeRibbonLength', 'TypeRibbonFollow', 'TypePolygonTrail', 'TypePolygon')


def has_misaligned_geometry(kind, body):
    flag = {'TypeRibbonLength': 'LengthFlags', 'TypeRibbonFollow': 'FollowFlags'}.get(kind)
    return bool(flag and flag in body.fields and body[flag] == 0xbf800000)


@dataclass(frozen=True)
class ShaderExample:
    shader: EfxRecord
    geometry: EfxRecord
    features: frozenset
    unbound_lightning: bool


class NativeShaders:
    """Match only observed primitive/shader pairs with compatible inputs."""
    def __init__(self):
        self.families = {}

    def add(self, entry):
        attrs = {a.name: a.body for a in entry.attributes}
        shader = attrs.get('EffectShader')
        if shader is None:
            return
        features = RENDER_FEATURES.intersection(attrs)
        for kind, geometry in attrs.items():
            if not kind.startswith('Type') or kind.endswith(('Expression', 'Clip')):
                continue
            if has_misaligned_geometry(kind, geometry):
                continue
            key = kind, 'RgbCommon' in attrs, 'Distortion' in attrs
            unbound = (kind == 'TypeLightning3D' and not geometry['boneName'] and
                       not {'TypeLightning3DExpression', 'ColorGrading', 'ProceduralDistortion'}.intersection(attrs))
            example = ShaderExample(shader, geometry, features, unbound)
            self.families.setdefault(key, []).append(example)

    def match(self, kind, attrs, *, crc=None, single=False, lightning=False):
        key = kind, not single and 'RgbCommon' in attrs, 'Distortion' in attrs
        wanted = RENDER_FEATURES.intersection(attrs)

        def rank(example):
            shader = example.shader
            extra = example.features - wanted
            return (shader['shaderCRCHash0'] != crc,
                    len(extra), len(wanted - example.features),
                    shader['shaderPath'].casefold(), shader_signature(shader))

        candidates = (e for e in self.families.get(key, ())
                      if (not lightning or e.unbound_lightning)
                      and not ((e.features - wanted) & REQUIRED_INPUTS))
        return min(candidates, key=rank, default=None)


def ascendance_ribbon(kind, source, path):
    """Decode the OBT variant without reinterpreting ordinary 6227468 ribbons."""
    # At +48 the beta stores the division count before repeat and shadow.
    # The -1 sentinel at +60 precedes the real flags, not the length range.
    # After the range both layouts agree again (pivot or subdivision fields).
    division, repeat, shadow, marker, flags, base, variation = struct.unpack_from(
        '<I3fI2f', write_record(source), 48)
    if (marker != -1 or not 2 <= division <= 0xffff
            or not all(map(math.isfinite, (repeat, shadow, base, variation)))):
        raise ConversionError(f'{path}: Invalid Ascendance ribbon geometry')
    if kind == 'TypeRibbonLength':
        if flags & ~0x4ff or not flags & 0x400:
            raise ConversionError(f'{path}: Unknown Ascendance length flags {flags:#x}')
        return dict(ShapeDivision=division, TextureRepeatNum=repeat, ShadowMultiplier=shadow,
                    LengthFlags=flags & 0x7f, Length=(base, variation))
    if flags & ~0xff:
        raise ConversionError(f'{path}: Unknown Ascendance follow flags {flags:#x}')
    # The native follow record stores the division count in its Unkn slot.
    return dict(Unkn=division, TextureRepeatNum=repeat, FollowFlags=flags & 0x1f,
                StretchDistance=(base, variation))


def rgb_common(source):
    target = {}
    for key, source_key in (('Color', 'GreenChColor'), ('unknown0', 'GreenChIntensity'),
                            ('unknown1', 'GreenChSaturate'), ('unknown2', 'GreenChCurve'),
                            ('unknown3', 'RedChColor'), ('unknown4', 'RedChIntensity'),
                            ('unknown5', 'RedChAlphaToB'), ('unknown6', 'Alpha')):
        target[key] = source[source_key]
    # Both channels have a packed 30-byte lifecycle (enable, three frame
    # pairs, lighting, life type). Rise exposes these as 15 opaque words.
    # Preserve the existing field API, including the word crossing channels.
    lifetimes = write_record(source)[44:]
    for index, word in enumerate(struct.unpack('<15I', lifetimes), 7):
        target[f'unknown{index}'] = word
    return target


def remap_bones(document, mapping):
    """Apply explicit joint exceptions once per bone table, including inherited tables."""
    if not isinstance(mapping, dict) or any(
            not isinstance(k, str) or not k or '\0' in k or
            v is not None and (not isinstance(v, str) or not v or '\0' in v)
            for k, v in mapping.items()):
        raise ConversionError('Expected a map of source joints to target names or null')
    seen, matched = set(), set()
    for _, doc, _ in scopes(document):
        table = doc.effective_bones
        if id(table) not in seen:
            seen.add(id(table))
            by_name = {}
            for bone in table:
                if bone.name in mapping:
                    matched.add(bone.name)
                    name = mapping[bone.name]
                    if name is None:
                        continue
                    bone.name = name
                if bone.name in by_name and by_name[bone.name].value != bone.value:
                    raise ConversionError(f'Conflicting bone data for {bone.name}')
                by_name[bone.name] = bone
            table[:] = by_name.values()
        for attr in doc.all_attributes():
            for slot, field in enumerate(attr.bone_fields):
                name = attr.body[field]
                if name in mapping:
                    name = mapping[name] or ''
                bone = next((b for b in table if b.name == name), None) if name else None
                if name and bone is None:
                    raise ConversionError(f'Unresolved target joint: {name}')
                attr.bind_bone(bone, slot)
    if mapping.keys() - matched:
        raise ConversionError(f'No source joints named {sorted(mapping.keys() - matched)}')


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
    def __init__(self, native_documents, *, allow_approximations=False, mesh_port=None,
                 experimental_vfx=False):
        if experimental_vfx and not allow_approximations:
            raise ConversionError('Experimental VFX requires --allow-approximations')
        self.experimental_vfx = experimental_vfx
        self.schema = schema_for_version(TARGET_VERSION)
        self.allow_approximations = allow_approximations
        self.issues = []
        self.records = {}
        self.attributes = {}
        self.shaders = NativeShaders()
        self.mesh_port = mesh_port
        self.mesh_templates = []
        self.gpu_mesh_templates = []
        self.mesh_clip_templates = []
        # Also stabilize control words and target-only field defaults in case
        # more than one native file supplies an otherwise equivalent example.
        templates = {}
        for document in native_documents:
            if document.resource_version != TARGET_VERSION or document.version != TARGET_VERSION:
                raise ConversionError('Native templates must be Sunbreak EFX')
            raw = document.build_validated()
            audit_sunbreak(raw)
            templates[sha256(raw).digest()] = document
        for digest in sorted(templates):
            for _, doc, _ in scopes(templates[digest]):
                for entry in (*doc.entries, *doc.actions):
                    self.shaders.add(entry)
                    for attribute in entry.attributes:
                        if attribute.name == 'TypeMesh':
                            self.mesh_templates.append(attribute.body)
                        elif attribute.name == 'TypeGpuMesh':
                            self.gpu_mesh_templates.append(attribute.body)
                        elif attribute.name == 'TypeMeshClip':
                            self.mesh_clip_templates.append(attribute.body)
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

    def issue(self, path, feature, handling, **details):
        row = {'path': path, 'feature': feature, 'handling': handling, **details}
        self.issues.append(row)
        if not self.allow_approximations:
            raise ConversionError(f'{path}: {feature}: {handling}')

    def _excluded(self, source, category, i, path, feature, reason):
        entry = getattr(source, category)[i]
        groups = [g.name for g in source.groups if i in g['indices']] if category == 'entries' else []
        self.issue(f'{path}/{category}/{i}', feature, reason, entry=entry.name, groups=groups,
                   source_attributes=[{'type': a.name, 'id': a.unique_id, 'fields': record_data(a.body)}
                                      for a in entry.attributes])
        return EfxEntry(entry.index, entry.name, entry.assignment, entry.name_hash, [], entry.original_name)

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
                          'EFXAttributeTypeGpuBillboard', 'EFXAttributeTypeGpuRibbonLength',
                          'EFXAttributeTypeGpuRibbonFollow', 'RgbCommon'):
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
            self.issue(path, name, 'Omitted: no Sunbreak attribute implementation',
                       source_fields=record_data(source))
            return None
        if name == 'PtBehavior':
            self.issue(path, name, 'Omitted: Wilds behavior prefabs/variables cannot execute in Rise')
            return None
        if name in ('TypeMesh', 'TypeGpuMesh', 'TypeBillboard3DMaterial', 'TypeBillboard3DMaterialExpression', 'TypeMeshExpression'):
            self.issue(path, name, 'Emitter excluded: native MESH/MDF conversion and material validation required')
            return None
        definition = self.schema['AttributeTypes'][name]
        if name in ('TypeGpuRibbonFollow', 'TypeGpuRibbonLength', 'TypeGpuBillboard', 'TypeGpuPolygon') and name not in self.attributes:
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
            overrides = ascendance_ribbon(name, source, path)
            self.issue(path, name, 'Recovered OBT geometry; only Rise-compatible control bits transferred')
        elif name == 'RgbCommon':
            self.issue(path, name, 'Transferred both channel lifecycles and tints; no Rise flags or color ranges',
                       unmapped={k: source[k] for k in ('Flags', 'RedChColorRange', 'GreenChColorRange')})
            overrides = rgb_common(source)
        elif name == 'TypeGpuRibbonFollow':
            native = self.attributes[name]
            self.issue(path, name, 'Native GPU follow control words; source particle and segment counts retained')
            overrides.update(BlendFlags=native['BlendFlags'], unkn1=native['unkn1'],
                             unkn2=source['ParticleNum'], unkn3=source['SegmentNum'],
                             unkn4=source['ControlPointNum'])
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
        crc = source['unknShaderCRCHash0']
        example = self.shaders.match(kind, types, crc=crc)
        if example is None:
            raise MissingPrimitiveShader(f'{path}: No native shader for {kind}')
        return example.shader, example.shader['shaderCRCHash0'] != crc

    def document(self, source, *, path='effect', direction=False, bone_map=None):
        target = self._document(source, path, direction, None)
        if bone_map is not None:
            remap_bones(target, bone_map)
        raw = target.build_validated()
        audit_sunbreak(raw)
        return EfxFile.from_bytes(raw, version=TARGET_VERSION)

    def _native_layer(self, entry, path):
        """Keep an emitter and its timing when only the Wilds renderer is unavailable."""
        attrs = {a.name: a for a in entry.attributes}
        if 'EffectShader' not in attrs or 'RgbCommon' not in attrs:
            return []
        rgb = attrs['RgbCommon'].body

        def strip_rgb():
            for name in ('RgbCommonExpression', 'RgbCommonClip'):
                if name in attrs:
                    self.issue(path, name, 'Native single-color renderer uses static tints',
                               source_fields=record_data(attrs[name].body))
                    entry.attributes.remove(attrs[name])
            entry.attributes.remove(attrs['RgbCommon'])

        if 'TypeLightningExpensive' in attrs:
            example = self.shaders.match('TypeLightning3D', attrs, single=True, lightning=True)
            if example is None:
                return []
            self.issue(path, 'TypeLightningExpensive',
                       'Using native unbound Lightning3D geometry with source red and green tints',
                       source_fields=record_data(attrs['TypeLightningExpensive'].body),
                       source_rgb=record_data(rgb), shader=example.shader['shaderPath'])
            shader, bolt = deepcopy(example.shader), deepcopy(example.geometry)
            bolt['color0'], bolt['color1'] = rgb['RedChColor'], rgb['GreenChColor']
            strip_rgb()
            removed = {'TypeLightningExpensive', 'EffectShader'}
            entry.attributes = [a for a in entry.attributes if a.name not in removed]
            return [EfxAttribute(self.schema['AttributeTypes'][kind]['TypeID'], kind,
                                 attrs[original].unique_id, body)
                    for kind, original, body in [('EffectShader', 'EffectShader', shader),
                                                 ('TypeLightning3D', 'TypeLightningExpensive', bolt)]]
        kind = next((k for k in SINGLE_TINT if k in attrs), None)
        if kind is None or self.shaders.match(kind, attrs) is not None:
            return []
        crc = attrs['EffectShader'].body['unknShaderCRCHash0']
        example = self.shaders.match(kind, attrs, single=True, crc=crc)
        if example is None:
            return []
        body = attrs[kind].body
        # Retain an authored primitive tint. A neutral or invisible primitive
        # instead takes the visible mask's color in single-channel mode.
        channel = 'GreenCh' if rgb['GreenChColor'] >> 24 else 'RedCh'
        use_channel = (body['Color'] == 0xffffffff or not body['Color'] >> 24) and bool(rgb[channel + 'Color'] >> 24)
        self.issue(path, kind, 'Using native single-color shader; split RGB rendering unavailable',
                   source_rgb=record_data(rgb), shader=example.shader['shaderPath'],
                   tint=channel if use_channel else 'primitive')
        if use_channel:
            body['Color'] = rgb[channel + 'Color']
            if body['ColorRange'] == 0xffffffff:
                body['ColorRange'] = rgb[channel + 'ColorRange']
            if body['ColorRate'] == 1.0:
                body['ColorRate'] = rgb[channel + 'Intensity']
        strip_rgb()
        return []

    def _cpu_ribbon(self, entry, path, shader_uid):
        attrs = {a.name: a for a in entry.attributes}
        source_name = next(n for n in ('TypeRibbonParticle', 'TypeGpuRibbonFollow',
                                       'TypeGpuRibbonLength') if n in attrs)
        kind = 'TypeRibbonLength' if source_name == 'TypeGpuRibbonLength' else 'TypeRibbonFollow'
        example = self.shaders.match(kind, attrs, single=True)
        if example is None:
            raise MissingPrimitiveShader(f'{path}: No compatible native shader for {kind}')
        shader = example.shader
        self.issue(path, source_name, f'Use {kind} with native controls and static tint',
                   shader=shader['shaderPath'])
        original = attrs[source_name]
        old = original.body
        geometry = deepcopy(example.geometry)
        for key in ('Color', 'ColorRange', 'ColorRate', 'Intensity', 'EdgeBlendRange',
                    'SizeScalar', 'Width', 'Length', 'BasingPoint', 'DirectionX', 'DirectionY', 'DirectionZ'):
            if key in old.fields and key in geometry.fields:
                geometry[key] = deepcopy(old[key])
        if source_name == 'TypeRibbonParticle':
            raw = write_record(old)
            geometry['SizeScalar'] = struct.unpack_from('<2f', raw, 0x20)
            geometry['Width'] = struct.unpack_from('<2f', raw, 0x28)
            for key, src in (('Color', 'color1'), ('ColorRange', 'color2'), ('ColorRate', 'ukn5'),
                             ('AlphaRate', 'ukn8'), ('TextureRepeatNum', 'ukn16'),
                             ('HeadColor', 'ukn22'), ('ColorPlace1', 'ukn23'), ('ColorPlace2', 'ukn24'),
                             ('ColorPlace1Ratio', 'ukn25'), ('ColorPlace2Ratio', 'ukn26'),
                             ('HeadScale', 'ukn27'), ('ScalePlace1', 'ukn28'), ('ScalePlace2', 'ukn29'),
                             ('ScalePlace1Ratio', 'ukn30'), ('ScalePlace2Ratio', 'ukn31'),
                             ('FadeByTwistMin', 'ukn32'), ('FadeByTwistMax', 'ukn33')):
                geometry[key] = old[src]
        if 'RgbCommon' in attrs:
            color = attrs['RgbCommon'].body
            channel = 'GreenCh' if color['GreenChColor'] >> 24 else 'RedCh'
            for key, src in (('Color', 'Color'), ('ColorRange', 'ColorRange'), ('ColorRate', 'Intensity')):
                geometry[key] = color[channel + src]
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
        issues_start = len(self.issues)

        def missing_layers(reason):
            missing = {a['type'] for row in self.issues[issues_start:]
                       for a in row.get('source_attributes', ())
                       if a['type'].startswith('Type') and not a['type'].endswith(('Expression', 'Clip'))}
            detail = f' (excluded primitives: {", ".join(sorted(missing))})' if missing else ''
            return ConversionError(f'{path}: {reason}{detail}')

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
                    output.append(self._excluded(source, category, i, path, 'TypeGpuPolygon',
                                  'Emitter excluded: no Rise GPU polygon template or CPU polygon shader binding'))
                    continue
                if (self.experimental_vfx and self.mesh_port is not None and
                        'TypeBillboard3DMaterial' in names and 'UVSequence' in names and
                        'EffectShader' not in names):
                    attributes = self.mesh_port.billboard(self, entry, f'{path}/{category}/{i}', next_uid)
                    if attributes:
                        next_uid += 1
                        entry.attributes = [a for a in entry.attributes
                                            if a.name not in ('TypeBillboard3DMaterial', 'TypeBillboard3DMaterialExpression',
                                                              'TypeBillboard3DMaterialClip')]
                else:
                    attributes = self._native_layer(entry, f'{path}/{category}/{i}')
                names = {a.name for a in entry.attributes}
                cpu_follow = ('TypeGpuRibbonFollow' in names and
                              ('TypeGpuRibbonFollow' not in self.attributes or
                               names.intersection({'TypeGpuRibbonFollowExpression', 'TypeGpuRibbonFollowClip', 'EffectShader'})))
                if cpu_follow or names.intersection({'TypeRibbonParticle', 'TypeGpuRibbonLengthExpression'}):
                    try:
                        attributes = self._cpu_ribbon(entry, f'{path}/{category}/{i}', next_uid)
                    except MissingPrimitiveShader as error:
                        output.append(self._excluded(source, category, i, path, 'unsupported shader emitter', str(error)))
                        continue
                    next_uid += 1
                    names = {a.name for a in entry.attributes}
                if 'TypeGpuPolygon' in names and 'TypeGpuPolygon' not in self.attributes:
                    self.issue(f'{path}/{category}/{i}', 'TypeGpuPolygon', 'Use CPU polygon with native shader')
                    for attr in entry.attributes:
                        if attr.name == 'TypeGpuPolygon':
                            attr.name = 'TypePolygon'
                mesh_kind = None
                if self.mesh_port is not None and 'EffectShader' not in names:
                    if 'TypeMesh' in names and ('TypeMeshClip' not in names or self.experimental_vfx):
                        mesh_kind = 'TypeMesh'
                    elif (self.experimental_vfx and 'TypeGpuMesh' in names and not
                          names.intersection({'TypeGpuMeshExpression', 'TypeGpuMeshClip'})):
                        mesh_kind = 'TypeGpuMesh'
                unsupported = [a.name for a in entry.attributes
                               if (a.name in ('TypeMesh', 'TypeGpuMesh') and a.name != mesh_kind)
                               or a.name == 'TypeBillboard3DMaterial'
                               or (self.experimental_vfx and a.name == 'TypeGpuMeshTrail')
                               or (a.name.startswith('Type') and a.name not in self.schema['AttributeTypes'])]
                if unsupported:
                    output.append(self._excluded(source, category, i, path, 'unsupported render emitter',
                                  f'Excluded {entry.name} from groups: {", ".join(unsupported)}'))
                    continue
                if mesh_kind:
                    attributes.extend(self.mesh_port.convert(self, entry, f'{path}/{category}/{i}/{mesh_kind}'))
                    entry.attributes = [a for a in entry.attributes
                                        if a.name not in (mesh_kind, 'TypeMeshExpression', 'TypeMeshClip')]
                if 'EffectShader' in names:
                    try:
                        self.target_shader(entry, path)
                    except MissingPrimitiveShader as error:
                        output.append(self._excluded(source, category, i, path, 'unsupported shader emitter', str(error)))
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
            raise missing_layers('No convertible entries')
        def has_renderer(doc):
            return any(a.name.startswith('Type') and not a.name.startswith('TypeNoDraw')
                       and not a.name.endswith(('Expression', 'Clip')) for e in doc.entries for a in e.attributes)

        if has_renderer(source) and not has_renderer(target):
            raise missing_layers('All rendering layers would be lost')
        for before, after in zip(source.groups, target.groups, strict=True):
            if before['indices'] and not after['indices']:
                raise missing_layers(f'Empty converted group {before.name}')
        return target

    def summary(self):
        return dict(Counter(row['feature'] for row in self.issues))
