"""Static TypeMesh conversion using declared native material and geometry templates."""
from copy import deepcopy
from io import BytesIO
from pathlib import PureWindowsPath
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from file_handlers.mdf.mdf_file import MdfFile
from file_handlers.mesh.mesh_file import MeshFile
from utils.hash_util import murmur3_hash_ascii
from .ascendance_assets import EffectPaths, audit_render_assets, convert_tex, convert_uvs, preserve_uvar
from .ascendance_mesh import build_rise_static_mesh, validate_rise_buffers
from .efx_file import EfxAttribute, EfxFile
from .graph import scopes
from .inspection import record_data
from .material import set_texture_index, synchronize_textures, texture_index


def resource_name(value):
    if not isinstance(value, str) or not value:
        raise ValueError('Expected a nonempty relative resource path')
    path = PureWindowsPath(value.removeprefix('@'))
    if path.anchor or '..' in path.parts or ':' in value or not path.parts:
        raise ValueError(f'Invalid effect resource path {value}')
    return path.as_posix().lower()


def material(raw, version):
    doc = MdfFile()
    if not doc.read(raw, f'material.mdf2.{version}') or len(doc.materials) != 1:
        raise ValueError(f'Expected a single-material MDF2.{version}')
    if not doc.materials[0].header.mmtr_path:
        raise ValueError('Missing master material')
    return doc


def slots(source, target, renames, key):
    """Match named fields. A null destination explicitly leaves the target default."""
    if not isinstance(renames, dict):
        raise ValueError('Material slot mapping must be an object')
    original = {getattr(p, key): p for p in source}
    destinations = {getattr(p, key): (i, p) for i, p in enumerate(target)}
    if len(original) != len(source) or len(destinations) != len(target):
        raise ValueError('Duplicate material slot names')
    if renames.keys() - original.keys():
        raise ValueError(f'Unknown material slots: {sorted(renames.keys() - original.keys())}')
    result, skipped, assigned = {}, [], set()
    for name, item in original.items():
        dest = renames.get(name, name)
        if dest is None or (dest not in destinations and name not in renames):
            skipped.append(name)
            continue
        if not isinstance(dest, str) or dest not in destinations or dest in assigned:
            raise ValueError(f'Missing or multiply assigned material slot {dest}')
        index, to = destinations[dest]
        if key == 'name' and item.component_count != to.component_count:
            if name in renames:
                raise ValueError(f'Incompatible component counts for {name} -> {dest}')
            skipped.append(name)
            continue
        assigned.add(dest)
        hashed = murmur3_hash_ascii(name)
        if hashed in result:
            raise ValueError(f'Ambiguous material parameter hash for {name}')
        result[hashed] = (item, index, to)
    return result, skipped


def material_abi(mat):
    return (mat.header.mat_name, mat.header.mmtr_path, mat.header.params_size,
            [(p.name, p.component_count, p.param_rel_offset, tuple(p.parameter[:p.component_count]))
             for p in mat.parameters],
            [(t.tex_type, t.tex_path) for t in mat.textures])


def check_bindings(mesh, mat, solver):
    properties = mesh['properties']
    texture_names = {murmur3_hash_ascii(t.tex_type) for t in mat.textures}
    if mesh['cbSize'] != mat.header.params_size or mesh['texCount'] != len(mesh['texPaths']):
        raise ValueError('Static mesh material buffer or texture count mismatch')
    for item in properties:
        index, key = item['mdfPropertyIndex'], item['PropertyNameUTF8Hash']
        if item['parameterType'] == 3:
            if index != -1 or key not in texture_names or not 0 <= texture_index(item) < mesh['texCount']:
                raise ValueError('Invalid mesh texture binding')
        else:
            if not 0 <= index < len(mat.parameters):
                raise ValueError('Invalid mesh parameter index')
            p = mat.parameters[index]
            if key != murmur3_hash_ascii(p.name) or p.component_count != item['mdfParameterValueCount']:
                raise ValueError('Incorrect mesh parameter binding')
    if solver is not None:
        for index, expr in zip(solver['materialIndices'], solver['materialExpressionsList'], strict=True):
            if (not 0 <= index < len(properties) or expr['propertyComponentIndex'] not in (2, 3) or
                    properties[index]['PropertyNameUTF8Hash'] != expr['mdfPropertyHash']):
                raise ValueError('Incorrect mesh animation binding')


class MeshPort:
    """Read callbacks take versioned paths relative to the respective natives/STM."""
    def __init__(self, read_source, read_rise, root, mesh_template, materials):
        self.read_source = read_source
        self.read_rise = read_rise
        self.paths = EffectPaths(root)
        if not self.paths.root or not isinstance(materials, dict) or not materials:
            raise ValueError('Specify a VFX root and material bindings for static meshes')
        self.template = read_rise(resource_name(mesh_template) + '.2109148288')
        self.bindings = {resource_name(k): v for k, v in materials.items()}
        if len(self.bindings) != len(materials):
            raise ValueError('Ambiguous material paths')
        self.files = {}
        self.meshes = {}
        self.materials = {}
        self.layers = []

    def _store(self, path, raw):
        if self.files.setdefault(path, raw) != raw:
            raise ValueError(f'Conflicting converted assets for {path}')

    def _destination(self, path):
        name = resource_name(path)
        return self.paths(name) if name.startswith('art/vfx/') else self.paths.root + '/' + name

    def _texture(self, path):
        name = resource_name(path)
        if name.startswith('systems/'):
            return path
        result = self._destination(name)
        if result + '.28' not in self.files:
            self._store(result + '.28', convert_tex(self.read_source(name + '.241106027')))
        return result

    def _geometry(self, path):
        name = resource_name(path)
        if name not in self.meshes:
            raw = self.read_source(name + '.241111606')
            try:
                stream = self.read_source('streaming/' + name + '.241111606')
            except FileNotFoundError:
                stream = None
            output = build_rise_static_mesh(raw, self.template, streaming=stream)
            mesh = MeshFile()
            if not mesh.read(output, file_version=2109148288, read_extras=True, game='MHRise'):
                raise ValueError(f'Could not verify {name}')
            validate_rise_buffers(output, mesh)
            target = self._destination(name)
            self._store(target + '.2109148288', output)
            self.meshes[name] = target, mesh.material_names[0], len(mesh.meshes[0].lods[0].mesh_groups)
        return self.meshes[name]

    def _material(self, path, mat_name):
        name = resource_name(path)
        key = name, mat_name
        if key in self.materials:
            return self.materials[key]
        spec = self.bindings.get(name)
        if not isinstance(spec, dict) or 'template' not in spec or spec.keys() - {'template', 'parameters', 'textures'}:
            raise ValueError(f'Expected an explicit material binding for {name}')
        native = resource_name(spec['template'])
        source = material(self.read_source(name + '.45'), 45).materials[0]
        doc = material(self.read_rise(native + '.23'), 23)
        target = doc.materials[0]
        target.header.mat_name = mat_name
        params, skipped = slots(source.parameters, target.parameters, spec.get('parameters', {}), 'name')
        textures, unused = slots(source.textures, target.textures, spec.get('textures', {}), 'tex_type')
        for item, _, dest in params.values():
            dest.parameter = deepcopy(item.parameter)
        for item, _, dest in textures.values():
            dest.tex_path = self._texture(item.tex_path)
        expected = material_abi(target)
        raw = doc.write()
        check = material(raw, 23).materials[0]
        if material_abi(check) != expected:
            raise ValueError(f'Changed material parameters, shader or offsets for {name}')
        output = self._destination(name)
        self._store(output + '.23', raw)
        self.materials[key] = (native, output, check.header.params_size, params, textures, skipped + unused)
        return self.materials[key]

    def convert(self, converter, entry, path):
        mesh_attr, = (a for a in entry.attributes if a.name == 'TypeMesh')
        source = mesh_attr.body
        mesh, mat_name, count = self._geometry(source['MeshPath'])
        mirror = ''
        if source['MirrorMeshPath']:
            mirror, other_name, other_count = self._geometry(source['MirrorMeshPath'])
            if (other_name, other_count) != (mat_name, count):
                raise ValueError(f'{path}: incompatible mirrored mesh')
        first, end = source['PartsStartNo']
        if source['MaxPartsNum'] > count or not 0 <= first <= end <= count:
            raise ValueError(f'{path}: mesh part count exceeds converted geometry')
        native, mat, size, params, textures, skipped = self._material(source['MaterialPath'], mat_name)
        candidates = [a for a in converter.mesh_templates if a['MaterialPath'] and
                      resource_name(a['MaterialPath']) == native and a['cbSize'] == size]
        if not candidates:
            raise ValueError(f'{path}: supply a native TypeMesh EFX template bound to {native} ({size} bytes)')
        donor = min(candidates, key=lambda a: (a['PlayType'] != source['PlayType'],
                    a['PlayOrder'] != source['PlayOrder'], abs(a['MaxPartsNum'] - count), a['Flags']))
        properties, links, omitted, mapped = [], [], [], {}
        for old_index, item in enumerate(source['properties']):
            prop = deepcopy(item)
            kind = prop['parameterType']
            match = (textures if kind == 3 else params).get(prop['PropertyNameUTF8Hash'])
            if match is None or kind not in (1, 2, 3):
                omitted.append(record_data(item))
                continue
            _, index, dest = match
            if kind == 3:
                slot = texture_index(prop)
                if not 0 <= slot < len(source['texPaths']):
                    raise ValueError(f'{path}: invalid source texture index {slot}')
                prop['PropertyNameUTF8Hash'] = murmur3_hash_ascii(dest.tex_type)
                prop['mdfPropertyIndex'] = -1
                set_texture_index(prop, len(links))
                links.append(self._texture(source['texPaths'][slot]))
            else:
                if prop['mdfParameterValueCount'] != dest.component_count:
                    raise ValueError(f'{path}: incompatible property width for {dest.name}')
                prop['PropertyNameUTF8Hash'] = murmur3_hash_ascii(dest.name)
                prop['mdfPropertyIndex'] = index
            mapped[old_index] = len(properties), prop
            properties.append(prop)
        converter.issue(path, 'TypeMesh', 'Native material and draw flags with source LOD 0 and playback',
                        source_material=source['MaterialPath'], template=native, unmapped=skipped,
                        omitted_properties=omitted, source_flags=source['Flags'], native_flags=donor['Flags'])
        overrides = dict(Flags=donor['Flags'], MeshPath=mesh, MirrorMeshPath=mirror, MaterialPath=mat,
                         cbSize=size, texCount=len(links), texPaths=links, properties=properties,
                         propertiesDataSize=len(properties)*32)
        body = converter.record(source, converter.schema['AttributeTypes']['TypeMesh'], overrides=overrides, path=path)
        synchronize_textures(body)
        types = converter.schema['AttributeTypes']
        result = [EfxAttribute(types['TypeMesh']['TypeID'], 'TypeMesh', mesh_attr.unique_id, body)]
        for a in entry.attributes:
            if a.name == 'TypeMeshExpression':
                expr = self.expressions(converter, source, mapped, a.body, path)
                if expr is not None:
                    result.append(EfxAttribute(types[a.name]['TypeID'], a.name, a.unique_id, expr))
        self.layers.append(dict(path=path, mesh=mesh, material=mat, parts=count, properties=len(properties)))
        return result

    @staticmethod
    def expressions(converter, mesh, mapped, source, path):
        # Beta indices address the original override array, not the MDF parameter list.
        if any(source['expressionBits']) or source['expressions']['expressions']:
            raise ValueError(f'{path}: unsupported mesh geometry expression channels')
        old = source['materialExpressions']
        expressions, indices = [], []
        for i, expr in zip(old['indices'], old['expressions'], strict=True):
            if not 0 <= i < len(mesh['properties']) or mesh['properties'][i]['PropertyNameUTF8Hash'] != expr['mdfPropertyHash']:
                raise ValueError(f'{path}: material solver has an invalid property reference')
            if i not in mapped:
                converter.issue(path, 'TypeMeshExpression', 'Unmapped material channel',
                                source_fields=record_data(expr))
                continue
            index, prop = mapped[i]
            if (prop['parameterType'], prop['mdfParameterValueCount'], expr['propertyComponentIndex'],
                    expr['unkn5'], expr['struct3Count']) != (2, 1, 1, 1, 0):
                raise ValueError(f'{path}: unsupported material expression component layout')
            # Rise stores scalar range endpoints in the last two floats of a property.
            for component in (2, 3):
                out = deepcopy(expr)
                out['propertyComponentIndex'] = component
                out['mdfPropertyHash'] = prop['PropertyNameUTF8Hash']
                expressions.append(out)
                indices.append(index)
        if not expressions:
            return None
        overrides = dict(matExpressionCount=len(expressions), matExpressionSize=0,
                         indicesCount=len(indices), materialExpressionsList=expressions, materialIndices=indices)
        return converter.record(source, converter.schema['AttributeTypes']['TypeMeshExpression'],
                                overrides=overrides, path=path)

    def package(self, document, effect_path):
        if not self.layers:
            raise ValueError('No supported static mesh layers in this effect')
        self.paths.rebase(document)
        # Resolve non-mesh render dependencies with the same path map used by the EFX.
        def load(key):
            if key in self.files:
                return self.files[key]
            target, _ = key.rsplit('.', 1)
            source = next((k for k, v in self.paths.links.items() if v == target), None)
            if source is None:
                return self.read_rise(key)
            name = resource_name(source)
            if name.endswith('.uvs'):
                raw = convert_uvs(self.read_source(name + '.8'), self.paths)
            elif name.endswith('.tex'):
                raw = convert_tex(self.read_source(name + '.241106027'))
            elif name.endswith('.uvar'):
                raw = preserve_uvar(self.read_source(name + '.3'))
            else:
                raise ValueError(f'Unsupported render link {key}')
            self._store(key, raw)
            return raw

        from .sunbreak_validation import audit_sunbreak
        raw = document.build_validated()
        audit_sunbreak(raw)
        reopened = EfxFile.from_bytes(raw, version=2818730)
        counts = audit_render_assets(reopened, load)
        verified = 0
        for _, doc, _ in scopes(reopened):
            for entry in (*doc.entries, *doc.actions):
                attrs = {a.name: a.body for a in entry.attributes}
                if 'TypeMesh' in attrs:
                    mesh = attrs['TypeMesh']
                    mat = material(load(mesh['MaterialPath'] + '.23'), 23).materials[0]
                    check_bindings(mesh, mat, attrs.get('TypeMeshExpression'))
                    verified += 1
        if verified != len(self.layers):
            raise ValueError('Lost static mesh layers on round trip')
        self._store(resource_name(effect_path) + '.2818730', raw)
        stream = BytesIO()
        with ZipFile(stream, 'w') as archive:
            for key, data in sorted(self.files.items()):
                archive.writestr(ZipInfo('natives/STM/' + key), data, compress_type=ZIP_DEFLATED)
        return stream.getvalue(), counts
