"""Import a Wilds effect provider element by physical instance, including its child records."""
from pathlib import Path

from file_handlers.efx.ascendance_assets import EffectPaths
from file_handlers.rsz.ascendance_effect import import_element
from file_handlers.rsz.effect_elements import find_element, find_root
from file_handlers.rsz.inspection import scalar
from file_handlers.rsz.rsz_file import RszFile
from tools.cli.runtime import EditResult, MHR_REGISTRY, integer
from utils.type_registry import TypeRegistry


def configure(parser):
    parser.add_argument('--donor', type=Path, required=True, help='Ascendance EPV .pfb.18')
    parser.add_argument('--donor-registry', type=Path, required=True, help='matching Wilds RSZ dump')
    parser.add_argument('--instance', type=integer, required=True, help='donor element instance from pfb elements')
    parser.add_argument('--new-id', type=integer, required=True)
    parser.add_argument('--joint', help='Rise joint name (empty string clears the attachment name)')
    parser.add_argument('--child', type=integer, help='Rise RelationChildId')
    parser.add_argument('--parent-degree', type=integer, help='Rise ParentDegree')
    parser.add_argument('--vfx-root', help='map Art/VFX references to this relative Rise directory')
    parser.add_argument('--allow-approximations', action='store_true', help='retain unsupported donor fields in the report')
    parser.set_defaults(run=run, extra_inputs=lambda args: (MHR_REGISTRY, args.donor, args.donor_registry))


def _parse(path, raw, registry, game):
    doc = RszFile()
    doc.filepath, doc.type_registry, doc.game_version = str(path), registry, game
    doc.read(raw, validate_type_registry=True)
    doc.validate_type_registry_state()
    return doc


def _snapshot(doc):
    return [{k: scalar(v) for k, v in doc.parsed_elements[i].items()}
            for i in range(1, len(doc.instance_infos)) if i in doc.parsed_elements]


def run(args):
    if not args.donor.name.lower().endswith('.pfb.18') or not all(
            p.name.lower().endswith('.pfb.17') for p in (args.source, args.output)):
        raise ValueError('Expected Ascendance .pfb.18 donor and Rise .pfb.17 input and output')
    donor = _parse(args.donor, args.donor.read_bytes(), TypeRegistry(str(args.donor_registry)), 'MHWilds')
    registry = TypeRegistry(str(MHR_REGISTRY))
    target = _parse(args.source, args.source.read_bytes(), registry, 'MHRise')
    paths = EffectPaths(args.vfx_root)
    report = import_element(donor, target, args.instance, args.new_id, remap=paths,
                            joint=args.joint, child=args.child, parent_degree=args.parent_degree,
                            allow_approximations=args.allow_approximations)
    expected = _snapshot(target)
    result = target.build_validated()
    check = _parse(args.output, result, registry, 'MHRise')
    if (_snapshot(check) != expected or check.build_validated() != result
            or find_element(check, args.new_id)[1] != report['instance']
            or find_root(check) != find_root(target)
            or not set(report['resources']).issubset(check._resource_str_map.values())):
        raise ValueError('Imported EPV graph or resources changed during serialization')
    return EditResult(result, {**report, 'links': paths.links, 'external_assets_verified': False})
