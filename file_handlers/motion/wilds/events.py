"""Translate explicit Wilds weapon mount overrides to Rise WeaponHold keys."""
import math

from ..errors import MotionWriteError
from ..mot_clip.model import ClipInterpolation, ClipPropertyType


TRACK_ROLES = {'app.motion_track.WeaponVisual': 'main',
               'app.motion_track.SubWeaponVisual': 'sub'}
MOUNTS = {'OFF': 'body', 'L_WEP': 'left', 'L_WEP_SUB': 'left',
          'R_WEP': 'right', 'R_WEP_SUB': 'right', 'WEP_SHIELD': 'right'}


def default_hold_keys(properties, end_frame):
    defaults = {}
    for hand, prop in properties.items():
        if not prop.keys or any(k.value != prop.keys[0].value for k in prop.keys):
            raise MotionWriteError('WeaponHold requires a constant native idle template')
        defaults[hand] = int(prop.keys[0].value)
    if set(defaults) != {'left', 'right'} or any(v not in (1, 2, 3, 4) for v in defaults.values()):
        raise MotionWriteError('Unsupported native WeaponHold template states')
    return {f'_{hand}Wp': [(0., value), (end_frame, value)] for hand, value in defaults.items()}


def _tracks(sequences):
    found = {}
    for sequence in sequences:
        for index, node in enumerate(sequence.clip.root.children):
            role = TRACK_ROLES.get(node.name)
            if role is None:
                continue
            for prop in node.properties:
                if prop.name != '_OverwriteWpConstType' or not prop.keys:
                    continue
                row = sequence.tracks[index]
                if any(getattr(row, f'filter_page{i}', 0) for i in range(6)):
                    raise MotionWriteError('Conditional Wilds WeaponVisual filters cannot be transferred')
                if role in found and found[role] != prop:
                    raise MotionWriteError(f'Ambiguous Wilds {role} weapon mount tracks')
                if any(r.intervals and r.owner in (node, prop) for r in sequence.clip.extra_ranges):
                    raise MotionWriteError('Wilds weapon mount ranges cannot be transferred')
                found[role] = prop
    return found


def weapon_hold_keys(motion, properties, *, overrides=()):
    tracks = _tracks(motion.sequences)
    # A slot override replaces the matching mount property, not the whole MOT.
    tracks.update(_tracks(overrides))
    if not tracks:
        return None
    defaults = default_hold_keys(properties, motion.end_frame)
    baseline = {}
    for role, value in (('main', 2), ('sub', 3)):
        hands = [hand for hand in ('left', 'right') if defaults[f'_{hand}Wp'][0][1] in (value, 4)]
        if len(hands) > 1:
            raise MotionWriteError(f'Native idle holds the {role} weapon in both hands ambiguously')
        baseline[role] = hands[0] if hands else 'body'
    frames = {0., motion.end_frame}
    for prop in tracks.values():
        if not math.isfinite(prop.start_frame) or not math.isfinite(prop.end_frame):
            raise MotionWriteError('Wilds weapon mount property has nonfinite timing')
        if 0 <= prop.start_frame <= motion.end_frame:
            frames.add(prop.start_frame)
        if (prop.property_type != ClipPropertyType.ENUM or prop.children or prop.extra_keys
                or prop.speed_points or prop.prev_key_value_set or prop.prev_diff_frame_set
                or prop.next_diff_frame_set or not prop.set_after_end_frame):
            raise MotionWriteError('Unsupported Wilds weapon mount property semantics; use --events none to omit them')
        previous = -math.inf
        for key in prop.keys:
            if (not math.isfinite(key.frame) or key.frame < previous or key.offset_frame or key.curve
                    or key.interpolation not in (ClipInterpolation.DISCRETE, ClipInterpolation.DISCRETE_TO_END)):
                raise MotionWriteError('Unsupported Wilds weapon mount key timing')
            if key.value != 'NONE' and key.value not in MOUNTS:
                raise MotionWriteError(f'Wilds weapon mount {key.value!r} has no Rise WeaponHold equivalent')
            previous = key.frame
            if 0 <= key.frame <= motion.end_frame:
                frames.add(key.frame)
    result = {'_leftWp': [], '_rightWp': []}
    for frame in sorted(frames):
        mounts = dict(baseline)
        for role, prop in tracks.items():
            keys = [k for k in prop.keys if k.frame <= frame]
            if frame >= prop.start_frame and keys:
                value = keys[-1].value
                mounts[role] = baseline[role] if value == 'NONE' else MOUNTS[value]
        for hand in ('left', 'right'):
            roles = {role for role, mount in mounts.items() if mount == hand}
            value = 4 if len(roles) == 2 else 2 if 'main' in roles else 3 if 'sub' in roles else 1
            keys = result[f'_{hand}Wp']
            if not keys or keys[-1][1] != value or frame == motion.end_frame:
                keys.append((frame, value))
    return result


def sampled_hold_keys(samples, timelines, defaults):
    """Sample discrete mounts on the same time mapping as the baked poses."""
    result = {'_leftWp': [], '_rightWp': []}
    for frame, ((_, source_frame), timeline) in enumerate(zip(samples, timelines, strict=True)):
        for name in result:
            keys = (timeline or defaults)[name]
            value = next(value for time, value in reversed(keys) if time <= source_frame)
            if not result[name] or result[name][-1][1] != value or frame == len(samples)-1:
                result[name].append((float(frame), value))
    return result
