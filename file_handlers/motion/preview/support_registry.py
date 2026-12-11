from __future__ import annotations

from ..dmc5_codec import DMC5_MOTION_FORMAT_CODEC
from ..mhr.codec import MHR_MOTION_FORMAT_CODEC
from ..mhr.tree import RiseTree
from ..wilds.codec import WILDS_MOTION_FORMAT_CODEC, WILDS_ASCENDANCE_MOTION_FORMAT_CODEC
from ..lmt.codec import LMT_MOTION_FORMAT_CODEC
from ..lmt.mhw_codec import MHW_LMT_MOTION_FORMAT_CODEC
from dataclasses import replace
from ..evaluation.mhr import MHR_EVALUATION_PROFILE
from ..evaluation.sampling import RotationInterpolation
from ..evaluation import DMC5_EVALUATION_PROFILE
from ..format_codec import MotionFormatCodec, base_motion_codec
from ..runtime.dmc5 import DMC5_ENTITY_MOTION_BACKEND
from .catalog_reader import Dmc5MotionListCatalogReader
from .resolution import DMC5_TREE_MOTION_REFERENCES, TreeMotionTarget
from .support import EntityMotionSupport, MotionPreviewSupport


DMC5_ENTITY_MOTION_SUPPORT = EntityMotionSupport(
    format_codec=DMC5_MOTION_FORMAT_CODEC,
    evaluation=DMC5_EVALUATION_PROFILE,
    tree_references=DMC5_TREE_MOTION_REFERENCES,
    backend=DMC5_ENTITY_MOTION_BACKEND,
    catalog_reader=Dmc5MotionListCatalogReader(DMC5_MOTION_FORMAT_CODEC.profile),
)

ENTITY_MOTION_SUPPORTS = (DMC5_ENTITY_MOTION_SUPPORT,)


class MhrTreeMotionReferences:
    def extract(self, tree):
        if not isinstance(tree, RiseTree):
            raise ValueError('Unsupported Motion Tree format for this preview')
        return tuple(TreeMotionTarget(ref.node.name or ref.node.class_name, ref.bank_id, ref.motion_id)
                     for ref in tree.motion_references), ()


MHR_MOTION_PREVIEW_SUPPORT = MotionPreviewSupport(
    MHR_MOTION_FORMAT_CODEC, MHR_EVALUATION_PROFILE, MhrTreeMotionReferences(),
)
WILDS_EVALUATION_PROFILE = replace(MHR_EVALUATION_PROFILE, name='Monster Hunter Wilds')
WILDS_MOTION_PREVIEW_SUPPORT = MotionPreviewSupport(
    WILDS_MOTION_FORMAT_CODEC, WILDS_EVALUATION_PROFILE, MhrTreeMotionReferences(),
)
WILDS_ASCENDANCE_MOTION_PREVIEW_SUPPORT = MotionPreviewSupport(
    WILDS_ASCENDANCE_MOTION_FORMAT_CODEC, WILDS_EVALUATION_PROFILE, MhrTreeMotionReferences(),
)
LMT_MOTION_PREVIEW_SUPPORT = MotionPreviewSupport(
    LMT_MOTION_FORMAT_CODEC, replace(MHR_EVALUATION_PROFILE, name='Monster Hunter XX',
        sampling_policy=replace(MHR_EVALUATION_PROFILE.sampling_policy,
                                rotation_interpolation=RotationInterpolation.SHORTEST_SLERP)), MhrTreeMotionReferences(),
)
MHW_LMT_MOTION_PREVIEW_SUPPORT = MotionPreviewSupport(
    MHW_LMT_MOTION_FORMAT_CODEC,
    replace(LMT_MOTION_PREVIEW_SUPPORT.evaluation, name='Monster Hunter World'),
    MhrTreeMotionReferences(),
)
MOTION_PREVIEW_SUPPORTS = (*ENTITY_MOTION_SUPPORTS, MHR_MOTION_PREVIEW_SUPPORT, WILDS_MOTION_PREVIEW_SUPPORT, WILDS_ASCENDANCE_MOTION_PREVIEW_SUPPORT, LMT_MOTION_PREVIEW_SUPPORT, MHW_LMT_MOTION_PREVIEW_SUPPORT)


def entity_motion_support_for_game(
    game_version: str,
) -> EntityMotionSupport | None:
    normalized = str(game_version).strip().upper()
    return next(
        (
            support
            for support in ENTITY_MOTION_SUPPORTS
            if support.backend.game_version.upper() == normalized
        ),
        None,
    )


def entity_motion_support_for_format(
    codec: MotionFormatCodec,
) -> MotionPreviewSupport | None:
    matches = tuple(
        support
        for support in MOTION_PREVIEW_SUPPORTS
        if support.format_codec is base_motion_codec(codec)
    )
    if len(matches) != 1:
        return None
    support = matches[0]
    if support.format_codec is codec:
        return support
    if isinstance(support, EntityMotionSupport):
        return replace(support, format_codec=codec,
                       catalog_reader=Dmc5MotionListCatalogReader(codec.profile))
    return replace(support, format_codec=codec)
