import re
lazy from file_handlers.uvar.uvar_handler import UvarHandler
lazy from file_handlers.rsz.rsz_handler import RszHandler
lazy from file_handlers.msg.msg_handler import MsgHandler
lazy from file_handlers.cfil.cfil_handler import CfilHandler
lazy from file_handlers.motbank.motbank_handler import MotbankHandler
lazy from file_handlers.mcambank.mcambank_handler import McambankHandler
lazy from file_handlers.mdf.mdf_handler import MdfHandler
lazy from file_handlers.tex.tex_handler import TexHandler
lazy from file_handlers.tex.dds_handler import DdsHandler
lazy from file_handlers.mesh.mesh_handler import MeshHandler
lazy from file_handlers.stmesh.stmesh_handler import StmeshHandler
lazy from file_handlers.sdftex.sdftex_handler import SdfTexHandler
lazy from file_handlers.sdf.sdf_handler import SdfHandler
lazy from file_handlers.sound.sound_handler import SoundHandler
lazy from file_handlers.clip.clip_handler import ClipHandler
lazy from file_handlers.bhvt.bhvt_handler import BhvtHandler
lazy from file_handlers.fchar.fchar_handler import FcharHandler
lazy from file_handlers.motion.motion_handler import MotionHandler
lazy from file_handlers.jcns.jcns_handler import JcnsHandler
lazy from file_handlers.skeleton.skeleton_handler import SkeletonHandler
lazy from file_handlers.maba.maba_handler import MabaHandler
lazy from file_handlers.uvs.uvs_handler import UvsHandler
lazy from file_handlers.htex.htex_handler import HtexHandler
lazy from file_handlers.gui.gui_handler import GuiHandler
lazy from file_handlers.gcf.gcf_handler import GcfHandler
lazy from file_handlers.gcp.gcp_handler import GcpHandler
lazy from file_handlers.efcsv.efcsv_handler import EfcsvHandler
lazy from file_handlers.ift.ift_handler import IftHandler
lazy from file_handlers.oft.oft_handler import OftHandler
lazy from file_handlers.rcol.rcol_handler import RcolHandler
lazy from file_handlers.fol.fol_handler import FolHandler
lazy from file_handlers.rtex.rtex_handler import RtexHandler
lazy from file_handlers.efx.efx_handler import EfxHandler
lazy from file_handlers.mmtr.mmtr_handler import MmtrHandler
lazy from file_handlers.wel.wel_handler import WelHandler
lazy from file_handlers.mov.mov_handler import MovHandler
lazy from file_handlers.wcc.wcc_handler import WccHandler


def is_handler_type(handler, class_name: str) -> bool:
    return any(cls.__name__ == class_name for cls in type(handler).__mro__)


def _handler_classes():
    yield UvarHandler
    yield RszHandler
    yield MsgHandler
    yield CfilHandler
    yield MotbankHandler
    yield McambankHandler
    yield MdfHandler
    yield TexHandler
    yield DdsHandler
    yield MeshHandler
    yield StmeshHandler
    yield SdfTexHandler
    yield SdfHandler
    yield SoundHandler
    yield ClipHandler
    yield BhvtHandler
    yield FcharHandler
    yield MotionHandler
    yield JcnsHandler
    yield SkeletonHandler
    yield MabaHandler
    yield UvsHandler
    yield HtexHandler
    yield GuiHandler
    yield GcfHandler
    yield GcpHandler
    yield IftHandler
    yield OftHandler
    yield RcolHandler
    yield FolHandler
    yield RtexHandler
    yield EfxHandler


def get_handler_for_data(data: bytes, filename: str = ""):
    fn = filename.lower()
    if re.search(r"\.mmtr\.\d+(?:\.[^.]+)*$", fn):
        return MmtrHandler()
    if re.search(r"\.wel\.\d+(?:\.[^.]+)*$", fn):
        return WelHandler()
    if re.search(r"\.mov\.\d+(?:\.[^.]+)*$", fn):
        return MovHandler()
    if re.search(r"\.efcsv\.\d+(?:\.[^.]+)*$", fn):
        return EfcsvHandler()
    if re.search(r"\.(?:wcc|wcp|wcst|wgs|wss|wcsw|wcss|wcsa|wcsf|wcbk|wcggp|wcgp|wcja|wcjm|wcjmv|wcjr|wcmo|wcms|wcmsw"
                 r"|wcmts|wcr|wcrb|wcrd|wcswn|wcta|wcv|amix|swms|wfa|wms|wpi|wtos|wtot)(?:\.\d+)?(?:\.[^.]+)*$", fn):
        return WccHandler()
    for handler_class in _handler_classes():
        if handler_class.can_handle(data):
            return handler_class()
    raise ValueError("Unsupported file type")
