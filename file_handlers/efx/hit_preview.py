"""Offline approximation of Rise hit ribbons and camera-facing billboards."""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np


SUPPORTED_TYPES = ("TypeRibbonLength", "TypeBillboard3D")
FPS = 60
_SAMPLES = np.linspace(0.0, 1.0, 4097, dtype=np.float32)
_SRGB = np.rint(np.where(_SAMPLES < .0031308, _SAMPLES * 12.92,
                         1.055 * _SAMPLES ** (1 / 2.4) - .055) * 255).astype(np.uint8)


def emitter_type(entry):
    return next((attribute.name for attribute in entry.attributes if attribute.name.startswith("Type")), None)


def _series(coefficient, age):
    if abs(coefficient - 1.0) < 1e-6:
        return age
    return (1.0 - coefficient ** age) / (1.0 - coefficient)


def _rotation(angles, order):
    x, y, z = angles
    cx, cy, cz = math.cos(x), math.cos(y), math.cos(z)
    sx, sy, sz = math.sin(x), math.sin(y), math.sin(z)
    matrices = {
        "X": ((1, 0, 0), (0, cx, -sx), (0, sx, cx)),
        "Y": ((cy, 0, sy), (0, 1, 0), (-sy, 0, cy)),
        "Z": ((cz, -sz, 0), (sz, cz, 0), (0, 0, 1)),
    }
    result = np.eye(3)
    for axis in ("XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX")[order if 0 <= order < 6 else 0]:
        result = matrices[axis] @ result
    return result


def _normalized(vector):
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 1e-6 else np.zeros_like(vector)


def _srgb_to_linear(rgb):
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _color(word):
    return np.array(tuple(int(word).to_bytes(4, "little")), dtype=np.float32) / 255.0


def _linear_texture(frame):
    rgba = np.asarray(frame, dtype=np.float32) / 255.0
    rgba[:, :, :3] = _srgb_to_linear(rgba[:, :, :3])
    return rgba


@dataclass(frozen=True)
class Camera:
    yaw: float = 55.0
    pitch: float = 16.0
    span: float = 16.0

    def basis(self):
        yaw, pitch = map(math.radians, (self.yaw, self.pitch))
        right = np.array((math.cos(yaw), 0.0, -math.sin(yaw)))
        eye = np.array((math.sin(yaw) * math.cos(pitch), math.sin(pitch), math.cos(yaw) * math.cos(pitch)))
        return right, np.cross(eye, right), eye


@dataclass(frozen=True)
class Sprite:
    center: np.ndarray
    length: float
    width: float
    opacity: float
    texture: np.ndarray


class HitEmitter:
    def __init__(self, entry, frames=(), texture_fps=0.0):
        self.name = entry.name
        self.kind = emitter_type(entry)
        if self.kind not in SUPPORTED_TYPES:
            raise ValueError(f"Unsupported hit preview emitter: {self.kind or entry.name}")
        self.attributes = {attribute.name: attribute.body for attribute in entry.attributes}
        self.frames = tuple(_linear_texture(frame) for frame in frames)
        self.texture_fps = max(0.0, texture_fps)
        self.first_pattern = int(self.get("UVSequence", "PatternNo", (0, 0))[0])
        self.position = np.array(self.get("Transform3D", "LocalPosition", (0, 0, 0)), dtype=float)
        self.scale = np.abs(self.get("Transform3D", "LocalScale", (1, 1, 1)))
        self.rotation = _rotation(self.get("Transform3D", "LocalRotation", (0, 0, 0)),
                                  self.get("Transform3D", "RotationOrder", 0))
        self.axis = self.direction(self.kind, "Direction")
        if not np.any(self.axis):
            self.axis = self.rotation[:, 2]
        self.velocity = self.direction("Velocity3D", "DirectionVector") * self.get("Velocity3D", "Speed", (0, 0))[0]
        self.decay = max(0.0, self.get("Velocity3D", "SpeedCoef", (1, 0))[0])
        self.offset = np.array(self.get("Velocity3D", "Offset", (0, 0, 0)))
        self.delay = max(0.0, self.get("Spawn", "EmitterDelayFrame", (0, 0))[0])
        self.appear = max(0, self.get("Life", "AppearFrame", (0, 0))[0])
        self.keep = max(0, self.get("Life", "KeepFrame", (30, 30))[0])
        self.fade = max(0, self.get("Life", "VanishFrame", (0, 0))[0])
        self.life = self.appear + self.keep + self.fade
        self.interval = max(1.0, float(self.get("Spawn", "IntervalFrame", (1, 1))[0]))
        self.loops = max(1, int(self.get("Spawn", "LoopNum", (1, 0))[0]))
        self.maximum = max(0, int(self.get("Spawn", "MaxParticles", 1)))
        self.blend = self.get(self.kind, "BlendFlags" if self.ribbon else "Flags", 0) & 15
        self.energy = max(0.0, self.get(self.kind, "ColorRate", 1.0))
        self.intensity = max(0.0, self.get(self.kind, "Intensity", 0.0))
        self.alpha_rate = self.get(self.kind, "AlphaRate", 1.0)
        shader = self.attributes.get("ShaderSettings")
        # Sunbreak stores soft-particle distance here; the preview has no scene depth.
        self.saturation = (self.get("ShaderSettings", "Saturation", 1.0)
                           if shader is not None and shader.version != 2818730 else 1.0)
        self.tint = _color(self.get(self.kind, "Color", 0xffffffff))
        self.roll = self.get(self.kind, "Rotation", (0, 0))[0]

    @property
    def ribbon(self):
        return self.kind == "TypeRibbonLength"

    @property
    def last_frame(self):
        return self.delay + (self.loops - 1) * self.interval + self.life

    def get(self, attribute, field, default):
        record = self.attributes.get(attribute)
        return record[field] if record is not None and field in record.fields else default

    def direction(self, attr, prefix):
        local = np.array([self.get(attr, prefix + axis, (0, 0))[0] for axis in "XYZ"])
        return _normalized(self.rotation @ local)

    def size(self, field, age, axis):
        limits = self.get(self.kind, field, (0, 1))
        base = limits[0] if self.ribbon else limits[1] if limits[1] > 0 else limits[0]
        return self.animated_size(base, age, axis)

    def animated_size(self, base, age, axis):
        coefficient = max(0.0, self.get("ScaleAnim", axis + "AddCoef", (1, 0))[0])
        addition = self.get("ScaleAnim", axis + "Add", (0, 0))[0]
        return max(0.0, base * coefficient ** age + addition * _series(coefficient, age))

    def sprites(self, frame):
        if frame < self.delay or self.life <= 0 or not self.maximum:
            return
        elapsed = frame - self.delay
        last = min(self.loops - 1, math.floor(elapsed / self.interval))
        first_alive = math.floor((elapsed - self.life) / self.interval) + 1
        for spawn in range(max(0, first_alive, last - min(self.maximum, 64) + 1), last + 1):
            age = elapsed - spawn * self.interval
            alpha = min(age / self.appear, 1.0) if self.appear else 1.0
            if self.fade and age > self.appear + self.keep:
                alpha *= max(0.0, (self.life - age) / self.fade)
            size = self.size("SizeScalar", age, "SizeScalar")
            if self.ribbon:
                length = self.get(self.kind, "Length", (1, 0))[0] * self.animated_size(1.0, age, "SizeY")
                width = self.size("Width", age, "SizeX")
                length *= float(np.linalg.norm(self.scale * (self.rotation.T @ self.axis)))
                width *= float(self.scale[0])
            else:
                length = self.size("SizeX", age, "SizeX") * self.scale[0]
                width = self.size("SizeY", age, "SizeY") * self.scale[1]
                if not width:
                    width = length
            center = self.position + self.offset + self.velocity * (_series(self.decay, age) / FPS)
            if self.frames:
                offset = int(age * self.texture_fps / FPS)
                texture = self.frames[(self.first_pattern + offset) % len(self.frames)]
            else:
                texture = np.ones((1, 1, 4), dtype=np.float32)
            opacity = alpha * self.tint[3] * (self.alpha_rate if self.alpha_rate > 0 else 1.0)
            yield Sprite(center, length * size, width * size, opacity, texture)


@lru_cache(maxsize=6)
def _background(width, height, bright):
    background = np.broadcast_to(
        np.array((.23, .25, .27) if bright else (.026, .031, .040), dtype=np.float32),
        (height, width, 3),
    ).copy()
    step = max(20, int(min(width, height) / 12))
    background[height // 2 % step::step] *= 1.16
    background[:, width // 2 % step::step] *= 1.16
    return background


def _texture_at(texture, u, v):
    height, width = texture.shape[:2]
    x = u * (width - 1)
    y = v * (height - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    top = texture[y0, x0] * (1.0 - fx) + texture[y0, x1] * fx
    bottom = texture[y1, x0] * (1.0 - fx) + texture[y1, x1] * fx
    return (top * (1.0 - fy) + bottom * fy).astype(np.float32)


def _draw(canvas, emitter, sprite, project, eye, ribbon_uv, ribbon_width):
    if sprite.opacity <= 0 or sprite.length <= 0 or sprite.width <= 0:
        return
    center = project(sprite.center)
    if emitter.ribbon:
        length = project(emitter.axis) * sprite.length
        width = project(_normalized(np.cross(emitter.axis, eye))) * sprite.width * ribbon_width
        anchor = emitter.get(emitter.kind, "BasingPoint", (0.5, 0.5))[0]
    else:
        c, s = math.cos(emitter.roll), math.sin(emitter.roll)
        length = np.array((c, -s)) * sprite.length * project.unit
        width = np.array((s, c)) * sprite.width * project.unit
        anchor = .5
    center += (canvas.shape[1] / 2, canvas.shape[0] / 2)
    origin = center - length * anchor - width * .5
    matrix = np.column_stack((length, width))
    if abs(np.linalg.det(matrix)) < 0.05:
        return
    corners = np.array((origin, origin + length, origin + width, origin + length + width))
    lo = np.maximum(np.floor(corners.min(axis=0)), 0).astype(int)
    hi = np.minimum(np.ceil(corners.max(axis=0)), (canvas.shape[1], canvas.shape[0])).astype(int)
    if np.any(lo >= hi):
        return
    xx, yy = np.meshgrid(np.arange(lo[0], hi[0]) + .5, np.arange(lo[1], hi[1]) + .5)
    xy = np.stack((xx - origin[0], yy - origin[1]), axis=-1)
    uv = xy @ np.linalg.inv(matrix).T
    valid = ((uv >= 0) & (uv <= 1)).all(axis=-1)
    u, v = np.clip(uv, 0, 1).transpose(2, 0, 1)
    if emitter.ribbon and ribbon_uv == "v":
        u, v = v, u
    color = _texture_at(sprite.texture, u, v)
    alpha = (valid * np.clip(color[..., 3] * sprite.opacity, 0.0, 1.0))[..., None]
    source = color[:, :, :3]
    if emitter.saturation != 1.0:
        luma = (source @ np.array((.2126, .7152, .0722), dtype=np.float32))[..., None]
        source = np.maximum(0.0, luma + emitter.saturation * (source - luma))
    source = source * _srgb_to_linear(emitter.tint[:3]) * min(64.0, emitter.energy)
    dest = canvas[lo[1]:hi[1], lo[0]:hi[0]]
    if emitter.blend in (2, 3):
        dest += alpha * source * (1.0 + min(8.0, emitter.intensity))
    elif emitter.blend == 4:
        dest *= 1.0 - alpha + alpha * source
    else:
        dest[:] = dest * (1.0 - alpha) + source * alpha


class _Projection:
    def __init__(self, right, up, unit):
        self.matrix = np.stack((right, -up)) * unit
        self.unit = unit

    def __call__(self, vector):
        return self.matrix @ vector


def _bloom(rgb):
    # Blur a reduced image so playback cost scales with the viewport, not glow size.
    h, w = rgb.shape[:2]
    small = np.maximum(rgb[::4, ::4] - .8, 0.0)
    for axis in (0, 1):
        padding = [(0, 0)] * 3
        padding[axis] = (2, 2)
        original = np.pad(small, padding, mode="edge").swapaxes(0, axis)
        count = small.shape[axis]
        small = sum(weight * original[i:i + count] for i, weight in enumerate((1, 4, 6, 4, 1))).swapaxes(0, axis) / 16
    return np.repeat(np.repeat(small, 4, axis=0), 4, axis=1)[:h, :w] * .19


def render_hit(emitters, frame, *, size=(900, 500), camera=Camera(), exposure=0.0, bright=False, bloom=True,
               ribbon_uv="v", ribbon_width=1.0):
    width, height = size
    right, up, eye = camera.basis()
    project = _Projection(right, up, width / max(0.1, camera.span))
    canvas = _background(width, height, bright).copy()
    sprites = [(float(sprite.center @ eye), emitter, sprite)
               for emitter in emitters for sprite in emitter.sprites(frame)]
    for _, emitter, sprite in sorted(sprites, key=lambda item: item[0]):
        _draw(canvas, emitter, sprite, project, eye, ribbon_uv, ribbon_width)
    canvas *= 2.0 ** exposure
    if bloom:
        canvas += _bloom(canvas)
    return _SRGB[(canvas.clip(0, 1) * 4096 + .5).astype(np.uint16)]
