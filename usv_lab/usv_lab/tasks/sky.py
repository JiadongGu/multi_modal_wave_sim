"""A painted sky for the renderer: a lat-long sky picture as the dome light's texture, and a sun aimed from the same
angles. Render-only: nothing here touches the physics, the lidar or the safe-speed maps.

Ported from the extension's tools/make_scene.py (_sky, _noise, _write_png): numpy only, nothing fetched. Gradient from a
pale horizon to a deep zenith, fractal clouds in a band above the horizon (so the water has structure to reflect: a
smooth sky in a mirror-like sea reads as a swimming pool), the sun's glow and disc, and a dark sea-coloured lower half
(black there reads as a hole under the water). Cloud seed and sun angles are free variation for camera policies.

    apply_sky(stage, cfg.sky)   # once, while building the scene (before the simulation starts)
"""

from __future__ import annotations

import math
import os
import struct
import tempfile
import zlib
from dataclasses import dataclass

import numpy as np


@dataclass
class SkyCfg:
    sun_elev: float = 35.0            # [deg] above the horizon
    sun_az: float = 135.0             # [deg] from +x, counter-clockwise
    clouds: float = 0.45              # cloud cover 0..1
    seed: int = 7                     # cloud pattern
    brightness: float = 0.45          # one dial for the whole scene's exposure (the sea mostly reflects the sky)
    width: int = 2048                 # texture width (height = width / 2)
    dome_intensity: float = 1200.0    # x brightness
    sun_intensity: float = 3000.0


def _write_png(path, rgb):
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(raw, 9)))
        f.write(chunk(b"IEND", b""))


def _noise(shape, octaves=5, seed=7):
    """Fractal value noise, tiling in x (the sky is equirectangular: a seam would scar every reflection)."""
    rng = np.random.default_rng(seed)
    h, w = shape
    out = np.zeros(shape)
    amp, res = 1.0, 4
    for _ in range(octaves):
        g = rng.random((res + 1, res * 2 + 1))
        g[:, -1] = g[:, 0]
        yi, xi = np.linspace(0, res, h), np.linspace(0, res * 2, w)
        y0, x0 = np.floor(yi).astype(int), np.floor(xi).astype(int)
        fy, fx = (yi - y0)[:, None], (xi - x0)[None, :]
        fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
        y1, x1 = np.minimum(y0 + 1, res), np.minimum(x0 + 1, res * 2)
        top = g[y0][:, x0] * (1 - fx) + g[y0][:, x1] * fx
        bot = g[y1][:, x0] * (1 - fx) + g[y1][:, x1] * fx
        out += amp * (top * (1 - fy) + bot * fy)
        amp, res = amp * 0.5, res * 2
    out -= out.min()
    return out / max(out.max(), 1e-9)


def sky_image(c: SkyCfg) -> tuple[np.ndarray, np.ndarray]:
    """(rgb [H, W, 3] uint8 lat-long picture, unit vector towards the sun)."""
    width, height = c.width, c.width // 2
    u = (np.arange(width) + 0.5) / width
    v = (np.arange(height) + 0.5) / height
    az, zenith = np.meshgrid(u * 2.0 * np.pi, v * np.pi, indexing="xy")
    elev = np.pi / 2.0 - zenith
    ce = np.cos(elev)
    d = np.stack([ce * np.cos(az), ce * np.sin(az), np.sin(elev)], axis=-1)
    se, sa = np.radians(c.sun_elev), np.radians(c.sun_az)
    sun = np.array([np.cos(se) * np.cos(sa), np.cos(se) * np.sin(sa), np.sin(se)])
    cos_sun = np.clip((d * sun).sum(axis=-1), -1.0, 1.0)
    up = np.clip(np.sin(elev), 0.0, 1.0)
    t = up ** 0.8
    col = np.array([0.42, 0.52, 0.64]) * (1 - t)[..., None] + np.array([0.06, 0.13, 0.30]) * t[..., None]
    if c.clouds > 0.0:
        n = _noise(elev.shape, octaves=5, seed=c.seed)
        band = np.clip(np.sin(elev), 0.0, 1.0) ** 0.35 * (np.sin(elev) > 0.02)
        amount = np.clip((n - (1.0 - c.clouds)) / max(c.clouds, 1e-6), 0, 1) ** 1.6 * band
        lit, shadow = np.array([0.92, 0.93, 0.95]) * c.brightness * 2.2, np.array([0.45, 0.48, 0.55]) * c.brightness * 2.2
        cloud = shadow + (lit - shadow) * (1.0 - amount)[..., None]
        col = col * (1 - amount[..., None]) + cloud * amount[..., None]
    col += np.array([1.0, 0.86, 0.66]) * (np.clip(cos_sun, 0, 1) ** 220)[..., None] * 0.9
    col *= c.brightness
    col += np.array([1.0, 0.97, 0.90]) * (cos_sun > np.cos(np.radians(1.2)))[..., None]
    below = np.clip(-np.sin(elev), 0.0, 1.0)[..., None]
    col = col * (1 - below) + np.array([0.03, 0.05, 0.07]) * c.brightness * below
    col += np.array([0.10, 0.10, 0.08]) * c.brightness * np.exp(-(elev[..., None] / 0.045) ** 2) * 0.5
    return (np.clip(col, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8), sun


def apply_sky(stage, c: SkyCfg, dome_path: str = "/World/Sky", sun_path: str = "/World/Sun") -> str:
    """Give the scene's dome light the painted sky and aim the sun from the same angles. Returns the PNG path."""
    from pxr import Gf, Sdf, UsdGeom, UsdLux

    rgb, sun_vec = sky_image(c)
    path = os.path.join(tempfile.gettempdir(), f"usv_sky_{c.seed}_{int(c.sun_elev)}_{int(c.sun_az)}_{int(100 * c.clouds)}.png")
    _write_png(path, rgb)
    dome = UsdLux.DomeLight(stage.GetPrimAtPath(dome_path))
    if not dome:
        dome = UsdLux.DomeLight.Define(stage, dome_path)
    dome.CreateIntensityAttr().Set(c.dome_intensity * c.brightness)
    dome.CreateTextureFileAttr().Set(Sdf.AssetPath(path))
    dome.CreateTextureFormatAttr().Set("latlong")
    try:                                              # lat-long domes are authored Y-up; this stage is Z-up
        dome.CreatePoleAxisAttr().Set("Z")
    except Exception:                                 # noqa: BLE001 - older USD: turn the dome instead
        xf = UsdGeom.Xformable(dome.GetPrim())
        xf.ClearXformOpOrder()
        xf.AddRotateXOp().Set(90.0)
    sun = UsdLux.DistantLight(stage.GetPrimAtPath(sun_path))
    if not sun:
        sun = UsdLux.DistantLight.Define(stage, sun_path)
    sun.CreateIntensityAttr().Set(c.sun_intensity)
    sun.CreateAngleAttr().Set(0.53)
    sun.CreateColorAttr().Set(Gf.Vec3f(1.0, 0.95, 0.88))
    rot = Gf.Rotation(Gf.Vec3d(0, 0, -1), Gf.Vec3d(*(-sun_vec)))      # a distant light shines along its -Z
    xf = UsdGeom.Xformable(sun.GetPrim())
    xf.ClearXformOpOrder()
    prim = sun.GetPrim()
    attr = prim.GetAttribute("xformOp:orient")
    if attr and attr.GetTypeName() == "quatd":              # Isaac Lab spawns the sun with a double-precision orient
        op = xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
        op.Set(Gf.Quatd(rot.GetQuat()))
    else:
        op = xf.AddOrientOp(UsdGeom.XformOp.PrecisionFloat)
        op.Set(Gf.Quatf(Gf.Quatd(rot.GetQuat())))
    return path


def water_material(stage, path: str = "/World/Looks/Water", roughness: float = 0.06,
                   deep=(0.0, 0.05, 0.12)):
    """UsdPreviewSurface water: index of refraction 1.33 (the default 1.5 is glass: how much the sea reflects at a
    grazing angle vs straight down is most of what makes it read as water), diffuse from each vertex's displayColor
    (deep blue, white where foam is drawn). roughness 0.06 for videos; ~0.2 for policy cameras (less sun glare)."""
    from pxr import Gf, Sdf, UsdShade

    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    reader = UsdShade.Shader.Define(stage, f"{path}/DisplayColor")
    reader.CreateIdAttr("UsdPrimvarReader_float3")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
    reader.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*deep))
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(reader.ConnectableAPI(), "result")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.33)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material
