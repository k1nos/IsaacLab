# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Set the SO-101's look (materials, cables), the room around it and the light from a small dictionary.

The SO-101 asset's colors differ from the real follower's: its camera board is green, and it has no servo cables.
A look is a plain dictionary (read from JSON), so the same look can be applied when rendering saved real poses
and when recording demonstrations. Every key is optional; a missing key keeps what the scene already has.

Robot:

* ``plastic``: RGB of the 3D-printed parts; ``plastic_roughness``.
* ``motor``: RGB of the STS3215 servos; ``motor_roughness``.
* ``pcb``: RGB of the wrist camera board.
* ``dome``: ``{"intensity": float, "color": [r, g, b]}`` for the scene's dome light.
* ``lamp``: ``{"intensity": float, "color": [r, g, b], "pos": [x, y, z], "radius": float}``, a sphere light that
  casts shadows like a room lamp. Its position is in the world frame.
* ``cables``: a list of ``{"name": str, "color": [r, g, b], "radius": float, "segments": [[body, [x0, y0, z0],
  [x1, y1, z1]], ...]}``. Each segment is a straight tube between two points given in a robot body's frame, added
  as a visual-only child of that body so that it moves with the arm.

Room:

* ``colors``: ``{"Table": [r, g, b], "Wall": [r, g, b], ...}``, the diffuse color of a scene prim under each
  environment (every preview-surface shader below it).
* ``panels``: a list of ``{"name": str, "pos": [x, y, z], "size": [sx, sy, sz], "color": [r, g, b]}``, visual-only
  boxes in the environment frame (for example a dark backdrop like the real shelves).
* ``die_pips``: ``{"color": [r, g, b], "radius": float, "size": float}``, pips on the faces of the die (edge
  ``size``) in the standard layout.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pxr import Usd

PLASTIC_MATERIALS = ("material_a_d_printed", "material_a_3d_printed")
MOTOR_MATERIAL = "material_sts3215"
PCB_MATERIAL = "PCB"


def _set(shader_prim: Usd.Prim, name: str, value: Any, kind: str = "color"):
    from pxr import Gf, Sdf

    attr = shader_prim.GetAttribute(f"inputs:{name}")
    if not attr:
        attr = shader_prim.CreateAttribute(
            f"inputs:{name}", Sdf.ValueTypeNames.Color3f if kind == "color" else Sdf.ValueTypeNames.Float
        )
    attr.Set(Gf.Vec3f(*value) if kind == "color" else float(value))


def apply_look(stage: Usd.Stage, env_paths: list[str], look: dict, light_path: str = "/World/light"):
    """Apply ``look`` to the environments at ``env_paths`` (``/World/envs/env_<i>``) and to the scene lights."""
    from pxr import Gf, UsdGeom, UsdLux

    for env_path in env_paths:
        _apply_room(stage, env_path, look)
        root = f"{env_path}/Robot"
        for name in PLASTIC_MATERIALS:
            shader = stage.GetPrimAtPath(f"{root}/Looks/{name}/Shader")
            if not shader:
                continue
            if "plastic" in look:
                _set(shader, "diffuse_color_constant", look["plastic"])
            if "plastic_roughness" in look:
                _set(shader, "reflection_roughness_constant", look["plastic_roughness"], "float")
        shader = stage.GetPrimAtPath(f"{root}/Looks/{MOTOR_MATERIAL}/Shader")
        if shader and "motor" in look:
            _set(shader, "diffuse_color_constant", look["motor"])
        if shader and "motor_roughness" in look:
            _set(shader, "reflection_roughness_constant", look["motor_roughness"], "float")
        shader = stage.GetPrimAtPath(f"{root}/Looks/{PCB_MATERIAL}/Shader")
        if shader and "pcb" in look:
            _set(shader, "diffuse_tint", look["pcb"])
        for cable in look.get("cables", []):
            _add_cable(stage, root, cable)

    if "dome" in look:
        dome = stage.GetPrimAtPath(light_path)
        dome.GetAttribute("inputs:intensity").Set(float(look["dome"]["intensity"]))
        dome.GetAttribute("inputs:color").Set(Gf.Vec3f(*look["dome"]["color"]))
    if "lamp" in look:
        lamp_cfg = look["lamp"]
        lamp = UsdLux.SphereLight.Define(stage, "/World/lamp")
        lamp.CreateIntensityAttr(float(lamp_cfg["intensity"]))
        lamp.CreateColorAttr(Gf.Vec3f(*lamp_cfg["color"]))
        lamp.CreateRadiusAttr(float(lamp_cfg.get("radius", 0.05)))
        xf = UsdGeom.Xformable(lamp.GetPrim())
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*lamp_cfg["pos"]))


def _add_cable(stage: Usd.Stage, root: str, cfg: dict):
    """Straight tubes in body frames, visual only (no collision, no mass)."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    name = cfg["name"]
    mat_path = f"{root}/Looks/look_cable_{name}"
    if not stage.GetPrimAtPath(mat_path):
        material = UsdShade.Material.Define(stage, mat_path)
        shader = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*cfg["color"]))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(cfg.get("roughness", 0.5)))
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    material = UsdShade.Material(stage.GetPrimAtPath(mat_path))
    radius = float(cfg.get("radius", 0.002))
    for k, (body, p0, p1) in enumerate(cfg["segments"]):
        a, b = Gf.Vec3d(*p0), Gf.Vec3d(*p1)
        length = (b - a).GetLength()
        if length < 1e-6:
            continue
        tube = UsdGeom.Cylinder.Define(stage, f"{root}/{body}/look_cable_{name}_{k:02d}")
        tube.CreateRadiusAttr(radius)
        tube.CreateHeightAttr(length)
        tube.CreateAxisAttr("Z")
        # rotate +Z onto (b - a)
        d = (b - a) / length
        axis = Gf.Cross(Gf.Vec3d(0, 0, 1), d)
        angle = math.degrees(math.atan2(axis.GetLength(), d[2]))
        rot = Gf.Rotation(axis if axis.GetLength() > 1e-9 else Gf.Vec3d(1, 0, 0), angle).GetQuat()
        xf = UsdGeom.Xformable(tube.GetPrim())
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set((a + b) * 0.5)
        xf.AddOrientOp().Set(Gf.Quatf(rot.GetReal(), Gf.Vec3f(rot.GetImaginary())))
        UsdShade.MaterialBindingAPI.Apply(tube.GetPrim()).Bind(material)


def _preview_material(stage: Usd.Stage, path: str, color, roughness: float = 0.5):
    from pxr import Gf, Sdf, UsdShade

    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _apply_room(stage: Usd.Stage, env_path: str, look: dict):
    from pxr import Gf, Usd, UsdGeom, UsdShade

    for name, color in look.get("colors", {}).items():
        for prim in Usd.PrimRange(stage.GetPrimAtPath(f"{env_path}/{name}")):
            if prim.IsA(UsdShade.Shader):
                attr = prim.GetAttribute("inputs:diffuseColor") or prim.GetAttribute("inputs:diffuse_color_constant")
                if attr:
                    attr.Set(Gf.Vec3f(*color))
    for panel in look.get("panels", []):
        path = f"{env_path}/look_panel_{panel['name']}"
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.0)
        xf = UsdGeom.Xformable(cube.GetPrim())
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*panel["pos"]))
        xf.AddScaleOp().Set(Gf.Vec3f(*panel["size"]))
        material = _preview_material(stage, f"{path}_material", panel["color"], panel.get("roughness", 0.8))
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
    if "die_pips" in look:
        _add_pips(stage, f"{env_path}/Die", look["die_pips"])


# pip positions on a face, in units of a third of the half size, for 1..6
_PIPS = {
    1: [(0, 0)],
    2: [(-1, -1), (1, 1)],
    3: [(-1, -1), (0, 0), (1, 1)],
    4: [(-1, -1), (-1, 1), (1, -1), (1, 1)],
    5: [(-1, -1), (-1, 1), (0, 0), (1, -1), (1, 1)],
    6: [(-1, -1), (-1, 0), (-1, 1), (1, -1), (1, 0), (1, 1)],
}
# face normal axis and sign for 1..6 (opposite faces add up to 7)
_FACES = {1: (2, 1), 6: (2, -1), 2: (0, 1), 5: (0, -1), 3: (1, 1), 4: (1, -1)}


def _add_pips(stage: Usd.Stage, die_path: str, cfg: dict):
    from pxr import Gf, UsdGeom, UsdShade

    size = float(cfg.get("size", 0.016))
    half = 0.5 * size
    step = half * 0.5
    radius = float(cfg.get("radius", 0.0014))
    material = _preview_material(stage, f"{die_path}/look_pip_material", cfg.get("color", (0.02, 0.02, 0.02)))
    for value, (axis, sign) in _FACES.items():
        for k, (u, v) in enumerate(_PIPS[value]):
            pos = [0.0, 0.0, 0.0]
            others = [a for a in range(3) if a != axis]
            pos[axis] = sign * (half + 0.0001)
            pos[others[0]] = u * step
            pos[others[1]] = v * step
            pip = UsdGeom.Cylinder.Define(stage, f"{die_path}/look_pip_{value}_{k}")
            pip.CreateRadiusAttr(radius)
            pip.CreateHeightAttr(0.0004)
            pip.CreateAxisAttr("XYZ"[axis])
            xf = UsdGeom.Xformable(pip.GetPrim())
            xf.ClearXformOpOrder()
            xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
            UsdShade.MaterialBindingAPI.Apply(pip.GetPrim()).Bind(material)
