# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Spawner for an open-top box built from five cuboids (a floor and four walls)."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
from isaaclab.sim.utils import clone
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from pxr import Usd


@clone
def spawn_open_box(
    prim_path: str,
    cfg: OpenBoxCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn an open-top box whose origin is the center of its bottom face.

    Args:
        prim_path: The prim path to spawn the box at.
        cfg: The configuration instance.
        translation: The translation w.r.t. the parent prim. Defaults to None (origin).
        orientation: The orientation in (x, y, z, w) w.r.t. the parent prim. Defaults to None (identity).
        **kwargs: Additional keyword arguments, like ``clone_in_fabric``.

    Returns:
        The created root prim.
    """
    prim = sim_utils.create_prim(prim_path, "Xform", translation=translation, orientation=orientation)
    sx, sy, sz = cfg.size
    t = cfg.wall_thickness
    # (name, size, center) of each part, in the box frame
    parts = [
        ("floor", (sx, sy, t), (0.0, 0.0, 0.5 * t)),
        ("wall_neg_x", (t, sy, sz), (-0.5 * (sx - t), 0.0, 0.5 * sz)),
        ("wall_pos_x", (t, sy, sz), (0.5 * (sx - t), 0.0, 0.5 * sz)),
        ("wall_neg_y", (sx - 2 * t, t, sz), (0.0, -0.5 * (sy - t), 0.5 * sz)),
        ("wall_pos_y", (sx - 2 * t, t, sz), (0.0, 0.5 * (sy - t), 0.5 * sz)),
    ]
    for name, size, center in parts:
        sim_utils.spawn_cuboid(
            f"{prim_path}/{name}",
            sim_utils.CuboidCfg(
                size=size,
                collision_props=cfg.collision_props,
                visual_material=cfg.visual_material,
                physics_material=cfg.physics_material,
            ),
            translation=center,
        )
    return prim


@configclass
class OpenBoxCfg(sim_utils.SpawnerCfg):
    """Configuration of a static open-top box (no rigid body; collisions only)."""

    func: Callable | str = spawn_open_box

    size: tuple[float, float, float] = (0.1, 0.1, 0.05)
    """Outer size (x, y, z) [m]."""

    wall_thickness: float = 0.002
    """Thickness of the floor and the walls [m]."""

    collision_props: sim_utils.UsdPhysicsCollisionCfg | None = None
    """Collision properties applied to every part."""

    visual_material: sim_utils.VisualMaterialCfg | None = None
    """Visual material applied to every part."""

    physics_material: sim_utils.RigidBodyMaterialCfg | None = None
    """Physics material applied to every part."""
