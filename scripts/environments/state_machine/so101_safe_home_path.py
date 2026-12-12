# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Joint-space path that brings the real SO-101 follower from any pose back to its folded rest pose without sweeping
the jaws through what is below them.

Pure Python (no Isaac Lab or LeRobot imports): ``so101_dice_box_eval.py`` drives the real arm along it and
``so101_safe_home_check.py`` checks it in simulation by forward kinematics. Values are LeRobot's (degrees for the
arm, 0 to 100 for the gripper) in the order shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper.

The path has three segments, each a smooth (cosine) blend in joint space:

1. **raise**: tilt the upper arm back (shoulder_lift down), keeping the other joints, so the tool point rises
   before it moves sideways (over the box, -10 deg of shoulder_lift lifts it about 37 mm; folding the elbow would
   lower it);
2. **turn**: bring pan and wrist roll to their rest values, and close the gripper;
3. **fold**: bring shoulder lift, elbow and wrist flex to the rest pose.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

REST = (-2.33, -102.2, 96.66, -99.96, 1.89, 1.56)
"""Folded rest pose of the follower (LeRobot values).

Lift, elbow, wrist flex, wrist roll and gripper were read on 2026-12-11 20:28. Pan is straight ahead: the model's 0,
from the calibration offset (+9.27) and the measured correction (-6.94) of the dice-box task (the arm read -0.66,
1.7 deg off to the right).
"""


@dataclass
class SafeHomeCfg:
    raise_lift_deg: float = -25.0
    """Change of shoulder_lift in the raise segment (negative tilts the upper arm back and lifts the tool point)."""
    raise_elbow_deg: float = 0.0
    """Change of elbow_flex in the raise segment (positive folds the forearm, which lowers the tool point)."""
    raise_wrist_deg: float = 0.0
    """Change of wrist_flex in the raise segment."""
    min_lift: float = -95.0
    """The raise segment does not take shoulder_lift below this."""
    max_elbow: float = 95.0
    """The raise segment does not take elbow_flex above this."""
    raise_s: float = 3.0
    turn_s: float = 3.0
    fold_s: float = 8.0
    fps: float = 30.0


def _blend(a: list[float], b: list[float], n: int) -> list[list[float]]:
    out = []
    for k in range(1, n + 1):
        s = 0.5 - 0.5 * math.cos(math.pi * k / n)
        out.append([x + s * (y - x) for x, y in zip(a, b)])
    return out


def waypoints(start: list[float], cfg: SafeHomeCfg, rest: tuple[float, ...] = REST) -> list[list[float]]:
    """Corner poses of the path: start, after raise, after turn, rest."""
    p0 = [float(v) for v in start]
    p1 = list(p0)
    p1[1] = max(p0[1] + cfg.raise_lift_deg, min(p0[1], cfg.min_lift))
    p1[2] = min(p0[2] + cfg.raise_elbow_deg, max(p0[2], cfg.max_elbow))
    p1[3] = p0[3] + cfg.raise_wrist_deg
    p2 = list(p1)
    p2[0], p2[4], p2[5] = rest[0], rest[4], rest[5]
    return [p0, p1, p2, list(rest)]


def path(start: list[float], cfg: SafeHomeCfg | None = None, rest: tuple[float, ...] = REST) -> list[list[float]]:
    """Commands at ``cfg.fps`` from ``start`` to ``rest`` (the start itself is not included)."""
    cfg = cfg or SafeHomeCfg()
    p0, p1, p2, p3 = waypoints(start, cfg, rest)
    frames = _blend(p0, p1, max(int(cfg.raise_s * cfg.fps), 1))
    frames += _blend(p1, p2, max(int(cfg.turn_s * cfg.fps), 1))
    frames += _blend(p2, p3, max(int(cfg.fold_s * cfg.fps), 1))
    return frames


def lerobot_default_return(start: list[float], rest: tuple[float, ...] = REST, duration_s: float = 1.0, fps: int = 50):
    """LeRobot's ``return_to_initial_position``: a straight joint-space line in ``duration_s`` (for comparison)."""
    n = max(int(duration_s * fps), 1)
    return [[a * (1 - k / n) + b * (k / n) for a, b in zip(start, rest)] for k in range(1, n + 1)]
