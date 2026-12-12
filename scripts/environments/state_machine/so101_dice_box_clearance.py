# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Clearance between the SO-101 gripper (with the wrist camera mount) and the rest of the arm at given poses.

The task's arm has self collisions off, so a pose that would hit the robot's own base on the real arm passes in
simulation. This script puts the arm in each pose (LeRobot values, as recorded), then measures, from the visual
meshes, the smallest distance between the gripper group (gripper body with the camera mount, and the jaw) and every
other body, and how far the gripper group is above the mat.

Example::

    uv run python scripts/environments/state_machine/so101_dice_box_clearance.py \
        --pose "p1 sim=-2.2,-10.1,51.5,66.3,13.2,38.9" --pose "p1 real=-5.9,-20.6,57.3,67.0,-81.9,7.7"
"""

import argparse
import json
import sys

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="SO-101 gripper clearance at given poses.")
parser.add_argument(
    "--pose", action="append", required=True, help="'label=pan,lift,elbow,wflex,roll,gripper' (LeRobot values)."
)
parser.add_argument(
    "--calibration",
    default="/mnt/ai/cache/huggingface/lerobot/calibration/robots/so_follower/so101_follower.json",
    help="LeRobot follower calibration file.",
)
parser.add_argument("--gripper_offset", type=float, default=-10.3, help="As in so101_dice_box_record.py.")
parser.add_argument("--points", type=int, default=6000, help="Mesh points kept per body.")
parser.add_argument("--out", default="", help="Write the results as JSON here.")
add_launcher_args(parser)
parser.set_defaults(visualizer=[])
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_overrides = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_overrides

import math

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config

TASK = "IsaacContrib-DiceBox-SO101"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
MAX_RES = 4095
GRIPPER_GROUP = ("gripper", "moving_jaw_so101_v1")

env_cfg, _ = resolve_task_config(TASK, "")
env_cfg.scene.num_envs = 1
args_cli.device = env_cfg.sim.device
calib = json.load(open(args_cli.calibration))

with launch_simulation(env_cfg, args_cli):
    from pxr import Usd, UsdGeom, UsdPhysics

    from isaaclab_tasks.contrib.dice_box.dice_box_env_cfg import MAT_SIZE, REAL_JOINT_CORRECTION_DEG

    env = gym.make(TASK, cfg=env_cfg).unwrapped
    robot = env.scene["robot"]
    stage = env.sim.stage

    def lerobot_to_model_rad(name: str, value: float) -> float:
        c = calib[name]
        if name == "gripper":
            raw = (value - args_cli.gripper_offset) / 100.0 * (c["range_max"] - c["range_min"]) + c["range_min"]
            return math.radians((raw - 2047) * 360.0 / MAX_RES)
        mid = (c["range_min"] + c["range_max"]) / 2
        raw = value * MAX_RES / 360.0 + mid
        return math.radians((raw - 2047) * 360.0 / MAX_RES + REAL_JOINT_CORRECTION_DEG.get(name, 0.0))

    # mesh points of each body in its own frame (static: the visuals are rigid children of the body prim)
    rng = np.random.default_rng(0)
    root = "/World/envs/env_0/Robot"
    local = {}
    cache = UsdGeom.XformCache()
    for body in robot.body_names:
        body_prim = next(
            (
                p
                for p in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies())
                if p.GetName() == body and p.HasAPI(UsdPhysics.RigidBodyAPI)
            ),
            None,
        )
        if body_prim is None:
            print(f"[CLEAR] no rigid body prim named {body} under {root}", flush=True)
            continue
        pts = []
        for p in Usd.PrimRange(body_prim, Usd.TraverseInstanceProxies()):
            if not p.IsA(UsdGeom.Mesh) or "collisions" in str(p.GetPath()):
                continue
            v = UsdGeom.Mesh(p).GetPointsAttr().Get()
            if not v:
                continue
            m, _ = cache.ComputeRelativeTransform(p, body_prim)
            v = np.asarray(v, dtype=np.float64)
            mat = np.array(m, dtype=np.float64)  # row-vector convention: p' = [p 1] @ M
            pts.append(v @ mat[:3, :3] + mat[3, :3])
        if pts:
            pts = np.concatenate(pts)
            if len(pts) > args_cli.points:
                pts = pts[rng.choice(len(pts), args_cli.points, replace=False)]
            local[body] = torch.tensor(pts, dtype=torch.float32, device=env.device)
    print(f"[CLEAR] bodies with meshes: {sorted(local)} ({sum(len(v) for v in local.values())} points)", flush=True)

    def quat_rotate_xyzw(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        xyz, w = q[:3], q[3]
        t = 2.0 * torch.cross(xyz.expand_as(v), v, dim=-1)
        return v + w * t + torch.cross(xyz.expand_as(v), t, dim=-1)

    results = []
    for item in args_cli.pose:
        label, _, values = item.rpartition("=")
        vals = [float(v) for v in values.split(",")]
        q = robot.data.default_joint_pos.torch.clone()
        for name, value in zip(JOINTS, vals):
            q[:, robot.joint_names.index(name)] = lerobot_to_model_rad(name, value)
        robot.write_joint_position_to_sim_index(position=q)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
        env.sim.forward()
        env.scene.update(0.0)
        pose = robot.data.body_link_pose_w.torch[0]
        world = {}
        for body, pts in local.items():
            i = robot.body_names.index(body)
            world[body] = quat_rotate_xyzw(pose[i, 3:7], pts) + pose[i, :3]
        grip = torch.cat([world[b] for b in GRIPPER_GROUP if b in world])
        row = {"label": label, "lerobot": vals, "min_dist_mm": {}}
        for body, pts in world.items():
            if body in GRIPPER_GROUP:
                continue
            d = torch.cdist(grip, pts).min().item() * 1000.0
            row["min_dist_mm"][body] = round(d, 1)
        row["above_mat_mm"] = round((grip[:, 2].min().item() - MAT_SIZE[2]) * 1000.0, 1)
        lowest = {b: round((world[b][:, 2].min().item() - MAT_SIZE[2]) * 1000.0, 1) for b in GRIPPER_GROUP if b in world}
        row["lowest_mm"] = lowest
        results.append(row)
        print(f"[CLEAR] {label}: above mat {row['above_mat_mm']} mm {lowest}, to other bodies (mm) {row['min_dist_mm']}", flush=True)

    if args_cli.out:
        json.dump(results, open(args_cli.out, "w"), indent=1)
    env.close()
