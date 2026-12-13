# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Render the dice-box scene at saved real follower poses, to compare the simulated robot's look with the real one.

Each pose is the follower's joint values in LeRobot units (as recorded) and where the die is: on the mat at
``[x, y]`` (env frame, shoulder_pan axis at the origin, yaw 0) or ``"held"`` (between the jaws). The joints and the die
are written, physics is stepped once (the renderer shows stepped state) and they are written again before rendering.

Each ``--look name=path.json`` (see :mod:`isaaclab_tasks.contrib.dice_box.robot_look`) is applied in turn on top of
the previous one, so list them from the scene's own look (``default=``, no file) to the newest. The images are
written as ``<out>/<look>/<label>_front.png`` and ``_wrist.png``.

.. code-block:: bash

    uv run python scripts/environments/state_machine/so101_dice_box_render_poses.py --poses poses.json \\
        --look default= --look v1=look_v1.json --out logs/dice_box/look
"""

import argparse
import json
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Render the dice-box scene at saved real poses.")
parser.add_argument("--poses", required=True, help="JSON list of {label, lerobot: [6 values], die: [x, y] | 'held'}.")
parser.add_argument("--look", action="append", required=True, help="'name=path.json' or 'name=' for no change.")
parser.add_argument("--out", required=True, help="Output folder.")
parser.add_argument(
    "--calibration",
    default="/mnt/ai/cache/huggingface/lerobot/calibration/robots/so_follower/so101_follower.json",
    help="LeRobot follower calibration file.",
)
parser.add_argument("--gripper_offset", type=float, default=-10.3, help="As in so101_dice_box_record.py.")
parser.add_argument("--pan_trim_deg", type=float, default=-1.6, help="As in so101_dice_box_record.py.")
parser.add_argument("--settle_renders", type=int, default=4, help="Renders before reading the cameras.")
parser.add_argument(
    "--robot_mask",
    action="store_true",
    help="Also render each pose with the robot hidden, as <label>_<cam>_norobot.png (the difference marks the robot).",
)
add_launcher_args(parser)
parser.set_defaults(visualizer=[])
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_overrides = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_overrides
args_cli.enable_cameras = True

import math

import gymnasium as gym
import numpy as np
import torch
from PIL import Image

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config

TASK = "IsaacContrib-DiceBox-SO101"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
MAX_RES = 4095
MODEL_GRIPPER_MIN_DEG = -10.0

env_cfg, _ = resolve_task_config(TASK, "")
env_cfg.scene.num_envs = 1
args_cli.device = env_cfg.sim.device
calib = json.load(open(args_cli.calibration))
poses = json.load(open(args_cli.poses))
looks = []
for item in args_cli.look:
    name, _, path = item.partition("=")
    looks.append((name, json.load(open(path)) if path else {}))

with launch_simulation(env_cfg, args_cli):
    from pxr import UsdGeom

    from isaaclab.utils.math import quat_apply

    from isaaclab_tasks.contrib.dice_box.dice_box_env_cfg import DIE_SIZE, MAT_SIZE, REAL_JOINT_CORRECTION_DEG
    from isaaclab_tasks.contrib.dice_box.robot_look import apply_look

    env = gym.make(TASK, cfg=env_cfg).unwrapped
    env.reset()
    robot = env.scene["robot"]
    die = env.scene["die"]
    stage = env.sim.stage
    gripper_body = robot.body_names.index("gripper")
    tcp_prim = stage.GetPrimAtPath("/World/envs/env_0/Robot/gripper/gripperframe")
    tcp_local = torch.tensor(
        list(UsdGeom.Xformable(tcp_prim).GetLocalTransformation().ExtractTranslation()), device=env.device
    )

    def lerobot_to_model_rad(name: str, value: float) -> float:
        c = calib[name]
        if name == "gripper":
            raw = (value - args_cli.gripper_offset) / 100.0 * (c["range_max"] - c["range_min"]) + c["range_min"]
            return math.radians(max((raw - 2047) * 360.0 / MAX_RES, MODEL_GRIPPER_MIN_DEG))
        if name == "shoulder_pan":
            value -= args_cli.pan_trim_deg
        mid = (c["range_min"] + c["range_max"]) / 2
        raw = value * MAX_RES / 360.0 + mid
        return math.radians((raw - 2047) * 360.0 / MAX_RES + REAL_JOINT_CORRECTION_DEG.get(name, 0.0))

    robot_prim = UsdGeom.Imageable(stage.GetPrimAtPath("/World/envs/env_0/Robot"))

    def render_pose(pose: dict) -> dict[str, np.ndarray]:
        q = robot.data.default_joint_pos.torch.clone()
        for name, value in zip(JOINTS, pose["lerobot"]):
            q[:, robot.joint_names.index(name)] = lerobot_to_model_rad(name, value)
        # the renderer shows the state after a physics step: write the pose, step once, write it again
        for _ in range(2):
            robot.write_joint_position_to_sim_index(position=q)
            robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
            robot.set_joint_position_target_index(target=q)
            env.scene.write_data_to_sim()
            env.sim.step(render=False)
            env.scene.update(env.physics_dt)
        robot.write_joint_position_to_sim_index(position=q)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
        env.sim.forward()
        env.scene.update(0.0)
        die_pose = die.data.root_pose_w.torch.clone()
        if pose["die"] == "held":
            body = robot.data.body_link_pose_w.torch[:, gripper_body]
            die_pose[:, :3] = body[:, :3] + quat_apply(body[:, 3:7], tcp_local[None])
            die_pose[:, 3:7] = body[:, 3:7]
        else:
            x, y = pose["die"]
            die_pose[:, :3] = torch.tensor([x, y, MAT_SIZE[2] + 0.5 * DIE_SIZE], device=env.device)
            die_pose[:, :3] += env.scene.env_origins
            die_pose[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=env.device)
        die.write_root_pose_to_sim_index(root_pose=die_pose)
        die.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=env.device))
        die.write_data_to_sim()
        env.sim.step(render=False)
        robot.write_joint_position_to_sim_index(position=q)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
        die.write_root_pose_to_sim_index(root_pose=die_pose)
        die.write_root_velocity_to_sim_index(root_velocity=torch.zeros(1, 6, device=env.device))
        env.sim.forward()
        env.scene.update(0.0)
        for _ in range(args_cli.settle_renders):
            env.sim.render()
        out = {}
        for key, cam in (("front", "front_cam"), ("wrist", "wrist_cam")):
            sensor = env.scene[cam]
            sensor.update(0.0, force_recompute=True)
            out[key] = sensor.data.output["rgb"].torch[0, ..., :3].cpu().numpy().astype(np.uint8)
        return out

    for look_name, look in looks:
        apply_look(stage, ["/World/envs/env_0"], look)
        folder = os.path.join(args_cli.out, look_name)
        os.makedirs(folder, exist_ok=True)
        for pose in poses:
            images = render_pose(pose)
            for key, img in images.items():
                Image.fromarray(img).save(os.path.join(folder, f"{pose['label']}_{key}.png"))
            if args_cli.robot_mask:
                robot_prim.MakeInvisible()
                hidden = render_pose(pose)
                robot_prim.MakeVisible()
                for key, img in hidden.items():
                    Image.fromarray(img).save(os.path.join(folder, f"{pose['label']}_{key}_norobot.png"))
        print(f"[RENDER] look {look_name}: {len(poses)} poses -> {folder}", flush=True)
    env.close()
