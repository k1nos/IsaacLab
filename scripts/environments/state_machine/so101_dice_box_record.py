# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Record scripted SO-101 dice-box demonstrations for LeRobot.

Each round places the die at a random position and yaw in every environment and runs the scripted pick-and-place,
slowed down so that the real follower can keep up. Every 1/30 s it records, per environment, the measured joint
positions (``observation.state``), the joint targets (``action``), both converted to the real follower's LeRobot
values, and the front and wrist camera images. Only the episodes in which the die ends up in the box are kept, as

* ``episode_NNNN.npz``: ``state`` and ``action`` (frames x 6, float32), ``die_xy_yaw`` and the phase of each frame;
* ``episode_NNNN_front.mp4`` and ``episode_NNNN_wrist.mp4``: 640x480, 30 fps, nearly lossless H.264.

The conversion is the one checked on the real follower: calibration offsets plus the measured joint corrections, a
pan trim, and the closed gripper sent as ``--closed``. The gripper is shifted by ``--gripper_offset`` so that its
readings match the real ones (closed, and holding the die). The gripper orientation is the one of the first real grasp.
``so101_dice_box_to_lerobot.py`` (run in the LeRobot environment) turns the folder into a LeRobot dataset.

.. code-block:: bash

    uv run python scripts/environments/state_machine/so101_dice_box_record.py --num_envs 4 --episodes 50 \\
        --out logs/dice_box/demos/sim50

"""

import argparse
import json
import os
import subprocess
import sys
import time

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Record scripted SO-101 dice-box demonstrations.")
parser.add_argument("--num_envs", type=int, default=4, help="Environments recorded at once.")
parser.add_argument("--episodes", type=int, default=50, help="Successful episodes to keep.")
parser.add_argument("--max_rounds", type=int, default=0, help="Stop after this many rounds (0: no limit).")
parser.add_argument("--slow", type=float, default=3.0, help="Slow-down of the scripted timing.")
parser.add_argument("--timing_jitter", type=float, default=0.2, help="Random scale of each phase, +- this fraction.")
parser.add_argument("--x_range", type=str, default="0.14,0.26", help="Die x range [m].")
parser.add_argument("--y_range", type=str, default="-0.08,0.08", help="Die y range [m] (+ toward the front camera).")
parser.add_argument("--yaw_deg", type=float, default=45.0, help="Die yaw range, +- this [deg].")
parser.add_argument("--grasp_offset", type=float, default=0.002, help="Tool point height above the die center [m].")
parser.add_argument("--release_mm", type=float, default=72.0, help="Tool point height above the mat at release [mm].")
parser.add_argument("--pan_trim_deg", type=float, default=-1.6, help="Added to the LeRobot shoulder_pan [deg].")
parser.add_argument("--closed", type=float, default=1.0, help="LeRobot gripper value for the model's closed limit.")
parser.add_argument(
    "--gripper_offset",
    type=float,
    default=-10.3,
    help="Added to the LeRobot gripper value: the real gripper holding the die reads 7.0, the model's 17.3, and the "
    "real jaws close to about 1 where the model stops at 10.3.",
)
parser.add_argument(
    "--gripper_open_deg",
    type=float,
    default=58.3,
    help="Model gripper opening [deg]; 58.3 deg with the offset sends the opening checked on the real arm (52.7).",
)
parser.add_argument(
    "--gripper_open_lerobot",
    type=float,
    default=None,
    help="Gripper opening as the real follower's LeRobot value (0-100); overrides --gripper_open_deg. The leader "
    "arm opened 30 comfortably upright on 2026-12-13.",
)
parser.add_argument(
    "--side_region",
    type=str,
    default="",
    help="'x_max,y_abs_max' [m]: dice nearer the base than x_max and within +-y_abs_max of the center line are "
    "grasped side on (jaws turned -90 deg more, toward negative wrist_roll), e.g. 0.165,0.04 for marker p1.",
)
parser.add_argument(
    "--side_open_lerobot", type=float, default=20.0, help="Gripper opening (LeRobot 0-100) for side-on grasps."
)
parser.add_argument("--wrist_grasp", type=str, default="-4.09,1.76,35.62,70.47,2.05", help="Real grasp pose.")
parser.add_argument("--wrist_box", type=str, default="37.76,13.93,-2.42,78.51,2.95", help="Real pose above the box.")
parser.add_argument(
    "--calibration",
    type=str,
    default="/mnt/ai/cache/huggingface/lerobot/calibration/robots/so_follower/so101_follower.json",
    help="LeRobot follower calibration file.",
)
parser.add_argument(
    "--randomize_look",
    action="store_true",
    help="Each round, vary the robot's plastic and motor colors (per environment) and the light (all environments).",
)
parser.add_argument(
    "--look",
    type=str,
    default="",
    help="JSON look for the robot and the light (see isaaclab_tasks.contrib.dice_box.robot_look), set once.",
)
parser.add_argument("--crf", type=int, default=12, help="H.264 quality of the intermediate videos (lower is better).")
parser.add_argument("--out", type=str, required=True, help="Output folder.")
parser.add_argument("--seed", type=int, default=0, help="Random seed.")
add_launcher_args(parser)
parser.set_defaults(visualizer=[])
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_overrides = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_overrides
args_cli.enable_cameras = True

import math
import random
from dataclasses import fields

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config

TASK = "IsaacContrib-DiceBox-SO101"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
MAX_RES = 4095
GRIPPER_RATE = 3.0  # largest gripper target change per 1/30 s, LeRobot 0-100 units (as in the real export)
GRIPPER_CLOSED_STATE_DEG = -9.5  # measured gripper below this counts as closed (the model stops at -10 deg)
TIP_BELOW_TCP = 0.006  # jaw tips are about 6 mm below the tool point
HOVER_CLEARANCE = 0.05  # jaw tips above the die top before descending [m] (as in the real export)
CAMERAS = {"front": "front_cam", "wrist": "wrist_cam"}

env_cfg, _ = resolve_task_config(TASK, "")
env_cfg.scene.num_envs = args_cli.num_envs
env_cfg.seed = args_cli.seed
env_cfg.episode_length_s = 600.0
args_cli.device = env_cfg.sim.device
os.makedirs(args_cli.out, exist_ok=True)
calib = json.load(open(args_cli.calibration))
CORRECTION: dict[str, float] = {}


def model_deg_to_lerobot(name: str, deg: float, closed_below: float = -10.0 + 1e-6) -> float:
    """Model angle [deg] to the real follower's LeRobot value, with the measured corrections and the pan trim."""
    c = calib[name]
    if name == "gripper":
        if deg <= closed_below:
            return args_cli.closed
        raw = deg * MAX_RES / 360.0 + 2047
        value = (raw - c["range_min"]) / (c["range_max"] - c["range_min"]) * 100.0 + args_cli.gripper_offset
        return max(value, args_cli.closed)
    mid = (c["range_min"] + c["range_max"]) / 2
    value = deg - CORRECTION.get(name, 0.0) + (2047 - mid) * 360.0 / MAX_RES
    return value + (args_cli.pan_trim_deg if name == "shoulder_pan" else 0.0)


def lerobot_gripper_to_model_rad(value: float) -> float:
    """Inverse of the gripper branch of :func:`model_deg_to_lerobot` (above the closed limit)."""
    c = calib["gripper"]
    raw = (value - args_cli.gripper_offset) / 100.0 * (c["range_max"] - c["range_min"]) + c["range_min"]
    return math.radians((raw - 2047) * 360.0 / MAX_RES)


def to_lerobot(q: np.ndarray, closed_below: float) -> np.ndarray:
    """Rows of model angles [rad] (envs x 6, JOINTS order) to LeRobot values."""
    deg = np.degrees(q)
    return np.array(
        [[model_deg_to_lerobot(n, d, closed_below) for n, d in zip(JOINTS, row)] for row in deg], dtype=np.float32
    )


def open_video(path: str) -> subprocess.Popen:
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x480", "-r", "30"]
    cmd += ["-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", str(args_cli.crf), "-pix_fmt", "yuv420p", path]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


with launch_simulation(env_cfg, args_cli):
    from isaaclab_tasks.contrib.dice_box.dice_box_env_cfg import (
        LEROBOT_TO_MODEL_OFFSET_DEG,
        MAT_SIZE,
        REAL_JOINT_CORRECTION_DEG,
    )
    from isaaclab_tasks.contrib.dice_box.pick_place_sm import (
        DiceBoxPickPlace,
        PickPlaceCfg,
        PickPlaceTiming,
        die_in_box,
    )

    CORRECTION.update(REAL_JOINT_CORRECTION_DEG)
    for name, offset in LEROBOT_TO_MODEL_OFFSET_DEG.items():  # the calibration must match the task's offsets
        mid = (calib[name]["range_min"] + calib[name]["range_max"]) / 2
        assert abs((mid - 2047) * 360.0 / MAX_RES - offset) < 0.01, (name, offset)

    env = gym.make(TASK, cfg=env_cfg).unwrapped
    robot, die = env.scene["robot"], env.scene["die"]
    joint_ids = [robot.joint_names.index(n) for n in JOINTS]
    n = env.num_envs
    rng = random.Random(args_cli.seed)
    gen = torch.Generator(device=env.device).manual_seed(args_cli.seed)

    def gripper_quat(lerobot: str) -> tuple[float, ...]:
        """Gripper body orientation (x, y, z, w) of a real pose given as LeRobot values (without the pan trim)."""
        q = robot.data.default_joint_pos.torch.clone()
        c = [float(v) for v in lerobot.split(",")]
        for name, value in zip(JOINTS[:5], c):
            mid = (calib[name]["range_min"] + calib[name]["range_max"]) / 2
            raw = int(value * MAX_RES / 360.0 + mid)
            q[:, robot.joint_names.index(name)] = math.radians((raw - 2047) * 360.0 / MAX_RES + CORRECTION[name])
        robot.write_joint_position_to_sim_index(position=q)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
        env.sim.forward()
        env.scene.update(0.0)
        return tuple(robot.data.body_link_pose_w.torch[0, robot.body_names.index("gripper"), 3:7].tolist())

    env.reset()
    base_cfg = PickPlaceCfg(
        grasp_offset=args_cli.grasp_offset,
        hover_height=0.5 * 0.016 + HOVER_CLEARANCE + TIP_BELOW_TCP,
        gripper_open=(
            lerobot_gripper_to_model_rad(args_cli.gripper_open_lerobot)
            if args_cli.gripper_open_lerobot is not None
            else math.radians(args_cli.gripper_open_deg)
        ),
    )
    if args_cli.side_region:
        base_cfg.side_grasp_region = tuple(float(v) for v in args_cli.side_region.split(","))
        base_cfg.gripper_open_side = lerobot_gripper_to_model_rad(args_cli.side_open_lerobot)
    print(
        f"[REC] gripper open {math.degrees(base_cfg.gripper_open):.1f} deg (model)"
        + (f", side on {math.degrees(base_cfg.gripper_open_side):.1f} deg in {base_cfg.side_grasp_region}" if args_cli.side_region else ""),
        flush=True,
    )
    base_cfg.release_height = args_cli.release_mm / 1000 + MAT_SIZE[2]
    base_cfg.grasp_quat = gripper_quat(args_cli.wrist_grasp)
    base_cfg.release_quat = gripper_quat(args_cli.wrist_box)
    if args_cli.look:
        from isaaclab_tasks.contrib.dice_box.robot_look import apply_look

        apply_look(env.sim.stage, [f"/World/envs/env_{i}" for i in range(n)], json.load(open(args_cli.look)))
        print(f"[REC] look from {args_cli.look}", flush=True)
    env.reset()
    sm = DiceBoxPickPlace(env, base_cfg)
    q_ready = sm.solve_ready()

    def randomize_look() -> list[dict]:
        """New robot colors per environment and a new light for this round; returns what was set, per environment."""
        from pxr import Gf

        stage = env.sim.stage
        light = stage.GetPrimAtPath("/World/light")
        intensity = rng.uniform(400.0, 2500.0)
        warm = rng.uniform(0.0, 1.0)  # 0: white, 1: warm (like a room lamp)
        light_color = (1.0, 1.0 - 0.10 * warm, 1.0 - 0.22 * warm)
        light.GetAttribute("inputs:intensity").Set(intensity)
        light.GetAttribute("inputs:color").Set(Gf.Vec3f(*light_color))
        looks = []
        for i in range(n):
            gain = rng.uniform(0.45, 1.0)
            tint = rng.uniform(-1.0, 1.0)  # -1: cool, +1: warm
            plastic = tuple(min(1.0, gain * (0.92 + 0.05 * tint * k)) for k in (1.0, 0.2, -1.0))
            motor = rng.uniform(0.02, 0.35)
            for name in ("material_a_d_printed", "material_a_3d_printed"):
                shader = stage.GetPrimAtPath(f"/World/envs/env_{i}/Robot/Looks/{name}/Shader")
                shader.GetAttribute("inputs:diffuse_color_constant").Set(Gf.Vec3f(*plastic))
            shader = stage.GetPrimAtPath(f"/World/envs/env_{i}/Robot/Looks/material_sts3215/Shader")
            shader.GetAttribute("inputs:diffuse_color_constant").Set(Gf.Vec3f(motor, motor, motor))
            looks.append({
                "plastic": [round(v, 3) for v in plastic],
                "motor": round(motor, 3),
                "light_intensity": round(intensity, 1),
                "light_color": [round(v, 3) for v in light_color],
            })
        return looks

    def place_die():
        """Random die position and yaw in every environment."""
        x0, x1 = (float(v) for v in args_cli.x_range.split(","))
        y0, y1 = (float(v) for v in args_cli.y_range.split(","))
        u = torch.rand(n, 3, device=env.device, generator=gen)
        xy = torch.stack([x0 + (x1 - x0) * u[:, 0], y0 + (y1 - y0) * u[:, 1]], -1)
        yaw = (2 * u[:, 2] - 1) * math.radians(args_cli.yaw_deg)
        pose = die.data.root_pose_w.torch.clone()
        pose[:, :2] = xy + env.scene.env_origins[:, :2]
        pose[:, 3:7] = torch.stack([torch.zeros_like(yaw), torch.zeros_like(yaw), (yaw / 2).sin(), (yaw / 2).cos()], -1)
        die.write_root_pose_to_sim_index(root_pose=pose)
        die.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=env.device))
        return torch.cat([xy, yaw[:, None]], -1).cpu().numpy()

    meta = {"args": {k: v for k, v in vars(args_cli).items() if isinstance(v, (int, float, str, bool, type(None)))}}
    meta["joint_correction_deg"] = dict(CORRECTION)
    if args_cli.look:
        meta["look"] = json.load(open(args_cli.look))
    meta["joints"] = JOINTS
    meta["fps"] = 30
    meta["episodes"] = []
    kept = 0
    rounds = 0
    t_start = time.time()
    while kept < args_cli.episodes and (args_cli.max_rounds == 0 or rounds < args_cli.max_rounds):
        # timing of this round: slowed down, each phase scaled at random
        timing = PickPlaceTiming()
        for f in fields(timing):
            scale = args_cli.slow * (1 + rng.uniform(-args_cli.timing_jitter, args_cli.timing_jitter))
            setattr(timing, f.name, getattr(timing, f.name) * scale)
        base_cfg.timing = timing
        sm = DiceBoxPickPlace(env, base_cfg)
        sm.q_ready = q_ready
        env.reset()
        sm.reset()
        die_pose = place_die()
        looks = randomize_look() if args_cli.randomize_look else [None] * n
        # two steps at rest so that the die settles and the cameras show this round, not the last one
        rest = robot.data.default_joint_pos.torch.clone()
        for _ in range(2):
            env.step(rest)
        tmp =[f"round{rounds:04d}_env{i:02d}" for i in range(n)]
        videos = {
            (i, cam): open_video(os.path.join(args_cli.out, f"{tmp[i]}_{cam}.mp4")) for i in range(n) for cam in CAMERAS
        }
        states, actions, phases = [], [], []
        terminated_any = torch.zeros(n, dtype=torch.bool, device=env.device)
        t_round = time.time()
        for _ in range(sm.total_steps):
            # observation first (as LeRobot records it), then the action computed from it
            states.append(robot.data.joint_pos.torch[:, joint_ids].cpu().numpy())
            for cam_key, cam in CAMERAS.items():
                img = env.scene[cam].data.output["rgb"].torch[..., :3].cpu().numpy()
                for i in range(n):
                    videos[(i, cam_key)].stdin.write(np.ascontiguousarray(img[i]).tobytes())
            action = sm.act()
            actions.append(action[:, joint_ids].cpu().numpy())
            phases.append(sm.phase_names[sm.phase])
            _, _, terminated, truncated, _ = env.step(action)
            terminated_any |= terminated | truncated
        for proc in videos.values():
            proc.stdin.close()
            proc.wait()
        success = (die_in_box(env) & ~terminated_any).cpu().numpy()
        states = np.stack(states, 1)  # envs x frames x 6
        actions = np.stack(actions, 1)
        for i in range(n):
            ok = bool(success[i]) and kept < args_cli.episodes
            if ok:
                name = f"episode_{kept:04d}"
                state_lr = to_lerobot(states[i], GRIPPER_CLOSED_STATE_DEG)
                action_lr = to_lerobot(actions[i], -10.0 + 1e-6)
                # the scripted gripper target jumps between phases; limit it as the real export does
                for k in range(1, len(action_lr)):
                    prev = action_lr[k - 1, 5]
                    action_lr[k, 5] = prev + np.clip(action_lr[k, 5] - prev, -GRIPPER_RATE, GRIPPER_RATE)
                np.savez(
                    os.path.join(args_cli.out, f"{name}.npz"),
                    state=state_lr,
                    action=action_lr,
                    die_xy_yaw=die_pose[i],
                    phase=np.array(phases),
                )
                for cam in CAMERAS:
                    os.replace(
                        os.path.join(args_cli.out, f"{tmp[i]}_{cam}.mp4"), os.path.join(args_cli.out, f"{name}_{cam}.mp4")
                    )
                meta["episodes"].append({
                    "name": name,
                    "frames": int(len(state_lr)),
                    "round": rounds,
                    "env": i,
                    "die_xy_yaw": [round(float(v), 4) for v in die_pose[i]],
                    "side_grasp": bool(sm.side_grasp[i]),
                } | ({"look": looks[i]} if looks[i] else {}))
                kept += 1
            else:
                for cam in CAMERAS:
                    os.remove(os.path.join(args_cli.out, f"{tmp[i]}_{cam}.mp4"))
        rounds += 1
        print(
            f"[RECORD] round {rounds}: {int(success.sum())}/{n} succeeded, kept {kept}/{args_cli.episodes},"
            f" {sm.total_steps} frames, {time.time() - t_round:.0f} s"
        )
        meta["rounds"] = rounds
        meta["attempts"] = rounds * n
        meta["seconds"] = round(time.time() - t_start)
        json.dump(meta, open(os.path.join(args_cli.out, "meta.json"), "w"), indent=1)
    print(f"[RECORD] done: {kept} episodes in {rounds} rounds, {time.time() - t_start:.0f} s -> {args_cli.out}")
    env.close()
