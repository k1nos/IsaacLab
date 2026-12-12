# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Check the SO-101 safe-home path (``so101_safe_home_path.py``) by forward kinematics in the dice-box scene.

Every start pose (LeRobot values, from a JSON file ``{name: [6 values]}``) gets one environment. The joints are
written directly along the path (no physics), and the tool point and every body origin are measured against the
mat and the box. LeRobot's own 1 s straight-line return is measured the same way for comparison.

.. code-block:: bash

    uv run --extra isaacsim python scripts/environments/state_machine/so101_safe_home_check.py \
        --starts logs/dice_box/safe_home/starts.json --out logs/dice_box/safe_home/check.json

"""

import argparse
import json
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Check the SO-101 safe-home path by forward kinematics.")
parser.add_argument("--starts", required=True, help="JSON file {name: [6 LeRobot values]}.")
parser.add_argument("--out", required=True, help="Output JSON file.")
parser.add_argument("--configs", default="", help="JSON list of SafeHomeCfg overrides to compare (default: one, the defaults).")
parser.add_argument(
    "--calibration",
    default="/mnt/ai/cache/huggingface/lerobot/calibration/robots/so_follower/so101_follower.json",
)
parser.add_argument("--probe", default="", help="Comma-separated start names: print the tool point change for +10 deg of each joint.")
parser.add_argument("--box_margin", type=float, default=0.03, help="Footprint margin around the box [m].")
add_launcher_args(parser)
parser.set_defaults(visualizer=[])
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_overrides = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_overrides

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from so101_safe_home_path import SafeHomeCfg, lerobot_default_return, path  # noqa: E402

TASK = "IsaacContrib-DiceBox-SO101"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
MAX_RES = 4095

starts = json.load(open(args_cli.starts))
names = list(starts)
configs = json.loads(args_cli.configs) if args_cli.configs else [{}]
calib = json.load(open(args_cli.calibration))
env_cfg, _ = resolve_task_config(TASK, "")
env_cfg.scene.num_envs = len(names)
args_cli.device = env_cfg.sim.device

with launch_simulation(env_cfg, args_cli):
    from isaaclab_tasks.contrib.dice_box.dice_box_env_cfg import (
        BOX_CENTER,
        BOX_SIZE,
        MAT_SIZE,
        REAL_JOINT_CORRECTION_DEG,
    )

    def lerobot_to_model_rad(name: str, value: float) -> float:
        c = calib[name]
        if name == "gripper":
            raw = value / 100.0 * (c["range_max"] - c["range_min"]) + c["range_min"]
            return torch.deg2rad(torch.tensor(max((raw - 2047) * 360.0 / MAX_RES, -10.0))).item()
        mid = (c["range_min"] + c["range_max"]) / 2
        deg = value + (mid - 2047) * 360.0 / MAX_RES + REAL_JOINT_CORRECTION_DEG.get(name, 0.0)
        return torch.deg2rad(torch.tensor(deg)).item()

    env = gym.make(TASK, cfg=env_cfg).unwrapped
    env.reset()
    robot = env.scene["robot"]
    joint_ids = [robot.joint_names.index(n) for n in JOINTS]
    g_id = robot.body_names.index("gripper")
    print("[CHECK] bodies:", robot.body_names)
    moving_ids = [i for i, b in enumerate(robot.body_names) if b not in ("base", "base_link", "shoulder", "shoulder_link")]
    from pxr import UsdGeom

    import omni.usd

    prim = omni.usd.get_context().get_stage().GetPrimAtPath("/World/envs/env_0/Robot/gripper/gripperframe")
    tcp_local = torch.tensor(list(UsdGeom.Xformable(prim).GetLocalTransformation().ExtractTranslation()), device=env.device)
    from isaaclab.utils.math import quat_apply

    origins = env.scene.env_origins
    box_top = MAT_SIZE[2] + BOX_SIZE[2]
    half = torch.tensor([BOX_SIZE[0] / 2 + args_cli.box_margin, BOX_SIZE[1] / 2 + args_cli.box_margin], device=env.device)
    box_c = torch.tensor(BOX_CENTER, device=env.device)

    def measure(frames_per_env: list[list[list[float]]]):
        """Per env: tool-point track (env frame) and lowest body origin height above the mat."""
        n_frames = len(frames_per_env[0])
        q = robot.data.default_joint_pos.torch.clone()
        tracks = torch.zeros(len(names), n_frames, 3, device=env.device)
        low_body = torch.full((len(names),), 1e9, device=env.device)
        for k in range(n_frames):
            for e, frames in enumerate(frames_per_env):
                for j, name in zip(joint_ids, JOINTS):
                    q[e, j] = lerobot_to_model_rad(name, frames[k][JOINTS.index(name)])
            robot.write_joint_position_to_sim_index(position=q)
            robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
            env.sim.forward()
            env.scene.update(0.0)
            pose = robot.data.body_link_pose_w.torch
            tracks[:, k] = pose[:, g_id, :3] + quat_apply(pose[:, g_id, 3:7], tcp_local.expand(len(names), 3)) - origins
            body_z = pose[:, moving_ids, 2] - origins[:, 2:3]
            low_body = torch.minimum(low_body, body_z.min(1).values - MAT_SIZE[2])
        return tracks, low_body

    def summarize(tracks, low_body):
        z = tracks[..., 2] - MAT_SIZE[2]
        inside = ((tracks[..., :2] - box_c).abs() <= half).all(-1)
        rows = {}
        for e, name in enumerate(names):
            ze, ins = z[e], inside[e]
            z0 = float(ze[0])
            in_box = ze[ins]
            dip = float((z0 - in_box).max()) if bool(ins[0]) and len(in_box) else 0.0
            rows[name] = {
                "start_tcp_z_mm": round(z0 * 1000, 1),
                "start_in_box_footprint": bool(ins[0]),
                "min_tcp_z_mm": round(float(ze.min()) * 1000, 1),
                "min_tcp_z_over_box_rim_mm": round(float(in_box.min() - (box_top - MAT_SIZE[2])) * 1000, 1)
                if len(in_box)
                else None,
                "max_drop_while_over_box_mm": round(max(dip, 0.0) * 1000, 1),
                "lowest_body_origin_mm": round(float(low_body[e]) * 1000, 1),
            }
        return rows

    if args_cli.probe:
        for pname in args_cli.probe.split(","):
            base = starts[pname]
            variants = [base] + [[v + (10.0 if i == j else 0.0) for i, v in enumerate(base)] for j in range(5)]
            frames = [[variants[min(e, 5)]] for e in range(len(names))]
            t, _ = measure(frames)
            p0 = t[0, 0]
            print(f"[PROBE] {pname}: tcp (env frame, mm)", [round(float(v) * 1000, 1) for v in p0])
            for j in range(5):
                d = (t[j + 1, 0] - p0) * 1000
                print(f"[PROBE]   +10 deg {JOINTS[j]:14s} -> d(x, y, z) mm", [round(float(v), 1) for v in d])

    result = {"box_top_mm": round((box_top - MAT_SIZE[2]) * 1000, 1), "configs": []}
    # LeRobot's own return (1 s straight line, 50 Hz)
    t, lb = measure([lerobot_default_return(starts[n]) for n in names])
    result["lerobot_default"] = summarize(t, lb)
    for over in configs:
        cfg = SafeHomeCfg(**over)
        t, lb = measure([path(starts[n], cfg) for n in names])
        result["configs"].append({"cfg": cfg.__dict__, "rows": summarize(t, lb)})

    def brief(rows):
        over = [r for r in rows.values() if r["start_in_box_footprint"]]
        return {
            "worst_min_tcp_z_mm": min(r["min_tcp_z_mm"] for r in rows.values()),
            "worst_lowest_body_mm": min(r["lowest_body_origin_mm"] for r in rows.values()),
            "starts_over_box": len(over),
            "worst_drop_over_box_mm": max((r["max_drop_while_over_box_mm"] for r in over), default=0.0),
            "worst_tcp_over_rim_mm": min(
                (r["min_tcp_z_over_box_rim_mm"] for r in rows.values() if r["min_tcp_z_over_box_rim_mm"] is not None),
                default=None,
            ),
        }

    print("[CHECK] box rim height above mat [mm]:", result["box_top_mm"])
    print("[CHECK] lerobot default:", brief(result["lerobot_default"]))
    for c in result["configs"]:
        print("[CHECK] safe home", c["cfg"], "->", brief(c["rows"]))
    for key in ("ep0_end", "ep1_end", "ep2_end", "taught_box"):
        print(f"[CHECK] {key}: default", result["lerobot_default"][key], "| safe", result["configs"][0]["rows"][key])
    json.dump(result, open(args_cli.out, "w"), indent=1)
    env.close()
