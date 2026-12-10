# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Export the scripted SO-101 dice-box pick-and-place as LeRobot follower targets, and check them in simulation.

The die is assumed at the mat center with its faces lined up with the robot (yaw 0). The scripted controller runs
once in simulation, its joint targets are converted to LeRobot values (degrees for the arm, 0 to 100 for the
gripper) with the follower calibration, and two trajectories are written:

* ``full``: the whole pick-and-place.
* ``dry``: up to the point above the die (jaw tips ``--dry_clearance`` above the die top), a hold, and the same
  path backwards to the folded pose.

Both are then converted back from the LeRobot values (rounded to motor steps) and replayed open loop in
simulation: the die at the center in env 0 and moved by up to ``--perturb_mm`` / ``--perturb_deg`` in the others.

.. code-block:: bash

    uv run python scripts/environments/state_machine/so101_dice_box_real_export.py --grasp_offset 0.004 \\
        --out logs/dice_box/real_demo

"""

import argparse
import json
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Export the SO-101 dice-box pick-and-place for the real follower.")
parser.add_argument("--grasp_offset", type=float, default=0.004, help="Tool point height above the die center [m].")
parser.add_argument("--dry_clearance", type=float, default=0.05, help="Jaw tips above the die top at the hover [m].")
parser.add_argument("--time_scales", type=str, default="1,2", help="Playback slow-down factors to check.")
parser.add_argument("--num_envs", type=int, default=16, help="Environments for the replay check.")
parser.add_argument("--perturb_mm", type=float, default=5.0, help="Die placement error in envs 1.. [mm].")
parser.add_argument("--perturb_deg", type=float, default=10.0, help="Die yaw error in envs 1.. [deg].")
parser.add_argument(
    "--calibration",
    type=str,
    default="/mnt/ai/cache/huggingface/lerobot/calibration/robots/so_follower/so101_follower.json",
    help="LeRobot follower calibration file.",
)
parser.add_argument(
    "--die_x", type=float, default=0.19, help="Die position the trajectory aims at, forward from the robot [m]."
)
parser.add_argument(
    "--die_y", type=float, default=0.0, help="Die position the trajectory aims at, lateral (+ toward the front camera) [m]."
)
parser.add_argument(
    "--no_joint_correction",
    action="store_true",
    help="Convert with the calibration offsets only, without the measured REAL_JOINT_CORRECTION_DEG.",
)
parser.add_argument(
    "--closed",
    type=float,
    default=2.0,
    help="LeRobot gripper value sent when the model gripper is at its -10 deg limit (the real jaws touch at about 2).",
)
parser.add_argument(
    "--dry_to_grasp",
    action="store_true",
    help="Let the dry run descend to the grasp pose with the jaws open and hold there, instead of above the die.",
)
parser.add_argument(
    "--wrist_grasp",
    type=str,
    default="-4.09,1.76,35.62,70.47,2.05",
    help="Real arm pose (LeRobot, 5 joints) whose gripper orientation is used from above the die to the lift; "
    "default: the grasp of the first real success (2026-12-10). 'none' keeps the tool pointing straight down.",
)
parser.add_argument(
    "--wrist_box",
    type=str,
    default="37.76,13.93,-2.42,78.51,2.95",
    help="Real arm pose (LeRobot, 5 joints) whose gripper orientation is used above the box (same success).",
)
parser.add_argument(
    "--release_mm",
    type=float,
    default=72.0,
    help="Tool point height above the mat when opening over the box [mm]; the first real success released at 69 mm, "
    "where the wrist could keep the taught orientation (the lift still goes to the task's release height).",
)
parser.add_argument(
    "--pan_trim_deg",
    type=float,
    default=0.0,
    help="Added to shoulder_pan from the ready pose to the release [deg]; eased in on the way out of rest and out on "
    "the way back. Negative turns the arm away from the box.",
)
parser.add_argument(
    "--roll_trim_deg",
    type=float,
    default=0.0,
    help="Added to wrist_roll at the grasp [deg]: eased in on the way above the die, held through the lift, eased "
    "out on the way to the box. Positive swings the jaws toward the front camera (checked on the real arm).",
)
parser.add_argument("--out", type=str, required=True, help="Output folder.")
parser.add_argument("--seed", type=int, default=0, help="Random seed.")
add_launcher_args(parser)
parser.set_defaults(visualizer=[])
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_overrides = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_overrides
args_cli.enable_cameras = True

import math

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config

TASK = "IsaacContrib-DiceBox-SO101"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
MAX_RES = 4095
GRIPPER_RATE = 3.0  # largest gripper change per 1/30 s, LeRobot 0-100 units
TIP_BELOW_TCP = 0.006  # jaw tips are about 6 mm below the tool point (measured from the jaw meshes)

env_cfg, _ = resolve_task_config(TASK, "")
env_cfg.scene.num_envs = args_cli.num_envs
env_cfg.seed = args_cli.seed
env_cfg.episode_length_s = 600.0  # slowed-down replays are longer than the task's 20 s episodes
args_cli.device = env_cfg.sim.device
os.makedirs(args_cli.out, exist_ok=True)
calib = json.load(open(args_cli.calibration))


# conversion -------------------------------------------------------------------------------------------------------


JOINT_CORRECTION_DEG: dict[str, float] = {}
"""Measured model-angle corrections (filled from the task config once Isaac Sim runs)."""


def model_deg_to_lerobot(name: str, deg: float) -> float:
    """Model angle [deg] (0 at raw 2047) to the LeRobot value the follower expects."""
    c = calib[name]
    if name == "gripper":
        if deg <= -10.0 + 1e-6:  # the model's closed limit: close the real jaws all the way
            return args_cli.closed
        raw = deg * MAX_RES / 360.0 + 2047
        return (raw - c["range_min"]) / (c["range_max"] - c["range_min"]) * 100.0
    mid = (c["range_min"] + c["range_max"]) / 2
    return deg - JOINT_CORRECTION_DEG.get(name, 0.0) + (2047 - mid) * 360.0 / MAX_RES


def lerobot_to_model_deg(name: str, value: float) -> float:
    """Inverse of :func:`model_deg_to_lerobot`, rounded to whole motor steps as the follower does."""
    c = calib[name]
    if name == "gripper":
        raw = int(value / 100.0 * (c["range_max"] - c["range_min"]) + c["range_min"])
        return max((raw - 2047) * 360.0 / MAX_RES, -10.0)
    mid = (c["range_min"] + c["range_max"]) / 2
    raw = int(value * MAX_RES / 360.0 + mid)
    return (raw - 2047) * 360.0 / MAX_RES + JOINT_CORRECTION_DEG.get(name, 0.0)


def sample(frames: list[list[float]], t: float) -> list[float]:
    """Linear interpolation of 30 Hz frames at frame time ``t`` (same as the real replay script)."""
    i = min(int(t), len(frames) - 1)
    j = min(i + 1, len(frames) - 1)
    a = t - i if j > i else 0.0
    return [(1 - a) * x + a * y for x, y in zip(frames[i], frames[j])]


with launch_simulation(env_cfg, args_cli):
    from PIL import Image

    from isaaclab_tasks.contrib.dice_box.dice_box_env_cfg import (
        LEROBOT_TO_MODEL_OFFSET_DEG,
        MAT_SIZE,
        REAL_JOINT_CORRECTION_DEG,
    )
    from isaaclab_tasks.contrib.dice_box.pick_place_sm import DiceBoxPickPlace, PickPlaceCfg, die_in_box

    # the calibration-based conversion must agree with the offsets the task documents
    for name, offset in LEROBOT_TO_MODEL_OFFSET_DEG.items():
        assert abs(-model_deg_to_lerobot(name, 0.0) - offset) < 0.01, (name, offset)
    if not args_cli.no_joint_correction:
        JOINT_CORRECTION_DEG.update(REAL_JOINT_CORRECTION_DEG)
    print("[EXPORT] joint correction [deg]:", JOINT_CORRECTION_DEG)

    env = gym.make(TASK, cfg=env_cfg).unwrapped
    robot, die = env.scene["robot"], env.scene["die"]
    joint_ids = [robot.joint_names.index(n) for n in JOINTS]
    hover = 0.5 * 0.016 + args_cli.dry_clearance + TIP_BELOW_TCP

    def gripper_quat(lerobot: str) -> tuple[float, ...]:
        """Gripper body orientation (x, y, z, w) of a real arm pose given as LeRobot values, by forward kinematics."""
        q = robot.data.default_joint_pos.torch.clone()
        for name, value in zip(JOINTS[:5], [float(v) for v in lerobot.split(",")]):
            q[:, robot.joint_names.index(name)] = math.radians(lerobot_to_model_deg(name, value))
        robot.write_joint_position_to_sim_index(position=q)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
        env.sim.forward()
        env.scene.update(0.0)
        return tuple(robot.data.body_link_pose_w.torch[0, robot.body_names.index("gripper"), 3:7].tolist())

    pp_cfg = PickPlaceCfg(grasp_offset=args_cli.grasp_offset, hover_height=hover)
    pp_cfg.release_height = args_cli.release_mm / 1000 + MAT_SIZE[2]
    if args_cli.wrist_grasp.lower() != "none":
        env.reset()
        pp_cfg.grasp_quat = gripper_quat(args_cli.wrist_grasp)
        pp_cfg.release_quat = gripper_quat(args_cli.wrist_box)
        print("[EXPORT] gripper orientation at the grasp / above the box (x, y, z, w):", pp_cfg.grasp_quat, pp_cfg.release_quat)
    sm = DiceBoxPickPlace(env, pp_cfg)

    def place_die(perturb: bool):
        """Put the die at the aim point (yaw 0); in envs 1.. add a random placement error."""
        pose = die.data.root_pose_w.torch.clone()
        n = env.num_envs
        center = torch.tensor([args_cli.die_x, args_cli.die_y], device=env.device) + env.scene.env_origins[:, :2]
        yaw = torch.zeros(n, device=env.device)
        if perturb:
            g = torch.Generator(device=env.device).manual_seed(args_cli.seed)
            center[1:] += (torch.rand(n - 1, 2, device=env.device, generator=g) * 2 - 1) * args_cli.perturb_mm / 1000
            yaw[1:] = (torch.rand(n - 1, device=env.device, generator=g) * 2 - 1) * math.radians(args_cli.perturb_deg)
        pose[:, :2] = center
        pose[:, 3:7] = torch.stack([torch.zeros_like(yaw), torch.zeros_like(yaw), (yaw / 2).sin(), (yaw / 2).cos()], -1)
        die.write_root_pose_to_sim_index(root_pose=pose)
        die.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=env.device))
        return pose[:, :2] - env.scene.env_origins[:, :2], yaw

    # 1. run the scripted controller once with the die at the center and record env 0's joint targets
    env.reset()
    sm.solve_ready()
    env.reset()
    sm.reset()
    place_die(perturb=False)
    model_frames, phases = [], []
    for _ in range(sm.total_steps):
        action = sm.act()
        env.step(action)
        model_frames.append([math.degrees(v) for v in action[0, joint_ids].tolist()])
        phases.append(sm.phase_names[sm.phase])
    print(f"[INFO] scripted run: die in box = {bool(die_in_box(env)[0])}")
    print(
        "[INFO] scripted run at the grasp: tool point error %.1f mm, tool tilt %.1f deg, jaw yaw error %.1f deg"
        % (
            1000 * float(sm.log["tcp_err_at_grasp"][0]),
            float(sm.log["tilt_at_grasp_deg"][0]),
            float(sm.log["yaw_err_at_grasp_deg"][0]),
        )
    )
    if args_cli.pan_trim_deg:
        # full trim between the ready pose and the release, eased in and out with the moves from and to rest
        n_ready = phases.count("to_ready")
        n_rest = phases.count("to_rest")
        seen = {"to_ready": 0, "to_rest": 0}
        for frame, phase in zip(model_frames, phases):
            if phase == "to_ready":
                seen[phase] += 1
                w = seen[phase] / n_ready
            elif phase == "to_rest":
                seen[phase] += 1
                w = 1.0 - seen[phase] / n_rest
            elif phase in ("rest", "settle"):
                w = 0.0
            else:
                w = 1.0
            frame[0] += w * args_cli.pan_trim_deg
    if args_cli.roll_trim_deg:
        n_in = phases.count("to_above_die")
        n_out = phases.count("to_above_box")
        seen = {"to_above_die": 0, "to_above_box": 0}
        for frame, phase in zip(model_frames, phases):
            if phase == "to_above_die":
                seen[phase] += 1
                w = seen[phase] / n_in
            elif phase == "to_above_box":
                seen[phase] += 1
                w = 1.0 - seen[phase] / n_out
            elif phase in ("descend", "close", "lift"):
                w = 1.0
            else:
                w = 0.0
            frame[4] += w * args_cli.roll_trim_deg

    above_end = max(i for i, p in enumerate(phases) if p == ("descend" if args_cli.dry_to_grasp else "to_above_die")) + 1
    trajectories = {
        "full": (model_frames, phases),
        "dry": (
            model_frames[:above_end] + [model_frames[above_end - 1]] * 30 + model_frames[:above_end][::-1],
            phases[:above_end] + ["hold_above_die"] * 30 + [f"back_{p}" for p in phases[:above_end][::-1]],
        ),
    }

    # 2. convert to LeRobot values and write
    exported = {}
    for kind, (frames, names) in trajectories.items():
        lerobot = [[round(model_deg_to_lerobot(n, d), 3) for n, d in zip(JOINTS, f)] for f in frames]
        # the scripted gripper target jumps between phases; limit it so that no command is a sudden step
        for i in range(1, len(lerobot)):
            prev = lerobot[i - 1][5]
            lerobot[i][5] = round(prev + max(-GRIPPER_RATE, min(GRIPPER_RATE, lerobot[i][5] - prev)), 3)
        steps = [[abs(b - a) for a, b in zip(f0, f1)] for f0, f1 in zip(lerobot, lerobot[1:])]
        max_step = {n: round(max(s[k] for s in steps), 2) for k, n in enumerate(JOINTS)}
        data = {
            "kind": kind,
            "fps": 30,
            "joints": JOINTS,
            "units": "LeRobot values: degrees (use_degrees=True) for the arm, 0-100 for the gripper",
            "die": "mat center (forward 19 cm, lateral 0), faces lined up with the robot",
            "aim_xy_m": [args_cli.die_x, args_cli.die_y],
            "grasp_offset_m": args_cli.grasp_offset,
            "hover_jaw_tips_above_die_top_m": args_cli.dry_clearance,
            "calibration": args_cli.calibration,
            "joint_correction_deg": dict(JOINT_CORRECTION_DEG),
            "release_tcp_above_mat_mm": args_cli.release_mm,
            "pan_trim_deg": args_cli.pan_trim_deg,
            "roll_trim_deg": args_cli.roll_trim_deg,
            "wrist_from_real_poses": None
            if args_cli.wrist_grasp.lower() == "none"
            else {"grasp": args_cli.wrist_grasp, "box": args_cli.wrist_box},
            "gripper_closed": args_cli.closed,
            "max_step_per_frame": max_step,
            "phases": names,
            "frames": lerobot,
            "model_deg": [[round(d, 3) for d in f] for f in frames],
        }
        path = os.path.join(args_cli.out, f"traj_{kind}_grasp{round(1000 * args_cli.grasp_offset)}mm.json")
        json.dump(data, open(path, "w"))
        exported[kind] = data
        print(f"[EXPORT] {kind}: {len(lerobot)} frames ({len(lerobot) / 30:.1f} s at 1x) -> {path}")
        print(f"[EXPORT] {kind}: largest change per 1/30 s at 1x: {json.dumps(max_step)}")

    # 3. replay the LeRobot values open loop in simulation
    report = {"grasp_offset_m": args_cli.grasp_offset, "replays": []}
    tip_names = {"fixed": "gripper", "moving": "moving_jaw_so101_v1"}
    for kind, data in exported.items():
        model_back = [[lerobot_to_model_deg(n, v) for n, v in zip(JOINTS, f)] for f in data["frames"]]
        for scale in [float(s) for s in args_cli.time_scales.split(",")]:
            env.reset()
            sm.reset()
            die_xy, die_yaw = place_die(perturb=True)
            die0 = die.data.root_pos_w.torch - env.scene.env_origins
            n_steps = int(round((len(model_back) - 1) * scale)) + 1
            min_tcp_above_top = torch.full((env.num_envs,), 1.0, device=env.device)
            max_die_shift = torch.zeros(env.num_envs, device=env.device)
            snap_dir = os.path.join(args_cli.out, f"replay_{kind}_x{scale:g}")
            os.makedirs(snap_dir, exist_ok=True)
            last_phase = None
            for k in range(n_steps):
                target = sample(model_back, k / scale)
                action = torch.tensor([math.radians(d) for d in target], device=env.device).expand(env.num_envs, 6)
                full_action = torch.zeros(env.num_envs, 6, device=env.device)
                full_action[:, joint_ids] = action
                env.step(full_action)
                tcp, _, _ = sm.tcp_state()
                die_now = die.data.root_pos_w.torch - env.scene.env_origins
                min_tcp_above_top = torch.minimum(min_tcp_above_top, tcp[:, 2] - (die_now[:, 2] + 0.008))
                max_die_shift = torch.maximum(max_die_shift, (die_now[:, :2] - die0[:, :2]).norm(dim=-1))
                phase = data["phases"][min(int(k / scale), len(data["phases"]) - 1)]
                if phase != last_phase and scale == 1.0:
                    last_phase = phase
                    for cam in ("front_cam", "wrist_cam"):
                        img = env.scene[cam].data.output["rgb"].torch[0, ..., :3].cpu().numpy()
                        Image.fromarray(img).save(os.path.join(snap_dir, f"{k:04d}_{phase}_{cam}.png"))
            ok = die_in_box(env)
            if scale == 1.0:
                for cam in ("front_cam", "wrist_cam"):
                    img = env.scene[cam].data.output["rgb"].torch[0, ..., :3].cpu().numpy()
                    Image.fromarray(img).save(os.path.join(snap_dir, f"{n_steps:04d}_end_{cam}.png"))
            row = {
                "kind": kind,
                "time_scale": scale,
                "seconds": round(n_steps / 30, 1),
                "env0_center": {
                    "success": bool(ok[0]) if kind == "full" else None,
                    "min_tcp_above_die_top_mm": round(1000 * min_tcp_above_top[0].item(), 1),
                    "max_die_shift_mm": round(1000 * max_die_shift[0].item(), 1),
                },
                "perturbed_envs": {
                    "success": int(ok[1:].sum()) if kind == "full" else None,
                    "of": env.num_envs - 1,
                    "max_die_shift_mm": round(1000 * max_die_shift[1:].max().item(), 1),
                    "failed": [
                        {
                            "die_offset_mm": [round(1000 * v, 1) for v in (die_xy[i] - torch.tensor([args_cli.die_x, args_cli.die_y], device=env.device)).tolist()],
                            "yaw_deg": round(math.degrees(die_yaw[i].item()), 1),
                        }
                        for i in range(1, env.num_envs)
                        if kind == "full" and not ok[i]
                    ],
                },
            }
            report["replays"].append(row)
            print(f"[REPLAY] {json.dumps(row)}")
    json.dump(report, open(os.path.join(args_cli.out, "replay_check.json"), "w"), indent=1)
    env.close()
