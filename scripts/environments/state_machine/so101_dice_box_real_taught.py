# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Build the real SO-101 dice-box trajectory around poses taught with the leader arm.

The joint angles of the real follower do not put its hand where the simulated model says (the hand is several
centimeters off, and the error changes with the pose), so the grasp pose and the pose above the box are taught on
the real robot (``so101_dice_box_real_pose_probe.py``). This script only uses the model for small motions near the
taught grasp: the straight approach from above and the lift, solved with the orientation of the taught grasp held.
The output has the same format as ``so101_dice_box_real_export.py``, so ``so101_dice_box_real_replay.py`` runs it
with ``--traj_dir``.

.. code-block:: bash

    uv run --extra isaacsim python scripts/environments/state_machine/so101_dice_box_real_taught.py \\
        --grasp="-4.09,1.71,34.33,71.82,-2.95" --box="37.76,13.93,-2.42,78.51,2.95" \\
        --shift_mm -1 --lower_mm 3 --roll_deg 5 --closed 2 --out logs/dice_box/real_demo_taught physics=isaacsim_physx

These settings picked the die and dropped it in the box on the real arm on 2026-12-10, after the grasp offsets were
tuned from dry runs that stopped at the grasp (``--dry_to_grasp``).
"""

import argparse
import json
import math
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--grasp", required=True, help="Taught grasp pose, 5 arm values in LeRobot degrees.")
parser.add_argument("--box", required=True, help="Taught pose above the box, 5 arm values in LeRobot degrees.")
parser.add_argument(
    "--shift_mm",
    type=float,
    default=0.0,
    help="Move the taught grasp horizontally away from the robot (negative: toward it) [mm].",
)
parser.add_argument("--lower_mm", type=float, default=0.0, help="Move the taught grasp down (negative: up) [mm].")
parser.add_argument(
    "--dry_to_grasp",
    action="store_true",
    help="Let the dry run descend to the grasp pose with the jaws open and hold there, instead of above the die.",
)
parser.add_argument(
    "--closed",
    type=float,
    default=2.0,
    help=(
        "Gripper target when closing, LeRobot 0-100. The real jaws touch at about 2; the model's -10 deg limit"
        " (10.3) leaves them about 13 deg open, wider than the die."
    ),
)
parser.add_argument(
    "--roll_deg",
    type=float,
    default=0.0,
    help=(
        "Turn the jaws about the tool axis from the ready pose on [deg]; positive swings the moving jaw (the far end"
        " of the jaws) toward the front camera (+y), seen from above."
    ),
)
parser.add_argument("--hover_mm", type=float, default=60.0, help="Height of the hover above the taught grasp [mm].")
parser.add_argument("--lift_mm", type=float, default=88.0, help="Lift after closing [mm].")
parser.add_argument("--grasp_mm", type=int, default=4, help="Only used in the output file names, for the replay script.")
parser.add_argument(
    "--calibration",
    default="/mnt/ai/cache/huggingface/lerobot/calibration/robots/so_follower/so101_follower.json",
    help="Follower calibration file.",
)
parser.add_argument(
    "--rest_traj",
    default="logs/dice_box/real_demo/traj_full_grasp4mm.json",
    help="Exported trajectory whose rest and ready poses are reused.",
)
parser.add_argument("--out", required=True, help="Output folder.")
add_launcher_args(parser)
parser.set_defaults(visualizer=[])
from isaaclab_tasks.utils import setup_preset_cli

args_cli, hydra_overrides = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_overrides

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config

TASK = "IsaacContrib-DiceBox-SO101"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
MAX_RES = 4095
GRIPPER_OPEN = 52.74  # LeRobot value of the model's 45 deg
GRIPPER_RATE = 3.0
GRIPPER_CLOSED = args_cli.closed

calib = json.load(open(args_cli.calibration))
OFFSET = {j: (2047 - (calib[j]["range_min"] + calib[j]["range_max"]) / 2) * 360.0 / MAX_RES for j in JOINTS[:5]}


def to_model(lr: list[float]) -> list[float]:
    return [v - OFFSET[j] for j, v in zip(JOINTS, lr)]


def to_lerobot(md: list[float]) -> list[float]:
    return [v + OFFSET[j] for j, v in zip(JOINTS, md)]


def parse(text: str) -> list[float]:
    v = [float(x) for x in text.split(",")]
    assert len(v) == 5, text
    return v


env_cfg, _ = resolve_task_config(TASK, "")
env_cfg.scene.num_envs = 1
args_cli.device = env_cfg.sim.device
os.makedirs(args_cli.out, exist_ok=True)

with launch_simulation(env_cfg, args_cli):
    from isaaclab.utils.math import axis_angle_from_quat, quat_apply, quat_inv, quat_mul

    from isaaclab_tasks.contrib.dice_box.pick_place_sm import DiceBoxPickPlace

    env = gym.make(TASK, cfg=env_cfg).unwrapped
    env.reset()
    robot = env.scene["robot"]
    sm = DiceBoxPickPlace(env)
    q_rest = robot.data.default_joint_pos.torch[0, sm.arm_ids].tolist()
    arm_ids = sm.arm_ids
    q_full = robot.data.default_joint_pos.torch.clone()

    def set_arm(q_model_deg: list[float]):
        q_full[0, arm_ids] = torch.tensor([math.radians(v) for v in q_model_deg], device=env.device)
        robot.write_joint_position_to_sim_index(position=q_full)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q_full))
        env.sim.forward()
        robot.update(env.physics_dt)

    def tool_pose() -> tuple[torch.Tensor, torch.Tensor]:
        pose = robot.data.body_link_pose_w.torch[:, sm.gripper_body]
        pos = quat_apply(pose[:, 3:7], sm.tcp_local[None]) + pose[:, :3] - env.scene.env_origins
        return pos[0], pose[0, 3:7]

    def solve(q0: list[float], goal_pos: torch.Tensor, goal_quat: torch.Tensor, weight: float = 1.0, iters: int = 300) -> list[float]:
        """Arm angles [model deg] that put the tool point at ``goal_pos`` with the gripper at ``goal_quat``.

        A small orientation ``weight`` lets the gripper tilt when a joint limit stops it from staying level.
        """
        q = torch.tensor([math.radians(v) for v in q0], device=env.device)
        for _ in range(iters):
            set_arm([math.degrees(v) for v in q.tolist()])
            pos, quat = tool_pose()
            jac = robot.data.body_link_jacobian_w.torch[0, sm.jacobian_body][:, arm_ids].clone()
            lever = pos + env.scene.env_origins[0] - robot.data.body_link_pose_w.torch[0, sm.gripper_body, :3]
            jac[:3] += torch.linalg.cross(jac[3:], lever[:, None].expand_as(jac[3:]), dim=0)
            ang = axis_angle_from_quat(quat_mul(goal_quat[None], quat_inv(quat[None])))[0]
            err = torch.cat([goal_pos - pos, weight * ang])
            jac[3:] *= weight
            dq = jac.T @ torch.linalg.solve(jac @ jac.T + 1e-4 * torch.eye(6, device=env.device), err)
            lim = robot.data.soft_joint_pos_limits.torch[0, arm_ids]
            q = torch.maximum(torch.minimum(q + dq.clamp(-0.05, 0.05), lim[:, 1]), lim[:, 0])
        set_arm([math.degrees(v) for v in q.tolist()])
        pos, quat = tool_pose()
        pos_err = (pos - goal_pos).norm().item()
        ang_err = axis_angle_from_quat(quat_mul(goal_quat[None], quat_inv(quat[None])))[0].norm().item()
        assert pos_err < 1e-3 and (weight < 1.0 or ang_err < math.radians(1.0)), (pos_err, math.degrees(ang_err))
        lim = robot.data.soft_joint_pos_limits.torch[0, arm_ids]
        assert ((q >= lim[:, 0] - 1e-4) & (q <= lim[:, 1] + 1e-4)).all(), "joint limit"
        return [math.degrees(v) for v in q.tolist()]

    grasp = to_model(parse(args_cli.grasp))
    set_arm(grasp)
    g_pos, g_quat = tool_pose()
    up = torch.tensor([0.0, 0.0, 1.0], device=env.device)
    if args_cli.shift_mm or args_cli.lower_mm:
        radial = torch.tensor([g_pos[0].item(), g_pos[1].item(), 0.0], device=env.device)
        g_pos = g_pos + radial / radial.norm() * args_cli.shift_mm / 1000 - up * args_cli.lower_mm / 1000
        grasp = solve(grasp, g_pos, g_quat)

    def column(dz_mm: list[float], weight: float = 1.0) -> list[list[float]]:
        out, q = [], grasp
        for dz in dz_mm:
            q = solve(q, g_pos + up * dz / 1000, g_quat, weight)
            out.append(q)
        return out

    descent_dz = [args_cli.hover_mm * (1 - k / 6) for k in range(7)]  # hover ... 0
    lift_dz = [args_cli.lift_mm * k / 6 for k in range(7)]  # 0 ... lift
    descent = column(descent_dz[::-1])[::-1]  # solve upward from the grasp, then reverse
    lift = column(lift_dz, weight=0.1)  # the die is held: the gripper may tilt once it is off the mat
    # sign of wrist_roll that swings the jaws (fixed jaw -> moving jaw) toward +y, seen from above
    roll_sign = 0.0
    if args_cli.roll_deg:
        yaws = []
        for d in (0.0, 1.0):
            set_arm(grasp[:4] + [grasp[4] + d])
            _, _, jaw = sm.tcp_state()
            # in this model the vector points from the fixed jaw toward the open moving jaw (tips at x 169 and 252 mm)
            yaws.append(math.atan2(jaw[0, 1].item(), jaw[0, 0].item()))
        roll_sign = 1.0 if yaws[1] > yaws[0] else -1.0
        print(f"[TAUGHT] jaw opening direction {math.degrees(yaws[0]):.1f} deg from +x; wrist_roll sign {roll_sign:+.0f}")
    roll_delta = roll_sign * args_cli.roll_deg
    descent = [q[:4] + [q[4] + roll_delta] for q in descent]
    lift = [q[:4] + [q[4] + roll_delta] for q in lift]
    print("[TAUGHT] tool point at the grasp (model frame, mm):", [round(1000 * v, 1) for v in g_pos.tolist()])
    for name, path in (("descent", descent), ("lift", lift)):
        print(f"[TAUGHT] {name}:", [[round(v, 1) for v in to_lerobot(q)] for q in (path[0], path[-1])])

    # assemble the trajectory in LeRobot values (arm) plus the gripper -----------------------------------------------------
    old = json.load(open(args_cli.rest_traj))
    # the folded rest pose of the task (its wrist_roll may differ from the one in the exported trajectory)
    rest = to_lerobot([math.degrees(v) for v in q_rest])
    ready_end = max(i for i, p in enumerate(old["phases"]) if p == "to_ready")
    ready = old["frames"][ready_end][:4] + [old["frames"][ready_end][4] + roll_delta]
    box = parse(args_cli.box)
    hover, grasp_lr = to_lerobot(descent[0]), to_lerobot(descent[-1])
    lift_top = to_lerobot(lift[-1])

    frames: list[list[float]] = []
    phases: list[str] = []


    def smooth(s: float) -> float:
        return 3 * s * s - 2 * s**3


    def move(name: str, path: list[list[float]], n: int, grip: tuple[float, float]):
        """``n`` frames along the joint-space polyline ``path`` (smooth in time), gripper from grip[0] to grip[1]."""
        segs = len(path) - 1
        for k in range(1, n + 1):
            s = smooth(k / n) * segs
            i = min(int(s), segs - 1)
            a = s - i
            arm = [(1 - a) * x + a * y for x, y in zip(path[i], path[i + 1])]
            frames.append(arm + [grip[0] + (grip[1] - grip[0]) * k / n])
            phases.append(name)


    def hold(name: str, n: int):
        for _ in range(n):
            frames.append(list(frames[-1]))
            phases.append(name)


    frames.append(rest + [GRIPPER_CLOSED])
    phases.append("rest")
    hold("rest", 14)
    move("to_ready", [rest, ready], 60, (GRIPPER_CLOSED, GRIPPER_OPEN))
    move("to_above_die", [ready, hover], 60, (GRIPPER_OPEN, GRIPPER_OPEN))
    above_end = len(frames)
    hold("hold_above_die", 15)
    move("descend", [to_lerobot(q) for q in descent], 45, (GRIPPER_OPEN, GRIPPER_OPEN))
    descend_end = len(frames)
    move("close", [grasp_lr, grasp_lr], 30, (GRIPPER_OPEN, GRIPPER_CLOSED))
    hold("close", 15)
    move("lift", [to_lerobot(q) for q in lift], 45, (GRIPPER_CLOSED, GRIPPER_CLOSED))
    move("to_above_box", [lift_top, box], 75, (GRIPPER_CLOSED, GRIPPER_CLOSED))
    hold("hold_above_box", 15)
    move("open", [box, box], 30, (GRIPPER_CLOSED, GRIPPER_OPEN))
    hold("open", 15)
    move("to_rest", [box, rest], 75, (GRIPPER_OPEN, GRIPPER_CLOSED))
    hold("settle", 30)

    # limit the gripper rate as the export script does
    for i in range(1, len(frames)):
        prev = frames[i - 1][5]
        frames[i][5] = round(prev + max(-GRIPPER_RATE, min(GRIPPER_RATE, frames[i][5] - prev)), 3)

    # the replay script inserts its long hold at the first "hold_above_die" frame
    end = descend_end if args_cli.dry_to_grasp else above_end
    head = ["pause_above_die" if p == "hold_above_die" and args_cli.dry_to_grasp else p for p in phases[:end]]
    dry_frames = frames[:end] + [list(frames[end - 1])] * 30 + frames[:end][::-1]
    dry_phases = head + ["hold_above_die"] * 30 + [f"back_{p}" for p in head[::-1]]
    common = {
        "fps": 30,
        "joints": JOINTS,
        "units": "LeRobot values: degrees (use_degrees=True) for the arm, 0-100 for the gripper",
        "die": "mat center; grasp and box poses taught with the leader arm",
        "taught": {"grasp": parse(args_cli.grasp), "shift_mm": args_cli.shift_mm, "lower_mm": args_cli.lower_mm, "gripper_closed": args_cli.closed, "roll_deg": args_cli.roll_deg, "roll_delta_lerobot": roll_delta, "dry_to_grasp": args_cli.dry_to_grasp, "box": box, "hover_mm": args_cli.hover_mm, "lift_mm": args_cli.lift_mm},
        "grasp_offset_m": args_cli.grasp_mm / 1000,
    }
    for kind, fr, ph in (("full", frames, phases), ("dry", dry_frames, dry_phases)):
        model = [to_model(f[:5]) + [None] for f in fr]
        steps = [[abs(b - a) for a, b in zip(f0, f1)] for f0, f1 in zip(fr, fr[1:])]
        data = common | {
            "kind": kind,
            "frames": [[round(v, 4) for v in f] for f in fr],
            "model_deg": [[round(v, 6) if v is not None else None for v in m] for m in model],
            "phases": ph,
            "max_step_per_frame": {n: round(max(s[k] for s in steps), 2) for k, n in enumerate(JOINTS)},
        }
        path = os.path.join(args_cli.out, f"traj_{kind}_grasp{args_cli.grasp_mm}mm.json")
        json.dump(data, open(path, "w"))
        print(f"[TAUGHT] {path}: {len(fr)} frames, {len(fr) / 30:.1f} s at 1x")

    env.close()
