# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Run the scripted pick-and-place on the SO-101 dice-in-box task and report the success rate.

.. code-block:: bash

    uv run python scripts/environments/state_machine/so101_dice_box_sm.py --num_envs 50 --rounds 2

"""

import argparse
import json
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description="Scripted pick-and-place for the SO-101 dice-in-box task.")
parser.add_argument("--num_envs", type=int, default=50, help="Number of environments to simulate.")
parser.add_argument("--rounds", type=int, default=2, help="Episodes per environment.")
parser.add_argument("--grasp_offset", type=float, default=None, help="Tool point height above the die center [m].")
parser.add_argument("--gripper_open_deg", type=float, default=None, help="Gripper opening [deg].")
parser.add_argument("--snapshots", type=str, default=None, help="Save front and wrist images of env 0 here.")
parser.add_argument("--out", type=str, default=None, help="Write per-episode results as JSON here.")
parser.add_argument(
    "--variants", type=str, default=None, help="JSON list of PickPlaceCfg overrides to run one after another."
)
parser.add_argument("--seed", type=int, default=0, help="Random seed.")
add_launcher_args(parser)
parser.set_defaults(visualizer=[])
from isaaclab_tasks.utils import setup_preset_cli  # noqa: E402

args_cli, hydra_overrides = setup_preset_cli(parser, sys.argv[1:])
sys.argv = [sys.argv[0]] + hydra_overrides
args_cli.enable_cameras = args_cli.snapshots is not None

import math

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config

TASK = "IsaacContrib-DiceBox-SO101"

env_cfg, _ = resolve_task_config(TASK, "")
env_cfg.scene.num_envs = args_cli.num_envs
env_cfg.seed = args_cli.seed
if args_cli.snapshots is None:
    env_cfg.scene.front_cam = None
    env_cfg.scene.wrist_cam = None
args_cli.device = env_cfg.sim.device

with launch_simulation(env_cfg, args_cli):
    from isaaclab_tasks.contrib.dice_box.pick_place_sm import DiceBoxPickPlace, PickPlaceCfg, die_in_box

    env = gym.make(TASK, cfg=env_cfg).unwrapped
    sm_cfg = PickPlaceCfg()
    if args_cli.grasp_offset is not None:
        sm_cfg.grasp_offset = args_cli.grasp_offset
    if args_cli.gripper_open_deg is not None:
        sm_cfg.gripper_open = math.radians(args_cli.gripper_open_deg)

    env.reset()
    sm = DiceBoxPickPlace(env, sm_cfg)
    sm.solve_ready()
    print("[INFO] ready pose [deg]:", [round(math.degrees(v), 1) for v in sm.q_ready[0].tolist()])
    print(f"[INFO] episode length: {sm.total_steps * env.step_dt:.1f} s ({sm.total_steps} steps)")

    variants = json.loads(args_cli.variants) if args_cli.variants else [{}]
    summary = []
    for variant in variants:
        for key, value in variant.items():
            setattr(sm.cfg, key, value)
        print(f"[INFO] variant: {variant}")
        results = []
        if args_cli.snapshots:
            os.makedirs(args_cli.snapshots, exist_ok=True)
            from PIL import Image
        for r in range(args_cli.rounds):
            env.reset()
            sm.reset()
            die0, yaw0 = sm.die_state()
            die0, yaw0 = die0.clone(), yaw0.clone()
            terminated_any = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            last_phase = -1
            for _ in range(sm.total_steps):
                action = sm.act()
                _, _, terminated, truncated, _ = env.step(action)
                terminated_any |= terminated | truncated
                if args_cli.snapshots and r == 0 and sm.phase != last_phase:
                    last_phase = sm.phase
                    for cam in ("front_cam", "wrist_cam"):
                        img = env.scene[cam].data.output["rgb"].torch[0, ..., :3].cpu().numpy()
                        Image.fromarray(img).save(os.path.join(args_cli.snapshots, f"{sm.phase:02d}_{sm.phase_names[sm.phase]}_{cam}.png"))
            if args_cli.snapshots and r == 0:
                for cam in ("front_cam", "wrist_cam"):
                    img = env.scene[cam].data.output["rgb"].torch[0, ..., :3].cpu().numpy()
                    Image.fromarray(img).save(os.path.join(args_cli.snapshots, f"99_end_{cam}.png"))
            success = die_in_box(env) & ~terminated_any
            die_end, _ = sm.die_state()
            for i in range(env.num_envs):
                lifted = bool(sm.log["die_z_after_lift"][i] > die0[i, 2] + 0.02)
                held = bool(sm.log["die_tcp_dist_at_release"][i] < 0.03)
                if success[i]:
                    reason = "success"
                elif terminated_any[i]:
                    reason = "reset_during_episode"
                elif not lifted:
                    reason = "grasp_failed"
                elif not held:
                    reason = "dropped_in_transport"
                else:
                    reason = "missed_box"
                results.append({
                    "round": r,
                    "env": i,
                    "success": bool(success[i]),
                    "reason": reason,
                    "die_start": [round(v, 4) for v in die0[i].tolist()],
                    "die_yaw_deg": round(math.degrees(yaw0[i].item()), 1),
                    "die_end": [round(v, 4) for v in die_end[i].tolist()],
                    "tcp_err_at_grasp_mm": round(1000 * sm.log["tcp_err_at_grasp"][i].item(), 1),
                    "tcp_err_at_release_mm": round(1000 * sm.log["tcp_err_at_release"][i].item(), 1),
                    "tcp_at_release": [round(v, 4) for v in sm.log["tcp_at_release"][i].tolist()],
                    "tilt_at_release_deg": round(sm.log["tilt_at_release_deg"][i].item(), 1),
                    "tilt_at_grasp_deg": round(sm.log["tilt_at_grasp_deg"][i].item(), 1),
                    "yaw_err_at_grasp_deg": round(sm.log["yaw_err_at_grasp_deg"][i].item(), 1),
                    "die_along_jaw_at_grasp_mm": round(1000 * sm.log["die_along_jaw"][i].item(), 1),
                    "die_minus_tcp_at_grasp_mm": [round(1000 * v, 1) for v in sm.log["die_in_tcp"][i].tolist()],
                })
            rate = sum(x["success"] for x in results if x["round"] == r) / env.num_envs
            print(f"[INFO] round {r}: success {rate:.0%}")

        n = len(results)
        ok = sum(x["success"] for x in results)
        reasons = {}
        for x in results:
            reasons[x["reason"]] = reasons.get(x["reason"], 0) + 1
        print(f"[RESULT] success {ok}/{n} = {ok / n:.1%}; {json.dumps(reasons)}")
        if args_cli.out:
            with open(args_cli.out.replace(".json", f"_{len(summary)}.json"), "w") as f:
                json.dump({"success": ok, "episodes": n, "reasons": reasons, "results": results}, f, indent=1)
        summary.append({"variant": variant, "success": ok, "episodes": n, "reasons": reasons})
    for item in summary:
        print(f"[SUMMARY] {json.dumps(item)}")
    env.close()
