# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Move the SO-101 follower with the leader arm and record the follower joints at chosen poses.

Run it in the LeRobot environment, in a terminal of your own (it reads the keyboard):

    source /mnt/ai/robotics/lerobot/env.sh
    python scripts/environments/state_machine/so101_dice_box_real_pose_probe.py

While the follower copies the leader, press Enter (optionally after typing a label) to record the follower joints
(they are compared with the ``close`` frame of the sim trajectory), and type ``q`` then Enter to finish. Before ``q``, bring the leader back
to the folded pose: the follower torque is switched off on exit.
"""

import argparse
import csv
import json
import os
import select
import sys
import time

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--follower_port", default=os.environ.get("SO101_FOLLOWER_PORT"))
parser.add_argument("--leader_port", default=os.environ.get("SO101_LEADER_PORT"))
parser.add_argument("--traj", default="/mnt/ai/robotics/IsaacLab-3.0.0/logs/dice_box/real_demo/traj_full_grasp4mm.json")
parser.add_argument("--max_step_deg", type=float, default=5.0, help="Largest follower move per command [deg].")
parser.add_argument("--out", default="/mnt/ai/robotics/lerobot/outputs/real_replay")
args = parser.parse_args()

traj = json.load(open(args.traj))
ref = traj["frames"][traj["phases"].index("close")]
print("sim の close の時点:", {j: round(v, 1) for j, v in zip(JOINTS, ref)})

follower = SO101Follower(
    SO101FollowerConfig(
        port=args.follower_port,
        id="so101_follower",
        use_degrees=True,
        max_relative_target={j: args.max_step_deg for j in JOINTS[:5]} | {"gripper": 15.0},
    )
)
leader = SO101Leader(SO101LeaderConfig(port=args.leader_port, id="so101_leader", use_degrees=True))

# Check that the two arms start close together, so the follower does not jump toward the leader.
leader.connect(calibrate=False)
lead0 = leader.get_action()
follower.bus.connect()
fol0 = follower.bus.sync_read("Present_Position")
follower.bus.disconnect(disable_torque=False)
diff = {j: round(lead0[f"{j}.pos"] - fol0[j], 1) for j in JOINTS}
print("リーダー − フォロワー:", diff)
if any(abs(v) > 20 for k, v in diff.items() if k != "gripper"):
    leader.disconnect()
    sys.exit("リーダーとフォロワーの姿勢が 20° 以上ちがいます。リーダーをフォロワーの姿勢（折りたたみ）に合わせてから、やり直してください。")

if input("12V をすぐ抜ける状態ですか？ 始めるなら yes と入力: ").strip() != "yes":
    leader.disconnect()
    sys.exit("やめました。")
follower.connect(calibrate=False)

out = os.path.join(args.out, time.strftime("%Y%m%d-%H%M%S_pose_probe.csv"))
rows = []
print("フォロワーがリーダーに合わせて動きます。Enter で記録（名前を打ってから Enter でも可）、q と Enter で終了（先にリーダーを折りたたみの姿勢へ）。")
try:
    while True:
        t0 = time.perf_counter()
        follower.send_action(leader.get_action())
        if select.select([sys.stdin], [], [], 0)[0]:
            line = sys.stdin.readline().strip()
            if line == "q":
                break
            obs = follower.get_observation()
            present = [round(obs[f"{j}.pos"], 2) for j in JOINTS]
            label = line or "real"
            rows.append([label] + present)
            print(f"記録 {len(rows)}（{label}）:", {j: v for j, v in zip(JOINTS, present)})
            print("   sim との差（実機 − sim）:", {j: round(p - r, 1) for j, p, r in zip(JOINTS, present, ref)})
        time.sleep(max(0.0, 1 / 30 - (time.perf_counter() - t0)))
finally:
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind"] + JOINTS)
        w.writerow(["sim_close"] + [round(v, 2) for v in ref])
        for r in rows:
            w.writerow(r)
    print("保存:", out)
    input("Enter でトルクを切って終了します（腕が落ちないよう支えて）: ")
    follower.disconnect()
    leader.disconnect()
