# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Record real SO-101 dice-box demonstrations with the leader arm, in the same files as the sim demonstrations.

Run it in the LeRobot environment, in a terminal of your own (it reads the keyboard):

.. code-block:: bash

    source /mnt/ai/robotics/lerobot/env.sh
    python scripts/environments/state_machine/so101_dice_box_real_record.py --cycle A --out logs/dice_box/demos/real_A

The follower copies the leader through ``so101_safety.py`` (the shared safety rules): every command moves a joint at
most ``--max_step_deg``; if the follower stays more than ``--max_lag_deg`` behind the leader for ``--lag_s`` it holds
where it is (torque on) and the script stops; on Ctrl+C or an error it holds and goes home slowly; its torque is
switched off only at the folded rest pose.

For every episode the script names where to put the die (a marker and a yaw). Put it there, fold the leader to rest
and press Enter: recording starts. Pick the die, put it in the box and fold the leader back to rest: once the follower
has been at rest for ``--rest_hold_s`` the episode ends (or press Enter). Then press Enter to keep it, or ``d`` and Enter to discard it.
``q`` and Enter at that prompt finishes. Each kept episode is written as ``episode_NNNN.npz`` (``state``, ``action``:
LeRobot degrees, 30 Hz) with ``episode_NNNN_front.mp4`` and ``episode_NNNN_wrist.mp4``, so
``so101_dice_box_to_lerobot.py --demos <out>`` converts them like the sim demonstrations.
"""

import argparse
import json
import os
import select
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from so101_safe_home_path import REST  # noqa: E402
from so101_safety import JOINTS, SafeFollower, Stopped, read_joints  # noqa: E402

# marker positions on the mat (robot base frame, m): see the dice-box environment configuration
MARKERS = {
    "p1": (0.14, 0.0),
    "p2": (0.19, 0.0),
    "p3": (0.26, 0.0),
    "p4": (0.19, 0.08),
    "p5": (0.19, -0.08),
    "p6": (0.14, 0.08),
    "p7": (0.26, -0.08),
}
# a cycle visits the 7 markers once with one die yaw; record several cycles (A, B, C, ...) into separate folders
CYCLE_YAW = {"A": 0, "B": 30, "C": -30, "D": 15, "E": -15}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--out", required=True, help="Output folder (must not exist, unless --resume).")
parser.add_argument("--cycle", default="", help=f"Record one cycle: the 7 markers with the yaw of {CYCLE_YAW}.")
parser.add_argument("--plan", default="", help="Instead of --cycle: comma-separated marker:yaw_deg per episode.")
parser.add_argument("--resume", action="store_true", help="Append to an existing --out, continuing the plan.")
parser.add_argument("--follower_port", default=os.environ.get("SO101_FOLLOWER_PORT"))
parser.add_argument("--leader_port", default=os.environ.get("SO101_LEADER_PORT"))
parser.add_argument("--front_cam", default=os.environ.get("SO101_FRONT_CAM"))
parser.add_argument("--wrist_cam", default=os.environ.get("SO101_WRIST_CAM"))
parser.add_argument("--fps", type=float, default=30.0)
parser.add_argument("--max_step_deg", type=float, default=5.0, help="Largest follower move per command [deg].")
parser.add_argument("--max_lag_deg", type=float, default=25.0, help="Stop if the follower lags the leader more ...")
parser.add_argument("--lag_s", type=float, default=1.5, help="... for this long [s].")
parser.add_argument("--start_tol_deg", type=float, default=10.0, help="Follower must be this close to rest to start.")
parser.add_argument("--rest_tol_deg", type=float, default=8.0, help="Back at rest: every arm joint within this.")
parser.add_argument("--leave_deg", type=float, default=20.0, help="The episode has begun once a joint left rest by this.")
parser.add_argument("--rest_hold_s", type=float, default=1.0, help="End the episode after this long at rest [s].")
parser.add_argument("--max_episode_s", type=float, default=120.0, help="Stop recording an episode after this [s].")
parser.add_argument("--crf", type=int, default=12, help="H.264 quality of the videos (as the sim demos).")
args = parser.parse_args()

from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: E402
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig  # noqa: E402

if bool(args.cycle) == bool(args.plan):
    raise SystemExit("give either --cycle (A-E) or --plan")
if args.cycle:
    if args.cycle.upper() not in CYCLE_YAW:
        raise SystemExit(f"unknown cycle {args.cycle!r} (known: {', '.join(CYCLE_YAW)})")
    args.plan = ",".join(f"{m}:{CYCLE_YAW[args.cycle.upper()]}" for m in MARKERS)
plan = [(p.split(":")[0], float(p.split(":")[1])) for p in args.plan.split(",")]
for marker, _ in plan:
    if marker not in MARKERS:
        raise SystemExit(f"unknown marker {marker!r} (known: {', '.join(MARKERS)})")
if os.path.exists(args.out) and os.listdir(args.out) and not args.resume:
    raise SystemExit(f"{args.out} exists already (use --resume to append).")
meta_path = os.path.join(args.out, "meta.json")
meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {"joints": JOINTS, "fps": args.fps, "episodes": []}
meta["args"] = vars(args)


def say(msg: str):
    print(f"[REC {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def line_ready() -> str | None:
    """A line typed in the terminal, if one is waiting (never blocks)."""
    if select.select([sys.stdin], [], [], 0)[0]:
        return sys.stdin.readline().strip()
    return None


def drop_typed():
    """Forget lines typed before a prompt (an extra Enter must not answer the next question)."""
    while line_ready() is not None:
        pass


def open_video(path: str) -> subprocess.Popen:
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x480",
           "-r", str(args.fps), "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", str(args.crf),
           "-pix_fmt", "yuv420p", path]  # fmt: skip
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def lag(target: list[float], now: list[float]) -> float:
    return max(abs(a - b) for a, b in zip(target[:5], now[:5]))


def from_rest(pos: list[float]) -> float:
    """Largest distance from rest of the folding joints (pan, lift, elbow, wrist flex): the leader's folded wrist
    roll differs from the follower's by about 15 deg, so the roll is left out (the arm is brought home at the end)."""
    return max(abs(p - r) for p, r in zip(pos[:4], REST[:4]))


cams = {
    "wrist": OpenCVCameraConfig(index_or_path=args.wrist_cam, width=640, height=480, fps=30),
    "front": OpenCVCameraConfig(index_or_path=args.front_cam, width=640, height=480, fps=30),
}
leader = SO101Leader(SO101LeaderConfig(port=args.leader_port, id="so101_leader", use_degrees=True))
leader.connect(calibrate=False)
lead0 = leader.get_action()
fol0, _ = read_joints(args.follower_port)
diff = {j: round(lead0[f"{j}.pos"] - f, 1) for j, f in zip(JOINTS, fol0)}
print("リーダー − フォロワー:", diff)
if any(abs(v) > 20 for k, v in diff.items() if k != "gripper"):
    leader.disconnect()
    sys.exit("リーダーとフォロワーの姿勢が 20° 以上ちがいます。リーダーを待機の姿勢に合わせてから、やり直してください。")
if input("12V をすぐ抜ける状態ですか？ 始めるなら yes と入力: ").strip().lower() != "yes":
    leader.disconnect()
    sys.exit("やめました。")

os.makedirs(args.out, exist_ok=True)
arm = SafeFollower(args.follower_port, cameras=cams, max_step_deg=args.max_step_deg, fps=args.fps, log=say)
dt = 1.0 / args.fps
k = len(meta["episodes"])  # next episode number
step = len(meta.get("plan_done", []))  # next entry of the plan
meta.setdefault("plan_done", [])
try:
    with arm:

        def teleop() -> tuple[dict, list[float], list[float]]:
            """One 30 Hz step: follower to the leader; returns the observation, the command sent and the leader."""
            target = [leader.get_action()[f"{j}.pos"] for j in JOINTS]
            obs = arm.observe()
            sent = arm.send(target)
            return obs, sent, target

        lagging_since = None

        def check_lag(target, obs):
            global lagging_since
            now = [float(obs[f"{j}.pos"]) for j in JOINTS]
            if lag(target, now) <= args.max_lag_deg:
                lagging_since = None
            elif lagging_since is None:
                lagging_since = time.perf_counter()
            elif time.perf_counter() - lagging_since > args.lag_s:
                arm.hold()
                per_joint = {j: round(a - b, 1) for j, a, b in zip(JOINTS[:5], target, now)}
                say(f"フォロワーがリーダーから {lag(target, now):.0f}° 遅れたまま {args.lag_s:g} 秒たったので止めます。"
                    f"リーダー − フォロワー: {per_joint}")
                raise Stopped("teleop")

        while step < len(plan):
            marker, yaw = plan[step]
            x, y = MARKERS[marker]
            say(f"回 {k}（計画 {step + 1}/{len(plan)}）: サイコロを {marker}（x {x:.2f}, y {y:+.2f}）に、向き {yaw:+.0f}° で置き、"
                "リーダーを待機の姿勢にして Enter")
            drop_typed()
            # wait at rest, still following the leader, until Enter
            while True:
                tick = time.perf_counter()
                obs, _, target = teleop()
                check_lag(target, obs)
                if line_ready() is not None:
                    pos = [float(obs[f"{j}.pos"]) for j in JOINTS]
                    if from_rest(pos) <= args.start_tol_deg:
                        break
                    say(f"フォロワーが待機の姿勢から {from_rest(pos):.0f}° 離れています。リーダーをたたんでから Enter")
                time.sleep(max(0.0, dt - (time.perf_counter() - tick)))
            name = f"episode_{k:04d}"
            vids = {c: open_video(os.path.join(args.out, f"{name}_{c}.mp4")) for c in ("front", "wrist")}
            states, actions = [], []
            left, at_rest_since, t0 = False, None, time.perf_counter()
            drop_typed()
            say("記録を始めました。サイコロを容器へ入れて、リーダーを待機の姿勢へ戻してください"
                "（戻して 1 秒で自動で止まります。Enter でも止まります）。")
            try:
                while True:
                    tick = time.perf_counter()
                    obs, sent, target = teleop()
                    check_lag(target, obs)
                    pos = [float(obs[f"{j}.pos"]) for j in JOINTS]
                    states.append(pos)
                    actions.append(sent)
                    vids["front"].stdin.write(np.ascontiguousarray(obs["front"]).tobytes())
                    vids["wrist"].stdin.write(np.ascontiguousarray(obs["wrist"]).tobytes())
                    d = from_rest(pos)
                    left = left or d > args.leave_deg
                    if left and d <= args.rest_tol_deg:
                        at_rest_since = at_rest_since or time.perf_counter()
                        if time.perf_counter() - at_rest_since >= args.rest_hold_s:
                            break
                    else:
                        at_rest_since = None
                    if line_ready() is not None:
                        say("Enter が押されたので、記録を止めます。")
                        break
                    if time.perf_counter() - t0 > args.max_episode_s:
                        say(f"{args.max_episode_s:g} 秒たったので、記録を止めます。")
                        break
                    time.sleep(max(0.0, dt - (time.perf_counter() - tick)))
            finally:
                for v in vids.values():
                    v.stdin.close()
                    v.wait()
            seconds = time.perf_counter() - t0
            say(f"記録を終えました: {len(states)} コマ、{seconds:.1f} 秒（{len(states) / seconds:.1f} Hz）")
            drop_typed()
            say("Enter: 残す / d と Enter: 捨てる / q と Enter: 残して終わる")
            while True:
                tick = time.perf_counter()
                obs, _, target = teleop()  # keep following the leader while waiting
                check_lag(target, obs)
                c = line_ready()
                if c is not None:
                    c = c.lower()
                    break
                time.sleep(max(0.0, dt - (time.perf_counter() - tick)))
            if c == "d":
                for cam in ("front", "wrist"):
                    os.remove(os.path.join(args.out, f"{name}_{cam}.mp4"))
                say(f"回 {k} を捨てました。同じ置き方で、もう一度撮ります。")
                continue
            np.savez(
                os.path.join(args.out, f"{name}.npz"),
                state=np.array(states, dtype=np.float32),
                action=np.array(actions, dtype=np.float32),
            )
            meta["episodes"].append({
                "name": name,
                "frames": len(states),
                "seconds": round(seconds, 2),
                "marker": marker,
                "die_xy_yaw": [x, y, yaw],
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
            meta["plan_done"].append(f"{marker}:{yaw:g}")
            json.dump(meta, open(meta_path, "w"), indent=1)
            say(f"回 {k} を残しました（{marker}, {yaw:+.0f}°）。")
            k += 1
            step += 1
            if c == "q":
                break
        say("終わります。")
        if not arm.at_rest():
            arm.go_home("end")
finally:
    leader.disconnect()
    json.dump(meta, open(meta_path, "w"), indent=1)
    say(f"残した回: {len(meta['episodes'])}、保存先: {args.out}")
