# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Evaluate a LeRobot policy on the real SO-101 follower, bringing the arm home safely between episodes.

Run it in the LeRobot environment, not in Isaac Lab's. The arm is driven through ``so101_safety.py`` (the shared
safety rules: keep the torque unless at rest, wait when the arm lags, go home slowly), so unlike ``lerobot-rollout``
the follower stays connected with its torque on for the whole session and goes back to rest after every episode.
It reads no keyboard and plays no sounds: every episode lasts ``--episode_s`` and every reset ``--reset_s``.
Ctrl+C holds the arm and brings it home.

* ``--check`` touches no motor: it reads the joints and cameras, runs the policy on them and prints the first
  command and the home path from the current pose;
* ``--home_only`` only brings the arm home from where it is.

.. code-block:: bash

    source /mnt/ai/robotics/lerobot/env.sh
    python scripts/environments/state_machine/so101_dice_box_eval.py --check
    python scripts/environments/state_machine/so101_dice_box_eval.py --episodes 3 --out /mnt/ai/robotics/lerobot/outputs/eval/sim_a_050000

"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from so101_safe_home_path import REST, SafeHomeCfg, waypoints  # noqa: E402
from so101_safety import JOINTS, SafeFollower, read_joints  # noqa: E402

TASK = "Pick up the die and place it in the box"

parser = argparse.ArgumentParser(description="Evaluate a policy on the real SO-101 with a safe return home.")
parser.add_argument(
    "--policy",
    default="/mnt/ai/robotics/lerobot/outputs/train/act_so101_dice_box_sim_a/checkpoints/050000/pretrained_model",
)
parser.add_argument(
    "--policies",
    default="",
    help="Instead of --policy: several policies as name=path,name=path (loaded once, chosen per episode by --plan).",
)
parser.add_argument("--masked", default="", help="Comma-separated policy names whose front image gets --front_mask.")
parser.add_argument("--episodes", type=int, default=3)
parser.add_argument("--episode_s", type=float, default=90.0)
parser.add_argument("--reset_s", type=float, default=30.0, help="Wait at rest between episodes (place the die) [s].")
parser.add_argument("--fps", type=float, default=30.0)
parser.add_argument("--max_step_deg", type=float, default=5.0, help="LeRobot max_relative_target [deg].")
parser.add_argument("--start_tol_deg", type=float, default=10.0, help="Arm joints must be this close to rest to start.")
parser.add_argument("--out", default="", help="Output folder (videos, CSV, summary). Required unless --check.")
parser.add_argument("--port", default=os.environ.get("SO101_FOLLOWER_PORT"))
parser.add_argument("--robot_id", default="so101_follower")
parser.add_argument("--front_cam", default=os.environ.get("SO101_FRONT_CAM"))
parser.add_argument("--wrist_cam", default=os.environ.get("SO101_WRIST_CAM"))
parser.add_argument(
    "--front_mask",
    default="0,0 175,0 175,172 100,176 0,440",
    help="Polygon 'x,y x,y ...' painted black in the front image given to the masked policies (as in their training "
    "data); the default covers the operator and the leader arm in the real demonstrations of 2026-12-12.",
)
parser.add_argument(
    "--plan",
    default="",
    help="Comma-separated episodes as place[:policy] (e.g. p1:cam2,p1:real,p2:real); sets --episodes. Without a policy "
    "name the only (or first) policy is used.",
)
parser.add_argument(
    "--end_at_rest",
    type=float,
    default=1.0,
    help="End the episode when the arm, after leaving rest, is back at rest for this long [s] (the demonstrations end "
    "at rest, and the policy starts the task again from there); 0 runs every episode for --episode_s.",
)
parser.add_argument("--leave_deg", type=float, default=20.0, help="Arm counts as having left rest past this [deg].")
parser.add_argument("--back_deg", type=float, default=10.0, help="Arm counts as back at rest within this [deg].")
parser.add_argument("--die_yaw_deg", type=float, default=0.0, help="Die yaw used in every episode (recorded).")
parser.add_argument(
    "--mark",
    default="",
    help="After a run: write the stage reached per episode into <--out>/summary.json, as episode=stage,... "
    "(stages: 0 none, 1 above the die, 2 grasped, 3 lifted and carried, 4 in the box). Touches no hardware.",
)
parser.add_argument("--device", default="cuda", help="Where the policies run.")
parser.add_argument("--warmup_s", type=float, default=2.0, help="Read the cameras this long before starting.")
parser.add_argument("--check", action="store_true", help="Read-only: no torque, no motion.")
parser.add_argument("--home_only", action="store_true", help="Only bring the arm home from where it is.")
args = parser.parse_args()

POLICY_PATHS = dict(kv.split("=", 1) for kv in args.policies.split(",") if kv.strip()) or {"policy": args.policy}
MASKED = {n.strip() for n in args.masked.split(",") if n.strip()}
if args.masked and not args.policies:
    MASKED = {"policy"}  # --masked with a single --policy: any name masks it
if MASKED - set(POLICY_PATHS):
    parser.error(f"--masked names not in --policies: {sorted(MASKED - set(POLICY_PATHS))}")
PLAN = []  # (place, policy name) per episode
for item in [p.strip() for p in args.plan.split(",") if p.strip()]:
    place, _, name = item.partition(":")
    name = name or next(iter(POLICY_PATHS))
    if name not in POLICY_PATHS:
        parser.error(f"--plan names policy {name!r}, not in {sorted(POLICY_PATHS)}")
    PLAN.append((place, name))
if PLAN:
    args.episodes = len(PLAN)
STAGES = {0: "none", 1: "above the die", 2: "grasped", 3: "lifted and carried", 4: "in the box"}
if not args.check and not args.out:
    parser.error("--out is required unless --check")

import torch  # noqa: E402
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig  # noqa: E402
from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.policies.act.modeling_act import ACTPolicy  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot.policies.utils import prepare_observation_for_inference  # noqa: E402


def log(msg: str):
    print(f"[EVAL {time.strftime('%H:%M:%S')}] {msg}", flush=True)


CAMS = {
    "wrist": OpenCVCameraConfig(index_or_path=args.wrist_cam, width=640, height=480, fps=30),
    "front": OpenCVCameraConfig(index_or_path=args.front_cam, width=640, height=480, fps=30),
}


def load_policy(path: str):
    pcfg = PreTrainedConfig.from_pretrained(path)
    pcfg.device = args.device
    policy = ACTPolicy.from_pretrained(path).to(args.device).eval()
    pre, post = make_pre_post_processors(
        pcfg, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": args.device}}
    )
    return policy, pre, post


def load_policies() -> dict:
    out = {}
    for name, path in POLICY_PATHS.items():
        out[name] = load_policy(path)
        log(f"policy {name}: {path}{' (front mask)' if name in MASKED else ''}")
    return out


FRONT_MASK = None
if MASKED:
    from PIL import Image, ImageDraw

    _canvas = Image.new("L", (640, 480), 0)
    ImageDraw.Draw(_canvas).polygon([tuple(float(v) for v in pt.split(",")) for pt in args.front_mask.split()], fill=1)
    FRONT_MASK = np.array(_canvas).astype(bool)

# brightness (mean grey) of the front image in the real demonstrations, first frames (2026-12-12 08:50-09:25)
DEMO_BRIGHTNESS = (63.0, 99.0)


def infer(policy, pre, post, state, front, wrist, masked: bool = False) -> np.ndarray:
    if masked:
        front = np.where(FRONT_MASK[..., None], 0, front)
    obs = {"observation.state": state, "observation.images.front": front, "observation.images.wrist": wrist}
    batch = prepare_observation_for_inference(obs, torch.device(args.device), TASK, "so_follower")
    with torch.no_grad():
        return post(policy.select_action(pre(batch))).cpu().numpy()[0]


def open_video(fname: str) -> subprocess.Popen:
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x480",
           "-r", str(args.fps), "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", fname]  # fmt: skip
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def check():
    """Read-only: joints over the bus (torque untouched), both cameras, and the policy's first command."""
    policies = load_policies()
    state, torque = read_joints(args.port, args.robot_id)
    log(f"Torque_Enable: {torque}")
    cams = {k: OpenCVCamera(c) for k, c in CAMS.items()}
    try:
        for cam in cams.values():
            cam.connect()
        for _ in range(30):
            for cam in cams.values():
                cam.read_latest()
            time.sleep(1 / 30)
        state = np.array(state, dtype=np.float32)
        front = cams["front"].read_latest()
        b = float(front.mean())
        lo, hi = DEMO_BRIGHTNESS
        log(f"front brightness {b:.1f} (real demos {lo:g}-{hi:g}): {'ok' if lo <= b <= hi else 'OUTSIDE'}")
        log(f"joints: {np.round(state, 2).tolist()}  (rest: {list(REST)})")
        log(f"start allowed: {bool(np.abs(state[:5] - np.array(REST[:5])).max() <= args.start_tol_deg)}")
        front, wrist = cams["front"].read_latest(), cams["wrist"].read_latest()
        for name, (policy, pre, post) in policies.items():
            policy.reset()
            act = infer(policy, pre, post, state, front, wrist, name in MASKED)
            log(f"{name}: first command - joints: {np.round(act - state, 1).tolist()}")
        corners = waypoints(state.tolist(), SafeHomeCfg(fps=args.fps))
        log(f"home path corners from here: {[np.round(c, 1).tolist() for c in corners]}")
    finally:
        for cam in cams.values():
            if cam.is_connected:
                cam.disconnect()


class BackAtRest:
    """Tells when the arm, after leaving rest, has been back at rest for a while (wrist_roll and gripper ignored).

    The leader's folded wrist_roll differs from the follower's, so the real demonstrations end at rest with
    wrist_roll anywhere; pan, lift, elbow and wrist_flex are what tell that the arm is folded.
    """

    def __init__(self, hold_s: float, leave_deg: float, back_deg: float):
        self.hold_s, self.leave_deg, self.back_deg = hold_s, leave_deg, back_deg
        self.left = False
        self.since = None

    def update(self, t: float, state: np.ndarray) -> bool:
        d = float(np.abs(np.asarray(state[:4]) - np.array(REST[:4])).max())
        if d > self.leave_deg:
            self.left = True
        if not self.left or d > self.back_deg:
            self.since = None
            return False
        if self.since is None:
            self.since = t
        return t - self.since >= self.hold_s


def mark():
    """Write the stage reached per episode (as judged by the person watching) into summary.json."""
    path = os.path.join(args.out, "summary.json")
    summary = json.load(open(path))
    by_ep = {e["episode"]: e for e in summary["episodes"]}
    for item in args.mark.split(","):
        ep, stage = (int(v) for v in item.split("="))
        if ep not in by_ep or stage not in STAGES:
            raise SystemExit(f"bad --mark item {item!r}: episodes {sorted(by_ep)}, stages {STAGES}")
        by_ep[ep]["stage"] = stage
    summary["stages"] = STAGES
    json.dump(summary, open(path, "w"), indent=1)
    for e in summary["episodes"]:
        st = e.get("stage")
        print(f"episode {e['episode']:2d} {e.get('die_at', ''):3s} {e.get('policy', ''):5s} stage {st} ({STAGES.get(st, '-')})")


def main():
    if args.mark:
        mark()
        return
    if args.check:
        check()
        return
    os.makedirs(args.out, exist_ok=True)
    policies = {} if args.home_only else load_policies()
    summary = {
        "policies": POLICY_PATHS,
        "masked": sorted(MASKED),
        "die_yaw_deg": args.die_yaw_deg,
        "stages": STAGES,
        "args": vars(args),
        "episodes": [],
    }
    arm = SafeFollower(args.port, args.robot_id, cameras=CAMS, max_step_deg=args.max_step_deg, fps=args.fps, log=log)
    try:
        with arm:
            if args.home_only:
                arm.go_home("home_only")
                return
            if not arm.at_rest() and max(abs(p - r) for p, r in zip(arm.present()[:5], REST[:5])) > args.start_tol_deg:
                arm.go_home("pre")
            # let the cameras' auto exposure settle: the first frames after connecting are too bright
            t_w = time.perf_counter()
            while time.perf_counter() - t_w < args.warmup_s:
                obs = arm.observe()
                time.sleep(1.0 / args.fps)
            log(f"front brightness {float(obs['front'].mean()):.1f} (real demos {DEMO_BRIGHTNESS[0]:g}-{DEMO_BRIGHTNESS[1]:g})")
            for ep in range(args.episodes):
                where, name = PLAN[ep] if PLAN else ("", next(iter(policies)))
                policy, pre, post = policies[name]
                masked = name in MASKED
                obs = arm.observe()
                b_start = float(obs["front"].mean())
                log(f"episode {ep}: start ({args.episode_s:.0f} s) policy {name}{' die at ' + where if where else ''} yaw {args.die_yaw_deg:+.0f} deg, "
                    f"front brightness {b_start:.1f}")
                vids = {c: open_video(os.path.join(args.out, f"episode_{ep:02d}_{c}.mp4")) for c in ("front", "wrist")}
                rows = []
                policy.reset()
                b_end = b_start
                t0 = time.perf_counter()
                dt = 1.0 / args.fps
                k = 0
                back = BackAtRest(args.end_at_rest, args.leave_deg, args.back_deg)
                ended = "time"
                try:
                    while time.perf_counter() - t0 < args.episode_s:
                        tick = time.perf_counter()
                        obs = arm.observe()
                        state = np.array([obs[f"{j}.pos"] for j in JOINTS], dtype=np.float32)
                        act = infer(policy, pre, post, state, obs["front"], obs["wrist"], masked)
                        arm.send(act.tolist())
                        vids["front"].stdin.write(np.ascontiguousarray(obs["front"]).tobytes())
                        vids["wrist"].stdin.write(np.ascontiguousarray(obs["wrist"]).tobytes())
                        rows.append([k, round(tick - t0, 4), *np.round(state, 3), *np.round(act, 3)])
                        k += 1
                        b_end = float(obs["front"].mean()) if k % 30 == 0 else b_end
                        if args.end_at_rest > 0 and back.update(tick - t0, state):
                            ended = "back at rest"
                            break
                        time.sleep(max(0.0, dt - (time.perf_counter() - tick)))
                finally:
                    for v in vids.values():
                        v.stdin.close()
                        v.wait()
                    with open(os.path.join(args.out, f"episode_{ep:02d}.csv"), "w", newline="") as f:
                        w = csv.writer(f)
                        w.writerow(["frame", "t", *[f"state_{j}" for j in JOINTS], *[f"action_{j}" for j in JOINTS]])
                        w.writerows(rows)
                elapsed = time.perf_counter() - t0
                b_end = float(obs["front"].mean())
                log(f"episode {ep}: end ({ended}), {k} frames in {elapsed:.1f} s ({k / elapsed:.2f} Hz), front brightness {b_end:.1f}")
                summary["episodes"].append({
                    "episode": ep,
                    "die_at": where,
                    "die_yaw_deg": args.die_yaw_deg,
                    "policy": name,
                    "masked": masked,
                    "time": time.strftime("%H:%M:%S"),
                    "frames": k,
                    "seconds": round(elapsed, 2),
                    "ended": ended,
                    "brightness_start": round(b_start, 1),
                    "brightness_end": round(b_end, 1),
                    "stage": None,  # filled in afterwards with --mark
                })
                with open(os.path.join(args.out, "summary.json"), "w") as f:
                    json.dump(summary, f, indent=1)
                arm.go_home(f"episode {ep}")
                if ep + 1 < args.episodes:
                    nxt = f" at {PLAN[ep + 1][0]} (next policy {PLAN[ep + 1][1]})" if PLAN else ""
                    log(f"reset: {args.reset_s:.0f} s at rest (place the die{nxt})")
                    time.sleep(args.reset_s)
    finally:
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
