# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Replay an exported SO-101 dice-box trajectory on the real LeRobot follower.

Run it in the LeRobot environment, not in Isaac Lab's. The trajectory comes from
``so101_dice_box_real_export.py`` and holds LeRobot values (degrees for the arm, 0 to 100 for the gripper) at 30 Hz.

Safety:

* ``--check`` only loads and checks the trajectory; it does not open the port.
* Each command may move a joint at most ``--max_step_deg`` (gripper ``--max_step_gripper``) from the measured
  position (LeRobot ``max_relative_target``).
* ``--time_scale`` slows the playback down (2 = half speed).
* The arm first moves slowly from where it is to the first frame (``--approach_s``).
* If a joint lags its target by more than ``--max_track_err_deg``, or on Ctrl+C, the arm holds where it is and the
  script asks what to do.

.. code-block:: bash

    source /mnt/ai/robotics/lerobot/env.sh
    python scripts/environments/state_machine/so101_dice_box_real_replay.py --kind dry --grasp_mm 4 --check
    python scripts/environments/state_machine/so101_dice_box_real_replay.py --kind dry --grasp_mm 4

"""

import argparse
import csv
import json
import math
import os
import time

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
MAX_RES = 4095

parser = argparse.ArgumentParser(description="Replay an SO-101 dice-box trajectory on the real follower.")
parser.add_argument(
    "--kind",
    choices=["pan_check", "dry", "full"],
    required=True,
    help="dry: to 5 cm above the die and back; pan_check: dry plus a pan turn toward the box above the die.",
)
parser.add_argument("--hover_hold_s", type=float, default=0.0, help="dry/pan_check: extra hold above the die [s, real time].")
parser.add_argument("--pan_check_deg", type=float, default=10.0, help="pan_check: turn toward the box by this [deg].")
parser.add_argument("--grasp_mm", type=int, default=4, help="Grasp height of the exported trajectory [mm].")
parser.add_argument("--traj_dir", default="/mnt/ai/robotics/IsaacLab-3.0.0/logs/dice_box/real_demo")
parser.add_argument("--time_scale", type=float, default=2.0, help="Slow-down factor (2 = half speed).")
parser.add_argument("--max_step_deg", type=float, default=5.0, help="Largest move per command, arm [deg].")
parser.add_argument("--max_step_gripper", type=float, default=15.0, help="Largest move per command, gripper [0-100].")
parser.add_argument("--approach_s", type=float, default=5.0, help="Time to move from the current pose to frame 0 [s].")
parser.add_argument("--max_start_diff_deg", type=float, default=30.0, help="Refuse to start farther than this from frame 0.")
parser.add_argument("--max_track_err_deg", type=float, default=20.0, help="Stop if an arm joint lags more than this.")
parser.add_argument("--port", default=os.environ.get("SO101_FOLLOWER_PORT"), help="Follower serial port.")
parser.add_argument("--robot_id", default="so101_follower", help="LeRobot calibration id of the follower.")
parser.add_argument(
    "--calibration",
    default="/mnt/ai/cache/huggingface/lerobot/calibration/robots/so_follower/so101_follower.json",
)
parser.add_argument("--log_dir", default="/mnt/ai/robotics/lerobot/outputs/real_replay")
parser.add_argument("--check", action="store_true", help="Check the trajectory only; do not connect.")
parser.add_argument("--read", action="store_true", help="Read the joints without touching the torque, and compare with frame 0.")
args = parser.parse_args()


class BusFailure(Exception):
    """The motor bus kept failing; the arm is left holding its last goal."""


def model_deg_to_lerobot(calib: dict, name: str, deg: float) -> float:
    c = calib[name]
    if name == "gripper":
        raw = max(deg, -10.0) * MAX_RES / 360.0 + 2047
        return (raw - c["range_min"]) / (c["range_max"] - c["range_min"]) * 100.0
    return deg + (2047 - (c["range_min"] + c["range_max"]) / 2) * 360.0 / MAX_RES


def sample(frames: list[list[float]], t: float) -> list[float]:
    i = min(int(t), len(frames) - 1)
    j = min(i + 1, len(frames) - 1)
    a = t - i if j > i else 0.0
    return [(1 - a) * x + a * y for x, y in zip(frames[i], frames[j])]


def pan_check(dry: dict, full: dict) -> dict:
    """The dry run, with shoulder_pan alone turned toward the box and back while above the die.

    With the arm folded the gripper sits almost on the pan axis, so the turn is only visible with the arm out.
    The direction toward the box is taken from the full trajectory.
    """
    rest = full["frames"][0]
    box = next(f for f, p in zip(full["frames"], full["phases"]) if p == "hold_above_box")
    sign = 1.0 if box[0] > rest[0] else -1.0
    i = dry["phases"].index("hold_above_die")
    hover = dry["frames"][i]
    turn, names = [], []
    for name, n, a0, a1 in (("pan_turn", 120, 0.0, 1.0), ("pan_hold", 30, 1.0, 1.0), ("pan_back", 120, 1.0, 0.0)):
        for k in range(n):
            s = (k + 1) / n
            a = a0 + (a1 - a0) * (3 * s * s - 2 * s**3)
            turn.append([hover[0] + sign * args.pan_check_deg * a] + hover[1:])
            names.append(name)
    print(
        f"[CHECK] pan_check: above the die, shoulder_pan {hover[0]:.1f} -> {hover[0] + sign * args.pan_check_deg:.1f}"
        f"（容器の向き = LeRobot の値が{'増える' if sign > 0 else '減る'}向き）"
    )
    frames = dry["frames"][:i] + turn + dry["frames"][i:]
    phases = dry["phases"][:i] + names + dry["phases"][i:]
    return dry | {"kind": "pan_check", "frames": frames, "phases": phases, "model_deg": None}


def load_and_check() -> dict:
    if args.kind == "pan_check":
        load = lambda k: json.load(open(os.path.join(args.traj_dir, f"traj_{k}_grasp{args.grasp_mm}mm.json")))  # noqa: E731
        traj = pan_check(load("dry"), load("full"))
        traj["n_steps"] = int(round((len(traj["frames"]) - 1) * args.time_scale)) + 1
        print(f"[CHECK] pan_check: {traj['n_steps'] / 30:.1f} s at time scale {args.time_scale:g}")
        return traj
    path = os.path.join(args.traj_dir, f"traj_{args.kind}_grasp{args.grasp_mm}mm.json")
    if not os.path.exists(path):
        raise SystemExit(f"{path} がありません。so101_dice_box_real_export.py を --grasp_offset {args.grasp_mm / 1000} で実行してください。")
    traj = json.load(open(path))
    calib = json.load(open(args.calibration))
    # the arm values must follow from the model angles with this calibration (the gripper is rate limited)
    worst = 0.0
    # measured corrections the export applied: model = LeRobot + calibration offset + correction
    corr = traj.get("joint_correction_deg", {})
    for lr, md in zip(traj["frames"], traj["model_deg"]):
        for k, name in enumerate(JOINTS[:5]):
            worst = max(worst, abs(lr[k] - model_deg_to_lerobot(calib, name, md[k] - corr.get(name, 0.0))))
    if worst > 0.01:
        raise SystemExit(f"換算が合いません（最大 {worst:.3f}°）。キャリブレーションが書き出したときと違います。")
    frames = traj["frames"]
    n = int(round((len(frames) - 1) * args.time_scale)) + 1
    steps = [sample(frames, (k + 1) / args.time_scale) for k in range(n - 1)]
    prev = [frames[0]] + steps[:-1]
    max_step = [max(abs(b[j] - a[j]) for a, b in zip(prev, steps)) for j in range(6)]
    print(f"[CHECK] {path}")
    print(f"[CHECK] {traj['kind']}: {len(frames)} frames, {n / 30:.1f} s at time scale {args.time_scale:g}")
    print(f"[CHECK] die: {traj['die']}; grasp height {1000 * traj['grasp_offset_m']:.0f} mm")
    print("[CHECK] largest change per command:", {j: round(s, 2) for j, s in zip(JOINTS, max_step)})
    print("[CHECK] first frame:", dict(zip(JOINTS, [round(v, 1) for v in frames[0]])))
    caps = [args.max_step_deg] * 5 + [args.max_step_gripper]
    for j, s, c in zip(JOINTS, max_step, caps):
        if s > c:
            print(f"[CHECK] 注意: {j} の 1 回の変化 {s:.2f} が上限 {c} を超えます。上限で削られ、遅れます。")
    print(f"[CHECK] 換算の一致: 最大 {worst:.4f}°")
    traj["n_steps"] = n
    return traj


def read_only(first: list[float]):
    """Read the joint positions over the bus only: no configuration is written and the torque is left as it is."""
    from lerobot.robots.so_follower import SO101FollowerConfig
    from lerobot.robots.utils import make_robot_from_config

    robot = make_robot_from_config(SO101FollowerConfig(port=args.port, id=args.robot_id, use_degrees=True))
    robot.bus.connect()
    try:
        pos = robot.bus.sync_read("Present_Position")
        torque = robot.bus.sync_read("Torque_Enable", normalize=False)
    finally:
        robot.bus.disconnect(disable_torque=False)
    print("トルク:", torque)
    for j, f in zip(JOINTS, first):
        d = pos[j] - f
        mark = "" if j == "gripper" or abs(d) <= args.max_start_diff_deg else f"  ← {args.max_start_diff_deg:g}° を超える"
        print(f"  {j:14s} 今 {pos[j]:8.2f}  最初の姿勢 {f:8.2f}  差 {d:+7.2f}{mark}")


def main():
    traj = load_and_check()
    if args.hover_hold_s > 0 and "hold_above_die" in traj["phases"]:
        # hold longer above the die (e.g. to photograph the gripper from above); frames are at the 30 Hz trajectory rate
        i = traj["phases"].index("hold_above_die")
        extra = int(round(args.hover_hold_s * 30 / args.time_scale))
        traj["frames"] = traj["frames"][:i] + [traj["frames"][i]] * extra + traj["frames"][i:]
        traj["phases"] = traj["phases"][:i] + ["hold_above_die"] * extra + traj["phases"][i:]
        traj["n_steps"] = int(round((len(traj["frames"]) - 1) * args.time_scale)) + 1
        print(f"[CHECK] サイコロの上で {args.hover_hold_s:g} 秒長く止まります（全部で {traj['n_steps'] / 30:.0f} 秒）")
    if args.check:
        return
    if args.read:
        read_only(traj["frames"][0])
        return
    if not args.port:
        raise SystemExit("--port か SO101_FOLLOWER_PORT を指定してください。")

    from lerobot.robots.so_follower import SO101FollowerConfig
    from lerobot.robots.utils import make_robot_from_config

    caps = {j: args.max_step_deg for j in JOINTS[:5]} | {"gripper": args.max_step_gripper}  # keys: motor names
    cfg = SO101FollowerConfig(port=args.port, id=args.robot_id, max_relative_target=caps, use_degrees=True)
    print(f"\n動かす内容: {args.kind}（{traj['n_steps'] / 30:.0f} 秒 + 近づける {args.approach_s:g} 秒）、1 回の上限 {args.max_step_deg}°")
    if input("12V をすぐ抜ける状態ですか？ 始めるなら yes と入力: ").strip() != "yes":
        print("中止しました。")
        return
    robot = make_robot_from_config(cfg)
    try:
        robot.connect(calibrate=False)
    except Exception as exc:
        # torque may have come on for some motors only; leave all of them off (the arm is still folded)
        print(f"[STOP] 接続に失敗しました: {exc}")
        if not robot.bus.is_connected:
            # the port itself could not be opened (for example another program holds it): nothing was sent
            raise SystemExit("ポートを開けませんでした（ほかのプログラムが使っていないか確かめて）。腕は動かしていません。")
        try:
            robot.bus.disable_torque(num_retry=3)
        finally:
            robot.bus.disconnect(disable_torque=False)
        raise SystemExit("トルクを切って終わりました。腕は動かしていません。")
    if not robot.is_calibrated:
        robot.disconnect()
        raise SystemExit("キャリブレーションがありません。中止しました。")

    os.makedirs(args.log_dir, exist_ok=True)
    log_path = os.path.join(args.log_dir, time.strftime(f"%Y%m%d-%H%M%S_{args.kind}_grasp{args.grasp_mm}mm.csv"))
    log = csv.writer(open(log_path, "w", newline=""))
    log.writerow(["t", "segment"] + [f"target_{j}" for j in JOINTS] + [f"sent_{j}" for j in JOINTS] + [f"present_{j}" for j in JOINTS])

    def retry(fn, what: str):
        # the Feetech bus now and then times out on one packet; try again before giving up
        for attempt in range(3):
            try:
                return fn()
            except (ConnectionError, RuntimeError) as exc:
                print(f"[WARN] {what} に失敗（{attempt + 1} 回目）: {exc}")
        raise BusFailure(what)

    def present() -> list[float]:
        obs = retry(robot.get_observation, "読み取り")
        return [float(obs[f"{j}.pos"]) for j in JOINTS]

    def send(target: list[float]) -> list[float]:
        sent = retry(lambda: robot.send_action({f"{j}.pos": v for j, v in zip(JOINTS, target)}), "送信")
        return [float(sent[f"{j}.pos"]) for j in JOINTS]

    def run(targets, segment: str) -> bool:
        """Send targets at 30 Hz; False if stopped by a tracking error."""
        t0 = time.perf_counter()
        for k, target in enumerate(targets):
            now = present()
            err = max(abs(a - b) for a, b in zip(target[:5], now[:5]))
            if err > args.max_track_err_deg and k > 0:
                print(f"\n[STOP] 目標と実際の角度の差が {err:.1f}° になりました（{segment}、{k / 30:.1f} 秒）。")
                send(now)
                return False
            sent = send(target)
            log.writerow([round(time.perf_counter() - t0, 3), segment] + [round(v, 2) for v in target + sent + now])
            while time.perf_counter() < t0 + (k + 1) / 30:
                pass
        return True

    def hold_menu():
        send(present())
        frames0 = traj["frames"][0]
        while True:
            c = input("r: 折りたたみの姿勢へゆっくり戻す / t: トルクを切る（腕が落ちるので支えて） / h: このまま保持: ").strip()
            if c == "r":
                start = present()
                n = int(args.approach_s * 2 * 30)
                path = [[s + (e - s) * (0.5 - 0.5 * math.cos(math.pi * (k + 1) / n)) for s, e in zip(start, frames0)] for k in range(n)]
                run(path, "return")
            elif c == "t":
                return
            elif c == "h":
                continue

    try:
        start = present()
        print("今の姿勢:", dict(zip(JOINTS, [round(v, 1) for v in start])))
        n = int(args.approach_s * 30)
        first = traj["frames"][0]
        far = {j: round(s - f, 1) for j, s, f in zip(JOINTS[:5], start, first) if abs(s - f) > args.max_start_diff_deg}
        if far:
            print(f"[STOP] 今の姿勢が折りたたみの姿勢から {args.max_start_diff_deg:g}° 以上離れています: {far}")
            print("腕を折りたたみの姿勢にしてから、もう一度実行してください。トルクを切って終わります。")
            robot.disconnect()
            return
        approach = [[s + (e - s) * (0.5 - 0.5 * math.cos(math.pi * (k + 1) / n)) for s, e in zip(start, first)] for k in range(n)]
        ok = run(approach, "approach")
        if ok:
            frames = traj["frames"]
            ok = run([sample(frames, k / args.time_scale) for k in range(traj["n_steps"])], args.kind)
        if ok:
            print("終わりました。折りたたみの姿勢で保持しています。")
            input("Enter でトルクを切って終了します（腕が落ちないよう支えて）: ")
        else:
            hold_menu()
    except KeyboardInterrupt:
        print("\n[STOP] Ctrl+C。その場で保持します。")
        hold_menu()
    except BusFailure as exc:
        # do not switch the torque off: the motors keep their last goal, so the arm holds instead of dropping
        print(f"\n[STOP] 通信が 3 回続けて失敗しました（{exc}）。トルクは入れたまま、最後の目標で保持しています。")
        print("腕を支えてから 12V を抜いてください。")
        robot.bus.disconnect(disable_torque=False)
        print(f"記録: {log_path}")
        return
    robot.disconnect()
    print(f"記録: {log_path}")


if __name__ == "__main__":
    main()
