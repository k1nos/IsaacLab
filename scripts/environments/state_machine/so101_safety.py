# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Shared safety rules for every script that moves the real SO-101 follower (run in the LeRobot environment).

The rules:

* **keep the torque**: the torque is switched off only when the arm is folded at rest. On any stop (a lagging
  joint, a bus failure, Ctrl+C, an error) the arm holds where it is with the torque on, and the port is closed
  without switching it off (``disable_torque_on_disconnect=False``);
* **wait when it lags**: a path is followed only as fast as the arm keeps up. When an arm joint lags its target by
  more than ``wait_err_deg``, the path waits; when the lag stops shrinking for ``stall_s``, the arm holds and the
  move is reported as stopped (a likely collision);
* **go home slowly**: the way back to rest is ``so101_safe_home_path.py`` (raise, turn, fold, a few seconds each),
  waiting at every corner until the arm arrives;
* **limit the speed, not the force**: each command moves the goal at most ``max_step_deg`` from the previous goal
  (not from where the arm is), and keeps it within ``max_gap_deg`` of where the arm is. LeRobot's
  ``max_relative_target`` clips from the present position instead, which caps the position error, and so the
  servo's torque (P control), at a few degrees: a joint working against gravity then stalls.

.. code-block:: python

    with SafeFollower(port, cameras=cams) as arm:
        arm.follow(frames)  # 30 Hz targets, LeRobot values
        arm.go_home()
    # leaving the block: torque off if at rest, otherwise held with the torque on
"""

from __future__ import annotations

import math
import os
import signal
import sys
import time
from collections.abc import Callable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from so101_safe_home_path import REST, SafeHomeCfg, path, waypoints  # noqa: E402

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


class BusFailure(Exception):
    """The motor bus kept failing; the arm is left holding its last goal."""


class Stopped(Exception):
    """A move was stopped because the arm stopped following it; the arm holds where it is."""


def read_joints(port: str, robot_id: str = "so101_follower") -> tuple[list[float], dict[str, int]]:
    """Joint positions and torque flags over the bus only: nothing is written, the torque is left as it is."""
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    robot = SO101Follower(SO101FollowerConfig(port=port, id=robot_id, use_degrees=True))
    robot.bus.connect()
    try:
        pos = robot.bus.sync_read("Present_Position")
        torque = {m: int(robot.bus.read("Torque_Enable", m, normalize=False)) for m in JOINTS}
    finally:
        robot.bus.disconnect(disable_torque=False)
    return [float(pos[j]) for j in JOINTS], torque


class SafeFollower:
    """The SO-101 follower driven under the shared safety rules (see the module docstring)."""

    def __init__(
        self,
        port: str,
        robot_id: str = "so101_follower",
        cameras: dict | None = None,
        max_step_deg: float = 5.0,
        max_step_gripper: float = 15.0,
        max_gap_deg: float = 20.0,
        wait_err_deg: float = 10.0,
        stall_s: float = 1.5,
        arrive_tol_deg: float = 3.0,
        arrive_timeout_s: float = 3.0,
        rest_tol_deg: float = 5.0,
        home_cfg: SafeHomeCfg | None = None,
        fps: float = 30.0,
        log: Callable[[str], None] | None = None,
    ):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        if not port:
            raise SystemExit("フォロワーのポートがありません（--port か SO101_FOLLOWER_PORT）。")
        self.steps = [max_step_deg] * 5 + [max_step_gripper]
        self.max_gap_deg = max_gap_deg
        self._goal: list[float] | None = None
        self.robot = SO101Follower(
            SO101FollowerConfig(
                port=port,
                id=robot_id,
                cameras=cameras or {},
                max_relative_target=None,  # the goal is limited here (see send)
                use_degrees=True,
                disable_torque_on_disconnect=False,  # rule: keep the torque unless the arm is at rest
            )
        )
        self.wait_err_deg, self.stall_s = wait_err_deg, stall_s
        self.arrive_tol_deg, self.arrive_timeout_s = arrive_tol_deg, arrive_timeout_s
        self.rest_tol_deg = rest_tol_deg
        self.home_cfg = home_cfg or SafeHomeCfg(fps=fps)
        self.fps = fps
        self.log = log or (lambda msg: print(f"[SAFE {time.strftime('%H:%M:%S')}] {msg}", flush=True))
        self.connected = False
        self._old_sigterm = None

    # connection --------------------------------------------------------------------------------------------

    def connect(self) -> SafeFollower:
        try:
            self.robot.connect(calibrate=False)
        except Exception as exc:
            # the torque may have come on for some motors only: switch it off again (the arm has not moved)
            self.log(f"接続に失敗しました: {exc}")
            if self.robot.bus.is_connected:
                try:
                    self.robot.bus.disable_torque(num_retry=3)
                finally:
                    self.robot.bus.disconnect(disable_torque=False)
            for cam in self.robot.cameras.values():
                if cam.is_connected:
                    cam.disconnect()
            raise SystemExit("接続できなかったので、腕は動かしていません。") from exc
        if not self.robot.is_calibrated:
            self.robot.bus.disable_torque(num_retry=3)
            self.robot.disconnect()
            raise SystemExit("キャリブレーションがありません。腕は動かしていません。")
        self.connected = True
        self._goal = None
        self._old_sigterm = signal.signal(signal.SIGTERM, self._on_sigterm)
        self.log("接続しました（トルクを入れました）")
        return self

    def _on_sigterm(self, signum, frame):
        raise KeyboardInterrupt  # handled like Ctrl+C

    def at_rest(self, pos: list[float] | None = None) -> bool:
        pos = pos or self.present()
        return max(abs(p - r) for p, r in zip(pos[:5], REST[:5])) <= self.rest_tol_deg

    def close(self):
        """Torque off only at rest; otherwise hold with the torque on and close the port."""
        if not self.connected:
            return
        try:
            pos = self.present()
            if self.at_rest(pos):
                self.robot.bus.disable_torque(num_retry=5)
                self.log("待機の姿勢なので、トルクを切りました")
            else:
                self._send_goal(pos)
                self.log(
                    f"待機の姿勢ではないので、トルクを入れたまま保持しています: {[round(v, 1) for v in pos]}。"
                    "腕を支えてから 12V を抜いてください。"
                )
        except BusFailure:
            self.log("通信に失敗したので、トルクは入れたまま（最後の目標で保持）にしています。腕を支えてから 12V を抜いてください。")
        finally:
            self.robot.disconnect()  # disable_torque_on_disconnect=False: the torque stays as it is
            self.connected = False
            if self._old_sigterm is not None:
                signal.signal(signal.SIGTERM, self._old_sigterm)

    def __enter__(self) -> SafeFollower:
        return self.connect()

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is not None and exc_type is not BusFailure and self.connected:
            try:
                self.hold()
                if exc_type is Stopped:  # after a stall the arm may be blocked: do not push it again
                    self.log("止めました。その場で保持します（ぶつかっているかもしれないので、戻す動きはしません）。")
                else:
                    self.log(f"止めます（{exc_type.__name__}）。その場で保持してから、ゆっくり待機の姿勢へ戻します。")
                    self.go_home("stop")
            except (BusFailure, Stopped, KeyboardInterrupt):
                self.log("戻せませんでした。その場で保持します。")
        self.close()
        return False

    # motion ------------------------------------------------------------------------------------------------

    def _retry(self, fn, what: str):
        # the Feetech bus now and then times out on one packet; try again before giving up
        for attempt in range(3):
            try:
                return fn()
            except (ConnectionError, RuntimeError) as exc:
                self.log(f"{what} に失敗（{attempt + 1} 回目）: {exc}")
        raise BusFailure(what)

    def present(self) -> list[float]:
        pos = self._retry(lambda: self.robot.bus.sync_read("Present_Position"), "読み取り")
        return [float(pos[j]) for j in JOINTS]

    def observe(self) -> dict:
        """LeRobot observation (joints and camera images)."""
        return self._retry(self.robot.get_observation, "読み取り")

    def send(self, target: list[float]) -> list[float]:
        """One command toward ``target``, speed- and gap-limited (see the module docstring); returns the goal sent."""
        now = self.present()
        last = self._goal or now
        goal = []
        for t, g, p, step in zip(target, last, now, self.steps):
            v = min(max(float(t), g - step), g + step)
            v = min(max(v, p - self.max_gap_deg), p + self.max_gap_deg)
            goal.append(v)
        self._send_goal(goal)
        return goal

    def _send_goal(self, goal: list[float]):
        self._retry(lambda: self.robot.send_action({f"{j}.pos": float(v) for j, v in zip(JOINTS, goal)}), "送信")
        self._goal = list(goal)

    def hold(self) -> list[float]:
        """Goal = where the arm is now."""
        pos = self.present()
        self._send_goal(pos)
        return pos

    def follow(
        self,
        frames: list[list[float]],
        tag: str = "",
        on_frame: Callable[[int, list[float], list[float], list[float]], None] | None = None,
        corners: set[int] | None = None,
    ) -> None:
        """Send ``frames`` at ``fps``, waiting whenever the arm lags; raises :class:`Stopped` if it stops following.

        ``on_frame(k, target, sent, present)`` is called for every command. At the indices in ``corners`` the arm
        is given ``arrive_timeout_s`` to reach the target before going on.
        """
        dt = 1.0 / self.fps
        k, best, since = 0, None, None
        while k < len(frames):
            tick = time.perf_counter()
            target = frames[k]
            sent = self.send(target)
            now = self.present()
            err = max(abs(a - b) for a, b in zip(target[:5], now[:5]))
            if on_frame:
                on_frame(k, target, sent, now)
            if err <= self.wait_err_deg:
                k += 1
                best, since = None, None
                if corners and k - 1 in corners:
                    self._arrive(target, tag, sorted(corners).index(k - 1) + 1, len(corners))
            elif best is None or err < best - 0.5:
                best, since = err, time.perf_counter()  # still catching up
            elif time.perf_counter() - since > self.stall_s:
                pos = self.hold()
                lag = [round(abs(a - b), 1) for a, b in zip(target[:5], pos[:5])]
                self.log(f"{tag}: 腕が {self.stall_s:g} 秒追いつかないので止めました。遅れ {lag}°。保持しています: {[round(v, 1) for v in pos]}")
                raise Stopped(tag)
            time.sleep(max(0.0, dt - (time.perf_counter() - tick)))

    def _arrive(self, target: list[float], tag: str, i: int, n: int):
        t0 = time.perf_counter()
        err = []
        while time.perf_counter() - t0 < self.arrive_timeout_s:
            self.send(target)
            err = [abs(a - b) for a, b in zip(target[:5], self.present()[:5])]
            if max(err) < self.arrive_tol_deg:
                break
            time.sleep(1.0 / self.fps)
        self.log(f"{tag}: 角 {i}/{n}、差 {[round(e, 1) for e in err]}°")

    def move_to(self, target: list[float], seconds: float, tag: str = "move", **kw) -> None:
        """Smooth (cosine) move from where the arm is to ``target`` in at least ``seconds``."""
        start = self.present()
        n = max(int(seconds * self.fps), 1)
        frames = [[s + (e - s) * (0.5 - 0.5 * math.cos(math.pi * (k + 1) / n)) for s, e in zip(start, target)] for k in range(n)]
        self.follow(frames, tag, **kw)

    def go_home(self, tag: str = "home") -> None:
        """Back to the folded rest pose along the safe path (raises :class:`Stopped` if the arm stops following)."""
        start = self.present()
        cfg = self.home_cfg
        c = waypoints(start, cfg)
        self.log(f"{tag}: 待機の姿勢へ戻します。{[round(v, 1) for v in start]} → 持ち上げ {[round(v, 1) for v in c[1]]} → 回す → たたむ")
        seg = [int(cfg.raise_s * cfg.fps), int(cfg.turn_s * cfg.fps), int(cfg.fold_s * cfg.fps)]
        ends = {sum(seg[: i + 1]) - 1 for i in range(3)}
        self.follow(path(start, cfg), tag, corners=ends)
