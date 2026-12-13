# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Scripted pick-and-place for the SO-101 dice-in-box task.

The tool point (``gripper/gripperframe``) follows timed Cartesian waypoints with the ``wrist_roll`` axis pointing
straight down, solved every control step with damped least squares on the gripper Jacobian and integrated on the
joint command (which takes out the sag of the position controllers under gravity). With the roll axis vertical,
``wrist_roll`` turns the jaws about it, so the jaws are lined up with the die faces (die yaw modulo 90 deg).

Optionally, :attr:`PickPlaceCfg.grasp_quat` and :attr:`PickPlaceCfg.release_quat` give the whole gripper orientation
instead (for example taken from poses taught on the real arm): the grasp orientation is turned with the die yaw and
held from above the die until the lift, turned toward the release orientation on the way to the box, and held there.

Sequence: rest -> ready -> above the die -> down -> close -> lift -> above the box -> hold -> open -> rest.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_box_minus, quat_from_angle_axis, quat_mul

from .dice_box_env_cfg import BOX_CENTER, BOX_RELEASE_TCP_HEIGHT, BOX_SIZE, DIE_SIZE, MAT_SIZE

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

GRIPPER_CLOSED = math.radians(-10.0)
"""Gripper target when grasping: the model's lower limit (real values below it are clamped to it as well)."""


@dataclass
class PickPlaceTiming:
    """Duration [s] of each phase."""

    rest: float = 0.5
    to_ready: float = 2.0
    to_above_die: float = 2.0
    descend: float = 1.5
    close: float = 1.0
    lift: float = 1.5
    to_above_box: float = 2.5
    hold_above_box: float = 0.5
    open: float = 1.0
    to_rest: float = 2.5
    settle: float = 1.0

    def phases(self) -> list[tuple[str, float]]:
        return [(name, getattr(self, name)) for name in self.__dataclass_fields__]


@dataclass
class PickPlaceCfg:
    """Waypoints and gripper targets."""

    timing: PickPlaceTiming = field(default_factory=PickPlaceTiming)
    gripper_open: float = math.radians(45.0)
    """Gripper target while approaching and releasing [rad]."""
    gripper_closed: float = GRIPPER_CLOSED
    hover_height: float = 0.08
    """Tool point height above the die center before descending [m]."""
    grasp_offset: float = 0.002
    """Tool point height relative to the die center when closing [m].

    The tool point sits about 6 mm above the jaw tips. At 2 mm the closed tips are 4 to 5 mm below the die
    center, so the jaws hold about three quarters of the die's height, and the open moving jaw stays about
    2 mm above the mat (it touches the mat at 0 mm). 16 of 16 dice were grasped at 2 mm on 2026-12-10.
    """
    grasp_lateral: float = -0.0175
    """Tool point shift from the die center along the jaw closing direction when closing [m].

    The tool point (``gripperframe``) is not midway between the open jaws. Shifts of -10 to -25 mm all grasped
    16 of 16 dice on 2026-12-10; this is the middle of that range.
    """
    lift_height: float = BOX_RELEASE_TCP_HEIGHT
    """Tool point height after lifting [m] (same as the release height)."""
    release_height: float = BOX_RELEASE_TCP_HEIGHT
    """Tool point height when opening above the box [m]: 10 cm above the mat."""
    ready_pos: tuple[float, float, float] = (0.19, 0.0, BOX_RELEASE_TCP_HEIGHT)
    """Tool point position of the ready pose, reached in joint space from rest."""
    transport_orientation_weight: float = 0.1
    """Weight of the tool-down and jaw-yaw errors while carrying the die to the box and releasing it."""
    grasp_quat: tuple[float, float, float, float] | None = None
    """Gripper body orientation (x, y, z, w; env frame) at the grasp, or None for tool down.

    It is the orientation for a die with yaw 0 straight ahead of the robot. For a die elsewhere, it is turned about
    the vertical by the die's bearing from the robot base (so that the tilt stays in the arm's plane), then about the
    tool axis so that the jaws line up with the die faces again.
    """
    release_quat: tuple[float, float, float, float] | None = None
    """Gripper body orientation (x, y, z, w; env frame) above the box. Used only together with :attr:`grasp_quat`."""
    side_grasp_region: tuple[float, float] | None = None
    """Dice with x below the first value and |y| below the second (env frame, shoulder_pan axis at the origin, [m])
    are grasped side on, or None.

    Side on: the jaws are turned a further :attr:`side_grasp_turn` about the tool axis, so they still line up with
    the die faces. Near the robot base (marker p1) the real arm is taught side on, as the leader's larger jaws do not
    fit there upright. Used only together with :attr:`grasp_quat`.
    """
    side_grasp_turn: float = -math.pi / 2
    """Extra turn of the jaws about the tool axis for a side-on grasp [rad]; negative keeps the wrist camera mount
    away from the shoulder (the clearance check gave 78 mm for -80 deg of wrist_roll and 7 to 19 mm for +80)."""
    gripper_open_side: float | None = None
    """Gripper target while approaching a die grasped side on [rad]; None uses :attr:`gripper_open`."""
    damping: float = 0.05
    max_joint_step: float = 0.1


def smoothstep(s: torch.Tensor) -> torch.Tensor:
    s = s.clamp(0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def wrap_quarter_turn(angle: torch.Tensor) -> torch.Tensor:
    """Wrap angles into [-pi/4, pi/4) (the die looks the same every 90 deg about the vertical)."""
    return torch.remainder(angle + math.pi / 4, math.pi / 2) - math.pi / 4


class DiceBoxPickPlace:
    """Timed scripted policy for all environments of :class:`SO101DiceBoxEnvCfg` (absolute joint actions)."""

    def __init__(self, env: ManagerBasedRLEnv, cfg: PickPlaceCfg | None = None):
        self.env = env
        self.cfg = cfg or PickPlaceCfg()
        self.robot = env.scene["robot"]
        self.die = env.scene["die"]
        self.device = env.device
        self.dt = env.step_dt
        self.num_envs = env.num_envs

        self.gripper_body = self.robot.body_names.index("gripper")
        self.jaw_body = self.robot.body_names.index("moving_jaw_so101_v1")
        self.jacobian_body = self.gripper_body - 1 if self.robot.is_fixed_base else self.gripper_body
        self.arm_ids = [self.robot.joint_names.index(n) for n in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")]
        self.gripper_id = self.robot.joint_names.index("gripper")
        self.tcp_local = torch.tensor(self._tcp_offset(), device=self.device)
        self.down = torch.tensor([0.0, 0.0, -1.0], device=self.device)

        self.phase_names = [name for name, _ in self.cfg.timing.phases()]
        ends = torch.cumsum(torch.tensor([d for _, d in self.cfg.timing.phases()]), 0)
        self.phase_end_steps = torch.round(ends / self.dt).long().to(self.device)
        self.total_steps = int(self.phase_end_steps[-1])
        self.q_ready: torch.Tensor | None = None
        self.reset()

    def _tcp_offset(self) -> list[float]:
        from pxr import UsdGeom

        import omni.usd

        stage = omni.usd.get_context().get_stage()
        prim = stage.GetPrimAtPath("/World/envs/env_0/Robot/gripper/gripperframe")
        return list(UsdGeom.Xformable(prim).GetLocalTransformation().ExtractTranslation())

    # state -------------------------------------------------------------------------------------------------

    def reset(self):
        self.step_count = 0
        self.rest_q = self.robot.data.default_joint_pos.torch[:, self.arm_ids].clone()
        self.seg_start_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self.seg_start_q = self.rest_q.clone()
        self.q_cmd = self.rest_q.clone()
        self.target_yaw = torch.zeros(self.num_envs, device=self.device)
        self.die_target = torch.zeros(self.num_envs, 3, device=self.device)
        self.open_now = torch.full((self.num_envs,), self.cfg.gripper_open, device=self.device)
        self.side_grasp = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.goal_quat: torch.Tensor | None = None
        self.seg_start_quat: torch.Tensor | None = None
        self.seg_goal_quat: torch.Tensor | None = None
        self.phase = -1
        self.log: dict[str, torch.Tensor] = {}

    def tcp_state(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tool point position (env frame), tool axis and jaw closing direction (world)."""
        pose = self.robot.data.body_link_pose_w.torch[:, self.gripper_body]
        quat = pose[:, 3:7]
        lever = quat_apply(quat, self.tcp_local.expand(self.num_envs, 3))
        pos = lever + pose[:, :3] - self.env.scene.env_origins
        # tool axis = wrist_roll axis (pointing toward the jaws), so that turning the jaws keeps the tool vertical
        axis = self.robot.data.body_link_jacobian_w.torch[:, self.jacobian_body, 3:6, self.arm_ids[4]]
        axis = axis * torch.sign((axis * lever).sum(-1, keepdim=True))
        axis = axis / axis.norm(dim=-1, keepdim=True)
        # the jaw swings about the gripper joint axis, so it closes along (joint axis x tool axis)
        jaw_jac_body = self.jaw_body - 1 if self.robot.is_fixed_base else self.jaw_body
        joint_axis = self.robot.data.body_link_jacobian_w.torch[:, jaw_jac_body, 3:6, self.gripper_id]
        jaw = torch.linalg.cross(joint_axis, axis, dim=-1)
        return pos, axis, jaw / jaw.norm(dim=-1, keepdim=True)

    def die_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Die center (env frame) and yaw [rad]."""
        pos = self.die.data.root_pos_w.torch - self.env.scene.env_origins
        x, y, z, w = self.die.data.root_quat_w.torch.unbind(-1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return pos, yaw

    # control -----------------------------------------------------------------------------------------------

    def ik_step(self, goal_pos: torch.Tensor, goal_yaw: torch.Tensor, orientation_weight: float = 1.0) -> torch.Tensor:
        """One damped least-squares step toward the tool point goal, tool axis down, jaws at ``goal_yaw``.

        A small ``orientation_weight`` lets the tool tilt when the goal cannot be reached with it vertical. While
        :attr:`goal_quat` is set, the whole gripper orientation follows it instead of tool down and ``goal_yaw``.
        """
        pos, axis, jaw = self.tcp_state()
        jac = self.robot.data.body_link_jacobian_w.torch[:, self.jacobian_body][:, :, self.arm_ids].clone()
        pose = self.robot.data.body_link_pose_w.torch[:, self.gripper_body]
        lever = quat_apply(pose[:, 3:7], self.tcp_local.expand(self.num_envs, 3))
        jac[:, :3] += torch.linalg.cross(jac[:, 3:], lever[:, :, None].expand_as(jac[:, 3:]), dim=1)
        if self.goal_quat is not None:
            ang_err = quat_box_minus(self.goal_quat, pose[:, 3:7])
        else:
            yaw_err = wrap_quarter_turn(goal_yaw - torch.atan2(jaw[:, 1], jaw[:, 0]))
            ang_err = torch.linalg.cross(axis, self.down.expand_as(axis), dim=-1)
            ang_err[:, 2] += yaw_err
        err = torch.cat([goal_pos - pos, orientation_weight * ang_err], dim=-1)
        jac[:, 3:] *= orientation_weight
        lam2 = self.cfg.damping**2 * torch.eye(6, device=self.device)
        dq = (jac.transpose(1, 2) @ torch.linalg.solve(jac @ jac.transpose(1, 2) + lam2, err[:, :, None]))[..., 0]
        # integrate on the command, not the measured angles, so the PD sag under gravity is taken out
        self.q_cmd = self.q_cmd + dq.clamp(-self.cfg.max_joint_step, self.cfg.max_joint_step)
        limits = self.robot.data.soft_joint_pos_limits.torch[:, self.arm_ids]
        self.q_cmd = torch.maximum(torch.minimum(self.q_cmd, limits[..., 1]), limits[..., 0])
        return self.q_cmd

    def solve_ready(self, iterations: int = 200) -> torch.Tensor:
        """Joint angles of the ready pose, solved by stepping the simulation (call before the first episode)."""
        goal = torch.tensor(self.cfg.ready_pos, device=self.device).expand(self.num_envs, 3)
        action = torch.zeros(self.num_envs, 6, device=self.device)
        action[:, self.gripper_id] = self.cfg.gripper_open
        self.q_cmd = self.robot.data.joint_pos.torch[:, self.arm_ids].clone()
        for _ in range(iterations):
            action[:, self.arm_ids] = self.ik_step(goal, torch.zeros(self.num_envs, device=self.device))
            self.env.step(action)
        self.q_ready = self.q_cmd.mean(0, keepdim=True).clone()
        return self.q_ready

    def _phase_of(self, step: int) -> tuple[int, float]:
        idx = int(torch.searchsorted(self.phase_end_steps, torch.tensor(step, device=self.device), right=True))
        idx = min(idx, len(self.phase_names) - 1)
        start = 0 if idx == 0 else int(self.phase_end_steps[idx - 1])
        length = max(int(self.phase_end_steps[idx]) - start, 1)
        return idx, (step - start) / length

    def act(self) -> torch.Tensor:
        """Joint position targets for the current step; call once per ``env.step``."""
        idx, s = self._phase_of(self.step_count)
        name = self.phase_names[idx]
        if idx != self.phase:
            self._enter(name)
            self.phase = idx
        a = smoothstep(torch.tensor(s, device=self.device))
        action = torch.zeros(self.num_envs, 6, device=self.device)
        grip = self.open_now
        cfg = self.cfg
        if name == "rest":
            self.q_cmd = self.rest_q.clone()
            action[:, self.arm_ids] = self.q_cmd
            grip = cfg.gripper_closed
        elif name == "to_ready":
            self.q_cmd = self.seg_start_q + a * (self.q_ready - self.seg_start_q)
            action[:, self.arm_ids] = self.q_cmd
            grip = cfg.gripper_closed + a.item() * (self.open_now - cfg.gripper_closed)
        elif name in ("to_above_die", "descend", "lift", "to_above_box"):
            goal = self.seg_start_pos + a * (self.seg_goal_pos - self.seg_start_pos)
            weight = cfg.transport_orientation_weight if name == "to_above_box" else 1.0
            if self.seg_goal_quat is not None:
                # turn from the start orientation toward the goal orientation along with the position
                rot = quat_box_minus(self.seg_goal_quat, self.seg_start_quat)
                angle = rot.norm(dim=-1)
                axis = rot / angle.clamp(min=1e-9)[:, None]
                self.goal_quat = quat_mul(quat_from_angle_axis(a * angle, axis), self.seg_start_quat)
                weight = 1.0
            action[:, self.arm_ids] = self.ik_step(goal, self.target_yaw, weight)
            if name in ("lift", "to_above_box"):
                grip = cfg.gripper_closed
        elif name == "close":
            action[:, self.arm_ids] = self.ik_step(self.seg_goal_pos, self.target_yaw)
            grip = self.open_now + a.item() * (cfg.gripper_closed - self.open_now)
        elif name == "hold_above_box":
            weight = 1.0 if self.goal_quat is not None else cfg.transport_orientation_weight
            action[:, self.arm_ids] = self.ik_step(self.seg_goal_pos, self.target_yaw, weight)
            grip = cfg.gripper_closed
        elif name == "open":
            weight = 1.0 if self.goal_quat is not None else cfg.transport_orientation_weight
            action[:, self.arm_ids] = self.ik_step(self.seg_goal_pos, self.target_yaw, weight)
            grip = cfg.gripper_closed + a.item() * (self.open_now - cfg.gripper_closed)
        elif name in ("to_rest", "settle"):
            self.q_cmd = self.seg_start_q + a * (self.rest_q - self.seg_start_q)
            if name == "settle":
                self.q_cmd = self.rest_q.clone()
            action[:, self.arm_ids] = self.q_cmd
            grip = self.open_now if name == "to_rest" else cfg.gripper_closed
        action[:, self.gripper_id] = grip
        self.step_count += 1
        return action

    def _enter(self, name: str):
        """Fix the start and goal of the segment that begins now, and log what the evaluation needs."""
        pos, _, _ = self.tcp_state()
        die_pos, die_yaw = self.die_state()
        self.seg_start_pos = pos.clone()
        self.seg_start_q = self.q_cmd.clone()
        quat_now = self.robot.data.body_link_pose_w.torch[:, self.gripper_body, 3:7].clone()
        self.seg_start_quat = quat_now if self.goal_quat is None else self.goal_quat.clone()
        self.seg_goal_quat = None
        if name in ("to_rest", "settle", "rest", "to_ready"):
            self.goal_quat = None
        box = torch.tensor([BOX_CENTER[0], BOX_CENTER[1]], device=self.device).expand(self.num_envs, 2)
        if name == "to_above_die":
            # jaw closing direction once lined up with the die; the shift is applied above the die already so that
            # the descent is vertical and the jaws do not land on the die
            _, _, jaw = self.tcp_state()
            if self.cfg.grasp_quat is not None:
                # turn the given orientation with the arm toward the die, then about the tool axis back to the die faces
                z = torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(self.num_envs, 3)
                base = torch.tensor(self.cfg.grasp_quat, device=self.device).expand(self.num_envs, 4)
                root = self.robot.data.root_pos_w.torch - self.env.scene.env_origins
                bearing = torch.atan2(die_pos[:, 1] - root[:, 1], die_pos[:, 0] - root[:, 0])
                turned = quat_mul(quat_from_angle_axis(bearing, z), base)
                _, axis_now, _ = self.tcp_state()
                tool_axis = quat_apply_inverse(quat_now, axis_now)  # points toward the jaws (down)
                # a turn by -a about the downward tool axis turns the jaws by +a about the vertical
                spin_angle = -wrap_quarter_turn(die_yaw - bearing)
                if self.cfg.side_grasp_region is not None:
                    rel = die_pos[:, :2]  # env frame: the shoulder_pan axis is at the origin
                    x_max, y_max = self.cfg.side_grasp_region
                    self.side_grasp = (rel[:, 0] < x_max) & (rel[:, 1].abs() < y_max)
                    # this spin turns wrist_roll the other way (checked in simulation on 2026-12-13: adding -90 deg
                    # here gave wrist_roll +90), so subtract side_grasp_turn to turn wrist_roll by it
                    spin_angle = spin_angle - torch.where(self.side_grasp, self.cfg.side_grasp_turn, 0.0)
                    if self.cfg.gripper_open_side is not None:
                        self.open_now = torch.where(self.side_grasp, self.cfg.gripper_open_side, self.cfg.gripper_open)
                spin = quat_from_angle_axis(spin_angle, tool_axis)
                self.grasp_goal_quat = quat_mul(turned, spin)
                self.seg_goal_quat = self.grasp_goal_quat
                # the jaw closing direction is fixed in the gripper body: take it at the grasp orientation
                jaw = quat_apply(self.grasp_goal_quat, quat_apply_inverse(quat_now, jaw))
            jaw_yaw = torch.atan2(jaw[:, 1], jaw[:, 0])
            aligned = jaw_yaw + wrap_quarter_turn(die_yaw - jaw_yaw)
            shift = self.cfg.grasp_lateral * torch.stack([aligned.cos(), aligned.sin(), torch.zeros_like(aligned)], -1)
            self.die_target = die_pos + shift
            self.target_yaw = die_yaw.clone()
            self.seg_goal_pos = self.die_target + torch.tensor([0.0, 0.0, self.cfg.hover_height], device=self.device)
        elif name == "descend":
            self.seg_goal_pos = self.die_target + torch.tensor([0.0, 0.0, self.cfg.grasp_offset], device=self.device)
        elif name == "close":
            self.log["tcp_err_at_grasp"] = (pos - self.seg_goal_pos).norm(dim=-1)
            _, axis, jaw = self.tcp_state()
            self.log["tilt_at_grasp_deg"] = torch.rad2deg(torch.acos((-axis[:, 2]).clamp(-1, 1)))
            self.log["yaw_err_at_grasp_deg"] = torch.rad2deg(wrap_quarter_turn(self.target_yaw - torch.atan2(jaw[:, 1], jaw[:, 0])))
            self.log["die_in_tcp"] = die_pos - pos
            jaw_h = jaw.clone()
            jaw_h[:, 2] = 0.0
            jaw_h = jaw_h / jaw_h.norm(dim=-1, keepdim=True)
            self.log["die_along_jaw"] = ((die_pos - pos) * jaw_h).sum(-1)
        elif name == "lift":
            self.seg_goal_pos = pos.clone()
            self.seg_goal_pos[:, 2] = self.cfg.lift_height
        elif name == "to_above_box":
            self.log["die_z_after_lift"] = die_pos[:, 2].clone()
            if self.cfg.grasp_quat is not None and self.cfg.release_quat is not None:
                self.seg_goal_quat = torch.tensor(self.cfg.release_quat, device=self.device).expand(self.num_envs, 4)
            self.seg_goal_pos = torch.cat([box, torch.full((self.num_envs, 1), self.cfg.release_height, device=self.device)], -1)
        elif name == "open":
            self.log["die_tcp_dist_at_release"] = (die_pos - pos).norm(dim=-1)
            self.log["tcp_err_at_release"] = (pos - self.seg_goal_pos).norm(dim=-1)
            self.log["tcp_at_release"] = pos.clone()
            _, axis, _ = self.tcp_state()
            self.log["tilt_at_release_deg"] = torch.rad2deg(torch.acos((-axis[:, 2]).clamp(-1, 1)))


def die_in_box(env: ManagerBasedRLEnv, margin: float = 0.0) -> torch.Tensor:
    """Success: the die center is inside the box's inner walls, below the rim, and the die is at rest.

    The die (1.6 cm) fits inside the inner walls when its center is at most (inner half width - margin) from the
    box center in x and y. Below the rim means the center is lower than the rim top. At rest means a speed below
    2 cm/s.
    """
    die = env.scene["die"]
    pos = die.data.root_pos_w.torch - env.scene.env_origins
    inner_half = 0.5 * BOX_SIZE[0] - 0.002
    dx = (pos[:, 0] - BOX_CENTER[0]).abs()
    dy = (pos[:, 1] - BOX_CENTER[1]).abs()
    rim_top = MAT_SIZE[2] + BOX_SIZE[2]
    inside = (dx < inner_half - margin) & (dy < inner_half - margin) & (pos[:, 2] < rim_top)
    at_rest = die.data.root_lin_vel_w.torch.norm(dim=-1) < 0.02
    return inside & at_rest & (pos[:, 2] > MAT_SIZE[2] - 0.5 * DIE_SIZE)
