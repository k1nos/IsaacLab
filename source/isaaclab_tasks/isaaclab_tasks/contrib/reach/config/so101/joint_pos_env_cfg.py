# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""SO-101 reach configuration with joint position control (position tracking only).

Differences from the Isaac Lab 3.0 core reach task, chosen to match isaac_so_arm101 v1.2.0:

* Robot: official SO-101 asset. The USD physics variant is selected per backend
  (physx for PhysX, SysID physics for Newton), as in the official SO-101 tasks.
* Rewards: orientation weight 0 (5-DOF arm), extra tanh position reward, no success bonus,
  no action-magnitude penalty.
* Terminations: time-out only.
* Commands: target positions in the robot base frame, resampled every 5 s.

Control rate is 30 Hz in both versions (3.0 core: dt 1/120 x decimation 4; 2.3 repo: dt 1/60 x 2).
"""

import isaaclab.envs.mdp as mdp
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks.core.reach.reach_env_cfg import ReachEnvCfg, RewardsCfg
from isaaclab_tasks.utils import preset

from isaaclab_assets.robots.so101 import SO101_CFG  # isort: skip

# End-effector body. The official USD names it "gripper"; the isaac_so_arm101 URDF used "gripper_link".
EE_BODY = "gripper(_link)?"


@configclass
class SO101ReachRewardsCfg(RewardsCfg):
    """Core reach rewards plus the tanh position term used by isaac_so_arm101."""

    end_effector_position_tracking_fine_grained = RewTerm(
        func=mdp.position_command_error_tanh,
        weight=0.1,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=[EE_BODY]), "std": 0.1, "command_name": "ee_pose"},
    )
    success: RewTerm | None = None
    action_magnitude: RewTerm | None = None


@configclass
class SO101ReachEnvCfg(ReachEnvCfg):
    """SO-101 reach (position only) with joint position control."""

    rewards: SO101ReachRewardsCfg = SO101ReachRewardsCfg()

    def __post_init__(self):
        super().__post_init__()

        # robot: face +X (over the table), initial pose of isaac_so_arm101
        self.scene.robot = replace(
            SO101_CFG,
            prim_path="{ENV_REGEX_NS}/Robot",
            init_state=replace(
                SO101_CFG.init_state,
                # Lower the root by 3.008 cm so the base foot rests on the table top (z = 0),
                # the same mount correction as the official SO-101 cube-stack task.
                pos=(0.0, 0.0, -0.03008),
                rot=(0.0, 0.0, 2**-0.5, 2**-0.5),  # +90 deg about Z (xyzw)
                joint_pos={
                    "shoulder_pan": 0.0,
                    "shoulder_lift": 0.0,
                    "elbow_flex": 0.0,
                    "wrist_flex": 1.57,
                    "wrist_roll": 0.0,
                    "gripper": 0.0,
                },
            ),
            spawn=replace(
                SO101_CFG.spawn,
                variants={
                    "Robot": "robot",
                    "Sensor": "sensors",
                    "Physics": preset(default="physics", isaacsim_physx="physx", physx="physx", newton_mjwarp="physics"),
                },
            ),
        )
        # move the table so the robot base sits on it (table top at z = 0, spans x = -0.1 .. 0.8)
        self.scene.table.init_state.pos = (0.35, 0.0, -0.5)

        # commands: same target box as isaac_so_arm101 (robot base frame; forward is -Y in the base frame)
        self.commands.ee_pose.body_name = EE_BODY
        self.commands.ee_pose.resampling_time_range = (5.0, 5.0)
        self.commands.ee_pose.ranges.pos_x = (-0.1, 0.1)
        self.commands.ee_pose.ranges.pos_y = (-0.25, -0.1)
        self.commands.ee_pose.ranges.pos_z = (0.1, 0.3)
        self.commands.ee_pose.ranges.roll = (0.0, 0.0)
        self.commands.ee_pose.ranges.pitch = (0.0, 0.0)
        self.commands.ee_pose.ranges.yaw = (0.0, 0.0)

        # rewards
        self.rewards.end_effector_position_tracking.params["asset_cfg"].body_names = [EE_BODY]
        self.rewards.end_effector_orientation_tracking.params["asset_cfg"].body_names = [EE_BODY]
        self.rewards.end_effector_orientation_tracking.weight = 0.0

        # terminations: time-out only
        self.terminations.success = None

        # actions: all joints (incl. gripper), as in isaac_so_arm101
        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot", joint_names=[".*"], scale=0.5, use_default_offset=True
        )
