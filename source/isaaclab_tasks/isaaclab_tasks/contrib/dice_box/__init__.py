# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""SO-101 dice-in-box environment.

A scene that reproduces a real SO-101 tabletop setup: a black mat, a 1.6 cm die and an open
box, seen by a wrist camera and a front camera. It is used to generate scripted
pick-and-place demonstrations for imitation learning.
"""

import gymnasium as gym

gym.register(
    id="IsaacContrib-DiceBox-SO101",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dice_box_env_cfg:SO101DiceBoxEnvCfg",
    },
)
