# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""SO-101 reach environment (position only).

Ported from isaac_so_arm101 v1.2.0 (Isaac Lab 2.3) to Isaac Lab 3.0, using the official
SO-101 asset shipped with Isaac Lab 3.0 (:obj:`isaaclab_assets.robots.so101.SO101_CFG`).
"""

import gymnasium as gym

from . import agents

gym.register(
    id="IsaacContrib-Reach-SO101",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:SO101ReachEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:SO101ReachPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
