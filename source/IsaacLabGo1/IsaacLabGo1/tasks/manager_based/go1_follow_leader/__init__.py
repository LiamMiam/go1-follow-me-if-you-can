# Tâche hiérarchique : le Go1 suit un humain simulé sur terrain accidenté.
# Le haut niveau (PPO, 10 Hz) commande (vx, vy, wz, h) à la politique rough figée (50 Hz).

import gymnasium as gym

from . import agents

gym.register(
    id="Go1-Follow-Leader-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.follow_leader_env_cfg:Go1FollowLeaderEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go1FollowLeaderPPORunnerCfg",
    },
)

gym.register(
    id="Go1-Follow-Leader-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.follow_leader_env_cfg:Go1FollowLeaderEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:Go1FollowLeaderPPORunnerCfg",
    },
)
