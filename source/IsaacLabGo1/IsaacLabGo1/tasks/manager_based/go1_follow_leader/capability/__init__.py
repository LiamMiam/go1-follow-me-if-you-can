# Env de mesure des capacités du Go1 (étape 6). Lancé par scripts/measure_go1_capabilities.py.

import gymnasium as gym

gym.register(
    id="Go1-Capability-Test-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.capability_env_cfg:Go1CapabilityEnvCfg"},
)
