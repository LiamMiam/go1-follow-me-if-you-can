# Débris (stage 2) : scénarios, terrain, env Go1-Follow-Debris.
# Pas d'import de l'env ici : mdp/ importe debris.scenarios, il ne faut pas de boucle d'imports.

import gymnasium as gym

gym.register(
    id="Go1-Follow-Debris-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.debris_env_cfg:Go1FollowDebrisEnvCfg",
        # étape 7a : même runner que le stage 1 (permet de lancer la politique du stage 1 ici). Étape 8 : le sien.
        "rsl_rl_cfg_entry_point": "IsaacLabGo1.tasks.manager_based.go1_follow_leader.agents.rsl_rl_ppo_cfg:Go1FollowLeaderPPORunnerCfg",
    },
)

gym.register(
    id="Go1-Follow-Debris-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.debris_env_cfg:Go1FollowDebrisEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": "IsaacLabGo1.tasks.manager_based.go1_follow_leader.agents.rsl_rl_ppo_cfg:Go1FollowLeaderPPORunnerCfg",
    },
)

# étape 8a : professeur privilégié
gym.register(
    id="Go1-Follow-Debris-Teacher-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.debris_env_cfg:Go1FollowDebrisTeacherEnvCfg",
        "rsl_rl_cfg_entry_point": "IsaacLabGo1.tasks.manager_based.go1_follow_leader.agents.rsl_rl_ppo_cfg:Go1FollowDebrisTeacherPPORunnerCfg",
    },
)

gym.register(
    id="Go1-Follow-Debris-Teacher-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.debris_env_cfg:Go1FollowDebrisTeacherEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": "IsaacLabGo1.tasks.manager_based.go1_follow_leader.agents.rsl_rl_ppo_cfg:Go1FollowDebrisTeacherPPORunnerCfg",
    },
)

# étape 8b : élève (LSTM distillé du professeur) ; entraîné par scripts/distill_student.py
_STUDENT_CFG = "IsaacLabGo1.tasks.manager_based.go1_follow_leader.agents.student_cfg:Go1StudentDistillCfg"

gym.register(
    id="Go1-Follow-Debris-Student-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.debris_env_cfg:Go1FollowDebrisStudentEnvCfg",
        "student_cfg_entry_point": _STUDENT_CFG,
    },
)

gym.register(
    id="Go1-Follow-Debris-Student-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.debris_env_cfg:Go1FollowDebrisStudentEnvCfg_PLAY",
        "student_cfg_entry_point": _STUDENT_CFG,
    },
)

# point 2 : décider près des limites (zone grise)
_RISK_PPO = "IsaacLabGo1.tasks.manager_based.go1_follow_leader.agents.rsl_rl_ppo_cfg:Go1FollowDebrisRiskTeacherPPORunnerCfg"
_RISK_STUDENT = "IsaacLabGo1.tasks.manager_based.go1_follow_leader.agents.student_cfg:Go1RiskStudentDistillCfg"

for _id, _cfg, _entry, _agent in [
    ("Go1-Follow-Debris-Risk-Teacher-v0", "Go1FollowDebrisRiskTeacherEnvCfg", "rsl_rl_cfg_entry_point", _RISK_PPO),
    ("Go1-Follow-Debris-Risk-Teacher-Play-v0", "Go1FollowDebrisRiskTeacherEnvCfg_PLAY", "rsl_rl_cfg_entry_point", _RISK_PPO),
    ("Go1-Follow-Debris-Risk-Student-v0", "Go1FollowDebrisRiskStudentEnvCfg", "student_cfg_entry_point", _RISK_STUDENT),
    ("Go1-Follow-Debris-Risk-Student-Play-v0", "Go1FollowDebrisRiskStudentEnvCfg_PLAY", "student_cfg_entry_point", _RISK_STUDENT),
]:
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}.debris_env_cfg:{_cfg}", _entry: _agent},
    )
