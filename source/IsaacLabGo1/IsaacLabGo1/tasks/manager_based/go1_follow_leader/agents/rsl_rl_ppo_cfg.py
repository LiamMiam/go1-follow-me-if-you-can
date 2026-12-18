"""PPO du haut niveau (étape 5 : suivi sur terrain accidenté, leader toujours visible sauf trous de détection)."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class Go1FollowLeaderPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24          # 24 pas à 10 Hz = 2.4 s de rollout par env
    max_iterations = 1000           # le run du 2 nov. était déjà bon vers 450 it. ; 1000 pour la marge
    save_interval = 50
    experiment_name = "go1_follow_leader"
    # normalisation des observations : elles ont des échelles très différentes
    # (positions en m jusqu'à ~4, masques 0/1, cos/sin, carte de hauteur). Le normaliseur est exporté avec la politique.
    empirical_normalization = True
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.5,
        # plus large qu'avant : 528 entrées (politique) / 545 (critique) au lieu de 140
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class Go1FollowDebrisTeacherPPORunnerCfg(Go1FollowLeaderPPORunnerCfg):
    """Étape 8a : professeur privilégié dans les débris (838 entrées)."""

    experiment_name = "go1_follow_debris_teacher"
    max_iterations = 1500     # environ 3 à 4 fois le run du stage 1 ; regarder lag_tracking et terrain_levels


@configclass
class Go1FollowDebrisRiskTeacherPPORunnerCfg(Go1FollowDebrisTeacherPPORunnerCfg):
    """Point 2 : professeur qui décide près des limites (844 entrées).

    Démarre du professeur v2 élargi par scripts/expand_teacher_obs.py (les 6 nouvelles entrées à poids nuls).
    """

    experiment_name = "go1_follow_debris_risk_teacher"
    max_iterations = 500
