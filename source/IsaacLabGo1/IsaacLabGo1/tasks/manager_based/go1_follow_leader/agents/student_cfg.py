"""Réglages de la distillation de l'élève (étape 8b), lus par scripts/distill_student.py."""

from isaaclab.utils import configclass


@configclass
class Go1StudentDistillCfg:
    experiment_name: str = "go1_follow_debris_student"
    # professeur évalué le 14 nov. : 94 % d'épisodes réussis
    teacher_experiment: str = "go1_follow_debris_teacher"
    teacher_run: str = "2026-11-14_14-47-39"
    teacher_checkpoint: str = "model_1000.pt"

    num_steps_per_env: int = 24          # 2.4 s par rollout, comme le PPO ; c'est aussi la longueur du BPTT
    max_iterations: int = 600
    save_interval: int = 50
    seed: int = 42

    # réseau
    rnn_hidden: int = 256                # LSTM 1 couche
    actor_hidden: list = [256, 128]
    aux_hidden: list = [128]

    # apprentissage
    learning_rate: float = 5.0e-4
    num_learning_epochs: int = 2
    num_mini_batches: int = 4            # découpage par robots (les séquences restent entières)
    aux_coef: float = 0.2                # poids de la tête auxiliaire (cibles normalisées)
    max_grad_norm: float = 1.0

    # DAgger : au début le professeur conduit (états propres), puis l'élève conduit seul
    beta_start: float = 1.0              # part des robots conduits par le professeur à l'itération 0
    beta_decay_iters: int = 100          # 0 à partir de cette itération


@configclass
class Go1RiskStudentDistillCfg(Go1StudentDistillCfg):
    """Point 2 : élève distillé du professeur qui décide près des limites (dernier run, dernier modèle par défaut)."""

    experiment_name: str = "go1_follow_debris_risk_student"
    teacher_experiment: str = "go1_follow_debris_risk_teacher"
    teacher_run: str = ".*"
    teacher_checkpoint: str = "model_.*.pt"
