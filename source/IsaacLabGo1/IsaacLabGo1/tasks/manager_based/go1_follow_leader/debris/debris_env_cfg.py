"""Env Go1-Follow-Debris : suivre le secouriste dans des débris (stage 2).

Étape 7a : terrain de débris + leader qui suit le parcours de sa dalle (grimpe, se baisse, passe de profil).
Étape 7b : la caméra ne voit l'humain que dans son champ (90°, 8 m) et sans obstacle entre les deux ;
la carte de hauteur de la politique est masquée là où la caméra ne voit pas, et une carte du plafond s'ajoute.
  politique : 528 - 289 + 289 (carte masquée) + 289 (masque) + 289 (plafond) = 1106
  critique  : 545 + 289 (plafond complet) = 834
La politique du stage 1 (528) ne peut donc plus tourner ici.
Étape 8a : Go1FollowDebrisTeacherEnvCfg, le PROFESSEUR. Il voit tout (critique + boussole du plus court chemin)
et il est récompensé sur le retard le long du chemin (voir mdp/debris_rewards.py) :
  politique = critique = 834 + 4 (boussole) = 838
Étape 8b : Go1FollowDebrisStudentEnvCfg, l'ÉLÈVE. Mêmes récompenses et fins d'épisode que le professeur, mais :
  policy  : ce que voit le robot (1106), comme Go1-Follow-Debris ;
  teacher : les entrées du professeur (838), dans le même ordre que pendant son entraînement ;
  aux     : vrai état du leader dans le repère du robot (16), cible de la tête auxiliaire ;
  retard de perception porté à 1-3 pas (100-300 ms), plus proche des Jetson Nano.
Point 2 (décider près des limites) : ...RiskTeacher / ...RiskStudent. Des franchissements en ZONE GRISE
(gray_prob, voir scenarios.py) que l'humain passe et que le robot réussit avec une probabilité mesurée p.
Le professeur reçoit en plus ``risk`` (6) : p, distance, surcoût du détour, boussole du détour.
  professeur : 838 + 6 = 844 ; l'élève ne change pas (1106) : il doit juger l'obstacle sur sa carte.
"""

import copy


from isaaclab.assets import AssetBaseCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from isaaclab.utils import configclass

from .. import mdp
from ..capability.terrains import StaticBoxesCfg
from ..follow_leader_env_cfg import Go1FollowLeaderEnvCfg, ObservationsCfg
from .terrain import DEBRIS_SEED, make_debris_terrain_cfg, overhead_boxes_world

DEBRIS_ROWS = 10    # rangées = difficulté
DEBRIS_COLS = 20    # colonnes = scénarios différents


@configclass
class Go1FollowDebrisEnvCfg(Go1FollowLeaderEnvCfg):
    gray_prob: float = 0.0       # zone grise (point 2) : part des franchissements à la difficulté max

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 40.0                 # parcours de ~15 m avec deux obstacles
        # départ au début de la dalle, tourné vers +x (petite variation)
        self.events.reset_base.params["pose_range"] = {"x": (-0.2, 0.2), "y": (-0.3, 0.3), "yaw": (-0.3, 0.3)}
        # leader perdu : plus tolérant (il disparaît derrière les murs pendant les détours)
        self.terminations.leader_lost.params["max_dist"] = 8.0
        self._setup_debris(DEBRIS_ROWS, DEBRIS_COLS)
        self._setup_camera()

    def _setup_camera(self):
        """Étape 7b : champ de vue, occlusion, carte masquée et carte du plafond."""
        perc = self.commands.leader_perception
        perc.fov_deg = 90.0
        perc.max_range = 8.0
        perc.occlusion = True
        perc.map_sensor_name = "height_map"
        pol, cri = self.observations.policy, self.observations.critic
        pol.height_map = ObsTerm(func=mdp.local_height_map_masked, noise=Unoise(n_min=-0.05, n_max=0.05))  # (n, 289)
        pol.height_map_mask = ObsTerm(func=mdp.height_map_visibility)                                    # (n, 289)
        pol.ceiling_map = ObsTerm(
            func=mdp.local_ceiling_map, params={"perception_name": "leader_perception"},
            noise=Unoise(n_min=-0.03, n_max=0.03),
        )                                                                                                 # (n, 289)
        cri.ceiling_map = ObsTerm(func=mdp.local_ceiling_map)                                            # (n, 289)

    def _setup_debris(self, rows: int, cols: int):
        """Terrain, objets en hauteur et leader : les trois lisent la même table de scénarios."""
        g = self.gray_prob
        self.scene.terrain.terrain_generator = make_debris_terrain_cfg(rows, cols, DEBRIS_SEED, g)
        self.scene.terrain.max_init_terrain_level = 1 if self.curriculum.terrain_levels is not None else None
        self.scene.obstacles = AssetBaseCfg(
            prim_path="/World/overhead",
            spawn=StaticBoxesCfg(boxes=overhead_boxes_world(rows, cols, DEBRIS_SEED, g), color=(0.75, 0.35, 0.15)),
            collision_group=-1,
        )
        self.commands.leader = mdp.LeaderRouteCommandCfg(
            asset_name="robot", rows=rows, cols=cols, layout_seed=DEBRIS_SEED, gray_prob=g, debug_vis=True
        )
        # plus court chemin et retard (récompenses, professeur, évaluation) ; mis à jour après le leader
        self.commands.nav = mdp.DebrisNavCommandCfg(
            asset_name="robot", rows=rows, cols=cols, layout_seed=DEBRIS_SEED, gray_prob=g, debug_vis=True
        )

    def _apply_play(self):
        """Petite scène sans bruit, sans curriculum ni poussée, robots sur toutes les difficultés."""
        self.scene.num_envs = 40
        self.observations.policy.enable_corruption = False
        self.actions.pre_trained_policy_action.low_level_observations.enable_corruption = False
        self.scene.height_map.debug_vis = True
        self.curriculum.terrain_levels = None
        self.events.base_external_force_torque = None
        self.events.push_robot = None
        # petite grille : 4 difficultés x 10 scénarios
        self._setup_debris(4, 10)
        self.scene.terrain.max_init_terrain_level = None


@configclass
class Go1FollowDebrisEnvCfg_PLAY(Go1FollowDebrisEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self._apply_play()


@configclass
class Go1FollowDebrisTeacherEnvCfg(Go1FollowDebrisEnvCfg):
    """Professeur (étape 8a) : observations privilégiées, récompense sur le retard le long du chemin."""

    def __post_init__(self):
        super().__post_init__()
        obs = self.observations
        # la politique voit tout ce que voit la critique, plus la boussole
        obs.policy = copy.deepcopy(obs.critic)
        obs.policy.nav = ObsTerm(func=mdp.generated_commands, params={"command_name": "nav"})   # (n, 4)
        obs.critic.nav = ObsTerm(func=mdp.generated_commands, params={"command_name": "nav"})   # (n, 4)

        rew = self.rewards
        rew.follow_distance = None             # ligne droite : pousse contre les murs
        rew.trail_following = None             # passer où l'humain passe : faux sur un obstacle non suivable
        rew.lag_tracking = RewTerm(func=mdp.lag_tracking, weight=1.5, params={"lag_min": 1.0, "lag_max": 2.5, "std": 1.0})
        rew.path_progress = RewTerm(func=mdp.PathProgress, weight=0.5, params={"lag_min": 1.0, "max_speed": 1.0})
        rew.face_leader.weight = 0.2           # regarder l'humain aide l'élève (il ne le voit que dans son champ)

        self.terminations.leader_lost = None
        self.terminations.lag_exceeded = DoneTerm(func=mdp.lag_exceeded, params={"max_lag": 6.0})
        if self.curriculum.terrain_levels is not None:
            self.curriculum.terrain_levels = CurrTerm(
                func=mdp.terrain_levels_debris, params={"up_mean_lag": 2.5, "down_mean_lag": 4.0}
            )


@configclass
class Go1FollowDebrisTeacherEnvCfg_PLAY(Go1FollowDebrisTeacherEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self._apply_play()


@configclass
class AuxCfg(ObsGroup):
    """Cible de la tête auxiliaire de l'élève : où est VRAIMENT l'humain (même s'il est caché)."""

    leader_true = ObsTerm(func=mdp.leader_true_state)        # (n, 16) keypoints (12), cap relatif (2), vitesse (2)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class Go1FollowDebrisStudentEnvCfg(Go1FollowDebrisTeacherEnvCfg):
    """Élève (étape 8b) : imite le professeur (DAgger) avec seulement les observations du robot."""

    def __post_init__(self):
        super().__post_init__()
        obs = self.observations
        obs.teacher = obs.policy                     # (n, 838) entrées du professeur, inchangées
        obs.policy = ObservationsCfg.PolicyCfg()     # (n, 528) politique du stage 1...
        self._setup_camera()                         # ... + carte masquée, masque, plafond -> (n, 1106)
        obs.aux = AuxCfg()                           # (n, 16)
        self.commands.leader_perception.latency_steps_range = (1, 3)                              # 100-300 ms


@configclass
class Go1FollowDebrisStudentEnvCfg_PLAY(Go1FollowDebrisStudentEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self._apply_play()


"""
Point 2 : décider près des limites (zone grise).
"""

RISK_GRAY_PROB = 0.5        # à la difficulté max, la moitié des franchissements est en zone grise
RISK_MAX_LAG = 5.0          # m : un long détour (4-8 m en plus) peut faire perdre l'humain -> tenter devient utile


def _add_risk_obs(group):
    group.risk = ObsTerm(func=mdp.nav_risk, params={"command_name": "nav"})   # (n, 6), ajouté À LA FIN (844)


@configclass
class Go1FollowDebrisRiskTeacherEnvCfg(Go1FollowDebrisTeacherEnvCfg):
    """Professeur du point 2 : il voit la probabilité mesurée de réussir l'obstacle et le coût du détour."""

    gray_prob: float = RISK_GRAY_PROB

    def __post_init__(self):
        super().__post_init__()
        _add_risk_obs(self.observations.policy)
        _add_risk_obs(self.observations.critic)
        self.terminations.lag_exceeded.params["max_lag"] = RISK_MAX_LAG


@configclass
class Go1FollowDebrisRiskTeacherEnvCfg_PLAY(Go1FollowDebrisRiskTeacherEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self._apply_play()


@configclass
class Go1FollowDebrisRiskStudentEnvCfg(Go1FollowDebrisStudentEnvCfg):
    """Élève du point 2 : mêmes entrées que l'élève (1106), imite le professeur du point 2 (844)."""

    gray_prob: float = RISK_GRAY_PROB

    def __post_init__(self):
        super().__post_init__()
        _add_risk_obs(self.observations.teacher)          # le professeur du point 2 attend 844 entrées
        _add_risk_obs(self.observations.critic)
        self.terminations.lag_exceeded.params["max_lag"] = RISK_MAX_LAG


@configclass
class Go1FollowDebrisRiskStudentEnvCfg_PLAY(Go1FollowDebrisRiskStudentEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self._apply_play()
