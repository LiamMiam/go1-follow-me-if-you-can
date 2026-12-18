"""Tâche hiérarchique Go1 follow-leader sur terrain accidenté.

Étape 2 : la hiérarchie. Le haut niveau envoie (vx, vy, wz, h) à la politique
de locomotion rough figée.
Étape 3 : le leader simulé (commande "leader"), qui marche sur le terrain, avec ses keypoints
(tête, bassin, pieds).
Étape 4 : la perception du leader (commande "leader_perception" : bruit, trous, retard, odométrie
qui dérive) et les observations du haut niveau (politique = perception, critique = vérité),
plus une carte de hauteur locale 4 m x 4 m.
Étape 5 : récompenses de suivi, fins d'épisode (chute, leader perdu) et curriculum de terrain.
"""

from pathlib import Path

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from ..go1_locomotion.rough_env_cfg import UnitreeGo1RoughEnvCfg
from ..go1_locomotion.velocity_env_cfg import EventCfg, MySceneCfg
from . import mdp

# Env d'entraînement du bas niveau : on lui prend scène, action et observations,
# pour être sûr que le bas niveau voit exactement ce qu'il a vu à l'entraînement.
LOW_LEVEL_ENV_CFG = UnitreeGo1RoughEnvCfg()

# Racine du dépôt IsaacLabGo1 (ce fichier est dans source/IsaacLabGo1/IsaacLabGo1/tasks/manager_based/go1_follow_leader/)
_REPO_ROOT = Path(__file__).resolve().parents[6]
LOW_LEVEL_POLICY_PATH = str(
    _REPO_ROOT / "logs" / "rsl_rl" / "unitree_go1_rough" / "2026-10-26_17-21-54" / "exported" / "policy.pt"
)

# Difficulté max du terrain. Le bas niveau a fini son entraînement au niveau moyen ~6 sur 0-9,
# soit une difficulté ~0.6-0.65 (escaliers ~0.16 m). Au-delà il tombe : le leader ne doit pas y aller.
MAX_TERRAIN_DIFFICULTY = 0.6

# Carte de hauteur du haut niveau : 4 m x 4 m centrée sur le robot, un point tous les 0.25 m -> 17 x 17 = 289 valeurs
HEIGHT_MAP_SIZE = (4.0, 4.0)
HEIGHT_MAP_RESOLUTION = 0.25

# Nombre de miettes (perception ET vérité du critique)
NUM_CRUMBS = 16


@configclass
class CommandsCfg:
    """Commandes : le leader simulé, puis ce que le robot en perçoit.

    L'ordre compte : leader_perception est mis à jour juste après leader, à chaque pas.
    """

    leader = mdp.LeaderTrajectoryCommandCfg(asset_name="robot", debug_vis=True)
    leader_perception = mdp.LeaderPerceptionCfg(
        asset_name="robot", leader_command_name="leader", num_crumbs=NUM_CRUMBS, debug_vis=True
    )


@configclass
class ActionsCfg:
    """Action haut niveau : commande (vx, vy, wz, h) pour le bas niveau figé."""

    pre_trained_policy_action = mdp.PreTrainedPolicyHeightActionCfg(
        asset_name="robot",
        policy_path=LOW_LEVEL_POLICY_PATH,
        low_level_decimation=LOW_LEVEL_ENV_CFG.decimation,         # 4 -> bas niveau à 50 Hz
        low_level_actions=LOW_LEVEL_ENV_CFG.actions.joint_pos,     # scale 0.25 (celle de l'entraînement)
        low_level_observations=LOW_LEVEL_ENV_CFG.observations.policy,
        fix_height=None,
    )


@configclass
class ObservationsCfg:
    """Observations du haut niveau."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Politique : proprioception + leader PERÇU (bruit, trous, retard, dérive) + carte de hauteur."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))           # (num_envs, 3)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))           # (num_envs, 3)
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))  # (num_envs, 3)
        last_action = ObsTerm(func=mdp.last_action)                                                   # (num_envs, 4)
        # le bruit du leader est déjà dans la perception : pas de bruit en plus ici
        leader_state = ObsTerm(func=mdp.leader_perceived_state)                                       # (num_envs, 18)
        leader_trail = ObsTerm(func=mdp.leader_perceived_trail)                                       # (num_envs, 13*16 = 208)
        height_map = ObsTerm(func=mdp.local_height_map, noise=Unoise(n_min=-0.05, n_max=0.05))        # (num_envs, 289)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Critique (privilégié, seulement pendant l'entraînement) : la vérité sans bruit
        + ce que le robot croit (pour estimer ce que la politique peut faire)."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)                                                 # (num_envs, 3)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)                                                 # (num_envs, 3)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)                                       # (num_envs, 3)
        last_action = ObsTerm(func=mdp.last_action)                                                   # (num_envs, 4)
        leader_state = ObsTerm(func=mdp.leader_true_state)                                            # (num_envs, 16)
        leader_trail = ObsTerm(func=mdp.leader_true_trail, params={"num_crumbs": NUM_CRUMBS})         # (num_envs, 208)
        leader_perceived = ObsTerm(func=mdp.leader_perceived_state)                                   # (num_envs, 18)
        height_map = ObsTerm(func=mdp.local_height_map)                                               # (num_envs, 289)
        terrain_level = ObsTerm(func=mdp.terrain_level)                                               # (num_envs, 1)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()    # (num_envs, 528)
    critic: CriticCfg = CriticCfg()    # (num_envs, 545)


@configclass
class RewardsCfg:
    """Récompenses (calculées avec la VÉRITÉ, pas la perception). Isaac Lab multiplie chaque poids par dt = 0.1 s."""

    # -- suivi
    follow_distance = RewTerm(                       # 1 entre 1.0 et 1.5 m du leader, moins en dehors
        func=mdp.follow_distance, weight=1.0, params={"d_min": 1.0, "d_max": 1.5, "std": 0.5}
    )
    too_close = RewTerm(func=mdp.too_close, weight=-2.0, params={"d_safe": 0.6})   # ne pas foncer dans l'humain
    trail_following = RewTerm(                       # passer où il est passé (2.5 derniers mètres de son chemin)
        func=mdp.trail_following, weight=0.75, params={"std": 0.3, "max_path_length": 2.5}
    )
    face_leader = RewTerm(func=mdp.face_leader, weight=0.3, params={"std": 0.5})    # regarder le leader
    # -- pénalités
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)           # chute ou leader perdu (pas le timeout)
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["trunk", ".*_hip", ".*_thigh", ".*_calf"]),
            "threshold": 1.0,
        },
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.05)               # commandes pas trop saccadées


@configclass
class TerminationsCfg:
    """Fins d'épisode."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(                         # tronc au sol
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="trunk"), "threshold": 1.0},
    )
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.0})  # penché de plus de ~57°
    leader_lost = DoneTerm(func=mdp.leader_lost, params={"max_dist": 4.0})             # leader à plus de 4 m


@configclass
class CurriculumCfg:
    """Curriculum : niveau de terrain selon la réussite du suivi."""

    terrain_levels = CurrTerm(func=mdp.terrain_levels_follow, params={"up_mean_dist": 1.8, "down_mean_dist": 3.0})


@configclass
class Go1FollowLeaderEnvCfg(ManagerBasedRLEnvCfg):
    """Env hiérarchique : haut niveau à 10 Hz, bas niveau figé à 50 Hz."""

    scene: MySceneCfg = LOW_LEVEL_ENV_CFG.scene      # terrain rough, Go1, height_scanner sur trunk, contacts
    events: EventCfg = LOW_LEVEL_ENV_CFG.events      # mêmes resets / randomisations que le bas niveau
    commands: CommandsCfg = CommandsCfg()
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        # même physique que le bas niveau
        self.sim.dt = LOW_LEVEL_ENV_CFG.sim.dt                    # 0.005 s
        self.sim.render_interval = LOW_LEVEL_ENV_CFG.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        # 2048 envs : comme l'entraînement du bas niveau (un pas haut niveau coûte 5x plus de physique)
        self.scene.num_envs = 2048
        # haut niveau : 20 pas physiques = 0.1 s -> 10 Hz
        self.decimation = 20
        self.episode_length_s = 20.0

        ll_dec = self.actions.pre_trained_policy_action.low_level_decimation
        # le bas niveau doit tourner à la même fréquence qu'à son entraînement
        assert ll_dec == LOW_LEVEL_ENV_CFG.decimation, "low_level_decimation doit valoir la decimation du bas niveau (4)"
        # le compteur interne du terme d'action suppose un nombre entier d'inférences bas niveau par pas haut niveau
        assert self.decimation % ll_dec == 0, "decimation doit être un multiple de low_level_decimation"

        # capteurs : height_scan rafraîchi à chaque inférence bas niveau, contacts à chaque pas physique
        self.scene.height_scanner.update_period = ll_dec * self.sim.dt   # 0.02 s
        self.scene.contact_forces.update_period = self.sim.dt
        # historique des contacts = tout un pas haut niveau (20 pas physiques), pour ne rater aucun choc
        self.scene.contact_forces.history_length = self.decimation

        # carte de hauteur du haut niveau : 2e RayCaster sur le tronc, même mesh que le height_scanner
        # (le RayCaster d'Isaac Lab 2.1 ne lit qu'UN mesh statique : tout ce qui doit y apparaître
        # devra faire partie du mesh du terrain)
        self.scene.height_map = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/trunk",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
            attach_yaw_only=True,
            pattern_cfg=patterns.GridPatternCfg(resolution=HEIGHT_MAP_RESOLUTION, size=list(HEIGHT_MAP_SIZE)),
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
            update_period=self.decimation * self.sim.dt,                 # 0.1 s : une fois par pas haut niveau
        )

        # terrain : mêmes sous-terrains que le bas niveau, mais seulement les difficultés qu'il maîtrise
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.difficulty_range = (0.0, MAX_TERRAIN_DIFFICULTY)
            # curriculum : dalles rangées par difficulté, on commence sur les 2 niveaux les plus faciles
            self.scene.terrain.terrain_generator.curriculum = self.curriculum.terrain_levels is not None
        self.scene.terrain.max_init_terrain_level = 1


@configclass
class Go1FollowLeaderEnvCfg_PLAY(Go1FollowLeaderEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # petite scène
        self.scene.num_envs = 50
        # robots placés sur toutes les difficultés, grille réduite
        self.scene.terrain.max_init_terrain_level = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False
        # pas de bruit, ni en haut niveau ni en bas niveau
        self.observations.policy.enable_corruption = False
        self.actions.pre_trained_policy_action.low_level_observations.enable_corruption = False
        # carte de hauteur visible en Play
        self.scene.height_map.debug_vis = True
        # pas de curriculum en Play
        self.curriculum.terrain_levels = None
        # pas de perturbation
        self.events.base_external_force_torque = None
        self.events.push_robot = None
