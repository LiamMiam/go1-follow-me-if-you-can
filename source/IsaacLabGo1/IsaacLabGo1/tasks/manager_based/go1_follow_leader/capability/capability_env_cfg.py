"""Env de mesure des capacités : la politique bas niveau figée, pilotée par une commande fixe.

Même hiérarchie que Go1-Follow-Leader (action (vx, vy, wz, h) -> politique rough figée),
mais : terrain de test (capability/terrains.py), pas de leader, pas de récompense.
Le pilotage est fait par scripts/measure_go1_capabilities.py.
"""

from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from ...go1_locomotion.rough_env_cfg import UnitreeGo1RoughEnvCfg
from ...go1_locomotion.velocity_env_cfg import EventCfg, MySceneCfg
from .. import mdp
from ..follow_leader_env_cfg import ActionsCfg
from .terrains import TILES, StaticBoxesCfg, make_capability_terrain_cfg, obstacle_boxes

# une copie à part de l'env bas niveau (on modifie son terrain : ne pas toucher celle de follow_leader)
_LL = UnitreeGo1RoughEnvCfg()

TRIALS_PER_TILE = 8   # robots par dalle (ils ne se touchent pas : collisions filtrées entre envs)


@configclass
class EmptyCfg:
    """Pas de commande ni de récompense : le script pilote le robot."""


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        projected_gravity = ObsTerm(func=mdp.projected_gravity)   # (num_envs, 3), non utilisée

    policy: PolicyCfg = PolicyCfg()


@configclass
class TerminationsCfg:
    """Échec = chute (tronc qui touche quelque chose, ou robot trop penché)."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="trunk"), "threshold": 1.0},
    )
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.0})


@configclass
class Go1CapabilityEnvCfg(ManagerBasedRLEnvCfg):
    scene: MySceneCfg = _LL.scene
    events: EventCfg = _LL.events
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    commands: EmptyCfg = EmptyCfg()
    rewards: EmptyCfg = EmptyCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        # même physique et mêmes fréquences que follow_leader
        self.sim.dt = _LL.sim.dt                       # 0.005 s
        self.sim.render_interval = _LL.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        self.decimation = 20                           # 10 Hz
        self.episode_length_s = 20.0                   # le script s'arrête avant (pas de timeout)
        self.scene.num_envs = len(TILES) * TRIALS_PER_TILE
        self.scene.height_scanner.update_period = _LL.decimation * self.sim.dt
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.contact_forces.history_length = self.decimation

        # terrain de test : une colonne par dalle
        self.scene.terrain.terrain_generator = make_capability_terrain_cfg()
        self.scene.terrain.max_init_terrain_level = None
        # barres et murs : objets statiques globaux (collision avec tous les robots), hors du raycast
        self.scene.obstacles = AssetBaseCfg(
            prim_path="/World/obstacles",
            spawn=StaticBoxesCfg(boxes=obstacle_boxes()),
            collision_group=-1,
        )

        # départ : sur le point de départ de la dalle, tourné vers +x, immobile
        self.events.reset_base.params = {
            "pose_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)},
            "velocity_range": {k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")},
        }
        self.events.base_external_force_torque = None
        self.events.push_robot = None
