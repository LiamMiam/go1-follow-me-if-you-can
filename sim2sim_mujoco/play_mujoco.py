"""Sim-to-sim : faire tourner la policy Go1 entraînée dans Isaac Lab dans MuJoCo.

Pourquoi ?
    Isaac Lab (PhysX) et MuJoCo sont deux moteurs physiques différents. Si la policy marche aussi
    dans MuJoCo, c'est bon signe pour le vrai robot : elle n'exploite pas une particularité de PhysX.
    Si elle échoue, c'est une alerte à prendre au sérieux AVANT de toucher au vrai Go1.

Principe :
    Ce script recrée exactement la boucle de contrôle d'Isaac Lab :
      - la policy tourne à 50 Hz (dt physique 0,005 s x decimation 4) ;
      - elle reçoit les MÊMES observations, dans le MÊME ordre ;
      - ses actions deviennent des positions cibles : cible = posture_par_defaut + 0,25 * action ;
      - les moteurs sont simulés par le MÊME "actuator net" que dans Isaac Lab (200 Hz).

Lancement (depuis le dossier IsaacLabGo1, venv activé) :
    python -m pip install mujoco                      # une seule fois
    python sim2sim_mujoco/play_mujoco.py              # dernière policy exportée de unitree_go1_flat
    python sim2sim_mujoco/play_mujoco.py --policy logs/rsl_rl/unitree_go1_flat/<run>/exported/policy.pt

Commandes clavier dans la fenêtre MuJoCo :
    Flèche haut / bas        : vitesse avant / arrière (vx)
    Flèche gauche / droite   : rotation gauche / droite (wz)
    Insert / Suppr           : déplacement latéral gauche / droite (vy)
    Page haut / Page bas     : hauteur du corps + / -
    Début (Home)             : remet toutes les commandes à zéro
    Fin (End)                : remet le robot debout (reset)
"""

from __future__ import annotations

import argparse
import glob
import os
import time
import urllib.request

import mujoco
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)

##
# 1. Réglages copiés de la config d'entraînement (logs/.../params/env.yaml)
##

SIM_DT = 0.005  # sim.dt
DECIMATION = 4  # la policy agit tous les 4 pas physiques -> 50 Hz
ACTION_SCALE = 0.25  # actions.joint_pos.scale (rough_env_cfg.py du Go1)

# Ordre des articulations tel qu'Isaac Lab les range (et donc tel que la policy les voit).
# Isaac Lab parcourt l'arbre du robot "en largeur" : d'abord les 4 hanches, puis les 4 cuisses,
# puis les 4 mollets. MuJoCo les range patte par patte : c'est le piège n°1 du sim-to-sim.
ISAAC_JOINT_ORDER = [
    "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
    "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
    "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint",
]  # fmt: skip

# Posture par défaut (UNITREE_GO1_CFG.init_state.joint_pos)
DEFAULT_JOINT_POS = {
    "FL_hip_joint": 0.1, "FR_hip_joint": -0.1, "RL_hip_joint": 0.1, "RR_hip_joint": -0.1,
    "FL_thigh_joint": 0.8, "FR_thigh_joint": 0.8, "RL_thigh_joint": 1.0, "RR_thigh_joint": 1.0,
    "FL_calf_joint": -1.5, "FR_calf_joint": -1.5, "RL_calf_joint": -1.5, "RR_calf_joint": -1.5,
}  # fmt: skip

# Modèle moteur (GO1_ACTUATOR_CFG : ActuatorNetMLP, hérite de DCMotor)
EFFORT_LIMIT = 23.7  # couple max (N.m)
SATURATION_EFFORT = 23.7
VELOCITY_LIMIT = 30.0  # rad/s
ACTUATOR_NET_URL = (
    "http://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.5/Isaac/"
    "IsaacLab/ActuatorNets/Unitree/unitree_go1.pt"
)
ACTUATOR_NET_FILE = os.path.join(HERE, "unitree_go1_actuator_net.pt")


##
# 2. Petites fonctions de maths
##


def quat_rotate_inverse(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Exprime le vecteur v (repère monde) dans le repère du robot. Équivaut à R^T v."""
    w, x, y, z = q_wxyz
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip
    return R.T @ v


##
# 3. Le moteur : copie de ActuatorNetMLP (isaaclab/actuators/actuator_net.py)
##


class ActuatorNet:
    """Transforme (position cible, position, vitesse) en couple, comme dans Isaac Lab.

    Le réseau a été entraîné sur des données du VRAI moteur du Go1. Il reçoit, pour chaque
    articulation, les 3 dernières erreurs de position et les 3 dernières vitesses.
    """

    def __init__(self, path: str, num_joints: int = 12):
        self.net = torch.jit.load(path, map_location="cpu").eval()
        self.pos_err_hist = np.zeros((3, num_joints))  # historique, le plus récent en [0]
        self.vel_hist = np.zeros((3, num_joints))

    def reset(self):
        self.pos_err_hist[:] = 0.0
        self.vel_hist[:] = 0.0

    def compute(self, q_target: np.ndarray, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
        # décaler l'historique d'un cran, puis écrire la valeur actuelle en tête (= .roll(1) d'Isaac Lab)
        self.pos_err_hist = np.roll(self.pos_err_hist, 1, axis=0)
        self.pos_err_hist[0] = q_target - q
        self.vel_hist = np.roll(self.vel_hist, 1, axis=0)
        self.vel_hist[0] = qd
        # entrée par articulation : [3 erreurs * pos_scale(-1), 3 vitesses * vel_scale(1)] -> (12, 6)
        net_in = np.concatenate([self.pos_err_hist.T * -1.0, self.vel_hist.T * 1.0], axis=1)
        with torch.inference_mode():
            tau = self.net(torch.as_tensor(net_in, dtype=torch.float32)).numpy().reshape(-1)
        return self._clip_effort(tau, qd)

    @staticmethod
    def _clip_effort(tau: np.ndarray, qd: np.ndarray) -> np.ndarray:
        """Courbe couple-vitesse d'un moteur DC (DCMotor._clip_effort) : moins de couple quand il tourne vite."""
        max_tau = np.clip(SATURATION_EFFORT * (1.0 - qd / VELOCITY_LIMIT), 0.0, EFFORT_LIMIT)
        min_tau = np.clip(SATURATION_EFFORT * (-1.0 - qd / VELOCITY_LIMIT), -EFFORT_LIMIT, 0.0)
        return np.clip(tau, min_tau, max_tau)


##
# 4. Le robot dans MuJoCo
##


class Go1Mujoco:
    def __init__(self, scene_xml: str, joint_order: list[str]):
        self.model = mujoco.MjModel.from_xml_path(scene_xml)
        self.model.opt.timestep = SIM_DT
        self.data = mujoco.MjData(self.model)
        m = self.model

        # Le modèle MuJoCo utilise des actuateurs "position" (un PD interne). Nous voulons
        # appliquer nous-mêmes le couple de l'actuator net : on les transforme en moteurs de couple purs.
        m.actuator_gainprm[:] = 0.0
        m.actuator_gainprm[:, 0] = 1.0  # couple = ctrl
        m.actuator_biasprm[:] = 0.0  # plus de terme PD
        m.actuator_ctrlrange[:] = [-EFFORT_LIMIT, EFFORT_LIMIT]
        m.actuator_forcerange[:] = [-EFFORT_LIMIT, EFFORT_LIMIT]

        # Le modèle MuJoCo ajoute de l'amortissement et du frottement dans les articulations.
        # L'actuator net modélise déjà le vrai moteur (frottements compris) : on les retire pour
        # ne pas les compter deux fois. On garde une petite inertie de rotor (armature) pour la stabilité.
        leg_dofs = [m.jnt_dofadr[m.joint(n).id] for n in joint_order]
        m.dof_damping[leg_dofs] = 0.0
        m.dof_frictionloss[leg_dofs] = 0.0

        # Correspondance "ordre Isaac Lab" -> indices MuJoCo (on passe TOUJOURS par les noms)
        self.qpos_idx = np.array([m.jnt_qposadr[m.joint(n).id] for n in joint_order])
        self.qvel_idx = np.array([m.jnt_dofadr[m.joint(n).id] for n in joint_order])
        self.act_idx = np.array([m.actuator(n.replace("_joint", "")).id for n in joint_order])
        self.default_q = np.array([DEFAULT_JOINT_POS[n] for n in joint_order])

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = [0.0, 0.0, 0.35]  # base (x, y, z)
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]  # orientation (w, x, y, z)
        self.data.qpos[self.qpos_idx] = self.default_q
        mujoco.mj_forward(self.model, self.data)

    # -- lectures de l'état, dans l'ordre Isaac Lab
    @property
    def q(self) -> np.ndarray:
        return self.data.qpos[self.qpos_idx].copy()

    @property
    def qd(self) -> np.ndarray:
        return self.data.qvel[self.qvel_idx].copy()

    @property
    def base_quat(self) -> np.ndarray:
        return self.data.qpos[3:7].copy()

    @property
    def base_height(self) -> float:
        return float(self.data.qpos[2])

    @property
    def base_lin_vel_b(self) -> np.ndarray:
        # MuJoCo : qvel[0:3] = vitesse linéaire dans le repère MONDE -> on la ramène au repère du robot
        return quat_rotate_inverse(self.base_quat, self.data.qvel[0:3])

    @property
    def base_ang_vel_b(self) -> np.ndarray:
        # MuJoCo : qvel[3:6] = vitesse angulaire déjà dans le repère du robot (comme Isaac Lab "_b")
        return self.data.qvel[3:6].copy()

    @property
    def projected_gravity_b(self) -> np.ndarray:
        return quat_rotate_inverse(self.base_quat, np.array([0.0, 0.0, -1.0]))

    def step(self, torques: np.ndarray):
        self.data.ctrl[self.act_idx] = torques
        mujoco.mj_step(self.model, self.data)


##
# 5. La boucle de contrôle
##


class Controller:
    def __init__(self, policy_path: str, robot: Go1Mujoco, actuator: ActuatorNet):
        self.policy = torch.jit.load(policy_path, map_location="cpu").eval()
        self.robot = robot
        self.actuator = actuator
        self.last_action = np.zeros(12)
        self.q_target = robot.default_q.copy()
        # commandes : vx, vy, wz (m/s, m/s, rad/s) et hauteur du corps (m)
        self.cmd_vel = np.zeros(3)
        self.cmd_height = 0.28

    def reset(self):
        self.robot.reset()
        self.actuator.reset()
        self.last_action[:] = 0.0
        self.q_target = self.robot.default_q.copy()

    def observation(self) -> np.ndarray:
        r = self.robot
        # MÊME ordre et MÊMES tailles que ObservationsCfg.PolicyCfg : 3+3+3+3+1+12+12+12 = 49
        return np.concatenate([
            r.base_lin_vel_b,            # base_lin_vel
            r.base_ang_vel_b,            # base_ang_vel
            r.projected_gravity_b,       # projected_gravity
            self.cmd_vel,                # velocity_commands
            [self.cmd_height],           # height_command
            r.q - r.default_q,           # joint_pos (joint_pos_rel)
            r.qd,                        # joint_vel (joint_vel_rel, vitesse par défaut = 0)
            self.last_action,            # actions (last_action)
        ]).astype(np.float32)  # fmt: skip

    def policy_step(self):
        """Une décision de la policy (50 Hz) suivie de 4 pas physiques (200 Hz)."""
        obs = torch.as_tensor(self.observation()).unsqueeze(0)
        with torch.inference_mode():
            action = self.policy(obs).numpy().reshape(-1)
        self.last_action = action
        self.q_target = self.robot.default_q + ACTION_SCALE * action
        for _ in range(DECIMATION):
            tau = self.actuator.compute(self.q_target, self.robot.q, self.robot.qd)
            self.robot.step(tau)

    def fallen(self) -> bool:
        # le robot est tombé si son "haut" ne pointe plus vers le haut ou si le tronc est trop bas
        return self.robot.projected_gravity_b[2] > -0.5 or self.robot.base_height < 0.12


##
# 6. Utilitaires : trouver les fichiers
##


def find_latest_policy() -> str:
    candidates = glob.glob(os.path.join(PROJECT, "logs", "rsl_rl", "unitree_go1_flat", "*", "exported", "policy.pt"))
    if not candidates:
        raise FileNotFoundError(
            "Aucune policy exportée trouvée. Lance d'abord play.py (Isaac Lab), qui crée exported/policy.pt."
        )
    return max(candidates, key=os.path.getmtime)


def ensure_actuator_net() -> str:
    if not os.path.exists(ACTUATOR_NET_FILE):
        print(f"[INFO] Téléchargement de l'actuator net du Go1 (une seule fois) :\n       {ACTUATOR_NET_URL}")
        urllib.request.urlretrieve(ACTUATOR_NET_URL, ACTUATOR_NET_FILE)
    return ACTUATOR_NET_FILE


##
# 7. Modes : fenêtre interactive ou test automatique
##

KEY_UP, KEY_DOWN, KEY_RIGHT, KEY_LEFT = 265, 264, 262, 263
KEY_PAGE_UP, KEY_PAGE_DOWN, KEY_HOME, KEY_END, KEY_INSERT, KEY_DELETE = 266, 267, 268, 269, 260, 261


def run_viewer(ctrl: Controller):
    import mujoco.viewer

    def on_key(key: int):
        if key == KEY_UP:
            ctrl.cmd_vel[0] = min(ctrl.cmd_vel[0] + 0.1, 1.0)
        elif key == KEY_DOWN:
            ctrl.cmd_vel[0] = max(ctrl.cmd_vel[0] - 0.1, -1.0)
        elif key == KEY_LEFT:
            ctrl.cmd_vel[2] = min(ctrl.cmd_vel[2] + 0.1, 1.0)
        elif key == KEY_RIGHT:
            ctrl.cmd_vel[2] = max(ctrl.cmd_vel[2] - 0.1, -1.0)
        elif key == KEY_INSERT:
            ctrl.cmd_vel[1] = min(ctrl.cmd_vel[1] + 0.1, 1.0)
        elif key == KEY_DELETE:
            ctrl.cmd_vel[1] = max(ctrl.cmd_vel[1] - 0.1, -1.0)
        elif key == KEY_PAGE_UP:
            ctrl.cmd_height = min(ctrl.cmd_height + 0.01, 0.32)
        elif key == KEY_PAGE_DOWN:
            ctrl.cmd_height = max(ctrl.cmd_height - 0.01, 0.18)
        elif key == KEY_HOME:
            ctrl.cmd_vel[:] = 0.0
        elif key == KEY_END:
            ctrl.reset()
        else:
            return
        print(
            f"commande : vx={ctrl.cmd_vel[0]:+.1f}  vy={ctrl.cmd_vel[1]:+.1f}  wz={ctrl.cmd_vel[2]:+.1f}"
            f"  hauteur={ctrl.cmd_height:.2f} m"
        )

    ctrl.reset()
    policy_dt = SIM_DT * DECIMATION
    with mujoco.viewer.launch_passive(ctrl.robot.model, ctrl.robot.data, key_callback=on_key) as viewer:
        last_print = 0.0
        while viewer.is_running():
            t0 = time.perf_counter()
            ctrl.policy_step()
            viewer.sync()
            if ctrl.robot.data.time - last_print > 1.0:  # état réel du robot, une fois par seconde
                last_print = ctrl.robot.data.time
                v = ctrl.robot.base_lin_vel_b
                print(f"  mesuré : vx={v[0]:+.2f}  vy={v[1]:+.2f}  hauteur={ctrl.robot.base_height:.3f} m")
            # temps réel : attendre la fin des 20 ms
            time.sleep(max(0.0, policy_dt - (time.perf_counter() - t0)))


def run_headless_test(ctrl: Controller, duration_s: float = 8.0) -> dict:
    """Test automatique sans fenêtre : plusieurs commandes, on mesure le suivi et les chutes."""
    scenarios = [
        ("debout, 0,28 m", [0.0, 0.0, 0.0], 0.28),
        ("avance 0,5 m/s, 0,28 m", [0.5, 0.0, 0.0], 0.28),
        ("recule 0,5 m/s, 0,28 m", [-0.5, 0.0, 0.0], 0.28),
        ("avance 0,5 m/s, 0,20 m", [0.5, 0.0, 0.0], 0.20),
        ("tourne 0,8 rad/s", [0.0, 0.0, 0.8], 0.28),
    ]
    results = {}
    n_steps = int(duration_s / (SIM_DT * DECIMATION))
    for name, vel, h in scenarios:
        ctrl.reset()
        ctrl.cmd_vel[:] = vel
        ctrl.cmd_height = h
        vx, wz, hz, fell = [], [], [], False
        for i in range(n_steps):
            ctrl.policy_step()
            if ctrl.fallen():
                fell = True
                break
            if i > n_steps // 4:  # on ignore la première seconde ou deux (démarrage)
                vx.append(ctrl.robot.base_lin_vel_b[0])
                wz.append(ctrl.robot.base_ang_vel_b[2])
                hz.append(ctrl.robot.base_height)
        if fell:
            print(f"  {name:28s} -> TOMBÉ après {i * SIM_DT * DECIMATION:.1f} s")
        else:
            print(
                f"  {name:28s} -> vx={np.mean(vx):+.2f} m/s  wz={np.mean(wz):+.2f} rad/s  hauteur={np.mean(hz):.3f} m"
            )
        results[name] = None if fell else (float(np.mean(vx)), float(np.mean(wz)), float(np.mean(hz)))
    return results


def main():
    parser = argparse.ArgumentParser(description="Faire tourner la policy Go1 d'Isaac Lab dans MuJoCo.")
    parser.add_argument("--policy", type=str, default=None, help="chemin vers exported/policy.pt")
    parser.add_argument("--actuator_net", type=str, default=None, help="chemin vers l'actuator net du Go1")
    parser.add_argument("--headless", action="store_true", help="test automatique sans fenêtre")
    args = parser.parse_args()

    policy_path = args.policy or find_latest_policy()
    actuator_path = args.actuator_net or ensure_actuator_net()
    print(f"[INFO] Policy : {policy_path}")

    robot = Go1Mujoco(os.path.join(HERE, "go1_mujoco", "scene.xml"), ISAAC_JOINT_ORDER)
    ctrl = Controller(policy_path, robot, ActuatorNet(actuator_path))

    if args.headless:
        run_headless_test(ctrl)
    else:
        run_viewer(ctrl)


if __name__ == "__main__":
    main()
