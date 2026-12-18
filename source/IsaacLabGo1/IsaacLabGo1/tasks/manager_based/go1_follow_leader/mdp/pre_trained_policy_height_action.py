"""Terme d'action hiérarchique : la politique haut niveau commande (vx, vy, wz, h),
la politique bas niveau (locomotion rough figée) transforme ça en positions articulaires.

Adapté de isaaclab_tasks/manager_based/navigation/mdp/pre_trained_policy_action.py.
Différences avec l'original :
  - action_dim = 4 (vx, vy, wz, h) au lieu de 3 ;
  - on remplace aussi le terme ``height_command`` des observations bas niveau ;
  - la commande est bornée aux plages vues à l'entraînement du bas niveau ;
  - option ``fix_height`` pour figer h ;
  - vérification de la dimension des observations bas niveau à l'init.
"""

from __future__ import annotations

import torch
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import ActionTerm, ActionTermCfg, ObservationGroupCfg, ObservationManager
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import BLUE_ARROW_X_MARKER_CFG, GREEN_ARROW_X_MARKER_CFG
from isaaclab.utils import configclass
from isaaclab.utils.assets import check_file_path, read_file

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["PreTrainedPolicyHeightAction", "PreTrainedPolicyHeightActionCfg"]

# Termes du groupe d'observations bas niveau qu'on remplace (doivent exister dans la cfg)
_REMAPPED_TERMS = ("velocity_commands", "height_command", "actions")


class PreTrainedPolicyHeightAction(ActionTerm):
    """Action haut niveau = commande (vx, vy, wz, h) pour une politique bas niveau pré-entraînée."""

    cfg: PreTrainedPolicyHeightActionCfg

    def __init__(self, cfg: PreTrainedPolicyHeightActionCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]

        # --- charger la politique bas niveau (TorchScript, acteur seul)
        if not check_file_path(cfg.policy_path):
            raise FileNotFoundError(f"Politique bas niveau introuvable : '{cfg.policy_path}'")
        self.policy = torch.jit.load(read_file(cfg.policy_path)).to(env.device).eval()

        # --- buffers de commande
        self._raw_actions = torch.zeros(self.num_envs, 4, device=self.device)        # (num_envs, 4) sortie brute du haut niveau
        self._processed_actions = torch.zeros(self.num_envs, 4, device=self.device)  # (num_envs, 4) commande bornée envoyée au bas niveau
        # bornes de la commande, dans l'ordre (vx, vy, wz, h)
        r = cfg.ranges
        self._cmd_low = torch.tensor([r.lin_vel_x[0], r.lin_vel_y[0], r.ang_vel_z[0], r.height[0]], device=self.device)   # (4,)
        self._cmd_high = torch.tensor([r.lin_vel_x[1], r.lin_vel_y[1], r.ang_vel_z[1], r.height[1]], device=self.device)  # (4,)

        # --- terme d'action bas niveau (JointPositionAction de l'entraînement)
        self._low_level_action_term: ActionTerm = cfg.low_level_actions.class_type(cfg.low_level_actions, env)
        self.low_level_actions = torch.zeros(
            self.num_envs, self._low_level_action_term.action_dim, device=self.device
        )  # (num_envs, 12) dernière sortie du bas niveau

        # --- remplacer les termes qui, à l'entraînement, venaient des commandes aléatoires
        ll_obs = cfg.low_level_observations
        for name in _REMAPPED_TERMS:
            if getattr(ll_obs, name, None) is None:
                raise ValueError(f"Le groupe d'observations bas niveau n'a pas de terme '{name}'.")
        ll_obs.velocity_commands.func = lambda dummy_env: self._processed_actions[:, 0:3]  # (num_envs, 3)
        ll_obs.velocity_commands.params = dict()
        ll_obs.height_command.func = lambda dummy_env: self._processed_actions[:, 3:4]     # (num_envs, 1)
        ll_obs.height_command.params = dict()
        ll_obs.actions.func = lambda dummy_env: self.low_level_actions                     # (num_envs, 12)
        ll_obs.actions.params = dict()

        # --- observation manager dédié au bas niveau
        self._low_level_obs_manager = ObservationManager({"ll_policy": ll_obs}, env)
        self._check_low_level_dims()

        self._counter = 0

    """
    Propriétés.
    """

    @property
    def action_dim(self) -> int:
        return 4  # (vx, vy, wz, h)

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    """
    Opérations.
    """

    def process_actions(self, actions: torch.Tensor):
        # appelé une fois par pas haut niveau
        self._raw_actions[:] = actions                                   # (num_envs, 4)
        a = actions.clamp(-1.0, 1.0)                                     # (num_envs, 4)
        # [-1, 1] -> [bas, haut] ; a = 0 donne le milieu de la plage
        self._processed_actions[:] = self._cmd_low + 0.5 * (a + 1.0) * (self._cmd_high - self._cmd_low)
        if self.cfg.fix_height is not None:
            self._processed_actions[:, 3] = self.cfg.fix_height

    def apply_actions(self):
        # appelé à chaque pas physique ; le bas niveau ne tourne que tous les low_level_decimation pas
        if self._counter % self.cfg.low_level_decimation == 0:
            low_level_obs = self._low_level_obs_manager.compute_group("ll_policy")  # (num_envs, 236)
            with torch.no_grad():
                self.low_level_actions[:] = self.policy(low_level_obs)            # (num_envs, 12)
            self._low_level_action_term.process_actions(self.low_level_actions)
            self._counter = 0
        self._low_level_action_term.apply_actions()
        self._counter += 1

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        # nouvel épisode : on oublie les dernières actions (comme last_action à l'entraînement)
        if env_ids is None:
            env_ids = slice(None)
        self._raw_actions[env_ids] = 0.0
        self.low_level_actions[env_ids] = 0.0
        # commande neutre : vitesse nulle, hauteur au milieu (ou fix_height)
        self.process_actions(self._raw_actions)

    """
    Vérifications.
    """

    def _check_low_level_dims(self):
        """Vérifie que les observations bas niveau ont la taille attendue par la politique."""
        mgr = self._low_level_obs_manager
        obs_dim = mgr.group_obs_dim["ll_policy"][0]
        detail = ", ".join(
            f"{n}={d[0]}" for n, d in zip(mgr.active_terms["ll_policy"], mgr.group_obs_term_dim["ll_policy"])
        )
        if obs_dim != self.cfg.expected_obs_dim:
            raise ValueError(
                f"Observations bas niveau : dimension {obs_dim}, la politique attend {self.cfg.expected_obs_dim}.\n"
                f"Détail : {detail}\n"
                "Le groupe doit être identique (ordre, termes, height_scan) à celui de l'entraînement rough."
            )
        # test de la politique sur une entrée nulle
        with torch.no_grad():
            try:
                out = self.policy(torch.zeros(1, obs_dim, device=self.device))
            except RuntimeError as e:
                raise ValueError(f"La politique refuse une entrée de dimension {obs_dim} : {e}") from e
        if out.shape[-1] != self._low_level_action_term.action_dim:
            raise ValueError(
                f"La politique sort {out.shape[-1]} valeurs, le terme d'action bas niveau en attend "
                f"{self._low_level_action_term.action_dim}."
            )
        print(f"[INFO] Bas niveau OK : obs {obs_dim} ({detail}) -> action {out.shape[-1]}")

    """
    Visualisation (flèche verte = vitesse commandée, bleue = vitesse réelle).
    """

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "cmd_vel_visualizer"):
                marker_cfg = GREEN_ARROW_X_MARKER_CFG.copy()
                marker_cfg.prim_path = "/Visuals/Actions/velocity_goal"
                marker_cfg.markers["arrow"].scale = (0.3, 0.3, 0.3)
                self.cmd_vel_visualizer = VisualizationMarkers(marker_cfg)
                marker_cfg = BLUE_ARROW_X_MARKER_CFG.copy()
                marker_cfg.prim_path = "/Visuals/Actions/velocity_current"
                marker_cfg.markers["arrow"].scale = (0.3, 0.3, 0.3)
                self.cur_vel_visualizer = VisualizationMarkers(marker_cfg)
            self.cmd_vel_visualizer.set_visibility(True)
            self.cur_vel_visualizer.set_visibility(True)
        elif hasattr(self, "cmd_vel_visualizer"):
            self.cmd_vel_visualizer.set_visibility(False)
            self.cur_vel_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return
        pos = self.robot.data.root_pos_w.clone()  # (num_envs, 3)
        pos[:, 2] += 0.4
        cmd_scale, cmd_quat = self._xy_vel_to_arrow(self._processed_actions[:, :2])
        cur_scale, cur_quat = self._xy_vel_to_arrow(self.robot.data.root_lin_vel_b[:, :2])
        self.cmd_vel_visualizer.visualize(pos, cmd_quat, cmd_scale)
        self.cur_vel_visualizer.visualize(pos, cur_quat, cur_scale)

    def _xy_vel_to_arrow(self, xy_vel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Vitesse xy (repère base) -> échelle et orientation de la flèche (repère monde)."""
        default_scale = self.cmd_vel_visualizer.cfg.markers["arrow"].scale
        scale = torch.tensor(default_scale, device=self.device).repeat(xy_vel.shape[0], 1)  # (num_envs, 3)
        scale[:, 0] *= torch.linalg.norm(xy_vel, dim=1) * 3.0
        yaw = torch.atan2(xy_vel[:, 1], xy_vel[:, 0])                                       # (num_envs,)
        zeros = torch.zeros_like(yaw)
        quat = math_utils.quat_from_euler_xyz(zeros, zeros, yaw)                            # (num_envs, 4)
        return scale, math_utils.quat_mul(self.robot.data.root_quat_w, quat)


@configclass
class PreTrainedPolicyHeightActionCfg(ActionTermCfg):
    """Configuration de :class:`PreTrainedPolicyHeightAction`."""

    @configclass
    class Ranges:
        """Plages de commande vues à l'entraînement du bas niveau."""

        lin_vel_x: tuple[float, float] = (-1.0, 1.0)   # m/s
        lin_vel_y: tuple[float, float] = (-1.0, 1.0)   # m/s
        ang_vel_z: tuple[float, float] = (-1.0, 1.0)   # rad/s
        height: tuple[float, float] = (0.18, 0.32)     # m au-dessus du sol

    class_type: type[ActionTerm] = PreTrainedPolicyHeightAction
    asset_name: str = MISSING
    policy_path: str = MISSING                        # fichier .pt exporté (TorchScript)
    low_level_decimation: int = 4                     # le bas niveau tourne tous les 4 pas physiques (50 Hz)
    low_level_actions: ActionTermCfg = MISSING        # JointPositionAction de l'entraînement
    low_level_observations: ObservationGroupCfg = MISSING  # groupe "policy" de l'entraînement
    ranges: Ranges = Ranges()
    fix_height: float | None = None                   # si défini, h est figé à cette valeur
    expected_obs_dim: int = 236                       # dimension d'entrée de la politique bas niveau
    debug_vis: bool = True
