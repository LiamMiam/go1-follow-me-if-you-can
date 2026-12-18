# heightTargetCommand.py
from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.sensors import RayCaster
from isaaclab.utils import configclass

from .height_utils import ground_height_from_rays

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class HeightTargetCommand(CommandTerm):
    """Commande : une hauteur cible pour le Go1 (au-dessus du sol), une par environnement."""

    cfg: "HeightTargetCommandCfg"

    def __init__(self, cfg: "HeightTargetCommandCfg", env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        # Récupérer le robot dans la scène (pour lire sa hauteur)
        self.robot: Articulation = env.scene[cfg.asset_name]
        # Récupérer le capteur de terrain, s'il y en a un (terrain accidenté)
        self.sensor: RayCaster | None = None
        if cfg.sensor_name is not None:
            self.sensor = env.scene[cfg.sensor_name]
        # Le tenseur qui contient la hauteur commandée : (num_envs, 1)
        self.target_height = torch.zeros(self.num_envs, 1, device=self.device)
        # Une métrique pour suivre la qualité du suivi dans les logs
        self.metrics["height_error"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        # Ce que renverra env.command_manager.get_command("base_height")
        return self.target_height

    def _resample_command(self, env_ids: Sequence[int]):
        # Appelé au reset et quand le temps de la commande est écoulé :
        # on tire une nouvelle cible au hasard, SEULEMENT pour ces environnements
        low, high = self.cfg.target_range
        self.target_height[env_ids, 0] = torch.empty(len(env_ids), device=self.device).uniform_(low, high)

    def _update_command(self):
        # Appelé à chaque pas. Ici la cible ne bouge pas entre deux tirages : rien à faire.
        pass

    def _update_metrics(self):
        # Appelé à chaque pas, pour les logs
        robot_height = self.robot.data.root_pos_w[:, 2]                          # (num_envs,)
        target = self.target_height[:, 0]                                        # (num_envs,)
        if self.sensor is not None:
            # terrain accidenté : hauteur moyenne du sol sous le robot
            ground_height = ground_height_from_rays(self.sensor.data.ray_hits_w)   # (num_envs,), ignore les rayons inf
        else:
            # terrain plat : le sol est à z = 0
            ground_height = torch.zeros(self.num_envs, device=self.device)           # (num_envs,)
        # hauteur du robot au-dessus du sol, comparée à la cible
        self.metrics["height_error"] = torch.abs(robot_height - ground_height - target)  # (num_envs,)


@configclass
class HeightTargetCommandCfg(CommandTermCfg):
    class_type: type = HeightTargetCommand      # quelle classe instancier
    asset_name: str = "robot"
    sensor_name: str | None = None              # nom du capteur de terrain ; None = terrain plat
    target_range: tuple[float, float] = (0.18, 0.32)   # en mètres, au-dessus du sol