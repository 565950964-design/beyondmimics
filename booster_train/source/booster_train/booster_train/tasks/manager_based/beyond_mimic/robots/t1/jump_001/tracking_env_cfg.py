from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

import booster_train.tasks.manager_based.beyond_mimic.mdp as mdp

from booster_train.tasks.manager_based.beyond_mimic.robots.k1.fight_001.tracking_env_cfg import (
    TrackingEnvCfg as BaseTrackingEnvCfg,
)


@configclass
class TrackingEnvCfg(BaseTrackingEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.env_spacing = 6.0
        self.terminations.anchor_pos.params["threshold"] = 0.40
        self.terminations.ee_body_pos.params["threshold"] = 0.45
        self.rewards.motion_global_anchor_pos.weight = 2.0
        self.rewards.motion_anchor_height = RewTerm(
            func=mdp.motion_anchor_height_error_exp,
            weight=15.0,
            params={"command_name": "motion", "std": 0.08},
        )
        self.rewards.motion_anchor_vertical_velocity = RewTerm(
            func=mdp.motion_anchor_vertical_velocity_error_exp,
            weight=6.0,
            params={"command_name": "motion", "std": 0.35},
        )
        self.rewards.motion_body_lin_vel.weight = 2.0
        self.rewards.motion_foot_pos.weight = 20.0
        self.rewards.motion_hand_pos.weight = 10.0
        self.rewards.motion_trunk_pos.weight = 40.0
        self.rewards.motion_trunk_ang_vel.weight = 6.0
        self.rewards.action_rate_l2.weight = -0.5
        self.viewer.eye = (4.0, -5.0, 2.5)
        self.viewer.lookat = (0.0, 0.0, 0.9)
