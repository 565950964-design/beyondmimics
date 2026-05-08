import isaaclab.sim as sim_utils
from isaaclab.assets.articulation import ArticulationCfg

from booster_train.assets.robots import actuator
from booster_train.assets.robots.actuator import BoosterDelayedPDActuatorCfg
from kaipule_assets import KAIPULE_ASSETS_DIR


KAIPULE_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        replace_cylinders_with_capsules=False,
        asset_path=f"{KAIPULE_ASSETS_DIR}/robots/kaipule/1230URDF.urdf",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 1.00),
        joint_pos={
            "left_shoulder_roll": 0.4,
            "right_shoulder_roll": 0.4,
            "left_elbow_pitch": 0.2,
            "right_elbow_pitch": 0.2,
            "left_hip_pitch": -0.2,
            "right_hip_pitch": -0.2,
            "left_knee_pitch": 0.4,
            "right_knee_pitch": 0.4,
            "left_ankle_pitch": -0.2,
            "right_ankle_pitch": -0.2,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": BoosterDelayedPDActuatorCfg(
            max_delay=8,
            min_delay=2,
            joint_names_expr=[
                ".*_hip_roll",
                ".*_hip_yaw",
                ".*_hip_pitch",
                ".*_knee_pitch",
                ".*_ankle_pitch",
                ".*_ankle_roll",
            ],
            booster_joint_cfgs={
                ".*_hip_roll": actuator.BoosterJointE6408(natural_freq=4.0, damping_ratio=1.5),
                ".*_hip_yaw": actuator.BoosterJointE6408(natural_freq=4.0, damping_ratio=1.5),
                ".*_hip_pitch": actuator.BoosterJointE8112(natural_freq=4.0, damping_ratio=1.5),
                ".*_knee_pitch": actuator.BoosterJointE8116(natural_freq=4.0, damping_ratio=1.0),
                ".*_ankle_pitch": actuator.BoosterJointE4310(natural_freq=4.0, damping_ratio=1.5),
                ".*_ankle_roll": actuator.BoosterJointE4310(natural_freq=4.0, damping_ratio=1.5),
            },
        ),
        "waist": BoosterDelayedPDActuatorCfg(
            max_delay=8,
            min_delay=2,
            joint_names_expr=["waist_roll", "waist_yaw"],
            booster_joint_cfgs={
                "waist_roll": actuator.BoosterJointE6408(natural_freq=4.0, damping_ratio=1.5),
                "waist_yaw": actuator.BoosterJointE6408(natural_freq=4.0, damping_ratio=1.5),
            },
        ),
        "head": BoosterDelayedPDActuatorCfg(
            max_delay=8,
            min_delay=2,
            joint_names_expr=["head_yaw", "head_pitch"],
            booster_joint_cfgs=actuator.BoosterJointDM4310(natural_freq=4.0, damping_ratio=1.5),
        ),
        "arms": BoosterDelayedPDActuatorCfg(
            max_delay=8,
            min_delay=2,
            joint_names_expr=[
                ".*_shoulder_pitch",
                ".*_shoulder_roll",
                ".*_shoulder_yaw",
                ".*_elbow_pitch",
                ".*_elbow_yaw",
                ".*_wrist_pitch",
                ".*_wrist_yaw",
            ],
            booster_joint_cfgs={
                ".*_shoulder_pitch": actuator.BoosterJointE4310(natural_freq=4.0, damping_ratio=1.5),
                ".*_shoulder_roll": actuator.BoosterJointE4310(natural_freq=4.0, damping_ratio=1.5),
                ".*_shoulder_yaw": actuator.BoosterJointE4310(natural_freq=4.0, damping_ratio=1.5),
                ".*_elbow_pitch": actuator.BoosterJointR14(natural_freq=4.0, damping_ratio=1.5),
                ".*_elbow_yaw": actuator.BoosterJointE4310(natural_freq=4.0, damping_ratio=1.5),
                ".*_wrist_pitch": actuator.BoosterJointR14(natural_freq=4.0, damping_ratio=1.5),
                ".*_wrist_yaw": actuator.BoosterJointR14(natural_freq=4.0, damping_ratio=1.5),
            },
        ),
    },
)

KAIPULE_ACTION_SCALE = {}
for actuator_cfg in KAIPULE_CFG.actuators.values():
    effort_limit = actuator_cfg.effort_limit_sim
    stiffness = actuator_cfg.stiffness
    joint_names = actuator_cfg.joint_names_expr
    if not isinstance(effort_limit, dict):
        effort_limit = {name: effort_limit for name in joint_names}
    if not isinstance(stiffness, dict):
        stiffness = {name: stiffness for name in joint_names}
    for name in joint_names:
        if name in effort_limit and name in stiffness and stiffness[name]:
            KAIPULE_ACTION_SCALE[name] = 0.25 * effort_limit[name] / stiffness[name]
