import math

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from whole_body_tracking.assets import ASSET_DIR
from whole_body_tracking.robots.actuator import TnCurveActuatorCfg
from whole_body_tracking.robots.bxi_motor import (
    BXI_50_TN_POINTS,
    BXI_70_TN_POINTS,
    BXI_85_TN_POINTS,
    scale_tn_points,
)


def _reflected_inertia_from_two_stage_planetary(
    rotor_inertia: tuple[float, float, float],
    gear_ratio: tuple[float, float, float],
) -> float:
    assert gear_ratio[0] == 1.0
    return (
        rotor_inertia[0] * (gear_ratio[1] * gear_ratio[2]) ** 2
        + rotor_inertia[1] * gear_ratio[2] ** 2
        + rotor_inertia[2]
    )


ROTOR_INERTIAS_BXI50 = (0.0760e-4 + 0.0300e-4, 0.0892e-4, 0.1807e-4)
ROTOR_INERTIAS_BXI70 = (0.2620e-4 + 0.0802e-4, 0.3099e-4, 0.5617e-4)
ROTOR_INERTIAS_BXI85 = (0.8590e-4 + 0.2683e-4, 0.7604e-4, 1.3499e-4)
GEARS_BXI = (1.0, 1.0 + 65.0 / 19.0, 1.0 + 65.0 / 19.0)

ARMATURE_BXI50 = _reflected_inertia_from_two_stage_planetary(ROTOR_INERTIAS_BXI50, GEARS_BXI)
ARMATURE_BXI70 = _reflected_inertia_from_two_stage_planetary(ROTOR_INERTIAS_BXI70, GEARS_BXI)
ARMATURE_BXI85 = _reflected_inertia_from_two_stage_planetary(ROTOR_INERTIAS_BXI85, GEARS_BXI)

NATURAL_FREQ = 10.0 * 2.0 * math.pi
DAMPING_RATIO = 2.0

STIFFNESS_BXI50 = ARMATURE_BXI50 * NATURAL_FREQ**2
STIFFNESS_BXI70 = ARMATURE_BXI70 * NATURAL_FREQ**2
STIFFNESS_BXI85 = ARMATURE_BXI85 * NATURAL_FREQ**2

DAMPING_BXI50 = 2.0 * DAMPING_RATIO * ARMATURE_BXI50 * NATURAL_FREQ
DAMPING_BXI70 = 2.0 * DAMPING_RATIO * ARMATURE_BXI70 * NATURAL_FREQ
DAMPING_BXI85 = 2.0 * DAMPING_RATIO * ARMATURE_BXI85 * NATURAL_FREQ

TN_BXI50x2 = scale_tn_points(BXI_50_TN_POINTS, 2.0)
TN_BXI50x1_3 = scale_tn_points(BXI_50_TN_POINTS, 1.3)
TN_BXI70x2 = scale_tn_points(BXI_70_TN_POINTS, 2.0)
TN_BXI70x3 = scale_tn_points(BXI_70_TN_POINTS, 3.0)


ELF3_ACTUATED_JOINT_NAMES = [
    "waist_y_joint",
    "waist_x_joint",
    "waist_z_joint",
    "l_hip_y_joint",
    "l_hip_x_joint",
    "l_hip_z_joint",
    "l_knee_y_joint",
    "l_ankle_y_joint",
    "l_ankle_x_joint",
    "r_hip_y_joint",
    "r_hip_x_joint",
    "r_hip_z_joint",
    "r_knee_y_joint",
    "r_ankle_y_joint",
    "r_ankle_x_joint",
    "l_shoulder_y_joint",
    "l_shoulder_x_joint",
    "l_shoulder_z_joint",
    "l_elbow_y_joint",
    "l_wrist_x_joint",
    "l_wrist_y_joint",
    "l_wrist_z_joint",
    "r_shoulder_y_joint",
    "r_shoulder_x_joint",
    "r_shoulder_z_joint",
    "r_elbow_y_joint",
    "r_wrist_x_joint",
    "r_wrist_y_joint",
    "r_wrist_z_joint",
]

ELF3_TRACKED_BODY_NAMES = [
    "torso_link",
    "l_hip_x_link",
    "l_hip_z_link",
    "l_knee_y_link",
    "l_ankle_y_link",
    "l_ankle_x_link",
    "r_hip_x_link",
    "r_hip_z_link",
    "r_knee_y_link",
    "r_ankle_y_link",
    "r_ankle_x_link",
    "waist_z_link",
    "l_shoulder_x_link",
    "l_shoulder_z_link",
    "l_elbow_y_link",
    "l_wrist_y_link",
    "l_wrist_z_link",
    "r_shoulder_x_link",
    "r_shoulder_z_link",
    "r_elbow_y_link",
    "r_wrist_y_link",
    "r_wrist_z_link",
]

ELF3_EE_BODY_NAMES = [
    "l_ankle_x_link",
    "r_ankle_x_link",
    "l_wrist_z_link",
    "r_wrist_z_link",
]


ELF3_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        replace_cylinders_with_capsules=True,
        asset_path=f"{ASSET_DIR}/elf3/urdf/elf3.urdf",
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
        pos=(0.0, 0.0, 1.05),
        joint_pos={
            ".*_hip_y_joint": -0.15,
            ".*_knee_y_joint": 0.3,
            ".*_ankle_y_joint": -0.15,
            ".*_shoulder_y_joint": 0.2,
            ".*_elbow_y_joint": 1.28,
            "l_shoulder_x_joint": 0.2,
            "r_shoulder_x_joint": -0.2,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "waist_y": ImplicitActuatorCfg(
            joint_names_expr=["waist_y_joint"],
            effort_limit_sim=100.0,
            velocity_limit_sim=20.0,
            stiffness=STIFFNESS_BXI70 * 2.0,
            damping=DAMPING_BXI70 * 2.0,
            armature=ARMATURE_BXI70 * 2.0,
        ),
        "waist_x": ImplicitActuatorCfg(
            joint_names_expr=["waist_x_joint"],
            effort_limit_sim=100.0,
            velocity_limit_sim=20.0,
            stiffness=STIFFNESS_BXI70 * 3.0,
            damping=DAMPING_BXI70 * 3.0,
            armature=ARMATURE_BXI70 * 3.0,
        ),
        "bxi85": ImplicitActuatorCfg(
            joint_names_expr=[
                "waist_z_joint",
                ".*_hip_y_joint",
                ".*_hip_x_joint",
                ".*_knee_y_joint",
            ],
            effort_limit_sim=150.0,
            velocity_limit_sim=20.0,
            stiffness=STIFFNESS_BXI85,
            damping=DAMPING_BXI85,
            armature=ARMATURE_BXI85,
        ),
        "bxi70": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_hip_z_joint",
                ".*_shoulder_y_joint",
                ".*_shoulder_x_joint",
                ".*_elbow_y_joint",
            ],
            effort_limit_sim=50.0,
            velocity_limit_sim=20.0,
            stiffness=STIFFNESS_BXI70,
            damping=DAMPING_BXI70,
            armature=ARMATURE_BXI70,
        ),
        "ankle_y": ImplicitActuatorCfg(
            joint_names_expr=[".*_ankle_y_joint"],
            effort_limit_sim=50.0,
            velocity_limit_sim=20.0,
            stiffness=STIFFNESS_BXI50 * 2.0,
            damping=DAMPING_BXI50 * 2.0,
            armature=ARMATURE_BXI50 * 2.0,
        ),
        "ankle_x": ImplicitActuatorCfg(
            joint_names_expr=[".*_ankle_x_joint"],
            effort_limit_sim=20.0,
            velocity_limit_sim=20.0,
            stiffness=STIFFNESS_BXI50 * 1.3,
            damping=DAMPING_BXI50 * 1.3,
            armature=ARMATURE_BXI50 * 1.3,
        ),
        "bxi50": ImplicitActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_z_joint",
                ".*_wrist_x_joint",
                ".*_wrist_y_joint",
                ".*_wrist_z_joint",
            ],
            effort_limit_sim=25.0,
            velocity_limit_sim=20.0,
            stiffness=STIFFNESS_BXI50,
            damping=DAMPING_BXI50,
            armature=ARMATURE_BXI50,
        ),
    },
)


ELF3_TN_CFG = ELF3_CFG.replace(
    actuators={
        "waist_y_tn": TnCurveActuatorCfg(
            joint_names_expr=["waist_y_joint"],
            effort_limit=100.0,
            velocity_limit=20.0,
            velocity_limit_sim=20.0,
            stiffness=STIFFNESS_BXI70 * 2.0,
            damping=DAMPING_BXI70 * 2.0,
            armature=ARMATURE_BXI70 * 2.0,
            tn_points_per_joint={".*": TN_BXI70x2},
        ),
        "waist_x_tn": TnCurveActuatorCfg(
            joint_names_expr=["waist_x_joint"],
            effort_limit=100.0,
            velocity_limit=20.0,
            velocity_limit_sim=20.0,
            stiffness=STIFFNESS_BXI70 * 3.0,
            damping=DAMPING_BXI70 * 3.0,
            armature=ARMATURE_BXI70 * 3.0,
            tn_points_per_joint={".*": TN_BXI70x3},
        ),
        "bxi85_tn": TnCurveActuatorCfg(
            joint_names_expr=[
                "waist_z_joint",
                ".*_hip_y_joint",
                ".*_hip_x_joint",
                ".*_knee_y_joint",
            ],
            effort_limit=150.0,
            velocity_limit=20.0,
            velocity_limit_sim=20.0,
            stiffness=STIFFNESS_BXI85,
            damping=DAMPING_BXI85,
            armature=ARMATURE_BXI85,
            tn_points_per_joint={".*": BXI_85_TN_POINTS},
        ),
        "bxi70_tn": TnCurveActuatorCfg(
            joint_names_expr=[
                ".*_hip_z_joint",
                ".*_shoulder_y_joint",
                ".*_shoulder_x_joint",
                ".*_elbow_y_joint",
            ],
            effort_limit=50.0,
            velocity_limit=20.0,
            velocity_limit_sim=20.0,
            stiffness=STIFFNESS_BXI70,
            damping=DAMPING_BXI70,
            armature=ARMATURE_BXI70,
            tn_points_per_joint={".*": BXI_70_TN_POINTS},
        ),
        "ankle_y_tn": TnCurveActuatorCfg(
            joint_names_expr=[".*_ankle_y_joint"],
            effort_limit=50.0,
            velocity_limit=20.0,
            velocity_limit_sim=20.0,
            stiffness=STIFFNESS_BXI50 * 2.0,
            damping=DAMPING_BXI50 * 2.0,
            armature=ARMATURE_BXI50 * 2.0,
            tn_points_per_joint={".*": TN_BXI50x2},
        ),
        "ankle_x_tn": TnCurveActuatorCfg(
            joint_names_expr=[".*_ankle_x_joint"],
            effort_limit=20.0,
            velocity_limit=20.0,
            velocity_limit_sim=20.0,
            stiffness=STIFFNESS_BXI50 * 1.3,
            damping=DAMPING_BXI50 * 1.3,
            armature=ARMATURE_BXI50 * 1.3,
            tn_points_per_joint={".*": TN_BXI50x1_3},
        ),
        "bxi50_tn": TnCurveActuatorCfg(
            joint_names_expr=[
                ".*_shoulder_z_joint",
                ".*_wrist_x_joint",
                ".*_wrist_y_joint",
                ".*_wrist_z_joint",
            ],
            effort_limit=25.0,
            velocity_limit=20.0,
            velocity_limit_sim=20.0,
            stiffness=STIFFNESS_BXI50,
            damping=DAMPING_BXI50,
            armature=ARMATURE_BXI50,
            tn_points_per_joint={".*": BXI_50_TN_POINTS},
        ),
    },
)


ELF3_ACTION_SCALE: dict[str, float] = {}
for actuator in ELF3_CFG.actuators.values():
    efforts = actuator.effort_limit_sim
    stiffnesses = actuator.stiffness
    names = actuator.joint_names_expr
    if not isinstance(efforts, dict):
        efforts = {name: efforts for name in names}
    if not isinstance(stiffnesses, dict):
        stiffnesses = {name: stiffnesses for name in names}
    for name in names:
        effort = efforts[name]
        stiffness = stiffnesses[name]
        if effort is not None and stiffness:
            ELF3_ACTION_SCALE[name] = 0.25 * effort / stiffness


ELF3_TN_ACTION_SCALE: dict[str, float] = {}
for actuator in ELF3_TN_CFG.actuators.values():
    efforts = actuator.effort_limit
    stiffnesses = actuator.stiffness
    names = actuator.joint_names_expr
    if not isinstance(efforts, dict):
        efforts = {name: efforts for name in names}
    if not isinstance(stiffnesses, dict):
        stiffnesses = {name: stiffnesses for name in names}
    for name in names:
        effort = efforts[name]
        stiffness = stiffnesses[name]
        if effort is not None and stiffness:
            ELF3_TN_ACTION_SCALE[name] = 0.25 * effort / stiffness
