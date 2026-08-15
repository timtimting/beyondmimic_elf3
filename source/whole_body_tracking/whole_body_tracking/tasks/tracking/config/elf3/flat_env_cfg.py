from dataclasses import replace

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.modifiers import ModifierCfg

import whole_body_tracking.tasks.tracking.mdp as mdp
from whole_body_tracking.robots.elf3 import (
    ELF3_ACTION_SCALE,
    ELF3_CFG,
    ELF3_EE_BODY_NAMES,
    ELF3_TN_ACTION_SCALE,
    ELF3_TN_CFG,
    ELF3_TRACKED_BODY_NAMES,
)
from whole_body_tracking.tasks.tracking.tracking_env_cfg import TrackingEnvCfg


MILD_UNEVEN_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=5,
    num_cols=10,
    curriculum=True,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.3),
        "random_grid_low": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.2,
            grid_width=0.6,
            grid_height_range=(0.0, 0.03),
            platform_width=2.0,
        ),
        "random_grid_high": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.15,
            grid_width=0.6,
            grid_height_range=(0.01, 0.04),
            platform_width=1.5,
        ),
        "small_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.1,
            step_height_range=(0.01, 0.025),
            step_width=0.4,
            platform_width=3.0,
            border_width=2.0,
        ),
        "slope_up": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.0, 0.03),
            step_width=0.15,
            platform_width=3.0,
            border_width=2.0,
        ),
        "slope_down": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.1,
            step_height_range=(0.0, 0.03),
            step_width=0.15,
            platform_width=3.0,
            border_width=2.0,
        ),
    },
)


def _generated_terrain_cfg(
    terrain_generator: TerrainGeneratorCfg,
    max_init_terrain_level: int = 5,
) -> TerrainImporterCfg:
    return TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=replace(terrain_generator),
        max_init_terrain_level=max_init_terrain_level,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.14, 0.15, 0.16)),
    )


def _use_tn_actuators(cfg: TrackingEnvCfg) -> None:
    cfg.scene.robot = ELF3_TN_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    cfg.actions.joint_pos.scale = ELF3_TN_ACTION_SCALE


def _add_elf3_sensor_latency(cfg: TrackingEnvCfg, min_delay: int = 1, max_delay: int = 3) -> None:
    delayed_terms = (
        "motion_anchor_ori_b",
        "projected_gravity",
        "base_lin_vel",
        "base_ang_vel",
        "joint_pos",
        "joint_vel",
    )
    for term_name in delayed_terms:
        term = getattr(cfg.observations.policy, term_name, None)
        if term is None:
            continue
        modifiers = list(term.modifiers or [])
        modifiers.append(
            ModifierCfg(
                func=mdp.RandomObservationDelay,
                params={
                    "min_delay": min_delay,
                    "max_delay": max_delay,
                    "key": "elf3_sensor_latency",
                },
            )
        )
        term.modifiers = modifiers


@configclass
class ELF3FlatEnvCfg(TrackingEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = ELF3_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.actions.joint_pos.scale = ELF3_ACTION_SCALE
        # _add_elf3_sensor_latency(self)

        self.commands.motion.anchor_body_name = "torso_link"
        self.commands.motion.body_names = ELF3_TRACKED_BODY_NAMES

        self.events.base_com.params["asset_cfg"].body_names = "torso_link"
        self.events.physics_material.params["asset_cfg"].body_names = ["l_ankle_x_link", "r_ankle_x_link"]

        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = [
            r".*_(knee_y|hip_z|hip_y|shoulder_y|shoulder_z|elbow_y).*|.*_wrist_.*|waist_z.*|torso_link"
        ]
        foot_body_names = ["l_ankle_x_link", "r_ankle_x_link"]
        self.rewards.feet_slide = RewTerm(
            func=mdp.feet_slide,
            # weight=-2.0,
            weight=-0.5,
            params={
                "sensor_cfg": SceneEntityCfg(
                    "contact_forces",
                    body_names=foot_body_names,
                    preserve_order=True,
                ),
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=foot_body_names,
                    preserve_order=True,
                ),
                "force_threshold": 10.0,
                # "force_threshold": 5.0,
                # "force_threshold": 1.0,
            },
        )
        
        # 约束“torso 相对支撑脚的位置别乱漂
        self.rewards.stance_anchor_to_foot_xy = RewTerm(
            func=mdp.stance_anchor_to_foot_xy_tracking,
            # weight=1.5,
            # weight=0.25,
            weight=0.5,
            params={
                "command_name": "motion",
                "foot_body_names": foot_body_names,
                "swing_threshold": 0.025,
                "std": 0.08,
            },
        )
        # 鼓励“支撑脚低位、速度小”
        self.rewards.stance_foot_stability = RewTerm(
            func=mdp.stance_foot_stability,
            # weight=1.5,
            # weight=0.4,
            weight=0.5,
            # weight=1.2,
            params={
                "command_name": "motion",
                "foot_body_names": foot_body_names,
                "swing_threshold": 0.025,
                "velocity_std": 0.12,
                "height_std": 0.035,
            },
        )
        self.rewards.feet_swing_height = RewTerm(
            func=mdp.feet_swing_height_tracking,
            # weight=3.0,
            weight=2.0,
            params={
                "command_name": "motion",
                "foot_body_names": foot_body_names,
                "swing_threshold": 0.025,
                "std": 0.06,
            },
        )
        leg_body_names = [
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
        ]
        leg_joint_names = [r"waist_[xyz]_joint", r"[lr]_(hip|knee|ankle)_[xyz]_joint"]
        self.rewards.ankle_action_rate_l2 = RewTerm(
            func=mdp.action_rate_l2_joints,
            weight=-5.0e-2,
            # weight=-0.8,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[r"l_ankle_[xy]_joint", r"r_ankle_[xy]_joint"])},
        )
        self.rewards.knee_action_rate_l2 = RewTerm(
            func=mdp.action_rate_l2_joints,
            weight=-5.0e-3,
            # weight=-0.08,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[r"l_knee_y_joint", r"r_knee_y_joint"])},
        )
        self.rewards.motion_leg_body_pos = RewTerm(
            func=mdp.motion_relative_body_position_error_exp,
            weight=2.0,
            params={
                "command_name": "motion",
                "std": 0.14,
                "body_names": leg_body_names,
            },
        )
        self.rewards.motion_leg_joint_pos = RewTerm(
            func=mdp.motion_joint_position_error_exp,
            weight=1.0,
            params={
                "command_name": "motion",
                "std": 0.18,
                "asset_cfg": SceneEntityCfg("robot", joint_names=leg_joint_names),
            },
        )
        self.rewards.motion_leg_joint_vel = RewTerm(
            func=mdp.motion_joint_velocity_error_exp,
            weight=0.5,
            params={
                "command_name": "motion",
                "std": 2.0,
                "asset_cfg": SceneEntityCfg("robot", joint_names=leg_joint_names),
            },
        )
        self.rewards.motion_com_pos = RewTerm(
            func=mdp.motion_global_com_position_error_exp,
            weight=1.0,
            params={
                "command_name": "motion",
                "std": 0.3,
                "body_names": None,
                "use_xy_only": False,
            },
        )

        self.terminations.ee_body_pos.params["body_names"] = ELF3_EE_BODY_NAMES
        self.terminations.anchor_pos_xy = DoneTerm(
            func=mdp.bad_anchor_pos,
            params={"command_name": "motion", "threshold": 2.0},
            # params={"command_name": "motion", "threshold": 1.5},
            # params={"command_name": "motion", "threshold": 1.0},                                                                 
        )

        self.viewer.body_name = "torso_link"


@configclass
class ELF3FlatWoStateEstimationEnvCfg(ELF3FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.motion_anchor_pos_b = None
        self.observations.policy.base_lin_vel = None


@configclass
class ELF3UnevenEnvCfg(ELF3FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain = _generated_terrain_cfg(MILD_UNEVEN_TERRAINS_CFG, max_init_terrain_level=3)
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = max(self.sim.physx.gpu_max_rigid_patch_count, 120 * 2**10)


@configclass
class ELF3UnevenWoStateEstimationEnvCfg(ELF3UnevenEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.motion_anchor_pos_b = None
        self.observations.policy.base_lin_vel = None


@configclass
class ELF3FlatTNEnvCfg(ELF3FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _use_tn_actuators(self)


@configclass
class ELF3FlatTNWoStateEstimationEnvCfg(ELF3FlatTNEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.motion_anchor_pos_b = None
        self.observations.policy.base_lin_vel = None


@configclass
class ELF3UnevenTNEnvCfg(ELF3UnevenEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _use_tn_actuators(self)


@configclass
class ELF3UnevenTNWoStateEstimationEnvCfg(ELF3UnevenTNEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.motion_anchor_pos_b = None
        self.observations.policy.base_lin_vel = None
