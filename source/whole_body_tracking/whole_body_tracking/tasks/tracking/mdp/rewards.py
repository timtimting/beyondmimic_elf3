from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_error_magnitude

from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _get_body_indexes(command: MotionCommand, body_names: list[str] | None) -> list[int]:
    return [i for i, name in enumerate(command.cfg.body_names) if (body_names is None) or (name in body_names)]


def motion_global_anchor_position_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    error = torch.sum(torch.square(command.anchor_pos_w - command.robot_anchor_pos_w), dim=-1)
    return torch.exp(-error / std**2)


def motion_global_anchor_orientation_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    error = quat_error_magnitude(command.anchor_quat_w, command.robot_anchor_quat_w) ** 2
    return torch.exp(-error / std**2)


def motion_global_com_position_error_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    body_names: list[str] | None = None,
    use_xy_only: bool = False,
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    ref_pos = command.body_pos_w[:, body_indexes]
    robot_pos = command.robot_body_pos_w[:, body_indexes]
    if use_xy_only:
        ref_pos = ref_pos[..., :2]
        robot_pos = robot_pos[..., :2]
    error = torch.sum(torch.square(ref_pos.mean(dim=1) - robot_pos.mean(dim=1)), dim=-1)
    return torch.exp(-error / std**2)


def motion_relative_body_position_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = torch.sum(
        torch.square(command.body_pos_relative_w[:, body_indexes] - command.robot_body_pos_w[:, body_indexes]), dim=-1
    )
    return torch.exp(-error.mean(-1) / std**2)


def motion_relative_body_orientation_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = (
        quat_error_magnitude(command.body_quat_relative_w[:, body_indexes], command.robot_body_quat_w[:, body_indexes])
        ** 2
    )
    return torch.exp(-error.mean(-1) / std**2)


def motion_global_body_linear_velocity_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = torch.sum(
        torch.square(command.body_lin_vel_w[:, body_indexes] - command.robot_body_lin_vel_w[:, body_indexes]), dim=-1
    )
    return torch.exp(-error.mean(-1) / std**2)


def motion_global_body_angular_velocity_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = torch.sum(
        torch.square(command.body_ang_vel_w[:, body_indexes] - command.robot_body_ang_vel_w[:, body_indexes]), dim=-1
    )
    return torch.exp(-error.mean(-1) / std**2)


def motion_joint_position_error_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    error = torch.square(command.joint_pos - command.robot_joint_pos)
    if asset_cfg.joint_ids is not None and asset_cfg.joint_ids != slice(None):
        error = error[:, asset_cfg.joint_ids]
    return torch.exp(-error.mean(-1) / std**2)


def motion_joint_velocity_error_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    error = torch.square(command.joint_vel - command.robot_joint_vel)
    if asset_cfg.joint_ids is not None and asset_cfg.joint_ids != slice(None):
        error = error[:, asset_cfg.joint_ids]
    return torch.exp(-error.mean(-1) / std**2)


def action_smooth(env: ManagerBasedRLEnv) -> torch.Tensor:
    action = env.action_manager.action
    prev_action = env.action_manager.prev_action
    prev_prev_action = getattr(env.action_manager, "prev_prev_action", prev_action)
    action_rate = torch.sum(torch.square(action - prev_action), dim=1)
    action_acc = torch.sum(torch.square(action + prev_prev_action - 2.0 * prev_action), dim=1)
    action_l1 = 0.05 * torch.sum(torch.abs(action), dim=1)
    return action_rate + action_acc + action_l1


def action_rate_l2_joints(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    diff = env.action_manager.action - env.action_manager.prev_action
    if asset_cfg.joint_ids is not None and asset_cfg.joint_ids != slice(None):
        diff = diff[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(diff), dim=1)


def total_power_limit(
    env: ManagerBasedRLEnv,
    asset_name: str = "robot",
    power_limit: float = 5000.0,
) -> torch.Tensor:
    asset = env.scene[asset_name]
    joint_power = torch.abs(asset.data.applied_torque * asset.data.joint_vel)
    total_power = torch.sum(joint_power, dim=-1)
    return torch.square(torch.clamp(total_power / power_limit - 1.0, min=0.0))


def negative_power_penalty(
    env: ManagerBasedRLEnv,
    asset_name: str = "robot",
) -> torch.Tensor:
    asset = env.scene[asset_name]
    joint_power = asset.data.applied_torque * asset.data.joint_vel
    return torch.sum(torch.abs(joint_power.clamp(max=0.0)), dim=-1)


def joint_negative_power_deadband(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    power_deadband: float = 150.0,
    power_normalization: float = 500.0,
) -> torch.Tensor:
    """Penalize large negative joint power after a deadband.

    这个奖励适合重点保护膝盖这类容易在落地/急刹时吃负功率的关节。
    普通的轻微负功率不罚，只有超过 power_deadband 后才开始惩罚；
    power_normalization 用来把功率归一化，避免权重需要写得特别小。
    """
    asset = env.scene[asset_cfg.name]
    joint_power = asset.data.applied_torque * asset.data.joint_vel
    if asset_cfg.joint_ids is not None and asset_cfg.joint_ids != slice(None):
        joint_power = joint_power[:, asset_cfg.joint_ids]

    negative_power = torch.abs(joint_power.clamp(max=0.0))
    normalization = max(power_normalization, 1.0e-6)
    excess_power = torch.clamp(negative_power - power_deadband, min=0.0) / normalization
    return torch.sum(torch.square(excess_power), dim=-1)


def feet_swing_height_tracking(
    env: ManagerBasedRLEnv,
    command_name: str,
    foot_body_names: list[str],
    swing_threshold: float = 0.03,
    std: float = 0.05,
    asset_name: str = "robot",
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    ref_foot_idx = [command.cfg.body_names.index(name) for name in foot_body_names]
    ref_foot_z = command.body_pos_w[:, ref_foot_idx, 2]

    asset = env.scene[asset_name]
    robot_foot_idx, _ = asset.find_bodies(foot_body_names, preserve_order=True)
    act_foot_z = asset.data.body_pos_w[:, robot_foot_idx, 2]

    ref_clear = ref_foot_z - ref_foot_z.min(dim=-1, keepdim=True).values
    act_clear = act_foot_z - act_foot_z.min(dim=-1, keepdim=True).values
    swing_mask = (ref_clear > swing_threshold).float()
    per_foot = torch.exp(-torch.square(ref_clear - act_clear) / std**2) * swing_mask
    return per_foot.sum(dim=-1) / swing_mask.sum(dim=-1).clamp(min=1.0)


def stance_anchor_to_foot_xy_tracking(
    env: ManagerBasedRLEnv,
    command_name: str,
    foot_body_names: list[str],
    swing_threshold: float = 0.03,
    std: float = 0.08,
    asset_name: str = "robot",
) -> torch.Tensor:
    """Track the reference torso-to-stance-foot XY geometry.

    这个奖励主要约束“身体相对支撑脚的位置关系”，而不是直接要求脚钉在地上。
    对舞蹈/单腿支撑动作来说，参考动作里哪只脚更低，通常就表示哪只脚处在支撑相；
    机器人执行时，torso(anchor) 到支撑脚的 XY 向量应该接近参考动作里的同一个向量。

    直观效果：
    - 抬一只脚时，身体不会随便漂到支撑脚外侧，能提升单腿支撑稳定性。
    - 它允许全局位置有一些偏差，因为比较的是 anchor-to-foot 相对向量。
    - 如果要做太空步/滑步，这个奖励过大可能会阻止支撑脚相对身体滑动。

    参数影响：
    - swing_threshold: 用参考脚离最低脚的高度差判断支撑相。越大，越多脚会被当成支撑脚。
    - std: 指数奖励的容忍尺度，单位是米。越小越严格，越大越宽松。
    """
    command: MotionCommand = env.command_manager.get_term(command_name)

    # 在参考动作中取出左右脚位置。这里使用 command.cfg.body_names 的顺序，
    # 保证参考脚和机器人脚的 body 顺序一一对应。
    ref_foot_idx = [command.cfg.body_names.index(name) for name in foot_body_names]
    ref_foot_pos = command.body_pos_w[:, ref_foot_idx]

    # 用参考动作判断“哪只脚是支撑脚”：
    # 先计算每只脚相对当前最低脚的高度差，低于 swing_threshold 的脚视为支撑脚。
    # 这样不依赖接触传感器，适合 motion tracking 中参考动作本身没有接触标签的情况。
    ref_clear = ref_foot_pos[..., 2] - ref_foot_pos[..., 2].min(dim=-1, keepdim=True).values
    stance_mask = (ref_clear <= swing_threshold).float()

    asset = env.scene[asset_name]
    robot_foot_idx, _ = asset.find_bodies(foot_body_names, preserve_order=True)
    robot_foot_pos = asset.data.body_pos_w[:, robot_foot_idx]

    # 比较“anchor/torso -> foot”的 XY 相对向量。
    # ref_anchor_to_foot_xy: 参考动作中 torso 到脚的水平相对位置。
    # robot_anchor_to_foot_xy: 当前机器人 torso 到脚的水平相对位置。
    # 只比较相对向量可以减少全局漂移对奖励的影响，更关注身体是否压在支撑脚附近。
    ref_anchor_to_foot_xy = command.anchor_pos_w[:, None, :2] - ref_foot_pos[..., :2]
    robot_anchor_to_foot_xy = command.robot_anchor_pos_w[:, None, :2] - robot_foot_pos[..., :2]
    error = torch.sum(torch.square(ref_anchor_to_foot_xy - robot_anchor_to_foot_xy), dim=-1)

    # 指数型 tracking reward：
    # error=0 时每只支撑脚得分为 1；误差约等于 std 时得分下降到 exp(-1)。
    # 只统计 stance_mask 标记的支撑脚，摆动脚不参与这个奖励。
    per_foot = torch.exp(-error / std**2) * stance_mask

    # 对当前支撑脚求平均；clamp 防止极端帧里没有支撑脚时除 0。
    return per_foot.sum(dim=-1) / stance_mask.sum(dim=-1).clamp(min=1.0)


def stance_foot_stability(
    env: ManagerBasedRLEnv,
    command_name: str,
    foot_body_names: list[str],
    swing_threshold: float = 0.03,
    velocity_std: float = 0.12,
    height_std: float = 0.035,
    asset_name: str = "robot",
) -> torch.Tensor:
    # 支撑相阶段：奖励支撑脚低位且 XY 速度小，让站立脚更像“钉住”而不是滑动补偿。
    command: MotionCommand = env.command_manager.get_term(command_name)
    ref_foot_idx = [command.cfg.body_names.index(name) for name in foot_body_names]
    ref_foot_z = command.body_pos_w[:, ref_foot_idx, 2]
    ref_clear = ref_foot_z - ref_foot_z.min(dim=-1, keepdim=True).values
    stance_mask = (ref_clear <= swing_threshold).float()

    asset = env.scene[asset_name]
    robot_foot_idx, _ = asset.find_bodies(foot_body_names, preserve_order=True)
    robot_foot_vel_xy = asset.data.body_lin_vel_w[:, robot_foot_idx, :2]
    robot_foot_speed = torch.linalg.norm(robot_foot_vel_xy, dim=-1)
    robot_foot_z = asset.data.body_pos_w[:, robot_foot_idx, 2]
    robot_clear = robot_foot_z - robot_foot_z.min(dim=-1, keepdim=True).values

    velocity_score = torch.exp(-torch.square(robot_foot_speed) / velocity_std**2)
    height_score = torch.exp(-torch.square(robot_clear) / height_std**2)
    per_foot = velocity_score * height_score * stance_mask
    return per_foot.sum(dim=-1) / stance_mask.sum(dim=-1).clamp(min=1.0)


def stance_foot_contact_tracking(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    foot_body_names: list[str],
    swing_threshold: float = 0.03,
    force_threshold: float = 5.0,
) -> torch.Tensor:
    # 支撑相阶段：参考动作认为某只脚在地面时，要求真实接触力也超过阈值。
    command: MotionCommand = env.command_manager.get_term(command_name)
    ref_foot_idx = [command.cfg.body_names.index(name) for name in foot_body_names]
    ref_foot_z = command.body_pos_w[:, ref_foot_idx, 2]
    ref_clear = ref_foot_z - ref_foot_z.min(dim=-1, keepdim=True).values
    stance_mask = (ref_clear <= swing_threshold).float()

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact_force_z = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2].abs()
    contacts = (contact_force_z > force_threshold).float()
    per_foot = contacts * stance_mask
    return per_foot.sum(dim=-1) / stance_mask.sum(dim=-1).clamp(min=1.0)


def feet_slide(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    force_threshold: float = 8.0,
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    foot_vel_xy = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    foot_speed = torch.linalg.norm(foot_vel_xy, dim=-1)

    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact_force_z = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2].abs()
    contacts = (contact_force_z > force_threshold).float()
    return torch.sum(foot_speed * contacts, dim=-1)


def feet_stumble(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    ratio_threshold: float = 4.0,
    min_force_z: float = 5.0,
) -> torch.Tensor:
    # 惩罚脚受到过大的水平碰撞力，主要抑制摆动脚刮地、脚侧向绊到地形边缘。
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact_forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids]
    horizontal_force = torch.linalg.norm(contact_forces[..., :2], dim=-1)
    vertical_force = contact_forces[..., 2].abs().clamp(min=min_force_z)
    stumble = horizontal_force > ratio_threshold * vertical_force
    return torch.sum(stumble.float(), dim=-1)


def feet_force(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    max_force: float = 400.0,
) -> torch.Tensor:
    # 只惩罚超过阈值的脚底冲击力，正常单腿支撑力不会被直接压制。
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contact_force = torch.linalg.norm(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids], dim=-1)
    excess_force = torch.clamp(contact_force - max_force, min=0.0) / max_force
    return torch.sum(torch.square(excess_force), dim=-1)


def feet_too_close(
    env: ManagerBasedRLEnv,
    foot_body_names: list[str],
    threshold: float = 0.18,
    height_threshold: float | None = None,
    asset_name: str = "robot",
) -> torch.Tensor:
    asset = env.scene[asset_name]
    foot_indexes, _ = asset.find_bodies(foot_body_names, preserve_order=True)
    foot_pos = asset.data.body_pos_w[:, foot_indexes]
    foot_xy = foot_pos[..., :2]
    dist = torch.linalg.norm(foot_xy[:, 0] - foot_xy[:, 1], dim=-1)
    penetration = torch.clamp((threshold - dist) / threshold, min=0.0)
    penalty = penetration + torch.square(penetration)
    if height_threshold is not None:
        height_delta = torch.abs(foot_pos[:, 0, 2] - foot_pos[:, 1, 2])
        penalty = penalty * (height_delta < height_threshold).float()
    return penalty


def feet_contact_time(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_air = contact_sensor.compute_first_air(env.step_dt, env.physics_dt)[:, sensor_cfg.body_ids]
    last_contact_time = contact_sensor.data.last_contact_time[:, sensor_cfg.body_ids]
    reward = torch.sum((last_contact_time < threshold) * first_air, dim=-1)
    return reward
