from __future__ import annotations

import torch
from collections.abc import Sequence
from dataclasses import field

import numpy as np

from isaaclab.actuators import IdealPDActuator, IdealPDActuatorCfg, ImplicitActuator, ImplicitActuatorCfg
from isaaclab.utils import DelayBuffer, configclass
from isaaclab.utils.types import ArticulationActions


class DelayedImplicitActuator(ImplicitActuator):
    """Ideal PD actuator with delayed command application.

    This class extends the :class:`IdealPDActuator` class by adding a delay to the actuator commands. The delay
    is implemented using a circular buffer that stores the actuator commands for a certain number of physics steps.
    The most recent actuation value is pushed to the buffer at every physics step, but the final actuation value
    applied to the simulation is lagged by a certain number of physics steps.

    The amount of time lag is configurable and can be set to a random value between the minimum and maximum time
    lag bounds at every reset. The minimum and maximum time lag values are set in the configuration instance passed
    to the class.
    """

    cfg: DelayedImplicitActuatorCfg
    """The configuration for the actuator model."""

    def __init__(self, cfg: DelayedImplicitActuatorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        # instantiate the delay buffers
        self.positions_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        self.velocities_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        self.efforts_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        # all of the envs
        self._ALL_INDICES = torch.arange(self._num_envs, dtype=torch.long, device=self._device)

    def reset(self, env_ids: Sequence[int]):
        super().reset(env_ids)
        # number of environments (since env_ids can be a slice)
        if env_ids is None or env_ids == slice(None):
            num_envs = self._num_envs
        else:
            num_envs = len(env_ids)
        # set a new random delay for environments in env_ids
        time_lags = torch.randint(
            low=self.cfg.min_delay,
            high=self.cfg.max_delay + 1,
            size=(num_envs,),
            dtype=torch.int,
            device=self._device,
        )
        # set delays
        self.positions_delay_buffer.set_time_lag(time_lags, env_ids)
        self.velocities_delay_buffer.set_time_lag(time_lags, env_ids)
        self.efforts_delay_buffer.set_time_lag(time_lags, env_ids)
        # reset buffers
        self.positions_delay_buffer.reset(env_ids)
        self.velocities_delay_buffer.reset(env_ids)
        self.efforts_delay_buffer.reset(env_ids)

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        # apply delay based on the delay the model for all the setpoints
        control_action.joint_positions = self.positions_delay_buffer.compute(control_action.joint_positions)
        control_action.joint_velocities = self.velocities_delay_buffer.compute(control_action.joint_velocities)
        control_action.joint_efforts = self.efforts_delay_buffer.compute(control_action.joint_efforts)
        # compte actuator model
        return super().compute(control_action, joint_pos, joint_vel)


@configclass
class DelayedImplicitActuatorCfg(ImplicitActuatorCfg):
    """Configuration for a delayed PD actuator."""

    class_type: type = DelayedImplicitActuator

    min_delay: int = 0
    """Minimum number of physics time-steps with which the actuator command may be delayed. Defaults to 0."""

    max_delay: int = 0
    """Maximum number of physics time-steps with which the actuator command may be delayed. Defaults to 0."""


class TnCurveActuator(IdealPDActuator):
    """PD actuator clipped by a measured torque-speed curve."""

    cfg: TnCurveActuatorCfg

    def __init__(self, cfg: TnCurveActuatorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self._joint_vel = torch.zeros_like(self.computed_effort)
        self._tn_speeds: torch.Tensor
        self._tn_torques: torch.Tensor
        self._build_tn_table()

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        self._joint_vel[:] = joint_vel
        return super().compute(control_action, joint_pos, joint_vel)

    def _build_tn_table(self) -> None:
        raw_curves: list[tuple[np.ndarray, np.ndarray]] = []

        for index, joint_name in enumerate(self.joint_names):
            points = self._find_tn_points(joint_name, self.cfg.tn_points_per_joint)
            points_np = np.asarray(points, dtype=np.float64)
            speeds = points_np[:, 0]
            torques = points_np[:, 1]

            peak_torque = float(self.effort_limit[0, index].item())
            torques = np.minimum(torques, peak_torque)

            slope = (torques[-1] - torques[-2]) / (speeds[-1] - speeds[-2])
            max_velocity = float(speeds[-1] - torques[-1] / slope) if slope < 0.0 else float(speeds[-1])

            ext_speeds = np.concatenate([[0.0], speeds, [max_velocity]])
            ext_torques = np.concatenate([[peak_torque], torques, [0.0]])
            raw_curves.append((ext_speeds, ext_torques))

        max_points = max(len(speeds) for speeds, _ in raw_curves)
        speeds_np = np.zeros((self.num_joints, max_points), dtype=np.float32)
        torques_np = np.zeros((self.num_joints, max_points), dtype=np.float32)

        for index, (speeds, torques) in enumerate(raw_curves):
            num_points = len(speeds)
            speeds_np[index, :num_points] = speeds
            torques_np[index, :num_points] = torques
            speeds_np[index, num_points:] = speeds[-1]

        self._tn_speeds = torch.tensor(speeds_np, device=self._device)
        self._tn_torques = torch.tensor(torques_np, device=self._device)

    @staticmethod
    def _find_tn_points(joint_name: str, tn_map: dict[str, list[list[float]]]) -> list[list[float]]:
        import re

        for pattern, points in tn_map.items():
            if re.search(pattern, joint_name):
                return points
        raise ValueError(f"No T-N curve data found for joint '{joint_name}'. Available patterns: {list(tn_map)}")

    def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
        max_torque = self._tn_lookup(self._joint_vel.abs())
        return torch.clamp(effort, min=-max_torque, max=max_torque)

    def _tn_lookup(self, speeds_abs: torch.Tensor) -> torch.Tensor:
        num_envs, _ = speeds_abs.shape
        num_points = self._tn_speeds.shape[1]

        bp_s = self._tn_speeds.unsqueeze(0).expand(num_envs, -1, -1).contiguous()
        bp_t = self._tn_torques.unsqueeze(0).expand(num_envs, -1, -1)

        indices = torch.searchsorted(bp_s, speeds_abs.unsqueeze(-1).contiguous()).squeeze(-1)
        indices = indices.clamp(1, num_points - 1)

        indices_lo = (indices - 1).unsqueeze(-1)
        indices_hi = indices.unsqueeze(-1)

        speeds_lo = torch.gather(bp_s, 2, indices_lo).squeeze(-1)
        speeds_hi = torch.gather(bp_s, 2, indices_hi).squeeze(-1)
        torques_lo = torch.gather(bp_t, 2, indices_lo).squeeze(-1)
        torques_hi = torch.gather(bp_t, 2, indices_hi).squeeze(-1)

        fraction = ((speeds_abs - speeds_lo) / (speeds_hi - speeds_lo + 1e-8)).clamp(0.0, 1.0)
        max_torque = torques_lo + fraction * (torques_hi - torques_lo)
        return max_torque.clamp(min=0.0)


@configclass
class TnCurveActuatorCfg(IdealPDActuatorCfg):
    """Configuration for a measured torque-speed curve actuator."""

    class_type: type = TnCurveActuator

    tn_points_per_joint: dict[str, list[list[float]]] = field(default_factory=dict)
    """Mapping from joint-name regex to ``[speed, torque]`` curve points."""
