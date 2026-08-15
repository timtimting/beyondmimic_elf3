from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.utils.modifiers import ModifierBase
from isaaclab.utils.math import matrix_from_quat, subtract_frame_transforms

from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class RandomObservationDelay(ModifierBase):
    """Randomly delay an observation term by a fixed per-env number of policy frames.

    Multiple instances with the same key share the same per-env delay ids. This keeps
    IMU and joint observations time-aligned while each term keeps its own history buffer.
    """

    _shared_delay_ids: dict[tuple[str, str, int], torch.Tensor] = {}

    def __init__(self, cfg, data_dim: tuple[int, ...], device: str):
        super().__init__(cfg, data_dim, device)
        self.min_delay = int(cfg.params.get("min_delay", 1))
        self.max_delay = int(cfg.params.get("max_delay", 3))
        self.key = str(cfg.params.get("key", "default"))
        if self.min_delay < 0 or self.max_delay < self.min_delay:
            raise ValueError(
                f"Invalid delay range: min_delay={self.min_delay}, max_delay={self.max_delay}"
            )

        self.num_envs = data_dim[0]
        self.history = torch.zeros((self.max_delay + 1, *data_dim), device=device)
        self.initialized = torch.zeros(self.num_envs, dtype=torch.bool, device=device)

        shared_key = (self.key, str(device), self.num_envs)
        if shared_key not in self._shared_delay_ids:
            self._shared_delay_ids[shared_key] = torch.randint(
                self.min_delay, self.max_delay + 1, (self.num_envs,), device=device
            )
        self.delay_ids = self._shared_delay_ids[shared_key]

    def reset(self, env_ids: Sequence[int] | None = None):
        if env_ids is None:
            env_ids = slice(None)
        self.delay_ids[env_ids] = torch.randint(
            self.min_delay,
            self.max_delay + 1,
            self.delay_ids[env_ids].shape,
            device=self._device,
        )
        self.initialized[env_ids] = False

    def __call__(
        self,
        data: torch.Tensor,
        min_delay: int = 1,
        max_delay: int = 3,
        key: str = "default",
    ) -> torch.Tensor:
        self.history = torch.roll(self.history, shifts=1, dims=0)
        self.history[0] = data

        uninitialized = ~self.initialized
        if torch.any(uninitialized):
            current = data[uninitialized]
            self.history[:, uninitialized] = current.unsqueeze(0).expand(
                (self.max_delay + 1, *current.shape)
            )
            self.initialized[uninitialized] = True

        env_ids = torch.arange(self.num_envs, device=self._device)
        return self.history[self.delay_ids, env_ids].clone()


def robot_anchor_ori_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    mat = matrix_from_quat(command.robot_anchor_quat_w)
    return mat[..., :2].reshape(mat.shape[0], -1)


def robot_anchor_lin_vel_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    return command.robot_anchor_vel_w[:, :3].view(env.num_envs, -1)


def robot_anchor_ang_vel_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    return command.robot_anchor_vel_w[:, 3:6].view(env.num_envs, -1)


def robot_body_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    num_bodies = len(command.cfg.body_names)
    pos_b, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )

    return pos_b.view(env.num_envs, -1)


def robot_body_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    num_bodies = len(command.cfg.body_names)
    _, ori_b = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )
    mat = matrix_from_quat(ori_b)
    return mat[..., :2].reshape(mat.shape[0], -1)


def motion_anchor_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    pos, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.anchor_pos_w,
        command.anchor_quat_w,
    )

    return pos.view(env.num_envs, -1)


def motion_anchor_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    _, ori = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.anchor_pos_w,
        command.anchor_quat_w,
    )
    mat = matrix_from_quat(ori)
    return mat[..., :2].reshape(mat.shape[0], -1)
