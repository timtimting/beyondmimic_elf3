from __future__ import annotations

import torch

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.utils import configclass

from whole_body_tracking.tasks.tracking.mdp.commands import MotionCommand


class ReferenceJointPositionAction(JointPositionAction):
    """Joint position residual action around the current reference motion pose."""

    cfg: ReferenceJointPositionActionCfg

    def __init__(self, cfg: ReferenceJointPositionActionCfg, env):
        super().__init__(cfg, env)
        self._command: MotionCommand = env.command_manager.get_term(cfg.command_name)
        self._offset = torch.zeros_like(self.raw_actions)

    def process_actions(self, actions: torch.Tensor):
        reference_joint_pos = self._command.joint_pos[:, self._joint_ids]
        self._offset[:] = reference_joint_pos
        super().process_actions(actions)


@configclass
class ReferenceJointPositionActionCfg(JointPositionActionCfg):
    """Configuration for reference-motion residual joint position actions."""

    class_type: type[ActionTerm] = ReferenceJointPositionAction

    command_name: str = "motion"
    """Name of the motion command term that provides the reference joint positions."""

